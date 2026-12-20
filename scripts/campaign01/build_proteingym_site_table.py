#!/usr/bin/env python3
"""Extract canonical multi-modality zero-shot scores from ProteinGym v1.3 and merge with biophysical features.

Produces compact, deterministic, CPU-fast tables in `data/processed/campaign01/`:
  1. `proteingym_site_table.csv.gz`: Per-residue (DMS_id, pos1) rank-normal scores,
     directional errors, modality advantages, extreme disagreement flags, and full
     AF2 + UniProt + experimental PDB holo/oligomer annotations + blind homology split.
  2. `proteingym_paired_assays.csv.gz`: Exact variant-matched mutations on UniProt proteins
     that have BOTH Expression/Stability AND Activity/Binding DMS assays (natural experiment
     for the stability-function trade-off and assay-vs-fitness misalignment).
  3. `proteingym_assay_summary.csv`: Per-assay Spearman correlations across all canonical
     modalities + metadata + split assignment.
"""

from __future__ import annotations

import argparse
import io
import json
import sys
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

from bioai_interp.protocol import find_repo_root

# Canonical models spanning 5 distinct architectural modalities (plus within-family replicates)
CANONICAL_MODELS: dict[str, list[str]] = {
    "structure": ["ESM-IF1", "ProteinMPNN", "MIF"],
    "msa": ["GEMME", "EVE_ensemble", "MSA_Transformer_ensemble", "Site_Independent"],
    "seq_plm": ["ESMC-600M", "ESM2_650M", "Progen2_xlarge", "ESM2_8M"],
    "seq_struct": ["SaProt_650M_AF2", "ProSST-2048", "ESM3"],
    "struct_msa": ["RSALOR", "ESCOTT"],
}

ALL_MODEL_COLS: list[str] = [m for ms in CANONICAL_MODELS.values() for m in ms]

# Standard BLOSUM62 substitution scores (Henikoff & Henikoff 1992) for composition confounder controls
_AA_ORDER = "ARNDCQEGHILKMFPSTWYV"
_BLOSUM62_ROWS = [
    [4, -1, -2, -2, 0, -1, -1, 0, -2, -1, -1, -1, -1, -2, -1, 1, 0, -3, -2, 0],
    [-1, 5, 0, -2, -3, 1, 0, -2, 0, -3, -2, 2, -1, -3, -2, -1, -1, -3, -2, -3],
    [-2, 0, 6, 1, -3, 0, 0, 0, 1, -3, -3, 0, -2, -3, -2, 1, 0, -4, -2, -3],
    [-2, -2, 1, 6, -3, 0, 2, -1, -1, -3, -4, -1, -3, -3, -1, 0, -1, -4, -3, -3],
    [0, -3, -3, -3, 9, -3, -4, -3, -3, -1, -1, -3, -1, -2, -3, -1, -1, -2, -2, -1],
    [-1, 1, 0, 0, -3, 5, 2, -2, 0, -3, -2, 1, 0, -3, -1, 0, -1, -2, -1, -2],
    [-1, 0, 0, 2, -4, 2, 5, -2, 0, -3, -3, 1, -2, -3, -1, 0, -1, -3, -2, -2],
    [0, -2, 0, -1, -3, -2, -2, 6, -2, -4, -4, -2, -3, -3, -2, 0, -2, -2, -3, -3],
    [-2, 0, 1, -1, -3, 0, 0, -2, 8, -3, -3, -1, -2, -1, -2, -1, -2, -2, 2, -3],
    [-1, -3, -3, -3, -1, -3, -3, -4, -3, 4, 2, -3, 1, 0, -3, -2, -1, -3, -1, 3],
    [-1, -2, -3, -4, -1, -2, -3, -4, -3, 2, 4, -2, 2, 0, -3, -2, -1, -2, -1, 1],
    [-1, 2, 0, -1, -3, 1, 1, -2, -1, -3, -2, 5, -1, -3, -1, 0, -1, -3, -2, -2],
    [-1, -1, -2, -3, -1, 0, -2, -3, -2, 1, 2, -1, 5, 0, -2, -1, -1, -1, -1, 1],
    [-2, -3, -3, -3, -2, -3, -3, -3, -1, 0, 0, -3, 0, 6, -4, -2, -2, 1, 3, -1],
    [-1, -2, -2, -1, -3, -1, -1, -2, -2, -3, -3, -1, -2, -4, 7, -1, -1, -4, -3, -2],
    [1, -1, 1, 0, -1, 0, 0, 0, -1, -2, -2, 0, -1, -2, -1, 4, 1, -3, -2, -2],
    [0, -1, 0, -1, -1, -1, -1, -2, -2, -1, -1, -1, -1, -2, -1, 1, 5, -2, -2, 0],
    [-3, -3, -4, -4, -2, -2, -3, -2, -2, -3, -2, -3, -1, 1, -4, -3, -2, 11, 2, -3],
    [-2, -2, -2, -3, -2, -1, -2, -3, 2, -1, -1, -2, -1, 3, -3, -2, -2, 2, 7, -1],
    [0, -3, -3, -3, -1, -2, -2, -3, -3, 3, 1, -2, 1, -1, -2, -2, 0, -3, -1, 4],
]
BLOSUM62: dict[tuple[str, str], float] = {
    (_AA_ORDER[i], _AA_ORDER[j]): float(_BLOSUM62_ROWS[i][j])
    for i in range(20)
    for j in range(20)
}

# Kyte-Doolittle hydropathy scale for physicochemical shift control
HYDROPATHY: dict[str, float] = {
    "I": 4.5, "V": 4.2, "L": 3.8, "F": 2.8, "C": 2.5, "M": 1.9, "A": 1.8,
    "G": -0.4, "T": -0.7, "S": -0.8, "W": -0.9, "Y": -1.3, "P": -1.6,
    "H": -3.2, "E": -3.5, "Q": -3.5, "D": -3.5, "N": -3.5, "K": -3.9, "R": -4.5,
}


def rank_normal(values: np.ndarray) -> np.ndarray:
    """Monotonic rank-normal (van der Waerden) transform preserving NaNs."""
    arr = np.asarray(values, dtype=np.float64)
    out = np.full(arr.shape, np.nan, dtype=np.float64)
    mask = np.isfinite(arr)
    n = int(np.sum(mask))
    if n < 5:
        return out
    ranks = stats.rankdata(arr[mask], method="average")
    u = ranks / (n + 1.0)
    out[mask] = stats.norm.ppf(u)
    return out


def parse_single_mutant(mut: str) -> tuple[str, int, str] | None:
    if not isinstance(mut, str) or ":" in mut or len(mut) < 3:
        return None
    wt = mut[0].upper()
    mt = mut[-1].upper()
    pos_str = mut[1:-1]
    if wt not in HYDROPATHY or mt not in HYDROPATHY or not pos_str.isdigit():
        return None
    return wt, int(pos_str), mt


def main() -> int:
    parser = argparse.ArgumentParser(description="Build site-level and paired-assay multi-modality score tables.")
    parser.add_argument("--max-assays", type=int, default=0, help="Optional limit for smoke testing (0 = all).")
    args = parser.parse_args()

    repo_root = find_repo_root()
    raw_dir = repo_root / "data" / "raw" / "proteingym_v1.3"
    proc_dir = repo_root / "data" / "processed" / "campaign01"
    zip_path = raw_dir / "zero_shot_substitutions_scores.zip"
    if not zip_path.is_file():
        raise FileNotFoundError(f"Missing {zip_path}; run fetch_campaign_data.py --include-heavy first.")

    dms_ref = pd.read_csv(raw_dir / "DMS_substitutions.csv")
    split_df = pd.read_csv(repo_root / "case_studies" / "campaign01_splits" / "proteingym_homology_split.csv")
    res_feat = pd.read_csv(proc_dir / "proteingym_residue_features.csv.gz")

    # Identify UniProts with paired Expression/Stability AND Activity/Binding/OrganismalFitness assays
    expr_set = set(dms_ref[dms_ref["coarse_selection_type"].isin(["Expression", "Stability"])]["UniProt_ID"])
    func_set = set(dms_ref[dms_ref["coarse_selection_type"].isin(["Activity", "Binding", "OrganismalFitness"])]["UniProt_ID"])
    paired_uniprots = sorted(expr_set & func_set)
    print(f"Found {len(paired_uniprots)} UniProt proteins with paired Expression/Stability + Activity/Binding/Fitness assays.")

    site_frames: list[pd.DataFrame] = []
    assay_rows: list[dict] = []
    paired_variant_buckets: dict[str, list[pd.DataFrame]] = {u: [] for u in paired_uniprots}

    ref_by_id = dms_ref.set_index("DMS_id").to_dict("index")
    split_by_id = split_df.set_index("DMS_id").to_dict("index")

    with zipfile.ZipFile(zip_path, "r") as zf:
        members = {Path(name).stem: name for name in zf.namelist() if name.endswith(".csv")}
        assay_ids = [aid for aid in dms_ref["DMS_id"].tolist() if aid in members]
        if args.max_assays > 0:
            assay_ids = assay_ids[: args.max_assays]

        print(f"Processing {len(assay_ids)} ProteinGym v1.3 assays...", flush=True)
        for idx, dms_id in enumerate(assay_ids, start=1):
            raw_bytes = zf.read(members[dms_id])
            header = pd.read_csv(io.BytesIO(raw_bytes), nrows=0).columns.tolist()
            usecols = ["mutant", "DMS_score"]
            if "DMS_score_bin" in header:
                usecols.append("DMS_score_bin")
            present_models = [m for m in ALL_MODEL_COLS if m in header]
            usecols.extend(present_models)

            df = pd.read_csv(io.BytesIO(raw_bytes), usecols=usecols)
            # Keep single amino acid substitutions only
            parsed = [parse_single_mutant(m) for m in df["mutant"]]
            valid_mask = [p is not None for p in parsed]
            df = df.loc[valid_mask].reset_index(drop=True)
            parsed_valid = [p for p in parsed if p is not None]
            if len(df) < 20:
                continue

            wt_arr = np.array([p[0] for p in parsed_valid])
            pos_arr = np.array([p[1] for p in parsed_valid], dtype=np.int32)
            mut_arr = np.array([p[2] for p in parsed_valid])
            blosum_arr = np.array([BLOSUM62.get((w, m), 0.0) for w, m in zip(wt_arr, mut_arr, strict=False)], dtype=np.float64)
            dhydro_arr = np.array([HYDROPATHY[m] - HYDROPATHY[w] for w, m in zip(wt_arr, mut_arr, strict=False)], dtype=np.float64)

            y_z = rank_normal(df["DMS_score"].to_numpy(dtype=np.float64))
            z_cols: dict[str, np.ndarray] = {"z_dms": y_z}
            assay_rec = {
                "DMS_id": dms_id,
                "UniProt_ID": ref_by_id[dms_id]["UniProt_ID"],
                "homology_cluster": split_by_id[dms_id]["homology_cluster"],
                "split": split_by_id[dms_id]["split"],
                "coarse_selection_type": ref_by_id[dms_id]["coarse_selection_type"],
                "taxon": ref_by_id[dms_id]["taxon"],
                "seq_len": int(ref_by_id[dms_id]["seq_len"]),
                "MSA_Neff_L": float(ref_by_id[dms_id]["MSA_Neff_L"]) if pd.notna(ref_by_id[dms_id]["MSA_Neff_L"]) else np.nan,
                "n_single_mutants": int(len(df)),
                "n_positions": int(len(np.unique(pos_arr))),
            }

            for m in ALL_MODEL_COLS:
                if m in df.columns:
                    arr = df[m].to_numpy(dtype=np.float64)
                    zm = rank_normal(arr)
                    z_cols[f"z_{m}"] = zm
                    ok = np.isfinite(y_z) & np.isfinite(arr)
                    assay_rec[f"spearman_{m}"] = float(stats.spearmanr(arr[ok], y_z[ok]).statistic) if ok.sum() >= 10 else np.nan
                else:
                    z_cols[f"z_{m}"] = np.full(len(df), np.nan, dtype=np.float64)
                    assay_rec[f"spearman_{m}"] = np.nan

            assay_rows.append(assay_rec)

            # Build per-variant DataFrame for clean position aggregation
            vdf = pd.DataFrame(
                {
                    "pos1": pos_arr,
                    "wt_aa": wt_arr,
                    "mut_aa": mut_arr,
                    "mutant": df["mutant"].to_numpy(),
                    "blosum62": blosum_arr,
                    "delta_hydro": dhydro_arr,
                    "dms_raw": df["DMS_score"].to_numpy(dtype=np.float64),
                }
            )
            for k, arr in z_cols.items():
                vdf[k] = arr

            # Modality composite z-scores (average of primary + replicate when both finite)
            vdf["z_struct_mean"] = np.nanmean(np.column_stack([vdf["z_ESM-IF1"], vdf["z_ProteinMPNN"]]), axis=1)
            vdf["z_msa_mean"] = np.nanmean(np.column_stack([vdf["z_GEMME"], vdf["z_EVE_ensemble"]]), axis=1)
            vdf["z_plm_mean"] = np.nanmean(np.column_stack([vdf["z_ESMC-600M"], vdf["z_ESM2_650M"]]), axis=1)
            vdf["z_seqstruct_mean"] = np.nanmean(np.column_stack([vdf["z_SaProt_650M_AF2"], vdf["z_ProSST-2048"]]), axis=1)

            # Absolute prediction errors (on rank-normal scale!)
            for name, col in (
                ("err_esmif1", "z_ESM-IF1"),
                ("err_mpnn", "z_ProteinMPNN"),
                ("err_gemme", "z_GEMME"),
                ("err_eve", "z_EVE_ensemble"),
                ("err_esmc", "z_ESMC-600M"),
                ("err_esm2", "z_ESM2_650M"),
                ("err_saprot", "z_SaProt_650M_AF2"),
                ("err_prosst", "z_ProSST-2048"),
                ("err_esm3", "z_ESM3"),
                ("err_struct", "z_struct_mean"),
                ("err_msa", "z_msa_mean"),
                ("err_plm", "z_plm_mean"),
                ("err_seqstruct", "z_seqstruct_mean"),
            ):
                vdf[name] = np.abs(vdf[col] - vdf["z_dms"])

            # Directional modality advantages: positive = first modality is MORE accurate than second
            vdf["adv_msa_over_struct"] = vdf["err_struct"] - vdf["err_msa"]
            vdf["adv_gemme_over_esmif1"] = vdf["err_esmif1"] - vdf["err_gemme"]
            vdf["adv_gemme_over_mpnn"] = vdf["err_mpnn"] - vdf["err_gemme"]
            vdf["adv_gemme_over_saprot"] = vdf["err_saprot"] - vdf["err_gemme"]
            vdf["adv_gemme_over_esm3"] = vdf["err_esm3"] - vdf["err_gemme"]
            vdf["adv_plm_over_struct"] = vdf["err_struct"] - vdf["err_plm"]
            vdf["adv_plm_over_msa"] = vdf["err_msa"] - vdf["err_plm"]
            vdf["adv_esmc_over_gemme"] = vdf["err_gemme"] - vdf["err_esmc"]
            vdf["adv_saprot_over_esmif1"] = vdf["err_esmif1"] - vdf["err_saprot"]

            # Signed disagreement (positive = 3D structure predicts MORE benign/stabilizing than MSA)
            vdf["signed_esmif1_minus_gemme"] = vdf["z_ESM-IF1"] - vdf["z_GEMME"]
            vdf["signed_mpnn_minus_gemme"] = vdf["z_ProteinMPNN"] - vdf["z_GEMME"]
            vdf["signed_esmif1_minus_dms"] = vdf["z_ESM-IF1"] - vdf["z_dms"]
            vdf["signed_mpnn_minus_dms"] = vdf["z_ProteinMPNN"] - vdf["z_dms"]
            vdf["signed_saprot_minus_gemme"] = vdf["z_SaProt_650M_AF2"] - vdf["z_GEMME"]

            # Extreme disagreement flags (variant-level indicators, then averaged to position rate)
            # 1. Apo-structure blindspot on deleterious variants: DMS strongly deleterious (z < -0.75),
            #    GEMME correctly deleterious (z < -0.50), ESM-IF1 blind (z > +0.25)
            vdf["flag_msa_right_struct_blind"] = (
                (vdf["z_dms"] < -0.75) & (vdf["z_GEMME"] < -0.50) & (vdf["z_ESM-IF1"] > 0.25)
            ).astype(np.float64)
            # 2. Signed catalytic/frustration inversion: DMS deleterious (z < -0.75),
            #    ESM-IF1 predicts strongly favorable/stabilizing (z > +0.50) while GEMME < -0.50
            vdf["flag_struct_sign_inversion"] = (
                (vdf["z_dms"] < -0.75) & (vdf["z_GEMME"] < -0.50) & (vdf["z_ESM-IF1"] > 0.50)
            ).astype(np.float64)
            vdf["flag_mpnn_sign_inversion"] = (
                (vdf["z_dms"] < -0.75) & (vdf["z_GEMME"] < -0.50) & (vdf["z_ProteinMPNN"] > 0.50)
            ).astype(np.float64)
            # 3. Universal blindspot (ALL 4 modalities fail together on severe deleterious variant):
            #    DMS strongly deleterious (z < -1.0), yet Structure, MSA, pLM, AND Seq+Struct all predict > 0.0
            vdf["flag_universal_false_benign"] = (
                (vdf["z_dms"] < -1.0)
                & (vdf["z_ESM-IF1"] > 0.0)
                & (vdf["z_GEMME"] > 0.0)
                & (vdf["z_ESMC-600M"] > 0.0)
                & (vdf["z_SaProt_650M_AF2"] > 0.0)
            ).astype(np.float64)
            # 4. Universal false deleterious: DMS neutral/gain-of-function (z > +0.75), yet ALL 4 predict < -0.5
            vdf["flag_universal_false_deleterious"] = (
                (vdf["z_dms"] > 0.75)
                & (vdf["z_ESM-IF1"] < -0.5)
                & (vdf["z_GEMME"] < -0.5)
                & (vdf["z_ESMC-600M"] < -0.5)
                & (vdf["z_SaProt_650M_AF2"] < -0.5)
            ).astype(np.float64)
            # 5. Shared minimum error across all 4 modalities
            vdf["min_err_all4"] = np.nanmin(
                np.column_stack([vdf["err_esmif1"], vdf["err_gemme"], vdf["err_esmc"], vdf["err_saprot"]]),
                axis=1,
            )

            # Save variant-level slice for paired multi-assay UniProts
            uid = ref_by_id[dms_id]["UniProt_ID"]
            if uid in paired_variant_buckets:
                keep_cols = [
                    "mutant", "pos1", "wt_aa", "mut_aa", "blosum62", "delta_hydro",
                    "dms_raw", "z_dms", "z_ESM-IF1", "z_ProteinMPNN", "z_GEMME",
                    "z_EVE_ensemble", "z_ESMC-600M", "z_ESM2_650M", "z_SaProt_650M_AF2",
                    "z_ProSST-2048", "z_ESM3",
                ]
                sub_p = vdf[keep_cols].copy()
                sub_p.insert(0, "DMS_id", dms_id)
                sub_p.insert(1, "UniProt_ID", uid)
                sub_p.insert(2, "coarse_selection_type", ref_by_id[dms_id]["coarse_selection_type"])
                sub_p.insert(3, "split", split_by_id[dms_id]["split"])
                sub_p.insert(4, "homology_cluster", split_by_id[dms_id]["homology_cluster"])
                paired_variant_buckets[uid].append(sub_p)

            # Aggregate cleanly to position level (DMS_id, pos1)
            agg_cols = [
                "blosum62", "delta_hydro", "z_dms",
                "z_ESM-IF1", "z_ProteinMPNN", "z_MIF",
                "z_GEMME", "z_EVE_ensemble", "z_MSA_Transformer_ensemble", "z_Site_Independent",
                "z_ESMC-600M", "z_ESM2_650M", "z_Progen2_xlarge", "z_ESM2_8M",
                "z_SaProt_650M_AF2", "z_ProSST-2048", "z_ESM3", "z_RSALOR", "z_ESCOTT",
                "err_esmif1", "err_mpnn", "err_gemme", "err_eve", "err_esmc", "err_esm2",
                "err_saprot", "err_prosst", "err_esm3", "err_struct", "err_msa", "err_plm", "err_seqstruct",
                "adv_msa_over_struct", "adv_gemme_over_esmif1", "adv_gemme_over_mpnn",
                "adv_gemme_over_saprot", "adv_gemme_over_esm3",
                "adv_plm_over_struct", "adv_plm_over_msa", "adv_esmc_over_gemme",
                "adv_saprot_over_esmif1",
                "signed_esmif1_minus_gemme", "signed_mpnn_minus_gemme",
                "signed_esmif1_minus_dms", "signed_mpnn_minus_dms", "signed_saprot_minus_gemme",
                "flag_msa_right_struct_blind", "flag_struct_sign_inversion", "flag_mpnn_sign_inversion",
                "flag_universal_false_benign", "flag_universal_false_deleterious", "min_err_all4",
            ]
            pos_grp = vdf.groupby("pos1", sort=True)
            pos_df = pos_grp[agg_cols].mean().reset_index()
            pos_df["n_muts"] = pos_grp["mutant"].count().to_numpy(dtype=np.int32)
            pos_df["frac_dms_deleterious"] = pos_grp["z_dms"].apply(lambda s: float(np.mean(s < -0.75))).to_numpy()
            pos_df["DMS_id"] = dms_id
            site_frames.append(pos_df)

            if idx % 35 == 0 or idx == len(assay_ids):
                print(f"  [{idx}/{len(assay_ids)}] processed ({sum(len(f) for f in site_frames):,} site rows)", flush=True)

    site_all = pd.concat(site_frames, ignore_index=True)

    # Merge site scores with residue biophysical features + blind homology split
    merged = site_all.merge(res_feat, on=["DMS_id", "pos1"], how="inner")
    merged = merged.merge(
        split_df[["DMS_id", "homology_cluster", "split", "taxon", "coarse_selection_type", "seq_len", "MSA_Neff_L"]],
        on="DMS_id",
        how="left",
    )

    out_site = proc_dir / "proteingym_site_table.csv.gz"
    merged.to_csv(out_site, index=False, compression="gzip")

    assay_df = pd.DataFrame(assay_rows)
    assay_df.to_csv(proc_dir / "proteingym_assay_summary.csv", index=False)

    # Build exact variant-matched paired Expression/Stability vs Activity/Binding/Fitness table
    paired_dfs = [df for bucket in paired_variant_buckets.values() for df in bucket]
    if paired_dfs:
        paired_all = pd.concat(paired_dfs, ignore_index=True)
        # Merge residue features onto paired variants too
        paired_all = paired_all.merge(
            res_feat.drop(columns=["UniProt_ID", "wt_aa"]),
            on=["DMS_id", "pos1"],
            how="left",
        )
        paired_all.to_csv(proc_dir / "proteingym_paired_assays.csv.gz", index=False, compression="gzip")
        print(f"Saved paired multi-assay variant table: {len(paired_all):,} rows across {paired_all['UniProt_ID'].nunique()} proteins")

    stats_out = {
        "n_assays_processed": int(len(assay_df)),
        "n_site_rows": int(len(merged)),
        "n_exploration_sites": int((merged["split"] == "exploration").sum()),
        "n_validation_sites": int((merged["split"] == "validation").sum()),
        "n_exploration_clusters": int(merged.loc[merged["split"] == "exploration", "homology_cluster"].nunique()),
        "n_validation_clusters": int(merged.loc[merged["split"] == "validation", "homology_cluster"].nunique()),
    }
    (proc_dir / "proteingym_build_summary.json").write_text(json.dumps(stats_out, indent=2) + "\n", encoding="utf-8")
    print("\n=== PROTEINGYM SITE TABLE BUILT ===")
    print(json.dumps(stats_out, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
