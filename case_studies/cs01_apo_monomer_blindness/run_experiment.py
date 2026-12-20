#!/usr/bin/env python3
"""Case Study 01: Apo-monomer 3D inverse-folding blindness at missing holo/oligomer context.

Evaluates pre-registered hypothesis `h01_missing_holo_and_oligomer_context` strictly on
held-out homology-disjoint validation superfamilies (`split == "validation"`), fitting
all predictive controls (`composition_null`, `prior_baseline`) strictly on
`split == "exploration"` with zero validation leakage.
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import sys
from collections import defaultdict
from pathlib import Path
from typing import Any

import numpy as np
import yaml

from bioai_interp.contracts import (
    ClaimRecord,
    ClaimType,
    ControlType,
    DataSourceRecord,
    HypothesisContract,
    RejectedHypothesesRegistry,
    RejectedHypothesisEntry,
    load_yaml_model,
)
from bioai_interp.controls import benjamini_hochberg_fdr, set_deterministic_seed
from bioai_interp.env import configure_headless_env
from bioai_interp.protocol import find_repo_root

CASE_STUDY_ID = "cs01_apo_monomer_blindness"
HYPOTHESIS_ID = "h01_missing_holo_and_oligomer_context"
NON_STABILITY_TYPES = frozenset({"Activity", "Binding", "OrganismalFitness"})
EXPRESSION_STABILITY_TYPES = frozenset({"Expression", "Stability"})

FLOAT_COLS = (
    "pos1",
    "blosum62",
    "delta_hydro",
    "z_dms",
    "af2_rsa",
    "af2_plddt",
    "af2_wcn",
    "af2_cn10",
    "af2_ca_x",
    "af2_ca_y",
    "af2_ca_z",
    "seq_len",
    "MSA_Neff_L",
    "adv_gemme_over_esmif1",
    "adv_gemme_over_mpnn",
    "adv_gemme_over_saprot",
    "adv_gemme_over_esm3",
    "adv_saprot_over_esmif1",
    "signed_esmif1_minus_gemme",
    "flag_msa_right_struct_blind",
    "flag_struct_sign_inversion",
)
INT_COLS = (
    "pdb_mapped",
    "pdb_metal_shell",
    "pdb_cofactor_shell",
    "pdb_homo_interface",
    "pdb_hetero_interface",
    "pdb_oligomer_interface",
    "uniprot_active_site",
    "uniprot_binding_site",
    "uniprot_metal_binding",
    "uniprot_disulfide",
)


def _load_core_stats(repo_root: Path) -> Any:
    module_path = repo_root / "scripts" / "campaign01" / "core_stats.py"
    spec = importlib.util.spec_from_file_location("campaign01_core_stats", module_path)
    if spec is None or spec.loader is None:
        raise ImportError(f"Unable to load core_stats from {module_path}")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _parse_site_rows(raw_rows: list[dict[str, str]], cs: Any) -> list[dict[str, Any]]:
    parsed: list[dict[str, Any]] = []
    for raw in raw_rows:
        row: dict[str, Any] = {
            "DMS_id": raw["DMS_id"],
            "UniProt_ID": raw["UniProt_ID"],
            "wt_aa": raw["wt_aa"],
            "homology_cluster": raw["homology_cluster"],
            "split": raw["split"],
            "taxon": raw["taxon"],
            "coarse_selection_type": raw["coarse_selection_type"],
        }
        for col in FLOAT_COLS:
            row[col] = cs.safe_float(raw.get(col))
        for col in INT_COLS:
            row[col] = cs.safe_int(raw.get(col))
        row["pdb_missing_context"] = int(
            row["pdb_metal_shell"] == 1
            or row["pdb_cofactor_shell"] == 1
            or row["pdb_oligomer_interface"] == 1
        )
        row["pdb_holo_ligand"] = int(
            row["pdb_metal_shell"] == 1 or row["pdb_cofactor_shell"] == 1
        )
        parsed.append(row)
    return parsed


def _build_repr_matrix(rows: list[dict[str, Any]]) -> np.ndarray:
    return np.asarray(
        [
            [
                float(r["pdb_metal_shell"]),
                float(r["pdb_cofactor_shell"]),
                float(r["pdb_homo_interface"]),
                float(r["pdb_hetero_interface"]),
                float(r["pdb_missing_context"]),
                float(r["uniprot_active_site"]),
                float(r["uniprot_binding_site"]),
                float(r["uniprot_metal_binding"]),
                float(r["uniprot_disulfide"]),
            ]
            for r in rows
        ],
        dtype=np.float64,
    )


def _contrast_summary(
    cs: Any,
    rows: list[dict[str, Any]],
    *,
    flag_fn: Any,
    value_key: str,
    seed: int,
    alternative: str = "greater",
) -> dict[str, Any]:
    contrasts = cs.rsa_matched_cluster_contrasts(
        rows,
        flag_fn=flag_fn,
        value_key=value_key,
    )
    clusters = sorted(contrasts.keys())
    if not clusters:
        return {
            "n_clusters": 0,
            "n_assays": 0,
            "n_pos_sites": 0,
            "mean": None,
            "median": None,
            "frac_positive": None,
            "p_value": None,
            "ci95_low": None,
            "ci95_high": None,
            "clusters": [],
            "values": np.array([], dtype=np.float64),
        }
    vals = np.asarray([contrasts[c]["delta"] for c in clusters], dtype=np.float64)
    ctrl = cs.cluster_sign_flip_permutation(
        vals,
        n_permutations=4000,
        seed=seed,
        alternative=alternative,
        alpha=0.05,
        metric_name=value_key,
    )
    return {
        "n_clusters": int(len(clusters)),
        "n_assays": int(sum(int(contrasts[c]["n_assays"]) for c in clusters)),
        "n_pos_sites": int(sum(int(contrasts[c]["n_pos_matched"]) for c in clusters)),
        "mean": round(float(ctrl.observed_value), 6),
        "median": round(float(ctrl.details["median_cluster_delta"]), 6),
        "frac_positive": round(float(ctrl.details["frac_positive_clusters"]), 6),
        "p_value": round(float(ctrl.p_value), 6),
        "ci95_low": round(float(ctrl.details["ci95_low"]), 6),
        "ci95_high": round(float(ctrl.details["ci95_high"]), 6),
        "clusters": clusters,
        "values": vals,
    }


def _evaluate_paired_validation_tradeoffs(
    paired_path: Path,
    cs: Any,
    seed: int,
) -> dict[str, Any]:
    """Evaluate stability-function trade-off mutations strictly on held-out validation proteins."""
    raw_rows = cs.read_table_rows(paired_path)
    by_protein: dict[tuple[str, str], list[dict[str, str]]] = defaultdict(list)
    for row in raw_rows:
        if row["split"] == "validation":
            by_protein[(row["homology_cluster"], row["UniProt_ID"])].append(row)

    cluster_tradeoff: dict[str, list[tuple[float, float, float, float, float, int]]] = defaultdict(list)
    cluster_destab: dict[str, list[tuple[float, float, int]]] = defaultdict(list)

    for (cid, _uid), grp in sorted(by_protein.items()):
        expr_assays = sorted(
            {r["DMS_id"] for r in grp if r["coarse_selection_type"] in EXPRESSION_STABILITY_TYPES}
        )
        func_assays = sorted(
            {r["DMS_id"] for r in grp if r["coarse_selection_type"] in NON_STABILITY_TYPES}
        )
        if not expr_assays or not func_assays:
            continue
        expr_id = expr_assays[0]
        func_id = func_assays[0]

        expr_map: dict[str, float] = {}
        for r in grp:
            if r["DMS_id"] == expr_id:
                ze = cs.safe_float(r.get("z_dms"))
                if np.isfinite(ze):
                    expr_map[r["mutant"]] = ze

        to_if1, to_gemme, to_mpnn, to_esmc, to_saprot = [], [], [], [], []
        ds_if1, ds_gemme = [], []
        for r in grp:
            if r["DMS_id"] != func_id:
                continue
            mut = r["mutant"]
            if mut not in expr_map:
                continue
            z_expr = expr_map[mut]
            z_func = cs.safe_float(r.get("z_dms"))
            z_if1 = cs.safe_float(r.get("z_ESM-IF1"))
            z_gemme = cs.safe_float(r.get("z_GEMME"))
            z_mpnn = cs.safe_float(r.get("z_ProteinMPNN"))
            z_esmc = cs.safe_float(r.get("z_ESMC-600M"))
            z_saprot = cs.safe_float(r.get("z_SaProt_650M_AF2"))
            if not (np.isfinite(z_func) and np.isfinite(z_if1) and np.isfinite(z_gemme)):
                continue
            if z_func < -0.75 and z_expr > 0.25:
                to_if1.append(z_if1)
                to_gemme.append(z_gemme)
                if np.isfinite(z_mpnn):
                    to_mpnn.append(z_mpnn)
                if np.isfinite(z_esmc):
                    to_esmc.append(z_esmc)
                if np.isfinite(z_saprot):
                    to_saprot.append(z_saprot)
            elif z_func < -0.75 and z_expr < -0.75:
                ds_if1.append(z_if1)
                ds_gemme.append(z_gemme)

        if len(to_if1) >= 5:
            cluster_tradeoff[cid].append(
                (
                    float(np.mean(to_if1)),
                    float(np.mean(to_gemme)),
                    float(np.mean(to_mpnn)) if to_mpnn else float("nan"),
                    float(np.mean(to_esmc)) if to_esmc else float("nan"),
                    float(np.mean(to_saprot)) if to_saprot else float("nan"),
                    len(to_if1),
                )
            )
        if len(ds_if1) >= 5:
            cluster_destab[cid].append((float(np.mean(ds_if1)), float(np.mean(ds_gemme)), len(ds_if1)))

    cids = sorted(cluster_tradeoff.keys())
    if not cids:
        return {
            "val_paired_n_clusters": 0,
            "val_paired_n_tradeoff_variants": 0,
            "val_paired_tradeoff_esmif1_mean": None,
            "val_paired_tradeoff_gemme_mean": None,
            "val_paired_tradeoff_mpnn_mean": None,
            "val_paired_tradeoff_esmif1_minus_gemme": None,
            "val_paired_tradeoff_diff_p": None,
            "val_paired_destab_esmif1_mean": None,
            "val_paired_destab_gemme_mean": None,
        }

    cl_if1 = np.asarray([np.mean([e[0] for e in cluster_tradeoff[c]]) for c in cids], dtype=np.float64)
    cl_gemme = np.asarray([np.mean([e[1] for e in cluster_tradeoff[c]]) for c in cids], dtype=np.float64)
    cl_mpnn_vals = [
        float(np.nanmean([e[2] for e in cluster_tradeoff[c]]))
        for c in cids
        if any(np.isfinite(e[2]) for e in cluster_tradeoff[c])
    ]
    cl_diff = cl_if1 - cl_gemme
    diff_ctrl = cs.cluster_sign_flip_permutation(
        cl_diff,
        n_permutations=4000,
        seed=seed + 701,
        alternative="greater",
        alpha=0.05,
        metric_name="paired_tradeoff_esmif1_minus_gemme",
    )

    destab_cids = sorted(cluster_destab.keys())
    destab_if1 = (
        round(float(np.mean([np.mean([e[0] for e in cluster_destab[c]]) for c in destab_cids])), 6)
        if destab_cids
        else None
    )
    destab_gemme = (
        round(float(np.mean([np.mean([e[1] for e in cluster_destab[c]]) for c in destab_cids])), 6)
        if destab_cids
        else None
    )

    return {
        "val_paired_n_clusters": int(len(cids)),
        "val_paired_n_tradeoff_variants": int(
            sum(e[5] for c in cids for e in cluster_tradeoff[c])
        ),
        "val_paired_tradeoff_esmif1_mean": round(float(np.mean(cl_if1)), 6),
        "val_paired_tradeoff_gemme_mean": round(float(np.mean(cl_gemme)), 6),
        "val_paired_tradeoff_mpnn_mean": round(float(np.mean(cl_mpnn_vals)), 6)
        if cl_mpnn_vals
        else None,
        "val_paired_tradeoff_esmif1_minus_gemme": round(float(np.mean(cl_diff)), 6),
        "val_paired_tradeoff_diff_p": round(float(diff_ctrl.p_value), 6),
        "val_paired_destab_esmif1_mean": destab_if1,
        "val_paired_destab_gemme_mean": destab_gemme,
    }


def _load_provenance(repo_root: Path) -> list[DataSourceRecord]:
    manifest = json.loads((repo_root / "data" / "raw" / "download_manifest.json").read_text(encoding="utf-8"))
    keys = (
        "proteingym_dms_reference",
        "proteingym_dms_zero_shot_scores",
        "proteingym_af2_structures",
    )
    records: list[DataSourceRecord] = []
    for k in keys:
        item = manifest[k]
        records.append(
            DataSourceRecord(
                name=k,
                source_url_or_accession=item["url"],
                is_public_real_data=True,
                license=item["license"],
                sha256=item["sha256"],
                notes=item["description"],
            )
        )
    records.append(
        DataSourceRecord(
            name="rcsb_pdb_pdbe_biological_assemblies",
            source_url_or_accession="https://www.rcsb.org/ ; https://www.ebi.ac.uk/pdbe/api/mappings/best_structures/",
            is_public_real_data=True,
            license="CC0-1.0",
            sha256=None,
            notes="Experimental RCSB PDB / PDBe biological assembly mmCIF files used for holo metal/cofactor and oligomer interface annotations.",
        )
    )
    records.append(
        DataSourceRecord(
            name="uniprotkb_curated_features",
            source_url_or_accession="https://rest.uniprot.org/uniprotkb/",
            is_public_real_data=True,
            license="CC-BY-4.0",
            sha256=None,
            notes="Curated UniProtKB active-site, binding-site, metal-binding, and disulfide-bond annotations.",
        )
    )
    return records


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Run Case Study 01: Apo-monomer blindness.")
    parser.add_argument("--out", required=True, help="Output directory for metrics.json and optional governance files.")
    parser.add_argument("--seed", type=int, required=True, help="Fixed deterministic integer seed.")
    parser.add_argument(
        "--write-governance",
        action="store_true",
        help="Also write evidence_bundle.yaml, claims.yaml, and rejected_hypotheses.yaml (if falsified).",
    )
    args = parser.parse_args(argv)

    configure_headless_env()
    set_deterministic_seed(args.seed)

    repo_root = find_repo_root(Path(__file__).resolve())
    case_dir = Path(__file__).resolve().parent
    out_dir = Path(args.out)
    cs = _load_core_stats(repo_root)

    site_path = repo_root / "data" / "processed" / "campaign01" / "proteingym_site_table.csv.gz"
    paired_path = repo_root / "data" / "processed" / "campaign01" / "proteingym_paired_assays.csv.gz"

    raw_rows = cs.read_table_rows(site_path)
    all_rows = _parse_site_rows(raw_rows, cs)

    # Untrained random-weight baseline computed across full assays for exact per-assay rank normalization
    rand_scores = cs.compute_untrained_random_weight_scores(all_rows, seed=args.seed)
    for idx, row in enumerate(all_rows):
        row["rand_adv"] = float(rand_scores[idx])

    exp_sub = [
        r
        for r in all_rows
        if r["split"] == "exploration"
        and r["coarse_selection_type"] in NON_STABILITY_TYPES
        and r["pdb_mapped"] == 1
        and np.isfinite(r["adv_gemme_over_esmif1"])
    ]
    val_sub = [
        r
        for r in all_rows
        if r["split"] == "validation"
        and r["coarse_selection_type"] in NON_STABILITY_TYPES
        and r["pdb_mapped"] == 1
        and np.isfinite(r["adv_gemme_over_esmif1"])
    ]
    val_non_stab_all = [
        r
        for r in all_rows
        if r["split"] == "validation"
        and r["coarse_selection_type"] in NON_STABILITY_TYPES
        and np.isfinite(r["adv_gemme_over_esmif1"])
    ]
    val_stab_pdb = [
        r
        for r in all_rows
        if r["split"] == "validation"
        and r["coarse_selection_type"] == "Stability"
        and r["pdb_mapped"] == 1
        and np.isfinite(r["adv_gemme_over_esmif1"])
    ]

    # Primary RSA-matched within-protein contrasts on held-out validation superfamilies
    c_if1 = cs.rsa_matched_cluster_contrasts(
        val_sub,
        flag_fn=lambda r: r["pdb_missing_context"] == 1,
        value_key="adv_gemme_over_esmif1",
    )
    c_rand = cs.rsa_matched_cluster_contrasts(
        val_sub,
        flag_fn=lambda r: r["pdb_missing_context"] == 1,
        value_key="rand_adv",
    )
    common_clusters = sorted(set(c_if1.keys()) & set(c_rand.keys()))
    trained_vals = np.asarray([c_if1[c]["delta"] for c in common_clusters], dtype=np.float64)
    untrained_vals = np.asarray([c_rand[c]["delta"] for c in common_clusters], dtype=np.float64)

    # Predictive null controls fitted strictly on exploration, evaluated strictly on validation
    X_comp_train = cs.build_protein_confounder_matrix_rows(exp_sub)
    X_comp_eval = cs.build_protein_confounder_matrix_rows(val_sub)
    X_repr_train = _build_repr_matrix(exp_sub)
    X_repr_eval = _build_repr_matrix(val_sub)
    y_cont_train = np.asarray([r["adv_gemme_over_esmif1"] for r in exp_sub], dtype=np.float64)
    y_cont_eval = np.asarray([r["adv_gemme_over_esmif1"] for r in val_sub], dtype=np.float64)
    y_bin_train = (y_cont_train > 0.25).astype(np.int64)
    y_bin_eval = (y_cont_eval > 0.25).astype(np.int64)

    controls = cs.run_five_controls(
        X_repr_train=X_repr_train,
        X_comp_train=X_comp_train,
        y_cont_train=y_cont_train,
        y_bin_train=y_bin_train,
        X_repr_eval=X_repr_eval,
        X_comp_eval=X_comp_eval,
        y_cont_eval=y_cont_eval,
        y_bin_eval=y_bin_eval,
        train_clusters=sorted({r["homology_cluster"] for r in exp_sub}),
        eval_clusters=sorted({r["homology_cluster"] for r in val_sub}),
        trained_cluster_vals=trained_vals,
        untrained_cluster_vals=untrained_vals,
        seed=args.seed,
        primary_metric_name="val_cluster_mean_adv_gemme_over_esmif1",
        alternative="greater",
        min_r2_lift=0.005,
        min_brier_skill=0.005,
        min_mcc=0.05,
        ridge_alpha=20.0,
    )
    ctrl_by_type = {c.control_type: c for c in controls}
    ctrl_rw = ctrl_by_type[ControlType.RANDOM_WEIGHTS]
    ctrl_ls = ctrl_by_type[ControlType.LABEL_SHUFFLE]
    ctrl_comp = ctrl_by_type[ControlType.COMPOSITION_NULL]
    ctrl_prior = ctrl_by_type[ControlType.PRIOR_BASELINE]

    # Cross-model replicates and signed inversion diagnostics on identical validation subset
    mpnn_res = _contrast_summary(
        cs, val_sub, flag_fn=lambda r: r["pdb_missing_context"] == 1, value_key="adv_gemme_over_mpnn", seed=args.seed + 410
    )
    saprot_res = _contrast_summary(
        cs, val_sub, flag_fn=lambda r: r["pdb_missing_context"] == 1, value_key="adv_gemme_over_saprot", seed=args.seed + 411
    )
    esm3_res = _contrast_summary(
        cs, val_sub, flag_fn=lambda r: r["pdb_missing_context"] == 1, value_key="adv_gemme_over_esm3", seed=args.seed + 412
    )
    saprot_vs_if1_res = _contrast_summary(
        cs, val_sub, flag_fn=lambda r: r["pdb_missing_context"] == 1, value_key="adv_saprot_over_esmif1", seed=args.seed + 413
    )
    signed_res = _contrast_summary(
        cs, val_sub, flag_fn=lambda r: r["pdb_missing_context"] == 1, value_key="signed_esmif1_minus_gemme", seed=args.seed + 414
    )
    sign_inv_res = _contrast_summary(
        cs, val_sub, flag_fn=lambda r: r["pdb_missing_context"] == 1, value_key="flag_struct_sign_inversion", seed=args.seed + 415
    )
    blind_rate_res = _contrast_summary(
        cs, val_sub, flag_fn=lambda r: r["pdb_missing_context"] == 1, value_key="flag_msa_right_struct_blind", seed=args.seed + 416
    )

    # Disaggregated holo ligand vs oligomer interfaces
    holo_res = _contrast_summary(
        cs, val_sub, flag_fn=lambda r: r["pdb_holo_ligand"] == 1, value_key="adv_gemme_over_esmif1", seed=args.seed + 420
    )
    olig_res = _contrast_summary(
        cs, val_sub, flag_fn=lambda r: r["pdb_oligomer_interface"] == 1, value_key="adv_gemme_over_esmif1", seed=args.seed + 421
    )

    # Five sub-mechanisms + Benjamini-Hochberg FDR across sub-mechanisms
    submech_specs = (
        ("pdb_metal_shell", val_sub, lambda r: r["pdb_metal_shell"] == 1),
        ("pdb_cofactor_shell", val_sub, lambda r: r["pdb_cofactor_shell"] == 1),
        ("pdb_homo_interface", val_sub, lambda r: r["pdb_homo_interface"] == 1),
        ("pdb_hetero_interface", val_sub, lambda r: r["pdb_hetero_interface"] == 1),
        ("uniprot_disulfide", val_non_stab_all, lambda r: r["uniprot_disulfide"] == 1),
    )
    submech_results: dict[str, dict[str, Any]] = {}
    submech_pvals: list[float] = []
    for idx, (name, sub_rows, fn) in enumerate(submech_specs):
        res = _contrast_summary(
            cs,
            sub_rows,
            flag_fn=fn,
            value_key="adv_gemme_over_esmif1",
            seed=args.seed + 500 + idx,
            alternative="greater",
        )
        submech_results[name] = res
        submech_pvals.append(float(res["p_value"]) if res["p_value"] is not None else 1.0)

    bh_qvals, _ = benjamini_hochberg_fdr(submech_pvals, alpha=0.05)

    # Two-sided p-value for internal disulfide double dissociation
    disulfide_two_sided = _contrast_summary(
        cs,
        val_non_stab_all,
        flag_fn=lambda r: r["uniprot_disulfide"] == 1,
        value_key="adv_gemme_over_esmif1",
        seed=args.seed + 550,
        alternative="two-sided",
    )

    # Internal negative control: Stability validation assays
    stab_neg_res = _contrast_summary(
        cs,
        val_stab_pdb,
        flag_fn=lambda r: r["pdb_missing_context"] == 1,
        value_key="adv_gemme_over_esmif1",
        seed=args.seed + 560,
        alternative="greater",
    )

    # Paired Expression/Stability vs Activity/Binding/Fitness natural experiment on validation
    paired_metrics = _evaluate_paired_validation_tradeoffs(paired_path, cs, seed=args.seed)

    metrics: dict[str, Any] = {
        "val_cluster_mean_adv_gemme_over_esmif1": round(float(ctrl_ls.observed_value), 6),
        "val_cluster_median_adv_gemme_over_esmif1": round(float(ctrl_ls.details["median_cluster_delta"]), 6),
        "val_cluster_label_shuffle_p": round(float(ctrl_ls.p_value), 6),
        "val_cluster_ci95_low": round(float(ctrl_ls.details["ci95_low"]), 6),
        "val_cluster_ci95_high": round(float(ctrl_ls.details["ci95_high"]), 6),
        "val_n_clusters": int(len(common_clusters)),
        "val_n_assays": int(sum(int(c_if1[c]["n_assays"]) for c in common_clusters)),
        "val_n_pos_sites_matched": int(sum(int(c_if1[c]["n_pos_matched"]) for c in common_clusters)),
        "val_cluster_frac_positive": round(float(ctrl_ls.details["frac_positive_clusters"]), 6),
        "val_cluster_mean_adv_gemme_over_mpnn": mpnn_res["mean"],
        "val_mpnn_label_shuffle_p": mpnn_res["p_value"],
        "val_mpnn_n_clusters": mpnn_res["n_clusters"],
        "val_cluster_mean_adv_gemme_over_saprot": saprot_res["mean"],
        "val_saprot_label_shuffle_p": saprot_res["p_value"],
        "val_cluster_mean_adv_gemme_over_esm3": esm3_res["mean"],
        "val_esm3_label_shuffle_p": esm3_res["p_value"],
        "val_cluster_mean_adv_saprot_over_esmif1": saprot_vs_if1_res["mean"],
        "val_cluster_mean_signed_esmif1_minus_gemme": signed_res["mean"],
        "val_signed_esmif1_minus_gemme_p": signed_res["p_value"],
        "val_cluster_mean_sign_inversion_delta": sign_inv_res["mean"],
        "val_sign_inversion_p": sign_inv_res["p_value"],
        "val_cluster_mean_blind_rate_delta": blind_rate_res["mean"],
        "val_holo_ligand_adv_esmif1": holo_res["mean"],
        "val_holo_ligand_n_clusters": holo_res["n_clusters"],
        "val_holo_ligand_p": holo_res["p_value"],
        "val_oligomer_adv_esmif1": olig_res["mean"],
        "val_oligomer_n_clusters": olig_res["n_clusters"],
        "val_oligomer_p": olig_res["p_value"],
        "val_disulfide_double_dissociation_adv_esmif1": submech_results["uniprot_disulfide"]["mean"],
        "val_disulfide_double_dissociation_n_clusters": submech_results["uniprot_disulfide"]["n_clusters"],
        "val_disulfide_double_dissociation_two_sided_p": disulfide_two_sided["p_value"],
        "val_stability_neg_ctrl_adv_esmif1": stab_neg_res["mean"],
        "val_stability_neg_ctrl_n_clusters": stab_neg_res["n_clusters"],
        "val_stability_neg_ctrl_p": stab_neg_res["p_value"],
        "composition_null_r2_lift": round(float(ctrl_comp.details["r2_lift"]), 6),
        "composition_null_r2_comp": round(float(ctrl_comp.details["r2_composition_only"]), 6),
        "composition_null_r2_joint": round(float(ctrl_comp.details["r2_joint"]), 6),
        "composition_null_p": round(float(ctrl_comp.p_value), 6),
        "random_weights_p": round(float(ctrl_rw.p_value), 6),
        "random_weights_untrained_mean": round(float(ctrl_rw.null_value), 6),
        "random_weights_mean_lift": round(float(ctrl_rw.details["mean_lift"]), 6),
        "prior_baseline_brier_skill": round(float(ctrl_prior.observed_value), 6),
        "prior_baseline_mcc": round(float(ctrl_prior.details["mcc"]), 6),
        "prior_baseline_auprc_lift": round(float(ctrl_prior.details["auprc_lift_over_prevalence"]), 6),
        "exploration_n_sites": int(len(exp_sub)),
        "validation_n_sites": int(len(val_sub)),
    }
    metrics.update(paired_metrics)

    for idx, (name, _sub_rows, _fn) in enumerate(submech_specs):
        res = submech_results[name]
        metrics[f"val_submech_{name}_delta"] = res["mean"]
        metrics[f"val_submech_{name}_n_clusters"] = res["n_clusters"]
        metrics[f"val_submech_{name}_p"] = res["p_value"]
        metrics[f"val_submech_{name}_bh_q"] = round(float(bh_qvals[idx]), 6)

    claims: list[ClaimRecord] = []
    if args.write_governance:
        hypothesis = load_yaml_model(case_dir / "hypothesis.yaml", HypothesisContract)
        triggered: list[tuple[str, float, float, str]] = []
        for criterion in hypothesis.falsification_criteria:
            obs = float(metrics[criterion.metric])
            if criterion.is_falsified(obs):
                triggered.append(
                    (
                        f"{criterion.metric} {criterion.operator.value} {criterion.threshold}",
                        obs,
                        float(criterion.threshold),
                        criterion.rationale,
                    )
                )

        rej_path = out_dir / "rejected_hypotheses.yaml"
        if triggered:
            rej_registry = RejectedHypothesesRegistry(
                rejected_hypotheses=[
                    RejectedHypothesisEntry(
                        case_study_id=CASE_STUDY_ID,
                        hypothesis_id=HYPOTHESIS_ID,
                        falsified_by_criterion=crit_str,
                        observed_value=obs,
                        threshold=thresh,
                        recorded_at="2026-12-20",
                        summary=f"Falsified on held-out validation superfamilies ({crit_str}; observed={obs:.6f}). {rationale}",
                    )
                    for crit_str, obs, thresh, rationale in triggered
                ]
            )
            out_dir.mkdir(parents=True, exist_ok=True)
            rej_path.write_text(
                yaml.safe_dump(rej_registry.model_dump(mode="json"), sort_keys=False),
                encoding="utf-8",
            )
            claims = []
        else:
            if rej_path.is_file():
                rej_path.unlink()
            claims = [
                ClaimRecord(
                    claim_id="c01_primary_esmif1_blindness",
                    claim_type=ClaimType.CORRELATIONAL,
                    statement=(
                        "On held-out homology-disjoint validation superfamilies, RSA-matched "
                        "within-protein GEMME accuracy advantage over apo-monomer ESM-IF1 is "
                        "elevated at experimental PDB missing holo/oligomer context sites."
                    ),
                    metric_key="val_cluster_mean_adv_gemme_over_esmif1",
                    reported_value=float(metrics["val_cluster_mean_adv_gemme_over_esmif1"]),
                    tolerance=1e-6,
                    supporting_artifact="metrics.json",
                ),
                ClaimRecord(
                    claim_id="c02_mpnn_replication",
                    claim_type=ClaimType.CORRELATIONAL,
                    statement=(
                        "Independent apo-monomer 3D inverse-folding architecture ProteinMPNN "
                        "replicates the accuracy disadvantage relative to GEMME at missing "
                        "experimental holo/oligomer context sites on held-out clusters."
                    ),
                    metric_key="val_cluster_mean_adv_gemme_over_mpnn",
                    reported_value=float(metrics["val_cluster_mean_adv_gemme_over_mpnn"]),
                    tolerance=1e-6,
                    supporting_artifact="metrics.json",
                ),
                ClaimRecord(
                    claim_id="c03_composition_confounder_lift",
                    claim_type=ClaimType.CORRELATIONAL,
                    statement=(
                        "Experimental missing-context annotations provide incremental predictive "
                        "R^2 for GEMME-over-ESM-IF1 advantage beyond amino acid composition, "
                        "monomer geometry, sequence length, MSA depth, taxon, and assay type."
                    ),
                    metric_key="composition_null_r2_lift",
                    reported_value=float(metrics["composition_null_r2_lift"]),
                    tolerance=1e-6,
                    supporting_artifact="metrics.json",
                ),
            ]

    cs.write_case_outputs(
        out_dir=out_dir,
        case_study_id=CASE_STUDY_ID,
        hypothesis_id=HYPOTHESIS_ID,
        seed=args.seed,
        metrics=metrics,
        controls=controls,
        data_provenance=_load_provenance(repo_root),
        claims=claims,
        reproduce_command=["{python}", "run_experiment.py", "--out", "{out_dir}", "--seed", "{seed}"],
        write_governance_files=args.write_governance,
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
