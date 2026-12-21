#!/usr/bin/env python3
"""Build stratified, homology-disjoint ClinVar DNA cohorts for Campaign 03.

Preserves the exact Campaign 1/2 `split` (`exploration` vs `validation`) and
`gene_homology_cluster` assignments (verified disjoint with zero overlap).
Extracts sense-strand-oriented GRCh38 DNA windows from `hg38.2bit` and computes
exact local sequence confounders (GC, CpG O/E, dinucleotides, upstream PPT
pyrimidine fraction, YUNAY branchpoint motif).

Produces:
  - `data/processed/campaign03/c3_cohort_manifest.csv.gz` (metadata + flags)
  - `data/processed/campaign03/c3_cohort_seqs.csv.gz` (ref/alt sense-strand DNA)
  - `data/processed/campaign03/c3_cohort_summary.json` (counts & split checks)
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

SCRIPT_DIR = Path(__file__).resolve().parent
REPO_ROOT = SCRIPT_DIR.parents[1]
sys.path.insert(0, str(SCRIPT_DIR))

from twobit_reader import TwoBitReader, revcomp  # noqa: E402

from bioai_interp.controls import verify_homology_disjoint_split  # noqa: E402

_BRANCHPOINT_RE = re.compile(r"[CT].[AC].[CT]")  # canonical YUNAY (allowing N/any U=T)
_YUNAY_RE = re.compile(r"[CT]T[AC][CT]")  # relaxed YTNAR? Use strict Y[ACGT]A[CT]
_STRICT_YUNAY_RE = re.compile(r"[CT]T[AG]A[CT]")


def compute_seq_confounders(sense_ref: str, center: int) -> dict[str, Any]:
    """Compute exact GRCh38 sense-strand sequence confounders for composition_null."""
    s_full = sense_ref.upper()
    s_loc = s_full[max(0, center - 50) : min(len(s_full), center + 51)]

    def _gc(s: str) -> float:
        denom = max(1, len(s) - s.count("N"))
        return float((s.count("G") + s.count("C")) / denom)

    def _cpg_oe(s: str) -> float:
        n = max(1, len(s))
        c_f = s.count("C") / n
        g_f = s.count("G") / n
        cg_f = s.count("CG") / max(1, n - 1)
        denom = c_f * g_f
        return float(cg_f / denom) if denom > 1e-6 else 0.0

    # Upstream polypyrimidine tract ([-40..-5] relative to variant center)
    up_ppt = s_full[max(0, center - 40) : max(0, center - 5)]
    ppt_y = float((up_ppt.count("C") + up_ppt.count("T")) / max(1, len(up_ppt)))
    # Upstream canonical branchpoint YUNAY (strict YTNAY) in [-45..-15]
    up_bp = s_full[max(0, center - 45) : max(0, center - 15)]
    has_bp_ytnay = int(bool(_STRICT_YUNAY_RE.search(up_bp)))
    # Downstream GT donor-like dinucleotide within [+1..+6] and upstream AG within [-6..-1]
    down_6 = s_full[center + 1 : center + 7]
    up_6 = s_full[max(0, center - 6) : center]

    # Full-window base freqs (A, C, G, T) for composition control
    n_tot = max(1, len(s_full))
    return {
        "gc_full": round(_gc(s_full), 5),
        "gc_local50": round(_gc(s_loc), 5),
        "cpg_oe_full": round(_cpg_oe(s_full), 5),
        "cpg_oe_local50": round(_cpg_oe(s_loc), 5),
        "freq_a_full": round(s_full.count("A") / n_tot, 5),
        "freq_c_full": round(s_full.count("C") / n_tot, 5),
        "freq_g_full": round(s_full.count("G") / n_tot, 5),
        "freq_t_full": round(s_full.count("T") / n_tot, 5),
        "upstream_ppt_y_frac": round(ppt_y, 5),
        "upstream_has_ytnay_bp": has_bp_ytnay,
        "has_gt_down6": int("GT" in down_6),
        "has_ag_up6": int("AG" in up_6),
        "sense_ref_center_nt": s_full[center],
    }


def _round_robin_genes(df: pd.DataFrame, max_n: int, rng: np.random.Generator, per_gene_cap: int = 3) -> pd.Index:
    """Select up to max_n rows spreading evenly across genes & homology clusters."""
    if len(df) <= max_n:
        return df.index
    # Shuffle deterministically within each gene, then round-robin across shuffled genes
    genes = sorted(df["gene_name"].unique())
    rng.shuffle(genes)
    buckets: list[list[Any]] = []
    grouped = df.groupby("gene_name", sort=False).indices
    for g in genes:
        idxs = df.index.to_numpy()[grouped[g]].copy()
        rng.shuffle(idxs)
        buckets.append(idxs[:per_gene_cap].tolist())
    chosen: list[Any] = []
    depth = 0
    while len(chosen) < max_n and depth < per_gene_cap:
        for b in buckets:
            if depth < len(b):
                chosen.append(b[depth])
                if len(chosen) >= max_n:
                    break
        depth += 1
    return pd.Index(chosen)


def _select_stratified_split(
    df_sp: pd.DataFrame,
    *,
    is_val: bool,
    rng: np.random.Generator,
) -> tuple[set[Any], set[Any], set[Any]]:
    """Return (idx_1b, idx_7b, idx_causal) sets for one split (strictly isolated)."""
    is_canon = df_sp["dist_to_splice_bp"] <= 3
    is_deep = df_sp["dist_to_splice_bp"] > 10
    is_c5 = is_deep & (df_sp["max_5ss_alt"] >= 6.0) & (df_sp["delta_maxent5"] >= 2.0)
    is_c3 = is_deep & (df_sp["max_3ss_alt"] >= 6.0) & (df_sp["delta_maxent3"] >= 2.0)
    is_miss_plain = is_deep & (~is_c5) & (~is_c3) & df_sp["gnomad_loeuf"].notna()

    canon_df = df_sp[is_canon]
    c5_df = df_sp[is_c5]
    c3_df = df_sp[is_c3]
    mp_ben = df_sp[is_miss_plain & (df_sp["label"] == 0)]
    mp_pat = df_sp[is_miss_plain & (df_sp["label"] == 1)]

    # Canonical splice donor vs acceptor balance
    is_donor = canon_df["dist_to_donor_bp"] <= canon_df["dist_to_acceptor_bp"]
    canon_d_pat = _round_robin_genes(canon_df[is_donor & (canon_df["label"] == 1)], 140 if is_val else 70, rng, 2)
    canon_a_pat = _round_robin_genes(canon_df[(~is_donor) & (canon_df["label"] == 1)], 140 if is_val else 70, rng, 2)
    canon_ben = _round_robin_genes(canon_df[canon_df["label"] == 0], 120 if is_val else 60, rng, 2)
    canon_1b = canon_d_pat.union(canon_a_pat).union(canon_ben)

    # Cohort 1B (~1,000 exp + ~2,200 val)
    c5_1b = c5_df.index  # ALL deep cryptic 5' donors
    c3_1b = c3_df.index  # ALL deep cryptic 3' acceptors
    mp_ben_1b = _round_robin_genes(mp_ben, 640 if is_val else 320, rng, 3)
    mp_pat_1b = _round_robin_genes(mp_pat, 640 if is_val else 320, rng, 3)
    idx_1b = set(canon_1b.union(c5_1b).union(c3_1b).union(mp_ben_1b).union(mp_pat_1b))

    # Cohort 7B nested inside 1B (~550 exp + ~1,050 val)
    c_d_7b = _round_robin_genes(df_sp.loc[canon_d_pat], 65 if is_val else 35, rng, 2)
    c_a_7b = _round_robin_genes(df_sp.loc[canon_a_pat], 65 if is_val else 35, rng, 2)
    c_b_7b = _round_robin_genes(df_sp.loc[canon_ben], 50 if is_val else 30, rng, 2)
    c5_7b = _round_robin_genes(c5_df, 180 if is_val else len(c5_df), rng, 3)
    c3_7b = _round_robin_genes(c3_df, 180 if is_val else len(c3_df), rng, 3)
    mp_ben_7b = _round_robin_genes(df_sp.loc[mp_ben_1b], 260 if is_val else 145, rng, 2)
    mp_pat_7b = _round_robin_genes(df_sp.loc[mp_pat_1b], 260 if is_val else 145, rng, 2)
    idx_7b = set(c_d_7b.union(c_a_7b).union(c_b_7b).union(c5_7b).union(c3_7b).union(mp_ben_7b).union(mp_pat_7b))

    # Cohort causal nested inside 7B (460 val + 120 exp)
    if is_val:
        ca_d = _round_robin_genes(df_sp.loc[c_d_7b], 50, rng, 2)
        ca_a = _round_robin_genes(df_sp.loc[c_a_7b], 50, rng, 2)
        ca_mp = _round_robin_genes(df_sp.loc[mp_pat_7b], 100, rng, 2)
        ca_c5 = _round_robin_genes(df_sp.loc[c5_7b], 80, rng, 2)
        ca_c3 = _round_robin_genes(df_sp.loc[c3_7b], 60, rng, 2)
        ben_pool = df_sp.loc[mp_ben_7b]
        ca_b_lo = _round_robin_genes(ben_pool[ben_pool["gnomad_loeuf"] <= 0.35], 60, rng, 3)
        ca_b_hi = _round_robin_genes(ben_pool[ben_pool["gnomad_loeuf"] >= 1.0], 60, rng, 2)
        # If fewer than 60 constrained benign genes available in 7B pool, widen from 1B pool and add to idx_7b
        if len(ca_b_lo) < 60:
            ca_b_lo = _round_robin_genes(mp_ben[mp_ben["gnomad_loeuf"] <= 0.35], 60, rng, 3)
            idx_1b.update(ca_b_lo.tolist())
            idx_7b.update(ca_b_lo.tolist())
        if len(ca_b_hi) < 60:
            ca_b_hi = _round_robin_genes(mp_ben[mp_ben["gnomad_loeuf"] >= 1.0], 60, rng, 2)
            idx_1b.update(ca_b_hi.tolist())
            idx_7b.update(ca_b_hi.tolist())
        idx_causal = set(ca_d.union(ca_a).union(ca_mp).union(ca_c5).union(ca_c3).union(ca_b_lo).union(ca_b_hi))
    else:
        ca_d = _round_robin_genes(df_sp.loc[c_d_7b], 15, rng, 2)
        ca_a = _round_robin_genes(df_sp.loc[c_a_7b], 15, rng, 2)
        ca_mp = _round_robin_genes(df_sp.loc[mp_pat_7b], 30, rng, 2)
        ca_c5 = _round_robin_genes(df_sp.loc[c5_7b], 20, rng, 2)
        ca_c3 = _round_robin_genes(df_sp.loc[c3_7b], 15, rng, 2)
        ben_pool = df_sp.loc[mp_ben_7b]
        ca_b_lo = _round_robin_genes(ben_pool[ben_pool["gnomad_loeuf"] <= 0.35], 12, rng, 3)
        ca_b_hi = _round_robin_genes(ben_pool[ben_pool["gnomad_loeuf"] >= 1.0], 13, rng, 2)
        if len(ca_b_lo) < 12:
            ca_b_lo = _round_robin_genes(mp_ben[mp_ben["gnomad_loeuf"] <= 0.35], 12, rng, 3)
            idx_1b.update(ca_b_lo.tolist())
            idx_7b.update(ca_b_lo.tolist())
        idx_causal = set(ca_d.union(ca_a).union(ca_mp).union(ca_c5).union(ca_c3).union(ca_b_lo).union(ca_b_hi))

    return idx_1b, idx_7b, idx_causal


def main() -> int:
    parser = argparse.ArgumentParser(description="Build Campaign 03 ClinVar DNA cohorts.")
    parser.add_argument("--window-len", type=int, default=1024, help="Sense-strand DNA window length (even).")
    parser.add_argument("--seed", type=int, default=202607)
    args = parser.parse_args()

    win_len = int(args.window_len)
    if win_len % 2 != 0:
        raise ValueError("window_len must be even")
    center = win_len // 2
    rng = np.random.default_rng(args.seed)

    clinvar_csv = REPO_ROOT / "data" / "processed" / "campaign02" / "clinvar_c2_features.csv.gz"
    twobit_path = REPO_ROOT / "data" / "raw" / "campaign03" / "genome" / "hg38.2bit"
    out_dir = REPO_ROOT / "data" / "processed" / "campaign03"
    out_dir.mkdir(parents=True, exist_ok=True)

    df = pd.read_csv(clinvar_csv, low_memory=False)
    df = df[df["strand"].isin(["+", "-"]) & df["genomic_pos"].notna() & df["chrom"].notna()].copy()
    df["chrom"] = df["chrom"].astype(str).apply(lambda c: c if c.startswith("chr") else "chr" + c)

    # Select strictly inside each split independently
    exp_1b, exp_7b, exp_ca = _select_stratified_split(df[df["split"] == "exploration"], is_val=False, rng=rng)
    val_1b, val_7b, val_ca = _select_stratified_split(df[df["split"] == "validation"], is_val=True, rng=rng)

    all_1b = sorted(exp_1b | val_1b)
    all_7b = exp_7b | val_7b
    all_ca = exp_ca | val_ca
    assert all_7b.issubset(set(all_1b)) and all_ca.issubset(all_7b)

    sub = df.loc[all_1b].copy().reset_index(drop=True)
    orig_idxs = all_1b
    sub["in_cohort_1b"] = 1
    sub["in_cohort_7b"] = [int(i in all_7b) for i in orig_idxs]
    sub["in_cohort_causal"] = [int(i in all_ca) for i in orig_idxs]

    # Verify homology-disjoint split across all three nested cohorts
    for col in ("in_cohort_1b", "in_cohort_7b", "in_cohort_causal"):
        m = sub[sub[col] == 1]
        exp_c = m.loc[m["split"] == "exploration", "gene_homology_cluster"].tolist()
        val_c = m.loc[m["split"] == "validation", "gene_homology_cluster"].tolist()
        res = verify_homology_disjoint_split({"exploration": exp_c, "validation": val_c})
        if not res.passed:
            raise RuntimeError(f"Homology split leakage detected in {col}: {res.details}")

    # Assign clean mutually exclusive variant_category labels
    is_canon = sub["dist_to_splice_bp"] <= 3
    is_donor = sub["dist_to_donor_bp"] <= sub["dist_to_acceptor_bp"]
    is_deep = sub["dist_to_splice_bp"] > 10
    is_c5 = is_deep & (sub["max_5ss_alt"] >= 6.0) & (sub["delta_maxent5"] >= 2.0)
    is_c3 = is_deep & (sub["max_3ss_alt"] >= 6.0) & (sub["delta_maxent3"] >= 2.0)
    cats = []
    for i in range(len(sub)):
        if is_canon.iat[i]:
            if sub["label"].iat[i] == 1:
                cats.append("canon_5ss_pat" if is_donor.iat[i] else "canon_3ss_pat")
            else:
                cats.append("canon_splice_ben")
        elif is_c5.iat[i] and is_c3.iat[i]:
            cats.append("deep_cryptic_both")
        elif is_c5.iat[i]:
            cats.append("deep_cryptic_5ss")
        elif is_c3.iat[i]:
            cats.append("deep_cryptic_3ss")
        else:
            cats.append("deep_missense_pat" if sub["label"].iat[i] == 1 else "deep_missense_ben")
    sub["c3_category"] = cats

    # Extract sense-oriented DNA windows and exact sequence confounders from hg38.2bit
    ref_seqs, alt_seqs = [], []
    conf_rows = []
    n_ref_ok = 0
    keep_mask = []
    with TwoBitReader(twobit_path) as tb:
        avail = set(tb.chroms)
        for row in sub.itertuples(index=False):
            chrom = str(row.chrom)
            if chrom not in avail:
                keep_mask.append(False)
                continue
            pos0 = int(row.genomic_pos) - 1
            raw_ref = tb.fetch_padded(chrom, pos0 - center, pos0 + center, pad_char="N")
            genomic_ref = raw_ref[center]
            if genomic_ref != str(row.ref_nt).upper() or raw_ref.count("N") > 20:
                keep_mask.append(False)
                continue
            n_ref_ok += 1
            raw_alt = raw_ref[:center] + str(row.alt_nt).upper() + raw_ref[center + 1 :]
            if str(row.strand) == "+":
                s_ref, s_alt = raw_ref, raw_alt
                # On + strand, genomic window index center matches variant center
                eff_center = center
            else:
                # Reverse complement puts original position `center` at `win_len - 1 - center = center - 1`
                s_ref, s_alt = revcomp(raw_ref), revcomp(raw_alt)
                eff_center = win_len - 1 - center
                # Sanity check: ensure alt differs from ref ONLY at eff_center
                assert s_ref[eff_center] != s_alt[eff_center]
            conf = compute_seq_confounders(s_ref, eff_center)
            conf["sense_center_idx"] = int(eff_center)
            ref_seqs.append(s_ref)
            alt_seqs.append(s_alt)
            conf_rows.append(conf)
            keep_mask.append(True)

    sub = sub.loc[keep_mask].copy().reset_index(drop=True)
    conf_df = pd.DataFrame(conf_rows)
    sub = pd.concat([sub, conf_df], axis=1)
    sub["c3_idx"] = np.arange(len(sub), dtype=np.int32)
    sub["window_len"] = win_len

    # Save manifest and sequences
    manifest_cols = [
        "c3_idx", "variant_id", "VariationID", "gene_name", "gene_homology_cluster", "split",
        "c3_category", "in_cohort_1b", "in_cohort_7b", "in_cohort_causal", "window_len", "sense_center_idx",
        "chrom", "genomic_pos", "ref_nt", "alt_nt", "strand", "label", "consequence", "consequence_group",
        "stars", "evo2_mean_probe", "pct_evo2", "pct_protein_unsup_mean", "dna_minus_protein_pct",
        "dist_to_splice_bp", "dist_to_donor_bp", "dist_to_acceptor_bp", "exon_len_bp", "n_exons",
        "gnomad_loeuf", "gnomad_pli", "gnomad_mis_z", "gnomad_mis_oe", "clingen_hi_score",
        "max_5ss_ref", "max_5ss_alt", "delta_maxent5", "max_3ss_ref", "max_3ss_alt", "delta_maxent3",
        "cryptic_5ss_create_ge5", "cryptic_3ss_create_ge5",
        "gc_full", "gc_local50", "cpg_oe_full", "cpg_oe_local50",
        "freq_a_full", "freq_c_full", "freq_g_full", "freq_t_full",
        "upstream_ppt_y_frac", "upstream_has_ytnay_bp", "has_gt_down6", "has_ag_up6", "sense_ref_center_nt",
        "blosum62", "grantham_dist", "is_transition", "gc_delta",
        "evo2_gene_mean_benign_loo", "evo2_minus_benign_loo",
    ]
    manifest_path = out_dir / "c3_cohort_manifest.csv.gz"
    sub[manifest_cols].to_csv(manifest_path, index=False, compression="gzip")

    seqs_df = pd.DataFrame({
        "c3_idx": sub["c3_idx"],
        "variant_id": sub["variant_id"],
        "split": sub["split"],
        "sense_center_idx": sub["sense_center_idx"],
        "ref_seq": ref_seqs,
        "alt_seq": alt_seqs,
    })
    seqs_path = out_dir / "c3_cohort_seqs.csv.gz"
    seqs_df.to_csv(seqs_path, index=False, compression="gzip")

    summary: dict[str, Any] = {
        "seed": args.seed,
        "window_len": win_len,
        "n_ref_verified": int(n_ref_ok),
        "n_dropped_mismatch_or_N": int(len(keep_mask) - n_ref_ok),
        "cohorts": {},
    }
    for col in ("in_cohort_1b", "in_cohort_7b", "in_cohort_causal"):
        m = sub[sub[col] == 1]
        summary["cohorts"][col] = {
            "total": int(len(m)),
            "by_split": {k: int(v) for k, v in m["split"].value_counts().to_dict().items()},
            "clusters_by_split": {
                k: int(m.loc[m["split"] == k, "gene_homology_cluster"].nunique())
                for k in ("exploration", "validation")
            },
            "genes_by_split": {
                k: int(m.loc[m["split"] == k, "gene_name"].nunique())
                for k in ("exploration", "validation")
            },
            "by_split_category": {
                sp: {k: int(v) for k, v in m.loc[m["split"] == sp, "c3_category"].value_counts().to_dict().items()}
                for sp in ("exploration", "validation")
            },
        }

    (out_dir / "c3_cohort_summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(summary, indent=2), flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
