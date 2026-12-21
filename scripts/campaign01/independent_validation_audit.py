#!/usr/bin/env python3
"""Independent adversarial validation audit for Campaign 01 (cs01-cs06).

Written completely independently of `scripts/campaign01/core_stats.py` and the
case-study runners to challenge:
  1. Homology-disjoint split integrity (ProteinGym & ClinVar, incl. 5-mer overlap).
  2. Candidate finding `cs03_idr_msa_collapse_vs_plm` via fresh seeds, 10-decile RSA
     matching, strict internal-IDR filtering, full WT-AA + geometry residualization,
     stratum-by-stratum checks (incl. EVE & exact raw MSA_Transformer_ensemble), and
     a variance/granularity audit of `composition_null`.
  3. Candidate finding `cs05_dna_vs_protein_exonic_splicing` via fresh seeds, ClinVar
     >=2-star filtering, exact within-gene pairing, conservative AA matching
     (BLOSUM62 >= 0), coding-strand 0 bp donor vs acceptor vs benign specificity,
     alternative disagreement thresholds, and validation-only rank normalization.
  4. Genuine falsification verification and biophysical deep-dives for `cs01`, `cs02`,
     `cs04`, and `cs06`.

Outputs: `case_studies/campaign01_splits/independent_validation_report.json`.
"""

from __future__ import annotations

import os

os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")

import io
import json
import zipfile
from collections import defaultdict
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from scipy import stats

FRESH_SEEDS = (999001, 314159)
AA_ALPHABET = "ARNDCQEGHILKMFPSTWYV"
NON_STAB_TYPES = {"Activity", "Binding", "OrganismalFitness"}
EXPR_STAB_TYPES = {"Expression", "Stability"}


def find_repo_root() -> Path:
    here = Path(__file__).resolve()
    for parent in [here.parent, *here.parents]:
        if (parent / "protocol" / "PROTOCOL.md").is_file():
            return parent
    raise RuntimeError("Could not locate repository root containing protocol/PROTOCOL.md")


def sign_flip_perm(
    vals: np.ndarray,
    *,
    seed: int,
    n_perm: int = 10000,
    alternative: str = "greater",
) -> dict[str, Any]:
    arr = np.asarray(vals, dtype=np.float64)
    arr = arr[np.isfinite(arr)]
    n = int(arr.size)
    if n == 0:
        return {"n": 0, "mean": None, "median": None, "frac_pos": None, "p_perm": None, "ci95": [None, None]}
    obs = float(np.mean(arr))
    rng = np.random.default_rng(seed)
    signs = rng.choice(np.array([-1.0, 1.0]), size=(n_perm, n))
    null_means = np.mean(signs * arr[None, :], axis=1)
    if alternative == "greater":
        k = int(np.sum(null_means >= obs))
    elif alternative == "less":
        k = int(np.sum(null_means <= obs))
    else:
        null_center = float(np.mean(null_means))
        k = int(np.sum(np.abs(null_means - null_center) >= abs(obs - null_center)))
    p_perm = float((1 + k) / (n_perm + 1))

    # Bootstrap 95% CI
    rng_b = np.random.default_rng(seed + 101)
    n_boot = 5000
    if n >= 2:
        b_idx = rng_b.integers(0, n, size=(n_boot, n))
        b_means = np.mean(arr[b_idx], axis=1)
        ci = [float(np.quantile(b_means, 0.025)), float(np.quantile(b_means, 0.975))]
        t_stat, t_p2 = stats.ttest_1samp(arr, 0.0)
        t_p = float(t_p2 / 2.0) if (alternative == "greater" and t_stat > 0) else (
            float(1.0 - t_p2 / 2.0) if alternative == "greater" else float(t_p2)
        )
        try:
            w_res = stats.wilcoxon(arr, alternative=alternative)
            w_p = float(w_res.pvalue)
        except ValueError:
            w_p = float("nan")
    else:
        ci = [obs, obs]
        t_p = float("nan")
        w_p = float("nan")

    return {
        "n": n,
        "mean": round(obs, 6),
        "median": round(float(np.median(arr)), 6),
        "frac_pos": round(float(np.mean(arr > 0.0)), 6),
        "p_perm": round(p_perm, 6),
        "ci95": [round(ci[0], 6), round(ci[1], 6)],
        "p_ttest": round(t_p, 6) if np.isfinite(t_p) else None,
        "p_wilcoxon": round(w_p, 6) if np.isfinite(w_p) else None,
    }


def rsa_matched_cluster_deltas(
    df: pd.DataFrame,
    *,
    flag_col: str | np.ndarray,
    value_col: str,
    rsa_edges: tuple[float, ...] | None = (0.0, 0.05, 0.20, 0.50, 1.01),
    per_assay_quantiles: int | None = None,
    min_pos_sites: int = 2,
    min_ctrl_sites: int = 5,
    min_ctrl_per_bin: int = 2,
) -> tuple[dict[str, dict[str, Any]], pd.DataFrame]:
    """Independent pandas/numpy implementation of within-assay RSA-matched cluster contrasts."""
    work = df.copy()
    if isinstance(flag_col, str):
        work["_flag"] = work[flag_col].astype(bool).to_numpy()
    else:
        work["_flag"] = np.asarray(flag_col, dtype=bool)
    work = work[np.isfinite(work[value_col]) & np.isfinite(work["af2_rsa"])].copy()

    assay_records: list[dict[str, Any]] = []
    for (cid, dms_id), grp in work.groupby(["homology_cluster", "DMS_id"], sort=True):
        flags = grp["_flag"].to_numpy()
        n_pos = int(flags.sum())
        n_ctrl = int((~flags).sum())
        if n_pos < min_pos_sites or n_ctrl < min_ctrl_sites:
            continue
        rsas = grp["af2_rsa"].to_numpy(dtype=np.float64)
        vals = grp[value_col].to_numpy(dtype=np.float64)

        if per_assay_quantiles is not None:
            q_edges = np.quantile(rsas, np.linspace(0.0, 1.0, per_assay_quantiles + 1))
            q_edges[0] -= 1e-9
            q_edges[-1] += 1e-9
            bins = np.searchsorted(q_edges[1:-1], rsas, side="right")
        else:
            assert rsa_edges is not None
            edges_arr = np.asarray(rsa_edges, dtype=np.float64)
            # Match [edge[i], edge[i+1]) with last bin inclusive on right
            bins = np.clip(np.searchsorted(edges_arr, rsas, side="right") - 1, 0, len(edges_arr) - 2)

        diffs, pmeans, cmeans, weights = [], [], [], []
        for b in np.unique(bins):
            bm = bins == b
            pvals = vals[bm & flags]
            cvals = vals[bm & (~flags)]
            if pvals.size >= 1 and cvals.size >= min_ctrl_per_bin:
                pm = float(np.mean(pvals))
                cm = float(np.mean(cvals))
                diffs.append(pm - cm)
                pmeans.append(pm)
                cmeans.append(cm)
                weights.append(int(pvals.size))
        if not diffs:
            continue
        w = np.asarray(weights, dtype=np.float64)
        wsum = float(np.sum(w))
        assay_records.append(
            {
                "homology_cluster": cid,
                "DMS_id": dms_id,
                "UniProt_ID": str(grp["UniProt_ID"].iloc[0]),
                "taxon": str(grp["taxon"].iloc[0]),
                "coarse_selection_type": str(grp["coarse_selection_type"].iloc[0]),
                "delta": float(np.sum(np.asarray(diffs) * w) / wsum),
                "pos_mean": float(np.sum(np.asarray(pmeans) * w) / wsum),
                "ctrl_mean": float(np.sum(np.asarray(cmeans) * w) / wsum),
                "n_pos_matched": int(wsum),
                "n_pos_total": n_pos,
                "n_ctrl_total": n_ctrl,
            }
        )

    assay_df = pd.DataFrame(assay_records)
    out: dict[str, dict[str, Any]] = {}
    if len(assay_df) > 0:
        for cid, cgrp in assay_df.groupby("homology_cluster", sort=True):
            out[str(cid)] = {
                "delta": float(cgrp["delta"].mean()),
                "pos_mean": float(cgrp["pos_mean"].mean()),
                "ctrl_mean": float(cgrp["ctrl_mean"].mean()),
                "n_assays": int(len(cgrp)),
                "n_pos_matched": int(cgrp["n_pos_matched"].sum()),
            }
    return out, assay_df


def summarize_contrast(
    df: pd.DataFrame,
    *,
    flag_col: str | np.ndarray,
    value_col: str,
    rsa_edges: tuple[float, ...] | None = (0.0, 0.05, 0.20, 0.50, 1.01),
    per_assay_quantiles: int | None = None,
    seeds: tuple[int, ...] = FRESH_SEEDS,
    alternative: str = "greater",
) -> dict[str, Any]:
    cl_map, assay_df = rsa_matched_cluster_deltas(
        df,
        flag_col=flag_col,
        value_col=value_col,
        rsa_edges=rsa_edges,
        per_assay_quantiles=per_assay_quantiles,
    )
    if not cl_map:
        return {"n_clusters": 0, "n_assays": 0, "n_pos_matched": 0, "mean": None}
    vals = np.array([cl_map[c]["delta"] for c in sorted(cl_map.keys())], dtype=np.float64)
    res0 = sign_flip_perm(vals, seed=seeds[0], alternative=alternative)
    out: dict[str, Any] = {
        "n_clusters": len(cl_map),
        "n_assays": int(len(assay_df)),
        "n_pos_matched": int(assay_df["n_pos_matched"].sum()),
        "mean": res0["mean"],
        "median": res0["median"],
        "frac_pos": res0["frac_pos"],
        "p_ttest": res0["p_ttest"],
        "p_wilcoxon": res0["p_wilcoxon"],
        f"seed_{seeds[0]}": {"p_perm": res0["p_perm"], "ci95": res0["ci95"]},
    }
    for s in seeds[1:]:
        rs = sign_flip_perm(vals, seed=s, alternative=alternative)
        out[f"seed_{s}"] = {"p_perm": rs["p_perm"], "ci95": rs["ci95"]}
    return out


def ridge_r2_lift_audit(
    X_comp_tr: np.ndarray,
    X_repr_tr: np.ndarray,
    y_tr: np.ndarray,
    X_comp_ev: np.ndarray,
    X_repr_ev: np.ndarray,
    y_ev: np.ndarray,
    *,
    ridge_alpha: float = 20.0,
    n_perm: int = 1000,
    seed: int = 999001,
) -> dict[str, Any]:
    """Independent closed-form standardized ridge R^2 lift + permutation test."""
    def _std(tr: np.ndarray, ev: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        mu = tr.mean(axis=0, keepdims=True)
        sd = tr.std(axis=0, keepdims=True)
        sd = np.where(sd < 1e-8, 1.0, sd)
        return (tr - mu) / sd, (ev - mu) / sd

    def _fit_pred(Xtr: np.ndarray, ytr: np.ndarray, Xev: np.ndarray) -> np.ndarray:
        ym = float(np.mean(ytr))
        p = Xtr.shape[1]
        A = Xtr.T @ Xtr + float(ridge_alpha) * np.eye(p, dtype=np.float64)
        b = Xtr.T @ (ytr - ym)
        w = np.linalg.solve(A, b)
        return Xev @ w + ym

    def _r2(yt: np.ndarray, yp: np.ndarray) -> float:
        ss_tot = float(np.sum((yt - np.mean(yt)) ** 2))
        if ss_tot <= 0.0:
            return 0.0
        return float(1.0 - np.sum((yt - yp) ** 2) / ss_tot)

    C_tr, C_ev = _std(X_comp_tr, X_comp_ev)
    R_tr, R_ev = _std(X_repr_tr, X_repr_ev)
    r2_comp = _r2(y_ev, _fit_pred(C_tr, y_tr, C_ev))
    r2_joint = _r2(y_ev, _fit_pred(np.hstack([C_tr, R_tr]), y_tr, np.hstack([C_ev, R_ev])))
    lift = r2_joint - r2_comp

    rng = np.random.default_rng(seed)
    null_lifts = np.empty(n_perm, dtype=np.float64)
    for b in range(n_perm):
        p_tr = rng.permutation(len(R_tr))
        p_ev = rng.permutation(len(R_ev))
        r2_p = _r2(y_ev, _fit_pred(np.hstack([C_tr, R_tr[p_tr]]), y_tr, np.hstack([C_ev, R_ev[p_ev]])))
        null_lifts[b] = r2_p - r2_comp
    p_val = float((1 + int(np.sum(null_lifts >= lift))) / (n_perm + 1))
    return {
        "n_train": int(len(y_tr)),
        "n_eval": int(len(y_ev)),
        "r2_comp": round(r2_comp, 6),
        "r2_joint": round(r2_joint, 6),
        "r2_lift": round(lift, 6),
        "null_mean_lift": round(float(np.mean(null_lifts)), 6),
        "p_perm": round(p_val, 6),
    }


# =============================================================================
# 1. INDEPENDENT HOMOLOGY-LEAKAGE AUDIT
# =============================================================================


def audit_homology_leakage(repo_root: Path) -> dict[str, Any]:
    dms_ref = pd.read_csv(repo_root / "data/raw/proteingym_v1.3/DMS_substitutions.csv")
    pg_split = pd.read_csv(repo_root / "case_studies/campaign01_splits/proteingym_homology_split.csv")
    pg_sites = pd.read_csv(
        repo_root / "data/processed/campaign01/proteingym_site_table.csv.gz",
        usecols=["DMS_id", "UniProt_ID", "homology_cluster", "split"],
    )
    cv = pd.read_csv(
        repo_root / "data/processed/campaign01/clinvar_dna_vs_protein.csv.gz",
        usecols=[
            "gene_name",
            "protein_id",
            "gene_homology_cluster",
            "full_gene_mean_fold",
            "split",
            "VariationID",
            "vcf_key",
        ],
    )

    # ProteinGym checks
    merged = dms_ref[["DMS_id", "UniProt_ID", "target_seq", "seq_len"]].merge(
        pg_split, on=["DMS_id", "UniProt_ID"], how="outer", indicator=True
    )
    pg_exp = merged[merged["split"] == "exploration"]
    pg_val = merged[merged["split"] == "validation"]

    def _nonempty_set(series: pd.Series) -> set[str]:
        return {str(x).strip() for x in series.dropna() if str(x).strip() != ""}

    def _split_semicolon(series: pd.Series) -> set[str]:
        out: set[str] = set()
        for val in series.dropna():
            for tok in str(val).split(";"):
                t = tok.strip()
                if t:
                    out.add(t)
        return out

    pg_uniprot_overlap = sorted(_nonempty_set(pg_exp["UniProt_ID"]) & _nonempty_set(pg_val["UniProt_ID"]))
    pg_cluster_overlap = sorted(_nonempty_set(pg_exp["homology_cluster"]) & _nonempty_set(pg_val["homology_cluster"]))
    pg_uniref50_overlap = sorted(_nonempty_set(pg_exp["uniref50_id"]) & _nonempty_set(pg_val["uniref50_id"]))
    pg_pfam_overlap = sorted(_split_semicolon(pg_exp["pfam_ids"]) & _split_semicolon(pg_val["pfam_ids"]))

    # Site-table split consistency check
    site_assays = pg_sites.drop_duplicates(["DMS_id", "UniProt_ID", "homology_cluster", "split"])
    site_exp_cl = set(site_assays[site_assays["split"] == "exploration"]["homology_cluster"])
    site_val_cl = set(site_assays[site_assays["split"] == "validation"]["homology_cluster"])
    site_exp_u = set(site_assays[site_assays["split"] == "exploration"]["UniProt_ID"])
    site_val_u = set(site_assays[site_assays["split"] == "validation"]["UniProt_ID"])

    # Independent 5-mer overlap across ALL exploration vs validation target_seq pairs
    def _kmers(seq: str, k: int = 5) -> set[str]:
        s = str(seq).upper().strip()
        if len(s) < k:
            return {s}
        return {s[i : i + k] for i in range(len(s) - k + 1)}

    exp_seqs = [
        (r.DMS_id, r.UniProt_ID, r.homology_cluster, _kmers(r.target_seq, 5), len(str(r.target_seq)))
        for r in pg_exp[["DMS_id", "UniProt_ID", "homology_cluster", "target_seq"]].drop_duplicates().itertuples()
    ]
    val_seqs = [
        (r.DMS_id, r.UniProt_ID, r.homology_cluster, _kmers(r.target_seq, 5), len(str(r.target_seq)))
        for r in pg_val[["DMS_id", "UniProt_ID", "homology_cluster", "target_seq"]].drop_duplicates().itertuples()
    ]

    max_ov = -1.0
    max_jac = -1.0
    flagged_pairs: list[dict[str, Any]] = []
    top_pairs: list[dict[str, Any]] = []
    for e_dms, e_u, e_cl, e_k, e_len in exp_seqs:
        for v_dms, v_u, v_cl, v_k, v_len in val_seqs:
            inter = len(e_k & v_k)
            if inter == 0:
                continue
            ov = inter / float(min(len(e_k), len(v_k)))
            jac = inter / float(len(e_k | v_k))
            if ov > max_ov:
                max_ov = ov
            if jac > max_jac:
                max_jac = jac
            rec = {
                "exp_DMS_id": e_dms,
                "exp_UniProt_ID": e_u,
                "exp_cluster": e_cl,
                "exp_len": e_len,
                "val_DMS_id": v_dms,
                "val_UniProt_ID": v_u,
                "val_cluster": v_cl,
                "val_len": v_len,
                "shared_5mers": inter,
                "overlap_coeff": round(ov, 6),
                "jaccard": round(jac, 6),
            }
            if ov >= 0.15 or jac >= 0.15:
                flagged_pairs.append(rec)
            top_pairs.append(rec)

    top_pairs.sort(key=lambda d: (-d["overlap_coeff"], -d["jaccard"]))

    # ClinVar checks
    cv_exp = cv[cv["split"] == "exploration"]
    cv_val = cv[cv["split"] == "validation"]
    cv_gene_overlap = sorted(_nonempty_set(cv_exp["gene_name"]) & _nonempty_set(cv_val["gene_name"]))
    cv_prot_overlap = sorted(_nonempty_set(cv_exp["protein_id"]) & _nonempty_set(cv_val["protein_id"]))
    cv_cluster_overlap = sorted(
        _nonempty_set(cv_exp["gene_homology_cluster"]) & _nonempty_set(cv_val["gene_homology_cluster"])
    )
    cv_varid_overlap = sorted(set(cv_exp["VariationID"].dropna()) & set(cv_val["VariationID"].dropna()))
    cv_vcf_overlap = sorted(_nonempty_set(cv_exp["vcf_key"]) & _nonempty_set(cv_val["vcf_key"]))

    shared_prot_details: list[dict[str, Any]] = []
    if cv_prot_overlap:
        sub_sp = cv[cv["protein_id"].isin(cv_prot_overlap)]
        for pid, g in sub_sp.groupby("protein_id", sort=True):
            exp_g = g[g["split"] == "exploration"]
            val_g = g[g["split"] == "validation"]
            shared_prot_details.append(
                {
                    "protein_id": str(pid),
                    "exp_genes": sorted(exp_g["gene_name"].unique().tolist()),
                    "exp_n_variants": int(len(exp_g)),
                    "val_genes": sorted(val_g["gene_name"].unique().tolist()),
                    "val_n_variants": int(len(val_g)),
                }
            )

    # Also verify zero shared Pfam domains from cached UniProt mapping if present
    pfam_cache = repo_root / "data/cache/uniprot/clinvar_human_gene_pfam.json"
    cv_pfam_overlap: list[str] = []
    if pfam_cache.is_file():
        pmap = json.loads(pfam_cache.read_text(encoding="utf-8"))
        exp_pf = {p for g in _nonempty_set(cv_exp["gene_name"]) for p in pmap.get(g, [])}
        val_pf = {p for g in _nonempty_set(cv_val["gene_name"]) for p in pmap.get(g, [])}
        cv_pfam_overlap = sorted(exp_pf & val_pf)

    # full_gene_mean_fold distributions (variant-level and gene-level)
    var_xtab = pd.crosstab(cv["split"], cv["full_gene_mean_fold"]).to_dict()
    gene_df = cv[["gene_name", "gene_homology_cluster", "full_gene_mean_fold", "split"]].drop_duplicates()
    n_genes_multi_fold = int((gene_df.groupby("gene_name")["full_gene_mean_fold"].nunique() > 1).sum())
    gene_xtab = pd.crosstab(gene_df["split"], gene_df["full_gene_mean_fold"]).to_dict()

    # Format crosstabs as {split: {fold: count}}
    def _flip_xtab(d: dict[Any, dict[str, int]]) -> dict[str, dict[str, int]]:
        res: dict[str, dict[str, int]] = {"exploration": {}, "validation": {}}
        for fold, inner in sorted(d.items()):
            for sp in ("exploration", "validation"):
                res[sp][str(fold)] = int(inner.get(sp, 0))
        return res

    return {
        "proteingym": {
            "n_ref_assays": int(len(dms_ref)),
            "n_split_assays": int(len(pg_split)),
            "merge_all_both": bool((merged["_merge"] == "both").all()),
            "n_exp_assays": int(len(pg_exp)),
            "n_val_assays": int(len(pg_val)),
            "n_exp_clusters": int(pg_exp["homology_cluster"].nunique()),
            "n_val_clusters": int(pg_val["homology_cluster"].nunique()),
            "shared_UniProt_ID_count": len(pg_uniprot_overlap),
            "shared_homology_cluster_count": len(pg_cluster_overlap),
            "shared_uniref50_id_count": len(pg_uniref50_overlap),
            "shared_pfam_id_count": len(pg_pfam_overlap),
            "site_table_shared_cluster_count": len(site_exp_cl & site_val_cl),
            "site_table_shared_uniprot_count": len(site_exp_u & site_val_u),
            "total_cross_split_seq_pairs_checked": len(exp_seqs) * len(val_seqs),
            "max_5mer_overlap_coeff": round(max(0.0, max_ov), 6),
            "max_5mer_jaccard": round(max(0.0, max_jac), 6),
            "n_flagged_pairs_ge_0_15": len(flagged_pairs),
            "flagged_pairs_ge_0_15": flagged_pairs[:10],
            "top5_cross_split_5mer_pairs": top_pairs[:5],
            "passed": bool(
                len(pg_uniprot_overlap) == 0
                and len(pg_cluster_overlap) == 0
                and len(pg_uniref50_overlap) == 0
                and len(pg_pfam_overlap) == 0
                and len(flagged_pairs) == 0
            ),
        },
        "clinvar": {
            "n_variants_total": int(len(cv)),
            "n_exp_variants": int(len(cv_exp)),
            "n_val_variants": int(len(cv_val)),
            "n_exp_genes": int(cv_exp["gene_name"].nunique()),
            "n_val_genes": int(cv_val["gene_name"].nunique()),
            "n_exp_clusters": int(cv_exp["gene_homology_cluster"].nunique()),
            "n_val_clusters": int(cv_val["gene_homology_cluster"].nunique()),
            "shared_gene_name_count": len(cv_gene_overlap),
            "shared_protein_id_count": len(cv_prot_overlap),
            "shared_protein_id_details": shared_prot_details,
            "shared_VariationID_count": len(cv_varid_overlap),
            "shared_vcf_key_count": len(cv_vcf_overlap),
            "shared_gene_homology_cluster_count": len(cv_cluster_overlap),
            "shared_pfam_id_count": len(cv_pfam_overlap),
            "genes_with_multiple_evee_folds": n_genes_multi_fold,
            "variant_split_by_evee_fold": _flip_xtab(var_xtab),
            "gene_split_by_evee_fold": _flip_xtab(gene_xtab),
            "passed_strict_gene_cluster_pfam": bool(
                len(cv_gene_overlap) == 0
                and len(cv_cluster_overlap) == 0
                and len(cv_pfam_overlap) == 0
                and len(cv_varid_overlap) == 0
                and len(cv_vcf_overlap) == 0
            ),
            "passed": bool(
                len(cv_gene_overlap) == 0
                and len(cv_prot_overlap) == 0
                and len(cv_cluster_overlap) == 0
                and len(cv_pfam_overlap) == 0
            ),
        },
    }


# =============================================================================
# 2. ADVERSARIAL STRESS-TESTS FOR CS03 (IDR MSA COLLAPSE VS SINGLE-SEQ PLM)
# =============================================================================


def _compute_raw_msa_transformer_site_errors(repo_root: Path, val_dms_ids: set[str]) -> pd.DataFrame:
    """Independently compute exact variant-level site-averaged err_msa_transformer from raw zip."""
    zip_path = repo_root / "data/raw/proteingym_v1.3/zero_shot_substitutions_scores.zip"
    records: list[pd.DataFrame] = []
    with zipfile.ZipFile(zip_path, "r") as zf:
        members = {Path(n).stem: n for n in zf.namelist() if n.endswith(".csv")}
        for dms_id in sorted(val_dms_ids):
            if dms_id not in members:
                continue
            raw_b = zf.read(members[dms_id])
            hdr = pd.read_csv(io.BytesIO(raw_b), nrows=0).columns.tolist()
            if "MSA_Transformer_ensemble" not in hdr:
                continue
            df = pd.read_csv(io.BytesIO(raw_b), usecols=["mutant", "DMS_score", "MSA_Transformer_ensemble"])
            # Single mutants only
            m_str = df["mutant"].astype(str)
            single_mask = (~m_str.str.contains(":", regex=False)) & (m_str.str.len() >= 3)
            df = df.loc[single_mask].copy()
            pos_str = df["mutant"].str[1:-1]
            ok_pos = pos_str.str.isdigit()
            df = df.loc[ok_pos].copy()
            if len(df) < 20:
                continue
            df["pos1"] = df["mutant"].str[1:-1].astype(int)

            def _rn(v: np.ndarray) -> np.ndarray:
                out = np.full(len(v), np.nan, dtype=np.float64)
                mk = np.isfinite(v)
                if mk.sum() >= 5:
                    out[mk] = stats.norm.ppf(stats.rankdata(v[mk], method="average") / (mk.sum() + 1.0))
                return out

            z_dms = _rn(df["DMS_score"].to_numpy(dtype=np.float64))
            z_mt = _rn(df["MSA_Transformer_ensemble"].to_numpy(dtype=np.float64))
            df["err_msa_transformer"] = np.abs(z_mt - z_dms)
            agg = df.groupby("pos1", as_index=False)["err_msa_transformer"].mean()
            agg["DMS_id"] = dms_id
            records.append(agg)
    if not records:
        return pd.DataFrame(columns=["DMS_id", "pos1", "err_msa_transformer"])
    return pd.concat(records, ignore_index=True)


def audit_cs03(repo_root: Path, pg: pd.DataFrame) -> dict[str, Any]:
    val = pg[
        (pg["split"] == "validation")
        & np.isfinite(pg["af2_rsa"])
        & np.isfinite(pg["af2_plddt"])
        & np.isfinite(pg["adv_esmc_over_gemme"])
    ].copy()
    exp = pg[
        (pg["split"] == "exploration")
        & np.isfinite(pg["af2_rsa"])
        & np.isfinite(pg["af2_plddt"])
        & np.isfinite(pg["adv_esmc_over_gemme"])
    ].copy()

    val["adv_esm2_over_gemme"] = val["err_gemme"] - val["err_esm2"]
    val["adv_esmc_over_eve"] = val["err_eve"] - val["err_esmc"]
    val["adv_esm2_over_eve"] = val["err_eve"] - val["err_esm2"]
    val["rel_pos"] = val["pos1"] / val["seq_len"].clip(lower=1.0)

    # Merge exact variant-level err_msa_transformer computed directly from raw ProteinGym zip
    print("      [cs03] Extracting exact variant-level MSA_Transformer_ensemble errors from raw zip...", flush=True)
    mt_err_df = _compute_raw_msa_transformer_site_errors(repo_root, set(val["DMS_id"].unique()))
    print(f"      [cs03] Extracted {len(mt_err_df):,} validation sites for MSA_Transformer_ensemble.", flush=True)
    val = val.merge(mt_err_df, on=["DMS_id", "pos1"], how="left")
    val["adv_esmc_over_msa_transformer"] = val["err_msa_transformer"] - val["err_esmc"]
    val["adv_esm2_over_msa_transformer"] = val["err_msa_transformer"] - val["err_esm2"]
    # Also compute site-mean-based err comparison as cross-check
    val["adv_esmc_over_msa_transformer_sitemean"] = (
        np.abs(val["z_MSA_Transformer_ensemble"] - val["z_dms"]) - np.abs(val["z_ESMC-600M"] - val["z_dms"])
    )

    # 1. Exact reproduction + fresh seeds
    primary_esmc = summarize_contrast(val, flag_col="af2_is_idr", value_col="adv_esmc_over_gemme")
    primary_esm2 = summarize_contrast(val, flag_col="af2_is_idr", value_col="adv_esm2_over_gemme")
    primary_err_gemme = summarize_contrast(val, flag_col="af2_is_idr", value_col="err_gemme", alternative="two-sided")

    # 2. Finer 10-decile RSA matching (per-assay 10-deciles, global validation 10-deciles, fixed 10-bins)
    global_decile_edges = tuple(float(x) for x in np.quantile(val["af2_rsa"].to_numpy(), np.linspace(0.0, 1.0, 11)))
    global_decile_edges = (global_decile_edges[0] - 1e-9, *global_decile_edges[1:-1], global_decile_edges[-1] + 1e-9)
    fixed_10_edges = tuple(np.linspace(0.0, 1.0, 11).tolist()[:-1] + [1.01])

    rsa10_per_assay_esmc = summarize_contrast(
        val, flag_col="af2_is_idr", value_col="adv_esmc_over_gemme", rsa_edges=None, per_assay_quantiles=10
    )
    rsa10_per_assay_esm2 = summarize_contrast(
        val, flag_col="af2_is_idr", value_col="adv_esm2_over_gemme", rsa_edges=None, per_assay_quantiles=10
    )
    rsa10_global_decile_esmc = summarize_contrast(
        val, flag_col="af2_is_idr", value_col="adv_esmc_over_gemme", rsa_edges=global_decile_edges
    )
    rsa10_global_decile_esm2 = summarize_contrast(
        val, flag_col="af2_is_idr", value_col="adv_esm2_over_gemme", rsa_edges=global_decile_edges
    )
    rsa10_fixed_esmc = summarize_contrast(
        val, flag_col="af2_is_idr", value_col="adv_esmc_over_gemme", rsa_edges=fixed_10_edges
    )

    # 3. Internal IDRs ONLY (N-/C-terminal confounder removal!) + terminal-vs-internal forensics
    val["dist_to_end"] = np.minimum(val["pos1"] - 1.0, val["seq_len"] - val["pos1"])
    val["is_term10"] = ((val["rel_pos"] < 0.10) | (val["rel_pos"] > 0.90)).astype(int)
    val["adv_esmc_over_esmif1"] = val["err_esmif1"] - val["err_esmc"]
    val["adv_esmc_over_esm3"] = val["err_esm3"] - val["err_esmc"]

    val_int10 = val[(val["rel_pos"] >= 0.10) & (val["rel_pos"] <= 0.90)].copy()
    val_int10_notsub = val_int10[~val_int10["DMS_id"].str.lower().str.contains("tsuboyama")].copy()
    val_int15 = val[(val["rel_pos"] >= 0.15) & (val["rel_pos"] <= 0.85)].copy()
    val_int10aa = val[val["dist_to_end"] >= 10].copy()
    val_int25aa = val[(val["pos1"] > 25) & ((val["seq_len"] - val["pos1"]) >= 25)].copy()
    val_term_idrs_vs_all_ord = val[(val["af2_is_idr"] == 0) | (val["is_term10"] == 1)].copy()

    internal_checks = {
        "internal_10_90_esmc_over_gemme_4bin": summarize_contrast(
            val_int10, flag_col="af2_is_idr", value_col="adv_esmc_over_gemme"
        ),
        "internal_10_90_esm2_over_gemme_4bin": summarize_contrast(
            val_int10, flag_col="af2_is_idr", value_col="adv_esm2_over_gemme"
        ),
        "internal_10_90_esmc_over_eve_4bin": summarize_contrast(
            val_int10, flag_col="af2_is_idr", value_col="adv_esmc_over_eve"
        ),
        "internal_10_90_esm2_over_eve_4bin": summarize_contrast(
            val_int10, flag_col="af2_is_idr", value_col="adv_esm2_over_eve"
        ),
        "internal_10_90_esmc_over_msa_transformer_4bin": summarize_contrast(
            val_int10, flag_col="af2_is_idr", value_col="adv_esmc_over_msa_transformer"
        ),
        "internal_10_90_esm2_over_msa_transformer_4bin": summarize_contrast(
            val_int10, flag_col="af2_is_idr", value_col="adv_esm2_over_msa_transformer"
        ),
        "internal_10_90_err_gemme_delta": summarize_contrast(
            val_int10, flag_col="af2_is_idr", value_col="err_gemme", alternative="two-sided"
        ),
        "internal_10_90_err_eve_delta": summarize_contrast(
            val_int10, flag_col="af2_is_idr", value_col="err_eve", alternative="two-sided"
        ),
        "internal_10_90_err_msa_transformer_delta": summarize_contrast(
            val_int10, flag_col="af2_is_idr", value_col="err_msa_transformer", alternative="two-sided"
        ),
        "internal_10_90_err_esmif1_delta": summarize_contrast(
            val_int10, flag_col="af2_is_idr", value_col="err_esmif1", alternative="two-sided"
        ),
        "internal_10_90_err_esm3_delta": summarize_contrast(
            val_int10, flag_col="af2_is_idr", value_col="err_esm3", alternative="two-sided"
        ),
        "internal_10_90_err_esmc_delta": summarize_contrast(
            val_int10, flag_col="af2_is_idr", value_col="err_esmc", alternative="two-sided"
        ),
        "internal_10_90_esmc_over_esmif1": summarize_contrast(
            val_int10, flag_col="af2_is_idr", value_col="adv_esmc_over_esmif1"
        ),
        "internal_10_90_esmc_over_esm3": summarize_contrast(
            val_int10, flag_col="af2_is_idr", value_col="adv_esmc_over_esm3"
        ),
        "internal_10_90_excl_tsuboyama_esmc_over_gemme": summarize_contrast(
            val_int10_notsub, flag_col="af2_is_idr", value_col="adv_esmc_over_gemme"
        ),
        "internal_10_90_excl_tsuboyama_esmc_over_eve": summarize_contrast(
            val_int10_notsub, flag_col="af2_is_idr", value_col="adv_esmc_over_eve"
        ),
        "internal_10_90_excl_tsuboyama_esmc_over_msa_transformer": summarize_contrast(
            val_int10_notsub, flag_col="af2_is_idr", value_col="adv_esmc_over_msa_transformer"
        ),
        "internal_10_90_uniprot_idr_esmc_over_gemme": summarize_contrast(
            val_int10, flag_col="uniprot_disordered", value_col="adv_esmc_over_gemme"
        ),
        "internal_10_90_esmc_over_gemme_10decile_global": summarize_contrast(
            val_int10, flag_col="af2_is_idr", value_col="adv_esmc_over_gemme", rsa_edges=global_decile_edges
        ),
        "internal_15_85_esmc_over_gemme": summarize_contrast(
            val_int15, flag_col="af2_is_idr", value_col="adv_esmc_over_gemme"
        ),
        "internal_15_85_esm2_over_gemme": summarize_contrast(
            val_int15, flag_col="af2_is_idr", value_col="adv_esm2_over_gemme"
        ),
        "internal_excl_10aa_ends_esmc_over_gemme": summarize_contrast(
            val_int10aa, flag_col="af2_is_idr", value_col="adv_esmc_over_gemme"
        ),
        "internal_excl_10aa_ends_esm2_over_gemme": summarize_contrast(
            val_int10aa, flag_col="af2_is_idr", value_col="adv_esm2_over_gemme"
        ),
        "internal_excl_10aa_ends_err_gemme": summarize_contrast(
            val_int10aa, flag_col="af2_is_idr", value_col="err_gemme", alternative="two-sided"
        ),
        "internal_excl_25aa_tails_esmc_over_gemme": summarize_contrast(
            val_int25aa, flag_col="af2_is_idr", value_col="adv_esmc_over_gemme"
        ),
        "terminal_10_idrs_vs_all_ordered_esmc_over_gemme": summarize_contrast(
            val_term_idrs_vs_all_ord, flag_col="af2_is_idr", value_col="adv_esmc_over_gemme"
        ),
        "terminal_10_idrs_vs_terminal_10_ordered_esmc_over_gemme": summarize_contrast(
            val[val["is_term10"] == 1], flag_col="af2_is_idr", value_col="adv_esmc_over_gemme"
        ),
        "ordered_only_terminal10_vs_internal_esmc_over_gemme": summarize_contrast(
            val[val["af2_is_idr"] == 0], flag_col="is_term10", value_col="adv_esmc_over_gemme"
        ),
        "ordered_only_terminal10_vs_internal_err_gemme": summarize_contrast(
            val[val["af2_is_idr"] == 0], flag_col="is_term10", value_col="err_gemme", alternative="two-sided"
        ),
    }

    # 4. Strict WT-AA + geometry residualization (pooled OLS + assay fixed-effects OLS)
    def _residualize_and_test(sub_df: pd.DataFrame, target_col: str, include_assay_fe: bool) -> dict[str, Any]:
        req = ["af2_rsa", "af2_wcn", "af2_cn10", "blosum62", "delta_hydro", "seq_len", "MSA_Neff_L", target_col]
        w = sub_df.dropna(subset=req).copy()
        w = w[np.isfinite(w[req]).all(axis=1)].copy()

        # Build design matrix: intercept + 20 WT-AA + numeric covariates + selection_type + taxon (+ optional assay FE)
        cols: list[np.ndarray] = [np.ones((len(w), 1), dtype=np.float64)]
        wt_mat = np.zeros((len(w), 20), dtype=np.float64)
        aa_map = {a: i for i, a in enumerate(AA_ALPHABET)}
        for idx, aa in enumerate(w["wt_aa"].astype(str)):
            j = aa_map.get(aa)
            if j is not None:
                wt_mat[idx, j] = 1.0
        cols.append(wt_mat)
        num_mat = np.column_stack(
            [
                w["af2_rsa"].to_numpy(dtype=np.float64),
                w["af2_wcn"].to_numpy(dtype=np.float64),
                w["af2_cn10"].to_numpy(dtype=np.float64),
                w["blosum62"].to_numpy(dtype=np.float64),
                w["delta_hydro"].to_numpy(dtype=np.float64),
                np.log1p(np.maximum(w["seq_len"].to_numpy(dtype=np.float64), 0.0)),
                np.log1p(np.maximum(w["MSA_Neff_L"].to_numpy(dtype=np.float64), 0.0)),
            ]
        )
        cols.append(num_mat)
        st_dum = pd.get_dummies(w["coarse_selection_type"], dtype=float).to_numpy()
        tx_dum = pd.get_dummies(w["taxon"], dtype=float).to_numpy()
        cols.extend([st_dum, tx_dum])
        if include_assay_fe:
            as_dum = pd.get_dummies(w["DMS_id"], dtype=float).to_numpy()
            cols.append(as_dum)
        Z = np.hstack(cols)
        y = w[target_col].to_numpy(dtype=np.float64)
        beta, _, _, _ = np.linalg.lstsq(Z, y, rcond=None)
        w["_resid"] = y - Z @ beta
        r2_cov = float(1.0 - np.var(w["_resid"]) / np.var(y))

        # Test 1: Within-assay residual difference (IDR==1 minus IDR==0) collapsed to homology cluster
        assay_diffs: list[tuple[str, float, int]] = []
        for (cid, _dms), grp in w.groupby(["homology_cluster", "DMS_id"], sort=True):
            pos = grp.loc[grp["af2_is_idr"] == 1, "_resid"].to_numpy()
            neg = grp.loc[grp["af2_is_idr"] == 0, "_resid"].to_numpy()
            if pos.size >= 2 and neg.size >= 5:
                assay_diffs.append((str(cid), float(pos.mean() - neg.mean()), int(pos.size)))
        by_cl: dict[str, list[float]] = defaultdict(list)
        n_pos_tot = 0
        for cid, d, np_cnt in assay_diffs:
            by_cl[cid].append(d)
            n_pos_tot += np_cnt
        cl_vals = np.array([float(np.mean(by_cl[c])) for c in sorted(by_cl.keys())], dtype=np.float64)
        res_within = sign_flip_perm(cl_vals, seed=FRESH_SEEDS[0], alternative="greater")
        res_within_s2 = sign_flip_perm(cl_vals, seed=FRESH_SEEDS[1], alternative="greater")

        # Test 2: Pooled within-cluster residual difference (IDR==1 minus IDR==0 per cluster)
        cl_pooled = []
        for _cid, grp in w.groupby("homology_cluster", sort=True):
            pos = grp.loc[grp["af2_is_idr"] == 1, "_resid"].to_numpy()
            neg = grp.loc[grp["af2_is_idr"] == 0, "_resid"].to_numpy()
            if pos.size >= 2 and neg.size >= 5:
                cl_pooled.append(float(pos.mean() - neg.mean()))
        res_pooled = sign_flip_perm(np.asarray(cl_pooled), seed=FRESH_SEEDS[0], alternative="greater")

        return {
            "n_sites_used": int(len(w)),
            "covariate_r2": round(r2_cov, 6),
            "within_assay_cluster_contrast": {
                "n_clusters": int(len(cl_vals)),
                "n_assays": int(len(assay_diffs)),
                "n_pos_sites": int(n_pos_tot),
                "mean_resid_delta": res_within["mean"],
                "median_resid_delta": res_within["median"],
                "frac_pos": res_within["frac_pos"],
                f"seed_{FRESH_SEEDS[0]}_p": res_within["p_perm"],
                f"seed_{FRESH_SEEDS[0]}_ci95": res_within["ci95"],
                f"seed_{FRESH_SEEDS[1]}_p": res_within_s2["p_perm"],
                "p_ttest": res_within["p_ttest"],
                "p_wilcoxon": res_within["p_wilcoxon"],
            },
            "pooled_cluster_contrast": {
                "n_clusters": res_pooled["n"],
                "mean_resid_delta": res_pooled["mean"],
                f"seed_{FRESH_SEEDS[0]}_p": res_pooled["p_perm"],
                f"seed_{FRESH_SEEDS[0]}_ci95": res_pooled["ci95"],
            },
        }

    residualization = {
        "esmc_over_gemme_full_cov": _residualize_and_test(val, "adv_esmc_over_gemme", include_assay_fe=False),
        "esmc_over_gemme_full_cov_plus_assay_fe": _residualize_and_test(val, "adv_esmc_over_gemme", include_assay_fe=True),
        "esm2_over_gemme_full_cov": _residualize_and_test(val, "adv_esm2_over_gemme", include_assay_fe=False),
        "esm2_over_gemme_full_cov_plus_assay_fe": _residualize_and_test(val, "adv_esm2_over_gemme", include_assay_fe=True),
        "internal_10_90_esmc_over_gemme_full_cov_plus_assay_fe": _residualize_and_test(
            val_int10, "adv_esmc_over_gemme", include_assay_fe=True
        ),
    }

    # 5. Stratum-by-stratum robustness
    strata = {
        "human_only": summarize_contrast(val[val["taxon"] == "Human"], flag_col="af2_is_idr", value_col="adv_esmc_over_gemme"),
        "nonhuman_eukaryote": summarize_contrast(
            val[val["taxon"] == "Eukaryote"], flag_col="af2_is_idr", value_col="adv_esmc_over_gemme"
        ),
        "prokaryote": summarize_contrast(
            val[val["taxon"] == "Prokaryote"], flag_col="af2_is_idr", value_col="adv_esmc_over_gemme"
        ),
        "virus": summarize_contrast(val[val["taxon"] == "Virus"], flag_col="af2_is_idr", value_col="adv_esmc_over_gemme"),
        "non_stability_all4": summarize_contrast(
            val[val["coarse_selection_type"].isin({"Activity", "Binding", "OrganismalFitness", "Expression"})],
            flag_col="af2_is_idr",
            value_col="adv_esmc_over_gemme",
        ),
        "non_stability_excl_expression": summarize_contrast(
            val[val["coarse_selection_type"].isin(NON_STAB_TYPES)],
            flag_col="af2_is_idr",
            value_col="adv_esmc_over_gemme",
        ),
        "stability_only": summarize_contrast(
            val[val["coarse_selection_type"] == "Stability"],
            flag_col="af2_is_idr",
            value_col="adv_esmc_over_gemme",
        ),
        "deep_msa_ge10_excl_tsuboyama": summarize_contrast(
            val[(val["MSA_Neff_L"] >= 10.0) & (~val["DMS_id"].str.lower().str.contains("tsuboyama"))],
            flag_col="af2_is_idr",
            value_col="adv_esmc_over_gemme",
        ),
        "alt_msa_esmc_over_eve": summarize_contrast(val, flag_col="af2_is_idr", value_col="adv_esmc_over_eve"),
        "alt_msa_esm2_over_eve": summarize_contrast(val, flag_col="af2_is_idr", value_col="adv_esm2_over_eve"),
        "alt_msa_esmc_over_msa_transformer_raw": summarize_contrast(
            val, flag_col="af2_is_idr", value_col="adv_esmc_over_msa_transformer"
        ),
        "alt_msa_esm2_over_msa_transformer_raw": summarize_contrast(
            val, flag_col="af2_is_idr", value_col="adv_esm2_over_msa_transformer"
        ),
        "alt_msa_esmc_over_msa_transformer_sitemean": summarize_contrast(
            val, flag_col="af2_is_idr", value_col="adv_esmc_over_msa_transformer_sitemean"
        ),
        "full_err_msa_transformer_delta": summarize_contrast(
            val, flag_col="af2_is_idr", value_col="err_msa_transformer", alternative="two-sided"
        ),
    }

    # 6. Audit cs03 composition_null (raw site-level, assay-demeaned, and cluster-level R^2 lift)
    def _build_cs03_matrices(df_in: pd.DataFrame) -> tuple[np.ndarray, np.ndarray]:
        n = len(df_in)
        stypes = ("Activity", "Binding", "Expression", "OrganismalFitness", "Stability")
        taxa = ("Human", "Prokaryote", "Eukaryote", "Virus")
        aa_map = {a: i for i, a in enumerate(AA_ALPHABET)}
        X_comp = np.zeros((n, 20 + len(stypes) + len(taxa) + 7), dtype=np.float64)
        for i, aa in enumerate(df_in["wt_aa"].astype(str)):
            j = aa_map.get(aa)
            if j is not None:
                X_comp[i, j] = 1.0
        for k, s in enumerate(stypes):
            X_comp[:, 20 + k] = (df_in["coarse_selection_type"] == s).to_numpy(dtype=np.float64)
        for k, t in enumerate(taxa):
            X_comp[:, 25 + k] = (df_in["taxon"] == t).to_numpy(dtype=np.float64)
        X_comp[:, 29] = df_in["af2_rsa"].fillna(0.3).to_numpy(dtype=np.float64)
        X_comp[:, 30] = df_in["af2_wcn"].fillna(5.0).to_numpy(dtype=np.float64)
        X_comp[:, 31] = df_in["af2_cn10"].fillna(15.0).to_numpy(dtype=np.float64)
        X_comp[:, 32] = df_in["blosum62"].fillna(0.0).to_numpy(dtype=np.float64)
        X_comp[:, 33] = df_in["delta_hydro"].fillna(0.0).to_numpy(dtype=np.float64)
        X_comp[:, 34] = np.log1p(np.maximum(df_in["seq_len"].fillna(100.0).to_numpy(dtype=np.float64), 1.0))
        neff = df_in["MSA_Neff_L"].fillna(0.0).to_numpy(dtype=np.float64)
        X_comp[:, 35] = np.log1p(np.where(neff >= 0.0, neff, 0.0))

        X_repr = np.column_stack(
            [
                df_in["af2_is_idr"].to_numpy(dtype=np.float64),
                df_in["uniprot_disordered"].fillna(0.0).to_numpy(dtype=np.float64),
                1.0 - df_in["af2_plddt"].to_numpy(dtype=np.float64) / 100.0,
            ]
        )
        return X_comp, X_repr

    Xc_tr, Xr_tr = _build_cs03_matrices(exp)
    Xc_ev, Xr_ev = _build_cs03_matrices(val)
    y_tr_raw = exp["adv_esmc_over_gemme"].to_numpy(dtype=np.float64)
    y_ev_raw = val["adv_esmc_over_gemme"].to_numpy(dtype=np.float64)

    # Variance decomposition of raw validation y
    val_var_total = float(np.var(y_ev_raw))
    assay_means = val.groupby("DMS_id")["adv_esmc_over_gemme"].transform("mean").to_numpy(dtype=np.float64)
    val_var_between_assay = float(np.var(assay_means))
    val_var_within_assay = float(np.var(y_ev_raw - assay_means))
    idr_prev = float(val["af2_is_idr"].mean())
    theoretical_unadjusted_binary_r2 = (idr_prev * (1.0 - idr_prev) * (0.107861**2)) / val_var_total

    # Assay-demeaned y (strictly within each assay; removes huge between-assay shift variance)
    y_tr_dm = y_tr_raw - exp.groupby("DMS_id")["adv_esmc_over_gemme"].transform("mean").to_numpy(dtype=np.float64)
    y_ev_dm = y_ev_raw - assay_means
    # Also demean X_comp and X_repr within assay for strict within-protein predictive R^2
    def _within_assay_demean_matrix(M: np.ndarray, dms_ids: pd.Series) -> np.ndarray:
        df_m = pd.DataFrame(M, index=dms_ids.index)
        return (df_m - df_m.groupby(dms_ids).transform("mean")).to_numpy(dtype=np.float64)

    Xc_tr_dm = _within_assay_demean_matrix(Xc_tr, exp["DMS_id"])
    Xr_tr_dm = _within_assay_demean_matrix(Xr_tr, exp["DMS_id"])
    Xc_ev_dm = _within_assay_demean_matrix(Xc_ev, val["DMS_id"])
    Xr_ev_dm = _within_assay_demean_matrix(Xr_ev, val["DMS_id"])

    # Cluster x IDR-status aggregated R^2 lift (reduces site-level noise to cluster-state means)
    def _cluster_idr_cells(df_in: pd.DataFrame) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        cells = []
        for (cid, is_idr), g in df_in.groupby(["homology_cluster", "af2_is_idr"], sort=True):
            if len(g) < 2:
                continue
            row = {
                "cid": cid,
                "af2_is_idr": float(is_idr),
                "uniprot_disordered": float(g["uniprot_disordered"].fillna(0).mean()),
                "inv_plddt": float(1.0 - g["af2_plddt"].mean() / 100.0),
                "af2_rsa": float(g["af2_rsa"].mean()),
                "af2_wcn": float(g["af2_wcn"].fillna(5.0).mean()),
                "af2_cn10": float(g["af2_cn10"].fillna(15.0).mean()),
                "blosum62": float(g["blosum62"].fillna(0.0).mean()),
                "delta_hydro": float(g["delta_hydro"].fillna(0.0).mean()),
                "log_seq_len": float(np.log1p(max(g["seq_len"].mean(), 1.0))),
                "log_neff": float(np.log1p(max(g["MSA_Neff_L"].fillna(0.0).mean(), 0.0))),
                "y": float(g["adv_esmc_over_gemme"].mean()),
                "y_dm": float(g["_y_dm"].mean()),
            }
            cells.append(row)
        cdf = pd.DataFrame(cells)
        # Keep only paired clusters that have both is_idr=0 and is_idr=1
        paired_cids = set(cdf.groupby("cid")["af2_is_idr"].nunique().loc[lambda s: s == 2].index)
        cdf = cdf[cdf["cid"].isin(paired_cids)].reset_index(drop=True)
        Xc = cdf[["af2_rsa", "af2_wcn", "af2_cn10", "blosum62", "delta_hydro", "log_seq_len", "log_neff"]].to_numpy()
        Xr = cdf[["af2_is_idr", "uniprot_disordered", "inv_plddt"]].to_numpy()
        return Xc, Xr, cdf[["y", "y_dm"]].to_numpy()

    exp_dm_tmp = exp.copy()
    exp_dm_tmp["_y_dm"] = y_tr_dm
    val_dm_tmp = val.copy()
    val_dm_tmp["_y_dm"] = y_ev_dm
    Xc_cl_tr, Xr_cl_tr, Y_cl_tr = _cluster_idr_cells(exp_dm_tmp)
    Xc_cl_ev, Xr_cl_ev, Y_cl_ev = _cluster_idr_cells(val_dm_tmp)

    exp_rel = exp["pos1"] / exp["seq_len"].clip(lower=1.0)
    exp_dist_rel = np.minimum(exp_rel, 1.0 - exp_rel).to_numpy(dtype=np.float64)
    val_dist_rel = np.minimum(val["rel_pos"], 1.0 - val["rel_pos"]).to_numpy(dtype=np.float64)
    Xc_tr_plus_term = np.column_stack([Xc_tr, exp_dist_rel, (exp_dist_rel < 0.10).astype(np.float64)])
    Xc_ev_plus_term = np.column_stack([Xc_ev, val_dist_rel, (val_dist_rel < 0.10).astype(np.float64)])

    comp_null_audit = {
        "variance_decomposition_validation": {
            "total_var": round(val_var_total, 6),
            "between_assay_var": round(val_var_between_assay, 6),
            "within_assay_var": round(val_var_within_assay, 6),
            "between_assay_var_share": round(val_var_between_assay / val_var_total, 6),
            "val_idr_prevalence": round(idr_prev, 6),
            "theoretical_unadjusted_binary_r2_ceiling": round(theoretical_unadjusted_binary_r2, 6),
        },
        "raw_site_level_seed_999001": ridge_r2_lift_audit(
            Xc_tr, Xr_tr, y_tr_raw, Xc_ev, Xr_ev, y_ev_raw, ridge_alpha=20.0, n_perm=1000, seed=FRESH_SEEDS[0]
        ),
        "raw_site_level_seed_314159": ridge_r2_lift_audit(
            Xc_tr, Xr_tr, y_tr_raw, Xc_ev, Xr_ev, y_ev_raw, ridge_alpha=20.0, n_perm=1000, seed=FRESH_SEEDS[1]
        ),
        "raw_site_level_adding_terminal_pos_to_confounders": ridge_r2_lift_audit(
            Xc_tr_plus_term, Xr_tr, y_tr_raw, Xc_ev_plus_term, Xr_ev, y_ev_raw, ridge_alpha=20.0, n_perm=1000, seed=FRESH_SEEDS[0]
        ),
        "assay_demeaned_y_only": ridge_r2_lift_audit(
            Xc_tr, Xr_tr, y_tr_dm, Xc_ev, Xr_ev, y_ev_dm, ridge_alpha=20.0, n_perm=1000, seed=FRESH_SEEDS[0]
        ),
        "assay_demeaned_y_af2_is_idr_only": ridge_r2_lift_audit(
            Xc_tr, Xr_tr[:, [0]], y_tr_dm, Xc_ev, Xr_ev[:, [0]], y_ev_dm, ridge_alpha=20.0, n_perm=1000, seed=FRESH_SEEDS[0]
        ),
        "assay_demeaned_within_protein_X_and_y": ridge_r2_lift_audit(
            Xc_tr_dm, Xr_tr_dm, y_tr_dm, Xc_ev_dm, Xr_ev_dm, y_ev_dm, ridge_alpha=20.0, n_perm=1000, seed=FRESH_SEEDS[0]
        ),
        "cluster_x_idr_cell_raw_y": ridge_r2_lift_audit(
            Xc_cl_tr, Xr_cl_tr, Y_cl_tr[:, 0], Xc_cl_ev, Xr_cl_ev, Y_cl_ev[:, 0], ridge_alpha=5.0, n_perm=1000, seed=FRESH_SEEDS[0]
        ),
        "cluster_x_idr_cell_assay_demeaned_y": ridge_r2_lift_audit(
            Xc_cl_tr, Xr_cl_tr, Y_cl_tr[:, 1], Xc_cl_ev, Xr_cl_ev, Y_cl_ev[:, 1], ridge_alpha=5.0, n_perm=1000, seed=FRESH_SEEDS[0]
        ),
    }

    return {
        "primary_fresh_seeds": {
            "adv_esmc_over_gemme": primary_esmc,
            "adv_esm2_over_gemme": primary_esm2,
            "err_gemme_delta": primary_err_gemme,
        },
        "rsa_10_decile_matching": {
            "per_assay_10decile_esmc": rsa10_per_assay_esmc,
            "per_assay_10decile_esm2": rsa10_per_assay_esm2,
            "global_10decile_esmc": rsa10_global_decile_esmc,
            "global_10decile_esm2": rsa10_global_decile_esm2,
            "fixed_10bin_esmc": rsa10_fixed_esmc,
        },
        "internal_idrs_only": internal_checks,
        "strict_wt_aa_and_geometry_residualization": residualization,
        "strata_and_alternative_msa_models": strata,
        "composition_null_audit": comp_null_audit,
    }


# =============================================================================
# 3. ADVERSARIAL STRESS-TESTS FOR CS05 (EXONIC SPLICING IN CLINVAR)
# =============================================================================


def _cs05_eval_subset(
    df_path: pd.DataFrame,
    dw_mask: np.ndarray,
    br_mask: np.ndarray,
    *,
    group_col: str = "gene_homology_cluster",
    seeds: tuple[int, ...] = FRESH_SEEDS,
) -> dict[str, Any]:
    dw = df_path.loc[dw_mask]
    br = df_path.loc[br_mask]
    if len(dw) == 0 or len(br) == 0:
        return {"n_dna_win": int(len(dw)), "n_both_right": int(len(br)), "n_paired_groups": 0}

    dw_g3 = dw.groupby(group_col)["is_splice_boundary_3bp"].mean()
    br_g3 = br.groupby(group_col)["is_splice_boundary_3bp"].mean()
    common = sorted(set(dw_g3.index) & set(br_g3.index))
    deltas_3bp = np.array([float(dw_g3[c] - br_g3[c]) for c in common], dtype=np.float64)

    dw_gd1 = dw.groupby(group_col)["is_splice_donor_1bp"].mean()
    br_gd1 = br.groupby(group_col)["is_splice_donor_1bp"].mean()
    deltas_d1 = np.array([float(dw_gd1[c] - br_gd1[c]) for c in common], dtype=np.float64)

    a = int(dw["is_splice_donor_1bp"].sum())
    b = int(len(dw) - a)
    c = int(br["is_splice_donor_1bp"].sum())
    d = int(len(br) - c)
    or_d1 = float((a * d) / (b * c)) if (b > 0 and c > 0) else float(((a + 0.5) * (d + 0.5)) / ((b + 0.5) * (c + 0.5)))
    _, fisher_p = stats.fisher_exact([[a, b], [c, d]], alternative="greater")

    dw_d0 = dw[dw["dist_to_donor_bp"] == 0]
    m1g_frac = float(dw_d0["is_minus1G"].mean()) if len(dw_d0) > 0 else None

    s0 = sign_flip_perm(deltas_3bp, seed=seeds[0], alternative="greater")
    s1 = sign_flip_perm(deltas_3bp, seed=seeds[1], alternative="greater")
    sd1 = sign_flip_perm(deltas_d1, seed=seeds[0], alternative="greater")

    return {
        "group_col": group_col,
        "n_dna_win": int(len(dw)),
        "n_both_right": int(len(br)),
        "n_paired_groups": int(len(common)),
        "splice3bp_paired_mean": s0["mean"],
        "splice3bp_paired_median": s0["median"],
        "splice3bp_frac_pos": s0["frac_pos"],
        f"splice3bp_seed_{seeds[0]}_p": s0["p_perm"],
        f"splice3bp_seed_{seeds[0]}_ci95": s0["ci95"],
        f"splice3bp_seed_{seeds[1]}_p": s1["p_perm"],
        f"splice3bp_seed_{seeds[1]}_ci95": s1["ci95"],
        "splice3bp_p_ttest": s0["p_ttest"],
        "splice3bp_p_wilcoxon": s0["p_wilcoxon"],
        "donor1bp_paired_mean": sd1["mean"],
        f"donor1bp_seed_{seeds[0]}_p": sd1["p_perm"],
        "variant_dw_splice3bp_rate": round(float(dw["is_splice_boundary_3bp"].mean()), 6),
        "variant_br_splice3bp_rate": round(float(br["is_splice_boundary_3bp"].mean()), 6),
        "variant_dw_donor1bp_rate": round(float(a / len(dw)), 6),
        "variant_br_donor1bp_rate": round(float(c / len(br)), 6),
        "donor1bp_2x2": [a, b, c, d],
        "donor1bp_odds_ratio": round(or_d1, 6),
        "donor1bp_fisher_p": float(f"{fisher_p:.6e}"),
        "donor0bp_count": int(len(dw_d0)),
        "donor0bp_minus1G_fraction": round(m1g_frac, 6) if m1g_frac is not None else None,
    }


def audit_cs05(cv: pd.DataFrame) -> dict[str, Any]:
    val = cv[(cv["split"] == "validation") & (cv["dist_to_splice_bp"] >= 0)].copy()
    val["is_minus1G"] = (
        (val["dist_to_donor_bp"] == 0)
        & (((val["strand"] == "+") & (val["ref_nt"] == "G")) | ((val["strand"] == "-") & (val["ref_nt"] == "C")))
    ).astype(int)

    val_path = val[val["label"] == 1].copy()
    val_ben = val[val["label"] == 0].copy()

    dw_std = (val_path["evo2_mean_probe"] >= 0.70) & (val_path["pct_protein_unsup_mean"] <= 0.40)
    br_std = (val_path["evo2_mean_probe"] >= 0.70) & (val_path["pct_protein_unsup_mean"] >= 0.65)
    dw_strict = (val_path["evo2_mean_probe"] >= 0.80) & (val_path["pct_protein_unsup_max"] <= 0.45)

    # 1. Primary reproduction + fresh seeds
    primary = _cs05_eval_subset(val_path, dw_std.to_numpy(), br_std.to_numpy(), group_col="gene_homology_cluster")

    # 2. Strict ClinVar >=2-star filter
    val_path_2s = val_path[val_path["stars"] >= 2].copy()
    dw_2s = (val_path_2s["evo2_mean_probe"] >= 0.70) & (val_path_2s["pct_protein_unsup_mean"] <= 0.40)
    br_2s = (val_path_2s["evo2_mean_probe"] >= 0.70) & (val_path_2s["pct_protein_unsup_mean"] >= 0.65)
    stars_ge2 = _cs05_eval_subset(val_path_2s, dw_2s.to_numpy(), br_2s.to_numpy(), group_col="gene_homology_cluster")
    stars_ge2_strict_d0 = val_path_2s[(val_path_2s["evo2_mean_probe"] >= 0.80) & (val_path_2s["pct_protein_unsup_max"] <= 0.45) & (val_path_2s["dist_to_donor_bp"] == 0)]
    stars_ge2["strict_donor0bp_count"] = int(len(stars_ge2_strict_d0))
    stars_ge2["strict_donor0bp_minus1G_fraction"] = (
        round(float(stars_ge2_strict_d0["is_minus1G"].mean()), 6) if len(stars_ge2_strict_d0) > 0 else None
    )

    # 3. Exact WITHIN-GENE pairing (gene-level AND gene-paired collapsed to Pfam cluster!)
    within_gene = _cs05_eval_subset(val_path, dw_std.to_numpy(), br_std.to_numpy(), group_col="gene_name")
    # Collapse exact within-gene paired deltas to Pfam clusters (zero gene confounder + zero paralog pseudoreplication)
    dw_df = val_path[dw_std]
    br_df = val_path[br_std]
    g_dw3 = dw_df.groupby("gene_name")["is_splice_boundary_3bp"].mean()
    g_br3 = br_df.groupby("gene_name")["is_splice_boundary_3bp"].mean()
    g_dw_d1 = dw_df.groupby("gene_name")["is_splice_donor_1bp"].mean()
    g_br_d1 = br_df.groupby("gene_name")["is_splice_donor_1bp"].mean()
    common_genes = sorted(set(g_dw3.index) & set(g_br3.index))
    gene_to_cl = val_path.drop_duplicates("gene_name").set_index("gene_name")["gene_homology_cluster"].to_dict()
    cl_g_d3: dict[str, list[float]] = defaultdict(list)
    cl_g_d1: dict[str, list[float]] = defaultdict(list)
    for g in common_genes:
        cl_g_d3[gene_to_cl[g]].append(float(g_dw3[g] - g_br3[g]))
        cl_g_d1[gene_to_cl[g]].append(float(g_dw_d1[g] - g_br_d1[g]))
    wg_cl_d3 = np.array([float(np.mean(cl_g_d3[c])) for c in sorted(cl_g_d3.keys())], dtype=np.float64)
    wg_cl_d1 = np.array([float(np.mean(cl_g_d1[c])) for c in sorted(cl_g_d1.keys())], dtype=np.float64)
    within_gene_collapsed_to_cluster = {
        "n_paired_genes": len(common_genes),
        "n_clusters": len(wg_cl_d3),
        "splice3bp": sign_flip_perm(wg_cl_d3, seed=FRESH_SEEDS[0], alternative="greater"),
        "splice3bp_seed_314159": sign_flip_perm(wg_cl_d3, seed=FRESH_SEEDS[1], alternative="greater"),
        "donor1bp": sign_flip_perm(wg_cl_d1, seed=FRESH_SEEDS[0], alternative="greater"),
    }
    within_gene_stars_ge2 = _cs05_eval_subset(val_path_2s, dw_2s.to_numpy(), br_2s.to_numpy(), group_col="gene_name")

    # 4. Conservative AA substitution matching (BLOSUM62 >= 0 ONLY!)
    val_path_cons = val_path[val_path["blosum62"] >= 0].copy()
    dw_cons = (val_path_cons["evo2_mean_probe"] >= 0.70) & (val_path_cons["pct_protein_unsup_mean"] <= 0.40)
    br_cons = (val_path_cons["evo2_mean_probe"] >= 0.70) & (val_path_cons["pct_protein_unsup_mean"] >= 0.65)
    blosum_ge0_cluster = _cs05_eval_subset(
        val_path_cons, dw_cons.to_numpy(), br_cons.to_numpy(), group_col="gene_homology_cluster"
    )
    blosum_ge0_within_gene = _cs05_eval_subset(
        val_path_cons, dw_cons.to_numpy(), br_cons.to_numpy(), group_col="gene_name"
    )

    # Exact integer BLOSUM62-bin matched within-cluster contrast across ALL pathogenic variants
    dw_all = val_path[dw_std]
    br_all = val_path[br_std]
    blos_cl_deltas = []
    for cid in sorted(set(dw_all["gene_homology_cluster"]) & set(br_all["gene_homology_cluster"])):
        d_sub = dw_all[dw_all["gene_homology_cluster"] == cid]
        b_sub = br_all[br_all["gene_homology_cluster"] == cid]
        diffs, wts = [], []
        for bval, dg in d_sub.groupby("blosum62"):
            bg = b_sub[b_sub["blosum62"] == bval]
            if len(dg) >= 1 and len(bg) >= 1:
                diffs.append(float(dg["is_splice_boundary_3bp"].mean() - bg["is_splice_boundary_3bp"].mean()))
                wts.append(len(dg))
        if diffs:
            w = np.asarray(wts, dtype=np.float64)
            blos_cl_deltas.append(float(np.sum(np.asarray(diffs) * w) / np.sum(w)))
    exact_blosum_matched_cluster = sign_flip_perm(np.asarray(blos_cl_deltas), seed=FRESH_SEEDS[0], alternative="greater")

    # 5. Coding-strand specificity control: 0 bp donor (-1G vs non-G) vs 0 bp acceptor vs benign at 0 bp donor
    def _d0_stats(sub: pd.DataFrame) -> dict[str, Any]:
        d0 = sub[sub["dist_to_donor_bp"] == 0]
        a0 = sub[sub["dist_to_acceptor_bp"] == 0]
        n_d0 = int(len(d0))
        n_m1g = int(d0["is_minus1G"].sum())
        n_nonG = n_d0 - n_m1g
        n_a0 = int(len(a0))
        return {
            "n_total": int(len(sub)),
            "donor0bp_n": n_d0,
            "donor0bp_rate": round(float(n_d0 / len(sub)), 6) if len(sub) else None,
            "donor0bp_minus1G_n": n_m1g,
            "donor0bp_nonG_n": n_nonG,
            "donor0bp_minus1G_frac": round(float(n_m1g / n_d0), 6) if n_d0 else None,
            "donor0bp_minus1G_mean_evo2": round(float(d0.loc[d0["is_minus1G"] == 1, "evo2_mean_probe"].mean()), 6)
            if n_m1g
            else None,
            "donor0bp_nonG_mean_evo2": round(float(d0.loc[d0["is_minus1G"] == 0, "evo2_mean_probe"].mean()), 6)
            if n_nonG
            else None,
            "acceptor0bp_n": n_a0,
            "acceptor0bp_rate": round(float(n_a0 / len(sub)), 6) if len(sub) else None,
            "acceptor0bp_mean_evo2": round(float(a0["evo2_mean_probe"].mean()), 6) if n_a0 else None,
        }

    st_dw = _d0_stats(val_path[dw_std])
    st_strict = _d0_stats(val_path[dw_strict])
    st_br = _d0_stats(val_path[br_std])
    st_ben = _d0_stats(val_ben)
    st_all_path = _d0_stats(val_path)

    # Fisher ORs comparing DNA_win vs Both_right for: 0bp donor (-1G), 0bp donor (non-G), 0bp acceptor
    def _or_fisher(pos1: int, tot1: int, pos2: int, tot2: int) -> dict[str, Any]:
        neg1, neg2 = tot1 - pos1, tot2 - pos2
        or_v = float((pos1 * neg2) / (neg1 * pos2)) if (neg1 > 0 and pos2 > 0) else float(
            ((pos1 + 0.5) * (neg2 + 0.5)) / ((neg1 + 0.5) * (pos2 + 0.5))
        )
        _, p = stats.fisher_exact([[pos1, neg1], [pos2, neg2]], alternative="greater")
        return {"table": [pos1, neg1, pos2, neg2], "odds_ratio": round(or_v, 6), "fisher_p": float(f"{p:.6e}")}

    # Benign at 0 bp donor: how many are DNA_win FPs (evo2>=0.70, prot<=0.40) split by -1G vs non-G?
    ben_d0 = val_ben[val_ben["dist_to_donor_bp"] == 0]
    ben_d0_m1g = ben_d0[ben_d0["is_minus1G"] == 1]
    ben_d0_nonG = ben_d0[ben_d0["is_minus1G"] == 0]

    specificity = {
        "DNA_win_pathogenic": st_dw,
        "DNA_win_strict_pathogenic": st_strict,
        "Both_right_pathogenic": st_br,
        "All_pathogenic": st_all_path,
        "Benign_all": st_ben,
        "OR_DNA_win_vs_Both_right_donor0bp_all": _or_fisher(
            st_dw["donor0bp_n"], st_dw["n_total"], st_br["donor0bp_n"], st_br["n_total"]
        ),
        "OR_DNA_win_vs_Both_right_donor0bp_minus1G": _or_fisher(
            st_dw["donor0bp_minus1G_n"], st_dw["n_total"], st_br["donor0bp_minus1G_n"], st_br["n_total"]
        ),
        "OR_DNA_win_vs_Both_right_donor0bp_nonG": _or_fisher(
            st_dw["donor0bp_nonG_n"], st_dw["n_total"], st_br["donor0bp_nonG_n"], st_br["n_total"]
        ),
        "OR_DNA_win_vs_Both_right_acceptor0bp": _or_fisher(
            st_dw["acceptor0bp_n"], st_dw["n_total"], st_br["acceptor0bp_n"], st_br["n_total"]
        ),
        "OR_donor0bp_minus1G_pathogenic_vs_benign_within_donor0bp": _or_fisher(
            st_dw["donor0bp_minus1G_n"], st_dw["donor0bp_n"], st_ben["donor0bp_minus1G_n"], st_ben["donor0bp_n"]
        ),
        "benign_at_donor0bp_breakdown": {
            "total_benign_donor0bp": int(len(ben_d0)),
            "minus1G_n": int(len(ben_d0_m1g)),
            "minus1G_frac_evo2_ge_070": round(float((ben_d0_m1g["evo2_mean_probe"] >= 0.70).mean()), 6)
            if len(ben_d0_m1g)
            else None,
            "nonG_n": int(len(ben_d0_nonG)),
            "nonG_frac_evo2_ge_070": round(float((ben_d0_nonG["evo2_mean_probe"] >= 0.70).mean()), 6)
            if len(ben_d0_nonG)
            else None,
        },
    }

    # 6. Strict threshold sensitivity + validation-only percentiles + EVEE folds {2,3,4} only
    all4_le45 = (
        (val_path["pct_ESM1b"] <= 0.45)
        & (val_path["pct_GEMME"] <= 0.45)
        & (val_path["pct_EVE"] <= 0.45)
        & (val_path["pct_PoET"] <= 0.45)
    )
    thresholds = {
        "evee_ge080_protmean_le035": _cs05_eval_subset(
            val_path,
            ((val_path["evo2_mean_probe"] >= 0.80) & (val_path["pct_protein_unsup_mean"] <= 0.35)).to_numpy(),
            br_std.to_numpy(),
        ),
        "evee_ge065_protmean_le045": _cs05_eval_subset(
            val_path,
            ((val_path["evo2_mean_probe"] >= 0.65) & (val_path["pct_protein_unsup_mean"] <= 0.45)).to_numpy(),
            br_std.to_numpy(),
        ),
        "evee_ge070_all4_models_individually_le045": _cs05_eval_subset(
            val_path,
            ((val_path["evo2_mean_probe"] >= 0.70) & all4_le45).to_numpy(),
            br_std.to_numpy(),
        ),
        "evee_ge080_all4_models_individually_le045": _cs05_eval_subset(
            val_path,
            ((val_path["evo2_mean_probe"] >= 0.80) & all4_le45).to_numpy(),
            br_std.to_numpy(),
        ),
    }

    # Extra anti-leakage check: recompute pct_* strictly within validation ONLY (zero exploration variants in ranking)
    val_rerank = val.copy()
    for mcol in ("ESM1b_path", "GEMME_path", "EVE_path", "PoET_path"):
        arr = val_rerank[mcol].to_numpy(dtype=np.float64)
        val_rerank[f"valonly_pct_{mcol}"] = stats.rankdata(arr, method="average") / (len(arr) + 1.0)
    val_rerank["valonly_prot_mean"] = val_rerank[
        ["valonly_pct_ESM1b_path", "valonly_pct_GEMME_path", "valonly_pct_EVE_path", "valonly_pct_PoET_path"]
    ].mean(axis=1)
    vp_rr = val_rerank[val_rerank["label"] == 1].copy()
    thresholds["val_only_reranked_percentiles"] = _cs05_eval_subset(
        vp_rr,
        ((vp_rr["evo2_mean_probe"] >= 0.70) & (vp_rr["valonly_prot_mean"] <= 0.40)).to_numpy(),
        ((vp_rr["evo2_mean_probe"] >= 0.70) & (vp_rr["valonly_prot_mean"] >= 0.65)).to_numpy(),
    )

    # Extra fold check: validation variants strictly in EVEE folds {2, 3, 4}
    vp_f234 = val_path[val_path["full_gene_mean_fold"].isin([2, 3, 4])].copy()
    thresholds["evee_folds_234_only"] = _cs05_eval_subset(
        vp_f234,
        ((vp_f234["evo2_mean_probe"] >= 0.70) & (vp_f234["pct_protein_unsup_mean"] <= 0.40)).to_numpy(),
        ((vp_f234["evo2_mean_probe"] >= 0.70) & (vp_f234["pct_protein_unsup_mean"] >= 0.65)).to_numpy(),
    )

    # Extra anti-leakage check: drop ALL 14 shared protein_ids (overlapping genomic loci)
    exp_prots = set(cv.loc[cv["split"] == "exploration", "protein_id"].dropna())
    vp_noshared = val_path[~val_path["protein_id"].isin(exp_prots)].copy()
    thresholds["dropping_all_shared_protein_ids"] = _cs05_eval_subset(
        vp_noshared,
        ((vp_noshared["evo2_mean_probe"] >= 0.70) & (vp_noshared["pct_protein_unsup_mean"] <= 0.40)).to_numpy(),
        ((vp_noshared["evo2_mean_probe"] >= 0.70) & (vp_noshared["pct_protein_unsup_mean"] >= 0.65)).to_numpy(),
    )

    # Independent cs05 composition_null verification (fresh seeds + clean protein_id drop)
    exp_cv = cv[(cv["split"] == "exploration") & (cv["dist_to_splice_bp"] >= 0)].copy()
    exp_cv["is_minus1G"] = (
        (exp_cv["dist_to_donor_bp"] == 0)
        & (((exp_cv["strand"] == "+") & (exp_cv["ref_nt"] == "G")) | ((exp_cv["strand"] == "-") & (exp_cv["ref_nt"] == "C")))
    ).astype(int)
    pi_exp = float(exp_cv["label"].mean())

    def _cs05_comp_mats(df_split: pd.DataFrame) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        gcnt = df_split.groupby("gene_name")["label"].agg(["count", "sum"])
        ntot = df_split["gene_name"].map(gcnt["count"]).to_numpy(dtype=np.float64)
        npath = df_split["gene_name"].map(gcnt["sum"]).to_numpy(dtype=np.float64)
        lbl = df_split["label"].to_numpy(dtype=np.float64)
        loo_prev = (npath - lbl + 5.0 * pi_exp) / (ntot - 1.0 + 5.0)
        sub = df_split.copy()
        sub["_loo_prev"] = loo_prev
        sub = sub[sub["label"] == 1].reset_index(drop=True)
        n = len(sub)
        Xc = np.zeros((n, 48), dtype=np.float64)
        aa_map = {a: i for i, a in enumerate(AA_ALPHABET)}
        for i, (w, m) in enumerate(zip(sub["wt_aa"].astype(str), sub["mut_aa"].astype(str), strict=False)):
            if w in aa_map:
                Xc[i, aa_map[w]] = 1.0
            if m in aa_map:
                Xc[i, 20 + aa_map[m]] = 1.0
        Xc[:, 40] = sub["blosum62"].fillna(0.0).to_numpy(dtype=np.float64)
        Xc[:, 41] = sub["grantham_dist"].fillna(0.0).to_numpy(dtype=np.float64)
        Xc[:, 42] = sub["gc_delta"].fillna(0.0).to_numpy(dtype=np.float64)
        Xc[:, 43] = sub["is_transition"].fillna(0.0).to_numpy(dtype=np.float64)
        Xc[:, 44] = np.log1p(np.maximum(sub["exon_len_bp"].fillna(0.0).to_numpy(dtype=np.float64), 0.0))
        Xc[:, 45] = np.log1p(np.maximum(sub["n_exons"].fillna(0.0).to_numpy(dtype=np.float64), 0.0))
        Xc[:, 46] = np.log1p(np.maximum(sub["seq_len"].fillna(0.0).to_numpy(dtype=np.float64), 0.0))
        Xc[:, 47] = sub["_loo_prev"].to_numpy(dtype=np.float64)

        Xr = np.column_stack(
            [
                sub["is_splice_donor_1bp"].to_numpy(dtype=np.float64),
                sub["is_splice_boundary_3bp"].to_numpy(dtype=np.float64),
                sub["is_splice_proximal_10bp"].to_numpy(dtype=np.float64),
                1.0 / (1.0 + np.maximum(sub["dist_to_donor_bp"].to_numpy(dtype=np.float64), 0.0)),
                1.0 / (1.0 + np.maximum(sub["dist_to_acceptor_bp"].to_numpy(dtype=np.float64), 0.0)),
                sub["is_minus1G"].to_numpy(dtype=np.float64),
            ]
        )
        y = sub["dna_minus_protein_pct"].to_numpy(dtype=np.float64)
        return Xc, Xr, y

    Xc_tr5, Xr_tr5, y_tr5 = _cs05_comp_mats(exp_cv)
    Xc_ev5, Xr_ev5, y_ev5 = _cs05_comp_mats(val)
    Xc_tr5_c, Xr_tr5_c, y_tr5_c = _cs05_comp_mats(exp_cv[~exp_cv["protein_id"].isin(exp_prots & set(val["protein_id"].dropna()))])
    Xc_ev5_c, Xr_ev5_c, y_ev5_c = _cs05_comp_mats(val[~val["protein_id"].isin(exp_prots)])

    comp_null_cs05 = {
        "seed_999001": ridge_r2_lift_audit(Xc_tr5, Xr_tr5, y_tr5, Xc_ev5, Xr_ev5, y_ev5, ridge_alpha=20.0, n_perm=500, seed=FRESH_SEEDS[0]),
        "seed_314159": ridge_r2_lift_audit(Xc_tr5, Xr_tr5, y_tr5, Xc_ev5, Xr_ev5, y_ev5, ridge_alpha=20.0, n_perm=500, seed=FRESH_SEEDS[1]),
        "dropping_all_shared_protein_ids": ridge_r2_lift_audit(
            Xc_tr5_c, Xr_tr5_c, y_tr5_c, Xc_ev5_c, Xr_ev5_c, y_ev5_c, ridge_alpha=20.0, n_perm=500, seed=FRESH_SEEDS[0]
        ),
    }

    return {
        "primary_fresh_seeds": primary,
        "clinvar_stars_ge_2": stars_ge2,
        "exact_within_gene_pairing": within_gene,
        "exact_within_gene_collapsed_to_cluster": within_gene_collapsed_to_cluster,
        "exact_within_gene_stars_ge_2": within_gene_stars_ge2,
        "conservative_aa_blosum62_ge_0_cluster": blosum_ge0_cluster,
        "conservative_aa_blosum62_ge_0_within_gene": blosum_ge0_within_gene,
        "exact_blosum62_bin_matched_cluster": exact_blosum_matched_cluster,
        "coding_strand_specificity_control": specificity,
        "threshold_and_leakage_sensitivity": thresholds,
        "composition_null_independent_audit": comp_null_cs05,
    }


# =============================================================================
# 4. INDEPENDENT AUDIT OF FALSIFIED HYPOTHESES (CS01, CS02, CS04, CS06)
# =============================================================================


def audit_falsified_cases(repo_root: Path, pg: pd.DataFrame, cv: pd.DataFrame) -> dict[str, Any]:
    # --- CS01 ---
    val_cs01 = pg[
        (pg["split"] == "validation")
        & (pg["coarse_selection_type"].isin(NON_STAB_TYPES))
        & (pg["pdb_mapped"] == 1)
        & np.isfinite(pg["adv_gemme_over_esmif1"])
    ].copy()
    val_cs01["pdb_missing_context"] = (
        (val_cs01["pdb_metal_shell"] == 1)
        | (val_cs01["pdb_cofactor_shell"] == 1)
        | (val_cs01["pdb_oligomer_interface"] == 1)
    ).astype(int)

    cs01_primary = summarize_contrast(val_cs01, flag_col="pdb_missing_context", value_col="adv_gemme_over_esmif1")
    cs01_mpnn = summarize_contrast(val_cs01, flag_col="pdb_missing_context", value_col="adv_gemme_over_mpnn")
    cs01_signed = summarize_contrast(val_cs01, flag_col="pdb_missing_context", value_col="signed_esmif1_minus_gemme")
    cs01_sign_inv = summarize_contrast(val_cs01, flag_col="pdb_missing_context", value_col="flag_struct_sign_inversion")

    # Inspect WHY pdb_metal_shell had -0.161 in validation!
    metal_cl_map, metal_assay_df = rsa_matched_cluster_deltas(
        val_cs01, flag_col="pdb_metal_shell", value_col="adv_gemme_over_esmif1"
    )
    metal_details: list[dict[str, Any]] = []
    for rec in metal_assay_df.to_dict("records"):
        sub = val_cs01[val_cs01["DMS_id"] == rec["DMS_id"]]
        m_pos = sub[sub["pdb_metal_shell"] == 1]
        m_ctrl = sub[sub["pdb_metal_shell"] == 0]
        rec.update(
            {
                "delta": round(float(rec["delta"]), 6),
                "pos_mean_adv": round(float(rec["pos_mean"]), 6),
                "ctrl_mean_adv": round(float(rec["ctrl_mean"]), 6),
                "metal_mean_err_esmif1": round(float(m_pos["err_esmif1"].mean()), 4),
                "ctrl_mean_err_esmif1": round(float(m_ctrl["err_esmif1"].mean()), 4),
                "metal_mean_err_gemme": round(float(m_pos["err_gemme"].mean()), 4),
                "ctrl_mean_err_gemme": round(float(m_ctrl["err_gemme"].mean()), 4),
                "metal_mean_rsa": round(float(m_pos["af2_rsa"].mean()), 4),
                "metal_mean_signed_if1_minus_gemme": round(float(m_pos["signed_esmif1_minus_gemme"].mean()), 4),
                "metal_mean_z_dms": round(float(m_pos["z_dms"].mean()), 4),
                "metal_mean_z_esmif1": round(float(m_pos["z_ESM-IF1"].mean()), 4),
                "metal_mean_z_gemme": round(float(m_pos["z_GEMME"].mean()), 4),
            }
        )
        metal_details.append(rec)
    metal_details.sort(key=lambda d: d["delta"])

    # Independently verify cs01 paired Expression/Stability vs Activity/Binding/Fitness trade-off
    paired_df = pd.read_csv(repo_root / "data/processed/campaign01/proteingym_paired_assays.csv.gz")
    val_paired = paired_df[paired_df["split"] == "validation"].copy()
    paired_protein_rows: list[dict[str, Any]] = []
    cl_tradeoff_first: dict[str, list[tuple[float, float, float, int]]] = defaultdict(list)
    cl_tradeoff_allpairs: dict[str, list[tuple[float, float, int]]] = defaultdict(list)
    for (cid, uid), grp in val_paired.groupby(["homology_cluster", "UniProt_ID"], sort=True):
        expr_ids = sorted(grp.loc[grp["coarse_selection_type"].isin(EXPR_STAB_TYPES), "DMS_id"].unique())
        func_ids = sorted(grp.loc[grp["coarse_selection_type"].isin(NON_STAB_TYPES), "DMS_id"].unique())
        if not expr_ids or not func_ids:
            continue
        for eid, fid in [(e, f) for e in expr_ids for f in func_ids]:
            edf = grp[grp["DMS_id"] == eid][["mutant", "z_dms"]].rename(columns={"z_dms": "z_expr"})
            fdf = grp[grp["DMS_id"] == fid][["mutant", "z_dms", "z_ESM-IF1", "z_GEMME", "z_ProteinMPNN"]]
            m = fdf.merge(edf, on="mutant", how="inner")
            m = m[np.isfinite(m["z_dms"]) & np.isfinite(m["z_expr"]) & np.isfinite(m["z_ESM-IF1"]) & np.isfinite(m["z_GEMME"])]
            to = m[(m["z_dms"] < -0.75) & (m["z_expr"] > 0.25)]
            ds = m[(m["z_dms"] < -0.75) & (m["z_expr"] < -0.75)]
            if len(to) >= 5:
                if1_m = float(to["z_ESM-IF1"].mean())
                gem_m = float(to["z_GEMME"].mean())
                mpnn_m = float(to["z_ProteinMPNN"].mean()) if to["z_ProteinMPNN"].notna().any() else float("nan")
                cl_tradeoff_allpairs[str(cid)].append((if1_m, gem_m, int(len(to))))
                if eid == expr_ids[0] and fid == func_ids[0]:
                    cl_tradeoff_first[str(cid)].append((if1_m, gem_m, mpnn_m, int(len(to))))
                    paired_protein_rows.append(
                        {
                            "homology_cluster": str(cid),
                            "UniProt_ID": str(uid),
                            "expr_DMS_id": eid,
                            "func_DMS_id": fid,
                            "n_tradeoff_variants": int(len(to)),
                            "n_destab_variants": int(len(ds)),
                            "tradeoff_z_esmif1": round(if1_m, 4),
                            "tradeoff_z_gemme": round(gem_m, 4),
                            "tradeoff_diff_if1_minus_gemme": round(if1_m - gem_m, 4),
                            "destab_z_esmif1": round(float(ds["z_ESM-IF1"].mean()), 4) if len(ds) >= 5 else None,
                            "destab_z_gemme": round(float(ds["z_GEMME"].mean()), 4) if len(ds) >= 5 else None,
                        }
                    )
    cids_p = sorted(cl_tradeoff_first.keys())
    diffs_first = np.array(
        [np.mean([e[0] for e in cl_tradeoff_first[c]]) - np.mean([e[1] for e in cl_tradeoff_first[c]]) for c in cids_p],
        dtype=np.float64,
    )
    diffs_allp = np.array(
        [np.mean([e[0] for e in cl_tradeoff_allpairs[c]]) - np.mean([e[1] for e in cl_tradeoff_allpairs[c]]) for c in sorted(cl_tradeoff_allpairs.keys())],
        dtype=np.float64,
    )

    # --- CS02 ---
    val_cs02 = pg[
        (pg["split"] == "validation")
        & (pg["coarse_selection_type"].isin(NON_STAB_TYPES))
        & np.isfinite(pg["af2_rsa"])
        & (pg["af2_rsa"] < 0.15)
        & np.isfinite(pg["adv_gemme_over_esmif1"])
    ].copy()
    buried_edges = (0.0, 0.03, 0.08, 0.151)
    cs02_primary = summarize_contrast(
        val_cs02, flag_col="af2_is_buried_polar", value_col="adv_gemme_over_esmif1", rsa_edges=buried_edges
    )
    cs02_signed = summarize_contrast(
        val_cs02, flag_col="af2_is_buried_polar", value_col="signed_esmif1_minus_gemme", rsa_edges=buried_edges
    )
    cs02_sign_inv = summarize_contrast(
        val_cs02, flag_col="af2_is_buried_polar", value_col="flag_struct_sign_inversion", rsa_edges=buried_edges
    )

    # --- CS04 ---
    val_cs04 = pg[
        (pg["split"] == "validation")
        & (pg["coarse_selection_type"].isin(NON_STAB_TYPES))
        & np.isfinite(pg["af2_dist_to_func_site"])
        & np.isfinite(pg["min_err_all4"])
    ].copy()
    val_cs04["is_mid_shell"] = ((val_cs04["af2_dist_to_func_site"] > 8.0) & (val_cs04["af2_dist_to_func_site"] <= 20.0)).astype(int)
    val_cs04["is_distal_gt20"] = (val_cs04["af2_dist_to_func_site"] > 20.0).astype(int)
    cs04_primary = summarize_contrast(val_cs04, flag_col="is_mid_shell", value_col="min_err_all4")
    cs04_fb = summarize_contrast(val_cs04, flag_col="is_mid_shell", value_col="flag_universal_false_benign")
    cs04_distal = summarize_contrast(val_cs04, flag_col="is_distal_gt20", value_col="min_err_all4")
    # Check whether distal >20 A signal disappears when excluding IDRs (af2_is_idr == 0)
    cs04_distal_no_idr = summarize_contrast(
        val_cs04[val_cs04["af2_is_idr"] == 0], flag_col="is_distal_gt20", value_col="min_err_all4"
    )

    # --- CS06 ---
    val_cv = cv[(cv["split"] == "validation") & (cv["dist_to_splice_bp"] >= 0)].copy()
    exp_cv = cv[(cv["split"] == "exploration") & (cv["dist_to_splice_bp"] >= 0)].copy()
    pi_exp = float(exp_cv["label"].mean())
    # LOO empirical-Bayes smoothed gene prevalence
    g_cnt = val_cv.groupby("gene_name")["label"].agg(["count", "sum"])
    val_cv["gene_n_tot"] = val_cv["gene_name"].map(g_cnt["count"])
    val_cv["gene_n_path"] = val_cv["gene_name"].map(g_cnt["sum"])
    val_cv["gene_prev_loo"] = (val_cv["gene_n_path"] - val_cv["label"] + 5.0 * pi_exp) / (val_cv["gene_n_tot"] - 1.0 + 5.0)
    val_cv["gene_prev_raw"] = val_cv["gene_n_path"] / val_cv["gene_n_tot"]

    val_path = val_cv[val_cv["label"] == 1].copy()
    val_ben = val_cv[val_cv["label"] == 0].copy()
    dw_mask = (val_path["evo2_mean_probe"] >= 0.70) & (val_path["pct_protein_unsup_mean"] <= 0.40)
    dw_path = val_path[dw_mask].copy()
    dw_deep = dw_path[dw_path["is_splice_proximal_10bp"] == 0].copy()
    dw_splice10 = dw_path[dw_path["is_splice_proximal_10bp"] == 1].copy()

    cl_fracs = dw_path.groupby("gene_homology_cluster")["is_splice_proximal_10bp"].mean().sort_index().to_numpy()
    cs06_perm_s0 = sign_flip_perm(cl_fracs - 0.50, seed=FRESH_SEEDS[0], alternative="greater")
    cs06_perm_s1 = sign_flip_perm(cl_fracs - 0.50, seed=FRESH_SEEDS[1], alternative="greater")

    ben_dna_fp = val_ben[(val_ben["evo2_mean_probe"] >= 0.70) & (val_ben["pct_protein_unsup_mean"] <= 0.40)]
    ben_prot_fp = val_ben[(val_ben["evo2_mean_probe"] <= 0.30) & (val_ben["pct_protein_unsup_mean"] >= 0.65)]
    ben_fp_by_gene = ben_dna_fp.groupby("gene_name").size().to_dict()

    # Top 20 deep-exonic (>10 bp) validation genes in DNA_win
    top_deep_genes: list[dict[str, Any]] = []
    for gname, g in dw_deep.groupby("gene_name"):
        top_deep_genes.append(
            {
                "gene_name": str(gname),
                "gene_homology_cluster": str(g["gene_homology_cluster"].iloc[0]),
                "n_deep_dna_win": int(len(g)),
                "n_gene_total_variants": int(g["gene_n_tot"].iloc[0]),
                "n_gene_pathogenic": int(g["gene_n_path"].iloc[0]),
                "n_gene_benign": int(g["gene_n_tot"].iloc[0] - g["gene_n_path"].iloc[0]),
                "gene_pathogenic_prev_raw": round(float(g["gene_prev_raw"].iloc[0]), 4),
                "gene_benign_dna_fp_count": int(ben_fp_by_gene.get(str(gname), 0)),
                "mean_blosum62": round(float(g["blosum62"].mean()), 3),
                "mean_pct_cadd": round(float(g["pct_CADD"].mean()), 3) if g["pct_CADD"].notna().any() else None,
                "mean_pct_revel": round(float(g["pct_REVEL"].mean()), 3) if g["pct_REVEL"].notna().any() else None,
                "mean_evo2": round(float(g["evo2_mean_probe"].mean()), 3),
                "mean_prot_unsup": round(float(g["pct_protein_unsup_mean"].mean()), 3),
                "frac_stars_ge2": round(float((g["stars"] >= 2).mean()), 3),
            }
        )
    top_deep_genes.sort(key=lambda d: (-d["n_deep_dna_win"], -d["gene_pathogenic_prev_raw"]))

    # Concentration & composition stats for deep-exonic DNA_win
    deep_gene_counts = dw_deep["gene_name"].value_counts()
    top10_share = float(deep_gene_counts.head(10).sum() / len(dw_deep))
    top20_share = float(deep_gene_counts.head(20).sum() / len(dw_deep))
    high_prev_gt80_share = float((dw_deep["gene_prev_raw"] >= 0.80).mean())
    splice10_high_prev_gt80_share = float((dw_splice10["gene_prev_raw"] >= 0.80).mean())
    deep_stars_ge2 = float((dw_deep["stars"] >= 2).mean())
    splice10_stars_ge2 = float((dw_splice10["stars"] >= 2).mean())

    # Compare stored metrics.json vs independently recomputed primary metrics
    stored_diffs: dict[str, Any] = {}
    for cid_dir, key, indep_val in [
        ("cs01_apo_monomer_blindness", "val_cluster_mean_adv_gemme_over_esmif1", cs01_primary["mean"]),
        ("cs01_apo_monomer_blindness", "val_cluster_mean_adv_gemme_over_mpnn", cs01_mpnn["mean"]),
        ("cs01_apo_monomer_blindness", "val_cluster_mean_signed_esmif1_minus_gemme", cs01_signed["mean"]),
        ("cs01_apo_monomer_blindness", "val_submech_pdb_metal_shell_delta", round(float(np.mean([v["delta"] for v in metal_cl_map.values()])), 6)),
        ("cs01_apo_monomer_blindness", "val_paired_tradeoff_esmif1_minus_gemme", round(float(np.mean(diffs_first)), 6)),
        ("cs02_buried_polar_frustration", "val_cluster_mean_adv_gemme_over_esmif1", cs02_primary["mean"]),
        ("cs04_allosteric_shell_blindspot", "val_cluster_mean_min_err_all4_delta", cs04_primary["mean"]),
        ("cs04_allosteric_shell_blindspot", "val_cluster_mean_univ_fb_delta", cs04_fb["mean"]),
        ("cs06_splice_sufficiency_audit", "val_cluster_mean_frac_within_10bp", round(float(np.mean(cl_fracs)), 6)),
        ("cs06_splice_sufficiency_audit", "val_benign_fp_asymmetry_ratio", round(float(len(ben_dna_fp) / max(len(ben_prot_fp), 1)), 6)),
    ]:
        mpath = repo_root / "case_studies" / cid_dir / "metrics.json"
        stored = float(json.loads(mpath.read_text(encoding="utf-8"))[key])
        stored_diffs[f"{cid_dir}:{key}"] = {
            "stored": stored,
            "independent": indep_val,
            "abs_diff": round(abs(stored - float(indep_val)), 8),
        }

    return {
        "stored_vs_independent_parity": stored_diffs,
        "cs01_audit": {
            "primary_adv_gemme_over_esmif1": cs01_primary,
            "mpnn_adv_gemme_over_mpnn": cs01_mpnn,
            "secondary_signed_esmif1_minus_gemme": cs01_signed,
            "secondary_sign_inversion_delta": cs01_sign_inv,
            "pdb_metal_shell_cluster_mean": round(float(np.mean([v["delta"] for v in metal_cl_map.values()])), 6),
            "pdb_metal_shell_n_clusters": len(metal_cl_map),
            "pdb_metal_shell_assay_breakdown": metal_details,
            "paired_tradeoff_first_pair_per_protein": {
                "n_clusters": len(cids_p),
                "n_variants": int(sum(e[3] for c in cids_p for e in cl_tradeoff_first[c])),
                "stats_seed_999001": sign_flip_perm(diffs_first, seed=FRESH_SEEDS[0], alternative="greater"),
                "stats_seed_314159": sign_flip_perm(diffs_first, seed=FRESH_SEEDS[1], alternative="greater"),
                "protein_breakdown": paired_protein_rows,
            },
            "paired_tradeoff_all_pairs_sensitivity": sign_flip_perm(diffs_allp, seed=FRESH_SEEDS[0], alternative="greater"),
        },
        "cs02_audit": {
            "primary_adv_gemme_over_esmif1": cs02_primary,
            "secondary_signed_esmif1_minus_gemme": cs02_signed,
            "secondary_sign_inversion_delta": cs02_sign_inv,
        },
        "cs04_audit": {
            "primary_mid_shell_min_err_all4": cs04_primary,
            "mid_shell_univ_fb_delta": cs04_fb,
            "distal_gt20_min_err_all4": cs04_distal,
            "distal_gt20_excluding_idrs_min_err_all4": cs04_distal_no_idr,
        },
        "cs06_audit": {
            "n_dna_win_clusters": int(len(cl_fracs)),
            "n_dna_win_variants": int(len(dw_path)),
            "val_cluster_mean_frac_within_10bp": round(float(np.mean(cl_fracs)), 6),
            "val_variant_frac_within_10bp": round(float(dw_path["is_splice_proximal_10bp"].mean()), 6),
            "val_deep_exonic_gt10bp_fraction": round(float(1.0 - dw_path["is_splice_proximal_10bp"].mean()), 6),
            "perm_vs_0_50_seed_999001": cs06_perm_s0,
            "perm_vs_0_50_seed_314159": cs06_perm_s1,
            "benign_dna_fp_count": int(len(ben_dna_fp)),
            "benign_prot_fp_count": int(len(ben_prot_fp)),
            "benign_fp_asymmetry_ratio": round(float(len(ben_dna_fp) / max(len(ben_prot_fp), 1)), 6),
            "deep_exonic_n_unique_genes": int(dw_deep["gene_name"].nunique()),
            "deep_exonic_top10_genes_variant_share": round(top10_share, 4),
            "deep_exonic_top20_genes_variant_share": round(top20_share, 4),
            "deep_exonic_frac_in_ge80pct_path_genes": round(high_prev_gt80_share, 4),
            "splice10bp_frac_in_ge80pct_path_genes": round(splice10_high_prev_gt80_share, 4),
            "deep_exonic_frac_stars_ge2": round(deep_stars_ge2, 4),
            "splice10bp_frac_stars_ge2": round(splice10_stars_ge2, 4),
            "top20_deep_exonic_dna_win_genes": top_deep_genes[:20],
        },
    }


def main() -> int:
    repo_root = find_repo_root()
    print("[1/4] Auditing homology-disjoint splits (ProteinGym + ClinVar)...", flush=True)
    hom = audit_homology_leakage(repo_root)

    print("[2/4] Loading processed tables & running adversarial stress-tests on cs03...", flush=True)
    pg = pd.read_csv(repo_root / "data/processed/campaign01/proteingym_site_table.csv.gz")
    cs03_res = audit_cs03(repo_root, pg)

    print("[3/4] Running adversarial stress-tests on cs05...", flush=True)
    cv = pd.read_csv(repo_root / "data/processed/campaign01/clinvar_dna_vs_protein.csv.gz")
    cs05_res = audit_cs05(cv)

    print("[4/4] Independently auditing falsified cases (cs01, cs02, cs04, cs06)...", flush=True)
    fals_res = audit_falsified_cases(repo_root, pg, cv)

    # Check exact parity for cs03 and cs05 primary metrics too
    cs03_stored = json.loads((repo_root / "case_studies/cs03_idr_msa_collapse_vs_plm/metrics.json").read_text())
    cs05_stored = json.loads((repo_root / "case_studies/cs05_dna_vs_protein_exonic_splicing/metrics.json").read_text())
    fals_res["stored_vs_independent_parity"]["cs03:val_cluster_mean_adv_esmc_over_gemme"] = {
        "stored": cs03_stored["val_cluster_mean_adv_esmc_over_gemme"],
        "independent": cs03_res["primary_fresh_seeds"]["adv_esmc_over_gemme"]["mean"],
        "abs_diff": round(
            abs(
                float(cs03_stored["val_cluster_mean_adv_esmc_over_gemme"])
                - float(cs03_res["primary_fresh_seeds"]["adv_esmc_over_gemme"]["mean"])
            ),
            8,
        ),
    }
    fals_res["stored_vs_independent_parity"]["cs05:val_cluster_mean_splice3bp_enrichment"] = {
        "stored": cs05_stored["val_cluster_mean_splice3bp_enrichment"],
        "independent": cs05_res["primary_fresh_seeds"]["splice3bp_paired_mean"],
        "abs_diff": round(
            abs(
                float(cs05_stored["val_cluster_mean_splice3bp_enrichment"])
                - float(cs05_res["primary_fresh_seeds"]["splice3bp_paired_mean"])
            ),
            8,
        ),
    }
    fals_res["stored_vs_independent_parity"]["cs05:val_donor1bp_odds_ratio"] = {
        "stored": cs05_stored["val_donor1bp_odds_ratio"],
        "independent": cs05_res["primary_fresh_seeds"]["donor1bp_odds_ratio"],
        "abs_diff": round(
            abs(
                float(cs05_stored["val_donor1bp_odds_ratio"])
                - float(cs05_res["primary_fresh_seeds"]["donor1bp_odds_ratio"])
            ),
            8,
        ),
    }

    report = {
        "validator_role": "independent_validator",
        "fresh_seeds": list(FRESH_SEEDS),
        "homology_leakage_audit": hom,
        "cs03_adversarial_stress_tests": cs03_res,
        "cs05_adversarial_stress_tests": cs05_res,
        "falsified_cases_audit": fals_res,
    }

    out_path = repo_root / "case_studies/campaign01_splits/independent_validation_report.json"
    out_path.write_text(json.dumps(report, indent=2, sort_keys=False) + "\n", encoding="utf-8")
    print(f"\nWrote independent validation report to {out_path}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
