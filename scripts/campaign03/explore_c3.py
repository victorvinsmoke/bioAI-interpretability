#!/usr/bin/env python3
"""Exploration-only circuit discovery for Campaign 03 (cs12-cs15).

IRON WALL: Strictly asserts `(split == "exploration").all()` on EVERY input
table and NPZ slice. NEVER touches `split == "validation"`.

Discovers and freezes:
  1. `data/processed/campaign03/exploration_probes.npz` (cs12):
       - Fitted L2-regularized linear probes (Ridge/Logistic, inner 5-fold GroupKFold
         by gene_homology_cluster) at every Evo 2 1B layer (0..24) and Evo 2 7B key
         layer ([3,10,17,23,24,25,26,27,30,31]):
           * `w_splice(l)`: canonical splice (<=3 bp) vs deep exon from dh_causal16(l)
           * `w_path_local(l)`: deep-exonic missense pathogenic vs benign from dh_causal16(l)
           * `w_gene_prior(l)`: -gnomad_loeuf from WT h_ref_win(l) (benign/WT only)
       - Also fits matched probes on untrained random-weight Evo 2 1B activations!
  2. `data/processed/campaign03/exploration_sae_circuits.json` (cs13 & cs14):
       - Reconstructs exploration-only dense slices for all 32,768 Layer-26 SAE latents.
       - Discovers and freezes:
           * `S_splice_k{10,25,50}`: top canonical splice (<=3 bp) vs deep-exon |df_peak|
           * `S_coding_k{10,25,50}`: top deep-exonic non-cryptic missense path vs ben |df_peak|
           * `S_gene_prior_k{10,25,50}`: top WT f_ref_win partial correlation with -gnomad_loeuf
             (residualizing GC, exon length, CpG O/E on exploration genes!)
       - Computes exploration mean vectors for mean-ablation & steering, plus active
         non-circuit latent pool for norm-matched random-SAE controls.
  3. `data/processed/campaign03/exploration_summary_c3.json`:
       - Complete exploration-only metrics used to set pre-registered hypothesis contracts.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from scipy import stats

SCRIPT_DIR = Path(__file__).resolve().parent
REPO_ROOT = SCRIPT_DIR.parents[1]

from bioai_interp.controls import benjamini_hochberg_fdr  # noqa: E402


def _auc_score(y: np.ndarray, s: np.ndarray) -> float:
    mask = np.isfinite(s) & np.isfinite(y)
    ym, sm = y[mask], s[mask]
    n1 = int(np.sum(ym == 1))
    n0 = int(np.sum(ym == 0))
    if n1 == 0 or n0 == 0:
        return float("nan")
    ranks = stats.rankdata(sm)
    return float((np.sum(ranks[ym == 1]) - n1 * (n1 + 1) / 2.0) / (n1 * n0))


def _group_kfold_indices(groups: np.ndarray, n_splits: int = 5) -> list[tuple[np.ndarray, np.ndarray]]:
    """Deterministic greedy balanced GroupKFold."""
    uniq, counts = np.unique(groups, return_counts=True)
    order = np.argsort(-counts, kind="mergesort")
    bins: list[list[Any]] = [[] for _ in range(n_splits)]
    sizes = np.zeros(n_splits, dtype=np.int64)
    for idx in order:
        b = int(np.argmin(sizes))
        bins[b].append(uniq[idx])
        sizes[b] += counts[idx]
    folds = []
    for b in range(n_splits):
        val_mask = np.isin(groups, bins[b])
        folds.append((np.flatnonzero(~val_mask), np.flatnonzero(val_mask)))
    return folds


def _fit_ridge_closed(X: np.ndarray, y: np.ndarray, alpha: float) -> tuple[np.ndarray, float, np.ndarray, np.ndarray]:
    """Fit standardized Ridge regression using dual/primal SVD formula (pure NumPy, fast)."""
    mu = X.mean(axis=0)
    sd = X.std(axis=0)
    sd = np.where(sd < 1e-8, 1.0, sd)
    Xs = (X - mu) / sd
    ym = float(y.mean())
    yc = y - ym
    n, d = Xs.shape
    if n < d:
        # Dual solution: w = Xs.T @ (Xs @ Xs.T + alpha*I)^-1 @ yc
        K = Xs @ Xs.T
        K[np.diag_indices(n)] += alpha
        dual = np.linalg.solve(K, yc)
        w = Xs.T @ dual
    else:
        A = Xs.T @ Xs
        A[np.diag_indices(d)] += alpha
        w = np.linalg.solve(A, Xs.T @ yc)
    return w.astype(np.float64), ym, mu.astype(np.float64), sd.astype(np.float64)


def _cv_ridge_select(
    X: np.ndarray,
    y: np.ndarray,
    groups: np.ndarray,
    alphas: list[float],
    *,
    is_binary: bool = False,
) -> dict[str, Any]:
    """Inner 5-fold GroupKFold Ridge (selecting alpha by CV AUROC or Spearman rho)."""
    folds = _group_kfold_indices(groups, n_splits=5)
    best_score = -1e9
    best_alpha = alphas[len(alphas) // 2]
    best_oof = np.zeros(len(y), dtype=np.float64)
    for a in alphas:
        oof = np.zeros(len(y), dtype=np.float64)
        for tr, va in folds:
            w, ym, mu, sd = _fit_ridge_closed(X[tr], y[tr], alpha=a)
            oof[va] = ((X[va] - mu) / sd) @ w + ym
        if is_binary:
            sc = _auc_score(y, oof)
        else:
            sc = float(stats.spearmanr(y, oof).statistic)
        if np.isfinite(sc) and sc > best_score:
            best_score = sc
            best_alpha = a
            best_oof = oof
    w_full, ym_full, mu_full, sd_full = _fit_ridge_closed(X, y, alpha=best_alpha)
    return {
        "alpha": float(best_alpha),
        "cv_score": float(best_score),
        "w": w_full.astype(np.float32),
        "b": float(ym_full),
        "mu": mu_full.astype(np.float32),
        "sd": sd_full.astype(np.float32),
        "oof": best_oof.astype(np.float32),
    }


def _reconstruct_csr_exp_only(
    indptr: np.ndarray,
    indices: np.ndarray,
    data: np.ndarray,
    exp_rows: np.ndarray,
    n_latents: int = 32768,
) -> np.ndarray:
    """Reconstruct [len(exp_rows), n_latents] float32 matrix strictly for exploration rows."""
    mat = np.zeros((len(exp_rows), n_latents), dtype=np.float32)
    for out_i, src_i in enumerate(exp_rows):
        s, e = int(indptr[src_i]), int(indptr[src_i + 1])
        if e > s:
            mat[out_i, indices[s:e].astype(np.int64)] = data[s:e].astype(np.float32)
    return mat


def _residualize(y: np.ndarray, C: np.ndarray) -> np.ndarray:
    X = np.column_stack([np.ones(len(y)), C])
    beta, _, _, _ = np.linalg.lstsq(X, y, rcond=None)
    return y - X @ beta


def _vec_corrs_mat(X: np.ndarray, y: np.ndarray) -> np.ndarray:
    """Fast vectorized Pearson correlations between each column of X and vector y."""
    yc = y - y.mean()
    yn = float(np.sqrt(np.sum(yc * yc)))
    if yn < 1e-12:
        return np.zeros(X.shape[1], dtype=np.float32)
    Xm = X - X.mean(axis=0, keepdims=True)
    xn = np.sqrt(np.sum(Xm * Xm, axis=0))
    valid = xn > 1e-12
    r = np.zeros(X.shape[1], dtype=np.float32)
    r[valid] = (Xm[:, valid].T @ yc) / (xn[valid] * yn)
    return r


def _discover_sae_circuits_exp(
    exp_m: pd.DataFrame,
    sae_npz: np.lib.npyio.NpzFile,
    exp_rows: np.ndarray,
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Discover S_splice, S_coding, S_gene_prior strictly on exploration rows."""
    assert (exp_m["split"] == "exploration").all()
    n_lat = int(sae_npz["n_latents"][0])
    rw_mat = _reconstruct_csr_exp_only(sae_npz["rw_indptr"], sae_npz["rw_indices"], sae_npz["rw_data"], exp_rows, n_lat)
    dp_mat = _reconstruct_csr_exp_only(sae_npz["dp_indptr"], sae_npz["dp_indices"], sae_npz["dp_data"], exp_rows, n_lat)
    dm_mat = _reconstruct_csr_exp_only(sae_npz["dm_indptr"], sae_npz["dm_indices"], sae_npz["dm_data"], exp_rows, n_lat)

    cats = exp_m["c3_category"].to_numpy()
    is_canon = np.isin(cats, ["canon_5ss_pat", "canon_3ss_pat", "canon_splice_ben"])
    is_canon_pat = np.isin(cats, ["canon_5ss_pat", "canon_3ss_pat"])
    is_deep_plain = np.isin(cats, ["deep_missense_ben", "deep_missense_pat"])
    is_deep_pat = cats == "deep_missense_pat"
    is_deep_ben = cats == "deep_missense_ben"

    # 1. S_splice: canonical splice (<=3 bp) vs deep-exon plain missense on |df_peak|
    abs_dp = np.abs(dp_mat)
    # Welch-style standardized mean diff (fast vectorized Cohen's d)
    pos_sp = abs_dp[is_canon]
    neg_sp = abs_dp[is_deep_plain]
    mean_pos_sp = pos_sp.mean(axis=0)
    mean_neg_sp = neg_sp.mean(axis=0)
    pool_sd_sp = np.sqrt(0.5 * (pos_sp.var(axis=0) + neg_sp.var(axis=0)) + 1e-8)
    d_sp = (mean_pos_sp - mean_neg_sp) / pool_sd_sp
    # Require active in at least 5% of canonical splice variants
    freq_sp = (pos_sp > 0.05).mean(axis=0)
    d_sp_masked = np.where(freq_sp >= 0.05, d_sp, -1e9)
    sp_rank = np.argsort(-d_sp_masked)
    s_splice_50 = [int(x) for x in sp_rank[:50]]
    # Also compute p-values for BH-FDR discovery summary (top 500 candidates or active)
    active_sp = np.flatnonzero(freq_sp >= 0.05)
    t_sp = (mean_pos_sp[active_sp] - mean_neg_sp[active_sp]) / np.sqrt(
        pos_sp.var(axis=0)[active_sp] / max(1, len(pos_sp)) + neg_sp.var(axis=0)[active_sp] / max(1, len(neg_sp)) + 1e-12
    )
    p_sp = 2.0 * stats.norm.sf(np.abs(t_sp))
    _q_sp, rej_sp = benjamini_hochberg_fdr(p_sp.tolist(), alpha=0.05)

    # 2. S_coding: deep-exonic non-cryptic missense pathogenic vs benign on |df_peak|
    pos_co = abs_dp[is_deep_pat]
    neg_co = abs_dp[is_deep_ben]
    mean_pos_co = pos_co.mean(axis=0)
    mean_neg_co = neg_co.mean(axis=0)
    pool_sd_co = np.sqrt(0.5 * (pos_co.var(axis=0) + neg_co.var(axis=0)) + 1e-8)
    d_co = (mean_pos_co - mean_neg_co) / pool_sd_co
    freq_co = (pos_co > 0.05).mean(axis=0)
    d_co_masked = np.where(freq_co >= 0.05, d_co, -1e9)
    co_rank = np.argsort(-d_co_masked)
    s_coding_50 = [int(x) for x in co_rank[:50]]
    active_co = np.flatnonzero(freq_co >= 0.05)
    t_co = (mean_pos_co[active_co] - mean_neg_co[active_co]) / np.sqrt(
        pos_co.var(axis=0)[active_co] / max(1, len(pos_co)) + neg_co.var(axis=0)[active_co] / max(1, len(neg_co)) + 1e-12
    )
    p_co = 2.0 * stats.norm.sf(np.abs(t_co))
    _q_co, rej_co = benjamini_hochberg_fdr(p_co.tolist(), alpha=0.05)

    # 3. S_gene_prior: WT f_ref_win partial correlation with -gnomad_loeuf across UNIQUE exploration genes!
    gene_df = exp_m[exp_m["gnomad_loeuf"].notna()].copy()
    gene_df["exp_local_i"] = np.arange(len(exp_m))[exp_m["gnomad_loeuf"].notna().to_numpy()]
    grp = gene_df.groupby("gene_name", sort=True)
    gene_names = list(grp.groups.keys())
    g_rw = np.zeros((len(gene_names), n_lat), dtype=np.float32)
    g_loeuf = np.zeros(len(gene_names), dtype=np.float64)
    g_conf = np.zeros((len(gene_names), 4), dtype=np.float64)
    for gi, gn in enumerate(gene_names):
        sub_g = grp.get_group(gn)
        locs = sub_g["exp_local_i"].to_numpy()
        g_rw[gi] = rw_mat[locs].mean(axis=0)
        g_loeuf[gi] = -float(sub_g["gnomad_loeuf"].iloc[0])
        g_conf[gi] = [
            float(sub_g["gc_full"].mean()),
            float(sub_g["cpg_oe_full"].mean()),
            float(np.log1p(max(0.0, float(sub_g["exon_len_bp"].replace(-1, np.nan).fillna(150.0).mean())))),
            float(np.log1p(max(0.0, float(sub_g["n_exons"].replace(-1, np.nan).fillna(10.0).mean())))),
        ]
    y_g_res = _residualize(g_loeuf, g_conf)
    active_gp = np.flatnonzero((g_rw > 0.05).mean(axis=0) >= 0.05)
    g_rw_res = np.zeros((len(gene_names), len(active_gp)), dtype=np.float32)
    # Vectorized residualization across active columns
    Xc = np.column_stack([np.ones(len(gene_names)), g_conf])
    Q, _ = np.linalg.qr(Xc)
    M = g_rw[:, active_gp]
    g_rw_res = M - Q @ (Q.T @ M)
    r_gp = _vec_corrs_mat(g_rw_res, y_g_res)
    gp_order = np.argsort(-np.abs(r_gp))
    s_gene_50 = [int(active_gp[i]) for i in gp_order[:50]]
    df_dof = max(1, len(gene_names) - 6)
    t_gp = r_gp * np.sqrt(df_dof / np.maximum(1e-12, 1.0 - r_gp * r_gp))
    p_gp = 2.0 * stats.t.sf(np.abs(t_gp), df=df_dof)
    _q_gp, rej_gp = benjamini_hochberg_fdr(p_gp.tolist(), alpha=0.05)

    # Precompute exploration mean activations & steering delta for causal step (cs14)
    s_gene_25 = s_gene_50[:25]
    s_splice_25 = s_splice_50[:25]
    s_gene_mean = [float(rw_mat[:, fid].mean()) for fid in s_gene_25]
    s_splice_canon_delta = [float(dm_mat[is_canon_pat, fid].mean()) for fid in s_splice_25]

    # Active non-circuit latent pool (active in >=10% of exploration variants) for matched random controls
    act_freq = (rw_mat > 0.05).mean(axis=0)
    pool_idx = np.flatnonzero(act_freq >= 0.10)
    pool_means = {str(int(fid)): round(float(rw_mat[:, fid].mean()), 6) for fid in pool_idx}

    # Check if published anchor features appear in top 50/500 of S_splice
    anchor_ranks = {
        "f25666_splice_rank": int(np.flatnonzero(sp_rank == 25666)[0]) if 25666 in sp_rank else -1,
        "f1050_splice_rank": int(np.flatnonzero(sp_rank == 1050)[0]) if 1050 in sp_rank else -1,
        "f25666_in_S_splice_25": bool(25666 in s_splice_25),
        "f1050_in_S_splice_25": bool(1050 in s_splice_25),
        "f25666_cohen_d_splice": round(float(d_sp[25666]), 4),
        "f1050_cohen_d_splice": round(float(d_sp[1050]), 4),
    }

    circuits = {
        "S_splice_k10": s_splice_50[:10],
        "S_splice_k25": s_splice_50[:25],
        "S_splice_k50": s_splice_50,
        "S_coding_k10": s_coding_50[:10],
        "S_coding_k25": s_coding_50[:25],
        "S_coding_k50": s_coding_50,
        "S_gene_prior_k10": s_gene_50[:10],
        "S_gene_prior_k25": s_gene_50[:25],
        "S_gene_prior_k50": s_gene_50,
        "S_gene_prior_k25_exp_mean": [round(x, 6) for x in s_gene_mean],
        "S_splice_k25_exp_canon_delta_mean": [round(x, 6) for x in s_splice_canon_delta],
        "exp_active_latent_pool": [int(x) for x in pool_idx[:2000]],
        "exp_active_latent_means": {str(int(k)): pool_means[str(int(k))] for k in pool_idx[:2000]},
        "exp_overlap_splice_coding_k25": len(set(s_splice_25) & set(s_coding_50[:25])),
        "exp_overlap_splice_gene_k25": len(set(s_splice_25) & set(s_gene_25)),
        "exp_overlap_coding_gene_k25": len(set(s_coding_50[:25]) & set(s_gene_25)),
        "exp_n_fdr_splice": int(np.sum(rej_sp)),
        "exp_n_fdr_coding": int(np.sum(rej_co)),
        "exp_n_fdr_gene_prior": int(np.sum(rej_gp)),
        "exp_n_genes_gene_prior": int(len(gene_names)),
        "exp_n_active_pool": int(len(pool_idx)),
        "anchor_ranks": anchor_ranks,
        "top10_splice_stats": [
            {"fid": int(fid), "d": round(float(d_sp[fid]), 3), "pos_mean": round(float(mean_pos_sp[fid]), 3), "neg_mean": round(float(mean_neg_sp[fid]), 3)}
            for fid in s_splice_50[:10]
        ],
        "top10_coding_stats": [
            {"fid": int(fid), "d": round(float(d_co[fid]), 3), "pos_mean": round(float(mean_pos_co[fid]), 3), "neg_mean": round(float(mean_neg_co[fid]), 3)}
            for fid in s_coding_50[:10]
        ],
        "top10_gene_prior_stats": [
            {"fid": int(fid), "partial_r": round(float(r_gp[np.flatnonzero(active_gp == fid)[0]]), 3)}
            for fid in s_gene_50[:10]
        ],
    }
    stats_out = {
        "n_exp_variants": int(len(exp_m)),
        "n_canon": int(is_canon.sum()),
        "n_deep_plain": int(is_deep_plain.sum()),
        "n_deep_pat": int(is_deep_pat.sum()),
        "n_deep_ben": int(is_deep_ben.sum()),
        "n_genes": int(len(gene_names)),
        "anchor_ranks": anchor_ranks,
        "n_fdr_splice": circuits["exp_n_fdr_splice"],
        "n_fdr_coding": circuits["exp_n_fdr_coding"],
        "n_fdr_gene_prior": circuits["exp_n_fdr_gene_prior"],
    }
    return circuits, stats_out


def main() -> int:
    proc_dir = REPO_ROOT / "data" / "processed" / "campaign03"
    manifest = pd.read_csv(proc_dir / "c3_cohort_manifest.csv.gz", low_memory=False)
    e1_scores = pd.read_csv(proc_dir / "evo2_1b_scores.csv.gz", low_memory=False)
    e7_scores = pd.read_csv(proc_dir / "evo2_7b_scores.csv.gz", low_memory=False)
    e1_npz = np.load(proc_dir / "evo2_1b_layer_acts.npz", allow_pickle=False)
    e7_npz = np.load(proc_dir / "evo2_7b_key_layers.npz", allow_pickle=False)
    sae_npz = np.load(proc_dir / "evo2_7b_sae_sparse.npz", allow_pickle=False)

    # IRON WALL: Restrict STRICTLY to exploration split everywhere!
    m1 = manifest[manifest["in_cohort_1b"] == 1].merge(e1_scores, on=["c3_idx", "variant_id", "split"], how="inner").sort_values("c3_idx").reset_index(drop=True)
    assert np.array_equal(m1["c3_idx"].to_numpy(), e1_npz["c3_idx"])
    exp1_rows = np.flatnonzero((m1["split"] == "exploration").to_numpy())
    exp1 = m1.iloc[exp1_rows].copy().reset_index(drop=True)
    assert (exp1["split"] == "exploration").all(), "IRON WALL VIOLATION in 1B!"

    m7 = manifest[manifest["in_cohort_7b"] == 1].merge(e7_scores, on=["c3_idx", "variant_id", "split", "in_cohort_causal"], how="inner").sort_values("c3_idx").reset_index(drop=True)
    assert np.array_equal(m7["c3_idx"].to_numpy(), e7_npz["c3_idx"])
    assert np.array_equal(m7["c3_idx"].to_numpy(), sae_npz["c3_idx"])
    exp7_rows = np.flatnonzero((m7["split"] == "exploration").to_numpy())
    exp7 = m7.iloc[exp7_rows].copy().reset_index(drop=True)
    assert (exp7["split"] == "exploration").all(), "IRON WALL VIOLATION in 7B!"

    alphas_bin = [10.0, 100.0, 1000.0, 10000.0]
    alphas_reg = [100.0, 1000.0, 10000.0, 100000.0]

    # Masks strictly inside exploration
    c1 = exp1["c3_category"].to_numpy()
    sp1_m = np.isin(c1, ["canon_5ss_pat", "canon_3ss_pat", "canon_splice_ben", "deep_missense_ben", "deep_missense_pat"])
    y_sp1 = np.isin(c1[sp1_m], ["canon_5ss_pat", "canon_3ss_pat", "canon_splice_ben"]).astype(np.float64)
    g_sp1 = exp1.loc[sp1_m, "gene_homology_cluster"].to_numpy()

    dp1_m = np.isin(c1, ["deep_missense_ben", "deep_missense_pat"])
    y_dp1 = (c1[dp1_m] == "deep_missense_pat").astype(np.float64)
    g_dp1 = exp1.loc[dp1_m, "gene_homology_cluster"].to_numpy()

    gp1_m = (exp1["gnomad_loeuf"].notna() & np.isin(c1, ["deep_missense_ben", "deep_missense_pat"])).to_numpy()
    y_gp1 = -exp1.loc[gp1_m, "gnomad_loeuf"].to_numpy(dtype=np.float64)
    g_gp1 = exp1.loc[gp1_m, "gene_homology_cluster"].to_numpy()

    probes_save: dict[str, np.ndarray] = {}
    summary_1b: list[dict[str, Any]] = []
    n_l1 = e1_npz["dh_causal16"].shape[1]
    ltypes_1b = [str(x) for x in e1_npz["layer_types"]]
    # Use Hurwitz-stable random 1B control if present
    rand_stable_path = proc_dir / "evo2_1b_rand_stable.npz"
    rand_npz = np.load(rand_stable_path, allow_pickle=False) if rand_stable_path.is_file() else e1_npz
    has_rand_1b = ("rand_h_ref_win" in rand_npz.files) and bool(np.isfinite(rand_npz["rand_h_ref_win"][exp1_rows, 2]).all())
    if has_rand_1b:
        print(f"[EXP-1B] Using finite random 1B control from {rand_stable_path.name if rand_stable_path.is_file() else 'evo2_1b_layer_acts.npz'}", flush=True)
    else:
        print("[EXP-1B] Skipping unstable rand_1b inside explore_c3 (will evaluate after fix_rand_1b_control.py finishes)", flush=True)

    for li in range(n_l1):
        X_dh = e1_npz["dh_causal16"][exp1_rows, li].astype(np.float32)
        X_rw = e1_npz["h_ref_win"][exp1_rows, li].astype(np.float32)
        if not (np.isfinite(X_dh).all() and np.isfinite(X_rw).all()):
            summary_1b.append({
                "layer": li,
                "type": ltypes_1b[li],
                "splice_auroc": float("nan"),
                "path_local_auroc": float("nan"),
                "gene_prior_rho": float("nan"),
                "abs_cos_gp_dp": float("nan"),
                "abs_cos_gp_sp": float("nan"),
                "abs_cos_sp_dp": float("nan"),
                "skipped_fp16_overflow": True,
            })
            continue

        ps = _cv_ridge_select(X_dh[sp1_m], y_sp1, g_sp1, alphas_bin, is_binary=True)
        pp = _cv_ridge_select(X_dh[dp1_m], y_dp1, g_dp1, alphas_bin, is_binary=True)
        pg = _cv_ridge_select(X_rw[gp1_m], y_gp1, g_gp1, alphas_reg, is_binary=False)

        cos_gp_dp = float(abs(np.dot(pg["w"], pp["w"]) / (np.linalg.norm(pg["w"]) * np.linalg.norm(pp["w"]) + 1e-12)))
        cos_gp_sp = float(abs(np.dot(pg["w"], ps["w"]) / (np.linalg.norm(pg["w"]) * np.linalg.norm(ps["w"]) + 1e-12)))
        cos_sp_dp = float(abs(np.dot(ps["w"], pp["w"]) / (np.linalg.norm(ps["w"]) * np.linalg.norm(pp["w"]) + 1e-12)))

        for tag, pr in (("sp", ps), ("dp", pp), ("gp", pg)):
            probes_save[f"e1_l{li:02d}_{tag}_w"] = pr["w"]
            probes_save[f"e1_l{li:02d}_{tag}_mu"] = pr["mu"]
            probes_save[f"e1_l{li:02d}_{tag}_sd"] = pr["sd"]
            probes_save[f"e1_l{li:02d}_{tag}_b"] = np.array([pr["b"]], dtype=np.float32)

        row_s = {
            "layer": li,
            "type": ltypes_1b[li],
            "splice_auroc": round(ps["cv_score"], 4),
            "path_local_auroc": round(pp["cv_score"], 4),
            "gene_prior_rho": round(pg["cv_score"], 4),
            "abs_cos_gp_dp": round(cos_gp_dp, 4),
            "abs_cos_gp_sp": round(cos_gp_sp, 4),
            "abs_cos_sp_dp": round(cos_sp_dp, 4),
        }
        if has_rand_1b:
            rX_dh = rand_npz["rand_dh_causal16"][exp1_rows, li].astype(np.float32)
            rX_rw = rand_npz["rand_h_ref_win"][exp1_rows, li].astype(np.float32)
            if np.isfinite(rX_dh).all() and np.isfinite(rX_rw).all():
                rps = _cv_ridge_select(rX_dh[sp1_m], y_sp1, g_sp1, alphas_bin, is_binary=True)
                rpp = _cv_ridge_select(rX_dh[dp1_m], y_dp1, g_dp1, alphas_bin, is_binary=True)
                rpg = _cv_ridge_select(rX_rw[gp1_m], y_gp1, g_gp1, alphas_reg, is_binary=False)
                for tag, pr in (("sp", rps), ("dp", rpp), ("gp", rpg)):
                    probes_save[f"r1_l{li:02d}_{tag}_w"] = pr["w"]
                    probes_save[f"r1_l{li:02d}_{tag}_mu"] = pr["mu"]
                    probes_save[f"r1_l{li:02d}_{tag}_sd"] = pr["sd"]
                    probes_save[f"r1_l{li:02d}_{tag}_b"] = np.array([pr["b"]], dtype=np.float32)
                row_s["rand_splice_auroc"] = round(rps["cv_score"], 4)
                row_s["rand_path_local_auroc"] = round(rpp["cv_score"], 4)
                row_s["rand_gene_prior_rho"] = round(rpg["cv_score"], 4)
        summary_1b.append(row_s)
    print(f"[EXP-1B] Peak splice={max(r['splice_auroc'] for r in summary_1b):.4f}, path_local={max(r['path_local_auroc'] for r in summary_1b):.4f}, gene_prior_rho={max(r['gene_prior_rho'] for r in summary_1b):.4f}", flush=True)

    # 7B key-layer probes
    c7 = exp7["c3_category"].to_numpy()
    sp7_m = np.isin(c7, ["canon_5ss_pat", "canon_3ss_pat", "canon_splice_ben", "deep_missense_ben", "deep_missense_pat"])
    y_sp7 = np.isin(c7[sp7_m], ["canon_5ss_pat", "canon_3ss_pat", "canon_splice_ben"]).astype(np.float64)
    g_sp7 = exp7.loc[sp7_m, "gene_homology_cluster"].to_numpy()

    dp7_m = np.isin(c7, ["deep_missense_ben", "deep_missense_pat"])
    y_dp7 = (c7[dp7_m] == "deep_missense_pat").astype(np.float64)
    g_dp7 = exp7.loc[dp7_m, "gene_homology_cluster"].to_numpy()

    gp7_m = (exp7["gnomad_loeuf"].notna() & np.isin(c7, ["deep_missense_ben", "deep_missense_pat"])).to_numpy()
    y_gp7 = -exp7.loc[gp7_m, "gnomad_loeuf"].to_numpy(dtype=np.float64)
    g_gp7 = exp7.loc[gp7_m, "gene_homology_cluster"].to_numpy()

    key_layers_7b = [int(x) for x in e7_npz["key_layers"]]
    summary_7b: list[dict[str, Any]] = []
    for kp, li in enumerate(key_layers_7b):
        X_dh = e7_npz["dh_causal16"][exp7_rows, kp].astype(np.float32)
        X_rw = e7_npz["h_ref_win"][exp7_rows, kp].astype(np.float32)
        if not (np.isfinite(X_dh).all() and np.isfinite(X_rw).all()):
            summary_7b.append({
                "layer": li,
                "splice_auroc": float("nan"),
                "path_local_auroc": float("nan"),
                "gene_prior_rho": float("nan"),
                "abs_cos_gp_dp": float("nan"),
                "abs_cos_gp_sp": float("nan"),
                "skipped_fp16_overflow": True,
            })
            continue
        ps = _cv_ridge_select(X_dh[sp7_m], y_sp7, g_sp7, alphas_bin, is_binary=True)
        pp = _cv_ridge_select(X_dh[dp7_m], y_dp7, g_dp7, alphas_bin, is_binary=True)
        pg = _cv_ridge_select(X_rw[gp7_m], y_gp7, g_gp7, alphas_reg, is_binary=False)
        cos_gp_dp = float(abs(np.dot(pg["w"], pp["w"]) / (np.linalg.norm(pg["w"]) * np.linalg.norm(pp["w"]) + 1e-12)))
        cos_gp_sp = float(abs(np.dot(pg["w"], ps["w"]) / (np.linalg.norm(pg["w"]) * np.linalg.norm(ps["w"]) + 1e-12)))
        for tag, pr in (("sp", ps), ("dp", pp), ("gp", pg)):
            probes_save[f"e7_l{li:02d}_{tag}_w"] = pr["w"]
            probes_save[f"e7_l{li:02d}_{tag}_mu"] = pr["mu"]
            probes_save[f"e7_l{li:02d}_{tag}_sd"] = pr["sd"]
            probes_save[f"e7_l{li:02d}_{tag}_b"] = np.array([pr["b"]], dtype=np.float32)
        summary_7b.append({
            "layer": li,
            "splice_auroc": round(ps["cv_score"], 4),
            "path_local_auroc": round(pp["cv_score"], 4),
            "gene_prior_rho": round(pg["cv_score"], 4),
            "abs_cos_gp_dp": round(cos_gp_dp, 4),
            "abs_cos_gp_sp": round(cos_gp_sp, 4),
        })
    print(f"[EXP-7B] Peak splice={max(r['splice_auroc'] for r in summary_7b):.4f}, path_local={max(r['path_local_auroc'] for r in summary_7b):.4f}, gene_prior_rho={max(r['gene_prior_rho'] for r in summary_7b):.4f}", flush=True)

    # SAE circuit discovery (cs13 & cs14)
    circuits, sae_exp_stats = _discover_sae_circuits_exp(exp7, sae_npz, exp7_rows)

    # Quick cs15 exploration stats (5' vs 3' cryptic & zero-shot vs EVEE on benign)
    c5_exp = exp7[exp7["c3_category"] == "deep_cryptic_5ss"]
    c3_exp = exp7[exp7["c3_category"] == "deep_cryptic_3ss"]
    ben_exp = exp7[(exp7["c3_category"] == "deep_missense_ben") & exp7["gnomad_loeuf"].notna()]
    exp_cs15 = {
        "n_c5": int(len(c5_exp)),
        "n_c3": int(len(c3_exp)),
        "c5_mean_dll7b": round(float(c5_exp["evo2_7b_dll_total"].mean()), 4),
        "c3_mean_dll7b": round(float(c3_exp["evo2_7b_dll_total"].mean()), 4),
        "c5_mean_f25666_d_pmax": round(float(c5_exp["f25666_d_pmax"].mean()), 4),
        "c3_mean_f1050_d_pmax": round(float(c3_exp["f1050_d_pmax"].mean()), 4),
        "c5_mean_evee": round(float(c5_exp["evo2_mean_probe"].mean()), 4),
        "c3_mean_evee": round(float(c3_exp["evo2_mean_probe"].mean()), 4),
        "c5_pat_rate": round(float(c5_exp["label"].mean()), 4),
        "c3_pat_rate": round(float(c3_exp["label"].mean()), 4),
        "c3_ppt_mean": round(float(c3_exp["upstream_ppt_y_frac"].mean()), 4),
        "ben_n": int(len(ben_exp)),
        "ben_evee_vs_neg_loeuf_rho": round(float(stats.spearmanr(-ben_exp["gnomad_loeuf"], ben_exp["evo2_mean_probe"]).statistic), 4),
        "ben_dll7b_damage_vs_neg_loeuf_rho": round(float(stats.spearmanr(-ben_exp["gnomad_loeuf"], -ben_exp["evo2_7b_dll_total"]).statistic), 4),
        "ben_dll1b_damage_vs_neg_loeuf_rho": round(float(stats.spearmanr(-exp1.loc[(exp1["c3_category"] == "deep_missense_ben") & exp1["gnomad_loeuf"].notna(), "gnomad_loeuf"], -exp1.loc[(exp1["c3_category"] == "deep_missense_ben") & exp1["gnomad_loeuf"].notna(), "evo2_1b_dll_total"]).statistic), 4),
    }

    np.savez(proc_dir / "exploration_probes.npz", **probes_save)
    (proc_dir / "exploration_sae_circuits.json").write_text(json.dumps(circuits, indent=2) + "\n", encoding="utf-8")
    exp_summary = {
        "split_verified": "exploration_only",
        "evo2_1b_layers": summary_1b,
        "evo2_7b_key_layers": summary_7b,
        "sae_discovery": sae_exp_stats,
        "cs15_exploration": exp_cs15,
    }
    (proc_dir / "exploration_summary_c3.json").write_text(json.dumps(exp_summary, indent=2) + "\n", encoding="utf-8")
    print("[DONE] Exploration-only discovery saved:", json.dumps({"sae_discovery": sae_exp_stats, "cs15_exploration": exp_cs15}, indent=2), flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
