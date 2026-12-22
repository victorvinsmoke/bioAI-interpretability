#!/usr/bin/env python3
"""Strict exploration-only circuit & probe discovery for Campaign 04 (cs16-cs19).

IRON WALL: Hard-asserts `split == "exploration"` on every loaded slice. Zero
validation rows are inspected or leaked into any circuit index, target mean,
random-latent pool, decoder weight extract, or linear probe.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch
from scipy import sparse, stats

SCRIPT_DIR = Path(__file__).resolve().parent
REPO_ROOT = SCRIPT_DIR.parents[1]
sys.path.insert(0, str(REPO_ROOT / "scripts" / "campaign03"))

from evo2_streaming import load_goodfire_sae  # noqa: E402


def _top_cohen_d(
    pos_m: np.ndarray,
    neg_m: np.ndarray,
    mat: np.ndarray,
    topk: int,
    min_mean_abs: float = 0.01,
) -> list[int]:
    a = mat[pos_m]
    b = mat[neg_m]
    mu_a = a.mean(axis=0)
    mu_b = b.mean(axis=0)
    sd = np.sqrt(0.5 * (a.var(axis=0) + b.var(axis=0)) + 1e-8)
    d = np.abs(mu_a - mu_b) / sd
    act = (np.abs(a).mean(axis=0) > min_mean_abs) | (np.abs(b).mean(axis=0) > min_mean_abs)
    d[~act] = 0.0
    return [int(x) for x in np.argsort(d)[::-1][:topk]]


def _fit_dual_ridge(X: np.ndarray, y: np.ndarray, alpha: float) -> tuple[np.ndarray, np.ndarray, np.ndarray, float]:
    mu = X.mean(axis=0)
    sd = X.std(axis=0)
    sd = np.where(sd < 1e-8, 1.0, sd)
    Xs = (X - mu) / sd
    ym = float(y.mean())
    yc = y - ym
    n = Xs.shape[0]
    K = Xs @ Xs.T
    K[np.diag_indices(n)] += alpha
    w = Xs.T @ np.linalg.solve(K, yc)
    return w.astype(np.float32), mu.astype(np.float32), sd.astype(np.float32), ym


def _fit_primal_ridge(X: np.ndarray, y: np.ndarray, alpha: float) -> tuple[np.ndarray, np.ndarray, np.ndarray, float]:
    mu = X.mean(axis=0)
    sd = X.std(axis=0)
    sd = np.where(sd < 1e-8, 1.0, sd)
    Xs = (X - mu) / sd
    ym = float(y.mean())
    yc = y - ym
    A = Xs.T @ Xs
    A[np.diag_indices(A.shape[0])] += alpha
    w = np.linalg.solve(A, Xs.T @ yc)
    return w.astype(np.float32), mu.astype(np.float32), sd.astype(np.float32), ym


def _auc(y: np.ndarray, s: np.ndarray) -> float:
    r = stats.rankdata(s)
    n1 = int(np.sum(y == 1))
    n0 = int(np.sum(y == 0))
    return float((np.sum(r[y == 1]) - n1 * (n1 + 1) / 2.0) / (n1 * n0))


def _jaccard(a: list[int], b: list[int]) -> float:
    sa, sb = set(a), set(b)
    return float(len(sa & sb) / max(1, len(sa | sb)))


def _ridge_cv(X: np.ndarray, y: np.ndarray, folds: np.ndarray, alpha: float = 5000.0) -> np.ndarray:
    pred = np.zeros(len(y), dtype=np.float64)
    for f in range(5):
        tr = folds != f
        te = folds == f
        w, mu, sd, b = _fit_dual_ridge(X[tr], y[tr], alpha=alpha)
        pred[te] = ((X[te] - mu) / sd) @ w + b
    return pred


def main() -> int:
    seed = 202608
    proc3 = REPO_ROOT / "data" / "processed" / "campaign03"
    out_dir = REPO_ROOT / "data" / "processed" / "campaign04"
    out_dir.mkdir(parents=True, exist_ok=True)
    sae_path = REPO_ROOT / "data" / "raw" / "campaign03" / "sae" / "sae-layer26-mixed-expansion_8-k_64.pt"

    man = pd.read_csv(proc3 / "c3_cohort_manifest.csv.gz", low_memory=False)
    m7 = man[man["in_cohort_7b"] == 1].sort_values("c3_idx").reset_index(drop=True)
    exp_i = np.flatnonzero(m7["split"].to_numpy() == "exploration")
    m7_exp = m7.iloc[exp_i].reset_index(drop=True)
    assert set(m7_exp["split"].unique()) == {"exploration"}, "IRON WALL VIOLATION!"
    print(f"[EXPLORE-C4] Strictly exploration-only rows: n={len(m7_exp)} ({m7_exp['gene_homology_cluster'].nunique()} clusters)")

    c3_circuits = json.loads((proc3 / "exploration_sae_circuits.json").read_text(encoding="utf-8"))
    sae_npz = np.load(proc3 / "evo2_7b_sae_sparse.npz", allow_pickle=False)
    n_all = len(m7)
    n_latents = int(sae_npz["n_latents"].flat[0])

    def _csr_exp(prefix: str) -> np.ndarray:
        mat = sparse.csr_matrix(
            (sae_npz[f"{prefix}_data"].astype(np.float32), sae_npz[f"{prefix}_indices"], sae_npz[f"{prefix}_indptr"]),
            shape=(n_all, n_latents),
        )
        return mat[exp_i].toarray().astype(np.float32)

    dp_exp = _csr_exp("dp")
    rw_exp = _csr_exp("rw")

    cats = m7_exp["c3_category"].to_numpy()
    loeuf = m7_exp["gnomad_loeuf"].to_numpy(dtype=np.float64)
    c5 = cats == "canon_5ss_pat"
    c3 = cats == "canon_3ss_pat"
    mp = cats == "deep_missense_pat"
    mb = cats == "deep_missense_ben"

    # Separate 5' donor, 3' acceptor, and coding SAE circuits (exploration only!)
    s_5ss_50 = _top_cohen_d(c5, mp | mb, dp_exp, 50)
    s_5ss_25 = s_5ss_50[:25]
    s_5ss_10 = s_5ss_50[:10]

    s_3ss_25 = _top_cohen_d(c3, mp | mb, dp_exp, 25)
    s_3ss_pure_25 = _top_cohen_d(c3, c5 | mp | mb, dp_exp, 25)

    s_coding_50 = _top_cohen_d(mp, mb, dp_exp, 50)
    s_coding_25 = s_coding_50[:25]
    s_coding_10 = s_coding_50[:10]

    s_gp25 = [int(x) for x in c3_circuits["S_gene_prior_k25"]]
    s_gp50 = [int(x) for x in c3_circuits["S_gene_prior_k50"]]

    lo_m = np.isfinite(loeuf) & (loeuf <= 0.35)
    hi_m = np.isfinite(loeuf) & (loeuf >= 1.0)
    mu_gp25_all = rw_exp[:, s_gp25].mean(axis=0).astype(float).tolist()
    mu_gp25_lo = rw_exp[lo_m][:, s_gp25].mean(axis=0).astype(float).tolist()
    mu_gp25_hi = rw_exp[hi_m][:, s_gp25].mean(axis=0).astype(float).tolist()
    mu_gp50_all = rw_exp[:, s_gp50].mean(axis=0).astype(float).tolist()

    forbidden = set(
        s_5ss_50 + s_3ss_25 + s_3ss_pure_25 + s_coding_50 + s_gp50 + [25666, 1050, 15680, 28339]
    )
    exp_active_pool = [int(x) for x in c3_circuits["exp_active_latent_pool"] if int(x) not in forbidden]
    exp_active_means = {
        str(k): float(v) for k, v in c3_circuits["exp_active_latent_means"].items() if int(k) not in forbidden
    }

    circuits_out: dict[str, Any] = {
        "split_verified": "exploration_only",
        "seed": seed,
        "S_5ss_k10": s_5ss_10,
        "S_5ss_k25": s_5ss_25,
        "S_5ss_k50": s_5ss_50,
        "S_3ss_k25": s_3ss_25,
        "S_3ss_pure_k25": s_3ss_pure_25,
        "S_coding_k10": s_coding_10,
        "S_coding_k25": s_coding_25,
        "S_coding_k50": s_coding_50,
        "S_gene_prior_k25": s_gp25,
        "S_gene_prior_k50": s_gp50,
        "mu_gp25_all": mu_gp25_all,
        "mu_gp25_lo": mu_gp25_lo,
        "mu_gp25_hi": mu_gp25_hi,
        "mu_gp50_all": mu_gp50_all,
        "exp_n_lo": int(lo_m.sum()),
        "exp_n_hi": int(hi_m.sum()),
        "exp_active_latent_pool": exp_active_pool,
        "exp_active_latent_means": exp_active_means,
    }
    (out_dir / "c4_exploration_circuits.json").write_text(
        json.dumps(circuits_out, indent=2) + "\n", encoding="utf-8"
    )

    # Load Goodfire SAE decoder rows for pure-CPU cs19 ablation & 20 matched random-50 sets
    sae = load_goodfire_sae(sae_path, d_in=4096, expansion_factor=8, k=64, device="cpu", dtype=torch.float32)
    W_dec = sae.W.detach().float().T.contiguous().numpy()  # [32768, 4096]
    del sae

    W_dec_gp50 = W_dec[s_gp50].astype(np.float32)
    rng = np.random.default_rng(seed)
    n_rand50 = 20
    rand50_fids = np.vstack([rng.choice(exp_active_pool, size=50, replace=False) for _ in range(n_rand50)]).astype(np.int32)
    W_dec_rand50 = np.stack([W_dec[rand50_fids[r]] for r in range(n_rand50)], axis=0).astype(np.float32)
    del W_dec

    # Fit frozen Layer-26 exploration probes strictly on exploration deep missense (np.isfinite(loeuf))
    e7_npz = np.load(proc3 / "evo2_7b_key_layers.npz", allow_pickle=False)
    kl = [int(x) for x in e7_npz["key_layers"]]
    kp26 = kl.index(26)
    X_dh26 = e7_npz["dh_causal16"][exp_i, kp26].astype(np.float64)
    X_rw26 = e7_npz["h_ref_win"][exp_i, kp26].astype(np.float64)
    X_both26 = np.hstack([X_dh26, X_rw26])
    X_rw26_nogp50 = X_rw26 - (rw_exp[:, s_gp50] - np.asarray(mu_gp50_all, dtype=np.float64)) @ W_dec_gp50.astype(np.float64)

    dp_mask = (mp | mb) & np.isfinite(loeuf)
    idx_dp = np.flatnonzero(dp_mask)
    y_pat = (cats[idx_dp] == "deep_missense_pat").astype(np.float64)
    y_neg_lo = -loeuf[idx_dp]
    cl_dp = m7_exp["gene_homology_cluster"].iloc[idx_dp].to_numpy()

    w_rw_pat, mu_rw_pat, sd_rw_pat, b_rw_pat = _fit_dual_ridge(X_rw26[idx_dp], y_pat, alpha=5000.0)
    w_rwn_pat, mu_rwn_pat, sd_rwn_pat, b_rwn_pat = _fit_dual_ridge(X_rw26_nogp50[idx_dp], y_pat, alpha=5000.0)
    w_dh_pat, mu_dh_pat, sd_dh_pat, b_dh_pat = _fit_dual_ridge(X_dh26[idx_dp], y_pat, alpha=5000.0)
    w_bt_pat, mu_bt_pat, sd_bt_pat, b_bt_pat = _fit_dual_ridge(X_both26[idx_dp], y_pat, alpha=5000.0)
    w_rw_lo, mu_rw_lo, sd_rw_lo, b_rw_lo = _fit_dual_ridge(X_rw26[idx_dp], y_neg_lo, alpha=5000.0)
    w_sae_lo, mu_sae_lo, sd_sae_lo, b_sae_lo = _fit_primal_ridge(rw_exp[idx_dp][:, s_gp25], y_neg_lo, alpha=50.0)

    # Save exploration mean h_ref_win for causal WT-neutralization of probe_both_pat
    h_ref_win_exp_mean = X_rw26[idx_dp].mean(axis=0).astype(np.float32)

    np.savez(
        out_dir / "c4_exploration_probes.npz",
        probe_rw26_pat_w=w_rw_pat, probe_rw26_pat_mu=mu_rw_pat, probe_rw26_pat_sd=sd_rw_pat, probe_rw26_pat_b=np.array([b_rw_pat], dtype=np.float32),
        probe_rw26_nogp50_pat_w=w_rwn_pat, probe_rw26_nogp50_pat_mu=mu_rwn_pat, probe_rw26_nogp50_pat_sd=sd_rwn_pat, probe_rw26_nogp50_pat_b=np.array([b_rwn_pat], dtype=np.float32),
        probe_dh26_pat_w=w_dh_pat, probe_dh26_pat_mu=mu_dh_pat, probe_dh26_pat_sd=sd_dh_pat, probe_dh26_pat_b=np.array([b_dh_pat], dtype=np.float32),
        probe_both_pat_w=w_bt_pat, probe_both_pat_mu=mu_bt_pat, probe_both_pat_sd=sd_bt_pat, probe_both_pat_b=np.array([b_bt_pat], dtype=np.float32),
        probe_rw26_loeuf_w=w_rw_lo, probe_rw26_loeuf_mu=mu_rw_lo, probe_rw26_loeuf_sd=sd_rw_lo, probe_rw26_loeuf_b=np.array([b_rw_lo], dtype=np.float32),
        probe_sae_gp25_loeuf_w=w_sae_lo, probe_sae_gp25_loeuf_mu=mu_sae_lo, probe_sae_gp25_loeuf_sd=sd_sae_lo, probe_sae_gp25_loeuf_b=np.array([b_sae_lo], dtype=np.float32),
        h_ref_win_exp_mean=h_ref_win_exp_mean,
        W_dec_gp50=W_dec_gp50,
        W_dec_rand50=W_dec_rand50,
        rand50_fids=rand50_fids,
        gp50_fids=np.array(s_gp50, dtype=np.int32),
        gp50_exp_mean=np.array(mu_gp50_all, dtype=np.float32),
    )

    # 5-fold cluster-grouped CV diagnostics strictly on exploration
    u_cl = sorted(set(cl_dp))
    fmap = {c: i % 5 for i, c in enumerate(rng.permutation(u_cl))}
    folds = np.array([fmap[c] for c in cl_dp])
    adv_m = ((y_pat == 0) & (loeuf[idx_dp] <= 0.5)) | ((y_pat == 1) & (loeuf[idx_dp] >= 0.7))
    p_rw = _ridge_cv(X_rw26[idx_dp], y_pat, folds)
    p_rwn = _ridge_cv(X_rw26_nogp50[idx_dp], y_pat, folds)
    p_dh = _ridge_cv(X_dh26[idx_dp], y_pat, folds)
    p_bt = _ridge_cv(X_both26[idx_dp], y_pat, folds)
    p_rw_lo = _ridge_cv(X_rw26[idx_dp], y_neg_lo, folds)

    summary = {
        "split_verified": "exploration_only",
        "n_exp_7b": int(len(m7_exp)),
        "n_exp_dp": int(len(idx_dp)),
        "n_exp_clusters_dp": int(len(u_cl)),
        "active_pool_size": int(len(exp_active_pool)),
        "overlaps": {
            "s5_25_vs_s3_25_n": int(len(set(s_5ss_25) & set(s_3ss_25))),
            "s5_25_vs_s3_25_jaccard": round(_jaccard(s_5ss_25, s_3ss_25), 4),
            "s5_25_vs_sc_25_n": int(len(set(s_5ss_25) & set(s_coding_25))),
            "s3_25_vs_sc_25_n": int(len(set(s_3ss_25) & set(s_coding_25))),
            "s3p_25_vs_sc_25_n": int(len(set(s_3ss_pure_25) & set(s_coding_25))),
            "s5_25_vs_gp_25_n": int(len(set(s_5ss_25) & set(s_gp25))),
            "s3_25_vs_gp_25_n": int(len(set(s_3ss_25) & set(s_gp25))),
        },
        "exp_5fold_cv": {
            "rw26_pat_auroc": round(_auc(y_pat, p_rw), 4),
            "rw26_nogp50_pat_auroc": round(_auc(y_pat, p_rwn), 4),
            "dh26_pat_auroc": round(_auc(y_pat, p_dh), 4),
            "both26_pat_auroc": round(_auc(y_pat, p_bt), 4),
            "both26_adv_auroc": round(_auc(y_pat[adv_m], p_bt[adv_m]), 4),
            "rw26_loeuf_rho": round(float(stats.spearmanr(y_neg_lo, p_rw_lo).statistic), 4),
        },
    }
    (out_dir / "c4_exploration_summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print("[DONE] Exploration C4 summary:")
    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
