#!/usr/bin/env python3
"""Case Study 12: Evo 2 depth-wise linear circuit anatomy (pure CPU, zero torch/pandas)."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Any

import numpy as np
from scipy import stats

from bioai_interp.contracts import ClaimRecord, ClaimType, ControlResult, ControlType
from bioai_interp.controls import set_deterministic_seed
from bioai_interp.env import configure_headless_env
from bioai_interp.protocol import find_repo_root

CASE_STUDY_ID = "cs12_evo2_layer_circuit_anatomy"
HYPOTHESIS_ID = "h12_evo2_orthogonal_layer_subspaces_gene_prior_vs_local"


def _load_helpers(repo_root: Path) -> Any:
    import importlib.util
    p = repo_root / "scripts" / "campaign03" / "c3_cpu_helpers.py"
    spec = importlib.util.spec_from_file_location("c3_cpu_helpers", p)
    mod = importlib.util.module_from_spec(spec)
    assert spec and spec.loader
    spec.loader.exec_module(mod)
    return mod


def _apply_probe(X: np.ndarray, probes: np.lib.npyio.NpzFile, prefix: str) -> np.ndarray:
    w = probes[f"{prefix}_w"].astype(np.float64)
    mu = probes[f"{prefix}_mu"].astype(np.float64)
    sd = probes[f"{prefix}_sd"].astype(np.float64)
    b = float(probes[f"{prefix}_b"][0])
    return ((X.astype(np.float64) - mu) / sd) @ w + b


def _fit_and_apply_rand_1b_probe(
    X_exp: np.ndarray,
    y_exp: np.ndarray,
    X_val: np.ndarray,
    alpha: float = 10000.0,
) -> np.ndarray:
    """Fit matched Ridge probe strictly on Hurwitz-stable random 1B exploration rows."""
    mu = X_exp.mean(axis=0)
    sd = X_exp.std(axis=0)
    sd = np.where(sd < 1e-8, 1.0, sd)
    Xs = (X_exp - mu) / sd
    ym = float(y_exp.mean())
    yc = y_exp - ym
    n = Xs.shape[0]
    K = Xs @ Xs.T
    K[np.diag_indices(n)] += alpha
    w = Xs.T @ np.linalg.solve(K, yc)
    return ((X_val - mu) / sd) @ w + ym


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", type=Path, default=None)
    parser.add_argument("--seed", type=int, default=202607)
    parser.add_argument("--no-governance", action="store_true")
    args = parser.parse_args()

    configure_headless_env()
    set_deterministic_seed(args.seed)
    case_dir = Path(__file__).resolve().parent
    out_dir = args.out or case_dir
    repo_root = find_repo_root(case_dir)
    h = _load_helpers(repo_root)

    proc = repo_root / "data" / "processed" / "campaign03"
    manifest_all = h.read_csv_gz(proc / "c3_cohort_manifest.csv.gz")
    m1 = sorted([r for r in manifest_all if r["in_cohort_1b"] == "1"], key=lambda r: int(r["c3_idx"]))
    m7 = sorted([r for r in manifest_all if r["in_cohort_7b"] == "1"], key=lambda r: int(r["c3_idx"]))

    e1_npz = np.load(proc / "evo2_1b_layer_acts.npz", allow_pickle=False)
    e7_npz = np.load(proc / "evo2_7b_key_layers.npz", allow_pickle=False)
    probes = np.load(proc / "exploration_probes.npz", allow_pickle=False)
    rand_npz = np.load(proc / "evo2_1b_rand_stable.npz", allow_pickle=False)

    exp1_i = np.array([i for i, r in enumerate(m1) if r["split"] == "exploration"], dtype=np.int32)
    val1_i = np.array([i for i, r in enumerate(m1) if r["split"] == "validation"], dtype=np.int32)
    exp7_i = np.array([i for i, r in enumerate(m7) if r["split"] == "exploration"], dtype=np.int32)
    val7_i = np.array([i for i, r in enumerate(m7) if r["split"] == "validation"], dtype=np.int32)

    ctrl_split = h.verify_c3_split(
        [m7[i]["gene_homology_cluster"] for i in exp7_i],
        [m7[i]["gene_homology_cluster"] for i in val7_i],
    )

    # Validation masks for 7B
    v7_cats = np.array([m7[i]["c3_category"] for i in val7_i])
    v7_cl = [m7[i]["gene_homology_cluster"] for i in val7_i]
    v7_loeuf = np.array([h.fnum(m7[i]["gnomad_loeuf"]) for i in val7_i])
    v7_sp_m = np.isin(v7_cats, ["canon_5ss_pat", "canon_3ss_pat", "canon_splice_ben", "deep_missense_ben", "deep_missense_pat"])
    v7_y_sp = np.isin(v7_cats[v7_sp_m], ["canon_5ss_pat", "canon_3ss_pat", "canon_splice_ben"]).astype(np.float64)
    v7_dp_m = np.isin(v7_cats, ["deep_missense_ben", "deep_missense_pat"])
    v7_y_dp = (v7_cats[v7_dp_m] == "deep_missense_pat").astype(np.float64)
    v7_gp_m = np.isfinite(v7_loeuf) & np.isin(v7_cats, ["deep_missense_ben", "deep_missense_pat"])
    v7_y_gp = -v7_loeuf[v7_gp_m]
    v7_gp_cl = [v7_cl[j] for j in np.flatnonzero(v7_gp_m)]

    # Evaluate frozen exploration probes across ALL valid 7B key layers on held-out validation
    kl_7b = [int(x) for x in e7_npz["key_layers"]]
    val_7b_curves: dict[str, Any] = {}
    for kp, li in enumerate(kl_7b):
        X_dh = e7_npz["dh_causal16"][val7_i, kp].astype(np.float32)
        X_rw = e7_npz["h_ref_win"][val7_i, kp].astype(np.float32)
        if not (np.isfinite(X_dh).all() and np.isfinite(X_rw).all()):
            val_7b_curves[f"l{li:02d}"] = {"skipped_fp16_overflow": True}
            continue
        p_sp = _apply_probe(X_dh[v7_sp_m], probes, f"e7_l{li:02d}_sp")
        p_dp = _apply_probe(X_dh[v7_dp_m], probes, f"e7_l{li:02d}_dp")
        p_gp = _apply_probe(X_rw[v7_gp_m], probes, f"e7_l{li:02d}_gp")

        g_ks, g_y = h.group_mean_by_key(v7_gp_cl, v7_y_gp)
        _, g_p = h.group_mean_by_key(v7_gp_cl, p_gp)
        w_gp = probes[f"e7_l{li:02d}_gp_w"].astype(np.float64)
        w_dp = probes[f"e7_l{li:02d}_dp_w"].astype(np.float64)
        w_sp = probes[f"e7_l{li:02d}_sp_w"].astype(np.float64)
        val_7b_curves[f"l{li:02d}"] = {
            "splice_auroc": round(h.auc_binary(v7_y_sp, p_sp), 6),
            "path_local_auroc": round(h.auc_binary(v7_y_dp, p_dp), 6),
            "gene_prior_cluster_rho": round(float(stats.spearmanr(g_y, g_p).statistic), 6),
            "abs_cos_gp_dp": round(float(abs(np.dot(w_gp, w_dp) / (np.linalg.norm(w_gp) * np.linalg.norm(w_dp) + 1e-12))), 6),
            "abs_cos_gp_sp": round(float(abs(np.dot(w_gp, w_sp) / (np.linalg.norm(w_gp) * np.linalg.norm(w_sp) + 1e-12))), 6),
            "n_clusters": int(len(g_ks)),
        }

    # Primary Layer-26 cluster-level permutation test
    kp26 = kl_7b.index(26)
    X7_rw_val_26 = e7_npz["h_ref_win"][val7_i, kp26].astype(np.float32)
    X7_rw_exp_26 = e7_npz["h_ref_win"][exp7_i, kp26].astype(np.float32)
    p_gp_val26 = _apply_probe(X7_rw_val_26[v7_gp_m], probes, "e7_l26_gp")
    p_gp_exp26 = _apply_probe(X7_rw_exp_26, probes, "e7_l26_gp")

    g_ks26, g_y26 = h.group_mean_by_key(v7_gp_cl, v7_y_gp)
    _, g_p26 = h.group_mean_by_key(v7_gp_cl, p_gp_val26)
    obs_rho26, null_rho26, perm_p26 = h.spearman_perm_p(g_p26, g_y26, n_permutations=4000, seed=args.seed, alternative="greater")
    ctrl_ls = ControlResult(
        control_type=ControlType.LABEL_SHUFFLE,
        passed=bool(perm_p26 < 0.05),
        metric_name="val_e7_l26_gene_prior_rho",
        observed_value=obs_rho26,
        null_value=null_rho26,
        p_value=perm_p26,
        details={"n_clusters": int(len(g_ks26)), "n_permutations": 4000},
    )

    # Also test orthogonal projection deconfounding at Layer 26: remove w_gene_prior from h_alt/dh_causal16
    # Measure benign correlation with -LOEUF before vs after projection
    w_gp26 = probes["e7_l26_gp_w"].astype(np.float64)
    w_gp26_u = w_gp26 / (np.linalg.norm(w_gp26) + 1e-12)
    ben_m = (v7_cats == "deep_missense_ben") & np.isfinite(v7_loeuf)
    X_ben_rw = X7_rw_val_26[ben_m].astype(np.float64)
    X_ben_proj = X_ben_rw - np.outer(X_ben_rw @ w_gp26_u, w_gp26_u)
    p_gp_ben_before = _apply_probe(X_ben_rw, probes, "e7_l26_gp")
    p_gp_ben_after = _apply_probe(X_ben_proj, probes, "e7_l26_gp")
    ben_rho_before = float(stats.spearmanr(-v7_loeuf[ben_m], p_gp_ben_before).statistic)
    ben_rho_after = float(stats.spearmanr(-v7_loeuf[ben_m], p_gp_ben_after).statistic)

    # Evaluate Evo 2 1B trained vs Hurwitz-stable random-weight 1B across valid layers (peak = L05 from exploration!)
    e1_cats_v = np.array([m1[i]["c3_category"] for i in val1_i])
    e1_loeuf_v = np.array([h.fnum(m1[i]["gnomad_loeuf"]) for i in val1_i])
    e1_cl_v = [m1[i]["gene_homology_cluster"] for i in val1_i]
    v1_gp_m = np.isfinite(e1_loeuf_v) & np.isin(e1_cats_v, ["deep_missense_ben", "deep_missense_pat"])
    v1_y_gp = -e1_loeuf_v[v1_gp_m]
    v1_gp_cl = [e1_cl_v[j] for j in np.flatnonzero(v1_gp_m)]

    e1_cats_e = np.array([m1[i]["c3_category"] for i in exp1_i])
    e1_loeuf_e = np.array([h.fnum(m1[i]["gnomad_loeuf"]) for i in exp1_i])
    e1_gp_m = np.isfinite(e1_loeuf_e) & np.isin(e1_cats_e, ["deep_missense_ben", "deep_missense_pat"])
    e1_y_gp = -e1_loeuf_e[e1_gp_m]

    # Peak exploration gene_prior layer in Evo 2 1B was L05 (gene_prior_rho=0.2041)
    peak_1b_l = 5
    X1_tr_val = e1_npz["h_ref_win"][val1_i, peak_1b_l].astype(np.float32)
    X1_rn_exp = rand_npz["rand_h_ref_win"][exp1_i, peak_1b_l].astype(np.float32)
    X1_rn_val = rand_npz["rand_h_ref_win"][val1_i, peak_1b_l].astype(np.float32)

    p1_tr_v = _apply_probe(X1_tr_val[v1_gp_m], probes, f"e1_l{peak_1b_l:02d}_gp")
    p1_rn_v = _fit_and_apply_rand_1b_probe(X1_rn_exp[e1_gp_m], e1_y_gp, X1_rn_val[v1_gp_m], alpha=10000.0)
    _, g1_y = h.group_mean_by_key(v1_gp_cl, v1_y_gp)
    _, g1_tr = h.group_mean_by_key(v1_gp_cl, p1_tr_v)
    _, g1_rn = h.group_mean_by_key(v1_gp_cl, p1_rn_v)
    e1_l05_tr_rho = float(stats.spearmanr(g1_y, g1_tr).statistic)
    e1_l05_rn_rho = float(stats.spearmanr(g1_y, g1_rn).statistic)

    # Record full 1B layer curve summary for plotting
    val_1b_curves: dict[str, Any] = {}
    v1_sp_m = np.isin(e1_cats_v, ["canon_5ss_pat", "canon_3ss_pat", "canon_splice_ben", "deep_missense_ben", "deep_missense_pat"])
    v1_y_sp = np.isin(e1_cats_v[v1_sp_m], ["canon_5ss_pat", "canon_3ss_pat", "canon_splice_ben"]).astype(np.float64)
    v1_dp_m = np.isin(e1_cats_v, ["deep_missense_ben", "deep_missense_pat"])
    v1_y_dp = (e1_cats_v[v1_dp_m] == "deep_missense_pat").astype(np.float64)
    ltypes_1b = [str(x) for x in e1_npz["layer_types"]]
    for li in range(25):
        Xd = e1_npz["dh_causal16"][val1_i, li].astype(np.float32)
        Xr = e1_npz["h_ref_win"][val1_i, li].astype(np.float32)
        if not (np.isfinite(Xd).all() and np.isfinite(Xr).all()):
            val_1b_curves[f"l{li:02d}"] = {"type": ltypes_1b[li], "skipped_fp16_overflow": True}
            continue
        sp_p = _apply_probe(Xd[v1_sp_m], probes, f"e1_l{li:02d}_sp")
        dp_p = _apply_probe(Xd[v1_dp_m], probes, f"e1_l{li:02d}_dp")
        gp_p = _apply_probe(Xr[v1_gp_m], probes, f"e1_l{li:02d}_gp")
        _, gg_p = h.group_mean_by_key(v1_gp_cl, gp_p)
        r_e = rand_npz["rand_h_ref_win"][exp1_i, li].astype(np.float32)
        r_v = rand_npz["rand_h_ref_win"][val1_i, li].astype(np.float32)
        rp = _fit_and_apply_rand_1b_probe(r_e[e1_gp_m], e1_y_gp, r_v[v1_gp_m], alpha=10000.0)
        _, gg_rp = h.group_mean_by_key(v1_gp_cl, rp)
        val_1b_curves[f"l{li:02d}"] = {
            "type": ltypes_1b[li],
            "splice_auroc": round(h.auc_binary(v1_y_sp, sp_p), 5),
            "path_local_auroc": round(h.auc_binary(v1_y_dp, dp_p), 5),
            "gene_prior_cluster_rho": round(float(stats.spearmanr(g1_y, gg_p).statistic), 5),
            "rand_gene_prior_cluster_rho": round(float(stats.spearmanr(g1_y, gg_rp).statistic), 5),
        }

    # Random weights control object (1B peak trained vs random)
    ctrl_rw = ControlResult(
        control_type=ControlType.RANDOM_WEIGHTS,
        passed=bool(e1_l05_tr_rho - e1_l05_rn_rho >= 0.05),
        metric_name="val_e1_l05_gene_prior_cluster_rho",
        observed_value=e1_l05_tr_rho,
        null_value=e1_l05_rn_rho,
        p_value=None,
        details={"peak_layer_selected_in_exploration": peak_1b_l, "lift": e1_l05_tr_rho - e1_l05_rn_rho},
    )

    # Composition null: incremental R^2 of Layer-26 WT gene-prior probe over sequence composition
    e7_cats_e = np.array([m7[i]["c3_category"] for i in exp7_i])
    e7_loeuf_e = np.array([h.fnum(m7[i]["gnomad_loeuf"]) for i in exp7_i])
    e7_gp_m = np.isfinite(e7_loeuf_e) & np.isin(e7_cats_e, ["deep_missense_ben", "deep_missense_pat"])
    Xc_tr = np.asarray([h.comp_vec_from_row(m7[exp7_i[j]]) for j in np.flatnonzero(e7_gp_m)], dtype=np.float64)
    Xr_tr = p_gp_exp26[e7_gp_m][:, None]
    y_tr = -e7_loeuf_e[e7_gp_m]
    Xc_ev = np.asarray([h.comp_vec_from_row(m7[val7_i[j]]) for j in np.flatnonzero(v7_gp_m)], dtype=np.float64)
    Xr_ev = p_gp_val26[:, None]
    y_ev = v7_y_gp
    ctrl_comp = h.composition_r2_lift_test(
        Xc_tr, Xr_tr, y_tr, Xc_ev, Xr_ev, y_ev, ridge_alpha=10.0, n_permutations=500, seed=args.seed, min_lift=0.02
    )

    # Prior baseline: constrained (LOEUF <= 0.5) binary prediction (Platt-calibrated strictly on exploration!)
    ctrl_prior = h.prior_baseline_control(
        (y_tr >= -0.5).astype(float), (y_ev >= -0.5).astype(float), p_gp_val26, min_bss=0.01, score_tr=p_gp_exp26[e7_gp_m]
    )

    metrics: dict[str, Any] = {
        "val_e7_l26_gene_prior_rho": round(float(obs_rho26), 6),
        "val_e7_l26_gene_prior_perm_p": round(float(perm_p26), 6),
        "val_e7_l26_gene_prior_null_rho": round(float(null_rho26), 6),
        "val_e7_l03_gene_prior_rho": round(float(val_7b_curves["l03"]["gene_prior_cluster_rho"]), 6),
        "val_e7_l26_vs_l03_depth_surge_rho": round(float(obs_rho26 - val_7b_curves["l03"]["gene_prior_cluster_rho"]), 6),
        "val_e7_l26_splice_auroc": round(float(val_7b_curves["l26"]["splice_auroc"]), 6),
        "val_e7_l26_path_local_auroc": round(float(val_7b_curves["l26"]["path_local_auroc"]), 6),
        "val_e7_l26_abs_cos_gp_dp": round(float(val_7b_curves["l26"]["abs_cos_gp_dp"]), 6),
        "val_e7_l26_abs_cos_gp_sp": round(float(val_7b_curves["l26"]["abs_cos_gp_sp"]), 6),
        "val_e7_l26_benign_proj_rho_before": round(ben_rho_before, 6),
        "val_e7_l26_benign_proj_rho_after": round(ben_rho_after, 6),
        "val_e1_peak_l05_gene_prior_rho": round(e1_l05_tr_rho, 6),
        "val_e1_peak_l05_rand_gene_prior_rho": round(e1_l05_rn_rho, 6),
        "val_e1_peak_minus_rand_gene_prior_rho": round(e1_l05_tr_rho - e1_l05_rn_rho, 6),
        "val_n_clusters_7b": int(len(g_ks26)),
        "composition_null_r2_comp": round(float(ctrl_comp.details["r2_composition_only"]), 6),
        "composition_null_r2_joint": round(float(ctrl_comp.details["r2_joint"]), 6),
        "composition_null_r2_lift": round(float(ctrl_comp.details["r2_lift"]), 6),
        "composition_null_p": round(float(ctrl_comp.p_value), 6),
        "prior_baseline_brier_skill": round(float(ctrl_prior.observed_value), 6),
        "prior_baseline_mcc": round(float(ctrl_prior.details["mcc"]), 6),
        "curves_7b": val_7b_curves,
        "curves_1b": val_1b_curves,
    }

    claims = [
        ClaimRecord(
            claim_id="c12_e7_l26_wt_gene_constraint",
            claim_type=ClaimType.CORRELATIONAL,
            statement="Frozen exploration-fitted linear probes on Evo 2 7B Layer-26 wild-type reference DNA representations strongly decode gnomAD v4.1 LOEUF constraint on held-out homology clusters.",
            metric_key="val_e7_l26_gene_prior_rho",
            reported_value=metrics["val_e7_l26_gene_prior_rho"],
            tolerance=1e-6,
            supporting_artifact="metrics.json",
        ),
        ClaimRecord(
            claim_id="c12_orthogonal_subspace_geometry",
            claim_type=ClaimType.CORRELATIONAL,
            statement="At Evo 2 7B Layer 26, the wild-type gene-constraint direction is nearly orthogonal to the local missense pathogenicity direction.",
            metric_key="val_e7_l26_abs_cos_gp_dp",
            reported_value=metrics["val_e7_l26_abs_cos_gp_dp"],
            tolerance=1e-6,
            supporting_artifact="metrics.json",
        ),
        ClaimRecord(
            claim_id="c12_composition_r2_lift",
            claim_type=ClaimType.CORRELATIONAL,
            statement="Evo 2 7B Layer-26 WT gene-constraint probes add substantial incremental R^2 for -LOEUF beyond GC, CpG O/E, nucleotide frequencies, exon length, and n_exons.",
            metric_key="composition_null_r2_lift",
            reported_value=metrics["composition_null_r2_lift"],
            tolerance=1e-6,
            supporting_artifact="metrics.json",
        ),
    ]

    if not args.no_governance:
        trig = h.write_governance_outputs(
            case_dir=case_dir,
            out_dir=out_dir,
            repo_root=repo_root,
            case_study_id=CASE_STUDY_ID,
            hypothesis_id=HYPOTHESIS_ID,
            seed=args.seed,
            metrics=metrics,
            controls=[ctrl_split, ctrl_rw, ctrl_ls, ctrl_comp, ctrl_prior],
            data_sources=h.default_c3_data_sources(repo_root),
            corroborated_claims=claims,
        )
        print(f"[CS12] rho26={obs_rho26:.4f} (p={perm_p26:.5f}), L03={val_7b_curves['l03']['gene_prior_cluster_rho']:.4f}, cos_gp_dp={val_7b_curves['l26']['abs_cos_gp_dp']:.4f}, 1B-rand lift={e1_l05_tr_rho-e1_l05_rn_rho:.4f}, R2_lift={ctrl_comp.details['r2_lift']:.4f} | triggered={trig}")
    else:
        import json
        out_dir.mkdir(parents=True, exist_ok=True)
        (out_dir / "metrics.json").write_text(json.dumps(metrics, indent=2) + "\n", encoding="utf-8")
    return 0


if __name__ == "__main__":
    sys.exit(main())
