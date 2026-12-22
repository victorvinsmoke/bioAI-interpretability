#!/usr/bin/env python3
"""Case Study 19: Distributed gene-prior causal asymmetry & WT probe shortcut (pure CPU)."""

from __future__ import annotations

import argparse
import importlib.util
import json
from pathlib import Path
from typing import Any

import numpy as np
from scipy import sparse, stats

from bioai_interp.contracts import ClaimRecord, ClaimType, ControlResult, ControlType
from bioai_interp.controls import set_deterministic_seed
from bioai_interp.env import configure_headless_env
from bioai_interp.protocol import find_repo_root

CASE_STUDY_ID = "cs19_evo2_gene_prior_vs_local_causal_asymmetry"
HYPOTHESIS_ID = "h19_distributed_gene_prior_did_asymmetry_and_wt_shortcut"


def _load_helpers(repo_root: Path) -> Any:
    p = repo_root / "scripts" / "campaign04" / "c4_cpu_helpers.py"
    spec = importlib.util.spec_from_file_location("c4_cpu_helpers", p)
    mod = importlib.util.module_from_spec(spec)
    assert spec and spec.loader
    spec.loader.exec_module(mod)
    return mod


def _col(rows: list[dict[str, str]], k: str) -> np.ndarray:
    return np.asarray([float(r[k]) if r[k] not in {"", "nan", "NaN"} else np.nan for r in rows], dtype=np.float64)


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", type=Path, default=None)
    parser.add_argument("--seed", type=int, default=202608)
    parser.add_argument("--no-governance", action="store_true")
    args = parser.parse_args()

    configure_headless_env()
    set_deterministic_seed(args.seed)
    case_dir = Path(__file__).resolve().parent
    out_dir = args.out or case_dir
    repo_root = find_repo_root(case_dir)
    h = _load_helpers(repo_root)

    proc3 = repo_root / "data" / "processed" / "campaign03"
    proc4 = repo_root / "data" / "processed" / "campaign04"
    cau_all = h.read_csv_gz(proc4 / "c4_causal_circuits.csv.gz")
    man_all = h.read_csv_gz(proc3 / "c3_cohort_manifest.csv.gz")
    man_map = {r["c3_idx"]: r for r in man_all}
    e7_map = {r["c3_idx"]: r for r in h.read_csv_gz(proc3 / "evo2_7b_scores.csv.gz")}

    exp_c = [r for r in cau_all if r["split"] == "exploration"]
    val_c = [r for r in cau_all if r["split"] == "validation"]
    ctrl_split = h.verify_c4_split(
        [r["gene_homology_cluster"] for r in exp_c],
        [r["gene_homology_cluster"] for r in val_c],
    )

    # Part A: Causal S_gene_prior_k25 asymmetry (WT shift vs ΔLL cancellation) on validation deep missense
    dp_v = [r for r in val_c if r["c3_category"] in {"deep_missense_ben", "deep_missense_pat"} and np.isfinite(h.fnum(r["gnomad_loeuf"]))]
    lo_v = [r for r in dp_v if h.fnum(r["gnomad_loeuf"]) <= 0.35]
    hi_v = [r for r in dp_v if h.fnum(r["gnomad_loeuf"]) >= 1.0]

    def _cl_arr(sub: list[dict[str, str]], num_arr: np.ndarray) -> np.ndarray:
        _, g = h.group_mean_by_key([r["gene_homology_cluster"] for r in sub], num_arr)
        return g

    lo_sh = _cl_arr(lo_v, _col(lo_v, "shift_gp25_ref"))
    hi_sh = _cl_arr(hi_v, _col(hi_v, "shift_gp25_ref"))
    lo_did_rn = _cl_arr(lo_v, _col(lo_v, "shift_gp25_ref") - _col(lo_v, "rand_gp25_mean_shift_ref"))
    hi_did_rn = _cl_arr(hi_v, _col(hi_v, "shift_gp25_ref") - _col(hi_v, "rand_gp25_mean_shift_ref"))
    lo_did_q = _cl_arr(lo_v, _col(lo_v, "shift_gp25_ref") - _col(lo_v, "q_shift_gp25_ref"))
    hi_did_q = _cl_arr(hi_v, _col(hi_v, "shift_gp25_ref") - _col(hi_v, "q_shift_gp25_ref"))

    ablate_diff = float(np.mean(lo_sh) - np.mean(hi_sh))
    did_rn, did_rn_p = h.two_sample_cluster_perm_p(lo_did_rn, hi_did_rn, n_permutations=4000, seed=args.seed, alternative="less")
    did_q = float(np.mean(lo_did_q) - np.mean(hi_did_q))

    # WT shift magnitude vs ΔLL cancellation in constrained genes
    lo_abs_wt = float(np.mean(np.abs(_col(lo_v, "shift_gp25_ref"))))
    lo_abs_dll = float(np.mean(np.abs(_col(lo_v, "dll_ablate_gp25") - _col(lo_v, "dll_clean"))))
    wt_over_dll = float(lo_abs_wt / max(lo_abs_dll, 1e-8))

    # Counterfactual swap (lo vs hi) correlation with -LOEUF (cluster level)
    g_ks_dp, g_neg_lo = h.group_mean_by_key([r["gene_homology_cluster"] for r in dp_v], -_col(dp_v, "gnomad_loeuf"))
    _, g_sw_ref = h.group_mean_by_key([r["gene_homology_cluster"] for r in dp_v], _col(dp_v, "shift_ref_to_lo") - _col(dp_v, "shift_ref_to_hi"))
    _, g_sw_dll = h.group_mean_by_key([r["gene_homology_cluster"] for r in dp_v], _col(dp_v, "dll_to_lo") - _col(dp_v, "dll_to_hi"))
    _, g_sh_ref_all = h.group_mean_by_key([r["gene_homology_cluster"] for r in dp_v], _col(dp_v, "shift_gp25_ref"))
    _, g_sh_dll_all = h.group_mean_by_key([r["gene_homology_cluster"] for r in dp_v], _col(dp_v, "dll_ablate_gp25") - _col(dp_v, "dll_clean"))

    sw_rho, sw_null, sw_p = h.spearman_perm_p(g_sw_ref, g_neg_lo, n_permutations=4000, seed=args.seed, alternative="greater")
    sh_ref_rho = float(stats.spearmanr(g_sh_ref_all, g_neg_lo).statistic)
    sh_dll_rho = float(stats.spearmanr(g_sh_dll_all, g_neg_lo).statistic)
    sw_dll_rho = float(stats.spearmanr(g_sw_dll, g_neg_lo).statistic)

    # Part B: Pure-WT gene-identity shortcut & distributed encoding (all validation deep missense in 7B cohort!)
    m7 = sorted([r for r in man_all if r["in_cohort_7b"] == "1"], key=lambda r: int(r["c3_idx"]))
    dp7_exp_i = [i for i, r in enumerate(m7) if r["split"] == "exploration" and r["c3_category"] in {"deep_missense_ben", "deep_missense_pat"} and np.isfinite(h.fnum(r["gnomad_loeuf"]))]
    dp7_val_i = [i for i, r in enumerate(m7) if r["split"] == "validation" and r["c3_category"] in {"deep_missense_ben", "deep_missense_pat"} and np.isfinite(h.fnum(r["gnomad_loeuf"]))]

    e7_npz = np.load(proc3 / "evo2_7b_key_layers.npz", allow_pickle=False)
    kp26 = [int(x) for x in e7_npz["key_layers"]].index(26)
    X_rw_val = e7_npz["h_ref_win"][dp7_val_i, kp26].astype(np.float64)
    X_dh_val = e7_npz["dh_causal16"][dp7_val_i, kp26].astype(np.float64)
    X_rw_exp = e7_npz["h_ref_win"][dp7_exp_i, kp26].astype(np.float64)

    probes = np.load(proc4 / "c4_exploration_probes.npz", allow_pickle=False)
    sae_npz = np.load(proc3 / "evo2_7b_sae_sparse.npz", allow_pickle=False)
    rw_csr = sparse.csr_matrix(
        (sae_npz["rw_data"].astype(np.float32), sae_npz["rw_indices"], sae_npz["rw_indptr"]),
        shape=(len(m7), int(sae_npz["n_latents"].flat[0])),
    )
    gp50 = probes["gp50_fids"].astype(np.int32)
    gp50_mu = probes["gp50_exp_mean"].astype(np.float64)
    W_gp50 = probes["W_dec_gp50"].astype(np.float64)
    rw_gp50_val = rw_csr[dp7_val_i][:, gp50].toarray().astype(np.float64)
    X_rw_nogp50_val = X_rw_val - (rw_gp50_val - gp50_mu) @ W_gp50

    # R=20 random-50 active SAE subtractions on validation WT h_ref_26
    rand50_fids = probes["rand50_fids"]
    W_rand50 = probes["W_dec_rand50"]
    y_dp_val = np.array([1.0 if m7[i]["c3_category"] == "deep_missense_pat" else 0.0 for i in dp7_val_i])
    lo_dp_val = np.array([h.fnum(m7[i]["gnomad_loeuf"]) for i in dp7_val_i])
    adv_m = ((y_dp_val == 0) & (lo_dp_val <= 0.5)) | ((y_dp_val == 1) & (lo_dp_val >= 0.7))

    p_rw = h.apply_saved_probe(X_rw_val, probes, "probe_rw26_pat")
    p_rwn = h.apply_saved_probe(X_rw_nogp50_val, probes, "probe_rw26_nogp50_pat")
    p_dh = h.apply_saved_probe(X_dh_val, probes, "probe_dh26_pat")
    p_bt = h.apply_saved_probe(np.hstack([X_dh_val, X_rw_val]), probes, "probe_both_pat")
    wt_mean = probes["h_ref_win_exp_mean"].astype(np.float64)
    p_bt_neut = h.apply_saved_probe(np.hstack([X_dh_val, np.broadcast_to(wt_mean, X_rw_val.shape)]), probes, "probe_both_pat")
    zs7_dp_val = np.array([-h.fnum(e7_map[m7[i]["c3_idx"]]["evo2_7b_dll_total"]) for i in dp7_val_i])

    auroc_rw = h.auc_binary(y_dp_val, p_rw)
    auroc_rwn = h.auc_binary(y_dp_val, p_rwn)
    ablate_gp50_drop = abs(auroc_rw - auroc_rwn)
    rand50_aurocs = []
    for rr in range(rand50_fids.shape[0]):
        rf = rand50_fids[rr]
        rv = rw_csr[dp7_val_i][:, rf].toarray().astype(np.float64)
        rm = rw_csr[dp7_exp_i][:, rf].toarray().astype(np.float64).mean(axis=0)
        Xr = X_rw_val - (rv - rm) @ W_rand50[rr].astype(np.float64)
        rand50_aurocs.append(h.auc_binary(y_dp_val, h.apply_saved_probe(Xr, probes, "probe_rw26_pat")))

    # Controls
    ctrl_causal = ControlResult(
        control_type=ControlType.CAUSAL_INTERVENTION,
        passed=bool(ablate_diff <= -0.40 and did_rn <= -0.35 and did_rn_p < 0.05 and wt_over_dll >= 2.0),
        metric_name="val_gp25_did_lo_minus_hi_over_rand",
        observed_value=did_rn,
        null_value=0.0,
        p_value=did_rn_p,
        details={
            "ablate_ref_lo_minus_hi_diff": ablate_diff,
            "did_lo_minus_hi_over_haar_q": did_q,
            "wt_shift_over_dll_shift_ratio": wt_over_dll,
            "n_lo_clusters": int(len(lo_sh)),
            "n_hi_clusters": int(len(hi_sh)),
        },
    )
    ctrl_rw = ControlResult(
        control_type=ControlType.RANDOM_WEIGHTS,
        passed=bool(did_q <= -0.40),
        metric_name="val_gp25_did_lo_minus_hi_over_haar_q",
        observed_value=did_q,
        null_value=0.0,
        p_value=None,
        details={"rw_norm_lo_minus_hi": float(np.mean(_cl_arr(lo_v, _col(lo_v, "rw_norm_shift_gp25_ref"))) - np.mean(_cl_arr(hi_v, _col(hi_v, "rw_norm_shift_gp25_ref"))))},
    )
    ctrl_ls = ControlResult(
        control_type=ControlType.LABEL_SHUFFLE,
        passed=bool(did_rn_p < 0.05 and sw_p < 0.05),
        metric_name="val_gp25_swap_lo_minus_hi_loeuf_rho",
        observed_value=sw_rho,
        null_value=sw_null,
        p_value=sw_p,
        details={"did_rn_p": did_rn_p, "n_dp_clusters": int(len(g_ks_dp))},
    )

    # Composition null: -LOEUF predicting shift_gp25_ref beyond sequence composition
    dp_e = [r for r in exp_c if r["c3_category"] in {"deep_missense_ben", "deep_missense_pat"} and np.isfinite(h.fnum(r["gnomad_loeuf"]))]
    Xc_tr = np.asarray([h.comp_vec_from_row(man_map[r["c3_idx"]]) for r in dp_e], dtype=np.float64)
    Xr_tr = np.asarray([[-h.fnum(r["gnomad_loeuf"])] for r in dp_e], dtype=np.float64)
    y_tr = _col(dp_e, "shift_gp25_ref")
    Xc_ev = np.asarray([h.comp_vec_from_row(man_map[r["c3_idx"]]) for r in dp_v], dtype=np.float64)
    Xr_ev = np.asarray([[-h.fnum(r["gnomad_loeuf"])] for r in dp_v], dtype=np.float64)
    y_ev = _col(dp_v, "shift_gp25_ref")
    ctrl_comp = h.composition_r2_lift_test(
        Xc_tr, Xr_tr, y_tr, Xc_ev, Xr_ev, y_ev, ridge_alpha=10.0, n_permutations=500, seed=args.seed, min_lift=0.02
    )

    # Prior baseline: pure-WT probe predicting ClinVar pathogenicity on held-out deep missense
    y_dp_exp = np.array([1.0 if m7[i]["c3_category"] == "deep_missense_pat" else 0.0 for i in dp7_exp_i])
    p_rw_exp = h.apply_saved_probe(X_rw_exp, probes, "probe_rw26_pat")
    ctrl_prior = h.prior_baseline_control(y_dp_exp, y_dp_val, p_rw, min_bss=0.01, score_tr=p_rw_exp)

    metrics: dict[str, Any] = {
        "val_gp25_ablate_ref_lo_mean": round(float(np.mean(lo_sh)), 6),
        "val_gp25_ablate_ref_hi_mean": round(float(np.mean(hi_sh)), 6),
        "val_gp25_ablate_ref_lo_minus_hi_diff": round(ablate_diff, 6),
        "val_gp25_did_lo_minus_hi_over_rand": round(did_rn, 6),
        "val_gp25_did_lo_minus_hi_over_rand_p": round(did_rn_p, 6),
        "val_gp25_did_lo_minus_hi_over_haar_q": round(did_q, 6),
        "val_gp25_lo_abs_wt_shift": round(lo_abs_wt, 6),
        "val_gp25_lo_abs_dll_shift": round(lo_abs_dll, 6),
        "val_gp25_wt_shift_over_dll_shift_ratio": round(wt_over_dll, 6),
        "val_gp25_ablate_ref_loeuf_rho": round(sh_ref_rho, 6),
        "val_gp25_ablate_dll_loeuf_rho": round(sh_dll_rho, 6),
        "val_gp25_swap_lo_minus_hi_loeuf_rho": round(sw_rho, 6),
        "val_gp25_swap_lo_minus_hi_loeuf_p": round(sw_p, 6),
        "val_gp25_swap_dll_loeuf_rho": round(sw_dll_rho, 6),
        "val_wt_only_h_ref26_clinvar_auroc": round(auroc_rw, 6),
        "val_wt_only_nogp50_clinvar_auroc": round(auroc_rwn, 6),
        "val_wt_only_ablate_gp50_auroc_drop": round(ablate_gp50_drop, 6),
        "val_wt_only_rand50_mean_auroc": round(float(np.mean(rand50_aurocs)), 6),
        "val_dh26_pat_auroc": round(h.auc_binary(y_dp_val, p_dh), 6),
        "val_both26_pat_auroc": round(h.auc_binary(y_dp_val, p_bt), 6),
        "val_both26_wt_neutralized_pat_auroc": round(h.auc_binary(y_dp_val, p_bt_neut), 6),
        "val_both26_adv_auroc": round(h.auc_binary(y_dp_val[adv_m], p_bt[adv_m]), 6),
        "val_both26_wt_neutralized_adv_auroc": round(h.auc_binary(y_dp_val[adv_m], p_bt_neut[adv_m]), 6),
        "val_zs7b_dp_auroc": round(h.auc_binary(y_dp_val, zs7_dp_val), 6),
        "val_zs7b_adv_auroc": round(h.auc_binary(y_dp_val[adv_m], zs7_dp_val[adv_m]), 6),
        "val_n_lo_clusters": int(len(lo_sh)),
        "val_n_hi_clusters": int(len(hi_sh)),
        "val_n_dp_causal_clusters": int(len(g_ks_dp)),
        "val_n_dp_7b": int(len(dp7_val_i)),
        "val_n_adv_7b": int(np.sum(adv_m)),
        "composition_null_r2_lift": round(float(ctrl_comp.details["r2_lift"]), 6),
        "prior_baseline_brier_skill": round(float(ctrl_prior.observed_value), 6),
        "prior_baseline_mcc": round(float(ctrl_prior.details["mcc"]), 6),
    }

    claims = [
        ClaimRecord(
            claim_id="c19_gp25_did_asymmetry",
            claim_type=ClaimType.CAUSAL,
            statement="Mean-ablating frozen S_gene_prior_k25 shifts WT log-likelihood in constrained genes significantly more negatively than unconstrained genes relative to R=20 random-SAE and M=3 Haar-Q controls.",
            metric_key="val_gp25_did_lo_minus_hi_over_rand",
            reported_value=metrics["val_gp25_did_lo_minus_hi_over_rand"],
            tolerance=1e-6,
            supporting_artifact="metrics.json",
        ),
        ClaimRecord(
            claim_id="c19_wt_shift_dll_cancellation",
            claim_type=ClaimType.CAUSAL,
            statement="In constrained genes, S_gene_prior_k25 mean-ablation induces a much larger WT log-likelihood shift than ΔLL shift due to symmetric ref/alt cancellation.",
            metric_key="val_gp25_wt_shift_over_dll_shift_ratio",
            reported_value=metrics["val_gp25_wt_shift_over_dll_shift_ratio"],
            tolerance=1e-6,
            supporting_artifact="metrics.json",
        ),
        ClaimRecord(
            claim_id="c19_distributed_wt_shortcut",
            claim_type=ClaimType.CAUSAL,
            statement="Pure wild-type h_ref_26 carries a strong ClinVar gene-identity shortcut that remains distributed after ablating the top 50 gene-prior SAE latents.",
            metric_key="val_wt_only_h_ref26_clinvar_auroc",
            reported_value=metrics["val_wt_only_h_ref26_clinvar_auroc"],
            tolerance=1e-6,
            supporting_artifact="metrics.json",
        ),
    ]

    if not args.no_governance:
        trig = h.write_c4_governance_outputs(
            case_dir=case_dir,
            out_dir=out_dir,
            repo_root=repo_root,
            case_study_id=CASE_STUDY_ID,
            hypothesis_id=HYPOTHESIS_ID,
            seed=args.seed,
            metrics=metrics,
            controls=[ctrl_split, ctrl_rw, ctrl_ls, ctrl_comp, ctrl_prior, ctrl_causal],
            data_sources=h.default_c4_data_sources(repo_root),
            corroborated_claims=claims,
        )
        print(f"[CS19] ablate lo-hi={ablate_diff:+.3f}, DID_rn={did_rn:+.3f} (p={did_rn_p:.5f}), DID_q={did_q:+.3f}, wt/dll={wt_over_dll:.2f}x, wt_auroc={auroc_rw:.4f} (drop={ablate_gp50_drop:.4f}) | triggered={trig}")
    else:
        out_dir.mkdir(parents=True, exist_ok=True)
        (out_dir / "metrics.json").write_text(json.dumps(metrics, indent=2) + "\n", encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
