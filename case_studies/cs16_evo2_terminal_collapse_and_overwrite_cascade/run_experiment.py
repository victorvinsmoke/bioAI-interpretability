#!/usr/bin/env python3
"""Case Study 16: Bi-scale terminal attention collapse & HCL overwrite cascade (pure CPU)."""

from __future__ import annotations

import argparse
import importlib.util
import json
from pathlib import Path
from typing import Any

import numpy as np
from scipy import stats

from bioai_interp.contracts import ClaimRecord, ClaimType, ControlResult, ControlType
from bioai_interp.controls import set_deterministic_seed
from bioai_interp.env import configure_headless_env
from bioai_interp.protocol import find_repo_root

CASE_STUDY_ID = "cs16_evo2_terminal_collapse_and_overwrite_cascade"
HYPOTHESIS_ID = "h16_biscale_terminal_collapse_and_hcl_overwrite"


def _load_helpers(repo_root: Path) -> Any:
    p = repo_root / "scripts" / "campaign04" / "c4_cpu_helpers.py"
    spec = importlib.util.spec_from_file_location("c4_cpu_helpers", p)
    mod = importlib.util.module_from_spec(spec)
    assert spec and spec.loader
    spec.loader.exec_module(mod)
    return mod


def _col(rows: list[dict[str, str]], k: str) -> np.ndarray:
    return np.asarray([float(r[k]) if r[k] not in {"", "nan", "NaN", "inf", "-inf"} else np.nan for r in rows], dtype=np.float64)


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
    all_rows = h.read_csv_gz(proc4 / "terminal_collapse_results.csv.gz")
    manifest_map = {r["c3_idx"]: r for r in h.read_csv_gz(proc3 / "c3_cohort_manifest.csv.gz")}
    exp_rows = [r for r in all_rows if r["split"] == "exploration"]
    val_rows = [r for r in all_rows if r["split"] == "validation"]

    ctrl_split = h.verify_c4_split(
        [r["gene_homology_cluster"] for r in exp_rows],
        [r["gene_homology_cluster"] for r in val_rows],
    )

    # Evo 2 7B held-out validation deletion errors
    e7_cl = _col(val_rows, "e7_dll_clean")
    e7_s31 = np.abs(_col(val_rows, "e7_dll_skip_L31") - e7_cl)
    e7_s31_30m = np.abs(_col(val_rows, "e7_dll_skip_L31_L30mlp") - e7_cl)
    e7_s30mix = np.abs(_col(val_rows, "e7_dll_skip_L30mixer") - e7_cl)
    e7_s29 = np.abs(_col(val_rows, "e7_dll_skip_L29") - e7_cl)
    e7_s28 = np.abs(_col(val_rows, "e7_dll_skip_L28") - e7_cl)
    e7_s27 = np.abs(_col(val_rows, "e7_dll_skip_L27") - e7_cl)
    e7_dir26 = np.abs(_col(val_rows, "e7_dll_dir26") - e7_cl)

    val_cl = [r["gene_homology_cluster"] for r in val_rows]
    y_val = _col(val_rows, "label")
    y_exp = _col(exp_rows, "label")

    g_ks, g_diff7 = h.group_mean_by_key(val_cl, e7_s30mix - e7_s31_30m)
    obs_ls, ls_p, ci_lo, ci_hi = h.cluster_signflip_p(g_diff7, n_permutations=4000, seed=args.seed, alternative="greater")

    auroc_7b_clean = h.auc_binary(y_val, -e7_cl)
    auroc_7b_pruned = h.auc_binary(y_val, -_col(val_rows, "e7_dll_skip_L31_L30mlp"))
    auroc_7b_s30mix = h.auc_binary(y_val, -_col(val_rows, "e7_dll_skip_L30mixer"))
    auroc_7b_dir26 = h.auc_binary(y_val, -_col(val_rows, "e7_dll_dir26"))

    # Norm ratios (7B on all val; 1B strictly on val where fp64 norm fix was active!)
    r7_l30_l26 = float(np.nanmean(_col(val_rows, "e7_norm_L30") / _col(val_rows, "e7_norm_L26")))
    n1_l23 = _col(val_rows, "e1_norm_L23")
    n1_l17 = _col(val_rows, "e1_norm_L17")
    r1_l23_l17 = float(np.nanmean(n1_l23 / n1_l17)) if np.isfinite(n1_l23).any() else float("nan")

    # Evo 2 1B-Base held-out validation deletion errors
    e1_cl = _col(val_rows, "e1_clean")
    e1_s24 = np.abs(_col(val_rows, "e1_skip_L24") - e1_cl)
    e1_s24_23m = np.abs(_col(val_rows, "e1_skip_L24_L23mlp") - e1_cl)
    e1_s23mix = np.abs(_col(val_rows, "e1_skip_L23mixer") - e1_cl)
    e1_s22 = np.abs(_col(val_rows, "e1_skip_L22") - e1_cl)
    e1_s17 = np.abs(_col(val_rows, "e1_skip_L17") - e1_cl)

    _, g_diff1 = h.group_mean_by_key(val_cl, e1_s17 - e1_s24_23m)
    e1_l17_minus_l24 = float(np.mean(g_diff1))

    # Hurwitz-stable random-weight 1B control
    rw_cl = _col(val_rows, "rw1b_clean")
    rw_s24_23m = np.abs(_col(val_rows, "rw1b_skip_L24_L23mlp") - rw_cl)
    rw_s17 = np.abs(_col(val_rows, "rw1b_skip_L17") - rw_cl)
    rw_gap = float(np.mean(rw_s17 - rw_s24_23m))
    # Trained 1B collapse ratio: terminal/L17 vs random 1B terminal/L17
    e1_term_ratio = float(np.mean(e1_s24_23m) / max(float(np.mean(e1_s17)), 1e-8))
    rw_term_ratio = float(np.mean(rw_s24_23m) / max(float(np.mean(rw_s17)), 1e-8))

    # Controls
    ctrl_causal = ControlResult(
        control_type=ControlType.CAUSAL_INTERVENTION,
        passed=bool(float(np.max(e7_s31_30m)) <= 0.05 and float(np.mean(e7_s30mix)) >= 3.0 and float(np.max(e1_s24_23m)) <= 0.15),
        metric_name="val_7b_skip_l30mixer_mean_abs_dll_err",
        observed_value=float(np.mean(e7_s30mix)),
        null_value=float(np.mean(e7_s31_30m)),
        p_value=ls_p,
        details={
            "val_7b_skip_l31_l30mlp_max_abs_dll_err": float(np.max(e7_s31_30m)),
            "val_1b_skip_l24_l23mlp_max_abs_dll_err": float(np.max(e1_s24_23m)),
            "n_val_clusters": int(len(g_ks)),
        },
    )
    ctrl_rw = ControlResult(
        control_type=ControlType.RANDOM_WEIGHTS,
        passed=bool(e1_term_ratio < 0.05 and rw_term_ratio > 0.25),
        metric_name="val_1b_terminal_over_l17_ratio",
        observed_value=e1_term_ratio,
        null_value=rw_term_ratio,
        p_value=None,
        details={"trained_1b_l17_minus_l24": e1_l17_minus_l24, "rand_1b_l17_minus_l24": rw_gap},
    )
    ctrl_ls = ControlResult(
        control_type=ControlType.LABEL_SHUFFLE,
        passed=bool(ls_p < 0.05),
        metric_name="val_7b_active_minus_terminal_abs_err",
        observed_value=obs_ls,
        null_value=0.0,
        p_value=ls_p,
        details={"ci95_low": ci_lo, "ci95_high": ci_hi, "n_clusters": int(len(g_ks))},
    )

    # Composition null: L30.mixer deletion disruption vs GC/CpG/exon composition
    Xc_tr = np.asarray([h.comp_vec_from_row(manifest_map[r["c3_idx"]]) for r in exp_rows], dtype=np.float64)
    Xr_tr = np.asarray([[abs(float(r["e7_dll_clean"]))] for r in exp_rows], dtype=np.float64)
    y_tr_err = np.abs(_col(exp_rows, "e7_dll_skip_L30mixer") - _col(exp_rows, "e7_dll_clean"))
    Xc_ev = np.asarray([h.comp_vec_from_row(manifest_map[r["c3_idx"]]) for r in val_rows], dtype=np.float64)
    Xr_ev = np.asarray([[abs(float(r["e7_dll_clean"]))] for r in val_rows], dtype=np.float64)
    ctrl_comp = h.composition_r2_lift_test(
        Xc_tr, Xr_tr, y_tr_err, Xc_ev, Xr_ev, e7_s30mix, ridge_alpha=10.0, n_permutations=500, seed=args.seed, min_lift=0.02
    )

    # Prior baseline: terminal-pruned Evo 2 7B ΔLL predicting ClinVar pathogenicity
    ctrl_prior = h.prior_baseline_control(
        y_exp, y_val, -_col(val_rows, "e7_dll_skip_L31_L30mlp"), min_bss=0.05, score_tr=-_col(exp_rows, "e7_dll_skip_L31_L30mlp")
    )

    metrics: dict[str, Any] = {
        "val_7b_skip_l31_mean_abs_dll_err": round(float(np.mean(e7_s31)), 6),
        "val_7b_skip_l31_max_abs_dll_err": round(float(np.max(e7_s31)), 6),
        "val_7b_skip_l31_l30mlp_mean_abs_dll_err": round(float(np.mean(e7_s31_30m)), 6),
        "val_7b_skip_l31_l30mlp_max_abs_dll_err": round(float(np.max(e7_s31_30m)), 6),
        "val_7b_skip_l30mixer_mean_abs_dll_err": round(float(np.mean(e7_s30mix)), 6),
        "val_7b_skip_l30mixer_max_abs_dll_err": round(float(np.max(e7_s30mix)), 6),
        "val_7b_skip_l29_mean_abs_dll_err": round(float(np.mean(e7_s29)), 6),
        "val_7b_skip_l28_mean_abs_dll_err": round(float(np.mean(e7_s28)), 6),
        "val_7b_skip_l27_mean_abs_dll_err": round(float(np.mean(e7_s27)), 6),
        "val_7b_dir26_mean_abs_dll_err": round(float(np.mean(e7_dir26)), 6),
        "val_7b_active_minus_terminal_abs_err": round(obs_ls, 6),
        "val_7b_active_minus_terminal_abs_err_p": round(ls_p, 6),
        "val_7b_active_minus_terminal_ci95_low": round(ci_lo, 6),
        "val_7b_active_minus_terminal_ci95_high": round(ci_hi, 6),
        "val_7b_clean_clinvar_auroc": round(auroc_7b_clean, 6),
        "val_7b_pruned_clinvar_auroc": round(auroc_7b_pruned, 6),
        "val_7b_pruned_minus_clean_auroc_abs": round(abs(auroc_7b_pruned - auroc_7b_clean), 6),
        "val_7b_skip_l30mixer_clinvar_auroc": round(auroc_7b_s30mix, 6),
        "val_7b_dir26_clinvar_auroc": round(auroc_7b_dir26, 6),
        "val_7b_l30_over_l26_norm_ratio": round(r7_l30_l26, 2),
        "val_1b_skip_l24_mean_abs_dll_err": round(float(np.mean(e1_s24)), 6),
        "val_1b_skip_l24_l23mlp_mean_abs_dll_err": round(float(np.mean(e1_s24_23m)), 6),
        "val_1b_skip_l24_l23mlp_max_abs_dll_err": round(float(np.max(e1_s24_23m)), 6),
        "val_1b_skip_l23mixer_mean_abs_dll_err": round(float(np.mean(e1_s23mix)), 6),
        "val_1b_skip_l22_mean_abs_dll_err": round(float(np.mean(e1_s22)), 6),
        "val_1b_skip_l17attn_mean_abs_dll_err": round(float(np.mean(e1_s17)), 6),
        "val_1b_skip_l17attn_minus_l24_abs_err": round(e1_l17_minus_l24, 6),
        "val_1b_l23_over_l17_norm_ratio": round(r1_l23_l17, 2) if np.isfinite(r1_l23_l17) else None,
        "val_rw1b_skip_l24_l23mlp_mean_abs_dll_err": round(float(np.mean(rw_s24_23m)), 6),
        "val_rw1b_skip_l17attn_mean_abs_dll_err": round(float(np.mean(rw_s17)), 6),
        "val_1b_terminal_over_l17_ratio": round(e1_term_ratio, 6),
        "val_rw1b_terminal_over_l17_ratio": round(rw_term_ratio, 6),
        "val_7b_e7_norm_l26_mean": round(float(np.mean(_col(val_rows, "e7_norm_L26"))), 2),
        "val_7b_e7_norm_l27_mean": round(float(np.mean(_col(val_rows, "e7_norm_L27"))), 2),
        "val_7b_e7_norm_l28_mean": round(float(np.mean(_col(val_rows, "e7_norm_L28"))), 2),
        "val_7b_e7_norm_l29_mean": round(float(np.mean(_col(val_rows, "e7_norm_L29"))), 2),
        "val_7b_e7_norm_l30_mean": round(float(np.mean(_col(val_rows, "e7_norm_L30"))), 2),
        "val_7b_e7_norm_l31_mean": round(float(np.mean(_col(val_rows, "e7_norm_L31"))), 2),
        "val_n_variants": int(len(val_rows)),
        "val_n_clusters": int(len(g_ks)),
        "val_7b_skip_l30_spearman_clean": round(float(stats.spearmanr(e7_cl, _col(val_rows, "e7_dll_skip_L30mixer")).statistic), 6),
        "composition_null_r2_lift": round(float(ctrl_comp.details["r2_lift"]), 6),
        "prior_baseline_brier_skill": round(float(ctrl_prior.observed_value), 6),
        "prior_baseline_mcc": round(float(ctrl_prior.details["mcc"]), 6),
    }

    claims = [
        ClaimRecord(
            claim_id="c16_7b_hcl_overwrite_essential",
            claim_type=ClaimType.CAUSAL,
            statement="In Evo 2 7B, deleting the active penultimate HCL mixer (L30.mixer) severely disrupts ΔLL, whereas skipping both L30.mlp and final attention L31 causes negligible error.",
            metric_key="val_7b_skip_l30mixer_mean_abs_dll_err",
            reported_value=metrics["val_7b_skip_l30mixer_mean_abs_dll_err"],
            tolerance=1e-6,
            supporting_artifact="metrics.json",
        ),
        ClaimRecord(
            claim_id="c16_7b_terminal_pruning_lossless",
            claim_type=ClaimType.CAUSAL,
            statement="Terminal-pruned Evo 2 7B (omitting L30.mlp and L31) preserves exact zero-shot ClinVar pathogenicity AUROC on held-out homology clusters.",
            metric_key="val_7b_pruned_clinvar_auroc",
            reported_value=metrics["val_7b_pruned_clinvar_auroc"],
            tolerance=1e-6,
            supporting_artifact="metrics.json",
        ),
        ClaimRecord(
            claim_id="c16_biscale_1b_terminal_collapse",
            claim_type=ClaimType.CAUSAL,
            statement="Terminal attention+penultimate MLP collapse replicates in Evo 2 1B-Base (L24+L23.mlp vs active L17 attention) and is absent in Hurwitz-stable random-weight 1B.",
            metric_key="val_1b_skip_l17attn_minus_l24_abs_err",
            reported_value=metrics["val_1b_skip_l17attn_minus_l24_abs_err"],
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
        print(f"[CS16] 7B skip31+30m max={np.max(e7_s31_30m):.4f}, skip30mix mean={np.mean(e7_s30mix):.4f}, AUROC clean={auroc_7b_clean:.4f} pruned={auroc_7b_pruned:.4f} | 1B max={np.max(e1_s24_23m):.4f}, L17-L24={e1_l17_minus_l24:.4f} | triggered={trig}")
    else:
        out_dir.mkdir(parents=True, exist_ok=True)
        (out_dir / "metrics.json").write_text(json.dumps(metrics, indent=2) + "\n", encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
