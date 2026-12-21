#!/usr/bin/env python3
"""Case Study 14: Causal Layer-26->31 surgical SAE patching, ablation & steering (pure CPU reader)."""

from __future__ import annotations

import argparse
import importlib.util
import json
import sys
from pathlib import Path
from typing import Any

import numpy as np
from scipy import stats

from bioai_interp.contracts import ClaimRecord, ClaimType, ControlResult, ControlType
from bioai_interp.controls import set_deterministic_seed
from bioai_interp.env import configure_headless_env
from bioai_interp.protocol import find_repo_root

CASE_STUDY_ID = "cs14_evo2_causal_sae_ablation_and_patching"
HYPOTHESIS_ID = "h14_causal_sae_patching_specificity_and_double_dissociation"


def _load_helpers(repo_root: Path) -> Any:
    p = repo_root / "scripts" / "campaign03" / "c3_cpu_helpers.py"
    spec = importlib.util.spec_from_file_location("c3_cpu_helpers", p)
    mod = importlib.util.module_from_spec(spec)
    assert spec and spec.loader
    spec.loader.exec_module(mod)
    return mod


def _mean_col(rows: list[dict[str, str]], col: str) -> np.ndarray:
    return np.asarray([float(r[col]) if r[col] not in {"", "nan", "NaN"} else np.nan for r in rows], dtype=np.float64)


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
    all_rows = h.read_csv_gz(proc / "sae_causal_interventions.csv.gz")
    manifest_map = {r["c3_idx"]: r for r in h.read_csv_gz(proc / "c3_cohort_manifest.csv.gz")}
    exp_rows = [r for r in all_rows if r["split"] == "exploration"]
    val_rows = [r for r in all_rows if r["split"] == "validation"]

    ctrl_split = h.verify_c3_split(
        [r["gene_homology_cluster"] for r in exp_rows],
        [r["gene_homology_cluster"] for r in val_rows],
    )

    max_id_err = float(max(abs(float(r["identity_abs_err"])) for r in all_rows))

    # Validation subgroups
    canon_v = [r for r in val_rows if r["c3_category"] in {"canon_5ss_pat", "canon_3ss_pat"}]
    c5_can_v = [r for r in val_rows if r["c3_category"] == "canon_5ss_pat"]
    c3_can_v = [r for r in val_rows if r["c3_category"] == "canon_3ss_pat"]
    mp_v = [r for r in val_rows if r["c3_category"] == "deep_missense_pat"]
    cry5_v = [r for r in val_rows if r["c3_category"] == "deep_cryptic_5ss"]
    cry3_v = [r for r in val_rows if r["c3_category"] == "deep_cryptic_3ss"]
    ben_v = [r for r in val_rows if r["c3_category"] == "deep_missense_ben"]

    # 1. Causal necessity: S_splice_k25 rescue on canonical splice pathogenic vs R=20 norm-matched random SAE
    can_cl = [r["gene_homology_cluster"] for r in canon_v]
    can_sp_res = _mean_col(canon_v, "rescue_splice_25")
    can_rn_res = _mean_col(canon_v, "rand_splice_mean_rescue")
    can_rw_res = _mean_col(canon_v, "rw_rescue_splice_25")
    can_co_res = _mean_col(canon_v, "rescue_coding_25")
    can_dll_clean = _mean_col(canon_v, "dll_clean")

    # Also deep missense pathogenic rescues
    mp_cl = [r["gene_homology_cluster"] for r in mp_v]
    mp_sp_res = _mean_col(mp_v, "rescue_splice_25")
    mp_co_res = _mean_col(mp_v, "rescue_coding_25")
    mp_rn_co_res = _mean_col(mp_v, "rand_coding_mean_rescue")
    mp_dll_clean = _mean_col(mp_v, "dll_clean")

    g_can_ks, g_can_diff = h.group_mean_by_key(can_cl, can_sp_res - can_rn_res)
    _, g_can_sp = h.group_mean_by_key(can_cl, can_sp_res)
    _, g_can_rn = h.group_mean_by_key(can_cl, can_rn_res)
    _, g_can_rw = h.group_mean_by_key(can_cl, can_rw_res)
    _, g_can_co = h.group_mean_by_key(can_cl, can_co_res)
    _, g_can_cln = h.group_mean_by_key(can_cl, can_dll_clean)

    _, g_mp_sp = h.group_mean_by_key(mp_cl, mp_sp_res)
    _, g_mp_co = h.group_mean_by_key(mp_cl, mp_co_res)
    _, g_mp_rn_co = h.group_mean_by_key(mp_cl, mp_rn_co_res)
    _, g_mp_cln = h.group_mean_by_key(mp_cl, mp_dll_clean)

    obs_over_rand = float(np.mean(g_can_diff))
    wilc_p = float(stats.wilcoxon(g_can_diff, alternative="greater").pvalue)
    obs_ls, ls_p, ci_lo, ci_hi = h.cluster_signflip_p(g_can_diff, n_permutations=4000, seed=args.seed, alternative="greater")

    # Double dissociation interaction:
    # (S_splice: canon - missense) - (S_coding: canon - missense)
    dd_inter = float((np.mean(g_can_sp) - np.mean(g_mp_sp)) - (np.mean(g_can_co) - np.mean(g_mp_co)))

    # Rescue minus downstream random_weights Layers 27-31
    res_minus_rw = float(np.mean(g_can_sp - g_can_rw))
    rw_p = float(stats.wilcoxon(g_can_sp - g_can_rw, alternative="greater").pvalue)

    # Published anchors [f/25666, f/1050] on 5' vs 3' canonical splice & cryptic 5' vs 3'
    anc5_on_c5 = float(np.mean(_mean_col(c5_can_v, "rescue_anchor_5ss")))
    anc5_on_c3 = float(np.mean(_mean_col(c3_can_v, "rescue_anchor_5ss")))
    anc3_on_c3 = float(np.mean(_mean_col(c3_can_v, "rescue_anchor_3ss")))
    anc_both_on_can = float(np.mean(_mean_col(canon_v, "rescue_anchor_both")))
    sp_on_cry5 = float(np.mean(_mean_col(cry5_v, "rescue_splice_25")))
    sp_on_cry3 = float(np.mean(_mean_col(cry3_v, "rescue_splice_25")))
    anc5_on_cry5 = float(np.mean(_mean_col(cry5_v, "rescue_anchor_5ss")))

    # Steering sufficiency on held-out benign deep missense
    st_sp = _mean_col(ben_v, "steer_splice_dll")
    st_rn = _mean_col(ben_v, "steer_rand_mean_dll")
    st_mask = np.isfinite(st_sp) & np.isfinite(st_rn)
    steer_diff = float(np.mean(st_sp[st_mask] - st_rn[st_mask]))
    steer_p = float(stats.wilcoxon(st_sp[st_mask] - st_rn[st_mask], alternative="less").pvalue) if np.sum(st_mask) >= 6 else 1.0

    # Gene-prior ablation on constrained (LOEUF <= 0.35) vs unconstrained (LOEUF >= 1.0) benign loci
    ben_lo = [r for r in ben_v if np.isfinite(h.fnum(r["gnomad_loeuf"])) and h.fnum(r["gnomad_loeuf"]) <= 0.35]
    ben_hi = [r for r in ben_v if np.isfinite(h.fnum(r["gnomad_loeuf"])) and h.fnum(r["gnomad_loeuf"]) >= 1.0]
    gp_shift_lo = float(np.mean(_mean_col(ben_lo, "shift_ablate_gene_25_alt")))
    gp_shift_hi = float(np.mean(_mean_col(ben_hi, "shift_ablate_gene_25_alt")))
    gp_norm_delta_lo = float(np.mean(_mean_col(ben_lo, "l27_ref_win_norm_ablate_gene") - _mean_col(ben_lo, "l27_ref_win_norm_clean")))
    gp_norm_delta_hi = float(np.mean(_mean_col(ben_hi, "l27_ref_win_norm_ablate_gene") - _mean_col(ben_hi, "l27_ref_win_norm_clean")))

    # Mandatory controls
    ctrl_causal = ControlResult(
        control_type=ControlType.CAUSAL_INTERVENTION,
        passed=bool(obs_over_rand >= 0.50 and wilc_p < 0.05 and dd_inter >= 0.50),
        metric_name="val_canon_splice_rescue_over_rand_sae",
        observed_value=float(np.mean(g_can_sp)),
        null_value=float(np.mean(g_can_rn)),
        p_value=wilc_p,
        details={
            "rescue_over_rand_sae": obs_over_rand,
            "double_dissoc_interaction": dd_inter,
            "n_canon_clusters": int(len(g_can_ks)),
            "n_rand_sets": 20,
            "max_identity_abs_err": max_id_err,
        },
    )
    ctrl_rw = ControlResult(
        control_type=ControlType.RANDOM_WEIGHTS,
        passed=bool(res_minus_rw >= 0.50 and rw_p < 0.05),
        metric_name="val_canon_splice_rescue_vs_rw_downstream",
        observed_value=float(np.mean(g_can_sp)),
        null_value=float(np.mean(g_can_rw)),
        p_value=rw_p,
        details={"lift_over_rw": res_minus_rw},
    )
    ctrl_ls = ControlResult(
        control_type=ControlType.LABEL_SHUFFLE,
        passed=bool(ls_p < 0.05),
        metric_name="val_canon_splice_rescue_over_rand_sae",
        observed_value=obs_ls,
        null_value=0.0,
        p_value=ls_p,
        details={"n_clusters": int(len(g_can_ks)), "ci95_low": ci_lo, "ci95_high": ci_hi},
    )

    # Composition null: incremental R^2 of intervention norm + circuit indicator predicting rescue
    # (restricted to variants with matched random-SAE splice controls: canon, cryptic, missense_pat)
    exp_sp_sub = [r for r in exp_rows if np.isfinite(h.fnum(r["rand_splice_mean_rescue"]))]
    val_sp_sub = [r for r in val_rows if np.isfinite(h.fnum(r["rand_splice_mean_rescue"]))]
    Xc_tr = np.asarray([h.comp_vec_from_row(manifest_map[r["c3_idx"]]) for r in exp_sp_sub], dtype=np.float64)
    Xr_tr = np.asarray([[1.0 if r["c3_category"] in {"canon_5ss_pat", "canon_3ss_pat"} else 0.0, float(r["norm_dh_splice_25"])] for r in exp_sp_sub], dtype=np.float64)
    y_tr = _mean_col(exp_sp_sub, "rescue_splice_25") - _mean_col(exp_sp_sub, "rand_splice_mean_rescue")
    Xc_ev = np.asarray([h.comp_vec_from_row(manifest_map[r["c3_idx"]]) for r in val_sp_sub], dtype=np.float64)
    Xr_ev = np.asarray([[1.0 if r["c3_category"] in {"canon_5ss_pat", "canon_3ss_pat"} else 0.0, float(r["norm_dh_splice_25"])] for r in val_sp_sub], dtype=np.float64)
    y_ev = _mean_col(val_sp_sub, "rescue_splice_25") - _mean_col(val_sp_sub, "rand_splice_mean_rescue")
    ctrl_comp = h.composition_r2_lift_test(
        Xc_tr, Xr_tr, y_tr, Xc_ev, Xr_ev, y_ev, ridge_alpha=10.0, n_permutations=500, seed=args.seed, min_lift=0.02
    )

    # Prior baseline: rescue > 0 for canonical splice vs deep missense (Platt-calibrated strictly on exploration!)
    y_bin_tr = np.array([1.0 if r["c3_category"] in {"canon_5ss_pat", "canon_3ss_pat"} else 0.0 for r in exp_sp_sub])
    y_bin_ev = np.array([1.0 if r["c3_category"] in {"canon_5ss_pat", "canon_3ss_pat"} else 0.0 for r in val_sp_sub])
    ctrl_prior = h.prior_baseline_control(y_bin_tr, y_bin_ev, y_ev, min_bss=0.0, score_tr=y_tr)

    metrics: dict[str, Any] = {
        "val_canon_splice_dll_clean": round(float(np.mean(g_can_cln)), 6),
        "val_canon_splice_rescue_s_splice_25": round(float(np.mean(g_can_sp)), 6),
        "val_canon_splice_rescue_rand_sae_mean": round(float(np.mean(g_can_rn)), 6),
        "val_canon_splice_rescue_over_rand_sae": round(obs_over_rand, 6),
        "val_canon_splice_vs_rand_wilcoxon_p": round(wilc_p, 6),
        "val_canon_splice_vs_rand_signflip_p": round(ls_p, 6),
        "val_canon_splice_ci95_low": round(ci_lo, 6),
        "val_canon_splice_ci95_high": round(ci_hi, 6),
        "val_canon_splice_rescue_s_coding_25": round(float(np.mean(g_can_co)), 6),
        "val_canon_splice_rescue_rw_downstream": round(float(np.mean(g_can_rw)), 6),
        "val_canon_splice_rescue_minus_rw_downstream": round(res_minus_rw, 6),
        "val_canon_splice_rw_p": round(rw_p, 6),
        "val_deep_mp_dll_clean": round(float(np.mean(g_mp_cln)), 6),
        "val_deep_mp_rescue_s_splice_25": round(float(np.mean(g_mp_sp)), 6),
        "val_deep_mp_rescue_s_coding_25": round(float(np.mean(g_mp_co)), 6),
        "val_deep_mp_rescue_rand_coding_mean": round(float(np.mean(g_mp_rn_co)), 6),
        "val_canon_splice_double_dissoc_interaction": round(dd_inter, 6),
        "val_anchor_f25666_rescue_on_c5_canon": round(anc5_on_c5, 6),
        "val_anchor_f25666_rescue_on_c3_canon": round(anc5_on_c3, 6),
        "val_anchor_f1050_rescue_on_c3_canon": round(anc3_on_c3, 6),
        "val_anchor_both_rescue_on_canon": round(anc_both_on_can, 6),
        "val_s_splice_rescue_on_cry5": round(sp_on_cry5, 6),
        "val_s_splice_rescue_on_cry3": round(sp_on_cry3, 6),
        "val_anchor_f25666_rescue_on_cry5": round(anc5_on_cry5, 6),
        "val_steer_splice_benign_dll": round(float(np.mean(st_sp[st_mask])), 6),
        "val_steer_rand_benign_dll": round(float(np.mean(st_rn[st_mask])), 6),
        "val_steer_splice_minus_rand_dll": round(steer_diff, 6),
        "val_steer_splice_p": round(steer_p, 6),
        "val_ablate_gene_shift_ben_lo": round(gp_shift_lo, 6),
        "val_ablate_gene_shift_ben_hi": round(gp_shift_hi, 6),
        "val_ablate_gene_l27_norm_delta_lo": round(gp_norm_delta_lo, 6),
        "val_ablate_gene_l27_norm_delta_hi": round(gp_norm_delta_hi, 6),
        "max_identity_abs_err": round(max_id_err, 8),
        "val_n_canon_clusters": int(len(g_can_ks)),
        "val_n_mp_variants": int(len(mp_v)),
        "composition_null_r2_lift": round(float(ctrl_comp.details["r2_lift"]), 6),
        "prior_baseline_brier_skill": round(float(ctrl_prior.observed_value), 6),
    }

    claims = [
        ClaimRecord(
            claim_id="c14_causal_s_splice_necessity",
            claim_type=ClaimType.CAUSAL,
            statement="Error-preserving surgical patching of frozen Layer-26 SAE circuit S_splice_k25 propagated through Layers 27-31 causally rescues canonical splice ΔLL far above R=20 norm-matched random-SAE controls.",
            metric_key="val_canon_splice_rescue_over_rand_sae",
            reported_value=metrics["val_canon_splice_rescue_over_rand_sae"],
            tolerance=1e-6,
            supporting_artifact="metrics.json",
        ),
        ClaimRecord(
            claim_id="c14_causal_double_dissociation",
            claim_type=ClaimType.CAUSAL,
            statement="Surgical patching yields a positive causal double dissociation between S_splice_k25 (canonical splice) and S_coding_k25 (deep-exonic missense) across held-out homology clusters.",
            metric_key="val_canon_splice_double_dissoc_interaction",
            reported_value=metrics["val_canon_splice_double_dissoc_interaction"],
            tolerance=1e-6,
            supporting_artifact="metrics.json",
        ),
        ClaimRecord(
            claim_id="c14_pretrained_downstream_dependence",
            claim_type=ClaimType.CAUSAL,
            statement="S_splice_k25 causal rescue strictly depends on pretrained Evo 2 Layers 27-31, exceeding randomly re-initialized downstream Layers 27-31.",
            metric_key="val_canon_splice_rescue_minus_rw_downstream",
            reported_value=metrics["val_canon_splice_rescue_minus_rw_downstream"],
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
            controls=[ctrl_split, ctrl_rw, ctrl_ls, ctrl_comp, ctrl_prior, ctrl_causal],
            data_sources=h.default_c3_data_sources(repo_root),
            corroborated_claims=claims,
        )
        print(f"[CS14] rescue_over_rand={obs_over_rand:.4f} (p={wilc_p:.5f}), dd={dd_inter:.4f}, vs_rw={res_minus_rw:.4f}, max_id={max_id_err:.2e} | triggered={trig}")
    else:
        out_dir.mkdir(parents=True, exist_ok=True)
        (out_dir / "metrics.json").write_text(json.dumps(metrics, indent=2) + "\n", encoding="utf-8")
    return 0


if __name__ == "__main__":
    sys.exit(main())
