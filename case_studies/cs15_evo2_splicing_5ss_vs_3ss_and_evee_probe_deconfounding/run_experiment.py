#!/usr/bin/env python3
"""Case Study 15: Deep cryptic 5' vs 3' splicing & zero-shot Evo 2 vs EVEE (pure CPU)."""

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

CASE_STUDY_ID = "cs15_evo2_splicing_5ss_vs_3ss_and_evee_probe_deconfounding"
HYPOTHESIS_ID = "h15_cryptic_5ss_vs_3ss_asymmetry_and_zeroshot_vs_evee_prior"


def _load_helpers(repo_root: Path) -> Any:
    p = repo_root / "scripts" / "campaign03" / "c3_cpu_helpers.py"
    spec = importlib.util.spec_from_file_location("c3_cpu_helpers", p)
    mod = importlib.util.module_from_spec(spec)
    assert spec and spec.loader
    spec.loader.exec_module(mod)
    return mod


def _paired_rho_diff_cluster_boot_p(
    x_cl: list[str],
    neg_loeuf: np.ndarray,
    s_a: np.ndarray,
    s_b: np.ndarray,
    *,
    n_boot: int = 4000,
    seed: int = 202607,
) -> tuple[float, float, float, float, float]:
    """Paired cluster-bootstrap test for rho(neg_loeuf, s_a) - rho(neg_loeuf, s_b)."""
    # Compute gene-cluster means to avoid pseudoreplication!
    ks, y = _group_means(x_cl, neg_loeuf)
    _, a = _group_means(x_cl, s_a)
    _, b = _group_means(x_cl, s_b)
    rho_a = float(stats.spearmanr(y, a).statistic)
    rho_b = float(stats.spearmanr(y, b).statistic)
    obs = rho_a - rho_b
    rng = np.random.default_rng(seed)
    n = len(ks)
    boot = np.empty(n_boot, dtype=np.float64)
    for i in range(n_boot):
        idx = rng.integers(0, n, size=n)
        ra = float(stats.spearmanr(y[idx], a[idx]).statistic)
        rb = float(stats.spearmanr(y[idx], b[idx]).statistic)
        boot[i] = ra - rb
    p_one = float((1 + int(np.sum(boot <= 0.0))) / (n_boot + 1))
    return rho_a, rho_b, obs, p_one, float(np.quantile(boot, 0.025))


def _group_means(keys: list[str], vals: np.ndarray) -> tuple[list[str], np.ndarray]:
    from collections import defaultdict
    b: dict[str, list[float]] = defaultdict(list)
    for k, v in zip(keys, vals, strict=True):
        if np.isfinite(v):
            b[k].append(float(v))
    ks = sorted(b)
    return ks, np.asarray([float(np.mean(b[k])) for k in ks], dtype=np.float64)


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
    e7_all = {r["c3_idx"]: r for r in h.read_csv_gz(proc / "evo2_7b_scores.csv.gz")}
    e1_all = {r["c3_idx"]: r for r in h.read_csv_gz(proc / "evo2_1b_scores.csv.gz")}
    r1_all = {r["c3_idx"]: r for r in h.read_csv_gz(proc / "evo2_1b_rand_stable_scores.csv.gz")}

    m7 = sorted([r for r in manifest_all if r["in_cohort_7b"] == "1"], key=lambda r: int(r["c3_idx"]))
    exp_m = [r for r in m7 if r["split"] == "exploration"]
    val_m = [r for r in m7 if r["split"] == "validation"]
    ctrl_split = h.verify_c3_split(
        [r["gene_homology_cluster"] for r in exp_m],
        [r["gene_homology_cluster"] for r in val_m],
    )

    # Part A: Deep-exonic (>10 bp) cryptic 5' donor vs cryptic 3' acceptor on validation
    c5_v = [r for r in val_m if r["c3_category"] == "deep_cryptic_5ss"]
    c3_v = [r for r in val_m if r["c3_category"] == "deep_cryptic_3ss"]
    c5_pat = np.array([float(r["label"]) for r in c5_v])
    c3_pat = np.array([float(r["label"]) for r in c3_v])
    c5_dmg7 = np.array([-h.fnum(e7_all[r["c3_idx"]]["evo2_7b_dll_total"]) for r in c5_v])
    c3_dmg7 = np.array([-h.fnum(e7_all[r["c3_idx"]]["evo2_7b_dll_total"]) for r in c3_v])
    c5_dmg1 = np.array([-h.fnum(e1_all[r["c3_idx"]]["evo2_1b_dll_total"]) for r in c5_v])
    c3_dmg1 = np.array([-h.fnum(e1_all[r["c3_idx"]]["evo2_1b_dll_total"]) for r in c3_v])
    c5_evee = np.array([h.fnum(r["evo2_mean_probe"]) for r in c5_v])
    c3_evee = np.array([h.fnum(r["evo2_mean_probe"]) for r in c3_v])
    c5_f25666 = np.array([h.fnum(e7_all[r["c3_idx"]]["f25666_d_pmax"]) for r in c5_v])
    c3_f1050 = np.array([h.fnum(e7_all[r["c3_idx"]]["f1050_d_pmax"]) for r in c3_v])
    c3_ppt = np.array([h.fnum(r["upstream_ppt_y_frac"]) for r in c3_v])
    c3_bp = np.array([h.fnum(r["upstream_has_ytnay_bp"]) for r in c3_v])

    c5_minus_c3_pat = float(np.mean(c5_pat) - np.mean(c3_pat))
    c5_minus_c3_dmg7, c5_c3_dmg7_p = h.two_sample_cluster_perm_p(c5_dmg7, c3_dmg7, n_permutations=4000, seed=args.seed, alternative="greater")

    # Part B: Unsupervised zero-shot Evo 2 ΔLL vs supervised EVEE on benign deep-exonic variants
    ben_v = [r for r in val_m if r["c3_category"] == "deep_missense_ben" and np.isfinite(h.fnum(r["gnomad_loeuf"]))]
    ben_e = [r for r in exp_m if r["c3_category"] == "deep_missense_ben" and np.isfinite(h.fnum(r["gnomad_loeuf"]))]
    ben_cl = [r["gene_homology_cluster"] for r in ben_v]
    neg_l_v = np.array([-h.fnum(r["gnomad_loeuf"]) for r in ben_v])
    evee_v = np.array([h.fnum(r["evo2_mean_probe"]) for r in ben_v])
    dmg7_v = np.array([-h.fnum(e7_all[r["c3_idx"]]["evo2_7b_dll_total"]) for r in ben_v])
    dmg1_v = np.array([-h.fnum(e1_all[r["c3_idx"]]["evo2_1b_dll_total"]) for r in ben_v])
    rn1_v = np.array([-h.fnum(r1_all[r["c3_idx"]]["rand_1b_dll_total"]) for r in ben_v])

    # Cluster-level Spearman rho comparison (zero pseudoreplication!)
    rho_evee, rho_zs7, diff_evee_zs7, boot_p, ci_lo = _paired_rho_diff_cluster_boot_p(
        ben_cl, neg_l_v, evee_v, dmg7_v, n_boot=4000, seed=args.seed
    )
    _, g_y = _group_means(ben_cl, neg_l_v)
    _, g_zs1 = _group_means(ben_cl, dmg1_v)
    _, g_rn1 = _group_means(ben_cl, rn1_v)
    rho_zs1 = float(stats.spearmanr(g_y, g_zs1).statistic)
    rho_rn1 = float(stats.spearmanr(g_y, g_rn1).statistic)

    # Also variant-level sensitivity (reported alongside cluster-level primary!)
    v_rho_evee = float(stats.spearmanr(neg_l_v, evee_v).statistic)
    v_rho_zs7 = float(stats.spearmanr(neg_l_v, dmg7_v).statistic)
    v_rho_zs1 = float(stats.spearmanr(neg_l_v, dmg1_v).statistic)

    # Controls
    # 1. Label shuffle on benign gene-cluster (EVEE - standardized zero-shot 7B) vs -LOEUF
    def _z(a: np.ndarray) -> np.ndarray:
        return (a - np.mean(a)) / max(float(np.std(a)), 1e-8)

    _, g_gap = _group_means(ben_cl, _z(evee_v) - _z(dmg7_v))
    obs_ls, null_ls, p_ls = h.spearman_perm_p(g_gap, g_y, n_permutations=4000, seed=args.seed, alternative="greater")
    ctrl_ls = ControlResult(
        control_type=ControlType.LABEL_SHUFFLE,
        passed=bool(p_ls < 0.05),
        metric_name="val_benign_z_evee_minus_zs7_vs_neg_loeuf_rho",
        observed_value=obs_ls,
        null_value=null_ls,
        p_value=p_ls,
        details={"n_clusters": int(len(g_y))},
    )

    # 2. Random weights control: trained Evo 2 7B vs Hurwitz-stable random 1B zero-shot AUROC on ALL validation path vs ben
    all_v_y = np.array([float(r["label"]) for r in val_m])
    all_v_zs7 = np.array([-h.fnum(e7_all[r["c3_idx"]]["evo2_7b_dll_total"]) for r in val_m])
    all_v_rn1 = np.array([-h.fnum(r1_all[r["c3_idx"]]["rand_1b_dll_total"]) for r in val_m])
    auroc_zs7 = h.auc_binary(all_v_y, all_v_zs7)
    auroc_rn1 = h.auc_binary(all_v_y, all_v_rn1)
    ctrl_rw = ControlResult(
        control_type=ControlType.RANDOM_WEIGHTS,
        passed=bool(auroc_zs7 - auroc_rn1 >= 0.15),
        metric_name="val_zeroshot_7b_vs_rand_1b_auroc",
        observed_value=auroc_zs7,
        null_value=auroc_rn1,
        p_value=None,
        details={"auroc_lift": auroc_zs7 - auroc_rn1},
    )

    # 3. Composition null: -LOEUF + mis_z predicting z(EVEE) - z(zs7) on benign variants beyond seq composition
    Xc_tr = np.asarray([h.comp_vec_from_row(r) for r in ben_e], dtype=np.float64)
    Xr_tr = np.asarray([[-h.fnum(r["gnomad_loeuf"]), h.fnum(r["gnomad_mis_z"]) if np.isfinite(h.fnum(r["gnomad_mis_z"])) else 0.0] for r in ben_e], dtype=np.float64)
    y_tr = _z(np.array([h.fnum(r["evo2_mean_probe"]) for r in ben_e])) - _z(np.array([-h.fnum(e7_all[r["c3_idx"]]["evo2_7b_dll_total"]) for r in ben_e]))
    Xc_ev = np.asarray([h.comp_vec_from_row(r) for r in ben_v], dtype=np.float64)
    Xr_ev = np.asarray([[-h.fnum(r["gnomad_loeuf"]), h.fnum(r["gnomad_mis_z"]) if np.isfinite(h.fnum(r["gnomad_mis_z"])) else 0.0] for r in ben_v], dtype=np.float64)
    y_ev = _z(evee_v) - _z(dmg7_v)
    ctrl_comp = h.composition_r2_lift_test(
        Xc_tr, Xr_tr, y_tr, Xc_ev, Xr_ev, y_ev, ridge_alpha=20.0, n_permutations=500, seed=args.seed, min_lift=0.005
    )

    # 4. Prior baseline: zero-shot Evo 2 7B ΔLL predicting ClinVar pathogenicity (Platt-calibrated strictly on exploration!)
    e_y_all = np.array([float(r["label"]) for r in exp_m])
    e_zs7_all = np.array([-h.fnum(e7_all[r["c3_idx"]]["evo2_7b_dll_total"]) for r in exp_m])
    ctrl_prior = h.prior_baseline_control(e_y_all, all_v_y, all_v_zs7, min_bss=0.05, score_tr=e_zs7_all)

    metrics: dict[str, Any] = {
        "val_benign_evee_cluster_loeuf_rho": round(rho_evee, 6),
        "val_benign_zeroshot7b_cluster_loeuf_rho": round(rho_zs7, 6),
        "val_benign_zeroshot1b_cluster_loeuf_rho": round(rho_zs1, 6),
        "val_benign_rand1b_cluster_loeuf_rho": round(rho_rn1, 6),
        "val_benign_evee_minus_zeroshot7b_loeuf_rho": round(diff_evee_zs7, 6),
        "val_benign_evee_vs_zeroshot7b_perm_p": round(boot_p, 6),
        "val_benign_evee_vs_zs7_ci95_low": round(ci_lo, 6),
        "val_benign_var_evee_loeuf_rho": round(v_rho_evee, 6),
        "val_benign_var_zs7_loeuf_rho": round(v_rho_zs7, 6),
        "val_benign_var_zs1_loeuf_rho": round(v_rho_zs1, 6),
        "val_benign_z_gap_vs_neg_loeuf_rho": round(obs_ls, 6),
        "val_benign_z_gap_perm_p": round(p_ls, 6),
        "val_c5_pat_rate": round(float(np.mean(c5_pat)), 6),
        "val_c3_pat_rate": round(float(np.mean(c3_pat)), 6),
        "val_c5_minus_c3_pat_rate": round(c5_minus_c3_pat, 6),
        "val_c5_mean_dmg7b": round(float(np.mean(c5_dmg7)), 6),
        "val_c3_mean_dmg7b": round(float(np.mean(c3_dmg7)), 6),
        "val_c5_minus_c3_dll7b_damage": round(c5_minus_c3_dmg7, 6),
        "val_c5_minus_c3_dmg7b_p": round(c5_c3_dmg7_p, 6),
        "val_c5_mean_dmg1b": round(float(np.mean(c5_dmg1)), 6),
        "val_c3_mean_dmg1b": round(float(np.mean(c3_dmg1)), 6),
        "val_c5_mean_evee": round(float(np.mean(c5_evee)), 6),
        "val_c3_mean_evee": round(float(np.mean(c3_evee)), 6),
        "val_c5_mean_f25666_d_pmax": round(float(np.mean(c5_f25666)), 6),
        "val_c3_mean_f1050_d_pmax": round(float(np.mean(c3_f1050)), 6),
        "val_c3_mean_ppt_y_frac": round(float(np.mean(c3_ppt)), 6),
        "val_c3_ytnay_bp_frac": round(float(np.mean(c3_bp)), 6),
        "val_all_zeroshot7b_auroc": round(auroc_zs7, 6),
        "val_all_rand1b_auroc": round(auroc_rn1, 6),
        "val_n_c5": int(len(c5_v)),
        "val_n_c3": int(len(c3_v)),
        "val_n_ben_clusters": int(len(g_y)),
        "composition_null_r2_comp": round(float(ctrl_comp.details["r2_composition_only"]), 6),
        "composition_null_r2_joint": round(float(ctrl_comp.details["r2_joint"]), 6),
        "composition_null_r2_lift": round(float(ctrl_comp.details["r2_lift"]), 6),
        "composition_null_p": round(float(ctrl_comp.p_value), 6),
        "prior_baseline_brier_skill": round(float(ctrl_prior.observed_value), 6),
        "prior_baseline_mcc": round(float(ctrl_prior.details["mcc"]), 6),
    }

    claims = [
        ClaimRecord(
            claim_id="c15_evee_amplifies_gene_prior",
            claim_type=ClaimType.CORRELATIONAL,
            statement="On held-out benign deep-exonic variants, supervised EVEE probe scores correlate more strongly with gnomAD gene constraint (-LOEUF) than raw unsupervised Evo 2 7B zero-shot ΔLL.",
            metric_key="val_benign_evee_minus_zeroshot7b_loeuf_rho",
            reported_value=metrics["val_benign_evee_minus_zeroshot7b_loeuf_rho"],
            tolerance=1e-6,
            supporting_artifact="metrics.json",
        ),
        ClaimRecord(
            claim_id="c15_cryptic_5ss_vs_3ss_asymmetry",
            claim_type=ClaimType.CORRELATIONAL,
            statement="Deep-exonic cryptic 5' splice donors show higher ClinVar pathogenicity and stronger Evo 2 7B zero-shot penalty than cryptic 3' acceptors.",
            metric_key="val_c5_minus_c3_dll7b_damage",
            reported_value=metrics["val_c5_minus_c3_dll7b_damage"],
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
        print(f"[CS15] evee_rho={rho_evee:.4f} vs zs7={rho_zs7:.4f} (diff={diff_evee_zs7:.4f}, p={boot_p:.5f}) | c5-c3 pat={c5_minus_c3_pat:.4f} dmg7={c5_minus_c3_dmg7:.4f} | comp_lift={ctrl_comp.details['r2_lift']:.4f} | triggered={trig}")
    else:
        out_dir.mkdir(parents=True, exist_ok=True)
        (out_dir / "metrics.json").write_text(json.dumps(metrics, indent=2) + "\n", encoding="utf-8")
    return 0


if __name__ == "__main__":
    sys.exit(main())
