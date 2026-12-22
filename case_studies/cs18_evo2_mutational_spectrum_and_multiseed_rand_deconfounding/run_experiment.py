#!/usr/bin/env python3
"""Case Study 18: Multi-seed random 1B sign collapse & mutational-spectrum deconfounding (pure CPU)."""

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

CASE_STUDY_ID = "cs18_evo2_mutational_spectrum_and_multiseed_rand_deconfounding"
HYPOTHESIS_ID = "h18_multiseed_rand_sign_collapse_and_spectrum_lift"
RAND_SEEDS = [202611, 202612, 202613, 202614, 202615, 202616, 202617, 202618]


def _load_helpers(repo_root: Path) -> Any:
    p = repo_root / "scripts" / "campaign04" / "c4_cpu_helpers.py"
    spec = importlib.util.spec_from_file_location("c4_cpu_helpers", p)
    mod = importlib.util.module_from_spec(spec)
    assert spec and spec.loader
    spec.loader.exec_module(mod)
    return mod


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
    man_all = h.read_csv_gz(proc3 / "c3_cohort_manifest.csv.gz")
    m7 = sorted([r for r in man_all if r["in_cohort_7b"] == "1"], key=lambda r: int(r["c3_idx"]))
    ms_map = {r["c3_idx"]: r for r in h.read_csv_gz(proc4 / "multiseed_rand_1b_scores.csv.gz")}
    e7_map = {r["c3_idx"]: r for r in h.read_csv_gz(proc3 / "evo2_7b_scores.csv.gz")}
    circ = json.loads((proc4 / "c4_exploration_circuits.json").read_text(encoding="utf-8"))

    exp_idx = [i for i, r in enumerate(m7) if r["split"] == "exploration"]
    val_idx = [i for i, r in enumerate(m7) if r["split"] == "validation"]
    exp_m = [m7[i] for i in exp_idx]
    val_m = [m7[i] for i in val_idx]
    ctrl_split = h.verify_c4_split(
        [r["gene_homology_cluster"] for r in exp_m],
        [r["gene_homology_cluster"] for r in val_m],
    )

    # M=8 random 1B seed audit on held-out validation
    y_val_all = np.array([float(r["label"]) for r in val_m])
    zs7_val_all = np.array([-h.fnum(e7_map[r["c3_idx"]]["evo2_7b_dll_total"]) for r in val_m])
    auroc_zs7 = h.auc_binary(y_val_all, zs7_val_all)

    ben_v = [r for r in val_m if r["c3_category"] == "deep_missense_ben" and np.isfinite(h.fnum(r["gnomad_loeuf"]))]
    ben_cl = [r["gene_homology_cluster"] for r in ben_v]
    neg_lo_ben = np.array([-h.fnum(r["gnomad_loeuf"]) for r in ben_v])
    dgc_ben = np.array([h.fnum(ms_map[r["c3_idx"]]["delta_gc_base"]) for r in ben_v])
    g_ks_ben, g_lo_ben = h.group_mean_by_key(ben_cl, neg_lo_ben)

    per_seed: dict[str, dict[str, float]] = {}
    dgc_rhos, lo_rhos, aurocs = [], [], []
    ben_seed_mats = []
    for sd in RAND_SEEDS:
        s_all = np.array([-h.fnum(ms_map[r["c3_idx"]][f"rand_s{sd}_dll_total"]) for r in val_m])
        s_ben = np.array([-h.fnum(ms_map[r["c3_idx"]][f"rand_s{sd}_dll_total"]) for r in ben_v])
        ben_seed_mats.append(s_ben)
        _, g_s = h.group_mean_by_key(ben_cl, s_ben)
        r_dgc = float(stats.spearmanr(s_ben, dgc_ben).statistic)
        r_lo = float(stats.spearmanr(g_s, g_lo_ben).statistic)
        au = h.auc_binary(y_val_all, s_all)
        dgc_rhos.append(r_dgc)
        lo_rhos.append(r_lo)
        aurocs.append(au)
        per_seed[str(sd)] = {
            "rho_delta_gc": round(r_dgc, 6),
            "cluster_rho_neg_loeuf": round(r_lo, 6),
            "clinvar_auroc": round(au, 6),
        }

    avg_ben = np.mean(ben_seed_mats, axis=0)
    _, g_avg_ben = h.group_mean_by_key(ben_cl, avg_ben)
    ms_avg_rho, ms_avg_null, ms_avg_p = h.spearman_perm_p(g_avg_ben, g_lo_ben, n_permutations=4000, seed=args.seed, alternative="two-sided")

    # Compare frozen S_gene_prior_k25 against composition + 12-class SNV + CpG spectrum on -LOEUF
    sae_npz = np.load(proc3 / "evo2_7b_sae_sparse.npz", allow_pickle=False)
    n_all = len(m7)
    n_lat = int(sae_npz["n_latents"].flat[0])
    rw_csr = sparse.csr_matrix(
        (sae_npz["rw_data"].astype(np.float32), sae_npz["rw_indices"], sae_npz["rw_indptr"]),
        shape=(n_all, n_lat),
    )
    gp25 = [int(x) for x in circ["S_gene_prior_k25"]]

    dp_exp_i = [i for i in exp_idx if m7[i]["c3_category"] in {"deep_missense_ben", "deep_missense_pat"} and np.isfinite(h.fnum(m7[i]["gnomad_loeuf"]))]
    dp_val_i = [i for i in val_idx if m7[i]["c3_category"] in {"deep_missense_ben", "deep_missense_pat"} and np.isfinite(h.fnum(m7[i]["gnomad_loeuf"]))]

    X_comp_tr = np.asarray([h.comp_vec_from_row(m7[i]) for i in dp_exp_i], dtype=np.float64)
    X_comp_ev = np.asarray([h.comp_vec_from_row(m7[i]) for i in dp_val_i], dtype=np.float64)
    X_spec_tr = np.asarray([h.spectrum_vec_from_row(m7[i], ms_map[m7[i]["c3_idx"]]) for i in dp_exp_i], dtype=np.float64)
    X_spec_ev = np.asarray([h.spectrum_vec_from_row(m7[i], ms_map[m7[i]["c3_idx"]]) for i in dp_val_i], dtype=np.float64)
    X_gp_tr = rw_csr[dp_exp_i][:, gp25].toarray().astype(np.float64)
    X_gp_ev = rw_csr[dp_val_i][:, gp25].toarray().astype(np.float64)
    y_lo_tr = np.array([-h.fnum(m7[i]["gnomad_loeuf"]) for i in dp_exp_i], dtype=np.float64)
    y_lo_ev = np.array([-h.fnum(m7[i]["gnomad_loeuf"]) for i in dp_val_i], dtype=np.float64)

    ctrl_comp = h.composition_r2_lift_test(
        X_spec_tr, X_gp_tr, y_lo_tr, X_spec_ev, X_gp_ev, y_lo_ev,
        ridge_alpha=20.0, n_permutations=1000, seed=args.seed, min_lift=0.04,
        metric_name="r2_lift_over_composition_and_spectrum",
    )
    ctrl_comp_only = h.composition_r2_lift_test(
        X_comp_tr, X_gp_tr, y_lo_tr, X_comp_ev, X_gp_ev, y_lo_ev,
        ridge_alpha=20.0, n_permutations=500, seed=args.seed, min_lift=0.04,
    )

    # Also test cluster-level Spearman of exploration-fitted S_gene_prior_k25 probe vs -LOEUF
    probes = np.load(repo_root / "data" / "processed" / "campaign04" / "c4_exploration_probes.npz", allow_pickle=False)
    gp_score_tr = h.apply_saved_probe(X_gp_tr, probes, "probe_sae_gp25_loeuf")
    gp_score_ev = h.apply_saved_probe(X_gp_ev, probes, "probe_sae_gp25_loeuf")
    dp_val_cl = [m7[i]["gene_homology_cluster"] for i in dp_val_i]
    g_dp_ks, g_gp_s = h.group_mean_by_key(dp_val_cl, gp_score_ev)
    _, g_dp_lo = h.group_mean_by_key(dp_val_cl, y_lo_ev)
    obs_ls, null_ls, p_ls = h.spearman_perm_p(g_gp_s, g_dp_lo, n_permutations=4000, seed=args.seed, alternative="greater")

    # Zero-shot Evo 2 7B on benign -LOEUF (cluster-level)
    zs7_ben = np.array([-h.fnum(e7_map[r["c3_idx"]]["evo2_7b_dll_total"]) for r in ben_v])
    _, g_zs7_ben = h.group_mean_by_key(ben_cl, zs7_ben)
    rho_zs7_ben = float(stats.spearmanr(g_zs7_ben, g_lo_ben).statistic)

    ctrl_rw = ControlResult(
        control_type=ControlType.RANDOM_WEIGHTS,
        passed=bool(auroc_zs7 - max(aurocs) >= 0.15 and abs(ms_avg_rho) < 0.10),
        metric_name="val_zs7b_minus_rand1b_max_clinvar_auroc",
        observed_value=auroc_zs7,
        null_value=float(max(aurocs)),
        p_value=None,
        details={"multiseed_avg_benign_loeuf_rho": ms_avg_rho, "n_seeds": len(RAND_SEEDS)},
    )
    ctrl_ls = ControlResult(
        control_type=ControlType.LABEL_SHUFFLE,
        passed=bool(p_ls < 0.05),
        metric_name="val_sae_gp25_cluster_loeuf_rho",
        observed_value=obs_ls,
        null_value=null_ls,
        p_value=p_ls,
        details={"n_clusters": int(len(g_dp_ks))},
    )
    # Prior baseline: S_gene_prior_k25 probe predicting constrained genes (LOEUF <= 0.5) vs marginal prior (BSS > 0)
    ctrl_prior = h.prior_baseline_control(
        (y_lo_tr >= -0.5).astype(float), (y_lo_ev >= -0.5).astype(float), gp_score_ev, min_bss=0.0, score_tr=gp_score_tr
    )

    metrics: dict[str, Any] = {
        "val_rand1b_max_abs_delta_gc_rho": round(float(np.max(np.abs(dgc_rhos))), 6),
        "val_rand1b_median_abs_delta_gc_rho": round(float(np.median(np.abs(dgc_rhos))), 6),
        "val_rand1b_multiseed_loeuf_rho": round(ms_avg_rho, 6),
        "val_rand1b_multiseed_abs_loeuf_rho": round(abs(ms_avg_rho), 6),
        "val_rand1b_multiseed_loeuf_p": round(ms_avg_p, 6),
        "val_rand1b_mean_abs_loeuf_rho": round(float(np.mean(np.abs(lo_rhos))), 6),
        "val_rand1b_n_pos_loeuf_seeds": int(sum(1 for x in lo_rhos if x > 0)),
        "val_rand1b_max_clinvar_auroc": round(float(max(aurocs)), 6),
        "val_rand1b_mean_clinvar_auroc": round(float(np.mean(aurocs)), 6),
        "val_zs7b_clinvar_auroc": round(auroc_zs7, 6),
        "val_zs7b_minus_rand1b_max_clinvar_auroc": round(auroc_zs7 - float(max(aurocs)), 6),
        "val_zs7b_benign_cluster_loeuf_rho": round(rho_zs7_ben, 6),
        "val_sae_gp25_cluster_loeuf_rho": round(obs_ls, 6),
        "val_sae_gp25_cluster_loeuf_p": round(p_ls, 6),
        "val_sae_gp25_comp_only_r2_lift": round(float(ctrl_comp_only.details["r2_lift"]), 6),
        "val_sae_gp25_spectrum_r2_comp_spec": round(float(ctrl_comp.details["r2_composition_only"]), 6),
        "val_sae_gp25_spectrum_r2_joint": round(float(ctrl_comp.details["r2_joint"]), 6),
        "val_sae_gp25_spectrum_r2_lift": round(float(ctrl_comp.details["r2_lift"]), 6),
        "val_sae_gp25_spectrum_perm_p": round(float(ctrl_comp.p_value), 6),
        "val_n_ben_clusters": int(len(g_ks_ben)),
        "val_n_dp_clusters": int(len(g_dp_ks)),
        "composition_null_r2_lift": round(float(ctrl_comp.details["r2_lift"]), 6),
        "prior_baseline_brier_skill": round(float(ctrl_prior.observed_value), 6),
        "prior_baseline_mcc": round(float(ctrl_prior.details["mcc"]), 6),
        "per_seed": per_seed,
    }

    claims = [
        ClaimRecord(
            claim_id="c18_rand1b_gc_bias_and_sign_collapse",
            claim_type=ClaimType.CORRELATIONAL,
            statement="Individual Hurwitz-stable random 1B seeds exhibit strong spurious delta-GC bias, while averaging M=8 independent seeds collapses the spurious benign -LOEUF correlation near zero.",
            metric_key="val_rand1b_multiseed_abs_loeuf_rho",
            reported_value=metrics["val_rand1b_multiseed_abs_loeuf_rho"],
            tolerance=1e-6,
            supporting_artifact="metrics.json",
        ),
        ClaimRecord(
            claim_id="c18_sae_gp25_spectrum_r2_lift",
            claim_type=ClaimType.CORRELATIONAL,
            statement="Frozen Evo 2 7B S_gene_prior_k25 SAE latents add substantial incremental R^2 for gnomAD v4.1 -LOEUF beyond both sequence composition and 12-class SNV+CpG mutational spectrum.",
            metric_key="val_sae_gp25_spectrum_r2_lift",
            reported_value=metrics["val_sae_gp25_spectrum_r2_lift"],
            tolerance=1e-6,
            supporting_artifact="metrics.json",
        ),
        ClaimRecord(
            claim_id="c18_zs7b_beats_all_random_seeds",
            claim_type=ClaimType.CORRELATIONAL,
            statement="Trained Evo 2 7B zero-shot ΔLL exceeds the maximum ClinVar AUROC across all 8 Hurwitz-stable random-weight 1B seeds by a wide margin.",
            metric_key="val_zs7b_minus_rand1b_max_clinvar_auroc",
            reported_value=metrics["val_zs7b_minus_rand1b_max_clinvar_auroc"],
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
            controls=[ctrl_split, ctrl_rw, ctrl_ls, ctrl_comp, ctrl_prior],
            data_sources=h.default_c4_data_sources(repo_root),
            corroborated_claims=claims,
        )
        print(f"[CS18] max|GC|={np.max(np.abs(dgc_rhos)):.3f}, M8 avg rho={ms_avg_rho:+.4f}, 7B-max_r={auroc_zs7-max(aurocs):+.4f}, spec_lift={ctrl_comp.details['r2_lift']:+.4f} (p={ctrl_comp.p_value:.5f}) | triggered={trig}")
    else:
        out_dir.mkdir(parents=True, exist_ok=True)
        (out_dir / "metrics.json").write_text(json.dumps(metrics, indent=2) + "\n", encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
