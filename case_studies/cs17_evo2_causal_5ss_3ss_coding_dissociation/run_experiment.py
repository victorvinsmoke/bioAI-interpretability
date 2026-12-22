#!/usr/bin/env python3
"""Case Study 17: Causal triple dissociation of L26 5'/3'/coding SAE circuits (pure CPU)."""

from __future__ import annotations

import argparse
import importlib.util
import json
from pathlib import Path
from typing import Any

import numpy as np

from bioai_interp.contracts import ClaimRecord, ClaimType, ControlResult, ControlType
from bioai_interp.controls import set_deterministic_seed
from bioai_interp.env import configure_headless_env
from bioai_interp.protocol import find_repo_root

CASE_STUDY_ID = "cs17_evo2_causal_5ss_3ss_coding_dissociation"
HYPOTHESIS_ID = "h17_triple_causal_sae_dissociation_5ss_3ss_coding"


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
    all_rows = h.read_csv_gz(proc4 / "c4_causal_circuits.csv.gz")
    manifest_map = {r["c3_idx"]: r for r in h.read_csv_gz(proc3 / "c3_cohort_manifest.csv.gz")}
    exp_rows = [r for r in all_rows if r["split"] == "exploration"]
    val_rows = [r for r in all_rows if r["split"] == "validation"]

    ctrl_split = h.verify_c4_split(
        [r["gene_homology_cluster"] for r in exp_rows],
        [r["gene_homology_cluster"] for r in val_rows],
    )
    max_id_err = float(max(abs(float(r["identity_abs_err"])) for r in all_rows))

    c5_v = [r for r in val_rows if r["c3_category"] == "canon_5ss_pat"]
    c3_v = [r for r in val_rows if r["c3_category"] == "canon_3ss_pat"]
    mp_v = [r for r in val_rows if r["c3_category"] == "deep_missense_pat"]
    cry5_v = [r for r in val_rows if r["c3_category"] == "deep_cryptic_5ss"]
    cry3_v = [r for r in val_rows if r["c3_category"] == "deep_cryptic_3ss"]

    c5_cl = [r["gene_homology_cluster"] for r in c5_v]
    c3_cl = [r["gene_homology_cluster"] for r in c3_v]
    mp_cl = [r["gene_homology_cluster"] for r in mp_v]

    # Cluster-level means for canon_5ss_pat
    c5_ks, gc5_s5 = h.group_mean_by_key(c5_cl, _col(c5_v, "rescue_s5_25"))
    _, gc5_s5_rn = h.group_mean_by_key(c5_cl, _col(c5_v, "rand_s5_mean_rescue"))
    _, gc5_s5_q = h.group_mean_by_key(c5_cl, _col(c5_v, "q_res_s5"))
    _, gc5_s5_rwn = h.group_mean_by_key(c5_cl, _col(c5_v, "rw_norm_res_s5"))
    _, gc5_s3 = h.group_mean_by_key(c5_cl, _col(c5_v, "rescue_s3_25"))
    _, gc5_sc = h.group_mean_by_key(c5_cl, _col(c5_v, "rescue_sc_25"))
    _, gc5_s5_diff = h.group_mean_by_key(c5_cl, _col(c5_v, "rescue_s5_25") - _col(c5_v, "rand_s5_mean_rescue"))

    # Cluster-level means for canon_3ss_pat
    c3_ks, gc3_s5 = h.group_mean_by_key(c3_cl, _col(c3_v, "rescue_s5_25"))
    _, gc3_s3 = h.group_mean_by_key(c3_cl, _col(c3_v, "rescue_s3_25"))
    _, gc3_s3p = h.group_mean_by_key(c3_cl, _col(c3_v, "rescue_s3p_25"))
    _, gc3_s3_rn = h.group_mean_by_key(c3_cl, _col(c3_v, "rand_s3_mean_rescue"))
    _, gc3_sc = h.group_mean_by_key(c3_cl, _col(c3_v, "rescue_sc_25"))

    # Cluster-level means for deep_missense_pat
    mp_ks, gmp_s5 = h.group_mean_by_key(mp_cl, _col(mp_v, "rescue_s5_25"))
    _, gmp_s3 = h.group_mean_by_key(mp_cl, _col(mp_v, "rescue_s3_25"))
    _, gmp_sc = h.group_mean_by_key(mp_cl, _col(mp_v, "rescue_sc_25"))
    _, gmp_sc_rn = h.group_mean_by_key(mp_cl, _col(mp_v, "rand_sc_mean_rescue"))
    _, gmp_sc_q = h.group_mean_by_key(mp_cl, _col(mp_v, "q_res_sc"))
    _, gmp_sc_rwn = h.group_mean_by_key(mp_cl, _col(mp_v, "rw_norm_res_sc"))
    _, gmp_sc_diff = h.group_mean_by_key(mp_cl, _col(mp_v, "rescue_sc_25") - _col(mp_v, "rand_sc_mean_rescue"))

    c5_over_rn, c5_p, c5_ci_lo, c5_ci_hi = h.cluster_signflip_p(gc5_s5_diff, n_permutations=4000, seed=args.seed, alternative="greater")
    mp_over_rn, mp_p, mp_ci_lo, mp_ci_hi = h.cluster_signflip_p(gmp_sc_diff, n_permutations=4000, seed=args.seed, alternative="greater")

    c5_over_q = float(np.mean(gc5_s5 - gc5_s5_q))
    mp_over_q = float(np.mean(gmp_sc - gmp_sc_q))
    c5_over_rwn = float(np.mean(gc5_s5 - gc5_s5_rwn))
    mp_over_rwn = float(np.mean(gmp_sc - gmp_sc_rwn))

    dd_s5_sc = float((np.mean(gc5_s5) - np.mean(gmp_s5)) - (np.mean(gc5_sc) - np.mean(gmp_sc)))
    d53_splice = float((np.mean(gc5_s5) - np.mean(gc3_s5)) - (np.mean(gc5_s3) - np.mean(gc3_s3)))

    # Cryptic 5' vs 3' rescues (cluster means)
    _, gcry5_s5 = h.group_mean_by_key([r["gene_homology_cluster"] for r in cry5_v], _col(cry5_v, "rescue_s5_25"))
    _, gcry5_s3 = h.group_mean_by_key([r["gene_homology_cluster"] for r in cry5_v], _col(cry5_v, "rescue_s3_25"))
    _, gcry3_s5 = h.group_mean_by_key([r["gene_homology_cluster"] for r in cry3_v], _col(cry3_v, "rescue_s5_25"))
    _, gcry3_s3 = h.group_mean_by_key([r["gene_homology_cluster"] for r in cry3_v], _col(cry3_v, "rescue_s3_25"))

    # Mandatory controls (Haar-Q as primary alignment random_weights control; rw_norm also reported in details!)
    ctrl_causal = ControlResult(
        control_type=ControlType.CAUSAL_INTERVENTION,
        passed=bool(c5_over_rn >= 0.35 and c5_p < 0.05 and mp_over_rn >= 1.0 and mp_p < 0.05 and dd_s5_sc >= 1.5),
        metric_name="val_s5_sc_double_dissoc",
        observed_value=dd_s5_sc,
        null_value=0.0,
        p_value=max(c5_p, mp_p),
        details={
            "c5_s5_over_rand": c5_over_rn,
            "mp_sc_over_rand": mp_over_rn,
            "c5_vs_c3_splice_dissoc": d53_splice,
            "max_identity_abs_err": max_id_err,
        },
    )
    ctrl_rw = ControlResult(
        control_type=ControlType.RANDOM_WEIGHTS,
        passed=bool(c5_over_q >= 0.35 and mp_over_q >= 1.0),
        metric_name="val_c5_s5_and_mp_sc_over_haar_q",
        observed_value=c5_over_q,
        null_value=float(np.mean(gc5_s5_q)),
        p_value=None,
        details={
            "c5_s5_over_haar_q": c5_over_q,
            "mp_sc_over_haar_q": mp_over_q,
            "c5_s5_over_rw_norm": c5_over_rwn,
            "mp_sc_over_rw_norm": mp_over_rwn,
        },
    )
    ctrl_ls = ControlResult(
        control_type=ControlType.LABEL_SHUFFLE,
        passed=bool(c5_p < 0.05 and mp_p < 0.05),
        metric_name="val_c5_s5_rescue_over_rand_sae",
        observed_value=c5_over_rn,
        null_value=0.0,
        p_value=c5_p,
        details={"c5_ci95": [c5_ci_lo, c5_ci_hi], "mp_p": mp_p, "mp_ci95": [mp_ci_lo, mp_ci_hi]},
    )

    # Composition null: incremental R^2 of intervention norm + circuit indicator predicting rescue_s5_25 - rand
    exp_s5 = [r for r in exp_rows if np.isfinite(h.fnum(r["rand_s5_mean_rescue"]))]
    val_s5 = [r for r in val_rows if np.isfinite(h.fnum(r["rand_s5_mean_rescue"]))]
    Xc_tr = np.asarray([h.comp_vec_from_row(manifest_map[r["c3_idx"]]) for r in exp_s5], dtype=np.float64)
    Xr_tr = np.asarray([[1.0 if r["c3_category"] == "canon_5ss_pat" else 0.0, float(r["norm_dh_s5_25"])] for r in exp_s5], dtype=np.float64)
    y_tr = _col(exp_s5, "rescue_s5_25") - _col(exp_s5, "rand_s5_mean_rescue")
    Xc_ev = np.asarray([h.comp_vec_from_row(manifest_map[r["c3_idx"]]) for r in val_s5], dtype=np.float64)
    Xr_ev = np.asarray([[1.0 if r["c3_category"] == "canon_5ss_pat" else 0.0, float(r["norm_dh_s5_25"])] for r in val_s5], dtype=np.float64)
    y_ev = _col(val_s5, "rescue_s5_25") - _col(val_s5, "rand_s5_mean_rescue")
    ctrl_comp = h.composition_r2_lift_test(
        Xc_tr, Xr_tr, y_tr, Xc_ev, Xr_ev, y_ev, ridge_alpha=10.0, n_permutations=500, seed=args.seed, min_lift=0.02
    )

    # Prior baseline: S_5ss rescue > rand separating canon_5ss_pat from other loci
    yb_tr = np.array([1.0 if r["c3_category"] == "canon_5ss_pat" else 0.0 for r in exp_s5])
    yb_ev = np.array([1.0 if r["c3_category"] == "canon_5ss_pat" else 0.0 for r in val_s5])
    ctrl_prior = h.prior_baseline_control(yb_tr, yb_ev, y_ev, min_bss=0.0, score_tr=y_tr)

    metrics: dict[str, Any] = {
        "val_c5_s5_rescue": round(float(np.mean(gc5_s5)), 6),
        "val_c5_s5_rand_mean": round(float(np.mean(gc5_s5_rn)), 6),
        "val_c5_s5_rescue_over_rand_sae": round(c5_over_rn, 6),
        "val_c5_s5_vs_rand_p": round(c5_p, 6),
        "val_c5_s5_ci95_low": round(c5_ci_lo, 6),
        "val_c5_s5_ci95_high": round(c5_ci_hi, 6),
        "val_c5_s5_haar_q": round(float(np.mean(gc5_s5_q)), 6),
        "val_c5_s5_rescue_over_haar_q": round(c5_over_q, 6),
        "val_c5_s5_rw_norm": round(float(np.mean(gc5_s5_rwn)), 6),
        "val_c5_s5_rescue_over_rw_norm": round(c5_over_rwn, 6),
        "val_c5_s5_dir26": round(float(np.mean(_col(c5_v, "dir26_res_s5"))), 6),
        "val_c5_s5_loc32": round(float(np.mean(_col(c5_v, "rescue_s5_25_loc32"))), 6),
        "val_c5_s5_k10": round(float(np.mean(_col(c5_v, "rescue_s5_10"))), 6),
        "val_c5_s5_k50": round(float(np.mean(_col(c5_v, "rescue_s5_50"))), 6),
        "val_c5_s3_rescue": round(float(np.mean(gc5_s3)), 6),
        "val_c5_sc_rescue": round(float(np.mean(gc5_sc)), 6),
        "val_c3_s5_rescue": round(float(np.mean(gc3_s5)), 6),
        "val_c3_s3_rescue": round(float(np.mean(gc3_s3)), 6),
        "val_c3_s3p_rescue": round(float(np.mean(gc3_s3p)), 6),
        "val_c3_s3_rand_mean": round(float(np.mean(gc3_s3_rn)), 6),
        "val_c3_sc_rescue": round(float(np.mean(gc3_sc)), 6),
        "val_mp_s5_rescue": round(float(np.mean(gmp_s5)), 6),
        "val_mp_s3_rescue": round(float(np.mean(gmp_s3)), 6),
        "val_mp_sc_rescue": round(float(np.mean(gmp_sc)), 6),
        "val_mp_sc_rand_mean": round(float(np.mean(gmp_sc_rn)), 6),
        "val_mp_sc_rescue_over_rand_sae": round(mp_over_rn, 6),
        "val_mp_sc_vs_rand_p": round(mp_p, 6),
        "val_mp_sc_ci95_low": round(mp_ci_lo, 6),
        "val_mp_sc_ci95_high": round(mp_ci_hi, 6),
        "val_mp_sc_haar_q": round(float(np.mean(gmp_sc_q)), 6),
        "val_mp_sc_rescue_over_haar_q": round(mp_over_q, 6),
        "val_mp_sc_rw_norm": round(float(np.mean(gmp_sc_rwn)), 6),
        "val_mp_sc_rescue_over_rw_norm": round(mp_over_rwn, 6),
        "val_mp_sc_dir26": round(float(np.mean(_col(mp_v, "dir26_res_sc"))), 6),
        "val_mp_sc_loc32": round(float(np.mean(_col(mp_v, "rescue_sc_25_loc32"))), 6),
        "val_mp_sc_k10": round(float(np.mean(_col(mp_v, "rescue_sc_10"))), 6),
        "val_mp_sc_k50": round(float(np.mean(_col(mp_v, "rescue_sc_50"))), 6),
        "val_cry5_s5_rescue": round(float(np.mean(gcry5_s5)), 6),
        "val_cry5_s3_rescue": round(float(np.mean(gcry5_s3)), 6),
        "val_cry3_s5_rescue": round(float(np.mean(gcry3_s5)), 6),
        "val_cry3_s3_rescue": round(float(np.mean(gcry3_s3)), 6),
        "val_s5_sc_double_dissoc": round(dd_s5_sc, 6),
        "val_c5_vs_c3_splice_dissoc": round(d53_splice, 6),
        "max_identity_abs_err": round(max_id_err, 8),
        "val_n_c5_clusters": int(len(c5_ks)),
        "val_n_c3_clusters": int(len(c3_ks)),
        "val_n_mp_clusters": int(len(mp_ks)),
        "composition_null_r2_lift": round(float(ctrl_comp.details["r2_lift"]), 6),
        "prior_baseline_brier_skill": round(float(ctrl_prior.observed_value), 6),
        "prior_baseline_mcc": round(float(ctrl_prior.details["mcc"]), 6),
    }

    claims = [
        ClaimRecord(
            claim_id="c17_s5_sc_causal_double_dissociation",
            claim_type=ClaimType.CAUSAL,
            statement="Separate exploration-frozen Layer-26 SAE circuits S_5ss_k25 and S_coding_k25 exhibit a strong causal double dissociation across held-out homology clusters, beating both R=20 random-SAE and M=3 Haar-orthogonal rotation controls.",
            metric_key="val_s5_sc_double_dissoc",
            reported_value=metrics["val_s5_sc_double_dissoc"],
            tolerance=1e-6,
            supporting_artifact="metrics.json",
        ),
        ClaimRecord(
            claim_id="c17_c5_s5_causal_specificity",
            claim_type=ClaimType.CAUSAL,
            statement="Patching S_5ss_k25 selectively rescues canonical 5' splice donors far above R=20 norm-matched random-SAE controls.",
            metric_key="val_c5_s5_rescue_over_rand_sae",
            reported_value=metrics["val_c5_s5_rescue_over_rand_sae"],
            tolerance=1e-6,
            supporting_artifact="metrics.json",
        ),
        ClaimRecord(
            claim_id="c17_5ss_vs_3ss_causal_asymmetry",
            claim_type=ClaimType.CAUSAL,
            statement="Disjoint 5' donor (S_5ss_k25) and 3' acceptor (S_3ss_k25) SAE circuits show asymmetric causal rescue specificity across canonical splice sites.",
            metric_key="val_c5_vs_c3_splice_dissoc",
            reported_value=metrics["val_c5_vs_c3_splice_dissoc"],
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
        print(f"[CS17] c5 s5-rn={c5_over_rn:.3f} (p={c5_p:.5f}), mp sc-rn={mp_over_rn:.3f} (p={mp_p:.5f}), dd={dd_s5_sc:.3f}, d53={d53_splice:.3f} | triggered={trig}")
    else:
        out_dir.mkdir(parents=True, exist_ok=True)
        (out_dir / "metrics.json").write_text(json.dumps(metrics, indent=2) + "\n", encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
