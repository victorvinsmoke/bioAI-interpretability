#!/usr/bin/env python3
"""Case Study 04: Intermediate 8-20 A allosteric distance shell universal blind spot test.

Evaluates pre-registered hypothesis `h04_allosteric_mid_shell_universal_blindspot` strictly
on held-out homology-disjoint validation superfamilies (`split == "validation"`) across
non-stability DMS assays with annotated functional sites (`af2_dist_to_func_site` finite).
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import sys
from pathlib import Path
from typing import Any

import numpy as np
import yaml

from bioai_interp.contracts import (
    ClaimRecord,
    ClaimType,
    ControlType,
    DataSourceRecord,
    HypothesisContract,
    RejectedHypothesesRegistry,
    RejectedHypothesisEntry,
    load_yaml_model,
)
from bioai_interp.controls import set_deterministic_seed
from bioai_interp.env import configure_headless_env
from bioai_interp.protocol import find_repo_root

CASE_STUDY_ID = "cs04_allosteric_shell_blindspot"
HYPOTHESIS_ID = "h04_allosteric_mid_shell_universal_blindspot"
NON_STABILITY_TYPES = frozenset({"Activity", "Binding", "OrganismalFitness"})

FLOAT_COLS = (
    "pos1",
    "blosum62",
    "delta_hydro",
    "z_dms",
    "af2_rsa",
    "af2_plddt",
    "af2_wcn",
    "af2_cn10",
    "af2_ca_x",
    "af2_ca_y",
    "af2_ca_z",
    "seq_len",
    "MSA_Neff_L",
    "af2_dist_to_func_site",
    "min_err_all4",
    "flag_universal_false_benign",
    "flag_universal_false_deleterious",
)


def _load_core_stats(repo_root: Path) -> Any:
    module_path = repo_root / "scripts" / "campaign01" / "core_stats.py"
    spec = importlib.util.spec_from_file_location("campaign01_core_stats", module_path)
    if spec is None or spec.loader is None:
        raise ImportError(f"Unable to load core_stats from {module_path}")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _parse_site_rows(raw_rows: list[dict[str, str]], cs: Any) -> list[dict[str, Any]]:
    parsed: list[dict[str, Any]] = []
    for raw in raw_rows:
        row: dict[str, Any] = {
            "DMS_id": raw["DMS_id"],
            "UniProt_ID": raw["UniProt_ID"],
            "wt_aa": raw["wt_aa"],
            "homology_cluster": raw["homology_cluster"],
            "split": raw["split"],
            "taxon": raw["taxon"],
            "coarse_selection_type": raw["coarse_selection_type"],
        }
        for col in FLOAT_COLS:
            row[col] = cs.safe_float(raw.get(col))
        dist = row["af2_dist_to_func_site"]
        row["is_direct_shell"] = int(np.isfinite(dist) and dist <= 8.0)
        row["is_allosteric_mid_shell"] = int(np.isfinite(dist) and 8.0 < dist <= 20.0)
        row["is_distal_gt20"] = int(np.isfinite(dist) and dist > 20.0)
        parsed.append(row)
    return parsed


def _build_repr_matrix(rows: list[dict[str, Any]]) -> np.ndarray:
    return np.asarray(
        [
            [
                float(r["is_allosteric_mid_shell"]),
                float(r["is_direct_shell"]),
                float(r["is_distal_gt20"]),
                float(np.log1p(max(0.0, float(r["af2_dist_to_func_site"])))),
            ]
            for r in rows
        ],
        dtype=np.float64,
    )


def _contrast_summary(
    cs: Any,
    rows: list[dict[str, Any]],
    *,
    flag_fn: Any,
    value_key: str,
    seed: int,
    alternative: str = "greater",
) -> dict[str, Any]:
    contrasts = cs.rsa_matched_cluster_contrasts(
        rows,
        flag_fn=flag_fn,
        value_key=value_key,
    )
    clusters = sorted(contrasts.keys())
    if not clusters:
        return {
            "n_clusters": 0,
            "n_assays": 0,
            "n_pos_sites": 0,
            "mean": None,
            "median": None,
            "frac_positive": None,
            "p_value": None,
            "ci95_low": None,
            "ci95_high": None,
        }
    vals = np.asarray([contrasts[c]["delta"] for c in clusters], dtype=np.float64)
    ctrl = cs.cluster_sign_flip_permutation(
        vals,
        n_permutations=4000,
        seed=seed,
        alternative=alternative,
        alpha=0.05,
        metric_name=value_key,
    )
    return {
        "n_clusters": int(len(clusters)),
        "n_assays": int(sum(int(contrasts[c]["n_assays"]) for c in clusters)),
        "n_pos_sites": int(sum(int(contrasts[c]["n_pos_matched"]) for c in clusters)),
        "mean": round(float(ctrl.observed_value), 6),
        "median": round(float(ctrl.details["median_cluster_delta"]), 6),
        "frac_positive": round(float(ctrl.details["frac_positive_clusters"]), 6),
        "p_value": round(float(ctrl.p_value), 6),
        "ci95_low": round(float(ctrl.details["ci95_low"]), 6),
        "ci95_high": round(float(ctrl.details["ci95_high"]), 6),
    }


def _load_provenance(repo_root: Path) -> list[DataSourceRecord]:
    manifest = json.loads((repo_root / "data" / "raw" / "download_manifest.json").read_text(encoding="utf-8"))
    keys = (
        "proteingym_dms_reference",
        "proteingym_dms_zero_shot_scores",
        "proteingym_af2_structures",
    )
    records = [
        DataSourceRecord(
            name=k,
            source_url_or_accession=manifest[k]["url"],
            is_public_real_data=True,
            license=manifest[k]["license"],
            sha256=manifest[k]["sha256"],
            notes=manifest[k]["description"],
        )
        for k in keys
    ]
    records.append(
        DataSourceRecord(
            name="rcsb_pdb_and_uniprotkb_functional_sites",
            source_url_or_accession="https://www.rcsb.org/ ; https://rest.uniprot.org/uniprotkb/",
            is_public_real_data=True,
            license="CC0-1.0 / CC-BY-4.0",
            sha256=None,
            notes="UniProtKB and RCSB PDB annotated active, metal, cofactor, and ligand-binding sites used to compute C-alpha distance shells.",
        )
    )
    return records


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Run Case Study 04: Allosteric shell blind spot.")
    parser.add_argument("--out", required=True, help="Output directory for metrics.json and optional governance files.")
    parser.add_argument("--seed", type=int, required=True, help="Fixed deterministic integer seed.")
    parser.add_argument(
        "--write-governance",
        action="store_true",
        help="Also write evidence_bundle.yaml, claims.yaml, and rejected_hypotheses.yaml (if falsified).",
    )
    args = parser.parse_args(argv)

    configure_headless_env()
    set_deterministic_seed(args.seed)

    repo_root = find_repo_root(Path(__file__).resolve())
    case_dir = Path(__file__).resolve().parent
    out_dir = Path(args.out)
    cs = _load_core_stats(repo_root)

    site_path = repo_root / "data" / "processed" / "campaign01" / "proteingym_site_table.csv.gz"
    all_rows = _parse_site_rows(cs.read_table_rows(site_path), cs)

    rand_scores = cs.compute_untrained_random_weight_scores(all_rows, seed=args.seed)
    for idx, row in enumerate(all_rows):
        row["rand_adv"] = float(rand_scores[idx])

    exp_sub = [
        r
        for r in all_rows
        if r["split"] == "exploration"
        and r["coarse_selection_type"] in NON_STABILITY_TYPES
        and np.isfinite(r["af2_dist_to_func_site"])
        and np.isfinite(r["min_err_all4"])
    ]
    val_sub = [
        r
        for r in all_rows
        if r["split"] == "validation"
        and r["coarse_selection_type"] in NON_STABILITY_TYPES
        and np.isfinite(r["af2_dist_to_func_site"])
        and np.isfinite(r["min_err_all4"])
    ]

    c_mid = cs.rsa_matched_cluster_contrasts(
        val_sub,
        flag_fn=lambda r: r["is_allosteric_mid_shell"] == 1,
        value_key="min_err_all4",
    )
    c_rand = cs.rsa_matched_cluster_contrasts(
        val_sub,
        flag_fn=lambda r: r["is_allosteric_mid_shell"] == 1,
        value_key="rand_adv",
    )
    common_clusters = sorted(set(c_mid.keys()) & set(c_rand.keys()))
    trained_vals = np.asarray([c_mid[c]["delta"] for c in common_clusters], dtype=np.float64)
    untrained_vals = np.asarray([c_rand[c]["delta"] for c in common_clusters], dtype=np.float64)

    X_comp_train = cs.build_protein_confounder_matrix_rows(exp_sub)
    X_comp_eval = cs.build_protein_confounder_matrix_rows(val_sub)
    X_repr_train = _build_repr_matrix(exp_sub)
    X_repr_eval = _build_repr_matrix(val_sub)
    y_cont_train = np.asarray([r["min_err_all4"] for r in exp_sub], dtype=np.float64)
    y_cont_eval = np.asarray([r["min_err_all4"] for r in val_sub], dtype=np.float64)
    y_bin_train = (y_cont_train > 0.50).astype(np.int64)
    y_bin_eval = (y_cont_eval > 0.50).astype(np.int64)

    controls = cs.run_five_controls(
        X_repr_train=X_repr_train,
        X_comp_train=X_comp_train,
        y_cont_train=y_cont_train,
        y_bin_train=y_bin_train,
        X_repr_eval=X_repr_eval,
        X_comp_eval=X_comp_eval,
        y_cont_eval=y_cont_eval,
        y_bin_eval=y_bin_eval,
        train_clusters=sorted({r["homology_cluster"] for r in exp_sub}),
        eval_clusters=sorted({r["homology_cluster"] for r in val_sub}),
        trained_cluster_vals=trained_vals,
        untrained_cluster_vals=untrained_vals,
        seed=args.seed,
        primary_metric_name="val_cluster_mean_min_err_all4_delta",
        alternative="greater",
        min_r2_lift=0.005,
        min_brier_skill=0.005,
        min_mcc=0.05,
        ridge_alpha=20.0,
    )
    ctrl_by_type = {c.control_type: c for c in controls}
    ctrl_rw = ctrl_by_type[ControlType.RANDOM_WEIGHTS]
    ctrl_ls = ctrl_by_type[ControlType.LABEL_SHUFFLE]
    ctrl_comp = ctrl_by_type[ControlType.COMPOSITION_NULL]
    ctrl_prior = ctrl_by_type[ControlType.PRIOR_BASELINE]

    univ_fb_res = _contrast_summary(
        cs,
        val_sub,
        flag_fn=lambda r: r["is_allosteric_mid_shell"] == 1,
        value_key="flag_universal_false_benign",
        seed=args.seed + 410,
    )
    univ_fd_res = _contrast_summary(
        cs,
        val_sub,
        flag_fn=lambda r: r["is_allosteric_mid_shell"] == 1,
        value_key="flag_universal_false_deleterious",
        seed=args.seed + 411,
    )
    direct_shell_res = _contrast_summary(
        cs,
        val_sub,
        flag_fn=lambda r: r["is_direct_shell"] == 1,
        value_key="min_err_all4",
        seed=args.seed + 412,
    )
    direct_shell_fb = _contrast_summary(
        cs,
        val_sub,
        flag_fn=lambda r: r["is_direct_shell"] == 1,
        value_key="flag_universal_false_benign",
        seed=args.seed + 413,
    )
    distal_shell_res = _contrast_summary(
        cs,
        val_sub,
        flag_fn=lambda r: r["is_distal_gt20"] == 1,
        value_key="min_err_all4",
        seed=args.seed + 414,
    )
    distal_shell_fb = _contrast_summary(
        cs,
        val_sub,
        flag_fn=lambda r: r["is_distal_gt20"] == 1,
        value_key="flag_universal_false_benign",
        seed=args.seed + 415,
    )

    metrics: dict[str, Any] = {
        "val_cluster_mean_min_err_all4_delta": round(float(ctrl_ls.observed_value), 6),
        "val_cluster_median_min_err_all4_delta": round(float(ctrl_ls.details["median_cluster_delta"]), 6),
        "val_cluster_label_shuffle_p": round(float(ctrl_ls.p_value), 6),
        "val_cluster_ci95_low": round(float(ctrl_ls.details["ci95_low"]), 6),
        "val_cluster_ci95_high": round(float(ctrl_ls.details["ci95_high"]), 6),
        "val_n_clusters": int(len(common_clusters)),
        "val_n_assays": int(sum(int(c_mid[c]["n_assays"]) for c in common_clusters)),
        "val_n_pos_sites_matched": int(sum(int(c_mid[c]["n_pos_matched"]) for c in common_clusters)),
        "val_cluster_frac_positive": round(float(ctrl_ls.details["frac_positive_clusters"]), 6),
        "val_cluster_mean_univ_fb_delta": univ_fb_res["mean"],
        "val_univ_fb_p": univ_fb_res["p_value"],
        "val_cluster_mean_univ_fd_delta": univ_fd_res["mean"],
        "val_univ_fd_p": univ_fd_res["p_value"],
        "val_direct_shell_min_err_all4_delta": direct_shell_res["mean"],
        "val_direct_shell_min_err_all4_p": direct_shell_res["p_value"],
        "val_direct_shell_n_clusters": direct_shell_res["n_clusters"],
        "val_direct_shell_univ_fb_delta": direct_shell_fb["mean"],
        "val_distal_gt20_min_err_all4_delta": distal_shell_res["mean"],
        "val_distal_gt20_min_err_all4_p": distal_shell_res["p_value"],
        "val_distal_gt20_n_clusters": distal_shell_res["n_clusters"],
        "val_distal_gt20_univ_fb_delta": distal_shell_fb["mean"],
        "composition_null_r2_lift": round(float(ctrl_comp.details["r2_lift"]), 6),
        "composition_null_r2_comp": round(float(ctrl_comp.details["r2_composition_only"]), 6),
        "composition_null_r2_joint": round(float(ctrl_comp.details["r2_joint"]), 6),
        "composition_null_p": round(float(ctrl_comp.p_value), 6),
        "random_weights_p": round(float(ctrl_rw.p_value), 6),
        "random_weights_untrained_mean": round(float(ctrl_rw.null_value), 6),
        "random_weights_mean_lift": round(float(ctrl_rw.details["mean_lift"]), 6),
        "prior_baseline_brier_skill": round(float(ctrl_prior.observed_value), 6),
        "prior_baseline_mcc": round(float(ctrl_prior.details["mcc"]), 6),
        "prior_baseline_auprc_lift": round(float(ctrl_prior.details["auprc_lift_over_prevalence"]), 6),
        "exploration_n_sites": int(len(exp_sub)),
        "validation_n_sites": int(len(val_sub)),
    }

    claims: list[ClaimRecord] = []
    if args.write_governance:
        hypothesis = load_yaml_model(case_dir / "hypothesis.yaml", HypothesisContract)
        triggered: list[tuple[str, float, float, str]] = []
        for criterion in hypothesis.falsification_criteria:
            obs = float(metrics[criterion.metric])
            if criterion.is_falsified(obs):
                triggered.append(
                    (
                        f"{criterion.metric} {criterion.operator.value} {criterion.threshold}",
                        obs,
                        float(criterion.threshold),
                        criterion.rationale,
                    )
                )

        rej_path = out_dir / "rejected_hypotheses.yaml"
        if triggered:
            rej_registry = RejectedHypothesesRegistry(
                rejected_hypotheses=[
                    RejectedHypothesisEntry(
                        case_study_id=CASE_STUDY_ID,
                        hypothesis_id=HYPOTHESIS_ID,
                        falsified_by_criterion=crit_str,
                        observed_value=obs,
                        threshold=thresh,
                        recorded_at="2026-12-20",
                        summary=(
                            f"Allosteric 8-20 A mid-shell universal blind spot hypothesis falsified "
                            f"on held-out validation superfamilies ({crit_str}; observed={obs:.6f}). "
                            f"{rationale}"
                        ),
                    )
                    for crit_str, obs, thresh, rationale in triggered
                ]
            )
            out_dir.mkdir(parents=True, exist_ok=True)
            rej_path.write_text(
                yaml.safe_dump(rej_registry.model_dump(mode="json"), sort_keys=False),
                encoding="utf-8",
            )
            claims = []
        else:
            if rej_path.is_file():
                rej_path.unlink()
            claims = [
                ClaimRecord(
                    claim_id="c01_allosteric_mid_shell_min_err",
                    claim_type=ClaimType.CORRELATIONAL,
                    statement=(
                        "Intermediate 8-20 A allosteric shells elevate irreducible four-modality "
                        "minimum error beyond RSA-matched controls on held-out validation superfamilies."
                    ),
                    metric_key="val_cluster_mean_min_err_all4_delta",
                    reported_value=float(metrics["val_cluster_mean_min_err_all4_delta"]),
                    tolerance=1e-6,
                    supporting_artifact="metrics.json",
                ),
            ]

    cs.write_case_outputs(
        out_dir=out_dir,
        case_study_id=CASE_STUDY_ID,
        hypothesis_id=HYPOTHESIS_ID,
        seed=args.seed,
        metrics=metrics,
        controls=controls,
        data_provenance=_load_provenance(repo_root),
        claims=claims,
        reproduce_command=["{python}", "run_experiment.py", "--out", "{out_dir}", "--seed", "{seed}"],
        write_governance_files=args.write_governance,
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
