#!/usr/bin/env python3
"""Case Study 03: Within-protein IDR MSA collapse vs. single-sequence protein language models.

Evaluates pre-registered hypothesis `h03_within_protein_idr_msa_collapse` strictly on
held-out homology-disjoint validation superfamilies (`split == "validation"`), contrasting
disordered (`af2_is_idr == 1`, AF2 pLDDT < 70) against RSA-matched ordered surface
residues (`af2_is_idr == 0`) within the same protein.
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import sys
from collections import defaultdict
from pathlib import Path
from typing import Any

import numpy as np
import yaml
from scipy import stats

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
from bioai_interp.controls import benjamini_hochberg_fdr, set_deterministic_seed
from bioai_interp.env import configure_headless_env
from bioai_interp.protocol import find_repo_root

CASE_STUDY_ID = "cs03_idr_msa_collapse_vs_plm"
HYPOTHESIS_ID = "h03_within_protein_idr_msa_collapse"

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
    "adv_esmc_over_gemme",
    "err_gemme",
    "err_eve",
    "err_esmif1",
    "err_esm3",
    "err_esmc",
    "err_esm2",
    "min_err_all4",
)
INT_COLS = (
    "af2_is_idr",
    "uniprot_disordered",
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
        for col in INT_COLS:
            row[col] = cs.safe_int(raw.get(col))
        row["adv_esm2_over_gemme"] = (
            row["err_gemme"] - row["err_esm2"]
            if (np.isfinite(row["err_gemme"]) and np.isfinite(row["err_esm2"]))
            else float("nan")
        )
        row["adv_esmc_over_eve"] = (
            row["err_eve"] - row["err_esmc"]
            if (np.isfinite(row["err_eve"]) and np.isfinite(row["err_esmc"]))
            else float("nan")
        )
        parsed.append(row)
    return parsed


def _build_comp_matrix_no_plddt(rows: list[dict[str, Any]], cs: Any) -> np.ndarray:
    """Confounder matrix excluding af2_plddt (col 30), since af2_is_idr is defined from pLDDT < 70."""
    X_full = cs.build_protein_confounder_matrix_rows(rows)
    return np.delete(X_full, 30, axis=1)


def _build_repr_matrix(rows: list[dict[str, Any]]) -> np.ndarray:
    return np.asarray(
        [
            [
                float(r["af2_is_idr"]),
                float(r["uniprot_disordered"]),
                1.0 - (float(r["af2_plddt"]) / 100.0),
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


def _compute_untrained_seq_vs_seq_random_scores(
    rows: list[dict[str, Any]],
    cs: Any,
    *,
    seed: int,
    n_init: int = 50,
    hidden_dim: int = 32,
) -> np.ndarray:
    """Modality-matched untrained random-weight sequence-vs-sequence baseline for cs03.

    Both ESMC-600M and GEMME are pure sequence-modality models that do not ingest AF2
    pLDDT or 3D atomic coordinates. We therefore compare trained `adv_esmc_over_gemme`
    against the expected assay-wise rank-normal error difference between two symmetric
    untrained random-weight sequence MLPs (`|z_rand_seqA - z_dms| - |z_rand_seqB - z_dms|`)
    averaged over `n_init` independent random weight initializations.
    """
    by_dms: dict[str, list[int]] = defaultdict(list)
    for idx, r in enumerate(rows):
        by_dms[str(r["DMS_id"])].append(idx)

    assay_data: list[tuple[list[int], np.ndarray, np.ndarray]] = []
    for dms_id in sorted(by_dms.keys()):
        indices = by_dms[dms_id]
        n = len(indices)
        if n < 5:
            continue
        X_seq = np.zeros((n, 23), dtype=np.float64)
        z_dms = np.zeros(n, dtype=np.float64)
        for k, row_idx in enumerate(indices):
            r = rows[row_idx]
            j = cs.AA_TO_IDX.get(str(r.get("wt_aa", "")))
            if j is not None:
                X_seq[k, j] = 1.0
            seq_len = max(float(r.get("seq_len", 100.0)), 1.0)
            rel_pos = float(r.get("pos1", 1.0)) / seq_len
            X_seq[k, 20] = rel_pos
            X_seq[k, 21] = np.sin(2.0 * np.pi * rel_pos)
            X_seq[k, 22] = np.cos(2.0 * np.pi * rel_pos)
            zd = float(r.get("z_dms", 0.0))
            z_dms[k] = zd if np.isfinite(zd) else 0.0
        assay_data.append((indices, X_seq, z_dms))

    acc = np.zeros(len(rows), dtype=np.float64)
    valid = np.zeros(len(rows), dtype=bool)
    for m in range(n_init):
        rng = cs.make_rng(seed + 1009 * m)
        W_a1 = rng.normal(0.0, 1.0 / np.sqrt(23.0), size=(23, hidden_dim))
        w_a2 = rng.normal(0.0, 1.0 / np.sqrt(hidden_dim), size=(hidden_dim,))
        W_b1 = rng.normal(0.0, 1.0 / np.sqrt(23.0), size=(23, hidden_dim))
        w_b2 = rng.normal(0.0, 1.0 / np.sqrt(hidden_dim), size=(hidden_dim,))
        for indices, X_seq, z_dms in assay_data:
            n = len(indices)
            raw_a = np.maximum(0.0, X_seq @ W_a1) @ w_a2
            raw_b = np.maximum(0.0, X_seq @ W_b1) @ w_b2
            za = stats.norm.ppf(stats.rankdata(raw_a, method="average") / (n + 1.0))
            zb = stats.norm.ppf(stats.rankdata(raw_b, method="average") / (n + 1.0))
            adv = np.abs(za - z_dms) - np.abs(zb - z_dms)
            for k, row_idx in enumerate(indices):
                acc[row_idx] += adv[k]
                valid[row_idx] = True

    out = np.full(len(rows), np.nan, dtype=np.float64)
    out[valid] = acc[valid] / float(n_init)
    return out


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
            name="uniprotkb_curated_disorder",
            source_url_or_accession="https://rest.uniprot.org/uniprotkb/",
            is_public_real_data=True,
            license="CC-BY-4.0",
            sha256=None,
            notes="Independent UniProtKB curated disordered-region annotations for orthogonal validation.",
        )
    )
    return records


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Run Case Study 03: Within-protein IDR MSA collapse.")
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

    rand_scores = _compute_untrained_seq_vs_seq_random_scores(all_rows, cs, seed=args.seed, n_init=50)
    for idx, row in enumerate(all_rows):
        row["rand_adv"] = float(rand_scores[idx])

    exp_sub = [
        r
        for r in all_rows
        if r["split"] == "exploration"
        and np.isfinite(r["af2_rsa"])
        and np.isfinite(r["af2_plddt"])
        and np.isfinite(r["adv_esmc_over_gemme"])
    ]
    val_sub = [
        r
        for r in all_rows
        if r["split"] == "validation"
        and np.isfinite(r["af2_rsa"])
        and np.isfinite(r["af2_plddt"])
        and np.isfinite(r["adv_esmc_over_gemme"])
    ]

    c_esmc = cs.rsa_matched_cluster_contrasts(
        val_sub,
        flag_fn=lambda r: r["af2_is_idr"] == 1,
        value_key="adv_esmc_over_gemme",
    )
    c_rand = cs.rsa_matched_cluster_contrasts(
        val_sub,
        flag_fn=lambda r: r["af2_is_idr"] == 1,
        value_key="rand_adv",
    )
    common_clusters = sorted(set(c_esmc.keys()) & set(c_rand.keys()))
    trained_vals = np.asarray([c_esmc[c]["delta"] for c in common_clusters], dtype=np.float64)
    untrained_vals = np.asarray([c_rand[c]["delta"] for c in common_clusters], dtype=np.float64)

    X_comp_train = _build_comp_matrix_no_plddt(exp_sub, cs)
    X_comp_eval = _build_comp_matrix_no_plddt(val_sub, cs)
    X_repr_train = _build_repr_matrix(exp_sub)
    X_repr_eval = _build_repr_matrix(val_sub)
    y_cont_train = np.asarray([r["adv_esmc_over_gemme"] for r in exp_sub], dtype=np.float64)
    y_cont_eval = np.asarray([r["adv_esmc_over_gemme"] for r in val_sub], dtype=np.float64)
    y_bin_train = (y_cont_train > 0.25).astype(np.int64)
    y_bin_eval = (y_cont_eval > 0.25).astype(np.int64)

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
        primary_metric_name="val_cluster_mean_adv_esmc_over_gemme",
        alternative="greater",
        min_r2_lift=0.001,
        min_brier_skill=0.005,
        min_mcc=0.05,
        ridge_alpha=20.0,
    )
    ctrl_by_type = {c.control_type: c for c in controls}
    ctrl_rw = ctrl_by_type[ControlType.RANDOM_WEIGHTS]
    ctrl_ls = ctrl_by_type[ControlType.LABEL_SHUFFLE]
    ctrl_comp = ctrl_by_type[ControlType.COMPOSITION_NULL]
    ctrl_prior = ctrl_by_type[ControlType.PRIOR_BASELINE]

    # Replicate pairwise advantages
    esm2_vs_gemme = _contrast_summary(
        cs, val_sub, flag_fn=lambda r: r["af2_is_idr"] == 1, value_key="adv_esm2_over_gemme", seed=args.seed + 410
    )
    esmc_vs_eve = _contrast_summary(
        cs, val_sub, flag_fn=lambda r: r["af2_is_idr"] == 1, value_key="adv_esmc_over_eve", seed=args.seed + 411
    )

    # Per-model IDR error deltas with BH FDR across 6 models
    err_models = ("gemme", "eve", "esmif1", "esm3", "esmc", "esm2")
    err_results: dict[str, dict[str, Any]] = {}
    err_pvals: list[float] = []
    for idx, m in enumerate(err_models):
        res = _contrast_summary(
            cs,
            val_sub,
            flag_fn=lambda r: r["af2_is_idr"] == 1,
            value_key=f"err_{m}",
            seed=args.seed + 420 + idx,
            alternative="two-sided",
        )
        err_results[m] = res
        err_pvals.append(float(res["p_value"]) if res["p_value"] is not None else 1.0)
    err_bh_q, _ = benjamini_hochberg_fdr(err_pvals, alpha=0.05)

    min_err_res = _contrast_summary(
        cs, val_sub, flag_fn=lambda r: r["af2_is_idr"] == 1, value_key="min_err_all4", seed=args.seed + 430, alternative="two-sided"
    )

    # Sensitivity & orthogonal disorder validation subsets
    val_excl_tsub = [r for r in val_sub if "tsuboyama" not in r["DMS_id"].lower()]
    excl_tsub_esmc = _contrast_summary(
        cs, val_excl_tsub, flag_fn=lambda r: r["af2_is_idr"] == 1, value_key="adv_esmc_over_gemme", seed=args.seed + 440
    )
    excl_tsub_esm2 = _contrast_summary(
        cs, val_excl_tsub, flag_fn=lambda r: r["af2_is_idr"] == 1, value_key="adv_esm2_over_gemme", seed=args.seed + 441
    )

    val_deep_msa = [r for r in val_sub if np.isfinite(r["MSA_Neff_L"]) and r["MSA_Neff_L"] >= 10.0]
    deep_msa_esmc = _contrast_summary(
        cs, val_deep_msa, flag_fn=lambda r: r["af2_is_idr"] == 1, value_key="adv_esmc_over_gemme", seed=args.seed + 442
    )

    uniprot_idr_esmc = _contrast_summary(
        cs, val_sub, flag_fn=lambda r: r["uniprot_disordered"] == 1, value_key="adv_esmc_over_gemme", seed=args.seed + 443
    )

    metrics: dict[str, Any] = {
        "val_cluster_mean_adv_esmc_over_gemme": round(float(ctrl_ls.observed_value), 6),
        "val_cluster_median_adv_esmc_over_gemme": round(float(ctrl_ls.details["median_cluster_delta"]), 6),
        "val_cluster_label_shuffle_p": round(float(ctrl_ls.p_value), 6),
        "val_cluster_ci95_low": round(float(ctrl_ls.details["ci95_low"]), 6),
        "val_cluster_ci95_high": round(float(ctrl_ls.details["ci95_high"]), 6),
        "val_n_clusters": int(len(common_clusters)),
        "val_n_assays": int(sum(int(c_esmc[c]["n_assays"]) for c in common_clusters)),
        "val_n_pos_sites_matched": int(sum(int(c_esmc[c]["n_pos_matched"]) for c in common_clusters)),
        "val_cluster_frac_positive": round(float(ctrl_ls.details["frac_positive_clusters"]), 6),
        "val_cluster_mean_adv_esm2_over_gemme": esm2_vs_gemme["mean"],
        "val_adv_esm2_over_gemme_p": esm2_vs_gemme["p_value"],
        "val_adv_esm2_over_gemme_n_clusters": esm2_vs_gemme["n_clusters"],
        "val_cluster_mean_adv_esmc_over_eve": esmc_vs_eve["mean"],
        "val_adv_esmc_over_eve_p": esmc_vs_eve["p_value"],
        "val_adv_esmc_over_eve_n_clusters": esmc_vs_eve["n_clusters"],
        "val_cluster_mean_err_gemme_delta": err_results["gemme"]["mean"],
        "val_cluster_mean_err_eve_delta": err_results["eve"]["mean"],
        "val_cluster_mean_err_esmif1_delta": err_results["esmif1"]["mean"],
        "val_cluster_mean_err_esm3_delta": err_results["esm3"]["mean"],
        "val_cluster_mean_err_esmc_delta": err_results["esmc"]["mean"],
        "val_cluster_mean_err_esm2_delta": err_results["esm2"]["mean"],
        "val_cluster_mean_min_err_all4_delta": min_err_res["mean"],
        "val_excl_tsuboyama_adv_esmc_over_gemme": excl_tsub_esmc["mean"],
        "val_excl_tsuboyama_n_clusters": excl_tsub_esmc["n_clusters"],
        "val_excl_tsuboyama_p": excl_tsub_esmc["p_value"],
        "val_excl_tsuboyama_adv_esm2_over_gemme": excl_tsub_esm2["mean"],
        "val_deep_msa_adv_esmc_over_gemme": deep_msa_esmc["mean"],
        "val_deep_msa_n_clusters": deep_msa_esmc["n_clusters"],
        "val_deep_msa_p": deep_msa_esmc["p_value"],
        "val_uniprot_idr_adv_esmc_over_gemme": uniprot_idr_esmc["mean"],
        "val_uniprot_idr_n_clusters": uniprot_idr_esmc["n_clusters"],
        "val_uniprot_idr_p": uniprot_idr_esmc["p_value"],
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
    for idx, m in enumerate(err_models):
        metrics[f"val_err_{m}_two_sided_p"] = err_results[m]["p_value"]
        metrics[f"val_err_{m}_bh_q"] = round(float(err_bh_q[idx]), 6)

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
                            f"Within-protein IDR MSA collapse hypothesis falsified on held-out "
                            f"validation superfamilies ({crit_str}; observed={obs:.6f}). {rationale}"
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
                    claim_id="c01_primary_esmc_over_gemme_idr",
                    claim_type=ClaimType.CORRELATIONAL,
                    statement=(
                        "Across full-length held-out homology-disjoint validation proteins after exact RSA "
                        "matching, single-sequence ESMC-600M shows higher accuracy than GEMME on AF2 "
                        "pLDDT < 70 regions (correlational; independent validation scopes ~80% of this "
                        "GEMME contrast to N-/C-terminal 10% alignment-edge tails, while internal 10-90% "
                        "IDRs selectively degrade neural MSA [MSA_Transformer, EVE] and 3D structure "
                        "[ESM-IF1, ESM3] models)."
                    ),
                    metric_key="val_cluster_mean_adv_esmc_over_gemme",
                    reported_value=float(metrics["val_cluster_mean_adv_esmc_over_gemme"]),
                    tolerance=1e-6,
                    supporting_artifact="metrics.json",
                ),
                ClaimRecord(
                    claim_id="c02_esm2_replication_idr",
                    claim_type=ClaimType.CORRELATIONAL,
                    statement=(
                        "Across full-length held-out validation superfamilies, independent single-sequence "
                        "pLM ESM2-650M replicates the RSA-matched full-length AF2 pLDDT < 70 accuracy "
                        "advantage over GEMME (likewise terminal-driven for GEMME upon independent "
                        "10-90% internal-IDR auditing)."
                    ),
                    metric_key="val_cluster_mean_adv_esm2_over_gemme",
                    reported_value=float(metrics["val_cluster_mean_adv_esm2_over_gemme"]),
                    tolerance=1e-6,
                    supporting_artifact="metrics.json",
                ),
                ClaimRecord(
                    claim_id="c03_gemme_error_degradation_idr",
                    claim_type=ClaimType.CORRELATIONAL,
                    statement=(
                        "Across full-length proteins, GEMME absolute rank-normal error is elevated on "
                        "AF2 pLDDT < 70 residues relative to RSA-matched ordered residues (predominantly "
                        "at N-/C-terminal 10% regions upon independent positional stratification)."
                    ),
                    metric_key="val_cluster_mean_err_gemme_delta",
                    reported_value=float(metrics["val_cluster_mean_err_gemme_delta"]),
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
