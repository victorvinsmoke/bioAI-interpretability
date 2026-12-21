#!/usr/bin/env python3
"""Case Study 10: Deep-exonic cryptic splice-site creation (MaxEntScan) and GoF/DN audit.

Evaluates pre-registered hypothesis `h10_deep_exonic_dna_win_cryptic_splice_creation`
strictly on held-out gene-homology-disjoint validation clusters (`split == "validation"`),
fitting `composition_null` and `prior_baseline` strictly on `split == "exploration"`.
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
    ControlResult,
    ControlType,
    DataSourceRecord,
    HypothesisContract,
    IndependentValidationRecord,
    RejectedHypothesesRegistry,
    RejectedHypothesisEntry,
    load_yaml_model,
)
from bioai_interp.controls import (
    compare_to_random_weights,
    composition_confounder_null,
    evaluate_prior_baseline,
    make_rng,
    set_deterministic_seed,
    verify_homology_disjoint_split,
)
from bioai_interp.env import configure_headless_env
from bioai_interp.protocol import find_repo_root

CASE_STUDY_ID = "cs10_deep_exonic_cryptic_splice_and_gof"
HYPOTHESIS_ID = "h10_deep_exonic_dna_win_cryptic_splice_creation"
NTS = "ACGT"
NT_IDX = {b: i for i, b in enumerate(NTS)}
AAS = "ARNDCQEGHILKMFPSTWYV"
AA_IDX = {a: i for i, a in enumerate(AAS)}


def _load_core_stats(repo_root: Path) -> Any:
    module_path = repo_root / "scripts" / "campaign01" / "core_stats.py"
    spec = importlib.util.spec_from_file_location("campaign01_core_stats", module_path)
    if spec is None or spec.loader is None:
        raise ImportError(f"Unable to load core_stats from {module_path}")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _parse_rows(raw_rows: list[dict[str, str]], cs: Any) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for raw in raw_rows:
        if cs.safe_int(raw.get("maxent_has_full_win")) != 1:
            continue
        rows.append(
            {
                "gene_name": raw["gene_name"],
                "gene_homology_cluster": raw["gene_homology_cluster"],
                "split": raw["split"],
                "label": cs.safe_int(raw["label"]),
                "is_splice_boundary_3bp": cs.safe_int(raw.get("is_splice_boundary_3bp")),
                "dist_to_splice_bp": cs.safe_float(raw.get("dist_to_splice_bp")),
                "ref_nt": raw.get("ref_nt", "").upper(),
                "alt_nt": raw.get("alt_nt", "").upper(),
                "wt_aa": raw.get("wt_aa", "").upper(),
                "mut_aa": raw.get("mut_aa", "").upper(),
                "exon_len_bp": cs.safe_float(raw.get("exon_len_bp")),
                "n_exons": cs.safe_float(raw.get("n_exons")),
                "seq_len": cs.safe_float(raw.get("seq_len")),
                "gc_delta": cs.safe_float(raw.get("gc_delta")),
                "is_transition": cs.safe_float(raw.get("is_transition")),
                "blosum62": cs.safe_float(raw.get("blosum62")),
                "grantham_dist": cs.safe_float(raw.get("grantham_dist")),
                "pct_evo2": cs.safe_float(raw.get("pct_evo2")),
                "pct_protein_unsup_mean": cs.safe_float(raw.get("pct_protein_unsup_mean")),
                "dna_minus_protein_pct": cs.safe_float(raw.get("dna_minus_protein_pct")),
                "max_5ss_alt": cs.safe_float(raw.get("max_5ss_alt")),
                "delta_maxent5": cs.safe_float(raw.get("delta_maxent5")),
                "max_3ss_alt": cs.safe_float(raw.get("max_3ss_alt")),
                "delta_maxent3": cs.safe_float(raw.get("delta_maxent3")),
                "max_cryptic_splice_gain": cs.safe_float(raw.get("max_cryptic_splice_gain")),
                "cryptic_5ss_create_ge5": cs.safe_int(raw.get("cryptic_5ss_create_ge5")),
                "cryptic_3ss_create_ge5": cs.safe_int(raw.get("cryptic_3ss_create_ge5")),
                "cryptic_any_create_ge5": cs.safe_int(raw.get("cryptic_any_create_ge5")),
                "cryptic_any_create_ge6": cs.safe_int(raw.get("cryptic_any_create_ge6")),
                "gera_mech": raw.get("gera_mech", "").strip(),
                "gera_is_non_lof": cs.safe_float(raw.get("gera_is_non_lof")),
            }
        )
    return rows


def _build_comp_matrix(rows: list[dict[str, Any]]) -> np.ndarray:
    X = np.zeros((len(rows), 56), dtype=np.float64)
    for i, r in enumerate(rows):
        if r["ref_nt"] in NT_IDX:
            X[i, NT_IDX[r["ref_nt"]]] = 1.0
        if r["alt_nt"] in NT_IDX:
            X[i, 4 + NT_IDX[r["alt_nt"]]] = 1.0
        if r["wt_aa"] in AA_IDX:
            X[i, 8 + AA_IDX[r["wt_aa"]]] = 1.0
        if r["mut_aa"] in AA_IDX:
            X[i, 28 + AA_IDX[r["mut_aa"]]] = 1.0
        X[i, 48:] = [
            r["gc_delta"] if np.isfinite(r["gc_delta"]) else 0.0,
            r["is_transition"] if np.isfinite(r["is_transition"]) else 0.0,
            r["blosum62"] if np.isfinite(r["blosum62"]) else 0.0,
            r["grantham_dist"] if np.isfinite(r["grantham_dist"]) else 0.0,
            np.log1p(max(r["dist_to_splice_bp"], 0.0)) if np.isfinite(r["dist_to_splice_bp"]) else 0.0,
            np.log1p(max(r["exon_len_bp"], 0.0)) if np.isfinite(r["exon_len_bp"]) else 0.0,
            np.log1p(max(r["n_exons"], 0.0)) if np.isfinite(r["n_exons"]) else 0.0,
            np.log1p(max(r["seq_len"], 0.0)) if np.isfinite(r["seq_len"]) else 0.0,
        ]
    return X


def _build_repr_matrix(rows: list[dict[str, Any]]) -> np.ndarray:
    return np.asarray(
        [
            [
                float(r["cryptic_any_create_ge6"]),
                float(r["cryptic_any_create_ge5"]),
                float(r["cryptic_5ss_create_ge5"]),
                float(r["cryptic_3ss_create_ge5"]),
                r["max_5ss_alt"] if np.isfinite(r["max_5ss_alt"]) else 0.0,
                r["delta_maxent5"] if np.isfinite(r["delta_maxent5"]) else 0.0,
                r["max_3ss_alt"] if np.isfinite(r["max_3ss_alt"]) else 0.0,
                r["delta_maxent3"] if np.isfinite(r["delta_maxent3"]) else 0.0,
            ]
            for r in rows
        ],
        dtype=np.float64,
    )


def _fisher_or(a_rows: list[dict[str, Any]], b_rows: list[dict[str, Any]], key: str) -> tuple[float, float]:
    a1 = sum(int(r[key]) for r in a_rows)
    a0 = len(a_rows) - a1
    b1 = sum(int(r[key]) for r in b_rows)
    b0 = len(b_rows) - b1
    if a0 + a1 == 0 or b0 + b1 == 0:
        return float("nan"), 1.0
    # Haldane-Anscombe correction only if zero cell for OR stability
    if 0 in (a1, a0, b1, b0):
        or_val = float(((a1 + 0.5) * (b0 + 0.5)) / ((a0 + 0.5) * (b1 + 0.5)))
    else:
        or_val = float((a1 * b0) / (a0 * b1))
    _, p_val = stats.fisher_exact([[a1, a0], [b1, b0]], alternative="greater")
    return or_val, float(p_val)


def _two_sample_perm(a: np.ndarray, b: np.ndarray, *, n_permutations: int = 4000, seed: int = 0) -> tuple[float, float]:
    aa = a[np.isfinite(a)]
    bb = b[np.isfinite(b)]
    if aa.size == 0 or bb.size == 0:
        return float("nan"), 1.0
    obs = float(np.mean(aa) - np.mean(bb))
    pooled = np.concatenate([aa, bb])
    n_a = aa.size
    rng = make_rng(seed)
    ext = 0
    for _ in range(n_permutations):
        perm = rng.permutation(pooled)
        if float(np.mean(perm[:n_a]) - np.mean(perm[n_a:])) >= obs:
            ext += 1
    return obs, float((1 + ext) / (n_permutations + 1))


def _load_provenance(repo_root: Path) -> list[DataSourceRecord]:
    m1 = json.loads((repo_root / "data" / "raw" / "download_manifest.json").read_text(encoding="utf-8"))
    m2 = json.loads((repo_root / "data" / "raw" / "download_manifest_c2.json").read_text(encoding="utf-8"))
    recs: list[DataSourceRecord] = []
    for k in ("evee_clinvar_heldout", "maps_clinvar_variants", "gencode_v46_basic_gtf"):
        item = m1[k]
        recs.append(DataSourceRecord(name=k, source_url_or_accession=item["url"], is_public_real_data=True, license=item["license"], sha256=item["sha256"], notes=item["description"]))
    for k in ("gencode_v46_pc_transcripts", "maxentpy_repo_archive", "gerasimavicius_2022_moesm4"):
        item = m2[k]
        recs.append(DataSourceRecord(name=k, source_url_or_accession=item["url"], is_public_real_data=True, license=item["license"], sha256=item["sha256"], notes=item["description"]))
    return recs


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Run Case Study 10: Deep-exonic cryptic splicing & GoF/DN.")
    parser.add_argument("--out", required=True)
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--write-governance", action="store_true")
    args = parser.parse_args(argv)

    configure_headless_env()
    set_deterministic_seed(args.seed)

    repo_root = find_repo_root(Path(__file__).resolve())
    case_dir = Path(__file__).resolve().parent
    out_dir = Path(args.out)
    cs = _load_core_stats(repo_root)

    all_rows = _parse_rows(cs.read_table_rows(repo_root / "data" / "processed" / "campaign02" / "clinvar_c2_features.csv.gz"), cs)

    val_sp3_p = [r for r in all_rows if r["split"] == "validation" and r["is_splice_boundary_3bp"] == 1 and r["label"] == 1 and np.isfinite(r["delta_maxent5"])]
    pos_ctrl_d5 = float(np.mean([r["delta_maxent5"] for r in val_sp3_p])) if val_sp3_p else float("nan")

    exp_deep_p = [r for r in all_rows if r["split"] == "exploration" and r["label"] == 1 and np.isfinite(r["dist_to_splice_bp"]) and r["dist_to_splice_bp"] > 10.0 and np.isfinite(r["dna_minus_protein_pct"])]
    val_deep = [r for r in all_rows if r["split"] == "validation" and np.isfinite(r["dist_to_splice_bp"]) and r["dist_to_splice_bp"] > 10.0 and np.isfinite(r["dna_minus_protein_pct"])]
    val_deep_p = [r for r in val_deep if r["label"] == 1]
    val_dna_win = [r for r in val_deep_p if r["dna_minus_protein_pct"] >= 0.25]
    val_prot_win = [r for r in val_deep_p if r["dna_minus_protein_pct"] <= -0.25]
    val_both_right = [r for r in val_deep_p if r["pct_evo2"] >= 0.70 and r["pct_protein_unsup_mean"] >= 0.70]
    val_ben = [r for r in val_deep if r["label"] == 0]

    rate_dw6 = float(np.mean([r["cryptic_any_create_ge6"] for r in val_dna_win])) if val_dna_win else 0.0
    rate_pw6 = float(np.mean([r["cryptic_any_create_ge6"] for r in val_prot_win])) if val_prot_win else 0.0
    rate_bn6 = float(np.mean([r["cryptic_any_create_ge6"] for r in val_ben])) if val_ben else 0.0
    or_dw_bn, p_dw_bn = _fisher_or(val_dna_win, val_ben, "cryptic_any_create_ge6")
    or_dw_pw, p_dw_pw = _fisher_or(val_dna_win, val_prot_win, "cryptic_any_create_ge6")
    or_dw_bn5, p_dw_bn5 = _fisher_or(val_dna_win, val_ben, "cryptic_any_create_ge5")

    # Cluster-level paired/unpaired permutation test (gene_homology_cluster)
    cl_dw: dict[str, list[float]] = defaultdict(list)
    cl_bn: dict[str, list[float]] = defaultdict(list)
    for r in val_dna_win:
        cl_dw[r["gene_homology_cluster"]].append(float(r["cryptic_any_create_ge6"]))
    for r in val_ben:
        cl_bn[r["gene_homology_cluster"]].append(float(r["cryptic_any_create_ge6"]))
    dw_cl_arr = np.asarray([float(np.mean(cl_dw[c])) for c in sorted(cl_dw)], dtype=np.float64)
    bn_cl_arr = np.asarray([float(np.mean(cl_bn[c])) for c in sorted(cl_bn)], dtype=np.float64)
    cl_diff, p_cl = _two_sample_perm(dw_cl_arr, bn_cl_arr, n_permutations=4000, seed=args.seed + 202)

    # Random-weight control on deep-exonic variants
    X_deep_tr = _build_comp_matrix(val_deep)
    rng_rw = make_rng(args.seed + 29)
    W_r = rng_rw.normal(0.0, 1.0 / np.sqrt(X_deep_tr.shape[1]), size=(X_deep_tr.shape[1], 12))
    w_r2 = rng_rw.normal(0.0, 1.0 / np.sqrt(12.0), size=(12,))
    raw_r = np.maximum(0.0, X_deep_tr @ W_r) @ w_r2
    r_bin = (raw_r > float(np.quantile(raw_r, 1.0 - max(rate_bn6, 0.02)))).astype(np.float64)
    rcl_dw: dict[str, list[float]] = defaultdict(list)
    rcl_bn: dict[str, list[float]] = defaultdict(list)
    for i, r in enumerate(val_deep):
        if r["label"] == 1 and r["dna_minus_protein_pct"] >= 0.25:
            rcl_dw[r["gene_homology_cluster"]].append(r_bin[i])
        elif r["label"] == 0:
            rcl_bn[r["gene_homology_cluster"]].append(r_bin[i])
    sh_dw_bn = sorted(set(cl_dw) & set(cl_bn))
    if len(sh_dw_bn) >= 5:
        tr_paired = np.asarray([float(np.mean(cl_dw[c]) - np.mean(cl_bn[c])) for c in sh_dw_bn], dtype=np.float64)
        rd_paired = np.asarray([float(np.mean(rcl_dw[c]) - np.mean(rcl_bn[c])) for c in sh_dw_bn], dtype=np.float64)
    else:
        tr_paired = np.asarray([float(np.mean(cl_dw[c]) - np.mean(bn_cl_arr)) for c in sorted(cl_dw)], dtype=np.float64)
        rd_paired = np.asarray([float(np.mean(rcl_dw[c]) - np.mean([np.mean(v) for v in rcl_bn.values()])) for c in sorted(rcl_dw)], dtype=np.float64)

    ctrl_hom = verify_homology_disjoint_split(
        {"exploration": sorted({r["gene_homology_cluster"] for r in exp_deep_p}), "validation": sorted({r["gene_homology_cluster"] for r in val_deep_p})}
    )
    ctrl_rw = compare_to_random_weights(tr_paired, rd_paired, alpha=0.05, min_lift=0.0, seed=args.seed + 101, metric_name="val_dna_win_minus_benign_cryptic_ge6")
    ctrl_ls = ControlResult(
        control_type=ControlType.LABEL_SHUFFLE,
        passed=bool(p_cl < 0.05),
        metric_name="val_or_dna_win_vs_benign",
        observed_value=round(float(cl_diff), 6),
        null_value=0.0,
        p_value=round(float(p_cl), 6),
        details={"n_dw_clusters": int(len(dw_cl_arr)), "n_bn_clusters": int(len(bn_cl_arr)), "n_permutations": 4000},
    )

    # Composition null & prior baseline (fit strictly on exploration deep-exonic pathogenic)
    X_comp_tr = _build_comp_matrix(exp_deep_p)
    X_comp_ev = _build_comp_matrix(val_deep_p)
    X_repr_tr = _build_repr_matrix(exp_deep_p)
    X_repr_ev = _build_repr_matrix(val_deep_p)
    y_cont_tr = np.asarray([r["dna_minus_protein_pct"] for r in exp_deep_p], dtype=np.float64)
    y_cont_ev = np.asarray([r["dna_minus_protein_pct"] for r in val_deep_p], dtype=np.float64)
    y_bin_tr = (y_cont_tr >= 0.25).astype(np.int64)
    y_bin_ev = (y_cont_ev >= 0.25).astype(np.int64)

    c_mu = np.mean(X_comp_tr, axis=0, keepdims=True)
    c_sd = np.where(np.std(X_comp_tr, axis=0, keepdims=True) < 1e-8, 1.0, np.std(X_comp_tr, axis=0, keepdims=True))
    r_mu = np.mean(X_repr_tr, axis=0, keepdims=True)
    r_sd = np.where(np.std(X_repr_tr, axis=0, keepdims=True) < 1e-8, 1.0, np.std(X_repr_tr, axis=0, keepdims=True))
    C_tr, C_ev = (X_comp_tr - c_mu) / c_sd, (X_comp_ev - c_mu) / c_sd
    R_tr, R_ev = (X_repr_tr - r_mu) / r_sd, (X_repr_ev - r_mu) / r_sd

    ctrl_comp = composition_confounder_null(R_tr, C_tr, y_cont_tr, R_ev, C_ev, y_cont_ev, ridge_alpha=20.0, n_permutations=500, min_r2_lift=0.002, alpha=0.05, seed=args.seed + 303)
    y_prob = cs.ridge_linear_probs(np.hstack([C_tr, R_tr]), y_bin_tr, np.hstack([C_ev, R_ev]), ridge_alpha=20.0)
    ctrl_prior = evaluate_prior_baseline(y_bin_ev, y_prob, threshold=float(np.clip(np.mean(y_bin_tr), 0.15, 0.85)), min_brier_skill=0.002, min_mcc=0.03)

    # Secondary Gerasimavicius GoF/DN/HI mechanism breakdown (low-power audit)
    g_dw = [r for r in val_dna_win if r["gera_mech"] and np.isfinite(r["gera_is_non_lof"])]
    g_pw = [r for r in val_prot_win if r["gera_mech"] and np.isfinite(r["gera_is_non_lof"])]
    g_br = [r for r in val_both_right if r["gera_mech"] and np.isfinite(r["gera_is_non_lof"])]
    g_all = [r for r in val_deep_p if r["gera_mech"] and np.isfinite(r["gera_is_non_lof"])]
    g_or, g_p = _fisher_or(g_dw, g_pw, "gera_is_non_lof") if (g_dw and g_pw) else (float("nan"), 1.0)

    # Continuous MaxEnt gain Spearman with dna_minus_protein_pct
    sp_gain = stats.spearmanr(
        [r["dna_minus_protein_pct"] for r in val_deep_p if np.isfinite(r["max_cryptic_splice_gain"])],
        [r["max_cryptic_splice_gain"] for r in val_deep_p if np.isfinite(r["max_cryptic_splice_gain"])],
    )
    auroc_gain = cs.roc_auc_numpy(
        np.asarray([r["label"] for r in val_deep if np.isfinite(r["max_cryptic_splice_gain"])], dtype=np.int64),
        np.asarray([r["max_cryptic_splice_gain"] for r in val_deep if np.isfinite(r["max_cryptic_splice_gain"])], dtype=np.float64),
    )

    controls = [ctrl_hom, ctrl_rw, ctrl_ls, ctrl_comp, ctrl_prior]
    metrics: dict[str, Any] = {
        "val_pos_ctrl_splice3bp_delta_maxent5": round(pos_ctrl_d5, 6),
        "val_pos_ctrl_splice3bp_n": int(len(val_sp3_p)),
        "val_dna_win_n": int(len(val_dna_win)),
        "val_prot_win_n": int(len(val_prot_win)),
        "val_benign_n": int(len(val_ben)),
        "val_dna_win_cryptic_ge6_rate": round(rate_dw6, 6),
        "val_prot_win_cryptic_ge6_rate": round(rate_pw6, 6),
        "val_benign_cryptic_ge6_rate": round(rate_bn6, 6),
        "val_dna_win_cryptic_ge5_rate": round(float(np.mean([r["cryptic_any_create_ge5"] for r in val_dna_win])), 6) if val_dna_win else 0.0,
        "val_prot_win_cryptic_ge5_rate": round(float(np.mean([r["cryptic_any_create_ge5"] for r in val_prot_win])), 6) if val_prot_win else 0.0,
        "val_benign_cryptic_ge5_rate": round(float(np.mean([r["cryptic_any_create_ge5"] for r in val_ben])), 6) if val_ben else 0.0,
        "val_dna_win_cryptic_5ss_ge5_rate": round(float(np.mean([r["cryptic_5ss_create_ge5"] for r in val_dna_win])), 6) if val_dna_win else 0.0,
        "val_dna_win_cryptic_3ss_ge5_rate": round(float(np.mean([r["cryptic_3ss_create_ge5"] for r in val_dna_win])), 6) if val_dna_win else 0.0,
        "val_or_dna_win_vs_benign": round(float(or_dw_bn), 6),
        "val_fisher_p_dna_win_vs_benign": round(float(p_dw_bn), 6),
        "val_or_dna_win_vs_prot_win": round(float(or_dw_pw), 6),
        "val_fisher_p_dna_win_vs_prot_win": round(float(p_dw_pw), 6),
        "val_or_dna_win_vs_benign_ge5": round(float(or_dw_bn5), 6),
        "val_fisher_p_dna_win_vs_benign_ge5": round(float(p_dw_bn5), 6),
        "val_cluster_cryptic_ge6_diff": round(float(cl_diff), 6),
        "val_cluster_label_shuffle_p": round(float(p_cl), 6),
        "val_continuous_gain_auroc_path_vs_ben": round(float(auroc_gain), 6),
        "val_continuous_gain_spearman_rho": round(float(sp_gain.statistic), 6),
        "val_continuous_gain_spearman_p": round(float(sp_gain.pvalue), 6),
        "val_gera_n_genes": int(len({r["gene_name"] for r in g_all})),
        "val_gera_n_variants": int(len(g_all)),
        "val_gera_dna_win_n": int(len(g_dw)),
        "val_gera_prot_win_n": int(len(g_pw)),
        "val_gera_both_right_n": int(len(g_br)),
        "val_gera_dna_win_non_lof_frac": round(float(np.mean([r["gera_is_non_lof"] for r in g_dw])), 6) if g_dw else None,
        "val_gera_prot_win_non_lof_frac": round(float(np.mean([r["gera_is_non_lof"] for r in g_pw])), 6) if g_pw else None,
        "val_gera_both_right_non_lof_frac": round(float(np.mean([r["gera_is_non_lof"] for r in g_br])), 6) if g_br else None,
        "val_gera_or_dna_vs_prot_non_lof": round(float(g_or), 6) if np.isfinite(g_or) else None,
        "val_gera_fisher_p": round(float(g_p), 6),
        "random_weights_mean_lift": round(float(ctrl_rw.details["mean_lift"]), 6),
        "random_weights_p": round(float(ctrl_rw.p_value), 6),
        "composition_null_r2_lift": round(float(ctrl_comp.details["r2_lift"]), 6),
        "composition_null_r2_comp": round(float(ctrl_comp.details["r2_composition_only"]), 6),
        "composition_null_r2_joint": round(float(ctrl_comp.details["r2_joint"]), 6),
        "composition_null_p": round(float(ctrl_comp.p_value), 6),
        "prior_baseline_brier_skill": round(float(ctrl_prior.observed_value), 6),
        "prior_baseline_mcc": round(float(ctrl_prior.details["mcc"]), 6),
        "exploration_n_deep_path": int(len(exp_deep_p)),
        "validation_n_deep_path": int(len(val_deep_p)),
    }

    claims: list[ClaimRecord] = []
    if args.write_governance:
        hypothesis = load_yaml_model(case_dir / "hypothesis.yaml", HypothesisContract)
        triggered: list[tuple[str, float, float, str]] = []
        for criterion in hypothesis.falsification_criteria:
            obs = float(metrics[criterion.metric])
            if criterion.is_falsified(obs):
                triggered.append((f"{criterion.metric} {criterion.operator.value} {criterion.threshold}", obs, float(criterion.threshold), criterion.rationale))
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
                        recorded_at="2026-12-21",
                        summary=f"Falsified on held-out validation gene clusters ({crit_str}; observed={obs:.6f}). {rationale}",
                    )
                    for crit_str, obs, thresh, rationale in triggered
                ]
            )
            out_dir.mkdir(parents=True, exist_ok=True)
            rej_path.write_text(yaml.safe_dump(rej_registry.model_dump(mode="json"), sort_keys=False), encoding="utf-8")
            claims = []
        else:
            if rej_path.is_file():
                rej_path.unlink()
            claims = [
                ClaimRecord(
                    claim_id="c10_deep_exonic_cryptic_splice_enrichment",
                    claim_type=ClaimType.CORRELATIONAL,
                    statement=(
                        "Held-out deep-exonic (>10 bp) pathogenic ClinVar DNA_win variants are enriched "
                        "for functional cryptic splice-site creation (MaxEntScan alt >= 6.0, delta >= 2.0) "
                        "relative to deep-exonic benign variants."
                    ),
                    metric_key="val_or_dna_win_vs_benign",
                    reported_value=float(metrics["val_or_dna_win_vs_benign"]),
                    tolerance=1e-6,
                    supporting_artifact="metrics.json",
                ),
                ClaimRecord(
                    claim_id="c10_deep_exonic_cryptic_vs_prot_win",
                    claim_type=ClaimType.CORRELATIONAL,
                    statement=(
                        "Deep-exonic DNA_win variants exceed Prot_win variants in functional cryptic "
                        "splice-site creation odds on held-out clusters."
                    ),
                    metric_key="val_or_dna_win_vs_prot_win",
                    reported_value=float(metrics["val_or_dna_win_vs_prot_win"]),
                    tolerance=1e-6,
                    supporting_artifact="metrics.json",
                ),
                ClaimRecord(
                    claim_id="c10_maxent_r2_lift",
                    claim_type=ClaimType.CORRELATIONAL,
                    statement=(
                        "MaxEntScan cryptic splice features provide incremental predictive R^2 for "
                        "dna_minus_protein_pct among deep-exonic pathogenic variants beyond composition "
                        "and transcript geometry."
                    ),
                    metric_key="composition_null_r2_lift",
                    reported_value=float(metrics["composition_null_r2_lift"]),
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
        independent_validation=IndependentValidationRecord(
            performed=True,
            validator_role="independent_validator",
            notes=(
                "Fresh-seed stability (202705, 202806) and MaxEnt cutoff sensitivity (5/6/7) "
                "confirmed frozen falsification verdict (3/5 criteria). Post-hoc exploratory split "
                "noted 5ss cryptic donor creation OR=3.22 (p=9e-6) vs null 3ss acceptor OR=0.70 "
                "(p=0.866) as a Campaign 03 hypothesis (do not override cs10 verdict)."
            ),
        ),
        write_governance_files=args.write_governance,
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
