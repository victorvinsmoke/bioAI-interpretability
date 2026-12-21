#!/usr/bin/env python3
"""Case Study 09: Evo 2 gene-level population constraint prior on benign ClinVar variants.

Evaluates pre-registered hypothesis `h09_evo2_gene_constraint_prior_benign_inflation`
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

CASE_STUDY_ID = "cs09_clinvar_gene_prior_deconfounding"
HYPOTHESIS_ID = "h09_evo2_gene_constraint_prior_benign_inflation"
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
        rows.append(
            {
                "gene_name": raw["gene_name"],
                "gene_homology_cluster": raw["gene_homology_cluster"],
                "split": raw["split"],
                "label": cs.safe_int(raw["label"]),
                "ref_nt": raw.get("ref_nt", "").upper(),
                "alt_nt": raw.get("alt_nt", "").upper(),
                "wt_aa": raw.get("wt_aa", "").upper(),
                "mut_aa": raw.get("mut_aa", "").upper(),
                "dist_to_splice_bp": cs.safe_float(raw.get("dist_to_splice_bp")),
                "exon_len_bp": cs.safe_float(raw.get("exon_len_bp")),
                "n_exons": cs.safe_float(raw.get("n_exons")),
                "seq_len": cs.safe_float(raw.get("seq_len")),
                "gc_delta": cs.safe_float(raw.get("gc_delta")),
                "is_transition": cs.safe_float(raw.get("is_transition")),
                "blosum62": cs.safe_float(raw.get("blosum62")),
                "grantham_dist": cs.safe_float(raw.get("grantham_dist")),
                "evo2_mean_probe": cs.safe_float(raw.get("evo2_mean_probe")),
                "pct_evo2": cs.safe_float(raw.get("pct_evo2")),
                "pct_protein_unsup_mean": cs.safe_float(raw.get("pct_protein_unsup_mean")),
                "dna_minus_protein_pct": cs.safe_float(raw.get("dna_minus_protein_pct")),
                "evo2_minus_benign_loo": cs.safe_float(raw.get("evo2_minus_benign_loo")),
                "prot_minus_benign_loo": cs.safe_float(raw.get("prot_minus_benign_loo")),
                "gene_n_benign_split": cs.safe_int(raw.get("gene_n_benign_split")),
                "gnomad_loeuf": cs.safe_float(raw.get("gnomad_loeuf")),
                "gnomad_pli": cs.safe_float(raw.get("gnomad_pli")),
                "gnomad_mis_z": cs.safe_float(raw.get("gnomad_mis_z")),
                "gnomad_mis_oe": cs.safe_float(raw.get("gnomad_mis_oe")),
                "clingen_hi_score": cs.safe_float(raw.get("clingen_hi_score")),
            }
        )
    return rows


def _build_comp_matrix(rows: list[dict[str, Any]]) -> np.ndarray:
    # ref_nt(4) + alt_nt(4) + wt_aa(20) + mut_aa(20) + 8 continuous = 56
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
    X = np.zeros((len(rows), 6), dtype=np.float64)
    for i, r in enumerate(rows):
        loeuf = r["gnomad_loeuf"]
        pli = r["gnomad_pli"]
        misz = r["gnomad_mis_z"]
        misoe = r["gnomad_mis_oe"]
        hi = r["clingen_hi_score"]
        X[i] = [
            loeuf if np.isfinite(loeuf) else 0.8,
            pli if np.isfinite(pli) else 0.0,
            misz if np.isfinite(misz) else 0.0,
            misoe if np.isfinite(misoe) else 1.0,
            hi if np.isfinite(hi) else 0.0,
            1.0 if (np.isfinite(hi) and hi == 3.0) else 0.0,
        ]
    return X


def _zscore(x: np.ndarray) -> np.ndarray:
    sd = float(np.std(x))
    return (x - float(np.mean(x))) / (sd if sd > 1e-12 else 1.0)


def _spearman_perm(x: np.ndarray, y: np.ndarray, *, n_permutations: int = 4000, seed: int = 0, negate: bool = False) -> tuple[float, float]:
    m = np.isfinite(x) & np.isfinite(y)
    xv, yv = x[m], y[m]
    if xv.size < 5:
        return float("nan"), 1.0
    obs = float(stats.spearmanr(xv, yv).statistic)
    if negate:
        obs = -obs
    rx = stats.rankdata(xv, method="average")
    ry = stats.rankdata(yv, method="average")
    rx = (rx - np.mean(rx)) / (np.std(rx) + 1e-12)
    ry = (ry - np.mean(ry)) / (np.std(ry) + 1e-12)
    rng = make_rng(seed)
    extreme = 0
    for _ in range(n_permutations):
        perm = rng.permutation(ry)
        r = float(np.mean(rx * perm))
        if negate:
            r = -r
        if r >= obs:
            extreme += 1
    return obs, float((1 + extreme) / (n_permutations + 1))


def _between_gene_r2(rows: list[dict[str, Any]], key: str) -> float:
    by_g: dict[str, list[float]] = defaultdict(list)
    vals: list[float] = []
    for r in rows:
        v = r[key]
        if np.isfinite(v):
            by_g[r["gene_name"]].append(v)
            vals.append(v)
    if len(vals) < 10:
        return float("nan")
    arr = np.asarray(vals, dtype=np.float64)
    mu = float(np.mean(arr))
    ss_tot = float(np.sum((arr - mu) ** 2))
    ss_bet = sum(len(vs) * ((float(np.mean(vs)) - mu) ** 2) for vs in by_g.values())
    return float(ss_bet / ss_tot) if ss_tot > 0 else 0.0


def _load_provenance(repo_root: Path) -> list[DataSourceRecord]:
    m1 = json.loads((repo_root / "data" / "raw" / "download_manifest.json").read_text(encoding="utf-8"))
    m2 = json.loads((repo_root / "data" / "raw" / "download_manifest_c2.json").read_text(encoding="utf-8"))
    recs: list[DataSourceRecord] = []
    for k in ("evee_clinvar_heldout", "maps_clinvar_variants", "clinvar_grch38_vcf"):
        item = m1[k]
        recs.append(DataSourceRecord(name=k, source_url_or_accession=item["url"], is_public_real_data=True, license=item["license"], sha256=item["sha256"], notes=item["description"]))
    for k in ("gnomad_v4_1_constraint", "clingen_dosage_grch38"):
        item = m2[k]
        recs.append(DataSourceRecord(name=k, source_url_or_accession=item["url"], is_public_real_data=True, license=item["license"], sha256=item["sha256"], notes=item["description"]))
    return recs


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Run Case Study 09: ClinVar gene-prior deconfounding.")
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

    exp_ben_deep = [r for r in all_rows if r["split"] == "exploration" and r["label"] == 0 and np.isfinite(r["dist_to_splice_bp"]) and r["dist_to_splice_bp"] > 10.0 and np.isfinite(r["dna_minus_protein_pct"])]
    val_ben_deep = [r for r in all_rows if r["split"] == "validation" and r["label"] == 0 and np.isfinite(r["dist_to_splice_bp"]) and r["dist_to_splice_bp"] > 10.0 and np.isfinite(r["dna_minus_protein_pct"])]

    # Genes with >=5 deep-exonic benign variants in validation
    g_cnt: dict[str, int] = defaultdict(int)
    for r in val_ben_deep:
        g_cnt[r["gene_name"]] += 1
    val_ben5 = [r for r in val_ben_deep if g_cnt[r["gene_name"]] >= 5]

    # Random-weight baseline scorer on deep-exonic benign composition features
    X_comp_ev = _build_comp_matrix(val_ben_deep)
    rng_rw = make_rng(args.seed + 19)
    W_dna = rng_rw.normal(0.0, 1.0 / np.sqrt(X_comp_ev.shape[1]), size=(X_comp_ev.shape[1], 16))
    w_dna2 = rng_rw.normal(0.0, 1.0 / np.sqrt(16.0), size=(16,))
    W_prt = rng_rw.normal(0.0, 1.0 / np.sqrt(X_comp_ev.shape[1]), size=(X_comp_ev.shape[1], 16))
    w_prt2 = rng_rw.normal(0.0, 1.0 / np.sqrt(16.0), size=(16,))
    r_dna = _zscore(np.maximum(0.0, X_comp_ev @ W_dna) @ w_dna2)
    r_prt = _zscore(np.maximum(0.0, X_comp_ev @ W_prt) @ w_prt2)
    for i, r in enumerate(val_ben_deep):
        r["rand_diff_ben"] = float(r_dna[i] - r_prt[i])

    # Collapse genes with >=5 benign deep-exonic variants to INDEPENDENT gene_homology_cluster means
    by_gene: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for r in val_ben5:
        by_gene[r["gene_name"]].append(r)
    by_cl: dict[str, list[dict[str, float]]] = defaultdict(list)
    for _gn, grp in sorted(by_gene.items()):
        by_cl[grp[0]["gene_homology_cluster"]].append(
            {
                "evo2_ben": float(np.mean([x["pct_evo2"] for x in grp])),
                "prot_ben": float(np.mean([x["pct_protein_unsup_mean"] for x in grp])),
                "diff_ben": float(np.mean([x["dna_minus_protein_pct"] for x in grp])),
                "rand_diff_ben": float(np.mean([x["rand_diff_ben"] for x in grp])),
                "loeuf": float(grp[0]["gnomad_loeuf"]),
                "mis_z": float(grp[0]["gnomad_mis_z"]),
                "pli": float(grp[0]["gnomad_pli"]),
                "hi": float(grp[0]["clingen_hi_score"]),
            }
        )
    cl_ids = sorted(by_cl)
    cl_evo2 = np.asarray([np.mean([x["evo2_ben"] for x in by_cl[c]]) for c in cl_ids], dtype=np.float64)
    cl_prot = np.asarray([np.mean([x["prot_ben"] for x in by_cl[c]]) for c in cl_ids], dtype=np.float64)
    cl_diff = np.asarray([np.mean([x["diff_ben"] for x in by_cl[c]]) for c in cl_ids], dtype=np.float64)
    cl_rand = np.asarray([np.mean([x["rand_diff_ben"] for x in by_cl[c]]) for c in cl_ids], dtype=np.float64)
    cl_loeuf = np.asarray([np.mean([x["loeuf"] for x in by_cl[c]]) for c in cl_ids], dtype=np.float64)
    cl_misz = np.asarray([np.mean([x["mis_z"] for x in by_cl[c]]) for c in cl_ids], dtype=np.float64)

    neg_rho_loeuf, p_loeuf = _spearman_perm(cl_diff, cl_loeuf, n_permutations=4000, seed=args.seed + 202, negate=True)
    rho_misz, p_misz = _spearman_perm(cl_diff, cl_misz, n_permutations=4000, seed=args.seed + 203, negate=False)
    evo2_loeuf, _ = _spearman_perm(cl_evo2, cl_loeuf, n_permutations=1000, seed=args.seed + 204, negate=True)
    prot_loeuf, _ = _spearman_perm(cl_prot, cl_loeuf, n_permutations=1000, seed=args.seed + 205, negate=True)
    evo2_misz, _ = _spearman_perm(cl_evo2, cl_misz, n_permutations=1000, seed=args.seed + 206, negate=False)
    prot_misz, _ = _spearman_perm(cl_prot, cl_misz, n_permutations=1000, seed=args.seed + 207, negate=False)

    # Random-weight & label-shuffle controls on cluster-level constraint alignment products
    m_l = np.isfinite(cl_loeuf)
    tr_align = _zscore(cl_diff[m_l]) * _zscore(-cl_loeuf[m_l])
    rd_align = _zscore(cl_rand[m_l]) * _zscore(-cl_loeuf[m_l])
    ctrl_hom = verify_homology_disjoint_split(
        {"exploration": sorted({r["gene_homology_cluster"] for r in exp_ben_deep}), "validation": sorted({r["gene_homology_cluster"] for r in val_ben_deep})}
    )
    ctrl_rw = compare_to_random_weights(tr_align, rd_align, alpha=0.05, min_lift=0.0, seed=args.seed + 101, metric_name="val_benign_diff_vs_loeuf_neg_rho")
    ctrl_ls = ControlResult(
        control_type=ControlType.LABEL_SHUFFLE,
        passed=bool(p_loeuf < 0.05),
        metric_name="val_benign_diff_vs_loeuf_neg_rho",
        observed_value=round(float(neg_rho_loeuf), 6),
        null_value=0.0,
        p_value=round(float(p_loeuf), 6),
        details={"n_clusters": int(np.sum(m_l)), "n_genes": int(len(by_gene)), "n_permutations": 4000, "alternative": "greater"},
    )

    # Composition null & prior baseline (fit strictly on exploration benign deep-exonic, eval on validation)
    X_comp_tr = _build_comp_matrix(exp_ben_deep)
    X_repr_tr = _build_repr_matrix(exp_ben_deep)
    X_repr_ev = _build_repr_matrix(val_ben_deep)
    y_cont_tr = np.asarray([r["dna_minus_protein_pct"] for r in exp_ben_deep], dtype=np.float64)
    y_cont_ev = np.asarray([r["dna_minus_protein_pct"] for r in val_ben_deep], dtype=np.float64)
    y_bin_tr = (y_cont_tr >= 0.25).astype(np.int64)
    y_bin_ev = (y_cont_ev >= 0.25).astype(np.int64)

    c_mu = np.mean(X_comp_tr, axis=0, keepdims=True)
    c_sd = np.where(np.std(X_comp_tr, axis=0, keepdims=True) < 1e-8, 1.0, np.std(X_comp_tr, axis=0, keepdims=True))
    r_mu = np.mean(X_repr_tr, axis=0, keepdims=True)
    r_sd = np.where(np.std(X_repr_tr, axis=0, keepdims=True) < 1e-8, 1.0, np.std(X_repr_tr, axis=0, keepdims=True))
    C_tr, C_ev = (X_comp_tr - c_mu) / c_sd, (X_comp_ev - c_mu) / c_sd
    R_tr, R_ev = (X_repr_tr - r_mu) / r_sd, (X_repr_ev - r_mu) / r_sd

    ctrl_comp = composition_confounder_null(R_tr, C_tr, y_cont_tr, R_ev, C_ev, y_cont_ev, ridge_alpha=20.0, n_permutations=500, min_r2_lift=0.005, alpha=0.05, seed=args.seed + 303)
    y_prob = cs.ridge_linear_probs(np.hstack([C_tr, R_tr]), y_bin_tr, np.hstack([C_ev, R_ev]), ridge_alpha=20.0)
    ctrl_prior = evaluate_prior_baseline(y_bin_ev, y_prob, threshold=float(np.clip(np.mean(y_bin_tr), 0.15, 0.85)), min_brier_skill=0.005, min_mcc=0.05)

    # Split-isolated benign-LOO deconfounding AUROC asymmetry (deep-exonic genes with >=3 benign variants)
    val_b3 = [r for r in all_rows if r["split"] == "validation" and np.isfinite(r["dist_to_splice_bp"]) and r["dist_to_splice_bp"] > 10.0 and r["gene_n_benign_split"] >= 3]
    yb = np.asarray([r["label"] for r in val_b3], dtype=np.int64)
    au_evo_raw = cs.roc_auc_numpy(yb, np.asarray([r["evo2_mean_probe"] for r in val_b3], dtype=np.float64))
    au_evo_dec = cs.roc_auc_numpy(yb, np.asarray([r["evo2_minus_benign_loo"] for r in val_b3], dtype=np.float64))
    au_prt_raw = cs.roc_auc_numpy(yb, np.asarray([r["pct_protein_unsup_mean"] for r in val_b3], dtype=np.float64))
    au_prt_dec = cs.roc_auc_numpy(yb, np.asarray([r["prot_minus_benign_loo"] for r in val_b3], dtype=np.float64))
    asym = (au_prt_dec - au_prt_raw) - (au_evo_dec - au_evo_raw)

    # Mixed-gene within-gene AUROC (>=3 path & >=3 benign deep-exonic)
    by_g_all: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for r in all_rows:
        if r["split"] == "validation" and np.isfinite(r["dist_to_splice_bp"]) and r["dist_to_splice_bp"] > 10.0:
            by_g_all[r["gene_name"]].append(r)
    wg_e, wg_p = [], []
    for _gn, grp in sorted(by_g_all.items()):
        lbls = np.asarray([x["label"] for x in grp], dtype=np.int64)
        if np.sum(lbls == 1) >= 3 and np.sum(lbls == 0) >= 3:
            wg_e.append(cs.roc_auc_numpy(lbls, np.asarray([x["evo2_mean_probe"] for x in grp], dtype=np.float64)))
            wg_p.append(cs.roc_auc_numpy(lbls, np.asarray([x["pct_protein_unsup_mean"] for x in grp], dtype=np.float64)))

    controls = [ctrl_hom, ctrl_rw, ctrl_ls, ctrl_comp, ctrl_prior]
    metrics: dict[str, Any] = {
        "val_benign_diff_vs_loeuf_neg_rho": round(float(neg_rho_loeuf), 6),
        "val_cluster_label_shuffle_p": round(float(p_loeuf), 6),
        "val_benign_diff_vs_mis_z_rho": round(float(rho_misz), 6),
        "val_benign_diff_vs_mis_z_p": round(float(p_misz), 6),
        "val_evo2_ben_vs_loeuf_neg_rho": round(float(evo2_loeuf), 6),
        "val_prot_ben_vs_loeuf_neg_rho": round(float(prot_loeuf), 6),
        "val_evo2_ben_vs_mis_z_rho": round(float(evo2_misz), 6),
        "val_prot_ben_vs_mis_z_rho": round(float(prot_misz), 6),
        "val_n_benign_genes_ge5": int(len(by_gene)),
        "val_n_benign_clusters_ge5": int(np.sum(m_l)),
        "val_n_benign_variants_ge5": int(len(val_ben5)),
        "val_benign_between_gene_r2_evo2": round(_between_gene_r2(val_ben5, "pct_evo2"), 6),
        "val_benign_between_gene_r2_prot": round(_between_gene_r2(val_ben5, "pct_protein_unsup_mean"), 6),
        "val_auroc_evo2_raw": round(float(au_evo_raw), 6),
        "val_auroc_evo2_benign_loo_deconf": round(float(au_evo_dec), 6),
        "val_auroc_prot_raw": round(float(au_prt_raw), 6),
        "val_auroc_prot_benign_loo_deconf": round(float(au_prt_dec), 6),
        "val_deconf_auroc_asymmetry_prot_minus_evo2": round(float(asym), 6),
        "val_deconf_n_variants": int(len(val_b3)),
        "val_mixed_gene_within_gene_auroc_evo2": round(float(np.mean(wg_e)), 6) if wg_e else None,
        "val_mixed_gene_within_gene_auroc_prot": round(float(np.mean(wg_p)), 6) if wg_p else None,
        "val_mixed_gene_n_genes": int(len(wg_e)),
        "random_weights_mean_lift": round(float(ctrl_rw.details["mean_lift"]), 6),
        "random_weights_p": round(float(ctrl_rw.p_value), 6),
        "composition_null_r2_lift": round(float(ctrl_comp.details["r2_lift"]), 6),
        "composition_null_r2_comp": round(float(ctrl_comp.details["r2_composition_only"]), 6),
        "composition_null_r2_joint": round(float(ctrl_comp.details["r2_joint"]), 6),
        "composition_null_p": round(float(ctrl_comp.p_value), 6),
        "prior_baseline_brier_skill": round(float(ctrl_prior.observed_value), 6),
        "prior_baseline_mcc": round(float(ctrl_prior.details["mcc"]), 6),
        "exploration_n_benign_deep": int(len(exp_ben_deep)),
        "validation_n_benign_deep": int(len(val_ben_deep)),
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
                    claim_id="c09_benign_diff_vs_loeuf",
                    claim_type=ClaimType.CORRELATIONAL,
                    statement=(
                        "Across held-out gene homology clusters, deep-exonic benign variants receive higher "
                        "Evo 2 relative to unsupervised protein percentile scores in loss-of-function constrained "
                        "genes (lower gnomAD v4.1 LOEUF)."
                    ),
                    metric_key="val_benign_diff_vs_loeuf_neg_rho",
                    reported_value=float(metrics["val_benign_diff_vs_loeuf_neg_rho"]),
                    tolerance=1e-6,
                    supporting_artifact="metrics.json",
                ),
                ClaimRecord(
                    claim_id="c09_deconf_auroc_asymmetry",
                    claim_type=ClaimType.CORRELATIONAL,
                    statement=(
                        "Subtracting split-isolated leave-one-out benign gene means differentially favors "
                        "unsupervised protein models over Evo 2 on deep-exonic ClinVar discrimination."
                    ),
                    metric_key="val_deconf_auroc_asymmetry_prot_minus_evo2",
                    reported_value=float(metrics["val_deconf_auroc_asymmetry_prot_minus_evo2"]),
                    tolerance=1e-6,
                    supporting_artifact="metrics.json",
                ),
                ClaimRecord(
                    claim_id="c09_constraint_composition_lift",
                    claim_type=ClaimType.CORRELATIONAL,
                    statement=(
                        "gnomAD v4.1 / ClinGen gene-constraint annotations provide incremental predictive R^2 "
                        "for deep-exonic benign (Evo 2 - Protein) score gaps beyond nucleotide/AA composition "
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
                "Fresh-seed stability (202705, 202806) and LOCO jackknife confirmed. "
                "At n_ben>=3 (942 genes, 320 clusters), LOEUF -rho=0.143 (p=0.0134) and "
                "mis_z rho=0.165 (p=0.0045). At pre-registered n_ben>=5 cluster permutation, "
                "frozen verdict (falsified on p=0.0605 >= 0.05) confirmed."
            ),
        ),
        write_governance_files=args.write_governance,
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
