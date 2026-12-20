#!/usr/bin/env python3
"""Deterministic experiment runner for cs06_splice_sufficiency_audit.

Audits the mechanistic sufficiency hypothesis: whether proximal internal
exon-intron splice geometry (<=10 bp from any canonical GENCODE v46 internal
splice junction) accounts for the majority (>50%) of extreme DNA-right /
Protein-blind pathogenic ClinVar missense disagreements across held-out
Pfam-paralog-disjoint human gene clusters, alongside deep-exonic (>10 bp)
residual characterization and benign false-positive asymmetry auditing.

Core-dependency-only (stdlib + NumPy + SciPy + PyYAML + pydantic + bioai_interp).
"""

from __future__ import annotations

import os

os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("MPLBACKEND", "Agg")
os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import argparse  # noqa: E402
import json  # noqa: E402
import sys  # noqa: E402
from collections import defaultdict  # noqa: E402
from collections.abc import Mapping, Sequence  # noqa: E402
from pathlib import Path  # noqa: E402
from typing import Any  # noqa: E402

import numpy as np  # noqa: E402
import yaml  # noqa: E402
from scipy import stats  # noqa: E402

from bioai_interp.contracts import (  # noqa: E402
    ClaimRecord,
    ClaimType,
    DataSourceRecord,
    HypothesisContract,
    RejectedHypothesesRegistry,
    RejectedHypothesisEntry,
    load_yaml_model,
)
from bioai_interp.controls import (  # noqa: E402
    compare_to_random_weights,
    composition_confounder_null,
    evaluate_prior_baseline,
    make_rng,
    set_deterministic_seed,
    verify_homology_disjoint_split,
)
from bioai_interp.protocol import find_repo_root  # noqa: E402

REPO_ROOT = find_repo_root(Path(__file__).resolve())
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from scripts.campaign01.core_stats import (  # noqa: E402
    AA_TO_IDX,
    cluster_bootstrap_ci,
    cluster_sign_flip_permutation,
    read_table_rows,
    ridge_linear_probs,
    safe_float,
    safe_int,
    write_case_outputs,
)

NT_TO_IDX = {"A": 0, "C": 1, "G": 2, "T": 3}
MANIFEST_KEYS = (
    "evee_clinvar_heldout",
    "clinvar_grch38_vcf",
    "maps_clinvar_variants",
    "proteingym_clinical_zero_shot",
    "gencode_v46_basic_gtf",
)


def _is_dna_win(r: Mapping[str, Any]) -> bool:
    return (r["evo2_mean_probe"] >= 0.70) and (r["pct_protein_unsup_mean"] <= 0.40)


def _is_dna_win_strict(r: Mapping[str, Any]) -> bool:
    return (r["evo2_mean_probe"] >= 0.80) and (r["pct_protein_unsup_max"] <= 0.45)


def _is_both_right(r: Mapping[str, Any]) -> bool:
    return (r["evo2_mean_probe"] >= 0.70) and (r["pct_protein_unsup_mean"] >= 0.65)


def _is_prot_win(r: Mapping[str, Any]) -> bool:
    return (r["evo2_mean_probe"] <= 0.30) and (r["pct_protein_unsup_mean"] >= 0.65)


def _nanmean_or_zero(vals: Sequence[float]) -> float:
    arr = np.asarray(vals, dtype=np.float64)
    arr = arr[np.isfinite(arr)]
    return float(np.mean(arr)) if arr.size > 0 else 0.0


def _parse_rows(raw_rows: Sequence[Mapping[str, str]]) -> list[dict[str, Any]]:
    """Parse needed columns into typed dicts and filter strictly to mapped GENCODE v46 genes."""
    parsed: list[dict[str, Any]] = []
    for raw in raw_rows:
        dist_splice = safe_int(raw.get("dist_to_splice_bp"), -1)
        if dist_splice < 0:
            continue
        parsed.append(
            {
                "split": raw["split"],
                "gene_name": raw["gene_name"],
                "gene_homology_cluster": raw["gene_homology_cluster"],
                "label": safe_int(raw.get("label"), 0),
                "evo2_mean_probe": safe_float(raw.get("evo2_mean_probe")),
                "pct_evo2": safe_float(raw.get("pct_evo2")),
                "pct_protein_unsup_mean": safe_float(raw.get("pct_protein_unsup_mean")),
                "pct_protein_unsup_max": safe_float(raw.get("pct_protein_unsup_max")),
                "dna_minus_protein_pct": safe_float(raw.get("dna_minus_protein_pct")),
                "pct_CADD": safe_float(raw.get("pct_CADD")),
                "pct_REVEL": safe_float(raw.get("pct_REVEL")),
                "ref_nt": raw.get("ref_nt", ""),
                "alt_nt": raw.get("alt_nt", ""),
                "wt_aa": raw.get("wt_aa", ""),
                "mut_aa": raw.get("mut_aa", ""),
                "gc_delta": safe_float(raw.get("gc_delta")),
                "is_transition": safe_int(raw.get("is_transition"), 0),
                "blosum62": safe_float(raw.get("blosum62")),
                "grantham_dist": safe_float(raw.get("grantham_dist")),
                "dist_to_splice_bp": dist_splice,
                "dist_to_donor_bp": safe_int(raw.get("dist_to_donor_bp"), 999_999),
                "dist_to_acceptor_bp": safe_int(raw.get("dist_to_acceptor_bp"), 999_999),
                "exon_len_bp": safe_int(raw.get("exon_len_bp"), -1),
                "n_exons": safe_int(raw.get("n_exons"), 1),
                "seq_len": safe_int(raw.get("seq_len"), 100),
                "strand": raw.get("strand", ""),
                "is_splice_boundary_3bp": safe_int(raw.get("is_splice_boundary_3bp"), 0),
                "is_splice_proximal_10bp": safe_int(raw.get("is_splice_proximal_10bp"), 0),
                "is_splice_donor_1bp": safe_int(raw.get("is_splice_donor_1bp"), 0),
            }
        )
    return parsed


def _compute_loo_gene_prevalence(
    split_rows: Sequence[Mapping[str, Any]],
    *,
    prior_pi: float,
    prior_weight: float = 5.0,
) -> list[float]:
    """Leave-one-variant-out empirical-Bayes smoothed gene pathogenic prevalence within a split."""
    counts: dict[str, list[int]] = defaultdict(lambda: [0, 0])
    for r in split_rows:
        entry = counts[r["gene_name"]]
        entry[0] += 1
        entry[1] += int(r["label"])

    out: list[float] = []
    for r in split_rows:
        n_tot, n_path = counts[r["gene_name"]]
        lbl = int(r["label"])
        prev = (float(n_path - lbl) + prior_weight * prior_pi) / (
            float(n_tot - 1) + prior_weight
        )
        out.append(prev)
    return out


def _build_confounder_and_proximal_splice_matrices(
    rows: Sequence[Mapping[str, Any]],
    loo_prevs: Sequence[float],
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Build X_comp (48 cols), X_repr (<=10 bp proximal splice features), y_cont, y_bin on pathogenic variants."""
    indices = [i for i, r in enumerate(rows) if r["label"] == 1]
    n = len(indices)
    X_comp = np.zeros((n, 48), dtype=np.float64)
    X_repr = np.zeros((n, 2), dtype=np.float64)
    y_cont = np.zeros(n, dtype=np.float64)
    y_bin = np.zeros(n, dtype=np.int64)

    for k, idx in enumerate(indices):
        r = rows[idx]
        wi = AA_TO_IDX.get(r["wt_aa"])
        mi = AA_TO_IDX.get(r["mut_aa"])
        if wi is not None:
            X_comp[k, wi] = 1.0
        if mi is not None:
            X_comp[k, 20 + mi] = 1.0
        X_comp[k, 40] = r["blosum62"] if np.isfinite(r["blosum62"]) else 0.0
        X_comp[k, 41] = r["grantham_dist"] if np.isfinite(r["grantham_dist"]) else 0.0
        X_comp[k, 42] = r["gc_delta"] if np.isfinite(r["gc_delta"]) else 0.0
        X_comp[k, 43] = float(r["is_transition"])
        X_comp[k, 44] = float(np.log1p(max(r["exon_len_bp"], 0)))
        X_comp[k, 45] = float(np.log1p(max(r["n_exons"], 0)))
        X_comp[k, 46] = float(np.log1p(max(r["seq_len"], 0)))
        X_comp[k, 47] = float(loo_prevs[idx])

        d_splice = float(max(r["dist_to_splice_bp"], 0))
        X_repr[k] = [
            float(r["is_splice_proximal_10bp"]),
            1.0 / (1.0 + d_splice),
        ]
        y_cont[k] = r["dna_minus_protein_pct"]
        y_bin[k] = 1 if _is_dna_win(r) else 0

    return X_comp, X_repr, y_cont, y_bin


def _compute_untrained_random_weight_cluster_frac10(
    val_rows: Sequence[Mapping[str, Any]],
    target_clusters: Sequence[str],
    *,
    dna_pct_cutoff: float,
    seed: int,
    n_inits: int = 25,
    hidden_dim: int = 32,
) -> tuple[np.ndarray, dict[str, Any]]:
    """Compute untrained random-weight genomic vs. AA-chemistry MLP cluster <=10 bp fractions."""
    n = len(val_rows)
    X_dna = np.zeros((n, 11), dtype=np.float64)
    X_prot = np.zeros((n, 42), dtype=np.float64)

    exon_log = np.array([np.log1p(max(r["exon_len_bp"], 0)) for r in val_rows], dtype=np.float64)
    blos = np.array([r["blosum62"] if np.isfinite(r["blosum62"]) else 0.0 for r in val_rows], dtype=np.float64)
    gran = np.array([r["grantham_dist"] if np.isfinite(r["grantham_dist"]) else 0.0 for r in val_rows], dtype=np.float64)

    exon_z = (exon_log - np.mean(exon_log)) / (np.std(exon_log) + 1e-8)
    blos_z = (blos - np.mean(blos)) / (np.std(blos) + 1e-8)
    gran_z = (gran - np.mean(gran)) / (np.std(gran) + 1e-8)

    is_path = np.zeros(n, dtype=bool)
    splice10 = np.zeros(n, dtype=np.float64)
    cl_to_path_idx: dict[str, list[int]] = defaultdict(list)

    for i, r in enumerate(val_rows):
        ri = NT_TO_IDX.get(r["ref_nt"])
        ai = NT_TO_IDX.get(r["alt_nt"])
        if ri is not None:
            X_dna[i, ri] = 1.0
        if ai is not None:
            X_dna[i, 4 + ai] = 1.0
        X_dna[i, 8] = r["gc_delta"] if np.isfinite(r["gc_delta"]) else 0.0
        X_dna[i, 9] = float(r["is_transition"])
        X_dna[i, 10] = exon_z[i]

        wi = AA_TO_IDX.get(r["wt_aa"])
        mi = AA_TO_IDX.get(r["mut_aa"])
        if wi is not None:
            X_prot[i, wi] = 1.0
        if mi is not None:
            X_prot[i, 20 + mi] = 1.0
        X_prot[i, 40] = blos_z[i]
        X_prot[i, 41] = gran_z[i]

        if r["label"] == 1:
            is_path[i] = True
            cl_to_path_idx[r["gene_homology_cluster"]].append(i)
        splice10[i] = float(r["is_splice_proximal_10bp"])

    cl_arrays = {c: np.asarray(cl_to_path_idx[c], dtype=np.int64) for c in target_clusters}
    rng = make_rng(seed)

    per_cluster_draws: dict[str, list[float]] = {c: [] for c in target_clusters}
    for _ in range(n_inits):
        W_dna1 = rng.normal(0.0, 1.0 / np.sqrt(11.0), size=(11, hidden_dim))
        b_dna1 = rng.normal(0.0, 0.1, size=(hidden_dim,))
        w_dna2 = rng.normal(0.0, 1.0 / np.sqrt(hidden_dim), size=(hidden_dim,))

        W_prot1 = rng.normal(0.0, 1.0 / np.sqrt(42.0), size=(42, hidden_dim))
        b_prot1 = rng.normal(0.0, 0.1, size=(hidden_dim,))
        w_prot2 = rng.normal(0.0, 1.0 / np.sqrt(hidden_dim), size=(hidden_dim,))

        raw_dna = np.maximum(0.0, X_dna @ W_dna1 + b_dna1) @ w_dna2
        raw_prot = np.maximum(0.0, X_prot @ W_prot1 + b_prot1) @ w_prot2

        pct_dna = stats.rankdata(raw_dna, method="average") / (n + 1.0)
        pct_prot = stats.rankdata(raw_prot, method="average") / (n + 1.0)

        dw_rand = is_path & (pct_dna >= dna_pct_cutoff) & (pct_prot <= 0.40)

        for c in target_clusters:
            idxs = cl_arrays[c]
            dw_idx = idxs[dw_rand[idxs]]
            if dw_idx.size > 0:
                per_cluster_draws[c].append(float(np.mean(splice10[dw_idx])))

    fracs = np.zeros(len(target_clusters), dtype=np.float64)
    n_covered = 0
    for k, c in enumerate(target_clusters):
        vals = per_cluster_draws[c]
        if vals:
            fracs[k] = float(np.mean(vals))
            n_covered += 1
        else:
            fracs[k] = float(np.mean(splice10[cl_arrays[c]]))

    meta = {
        "n_inits": n_inits,
        "hidden_dim": hidden_dim,
        "dna_pct_cutoff_from_exploration": round(float(dna_pct_cutoff), 6),
        "n_clusters_covered_by_random_draws": int(n_covered),
        "n_clusters_total": int(len(target_clusters)),
        "mean_untrained_frac_within_10bp": float(np.mean(fracs)),
    }
    return fracs, meta


def _load_data_provenance(repo_root: Path) -> list[DataSourceRecord]:
    manifest = json.loads((repo_root / "data" / "raw" / "download_manifest.json").read_text(encoding="utf-8"))
    sources: list[DataSourceRecord] = []
    for key in MANIFEST_KEYS:
        entry = manifest[key]
        sources.append(
            DataSourceRecord(
                name=key,
                source_url_or_accession=entry["url"],
                is_public_real_data=True,
                license=entry["license"],
                sha256=entry["sha256"],
                notes=entry["description"],
            )
        )
    sources.append(
        DataSourceRecord(
            name="uniprot_human_reviewed_pfam",
            source_url_or_accession=(
                "https://rest.uniprot.org/uniprotkb/stream?"
                "query=organism_id:9606+AND+reviewed:true&fields=gene_primary,gene_synonym,xref_pfam&format=tsv"
            ),
            is_public_real_data=True,
            license="CC-BY-4.0",
            sha256=None,
            notes="UniProtKB/Swiss-Prot reviewed human gene -> Pfam domain mapping for paralog-disjoint homology clustering.",
        )
    )
    return sources


def run_cs06(out_dir: Path, seed: int, write_governance: bool) -> dict[str, Any]:
    set_deterministic_seed(seed)
    case_dir = Path(__file__).resolve().parent
    hypothesis = load_yaml_model(case_dir / "hypothesis.yaml", HypothesisContract)

    table_path = REPO_ROOT / "data" / "processed" / "campaign01" / "clinvar_dna_vs_protein.csv.gz"
    raw_rows = read_table_rows(table_path)
    mapped_rows = _parse_rows(raw_rows)

    exp_rows = [r for r in mapped_rows if r["split"] == "exploration"]
    val_rows = [r for r in mapped_rows if r["split"] == "validation"]

    exp_clusters = [r["gene_homology_cluster"] for r in exp_rows]
    val_clusters = [r["gene_homology_cluster"] for r in val_rows]
    ctrl_hom = verify_homology_disjoint_split(
        {"exploration": exp_clusters, "validation": val_clusters}
    )
    assert ctrl_hom.passed, f"Homology cluster overlap detected: {ctrl_hom.details}"
    exp_genes = {r["gene_name"] for r in exp_rows}
    val_genes = {r["gene_name"] for r in val_rows}
    assert exp_genes.isdisjoint(val_genes), "Gene leakage between exploration and validation!"

    # Compute LOO smoothed gene pathogenic prevalence per split (strictly prior smoothed to exploration)
    pi_exp = float(np.mean([r["label"] for r in exp_rows]))
    exp_loo_prev = _compute_loo_gene_prevalence(exp_rows, prior_pi=pi_exp, prior_weight=5.0)
    val_loo_prev = _compute_loo_gene_prevalence(val_rows, prior_pi=pi_exp, prior_weight=5.0)
    for r, prev in zip(val_rows, val_loo_prev, strict=True):
        r["gene_prev_loo"] = prev

    val_path = [r for r in val_rows if r["label"] == 1]
    val_ben = [r for r in val_rows if r["label"] == 0]

    val_dna_win = [r for r in val_path if _is_dna_win(r)]
    val_dna_win_strict = [r for r in val_path if _is_dna_win_strict(r)]
    val_both_right = [r for r in val_path if _is_both_right(r)]

    # Primary cluster-level sufficiency audit on held-out validation DNA_win pathogenic variants
    dw_by_cl: dict[str, list[Mapping[str, Any]]] = defaultdict(list)
    for r in val_dna_win:
        dw_by_cl[r["gene_homology_cluster"]].append(r)

    dna_win_clusters = sorted(dw_by_cl.keys())
    cluster_fracs = np.array(
        [
            float(np.mean([r["is_splice_proximal_10bp"] for r in dw_by_cl[c]]))
            for c in dna_win_clusters
        ],
        dtype=np.float64,
    )

    val_cluster_mean_frac_within_10bp = float(np.mean(cluster_fracs))
    ci10_lo, ci10_hi = cluster_bootstrap_ci(cluster_fracs, n_boot=2000, seed=seed + 17)

    # Control 2: cluster-level exact Monte Carlo sign-flip test against 0.50 majority benchmark
    ctrl_ls = cluster_sign_flip_permutation(
        cluster_fracs - 0.50,
        n_permutations=4000,
        seed=seed + 202,
        alternative="greater",
        alpha=0.05,
        metric_name="val_cluster_mean_frac_within_10bp_minus_0.50",
    )
    ctrl_ls.details["benchmark_threshold"] = 0.50
    ctrl_ls.details["observed_cluster_mean_frac_within_10bp"] = val_cluster_mean_frac_within_10bp

    # Variant-level splice proximity & deep-exonic (>10 bp) residual breakdown
    val_variant_frac_within_10bp = float(
        np.mean([r["is_splice_proximal_10bp"] for r in val_dna_win])
    )
    val_strict_variant_frac_within_10bp = float(
        np.mean([r["is_splice_proximal_10bp"] for r in val_dna_win_strict])
    )
    val_deep_exonic_gt10bp_fraction = float(1.0 - val_variant_frac_within_10bp)

    dna_win_splice10 = [r for r in val_dna_win if r["is_splice_proximal_10bp"] == 1]
    dna_win_deep = [r for r in val_dna_win if r["is_splice_proximal_10bp"] == 0]

    # Benign false-positive asymmetry audit (label == 0 on validation)
    benign_dna_fp = [r for r in val_ben if _is_dna_win(r)]
    benign_prot_fp = [r for r in val_ben if _is_prot_win(r)]
    val_benign_dna_fp_count = int(len(benign_dna_fp))
    val_benign_prot_fp_count = int(len(benign_prot_fp))
    val_benign_fp_asymmetry_ratio = float(
        val_benign_dna_fp_count / max(val_benign_prot_fp_count, 1)
    )
    val_benign_dna_fp_splice3bp_rate = (
        float(np.mean([r["is_splice_boundary_3bp"] for r in benign_dna_fp]))
        if benign_dna_fp
        else 0.0
    )
    val_benign_dna_fp_splice10bp_rate = (
        float(np.mean([r["is_splice_proximal_10bp"] for r in benign_dna_fp]))
        if benign_dna_fp
        else 0.0
    )

    # CADD / REVEL / BLOSUM / gene-prevalence audit of deep-exonic (>10 bp) residual vs Both_right
    val_deep_exonic_mean_pct_cadd = _nanmean_or_zero([r["pct_CADD"] for r in dna_win_deep])
    val_both_right_mean_pct_cadd = _nanmean_or_zero([r["pct_CADD"] for r in val_both_right])
    val_splice10bp_dna_win_mean_pct_cadd = _nanmean_or_zero(
        [r["pct_CADD"] for r in dna_win_splice10]
    )
    val_deep_exonic_mean_pct_revel = _nanmean_or_zero([r["pct_REVEL"] for r in dna_win_deep])
    val_both_right_mean_pct_revel = _nanmean_or_zero([r["pct_REVEL"] for r in val_both_right])

    # Control 3: random_weights (untrained genomic-sequence MLP vs untrained AA-chemistry MLP)
    exp_dna_pct_cutoff = float(np.mean([r["evo2_mean_probe"] < 0.70 for r in exp_rows]))
    rand_cluster_fracs, rw_meta = _compute_untrained_random_weight_cluster_frac10(
        val_rows,
        dna_win_clusters,
        dna_pct_cutoff=exp_dna_pct_cutoff,
        seed=seed + 77,
        n_inits=25,
        hidden_dim=32,
    )
    ctrl_rw = compare_to_random_weights(
        cluster_fracs,
        rand_cluster_fracs,
        alpha=0.05,
        min_lift=0.0,
        seed=seed + 101,
        metric_name="val_cluster_mean_frac_within_10bp",
    )
    ctrl_rw.details.update(rw_meta)

    # Control 4 & 5: composition_null and prior_baseline (<=10 bp splice proximity features)
    X_comp_tr, X_repr_tr, y_cont_tr, y_bin_tr = _build_confounder_and_proximal_splice_matrices(
        exp_rows, exp_loo_prev
    )
    X_comp_ev, X_repr_ev, y_cont_ev, y_bin_ev = _build_confounder_and_proximal_splice_matrices(
        val_rows, val_loo_prev
    )

    c_mu = np.mean(X_comp_tr, axis=0, keepdims=True)
    c_sd = np.std(X_comp_tr, axis=0, keepdims=True)
    c_sd = np.where(c_sd < 1e-8, 1.0, c_sd)
    r_mu = np.mean(X_repr_tr, axis=0, keepdims=True)
    r_sd = np.std(X_repr_tr, axis=0, keepdims=True)
    r_sd = np.where(r_sd < 1e-8, 1.0, r_sd)

    C_tr = (X_comp_tr - c_mu) / c_sd
    C_ev = (X_comp_ev - c_mu) / c_sd
    R_tr = (X_repr_tr - r_mu) / r_sd
    R_ev = (X_repr_ev - r_mu) / r_sd

    ridge_alpha = 20.0
    ctrl_comp = composition_confounder_null(
        R_tr,
        C_tr,
        y_cont_tr,
        R_ev,
        C_ev,
        y_cont_ev,
        ridge_alpha=ridge_alpha,
        n_permutations=500,
        min_r2_lift=0.02,
        alpha=0.05,
        seed=seed + 303,
    )
    ctrl_comp.details["gene_pathogenic_prev_oof_method"] = (
        "leave_one_variant_out_empirical_bayes_m5_smoothed_toward_exploration_prior"
    )
    ctrl_comp.details["splice_repr_features"] = [
        "is_splice_proximal_10bp",
        "inv_1p_dist_to_splice_bp",
    ]

    y_prob_joint = ridge_linear_probs(
        np.hstack([C_tr, R_tr]),
        y_bin_tr,
        np.hstack([C_ev, R_ev]),
        ridge_alpha=ridge_alpha,
    )
    thresh = float(np.clip(np.mean(y_bin_tr), 0.15, 0.85))
    ctrl_prior = evaluate_prior_baseline(
        y_bin_ev,
        y_prob_joint,
        threshold=thresh,
        min_brier_skill=0.005,
        min_mcc=0.05,
    )
    ctrl_prior.details["threshold_used"] = thresh

    controls = [ctrl_hom, ctrl_rw, ctrl_ls, ctrl_comp, ctrl_prior]

    metrics: dict[str, Any] = {
        "case_study_id": hypothesis.case_study_id,
        "hypothesis_id": hypothesis.hypothesis_id,
        "seed": int(seed),
        "val_n_variants": int(len(val_rows)),
        "val_n_pathogenic": int(len(val_path)),
        "val_n_benign": int(len(val_ben)),
        "val_n_genes": int(len(val_genes)),
        "val_n_clusters": int(len(set(val_clusters))),
        "val_n_dna_win": int(len(val_dna_win)),
        "val_n_dna_win_within_10bp": int(len(dna_win_splice10)),
        "val_n_dna_win_deep_gt10bp": int(len(dna_win_deep)),
        "val_n_dna_win_strict": int(len(val_dna_win_strict)),
        "val_cluster_n_dna_win_clusters": int(len(dna_win_clusters)),
        "val_cluster_mean_frac_within_10bp": round(val_cluster_mean_frac_within_10bp, 6),
        "val_cluster_frac_within_10bp_ci95_low": round(ci10_lo, 6),
        "val_cluster_frac_within_10bp_ci95_high": round(ci10_hi, 6),
        "val_cluster_median_frac_within_10bp": round(float(np.median(cluster_fracs)), 6),
        "val_cluster_frac_majority_within_10bp": round(float(np.mean(cluster_fracs > 0.50)), 6),
        "val_cluster_mean_deep_exonic_gt10bp_fraction": round(
            float(1.0 - val_cluster_mean_frac_within_10bp), 6
        ),
        "val_cluster_label_shuffle_p": round(float(ctrl_ls.p_value or 1.0), 6),
        "val_variant_frac_within_10bp": round(val_variant_frac_within_10bp, 6),
        "val_strict_variant_frac_within_10bp": round(val_strict_variant_frac_within_10bp, 6),
        "val_deep_exonic_gt10bp_fraction": round(val_deep_exonic_gt10bp_fraction, 6),
        "val_strict_deep_exonic_gt10bp_fraction": round(
            float(1.0 - val_strict_variant_frac_within_10bp), 6
        ),
        "val_benign_dna_fp_count": val_benign_dna_fp_count,
        "val_benign_prot_fp_count": val_benign_prot_fp_count,
        "val_benign_fp_asymmetry_ratio": round(val_benign_fp_asymmetry_ratio, 6),
        "val_benign_dna_fp_splice3bp_rate": round(val_benign_dna_fp_splice3bp_rate, 6),
        "val_benign_dna_fp_splice10bp_rate": round(val_benign_dna_fp_splice10bp_rate, 6),
        "val_benign_dna_fp_mean_gene_prev": round(
            _nanmean_or_zero([r["gene_prev_loo"] for r in benign_dna_fp]), 6
        ),
        "val_benign_prot_fp_mean_gene_prev": round(
            _nanmean_or_zero([r["gene_prev_loo"] for r in benign_prot_fp]), 6
        ),
        "val_deep_exonic_mean_pct_cadd": round(val_deep_exonic_mean_pct_cadd, 6),
        "val_both_right_mean_pct_cadd": round(val_both_right_mean_pct_cadd, 6),
        "val_splice10bp_dna_win_mean_pct_cadd": round(val_splice10bp_dna_win_mean_pct_cadd, 6),
        "val_deep_exonic_mean_pct_revel": round(val_deep_exonic_mean_pct_revel, 6),
        "val_both_right_mean_pct_revel": round(val_both_right_mean_pct_revel, 6),
        "val_deep_exonic_mean_blosum62": round(
            _nanmean_or_zero([r["blosum62"] for r in dna_win_deep]), 6
        ),
        "val_deep_exonic_mean_grantham": round(
            _nanmean_or_zero([r["grantham_dist"] for r in dna_win_deep]), 6
        ),
        "val_deep_exonic_mean_gene_prev": round(
            _nanmean_or_zero([r["gene_prev_loo"] for r in dna_win_deep]), 6
        ),
        "val_splice10bp_dna_win_mean_gene_prev": round(
            _nanmean_or_zero([r["gene_prev_loo"] for r in dna_win_splice10]), 6
        ),
        "val_both_right_mean_gene_prev": round(
            _nanmean_or_zero([r["gene_prev_loo"] for r in val_both_right]), 6
        ),
        "random_weights_null_frac_within_10bp": round(float(ctrl_rw.null_value or 0.0), 6),
        "random_weights_p": float(f"{float(ctrl_rw.p_value or 1.0):.6e}"),
        "composition_null_r2_comp": round(float(ctrl_comp.details["r2_composition_only"]), 6),
        "composition_null_r2_joint": round(float(ctrl_comp.details["r2_joint"]), 6),
        "composition_null_r2_lift": round(float(ctrl_comp.details["r2_lift"]), 6),
        "composition_null_p": round(float(ctrl_comp.p_value or 1.0), 6),
        "prior_baseline_brier_skill": round(float(ctrl_prior.observed_value), 6),
        "prior_baseline_mcc": round(float(ctrl_prior.details["mcc"]), 6),
        "prior_baseline_auprc_lift": round(
            float(ctrl_prior.details["auprc_lift_over_prevalence"]), 6
        ),
    }

    # Evaluate frozen Popperian falsification criteria faithfully
    triggered = [
        (c, float(metrics[c.metric]))
        for c in hypothesis.falsification_criteria
        if c.is_falsified(float(metrics[c.metric]))
    ]
    falsified = len(triggered) > 0

    claims: list[ClaimRecord] = []
    if not falsified:
        claims = [
            ClaimRecord(
                claim_id="c06_01_splice10bp_majority_sufficiency",
                claim_type=ClaimType.CORRELATIONAL,
                statement=(
                    "Proximal internal exon-intron splice geometry (<=10 bp) accounts for "
                    "greater than 50% of extreme DNA-right/Protein-blind pathogenic ClinVar "
                    "missense disagreements across held-out Pfam-disjoint validation clusters."
                ),
                metric_key="val_cluster_mean_frac_within_10bp",
                reported_value=float(metrics["val_cluster_mean_frac_within_10bp"]),
                tolerance=1e-6,
                supporting_artifact="metrics.json",
            )
        ]

    write_case_outputs(
        out_dir=out_dir,
        case_study_id=hypothesis.case_study_id,
        hypothesis_id=hypothesis.hypothesis_id,
        seed=seed,
        metrics=metrics,
        controls=controls,
        data_provenance=_load_data_provenance(REPO_ROOT),
        claims=claims,
        reproduce_command=[
            "{python}",
            "run_experiment.py",
            "--out",
            "{out_dir}",
            "--seed",
            "{seed}",
        ],
        write_governance_files=write_governance,
    )

    if write_governance and falsified:
        rej_entries = [
            RejectedHypothesisEntry(
                case_study_id=hypothesis.case_study_id,
                hypothesis_id=hypothesis.hypothesis_id,
                falsified_by_criterion=f"{c.metric} {c.operator.value} {c.threshold}",
                observed_value=obs,
                threshold=c.threshold,
                recorded_at="2026-12-20",
                summary=(
                    f"Falsified on held-out Pfam-disjoint validation clusters "
                    f"(n={metrics['val_cluster_n_dna_win_clusters']} clusters, "
                    f"n={metrics['val_n_dna_win']} DNA_win pathogenic variants): "
                    f"observed {c.metric}={obs:.6f} triggered {c.operator.value} {c.threshold}. "
                    f"Deep-exonic (>10 bp) variants constitute "
                    f"{100.0 * metrics['val_deep_exonic_gt10bp_fraction']:.1f}% of variant-level "
                    f"and {100.0 * metrics['val_cluster_mean_deep_exonic_gt10bp_fraction']:.1f}% "
                    f"of cluster-level DNA_win disagreements, alongside a "
                    f"{metrics['val_benign_fp_asymmetry_ratio']:.2f}x benign DNA-FP vs. Prot-FP asymmetry."
                ),
            )
            for c, obs in triggered
        ]
        rej_registry = RejectedHypothesesRegistry(rejected_hypotheses=rej_entries)
        (out_dir / "rejected_hypotheses.yaml").write_text(
            yaml.safe_dump(rej_registry.model_dump(mode="json"), sort_keys=False),
            encoding="utf-8",
        )

    return metrics


def main() -> int:
    parser = argparse.ArgumentParser(description="Run cs06_splice_sufficiency_audit.")
    parser.add_argument("--out", type=Path, default=Path(__file__).resolve().parent)
    parser.add_argument("--seed", type=int, default=202604)
    parser.add_argument(
        "--write-governance",
        action="store_true",
        help="Write evidence_bundle.yaml, claims.yaml, and rejected_hypotheses.yaml (if falsified).",
    )
    args = parser.parse_args()
    metrics = run_cs06(args.out, args.seed, args.write_governance)
    print(json.dumps(metrics, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
