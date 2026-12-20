#!/usr/bin/env python3
"""Deterministic experiment runner for cs05_dna_vs_protein_exonic_splicing.

Tests whether extreme DNA-right / Protein-blind pathogenic ClinVar missense
disagreements (gene-disjoint EVEE/Evo 2 pathogenic while unsupervised protein
models ESM1b, GEMME, EVE, and PoET predict benign) localize sharply to canonical
internal exon-intron splice boundaries (<=3 bp, especially coding-strand -1G 5'
splice donor loss at <=1 bp), orthogonal to amino-acid substitution chemistry,
nucleotide composition, exon length, and gene pathogenic prevalence.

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
    roc_auc_numpy,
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


def _is_donor0bp_minus1_g(r: Mapping[str, Any]) -> int:
    """Return 1 iff variant sits at exact 0 bp 5' donor boundary mutating coding-strand -1G."""
    if r["dist_to_donor_bp"] != 0:
        return 0
    if r["strand"] == "+":
        return int(r["ref_nt"] == "G")
    if r["strand"] == "-":
        return int(r["ref_nt"] == "C")
    return 0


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
                "ESM1b_path": safe_float(raw.get("ESM1b_path")),
                "GEMME_path": safe_float(raw.get("GEMME_path")),
                "EVE_path": safe_float(raw.get("EVE_path")),
                "PoET_path": safe_float(raw.get("PoET_path")),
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


def _build_confounder_and_splice_matrices(
    rows: Sequence[Mapping[str, Any]],
    loo_prevs: Sequence[float],
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Build X_comp (48 cols), X_repr (6 splice geometry cols), y_cont, y_bin on pathogenic variants."""
    indices = [i for i, r in enumerate(rows) if r["label"] == 1]
    n = len(indices)
    X_comp = np.zeros((n, 48), dtype=np.float64)
    X_repr = np.zeros((n, 6), dtype=np.float64)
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

        d_donor = float(max(r["dist_to_donor_bp"], 0))
        d_acc = float(max(r["dist_to_acceptor_bp"], 0))
        X_repr[k] = [
            float(r["is_splice_donor_1bp"]),
            float(r["is_splice_boundary_3bp"]),
            float(r["is_splice_proximal_10bp"]),
            1.0 / (1.0 + d_donor),
            1.0 / (1.0 + d_acc),
            float(_is_donor0bp_minus1_g(r)),
        ]
        y_cont[k] = r["dna_minus_protein_pct"]
        y_bin[k] = 1 if _is_dna_win(r) else 0

    return X_comp, X_repr, y_cont, y_bin


def _compute_untrained_random_weight_cluster_deltas(
    val_rows: Sequence[Mapping[str, Any]],
    paired_clusters: Sequence[str],
    *,
    dna_pct_cutoff: float,
    seed: int,
    n_inits: int = 25,
    hidden_dim: int = 32,
) -> tuple[np.ndarray, dict[str, Any]]:
    """Compute untrained random-weight genomic vs. AA-chemistry MLP within-cluster <=3 bp deltas.

    Constructs two untrained 2-layer ReLU MLPs on real held-out ClinVar variant features:
      - Genomic sequence/composition MLP: ref_nt (4), alt_nt (4), gc_delta (1),
        is_transition (1), standardized log1p(exon_len_bp) (1) -> 11 features.
      - Amino-acid chemistry MLP: wt_aa (20), mut_aa (20), standardized blosum62 (1),
        standardized grantham_dist (1) -> 42 features.
    Rank-normalizes both outputs within validation, forms DNA_win_rand and Both_right_rand
    on pathogenic variants, and computes the exact same within-cluster <=3 bp enrichment
    across the identical held-out validation paired clusters.
    """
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
    splice3 = np.zeros(n, dtype=np.float64)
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
        splice3[i] = float(r["is_splice_boundary_3bp"])

    cl_arrays = {c: np.asarray(cl_to_path_idx[c], dtype=np.int64) for c in paired_clusters}
    rng = make_rng(seed)

    per_cluster_draws: dict[str, list[float]] = {c: [] for c in paired_clusters}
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
        br_rand = is_path & (pct_dna >= dna_pct_cutoff) & (pct_prot >= 0.65)

        for c in paired_clusters:
            idxs = cl_arrays[c]
            dw_idx = idxs[dw_rand[idxs]]
            br_idx = idxs[br_rand[idxs]]
            if dw_idx.size > 0 and br_idx.size > 0:
                delta = float(np.mean(splice3[dw_idx]) - np.mean(splice3[br_idx]))
                per_cluster_draws[c].append(delta)

    deltas = np.zeros(len(paired_clusters), dtype=np.float64)
    n_covered = 0
    for k, c in enumerate(paired_clusters):
        vals = per_cluster_draws[c]
        if vals:
            deltas[k] = float(np.mean(vals))
            n_covered += 1
        else:
            deltas[k] = 0.0

    meta = {
        "n_inits": n_inits,
        "hidden_dim": hidden_dim,
        "dna_pct_cutoff_from_exploration": round(float(dna_pct_cutoff), 6),
        "n_paired_clusters_covered": int(n_covered),
        "n_paired_clusters_total": int(len(paired_clusters)),
        "mean_untrained_delta": float(np.mean(deltas)),
    }
    return deltas, meta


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


def run_cs05(out_dir: Path, seed: int, write_governance: bool) -> dict[str, Any]:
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

    # Validation pathogenic & benign partitions
    val_path = [r for r in val_rows if r["label"] == 1]
    val_ben = [r for r in val_rows if r["label"] == 0]

    val_dna_win = [r for r in val_path if _is_dna_win(r)]
    val_dna_win_strict = [r for r in val_path if _is_dna_win_strict(r)]
    val_both_right = [r for r in val_path if _is_both_right(r)]
    val_prot_win = [r for r in val_path if _is_prot_win(r)]
    val_both_blind = [
        r for r in val_path
        if (r["evo2_mean_probe"] <= 0.30) and (r["pct_protein_unsup_mean"] <= 0.40)
    ]

    # Paired within-cluster contrasts across held-out validation clusters containing BOTH DNA_win and Both_right
    dw_by_cl: dict[str, list[Mapping[str, Any]]] = defaultdict(list)
    br_by_cl: dict[str, list[Mapping[str, Any]]] = defaultdict(list)
    for r in val_dna_win:
        dw_by_cl[r["gene_homology_cluster"]].append(r)
    for r in val_both_right:
        br_by_cl[r["gene_homology_cluster"]].append(r)

    paired_clusters = sorted(set(dw_by_cl.keys()) & set(br_by_cl.keys()))
    paired_deltas_3bp = np.array(
        [
            float(np.mean([r["is_splice_boundary_3bp"] for r in dw_by_cl[c]]))
            - float(np.mean([r["is_splice_boundary_3bp"] for r in br_by_cl[c]]))
            for c in paired_clusters
        ],
        dtype=np.float64,
    )
    paired_deltas_donor1bp = np.array(
        [
            float(np.mean([r["is_splice_donor_1bp"] for r in dw_by_cl[c]]))
            - float(np.mean([r["is_splice_donor_1bp"] for r in br_by_cl[c]]))
            for c in paired_clusters
        ],
        dtype=np.float64,
    )
    paired_deltas_10bp = np.array(
        [
            float(np.mean([r["is_splice_proximal_10bp"] for r in dw_by_cl[c]]))
            - float(np.mean([r["is_splice_proximal_10bp"] for r in br_by_cl[c]]))
            for c in paired_clusters
        ],
        dtype=np.float64,
    )

    val_cluster_mean_splice3bp_enrichment = float(np.mean(paired_deltas_3bp))
    ci3_lo, ci3_hi = cluster_bootstrap_ci(paired_deltas_3bp, n_boot=2000, seed=seed + 17)

    # Exact cluster-level sign-flip permutation test (Control 2: label_shuffle)
    ctrl_ls = cluster_sign_flip_permutation(
        paired_deltas_3bp,
        n_permutations=4000,
        seed=seed + 202,
        alternative="greater",
        alpha=0.05,
        metric_name="val_cluster_mean_splice3bp_enrichment",
    )

    # Unpaired cluster-level rates across all clusters containing each group
    unpaired_cl_dw_3bp = float(
        np.mean([np.mean([r["is_splice_boundary_3bp"] for r in grp]) for grp in dw_by_cl.values()])
    )
    unpaired_cl_br_3bp = float(
        np.mean([np.mean([r["is_splice_boundary_3bp"] for r in grp]) for grp in br_by_cl.values()])
    )
    unpaired_cl_enrichment_3bp = unpaired_cl_dw_3bp - unpaired_cl_br_3bp

    # Donor <=1 bp odds ratio (DNA_win vs Both_right on validation)
    a_d1 = sum(r["is_splice_donor_1bp"] for r in val_dna_win)
    b_d1 = len(val_dna_win) - a_d1
    c_d1 = sum(r["is_splice_donor_1bp"] for r in val_both_right)
    d_d1 = len(val_both_right) - c_d1
    if b_d1 > 0 and c_d1 > 0:
        val_donor1bp_odds_ratio = float((a_d1 * d_d1) / (b_d1 * c_d1))
    else:
        val_donor1bp_odds_ratio = float(((a_d1 + 0.5) * (d_d1 + 0.5)) / ((b_d1 + 0.5) * (c_d1 + 0.5)))
    _, val_donor1bp_fisher_p = stats.fisher_exact([[a_d1, b_d1], [c_d1, d_d1]], alternative="greater")

    # Strict tier donor <=1 bp rate & coding-strand -1G consensus fraction at dist_to_donor_bp == 0
    val_strict_donor1bp_rate = float(np.mean([r["is_splice_donor_1bp"] for r in val_dna_win_strict]))
    val_strict_splice3bp_rate = float(np.mean([r["is_splice_boundary_3bp"] for r in val_dna_win_strict]))
    val_strict_splice10bp_rate = float(np.mean([r["is_splice_proximal_10bp"] for r in val_dna_win_strict]))

    strict_d0 = [r for r in val_dna_win_strict if r["dist_to_donor_bp"] == 0]
    val_strict_donor0bp_minus1G_fraction = (
        float(np.mean([_is_donor0bp_minus1_g(r) for r in strict_d0])) if strict_d0 else 0.0
    )
    dw_d0 = [r for r in val_dna_win if r["dist_to_donor_bp"] == 0]
    val_dna_win_donor0bp_minus1G_fraction = (
        float(np.mean([_is_donor0bp_minus1_g(r) for r in dw_d0])) if dw_d0 else 0.0
    )

    # AA substitution chemistry comparisons
    val_dna_win_mean_blosum62 = float(np.mean([r["blosum62"] for r in val_dna_win]))
    val_both_right_mean_blosum62 = float(np.mean([r["blosum62"] for r in val_both_right]))
    val_dna_win_mean_grantham = float(np.mean([r["grantham_dist"] for r in val_dna_win]))
    val_both_right_mean_grantham = float(np.mean([r["grantham_dist"] for r in val_both_right]))
    val_strict_mean_blosum62 = float(np.mean([r["blosum62"] for r in val_dna_win_strict]))
    val_strict_mean_grantham = float(np.mean([r["grantham_dist"] for r in val_dna_win_strict]))

    # Held-out validation AUROCs across all mapped validation variants (Pathogenic vs Benign)
    y_val_all = np.array([r["label"] for r in val_rows], dtype=np.int64)
    val_auroc_evo2 = roc_auc_numpy(y_val_all, np.array([r["evo2_mean_probe"] for r in val_rows]))
    val_auroc_esm1b = roc_auc_numpy(y_val_all, np.array([r["ESM1b_path"] for r in val_rows]))
    val_auroc_gemme = roc_auc_numpy(y_val_all, np.array([r["GEMME_path"] for r in val_rows]))
    val_auroc_eve = roc_auc_numpy(y_val_all, np.array([r["EVE_path"] for r in val_rows]))
    val_auroc_poet = roc_auc_numpy(y_val_all, np.array([r["PoET_path"] for r in val_rows]))
    val_auroc_protein_unsup_mean = roc_auc_numpy(
        y_val_all, np.array([r["pct_protein_unsup_mean"] for r in val_rows])
    )

    # Control 3: random_weights (untrained genomic-sequence MLP vs untrained AA-chemistry MLP)
    # Match evo2 >= 0.70 marginal percentile cutoff strictly from exploration split
    exp_dna_pct_cutoff = float(np.mean([r["evo2_mean_probe"] < 0.70 for r in exp_rows]))
    untrained_deltas_3bp, rw_meta = _compute_untrained_random_weight_cluster_deltas(
        val_rows,
        paired_clusters,
        dna_pct_cutoff=exp_dna_pct_cutoff,
        seed=seed + 77,
        n_inits=25,
        hidden_dim=32,
    )
    ctrl_rw = compare_to_random_weights(
        paired_deltas_3bp,
        untrained_deltas_3bp,
        alpha=0.05,
        min_lift=0.0,
        seed=seed + 101,
        metric_name="val_cluster_mean_splice3bp_enrichment",
    )
    ctrl_rw.details.update(rw_meta)

    # Control 4 & 5: composition_null and prior_baseline
    # Fit strictly on exploration pathogenic missense; evaluate strictly on validation pathogenic missense
    pi_exp = float(np.mean([r["label"] for r in exp_rows]))
    exp_loo_prev = _compute_loo_gene_prevalence(exp_rows, prior_pi=pi_exp, prior_weight=5.0)
    val_loo_prev = _compute_loo_gene_prevalence(val_rows, prior_pi=pi_exp, prior_weight=5.0)

    X_comp_tr, X_repr_tr, y_cont_tr, y_bin_tr = _build_confounder_and_splice_matrices(
        exp_rows, exp_loo_prev
    )
    X_comp_ev, X_repr_ev, y_cont_ev, y_bin_ev = _build_confounder_and_splice_matrices(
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
    ctrl_comp.details["n_train_pathogenic"] = int(len(y_cont_tr))
    ctrl_comp.details["n_eval_pathogenic"] = int(len(y_cont_ev))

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
    y_prob_splice_only = ridge_linear_probs(R_tr, y_bin_tr, R_ev, ridge_alpha=ridge_alpha)
    ctrl_prior_splice_only = evaluate_prior_baseline(
        y_bin_ev,
        y_prob_splice_only,
        threshold=thresh,
        min_brier_skill=0.005,
        min_mcc=0.05,
    )
    ctrl_prior.details["threshold_used"] = thresh
    ctrl_prior.details["splice_only_brier_skill"] = float(ctrl_prior_splice_only.observed_value)
    ctrl_prior.details["splice_only_mcc"] = float(ctrl_prior_splice_only.details["mcc"])
    ctrl_prior.details["splice_only_auprc_lift"] = float(
        ctrl_prior_splice_only.details["auprc_lift_over_prevalence"]
    )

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
        "exp_n_variants": int(len(exp_rows)),
        "exp_n_clusters": int(len(set(exp_clusters))),
        "val_n_dna_win": int(len(val_dna_win)),
        "val_n_dna_win_strict": int(len(val_dna_win_strict)),
        "val_n_both_right": int(len(val_both_right)),
        "val_n_prot_win": int(len(val_prot_win)),
        "val_n_both_blind": int(len(val_both_blind)),
        "val_cluster_paired_n_clusters": int(len(paired_clusters)),
        "val_cluster_mean_splice3bp_enrichment": round(val_cluster_mean_splice3bp_enrichment, 6),
        "val_cluster_splice3bp_enrichment_ci95_low": round(ci3_lo, 6),
        "val_cluster_splice3bp_enrichment_ci95_high": round(ci3_hi, 6),
        "val_cluster_paired_frac_positive": round(float(np.mean(paired_deltas_3bp > 0.0)), 6),
        "val_cluster_mean_donor1bp_enrichment": round(float(np.mean(paired_deltas_donor1bp)), 6),
        "val_cluster_mean_splice10bp_enrichment": round(float(np.mean(paired_deltas_10bp)), 6),
        "val_cluster_label_shuffle_p": round(float(ctrl_ls.p_value or 1.0), 6),
        "val_unpaired_cluster_dna_win_splice3bp_rate": round(unpaired_cl_dw_3bp, 6),
        "val_unpaired_cluster_both_right_splice3bp_rate": round(unpaired_cl_br_3bp, 6),
        "val_unpaired_cluster_splice3bp_enrichment": round(unpaired_cl_enrichment_3bp, 6),
        "val_variant_dna_win_splice3bp_rate": round(
            float(np.mean([r["is_splice_boundary_3bp"] for r in val_dna_win])), 6
        ),
        "val_variant_both_right_splice3bp_rate": round(
            float(np.mean([r["is_splice_boundary_3bp"] for r in val_both_right])), 6
        ),
        "val_variant_dna_win_donor1bp_rate": round(float(a_d1 / len(val_dna_win)), 6),
        "val_variant_both_right_donor1bp_rate": round(float(c_d1 / len(val_both_right)), 6),
        "val_variant_prot_win_splice3bp_rate": round(
            float(np.mean([r["is_splice_boundary_3bp"] for r in val_prot_win])) if val_prot_win else 0.0,
            6,
        ),
        "val_variant_benign_splice3bp_rate": round(
            float(np.mean([r["is_splice_boundary_3bp"] for r in val_ben])), 6
        ),
        "val_variant_benign_donor1bp_rate": round(
            float(np.mean([r["is_splice_donor_1bp"] for r in val_ben])), 6
        ),
        "val_donor1bp_dna_win_pos": int(a_d1),
        "val_donor1bp_dna_win_neg": int(b_d1),
        "val_donor1bp_both_right_pos": int(c_d1),
        "val_donor1bp_both_right_neg": int(d_d1),
        "val_donor1bp_odds_ratio": round(val_donor1bp_odds_ratio, 6),
        "val_donor1bp_fisher_p": float(f"{val_donor1bp_fisher_p:.6e}"),
        "val_strict_donor1bp_rate": round(val_strict_donor1bp_rate, 6),
        "val_strict_splice3bp_rate": round(val_strict_splice3bp_rate, 6),
        "val_strict_splice10bp_rate": round(val_strict_splice10bp_rate, 6),
        "val_strict_donor0bp_count": int(len(strict_d0)),
        "val_strict_donor0bp_minus1G_fraction": round(val_strict_donor0bp_minus1G_fraction, 6),
        "val_dna_win_donor0bp_count": int(len(dw_d0)),
        "val_dna_win_donor0bp_minus1G_fraction": round(val_dna_win_donor0bp_minus1G_fraction, 6),
        "val_dna_win_mean_blosum62": round(val_dna_win_mean_blosum62, 6),
        "val_both_right_mean_blosum62": round(val_both_right_mean_blosum62, 6),
        "val_dna_win_mean_grantham": round(val_dna_win_mean_grantham, 6),
        "val_both_right_mean_grantham": round(val_both_right_mean_grantham, 6),
        "val_strict_mean_blosum62": round(val_strict_mean_blosum62, 6),
        "val_strict_mean_grantham": round(val_strict_mean_grantham, 6),
        "val_auroc_evo2": round(val_auroc_evo2, 6),
        "val_auroc_esm1b": round(val_auroc_esm1b, 6),
        "val_auroc_gemme": round(val_auroc_gemme, 6),
        "val_auroc_eve": round(val_auroc_eve, 6),
        "val_auroc_poet": round(val_auroc_poet, 6),
        "val_auroc_protein_unsup_mean": round(val_auroc_protein_unsup_mean, 6),
        "random_weights_null_delta": round(float(ctrl_rw.null_value or 0.0), 6),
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
        "prior_baseline_splice_only_brier_skill": round(
            float(ctrl_prior_splice_only.observed_value), 6
        ),
        "prior_baseline_splice_only_mcc": round(
            float(ctrl_prior_splice_only.details["mcc"]), 6
        ),
        "prior_baseline_splice_only_auprc_lift": round(
            float(ctrl_prior_splice_only.details["auprc_lift_over_prevalence"]), 6
        ),
    }

    # Evaluate frozen Popperian falsification criteria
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
                claim_id="c05_01_cluster_splice3bp_enrichment",
                claim_type=ClaimType.CORRELATIONAL,
                statement=(
                    "Across held-out Pfam-paralog-disjoint validation clusters containing both "
                    "DNA-right/Protein-blind and Both-right pathogenic ClinVar missense variants, "
                    "DNA-right/Protein-blind variants show a strongly elevated within-cluster rate "
                    "of canonical internal <=3 bp exon-intron splice boundary proximity."
                ),
                metric_key="val_cluster_mean_splice3bp_enrichment",
                reported_value=float(metrics["val_cluster_mean_splice3bp_enrichment"]),
                tolerance=1e-6,
                supporting_artifact="metrics.json",
            ),
            ClaimRecord(
                claim_id="c05_02_donor1bp_odds_ratio",
                claim_type=ClaimType.CORRELATIONAL,
                statement=(
                    "On held-out validation pathogenic missense variants, canonical 5' splice "
                    "donor <=1 bp proximity exhibits a large odds ratio in DNA-right/Protein-blind "
                    "relative to Both-right variants."
                ),
                metric_key="val_donor1bp_odds_ratio",
                reported_value=float(metrics["val_donor1bp_odds_ratio"]),
                tolerance=1e-6,
                supporting_artifact="metrics.json",
            ),
            ClaimRecord(
                claim_id="c05_03_composition_null_r2_lift",
                claim_type=ClaimType.CORRELATIONAL,
                statement=(
                    "Internal exon-intron splice-boundary geometry adds positive incremental R^2 "
                    "predicting continuous DNA-minus-Protein disagreement on held-out pathogenic "
                    "missense variants beyond AA identity, BLOSUM62, Grantham distance, nucleotide "
                    "transition/GC delta, exon length, and leave-one-out gene pathogenic prevalence."
                ),
                metric_key="composition_null_r2_lift",
                reported_value=float(metrics["composition_null_r2_lift"]),
                tolerance=1e-6,
                supporting_artifact="metrics.json",
            ),
            ClaimRecord(
                claim_id="c05_04_strict_donor0bp_minus1G",
                claim_type=ClaimType.CORRELATIONAL,
                statement=(
                    "Among strict DNA-right / all-4-unsupervised-protein-blind pathogenic missense "
                    "variants located exactly at the 0 bp internal 5' splice donor boundary, the "
                    "overwhelming majority disrupt the canonical coding-strand -1G donor nucleotide."
                ),
                metric_key="val_strict_donor0bp_minus1G_fraction",
                reported_value=float(metrics["val_strict_donor0bp_minus1G_fraction"]),
                tolerance=1e-6,
                supporting_artifact="metrics.json",
            ),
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
                summary=c.rationale,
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
    parser = argparse.ArgumentParser(description="Run cs05_dna_vs_protein_exonic_splicing.")
    parser.add_argument("--out", type=Path, default=Path(__file__).resolve().parent)
    parser.add_argument("--seed", type=int, default=202604)
    parser.add_argument(
        "--write-governance",
        action="store_true",
        help="Write evidence_bundle.yaml, claims.yaml, and rejected_hypotheses.yaml (if falsified).",
    )
    args = parser.parse_args()
    metrics = run_cs05(args.out, args.seed, args.write_governance)
    print(json.dumps(metrics, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
