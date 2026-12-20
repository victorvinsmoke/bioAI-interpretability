"""Pure core-dependency statistical helpers (stdlib + NumPy + SciPy + bioai_interp only).

Designed so every `case_studies/<id>/run_experiment.py` executes cleanly and
deterministically in both `cpu-minimal` (`--extras dev`) and `cpu-scientific`
environments with zero `pandas`, `scikit-learn`, or GPU dependency.
"""

from __future__ import annotations

import csv
import gzip
import json
from collections import defaultdict
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import numpy as np
import yaml
from scipy import stats

from bioai_interp.contracts import (
    ArtifactDigest,
    ClaimRecord,
    ClaimScope,
    ClaimSheet,
    ControlResult,
    ControlType,
    DataSourceRecord,
    EvidenceBundle,
    IndependentValidationRecord,
)
from bioai_interp.controls import (
    compare_to_random_weights,
    composition_confounder_null,
    evaluate_prior_baseline,
    make_rng,
    verify_homology_disjoint_split,
)
from bioai_interp.protocol import compute_file_sha256, verify_protocol_integrity

AA_ALPHABET = "ARNDCQEGHILKMFPSTWYV"
AA_TO_IDX = {aa: i for i, aa in enumerate(AA_ALPHABET)}


def read_table_rows(path: Path) -> list[dict[str, str]]:
    """Read a plain .csv or .csv.gz file into a list of row dicts using stdlib only."""
    if path.suffix == ".gz":
        with gzip.open(path, "rt", encoding="utf-8", newline="") as fh:
            return list(csv.DictReader(fh))
    with path.open("r", encoding="utf-8", newline="") as fh:
        return list(csv.DictReader(fh))


def safe_float(val: str | None) -> float:
    if val is None or val == "" or val.lower() in {"nan", "none", "null"}:
        return float("nan")
    try:
        return float(val)
    except ValueError:
        return float("nan")


def safe_int(val: str | None, default: int = 0) -> int:
    f = safe_float(val)
    return int(round(f)) if np.isfinite(f) else default


def cluster_bootstrap_ci(
    cluster_values: Sequence[float] | np.ndarray,
    *,
    n_boot: int = 2000,
    seed: int = 0,
    ci: float = 0.95,
) -> tuple[float, float]:
    """Nonparametric bootstrap CI resampling independent homology clusters."""
    vals = np.asarray(cluster_values, dtype=np.float64)
    vals = vals[np.isfinite(vals)]
    if vals.size < 2:
        m = float(vals[0]) if vals.size == 1 else 0.0
        return m, m
    rng = make_rng(seed)
    idx = rng.integers(0, vals.size, size=(n_boot, vals.size))
    means = np.mean(vals[idx], axis=1)
    alpha = (1.0 - ci) / 2.0
    return float(np.quantile(means, alpha)), float(np.quantile(means, 1.0 - alpha))


def cluster_sign_flip_permutation(
    cluster_values: Sequence[float] | np.ndarray,
    *,
    n_permutations: int = 4000,
    seed: int = 0,
    alternative: str = "greater",
    alpha: float = 0.05,
    metric_name: str = "cluster_paired_delta",
) -> ControlResult:
    """Exact Monte Carlo cluster-level sign-flip test (zero pseudoreplication)."""
    vals = np.asarray(cluster_values, dtype=np.float64)
    vals = vals[np.isfinite(vals)]
    if vals.size == 0:
        raise ValueError("cluster_values must contain at least one finite value.")

    observed = float(np.mean(vals))
    rng = make_rng(seed)
    signs = rng.choice(np.array([-1.0, 1.0]), size=(n_permutations, vals.size))
    null_means = np.mean(signs * vals[None, :], axis=1)
    null_mean = float(np.mean(null_means))

    if alternative == "greater":
        extreme = int(np.sum(null_means >= observed))
    elif alternative == "less":
        extreme = int(np.sum(null_means <= observed))
    else:
        extreme = int(np.sum(np.abs(null_means - null_mean) >= abs(observed - null_mean)))

    p_value = float((1 + extreme) / (n_permutations + 1))
    ci_lo, ci_hi = cluster_bootstrap_ci(vals, n_boot=2000, seed=seed + 17)
    return ControlResult(
        control_type=ControlType.LABEL_SHUFFLE,
        passed=p_value < alpha,
        metric_name=metric_name,
        observed_value=observed,
        null_value=null_mean,
        p_value=p_value,
        details={
            "n_clusters": int(vals.size),
            "n_permutations": int(n_permutations),
            "alternative": alternative,
            "alpha": float(alpha),
            "ci95_low": ci_lo,
            "ci95_high": ci_hi,
            "frac_positive_clusters": float(np.mean(vals > 0.0)),
            "median_cluster_delta": float(np.median(vals)),
        },
    )


def _rsa_bin_index(rsa: float, edges: Sequence[float]) -> int:
    for idx in range(len(edges) - 1):
        if edges[idx] <= rsa < edges[idx + 1]:
            return idx
    return len(edges) - 2


def rsa_matched_cluster_contrasts(
    rows: Sequence[Mapping[str, Any]],
    *,
    flag_fn: Any,
    value_key: str,
    rsa_edges: Sequence[float] = (0.0, 0.05, 0.20, 0.50, 1.01),
    min_pos_sites: int = 2,
    min_ctrl_sites: int = 5,
) -> dict[str, dict[str, float]]:
    """Compute RSA-stratified within-assay paired differences collapsed to homology clusters."""
    by_assay: dict[tuple[str, str], list[Mapping[str, Any]]] = defaultdict(list)
    for r in rows:
        val = r.get(value_key, float("nan"))
        rsa = r.get("af2_rsa", float("nan"))
        if np.isfinite(val) and np.isfinite(rsa):
            by_assay[(str(r["homology_cluster"]), str(r["DMS_id"]))].append(r)

    by_cluster: dict[str, list[tuple[float, float, float, int]]] = defaultdict(list)
    for (cid, _dms_id), grp in sorted(by_assay.items()):
        pos_bins: dict[int, list[float]] = defaultdict(list)
        ctrl_bins: dict[int, list[float]] = defaultdict(list)
        n_pos = 0
        n_ctrl = 0
        for r in grp:
            b = _rsa_bin_index(float(r["af2_rsa"]), rsa_edges)
            if flag_fn(r):
                pos_bins[b].append(float(r[value_key]))
                n_pos += 1
            else:
                ctrl_bins[b].append(float(r[value_key]))
                n_ctrl += 1
        if n_pos < min_pos_sites or n_ctrl < min_ctrl_sites:
            continue
        diffs, pmeans, cmeans, weights = [], [], [], []
        for b, pvals in sorted(pos_bins.items()):
            cvals = ctrl_bins.get(b, [])
            if len(pvals) >= 1 and len(cvals) >= 2:
                pm = float(np.mean(pvals))
                cm = float(np.mean(cvals))
                diffs.append(pm - cm)
                pmeans.append(pm)
                cmeans.append(cm)
                weights.append(len(pvals))
        if not diffs:
            continue
        w = np.asarray(weights, dtype=np.float64)
        wsum = float(np.sum(w))
        by_cluster[cid].append(
            (
                float(np.sum(np.asarray(diffs) * w) / wsum),
                float(np.sum(np.asarray(pmeans) * w) / wsum),
                float(np.sum(np.asarray(cmeans) * w) / wsum),
                int(wsum),
            )
        )

    out: dict[str, dict[str, float]] = {}
    for cid in sorted(by_cluster.keys()):
        entries = by_cluster[cid]
        out[cid] = {
            "delta": float(np.mean([e[0] for e in entries])),
            "pos_mean": float(np.mean([e[1] for e in entries])),
            "ctrl_mean": float(np.mean([e[2] for e in entries])),
            "n_assays": float(len(entries)),
            "n_pos_matched": float(sum(e[3] for e in entries)),
        }
    return out


def compute_untrained_random_weight_scores(
    rows: list[dict[str, Any]],
    *,
    seed: int = 0,
    hidden_dim: int = 32,
) -> np.ndarray:
    """Deterministic untrained random-weight sequence-vs-3D-geometry baseline scorer.

    Applies untrained random MLPs to real WT AA + sequence position vs. real AF2 3D geometry
    (RSA, pLDDT, WCN, CN10, C-alpha XYZ) and computes assay-wise rank-normal absolute error
    advantage `|z_rand_struct - z_dms| - |z_rand_seq - z_dms|`.
    """
    rng = make_rng(seed)
    W_seq1 = rng.normal(0.0, 1.0 / np.sqrt(23.0), size=(23, hidden_dim))
    w_seq2 = rng.normal(0.0, 1.0 / np.sqrt(hidden_dim), size=(hidden_dim,))
    W_str1 = rng.normal(0.0, 1.0 / np.sqrt(7.0), size=(7, hidden_dim))
    w_str2 = rng.normal(0.0, 1.0 / np.sqrt(hidden_dim), size=(hidden_dim,))

    by_dms: dict[str, list[int]] = defaultdict(list)
    for idx, r in enumerate(rows):
        by_dms[str(r["DMS_id"])].append(idx)

    out = np.full(len(rows), np.nan, dtype=np.float64)
    for dms_id in sorted(by_dms.keys()):
        indices = by_dms[dms_id]
        n = len(indices)
        if n < 5:
            continue
        X_seq = np.zeros((n, 23), dtype=np.float64)
        X_str = np.zeros((n, 7), dtype=np.float64)
        z_dms = np.zeros(n, dtype=np.float64)
        for k, row_idx in enumerate(indices):
            r = rows[row_idx]
            aa = str(r.get("wt_aa", ""))
            j = AA_TO_IDX.get(aa)
            if j is not None:
                X_seq[k, j] = 1.0
            seq_len = max(float(r.get("seq_len", 100.0)), 1.0)
            rel_pos = float(r.get("pos1", 1.0)) / seq_len
            X_seq[k, 20] = rel_pos
            X_seq[k, 21] = np.sin(2.0 * np.pi * rel_pos)
            X_seq[k, 22] = np.cos(2.0 * np.pi * rel_pos)

            rsa = float(r.get("af2_rsa", 0.3))
            plddt = float(r.get("af2_plddt", 80.0))
            wcn = float(r.get("af2_wcn", 5.0))
            cn10 = float(r.get("af2_cn10", 15.0))
            cx = float(r.get("af2_ca_x", 0.0))
            cy = float(r.get("af2_ca_y", 0.0))
            cz = float(r.get("af2_ca_z", 0.0))
            X_str[k] = [
                rsa if np.isfinite(rsa) else 0.3,
                (plddt if np.isfinite(plddt) else 80.0) / 100.0,
                (wcn if np.isfinite(wcn) else 5.0) / 10.0,
                (cn10 if np.isfinite(cn10) else 15.0) / 20.0,
                cx if np.isfinite(cx) else 0.0,
                cy if np.isfinite(cy) else 0.0,
                cz if np.isfinite(cz) else 0.0,
            ]
            zd = float(r.get("z_dms", 0.0))
            z_dms[k] = zd if np.isfinite(zd) else 0.0

        # Normalize per-protein 3D coords
        for col in (4, 5, 6):
            mu = float(np.mean(X_str[:, col]))
            sd = float(np.std(X_str[:, col])) + 1e-6
            X_str[:, col] = (X_str[:, col] - mu) / sd

        raw_seq = np.maximum(0.0, X_seq @ W_seq1) @ w_seq2
        raw_str = np.maximum(0.0, X_str @ W_str1) @ w_str2
        z_rseq = stats.norm.ppf(stats.rankdata(raw_seq, method="average") / (n + 1.0))
        z_rstr = stats.norm.ppf(stats.rankdata(raw_str, method="average") / (n + 1.0))
        adv = np.abs(z_rstr - z_dms) - np.abs(z_rseq - z_dms)
        for k, row_idx in enumerate(indices):
            out[row_idx] = adv[k]
    return out


def build_protein_confounder_matrix_rows(rows: Sequence[Mapping[str, Any]]) -> np.ndarray:
    """Build standardized biophysical & sequence-composition confounder matrix from row dicts."""
    n = len(rows)
    stypes = ("Activity", "Binding", "Expression", "OrganismalFitness", "Stability")
    taxa = ("Human", "Prokaryote", "Eukaryote", "Virus")
    X = np.zeros((n, 20 + len(stypes) + len(taxa) + 8), dtype=np.float64)
    for i, r in enumerate(rows):
        j = AA_TO_IDX.get(str(r.get("wt_aa", "")))
        if j is not None:
            X[i, j] = 1.0
        st = str(r.get("coarse_selection_type", ""))
        for k, s in enumerate(stypes):
            if st == s:
                X[i, 20 + k] = 1.0
        tx = str(r.get("taxon", ""))
        for k, t in enumerate(taxa):
            if tx == t:
                X[i, 25 + k] = 1.0
        rsa = float(r.get("af2_rsa", 0.3))
        plddt = float(r.get("af2_plddt", 80.0))
        wcn = float(r.get("af2_wcn", 5.0))
        cn10 = float(r.get("af2_cn10", 15.0))
        blos = float(r.get("blosum62", 0.0))
        dhyd = float(r.get("delta_hydro", 0.0))
        slen = max(float(r.get("seq_len", 100.0)), 1.0)
        neff = float(r.get("MSA_Neff_L", 0.0))
        X[i, 29:] = [
            rsa if np.isfinite(rsa) else 0.3,
            (plddt if np.isfinite(plddt) else 80.0) / 100.0,
            wcn if np.isfinite(wcn) else 5.0,
            cn10 if np.isfinite(cn10) else 15.0,
            blos if np.isfinite(blos) else 0.0,
            dhyd if np.isfinite(dhyd) else 0.0,
            np.log1p(slen),
            np.log1p(neff if (np.isfinite(neff) and neff >= 0.0) else 0.0),
        ]
    return X


def ridge_linear_probs(
    X_train: np.ndarray,
    y_train: np.ndarray,
    X_eval: np.ndarray,
    *,
    ridge_alpha: float = 10.0,
) -> np.ndarray:
    """Deterministic closed-form ridge probability estimator clipped to [0.001, 0.999]."""
    mu = np.mean(X_train, axis=0, keepdims=True)
    sd = np.std(X_train, axis=0, keepdims=True)
    sd = np.where(sd < 1e-8, 1.0, sd)
    Xtr = (X_train - mu) / sd
    Xev = (X_eval - mu) / sd
    ytr = np.asarray(y_train, dtype=np.float64).ravel()
    y_mean = float(np.mean(ytr))
    u, s, vt = np.linalg.svd(Xtr, full_matrices=False)
    w = vt.T @ ((s / (s**2 + float(ridge_alpha))) * (u.T @ (ytr - y_mean)))
    return np.clip((Xev @ w) + y_mean, 0.001, 0.999)


def roc_auc_numpy(y_true: np.ndarray, y_score: np.ndarray) -> float:
    """Exact rank-based AUROC in pure NumPy/SciPy (no scikit-learn required)."""
    yt = np.asarray(y_true, dtype=np.int64).ravel()
    ys = np.asarray(y_score, dtype=np.float64).ravel()
    mask = np.isfinite(ys)
    yt, ys = yt[mask], ys[mask]
    n_pos = int(np.sum(yt == 1))
    n_neg = int(np.sum(yt == 0))
    if n_pos == 0 or n_neg == 0:
        return 0.5
    ranks = stats.rankdata(ys, method="average")
    sum_pos_ranks = float(np.sum(ranks[yt == 1]))
    return float((sum_pos_ranks - (n_pos * (n_pos + 1) / 2.0)) / (n_pos * n_neg))


def run_five_controls(
    *,
    X_repr_train: np.ndarray,
    X_comp_train: np.ndarray,
    y_cont_train: np.ndarray,
    y_bin_train: np.ndarray,
    X_repr_eval: np.ndarray,
    X_comp_eval: np.ndarray,
    y_cont_eval: np.ndarray,
    y_bin_eval: np.ndarray,
    train_clusters: Sequence[str],
    eval_clusters: Sequence[str],
    trained_cluster_vals: np.ndarray,
    untrained_cluster_vals: np.ndarray,
    seed: int,
    primary_metric_name: str,
    alternative: str = "greater",
    min_r2_lift: float = 0.005,
    min_brier_skill: float = 0.005,
    min_mcc: float = 0.05,
    ridge_alpha: float = 20.0,
) -> list[ControlResult]:
    """Execute all 5 mandatory baseline controls required by protocol/PROTOCOL.md."""
    ctrl_hom = verify_homology_disjoint_split(
        {"exploration": list(train_clusters), "validation": list(eval_clusters)}
    )
    ctrl_rw = compare_to_random_weights(
        trained_cluster_vals,
        untrained_cluster_vals,
        alpha=0.05,
        min_lift=0.0,
        seed=seed + 101,
        metric_name=primary_metric_name,
    )
    ctrl_ls = cluster_sign_flip_permutation(
        trained_cluster_vals,
        n_permutations=4000,
        seed=seed + 202,
        alternative=alternative,
        alpha=0.05,
        metric_name=primary_metric_name,
    )

    c_mu = np.mean(X_comp_train, axis=0, keepdims=True)
    c_sd = np.where(np.std(X_comp_train, axis=0, keepdims=True) < 1e-8, 1.0, np.std(X_comp_train, axis=0, keepdims=True))
    r_mu = np.mean(X_repr_train, axis=0, keepdims=True)
    r_sd = np.where(np.std(X_repr_train, axis=0, keepdims=True) < 1e-8, 1.0, np.std(X_repr_train, axis=0, keepdims=True))

    C_tr = (X_comp_train - c_mu) / c_sd
    C_ev = (X_comp_eval - c_mu) / c_sd
    R_tr = (X_repr_train - r_mu) / r_sd
    R_ev = (X_repr_eval - r_mu) / r_sd

    ctrl_comp = composition_confounder_null(
        R_tr,
        C_tr,
        y_cont_train,
        R_ev,
        C_ev,
        y_cont_eval,
        ridge_alpha=ridge_alpha,
        n_permutations=500,
        min_r2_lift=min_r2_lift,
        alpha=0.05,
        seed=seed + 303,
    )

    y_prob = ridge_linear_probs(
        np.hstack([C_tr, R_tr]),
        y_bin_train,
        np.hstack([C_ev, R_ev]),
        ridge_alpha=ridge_alpha,
    )
    thresh = float(np.clip(np.mean(y_bin_train), 0.15, 0.85))
    ctrl_prior = evaluate_prior_baseline(
        y_bin_eval,
        y_prob,
        threshold=thresh,
        min_brier_skill=min_brier_skill,
        min_mcc=min_mcc,
    )
    return [ctrl_hom, ctrl_rw, ctrl_ls, ctrl_comp, ctrl_prior]


def write_case_outputs(
    *,
    out_dir: Path,
    case_study_id: str,
    hypothesis_id: str,
    seed: int,
    metrics: dict[str, Any],
    controls: list[ControlResult],
    data_provenance: list[DataSourceRecord],
    claims: list[ClaimRecord],
    reproduce_command: list[str],
    extra_artifacts: list[Path] | None = None,
    independent_validation: IndependentValidationRecord | None = None,
    write_governance_files: bool = True,
) -> None:
    """Persist metrics.json and (when running in case_dir) evidence_bundle.yaml + claims.yaml."""
    out_dir.mkdir(parents=True, exist_ok=True)
    metrics_path = out_dir / "metrics.json"
    metrics_path.write_text(json.dumps(metrics, indent=2, sort_keys=True) + "\n", encoding="utf-8")

    if not write_governance_files:
        return

    proto = verify_protocol_integrity()
    assert proto.valid and proto.protocol_version and proto.actual_sha256, proto.message

    artifact_paths = [metrics_path] + list(extra_artifacts or [])
    digests = [
        ArtifactDigest(
            path=str(p.resolve().relative_to(out_dir.resolve())),
            sha256=compute_file_sha256(p),
        )
        for p in artifact_paths
    ]

    bundle = EvidenceBundle(
        case_study_id=case_study_id,
        hypothesis_id=hypothesis_id,
        protocol_version=proto.protocol_version,
        protocol_sha256=proto.actual_sha256,
        seed=seed,
        claim_scope=ClaimScope.BIOLOGICAL_INFERENCE,
        reproduce_command=reproduce_command,
        metrics_file="metrics.json",
        artifacts=digests,
        controls=controls,
        data_provenance=data_provenance,
        independent_validation=independent_validation or IndependentValidationRecord(performed=False),
    )
    (out_dir / "evidence_bundle.yaml").write_text(
        yaml.safe_dump(bundle.model_dump(mode="json"), sort_keys=False), encoding="utf-8"
    )
    claim_sheet = ClaimSheet(
        case_study_id=case_study_id,
        hypothesis_id=hypothesis_id,
        claims=claims,
    )
    (out_dir / "claims.yaml").write_text(
        yaml.safe_dump(claim_sheet.model_dump(mode="json"), sort_keys=False), encoding="utf-8"
    )
