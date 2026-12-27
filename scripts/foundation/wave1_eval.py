#!/usr/bin/env python3
"""Pure-NumPy/SciPy blinded statistical evaluation engine for Wave 1 (cs20, cs21, cs22).

Runs strictly on core dependencies (`numpy`, `scipy`, `pydantic`, `PyYAML` — zero `torch`,
`scikit-learn`, or `pandas` required), consuming standardized `.npz` representation caches
produced by `scripts/foundation/extract_bioknow_representations.py` alongside the frozen
`BioKnow-Triplets v1.0.1` manifests.

Implements all five mandatory Protocol v1.0.0 null controls (`random_weights`, `label_shuffle`,
`composition_null`, `homology_split`, `prior_baseline`), Benjamini-Hochberg FDR correction,
and deterministic governance bundle generation compatible with `bioai-interp verify-case --rerun`.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import os
import re
import sys
import urllib.request
import zlib
from collections import Counter, defaultdict
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

# Prevent OpenBLAS multi-thread spin contention on small probe SVDs during standalone/rerun execution.
for _blas_var in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_blas_var, "1")

import numpy as np  # noqa: E402
import yaml  # noqa: E402
from scipy import optimize, special, stats  # noqa: E402

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

from common import (  # noqa: E402
    AA20,
    DEFAULT_SEED,
    KYTE_DOOLITTLE,
    sha256_file,
    write_json_atomic,
)

from bioai_interp.contracts import (  # noqa: E402
    ArtifactDigest,
    ClaimRecord,
    ClaimScope,
    ClaimSheet,
    ClaimType,
    ControlResult,
    ControlType,
    DataSourceRecord,
    EvidenceBundle,
    HypothesisContract,
    IndependentValidationRecord,
    RejectedHypothesesRegistry,
    RejectedHypothesisEntry,
    load_yaml_model,
)
from bioai_interp.controls import (  # noqa: E402
    benjamini_hochberg_fdr,
    compare_to_random_weights,
    composition_confounder_null,
    evaluate_prior_baseline,
    make_rng,
    verify_homology_disjoint_split,
)
from bioai_interp.protocol import find_repo_root, verify_protocol_integrity  # noqa: E402

# ---------------------------------------------------------------------------
# Audited Wave 1 Constants (BioKnow-Triplets v1.0.1)
# ---------------------------------------------------------------------------

CASE_DIRS: dict[str, str] = {
    "cs20": "case_studies/cs20_bioknow_five_level_abstraction",
    "cs21": "case_studies/cs21_bioknow_nise_catalytic_invariance",
    "cs22": "case_studies/cs22_bioknow_denovo_physics_vs_evolution",
}

MODEL_MODALITIES: dict[str, str] = {
    "esm2_t6_8m": "protein",
    "ankh_base": "protein",
    "nt_v2_50m": "dna",
    "hyenadna_tiny_1k": "dna",
    "proteinmpnn_v48_020": "structure_3d",
}

# Exact 12 Clean-Keep textbook NISE EC-4 classes (all in validation)
BLOCK_B_CLEAN_KEEP_EC4: tuple[str, ...] = (
    "2.7.1.11",
    "3.1.11.3",
    "3.2.1.14",
    "3.2.1.4",
    "3.2.1.73",
    "3.2.1.8",
    "3.5.2.6",
    "4.2.1.1",
    "4.2.1.10",
    "4.2.99.18",
    "5.2.1.8",
    "5.3.1.6",
)

BLOCK_B_AKR_SDR_EXPLORATION_EC4: tuple[str, ...] = (
    "1.1.1.2",
    "1.1.1.51",
    "1.1.1.53",
    "1.1.1.270",
    "1.1.1.300",
)

BLOCK_B_STRICT_PRIMARY_EC_EXCLUDE: tuple[str, ...] = ("1.5.1.3", "1.1.1.51")

BLOCK_B_PURGED_FALSE_POSITIVE_EC4: tuple[str, ...] = (
    "1.8.4.8",
    "2.7.1.69",
    "2.7.8.7",
    "3.1.21.4",
    "3.2.2.3",
    "3.5.1.2",
    "3.5.5.8",
    "4.2.1.84",
    "4.2.3.3",
    "4.3.2.10",
)

BLOCK_C_PRE_AI_CUTOFF_DATE: str = "2022-06-01"
_ISO_DATE_RE = re.compile(r"^\d{4}-\d{2}-\d{2}$")
BLOCK_C_AI_DESIGN_REGEX = re.compile(
    r"(?<![A-Za-z0-9])("
    r"proteinmpnn|ligandmpnn|mpnn|rfdiffusion|rf_diffusion|hallucinat[A-Za-z]*|"
    r"alphafold|af[23]|esmfold|esm-?if[A-Za-z0-9]*|esm[23]|bindcraft|inpainting|"
    r"trrosetta|rosettafold|chroma|evodiff|progen|frameflow|foldflow|"
    r"deep\s+learning|neural\s+network|diffusion\s+model|ai-?designed|machine\s+learning"
    r")\d*(?![A-Za-z])",
    flags=re.IGNORECASE,
)
BLOCK_C_PHYSICS_EXPLICIT_REGEX = re.compile(
    r"\b(rosetta|foldit|physics-?based|ab\s+initio|energy\s+function)\b",
    flags=re.IGNORECASE,
)

RIDGE_ALPHAS: tuple[float, ...] = (1e-2, 1e-1, 1.0, 1e1, 1e2, 1e3, 1e4)


# ---------------------------------------------------------------------------
# Deterministic Helper Primitives
# ---------------------------------------------------------------------------


def derive_seed(base_seed: int, tag: str) -> int:
    """Derive a cross-process deterministic 32-bit seed using CRC32 (never salted hash())."""
    return (int(base_seed) + zlib.crc32(tag.encode("utf-8"))) & 0xFFFFFFFF


def deterministic_k_matched_indices(
    non_active_indices: list[int],
    k: int,
    protein_id: str,
    seed: int = DEFAULT_SEED,
) -> list[int]:
    """Deterministically sample up to `k` disjoint non-active residue indices (matches extractor)."""
    if k <= 0 or not non_active_indices:
        return []
    if len(non_active_indices) <= k:
        return list(non_active_indices)
    sub_seed = (int(seed) ^ zlib.crc32(protein_id.encode("utf-8"))) & 0xFFFFFFFF
    rng = np.random.default_rng(sub_seed)
    chosen = rng.choice(len(non_active_indices), size=k, replace=False)
    return [non_active_indices[int(i)] for i in sorted(chosen)]


def canonical_fold_pair_key(cath_t_a: str, cath_t_b: str) -> tuple[str, str]:
    """Canonical unordered (CATH-T_i, CATH-T_j) key for unique fold-pair weighting."""
    a, b = str(cath_t_a).strip(), str(cath_t_b).strip()
    return (a, b) if a <= b else (b, a)


def compute_hierarchical_fold_pair_weights(pairs: list[dict[str, Any]]) -> np.ndarray:
    """Assign hierarchical weights so every unique (CATH-T_i, CATH-T_j) sums to identical mass.

    For pair `p = (i, j)` in EC `e_p` with fold-pair `f_p`:
      w_p = 1 / (|ECs(f_p)| * count(e_p, f_p))
    Normalized to sum to 1.0 across all pairs (eliminates 5x AKR<->SDR inflation).
    """
    if not pairs:
        return np.zeros(0, dtype=np.float64)
    ecs_by_fp: dict[tuple[str, str], set[str]] = defaultdict(set)
    cnt_by_ec_fp: Counter[tuple[str, tuple[str, str]]] = Counter()
    keys: list[tuple[str, tuple[str, str]]] = []
    for p in pairs:
        fp = canonical_fold_pair_key(p["cath_t_a"], p["cath_t_b"])
        ec = str(p["ec_number"])
        ecs_by_fp[fp].add(ec)
        cnt_by_ec_fp[(ec, fp)] += 1
        keys.append((ec, fp))
    raw = np.array(
        [1.0 / (len(ecs_by_fp[fp]) * cnt_by_ec_fp[(ec, fp)]) for ec, fp in keys],
        dtype=np.float64,
    )
    return raw / float(np.sum(raw))


def classify_block_c_design_era(
    pdb_id: str,
    rcsb_graphql_map: dict[str, dict[str, Any]] | None,
) -> tuple[str, dict[str, Any]]:
    """Zero-fabrication Block C anti-circularity stratification from RCSB GraphQL metadata."""
    ent = (rcsb_graphql_map or {}).get(str(pdb_id).upper()) or {}
    deposit_date = str((ent.get("rcsb_accession_info") or {}).get("deposit_date") or "")[:10]
    title = str((ent.get("struct") or {}).get("title") or "")
    kw_obj = ent.get("struct_keywords") or {}
    keywords = f"{kw_obj.get('pdbx_keywords') or ''} {kw_obj.get('text') or ''}".strip()
    text_blob = f"{title} {keywords}"

    has_ai_token = bool(BLOCK_C_AI_DESIGN_REGEX.search(text_blob))
    has_physics_token = bool(BLOCK_C_PHYSICS_EXPLICIT_REGEX.search(text_blob)) and not has_ai_token
    meta = {
        "deposit_date": deposit_date,
        "has_ai_design_token": has_ai_token,
        "has_physics_explicit_token": has_physics_token,
    }
    if not ent or not _ISO_DATE_RE.match(deposit_date):
        return "unstratified", meta
    if has_ai_token:
        return "ai_design_explicit", meta
    if deposit_date < BLOCK_C_PRE_AI_CUTOFF_DATE:
        return "pre_ai_physics_era", meta
    return "post_2022_method_unverified", meta


BLOCK_C_ERA_SNAPSHOT_NAME = "block_c_rcsb_era_metadata.json"


def extract_compact_block_c_era_map(
    pdb_ids: list[str],
    rcsb_graphql_map: dict[str, dict[str, Any]],
) -> dict[str, dict[str, Any]]:
    """Extract a minimal deterministic RCSB era snapshot for Block C PDB IDs only."""
    compact: dict[str, dict[str, Any]] = {}
    for pid in sorted({str(p).upper() for p in pdb_ids if p}):
        ent = rcsb_graphql_map.get(pid)
        if not isinstance(ent, dict):
            continue
        acc = ent.get("rcsb_accession_info") or {}
        st = ent.get("struct") or {}
        kw = ent.get("struct_keywords") or {}
        compact[pid] = {
            "rcsb_accession_info": {"deposit_date": str(acc.get("deposit_date") or "")[:10]},
            "struct": {"title": str(st.get("title") or "")},
            "struct_keywords": {
                "pdbx_keywords": str(kw.get("pdbx_keywords") or ""),
                "text": str(kw.get("text") or ""),
            },
        }
    return compact


def fetch_block_c_rcsb_era_metadata(
    pdb_ids: list[str],
    *,
    timeout: float = 30.0,
) -> dict[str, dict[str, Any]]:
    """Fetch public CC0 deposit_date/title/keywords for Block C PDB IDs via RCSB GraphQL (stdlib-only)."""
    unique_ids = sorted({str(p).upper() for p in pdb_ids if p})
    if not unique_ids:
        return {}
    query = (
        "query($ids:[String!]!) { entries(entry_ids:$ids) { "
        "rcsb_id rcsb_accession_info { deposit_date } "
        "struct { title } struct_keywords { pdbx_keywords text } } }"
    )
    payload = json.dumps({"query": query, "variables": {"ids": unique_ids}}).encode("utf-8")
    req = urllib.request.Request(
        "https://data.rcsb.org/graphql",
        data=payload,
        headers={"Content-Type": "application/json", "User-Agent": "bioAI-interpretability/wave1"},
        method="POST",
    )
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        raw = json.loads(resp.read().decode("utf-8"))
    entries = (raw.get("data") or {}).get("entries") or []
    by_id = {str(e.get("rcsb_id") or "").upper(): e for e in entries if isinstance(e, dict) and e.get("rcsb_id")}
    return extract_compact_block_c_era_map(unique_ids, by_id)


def compute_gc3_content(cds_dna: str, protein_len: int) -> float:
    """Compute third-codon-position GC fraction strictly over coding codons (excluding stop)."""
    cds = cds_dna.strip().upper()
    if len(cds) < 3 * protein_len or protein_len <= 0:
        return float("nan")
    gc3 = sum(1 for k in range(protein_len) if cds[3 * k + 2] in {"G", "C"})
    return float(gc3 / protein_len)


def build_protein_composition_matrix(
    rows: list[dict[str, str]],
    *,
    include_gc: bool = False,
) -> np.ndarray:
    """Build deterministic composition_null matrix (26 cols protein-only, or 27 cols with GC)."""
    n = len(rows)
    n_cols = 27 if include_gc else 26
    X = np.zeros((n, n_cols), dtype=np.float64)
    for i, r in enumerate(rows):
        seq = r["protein_seq"].strip().upper()
        L = max(1, len(seq))
        for j, aa in enumerate(AA20):
            X[i, j] = seq.count(aa) / L
        X[i, 20] = math.log(float(L))
        X[i, 21] = float(r["mw_da"])
        X[i, 22] = float(r["gravy"])
        X[i, 23] = float(r["aromatic_frac"])
        X[i, 24] = float(r["charged_frac"])
        X[i, 25] = float(r["net_charge_ph74"])
        if include_gc:
            X[i, 26] = float(r["gc_content"]) if r.get("gc_content") else 0.0
    return X


def build_subset_aa_composition(seq: str, indices0: list[int]) -> np.ndarray:
    """Build non-leaky 23-col AA composition & biophysics vector for a residue subset (NO count col)."""
    sub = [seq[i] for i in indices0 if 0 <= i < len(seq)]
    n = max(1, len(sub))
    vec = np.zeros(23, dtype=np.float64)
    for j, aa in enumerate(AA20):
        vec[j] = sum(1 for c in sub if c == aa) / n
    vec[20] = sum(KYTE_DOOLITTLE.get(c, 0.0) for c in sub) / n
    vec[21] = sum(1 for c in sub if c in {"F", "W", "Y"}) / n
    vec[22] = sum(1 for c in sub if c in {"K", "R", "D", "E", "H"}) / n
    return vec


# ---------------------------------------------------------------------------
# Pure-NumPy / SciPy Leak-Free Scalers, Grouped CV & Convex Linear Probes
# ---------------------------------------------------------------------------


def fit_standardizer(X_train: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Fit mean and std strictly on training split with zero-variance guard."""
    mean = np.mean(X_train, axis=0, keepdims=True)
    std = np.std(X_train, axis=0, keepdims=True)
    std = np.where(std > 1e-8, std, 1.0)
    return mean, std


def apply_standardizer(X: np.ndarray, mean: np.ndarray, std: np.ndarray) -> np.ndarray:
    return (X - mean) / std


def make_grouped_kfold_indices(groups: list[str], n_folds: int = 5) -> np.ndarray:
    """Deterministic homology-grouped k-fold assignment balancing group sizes."""
    by_group: dict[str, list[int]] = defaultdict(list)
    for idx, g in enumerate(groups):
        by_group[str(g)].append(idx)
    ordered_groups = sorted(by_group.keys(), key=lambda g: (-len(by_group[g]), g))
    k = min(n_folds, max(2, len(ordered_groups)))
    fold_sizes = [0] * k
    fold_ids = np.zeros(len(groups), dtype=np.int32)
    for g in ordered_groups:
        target_f = int(np.argmin(fold_sizes))
        for idx in by_group[g]:
            fold_ids[idx] = target_f
        fold_sizes[target_f] += len(by_group[g])
    return fold_ids


def r2_score(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    yt = np.asarray(y_true, dtype=np.float64).ravel()
    yp = np.asarray(y_pred, dtype=np.float64).ravel()
    ss_tot = float(np.sum((yt - np.mean(yt)) ** 2))
    if ss_tot <= 1e-12:
        return 0.0
    return float(1.0 - float(np.sum((yt - yp) ** 2)) / ss_tot)


def auroc_score(y_true: np.ndarray, y_score: np.ndarray) -> float:
    """Exact midrank Mann-Whitney AUROC in pure SciPy/NumPy."""
    yt = np.asarray(y_true, dtype=np.int64).ravel()
    ys = np.asarray(y_score, dtype=np.float64).ravel()
    n_pos = int(np.sum(yt == 1))
    n_neg = int(np.sum(yt == 0))
    if n_pos == 0 or n_neg == 0:
        return 0.5
    ranks = stats.rankdata(ys)
    pos_rank_sum = float(np.sum(ranks[yt == 1]))
    return float((pos_rank_sum - n_pos * (n_pos + 1) / 2.0) / (n_pos * n_neg))


def macro_f1_score(y_true: np.ndarray, y_pred: np.ndarray, n_classes: int) -> float:
    yt = np.asarray(y_true, dtype=np.int64).ravel()
    yp = np.asarray(y_pred, dtype=np.int64).ravel()
    f1s: list[float] = []
    for c in range(n_classes):
        tp = float(np.sum((yt == c) & (yp == c)))
        fp = float(np.sum((yt != c) & (yp == c)))
        fn = float(np.sum((yt == c) & (yp != c)))
        denom = 2.0 * tp + fp + fn
        f1s.append((2.0 * tp / denom) if denom > 0.0 else 0.0)
    return float(np.mean(f1s)) if f1s else 0.0


def multiclass_brier_skill(
    y_true: np.ndarray,
    probs: np.ndarray,
    train_priors: np.ndarray,
) -> float:
    yt = np.asarray(y_true, dtype=np.int64).ravel()
    k = probs.shape[1]
    onehot = np.eye(k, dtype=np.float64)[yt]
    brier = float(np.mean(np.sum((probs - onehot) ** 2, axis=1)))
    prior_brier = float(np.mean(np.sum((train_priors[None, :] - onehot) ** 2, axis=1)))
    return float(1.0 - brier / prior_brier) if prior_brier > 1e-12 else 0.0


def svd_ridge_fit_predict(
    X_train: np.ndarray,
    y_train: np.ndarray,
    X_eval: np.ndarray,
    groups_train: list[str],
    *,
    alphas: tuple[float, ...] = RIDGE_ALPHAS,
) -> tuple[np.ndarray, float, float]:
    """Homology-grouped CV SVD ridge regression returning (y_pred_eval, best_alpha, cv_r2)."""
    X_tr = np.asarray(X_train, dtype=np.float64)
    y_tr = np.asarray(y_train, dtype=np.float64).ravel()
    X_ev = np.asarray(X_eval, dtype=np.float64)

    fold_ids = make_grouped_kfold_indices(groups_train, n_folds=5)
    unique_folds = sorted(set(int(f) for f in fold_ids))
    oof_preds = {a: np.zeros_like(y_tr) for a in alphas}

    for f in unique_folds:
        val_m = fold_ids == f
        tr_m = ~val_m
        if not np.any(tr_m) or not np.any(val_m):
            continue
        mu, sd = fit_standardizer(X_tr[tr_m])
        X_f_tr = apply_standardizer(X_tr[tr_m], mu, sd)
        X_f_va = apply_standardizer(X_tr[val_m], mu, sd)
        y_mean = float(np.mean(y_tr[tr_m]))
        yc = y_tr[tr_m] - y_mean
        u, s, vt = np.linalg.svd(X_f_tr, full_matrices=False)
        uty = u.T @ yc
        for a in alphas:
            w = vt.T @ ((s / (s * s + a)) * uty)
            oof_preds[a][val_m] = (X_f_va @ w) + y_mean

    best_alpha = min(alphas, key=lambda a: float(np.mean((y_tr - oof_preds[a]) ** 2)))
    cv_r2 = r2_score(y_tr, oof_preds[best_alpha])

    mu_full, sd_full = fit_standardizer(X_tr)
    X_tr_s = apply_standardizer(X_tr, mu_full, sd_full)
    X_ev_s = apply_standardizer(X_ev, mu_full, sd_full)
    y_mean_full = float(np.mean(y_tr))
    u, s, vt = np.linalg.svd(X_tr_s, full_matrices=False)
    w_full = vt.T @ ((s / (s * s + best_alpha)) * (u.T @ (y_tr - y_mean_full)))
    y_pred_eval = (X_ev_s @ w_full) + y_mean_full
    return y_pred_eval, float(best_alpha), float(cv_r2)


def run_block_regularized_composition_null(
    repr_exp: np.ndarray,
    comp_exp: np.ndarray,
    y_exp: np.ndarray,
    repr_val: np.ndarray,
    comp_val: np.ndarray,
    y_val: np.ndarray,
    groups_exp: list[str],
    *,
    n_permutations: int = 500,
    min_r2_lift: float = 0.05,
    seed: int = DEFAULT_SEED,
) -> ControlResult:
    """Standardize + block-rescale `[comp, repr]` before calling `controls.composition_confounder_null`."""
    _, alpha_c, _ = svd_ridge_fit_predict(comp_exp, y_exp, comp_val, groups_exp)
    _, alpha_r, _ = svd_ridge_fit_predict(repr_exp, y_exp, repr_val, groups_exp)

    mu_c, sd_c = fit_standardizer(comp_exp)
    mu_r, sd_r = fit_standardizer(repr_exp)
    c_tr = apply_standardizer(comp_exp, mu_c, sd_c) / math.sqrt(alpha_c)
    c_va = apply_standardizer(comp_val, mu_c, sd_c) / math.sqrt(alpha_c)
    r_tr = apply_standardizer(repr_exp, mu_r, sd_r) / math.sqrt(alpha_r)
    r_va = apply_standardizer(repr_val, mu_r, sd_r) / math.sqrt(alpha_r)

    return composition_confounder_null(
        r_tr,
        c_tr,
        y_exp,
        r_va,
        c_va,
        y_val,
        ridge_alpha=1.0,
        n_permutations=n_permutations,
        min_r2_lift=min_r2_lift,
        seed=seed,
    )


def _fit_binary_logistic_svd(
    X_std: np.ndarray,
    y: np.ndarray,
    l2_alpha: float,
    *,
    svd_cache: tuple[np.ndarray, np.ndarray, np.ndarray] | None = None,
) -> tuple[np.ndarray, float]:
    """Exact unweighted L2 binary logistic regression solved in compact SVD coordinates."""
    n = X_std.shape[0]
    u, s, vt = svd_cache if svd_cache is not None else np.linalg.svd(X_std, full_matrices=False)
    Z = u * s[None, :]
    r = Z.shape[1]

    def _loss_and_grad(params: np.ndarray) -> tuple[float, np.ndarray]:
        w = params[:r]
        b = params[r]
        logits = Z @ w + b
        loss = float(np.mean(np.logaddexp(0.0, logits) - y * logits) + 0.5 * (l2_alpha / n) * np.dot(w, w))
        probs = special.expit(logits)
        diff = (probs - y) / n
        grad_w = Z.T @ diff + (l2_alpha / n) * w
        grad_b = float(np.sum(diff))
        return loss, np.concatenate([grad_w, [grad_b]])

    init = np.zeros(r + 1, dtype=np.float64)
    res = optimize.minimize(_loss_and_grad, init, method="L-BFGS-B", jac=True)
    w_orig = vt.T @ res.x[:r]
    return w_orig, float(res.x[r])


def binary_logistic_fit_predict(
    X_train: np.ndarray,
    y_train: np.ndarray,
    X_eval: np.ndarray,
    groups_train: list[str],
    *,
    alphas: tuple[float, ...] = RIDGE_ALPHAS,
) -> tuple[np.ndarray, float, float]:
    """Homology-grouped CV binary L2 logistic regression returning (probs_eval, best_alpha, cv_auroc)."""
    X_tr = np.asarray(X_train, dtype=np.float64)
    y_tr = np.asarray(y_train, dtype=np.float64).ravel()
    X_ev = np.asarray(X_eval, dtype=np.float64)

    fold_ids = make_grouped_kfold_indices(groups_train, n_folds=5)
    unique_folds = sorted(set(int(f) for f in fold_ids))
    oof_probs = {a: np.full_like(y_tr, 0.5) for a in alphas}

    for f in unique_folds:
        val_m = fold_ids == f
        tr_m = ~val_m
        if len(set(y_tr[tr_m].tolist())) < 2 or not np.any(val_m):
            continue
        mu, sd = fit_standardizer(X_tr[tr_m])
        X_f_tr = apply_standardizer(X_tr[tr_m], mu, sd)
        X_f_va = apply_standardizer(X_tr[val_m], mu, sd)
        fold_svd = np.linalg.svd(X_f_tr, full_matrices=False)
        for a in alphas:
            w, b = _fit_binary_logistic_svd(X_f_tr, y_tr[tr_m], a, svd_cache=fold_svd)
            oof_probs[a][val_m] = special.expit(X_f_va @ w + b)

    def _logloss(p: np.ndarray) -> float:
        pc = np.clip(p, 1e-7, 1.0 - 1e-7)
        return float(-np.mean(y_tr * np.log(pc) + (1.0 - y_tr) * np.log(1.0 - pc)))

    best_alpha = min(alphas, key=lambda a: _logloss(oof_probs[a]))
    cv_auroc = auroc_score(y_tr.astype(np.int64), oof_probs[best_alpha])

    mu_full, sd_full = fit_standardizer(X_tr)
    X_tr_s = apply_standardizer(X_tr, mu_full, sd_full)
    X_ev_s = apply_standardizer(X_ev, mu_full, sd_full)
    w_full, b_full = _fit_binary_logistic_svd(X_tr_s, y_tr, best_alpha)
    probs_eval = np.clip(special.expit(X_ev_s @ w_full + b_full), 1e-7, 1.0 - 1e-7)
    return probs_eval, float(best_alpha), float(cv_auroc)


def _fit_multinomial_softmax_svd(
    X_std: np.ndarray,
    y: np.ndarray,
    n_classes: int,
    l2_alpha: float,
    *,
    svd_cache: tuple[np.ndarray, np.ndarray, np.ndarray] | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Exact unweighted L2 multinomial softmax regression in SVD coordinates."""
    n = X_std.shape[0]
    u, s, vt = svd_cache if svd_cache is not None else np.linalg.svd(X_std, full_matrices=False)
    Z = u * s[None, :]
    r = Z.shape[1]
    Y_oh = np.eye(n_classes, dtype=np.float64)[y]

    def _loss_and_grad(params: np.ndarray) -> tuple[float, np.ndarray]:
        W = params[: r * n_classes].reshape(r, n_classes)
        b = params[r * n_classes :]
        logits = Z @ W + b[None, :]
        lse = special.logsumexp(logits, axis=1, keepdims=True)
        log_p = logits - lse
        probs = np.exp(log_p)
        loss = float(
            -np.mean(np.sum(Y_oh * log_p, axis=1))
            + 0.5 * (l2_alpha / n) * float(np.sum(W * W))
            + 1e-8 * float(np.sum(b * b))
        )
        diff = (probs - Y_oh) / n
        grad_W = Z.T @ diff + (l2_alpha / n) * W
        grad_b = np.sum(diff, axis=0) + 2e-8 * b
        return loss, np.concatenate([grad_W.ravel(), grad_b])

    init = np.zeros(r * n_classes + n_classes, dtype=np.float64)
    res = optimize.minimize(_loss_and_grad, init, method="L-BFGS-B", jac=True)
    W_orig = vt.T @ res.x[: r * n_classes].reshape(r, n_classes)
    b_orig = res.x[r * n_classes :]
    return W_orig, b_orig


def multinomial_fit_predict(
    X_train: np.ndarray,
    y_train: np.ndarray,
    X_eval: np.ndarray,
    groups_train: list[str],
    n_classes: int,
    *,
    alphas: tuple[float, ...] = RIDGE_ALPHAS,
) -> tuple[np.ndarray, float, float]:
    """Homology-grouped CV multinomial softmax returning (probs_eval, best_alpha, cv_macro_f1)."""
    X_tr = np.asarray(X_train, dtype=np.float64)
    y_tr = np.asarray(y_train, dtype=np.int64).ravel()
    X_ev = np.asarray(X_eval, dtype=np.float64)

    fold_ids = make_grouped_kfold_indices(groups_train, n_folds=5)
    unique_folds = sorted(set(int(f) for f in fold_ids))
    oof_probs = {a: np.full((len(y_tr), n_classes), 1.0 / n_classes) for a in alphas}

    for f in unique_folds:
        val_m = fold_ids == f
        tr_m = ~val_m
        if len(set(y_tr[tr_m].tolist())) < 2 or not np.any(val_m):
            continue
        mu, sd = fit_standardizer(X_tr[tr_m])
        X_f_tr = apply_standardizer(X_tr[tr_m], mu, sd)
        X_f_va = apply_standardizer(X_tr[val_m], mu, sd)
        fold_svd = np.linalg.svd(X_f_tr, full_matrices=False)
        for a in alphas:
            W, b = _fit_multinomial_softmax_svd(
                X_f_tr, y_tr[tr_m], n_classes, a, svd_cache=fold_svd
            )
            logits = X_f_va @ W + b[None, :]
            oof_probs[a][val_m] = special.softmax(logits, axis=1)

    def _ce(probs: np.ndarray) -> float:
        pc = np.clip(probs[np.arange(len(y_tr)), y_tr], 1e-7, 1.0)
        return float(-np.mean(np.log(pc)))

    best_alpha = min(alphas, key=lambda a: _ce(oof_probs[a]))
    cv_f1 = macro_f1_score(y_tr, np.argmax(oof_probs[best_alpha], axis=1), n_classes)

    mu_full, sd_full = fit_standardizer(X_tr)
    W_full, b_full = _fit_multinomial_softmax_svd(
        apply_standardizer(X_tr, mu_full, sd_full), y_tr, n_classes, best_alpha
    )
    probs_eval = special.softmax(apply_standardizer(X_ev, mu_full, sd_full) @ W_full + b_full[None, :], axis=1)
    return probs_eval, float(best_alpha), float(cv_f1)


def paired_sign_flip_p(values: np.ndarray, *, n_flips: int = 2000, seed: int = DEFAULT_SEED) -> float:
    """Exact Monte Carlo one-sided paired sign-flip test `p = (1 + count) / (B + 1)` for mean > 0."""
    v = np.asarray(values, dtype=np.float64).ravel()
    if v.size == 0 or np.allclose(v, 0.0):
        return 1.0
    obs = float(np.mean(v))
    rng = make_rng(seed)
    signs = rng.choice(np.array([-1.0, 1.0]), size=(n_flips, v.size))
    null_means = np.mean(signs * v[None, :], axis=1)
    return float((1 + int(np.sum(null_means >= obs))) / (n_flips + 1))


def safe_spearman_rho(x: np.ndarray, y: np.ndarray) -> float:
    """Spearman rank correlation returning 0.0 instead of NaN on constant arrays."""
    xa = np.asarray(x, dtype=np.float64).ravel()
    ya = np.asarray(y, dtype=np.float64).ravel()
    if xa.size < 2 or np.std(xa) < 1e-12 or np.std(ya) < 1e-12:
        return 0.0
    res = stats.spearmanr(xa, ya)
    val = float(res.statistic)
    return val if math.isfinite(val) else 0.0


# ---------------------------------------------------------------------------
# Cache Loader
# ---------------------------------------------------------------------------


def load_representation_cache(
    cache_dir: Path,
    expected_protein_ids: list[str],
    models: list[str] | None = None,
) -> dict[str, dict[str, dict[str, Any]]]:
    """Load `{model_key}__{condition}.npz` caches and assert exact row alignment."""
    target_models = models or list(MODEL_MODALITIES.keys())
    loaded: dict[str, dict[str, dict[str, Any]]] = {}
    exp_arr = np.asarray(expected_protein_ids, dtype=str)

    for mk in target_models:
        cond_map: dict[str, dict[str, Any]] = {}
        for cond in ("pretrained", "random_weights"):
            fp = cache_dir / f"{mk}__{cond}.npz"
            if not fp.is_file():
                continue
            with np.load(fp, allow_pickle=False) as z:
                pids = np.asarray(z["protein_ids"], dtype=str)
                if pids.shape != exp_arr.shape or not np.array_equal(pids, exp_arr):
                    raise ValueError(f"protein_ids order mismatch in {fp.name}.")
                cond_map[cond] = {
                    "path": fp,
                    "sha256": sha256_file(fp),
                    "layer_indices": np.asarray(z["layer_indices"], dtype=np.int32),
                    "layer_depths": np.asarray(z["layer_depths"], dtype=np.float32),
                    "layer_names": [str(x) for x in z["layer_names"]],
                    "chain_mean": np.asarray(z["chain_mean"], dtype=np.float64),
                    "active_site_mean": np.asarray(z["active_site_mean"], dtype=np.float64),
                    "non_active_mean": np.asarray(z["non_active_mean"], dtype=np.float64),
                    "non_active_k_matched_mean": (
                        np.asarray(z["non_active_k_matched_mean"], dtype=np.float64)
                        if "non_active_k_matched_mean" in z
                        else None
                    ),
                    "valid_mask": np.asarray(z["valid_mask"], dtype=bool),
                    "active_site_valid_mask": np.asarray(z["active_site_valid_mask"], dtype=bool),
                    "truncated_mask": np.asarray(z["truncated_mask"], dtype=bool),
                    "metadata": json.loads(str(z["metadata_json"])),
                }
        if "pretrained" in cond_map and "random_weights" in cond_map:
            loaded[mk] = cond_map
    if not loaded:
        raise FileNotFoundError(
            f"No paired (pretrained, random_weights) `.npz` caches found under {cache_dir}."
        )
    return loaded


# ---------------------------------------------------------------------------
# Case Study Evaluators (cs20, cs21, cs22)
# ---------------------------------------------------------------------------


def evaluate_cs20(
    rows: list[dict[str, str]],
    cache: dict[str, dict[str, dict[str, Any]]],
    *,
    seed: int = DEFAULT_SEED,
    n_permutations: int = 500,
) -> tuple[dict[str, Any], list[ControlResult]]:
    """Evaluate cs20: 5-level biological abstraction hierarchy on Block A (natural_triplets)."""
    a_idx = [i for i, r in enumerate(rows) if r["block"] == "natural_triplets"]
    exp_idx = [i for i in a_idx if rows[i]["split"] == "exploration"]
    val_idx = [i for i in a_idx if rows[i]["split"] == "validation"]
    exp_rows = [rows[i] for i in exp_idx]
    val_rows = [rows[i] for i in val_idx]
    exp_groups = [r["homology_cluster_id"] for r in exp_rows]

    # Mandatory homology_split verification
    hom_ctrl = verify_homology_disjoint_split(
        {
            "exploration": sorted({h for r in exp_rows for h in r["cath_all_h"].split(";") if h}),
            "validation": sorted({h for r in val_rows for h in r["cath_all_h"].split(";") if h}),
        }
    )

    # Non-circular composition_null matrices (NO gc_content in L1!)
    C_l1_exp = build_protein_composition_matrix(exp_rows, include_gc=False)
    C_l1_val = build_protein_composition_matrix(val_rows, include_gc=False)
    C_prot_exp = build_protein_composition_matrix(exp_rows, include_gc=True)
    C_prot_val = build_protein_composition_matrix(val_rows, include_gc=True)

    # Targets
    y_l1_gc_exp = np.array([float(r["gc_content"]) for r in exp_rows], dtype=np.float64)
    y_l1_gc_val = np.array([float(r["gc_content"]) for r in val_rows], dtype=np.float64)
    y_l1_gc3_exp = np.array(
        [compute_gc3_content(r["cds_dna"], int(r["length"])) for r in exp_rows], dtype=np.float64
    )
    y_l1_gc3_val = np.array(
        [compute_gc3_content(r["cds_dna"], int(r["length"])) for r in val_rows], dtype=np.float64
    )
    y_l2_exp = {t: np.array([float(r[t]) for r in exp_rows], dtype=np.float64) for t in ("helix_frac", "sheet_frac", "mean_rsa")}
    y_l2_val = {t: np.array([float(r[t]) for r in val_rows], dtype=np.float64) for t in ("helix_frac", "sheet_frac", "mean_rsa")}

    # L3 CATH-C restricted to {'1','2','3'} (exclude singleton cath_c='4')
    l3_c_exp_m = np.array([r["cath_c"] in {"1", "2", "3"} for r in exp_rows], dtype=bool)
    l3_c_val_m = np.array([r["cath_c"] in {"1", "2", "3"} for r in val_rows], dtype=bool)
    y_l3_c_exp = np.array([int(r["cath_c"]) - 1 for r, m in zip(exp_rows, l3_c_exp_m, strict=False) if m], dtype=np.int64)
    y_l3_c_val = np.array([int(r["cath_c"]) - 1 for r, m in zip(val_rows, l3_c_val_m, strict=False) if m], dtype=np.int64)
    y_l3_rco_exp = np.array([float(r["relative_contact_order"]) for r in exp_rows], dtype=np.float64)
    y_l3_rco_val = np.array([float(r["relative_contact_order"]) for r in val_rows], dtype=np.float64)
    y_l3_lrc_exp = np.array([float(r["long_range_contact_density"]) for r in exp_rows], dtype=np.float64)
    y_l3_lrc_val = np.array([float(r["long_range_contact_density"]) for r in val_rows], dtype=np.float64)

    # L5 enzyme binary + EC class with n_exp >= 5
    y_l5_enz_exp = np.array([1 if r["is_enzyme"] == "True" else 0 for r in exp_rows], dtype=np.int64)
    y_l5_enz_val = np.array([1 if r["is_enzyme"] == "True" else 0 for r in val_rows], dtype=np.int64)
    ec_exp_cnt = Counter(r["ec_class"] for r in exp_rows if r["is_enzyme"] == "True" and r["ec_class"])
    ec_val_cnt = Counter(r["ec_class"] for r in val_rows if r["is_enzyme"] == "True" and r["ec_class"])
    valid_ec_classes = sorted(c for c, cnt in ec_exp_cnt.items() if cnt >= 5 and ec_val_cnt.get(c, 0) >= 1)
    ec_to_idx = {c: idx for idx, c in enumerate(valid_ec_classes)}

    # Composition-only baselines for each level
    comp_l1_r2 = 0.5 * (
        r2_score(y_l1_gc_val, svd_ridge_fit_predict(C_l1_exp, y_l1_gc_exp, C_l1_val, exp_groups)[0])
        + r2_score(y_l1_gc3_val, svd_ridge_fit_predict(C_l1_exp, y_l1_gc3_exp, C_l1_val, exp_groups)[0])
    )
    comp_l2_r2 = float(
        np.mean([
            r2_score(y_l2_val[t], svd_ridge_fit_predict(C_prot_exp, y_l2_exp[t], C_prot_val, exp_groups)[0])
            for t in ("helix_frac", "sheet_frac", "mean_rsa")
        ])
    )
    comp_l3_c_p, _, _ = multinomial_fit_predict(
        C_prot_exp[l3_c_exp_m], y_l3_c_exp, C_prot_val[l3_c_val_m],
        [g for g, m in zip(exp_groups, l3_c_exp_m, strict=False) if m], n_classes=3,
    )
    comp_l3_score = 0.5 * (
        macro_f1_score(y_l3_c_val, np.argmax(comp_l3_c_p, axis=1), 3)
        + 0.5 * (
            r2_score(y_l3_rco_val, svd_ridge_fit_predict(C_prot_exp, y_l3_rco_exp, C_prot_val, exp_groups)[0])
            + r2_score(y_l3_lrc_val, svd_ridge_fit_predict(C_prot_exp, y_l3_lrc_exp, C_prot_val, exp_groups)[0])
        )
    )
    comp_l5_enz_p, _, _ = binary_logistic_fit_predict(C_prot_exp, y_l5_enz_exp, C_prot_val, exp_groups)
    comp_l5_enz_auroc = auroc_score(y_l5_enz_val, comp_l5_enz_p)
    if len(valid_ec_classes) >= 2:
        ec_e_m_c = np.array([r["is_enzyme"] == "True" and r["ec_class"] in ec_to_idx for r in exp_rows], dtype=bool)
        ec_v_m_c = np.array([r["is_enzyme"] == "True" and r["ec_class"] in ec_to_idx for r in val_rows], dtype=bool)
        y_ec_e_c = np.array([ec_to_idx[r["ec_class"]] for r, m in zip(exp_rows, ec_e_m_c, strict=False) if m], dtype=np.int64)
        y_ec_v_c = np.array([ec_to_idx[r["ec_class"]] for r, m in zip(val_rows, ec_v_m_c, strict=False) if m], dtype=np.int64)
        comp_l5_ec_p, _, _ = multinomial_fit_predict(
            C_prot_exp[ec_e_m_c],
            y_ec_e_c,
            C_prot_val[ec_v_m_c],
            [g for g, m in zip(exp_groups, ec_e_m_c, strict=False) if m],
            n_classes=len(valid_ec_classes),
        )
        comp_l5_ec_f1 = macro_f1_score(y_ec_v_c, np.argmax(comp_l5_ec_p, axis=1), len(valid_ec_classes))
        comp_l5_score = 0.5 * (comp_l5_enz_auroc + comp_l5_ec_f1)
    else:
        comp_l5_score = comp_l5_enz_auroc

    # Evaluate each model x level (locking best layer strictly on exploration CV)
    results_grid: dict[str, dict[str, Any]] = {}
    shuffle_p_records: list[tuple[str, int, float]] = []
    brier_skills: dict[tuple[str, int], float] = {}

    for mk, cond_map in sorted(cache.items()):
        pre = cond_map["pretrained"]
        rnd = cond_map["random_weights"]
        n_layers = pre["chain_mean"].shape[1]
        depths = pre["layer_depths"]
        results_grid[mk] = {"modality": MODEL_MODALITIES.get(mk, "unknown"), "levels": {}}

        def _eval_level_at_layer(
            cond_obj: dict[str, Any], lvl: int, layer_i: int
        ) -> tuple[float, float, float, Any]:
            """Return (cv_score_exp, val_score, brier_skill, perm_draw_fn)."""
            X_e = cond_obj["chain_mean"][exp_idx, layer_i, :]
            X_v = cond_obj["chain_mean"][val_idx, layer_i, :]
            if lvl == 1:
                p_gc, _, cv_gc = svd_ridge_fit_predict(X_e, y_l1_gc_exp, X_v, exp_groups)
                p_gc3, _, cv_gc3 = svd_ridge_fit_predict(X_e, y_l1_gc3_exp, X_v, exp_groups)
                val_l1 = 0.5 * (r2_score(y_l1_gc_val, p_gc) + r2_score(y_l1_gc3_val, p_gc3))

                def _draw_l1(rng: np.random.Generator, _pgc: np.ndarray = p_gc, _pgc3: np.ndarray = p_gc3) -> float:
                    perm = rng.permutation(len(y_l1_gc_val))
                    return 0.5 * (r2_score(y_l1_gc_val[perm], _pgc) + r2_score(y_l1_gc3_val[perm], _pgc3))

                return 0.5 * (cv_gc + cv_gc3), val_l1, 0.0, _draw_l1
            if lvl == 2:
                cvs, vals = [], []
                preds_l2: dict[str, np.ndarray] = {}
                for t in ("helix_frac", "sheet_frac", "mean_rsa"):
                    p_t, _, cv_t = svd_ridge_fit_predict(X_e, y_l2_exp[t], X_v, exp_groups)
                    cvs.append(cv_t)
                    vals.append(r2_score(y_l2_val[t], p_t))
                    preds_l2[t] = p_t

                def _draw_l2(rng: np.random.Generator, _pr: dict[str, np.ndarray] = preds_l2) -> float:
                    perm = rng.permutation(len(val_rows))
                    return float(np.mean([r2_score(y_l2_val[t][perm], _pr[t]) for t in ("helix_frac", "sheet_frac", "mean_rsa")]))

                return float(np.mean(cvs)), float(np.mean(vals)), 0.0, _draw_l2
            if lvl == 3:
                probs, _, cv_c = multinomial_fit_predict(
                    X_e[l3_c_exp_m], y_l3_c_exp, X_v[l3_c_val_m],
                    [g for g, m in zip(exp_groups, l3_c_exp_m, strict=False) if m], n_classes=3,
                )
                pred_c_cls = np.argmax(probs, axis=1)
                f1_c = macro_f1_score(y_l3_c_val, pred_c_cls, 3)
                priors = np.bincount(y_l3_c_exp, minlength=3).astype(np.float64)
                priors /= float(np.sum(priors))
                bss_c = multiclass_brier_skill(y_l3_c_val, probs, priors)
                p_rco, _, cv_rco = svd_ridge_fit_predict(X_e, y_l3_rco_exp, X_v, exp_groups)
                p_lrc, _, cv_lrc = svd_ridge_fit_predict(X_e, y_l3_lrc_exp, X_v, exp_groups)
                cv_tot = 0.5 * (cv_c + 0.5 * (cv_rco + cv_lrc))
                val_tot = 0.5 * (f1_c + 0.5 * (r2_score(y_l3_rco_val, p_rco) + r2_score(y_l3_lrc_val, p_lrc)))

                def _draw_l3(
                    rng: np.random.Generator,
                    _pc: np.ndarray = pred_c_cls,
                    _prco: np.ndarray = p_rco,
                    _plrc: np.ndarray = p_lrc,
                ) -> float:
                    perm_c = rng.permutation(len(y_l3_c_val))
                    perm_r = rng.permutation(len(y_l3_rco_val))
                    f1_n = macro_f1_score(y_l3_c_val[perm_c], _pc, 3)
                    return 0.5 * (f1_n + 0.5 * (r2_score(y_l3_rco_val[perm_r], _prco) + r2_score(y_l3_lrc_val[perm_r], _plrc)))

                return cv_tot, val_tot, bss_c, _draw_l3
            if lvl == 4:
                as_e = [i for i in exp_idx if cond_obj["active_site_valid_mask"][i]]
                as_v = [i for i in val_idx if cond_obj["active_site_valid_mask"][i]]
                if len(as_e) < 6 or len(as_v) < 6:
                    return 0.5, 0.5, 0.0, lambda _rng: 0.5

                non_source = (
                    cond_obj["non_active_k_matched_mean"]
                    if cond_obj.get("non_active_k_matched_mean") is not None
                    else cond_obj["non_active_mean"]
                )

                def _paired_l4(idxs: list[int]) -> tuple[np.ndarray, np.ndarray, list[str]]:
                    act_m = cond_obj["active_site_mean"][idxs, layer_i, :]
                    non_m = non_source[idxs, layer_i, :]
                    act_m = act_m / np.maximum(np.linalg.norm(act_m, axis=1, keepdims=True), 1e-8)
                    non_m = non_m / np.maximum(np.linalg.norm(non_m, axis=1, keepdims=True), 1e-8)
                    X_p = np.vstack([act_m, non_m])
                    y_p = np.concatenate([np.ones(len(idxs), dtype=np.int64), np.zeros(len(idxs), dtype=np.int64)])
                    g_p = [rows[i]["homology_cluster_id"] for i in idxs] * 2
                    return X_p, y_p, g_p

                X4_e, y4_e, g4_e = _paired_l4(as_e)
                X4_v, y4_v, _ = _paired_l4(as_v)
                p4_v, _, cv4 = binary_logistic_fit_predict(X4_e, y4_e, X4_v, g4_e)
                pb4 = evaluate_prior_baseline(y4_v, p4_v)
                m_v = len(as_v)

                def _draw_l4(rng: np.random.Generator, _p4: np.ndarray = p4_v, _m: int = m_v) -> float:
                    flips = rng.integers(0, 2, size=_m, dtype=np.int64)
                    y_null = np.concatenate([1 - flips, flips])
                    return auroc_score(y_null, _p4)

                return cv4, auroc_score(y4_v, p4_v), float(pb4.observed_value), _draw_l4
            # lvl == 5
            p_enz, _, cv_enz = binary_logistic_fit_predict(X_e, y_l5_enz_exp, X_v, exp_groups)
            pb_enz = evaluate_prior_baseline(y_l5_enz_val, p_enz)
            auroc_enz = auroc_score(y_l5_enz_val, p_enz)
            if len(valid_ec_classes) >= 2:
                ec_e_m = np.array([r["is_enzyme"] == "True" and r["ec_class"] in ec_to_idx for r in exp_rows], dtype=bool)
                ec_v_m = np.array([r["is_enzyme"] == "True" and r["ec_class"] in ec_to_idx for r in val_rows], dtype=bool)
                y_ec_e = np.array([ec_to_idx[r["ec_class"]] for r, m in zip(exp_rows, ec_e_m, strict=False) if m], dtype=np.int64)
                y_ec_v = np.array([ec_to_idx[r["ec_class"]] for r, m in zip(val_rows, ec_v_m, strict=False) if m], dtype=np.int64)
                p_ec, _, cv_ec = multinomial_fit_predict(
                    X_e[ec_e_m], y_ec_e, X_v[ec_v_m],
                    [g for g, m in zip(exp_groups, ec_e_m, strict=False) if m],
                    n_classes=len(valid_ec_classes),
                )
                pred_ec_cls = np.argmax(p_ec, axis=1)
                n_ec_cls = len(valid_ec_classes)
                f1_ec = macro_f1_score(y_ec_v, pred_ec_cls, n_ec_cls)

                def _draw_l5(
                    rng: np.random.Generator,
                    _penz: np.ndarray = p_enz,
                    _yec: np.ndarray = y_ec_v,
                    _pec: np.ndarray = pred_ec_cls,
                    _nec: int = n_ec_cls,
                ) -> float:
                    perm_e = rng.permutation(len(y_l5_enz_val))
                    perm_c = rng.permutation(len(_yec))
                    return 0.5 * (auroc_score(y_l5_enz_val[perm_e], _penz) + macro_f1_score(_yec[perm_c], _pec, _nec))

                return 0.5 * (cv_enz + cv_ec), 0.5 * (auroc_enz + f1_ec), float(pb_enz.observed_value), _draw_l5

            def _draw_l5_bin(rng: np.random.Generator, _penz: np.ndarray = p_enz) -> float:
                perm_e = rng.permutation(len(y_l5_enz_val))
                return auroc_score(y_l5_enz_val[perm_e], _penz)

            return cv_enz, auroc_enz, float(pb_enz.observed_value), _draw_l5_bin

        # Compute k-matched L4 subset AA composition null strictly on this model's active_site_valid_mask
        as_e_m = [i for i in exp_idx if pre["active_site_valid_mask"][i]]
        as_v_m = [i for i in val_idx if pre["active_site_valid_mask"][i]]
        if len(as_e_m) >= 6 and len(as_v_m) >= 6:
            def _l4_comp(idxs: list[int]) -> tuple[np.ndarray, np.ndarray, list[str]]:
                feats, ys, gs = [], [], []
                for idx in idxs:
                    seq = rows[idx]["protein_seq"].strip().upper()
                    L = len(seq)
                    act0 = [int(p) - 1 for p in rows[idx]["active_site_positions"].split(";") if p.strip() and 1 <= int(p) <= L]
                    act_set = set(act0)
                    non0_all = [p0 for p0 in range(L) if p0 not in act_set]
                    non0 = deterministic_k_matched_indices(non0_all, len(act0), rows[idx]["protein_id"], seed=seed)
                    feats.append(build_subset_aa_composition(seq, act0))
                    ys.append(1)
                    gs.append(rows[idx]["homology_cluster_id"])
                    feats.append(build_subset_aa_composition(seq, non0))
                    ys.append(0)
                    gs.append(rows[idx]["homology_cluster_id"])
                return np.vstack(feats), np.array(ys, dtype=np.int64), gs

            C4_e, y4c_e, g4c_e = _l4_comp(as_e_m)
            C4_v, y4c_v, _ = _l4_comp(as_v_m)
            p4c_v, _, _ = binary_logistic_fit_predict(C4_e, y4c_e, C4_v, g4c_e)
            comp_l4_score = auroc_score(y4c_v, p4c_v)
        else:
            comp_l4_score = 0.5

        comp_by_level = {1: comp_l1_r2, 2: comp_l2_r2, 3: comp_l3_score, 4: comp_l4_score, 5: comp_l5_score}

        for lvl in (1, 2, 3, 4, 5):
            layer_cvs = []
            layer_vals = []
            layer_evals = []
            for li in range(n_layers):
                ev_li = _eval_level_at_layer(pre, lvl, li)
                layer_cvs.append(ev_li[0])
                layer_vals.append(ev_li[1])
                layer_evals.append(ev_li)
            best_li = int(np.argmax(layer_cvs))
            _, val_s, bss, draw_fn = layer_evals[best_li]
            _, rnd_s, _, _ = _eval_level_at_layer(rnd, lvl, best_li)
            perm_rng = make_rng(derive_seed(seed, f"cs20_{mk}_L{lvl}"))
            null_draws = np.array([draw_fn(perm_rng) for _ in range(n_permutations)], dtype=np.float64)
            p_val = float((1 + int(np.sum(null_draws >= val_s))) / (n_permutations + 1))
            shuffle_p_records.append((mk, lvl, p_val))
            brier_skills[(mk, lvl)] = bss
            results_grid[mk]["levels"][f"L{lvl}"] = {
                "best_layer_idx": best_li,
                "best_layer_depth": round(float(depths[best_li]), 4),
                "exp_cv_score": round(float(layer_cvs[best_li]), 6),
                "val_score": round(float(val_s), 6),
                "random_weights_score": round(float(rnd_s), 6),
                "composition_null_score": round(float(comp_by_level[lvl]), 6),
                "lift_over_composition_null": round(float(val_s - comp_by_level[lvl]), 6),
                "lift_over_random_weights": round(float(val_s - rnd_s), 6),
                "label_shuffle_p": round(p_val, 6),
                "brier_skill": round(float(bss), 6),
                "layer_exp_cv_curve": [round(float(x), 6) for x in layer_cvs],
                "layer_val_curve": [round(float(x), 6) for x in layer_vals],
            }

    # Benjamini-Hochberg FDR across entire (model x level) sweep
    q_vals, _ = benjamini_hochberg_fdr([p for _, _, p in shuffle_p_records], alpha=0.01)
    for (mk, lvl, _), q in zip(shuffle_p_records, q_vals, strict=False):
        results_grid[mk]["levels"][f"L{lvl}"]["label_shuffle_q_fdr"] = round(float(q), 6)

    # Aggregate primary-modality level metrics matching cs20 hypothesis.yaml
    # Lock best model per primary modality family STRICTLY on exploration CV (zero validation snooping).
    dna_models = [m for m in results_grid if MODEL_MODALITIES.get(m) == "dna"]
    plm_models = [m for m in results_grid if MODEL_MODALITIES.get(m) == "protein"]
    g3d_models = [m for m in results_grid if MODEL_MODALITIES.get(m) == "structure_3d"]
    all_models = list(results_grid.keys())

    level_primary_models = {
        1: dna_models or all_models,
        2: g3d_models or plm_models or all_models,
        3: g3d_models or plm_models or all_models,
        4: plm_models or all_models,
        5: plm_models or all_models,
    }
    selected_primary_models: dict[str, str] = {}
    prim_comp_lifts, prim_rand_lifts, prim_qs, prim_bss = [], [], [], []
    for lvl in (1, 2, 3, 4, 5):
        ms = level_primary_models[lvl]
        best_m = max(ms, key=lambda m: results_grid[m]["levels"][f"L{lvl}"]["exp_cv_score"])
        selected_primary_models[f"L{lvl}"] = best_m
        rec = results_grid[best_m]["levels"][f"L{lvl}"]
        prim_comp_lifts.append(rec["lift_over_composition_null"])
        prim_rand_lifts.append(rec["lift_over_random_weights"])
        prim_qs.append(rec["label_shuffle_q_fdr"])
        if lvl in (3, 4, 5):
            prim_bss.append(rec["brier_skill"])

    plm_rhos = [
        safe_spearman_rho(
            np.array([2, 3, 4, 5], dtype=np.float64),
            np.array([results_grid[m]["levels"][f"L{k}"]["best_layer_depth"] for k in (2, 3, 4, 5)]),
        )
        for m in (plm_models or all_models)
    ]

    def _mean_lvl(ms: list[str], lvls: tuple[int, ...]) -> float:
        if not ms:
            return 0.0
        return float(np.mean([results_grid[m]["levels"][f"L{k}"]["val_score"] for m in ms for k in lvls]))

    spec_terms: list[float] = []
    if dna_models and plm_models:
        spec_terms.append(_mean_lvl(dna_models, (1,)) - _mean_lvl(plm_models, (1,)))
        spec_terms.append(_mean_lvl(plm_models, (4, 5)) - _mean_lvl(dna_models, (4, 5)))
    if g3d_models and dna_models:
        spec_terms.append(_mean_lvl(g3d_models, (2, 3)) - _mean_lvl(dna_models, (2, 3)))
    spec_margin = float(np.mean(spec_terms)) if spec_terms else 0.0

    mean_comp_lift = float(np.mean(prim_comp_lifts))
    mean_rand_lift = float(np.mean(prim_rand_lifts))
    max_q_fdr = float(np.max(prim_qs))
    mean_rho = float(np.mean(plm_rhos))
    mean_bss = float(np.mean(prim_bss)) if prim_bss else 0.0

    metrics: dict[str, Any] = {
        "val_primary_modality_mean_lift_over_composition_null": round(mean_comp_lift, 6),
        "val_primary_modality_mean_lift_over_random_weights": round(mean_rand_lift, 6),
        "val_primary_modality_max_label_shuffle_q_fdr": round(max_q_fdr, 6),
        "val_plm_depth_order_spearman_rho_l2_l5": round(mean_rho, 6),
        "val_modality_specialization_margin": round(spec_margin, 6),
        "val_primary_modality_mean_brier_skill": round(mean_bss, 6),
        "n_exploration_block_a": len(exp_idx),
        "n_validation_block_a": len(val_idx),
        "selected_primary_models": selected_primary_models,
        "per_model_results": results_grid,
    }
    controls = [
        hom_ctrl,
        ControlResult(
            control_type=ControlType.COMPOSITION_NULL,
            passed=(mean_comp_lift > 0.05),
            metric_name="val_primary_modality_mean_lift_over_composition_null",
            observed_value=mean_comp_lift,
            null_value=0.0,
            details={"per_level_lifts": prim_comp_lifts},
        ),
        ControlResult(
            control_type=ControlType.RANDOM_WEIGHTS,
            passed=(mean_rand_lift > 0.05),
            metric_name="val_primary_modality_mean_lift_over_random_weights",
            observed_value=mean_rand_lift,
            null_value=0.0,
            details={"per_level_lifts": prim_rand_lifts},
        ),
        ControlResult(
            control_type=ControlType.LABEL_SHUFFLE,
            passed=(max_q_fdr < 0.01),
            metric_name="val_primary_modality_max_label_shuffle_q_fdr",
            observed_value=max_q_fdr,
            null_value=0.01,
            p_value=max_q_fdr,
            details={"n_permutations": n_permutations},
        ),
        ControlResult(
            control_type=ControlType.PRIOR_BASELINE,
            passed=(mean_bss >= 0.05),
            metric_name="val_primary_modality_mean_brier_skill",
            observed_value=mean_bss,
            null_value=0.0,
            details={"classification_levels": [3, 4, 5]},
        ),
    ]
    return metrics, controls


def _unit_normalize_rows(X: np.ndarray) -> np.ndarray:
    """Scale-invariant row L2 normalization protecting Pre-LN residual streams from norm anisotropy."""
    norms = np.maximum(np.linalg.norm(X, axis=1, keepdims=True), 1e-8)
    return X / norms


def _centered_cosine_matrix(X: np.ndarray, mu_unit: np.ndarray) -> np.ndarray:
    """Compute centered cosine similarity on unit-normalized embeddings (immune to scalar norm drift)."""
    Xu = _unit_normalize_rows(X)
    Xc = Xu - mu_unit[None, :]
    Xn = _unit_normalize_rows(Xc)
    return Xn @ Xn.T


def _ec_node_label_shuffle_p(
    rows: list[dict[str, str]],
    b_pool: list[int],
    sim_b: np.ndarray,
    observed_auroc: float,
    *,
    n_permutations: int,
    seed: int,
) -> float:
    """Exact Monte Carlo enzyme-level EC label_shuffle test (eliminates dyadic edge pseudoreplication)."""
    n_b = len(b_pool)
    if n_b < 4 or n_permutations < 1:
        return 1.0
    ec_arr = np.array([rows[i]["ec_number"] for i in b_pool], dtype=object)
    if len(set(ec_arr.tolist())) < 2:
        return 1.0
    cath_t_sets = [{t for t in rows[i]["cath_all_t"].split(";") if t} for i in b_pool]
    pdb_ids = [rows[i]["pdb_id"] for i in b_pool]
    hcomps = [rows[i]["homology_cluster_id"] for i in b_pool]
    fp_keys = [
        [canonical_fold_pair_key(rows[u]["cath_t"], rows[v]["cath_t"]) for v in b_pool]
        for u in b_pool
    ]

    # Precompute LOFO eligible mask (distinct PDB + disjoint CATH-T) and positive NISE eligible mask (+ disjoint HCOMP)
    lofo_elig = np.zeros((n_b, n_b), dtype=bool)
    pos_elig = np.zeros((n_b, n_b), dtype=bool)
    for u in range(n_b):
        for v in range(u + 1, n_b):
            if pdb_ids[u] != pdb_ids[v] and cath_t_sets[u].isdisjoint(cath_t_sets[v]):
                lofo_elig[u, v] = lofo_elig[v, u] = True
                if hcomps[u] != hcomps[v]:
                    pos_elig[u, v] = True

    rng = make_rng(seed)
    extreme = 0
    for _ in range(n_permutations):
        perm_ec = ec_arr[rng.permutation(n_b)]
        same_ec = perm_ec[:, None] == perm_ec[None, :]
        us, vs = np.where(pos_elig & same_ec)
        if us.size == 0:
            null_auc = 0.5
        else:
            ecs_by_fp: dict[tuple[str, str], set[str]] = defaultdict(set)
            cnt_by_ec_fp: Counter[tuple[str, tuple[str, str]]] = Counter()
            p_keys: list[tuple[str, tuple[str, str]]] = []
            p_aucs = np.empty(us.size, dtype=np.float64)
            for idx_p in range(us.size):
                u = int(us[idx_p])
                v = int(vs[idx_p])
                ec_str = str(perm_ec[u])
                fp = fp_keys[u][v]
                ecs_by_fp[fp].add(ec_str)
                cnt_by_ec_fp[(ec_str, fp)] += 1
                p_keys.append((ec_str, fp))

                s_uv = float(sim_b[u, v])
                side_aucs = []
                for q, partner in ((u, v), (v, u)):
                    neg_m = lofo_elig[q] & (~same_ec[q])
                    neg_m[partner] = False
                    if np.any(neg_m):
                        neg_s = sim_b[q, neg_m]
                        side_aucs.append(float(np.mean((s_uv > neg_s) + 0.5 * (s_uv == neg_s))))
                p_aucs[idx_p] = 0.5 * (side_aucs[0] + side_aucs[1]) if len(side_aucs) == 2 else (
                    side_aucs[0] if side_aucs else 0.5
                )
            raw_w = np.array(
                [1.0 / (len(ecs_by_fp[fp]) * cnt_by_ec_fp[(ec_s, fp)]) for ec_s, fp in p_keys],
                dtype=np.float64,
            )
            null_auc = float(np.sum((raw_w / float(np.sum(raw_w))) * p_aucs))
        if null_auc >= observed_auroc:
            extreme += 1
    return float((1 + extreme) / (n_permutations + 1))


def evaluate_cs21(
    rows: list[dict[str, str]],
    splits_data: dict[str, Any],
    cache: dict[str, dict[str, dict[str, Any]]],
    *,
    seed: int = DEFAULT_SEED,
    n_permutations: int = 1000,
) -> tuple[dict[str, Any], list[ControlResult]]:
    """Evaluate cs21: Convergent NISE cross-topology catalytic invariance on Block B (29 EC-4)."""
    pid_to_idx = {r["protein_id"]: i for i, r in enumerate(rows)}
    b_rows = [r for r in rows if r["block"] == "convergent_nise"]
    exp_ecs = sorted({r["ec_number"] for r in b_rows if r["split"] == "exploration"})
    val_ecs = sorted({r["ec_number"] for r in b_rows if r["split"] == "validation"})
    hom_ctrl = verify_homology_disjoint_split({"exploration": exp_ecs, "validation": val_ecs})

    all_pairs = list(splits_data["convergent_nise_pairs"])
    exp_a_idx = [i for i, r in enumerate(rows) if r["block"] == "natural_triplets" and r["split"] == "exploration"]
    exp_a_act = [i for i in exp_a_idx if int(rows[i]["n_active_sites"]) > 0]

    C_prot_all = build_protein_composition_matrix(rows, include_gc=False)
    mu_c_exp, sd_c_exp = fit_standardizer(C_prot_all[exp_a_idx])
    C_std_all = apply_standardizer(C_prot_all, mu_c_exp, sd_c_exp)

    C_pocket_raw = np.zeros((len(rows), 23), dtype=np.float64)
    pocket_mask_all = np.zeros(len(rows), dtype=bool)
    for i, r in enumerate(rows):
        seq = r["protein_seq"].strip().upper()
        L = len(seq)
        act0 = [int(p) - 1 for p in r["active_site_positions"].split(";") if p.strip() and 1 <= int(p) <= L]
        if act0:
            C_pocket_raw[i] = build_subset_aa_composition(seq, act0)
            pocket_mask_all[i] = True
    mu_p_exp, sd_p_exp = fit_standardizer(C_pocket_raw[exp_a_act] if exp_a_act else C_pocket_raw)
    C_pocket_std = apply_standardizer(C_pocket_raw, mu_p_exp, sd_p_exp)
    C_joint_std = np.hstack([C_std_all, C_pocket_std])

    def _score_embeddings_on_split(
        H_all: np.ndarray,
        valid_m: np.ndarray,
        mu_center: np.ndarray,
        split_name: str,
        subset_ecs: set[str] | None = None,
    ) -> dict[str, Any]:
        pairs = [
            p for p in all_pairs
            if p["split"] == split_name
            and valid_m[pid_to_idx[p["protein_id_a"]]]
            and valid_m[pid_to_idx[p["protein_id_b"]]]
            and (subset_ecs is None or p["ec_number"] in subset_ecs)
        ]
        if not pairs:
            return {
                "auroc": 0.5,
                "cos_margin": 0.0,
                "n_pairs": 0,
                "fp_aurocs": {},
                "pair_y": [],
                "pair_s": [],
                "pair_groups": [],
                "b_pool": [],
                "sim_b": np.zeros((0, 0), dtype=np.float64),
            }
        weights = compute_hierarchical_fold_pair_weights(pairs)

        # Same-split Block B valid pool for LOFO (strictly by disjoint cath_all_t + pdb_id, NOT HCOMP!)
        b_pool = [
            i for i, r in enumerate(rows)
            if r["block"] == "convergent_nise" and r["split"] == split_name and valid_m[i]
        ]
        ab_pool = [
            i for i, r in enumerate(rows)
            if r["block"] in {"natural_triplets", "convergent_nise"} and r["split"] == split_name and valid_m[i]
        ]
        all_needed = sorted(set(b_pool) | set(ab_pool))
        loc = {g_i: k for k, g_i in enumerate(all_needed)}
        sim = _centered_cosine_matrix(H_all[all_needed], mu_center)
        b_locs = np.array([loc[i] for i in b_pool], dtype=np.int64)
        sim_b = sim[np.ix_(b_locs, b_locs)]

        cath_t_sets = {i: {t for t in rows[i]["cath_all_t"].split(";") if t} for i in all_needed}
        pair_aurocs = np.zeros(len(pairs), dtype=np.float64)
        pair_cos_pos = np.zeros(len(pairs), dtype=np.float64)
        pair_same_t_neg: list[float] = []
        pair_same_t_w: list[float] = []
        fp_scores: dict[tuple[str, str], list[tuple[float, float]]] = defaultdict(list)

        pooled_y: list[int] = []
        pooled_s: list[float] = []
        pooled_g: list[str] = []

        for p_i, p in enumerate(pairs):
            ia = pid_to_idx[p["protein_id_a"]]
            ib = pid_to_idx[p["protein_id_b"]]
            s_ab = float(sim[loc[ia], loc[ib]])
            pair_cos_pos[p_i] = s_ab

            # Symmetric LOFO-AUROC within split Block B
            aucs_side = []
            for q, partner in ((ia, ib), (ib, ia)):
                negs = [
                    k for k in b_pool
                    if k != q and k != partner
                    and rows[k]["ec_number"] != rows[q]["ec_number"]
                    and rows[k]["pdb_id"] != rows[q]["pdb_id"]
                    and cath_t_sets[q].isdisjoint(cath_t_sets[k])
                ]
                if negs:
                    neg_sims = np.array([sim[loc[q], loc[k]] for k in negs], dtype=np.float64)
                    aucs_side.append(float(np.mean((s_ab > neg_sims) + 0.5 * (s_ab == neg_sims))))
            p_auc = float(np.mean(aucs_side)) if aucs_side else 0.5
            pair_aurocs[p_i] = p_auc
            fp_key = canonical_fold_pair_key(p["cath_t_a"], p["cath_t_b"])
            fp_scores[fp_key].append((float(weights[p_i]), p_auc))

            # Matched same-CATH-T / different-EC distractors in same split (Block A U B)
            same_t_vals = []
            for q in (ia, ib):
                qt = rows[q]["cath_t"]
                d_negs = [
                    k for k in ab_pool
                    if k != q and rows[k]["cath_t"] == qt
                    and rows[k]["ec_number"] != rows[q]["ec_number"]
                    and rows[k]["pdb_id"] != rows[q]["pdb_id"]
                ]
                if d_negs:
                    same_t_vals.append(float(np.mean([sim[loc[q], loc[k]] for k in d_negs])))
            if same_t_vals:
                pair_same_t_neg.append(s_ab - float(np.mean(same_t_vals)))
                pair_same_t_w.append(float(weights[p_i]))

        # Pooled pair matrix for calibrated Brier skill score (grouped by anchor EC to avoid CV leakage)
        for u_pos, u in enumerate(b_pool):
            for v in b_pool[u_pos + 1 :]:
                if rows[u]["pdb_id"] == rows[v]["pdb_id"] or not cath_t_sets[u].isdisjoint(cath_t_sets[v]):
                    continue
                pooled_y.append(1 if rows[u]["ec_number"] == rows[v]["ec_number"] else 0)
                pooled_s.append(float(sim[loc[u], loc[v]]))
                pooled_g.append(str(rows[u]["ec_number"]))

        # Pooled same-T fallback if matched subset is empty
        if pair_same_t_neg:
            w_st = np.asarray(pair_same_t_w, dtype=np.float64)
            cos_margin = float(np.sum((w_st / np.sum(w_st)) * np.asarray(pair_same_t_neg, dtype=np.float64)))
        else:
            cos_margin = 0.0

        fp_agg = {
            f"{fp[0]}|{fp[1]}": float(sum(w * sc for w, sc in lst) / max(1e-12, sum(w for w, _ in lst)))
            for fp, lst in fp_scores.items()
        }
        return {
            "auroc": float(np.sum(weights * pair_aurocs)),
            "cos_margin": cos_margin,
            "n_pairs": len(pairs),
            "fp_aurocs": fp_agg,
            "pair_y": pooled_y,
            "pair_s": pooled_s,
            "pair_groups": pooled_g,
            "b_pool": b_pool,
            "sim_b": sim_b,
        }

    def _comp_auroc_for_mask_and_readout(vmask: np.ndarray, readout: str) -> float:
        valid_c_exp = [i for i in exp_a_idx if vmask[i]]
        mu_chain_u = (
            np.mean(_unit_normalize_rows(C_std_all[valid_c_exp]), axis=0)
            if valid_c_exp
            else np.zeros(C_std_all.shape[1])
        )
        chain_auc = _score_embeddings_on_split(C_std_all, vmask, mu_chain_u, "validation")["auroc"]
        if readout != "active_site_mean":
            return float(chain_auc)
        pmask = vmask & pocket_mask_all
        valid_p_exp = [i for i in exp_a_act if pmask[i]]
        mu_pock_u = (
            np.mean(_unit_normalize_rows(C_pocket_std[valid_p_exp]), axis=0)
            if valid_p_exp
            else np.zeros(C_pocket_std.shape[1])
        )
        mu_joint_u = (
            np.mean(_unit_normalize_rows(C_joint_std[valid_p_exp]), axis=0)
            if valid_p_exp
            else np.zeros(C_joint_std.shape[1])
        )
        pock_auc = _score_embeddings_on_split(C_pocket_std, pmask, mu_pock_u, "validation")["auroc"]
        joint_auc = _score_embeddings_on_split(C_joint_std, pmask, mu_joint_u, "validation")["auroc"]
        return float(max(chain_auc, pock_auc, joint_auc))

    all_true_mask = np.ones(len(rows), dtype=bool)
    comp_chain_full_auroc = _comp_auroc_for_mask_and_readout(all_true_mask, "chain_mean")
    comp_active_full_auroc = _comp_auroc_for_mask_and_readout(all_true_mask, "active_site_mean")

    per_model: dict[str, Any] = {}
    shuffle_ps: list[tuple[str, str, float]] = []
    best_key: tuple[str, str] | None = None
    best_exp_auroc = -1.0

    for mk, cond_map in sorted(cache.items()):
        pre = cond_map["pretrained"]
        rnd = cond_map["random_weights"]
        n_layers = pre["chain_mean"].shape[1]
        per_model[mk] = {}

        for readout in ("chain_mean", "active_site_mean"):
            vmask = pre["valid_mask"] if readout == "chain_mean" else pre["active_site_valid_mask"]
            valid_exp_a = [i for i in exp_a_idx if vmask[i]]
            if not valid_exp_a:
                continue
            comp_matched_auroc = _comp_auroc_for_mask_and_readout(vmask, readout)

            # Select best layer strictly on exploration Block B (scale-invariant unit centering)
            exp_scores = []
            for li in range(n_layers):
                H_l = pre[readout][:, li, :]
                if not np.isfinite(H_l[valid_exp_a]).all():
                    exp_scores.append(0.5)
                    continue
                mu_exp = np.mean(_unit_normalize_rows(H_l[valid_exp_a]), axis=0)
                res_e = _score_embeddings_on_split(H_l, vmask, mu_exp, "exploration")
                exp_scores.append(res_e["auroc"])
            best_li = int(np.argmax(exp_scores))
            best_exp = float(exp_scores[best_li])

            # Lock-evaluate on blind validation
            H_pre = pre[readout][:, best_li, :]
            mu_pre = np.mean(_unit_normalize_rows(H_pre[valid_exp_a]), axis=0)
            res_exp_best = _score_embeddings_on_split(H_pre, vmask, mu_pre, "exploration")
            res_val = _score_embeddings_on_split(H_pre, vmask, mu_pre, "validation")
            res_clean12 = _score_embeddings_on_split(
                H_pre, vmask, mu_pre, "validation", subset_ecs=set(BLOCK_B_CLEAN_KEEP_EC4)
            )

            H_rnd = rnd[readout][:, best_li, :]
            mu_rnd = np.mean(_unit_normalize_rows(H_rnd[valid_exp_a]), axis=0)
            res_rnd = _score_embeddings_on_split(H_rnd, vmask, mu_rnd, "validation")

            # 1D logistic calibrator fit on exploration (EC-grouped CV) -> locked Brier skill on validation
            if len(set(res_exp_best["pair_y"])) >= 2 and len(set(res_val["pair_y"])) >= 2:
                cal_probs, _, _ = binary_logistic_fit_predict(
                    np.asarray(res_exp_best["pair_s"], dtype=np.float64)[:, None],
                    np.asarray(res_exp_best["pair_y"], dtype=np.int64),
                    np.asarray(res_val["pair_s"], dtype=np.float64)[:, None],
                    res_exp_best["pair_groups"],
                )
                pb_res = evaluate_prior_baseline(res_val["pair_y"], cal_probs)
                bss = float(pb_res.observed_value)
            else:
                bss = 0.0

            # Exact Monte Carlo enzyme-level EC label_shuffle on validation Block B
            p_shuf = _ec_node_label_shuffle_p(
                rows,
                res_val["b_pool"],
                res_val["sim_b"],
                res_val["auroc"],
                n_permutations=n_permutations,
                seed=derive_seed(seed, f"cs21_{mk}_{readout}"),
            )
            shuffle_ps.append((mk, readout, p_shuf))

            # Random-weights test at independent unique fold-pair level
            shared_fps = sorted(set(res_val["fp_aurocs"]) & set(res_rnd["fp_aurocs"]))
            if shared_fps:
                rw_ctrl = compare_to_random_weights(
                    [res_val["fp_aurocs"][f] for f in shared_fps],
                    [res_rnd["fp_aurocs"][f] for f in shared_fps],
                    min_lift=0.05,
                    seed=derive_seed(seed, f"cs21_rw_{mk}_{readout}"),
                    metric_name="foldpair_auroc",
                )
                rw_p = float(rw_ctrl.p_value if rw_ctrl.p_value is not None else 1.0)
            else:
                rw_p = 1.0

            per_model[mk][readout] = {
                "best_layer_idx": best_li,
                "exp_auroc": round(best_exp, 6),
                "val_auroc": round(res_val["auroc"], 6),
                "val_cos_margin": round(res_val["cos_margin"], 6),
                "val_clean12_auroc": round(res_clean12["auroc"], 6),
                "val_clean12_cos_margin": round(res_clean12["cos_margin"], 6),
                "val_random_weights_auroc": round(res_rnd["auroc"], 6),
                "val_composition_null_auroc": round(comp_matched_auroc, 6),
                "val_lift_over_random_weights": round(res_val["auroc"] - res_rnd["auroc"], 6),
                "val_lift_over_composition_null": round(res_val["auroc"] - comp_matched_auroc, 6),
                "val_brier_skill": round(bss, 6),
                "val_random_weights_p": round(rw_p, 6),
                "val_label_shuffle_p": round(p_shuf, 6),
                "n_val_pairs": res_val["n_pairs"],
            }
            if best_exp > best_exp_auroc and res_val["n_pairs"] > 0:
                best_exp_auroc = best_exp
                best_key = (mk, readout)

    q_vals, _ = benjamini_hochberg_fdr([p for _, _, p in shuffle_ps], alpha=0.05)
    for (mk, readout, _), q in zip(shuffle_ps, q_vals, strict=False):
        per_model[mk][readout]["val_label_shuffle_q_fdr"] = round(float(q), 6)

    if best_key is None:
        raise RuntimeError("No model/readout produced valid Block B validation pairs for cs21.")
    top = per_model[best_key[0]][best_key[1]]
    top_comp_null = float(top["val_composition_null_auroc"])
    metrics: dict[str, Any] = {
        "selected_model": best_key[0],
        "selected_readout": best_key[1],
        "val_foldpair_weighted_cross_fold_auroc": top["val_auroc"],
        "val_foldpair_weighted_cos_margin_ec_minus_fold": top["val_cos_margin"],
        "val_clean12_foldpair_weighted_cross_fold_auroc": top["val_clean12_auroc"],
        "val_clean12_foldpair_weighted_cos_margin_ec_minus_fold": top["val_clean12_cos_margin"],
        "val_cross_fold_auroc_lift_over_random_weights": top["val_lift_over_random_weights"],
        "val_cross_fold_auroc_lift_over_composition_null": top["val_lift_over_composition_null"],
        "val_ec_label_shuffle_q_fdr": top["val_label_shuffle_q_fdr"],
        "val_prior_baseline_brier_skill": top["val_brier_skill"],
        "composition_null_val_auroc": round(top_comp_null, 6),
        "composition_null_chain_val_auroc": round(comp_chain_full_auroc, 6),
        "composition_null_pocket_ceiling_val_auroc": round(comp_active_full_auroc, 6),
        "per_model_results": per_model,
    }
    controls = [
        hom_ctrl,
        ControlResult(
            control_type=ControlType.RANDOM_WEIGHTS,
            passed=(top["val_lift_over_random_weights"] > 0.05),
            metric_name="val_cross_fold_auroc_lift_over_random_weights",
            observed_value=top["val_auroc"],
            null_value=top["val_random_weights_auroc"],
            p_value=top["val_random_weights_p"],
        ),
        ControlResult(
            control_type=ControlType.COMPOSITION_NULL,
            passed=(top["val_lift_over_composition_null"] > 0.05),
            metric_name="val_cross_fold_auroc_lift_over_composition_null",
            observed_value=top["val_auroc"],
            null_value=top_comp_null,
        ),
        ControlResult(
            control_type=ControlType.LABEL_SHUFFLE,
            passed=(top["val_label_shuffle_q_fdr"] < 0.05),
            metric_name="val_ec_label_shuffle_q_fdr",
            observed_value=top["val_auroc"],
            null_value=0.5,
            p_value=top["val_label_shuffle_q_fdr"],
        ),
        ControlResult(
            control_type=ControlType.PRIOR_BASELINE,
            passed=(top["val_brier_skill"] >= 0.05),
            metric_name="val_prior_baseline_brier_skill",
            observed_value=top["val_brier_skill"],
            null_value=0.0,
        ),
    ]
    return metrics, controls


def evaluate_cs22(
    rows: list[dict[str, str]],
    splits_data: dict[str, Any],
    cache: dict[str, dict[str, dict[str, Any]]],
    *,
    rcsb_graphql_map: dict[str, dict[str, Any]] | None = None,
    seed: int = DEFAULT_SEED,
    n_flips: int = 2000,
) -> tuple[dict[str, Any], list[ControlResult]]:
    """Evaluate cs22: De novo vs within-split matched natural physics-vs-evolution dissociation."""
    pid_to_idx = {r["protein_id"]: i for i, r in enumerate(rows)}
    ac_rows = [r for r in rows if r["block"] in {"natural_triplets", "denovo_folds"}]
    hom_ctrl = verify_homology_disjoint_split(
        {
            "exploration": sorted({r["homology_cluster_id"] for r in ac_rows if r["split"] == "exploration"}),
            "validation": sorted({r["homology_cluster_id"] for r in ac_rows if r["split"] == "validation"}),
        }
    )

    exp_a_idx = [i for i, r in enumerate(rows) if r["block"] == "natural_triplets" and r["split"] == "exploration"]
    exp_a_rows = [rows[i] for i in exp_a_idx]
    exp_a_groups = [r["homology_cluster_id"] for r in exp_a_rows]

    val_pairs = [p for p in splits_data["denovo_natural_matched_pairs"] if p["split"] == "validation"]
    c_val_idx = [pid_to_idx[p["denovo_protein_id"]] for p in val_pairs]
    a_val_idx = [pid_to_idx[p["natural_protein_id"]] for p in val_pairs]
    pair_clusters = [rows[i]["homology_cluster_id"] for i in c_val_idx]

    # Zero-fabrication RCSB era stratification on Block C validation pairs
    pair_strata = [
        classify_block_c_design_era(rows[i]["pdb_id"], rcsb_graphql_map)[0] for i in c_val_idx
    ]
    pre_ai_mask = np.array([s == "pre_ai_physics_era" for s in pair_strata], dtype=bool)

    targets = (
        "helix_frac",
        "sheet_frac",
        "mean_rsa",
        "relative_contact_order",
        "long_range_contact_density",
        "rg_angstrom",
    )
    C_all = build_protein_composition_matrix(rows, include_gc=False)
    C_exp_a = C_all[exp_a_idx]
    C_c_val = C_all[c_val_idx]
    C_a_val = C_all[a_val_idx]

    # Fit composition_null predictors & shared target scale sigma_t strictly on exploration Block A
    sigma_t: dict[str, float] = {}
    y_resid_exp: dict[str, np.ndarray] = {}
    y_resid_c_val: dict[str, np.ndarray] = {}
    y_resid_a_val: dict[str, np.ndarray] = {}
    for t in targets:
        y_e = np.array([float(r[t]) for r in exp_a_rows], dtype=np.float64)
        sigma_t[t] = max(float(np.std(y_e)), 1e-8)
        pred_e, _, _ = svd_ridge_fit_predict(C_exp_a, y_e, C_exp_a, exp_a_groups)
        pred_c, _, _ = svd_ridge_fit_predict(C_exp_a, y_e, C_c_val, exp_a_groups)
        pred_a, _, _ = svd_ridge_fit_predict(C_exp_a, y_e, C_a_val, exp_a_groups)
        y_resid_exp[t] = y_e - pred_e
        y_resid_c_val[t] = np.array([float(rows[i][t]) for i in c_val_idx], dtype=np.float64) - pred_c
        y_resid_a_val[t] = np.array([float(rows[i][t]) for i in a_val_idx], dtype=np.float64) - pred_a

    # Evaluate protein LMs and 3D encoder (exclude DNA models: 0 natural CDS in Block C)
    eligible_models = [m for m in sorted(cache) if MODEL_MODALITIES.get(m) in {"protein", "structure_3d"}]
    pair_deltas_pre: dict[str, np.ndarray] = {}
    pair_deltas_rnd: dict[str, np.ndarray] = {}
    pair_deltas_resid: dict[str, np.ndarray] = {}
    nat_brier_skills: list[float] = []
    per_model: dict[str, Any] = {}

    for mk in eligible_models:
        pre = cache[mk]["pretrained"]
        rnd = cache[mk]["random_weights"]
        # Pure-3D backbone encoder layers (0,1,2) as primary 3D baseline for ProteinMPNN
        n_layers = pre["chain_mean"].shape[1]
        cand_layers = (
            list(pre["metadata"].get("encoder_layer_indices", [0, 1, 2]))
            if mk == "proteinmpnn_v48_020" and n_layers >= 3
            else list(range(n_layers))
        )

        deltas_by_t_pre, deltas_by_t_rnd, deltas_by_t_res = [], [], []
        for t in targets:
            y_e = np.array([float(r[t]) for r in exp_a_rows], dtype=np.float64)
            y_cv = np.array([float(rows[i][t]) for i in c_val_idx], dtype=np.float64)
            y_av = np.array([float(rows[i][t]) for i in a_val_idx], dtype=np.float64)

            best_li = max(
                cand_layers,
                key=lambda li: svd_ridge_fit_predict(
                    pre["chain_mean"][exp_a_idx, li, :], y_e, pre["chain_mean"][a_val_idx, li, :], exp_a_groups
                )[2],
            )
            X_e = pre["chain_mean"][exp_a_idx, best_li, :]
            p_c = svd_ridge_fit_predict(X_e, y_e, pre["chain_mean"][c_val_idx, best_li, :], exp_a_groups)[0]
            p_a = svd_ridge_fit_predict(X_e, y_e, pre["chain_mean"][a_val_idx, best_li, :], exp_a_groups)[0]
            deltas_by_t_pre.append((np.abs(y_cv - p_c) - np.abs(y_av - p_a)) / sigma_t[t])

            Xr_e = rnd["chain_mean"][exp_a_idx, best_li, :]
            pr_c = svd_ridge_fit_predict(Xr_e, y_e, rnd["chain_mean"][c_val_idx, best_li, :], exp_a_groups)[0]
            pr_a = svd_ridge_fit_predict(Xr_e, y_e, rnd["chain_mean"][a_val_idx, best_li, :], exp_a_groups)[0]
            deltas_by_t_rnd.append((np.abs(y_cv - pr_c) - np.abs(y_av - pr_a)) / sigma_t[t])

            # Composition-residualized probe
            pres_c = svd_ridge_fit_predict(X_e, y_resid_exp[t], pre["chain_mean"][c_val_idx, best_li, :], exp_a_groups)[0]
            pres_a = svd_ridge_fit_predict(X_e, y_resid_exp[t], pre["chain_mean"][a_val_idx, best_li, :], exp_a_groups)[0]
            deltas_by_t_res.append(
                (np.abs(y_resid_c_val[t] - pres_c) - np.abs(y_resid_a_val[t] - pres_a)) / sigma_t[t]
            )

        # Prior-baseline calibration check on median-binarized mean_rsa natural validation fold
        y_bin_e = (np.array([float(r["mean_rsa"]) for r in exp_a_rows]) >= float(np.median([float(r["mean_rsa"]) for r in exp_a_rows]))).astype(np.int64)
        y_bin_a = (np.array([float(rows[i]["mean_rsa"]) for i in a_val_idx]) >= float(np.median([float(r["mean_rsa"]) for r in exp_a_rows]))).astype(np.int64)
        last_l = cand_layers[-1]
        p_bin_a, _, _ = binary_logistic_fit_predict(
            pre["chain_mean"][exp_a_idx, last_l, :], y_bin_e, pre["chain_mean"][a_val_idx, last_l, :], exp_a_groups
        )
        pb_nat = evaluate_prior_baseline(y_bin_a, p_bin_a)
        nat_brier_skills.append(float(pb_nat.observed_value))

        pair_deltas_pre[mk] = np.mean(np.stack(deltas_by_t_pre, axis=0), axis=0)
        pair_deltas_rnd[mk] = np.mean(np.stack(deltas_by_t_rnd, axis=0), axis=0)
        pair_deltas_resid[mk] = np.mean(np.stack(deltas_by_t_res, axis=0), axis=0)
        per_model[mk] = {
            "val_mean_nmae_degradation": round(float(np.mean(pair_deltas_pre[mk])), 6),
            "val_random_weights_degradation": round(float(np.mean(pair_deltas_rnd[mk])), 6),
            "val_after_composition_residual_degradation": round(float(np.mean(pair_deltas_resid[mk])), 6),
            "val_natural_prior_brier_skill": round(float(pb_nat.observed_value), 6),
        }

    plm_keys = [m for m in eligible_models if MODEL_MODALITIES.get(m) == "protein"]
    g3d_keys = [m for m in eligible_models if MODEL_MODALITIES.get(m) == "structure_3d"]
    if not plm_keys:
        plm_keys = eligible_models

    plm_vec = np.mean(np.stack([pair_deltas_pre[m] for m in plm_keys], axis=0), axis=0)
    plm_rnd_vec = np.mean(np.stack([pair_deltas_rnd[m] for m in plm_keys], axis=0), axis=0)
    plm_res_vec = np.mean(np.stack([pair_deltas_resid[m] for m in plm_keys], axis=0), axis=0)
    g3d_vec = (
        np.mean(np.stack([pair_deltas_pre[m] for m in g3d_keys], axis=0), axis=0)
        if g3d_keys
        else np.zeros_like(plm_vec)
    )

    did_vec = plm_vec - g3d_vec
    # Aggregate by Block C homology_cluster_id for non-pseudoreplicated sign-flip permutation
    by_cl: dict[str, list[float]] = defaultdict(list)
    for cl, val in zip(pair_clusters, did_vec, strict=False):
        by_cl[cl].append(float(val))
    cluster_did = np.array([float(np.mean(by_cl[cl])) for cl in sorted(by_cl)], dtype=np.float64)
    p_flip = paired_sign_flip_p(cluster_did, n_flips=n_flips, seed=derive_seed(seed, "cs22_signflip"))

    # Fail-closed anti-circularity gate: never borrow unstratified cohort mean when RCSB era metadata is missing
    pre_ai_inter = float(np.mean(did_vec[pre_ai_mask])) if np.any(pre_ai_mask) else 0.0
    plm_delta = float(np.mean(plm_vec))
    did_mean = float(np.mean(did_vec))
    plm_res_delta = float(np.mean(plm_res_vec))
    plm_rw_lift = float(np.mean(plm_vec - plm_rnd_vec))
    mean_nat_bss = float(np.mean(nat_brier_skills)) if nat_brier_skills else 0.0

    era_breakdown: dict[str, dict[str, Any]] = {}
    for st_name in sorted(set(pair_strata)):
        st_m = np.array([s == st_name for s in pair_strata], dtype=bool)
        st_cls = {cl for cl, m in zip(pair_clusters, st_m, strict=False) if m}
        era_breakdown[st_name] = {
            "n_pairs": int(np.sum(st_m)),
            "n_clusters": len(st_cls),
            "plm_mean_degradation": round(float(np.mean(plm_vec[st_m])), 6),
            "mpnn_mean_degradation": round(float(np.mean(g3d_vec[st_m])), 6),
            "plm_minus_3d_did": round(float(np.mean(did_vec[st_m])), 6),
        }

    metrics: dict[str, Any] = {
        "val_plm_nat_minus_denovo_delta": round(plm_delta, 6),
        "val_plm_minus_3d_nat_minus_denovo_interaction": round(did_mean, 6),
        "val_plm_nat_minus_denovo_delta_after_composition_residual": round(plm_res_delta, 6),
        "val_plm_nat_minus_denovo_lift_over_random_weights": round(plm_rw_lift, 6),
        "val_paired_origin_label_shuffle_p": round(p_flip, 6),
        "val_pre_ai_physics_era_plm_minus_3d_interaction": round(pre_ai_inter, 6),
        "val_prior_baseline_natural_probe_brier_skill": round(mean_nat_bss, 6),
        "n_validation_pairs": len(val_pairs),
        "n_validation_clusters": len(cluster_did),
        "era_stratum_counts": dict(Counter(pair_strata)),
        "era_stratum_breakdown": era_breakdown,
        "pre_ai_era_metadata_available": bool(np.any(pre_ai_mask)),
        "per_model_results": per_model,
    }
    controls = [
        hom_ctrl,
        ControlResult(
            control_type=ControlType.RANDOM_WEIGHTS,
            passed=(plm_rw_lift > 0.03),
            metric_name="val_plm_nat_minus_denovo_lift_over_random_weights",
            observed_value=plm_delta,
            null_value=float(np.mean(plm_rnd_vec)),
        ),
        ControlResult(
            control_type=ControlType.COMPOSITION_NULL,
            passed=(plm_res_delta > 0.03),
            metric_name="val_plm_nat_minus_denovo_delta_after_composition_residual",
            observed_value=plm_res_delta,
            null_value=0.0,
        ),
        ControlResult(
            control_type=ControlType.LABEL_SHUFFLE,
            passed=(p_flip < 0.05),
            metric_name="val_paired_origin_label_shuffle_p",
            observed_value=did_mean,
            null_value=0.0,
            p_value=p_flip,
        ),
        ControlResult(
            control_type=ControlType.PRIOR_BASELINE,
            passed=(mean_nat_bss >= 0.05),
            metric_name="val_prior_baseline_natural_probe_brier_skill",
            observed_value=mean_nat_bss,
            null_value=0.0,
        ),
    ]
    return metrics, controls


# ---------------------------------------------------------------------------
# Governance Artifact Emitter (Compatible with `bioai-interp verify-case --rerun`)
# ---------------------------------------------------------------------------


def build_cache_provenance_summary(
    cache: dict[str, dict[str, dict[str, Any]]],
    *,
    eligible_models: set[str] | None = None,
) -> dict[str, dict[str, dict[str, Any]]]:
    """Extract compact SHA-256 and checkpoint revision provenance for audited `.npz` caches."""
    out: dict[str, dict[str, dict[str, Any]]] = {}
    for mk, cond_map in sorted(cache.items()):
        if eligible_models is not None and mk not in eligible_models:
            continue
        out[mk] = {}
        for cond, entry in sorted(cond_map.items()):
            meta = entry.get("metadata") or {}
            rec: dict[str, Any] = {"npz_sha256": entry.get("sha256")}
            for k in (
                "model_id",
                "resolved_commit_hash",
                "checkpoint_sha256",
                "extractor_version",
                "n_valid",
                "n_active_valid",
                "n_truncated",
                "rand_seed",
            ):
                if meta.get(k) is not None:
                    rec[k] = meta[k]
            out[mk][cond] = rec
    return out


def write_case_governance_outputs(
    case_key: str,
    case_dir: Path,
    out_dir: Path,
    metrics: dict[str, Any],
    controls: list[ControlResult],
    *,
    protocol_version: str,
    protocol_sha256: str,
    manifest_sha256: str,
    seed: int,
    n_permutations: int = 500,
    claim_scope: ClaimScope = ClaimScope.BIOLOGICAL_INFERENCE,
    cache_rel_path: str = "data/cache/wave1",
    extra_artifacts: list[ArtifactDigest] | None = None,
    independent_validation: IndependentValidationRecord | None = None,
) -> dict[str, Any]:
    """Write metrics.json, evidence_bundle.yaml, claims.yaml, and rejected_hypotheses.yaml."""
    out_dir.mkdir(parents=True, exist_ok=True)
    contract = load_yaml_model(case_dir / "hypothesis.yaml", HypothesisContract)

    metrics_path = out_dir / "metrics.json"
    write_json_atomic(metrics_path, metrics)
    metrics_sha = sha256_file(metrics_path)

    # Evaluate Popperian falsification criteria deterministically
    triggered: list[RejectedHypothesisEntry] = []
    now_iso = datetime.now(UTC).isoformat()
    for crit in contract.falsification_criteria:
        obs = float(metrics[crit.metric])
        if crit.is_falsified(obs):
            triggered.append(
                RejectedHypothesisEntry(
                    case_study_id=contract.case_study_id,
                    hypothesis_id=contract.hypothesis_id,
                    falsified_by_criterion=crit.metric,
                    observed_value=obs,
                    threshold=float(crit.threshold),
                    recorded_at=now_iso,
                    summary=f"{crit.metric}={obs:.6f} triggered {crit.operator.value} {crit.threshold}: {crit.rationale}",
                )
            )

    all_controls_passed = all(c.passed for c in controls)
    falsified = bool(triggered)
    if falsified:
        rej_reg = RejectedHypothesesRegistry(rejected_hypotheses=triggered)
        (out_dir / "rejected_hypotheses.yaml").write_text(
            yaml.safe_dump(rej_reg.model_dump(mode="json"), sort_keys=False), encoding="utf-8"
        )
        claims_list: list[ClaimRecord] = []
    elif all_controls_passed:
        rej_stale = out_dir / "rejected_hypotheses.yaml"
        if rej_stale.is_file():
            rej_stale.unlink()
        prim_val = float(metrics[contract.primary_metric])
        claims_list = [
            ClaimRecord(
                claim_id=f"{case_key}_primary_correlational_finding",
                claim_type=ClaimType.CORRELATIONAL,
                statement=(
                    f"Blinded validation {contract.primary_metric}={prim_val:.6f} survived all "
                    "registered Popperian falsification criteria and mandatory null controls."
                ),
                metric_key=contract.primary_metric,
                reported_value=prim_val,
                tolerance=1e-5,
                supporting_artifact="metrics.json",
            )
        ]
    else:
        claims_list = []

    claims_sheet = ClaimSheet(
        case_study_id=contract.case_study_id,
        hypothesis_id=contract.hypothesis_id,
        claims=claims_list,
    )
    (out_dir / "claims.yaml").write_text(
        yaml.safe_dump(claims_sheet.model_dump(mode="json"), sort_keys=False), encoding="utf-8"
    )

    artifacts_list = [ArtifactDigest(path="metrics.json", sha256=metrics_sha)]
    if extra_artifacts:
        artifacts_list.extend(extra_artifacts)

    ind_val_rec = independent_validation or IndependentValidationRecord(
        performed=False,
        notes="Pending Stage 3 independent-validator adversarial audit after Remote Agent extraction.",
    )

    bundle = EvidenceBundle(
        case_study_id=contract.case_study_id,
        hypothesis_id=contract.hypothesis_id,
        protocol_version=protocol_version,
        protocol_sha256=protocol_sha256,
        seed=int(seed),
        claim_scope=claim_scope,
        reproduce_command=[
            "{python}",
            "../../scripts/foundation/wave1_eval.py",
            "--case",
            case_key,
            "--cache-dir",
            cache_rel_path,
            "--out-dir",
            "{out_dir}",
            "--seed",
            "{seed}",
            "--n-permutations",
            str(int(n_permutations)),
        ],
        metrics_file="metrics.json",
        artifacts=artifacts_list,
        controls=controls,
        data_provenance=[
            DataSourceRecord(
                name="BioKnow-Triplets v1.0.1",
                source_url_or_accession="data/manifests/bioknow_triplets_v1_metadata.csv",
                is_public_real_data=(claim_scope == ClaimScope.BIOLOGICAL_INFERENCE),
                license="CC0 / CC-BY-4.0 (RCSB PDB, UniProtKB, CATH, M-CSA, ENA, NCBI)",
                sha256=manifest_sha256,
                notes="Homology-disjoint 733-protein multimodal corpus (cache digests recorded in metrics.json).",
            )
        ],
        independent_validation=ind_val_rec,
    )
    (out_dir / "evidence_bundle.yaml").write_text(
        yaml.safe_dump(bundle.model_dump(mode="json"), sort_keys=False), encoding="utf-8"
    )
    return {"falsified": falsified, "n_claims": len(claims_list), "n_triggered": len(triggered)}


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Run blinded pure-NumPy/SciPy Wave 1 evaluation for cs20, cs21, and/or cs22."
    )
    parser.add_argument("--case", choices=("cs20", "cs21", "cs22", "all"), default="all")
    parser.add_argument("--cache-dir", default="data/cache/wave1")
    parser.add_argument("--manifest", default="data/manifests/bioknow_triplets_v1_metadata.csv")
    parser.add_argument("--splits-file", default="data/manifests/bioknow_triplets_v1_splits.json")
    parser.add_argument("--rcsb-graphql", default="data/cache/foundation/rcsb_graphql.json")
    parser.add_argument(
        "--fetch-block-c-era-metadata",
        action="store_true",
        help="Opt-in: fetch public RCSB deposit_date/title for Block C (100 PDB IDs) if local snapshot is absent.",
    )
    parser.add_argument("--out-dir", default=None, help="Override output dir (single-case --rerun).")
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED)
    parser.add_argument("--n-permutations", type=int, default=500)
    args = parser.parse_args(argv)

    repo_root = find_repo_root(Path(__file__).resolve())
    proto = verify_protocol_integrity(repo_root / "protocol")
    if not proto.valid:
        raise RuntimeError(f"Frozen protocol check failed: {proto.message}")

    def _resolve(p_str: str) -> Path:
        p = Path(p_str)
        return p if p.is_absolute() else (Path.cwd() / p if (Path.cwd() / p).exists() else repo_root / p)

    manifest_path = _resolve(args.manifest)
    splits_path = _resolve(args.splits_file)
    cache_dir = _resolve(args.cache_dir)
    rcsb_path = _resolve(args.rcsb_graphql)

    try:
        portable_cache_arg = cache_dir.resolve().relative_to(repo_root.resolve()).as_posix()
    except ValueError:
        portable_cache_arg = str(args.cache_dir)

    with manifest_path.open("r", encoding="utf-8", newline="") as fh:
        rows = list(csv.DictReader(fh))
    splits_data = json.loads(splits_path.read_text(encoding="utf-8"))
    rcsb_map = json.loads(rcsb_path.read_text(encoding="utf-8")) if rcsb_path.is_file() else None
    manifest_sha = sha256_file(manifest_path)

    cache = load_representation_cache(cache_dir, [r["protein_id"] for r in rows])
    cases = list(CASE_DIRS.keys()) if args.case == "all" else [args.case]

    for ck in cases:
        case_dir = repo_root / CASE_DIRS[ck]
        out_dir = Path(args.out_dir) if (args.out_dir and len(cases) == 1) else case_dir
        extra_artifacts: list[ArtifactDigest] = []
        if ck == "cs20":
            metrics, ctrls = evaluate_cs20(rows, cache, seed=args.seed, n_permutations=args.n_permutations)
            metrics["representation_cache_provenance"] = build_cache_provenance_summary(cache)
        elif ck == "cs21":
            metrics, ctrls = evaluate_cs21(
                rows, splits_data, cache, seed=args.seed, n_permutations=max(args.n_permutations, 1000)
            )
            metrics["representation_cache_provenance"] = build_cache_provenance_summary(cache)
        else:
            block_c_pdbs = sorted({r["pdb_id"].upper() for r in rows if r["block"] == "denovo_folds"})
            snap_in_case = case_dir / BLOCK_C_ERA_SNAPSHOT_NAME
            cs22_rcsb = rcsb_map
            if cs22_rcsb is None and snap_in_case.is_file():
                cs22_rcsb = json.loads(snap_in_case.read_text(encoding="utf-8"))
            elif cs22_rcsb is None and args.fetch_block_c_era_metadata:
                cs22_rcsb = fetch_block_c_rcsb_era_metadata(block_c_pdbs)
            if cs22_rcsb is not None:
                compact_snap = extract_compact_block_c_era_map(block_c_pdbs, cs22_rcsb)
                if compact_snap and out_dir.resolve() == case_dir.resolve():
                    write_json_atomic(snap_in_case, compact_snap)
                    extra_artifacts.append(
                        ArtifactDigest(path=BLOCK_C_ERA_SNAPSHOT_NAME, sha256=sha256_file(snap_in_case))
                    )
            metrics, ctrls = evaluate_cs22(
                rows, splits_data, cache, rcsb_graphql_map=cs22_rcsb, seed=args.seed
            )
            cs22_eligible = {m for m in cache if MODEL_MODALITIES.get(m) in {"protein", "structure_3d"}}
            metrics["representation_cache_provenance"] = build_cache_provenance_summary(
                cache, eligible_models=cs22_eligible
            )
        summary = write_case_governance_outputs(
            ck,
            case_dir,
            out_dir,
            metrics,
            ctrls,
            protocol_version=proto.protocol_version,
            protocol_sha256=proto.actual_sha256,
            manifest_sha256=manifest_sha,
            seed=args.seed,
            n_permutations=args.n_permutations,
            cache_rel_path=portable_cache_arg,
            extra_artifacts=extra_artifacts,
        )
        print(f"[WAVE1:{ck}] falsified={summary['falsified']}, claims={summary['n_claims']} -> {out_dir}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
