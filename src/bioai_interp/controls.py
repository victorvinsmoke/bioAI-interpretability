"""Statistical null-control primitives and epistemic boundary checks (CPU-first, numpy/scipy)."""

from __future__ import annotations

import random
from collections.abc import Callable, Mapping, Sequence

import numpy as np
from scipy import stats

from bioai_interp.contracts import ControlResult, ControlType


def make_rng(seed: int) -> np.random.Generator:
    """Create a deterministic NumPy Generator from an explicit integer seed."""
    return np.random.default_rng(int(seed))


def set_deterministic_seed(seed: int) -> np.random.Generator:
    """Seed Python's stdlib RNG and return a deterministic NumPy Generator."""
    random.seed(int(seed))
    return make_rng(seed)


def permutation_test(
    y_true: Sequence[float] | np.ndarray,
    y_pred: Sequence[float] | np.ndarray,
    score_fn: Callable[[np.ndarray, np.ndarray], float],
    *,
    n_permutations: int = 1000,
    seed: int = 0,
    alternative: str = "greater",
    alpha: float = 0.05,
    metric_name: str = "score",
) -> ControlResult:
    """Exact Monte Carlo label-shuffle permutation test: p = (1 + extreme_count) / (N + 1)."""
    if n_permutations < 1:
        raise ValueError("n_permutations must be >= 1.")
    if alternative not in {"greater", "less", "two-sided"}:
        raise ValueError(f"Unsupported alternative '{alternative}'.")

    yt = np.asarray(y_true)
    yp = np.asarray(y_pred)
    if yt.shape[0] != yp.shape[0] or yt.shape[0] == 0:
        raise ValueError("y_true and y_pred must be non-empty arrays with equal first dimension.")

    observed = float(score_fn(yt, yp))
    rng = make_rng(seed)
    null_scores = np.empty(n_permutations, dtype=np.float64)
    for i in range(n_permutations):
        permuted = rng.permutation(yt)
        null_scores[i] = float(score_fn(permuted, yp))

    null_mean = float(np.mean(null_scores))
    null_std = float(np.std(null_scores, ddof=1)) if n_permutations > 1 else 0.0

    if alternative == "greater":
        extreme = int(np.sum(null_scores >= observed))
    elif alternative == "less":
        extreme = int(np.sum(null_scores <= observed))
    else:
        extreme = int(np.sum(np.abs(null_scores - null_mean) >= abs(observed - null_mean)))

    p_value = float((1 + extreme) / (n_permutations + 1))
    passed = p_value < alpha

    return ControlResult(
        control_type=ControlType.LABEL_SHUFFLE,
        passed=passed,
        metric_name=metric_name,
        observed_value=observed,
        null_value=null_mean,
        p_value=p_value,
        details={
            "n_permutations": n_permutations,
            "alternative": alternative,
            "alpha": alpha,
            "null_std": null_std,
            "null_q95": float(np.quantile(null_scores, 0.95)),
        },
    )


def compare_to_random_weights(
    trained_scores: Sequence[float] | np.ndarray,
    untrained_scores: Sequence[float] | np.ndarray,
    *,
    alpha: float = 0.05,
    min_lift: float = 0.0,
    seed: int = 0,
    metric_name: str = "score",
) -> ControlResult:
    """Verify trained representations outperform an untrained/random-weight baseline."""
    trained = np.asarray(trained_scores, dtype=np.float64)
    untrained = np.asarray(untrained_scores, dtype=np.float64)
    if trained.ndim != 1 or untrained.ndim != 1 or trained.shape != untrained.shape:
        raise ValueError("trained_scores and untrained_scores must be 1D arrays of equal length.")
    if trained.size == 0:
        raise ValueError("Score arrays must be non-empty.")

    diff = trained - untrained
    mean_trained = float(np.mean(trained))
    mean_untrained = float(np.mean(untrained))
    mean_lift = float(np.mean(diff))

    if np.allclose(diff, 0.0):
        p_value = 1.0
        test_name = "degenerate_zero_diff"
    elif trained.size >= 6 and not np.allclose(diff, diff[0]):
        res = stats.wilcoxon(diff, alternative="greater", zero_method="wilcox")
        p_value = float(res.pvalue)
        test_name = "wilcoxon_signed_rank"
    else:
        # Exact/Monte Carlo paired sign-flip test for small sample counts
        rng = make_rng(seed)
        n_flips = 2000
        signs = rng.choice(np.array([-1.0, 1.0]), size=(n_flips, trained.size))
        null_lifts = np.mean(signs * diff[None, :], axis=1)
        p_value = float((1 + int(np.sum(null_lifts >= mean_lift))) / (n_flips + 1))
        test_name = "paired_sign_flip"

    passed = (mean_lift > min_lift) and (p_value < alpha)
    return ControlResult(
        control_type=ControlType.RANDOM_WEIGHTS,
        passed=passed,
        metric_name=metric_name,
        observed_value=mean_trained,
        null_value=mean_untrained,
        p_value=p_value,
        details={
            "mean_lift": mean_lift,
            "min_lift": min_lift,
            "n_paired": int(trained.size),
            "alpha": alpha,
            "test": test_name,
        },
    )


def _ridge_predict(
    X_train: np.ndarray,
    y_train: np.ndarray,
    X_eval: np.ndarray,
    ridge_alpha: float = 1.0,
) -> np.ndarray:
    """Closed-form centered ridge regression prediction in pure NumPy."""
    x_mean = np.mean(X_train, axis=0, keepdims=True)
    y_mean = float(np.mean(y_train))
    Xc_train = X_train - x_mean
    yc_train = y_train - y_mean
    Xc_eval = X_eval - x_mean

    u, s, vt = np.linalg.svd(Xc_train, full_matrices=False)
    denom = (s**2) + float(ridge_alpha)
    weights = vt.T @ ((s / denom) * (u.T @ yc_train))
    return (Xc_eval @ weights) + y_mean


def _r2_score(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    ss_res = float(np.sum((y_true - y_pred) ** 2))
    ss_tot = float(np.sum((y_true - np.mean(y_true)) ** 2))
    if ss_tot <= 0.0:
        return 0.0
    return 1.0 - (ss_res / ss_tot)


def composition_confounder_null(
    repr_train: np.ndarray,
    comp_train: np.ndarray,
    y_train: np.ndarray,
    repr_eval: np.ndarray,
    comp_eval: np.ndarray,
    y_eval: np.ndarray,
    *,
    ridge_alpha: float = 1.0,
    n_permutations: int = 500,
    min_r2_lift: float = 0.05,
    alpha: float = 0.05,
    seed: int = 0,
) -> ControlResult:
    """Test whether model representations add predictive R^2 beyond sequence-composition confounders.

    Evaluates a ridge predictor trained on sequence-composition features alone (e.g., amino-acid
    or nucleotide frequencies, length, GC content) versus composition + representation features on
    an external (homology-disjoint) evaluation split, using block permutation of the representation
    features while keeping composition features intact.
    """
    r_tr = np.atleast_2d(np.asarray(repr_train, dtype=np.float64))
    c_tr = np.atleast_2d(np.asarray(comp_train, dtype=np.float64))
    y_tr = np.asarray(y_train, dtype=np.float64).ravel()
    r_ev = np.atleast_2d(np.asarray(repr_eval, dtype=np.float64))
    c_ev = np.atleast_2d(np.asarray(comp_eval, dtype=np.float64))
    y_ev = np.asarray(y_eval, dtype=np.float64).ravel()

    if not (r_tr.shape[0] == c_tr.shape[0] == y_tr.shape[0] and r_ev.shape[0] == c_ev.shape[0] == y_ev.shape[0]):
        raise ValueError("Feature matrices and targets must have matching sample counts.")
    if r_tr.shape[1] != r_ev.shape[1] or c_tr.shape[1] != c_ev.shape[1]:
        raise ValueError("Train and eval feature dimensions must match.")

    pred_comp = _ridge_predict(c_tr, y_tr, c_ev, ridge_alpha=ridge_alpha)
    r2_comp = _r2_score(y_ev, pred_comp)

    joint_train = np.hstack([c_tr, r_tr])
    joint_eval = np.hstack([c_ev, r_ev])
    pred_joint = _ridge_predict(joint_train, y_tr, joint_eval, ridge_alpha=ridge_alpha)
    r2_joint = _r2_score(y_ev, pred_joint)
    observed_lift = r2_joint - r2_comp

    rng = make_rng(seed)
    null_lifts = np.empty(n_permutations, dtype=np.float64)
    for i in range(n_permutations):
        perm_tr = rng.permutation(r_tr.shape[0])
        perm_ev = rng.permutation(r_ev.shape[0])
        null_train = np.hstack([c_tr, r_tr[perm_tr]])
        null_eval = np.hstack([c_ev, r_ev[perm_ev]])
        pred_null = _ridge_predict(null_train, y_tr, null_eval, ridge_alpha=ridge_alpha)
        null_lifts[i] = _r2_score(y_ev, pred_null) - r2_comp

    p_value = float((1 + int(np.sum(null_lifts >= observed_lift))) / (n_permutations + 1))
    passed = (observed_lift >= min_r2_lift) and (p_value < alpha)

    return ControlResult(
        control_type=ControlType.COMPOSITION_NULL,
        passed=passed,
        metric_name="r2_incremental_over_composition",
        observed_value=float(r2_joint),
        null_value=float(r2_comp),
        p_value=p_value,
        details={
            "r2_composition_only": float(r2_comp),
            "r2_joint": float(r2_joint),
            "r2_lift": float(observed_lift),
            "min_r2_lift": float(min_r2_lift),
            "null_mean_lift": float(np.mean(null_lifts)),
            "n_permutations": n_permutations,
            "alpha": alpha,
        },
    )


def verify_homology_disjoint_split(
    splits: Mapping[str, Sequence[str | int]],
) -> ControlResult:
    """Assert zero sequence-cluster / homology-group overlap across named dataset partitions."""
    if len(splits) < 2:
        raise ValueError("At least two partitions (e.g., train and eval) are required.")

    names = list(splits.keys())
    cluster_sets = {name: set(splits[name]) for name in names}
    empty_splits = [name for name, cset in cluster_sets.items() if not cset]
    if empty_splits:
        raise ValueError(f"Empty partitions are not allowed: {', '.join(empty_splits)}")

    leaked: dict[str, list[str]] = {}
    all_leaked_clusters: set[str] = set()
    for i in range(len(names)):
        for j in range(i + 1, len(names)):
            a, b = names[i], names[j]
            overlap = cluster_sets[a].intersection(cluster_sets[b])
            if overlap:
                sorted_overlap = sorted(str(item) for item in overlap)
                leaked[f"{a}_vs_{b}"] = sorted_overlap
                all_leaked_clusters.update(sorted_overlap)

    total_unique = len(set().union(*cluster_sets.values()))
    overlap_fraction = float(len(all_leaked_clusters) / total_unique) if total_unique > 0 else 0.0
    passed = len(all_leaked_clusters) == 0

    return ControlResult(
        control_type=ControlType.HOMOLOGY_SPLIT,
        passed=passed,
        metric_name="cluster_overlap_count",
        observed_value=float(len(all_leaked_clusters)),
        null_value=0.0,
        p_value=None,
        details={
            "total_unique_clusters": total_unique,
            "overlap_fraction": overlap_fraction,
            "partition_cluster_counts": {k: len(v) for k, v in cluster_sets.items()},
            "leaked_pairs": leaked,
        },
    )


def _average_precision(y_true: np.ndarray, y_score: np.ndarray) -> float:
    positives = int(np.sum(y_true == 1))
    if positives == 0:
        return 0.0
    order = np.argsort(-y_score, kind="mergesort")
    sorted_labels = y_true[order]
    tp = np.cumsum(sorted_labels == 1)
    ranks = np.arange(1, len(sorted_labels) + 1)
    precision_at_k = tp / ranks
    return float(np.sum(precision_at_k[sorted_labels == 1]) / positives)


def _matthews_corrcoef(y_true: np.ndarray, y_pred_bin: np.ndarray) -> float:
    tp = float(np.sum((y_true == 1) & (y_pred_bin == 1)))
    tn = float(np.sum((y_true == 0) & (y_pred_bin == 0)))
    fp = float(np.sum((y_true == 0) & (y_pred_bin == 1)))
    fn = float(np.sum((y_true == 1) & (y_pred_bin == 0)))
    denom = np.sqrt((tp + fp) * (tp + fn) * (tn + fp) * (tn + fn))
    if denom == 0.0:
        return 0.0
    return float(((tp * tn) - (fp * fn)) / denom)


def evaluate_prior_baseline(
    y_true: Sequence[int] | np.ndarray,
    y_prob: Sequence[float] | np.ndarray,
    *,
    threshold: float = 0.5,
    min_brier_skill: float = 0.05,
    min_mcc: float = 0.1,
) -> ControlResult:
    """Evaluate binary probabilistic predictions against prevalence and marginal-prior baselines."""
    yt = np.asarray(y_true, dtype=np.int64).ravel()
    yp = np.asarray(y_prob, dtype=np.float64).ravel()
    if yt.shape != yp.shape or yt.size == 0:
        raise ValueError("y_true and y_prob must be non-empty 1D arrays of equal length.")
    if not np.all(np.isin(yt, [0, 1])):
        raise ValueError("y_true must contain binary labels in {0, 1}.")
    if np.any((yp < 0.0) | (yp > 1.0)):
        raise ValueError("y_prob must contain probabilities in [0, 1].")

    prevalence = float(np.mean(yt))
    majority_accuracy = float(max(prevalence, 1.0 - prevalence))
    y_hat = (yp >= threshold).astype(np.int64)
    observed_accuracy = float(np.mean(y_hat == yt))

    brier = float(np.mean((yp - yt) ** 2))
    prior_brier = float(prevalence * (1.0 - prevalence))
    brier_skill = float(1.0 - (brier / prior_brier)) if prior_brier > 0.0 else 0.0

    mcc = _matthews_corrcoef(yt, y_hat)
    ap = _average_precision(yt, yp)
    auprc_lift = float(ap - prevalence)

    passed = (brier_skill >= min_brier_skill) and (mcc >= min_mcc) and (auprc_lift > 0.0)

    return ControlResult(
        control_type=ControlType.PRIOR_BASELINE,
        passed=passed,
        metric_name="brier_skill_score",
        observed_value=brier_skill,
        null_value=0.0,
        p_value=None,
        details={
            "prevalence": prevalence,
            "majority_accuracy": majority_accuracy,
            "observed_accuracy": observed_accuracy,
            "brier_score": brier,
            "prior_brier_score": prior_brier,
            "mcc": mcc,
            "average_precision": ap,
            "auprc_lift_over_prevalence": auprc_lift,
            "min_brier_skill": min_brier_skill,
            "min_mcc": min_mcc,
        },
    )


def evaluate_causal_vs_correlational(
    *,
    correlational_score: float,
    intervention_effect: float,
    specificity_control_effect: float,
    p_value: float,
    alpha: float = 0.05,
    min_effect: float = 0.05,
    min_specificity_margin: float = 0.02,
    metric_name: str = "causal_intervention_delta",
) -> ControlResult:
    """Enforce the epistemic barrier between correlational readability and causal evidence.

    Causal support requires a statistically significant intervention delta exceeding both
    `min_effect` and matched random-unit/specificity control effects by at least
    `min_specificity_margin`.
    """
    if not (0.0 <= p_value <= 1.0):
        raise ValueError("p_value must lie in [0, 1].")

    effect_mag = abs(float(intervention_effect))
    control_mag = abs(float(specificity_control_effect))
    specificity_margin = effect_mag - control_mag

    passed = (
        (p_value < alpha)
        and (effect_mag >= min_effect)
        and (specificity_margin >= min_specificity_margin)
    )

    return ControlResult(
        control_type=ControlType.CAUSAL_INTERVENTION,
        passed=passed,
        metric_name=metric_name,
        observed_value=float(intervention_effect),
        null_value=float(specificity_control_effect),
        p_value=float(p_value),
        details={
            "correlational_score": float(correlational_score),
            "specificity_margin": float(specificity_margin),
            "min_effect": float(min_effect),
            "min_specificity_margin": float(min_specificity_margin),
            "alpha": float(alpha),
            "evidence_level": "causal" if passed else "correlational_only",
        },
    )


def benjamini_hochberg_fdr(
    p_values: Sequence[float] | np.ndarray,
    *,
    alpha: float = 0.05,
) -> tuple[np.ndarray, np.ndarray]:
    """Compute Benjamini-Hochberg FDR adjusted q-values and boolean rejection mask."""
    p = np.asarray(p_values, dtype=np.float64).ravel()
    if p.size == 0:
        raise ValueError("p_values must be non-empty.")
    if np.any((p < 0.0) | (p > 1.0)):
        raise ValueError("All p_values must lie in [0, 1].")

    m = p.size
    order = np.argsort(p, kind="mergesort")
    ranked_p = p[order]
    ranks = np.arange(1, m + 1, dtype=np.float64)
    adjusted = ranked_p * (m / ranks)
    adjusted = np.minimum.accumulate(adjusted[::-1])[::-1]
    adjusted = np.clip(adjusted, 0.0, 1.0)

    q_values = np.empty_like(adjusted)
    q_values[order] = adjusted
    rejected = q_values <= alpha
    return q_values, rejected
