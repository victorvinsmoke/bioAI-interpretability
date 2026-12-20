"""Tests for statistical null controls and causal-vs-correlational primitives."""

from __future__ import annotations

import numpy as np

from bioai_interp.contracts import ControlType
from bioai_interp.controls import (
    benjamini_hochberg_fdr,
    compare_to_random_weights,
    composition_confounder_null,
    evaluate_causal_vs_correlational,
    evaluate_prior_baseline,
    make_rng,
    permutation_test,
    verify_homology_disjoint_split,
)


def test_permutation_test_distinguishes_signal_from_noise() -> None:
    rng = make_rng(7)
    y_true = rng.normal(size=120)
    y_signal = y_true + rng.normal(scale=0.35, size=120)
    y_noise = rng.normal(size=120)

    def corr(a: np.ndarray, b: np.ndarray) -> float:
        return float(np.corrcoef(a, b)[0, 1])

    sig_res = permutation_test(y_true, y_signal, corr, n_permutations=200, seed=11)
    assert sig_res.control_type == ControlType.LABEL_SHUFFLE
    assert sig_res.passed is True
    assert sig_res.p_value is not None and sig_res.p_value < 0.05

    noise_res = permutation_test(y_true, y_noise, corr, n_permutations=200, seed=11)
    assert noise_res.passed is False
    assert noise_res.p_value is not None and noise_res.p_value >= 0.05


def test_compare_to_random_weights() -> None:
    trained = np.array([0.82, 0.84, 0.81, 0.85, 0.83, 0.86, 0.80, 0.84])
    untrained = np.array([0.48, 0.51, 0.49, 0.50, 0.47, 0.52, 0.49, 0.50])
    passed_res = compare_to_random_weights(trained, untrained, alpha=0.05, seed=0)
    assert passed_res.control_type == ControlType.RANDOM_WEIGHTS
    assert passed_res.passed is True
    assert passed_res.details["mean_lift"] > 0.3

    no_lift = compare_to_random_weights(untrained, untrained + 0.01, alpha=0.05, seed=0)
    assert no_lift.passed is False


def test_composition_confounder_null_separates_true_signal_from_composition_only() -> None:
    rng = make_rng(42)
    n_train, n_eval = 160, 80
    comp_tr = rng.normal(size=(n_train, 4))
    comp_ev = rng.normal(size=(n_eval, 4))
    latent_tr = rng.normal(size=(n_train, 3))
    latent_ev = rng.normal(size=(n_eval, 3))

    # Case A: Target depends on BOTH composition and representation
    w_c = np.array([1.2, -0.8, 0.5, 0.2])
    w_r = np.array([1.5, -1.0, 0.9])
    y_tr = comp_tr @ w_c + latent_tr @ w_r + rng.normal(scale=0.3, size=n_train)
    y_ev = comp_ev @ w_c + latent_ev @ w_r + rng.normal(scale=0.3, size=n_eval)

    res_signal = composition_confounder_null(
        latent_tr, comp_tr, y_tr, latent_ev, comp_ev, y_ev, n_permutations=100, seed=42
    )
    assert res_signal.control_type == ControlType.COMPOSITION_NULL
    assert res_signal.passed is True
    assert res_signal.details["r2_lift"] > 0.2

    # Case B: Target depends ONLY on composition; representation is unrelated noise
    y_comp_only_tr = comp_tr @ w_c + rng.normal(scale=0.3, size=n_train)
    y_comp_only_ev = comp_ev @ w_c + rng.normal(scale=0.3, size=n_eval)
    res_confounded = composition_confounder_null(
        latent_tr, comp_tr, y_comp_only_tr, latent_ev, comp_ev, y_comp_only_ev, n_permutations=100, seed=42
    )
    assert res_confounded.passed is False


def test_verify_homology_disjoint_split() -> None:
    clean = verify_homology_disjoint_split(
        {
            "train": ["fam_01", "fam_02", "fam_03"],
            "val": ["fam_04", "fam_05"],
            "test": ["fam_06", "fam_07"],
        }
    )
    assert clean.control_type == ControlType.HOMOLOGY_SPLIT
    assert clean.passed is True
    assert clean.observed_value == 0.0

    leaked = verify_homology_disjoint_split(
        {
            "train": ["fam_01", "fam_02", "fam_03"],
            "test": ["fam_03", "fam_04"],
        }
    )
    assert leaked.passed is False
    assert leaked.observed_value == 1.0
    assert leaked.details["leaked_pairs"]["train_vs_test"] == ["fam_03"]


def test_evaluate_prior_baseline_rejects_majority_class_predictor() -> None:
    y_true = np.array([0] * 90 + [1] * 10)
    # Trivial majority-prior predictor gets 90% accuracy but 0 Brier skill and 0 MCC
    y_trivial = np.full_like(y_true, fill_value=0.1, dtype=np.float64)
    res_trivial = evaluate_prior_baseline(y_true, y_trivial)
    assert res_trivial.control_type == ControlType.PRIOR_BASELINE
    assert res_trivial.passed is False
    assert res_trivial.details["mcc"] == 0.0

    # Informative calibrated probabilities beat prior clearly
    y_good = np.concatenate([np.full(90, 0.05), np.full(10, 0.85)])
    res_good = evaluate_prior_baseline(y_true, y_good)
    assert res_good.passed is True
    assert res_good.observed_value > 0.5


def test_evaluate_causal_vs_correlational_boundary() -> None:
    # Strong probe correlation + strong specific causal intervention -> causal
    causal_ok = evaluate_causal_vs_correlational(
        correlational_score=0.88,
        intervention_effect=-0.24,
        specificity_control_effect=-0.02,
        p_value=0.002,
    )
    assert causal_ok.control_type == ControlType.CAUSAL_INTERVENTION
    assert causal_ok.passed is True
    assert causal_ok.details["evidence_level"] == "causal"

    # Strong probe correlation, but intervention matches random-unit ablation -> correlational only
    non_specific = evaluate_causal_vs_correlational(
        correlational_score=0.88,
        intervention_effect=-0.12,
        specificity_control_effect=-0.11,
        p_value=0.01,
    )
    assert non_specific.passed is False
    assert non_specific.details["evidence_level"] == "correlational_only"


def test_benjamini_hochberg_fdr() -> None:
    p_vals = np.array([0.001, 0.01, 0.04, 0.25, 0.80])
    q_vals, rejected = benjamini_hochberg_fdr(p_vals, alpha=0.05)
    assert q_vals.shape == p_vals.shape
    assert np.all(q_vals >= p_vals)
    assert rejected.tolist() == [True, True, False, False, False]
