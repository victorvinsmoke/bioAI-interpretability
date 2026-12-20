"""Tests for framework-agnostic activation storage, interventions, and ridge probes."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from bioai_interp.activations import (
    ActivationStore,
    InterventionKind,
    InterventionSpec,
    apply_numpy_intervention,
    fit_ridge_probe,
)
from bioai_interp.controls import make_rng


def test_activation_store_roundtrip_and_tamper_detection(tmp_path: Path) -> None:
    rng = make_rng(123)
    acts = {
        "layer_0": rng.normal(size=(8, 16)).astype(np.float32),
        "layer_1": rng.normal(size=(8, 16)).astype(np.float32),
    }
    npz_path = tmp_path / "acts.npz"
    meta = ActivationStore.save(
        npz_path,
        acts,
        model_id="mock-plm-v0",
        case_study_id="unit_test_case",
        seed=123,
        extra={"pooling": "mean"},
    )
    assert len(meta.npz_sha256) == 64

    loaded, loaded_meta = ActivationStore.load(npz_path, verify_sha256=True)
    assert loaded_meta.model_id == "mock-plm-v0"
    assert np.allclose(loaded["layer_0"], acts["layer_0"])
    assert np.allclose(loaded["layer_1"], acts["layer_1"])

    # Corrupt NPZ bytes -> integrity check must raise ValueError
    npz_path.write_bytes(npz_path.read_bytes() + b"\x00")
    with pytest.raises(ValueError, match="integrity failure"):
        ActivationStore.load(npz_path, verify_sha256=True)


def test_apply_numpy_interventions() -> None:
    x = np.array([[1.0, 2.0, 3.0, 4.0], [5.0, 6.0, 7.0, 8.0]])

    zeroed = apply_numpy_intervention(
        x, InterventionSpec(layer_name="l0", kind=InterventionKind.ZERO_ABLATION, unit_indices=[1, 3])
    )
    assert np.allclose(zeroed[:, [1, 3]], 0.0)
    assert np.allclose(zeroed[:, [0, 2]], x[:, [0, 2]])

    mean_ablated = apply_numpy_intervention(
        x, InterventionSpec(layer_name="l0", kind=InterventionKind.MEAN_ABLATION, unit_indices=[0])
    )
    assert np.allclose(mean_ablated[:, 0], 3.0)

    patch = np.full_like(x, -9.0)
    patched = apply_numpy_intervention(
        x,
        InterventionSpec(layer_name="l0", kind=InterventionKind.ACTIVATION_PATCH, unit_indices=[2]),
        patch_values=patch,
    )
    assert np.allclose(patched[:, 2], -9.0)
    assert np.allclose(patched[:, [0, 1, 3]], x[:, [0, 1, 3]])

    steered = apply_numpy_intervention(
        x,
        InterventionSpec(layer_name="l0", kind=InterventionKind.DIRECTIONAL_STEERING, alpha=2.0),
        steering_vector=np.array([1.0, 0.0, -1.0, 0.5]),
    )
    assert np.allclose(steered - x, np.array([2.0, 0.0, -2.0, 1.0]))


def test_fit_ridge_probe_deterministic() -> None:
    rng = make_rng(99)
    x_tr = rng.normal(size=(100, 8))
    x_ev = rng.normal(size=(40, 8))
    true_w = np.array([2.0, -1.5, 0.0, 0.0, 1.0, 0.0, -0.5, 0.0])
    y_tr = x_tr @ true_w + rng.normal(scale=0.1, size=100)
    y_ev = x_ev @ true_w + rng.normal(scale=0.1, size=40)

    res1, w1 = fit_ridge_probe(x_tr, y_tr, x_ev, y_ev, alpha=0.5)
    res2, w2 = fit_ridge_probe(x_tr, y_tr, x_ev, y_ev, alpha=0.5)

    assert res1 == res2
    assert np.allclose(w1, w2)
    assert res1.eval_r2 > 0.95
    assert res1.eval_pearson_r > 0.97
