"""Framework-agnostic activation storage, intervention specs, and lightweight linear probes.

Requires only NumPy and Pydantic so biological AI adapters (PyTorch, JAX, ONNX, API-cached
representations) can share a deterministic, CPU-first mechanistic interpretability interface.
"""

from __future__ import annotations

import json
from collections.abc import Mapping, Sequence
from enum import StrEnum
from pathlib import Path
from typing import Protocol, runtime_checkable

import numpy as np
from pydantic import BaseModel, Field

from bioai_interp.protocol import compute_file_sha256


class InterventionKind(StrEnum):
    """Canonical mechanistic intervention operations on hidden representations."""

    ZERO_ABLATION = "zero_ablation"
    MEAN_ABLATION = "mean_ablation"
    ACTIVATION_PATCH = "activation_patch"
    DIRECTIONAL_STEERING = "directional_steering"


class InterventionSpec(BaseModel):
    """Serializable specification for a mechanistic intervention at a target layer."""

    layer_name: str = Field(min_length=1)
    kind: InterventionKind
    unit_indices: list[int] | None = None
    alpha: float = 1.0
    notes: str = ""


class ActivationMetadata(BaseModel):
    """Sidecar metadata persisted alongside an NPZ activation cache."""

    model_id: str = Field(min_length=1)
    case_study_id: str = Field(min_length=1)
    seed: int = Field(ge=0)
    layer_shapes: dict[str, list[int]]
    layer_dtypes: dict[str, str]
    npz_sha256: str
    extra: dict[str, str | int | float | bool] = Field(default_factory=dict)


class ActivationStore:
    """Portable, SHA-256-verified NPZ + JSON storage for extracted model activations."""

    @staticmethod
    def meta_path_for(npz_path: Path) -> Path:
        return npz_path.with_suffix(".meta.json")

    @classmethod
    def save(
        cls,
        npz_path: Path,
        activations: Mapping[str, np.ndarray],
        *,
        model_id: str,
        case_study_id: str,
        seed: int,
        extra: Mapping[str, str | int | float | bool] | None = None,
    ) -> ActivationMetadata:
        if not activations:
            raise ValueError("activations mapping must be non-empty.")

        npz_path.parent.mkdir(parents=True, exist_ok=True)
        arrays = {name: np.asarray(arr) for name, arr in activations.items()}
        np.savez(npz_path, **arrays)

        digest = compute_file_sha256(npz_path)
        meta = ActivationMetadata(
            model_id=model_id,
            case_study_id=case_study_id,
            seed=seed,
            layer_shapes={name: list(arr.shape) for name, arr in arrays.items()},
            layer_dtypes={name: str(arr.dtype) for name, arr in arrays.items()},
            npz_sha256=digest,
            extra=dict(extra or {}),
        )
        cls.meta_path_for(npz_path).write_text(
            json.dumps(meta.model_dump(), indent=2, sort_keys=True) + "\n",
            encoding="utf-8",
        )
        return meta

    @classmethod
    def load(
        cls,
        npz_path: Path,
        *,
        verify_sha256: bool = True,
    ) -> tuple[dict[str, np.ndarray], ActivationMetadata]:
        meta_path = cls.meta_path_for(npz_path)
        if not npz_path.is_file():
            raise FileNotFoundError(f"Activation archive not found: {npz_path}")
        if not meta_path.is_file():
            raise FileNotFoundError(f"Activation metadata sidecar not found: {meta_path}")

        meta = ActivationMetadata.model_validate_json(meta_path.read_text(encoding="utf-8"))
        if verify_sha256:
            actual = compute_file_sha256(npz_path)
            if actual != meta.npz_sha256:
                raise ValueError(
                    f"Activation archive integrity failure for {npz_path.name}: "
                    f"expected {meta.npz_sha256}, got {actual}."
                )

        with np.load(npz_path, allow_pickle=False) as archive:
            loaded = {name: np.array(archive[name]) for name in archive.files}

        for layer_name, expected_shape in meta.layer_shapes.items():
            if layer_name not in loaded:
                raise ValueError(f"Missing expected layer '{layer_name}' in {npz_path.name}.")
            if list(loaded[layer_name].shape) != expected_shape:
                raise ValueError(
                    f"Shape mismatch for layer '{layer_name}': "
                    f"expected {expected_shape}, got {list(loaded[layer_name].shape)}."
                )

        return loaded, meta


def apply_numpy_intervention(
    activations: np.ndarray,
    spec: InterventionSpec,
    *,
    patch_values: np.ndarray | None = None,
    steering_vector: np.ndarray | None = None,
) -> np.ndarray:
    """Apply a deterministic mechanistic intervention along the last feature axis."""
    out = np.array(activations, dtype=np.float64, copy=True)
    if out.ndim < 1:
        raise ValueError("activations must have at least 1 dimension.")

    feature_dim = out.shape[-1]
    if spec.unit_indices is not None:
        idx = np.asarray(spec.unit_indices, dtype=np.int64)
        if idx.size == 0:
            raise ValueError("unit_indices must be non-empty when provided.")
        if np.any(idx < 0) or np.any(idx >= feature_dim):
            raise IndexError(f"unit_indices out of bounds for feature dimension {feature_dim}.")
    else:
        idx = None

    if spec.kind == InterventionKind.ZERO_ABLATION:
        if idx is None:
            out[...] = 0.0
        else:
            out[..., idx] = 0.0
        return out

    if spec.kind == InterventionKind.MEAN_ABLATION:
        reduce_axes = tuple(range(out.ndim - 1))
        means = np.mean(out, axis=reduce_axes, keepdims=True) if reduce_axes else out
        if idx is None:
            out[...] = means
        else:
            out[..., idx] = means[..., idx]
        return out

    if spec.kind == InterventionKind.ACTIVATION_PATCH:
        if patch_values is None:
            raise ValueError("patch_values is required for activation_patch.")
        patch = np.asarray(patch_values, dtype=np.float64)
        if patch.shape != out.shape:
            raise ValueError(
                f"patch_values shape {patch.shape} must match activations shape {out.shape}."
            )
        if idx is None:
            out[...] = patch
        else:
            out[..., idx] = patch[..., idx]
        return out

    if spec.kind == InterventionKind.DIRECTIONAL_STEERING:
        if steering_vector is None:
            raise ValueError("steering_vector is required for directional_steering.")
        vec = np.asarray(steering_vector, dtype=np.float64).ravel()
        if idx is None:
            if vec.shape[0] != feature_dim:
                raise ValueError(
                    f"steering_vector length {vec.shape[0]} must match feature_dim {feature_dim}."
                )
            out = out + (spec.alpha * vec)
        else:
            if vec.shape[0] == feature_dim:
                out[..., idx] = out[..., idx] + (spec.alpha * vec[idx])
            elif vec.shape[0] == idx.size:
                out[..., idx] = out[..., idx] + (spec.alpha * vec)
            else:
                raise ValueError(
                    "steering_vector length must match either feature_dim or len(unit_indices)."
                )
        return out

    raise ValueError(f"Unsupported intervention kind: {spec.kind}")


class RidgeProbeResult(BaseModel):
    """Deterministic linear readability probe summary (correlational evidence only)."""

    alpha: float
    train_r2: float
    eval_r2: float
    eval_pearson_r: float
    weight_l2_norm: float
    n_train: int
    n_eval: int
    n_features: int


def fit_ridge_probe(
    X_train: np.ndarray,
    y_train: np.ndarray,
    X_eval: np.ndarray,
    y_eval: np.ndarray,
    *,
    alpha: float = 1.0,
) -> tuple[RidgeProbeResult, np.ndarray]:
    """Fit a deterministic SVD closed-form ridge linear probe in pure NumPy."""
    if alpha < 0.0:
        raise ValueError("alpha must be >= 0.")
    x_tr = np.atleast_2d(np.asarray(X_train, dtype=np.float64))
    y_tr = np.asarray(y_train, dtype=np.float64).ravel()
    x_ev = np.atleast_2d(np.asarray(X_eval, dtype=np.float64))
    y_ev = np.asarray(y_eval, dtype=np.float64).ravel()

    if x_tr.shape[0] != y_tr.shape[0] or x_ev.shape[0] != y_ev.shape[0]:
        raise ValueError("Feature matrix and target vector must have matching sample counts.")
    if x_tr.shape[1] != x_ev.shape[1]:
        raise ValueError("X_train and X_eval must have identical feature dimensions.")

    x_mean = np.mean(x_tr, axis=0, keepdims=True)
    y_mean = float(np.mean(y_tr))
    xc_tr = x_tr - x_mean
    yc_tr = y_tr - y_mean
    xc_ev = x_ev - x_mean

    u, s, vt = np.linalg.svd(xc_tr, full_matrices=False)
    denom = (s**2) + float(alpha)
    weights = vt.T @ ((s / denom) * (u.T @ yc_tr))

    pred_tr = (xc_tr @ weights) + y_mean
    pred_ev = (xc_ev @ weights) + y_mean

    def _r2(yt: np.ndarray, yp: np.ndarray) -> float:
        tot = float(np.sum((yt - np.mean(yt)) ** 2))
        if tot <= 0.0:
            return 0.0
        return float(1.0 - (np.sum((yt - yp) ** 2) / tot))

    std_y = float(np.std(y_ev))
    std_p = float(np.std(pred_ev))
    pearson_r = float(np.corrcoef(y_ev, pred_ev)[0, 1]) if (std_y > 0.0 and std_p > 0.0) else 0.0

    result = RidgeProbeResult(
        alpha=float(alpha),
        train_r2=_r2(y_tr, pred_tr),
        eval_r2=_r2(y_ev, pred_ev),
        eval_pearson_r=pearson_r,
        weight_l2_norm=float(np.linalg.norm(weights)),
        n_train=int(x_tr.shape[0]),
        n_eval=int(x_ev.shape[0]),
        n_features=int(x_tr.shape[1]),
    )
    return result, weights


@runtime_checkable
class InterventionHook(Protocol):
    """Protocol for framework-specific activation intervention hooks."""

    spec: InterventionSpec

    def __call__(self, layer_name: str, activations: np.ndarray) -> np.ndarray:
        """Transform activations during a forward pass."""
        ...


@runtime_checkable
class ModelAdapter(Protocol):
    """Framework-agnostic adapter boundary for biological AI models (pLM, DNA-LM, structure)."""

    model_id: str

    def list_layers(self) -> Sequence[str]:
        """Return addressable layer/module names exposed for probing and intervention."""
        ...

    def extract_activations(
        self,
        inputs: Sequence[str],
        layers: Sequence[str],
    ) -> dict[str, np.ndarray]:
        """Extract NumPy activation arrays for the requested layers."""
        ...

    def run_with_interventions(
        self,
        inputs: Sequence[str],
        interventions: Sequence[InterventionHook],
    ) -> np.ndarray:
        """Run forward evaluation under one or more activation interventions."""
        ...
