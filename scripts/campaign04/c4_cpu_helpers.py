#!/usr/bin/env python3
"""Pure-CPU shared helpers for Campaign 04 case studies (cs16-cs19).

Uses strictly core `.venv` dependencies (stdlib, numpy, scipy, yaml, bioai_interp)
— zero torch, zero pandas, zero GPU.
"""

from __future__ import annotations

import importlib.util
import json
from pathlib import Path
from typing import Any

import numpy as np
import yaml

from bioai_interp.contracts import (
    ClaimRecord,
    ControlResult,
    DataSourceRecord,
    EvidenceBundle,
    HypothesisContract,
    IndependentValidationRecord,
    RejectedHypothesesRegistry,
    RejectedHypothesisEntry,
    load_yaml_model,
)
from bioai_interp.protocol import compute_protocol_sha256


def _load_c3_helpers() -> Any:
    c3_path = Path(__file__).resolve().parents[1] / "campaign03" / "c3_cpu_helpers.py"
    spec = importlib.util.spec_from_file_location("c3_cpu_helpers", c3_path)
    mod = importlib.util.module_from_spec(spec)
    assert spec and spec.loader
    spec.loader.exec_module(mod)
    return mod


_c3 = _load_c3_helpers()

read_csv_gz = _c3.read_csv_gz
fnum = _c3.fnum
sha256_file = _c3.sha256_file
auc_binary = _c3.auc_binary
spearman_perm_p = _c3.spearman_perm_p
cluster_signflip_p = _c3.cluster_signflip_p
two_sample_cluster_perm_p = _c3.two_sample_cluster_perm_p
composition_r2_lift_test = _c3.composition_r2_lift_test
prior_baseline_control = _c3.prior_baseline_control
comp_vec_from_row = _c3.comp_vec_from_row
group_mean_by_key = _c3.group_mean_by_key
default_c4_data_sources = _c3.default_c3_data_sources
verify_c4_split = _c3.verify_c3_split

MUT_CLASSES_12: tuple[str, ...] = (
    "A>C", "A>G", "A>T",
    "C>A", "C>G", "C>T",
    "G>A", "G>C", "G>T",
    "T>A", "T>C", "T>G",
)


def spectrum_vec_from_row(manifest_row: dict[str, str], spec_row: dict[str, str]) -> list[float]:
    """Build combined sequence composition + 12-class SNV + CpG mutational-spectrum vector."""
    mut = spec_row.get("mut_type", "")
    # Drop one reference class ("T>G") to avoid exact collinearity with intercept
    mut_ohe = [1.0 if mut == m else 0.0 for m in MUT_CLASSES_12[:-1]]
    delta_gc = fnum(spec_row.get("delta_gc_base"))
    is_cpg = fnum(spec_row.get("is_cpg_site"))
    is_cpg_deam = fnum(spec_row.get("is_cpg_deam"))
    return comp_vec_from_row(manifest_row) + mut_ohe + [
        delta_gc if np.isfinite(delta_gc) else 0.0,
        is_cpg if np.isfinite(is_cpg) else 0.0,
        is_cpg_deam if np.isfinite(is_cpg_deam) else 0.0,
    ]


def ridge_dual_predict(
    X_tr: np.ndarray,
    y_tr: np.ndarray,
    X_ev: np.ndarray,
    *,
    alpha: float = 5000.0,
) -> np.ndarray:
    """Standardized dual-form Ridge regression (pure NumPy, exact for d >> n)."""
    mu = X_tr.mean(axis=0)
    sd = X_tr.std(axis=0)
    sd = np.where(sd < 1e-8, 1.0, sd)
    Xt = (X_tr - mu) / sd
    Xe = (X_ev - mu) / sd
    ym = float(y_tr.mean())
    yc = y_tr - ym
    n = Xt.shape[0]
    K = Xt @ Xt.T
    K[np.diag_indices(n)] += alpha
    dual_w = np.linalg.solve(K, yc)
    w = Xt.T @ dual_w
    return Xe @ w + ym


def apply_saved_probe(X: np.ndarray, probes: np.lib.npyio.NpzFile, prefix: str) -> np.ndarray:
    """Apply a frozen exploration-fitted standardized linear probe."""
    w = probes[f"{prefix}_w"].astype(np.float64)
    mu = probes[f"{prefix}_mu"].astype(np.float64)
    sd = probes[f"{prefix}_sd"].astype(np.float64)
    b = float(probes[f"{prefix}_b"].flat[0])
    return ((X.astype(np.float64) - mu) / sd) @ w + b


def write_c4_governance_outputs(
    *,
    case_dir: Path,
    out_dir: Path,
    repo_root: Path,
    case_study_id: str,
    hypothesis_id: str,
    seed: int,
    metrics: dict[str, Any],
    controls: list[ControlResult],
    data_sources: list[DataSourceRecord],
    corroborated_claims: list[ClaimRecord],
    indep_val: IndependentValidationRecord | None = None,
) -> list[str]:
    """Evaluate hypothesis falsification criteria and write metrics/bundle/claims/rejected."""
    out_dir.mkdir(parents=True, exist_ok=True)
    metrics_path = out_dir / "metrics.json"
    metrics_path.write_text(json.dumps(metrics, indent=2) + "\n", encoding="utf-8")

    hypothesis = load_yaml_model(case_dir / "hypothesis.yaml", HypothesisContract)
    triggered: list[tuple[str, float, float, str]] = []
    for crit in hypothesis.falsification_criteria:
        obs = float(metrics[crit.metric])
        if not np.isfinite(obs) or crit.is_falsified(obs):
            triggered.append(
                (f"{crit.metric} {crit.operator.value} {crit.threshold}", obs, float(crit.threshold), crit.rationale)
            )

    rej_path = out_dir / "rejected_hypotheses.yaml"
    if triggered:
        rej_reg = RejectedHypothesesRegistry(
            rejected_hypotheses=[
                RejectedHypothesisEntry(
                    case_study_id=case_study_id,
                    hypothesis_id=hypothesis_id,
                    falsified_by_criterion=cs,
                    observed_value=obs if np.isfinite(obs) else -999.0,
                    threshold=thr,
                    recorded_at="2026-12-22",
                    summary=f"Falsified on held-out validation ({cs}; observed={obs:.6f}). {rat}",
                )
                for cs, obs, thr, rat in triggered
            ]
        )
        rej_path.write_text(yaml.safe_dump(rej_reg.model_dump(mode="json"), sort_keys=False), encoding="utf-8")
        claims_out: list[ClaimRecord] = []
    else:
        if rej_path.is_file():
            rej_path.unlink()
        claims_out = corroborated_claims

    claims_payload = {
        "case_study_id": case_study_id,
        "hypothesis_id": hypothesis_id,
        "claims": [c.model_dump(mode="json") for c in claims_out],
    }
    (out_dir / "claims.yaml").write_text(yaml.safe_dump(claims_payload, sort_keys=False), encoding="utf-8")

    proto_sha = compute_protocol_sha256(repo_root / "protocol" / "PROTOCOL.md")
    bundle = EvidenceBundle(
        case_study_id=case_study_id,
        hypothesis_id=hypothesis_id,
        protocol_version="1.0.0",
        protocol_sha256=proto_sha,
        seed=seed,
        claim_scope="biological_inference",
        reproduce_command=["{python}", "run_experiment.py", "--out", "{out_dir}", "--seed", "{seed}"],
        metrics_file="metrics.json",
        artifacts=[{"path": "metrics.json", "sha256": sha256_file(metrics_path)}],
        controls=controls,
        data_provenance=data_sources,
        independent_validation=indep_val
        or IndependentValidationRecord(performed=False, notes="Pending adversarial audit."),
    )
    (out_dir / "evidence_bundle.yaml").write_text(
        yaml.safe_dump(bundle.model_dump(mode="json"), sort_keys=False), encoding="utf-8"
    )
    return [t[0] for t in triggered]
