"""Shared pytest fixtures for synthetic unit-test case_study verification."""

from __future__ import annotations

import json
from collections.abc import Callable
from pathlib import Path
from typing import Any

import numpy as np
import pytest
import yaml

from bioai_interp.protocol import compute_file_sha256, verify_protocol_integrity

_DETERMINISTIC_RUNNER_CODE = """\
import argparse
import json
from pathlib import Path
import numpy as np


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", required=True)
    parser.add_argument("--seed", type=int, required=True)
    args = parser.parse_args()

    rng = np.random.default_rng(args.seed)
    sample = rng.normal(loc=0.80, scale=0.01, size=200)
    metrics = {
        "eval_r2": round(float(np.mean(sample)), 6),
        "intervention_delta": -0.25,
    }
    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "metrics.json").write_text(
        json.dumps(metrics, indent=2, sort_keys=True) + "\\n",
        encoding="utf-8",
    )


if __name__ == "__main__":
    main()
"""


def create_valid_unit_case(
    case_dir: Path,
    *,
    claim_type: str = "correlational",
    claim_scope: str = "algorithmic_sanity_check",
    is_public_real_data: bool = False,
    metrics_override: dict[str, Any] | None = None,
    include_causal_control: bool = False,
    causal_control_passed: bool = True,
    protocol_dir: Path | None = None,
) -> Path:
    """Create a minimal synthetic unit-test case_study directory for verifier tests."""
    case_dir.mkdir(parents=True, exist_ok=True)
    proto = verify_protocol_integrity(protocol_dir)
    assert proto.valid and proto.protocol_version and proto.actual_sha256

    runner_path = case_dir / "run_experiment.py"
    runner_path.write_text(_DETERMINISTIC_RUNNER_CODE, encoding="utf-8")

    rng = np.random.default_rng(42)
    sample = rng.normal(loc=0.80, scale=0.01, size=200)
    metrics: dict[str, Any] = {
        "eval_r2": round(float(np.mean(sample)), 6),
        "intervention_delta": -0.25,
    }
    if metrics_override:
        metrics.update(metrics_override)

    metrics_path = case_dir / "metrics.json"
    metrics_path.write_text(json.dumps(metrics, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    metrics_sha = compute_file_sha256(metrics_path)

    required_controls = [
        "random_weights",
        "label_shuffle",
        "composition_null",
        "homology_split",
        "prior_baseline",
    ]
    if claim_type == "causal":
        required_controls.append("causal_intervention")

    hypothesis = {
        "case_study_id": "unit_test_probe",
        "hypothesis_id": "h01_linear_readability",
        "title": "Synthetic algorithmic sanity check for deterministic verifier",
        "protocol_version": proto.protocol_version,
        "seed": 42,
        "claim_type": claim_type,
        "model_target": "synthetic_linear_model_layer0",
        "biological_property": "unit_test_latent_property",
        "primary_metric": "eval_r2",
        "falsification_criteria": [
            {
                "metric": "eval_r2",
                "operator": "lt",
                "threshold": 0.50,
                "rationale": "Falsify if out-of-sample R^2 drops below 0.50.",
            }
        ],
        "required_controls": required_controls,
    }
    (case_dir / "hypothesis.yaml").write_text(
        yaml.safe_dump(hypothesis, sort_keys=False), encoding="utf-8"
    )

    data_gaps = {
        "case_study_id": "unit_test_probe",
        "checked_at": "2026-12-20",
        "gaps": [],
    }
    (case_dir / "data_gaps.yaml").write_text(
        yaml.safe_dump(data_gaps, sort_keys=False), encoding="utf-8"
    )

    controls: list[dict[str, Any]] = [
        {
            "control_type": "random_weights",
            "passed": True,
            "metric_name": "eval_r2",
            "observed_value": metrics["eval_r2"],
            "null_value": 0.05,
            "p_value": 0.001,
        },
        {
            "control_type": "label_shuffle",
            "passed": True,
            "metric_name": "eval_r2",
            "observed_value": metrics["eval_r2"],
            "null_value": 0.01,
            "p_value": 0.001,
        },
        {
            "control_type": "composition_null",
            "passed": True,
            "metric_name": "r2_incremental_over_composition",
            "observed_value": metrics["eval_r2"],
            "null_value": 0.20,
            "p_value": 0.002,
        },
        {
            "control_type": "homology_split",
            "passed": True,
            "metric_name": "cluster_overlap_count",
            "observed_value": 0.0,
            "null_value": 0.0,
        },
        {
            "control_type": "prior_baseline",
            "passed": True,
            "metric_name": "brier_skill_score",
            "observed_value": 0.62,
            "null_value": 0.0,
        },
    ]
    if include_causal_control or claim_type == "causal":
        controls.append(
            {
                "control_type": "causal_intervention",
                "passed": causal_control_passed,
                "metric_name": "intervention_delta",
                "observed_value": -0.25,
                "null_value": -0.01,
                "p_value": 0.001 if causal_control_passed else 0.45,
            }
        )

    evidence_bundle = {
        "case_study_id": "unit_test_probe",
        "hypothesis_id": "h01_linear_readability",
        "protocol_version": proto.protocol_version,
        "protocol_sha256": proto.actual_sha256,
        "seed": 42,
        "claim_scope": claim_scope,
        "reproduce_command": [
            "{python}",
            "run_experiment.py",
            "--out",
            "{out_dir}",
            "--seed",
            "{seed}",
        ],
        "metrics_file": "metrics.json",
        "artifacts": [{"path": "metrics.json", "sha256": metrics_sha}],
        "controls": controls,
        "data_provenance": [
            {
                "name": "synthetic_gaussian_fixture"
                if not is_public_real_data
                else "uniprot_public_mock",
                "source_url_or_accession": "unit_test_in_memory"
                if not is_public_real_data
                else "https://rest.uniprot.org",
                "is_public_real_data": is_public_real_data,
                "license": "CC0-1.0",
            }
        ],
        "independent_validation": {
            "performed": True,
            "validator_role": "independent_validator",
            "notes": "Verified with unit-test fixture.",
        },
    }
    (case_dir / "evidence_bundle.yaml").write_text(
        yaml.safe_dump(evidence_bundle, sort_keys=False), encoding="utf-8"
    )

    claims = {
        "case_study_id": "unit_test_probe",
        "hypothesis_id": "h01_linear_readability",
        "claims": [
            {
                "claim_id": "c01",
                "claim_type": claim_type,
                "statement": "Unit test linear readability metric matches artifact.",
                "metric_key": "eval_r2",
                "reported_value": metrics["eval_r2"],
                "tolerance": 1e-6,
                "supporting_artifact": "metrics.json",
            }
        ],
    }
    (case_dir / "claims.yaml").write_text(
        yaml.safe_dump(claims, sort_keys=False), encoding="utf-8"
    )
    return case_dir


@pytest.fixture
def build_valid_unit_case() -> Callable[..., Path]:
    return create_valid_unit_case
