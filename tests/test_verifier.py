"""End-to-end tests for the deterministic case_study verifier (valid and defective cases)."""

from __future__ import annotations

import shutil
from collections.abc import Callable
from pathlib import Path

import yaml

from bioai_interp.protocol import DEFAULT_PROTOCOL_FILENAME, find_repo_root
from bioai_interp.verifier import verify_case_study


def test_valid_minimal_case_passes_static_and_clean_rerun(
    tmp_path: Path, build_valid_unit_case: Callable[..., Path]
) -> None:
    case_dir = build_valid_unit_case(tmp_path / "valid_case")
    report = verify_case_study(case_dir, rerun=True)
    assert report.passed is True, report.errors
    assert report.hypothesis_falsified is False
    assert any(c.name == "clean_rerun_determinism" and c.passed for c in report.checks)


def test_valid_causal_case_passes_with_causal_intervention(
    tmp_path: Path, build_valid_unit_case: Callable[..., Path]
) -> None:
    case_dir = build_valid_unit_case(
        tmp_path / "valid_causal",
        claim_type="causal",
        include_causal_control=True,
        causal_control_passed=True,
    )
    report = verify_case_study(case_dir, rerun=False)
    assert report.passed is True, report.errors


def test_rejects_altered_protocol_integrity(
    tmp_path: Path, build_valid_unit_case: Callable[..., Path]
) -> None:
    repo_root = find_repo_root()
    proto_copy = tmp_path / "protocol"
    shutil.copytree(repo_root / "protocol", proto_copy)
    case_dir = build_valid_unit_case(tmp_path / "case_proto", protocol_dir=proto_copy)

    md_path = proto_copy / DEFAULT_PROTOCOL_FILENAME
    md_path.write_text(md_path.read_text(encoding="utf-8") + "\nTampered.\n", encoding="utf-8")

    report = verify_case_study(case_dir, protocol_dir=proto_copy)
    assert report.passed is False
    assert any("protocol_integrity" in err for err in report.errors)


def test_rejects_missing_falsification_criteria(
    tmp_path: Path, build_valid_unit_case: Callable[..., Path]
) -> None:
    case_dir = build_valid_unit_case(tmp_path / "no_falsification")
    hyp_path = case_dir / "hypothesis.yaml"
    hyp = yaml.safe_load(hyp_path.read_text(encoding="utf-8"))
    hyp["falsification_criteria"] = []
    hyp_path.write_text(yaml.safe_dump(hyp, sort_keys=False), encoding="utf-8")

    report = verify_case_study(case_dir)
    assert report.passed is False
    assert any("schema_validation" in err for err in report.errors)


def test_rejects_missing_required_null_control(
    tmp_path: Path, build_valid_unit_case: Callable[..., Path]
) -> None:
    case_dir = build_valid_unit_case(tmp_path / "missing_control")
    bundle_path = case_dir / "evidence_bundle.yaml"
    bundle = yaml.safe_load(bundle_path.read_text(encoding="utf-8"))
    bundle["controls"] = [c for c in bundle["controls"] if c["control_type"] != "homology_split"]
    bundle_path.write_text(yaml.safe_dump(bundle, sort_keys=False), encoding="utf-8")

    report = verify_case_study(case_dir)
    assert report.passed is False
    assert any("homology_split" in err for err in report.errors)


def test_rejects_causal_claim_without_passing_causal_intervention(
    tmp_path: Path, build_valid_unit_case: Callable[..., Path]
) -> None:
    case_dir = build_valid_unit_case(tmp_path / "causal_slip")
    claims_path = case_dir / "claims.yaml"
    claims = yaml.safe_load(claims_path.read_text(encoding="utf-8"))
    claims["claims"][0]["claim_type"] = "causal"
    claims_path.write_text(yaml.safe_dump(claims, sort_keys=False), encoding="utf-8")

    report = verify_case_study(case_dir)
    assert report.passed is False
    assert any("causal claim" in err for err in report.errors)

    case_failed = build_valid_unit_case(
        tmp_path / "causal_failed",
        claim_type="causal",
        include_causal_control=True,
        causal_control_passed=False,
    )
    report_failed = verify_case_study(case_failed)
    assert report_failed.passed is False
    assert any("causal_intervention" in err for err in report_failed.errors)


def test_rejects_claim_metric_mismatch_and_tampered_artifact(
    tmp_path: Path, build_valid_unit_case: Callable[..., Path]
) -> None:
    case_dir = build_valid_unit_case(tmp_path / "mismatch")
    claims_path = case_dir / "claims.yaml"
    claims = yaml.safe_load(claims_path.read_text(encoding="utf-8"))
    claims["claims"][0]["reported_value"] = 0.999
    claims_path.write_text(yaml.safe_dump(claims, sort_keys=False), encoding="utf-8")

    report = verify_case_study(case_dir)
    assert report.passed is False
    assert any("reported 0.999" in err for err in report.errors)

    case_tamper = build_valid_unit_case(tmp_path / "tamper")
    m_path = case_tamper / "metrics.json"
    m_path.write_text(m_path.read_text(encoding="utf-8") + " ", encoding="utf-8")
    report_tamper = verify_case_study(case_tamper)
    assert report_tamper.passed is False
    assert any("artifact_digests" in err for err in report_tamper.errors)


def test_rejects_synthetic_data_for_biological_inference(
    tmp_path: Path, build_valid_unit_case: Callable[..., Path]
) -> None:
    case_dir = build_valid_unit_case(
        tmp_path / "fabricated_bio",
        claim_scope="biological_inference",
        is_public_real_data=False,
    )
    report = verify_case_study(case_dir)
    assert report.passed is False
    assert any("data_provenance_no_fabrication" in err for err in report.errors)


def test_falsified_hypothesis_requires_rejected_registry_and_no_positive_claims(
    tmp_path: Path, build_valid_unit_case: Callable[..., Path]
) -> None:
    case_dir = build_valid_unit_case(
        tmp_path / "falsified_unlogged",
        metrics_override={"eval_r2": 0.20},
    )
    report_fail = verify_case_study(case_dir)
    assert report_fail.passed is False
    assert report_fail.hypothesis_falsified is True
    assert any("falsified_hypothesis_logged" in err for err in report_fail.errors)

    rejected = {
        "rejected_hypotheses": [
            {
                "case_study_id": "unit_test_probe",
                "hypothesis_id": "h01_linear_readability",
                "falsified_by_criterion": "eval_r2 < 0.50",
                "observed_value": 0.20,
                "threshold": 0.50,
                "recorded_at": "2026-12-20",
                "summary": "Linear probe R^2 fell below Popperian falsification threshold.",
            }
        ]
    }
    (case_dir / "rejected_hypotheses.yaml").write_text(
        yaml.safe_dump(rejected, sort_keys=False), encoding="utf-8"
    )
    (case_dir / "claims.yaml").write_text(
        yaml.safe_dump(
            {
                "case_study_id": "unit_test_probe",
                "hypothesis_id": "h01_linear_readability",
                "claims": [],
            },
            sort_keys=False,
        ),
        encoding="utf-8",
    )

    report_ok = verify_case_study(case_dir)
    assert report_ok.passed is True, report_ok.errors
    assert report_ok.hypothesis_falsified is True


def test_rejects_nondeterministic_rerun_drift(
    tmp_path: Path, build_valid_unit_case: Callable[..., Path]
) -> None:
    case_dir = build_valid_unit_case(tmp_path / "drift_case")
    (case_dir / "run_experiment.py").write_text(
        "import argparse, json\n"
        "from pathlib import Path\n"
        "p = argparse.ArgumentParser(); p.add_argument('--out'); p.add_argument('--seed')\n"
        "a = p.parse_args(); Path(a.out).mkdir(parents=True, exist_ok=True)\n"
        "(Path(a.out) / 'metrics.json').write_text(json.dumps({'eval_r2': 0.123456, 'intervention_delta': -0.25}))\n",
        encoding="utf-8",
    )
    report = verify_case_study(case_dir, rerun=True)
    assert report.passed is False
    assert any("clean_rerun_determinism" in err for err in report.errors)
