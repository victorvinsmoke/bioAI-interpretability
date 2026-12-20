"""Deterministic end-to-end verifier for biological AI mechanistic interpretability case studies."""

from __future__ import annotations

import math
import os
import re
import subprocess
import sys
import tempfile
from pathlib import Path

from pydantic import BaseModel, Field, ValidationError

from bioai_interp.contracts import (
    ClaimScope,
    ClaimSheet,
    ClaimType,
    ControlType,
    DataGapRegistry,
    EvidenceBundle,
    HypothesisContract,
    RejectedHypothesesRegistry,
    load_json_dict,
    load_yaml_model,
)
from bioai_interp.protocol import compute_file_sha256, verify_protocol_integrity

_ABSOLUTE_HOME_RE = re.compile(r"(?:/home/[A-Za-z0-9._-]+|/Users/[A-Za-z0-9._-]+|[A-Za-z]:\\[A-Za-z0-9._-]+)")


class CheckResult(BaseModel):
    """Outcome of one deterministic verification rule."""

    name: str
    passed: bool
    detail: str


class VerificationReport(BaseModel):
    """Complete machine-readable verification report for a case_study directory."""

    case_dir: str
    passed: bool
    hypothesis_falsified: bool = False
    checks: list[CheckResult] = Field(default_factory=list)
    errors: list[str] = Field(default_factory=list)
    warnings: list[str] = Field(default_factory=list)
    triggered_falsification_criteria: list[str] = Field(default_factory=list)


def _record(
    checks: list[CheckResult],
    errors: list[str],
    name: str,
    passed: bool,
    detail: str,
) -> None:
    checks.append(CheckResult(name=name, passed=passed, detail=detail))
    if not passed:
        errors.append(f"[{name}] {detail}")


def _resolve_reproduce_command(
    template: list[str],
    *,
    out_dir: Path,
    seed: int,
) -> list[str]:
    rendered: list[str] = []
    for token in template:
        if token == "{python}":
            rendered.append(sys.executable)
        else:
            rendered.append(
                token.replace("{python}", sys.executable)
                .replace("{out_dir}", str(out_dir))
                .replace("{seed}", str(seed))
            )
    return rendered


def verify_case_study(
    case_dir: Path,
    *,
    protocol_dir: Path | None = None,
    rerun: bool = False,
    rerun_tolerance: float = 1e-6,
    rerun_timeout_seconds: int = 120,
) -> VerificationReport:
    """Deterministically verify protocol integrity, contracts, null controls, artifacts, and claims."""
    resolved_case = case_dir.resolve()
    checks: list[CheckResult] = []
    errors: list[str] = []
    warnings: list[str] = []
    triggered_criteria: list[str] = []
    hypothesis_falsified = False

    if not resolved_case.is_dir():
        _record(checks, errors, "case_directory", False, f"Case directory not found: {resolved_case}")
        return VerificationReport(
            case_dir=str(resolved_case),
            passed=False,
            checks=checks,
            errors=errors,
        )

    # 1. Frozen protocol integrity
    proto = verify_protocol_integrity(protocol_dir)
    _record(checks, errors, "protocol_integrity", proto.valid, proto.message)
    if not proto.valid:
        return VerificationReport(
            case_dir=str(resolved_case),
            passed=False,
            checks=checks,
            errors=errors,
        )

    # 2. Load and validate required contract files
    required_files = {
        "hypothesis": resolved_case / "hypothesis.yaml",
        "data_gaps": resolved_case / "data_gaps.yaml",
        "evidence_bundle": resolved_case / "evidence_bundle.yaml",
        "claims": resolved_case / "claims.yaml",
    }
    missing_files = [name for name, path in required_files.items() if not path.is_file()]
    if missing_files:
        _record(
            checks,
            errors,
            "required_files",
            False,
            f"Missing required case files: {', '.join(missing_files)}",
        )
        return VerificationReport(
            case_dir=str(resolved_case),
            passed=False,
            checks=checks,
            errors=errors,
        )
    _record(checks, errors, "required_files", True, "All required contract files present.")

    try:
        hypothesis = load_yaml_model(required_files["hypothesis"], HypothesisContract)
        data_gaps = load_yaml_model(required_files["data_gaps"], DataGapRegistry)
        bundle = load_yaml_model(required_files["evidence_bundle"], EvidenceBundle)
        claim_sheet = load_yaml_model(required_files["claims"], ClaimSheet)
    except (ValidationError, ValueError, OSError) as exc:
        _record(checks, errors, "schema_validation", False, f"Contract validation failed: {exc}")
        return VerificationReport(
            case_dir=str(resolved_case),
            passed=False,
            checks=checks,
            errors=errors,
        )
    _record(checks, errors, "schema_validation", True, "All YAML contracts conform to schemas.")

    # 3. Cross-file identity & frozen protocol hash binding
    id_matches = (
        hypothesis.case_study_id == bundle.case_study_id == claim_sheet.case_study_id == data_gaps.case_study_id
        and hypothesis.hypothesis_id == bundle.hypothesis_id == claim_sheet.hypothesis_id
        and hypothesis.seed == bundle.seed
    )
    _record(
        checks,
        errors,
        "identity_and_seed_consistency",
        id_matches,
        "case_study_id, hypothesis_id, and seed match across all contract files."
        if id_matches
        else "Mismatch in case_study_id, hypothesis_id, or seed across contract files.",
    )

    proto_binding_ok = (
        hypothesis.protocol_version == proto.protocol_version
        and bundle.protocol_version == proto.protocol_version
        and bundle.protocol_sha256 == proto.actual_sha256
    )
    _record(
        checks,
        errors,
        "protocol_binding",
        proto_binding_ok,
        f"Evidence bundle bound to Protocol v{proto.protocol_version} ({proto.actual_sha256[:12]}...)."
        if proto_binding_ok
        else (
            "Protocol version or SHA-256 mismatch between frozen protocol and evidence bundle: "
            f"expected v{proto.protocol_version}/{proto.actual_sha256}, "
            f"got hypothesis v{hypothesis.protocol_version}, bundle v{bundle.protocol_version}/{bundle.protocol_sha256}."
        ),
    )

    # 4. Data provenance / anti-fabrication guard
    if bundle.claim_scope == ClaimScope.BIOLOGICAL_INFERENCE:
        non_real = [src.name for src in bundle.data_provenance if not src.is_public_real_data]
        _record(
            checks,
            errors,
            "data_provenance_no_fabrication",
            len(non_real) == 0,
            "All biological_inference sources are declared public real data."
            if not non_real
            else (
                "Biological inference cannot rely on non-real/synthetic datasets: "
                + ", ".join(non_real)
            ),
        )
    else:
        _record(
            checks,
            errors,
            "data_provenance_no_fabrication",
            True,
            "Explicitly scoped as algorithmic_sanity_check (non-biological unit validation).",
        )

    # 5. Reproduce command portability check
    bad_cmd_tokens = [tok for tok in bundle.reproduce_command if _ABSOLUTE_HOME_RE.search(tok)]
    _record(
        checks,
        errors,
        "portable_reproduce_command",
        len(bad_cmd_tokens) == 0,
        "Reproduce command contains no machine-specific absolute paths."
        if not bad_cmd_tokens
        else f"Reproduce command contains non-portable paths: {bad_cmd_tokens}",
    )

    # 6. Mandatory null controls audit
    control_map = {ctrl.control_type: ctrl for ctrl in bundle.controls}
    missing_controls = [
        req.value for req in hypothesis.required_controls if req not in control_map
    ]
    _record(
        checks,
        errors,
        "required_controls_present",
        len(missing_controls) == 0,
        "All required null controls are recorded in evidence_bundle.yaml."
        if not missing_controls
        else f"Missing required null controls: {', '.join(missing_controls)}",
    )

    # 7. Artifact SHA-256 digest verification
    verified_artifacts: set[str] = set()
    artifact_mismatches: list[str] = []
    for artifact in bundle.artifacts:
        target = (resolved_case / artifact.path).resolve()
        try:
            target.relative_to(resolved_case)
        except ValueError:
            artifact_mismatches.append(f"{artifact.path} (escapes case directory)")
            continue
        if not target.is_file():
            artifact_mismatches.append(f"{artifact.path} (missing)")
            continue
        actual_sha = compute_file_sha256(target)
        if actual_sha != artifact.sha256:
            artifact_mismatches.append(
                f"{artifact.path} (expected {artifact.sha256[:12]}..., got {actual_sha[:12]}...)"
            )
            continue
        verified_artifacts.add(artifact.path)

    _record(
        checks,
        errors,
        "artifact_digests",
        len(artifact_mismatches) == 0,
        f"Verified SHA-256 digests for {len(verified_artifacts)} artifact(s)."
        if not artifact_mismatches
        else "Artifact digest verification failed: " + "; ".join(artifact_mismatches),
    )

    # 8. Load metrics.json and verify primary metric presence
    metrics_path = (resolved_case / bundle.metrics_file).resolve()
    if not metrics_path.is_file():
        _record(checks, errors, "metrics_file", False, f"Metrics file not found: {bundle.metrics_file}")
        return VerificationReport(
            case_dir=str(resolved_case),
            passed=False,
            checks=checks,
            errors=errors,
            warnings=warnings,
        )

    try:
        metrics = load_json_dict(metrics_path)
    except (ValueError, OSError) as exc:
        _record(checks, errors, "metrics_file", False, f"Failed to parse {bundle.metrics_file}: {exc}")
        return VerificationReport(
            case_dir=str(resolved_case),
            passed=False,
            checks=checks,
            errors=errors,
            warnings=warnings,
        )

    primary_present = hypothesis.primary_metric in metrics and isinstance(
        metrics[hypothesis.primary_metric], (int, float)
    )
    _record(
        checks,
        errors,
        "primary_metric_present",
        primary_present,
        f"Primary metric '{hypothesis.primary_metric}' found in {bundle.metrics_file}."
        if primary_present
        else f"Primary metric '{hypothesis.primary_metric}' missing or non-numeric in {bundle.metrics_file}.",
    )

    # 9. Evaluate Popperian falsification criteria
    missing_criterion_metrics: list[str] = []
    for criterion in hypothesis.falsification_criteria:
        if criterion.metric not in metrics or not isinstance(metrics[criterion.metric], (int, float)):
            missing_criterion_metrics.append(criterion.metric)
            continue
        obs = float(metrics[criterion.metric])
        if criterion.is_falsified(obs):
            triggered_criteria.append(
                f"{criterion.metric} ({obs}) {criterion.operator.value} {criterion.threshold}"
            )

    _record(
        checks,
        errors,
        "falsification_metrics_available",
        len(missing_criterion_metrics) == 0,
        "All falsification-criterion metrics are present in metrics.json."
        if not missing_criterion_metrics
        else f"Missing metrics for falsification criteria: {', '.join(missing_criterion_metrics)}",
    )

    hypothesis_falsified = len(triggered_criteria) > 0
    if hypothesis_falsified:
        rej_path = resolved_case / "rejected_hypotheses.yaml"
        logged_rejection = False
        if rej_path.is_file():
            try:
                rej_registry = load_yaml_model(rej_path, RejectedHypothesesRegistry)
                logged_rejection = any(
                    entry.case_study_id == hypothesis.case_study_id
                    and entry.hypothesis_id == hypothesis.hypothesis_id
                    for entry in rej_registry.rejected_hypotheses
                )
            except (ValidationError, ValueError, OSError) as exc:
                warnings.append(f"Could not parse rejected_hypotheses.yaml: {exc}")

        _record(
            checks,
            errors,
            "falsified_hypothesis_logged",
            logged_rejection,
            "Falsified hypothesis is properly recorded in rejected_hypotheses.yaml."
            if logged_rejection
            else (
                "Falsification criteria triggered ("
                + "; ".join(triggered_criteria)
                + ") but hypothesis is not recorded in rejected_hypotheses.yaml."
            ),
        )
        _record(
            checks,
            errors,
            "no_positive_claims_when_falsified",
            len(claim_sheet.claims) == 0,
            "No unsupported positive claims reported for falsified hypothesis."
            if len(claim_sheet.claims) == 0
            else "Falsified hypothesis cannot retain supported positive claims in claims.yaml.",
        )

    # 10. Claim-to-artifact correspondence and causal-vs-correlational barrier
    claim_issues: list[str] = []
    causal_control = control_map.get(ControlType.CAUSAL_INTERVENTION)
    for claim in claim_sheet.claims:
        if claim.supporting_artifact not in verified_artifacts:
            claim_issues.append(
                f"{claim.claim_id}: supporting_artifact '{claim.supporting_artifact}' is not a verified artifact"
            )
        if claim.metric_key not in metrics or not isinstance(metrics[claim.metric_key], (int, float)):
            claim_issues.append(
                f"{claim.claim_id}: metric_key '{claim.metric_key}' missing or non-numeric in {bundle.metrics_file}"
            )
        else:
            actual_val = float(metrics[claim.metric_key])
            if not math.isclose(claim.reported_value, actual_val, rel_tol=0.0, abs_tol=claim.tolerance):
                claim_issues.append(
                    f"{claim.claim_id}: reported {claim.reported_value} != actual {actual_val} "
                    f"(tolerance={claim.tolerance})"
                )
        if claim.claim_type == ClaimType.CAUSAL:
            if hypothesis.claim_type != ClaimType.CAUSAL:
                claim_issues.append(
                    f"{claim.claim_id}: causal claim prohibited under correlational HypothesisContract"
                )
            elif causal_control is None or not causal_control.passed:
                claim_issues.append(
                    f"{claim.claim_id}: causal claim lacks a passing 'causal_intervention' control"
                )

    _record(
        checks,
        errors,
        "claims_correspondence_and_epistemic_boundary",
        len(claim_issues) == 0,
        f"Verified {len(claim_sheet.claims)} claim(s) against metrics, artifacts, and epistemic boundaries."
        if not claim_issues
        else "; ".join(claim_issues),
    )

    # 11. Control pass audit for non-falsified claims
    if not hypothesis_falsified and claim_sheet.claims:
        failed_required = [
            req.value
            for req in hypothesis.required_controls
            if req in control_map and not control_map[req].passed
        ]
        _record(
            checks,
            errors,
            "required_controls_passed",
            len(failed_required) == 0,
            "All required null controls passed."
            if not failed_required
            else f"Required null controls failed: {', '.join(failed_required)}",
        )

    # 12. Optional clean-room deterministic rerun verification
    if rerun and len(bad_cmd_tokens) == 0:
        with tempfile.TemporaryDirectory(prefix="bioai_rerun_") as tmp_dir_str:
            tmp_out = Path(tmp_dir_str)
            cmd = _resolve_reproduce_command(
                bundle.reproduce_command,
                out_dir=tmp_out,
                seed=bundle.seed,
            )
            env = os.environ.copy()
            env["PYTHONHASHSEED"] = str(bundle.seed)
            env["MPLBACKEND"] = "Agg"
            env["QT_QPA_PLATFORM"] = "offscreen"

            try:
                completed = subprocess.run(
                    cmd,
                    cwd=resolved_case,
                    env=env,
                    capture_output=True,
                    text=True,
                    timeout=rerun_timeout_seconds,
                    check=False,
                )
            except (OSError, subprocess.TimeoutExpired) as exc:
                _record(checks, errors, "clean_rerun_execution", False, f"Rerun failed: {exc}")
            else:
                if completed.returncode != 0:
                    _record(
                        checks,
                        errors,
                        "clean_rerun_execution",
                        False,
                        f"Rerun exited with code {completed.returncode}: {completed.stderr.strip()}",
                    )
                else:
                    rerun_metrics_path = tmp_out / Path(bundle.metrics_file).name
                    if not rerun_metrics_path.is_file():
                        _record(
                            checks,
                            errors,
                            "clean_rerun_determinism",
                            False,
                            f"Clean rerun did not produce {rerun_metrics_path.name} in out_dir.",
                        )
                    else:
                        rerun_metrics = load_json_dict(rerun_metrics_path)
                        drifts: list[str] = []
                        for key, expected_val in metrics.items():
                            if not isinstance(expected_val, (int, float)):
                                continue
                            if key not in rerun_metrics or not isinstance(
                                rerun_metrics[key], (int, float)
                            ):
                                drifts.append(f"{key} (missing in rerun)")
                                continue
                            actual_rerun = float(rerun_metrics[key])
                            if not math.isclose(
                                float(expected_val),
                                actual_rerun,
                                rel_tol=0.0,
                                abs_tol=rerun_tolerance,
                            ):
                                drifts.append(
                                    f"{key} (stored={expected_val}, rerun={actual_rerun})"
                                )
                        _record(
                            checks,
                            errors,
                            "clean_rerun_determinism",
                            len(drifts) == 0,
                            f"Clean rerun reproduced all numeric metrics within tolerance {rerun_tolerance}."
                            if not drifts
                            else "Clean rerun drift detected: " + "; ".join(drifts),
                        )

    return VerificationReport(
        case_dir=str(resolved_case),
        passed=len(errors) == 0,
        hypothesis_falsified=hypothesis_falsified,
        checks=checks,
        errors=errors,
        warnings=warnings,
        triggered_falsification_criteria=triggered_criteria,
    )
