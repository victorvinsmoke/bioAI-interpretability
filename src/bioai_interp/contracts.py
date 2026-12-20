"""Structured Pydantic v2 contracts for hypotheses, data gaps, controls, and evidence."""

from __future__ import annotations

import json
import re
from enum import StrEnum
from pathlib import Path
from typing import Any, TypeVar

import yaml
from pydantic import BaseModel, Field, field_validator, model_validator

TModel = TypeVar("TModel", bound=BaseModel)

_HEX64_RE = re.compile(r"^[0-9a-f]{64}$")
_SLUG_RE = re.compile(r"^[a-z0-9][a-z0-9_-]{1,63}$")


class ClaimType(StrEnum):
    """Epistemic level of a mechanistic interpretability claim."""

    CORRELATIONAL = "correlational"
    CAUSAL = "causal"


class ClaimScope(StrEnum):
    """Separates real biological inference from synthetic algorithmic unit checks."""

    BIOLOGICAL_INFERENCE = "biological_inference"
    ALGORITHMIC_SANITY_CHECK = "algorithmic_sanity_check"


class ControlType(StrEnum):
    """Standardized null-control categories mandated by the frozen protocol."""

    RANDOM_WEIGHTS = "random_weights"
    LABEL_SHUFFLE = "label_shuffle"
    COMPOSITION_NULL = "composition_null"
    HOMOLOGY_SPLIT = "homology_split"
    PRIOR_BASELINE = "prior_baseline"
    CAUSAL_INTERVENTION = "causal_intervention"


BASELINE_REQUIRED_CONTROLS: tuple[ControlType, ...] = (
    ControlType.RANDOM_WEIGHTS,
    ControlType.LABEL_SHUFFLE,
    ControlType.COMPOSITION_NULL,
    ControlType.HOMOLOGY_SPLIT,
    ControlType.PRIOR_BASELINE,
)


class ComparisonOperator(StrEnum):
    """Threshold comparator used in Popperian falsification criteria."""

    LT = "lt"
    LE = "le"
    GT = "gt"
    GE = "ge"


class DataGapReason(StrEnum):
    """Categorized reason why a biological resource is missing or blocked."""

    UNAVAILABLE = "unavailable"
    CREDENTIALS_REQUIRED = "credentials_required"
    LICENSE_RESTRICTED = "license_restricted"
    COMPUTE_EXCEEDED = "compute_exceeded"


class GapResolutionStatus(StrEnum):
    """Current status of a logged data gap."""

    OPEN = "open"
    MITIGATED = "mitigated"
    DEFERRED = "deferred"


class FalsificationCriterion(BaseModel):
    """Explicit Popperian criterion specifying when observed evidence falsifies a hypothesis."""

    metric: str = Field(min_length=1)
    operator: ComparisonOperator
    threshold: float
    rationale: str = Field(min_length=5)

    def is_falsified(self, observed_value: float) -> bool:
        """Return True if the observed metric triggers falsification."""
        if self.operator == ComparisonOperator.LT:
            return observed_value < self.threshold
        if self.operator == ComparisonOperator.LE:
            return observed_value <= self.threshold
        if self.operator == ComparisonOperator.GT:
            return observed_value > self.threshold
        return observed_value >= self.threshold


class HypothesisContract(BaseModel):
    """Registered Popperian hypothesis contract for a single case_study."""

    case_study_id: str
    hypothesis_id: str
    title: str = Field(min_length=5)
    protocol_version: str = Field(pattern=r"^[0-9]+\.[0-9]+\.[0-9]+$")
    seed: int = Field(ge=0)
    claim_type: ClaimType
    model_target: str = Field(min_length=2)
    biological_property: str = Field(min_length=2)
    primary_metric: str = Field(min_length=1)
    falsification_criteria: list[FalsificationCriterion] = Field(min_length=1)
    required_controls: list[ControlType] = Field(min_length=1)

    @field_validator("case_study_id", "hypothesis_id")
    @classmethod
    def _validate_identifier(cls, value: str) -> str:
        if not _SLUG_RE.match(value):
            raise ValueError(
                f"Identifier '{value}' must match lowercase slug pattern [a-z0-9][a-z0-9_-]{{1,63}}."
            )
        return value

    @model_validator(mode="after")
    def _validate_required_controls(self) -> HypothesisContract:
        declared = set(self.required_controls)
        missing_baseline = [ctrl.value for ctrl in BASELINE_REQUIRED_CONTROLS if ctrl not in declared]
        if missing_baseline:
            raise ValueError(
                "HypothesisContract is missing mandatory baseline controls: "
                + ", ".join(missing_baseline)
            )
        if self.claim_type == ClaimType.CAUSAL and ControlType.CAUSAL_INTERVENTION not in declared:
            raise ValueError(
                "HypothesisContract with claim_type='causal' must include "
                "'causal_intervention' in required_controls."
            )
        return self


class DataGapEntry(BaseModel):
    """Single logged gap for an unavailable, restricted, or credential-gated source."""

    source_name: str = Field(min_length=2)
    reason: DataGapReason
    access_requirement: str = Field(min_length=2)
    impact: str = Field(min_length=5)
    resolution_status: GapResolutionStatus = GapResolutionStatus.OPEN
    fallback_policy: str = "no_fabrication_halt_or_scope_reduction"


class DataGapRegistry(BaseModel):
    """Structured data_gaps.yaml registry for a case_study."""

    case_study_id: str
    checked_at: str = Field(min_length=4)
    gaps: list[DataGapEntry] = Field(default_factory=list)


class RejectedHypothesisEntry(BaseModel):
    """Permanent record of a falsified hypothesis."""

    case_study_id: str
    hypothesis_id: str
    falsified_by_criterion: str = Field(min_length=1)
    observed_value: float
    threshold: float
    recorded_at: str = Field(min_length=4)
    summary: str = Field(min_length=5)


class RejectedHypothesesRegistry(BaseModel):
    """Structured rejected_hypotheses.yaml registry."""

    rejected_hypotheses: list[RejectedHypothesisEntry] = Field(default_factory=list)


class DataSourceRecord(BaseModel):
    """Provenance record for a dataset or resource consumed by a case_study."""

    name: str = Field(min_length=2)
    source_url_or_accession: str = Field(min_length=2)
    is_public_real_data: bool
    license: str = Field(min_length=1)
    sha256: str | None = None
    notes: str = ""

    @field_validator("sha256")
    @classmethod
    def _validate_optional_sha256(cls, value: str | None) -> str | None:
        if value is not None and not _HEX64_RE.match(value.lower()):
            raise ValueError(f"Invalid SHA-256 digest: '{value}'.")
        return value.lower() if value is not None else None


class ArtifactDigest(BaseModel):
    """Relative path and frozen SHA-256 digest of a verified output artifact."""

    path: str = Field(min_length=1)
    sha256: str

    @field_validator("path")
    @classmethod
    def _validate_relative_path(cls, value: str) -> str:
        rel = Path(value)
        if rel.is_absolute() or ".." in rel.parts:
            raise ValueError(
                f"Artifact path '{value}' must be relative inside the case directory without '..'."
            )
        return value

    @field_validator("sha256")
    @classmethod
    def _validate_sha256(cls, value: str) -> str:
        normalized = value.lower()
        if not _HEX64_RE.match(normalized):
            raise ValueError(f"Invalid artifact SHA-256 digest: '{value}'.")
        return normalized


class ControlResult(BaseModel):
    """Outcome of executing a single null control or epistemic boundary check."""

    control_type: ControlType
    passed: bool
    metric_name: str = Field(min_length=1)
    observed_value: float
    null_value: float | None = None
    p_value: float | None = Field(default=None, ge=0.0, le=1.0)
    details: dict[str, Any] = Field(default_factory=dict)


class IndependentValidationRecord(BaseModel):
    """Tracking status of independent validation for a case_study."""

    performed: bool = False
    validator_role: str = "independent_validator"
    notes: str = ""


class EvidenceBundle(BaseModel):
    """Complete verifiable execution manifest for a case_study."""

    case_study_id: str
    hypothesis_id: str
    protocol_version: str = Field(pattern=r"^[0-9]+\.[0-9]+\.[0-9]+$")
    protocol_sha256: str
    seed: int = Field(ge=0)
    claim_scope: ClaimScope
    reproduce_command: list[str] = Field(min_length=1)
    metrics_file: str = "metrics.json"
    artifacts: list[ArtifactDigest] = Field(min_length=1)
    controls: list[ControlResult] = Field(default_factory=list)
    data_provenance: list[DataSourceRecord] = Field(min_length=1)
    independent_validation: IndependentValidationRecord = Field(
        default_factory=IndependentValidationRecord
    )

    @field_validator("protocol_sha256")
    @classmethod
    def _validate_protocol_sha256(cls, value: str) -> str:
        normalized = value.lower()
        if not _HEX64_RE.match(normalized):
            raise ValueError(f"Invalid protocol SHA-256 digest: '{value}'.")
        return normalized

    @field_validator("metrics_file")
    @classmethod
    def _validate_metrics_file(cls, value: str) -> str:
        rel = Path(value)
        if rel.is_absolute() or ".." in rel.parts:
            raise ValueError(f"metrics_file '{value}' must be a relative path inside the case dir.")
        return value


class ClaimRecord(BaseModel):
    """Single quantitative claim that must match a verified metric and artifact."""

    claim_id: str = Field(min_length=1)
    claim_type: ClaimType
    statement: str = Field(min_length=5)
    metric_key: str = Field(min_length=1)
    reported_value: float
    tolerance: float = Field(default=1e-6, ge=0.0)
    supporting_artifact: str = Field(min_length=1)


class ClaimSheet(BaseModel):
    """Structured claims.yaml file audited against metrics.json and artifacts."""

    case_study_id: str
    hypothesis_id: str
    claims: list[ClaimRecord] = Field(default_factory=list)


def load_yaml_model(path: Path, model_cls: type[TModel]) -> TModel:
    """Load a YAML file and validate it against a Pydantic model."""
    raw = yaml.safe_load(path.read_text(encoding="utf-8"))
    if raw is None:
        raw = {}
    return model_cls.model_validate(raw)


def load_json_dict(path: Path) -> dict[str, Any]:
    """Load a JSON object file into a Python dictionary."""
    data = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(data, dict):
        raise ValueError(f"Expected JSON object in {path.name}, got {type(data).__name__}.")
    return data
