---
name: design-case-study
description: >-
  Use when designing and initializing a new biological AI mechanistic interpretability
  case_study with a Popperian HypothesisContract, data_gaps.yaml, homology-disjoint split
  plan, and mandatory null-control matrix.
---

# Design a Compliant `case_study`

Follow this workflow before writing experiment scripts or downloading public biological datasets for a new investigation.

## Steps

1. **Verify Governance and Hardware First**:
   Run `.venv/bin/bioai-interp doctor` to verify `protocol/PROTOCOL.md` integrity and detect available CPU/RAM/GPU resources.
2. **Audit Public Data Provenance and Gaps**:
   Confirm public accessions, licenses, and access requirements for all datasets and model checkpoints. Record every unavailable, rate-limited, or credential-gated resource in `case_studies/<case_study_id>/data_gaps.yaml`. Never substitute synthetic data for biological inference.
3. **Author the Popperian Hypothesis Contract**:
   Create `case_studies/<case_study_id>/hypothesis.yaml` with:
   - `case_study_id`, `hypothesis_id`, `title`, `protocol_version`, `seed`
   - `claim_type` (`correlational` or `causal`)
   - `model_target`, `biological_property`, `primary_metric`
   - Explicit quantitative `falsification_criteria` (`metric`, `operator`, `threshold`, `rationale`)
   - `required_controls` including `random_weights`, `label_shuffle`, `composition_null`, `homology_split`, `prior_baseline` (plus `causal_intervention` whenever `claim_type: causal`)
4. **Design Homology-Disjoint Splits**:
   Define sequence-cluster or locus-group identifiers (e.g., MMseqs2/CD-HIT clusters or chromosome splits) and verify zero overlap using `bioai_interp.controls.verify_homology_disjoint_split`.
5. **Confirm Git Hygiene**:
   Store raw sequences, downloaded weights, and `.npz` activation tensors only in gitignored paths (`data/`, `cache/`, `weights/`). Track contracts, scripts, and compact verified summaries under `case_studies/<case_study_id>/`.
