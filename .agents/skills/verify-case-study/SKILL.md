---
name: verify-case-study
description: >-
  Use before committing, summarizing, or publishing results from any case_study to run
  end-to-end deterministic verification of protocol SHA-256, null controls, artifact digests,
  claim-to-metric correspondence, and clean seeded re-execution.
---

# Verify a `case_study` End to End

Run this verification checklist before certifying or reporting findings from any `case_study`.

## Steps

1. **Verify Frozen Protocol and Workspace Configuration**:
   ```bash
   .venv/bin/bioai-interp doctor
   ```
   Abort immediately if protocol SHA-256 verification fails.
2. **Run Deterministic Case Verification with Clean Rerun**:
   ```bash
   MPLBACKEND=Agg .venv/bin/bioai-interp verify-case case_studies/<case_study_id> --rerun --json
   ```
   Confirm that all checks pass:
   - Protocol version and SHA-256 match `protocol/PROTOCOL.sha256`
   - Data-provenance rules pass (no synthetic data under `biological_inference`)
   - All required null controls are present and evaluated
   - Causal claims are backed by passing `causal_intervention` controls
   - All artifact SHA-256 digests match files on disk
   - Every numerical claim in `claims.yaml` matches `metrics.json` within tolerance
   - Triggered falsification criteria are logged in `rejected_hypotheses.yaml`
   - Clean seeded rerun reproduces `metrics.json` deterministically
3. **Run Core Test Suite**:
   ```bash
   MPLBACKEND=Agg .venv/bin/pytest -v
   ```
4. **Audit Git Status**:
   Confirm no raw datasets, weights, `.npz` caches, or virtual environments are staged before committing.
