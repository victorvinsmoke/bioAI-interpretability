#!/usr/bin/env bash
set -euo pipefail

# Deterministic end-to-end verification and figure/report regeneration for Campaign 02.
# Expects processed tables under data/processed/campaign01/ and data/processed/campaign02/
# (rebuilt from public sources via scripts/campaign02/fetch_c2_data.py, run_mpnn_counterfactuals.py,
# build_msa_column_features.py, and build_clinvar_c2_features.py).

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/../.." && pwd)"
cd "${REPO_ROOT}"

export MPLBACKEND=Agg
export QT_QPA_PLATFORM=offscreen

PY="${REPO_ROOT}/.venv/bin/python"
CLI="${REPO_ROOT}/.venv/bin/bioai-interp"

echo "=== [1/5] Governance, Protocol SHA-256 & Environment Doctor ==="
"${CLI}" doctor

echo "=== [2/5] Deterministic Case Verification with Clean Seeded Rerun (cs07..cs11) ==="
for cdir in \
  case_studies/cs07_causal_holo_mpnn_intervention \
  case_studies/cs08_idr_msa_gap_mediation \
  case_studies/cs09_clinvar_gene_prior_deconfounding \
  case_studies/cs10_deep_exonic_cryptic_splice_and_gof \
  case_studies/cs11_assay_vs_evolution_misalignment
do
  echo "--- Verifying ${cdir} ---"
  "${CLI}" verify-case "${cdir}" --rerun
done

echo "=== [3/5] Independent Adversarial Validation Audit ==="
"${PY}" scripts/campaign02/independent_validation_audit.py

echo "=== [4/5] Deterministic Figure & Summary Table Regeneration ==="
"${PY}" scripts/campaign02/generate_campaign02_figures.py

echo "=== [5/5] Deterministic Offline Visual HTML Report ==="
"${PY}" scripts/campaign02/build_visual_html_report.py

echo "=== Campaign 02 verification and regeneration PASSED ==="
