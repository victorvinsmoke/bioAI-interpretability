#!/usr/bin/env bash
set -euo pipefail

# Deterministic end-to-end verification and figure regeneration for Campaign 01.
# Expects processed tables under data/processed/campaign01/ (rebuilt from public
# sources via fetch_campaign_data.py + build_*.py scripts in scripts/campaign01/).

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/../.." && pwd)"
cd "${REPO_ROOT}"

export MPLBACKEND=Agg
export QT_QPA_PLATFORM=offscreen

PY="${REPO_ROOT}/.venv/bin/python"
CLI="${REPO_ROOT}/.venv/bin/bioai-interp"

echo "=== [1/5] Governance, Protocol SHA-256 & Environment Doctor ==="
"${CLI}" doctor

echo "=== [2/5] Deterministic Case Verification with Clean Seeded Rerun (cs01..cs06) ==="
for cdir in \
  case_studies/cs01_apo_monomer_blindness \
  case_studies/cs02_buried_polar_frustration \
  case_studies/cs03_idr_msa_collapse_vs_plm \
  case_studies/cs04_allosteric_shell_blindspot \
  case_studies/cs05_dna_vs_protein_exonic_splicing \
  case_studies/cs06_splice_sufficiency_audit
do
  echo "--- Verifying ${cdir} ---"
  "${CLI}" verify-case "${cdir}" --rerun
done

echo "=== [3/5] Independent Adversarial Validation Audit ==="
"${PY}" scripts/campaign01/independent_validation_audit.py

echo "=== [4/5] Deterministic Figure & Summary Table Regeneration ==="
"${PY}" scripts/campaign01/generate_campaign_figures.py

echo "=== [5/5] Deterministic Offline Visual HTML Report ==="
"${PY}" scripts/campaign01/build_visual_html_report.py

echo "=== Campaign 01 verification and regeneration PASSED ==="
