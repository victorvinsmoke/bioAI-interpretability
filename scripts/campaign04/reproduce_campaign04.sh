#!/usr/bin/env bash
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
cd "$REPO_ROOT"
export MPLBACKEND=Agg

echo "=== [1/6] Governance, Protocol SHA-256 & Environment Doctor ==="
.venv/bin/bioai-interp doctor

echo "=== [2/6] Pure-CPU Campaign 04 Case Studies (cs16..cs19) ==="
.venv/bin/python case_studies/cs16_evo2_terminal_collapse_and_overwrite_cascade/run_experiment.py --seed 202608
.venv/bin/python case_studies/cs17_evo2_causal_5ss_3ss_coding_dissociation/run_experiment.py --seed 202608
.venv/bin/python case_studies/cs18_evo2_mutational_spectrum_and_multiseed_rand_deconfounding/run_experiment.py --seed 202608
.venv/bin/python case_studies/cs19_evo2_gene_prior_vs_local_causal_asymmetry/run_experiment.py --seed 202608

echo "=== [3/6] Independent Adversarial Validation Audit ==="
.venv/bin/python scripts/campaign04/independent_validation_audit.py

echo "=== [4/6] Deterministic Case Verification with Clean Seeded Rerun (cs16..cs19) ==="
for cs in \
  cs16_evo2_terminal_collapse_and_overwrite_cascade \
  cs17_evo2_causal_5ss_3ss_coding_dissociation \
  cs18_evo2_mutational_spectrum_and_multiseed_rand_deconfounding \
  cs19_evo2_gene_prior_vs_local_causal_asymmetry; do
  echo "--- Verifying case_studies/$cs ---"
  .venv/bin/bioai-interp verify-case "case_studies/$cs" --rerun
done

echo "=== [5/6] Deterministic Figure & Summary Table Regeneration ==="
.venv/bin/python scripts/campaign04/generate_campaign04_figures.py

echo "=== [6/6] Deterministic Offline Visual HTML Report ==="
.venv/bin/python scripts/campaign04/build_visual_html_report.py

echo "=== Campaign 04 verification and regeneration PASSED ==="
