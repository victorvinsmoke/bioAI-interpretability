#!/usr/bin/env bash
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
cd "$REPO_ROOT"

export MPLBACKEND=Agg
export OPENBLAS_NUM_THREADS=4
export OMP_NUM_THREADS=4
export MKL_NUM_THREADS=4

echo "=== [1/6] Environment & Protocol Integrity Check ==="
.venv/bin/bioai-interp doctor

echo "=== [2/6] Pure-CPU Held-Out Validation (cs12-cs15) ==="
.venv/bin/python case_studies/cs12_evo2_layer_circuit_anatomy/run_experiment.py --seed 202607
.venv/bin/python case_studies/cs13_evo2_sae_monosemantic_dissection/run_experiment.py --seed 202607
.venv/bin/python case_studies/cs14_evo2_causal_sae_ablation_and_patching/run_experiment.py --seed 202607
.venv/bin/python case_studies/cs15_evo2_splicing_5ss_vs_3ss_and_evee_probe_deconfounding/run_experiment.py --seed 202607

echo "=== [3/6] Independent Adversarial Validation Audit ==="
.venv/bin/python scripts/campaign03/independent_validation_audit.py

echo "=== [4/6] Deterministic Case-Study Verification (--rerun) ==="
for cs in \
  case_studies/cs12_evo2_layer_circuit_anatomy \
  case_studies/cs13_evo2_sae_monosemantic_dissection \
  case_studies/cs14_evo2_causal_sae_ablation_and_patching \
  case_studies/cs15_evo2_splicing_5ss_vs_3ss_and_evee_probe_deconfounding; do
  .venv/bin/bioai-interp verify-case "$cs" --rerun
done

echo "=== [5/6] Deterministic Publication Figures ==="
.venv/bin/python scripts/campaign03/generate_campaign03_figures.py

echo "=== [6/6] Self-Contained Spanish HTML Report & Determinism Check ==="
.venv/bin/python scripts/campaign03/build_visual_html_report.py
HASH1="$(sha256sum reports/campaign03/campaign_03_visual_report.html | awk '{print $1}')"
.venv/bin/python scripts/campaign03/build_visual_html_report.py
HASH2="$(sha256sum reports/campaign03/campaign_03_visual_report.html | awk '{print $1}')"
if [[ "$HASH1" != "$HASH2" ]]; then
  echo "ERROR: HTML report is not bit-for-bit deterministic ($HASH1 != $HASH2)" >&2
  exit 1
fi
echo "[OK] Deterministic HTML SHA-256: $HASH1"
echo "[DONE] Campaign 03 reproduction PASSED."
