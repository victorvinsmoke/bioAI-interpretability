---
trigger: glob
globs: "src/**/*.py, tests/**/*.py, scripts/**/*, case_studies/**/*"
description: "Deterministic execution, headless CPU-first coding standards, portability, and Git tracking hygiene for code, scripts, tests, and case studies."
---

# Reproducibility, Portability, and Git Hygiene

1. **Deterministic Seeding**: Pass explicit integer seeds everywhere (`bioai_interp.controls.make_rng` / `set_deterministic_seed`) and record the seed in `hypothesis.yaml` and `evidence_bundle.yaml`.
2. **CPU-First and Headless**: Never assume a GPU, X11 display, or PyTorch installation in core modules (`src/bioai_interp/`). Keep optional heavy stacks isolated behind extras (`[ml]`, `[viz]`, `[bio]`, `[dl]`) and default plotting backends to `MPLBACKEND=Agg`.
3. **No Hardcoded Absolute Paths**: Resolve all repository, protocol, and artifact paths relative to the workspace or case directory. Never embed machine-specific home paths (`/home/...`, `/Users/...`, `C:\...`) in tracked files.
4. **Git Tracking Separation**:
   - Track code, tests, configs, contracts (`hypothesis.yaml`, `data_gaps.yaml`, `claims.yaml`, `rejected_hypotheses.yaml`), and compact verified summaries (`evidence_bundle.yaml`, `metrics.json`).
   - Keep raw biological files, downloaded weights, virtual environments, and `.npz` activation caches in gitignored paths (`data/`, `cache/`, `weights/`, `.venv/`).
5. **Mandatory Pre-Report Verification**: Before reporting quantitative findings from any `case_study`, run `bioai-interp verify-case <case_dir> --rerun` and verify exit code `0`.
