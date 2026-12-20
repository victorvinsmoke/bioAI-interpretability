# bioAI-interpretability

A lightweight, CPU-first, protocol-governed foundation for mechanistic interpretability studies of biological AI models (protein language models, genomic foundation models, and biomolecular structure predictors).

## Core Principles

- **CPU-first & portable**: Core dependencies are strictly headless (`numpy`, `scipy`, `pydantic`, `PyYAML`). Heavy ML/DL libraries (`scikit-learn`, `biopython`, `matplotlib`, `torch`, `transformers`) are optional extras. No hardcoded absolute paths exist anywhere in the repository.
- **Frozen scientific protocol**: Methodology, null-control requirements, and falsification rules are versioned in `protocol/PROTOCOL.md` and protected by `protocol/PROTOCOL.sha256`.
- **Popperian falsification & epistemic hygiene**: Every future `case_study` requires explicit quantitative falsification criteria, homology-disjoint splits, random-weight/shuffled/composition/prior null controls, a strict boundary between correlational readability and causal intervention evidence, and permanent logging of `data_gaps.yaml` and `rejected_hypotheses.yaml`.
- **Antigravity native**: Configured with `AGENTS.md`, `.agents/rules/*.md`, `.agents/agents/*.md`, `.agents/skills/*/SKILL.md`, and `.agents/environment.json` for seamless execution both locally and in Antigravity Remote Agents Linux containers.

## Quickstart

Bootstrap an isolated virtual environment (idempotent; uses `uv` when available and falls back to `python3 -m venv` + `pip`):

```bash
./scripts/setup_env.sh --extras dev
```

Install optional scientific or deep-learning extras only when required by a specific `case_study`:

```bash
# Classical ML, headless plotting, and Biopython (still CPU-only)
./scripts/setup_env.sh --extras dev,scientific

# Deep-learning runtime (PyTorch + Hugging Face Transformers; opt-in)
./scripts/setup_env.sh --extras dev,dl
```

## CLI Commands

```bash
# Full local/remote health check (hardware, protocol integrity, .agents config)
.venv/bin/bioai-interp doctor

# Inspect hardware, container, headless status, and optional package availability
.venv/bin/bioai-interp env --json

# Verify SHA-256 integrity of protocol/PROTOCOL.md
.venv/bin/bioai-interp protocol verify

# Validate .agents/ rules, subagents, skills, environment.json, and portability
.venv/bin/bioai-interp validate-agents

# Deterministically verify a future case_study directory (optionally with clean rerun)
.venv/bin/bioai-interp verify-case case_studies/<case_study_id> --rerun
```

## Repository Layout

```text
bioAI-interpretability/
├── AGENTS.md                 # Root instructions for Antigravity local and remote agents
├── pyproject.toml            # Core dependencies, optional extras, CLI entrypoint
├── .agents/
│   ├── environment.json      # Automatic setup command for Antigravity Remote Agents
│   ├── rules/                # Flat modular rules with YAML frontmatter triggers
│   ├── agents/               # Separated subagent roles (exploration, execution, validation, verification)
│   └── skills/               # Reusable operational runbooks
├── protocol/
│   ├── PROTOCOL.md           # Versioned scientific governance protocol
│   └── PROTOCOL.sha256       # Frozen SHA-256 checksum
├── scripts/
│   └── setup_env.sh          # Idempotent portable environment bootstrapper
├── src/bioai_interp/         # Core framework-agnostic Python package
└── tests/                    # Headless pytest verification suite
```

Future biological investigations should be created under `case_studies/<case_study_id>/` (keeping small configs, contracts, scripts, and verified summaries in Git, while raw datasets, downloaded weights, and `.npz` activation caches remain under gitignored paths such as `data/` or `cache/`).

## Running Tests

```bash
MPLBACKEND=Agg .venv/bin/pytest -v
.venv/bin/ruff check src tests
```
