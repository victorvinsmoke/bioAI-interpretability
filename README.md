# bioAI-interpretability

[![CI](https://github.com/victorvinsmoke/bioAI-interpretability/actions/workflows/ci.yml/badge.svg)](https://github.com/victorvinsmoke/bioAI-interpretability/actions/workflows/ci.yml)
[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)
[![Python 3.11+](https://img.shields.io/badge/python-3.11%2B-blue.svg)](pyproject.toml)

A lightweight, CPU-first, protocol-governed foundation for mechanistic interpretability studies of biological AI models (protein language models, genomic foundation models, and biomolecular structure predictors).

## Core Principles

- **CPU-first & portable**: Core dependencies are strictly headless (`numpy`, `scipy`, `pydantic`, `PyYAML`). Heavy ML/DL libraries (`scikit-learn`, `biopython`, `matplotlib`, `torch`, `transformers`) are optional extras. No hardcoded absolute paths exist anywhere in the repository.
- **Frozen scientific protocol**: Methodology, null-control requirements, and falsification rules are versioned in [`protocol/PROTOCOL.md`](protocol/PROTOCOL.md) and protected by [`protocol/PROTOCOL.sha256`](protocol/PROTOCOL.sha256).
- **Popperian falsification & epistemic hygiene**: Every future `case_study` requires explicit quantitative falsification criteria, homology-disjoint splits, random-weight/shuffled/composition/prior null controls, a strict boundary between correlational readability and causal intervention evidence, and permanent logging of `data_gaps.yaml` and `rejected_hypotheses.yaml`.
- **Antigravity native**: Configured with [`AGENTS.md`](AGENTS.md), `.agents/rules/*.md`, `.agents/agents/*.md`, `.agents/skills/*/SKILL.md`, and [`.agents/environment.json`](.agents/environment.json) for seamless execution both locally and in Antigravity Remote Agents Linux containers.

## Quickstart

Bootstrap an isolated virtual environment (idempotent; supports Python 3.11–3.14, uses `uv` when available, and falls back automatically to `python3 -m venv` + `pip`):

```bash
bash ./scripts/setup_env.sh --extras dev
```

Install optional scientific or deep-learning extras only when required by a specific `case_study`:

```bash
# Classical ML, headless plotting, and Biopython (still CPU-only)
bash ./scripts/setup_env.sh --extras dev,scientific

# Deep-learning runtime (PyTorch + Hugging Face Transformers; opt-in)
bash ./scripts/setup_env.sh --extras dev,dl
```

## CLI Commands

```bash
# Full local/remote health check (hardware, protocol integrity, .agents/ lint)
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

## Case Studies

No biological case studies are registered yet; this initial release establishes the frozen governance protocol, statistical null-control primitives, activation/intervention contracts, and deterministic verification suite.

| Case Study ID | Model Target | Biological Property | Claim Type | Status | Protocol Version |
| --- | --- | --- | --- | --- | --- |
| *(none registered yet)* | — | — | — | — | `1.0.0` |

Future investigations live under `case_studies/<case_study_id>/` (keeping small configs, contracts, scripts, and verified summaries in Git, while raw datasets, downloaded weights, and `.npz` activation caches remain under gitignored paths such as `data/` or `cache/`).

## Repository Layout

```text
bioAI-interpretability/
├── AGENTS.md                 # Root instructions for Antigravity local and remote agents
├── LICENSE                   # MIT License
├── pyproject.toml            # Core dependencies, optional extras, CLI entrypoint
├── .agents/
│   ├── environment.json      # Automatic setup command for Antigravity Remote Agents
│   ├── rules/                # Flat modular rules with YAML frontmatter triggers
│   ├── agents/               # Separated subagent roles (exploration, execution, validation, verification)
│   └── skills/               # Reusable operational runbooks
├── .github/workflows/
│   └── ci.yml                # CPU-only headless CI across Python 3.11, 3.12, and 3.13
├── protocol/
│   ├── PROTOCOL.md           # Versioned scientific governance protocol (v1.0.0)
│   └── PROTOCOL.sha256       # Frozen SHA-256 checksum
├── scripts/
│   └── setup_env.sh          # Idempotent portable environment bootstrapper
├── src/bioai_interp/         # Core framework-agnostic Python package
└── tests/                    # Headless pytest verification suite
```

## Compatibility & Remote Agents

- Tested across standard CPU-only Linux environments (Python 3.11–3.14) in headless mode (`MPLBACKEND=Agg`, `QT_QPA_PLATFORM=offscreen`).
- Antigravity Remote Agents automatically bootstrap the repository using [`.agents/environment.json`](.agents/environment.json).

## Running Tests

```bash
MPLBACKEND=Agg .venv/bin/pytest -v
.venv/bin/ruff check src tests
```

## License

Released under the [MIT License](LICENSE).
