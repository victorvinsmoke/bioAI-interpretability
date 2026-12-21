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

Campaign 01 investigates extreme cross-modality disagreements across biological AI families (3D inverse folding, evolutionary MSA, single-sequence pLMs, multimodal sequence+structure, and genomic DNA models) on ProteinGym v1.3 and ClinVar using blind Pfam+UniRef50 homology-disjoint splits and independent adversarial validation. See the full synthesis report at [`reports/campaign01/CAMPAIGN_01_REPORT.md`](reports/campaign01/CAMPAIGN_01_REPORT.md) and the offline interactive visual report at [`reports/campaign01/campaign_01_visual_report.html`](reports/campaign01/campaign_01_visual_report.html).

| Case Study ID | Model Target | Biological Property | Claim Type | Status | Protocol Version |
| --- | --- | --- | --- | --- | --- |
| [`cs01_apo_monomer_blindness`](case_studies/cs01_apo_monomer_blindness/) | `ESM-IF1`, `ProteinMPNN` vs. `GEMME`, `SaProt`, `ESM3` | Missing PDB holo metal/cofactor & oligomeric assembly context | `correlational` | `falsified` (unsigned; signed bias & paired trade-off replicated) | `1.0.0` |
| [`cs02_buried_polar_frustration`](case_studies/cs02_buried_polar_frustration/) | `ESM-IF1` vs. `GEMME` | Generic buried polar residues (`RSA < 0.15`) | `correlational` | `falsified` | `1.0.0` |
| [`cs03_idr_msa_collapse_vs_plm`](case_studies/cs03_idr_msa_collapse_vs_plm/) | `ESMC-600M`, `ESM2-650M` vs. `GEMME`, `EVE`, `MSA_Transformer`, `ESM-IF1`, `ESM3` | Intrinsically disordered regions (`AF2 pLDDT < 70`) | `correlational` | `corroborated (full-length; GEMME terminal-confounded, internal neural-MSA/3D collapse verified)` | `1.0.0` |
| [`cs04_allosteric_shell_blindspot`](case_studies/cs04_allosteric_shell_blindspot/) | All 4 protein modalities simultaneously | Intermediate `8–20 Å` allosteric shell universal blind spot | `correlational` | `falsified` | `1.0.0` |
| [`cs05_dna_vs_protein_exonic_splicing`](case_studies/cs05_dna_vs_protein_exonic_splicing/) | `EVEE / Evo 2` vs. `ESM1b`, `GEMME`, `EVE`, `PoET` | Canonical `-1G` 5' exonic splice donor blindness on ClinVar missense | `correlational` | `verified` | `1.0.0` |
| [`cs06_splice_sufficiency_audit`](case_studies/cs06_splice_sufficiency_audit/) | `EVEE / Evo 2` vs. `ESM1b`, `GEMME`, `EVE`, `PoET` | `<=10 bp` splice proximity sufficiency (`>50%`) & calibration audit | `correlational` | `falsified` | `1.0.0` |

Investigations live under `case_studies/<case_study_id>/` (keeping small configs, contracts, scripts, and verified summaries in Git, while raw datasets, downloaded weights, and `.npz` activation caches remain under gitignored paths such as `data/` or `cache/`).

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
