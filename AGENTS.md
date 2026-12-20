# AGENTS.md — bioAI-interpretability

## Mission

`bioAI-interpretability` is a CPU-first, protocol-governed codebase for mechanistic interpretability of biological AI models (protein language models, genomic foundation models, and biomolecular structure predictors).

## Non-Negotiable Invariants

1. **Frozen scientific protocol**: `protocol/PROTOCOL.md` is protected by `protocol/PROTOCOL.sha256`. Never modify `protocol/PROTOCOL.md` silently; any protocol update requires an explicit version bump, hash update, and user confirmation.
2. **Zero data fabrication**: Never fabricate or substitute synthetic data as biological evidence. Log missing, restricted, or credential-gated biological sources in `data_gaps.yaml`. Synthetic fixtures are valid only in unit tests or explicitly tagged `claim_scope: algorithmic_sanity_check`.
3. **Popperian falsification & null controls**: Every future `case_study` must define quantitative `falsification_criteria` in `hypothesis.yaml` and run required null controls (`random_weights`, `label_shuffle`, `composition_null`, `homology_split`, `prior_baseline`, plus `causal_intervention` for any `causal` claim).
4. **Correlational vs. causal barrier**: Probing, attention inspection, and feature correlations establish `correlational` readability only. Never emit a `causal` claim without passing direct interventional evidence and specificity controls.
5. **CPU-first portability**: Keep core execution headless (`MPLBACKEND=Agg`), free of hardcoded absolute paths, and independent of GPU/PyTorch unless an optional extra (`[dl]`) is explicitly required.
6. **Neutral terminology**: Use standard bioinformatics and statistics terms consistently (`case_study`, `falsify`, `independent_validation`, `rejected_hypotheses`, `data_gaps`, `causal_intervention`, `correlational_readability`).

## Standard Commands

```bash
# Bootstrap or refresh isolated virtual environment (local or Remote Agents)
./scripts/setup_env.sh --extras dev

# Health check: hardware, protocol SHA-256, and .agents/ lint
.venv/bin/bioai-interp doctor

# Run full headless test suite and linter
MPLBACKEND=Agg .venv/bin/pytest -v
.venv/bin/ruff check src tests

# Deterministically verify a case_study (including clean seeded rerun)
.venv/bin/bioai-interp verify-case case_studies/<case_study_id> --rerun
```

## Antigravity Workspace Structure

- `.agents/rules/*.md`: Modular rules (`scientific-integrity`, `falsification-and-controls`, `reproducibility-and-git`).
- `.agents/agents/*.md`: Specialized subagent roles (`literature-explorer`, `experiment-runner`, `independent-validator`, `reproducibility-verifier`).
- `.agents/skills/*/SKILL.md`: Reusable runbooks (`design-case-study`, `verify-case-study`).
- `.agents/environment.json`: Automatic bootstrap configuration for Antigravity Remote Agents.
