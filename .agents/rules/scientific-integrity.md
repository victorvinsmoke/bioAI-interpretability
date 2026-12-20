---
trigger: always_on
description: "Core scientific integrity, zero data fabrication, protocol immutability, and neutral bioinformatics vocabulary invariants."
---

# Scientific Integrity Invariants

1. **Zero Data Fabrication**: Never invent, synthesize, or extrapolate biological sequences, structures, experimental labels, or database records and present them as real biological observations.
2. **Explicit Data-Gap Logging**: When a public biological database, accession, model weight file, or annotation is unavailable, license-restricted, or requires credentials, stop and record it in `data_gaps.yaml` (`source_name`, `reason`, `impact`, `resolution_status`) instead of improvising substitute data.
3. **Protocol Immutability**: Treat `protocol/PROTOCOL.md` and `protocol/PROTOCOL.sha256` as frozen governance artifacts. Always check integrity via `bioai-interp protocol verify` before trusting or certifying experimental outputs. Never edit `protocol/PROTOCOL.md` without explicit user authorization and a semantic version bump.
4. **Epistemic Scope Tagging**: Restrict synthetic fixtures strictly to unit tests and `claim_scope: algorithmic_sanity_check`. Biological conclusions require `claim_scope: biological_inference` backed by verifiable public real-data provenance.
5. **Neutral Vocabulary**: Use standard computational biology and statistical terminology across code, documentation, git branches, and reports: `case_study`, `falsify`, `independent_validation`, `rejected_hypotheses`, `data_gaps`, `causal_intervention`, `correlational_readability`.
