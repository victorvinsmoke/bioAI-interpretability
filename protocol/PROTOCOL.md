# Scientific Governance Protocol for Biological AI Mechanistic Interpretability

Protocol Version: 1.0.0
Status: Frozen
Integrity Checksum File: `protocol/PROTOCOL.sha256`

## 1. Purpose and Scope

This protocol governs all computational mechanistic interpretability investigations (`case_study` units) conducted within `bioAI-interpretability`. Its purpose is to enforce Popperian falsifiability, statistical null-control rigor, strict separation between correlational readability and causal evidence, zero data fabrication, and deterministic reproducibility.

Any amendment to this document requires an explicit semantic version bump in the `Protocol Version:` header, regeneration of `protocol/PROTOCOL.sha256`, and explicit human review before committing. Silent or unhashed edits MUST fail automated integrity verification.

## 2. Data Provenance, Zero Fabrication, and Data Gaps

1. **Prohibition of fabricated biological data**: Agents and researchers MUST NEVER fabricate, impute without disclosure, or substitute synthetic sequences, structures, labels, or measurements as real biological evidence.
2. **Public real-data provenance**: Every `case_study` with `claim_scope: biological_inference` MUST declare all external biological data sources (public repository, accession or version, license, and checksum when feasible) in `evidence_bundle.yaml`.
3. **Mandatory data-gap logging**: Any required biological dataset, database endpoint, pretrained checkpoint, or annotation table that is unavailable, restricted by license, rate-limited, or gated by credentials MUST be recorded in `data_gaps.yaml` with `source_name`, `reason`, `impact`, and `resolution_status`.
4. **Permitted synthetic scope**: Synthetic or simulated tensors are permitted **exclusively** inside unit tests and explicitly tagged `claim_scope: algorithmic_sanity_check` validations to verify estimator math or pipeline integrity. They MUST NEVER be reported as biological conclusions.

## 3. Popperian Hypothesis Contracts

Before executing experiments for any `case_study`, a machine-validated `hypothesis.yaml` (`HypothesisContract`) MUST be registered containing:

1. Unique `case_study_id`, `hypothesis_id`, `protocol_version`, and fixed integer `seed`.
2. Target model architecture/layer scope (`model_target`) and biological property under study (`biological_property`).
3. Explicit `claim_type` (`correlational` or `causal`).
4. Primary quantitative metric (`primary_metric`).
5. **Explicit Popperian `falsification_criteria`**: One or more quantitative threshold rules (`metric`, `operator`, `threshold`, `rationale`) specifying the exact empirical outcomes that falsify the hypothesis.
6. Explicit `required_controls` list conforming to Section 4.

## 4. Mandatory Null Controls and Epistemic Boundaries

Every `case_study` MUST run and record results for all baseline null controls appropriate to its claim type:

1. **Random-weight / untrained baseline (`random_weights`)**: Verifies that representational readability or internal structure arises from biological pretraining rather than architectural inductive bias, positional encoding, or tokenization alone.
2. **Label-permutation null (`label_shuffle`)**: Establishes the empirical chance distribution under label randomization with exact Monte Carlo p-values `(1 + count) / (n_permutations + 1)`.
3. **Sequence-composition & biophysical confounder null (`composition_null`)**: Verifies that decoded information provides measurable incremental signal beyond trivial sequence-level confounders (e.g., sequence length, amino-acid or nucleotide frequencies, GC content, or k-mer composition).
4. **Homology-disjoint partition verification (`homology_split`)**: Train, validation, and evaluation partitions MUST share zero sequence-cluster or homology-group identifiers (e.g., MMseqs2/CD-HIT clusters, family IDs, or genomic loci) to rule out close-homolog memorization.
5. **Prior and base-rate calibration (`prior_baseline`)**: Evaluates lift over trivial marginal-prior and majority-class baselines (e.g., prevalence-aware AUPRC, Brier skill score, Matthews correlation coefficient) to prevent accuracy inflation on imbalanced biological targets.
6. **Correlational readability vs. causal evidence (`causal_intervention`)**:
   - Linear probes, sparse autoencoders, attention weights, and representation similarity establish **correlational readability only** (`claim_type: correlational`).
   - Any **causal** claim (`claim_type: causal`) MUST provide direct interventional evidence (zero/mean ablation, activation patching, counterfactual resampling, or directional steering) demonstrating both a statistically significant behavioral delta and specificity exceeding matched random-unit or norm-matched control interventions.
7. **Multiple-testing control**: Multi-layer, multi-head, or multi-feature sweeps MUST apply false-discovery-rate correction (Benjamini-Hochberg FDR) before reporting discoveries.

## 5. Independent Validation and Rejected Hypotheses

1. **Independent validation (`independent_validation`)**: Findings proposed for promotion to verified results SHOULD undergo independent validation (fresh seeds, independent code path or alternate control perturbation) separated from initial exploration.
2. **Permanent logging of falsified hypotheses**: Whenever any falsification criterion triggers, the hypothesis status is `falsified`. It MUST be recorded permanently in `rejected_hypotheses.yaml` with the triggering criterion, observed value, threshold, and summary. Negative results are preserved as first-class scientific artifacts and MUST NOT be silently deleted or overwritten.

## 6. Deterministic End-to-End Reproducibility

Every verified `case_study` MUST pass deterministic verification (`bioai-interp verify-case`):

1. **Protocol match**: On-disk `protocol/PROTOCOL.md` matches `protocol/PROTOCOL.sha256`, and `evidence_bundle.yaml` references the exact matching `protocol_version` and `protocol_sha256`.
2. **Artifact integrity**: Every artifact listed in `evidence_bundle.yaml` exists under a relative path inside the case directory and matches its recorded SHA-256 digest.
3. **Claim-to-artifact correspondence**: Every reported claim in `claims.yaml` MUST reference an existing verified metric key in `metrics.json` within its declared numerical tolerance (`tolerance`) and cite a verified `supporting_artifact`.
4. **Clean-room seeded rerun**: Re-executing `reproduce_command` cleanly with the declared fixed seed in a headless environment MUST reproduce the reported `metrics.json` values within tolerance.
