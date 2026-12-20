---
trigger: model_decision
description: "Apply when designing hypotheses, implementing statistical null controls, evaluating probes or interventions, or interpreting mechanistic evidence in biological AI models."
---

# Falsification Contracts and Null Controls

1. **Popperian Hypothesis Contract**: Require a valid `hypothesis.yaml` before launching experiments. Every hypothesis must declare explicit quantitative `falsification_criteria` (metric, operator, threshold, rationale) that define the exact condition under which the hypothesis is falsified.
2. **Mandatory Baseline Controls**: Include and log all five baseline controls in every `case_study`:
   - `random_weights`: Compare learned model representations against an untrained or randomly initialized baseline.
   - `label_shuffle`: Compute exact Monte Carlo permutation p-values `(1 + k) / (N + 1)` under label randomization.
   - `composition_null`: Measure incremental lift beyond sequence-level biophysical confounders (length, amino-acid/nucleotide frequencies, GC content, k-mer composition).
   - `homology_split`: Verify zero sequence-cluster or homology-group overlap across train/validation/test splits using `bioai_interp.controls.verify_homology_disjoint_split`.
   - `prior_baseline`: Compare performance against marginal-prior and majority-class baselines (prevalence, Brier skill score, MCC, AUPRC lift).
3. **Correlational vs. Causal Boundary**:
   - Probing accuracy, cosine similarity, SAE feature activation, and attention alignment support **only** `claim_type: correlational`.
   - Any `claim_type: causal` requires direct interventional evidence (`causal_intervention`: activation patching, zero/mean ablation, or steering) that is statistically significant and exceeds matched random-unit specificity controls.
4. **Multiple-Testing Correction**: Apply `bioai_interp.controls.benjamini_hochberg_fdr` across all multi-layer, multi-head, or multi-feature sweeps.
5. **Preserve Falsified Hypotheses**: When a falsification criterion triggers, record the outcome in `rejected_hypotheses.yaml` permanently. Never conceal or delete negative results.
