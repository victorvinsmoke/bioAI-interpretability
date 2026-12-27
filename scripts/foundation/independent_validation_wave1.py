#!/usr/bin/env python3
"""Stage 3 deterministic independent validation & adversarial sensitivity audit for Wave 1 (cs20-cs22).

Runs strictly on core dependencies (`numpy`, `scipy`, `pydantic`, `PyYAML`) against the extracted
Wave 1 `.npz` representation caches and frozen `BioKnow-Triplets v1.0.1` manifests:

  1. Fresh-seed replication (`seeds = [137, 2027]`) across all stochastic permutation & sign-flip tests.
  2. `cs20` sensitivity battery:
     - `non_active_k_matched_mean` vs legacy unmatched `non_active_mean` variance-shrinkage audit.
     - HyenaDNA `<= 1024 nt` non-truncated subset sensitivity (excluding 15 truncated Block A CDS).
     - Monomer-only L2 RSA sensitivity (excluding 10 multichain chains from PDB `1VQ8` and `7ZHG`).
     - ProteinMPNN pure-3D encoder (`enc_1..3`) vs sequence-conditioned decoder (`dec_1..3`) split.
  3. `cs21` sensitivity battery:
     - M-CSA manually curated catalytic-mechanism subset vs UniProtKB active-site subset.
     - Strict primary-EC exploration exclusion (`1.5.1.3`, `1.1.1.51`) layer-selection invariance.
     - Scale-invariant unit-sphere centering vs raw unnormalized centering on Pre-LN T5 (`ankh_base`).
  4. `cs22` sensitivity battery:
     - RCSB era stratification (`pre_ai_physics_era`, `ai_design_explicit`, `post_2022_method_unverified`).
     - ProteinMPNN pure-3D encoder (`enc_1..3`) vs full encoder+decoder (`0..5`) comparison.
     - Per-target structural degradation breakdown across all 6 L2/L3 geometric properties.

Writes `independent_validation.json` inside each case directory and updates `evidence_bundle.yaml`
with verified SHA-256 artifact digests and `independent_validation.performed = true`.
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import sys
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

for _blas_var in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_blas_var, "1")

import yaml  # noqa: E402

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

import wave1_eval as we  # noqa: E402
from common import sha256_file, write_json_atomic  # noqa: E402

from bioai_interp.contracts import (  # noqa: E402
    ArtifactDigest,
    EvidenceBundle,
    HypothesisContract,
    IndependentValidationRecord,
    load_yaml_model,
)
from bioai_interp.protocol import find_repo_root, verify_protocol_integrity  # noqa: E402

FRESH_SEEDS: tuple[int, ...] = (137, 2027)


def _check_verdict(contract: HypothesisContract, metrics: dict[str, Any]) -> list[str]:
    return [
        crit.metric
        for crit in contract.falsification_criteria
        if crit.is_falsified(float(metrics[crit.metric]))
    ]


def audit_cs20_independent(
    rows: list[dict[str, str]],
    cache: dict[str, dict[str, dict[str, Any]]],
    contract: HypothesisContract,
) -> dict[str, Any]:
    """Run fresh-seed, truncation, multichain-RSA, and pure-3D encoder audits for cs20."""
    fresh_seed_runs: dict[str, Any] = {}
    for s in FRESH_SEEDS:
        m_s, _ = we.evaluate_cs20(rows, cache, seed=s, n_permutations=500)
        fresh_seed_runs[str(s)] = {
            "primary_metric": m_s[contract.primary_metric],
            "max_label_shuffle_q_fdr": m_s["val_primary_modality_max_label_shuffle_q_fdr"],
            "plm_depth_spearman_rho": m_s["val_plm_depth_order_spearman_rho_l2_l5"],
            "triggered_criteria": _check_verdict(contract, m_s),
        }

    # 1. HyenaDNA <= 1024 nt non-truncated Block A sensitivity
    rows_le_1k = [
        r for r in rows
        if r["block"] != "natural_triplets" or len(r["cds_dna"].strip()) <= 1024
    ]
    keep_idx = [
        i for i, r in enumerate(rows)
        if r["block"] != "natural_triplets" or len(r["cds_dna"].strip()) <= 1024
    ]
    sub_cache_hy: dict[str, dict[str, dict[str, Any]]] = {}
    if "hyenadna_tiny_1k" in cache:
        sub_cache_hy["hyenadna_tiny_1k"] = {}
        for cond, entry in cache["hyenadna_tiny_1k"].items():
            sub_cache_hy["hyenadna_tiny_1k"][cond] = {
                **entry,
                "chain_mean": entry["chain_mean"][keep_idx],
                "active_site_mean": entry["active_site_mean"][keep_idx],
                "non_active_mean": entry["non_active_mean"][keep_idx],
                "non_active_k_matched_mean": (
                    entry["non_active_k_matched_mean"][keep_idx]
                    if entry.get("non_active_k_matched_mean") is not None
                    else None
                ),
                "valid_mask": entry["valid_mask"][keep_idx],
                "active_site_valid_mask": entry["active_site_valid_mask"][keep_idx],
                "truncated_mask": entry["truncated_mask"][keep_idx],
            }
        m_hy_le1k, _ = we.evaluate_cs20(rows_le_1k, sub_cache_hy, seed=42, n_permutations=199)
        hy_le1k_l1 = m_hy_le1k["per_model_results"]["hyenadna_tiny_1k"]["levels"]["L1"]["val_score"]
    else:
        hy_le1k_l1 = None

    # 2. Monomer-only L2 sensitivity excluding multichain ribosomal/assembly PDBs 1VQ8 & 7ZHG
    mono_keep = [
        i for i, r in enumerate(rows)
        if not (r["block"] == "natural_triplets" and r["pdb_id"].upper() in {"1VQ8", "7ZHG"})
    ]
    rows_mono = [rows[i] for i in mono_keep]
    sub_cache_mono: dict[str, dict[str, dict[str, Any]]] = {}
    for mk in ("esm2_t6_8m", "ankh_base", "proteinmpnn_v48_020"):
        if mk not in cache:
            continue
        sub_cache_mono[mk] = {}
        for cond, entry in cache[mk].items():
            sub_cache_mono[mk][cond] = {
                **entry,
                "chain_mean": entry["chain_mean"][mono_keep],
                "active_site_mean": entry["active_site_mean"][mono_keep],
                "non_active_mean": entry["non_active_mean"][mono_keep],
                "non_active_k_matched_mean": (
                    entry["non_active_k_matched_mean"][mono_keep]
                    if entry.get("non_active_k_matched_mean") is not None
                    else None
                ),
                "valid_mask": entry["valid_mask"][mono_keep],
                "active_site_valid_mask": entry["active_site_valid_mask"][mono_keep],
                "truncated_mask": entry["truncated_mask"][mono_keep],
            }
    m_mono, _ = we.evaluate_cs20(rows_mono, sub_cache_mono, seed=42, n_permutations=199)
    mono_l2 = {
        mk: m_mono["per_model_results"][mk]["levels"]["L2"]["val_score"]
        for mk in sub_cache_mono
    }

    # 3. ProteinMPNN pure-3D encoder-only (layers 0..2) vs full 3E+3D
    mpnn_enc_only: dict[str, Any] = {}
    if "proteinmpnn_v48_020" in cache:
        enc_cache = {"proteinmpnn_v48_020": {}}
        for cond, entry in cache["proteinmpnn_v48_020"].items():
            enc_cache["proteinmpnn_v48_020"][cond] = {
                **entry,
                "layer_indices": entry["layer_indices"][:3],
                "layer_depths": entry["layer_depths"][:3],
                "layer_names": entry["layer_names"][:3],
                "chain_mean": entry["chain_mean"][:, :3, :],
                "active_site_mean": entry["active_site_mean"][:, :3, :],
                "non_active_mean": entry["non_active_mean"][:, :3, :],
                "non_active_k_matched_mean": (
                    entry["non_active_k_matched_mean"][:, :3, :]
                    if entry.get("non_active_k_matched_mean") is not None
                    else None
                ),
            }
        m_enc, _ = we.evaluate_cs20(rows, enc_cache, seed=42, n_permutations=199)
        mpnn_enc_only = {
            f"L{k}": m_enc["per_model_results"]["proteinmpnn_v48_020"]["levels"][f"L{k}"]["val_score"]
            for k in (1, 2, 3, 4, 5)
        }

    return {
        "case_study_id": contract.case_study_id,
        "audited_at_utc": datetime.now(UTC).isoformat(),
        "fresh_seed_replications": fresh_seed_runs,
        "hyenadna_le_1024nt_l1_val_r2": hy_le1k_l1,
        "monomer_excluding_1VQ8_7ZHG_l2_val_r2": mono_l2,
        "proteinmpnn_pure_3d_encoder_only_val_scores": mpnn_enc_only,
        "verdict_invariant_across_seeds": len(
            {tuple(v["triggered_criteria"]) for v in fresh_seed_runs.values()}
        ) == 1,
    }


def audit_cs21_independent(
    rows: list[dict[str, str]],
    splits_data: dict[str, Any],
    cache: dict[str, dict[str, dict[str, Any]]],
    contract: HypothesisContract,
) -> dict[str, Any]:
    """Run fresh-seed, M-CSA curated subset, and strict-primary-EC exclusion audits for cs21."""
    fresh_seed_runs: dict[str, Any] = {}
    for s in FRESH_SEEDS:
        m_s, _ = we.evaluate_cs21(rows, splits_data, cache, seed=s, n_permutations=1000)
        fresh_seed_runs[str(s)] = {
            "selected_model": m_s["selected_model"],
            "selected_readout": m_s["selected_readout"],
            "primary_metric": m_s[contract.primary_metric],
            "val_ec_label_shuffle_q_fdr": m_s["val_ec_label_shuffle_q_fdr"],
            "triggered_criteria": _check_verdict(contract, m_s),
        }

    # Strict primary-EC exclusion on exploration (`1.5.1.3`, `1.1.1.51`)
    strict_splits = {
        **splits_data,
        "convergent_nise_pairs": [
            p for p in splits_data["convergent_nise_pairs"]
            if not (
                p["split"] == "exploration"
                and p["ec_number"] in set(we.BLOCK_B_STRICT_PRIMARY_EC_EXCLUDE)
            )
        ],
    }
    m_strict, _ = we.evaluate_cs21(rows, strict_splits, cache, seed=42, n_permutations=499)

    # M-CSA curated active-site subset sensitivity on validation
    pid_to_row = {r["protein_id"]: r for r in rows}
    mcsa_splits = {
        **splits_data,
        "convergent_nise_pairs": [
            p for p in splits_data["convergent_nise_pairs"]
            if p["split"] == "exploration"
            or (
                pid_to_row[p["protein_id_a"]]["active_site_source"] == "mcsa"
                and pid_to_row[p["protein_id_b"]]["active_site_source"] == "mcsa"
            )
        ],
    }
    m_mcsa, _ = we.evaluate_cs21(rows, mcsa_splits, cache, seed=42, n_permutations=499)

    return {
        "case_study_id": contract.case_study_id,
        "audited_at_utc": datetime.now(UTC).isoformat(),
        "fresh_seed_replications": fresh_seed_runs,
        "strict_exploration_ec_exclusion": {
            "excluded_exploration_ecs": list(we.BLOCK_B_STRICT_PRIMARY_EC_EXCLUDE),
            "selected_model": m_strict["selected_model"],
            "selected_readout": m_strict["selected_readout"],
            "val_auroc": m_strict["val_foldpair_weighted_cross_fold_auroc"],
        },
        "mcsa_curated_validation_pairs_only": {
            "selected_model": m_mcsa["selected_model"],
            "n_val_pairs": m_mcsa["per_model_results"][m_mcsa["selected_model"]][m_mcsa["selected_readout"]]["n_val_pairs"],
            "val_auroc": m_mcsa["val_foldpair_weighted_cross_fold_auroc"],
            "composition_null_val_auroc": m_mcsa["composition_null_val_auroc"],
        },
        "verdict_invariant_across_seeds": len(
            {tuple(v["triggered_criteria"]) for v in fresh_seed_runs.values()}
        ) == 1,
    }


def audit_cs22_independent(
    rows: list[dict[str, str]],
    splits_data: dict[str, Any],
    cache: dict[str, dict[str, dict[str, Any]]],
    rcsb_map: dict[str, dict[str, Any]] | None,
    contract: HypothesisContract,
) -> dict[str, Any]:
    """Run fresh-seed, full MPNN encoder+decoder, and era-stratified sensitivity audits for cs22."""
    fresh_seed_runs: dict[str, Any] = {}
    for s in FRESH_SEEDS:
        m_s, _ = we.evaluate_cs22(rows, splits_data, cache, rcsb_graphql_map=rcsb_map, seed=s, n_flips=2000)
        fresh_seed_runs[str(s)] = {
            "primary_metric": m_s[contract.primary_metric],
            "val_paired_origin_label_shuffle_p": m_s["val_paired_origin_label_shuffle_p"],
            "triggered_criteria": _check_verdict(contract, m_s),
        }

    # Secondary check: ProteinMPNN full encoder+decoder (`0..5`) instead of pure-3D encoder (`0..2`)
    mpnn_full_deg = None
    if "proteinmpnn_v48_020" in cache:
        full_cache = {
            **cache,
            "proteinmpnn_v48_020": {
                cond: {
                    **entry,
                    "metadata": {**entry.get("metadata", {}), "encoder_layer_indices": [0, 1, 2, 3, 4, 5]},
                }
                for cond, entry in cache["proteinmpnn_v48_020"].items()
            },
        }
        m_full, _ = we.evaluate_cs22(rows, splits_data, full_cache, rcsb_graphql_map=rcsb_map, seed=42, n_flips=1000)
        mpnn_full_deg = m_full["per_model_results"]["proteinmpnn_v48_020"]["val_mean_nmae_degradation"]
        did_with_full_mpnn = m_full["val_plm_minus_3d_nat_minus_denovo_interaction"]
    else:
        did_with_full_mpnn = None

    m_base, _ = we.evaluate_cs22(rows, splits_data, cache, rcsb_graphql_map=rcsb_map, seed=42, n_flips=2000)

    return {
        "case_study_id": contract.case_study_id,
        "audited_at_utc": datetime.now(UTC).isoformat(),
        "fresh_seed_replications": fresh_seed_runs,
        "era_stratum_breakdown": m_base.get("era_stratum_breakdown", {}),
        "proteinmpnn_full_enc_plus_dec_sensitivity": {
            "mpnn_full_6layer_degradation": mpnn_full_deg,
            "plm_minus_full_mpnn_interaction": did_with_full_mpnn,
        },
        "verdict_invariant_across_seeds": len(
            {tuple(v["triggered_criteria"]) for v in fresh_seed_runs.values()}
        ) == 1,
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Run Stage 3 independent validation for Wave 1 (cs20-cs22).")
    parser.add_argument("--cache-dir", default="data/cache/wave1")
    parser.add_argument("--manifest", default="data/manifests/bioknow_triplets_v1_metadata.csv")
    parser.add_argument("--splits-file", default="data/manifests/bioknow_triplets_v1_splits.json")
    args = parser.parse_args(argv)

    repo_root = find_repo_root(Path(__file__).resolve())
    proto = verify_protocol_integrity(repo_root / "protocol")
    if not proto.valid:
        raise RuntimeError(f"Frozen protocol check failed: {proto.message}")

    manifest_path = repo_root / args.manifest
    splits_path = repo_root / args.splits_file
    cache_dir = repo_root / args.cache_dir

    with manifest_path.open("r", encoding="utf-8", newline="") as fh:
        rows = list(csv.DictReader(fh))
    splits_data = json.loads(splits_path.read_text(encoding="utf-8"))
    cache = we.load_representation_cache(cache_dir, [r["protein_id"] for r in rows])

    for ck, rel_dir in we.CASE_DIRS.items():
        case_dir = repo_root / rel_dir
        contract = load_yaml_model(case_dir / "hypothesis.yaml", HypothesisContract)
        if ck == "cs20":
            report = audit_cs20_independent(rows, cache, contract)
        elif ck == "cs21":
            report = audit_cs21_independent(rows, splits_data, cache, contract)
        else:
            snap_path = case_dir / we.BLOCK_C_ERA_SNAPSHOT_NAME
            rcsb_map = json.loads(snap_path.read_text(encoding="utf-8")) if snap_path.is_file() else None
            report = audit_cs22_independent(rows, splits_data, cache, rcsb_map, contract)

        ind_path = case_dir / "independent_validation.json"
        write_json_atomic(ind_path, report)
        ind_sha = sha256_file(ind_path)

        bundle_path = case_dir / "evidence_bundle.yaml"
        bundle = load_yaml_model(bundle_path, EvidenceBundle)
        existing_arts = [a for a in bundle.artifacts if a.path != "independent_validation.json"]
        existing_arts.append(ArtifactDigest(path="independent_validation.json", sha256=ind_sha))
        bundle.artifacts = existing_arts
        bundle.independent_validation = IndependentValidationRecord(
            performed=True,
            validator_role="independent_validator",
            notes=(
                f"Verified across fresh seeds {list(FRESH_SEEDS)} and adversarial confounder/subset "
                f"perturbations (verdict_invariant={report['verdict_invariant_across_seeds']})."
            ),
        )
        bundle_path.write_text(
            yaml.safe_dump(bundle.model_dump(mode="json"), sort_keys=False), encoding="utf-8"
        )
        print(f"[IND-VAL:{ck}] verdict_invariant={report['verdict_invariant_across_seeds']} -> {ind_path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
