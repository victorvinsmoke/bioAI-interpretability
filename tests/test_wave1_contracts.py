"""Contract, alignment, synthetic algorithmic sanity, and verify-case tests for Wave 1 (cs20-cs22)."""

from __future__ import annotations

import ast
import csv
import json
import math
import subprocess
import sys
import warnings
from pathlib import Path

import numpy as np
import yaml

REPO_ROOT = Path(__file__).resolve().parents[1]
FOUNDATION_DIR = REPO_ROOT / "scripts" / "foundation"
if str(FOUNDATION_DIR) not in sys.path:
    sys.path.insert(0, str(FOUNDATION_DIR))

import extract_bioknow_representations as ext_mod  # noqa: E402
import wave1_eval as eval_mod  # noqa: E402

from bioai_interp.contracts import (  # noqa: E402
    BASELINE_REQUIRED_CONTROLS,
    ClaimScope,
    ClaimType,
    ControlResult,
    DataGapRegistry,
    HypothesisContract,
    load_yaml_model,
)
from bioai_interp.controls import benjamini_hochberg_fdr, make_rng  # noqa: E402
from bioai_interp.protocol import verify_protocol_integrity  # noqa: E402
from bioai_interp.verifier import verify_case_study  # noqa: E402

WAVE1_CASES: tuple[str, ...] = (
    "case_studies/cs20_bioknow_five_level_abstraction",
    "case_studies/cs21_bioknow_nise_catalytic_invariance",
    "case_studies/cs22_bioknow_denovo_physics_vs_evolution",
)


def test_wave1_contracts_and_protocol_binding() -> None:
    """All Wave 1 hypothesis.yaml and data_gaps.yaml contracts validate strictly under Protocol v1.0.0."""
    proto = verify_protocol_integrity(REPO_ROOT / "protocol")
    assert proto.valid, proto.message

    for rel_case in WAVE1_CASES:
        case_dir = REPO_ROOT / rel_case
        hyp = load_yaml_model(case_dir / "hypothesis.yaml", HypothesisContract)
        gaps = load_yaml_model(case_dir / "data_gaps.yaml", DataGapRegistry)

        assert hyp.case_study_id == case_dir.name
        assert gaps.case_study_id == case_dir.name
        assert hyp.protocol_version == proto.protocol_version
        assert hyp.claim_type == ClaimType.CORRELATIONAL
        assert hyp.seed == 42
        assert set(BASELINE_REQUIRED_CONTROLS) <= set(hyp.required_controls)
        assert len(hyp.falsification_criteria) >= 5
        assert len(gaps.gaps) >= 3

        # Post-Stage-3 state-aware verification
        if (case_dir / "evidence_bundle.yaml").is_file():
            rep = verify_case_study(case_dir, protocol_dir=REPO_ROOT / "protocol", rerun=False)
            assert rep.passed, f"verify_case_study failed for {rel_case}: {rep.checks}"


def test_wave1_scripts_import_hygiene_and_no_global_warnings() -> None:
    """Wave 1 scripts must remain bare --extras dev safe with zero global warning suppression."""
    forbidden_top_level = {"torch", "transformers", "Bio", "pandas", "sklearn", "matplotlib", "requests"}
    before = list(warnings.filters)
    for rel_script in (
        "scripts/foundation/extract_bioknow_representations.py",
        "scripts/foundation/wave1_eval.py",
        "scripts/foundation/independent_validation_wave1.py",
    ):
        tree = ast.parse((REPO_ROOT / rel_script).read_text(encoding="utf-8"))
        for node in tree.body:
            if isinstance(node, ast.Import):
                for alias in node.names:
                    assert alias.name.split(".")[0] not in forbidden_top_level, (
                        f"Forbidden top-level import {alias.name} in {rel_script}"
                    )
            elif isinstance(node, ast.ImportFrom) and node.module:
                assert node.module.split(".")[0] not in forbidden_top_level, (
                    f"Forbidden top-level import {node.module} in {rel_script}"
                )
            elif isinstance(node, ast.Expr) and isinstance(node.value, ast.Call):
                fn = node.value.func
                if isinstance(fn, ast.Attribute) and fn.attr == "filterwarnings":
                    raise AssertionError(f"Global warnings.filterwarnings call in {rel_script}")
    assert list(warnings.filters) == before


def test_extractor_token_alignments_and_dry_run(tmp_path: Path) -> None:
    """Unit-test all 5 token/residue aligners on real edge cases and verify CLI --dry-run."""
    # 1. ESM-2
    body, act, non_act = ext_mod.align_esm2_tokens(["<cls>", "M", "A", "K", "<eos>"], "MAK", [2])
    assert body == [1, 2, 3] and act == [2] and non_act == [1, 3]

    # 2. Ankh-base (and fail-loud guard against unexpected leading BOS)
    body, act, non_act = ext_mod.align_ankh_tokens(["M", "A", "K", "</s>"], "MAK", [1, 3])
    assert body == [0, 1, 2] and act == [0, 2] and non_act == [1]
    try:
        ext_mod.align_ankh_tokens(["<bos>", "M", "A", "K", "</s>"], "MAK", [1])
        raise AssertionError("Expected ValueError on BOS-shifted Ankh tokens")
    except ValueError:
        pass

    # 2b. transformers 5.x Metaspace pre_tokenizer sanitizer for ankh_base
    class _FakeBackend:
        def __init__(self, pre_tok: object) -> None:
            self.pre_tokenizer = pre_tok

    class _FakeTok:
        def __init__(self, pre_tok: object) -> None:
            self.backend_tokenizer = _FakeBackend(pre_tok)

    fake_ankh = _FakeTok(pre_tok="metaspace")
    assert ext_mod.sanitize_tokenizer_for_model("ankh_base", fake_ankh) is True
    assert fake_ankh.backend_tokenizer.pre_tokenizer is None
    assert ext_mod.sanitize_tokenizer_for_model("ankh_base", fake_ankh) is False
    fake_esm = _FakeTok(pre_tok="keep")
    assert ext_mod.sanitize_tokenizer_for_model("esm2_t6_8m", fake_esm) is False
    assert fake_esm.backend_tokenizer.pre_tokenizer == "keep"

    # 3. NT-v2 6-mer + odd-length no-stop trailing 1-mers (1YAR_O pattern) + token-disjoint guard
    cds_odd = "ATGGCTAAA"  # L=3, len=9 (mod 6 == 3, no stop): 1x 6-mer + 3x 1-mers
    toks_nt = ["<cls>", "ATGGCT", "A", "A", "A"]
    spans, act_t, non_t = ext_mod.align_nt_v2_tokens(toks_nt, cds_odd, 3, [1])
    assert spans == [[1], [1], [2, 3, 4]]
    assert act_t == [1] and non_t == [2, 3, 4]  # residue 2 shares token 1 -> excluded from non_t!

    # 4. HyenaDNA truncation (>1024 nt) & optional BOS
    cds_long = "ATG" + ("GCT" * 349) + "TAA"  # L=350, 1053 nt
    toks_hy = ["[BOS]"] + list(cds_long[:1024]) + ["[SEP]"]
    b_hy, a_hy, n_hy, cov, trunc = ext_mod.align_hyenadna_tokens(toks_hy, cds_long, 350, [1, 307])
    assert trunc is True and cov == 341 and len(b_hy) == 1023 and len(a_hy) == 6 and len(n_hy) == 1017

    # 5. ProteinMPNN missing active-site density guard
    mq, aq, nq = ext_mod.align_mpnn_residues({0: 1, 1: 2, 2: 4}, [3])  # residue 3 unresolved in crystal
    assert mq == [0, 1, 2] and aq == [] and nq == [0, 1, 2]

    # 6. CLI --dry-run on real BioKnow-Triplets v1.0.1 manifest (<5s, zero .npz written)
    dry_out = tmp_path / "wave1_dry"
    proc = subprocess.run(
        [
            sys.executable,
            str(REPO_ROOT / "scripts/foundation/extract_bioknow_representations.py"),
            "--dry-run",
            "--output-dir",
            str(dry_out),
        ],
        capture_output=True,
        text=True,
        check=True,
    )
    payload = json.loads(proc.stdout)
    assert payload["mode"] == "dry_run"
    assert payload["n_rows"] == 733
    assert payload["models"]["esm2_t6_8m"]["n_valid"] == 733
    assert payload["models"]["nt_v2_50m"]["n_valid"] == 619
    assert payload["models"]["hyenadna_tiny_1k"]["n_truncated"] == 18
    assert payload["models"]["proteinmpnn_v48_020"]["n_active_valid"] == 198
    assert not list(dry_out.glob("*.npz"))


def test_wave1_eval_algorithmic_sanity_signal_and_null() -> None:
    """Synthetic algorithmic_sanity_check verifying probes, composition null, fold-pair weights, and era rules."""
    rng = make_rng(2026)
    n_tr, n_va, d = 80, 60, 16
    groups = [f"HCOMP_{i // 4:02d}" for i in range(n_tr)]

    # 1. SVD ridge + block-regularized composition_null: planted orthogonal signal vs pure-composition signal
    C_tr = rng.normal(size=(n_tr, 6))
    C_va = rng.normal(size=(n_va, 6))
    Z_tr = rng.normal(size=(n_tr, d))
    Z_va = rng.normal(size=(n_va, d))
    w_c = rng.normal(size=6)
    w_z = rng.normal(size=d)
    y_tr = 0.5 * (C_tr @ w_c) + 1.2 * (Z_tr @ w_z) + 0.1 * rng.normal(size=n_tr)
    y_va = 0.5 * (C_va @ w_c) + 1.2 * (Z_va @ w_z) + 0.1 * rng.normal(size=n_va)

    ctrl_sig = eval_mod.run_block_regularized_composition_null(
        Z_tr, C_tr, y_tr, Z_va, C_va, y_va, groups, n_permutations=99, seed=42
    )
    assert ctrl_sig.passed is True
    assert ctrl_sig.details["r2_lift"] > 0.25

    M = rng.normal(size=(6, d))
    R_comp_tr = C_tr @ M + 0.05 * rng.normal(size=(n_tr, d))
    R_comp_va = C_va @ M + 0.05 * rng.normal(size=(n_va, d))
    ctrl_null = eval_mod.run_block_regularized_composition_null(
        R_comp_tr, C_tr, y_tr, R_comp_va, C_va, y_va, groups, n_permutations=99, seed=42
    )
    assert ctrl_null.passed is False
    assert ctrl_null.details["r2_lift"] < 0.05

    # 2. Binary logistic calibration & AUROC on planted signal
    y_bin_tr = (Z_tr[:, 0] + 0.5 * Z_tr[:, 1] > 0.0).astype(np.int64)
    y_bin_va = (Z_va[:, 0] + 0.5 * Z_va[:, 1] > 0.0).astype(np.int64)
    probs_va, _, _ = eval_mod.binary_logistic_fit_predict(Z_tr, y_bin_tr, Z_va, groups)
    assert eval_mod.auroc_score(y_bin_va, probs_va) > 0.90

    # 2b. Hoisted svd_cache matches uncached SVD fits identically
    mu_z, sd_z = eval_mod.fit_standardizer(Z_tr)
    Z_tr_s = eval_mod.apply_standardizer(Z_tr, mu_z, sd_z)
    z_svd = np.linalg.svd(Z_tr_s, full_matrices=False)
    w_uncached, b_uncached = eval_mod._fit_binary_logistic_svd(Z_tr_s, y_bin_tr.astype(np.float64), 1.0)
    w_cached, b_cached = eval_mod._fit_binary_logistic_svd(
        Z_tr_s, y_bin_tr.astype(np.float64), 1.0, svd_cache=z_svd
    )
    assert np.allclose(w_uncached, w_cached, atol=1e-12) and math.isclose(b_uncached, b_cached, abs_tol=1e-12)
    y_mc_tr = np.digitize(Z_tr[:, 0], [-0.5, 0.5]).astype(np.int64)
    Wm_u, bm_u = eval_mod._fit_multinomial_softmax_svd(Z_tr_s, y_mc_tr, 3, 1.0)
    Wm_c, bm_c = eval_mod._fit_multinomial_softmax_svd(Z_tr_s, y_mc_tr, 3, 1.0, svd_cache=z_svd)
    assert np.allclose(Wm_u, Wm_c, atol=1e-12) and np.allclose(bm_u, bm_c, atol=1e-12)

    # 3. Hierarchical unique fold-pair weighting (5 AKR<->SDR ECs sum to equal weight as 1 other fold-pair)
    fake_pairs = [
        {"ec_number": f"1.1.1.{k}", "cath_t_a": "3.20.20", "cath_t_b": "3.40.50"} for k in range(5)
    ] + [
        {"ec_number": f"3.2.1.{k}", "cath_t_a": f"1.10.{k}", "cath_t_b": f"2.60.{k}"} for k in range(4)
    ]
    w = eval_mod.compute_hierarchical_fold_pair_weights(fake_pairs)
    scores = np.array([1.0] * 5 + [0.0] * 4)
    assert np.isclose(float(np.sum(w * scores)), 0.20, atol=1e-9)

    # 4. Zero-fabrication Block C era stratification (AI token beats pre-2022 date + version digits & underscores!)
    gql_mock = {
        "1PRE": {"rcsb_accession_info": {"deposit_date": "2020-03-10"}, "struct": {"title": "De novo Rosetta bundle"}},
        "2HAL": {"rcsb_accession_info": {"deposit_date": "2021-01-15"}, "struct": {"title": "Hallucinated de novo fold"}},
        "3NEW": {"rcsb_accession_info": {"deposit_date": "2025-02-01"}, "struct": {"title": "Designed monomer"}},
        "8UQF": {
            "rcsb_accession_info": {"deposit_date": "2023-10-23"},
            "struct": {"title": "Crystal structure of designed cortisol-binding protein hcy129_mpnn5"},
        },
        "9PYL": {
            "rcsb_accession_info": {"deposit_date": "2025-08-07"},
            "struct": {"title": "Crystal structure of Zn(II)-bound ZETA_2"},
            "struct_keywords": {"text": "de novo design, RFdiffusion2, AlphaFold3, zinc metallohydrolase"},
        },
        "4PRO": {
            "rcsb_accession_info": {"deposit_date": "2024-03-01"},
            "struct": {"title": "Designed progenitor chromatic bundle"},
        },
    }
    assert eval_mod.classify_block_c_design_era("1PRE", gql_mock)[0] == "pre_ai_physics_era"
    assert eval_mod.classify_block_c_design_era("2HAL", gql_mock)[0] == "ai_design_explicit"
    assert eval_mod.classify_block_c_design_era("3NEW", gql_mock)[0] == "post_2022_method_unverified"
    assert eval_mod.classify_block_c_design_era("8UQF", gql_mock)[0] == "ai_design_explicit"
    assert eval_mod.classify_block_c_design_era("9PYL", gql_mock)[0] == "ai_design_explicit"
    assert eval_mod.classify_block_c_design_era("4PRO", gql_mock)[0] == "post_2022_method_unverified"
    assert eval_mod.classify_block_c_design_era("4MIS", gql_mock)[0] == "unstratified"

    # 4b. Scale-invariant centered cosine similarity under T5 Pre-LN 1e5 scalar norm drift
    X_base = rng.normal(size=(12, 16))
    mu_u = np.mean(eval_mod._unit_normalize_rows(X_base[:6]), axis=0)
    sim_clean = eval_mod._centered_cosine_matrix(X_base, mu_u)
    scales = np.linspace(5e4, 8e5, 12)[:, None]
    X_scaled = X_base * scales
    mu_u_scaled = np.mean(eval_mod._unit_normalize_rows(X_scaled[:6]), axis=0)
    sim_scaled = eval_mod._centered_cosine_matrix(X_scaled, mu_u_scaled)
    assert np.allclose(sim_clean, sim_scaled, atol=1e-12)

    # 5. BH-FDR monotonicity & paired sign-flip test
    q, rej = benjamini_hochberg_fdr([0.001, 0.04, 0.50], alpha=0.05)
    assert q[0] <= q[1] <= q[2] and bool(rej[0]) is True and bool(rej[2]) is False
    assert eval_mod.paired_sign_flip_p(np.full(25, 0.30), n_flips=500, seed=42) < 0.01


def test_wave1_verify_case_rerun_compatibility(tmp_path: Path) -> None:
    """Verify Wave 1 governance emitter passes `bioai-interp verify-case --rerun` on both pass & falsified runs."""
    proto = verify_protocol_integrity(REPO_ROOT / "protocol")
    assert proto.valid

    for outcome, metric_val in (("corroborated", 0.25), ("falsified", 0.01)):
        case_dir = tmp_path / f"cs_wave1_{outcome}"
        case_dir.mkdir(parents=True)
        hyp = {
            "case_study_id": f"cs_wave1_{outcome}",
            "hypothesis_id": f"h_wave1_{outcome}",
            "title": "Algorithmic sanity check for Wave 1 verify-case compatibility",
            "protocol_version": proto.protocol_version,
            "seed": 42,
            "claim_type": "correlational",
            "model_target": "synthetic_sanity_model",
            "biological_property": "algorithmic_sanity_check",
            "primary_metric": "val_primary_score",
            "falsification_criteria": [
                {
                    "metric": "val_primary_score",
                    "operator": "le",
                    "threshold": 0.05,
                    "rationale": "Sanity check threshold.",
                }
            ],
            "required_controls": [c.value for c in BASELINE_REQUIRED_CONTROLS],
        }
        (case_dir / "hypothesis.yaml").write_text(yaml.safe_dump(hyp, sort_keys=False), encoding="utf-8")
        (case_dir / "data_gaps.yaml").write_text(
            yaml.safe_dump({"case_study_id": hyp["case_study_id"], "checked_at": "2026-12-26", "gaps": []}),
            encoding="utf-8",
        )
        # Emit tiny self-reproducing runner for clean-room --rerun verification
        runner = case_dir / "rerun_stub.py"
        runner.write_text(
            f"import json, sys; from pathlib import Path\n"
            f"out = Path(sys.argv[1]); out.mkdir(parents=True, exist_ok=True)\n"
            f"(out / 'metrics.json').write_text(json.dumps({{'val_primary_score': {metric_val}}}, indent=2, sort_keys=True) + '\\n')\n",
            encoding="utf-8",
        )
        controls = [
            ControlResult(
                control_type=c,
                passed=(outcome == "corroborated"),
                metric_name=f"ctrl_{c.value}",
                observed_value=metric_val,
                null_value=0.0,
            )
            for c in BASELINE_REQUIRED_CONTROLS
        ]
        res = eval_mod.write_case_governance_outputs(
            "cs20",
            case_dir,
            case_dir,
            {"val_primary_score": metric_val},
            controls,
            protocol_version=proto.protocol_version,
            protocol_sha256=proto.actual_sha256,
            manifest_sha256="0" * 64,
            seed=42,
            claim_scope=ClaimScope.ALGORITHMIC_SANITY_CHECK,
        )
        assert res["falsified"] is (outcome == "falsified")
        # Point bundle reproduce_command at our deterministic stub so verify_case_study --rerun runs offline
        bundle_raw = yaml.safe_load((case_dir / "evidence_bundle.yaml").read_text(encoding="utf-8"))
        bundle_raw["reproduce_command"] = ["{python}", "rerun_stub.py", "{out_dir}"]
        (case_dir / "evidence_bundle.yaml").write_text(
            yaml.safe_dump(bundle_raw, sort_keys=False), encoding="utf-8"
        )

        report = verify_case_study(case_dir, protocol_dir=REPO_ROOT / "protocol", rerun=True)
        assert report.passed, f"verify_case_study failed for {outcome}: {report.checks}"


def test_wave1_evaluators_end_to_end_on_real_manifest_schema(tmp_path: Path) -> None:
    """Exercise cs20, cs21, and cs22 evaluators end-to-end on real 733-row manifest with synthetic .npz cache."""
    manifest_path = REPO_ROOT / "data/manifests/bioknow_triplets_v1_metadata.csv"
    splits_path = REPO_ROOT / "data/manifests/bioknow_triplets_v1_splits.json"
    with manifest_path.open("r", encoding="utf-8", newline="") as fh:
        rows = list(csv.DictReader(fh))
    splits_data = json.loads(splits_path.read_text(encoding="utf-8"))
    pids = [r["protein_id"] for r in rows]
    n_rows = len(rows)
    rng = make_rng(777)

    # Write minimal synthetic algorithmic_sanity_check .npz caches (3 modalities, 2 layers, d=6)
    cache_dir = tmp_path / "wave1_cache"
    cache_dir.mkdir(parents=True)
    for mk, is_dna in (("nt_v2_50m", True), ("esm2_t6_8m", False), ("proteinmpnn_v48_020", False)):
        valid = np.array([r["cds_verified"] == "True" for r in rows], dtype=bool) if is_dna else np.ones(n_rows, dtype=bool)
        act_valid = valid & np.array([int(r["n_active_sites"]) > 0 for r in rows], dtype=bool)
        for cond in ("pretrained", "random_weights"):
            # Inject nonzero token mean with 1/sqrt(k) vs 1/sqrt(L-k) variance difference to verify
            # cs20 L4 uses non_active_k_matched_mean (preventing spurious AUROC=1.0 on random noise).
            mu_bias = np.full((1, 2, 6), 1.5, dtype=np.float32)
            cm = (mu_bias + rng.normal(scale=0.1, size=(n_rows, 2, 6))).astype(np.float32)
            am = (mu_bias + rng.normal(scale=0.8, size=(n_rows, 2, 6))).astype(np.float32)
            nm_unmatched = (mu_bias + rng.normal(scale=0.05, size=(n_rows, 2, 6))).astype(np.float32)
            nm_k_matched = (mu_bias + rng.normal(scale=0.8, size=(n_rows, 2, 6))).astype(np.float32)
            cm[~valid] = np.nan
            am[~act_valid] = np.nan
            nm_unmatched[~act_valid] = np.nan
            nm_k_matched[~act_valid] = np.nan
            np.savez_compressed(
                cache_dir / f"{mk}__{cond}.npz",
                protein_ids=np.asarray(pids, dtype="<U16"),
                layer_indices=np.asarray([0, 1], dtype=np.int32),
                layer_depths=np.asarray([0.0, 1.0], dtype=np.float32),
                layer_names=np.asarray(["layer_00", "layer_01"], dtype="<U16"),
                chain_mean=cm,
                active_site_mean=am,
                non_active_mean=nm_unmatched,
                non_active_k_matched_mean=nm_k_matched,
                valid_mask=valid,
                active_site_valid_mask=act_valid,
                truncated_mask=np.zeros(n_rows, dtype=bool),
                metadata_json=np.asarray(json.dumps({"encoder_layer_indices": [0, 1]}), dtype="<U64"),
            )

    loaded = eval_mod.load_representation_cache(
        cache_dir, pids, models=["nt_v2_50m", "esm2_t6_8m", "proteinmpnn_v48_020"]
    )
    m20, c20 = eval_mod.evaluate_cs20(rows, loaded, seed=42, n_permutations=19)
    # Under pure k-matched noise, L4 validation AUROC must stay near chance (~0.5), never saturating to 1.0
    for mk_chk in ("nt_v2_50m", "esm2_t6_8m", "proteinmpnn_v48_020"):
        assert m20["per_model_results"][mk_chk]["levels"]["L4"]["val_score"] < 0.70
        assert m20["per_model_results"][mk_chk]["levels"]["L4"]["random_weights_score"] < 0.70
    m21, c21 = eval_mod.evaluate_cs21(rows, splits_data, loaded, seed=42, n_permutations=19)
    m22_nometa, c22 = eval_mod.evaluate_cs22(rows, splits_data, loaded, rcsb_graphql_map=None, seed=42, n_flips=99)

    # Verify fail-closed anti-circularity gate when RCSB era metadata is absent
    assert m22_nometa["pre_ai_era_metadata_available"] is False
    assert m22_nometa["val_pre_ai_physics_era_plm_minus_3d_interaction"] == 0.0

    # Verify every registered hypothesis.yaml metric key is emitted and finite across cs20/cs21/cs22
    for rel_case, metrics, ctrls in (
        (WAVE1_CASES[0], m20, c20),
        (WAVE1_CASES[1], m21, c21),
        (WAVE1_CASES[2], m22_nometa, c22),
    ):
        hyp = load_yaml_model(REPO_ROOT / rel_case / "hypothesis.yaml", HypothesisContract)
        assert hyp.primary_metric in metrics and math.isfinite(float(metrics[hyp.primary_metric]))
        for crit in hyp.falsification_criteria:
            assert crit.metric in metrics and math.isfinite(float(metrics[crit.metric])), (
                f"Missing or non-finite falsification metric {crit.metric} in {rel_case}"
            )
        assert {c.control_type for c in ctrls} >= set(BASELINE_REQUIRED_CONTROLS)
