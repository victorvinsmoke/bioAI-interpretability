"""Integrity, provenance, translation, and zero-leakage tests for BioKnow-Triplets v1."""

from __future__ import annotations

import ast
import csv
import importlib
import importlib.util
import json
import re
import sys
import warnings
from collections import Counter
from pathlib import Path

import numpy as np
import pytest
import yaml

REPO_ROOT = Path(__file__).resolve().parents[1]
FOUNDATION_DIR = REPO_ROOT / "scripts" / "foundation"
if str(FOUNDATION_DIR) not in sys.path:
    sys.path.insert(0, str(FOUNDATION_DIR))

import common as common_mod  # noqa: E402
from common import (  # noqa: E402
    AA20_SET,
    MAX_MANIFEST_TOTAL_BYTES,
    _translate_cds_pure_python,
    assign_ss3_kabsch_sander,
    compute_pairwise_seq_identity,
    sha256_file,
    verify_cds_translation,
)

from bioai_interp.contracts import DataGapRegistry  # noqa: E402
from bioai_interp.controls import verify_homology_disjoint_split  # noqa: E402
from bioai_interp.protocol import verify_protocol_integrity  # noqa: E402

MANIFESTS_DIR = REPO_ROOT / "data" / "manifests"
METADATA_CSV = MANIFESTS_DIR / "bioknow_triplets_v1_metadata.csv"
SPLITS_JSON = MANIFESTS_DIR / "bioknow_triplets_v1_splits.json"
PROVENANCE_YAML = MANIFESTS_DIR / "bioknow_triplets_v1_provenance.yaml"
DATA_GAPS_YAML = MANIFESTS_DIR / "bioknow_triplets_v1_data_gaps.yaml"
CHECKSUMS_JSON = MANIFESTS_DIR / "bioknow_triplets_v1_checksums.json"

CATH_H_RE = re.compile(r"^\d+\.\d+\.\d+\.\d+$")
EC4_RE = re.compile(r"^\d+\.\d+\.\d+\.\d+$")


def _load_metadata() -> list[dict[str, str]]:
    """Load metadata manifest using stdlib csv so tests run in bare --extras dev CI."""
    with METADATA_CSV.open("r", encoding="utf-8", newline="") as fh:
        return list(csv.DictReader(fh))


def _as_bool(val: str) -> bool:
    return val.strip().lower() == "true"


def test_cds_translation_verifier_unit() -> None:
    """Unit check for strict CDS translation validation across NCBI tables 1, 4, 6, 11, 12."""
    # Table 1 standard ATG start + TAA stop
    ok, has_stop, gc = verify_cds_translation("ATGGCTAAATAA", "MAK", genetic_code=1)
    assert ok is True
    assert has_stop is True
    assert 0.0 <= gc <= 1.0

    # Table 11 bacterial alternative start codon GTG -> M
    ok11, has_stop11, _ = verify_cds_translation("GTGGCTAAATGA", "MAK", genetic_code=11)
    assert ok11 is True
    assert has_stop11 is True

    # Table 4 mold mitochondrial TGA -> W
    ok4, has_stop4, _ = verify_cds_translation("ATGTGATAA", "MW", genetic_code=4)
    assert ok4 is True
    assert has_stop4 is True

    # Table 6 ciliate nuclear TAA/TAG -> Q, TGA stop
    ok6, has_stop6, _ = verify_cds_translation("ATGTAATAGTGA", "MQQ", genetic_code=6)
    assert ok6 is True
    assert has_stop6 is True

    # Table 12 alternative yeast nuclear CTG -> S (and alternative start CTG -> M)
    ok12, has_stop12, _ = verify_cds_translation("ATGCTGTAA", "MS", genetic_code=12)
    assert ok12 is True
    assert has_stop12 is True
    ok12_alt, has_stop12_alt, _ = verify_cds_translation("CTGCTGTAA", "MS", genetic_code=12)
    assert ok12_alt is True
    assert has_stop12_alt is True

    # Reject single amino acid mismatch
    ok_bad, _, _ = verify_cds_translation("ATGGCTAAATAA", "MAR", genetic_code=1)
    assert ok_bad is False

    # Reject ambiguous base N
    ok_amb, _, _ = verify_cds_translation("ATGGCNAAATAA", "MAK", genetic_code=1)
    assert ok_amb is False


def test_cds_translation_pure_python_fallback_unit(monkeypatch: pytest.MonkeyPatch) -> None:
    """Verify exact pure-Python CDS translation across NCBI tables {1,2,3,4,5,6,11,12} even with Bio installed."""
    assert _translate_cds_pure_python("ATGGCTAAATAA", 1, has_stop=True) == "MAK"
    assert _translate_cds_pure_python("ATGGCTAAA", 1, has_stop=False) == "MAK"
    assert _translate_cds_pure_python("ATATGAGCGAGA", 2, has_stop=True) == "MWA"
    assert _translate_cds_pure_python("ATGCTTATATGATAA", 3, has_stop=True) == "MTMW"
    assert _translate_cds_pure_python("ATGTGATAA", 4, has_stop=True) == "MW"
    assert _translate_cds_pure_python("TTGAGAATATGATAG", 5, has_stop=True) == "MSMW"
    assert _translate_cds_pure_python("ATGTAATAGTGA", 6, has_stop=True) == "MQQ"
    assert _translate_cds_pure_python("GTGGCTAAATGA", 11, has_stop=True) == "MAK"
    assert _translate_cds_pure_python("CTGCTGTAA", 12, has_stop=True) == "MS"
    assert _translate_cds_pure_python("ATGGCTAAATAA", 99, has_stop=True) is None
    assert _translate_cds_pure_python("ATGTAAGCTAAA", 1, has_stop=False) is None

    # Force ImportError path so pure-Python branch is verified live on all Block A CDSs
    for mod_name in ("Bio", "Bio.Data", "Bio.Seq"):
        monkeypatch.setitem(sys.modules, mod_name, None)

    ok_12, has_stop_12, _ = verify_cds_translation("CTGCTGTAA", "MS", genetic_code=12)
    assert ok_12 is True and has_stop_12 is True
    rows = _load_metadata()
    blk_a = [r for r in rows if r["block"] == "natural_triplets"]
    for row in blk_a:
        ok, _, _ = verify_cds_translation(
            row["cds_dna"], row["protein_seq"], int(row["genetic_code"])
        )
        assert ok, f"Pure-Python fallback CDS mismatch for {row['protein_id']}"


def test_foundation_modules_do_not_suppress_global_warnings() -> None:
    """Importing foundation modules must not install a global warnings.filterwarnings('ignore')."""
    before = list(warnings.filters)
    importlib.reload(common_mod)
    assert list(warnings.filters) == before
    assert not any(
        f[0] == "ignore" and f[1] is None and f[2] is Warning and f[3] is None
        for f in warnings.filters
    )

    for rel_script in (
        "scripts/foundation/common.py",
        "scripts/foundation/verify_cpu_models_smoke.py",
    ):
        tree = ast.parse((REPO_ROOT / rel_script).read_text(encoding="utf-8"))
        for node in tree.body:
            if isinstance(node, ast.Expr) and isinstance(node.value, ast.Call):
                fn = node.value.func
                if isinstance(fn, ast.Attribute) and fn.attr == "filterwarnings":
                    raise AssertionError(f"Global warnings.filterwarnings call found in {rel_script}")


def test_kabsch_sander_antiparallel_wide_ring_unit() -> None:
    """Verify wide-ring antiparallel beta-bridge H-bond orientation (donor j+1->i-1, i+1->j-1)."""
    # Synthetic two-strand geometry (unit test only) with Pro at i-1=1 and j-1=6 so they cannot
    # act as donors; only the correct wide-ring hb[8, 1] and hb[3, 6] can assign 'E' at (2, 7).
    n_res = 10
    coords_n = np.zeros((n_res, 3), dtype=np.float64)
    coords_ca = np.zeros((n_res, 3), dtype=np.float64)
    coords_c = np.zeros((n_res, 3), dtype=np.float64)
    coords_o = np.zeros((n_res, 3), dtype=np.float64)
    is_pro = np.zeros(n_res, dtype=bool)
    is_pro[[1, 6]] = True

    # Strand 1: residues 0..4 along +x (C-N distance 1.33 A < 2.0 A); C=O points +y at res 1
    for k in range(5):
        x = 3.5 * k
        coords_n[k] = [x, 0.0, 0.0]
        coords_ca[k] = [x + 1.1, 0.0, 0.0]
        coords_c[k] = [x + 2.2, 0.0, 0.0]
        coords_o[k] = [x + 2.2, -1.23, 0.0]
    coords_o[1] = [coords_c[1, 0], 1.23, 0.0]  # acceptor C=O at i-1=1 points +y toward strand 2
    coords_o[2] = [coords_c[2, 0], -1.23, 0.0]  # C2-O2 points +y so H3 = N3 + 1.01*(+y) points toward j-1=6

    # Strand 2: residues 5..9 antiparallel along -x at y=4.13 A (clean chain break between 4 and 5)
    # Place N8 right opposite O1 (x = coords_c[1, 0]) and C6=O6 right opposite N3 (x = coords_n[3, 0])
    strand2_x = [17.0, 12.7, 10.5, 5.7, 2.2]
    for idx_s, k in enumerate(range(5, 10)):
        x = strand2_x[idx_s]
        coords_n[k] = [x, 4.13, 0.0]
        coords_ca[k] = [x - 0.8, 4.13, 0.0]
        coords_c[k] = [x - 1.5, 4.13, 0.0]
        coords_o[k] = [x - 1.5, 5.36, 0.0]
    # Ensure peptide bond C_{k-1}-N_k <= 1.9 A within strand 2
    for k in range(6, 10):
        coords_c[k - 1] = coords_n[k] + np.array([1.33, 0.0, 0.0])
        coords_o[k - 1] = coords_c[k - 1] + np.array([0.0, 1.23, 0.0])
    # Set exact H-bond donor/acceptor geometry:
    # 1) Donor 8 (N8 at x=5.7, y=4.13, H8 pointing -y via C7-O7 pointing -y) -> Acceptor 1 (C1=5.7, y=0, O1=+1.23)
    coords_n[8] = [coords_c[1, 0], 4.13, 0.0]
    coords_c[7] = [coords_c[1, 0] + 1.33, 4.13, 0.0]
    coords_o[7] = [coords_c[1, 0] + 1.33, 5.36, 0.0]  # C7-O7 = (0, -1.23, 0) -> H8 = N8 + (0, -1.01, 0)
    # 2) Donor 3 (N3 at x=10.5, y=0, H3 pointing +y via C2-O2 pointing +y) -> Acceptor 6 (C6=10.5, y=4.13, O6=2.90)
    coords_c[6] = [coords_n[3, 0], 4.13, 0.0]
    coords_o[6] = [coords_n[3, 0], 4.13 - 1.23, 0.0]
    coords_n[7] = [coords_n[3, 0] - 1.33, 4.13, 0.0]
    coords_c[5] = [coords_n[6, 0] + 1.33, 4.13, 0.0]
    coords_o[5] = [coords_n[6, 0] + 1.33, 5.36, 0.0]
    coords_c[2] = [coords_n[3, 0] - 1.33, 0.0, 0.0]
    coords_o[2] = [coords_n[3, 0] - 1.33, -1.23, 0.0]  # C2-O2 = (0, +1.23, 0) -> H3 = N3 + (0, +1.01, 0)
    coords_n[9] = [coords_c[8, 0] - 1.33, 4.13, 0.0]

    ss3 = assign_ss3_kabsch_sander(coords_n, coords_ca, coords_c, coords_o, is_pro)
    assert ss3[2] == "E" and ss3[7] == "E", f"Wide-ring antiparallel bridge missed: {ss3}"


def test_pairwise_identity_bounds_unit() -> None:
    """Unit check for conservative global alignment identity metric (requires Biopython)."""
    pytest.importorskip("Bio")
    s1 = "MQIFVKTLTGKTITLEVEPSDTIENVKAKIQDKEGIPPDQQRLIFAGKQLEDGRTLSDYNIQKESTLHLVLRLRGG"
    assert compute_pairwise_seq_identity(s1, s1) == 1.0
    s2 = "ACDEFGHIKLMNPQRSTVWY" * 4
    ident = compute_pairwise_seq_identity(s1, s2)
    assert 0.0 <= ident < 0.30


def test_manifest_files_size_checksums_and_protocol() -> None:
    """All 5 versioned manifests exist, stay < 3 MB total, match SHA-256, and bind frozen protocol."""
    files = [METADATA_CSV, SPLITS_JSON, PROVENANCE_YAML, DATA_GAPS_YAML, CHECKSUMS_JSON]
    for fp in files:
        assert fp.is_file(), f"Missing manifest file: {fp}"

    total_bytes = sum(fp.stat().st_size for fp in files)
    assert total_bytes < MAX_MANIFEST_TOTAL_BYTES, (
        f"Manifest files total {total_bytes:,} bytes >= 3 MiB limit"
    )

    proto = verify_protocol_integrity(REPO_ROOT / "protocol")
    assert proto.valid, proto.message

    checksums = json.loads(CHECKSUMS_JSON.read_text(encoding="utf-8"))
    assert checksums["protocol_sha256"] == proto.actual_sha256
    for rel_path, info in checksums["tracked_files"].items():
        fp = REPO_ROOT / rel_path
        assert fp.is_file(), f"Checksummed file missing: {rel_path}"
        assert fp.stat().st_size == info["size_bytes"]
        assert sha256_file(fp) == info["sha256"]

    prov = yaml.safe_load(PROVENANCE_YAML.read_text(encoding="utf-8"))
    assert prov["protocol_sha256"] == proto.actual_sha256
    assert prov["zero_data_fabrication"] is True
    assert prov["claim_scope"] == "biological_inference"
    sel = prov["selection_criteria"]
    assert sel["block_b_exclude_same_pdb_and_mcsa"] is True
    assert sel["block_b_exclude_heteromeric_subunit_pairs"] is True
    assert sel["block_c_within_split_matching"] is True
    assert 2.5 <= float(sel["block_b_resolution_max_angstrom"]) <= 2.8
    assert 0.85 <= float(sel["block_b_struct_coverage_min"]) <= 0.90
    assert len(prov["corpus_summary"]["block_b_ec_classes_covered"]) >= 4
    notes = prov.get("known_curatorial_notes") or []
    assert len(notes) >= 2
    assert any("1VQ8" in note for note in notes)
    assert any("EC 6" in note for note in notes)

    # Data gaps file conforms to bioai_interp DataGapRegistry contract
    gaps_raw = yaml.safe_load(DATA_GAPS_YAML.read_text(encoding="utf-8"))
    reg = DataGapRegistry.model_validate(gaps_raw)
    assert reg.case_study_id == "bioknow_triplets_v1_foundation"


def test_corpus_blocks_and_block_a_exact_cds_triplets() -> None:
    """Verify corpus sizes, length bounds, 5-level annotations, and 100.0% Block A CDS translation."""
    rows = _load_metadata()
    assert 600 <= len(rows) <= 850, f"Unexpected total corpus size: {len(rows)}"

    protein_ids = [r["protein_id"] for r in rows]
    assert len(protein_ids) == len(set(protein_ids))
    pdb_chains = [(r["pdb_id"], r["chain_id"]) for r in rows]
    assert len(pdb_chains) == len(set(pdb_chains))

    # Global sequence constraints: 50 <= L <= 350, standard 20 amino acids
    lengths = [int(r["length"]) for r in rows]
    assert min(lengths) >= 50
    assert max(lengths) <= 350
    for r, length_val in zip(rows, lengths, strict=False):
        seq = r["protein_seq"]
        assert len(seq) == length_val
        assert set(seq) <= AA20_SET
        assert len(r["ss3_seq"]) == length_val
        assert len(r["rsa_decile_seq"]) == length_val

    # Block A: natural_triplets (500-600), res <= 2.5, cov >= 0.90, 100% exact CDS match
    blk_a = [r for r in rows if r["block"] == "natural_triplets"]
    assert 500 <= len(blk_a) <= 600, f"Block A size out of range [500, 600]: {len(blk_a)}"
    assert all(float(r["resolution"]) <= 2.5 for r in blk_a)
    assert all(float(r["struct_coverage"]) >= 0.90 for r in blk_a)
    assert all(_as_bool(r["cds_verified"]) for r in blk_a)

    for row in blk_a:
        ok, _has_stop, _gc = verify_cds_translation(
            row["cds_dna"], row["protein_seq"], int(row["genetic_code"])
        )
        assert ok, f"Block A CDS exact translation mismatch for {row['protein_id']}"
        assert CATH_H_RE.match(row["cath_id"]), f"Invalid CATH ID for {row['protein_id']}"
        assert row["tax_domain"] in {"Bacteria", "Archaea", "Eukaryota"}
        assert 0.0 <= float(row["mean_rsa"]) <= 1.0
        assert int(row["n_long_range_contacts"]) >= 0

    # Balanced across all three domains of life
    dom_counts = dict(Counter(r["tax_domain"] for r in blk_a))
    for dom in ("Bacteria", "Archaea", "Eukaryota"):
        assert dom_counts.get(dom, 0) >= 120, f"Imbalanced domain {dom}: {dom_counts}"


def test_block_b_convergent_nise_integrity() -> None:
    """Verify Block B size, >=25 EC4 classes, active sites, distinct CATH-T, <20% seq id, and zero complex pairs."""
    rows = _load_metadata()
    splits = json.loads(SPLITS_JSON.read_text(encoding="utf-8"))
    prov = yaml.safe_load(PROVENANCE_YAML.read_text(encoding="utf-8"))
    max_b_res = float(prov["selection_criteria"]["block_b_resolution_max_angstrom"])
    min_b_cov = float(prov["selection_criteria"]["block_b_struct_coverage_min"])

    blk_b = [r for r in rows if r["block"] == "convergent_nise"]
    assert 80 <= len(blk_b) <= 180, f"Block B size out of range [80, 180]: {len(blk_b)}"
    unique_ec4 = {r["ec_number"] for r in blk_b}
    assert len(unique_ec4) >= 25, f"Expected >= 25 EC4 classes in Block B, got {len(unique_ec4)}"
    assert all(int(r["n_active_sites"]) >= 1 for r in blk_b)
    assert all(float(r["resolution"]) <= max_b_res for r in blk_b)
    assert all(float(r["struct_coverage"]) >= min_b_cov for r in blk_b)

    # Audited heteromeric/co-substrate/obsolete false-positive ECs must never re-enter Block B
    excluded_fp_ecs = {
        "2.7.8.7", "3.5.5.8", "4.2.1.84", "4.3.2.10", "1.8.4.8",
        "2.7.1.69", "3.2.2.3", "4.2.3.3", "3.1.21.4", "3.5.1.2",
    }
    assert unique_ec4.isdisjoint(excluded_fp_ecs), (
        f"False-positive ECs found in Block B: {sorted(unique_ec4 & excluded_fp_ecs)}"
    )

    # Any verified CDS in Block B must translate 100.0% identically
    for row in blk_b:
        assert EC4_RE.match(row["ec_number"])
        assert CATH_H_RE.match(row["cath_id"])
        if _as_bool(row["cds_verified"]):
            ok, _, _ = verify_cds_translation(
                row["cds_dna"], row["protein_seq"], int(row["genetic_code"])
            )
            assert ok, f"Block B CDS mismatch for {row['protein_id']}"

    # Verify EVERY labeled cross-topology NISE pair
    row_by_id = {r["protein_id"]: r for r in rows}
    nise_pairs = splits["convergent_nise_pairs"]
    assert len(nise_pairs) >= 25
    has_bio = importlib.util.find_spec("Bio") is not None
    for pair in nise_pairs:
        ra = row_by_id[pair["protein_id_a"]]
        rb = row_by_id[pair["protein_id_b"]]
        assert ra["block"] == "convergent_nise" and rb["block"] == "convergent_nise"
        assert ra["ec_number"] == rb["ec_number"] == pair["ec_number"]
        assert ra["split"] == rb["split"] == pair["split"]
        assert ra["pdb_id"] != rb["pdb_id"], f"NISE pair shares PDB structure: {pair}"
        mcsa_a = {m for m in ra["mcsa_id"].split(";") if m}
        mcsa_b = {m for m in rb["mcsa_id"].split(";") if m}
        assert mcsa_a.isdisjoint(mcsa_b), f"NISE pair shares M-CSA IDs {mcsa_a & mcsa_b}: {pair}"
        assert pair["cross_topology_verified"] is True
        assert float(pair["seq_identity"]) < 0.20
        ta = {t for t in ra["cath_all_t"].split(";") if t}
        tb = {t for t in rb["cath_all_t"].split(";") if t}
        assert ta.isdisjoint(tb), f"NISE pair shares CATH-T: {pair}"
        if has_bio:
            ident = compute_pairwise_seq_identity(ra["protein_seq"], rb["protein_seq"])
            assert ident < 0.20, f"NISE pair seq identity >= 20%: {pair} ({ident:.4f})"


def test_block_c_denovo_folds_and_natural_matching() -> None:
    """Verify Block C size, zero CATH/UniProt annotations, and unique within-split Block A matching."""
    rows = _load_metadata()
    splits = json.loads(SPLITS_JSON.read_text(encoding="utf-8"))
    row_by_id = {r["protein_id"]: r for r in rows}
    blk_a_ids = {r["protein_id"] for r in rows if r["block"] == "natural_triplets"}
    blk_c = [r for r in rows if r["block"] == "denovo_folds"]
    assert 80 <= len(blk_c) <= 120, f"Block C size out of range [80, 120]: {len(blk_c)}"
    assert all(float(r["resolution"]) <= 2.5 for r in blk_c)
    assert all(float(r["struct_coverage"]) >= 0.90 for r in blk_c)
    assert all(r["cath_id"] == "" for r in blk_c)
    assert all(r["uniprot_acc"] == "" for r in blk_c)
    assert all(r["tax_domain"] == "Synthetic" for r in blk_c)

    matched_ids = [r["matched_natural_id"] for r in blk_c]
    assert len(set(matched_ids)) == len(blk_c), "Block C natural matches must be unique 1-to-1"
    assert set(matched_ids) <= blk_a_ids
    for r in blk_c:
        nat = row_by_id[r["matched_natural_id"]]
        assert nat["split"] == r["split"], (
            f"Block C->A matched pair crosses splits: {r['protein_id']}({r['split']}) "
            f"vs {nat['protein_id']}({nat['split']})"
        )
    med_diff = float(np.median([float(r["matched_length_diff"]) for r in blk_c]))
    assert med_diff <= 15.0, f"Median |ΔL| between Block C and Block A too large: {med_diff}"

    assert splits["split_strategy"]["within_split_denovo_natural_matching"] is True
    assert splits["summary"]["block_c_same_split_matched_count"] == len(blk_c)
    matched_pairs = splits["denovo_natural_matched_pairs"]
    assert len(matched_pairs) == len(blk_c)
    for pair in matched_pairs:
        assert pair["same_split_verified"] is True
        rc = row_by_id[pair["denovo_protein_id"]]
        ra = row_by_id[pair["natural_protein_id"]]
        assert rc["split"] == ra["split"] == pair["split"]


def test_zero_homology_and_ec_leakage_across_splits() -> None:
    """Formally validate 0% CATH-H overlap, 0% Block B EC overlap, and <30% cross-split identity."""
    rows = _load_metadata()
    splits = json.loads(SPLITS_JSON.read_text(encoding="utf-8"))

    # 1. Zero CATH-H superfamily overlap via bioai_interp.controls.verify_homology_disjoint_split
    exp_rows = [r for r in rows if r["split"] == "exploration"]
    val_rows = [r for r in rows if r["split"] == "validation"]
    assert {r["protein_id"] for r in exp_rows}.isdisjoint({r["protein_id"] for r in val_rows})
    assert len(exp_rows) + len(val_rows) == len(rows)

    exp_h = sorted({h for r in exp_rows for h in r["cath_all_h"].split(";") if h})
    val_h = sorted({h for r in val_rows for h in r["cath_all_h"].split(";") if h})
    ctrl_h = verify_homology_disjoint_split({"exploration": exp_h, "validation": val_h})
    assert ctrl_h.passed, f"CATH-H leakage detected: {ctrl_h.details}"
    assert ctrl_h.observed_value == 0.0

    # 40% exploration / 60% validation CATH-H proportion
    exp_frac = len(exp_h) / (len(exp_h) + len(val_h))
    assert 0.35 <= exp_frac <= 0.45, f"Exploration CATH-H fraction {exp_frac:.3f} far from 0.40"

    # 2. Zero Block B 4-digit EC overlap
    exp_b_ec = sorted({r["ec_number"] for r in exp_rows if r["block"] == "convergent_nise"})
    val_b_ec = sorted({r["ec_number"] for r in val_rows if r["block"] == "convergent_nise"})
    ctrl_ec = verify_homology_disjoint_split({"exploration": exp_b_ec, "validation": val_b_ec})
    assert ctrl_ec.passed, f"Block B EC leakage detected: {ctrl_ec.details}"
    assert ctrl_ec.observed_value == 0.0

    # 3. Exhaustive cross-split sequence identity audit < 30%
    audit = splits["controls"]["cross_split_seq_identity_audit"]
    assert audit["passed"] is True
    assert audit["violations_ge_threshold"] == 0
    assert float(audit["max_cross_split_identity"]) < 0.30
    assert audit["total_cross_split_pairs_checked"] == len(exp_rows) * len(val_rows)

    # Independently re-verify the reported closest cross-split pair live when Biopython is installed
    max_pair = audit["max_pair"]
    if len(max_pair) == 2 and importlib.util.find_spec("Bio") is not None:
        seq_map = {r["protein_id"]: r["protein_seq"] for r in rows}
        live_ident = compute_pairwise_seq_identity(seq_map[max_pair[0]], seq_map[max_pair[1]])
        assert live_ident < 0.30
