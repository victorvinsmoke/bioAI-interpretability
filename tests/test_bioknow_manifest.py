"""Integrity, provenance, translation, and zero-leakage tests for BioKnow-Triplets v1."""

from __future__ import annotations

import json
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

REPO_ROOT = Path(__file__).resolve().parents[1]
FOUNDATION_DIR = REPO_ROOT / "scripts" / "foundation"
if str(FOUNDATION_DIR) not in sys.path:
    sys.path.insert(0, str(FOUNDATION_DIR))

from common import (  # noqa: E402
    AA20_SET,
    MAX_MANIFEST_TOTAL_BYTES,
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


def _load_metadata() -> pd.DataFrame:
    return pd.read_csv(
        METADATA_CSV,
        keep_default_na=False,
        dtype={
            "protein_id": str,
            "block": str,
            "split": str,
            "uniprot_acc": str,
            "pdb_id": str,
            "chain_id": str,
            "protein_seq": str,
            "cds_dna": str,
            "cath_id": str,
            "cath_c": str,
            "cath_a": str,
            "cath_t": str,
            "cath_h": str,
            "cath_all_t": str,
            "cath_all_h": str,
            "ec_number": str,
            "ec_class": str,
            "active_site_positions": str,
            "active_site_source": str,
            "tax_domain": str,
            "tax_phylum": str,
            "tax_class": str,
            "matched_natural_id": str,
            "matched_ss_class": str,
            "ss3_seq": str,
            "rsa_decile_seq": str,
        },
    )


def test_cds_translation_verifier_unit() -> None:
    """Unit check for strict CDS translation validation (standard & bacterial table 11)."""
    # Table 1 standard ATG start + TAA stop
    ok, has_stop, gc = verify_cds_translation("ATGGCTAAATAA", "MAK", genetic_code=1)
    assert ok is True
    assert has_stop is True
    assert 0.0 <= gc <= 1.0

    # Table 11 bacterial alternative start codon GTG -> M
    ok11, has_stop11, _ = verify_cds_translation("GTGGCTAAATGA", "MAK", genetic_code=11)
    assert ok11 is True
    assert has_stop11 is True

    # Reject single amino acid mismatch
    ok_bad, _, _ = verify_cds_translation("ATGGCTAAATAA", "MAR", genetic_code=1)
    assert ok_bad is False

    # Reject ambiguous base N
    ok_amb, _, _ = verify_cds_translation("ATGGCNAAATAA", "MAK", genetic_code=1)
    assert ok_amb is False


def test_pairwise_identity_bounds_unit() -> None:
    """Unit check for conservative global alignment identity metric."""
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

    # Data gaps file conforms to bioai_interp DataGapRegistry contract
    gaps_raw = yaml.safe_load(DATA_GAPS_YAML.read_text(encoding="utf-8"))
    reg = DataGapRegistry.model_validate(gaps_raw)
    assert reg.case_study_id == "bioknow_triplets_v1_foundation"


def test_corpus_blocks_and_block_a_exact_cds_triplets() -> None:
    """Verify corpus sizes, length bounds, 5-level annotations, and 100.0% Block A CDS translation."""
    df = _load_metadata()
    assert 600 <= len(df) <= 850, f"Unexpected total corpus size: {len(df)}"
    assert df["protein_id"].is_unique
    assert not df.duplicated(subset=["pdb_id", "chain_id"]).any()

    # Global sequence constraints: 50 <= L <= 350, standard 20 amino acids
    lengths = df["length"].astype(int)
    assert int(lengths.min()) >= 50
    assert int(lengths.max()) <= 350
    for seq, length_val, ss3, rsa_dec in zip(
        df["protein_seq"], lengths, df["ss3_seq"], df["rsa_decile_seq"], strict=False
    ):
        assert len(seq) == length_val
        assert set(seq) <= AA20_SET
        assert len(ss3) == length_val
        assert len(rsa_dec) == length_val

    # Block A: natural_triplets (500-600), res <= 2.5, cov >= 0.90, 100% exact CDS match
    blk_a = df[df["block"] == "natural_triplets"]
    assert 500 <= len(blk_a) <= 600, f"Block A size out of range [500, 600]: {len(blk_a)}"
    assert (blk_a["resolution"].astype(float) <= 2.5).all()
    assert (blk_a["struct_coverage"].astype(float) >= 0.90).all()
    assert (blk_a["cds_verified"].astype(bool)).all()

    for _, row in blk_a.iterrows():
        ok, _has_stop, _gc = verify_cds_translation(
            row["cds_dna"], row["protein_seq"], int(row["genetic_code"])
        )
        assert ok, f"Block A CDS exact translation mismatch for {row['protein_id']}"
        assert CATH_H_RE.match(row["cath_id"]), f"Invalid CATH ID for {row['protein_id']}"
        assert row["tax_domain"] in {"Bacteria", "Archaea", "Eukaryota"}
        assert float(row["mean_rsa"]) >= 0.0 and float(row["mean_rsa"]) <= 1.0
        assert int(row["n_long_range_contacts"]) >= 0

    # Balanced across all three domains of life
    dom_counts = blk_a["tax_domain"].value_counts().to_dict()
    for dom in ("Bacteria", "Archaea", "Eukaryota"):
        assert dom_counts.get(dom, 0) >= 120, f"Imbalanced domain {dom}: {dom_counts}"


def test_block_b_convergent_nise_integrity() -> None:
    """Verify Block B size, >=25 EC4 classes, active sites, distinct CATH-T, and <20% seq identity."""
    df = _load_metadata()
    splits = json.loads(SPLITS_JSON.read_text(encoding="utf-8"))

    blk_b = df[df["block"] == "convergent_nise"]
    assert 120 <= len(blk_b) <= 180, f"Block B size out of range [120, 180]: {len(blk_b)}"
    assert blk_b["ec_number"].nunique() >= 25, (
        f"Expected >= 25 EC4 classes in Block B, got {blk_b['ec_number'].nunique()}"
    )
    assert (blk_b["n_active_sites"].astype(int) >= 1).all()

    # Any verified CDS in Block B must translate 100.0% identically
    for _, row in blk_b.iterrows():
        assert EC4_RE.match(row["ec_number"])
        assert CATH_H_RE.match(row["cath_id"])
        if bool(row["cds_verified"]):
            ok, _, _ = verify_cds_translation(
                row["cds_dna"], row["protein_seq"], int(row["genetic_code"])
            )
            assert ok, f"Block B CDS mismatch for {row['protein_id']}"

    # Verify EVERY labeled cross-topology NISE pair
    row_by_id = df.set_index("protein_id").to_dict(orient="index")
    nise_pairs = splits["convergent_nise_pairs"]
    assert len(nise_pairs) >= 25
    for pair in nise_pairs:
        ra = row_by_id[pair["protein_id_a"]]
        rb = row_by_id[pair["protein_id_b"]]
        assert ra["block"] == "convergent_nise" and rb["block"] == "convergent_nise"
        assert ra["ec_number"] == rb["ec_number"] == pair["ec_number"]
        assert ra["split"] == rb["split"] == pair["split"]
        ta = {t for t in ra["cath_all_t"].split(";") if t}
        tb = {t for t in rb["cath_all_t"].split(";") if t}
        assert ta.isdisjoint(tb), f"NISE pair shares CATH-T: {pair}"
        ident = compute_pairwise_seq_identity(ra["protein_seq"], rb["protein_seq"])
        assert ident < 0.20, f"NISE pair seq identity >= 20%: {pair} ({ident:.4f})"


def test_block_c_denovo_folds_and_natural_matching() -> None:
    """Verify Block C size, zero CATH/UniProt annotations, and unique Block A length/SS matching."""
    df = _load_metadata()
    blk_a_ids = set(df[df["block"] == "natural_triplets"]["protein_id"])
    blk_c = df[df["block"] == "denovo_folds"]
    assert 80 <= len(blk_c) <= 120, f"Block C size out of range [80, 120]: {len(blk_c)}"
    assert (blk_c["resolution"].astype(float) <= 2.5).all()
    assert (blk_c["struct_coverage"].astype(float) >= 0.90).all()
    assert (blk_c["cath_id"] == "").all()
    assert (blk_c["uniprot_acc"] == "").all()
    assert (blk_c["tax_domain"] == "Synthetic").all()

    matched_ids = blk_c["matched_natural_id"].tolist()
    assert len(set(matched_ids)) == len(blk_c), "Block C natural matches must be unique 1-to-1"
    assert set(matched_ids) <= blk_a_ids
    med_diff = float(np.median(blk_c["matched_length_diff"].astype(float)))
    assert med_diff <= 15.0, f"Median |ΔL| between Block C and Block A too large: {med_diff}"


def test_zero_homology_and_ec_leakage_across_splits() -> None:
    """Formally validate 0% CATH-H overlap, 0% Block B EC overlap, and <30% cross-split identity."""
    df = _load_metadata()
    splits = json.loads(SPLITS_JSON.read_text(encoding="utf-8"))

    # 1. Zero CATH-H superfamily overlap via bioai_interp.controls.verify_homology_disjoint_split
    exp_df = df[df["split"] == "exploration"]
    val_df = df[df["split"] == "validation"]
    assert set(exp_df["protein_id"]).isdisjoint(set(val_df["protein_id"]))
    assert len(exp_df) + len(val_df) == len(df)

    exp_h = sorted({h for s in exp_df["cath_all_h"] for h in s.split(";") if h})
    val_h = sorted({h for s in val_df["cath_all_h"] for h in s.split(";") if h})
    ctrl_h = verify_homology_disjoint_split({"exploration": exp_h, "validation": val_h})
    assert ctrl_h.passed, f"CATH-H leakage detected: {ctrl_h.details}"
    assert ctrl_h.observed_value == 0.0

    # 40% exploration / 60% validation CATH-H proportion
    exp_frac = len(exp_h) / (len(exp_h) + len(val_h))
    assert 0.35 <= exp_frac <= 0.45, f"Exploration CATH-H fraction {exp_frac:.3f} far from 0.40"

    # 2. Zero Block B 4-digit EC overlap
    exp_b_ec = sorted(exp_df[exp_df["block"] == "convergent_nise"]["ec_number"].unique().tolist())
    val_b_ec = sorted(val_df[val_df["block"] == "convergent_nise"]["ec_number"].unique().tolist())
    ctrl_ec = verify_homology_disjoint_split({"exploration": exp_b_ec, "validation": val_b_ec})
    assert ctrl_ec.passed, f"Block B EC leakage detected: {ctrl_ec.details}"
    assert ctrl_ec.observed_value == 0.0

    # 3. Exhaustive cross-split sequence identity audit < 30%
    audit = splits["controls"]["cross_split_seq_identity_audit"]
    assert audit["passed"] is True
    assert audit["violations_ge_threshold"] == 0
    assert float(audit["max_cross_split_identity"]) < 0.30
    assert audit["total_cross_split_pairs_checked"] == len(exp_df) * len(val_df)

    # Independently re-verify the reported closest cross-split pair live
    max_pair = audit["max_pair"]
    if len(max_pair) == 2:
        seq_map = dict(zip(df["protein_id"], df["protein_seq"], strict=False))
        live_ident = compute_pairwise_seq_identity(seq_map[max_pair[0]], seq_map[max_pair[1]])
        assert live_ident < 0.30
