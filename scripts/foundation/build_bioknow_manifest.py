#!/usr/bin/env python3
"""Deterministic curator and homology-disjoint split builder for BioKnow-Triplets v1.

Reads strictly from real public biological data cached by `fetch_bioknow_triplets.py`
under `data/raw/foundation/` and `data/cache/foundation/` (zero data fabrication) and
produces lightweight, versioned manifests (< 3 MB total) under `data/manifests/`:
  - `bioknow_triplets_v1_metadata.csv`
  - `bioknow_triplets_v1_splits.json`
  - `bioknow_triplets_v1_provenance.yaml`
  - `bioknow_triplets_v1_data_gaps.yaml`
  - `bioknow_triplets_v1_checksums.json`
"""

from __future__ import annotations

import argparse
import concurrent.futures
import gzip
import json
import os
import re
import sys
import time
from collections import Counter, defaultdict
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import yaml
from scipy.optimize import linear_sum_assignment

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

from common import (  # noqa: E402
    DEFAULT_SEED,
    EC_CLASS_NAMES,
    MAX_MANIFEST_TOTAL_BYTES,
    compute_pairwise_seq_identity,
    compute_sequence_biophysics,
    extract_structure_features_from_cif,
    is_standard_protein,
    sha256_file,
    verify_cds_translation,
    write_json_atomic,
)

from bioai_interp.contracts import (  # noqa: E402
    DataGapEntry,
    DataGapReason,
    DataGapRegistry,
    GapResolutionStatus,
)
from bioai_interp.controls import (  # noqa: E402
    make_rng,
    verify_homology_disjoint_split,
)
from bioai_interp.protocol import find_repo_root, verify_protocol_integrity  # noqa: E402

EC4_RE = re.compile(r"^\d+\.\d+\.\d+\.\d+$")

# Obsolete or broad umbrella ECs unsuitable for strict single-reaction convergent NISE benchmarking:
#   - 2.7.1.69: obsoleted by IUBMB (split into sugar-specific PTS ECs 2.7.1.191-208) & mixes IIA/IIB/PtsN
#   - 3.1.21.4: broad restriction-endonuclease umbrella across distinct DNA sites & CATH over-split PD-(D/E)XK
EXCLUDED_UMBRELLA_OR_OBSOLETE_ECS: frozenset[str] = frozenset({"2.7.1.69", "3.1.21.4"})

_SUBUNIT_COMPLEX_RE = re.compile(
    r"^(?P<complex>.+?)\s+"
    r"(?:(?:(?:alpha|beta|gamma|delta|epsilon|large|small|heavy|light|catalytic|regulatory)\s+)?"
    r"(?:subunit|component)"
    r"|(?:alpha|beta|gamma|delta|epsilon|large|small|heavy|light)\s+chain)\b",
    re.IGNORECASE,
)
_HETEROMER_COMMENT_RE = re.compile(
    r"\bhetero(?:dimer|trimer|tetramer|pentamer|hexamer|heptamer|octamer|multimer|oligomer|complex|meric)\b",
    re.IGNORECASE,
)
_NON_CATALYTIC_PARTNER_RE = re.compile(
    r"\b(?:acyl carrier protein|thioredoxin|glutaredoxin|ferredoxin)\b",
    re.IGNORECASE,
)


def _extract_uniprot_subunit_meta(entry: dict[str, Any]) -> tuple[str, str, bool, list[str]]:
    """Return (recommended_name, normalized_subunit_complex_stem, is_heteromer_annotated, uniprot_pdb_ids)."""
    pdesc = entry.get("proteinDescription") or {}
    rec_name = str(
        ((pdesc.get("recommendedName") or {}).get("fullName") or {}).get("value") or ""
    ).strip()
    stem = ""
    m = _SUBUNIT_COMPLEX_RE.match(rec_name)
    if m:
        stem = re.sub(r"[,;:\s]+$", "", re.sub(r"\s+", " ", m.group("complex"))).strip().lower()
    subunit_texts: list[str] = []
    for comment in entry.get("comments") or []:
        if comment.get("commentType") == "SUBUNIT":
            for txt in comment.get("texts") or []:
                val = str(txt.get("value") or "").strip()
                if val:
                    subunit_texts.append(val)
    is_heteromer = bool(_HETEROMER_COMMENT_RE.search(" ".join(subunit_texts)))
    pdb_ids = sorted(
        {
            str(xref.get("id") or "").strip().upper()
            for xref in (entry.get("uniProtKBCrossReferences") or [])
            if xref.get("database") == "PDB" and xref.get("id")
        }
    )
    return rec_name, stem, is_heteromer, pdb_ids


def _extract_gql_co_uniprots(gql_entry: dict[str, Any]) -> tuple[list[str], int]:
    """Extract all UniProt accessions co-crystallized in the PDB entry and protein entity count."""
    co_accs: set[str] = set()
    for pe in gql_entry.get("polymer_entities") or []:
        cids = pe.get("rcsb_polymer_entity_container_identifiers") or {}
        for uid in cids.get("uniprot_ids") or []:
            if uid:
                co_accs.add(str(uid).strip())
    einfo = gql_entry.get("rcsb_entry_info") or {}
    n_prot_entities = int(
        einfo.get("polymer_entity_count_protein") or einfo.get("polymer_entity_count") or 1
    )
    return sorted(co_accs), n_prot_entities


class UnionFind:
    """Deterministic path-compressed disjoint-set structure."""

    def __init__(self, items: list[str]) -> None:
        self.parent = {x: x for x in items}

    def find(self, x: str) -> str:
        while self.parent[x] != x:
            self.parent[x] = self.parent[self.parent[x]]
            x = self.parent[x]
        return x

    def union(self, a: str, b: str) -> None:
        ra, rb = self.find(a), self.find(b)
        if ra != rb:
            if ra < rb:
                self.parent[rb] = ra
            else:
                self.parent[ra] = rb


def _extract_uniprot_ec4(entry: dict[str, Any]) -> list[str]:
    """Extract sorted 4-digit EC numbers from a UniProtKB JSON record."""
    ecs: set[str] = set()
    pdesc = entry.get("proteinDescription") or {}
    for key in ("recommendedName",):
        block = pdesc.get(key) or {}
        for ec in block.get("ecNumbers") or []:
            val = str(ec.get("value") or "").strip()
            if EC4_RE.match(val):
                ecs.add(val)
    for key in ("alternativeNames", "submissionNames"):
        for block in pdesc.get(key) or []:
            for ec in block.get("ecNumbers") or []:
                val = str(ec.get("value") or "").strip()
                if EC4_RE.match(val):
                    ecs.add(val)
    for comment in entry.get("comments") or []:
        if comment.get("commentType") == "CATALYTIC ACTIVITY":
            val = str(((comment.get("reaction") or {}).get("ecNumber")) or "").strip()
            if EC4_RE.match(val):
                ecs.add(val)
    return sorted(ecs)


def _extract_uniprot_active_sites(entry: dict[str, Any], seq_len: int) -> list[int]:
    """Extract sorted 1-based Active site residue positions from UniProtKB JSON."""
    positions: set[int] = set()
    for feat in entry.get("features") or []:
        if feat.get("type") != "Active site":
            continue
        loc = feat.get("location") or {}
        start_v = (loc.get("start") or {}).get("value")
        end_v = (loc.get("end") or {}).get("value")
        if start_v is None:
            continue
        s_i = int(start_v)
        e_i = int(end_v) if end_v is not None else s_i
        for pos in range(s_i, e_i + 1):
            if 1 <= pos <= seq_len:
                positions.add(pos)
    return sorted(positions)


def _worker_extract_structure(task: tuple[str, str, str, str]) -> tuple[str, dict[str, Any] | None]:
    """Multiprocessing worker for deterministic mmCIF structural feature extraction."""
    key, cif_path_str, seq, pref_chain = task
    feat = extract_structure_features_from_cif(Path(cif_path_str), seq, preferred_chain=pref_chain)
    return key, feat


def _worker_identity_chunk(
    args: tuple[list[str], list[tuple[int, int]], float],
) -> list[tuple[int, int, float]]:
    """Compute exact global sequence identity for a chunk of index pairs."""
    seqs, pairs, min_report = args
    out: list[tuple[int, int, float]] = []
    for i, j in pairs:
        ident = compute_pairwise_seq_identity(seqs[i], seqs[j])
        if ident >= min_report:
            out.append((i, j, ident))
    return out


def compute_exact_all_pairs_identities(
    seqs: list[str],
    *,
    min_report: float = 0.20,
    workers: int = 4,
) -> dict[tuple[int, int], float]:
    """Exhaustively compute exact global pairwise sequence identity across ALL pairs (i < j)."""
    n = len(seqs)
    all_pairs = [(i, j) for i in range(n) for j in range(i + 1, n)]
    if not all_pairs:
        return {}
    chunk_size = max(1, (len(all_pairs) + workers * 4 - 1) // (workers * 4))
    chunks = [
        (seqs, all_pairs[start : start + chunk_size], min_report)
        for start in range(0, len(all_pairs), chunk_size)
    ]
    hits: dict[tuple[int, int], float] = {}
    if workers > 1 and len(all_pairs) >= 1000:
        with concurrent.futures.ProcessPoolExecutor(max_workers=workers) as pool:
            for chunk_res in pool.map(_worker_identity_chunk, chunks):
                for i, j, ident in chunk_res:
                    if ident >= min_report:
                        hits[(i, j)] = ident
    else:
        for i, j in all_pairs:
            ident = compute_pairwise_seq_identity(seqs[i], seqs[j])
            if ident >= min_report:
                hits[(i, j)] = ident
    return hits


def _build_candidate_record(
    cand: dict[str, Any],
    block: str,
    *,
    uniprot_dir: Path,
    tax_map: dict[str, dict[str, Any]],
    cds_map: dict[str, dict[str, Any]],
    gql_map: dict[str, dict[str, Any]],
    mcsa_by_pc: dict[tuple[str, str], dict[str, Any]],
) -> dict[str, Any] | None:
    """Assemble metadata for a candidate prior to 3D mmCIF parsing."""
    pdb_id = str(cand["pdb_id"]).upper()
    chain_id = str(cand["chain_id"])
    gql = gql_map.get(pdb_id) or {}
    einfo = gql.get("rcsb_entry_info") or {}
    res_list = einfo.get("resolution_combined") or []
    resolution = round(float(res_list[0]), 3) if res_list else cand.get("resolution")
    if resolution is None:
        return None
    exp_method = str(einfo.get("experimental_method") or cand.get("experimental_method") or "")

    if block == "denovo_folds":
        seq = str(cand["protein_seq"]).strip().upper()
        if not is_standard_protein(seq, 50, 350):
            return None
        return {
            "cand_key": f"C::{pdb_id}_{chain_id}",
            "block": "denovo_folds",
            "uniprot_acc": "",
            "pdb_id": pdb_id,
            "chain_id": chain_id,
            "resolution": float(resolution),
            "experimental_method": exp_method,
            "protein_seq": seq,
            "length": len(seq),
            "cds_dna": "",
            "cds_accession": "",
            "cds_source": "",
            "genetic_code": 0,
            "cds_verified": False,
            "gc_content": None,
            "cath_id": "",
            "cath_c": "",
            "cath_a": "",
            "cath_t": "",
            "cath_h": "",
            "cath_all_t": [],
            "cath_all_h": [],
            "cath_domain_id": "",
            "cath_domain_count": 0,
            "ec_number": "",
            "ec_class": "",
            "is_enzyme": False,
            "uniprot_active_sites": [],
            "mcsa_auth_resids": [],
            "mcsa_ids": [],
            "ncbi_taxid": 32630,
            "tax_domain": "Synthetic",
            "tax_phylum": "Synthetic_construct",
            "tax_class": "De_novo_designed",
            "organism_name": "synthetic construct",
            "entry_title": str(cand.get("title") or ""),
            "protein_name": "",
            "subunit_complex_stem": "",
            "is_heteromer_annotated": False,
            "uniprot_pdb_ids": [],
            "co_pdb_uniprots": [],
            "pdb_protein_entity_count": 1,
        }

    # Block A or Block B
    acc = str(cand["uniprot_acc"])
    u_file = uniprot_dir / f"{acc}.json"
    if not u_file.is_file():
        return None
    u_ent = json.loads(u_file.read_text(encoding="utf-8"))
    if u_ent.get("_not_found"):
        return None
    seq = str((u_ent.get("sequence") or {}).get("value") or "").strip().upper()
    if not is_standard_protein(seq, 50, 350):
        return None

    org_tid = int((u_ent.get("organism") or {}).get("taxonId") or cand.get("sifts_taxid") or 0)
    tinfo = tax_map.get(str(org_tid)) or {}
    tax_domain = str(tinfo.get("tax_domain") or "Unknown")
    tax_phylum = str(tinfo.get("tax_phylum") or "Unclassified")
    tax_class = str(tinfo.get("tax_class") or "Unclassified")
    organism_name = str(
        tinfo.get("scientific_name") or (u_ent.get("organism") or {}).get("scientificName") or ""
    )

    # CDS re-verification (zero trust in cache without live translation check)
    cds_rec = cds_map.get(acc) or {}
    cds_dna = str(cds_rec.get("cds_dna") or "").strip().upper()
    gc_tbl = int(cds_rec.get("genetic_code") or tinfo.get("genetic_code") or 1)
    cds_ok, _has_stop, gc_val = (
        verify_cds_translation(cds_dna, seq, gc_tbl) if cds_dna else (False, False, 0.0)
    )
    if not cds_ok:
        cds_dna = ""

    cath_id = str(cand["cath_id"])
    cath_parts = cath_id.split(".")
    if len(cath_parts) != 4:
        return None
    cath_c = cath_parts[0]
    cath_a = ".".join(cath_parts[:2])
    cath_t = ".".join(cath_parts[:3])
    cath_h = cath_id

    u_ecs = _extract_uniprot_ec4(u_ent)
    mcsa_pc = mcsa_by_pc.get((pdb_id.lower(), chain_id))
    mcsa_ids = sorted(
        set(cand.get("mcsa_ids") or []) | (set(mcsa_pc["mcsa_ids"]) if mcsa_pc else set())
    )
    mcsa_auth_resids = sorted(
        set(cand.get("mcsa_auth_resids") or [])
        | (set(mcsa_pc["auth_resids"]) if mcsa_pc else set())
    )
    prot_name, subunit_stem, is_heteromer, uniprot_pdb_ids = _extract_uniprot_subunit_meta(u_ent)
    co_pdb_uniprots, pdb_prot_entities = _extract_gql_co_uniprots(gql)

    if block == "convergent_nise":
        ec_num = str(cand.get("ec_number_candidate") or "")
        if not EC4_RE.match(ec_num) or ec_num in EXCLUDED_UMBRELLA_OR_OBSOLETE_ECS:
            return None
        # Strictly require UniProt-curated EC agreement so non-catalytic partner chains
        # (e.g., ACP substrate or thioredoxin co-substrate) cannot enter via M-CSA complex IDs alone.
        if ec_num not in set(u_ecs):
            return None
        if _NON_CATALYTIC_PARTNER_RE.search(prot_name):
            return None
    else:
        ec_num = u_ecs[0] if u_ecs else ""

    u_active = _extract_uniprot_active_sites(u_ent, len(seq))

    return {
        "cand_key": f"{'A' if block == 'natural_triplets' else 'B'}::{pdb_id}_{chain_id}::{acc}",
        "block": block,
        "uniprot_acc": acc,
        "pdb_id": pdb_id,
        "chain_id": chain_id,
        "resolution": float(resolution),
        "experimental_method": exp_method,
        "protein_seq": seq,
        "length": len(seq),
        "cds_dna": cds_dna,
        "cds_accession": str(cds_rec.get("cds_accession") or "") if cds_ok else "",
        "cds_source": str(cds_rec.get("cds_source") or "") if cds_ok else "",
        "genetic_code": gc_tbl if cds_ok else 0,
        "cds_verified": bool(cds_ok),
        "gc_content": round(gc_val, 4) if cds_ok else None,
        "cath_id": cath_id,
        "cath_c": cath_c,
        "cath_a": cath_a,
        "cath_t": cath_t,
        "cath_h": cath_h,
        "cath_all_t": sorted(set(cand.get("cath_all_t") or [cath_t])),
        "cath_all_h": sorted(set(cand.get("cath_all_h") or [cath_h])),
        "cath_domain_id": str(cand.get("cath_domain_id") or ""),
        "cath_domain_count": int(cand.get("cath_domain_count") or 1),
        "ec_number": ec_num,
        "ec_class": ec_num.split(".")[0] if ec_num else "",
        "is_enzyme": bool(ec_num),
        "uniprot_active_sites": u_active,
        "mcsa_auth_resids": mcsa_auth_resids,
        "mcsa_ids": mcsa_ids,
        "ncbi_taxid": org_tid,
        "tax_domain": tax_domain,
        "tax_phylum": tax_phylum,
        "tax_class": tax_class,
        "organism_name": organism_name,
        "entry_title": str((gql.get("struct") or {}).get("title") or ""),
        "protein_name": prot_name,
        "subunit_complex_stem": subunit_stem,
        "is_heteromer_annotated": is_heteromer,
        "uniprot_pdb_ids": uniprot_pdb_ids,
        "co_pdb_uniprots": co_pdb_uniprots,
        "pdb_protein_entity_count": pdb_prot_entities,
    }


def _struct_cache_key(pdb_id: str, chain_id: str, seq: str) -> str:
    import hashlib

    h = hashlib.sha256(seq.encode("utf-8")).hexdigest()[:12]
    return f"{pdb_id}|{chain_id}|{h}"


def _enrich_with_structure(
    records: list[dict[str, Any]],
    mmcif_dir: Path,
    *,
    struct_cache_path: Path | None = None,
    workers: int = 4,
) -> list[dict[str, Any]]:
    """Run parallel deterministic mmCIF parsing (with disk cache) and attach Level 1 & 2 features."""
    disk_cache: dict[str, dict[str, Any] | None] = {}
    if struct_cache_path is not None and struct_cache_path.is_file():
        with gzip.open(struct_cache_path, "rt", encoding="utf-8") as fh:
            disk_cache = json.load(fh)

    tasks: list[tuple[str, str, str, str]] = []
    seen_skeys: set[str] = set()
    for r in records:
        skey = _struct_cache_key(r["pdb_id"], r["chain_id"], r["protein_seq"])
        if skey not in disk_cache and skey not in seen_skeys:
            seen_skeys.add(skey)
            tasks.append(
                (
                    skey,
                    str(mmcif_dir / f"{r['pdb_id']}.cif.gz"),
                    r["protein_seq"],
                    r["chain_id"],
                )
            )

    t0 = time.time()
    if tasks:
        if workers > 1 and len(tasks) >= 16:
            with concurrent.futures.ProcessPoolExecutor(max_workers=workers) as pool:
                for skey, feat in pool.map(_worker_extract_structure, tasks, chunksize=8):
                    disk_cache[skey] = feat
        else:
            for task in tasks:
                skey, feat = _worker_extract_structure(task)
                disk_cache[skey] = feat
        if struct_cache_path is not None:
            struct_cache_path.parent.mkdir(parents=True, exist_ok=True)
            tmp = struct_cache_path.with_suffix(".tmp.gz")
            with gzip.open(tmp, "wt", encoding="utf-8") as gz_fh:
                json.dump(
                    disk_cache,
                    gz_fh,
                    default=lambda o: int(o) if isinstance(o, np.integer) else float(o),
                )
            tmp.replace(struct_cache_path)

    enriched: list[dict[str, Any]] = []
    for r in records:
        skey = _struct_cache_key(r["pdb_id"], r["chain_id"], r["protein_seq"])
        feat = disk_cache.get(skey)
        if feat is None:
            continue
        merged = dict(r)
        merged["chain_id"] = feat["resolved_chain"]
        merged["struct_coverage"] = feat["struct_coverage"]
        merged["ss3_seq"] = feat["ss3_seq"]
        merged["helix_frac"] = feat["helix_frac"]
        merged["sheet_frac"] = feat["sheet_frac"]
        merged["coil_frac"] = feat["coil_frac"]
        merged["ss_class"] = feat["ss_class"]
        merged["mean_rsa"] = feat["mean_rsa"]
        merged["buried_frac"] = feat["buried_frac"]
        merged["exposed_frac"] = feat["exposed_frac"]
        merged["rsa_decile_seq"] = feat["rsa_decile_seq"]
        merged["rg_angstrom"] = feat["rg_angstrom"]
        merged["mean_wcn"] = feat["mean_wcn"]
        merged["n_long_range_contacts"] = feat["n_long_range_contacts"]
        merged["long_range_contact_density"] = feat["long_range_contact_density"]
        merged["mean_lr_contact_sep"] = feat["mean_lr_contact_sep"]
        merged["relative_contact_order"] = feat["relative_contact_order"]
        merged["lr_contacts_canon0"] = feat["lr_contacts_canon0"]

        # Map M-CSA author residue numbers -> 1-based canonical indices & combine with UniProt Active sites
        auth_map: dict[int, int] = {int(k): int(v) for k, v in feat["auth_to_canon1"].items()}
        mcsa_canon = sorted(
            {auth_map[rid] for rid in r["mcsa_auth_resids"] if rid in auth_map}
        )
        u_active = list(r["uniprot_active_sites"])
        all_active = sorted(set(mcsa_canon) | set(u_active))
        if mcsa_canon and u_active:
            act_src = "mcsa+uniprot"
        elif mcsa_canon:
            act_src = "mcsa"
        elif u_active:
            act_src = "uniprot"
        else:
            act_src = "none"
        merged["active_site_positions"] = all_active
        merged["n_active_sites"] = len(all_active)
        merged["active_site_source"] = act_src

        # Sequence biophysical descriptors
        merged.update(compute_sequence_biophysics(r["protein_seq"]))
        enriched.append(merged)

    print(
        f"[STRUCT] Extracted 3D features for {len(enriched):,}/{len(records):,} candidates "
        f"({len(tasks):,} parsed new, {len(records) - len(tasks):,} cached) in {time.time() - t0:.1f}s",
        flush=True,
    )
    return enriched


def curate_block_a(
    candidates: list[dict[str, Any]],
    *,
    target_total: int = 540,
    seed: int = DEFAULT_SEED,
) -> list[dict[str, Any]]:
    """Curate Block A (natural_triplets): 500-600 exact CDS<->Prot<->3D triplets balanced across 3 domains."""
    valid = [
        r
        for r in candidates
        if r["cds_verified"]
        and r["resolution"] <= 2.5
        and r["struct_coverage"] >= 0.90
        and r["tax_domain"] in {"Bacteria", "Archaea", "Eukaryota"}
        and bool(r["cath_h"])
    ]
    # Deduplicate by (pdb_id, chain_id) and uniprot_acc deterministically
    valid.sort(
        key=lambda r: (
            -r["struct_coverage"],
            r["resolution"],
            0 if r["cath_domain_count"] == 1 else 1,
            -r["n_active_sites"],
            r["pdb_id"],
            r["chain_id"],
            r["uniprot_acc"],
        )
    )
    by_domain: dict[str, list[dict[str, Any]]] = defaultdict(list)
    seen_pc: set[tuple[str, str]] = set()
    seen_acc: set[str] = set()
    for r in valid:
        pc = (r["pdb_id"], r["chain_id"])
        if pc in seen_pc or r["uniprot_acc"] in seen_acc:
            continue
        seen_pc.add(pc)
        seen_acc.add(r["uniprot_acc"])
        by_domain[r["tax_domain"]].append(r)

    # Prune >60% identical near-duplicates within the same (tax_domain, cath_h)
    pruned_by_domain: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for dom in ("Archaea", "Bacteria", "Eukaryota"):
        by_h: dict[str, list[dict[str, Any]]] = defaultdict(list)
        for r in by_domain[dom]:
            by_h[r["cath_h"]].append(r)
        for h_id in sorted(by_h.keys()):
            kept_h: list[dict[str, Any]] = []
            for r in by_h[h_id]:
                if all(
                    compute_pairwise_seq_identity(r["protein_seq"], prev["protein_seq"]) < 0.60
                    for prev in kept_h
                ):
                    kept_h.append(r)
            pruned_by_domain[dom].extend(kept_h)

    rng = make_rng(seed + 101)
    target_per = target_total // 3
    selected: list[dict[str, Any]] = []
    # Compute balanced quotas if any domain has fewer than target_per
    avail = {dom: len(pruned_by_domain[dom]) for dom in ("Archaea", "Bacteria", "Eukaryota")}
    quotas = {dom: min(target_per, avail[dom]) for dom in ("Archaea", "Bacteria", "Eukaryota")}
    remainder = target_total - sum(quotas.values())
    if remainder > 0:
        for dom in ("Bacteria", "Eukaryota", "Archaea"):
            spare = avail[dom] - quotas[dom]
            add = min(spare, remainder)
            quotas[dom] += add
            remainder -= add

    for dom in ("Archaea", "Bacteria", "Eukaryota"):
        pool = pruned_by_domain[dom]
        quota = quotas[dom]
        by_h: dict[str, list[dict[str, Any]]] = defaultdict(list)
        for r in pool:
            by_h[r["cath_h"]].append(r)
        h_keys = sorted(by_h.keys())
        order = rng.permutation(len(h_keys))
        h_shuffled = [h_keys[int(i)] for i in order]

        picked_dom: list[dict[str, Any]] = []
        picked_ids: set[str] = set()
        phylum_cnt: Counter[str] = Counter()
        for _round in range(6):
            for h_id in h_shuffled:
                if len(picked_dom) >= quota:
                    break
                rem = [r for r in by_h[h_id] if r["uniprot_acc"] not in picked_ids]
                if not rem:
                    continue
                rem.sort(
                    key=lambda r: (
                        phylum_cnt[r["tax_phylum"]],
                        -r["n_active_sites"],
                        -r["struct_coverage"],
                        r["resolution"],
                        r["uniprot_acc"],
                    )
                )
                chosen = rem[0]
                picked_dom.append(chosen)
                picked_ids.add(chosen["uniprot_acc"])
                phylum_cnt[chosen["tax_phylum"]] += 1
            if len(picked_dom) >= quota:
                break
        selected.extend(picked_dom)

    print(
        f"[BLOCK-A] Curated {len(selected)} natural triplets: "
        + ", ".join(
            f"{d}={sum(1 for r in selected if r['tax_domain'] == d)}"
            for d in ("Bacteria", "Archaea", "Eukaryota")
        )
        + f", unique CATH-H={len({r['cath_h'] for r in selected})}",
        flush=True,
    )
    return selected


def _is_same_complex_or_mcsa_pair(ra: dict[str, Any], rb: dict[str, Any]) -> bool:
    """Reject same-PDB, same-M-CSA, co-crystallized, or heteromeric enzyme-subunit pairs."""
    if ra["pdb_id"] == rb["pdb_id"]:
        return True
    mcsa_a = set(ra.get("mcsa_ids") or [])
    mcsa_b = set(rb.get("mcsa_ids") or [])
    if mcsa_a and mcsa_b and not mcsa_a.isdisjoint(mcsa_b):
        return True
    pdbs_a = set(ra.get("uniprot_pdb_ids") or [])
    pdbs_b = set(rb.get("uniprot_pdb_ids") or [])
    if pdbs_a and pdbs_b and not pdbs_a.isdisjoint(pdbs_b):
        return True
    acc_a = str(ra.get("uniprot_acc") or "")
    acc_b = str(rb.get("uniprot_acc") or "")
    if acc_b and acc_b in set(ra.get("co_pdb_uniprots") or []):
        return True
    if acc_a and acc_a in set(rb.get("co_pdb_uniprots") or []):
        return True
    stem_a = str(ra.get("subunit_complex_stem") or "")
    stem_b = str(rb.get("subunit_complex_stem") or "")
    if stem_a and stem_a == stem_b and (
        ra.get("is_heteromer_annotated")
        or rb.get("is_heteromer_annotated")
        or int(ra.get("pdb_protein_entity_count") or 1) > 1
        or int(rb.get("pdb_protein_entity_count") or 1) > 1
    ):
        return True
    return False


def curate_block_b(
    candidates: list[dict[str, Any]],
    block_a_used_accs: set[str],
    block_a_used_pcs: set[tuple[str, str]],
    *,
    target_min: int = 120,
    target_max: int = 175,
    min_ecs: int = 25,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], dict[str, Any]]:
    """Curate Block B (convergent_nise): non-homologous isofunctional enzymes with <20% seq id & distinct CATH-T."""
    # Strict filter: active site present, resolution <= 2.5 (fallback <= 2.8 only if needed), cov >= 0.90
    def _filter_pool(max_res: float, min_cov: float) -> list[dict[str, Any]]:
        out: list[dict[str, Any]] = []
        seen_acc: set[str] = set()
        seen_pc: set[tuple[str, str]] = set()
        ordered = sorted(
            candidates,
            key=lambda r: (
                0 if "mcsa" in r["active_site_source"] else 1,
                0 if r["cds_verified"] else 1,
                0 if r["cath_domain_count"] == 1 else 1,
                -r["struct_coverage"],
                r["resolution"],
                r["pdb_id"],
                r["chain_id"],
            ),
        )
        for r in ordered:
            pc = (r["pdb_id"], r["chain_id"])
            if (
                r["uniprot_acc"] in block_a_used_accs
                or pc in block_a_used_pcs
                or r["uniprot_acc"] in seen_acc
                or pc in seen_pc
            ):
                continue
            if (
                r["n_active_sites"] < 1
                or r["resolution"] > max_res
                or r["struct_coverage"] < min_cov
                or not EC4_RE.match(r["ec_number"])
                or not r["cath_all_t"]
            ):
                continue
            seen_acc.add(r["uniprot_acc"])
            seen_pc.add(pc)
            out.append(r)
        return out

    used_max_res = 2.5
    used_min_cov = 0.90
    pool = _filter_pool(max_res=used_max_res, min_cov=used_min_cov)

    def _find_valid_nise_ecs(
        items: list[dict[str, Any]],
    ) -> tuple[dict[str, tuple[list[dict[str, Any]], list[dict[str, Any]]]], int]:
        by_ec: dict[str, list[dict[str, Any]]] = defaultdict(list)
        for r in items:
            by_ec[r["ec_number"]].append(r)

        ec_results: dict[str, tuple[list[dict[str, Any]], list[dict[str, Any]]]] = {}
        rejected_complex_pairs = 0
        for ec, rows in sorted(by_ec.items()):
            # Transitive intra-EC co-complex CATH-T exclusion: if any two proteins in this EC
            # co-occur in the same PDB, same M-CSA, or heteromeric subunit pair, ban their
            # (CATH-T_i, CATH-T_j) pair across orthologs in the same EC as well (e.g., alpha/beta NHase).
            cocomplex_t_pairs: set[tuple[str, str]] = set()
            for u in range(len(rows)):
                for v in range(u + 1, len(rows)):
                    if _is_same_complex_or_mcsa_pair(rows[u], rows[v]):
                        for ta in rows[u]["cath_all_t"]:
                            for tb in rows[v]["cath_all_t"]:
                                cocomplex_t_pairs.add((ta, tb))
                                cocomplex_t_pairs.add((tb, ta))

            # Within each EC, find all cross-topology pairs with < 20% exact global seq identity
            valid_pairs: list[dict[str, Any]] = []
            participating_idx: set[int] = set()
            for i in range(len(rows)):
                ti = set(rows[i]["cath_all_t"])
                for j in range(i + 1, len(rows)):
                    tj = set(rows[j]["cath_all_t"])
                    if not ti.isdisjoint(tj):
                        continue
                    if _is_same_complex_or_mcsa_pair(rows[i], rows[j]) or any(
                        (ta, tb) in cocomplex_t_pairs for ta in ti for tb in tj
                    ):
                        rejected_complex_pairs += 1
                        continue
                    ident = compute_pairwise_seq_identity(
                        rows[i]["protein_seq"], rows[j]["protein_seq"]
                    )
                    if ident < 0.20:
                        participating_idx.add(i)
                        participating_idx.add(j)
                        valid_pairs.append(
                            {
                                "idx_a": i,
                                "idx_b": j,
                                "ec_number": ec,
                                "seq_identity": round(ident, 4),
                            }
                        )
            if valid_pairs:
                # Cap each (EC, cath_t) to at most 2 best representatives so EC diversity is maximized
                by_t: dict[str, list[int]] = defaultdict(list)
                for idx in sorted(participating_idx):
                    by_t[rows[idx]["cath_t"]].append(idx)
                kept_indices: set[int] = set()
                for _t, idx_list in sorted(by_t.items()):
                    idx_list.sort(
                        key=lambda k: (
                            0 if "mcsa" in rows[k]["active_site_source"] else 1,
                            0 if rows[k]["cds_verified"] else 1,
                            rows[k]["resolution"],
                            rows[k]["pdb_id"],
                        )
                    )
                    kept_indices.update(idx_list[:2])
                # Re-filter pairs to kept_indices
                kept_pairs = [
                    p
                    for p in valid_pairs
                    if p["idx_a"] in kept_indices and p["idx_b"] in kept_indices
                ]
                final_idx = sorted(
                    {p["idx_a"] for p in kept_pairs} | {p["idx_b"] for p in kept_pairs}
                )
                if kept_pairs and len(final_idx) >= 2:
                    ec_rows = [rows[k] for k in final_idx]
                    remap = {old_i: new_i for new_i, old_i in enumerate(final_idx)}
                    remapped_pairs = [
                        {
                            "ec_number": ec,
                            "rec_a": ec_rows[remap[p["idx_a"]]],
                            "rec_b": ec_rows[remap[p["idx_b"]]],
                            "seq_identity": p["seq_identity"],
                        }
                        for p in kept_pairs
                    ]
                    ec_results[ec] = (ec_rows, remapped_pairs)
        return ec_results, rejected_complex_pairs

    ec_valid, rejected_complex_pairs = _find_valid_nise_ecs(pool)
    # Relax resolution/coverage slightly ONLY if strict 2.5A / 0.90 yields < min_ecs or < target_min
    if len(ec_valid) < min_ecs or sum(len(v[0]) for v in ec_valid.values()) < target_min:
        used_max_res = 2.8
        used_min_cov = 0.85
        pool = _filter_pool(max_res=used_max_res, min_cov=used_min_cov)
        ec_valid, rejected_complex_pairs = _find_valid_nise_ecs(pool)

    # Order ECs prioritizing M-CSA coverage, CDS availability, and breadth across EC 1..6
    ec_rank = sorted(
        ec_valid.keys(),
        key=lambda ec: (
            -int(any("mcsa" in r["active_site_source"] for r in ec_valid[ec][0])),
            -sum(1 for r in ec_valid[ec][0] if r["cds_verified"]),
            -len({r["cath_t"] for r in ec_valid[ec][0]}),
            ec,
        ),
    )

    selected_rows: list[dict[str, Any]] = []
    selected_pairs: list[dict[str, Any]] = []
    for ec in ec_rank:
        rows, pairs = ec_valid[ec]
        if len(selected_rows) + len(rows) > target_max and len(selected_rows) >= target_min:
            # Allow adding compact 2-3 enzyme ECs if room remains
            if len(rows) > 3:
                continue
            if len(selected_rows) + len(rows) > target_max:
                continue
        selected_rows.extend(rows)
        selected_pairs.extend(pairs)

    block_b_meta: dict[str, Any] = {
        "resolution_max_angstrom": used_max_res,
        "struct_coverage_min": used_min_cov,
        "relaxed_tier_used": bool(used_max_res > 2.5 or used_min_cov < 0.90),
        "rejected_same_pdb_mcsa_or_subunit_pairs": rejected_complex_pairs,
    }
    print(
        f"[BLOCK-B] Curated {len(selected_rows)} NISE enzymes across "
        f"{len({r['ec_number'] for r in selected_rows})} 4-digit EC classes "
        f"({len(selected_pairs)} verified cross-topology <20% pairs, "
        f"rejected_complex_pairs={rejected_complex_pairs}, "
        f"CDS verified={sum(1 for r in selected_rows if r['cds_verified'])}, "
        f"M-CSA={sum(1 for r in selected_rows if 'mcsa' in r['active_site_source'])})",
        flush=True,
    )
    return selected_rows, selected_pairs, block_b_meta


def _worker_check_against_naturals(args: tuple[str, list[str]]) -> bool:
    """Return True if seq has <30% exact global identity to every natural sequence."""
    seq, nat_seqs = args
    return all(compute_pairwise_seq_identity(seq, ns) < 0.30 for ns in nat_seqs)


def curate_block_c(
    candidates: list[dict[str, Any]],
    natural_records: list[dict[str, Any]],
    *,
    target_total: int = 100,
    target_min: int = 80,
    workers: int = 4,
) -> list[dict[str, Any]]:
    """Curate Block C (denovo_folds): monomeric de novo proteins with <30% identity to naturals."""
    valid = [
        r
        for r in candidates
        if r["resolution"] <= 2.5
        and r["struct_coverage"] >= 0.90
        and not r["cath_h"]
        and not r["uniprot_acc"]
    ]
    valid.sort(
        key=lambda r: (
            -r["struct_coverage"],
            r["resolution"],
            r["pdb_id"],
            r["chain_id"],
        )
    )

    # Strictly verify < 30% global sequence identity against EVERY natural protein in Blocks A & B
    nat_seqs = [r["protein_seq"] for r in natural_records]
    tasks = [(r["protein_seq"], nat_seqs) for r in valid]
    if workers > 1 and len(tasks) >= 8:
        with concurrent.futures.ProcessPoolExecutor(max_workers=workers) as pool:
            flags = list(pool.map(_worker_check_against_naturals, tasks, chunksize=4))
    else:
        flags = [_worker_check_against_naturals(t) for t in tasks]
    nat_free = [r for r, ok in zip(valid, flags, strict=False) if ok]
    excluded_nat_sim = len(valid) - len(nat_free)

    # Prune close design variants iteratively: try <40% first, relax to <50% or <60% if < target_min
    selected: list[dict[str, Any]] = []
    used_thresh = 0.40
    for thresh in (0.40, 0.50, 0.65, 0.80):
        kept: list[dict[str, Any]] = []
        for r in nat_free:
            if all(
                compute_pairwise_seq_identity(r["protein_seq"], prev["protein_seq"]) < thresh
                for prev in kept
            ):
                kept.append(r)
        used_thresh = thresh
        selected = kept
        if len(selected) >= target_min:
            break

    # If more than target_total, stratify across ss_class to preserve fold diversity
    if len(selected) > target_total:
        by_ss: dict[str, list[dict[str, Any]]] = defaultdict(list)
        for r in selected:
            by_ss[r["ss_class"]].append(r)
        # Keep ALL minority fold classes (all_beta, alpha_beta, coil_rich) first, then top all_alpha
        final_c: list[dict[str, Any]] = []
        for ss_cat in ("all_beta", "alpha_beta", "coil_rich"):
            final_c.extend(by_ss[ss_cat])
        rem_slots = max(0, target_total - len(final_c))
        final_c.extend(by_ss["all_alpha"][:rem_slots])
        selected = final_c[:target_total]

    ss_counts = Counter(r["ss_class"] for r in selected)
    print(
        f"[BLOCK-C] Curated {len(selected)} de novo folds (excluded {excluded_nat_sim} >=30% to naturals, "
        f"intra-cluster thresh={used_thresh:.2f}, ss_class={dict(ss_counts)})",
        flush=True,
    )
    return selected


def match_denovo_to_natural(
    block_c: list[dict[str, Any]],
    block_a: list[dict[str, Any]],
    *,
    split_name: str | None = None,
) -> list[dict[str, Any]]:
    """Optimal 1-to-1 length + secondary-structure-class matching of Block C to Block A."""
    if not block_c or not block_a:
        return []
    if len(block_a) < len(block_c):
        raise RuntimeError(
            f"Insufficient Block A ({len(block_a)}) to match Block C ({len(block_c)}) "
            f"in split '{split_name or 'all'}'"
        )
    ordered_c = sorted(block_c, key=lambda r: r["protein_id"])
    ordered_a = sorted(block_a, key=lambda r: r["protein_id"])
    n_c = len(ordered_c)
    n_a = len(ordered_a)
    cost = np.zeros((n_c, n_a), dtype=np.float64)
    for i, rc in enumerate(ordered_c):
        for j, ra in enumerate(ordered_a):
            ss_pen = 0.0 if rc["ss_class"] == ra["ss_class"] else 2000.0
            len_diff = abs(rc["length"] - ra["length"])
            frac_diff = abs(rc["helix_frac"] - ra["helix_frac"]) + abs(
                rc["sheet_frac"] - ra["sheet_frac"]
            )
            cost[i, j] = ss_pen + float(len_diff) + 40.0 * float(frac_diff)

    row_ind, col_ind = linear_sum_assignment(cost)
    matched_pairs: list[dict[str, Any]] = []
    for i, j in zip(row_ind, col_ind, strict=False):
        rc = ordered_c[int(i)]
        ra = ordered_a[int(j)]
        rc_split = str(rc.get("split") or split_name or "")
        ra_split = str(ra.get("split") or split_name or "")
        same_split = bool(rc_split and rc_split == ra_split)
        if split_name is not None and not same_split:
            raise RuntimeError(
                f"Block C->A split mismatch: {rc['protein_id']}({rc_split}) vs "
                f"{ra['protein_id']}({ra_split})"
            )
        len_diff = int(abs(rc["length"] - ra["length"]))
        rc["matched_natural_id"] = ra["protein_id"]
        rc["matched_length_diff"] = len_diff
        rc["matched_ss_class"] = ra["ss_class"]
        matched_pairs.append(
            {
                "denovo_protein_id": rc["protein_id"],
                "natural_protein_id": ra["protein_id"],
                "split": rc_split,
                "same_split_verified": same_split,
                "denovo_length": int(rc["length"]),
                "natural_length": int(ra["length"]),
                "abs_length_diff": len_diff,
                "denovo_ss_class": rc["ss_class"],
                "natural_ss_class": ra["ss_class"],
                "exact_ss_class_match": rc["ss_class"] == ra["ss_class"],
            }
        )
    n_exact = sum(1 for p in matched_pairs if p["exact_ss_class_match"])
    med_dl = float(np.median([p["abs_length_diff"] for p in matched_pairs]))
    print(
        f"[MATCH-C-A:{split_name or 'all'}] Matched {len(matched_pairs)} de novo folds to Block A naturals: "
        f"exact ss_class={n_exact}/{len(matched_pairs)}, median |ΔL|={med_dl:.1f} aa",
        flush=True,
    )
    return matched_pairs


def build_strict_disjoint_split(
    records: list[dict[str, Any]],
    *,
    seed: int = DEFAULT_SEED,
    workers: int = 4,
) -> dict[str, Any]:
    """Partition corpus into 40% exploration / 60% validation with 0% CATH-H, 0% EC-B, and <30% seq-id leakage."""
    pids = [r["protein_id"] for r in records]
    seqs = [r["protein_seq"] for r in records]
    uf = UnionFind(pids)

    # 1. Link any proteins sharing ANY CATH-H superfamily (across Block A and Block B)
    by_cath_h: dict[str, list[str]] = defaultdict(list)
    for r in records:
        for h_id in r["cath_all_h"]:
            if h_id:
                by_cath_h[h_id].append(r["protein_id"])
    for members in by_cath_h.values():
        for m in members[1:]:
            uf.union(members[0], m)

    # 2. Link all Block B enzymes sharing the same 4-digit EC class (0% EC leakage across splits)
    by_ec_b: dict[str, list[str]] = defaultdict(list)
    for r in records:
        if r["block"] == "convergent_nise" and r["ec_number"]:
            by_ec_b[r["ec_number"]].append(r["protein_id"])
    for members in by_ec_b.values():
        for m in members[1:]:
            uf.union(members[0], m)

    # 3. Exhaustive all-vs-all exact global sequence identity check -> union any pair >= 30%
    t0 = time.time()
    high_id_pairs = compute_exact_all_pairs_identities(seqs, min_report=0.20, workers=workers)
    n_ge_30 = 0
    for (i, j), ident in high_id_pairs.items():
        if ident >= 0.30:
            uf.union(pids[i], pids[j])
            n_ge_30 += 1
    print(
        f"[SEQ-ID] Exhaustive exact all-vs-all ({len(records) * (len(records) - 1) // 2:,} pairs) "
        f"completed in {time.time() - t0:.1f}s: {n_ge_30} pairs >=30% linked into shared components",
        flush=True,
    )

    # Build deterministic component IDs
    comp_members: dict[str, list[int]] = defaultdict(list)
    for idx, pid in enumerate(pids):
        comp_members[uf.find(pid)].append(idx)

    sorted_roots = sorted(comp_members.keys())
    root_to_cid = {root: f"HCOMP_{k:04d}" for k, root in enumerate(sorted_roots, start=1)}
    for root, idxs in comp_members.items():
        cid = root_to_cid[root]
        for idx in idxs:
            records[idx]["homology_cluster_id"] = cid

    # Summarize each component for 40% exploration / 60% validation CATH-H stratified assignment
    rng = make_rng(seed + 777)
    perm = rng.permutation(len(sorted_roots))
    tie_break = {sorted_roots[i]: int(perm[i]) for i in range(len(sorted_roots))}

    total_cath_h = len(by_cath_h)
    total_b_ecs = len(by_ec_b)
    total_a = sum(1 for r in records if r["block"] == "natural_triplets")
    total_b = sum(1 for r in records if r["block"] == "convergent_nise")
    total_c = sum(1 for r in records if r["block"] == "denovo_folds")
    total_dom = Counter(r["tax_domain"] for r in records if r["block"] == "natural_triplets")

    comp_infos = []
    for root in sorted_roots:
        idxs = comp_members[root]
        c_cath_h = {h for i in idxs for h in records[i]["cath_all_h"] if h}
        c_b_ecs = {
            records[i]["ec_number"]
            for i in idxs
            if records[i]["block"] == "convergent_nise" and records[i]["ec_number"]
        }
        c_blocks = Counter(records[i]["block"] for i in idxs)
        c_doms = Counter(
            records[i]["tax_domain"] for i in idxs if records[i]["block"] == "natural_triplets"
        )
        comp_infos.append(
            (
                -len(c_cath_h),
                -len(c_b_ecs),
                -len(idxs),
                tie_break[root],
                root,
                len(c_cath_h),
                len(c_b_ecs),
                c_blocks,
                c_doms,
            )
        )
    comp_infos.sort()

    # Target 40.0% exploration / 60.0% validation
    target_frac = {"exploration": 0.40, "validation": 0.60}
    state: dict[str, dict[str, Any]] = {
        sp: {
            "cath_h": 0,
            "b_ecs": 0,
            "natural_triplets": 0,
            "convergent_nise": 0,
            "denovo_folds": 0,
            "doms": Counter(),
        }
        for sp in ("exploration", "validation")
    }

    root_to_split: dict[str, str] = {}
    for _, _, _, _, root, n_h, n_ec, c_blk, c_dom in comp_infos:
        best_sp = "validation"
        best_cost = float("inf")
        for cand_sp in ("exploration", "validation"):
            cost = 0.0
            for sp in ("exploration", "validation"):
                tf = target_frac[sp]
                add_h = n_h if sp == cand_sp else 0
                add_ec = n_ec if sp == cand_sp else 0
                add_a = c_blk["natural_triplets"] if sp == cand_sp else 0
                add_b = c_blk["convergent_nise"] if sp == cand_sp else 0
                add_c = c_blk["denovo_folds"] if sp == cand_sp else 0
                if total_cath_h > 0:
                    cost += 25.0 * (((state[sp]["cath_h"] + add_h) / total_cath_h) - tf) ** 2
                if total_b_ecs > 0:
                    cost += 12.0 * (((state[sp]["b_ecs"] + add_ec) / total_b_ecs) - tf) ** 2
                if total_a > 0:
                    cost += 8.0 * (((state[sp]["natural_triplets"] + add_a) / total_a) - tf) ** 2
                if total_b > 0:
                    cost += 6.0 * (((state[sp]["convergent_nise"] + add_b) / total_b) - tf) ** 2
                if total_c > 0:
                    cost += 6.0 * (((state[sp]["denovo_folds"] + add_c) / total_c) - tf) ** 2
                for d_name, d_tot in total_dom.items():
                    if d_tot > 0:
                        add_d = c_dom[d_name] if sp == cand_sp else 0
                        cost += 3.0 * (((state[sp]["doms"][d_name] + add_d) / d_tot) - tf) ** 2
            if cost < best_cost:
                best_cost = cost
                best_sp = cand_sp

        root_to_split[root] = best_sp
        state[best_sp]["cath_h"] += n_h
        state[best_sp]["b_ecs"] += n_ec
        state[best_sp]["natural_triplets"] += c_blk["natural_triplets"]
        state[best_sp]["convergent_nise"] += c_blk["convergent_nise"]
        state[best_sp]["denovo_folds"] += c_blk["denovo_folds"]
        for d_name, d_cnt in c_dom.items():
            state[best_sp]["doms"][d_name] += d_cnt

    for root, idxs in comp_members.items():
        sp = root_to_split[root]
        for idx in idxs:
            records[idx]["split"] = sp

    # Formal verification with bioai_interp.controls.verify_homology_disjoint_split
    exp_cath_h = sorted(
        {h for r in records if r["split"] == "exploration" for h in r["cath_all_h"] if h}
    )
    val_cath_h = sorted(
        {h for r in records if r["split"] == "validation" for h in r["cath_all_h"] if h}
    )
    cath_h_ctrl = verify_homology_disjoint_split(
        {"exploration": exp_cath_h, "validation": val_cath_h}
    )
    if not cath_h_ctrl.passed:
        raise RuntimeError(f"CATH-H homology split failed: {cath_h_ctrl.model_dump()}")

    exp_b_ecs = sorted(
        {
            r["ec_number"]
            for r in records
            if r["split"] == "exploration" and r["block"] == "convergent_nise"
        }
    )
    val_b_ecs = sorted(
        {
            r["ec_number"]
            for r in records
            if r["split"] == "validation" and r["block"] == "convergent_nise"
        }
    )
    ec_b_ctrl = verify_homology_disjoint_split({"exploration": exp_b_ecs, "validation": val_b_ecs})
    if not ec_b_ctrl.passed:
        raise RuntimeError(f"Block B EC split failed: {ec_b_ctrl.model_dump()}")

    exp_comps = sorted({r["homology_cluster_id"] for r in records if r["split"] == "exploration"})
    val_comps = sorted({r["homology_cluster_id"] for r in records if r["split"] == "validation"})
    comp_ctrl = verify_homology_disjoint_split({"exploration": exp_comps, "validation": val_comps})
    if not comp_ctrl.passed:
        raise RuntimeError(f"Connected-component split failed: {comp_ctrl.model_dump()}")

    # Audit exact maximum cross-split pairwise sequence identity across ALL exploration x validation pairs
    exp_idx = [i for i, r in enumerate(records) if r["split"] == "exploration"]
    val_idx = [i for i, r in enumerate(records) if r["split"] == "validation"]
    max_cross_ident = 0.0
    max_cross_pair: list[str] = []
    n_cross_ge_30 = 0
    for i in exp_idx:
        for j in val_idx:
            key = (i, j) if i < j else (j, i)
            ident = high_id_pairs.get(key, 0.0)
            if ident > max_cross_ident:
                max_cross_ident = ident
                max_cross_pair = [pids[i], pids[j]]
            if ident >= 0.30:
                n_cross_ge_30 += 1

    # Fallback scan if every cross-split pair fell below high_id_pairs' 0.20 reporting floor
    if not max_cross_pair and exp_idx and val_idx:
        for i in exp_idx:
            for j in val_idx:
                ident = compute_pairwise_seq_identity(seqs[i], seqs[j])
                if ident > max_cross_ident:
                    max_cross_ident = ident
                    max_cross_pair = [pids[i], pids[j]]
                if ident >= 0.30:
                    n_cross_ge_30 += 1

    if n_cross_ge_30 > 0 or max_cross_ident >= 0.30:
        raise RuntimeError(
            f"Sequence identity leakage detected across splits: max={max_cross_ident:.4f} ({max_cross_pair})"
        )

    exp_frac_h = len(exp_cath_h) / max(1, len(exp_cath_h) + len(val_cath_h))
    val_frac_h = len(val_cath_h) / max(1, len(exp_cath_h) + len(val_cath_h))
    print(
        f"[SPLIT] Verified 0% leakage: CATH-H exploration={len(exp_cath_h)} ({exp_frac_h:.1%}), "
        f"validation={len(val_cath_h)} ({val_frac_h:.1%}); "
        f"Block B ECs exploration={len(exp_b_ecs)}, validation={len(val_b_ecs)}; "
        f"max cross-split seq identity={max_cross_ident:.4f} (<0.30, 0 violations)",
        flush=True,
    )

    return {
        "exp_cath_h": exp_cath_h,
        "val_cath_h": val_cath_h,
        "exp_b_ecs": exp_b_ecs,
        "val_b_ecs": val_b_ecs,
        "cath_h_control": cath_h_ctrl.model_dump(),
        "block_b_ec_control": ec_b_ctrl.model_dump(),
        "homology_component_control": comp_ctrl.model_dump(),
        "cross_split_seq_identity_audit": {
            "total_cross_split_pairs_checked": len(exp_idx) * len(val_idx),
            "threshold": 0.30,
            "violations_ge_threshold": n_cross_ge_30,
            "max_cross_split_identity": round(float(max_cross_ident), 4),
            "max_pair": max_cross_pair,
            "passed": (n_cross_ge_30 == 0 and max_cross_ident < 0.30),
        },
    }


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Build verified BioKnow-Triplets v1 manifests and homology-disjoint splits."
    )
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED, help="Deterministic RNG seed.")
    parser.add_argument("--block-a-target", type=int, default=540, help="Target size for Block A.")
    parser.add_argument("--block-b-min", type=int, default=120, help="Min size for Block B.")
    parser.add_argument("--block-b-max", type=int, default=175, help="Max size for Block B.")
    parser.add_argument("--block-c-target", type=int, default=100, help="Target size for Block C.")
    parser.add_argument(
        "--workers",
        type=int,
        default=min(4, os.cpu_count() or 1),
        help="Parallel CPU worker processes.",
    )
    args = parser.parse_args()

    t_start = time.time()
    repo_root = find_repo_root(Path(__file__).resolve())
    proto_check = verify_protocol_integrity(repo_root / "protocol")
    if not proto_check.valid:
        raise RuntimeError(f"Frozen protocol integrity check failed: {proto_check.message}")

    raw_dir = repo_root / "data" / "raw" / "foundation"
    cache_dir = repo_root / "data" / "cache" / "foundation"
    manifests_dir = repo_root / "data" / "manifests"
    manifests_dir.mkdir(parents=True, exist_ok=True)

    candidates_path = cache_dir / "fetched_candidates.json"
    if not candidates_path.is_file():
        raise FileNotFoundError(
            f"Missing {candidates_path}. Run scripts/foundation/fetch_bioknow_triplets.py first."
        )

    fetched = json.loads(candidates_path.read_text(encoding="utf-8"))
    uniprot_dir = cache_dir / "uniprot"
    tax_map = json.loads((cache_dir / "ncbi_taxonomy.json").read_text(encoding="utf-8"))
    cds_map = json.loads((cache_dir / "cds_verified.json").read_text(encoding="utf-8"))
    gql_map = json.loads((cache_dir / "rcsb_graphql.json").read_text(encoding="utf-8"))
    mmcif_dir = raw_dir / "mmcif"

    # Reload M-CSA author residue map for Block A active-site enrichment as well
    mcsa_by_pc: dict[tuple[str, str], dict[str, Any]] = {}
    mcsa_csv = raw_dir / "indexes" / "mcsa_curated_data.csv"
    if mcsa_csv.is_file():
        import csv

        with mcsa_csv.open("r", encoding="utf-8", errors="ignore") as fh:
            for row in csv.DictReader(fh):
                if (row.get("residue/reactant/product/cofactor") or "").strip() != "residue":
                    continue
                pdb = (row.get("PDB") or "").strip().lower()
                ch = (row.get("chain/kegg compound") or "").strip()
                rid_s = (row.get("resid/chebi id") or "").strip()
                if not pdb or not ch or not rid_s:
                    continue
                try:
                    rid = int(rid_s)
                except ValueError:
                    continue
                ent = mcsa_by_pc.setdefault(
                    (pdb, ch), {"mcsa_ids": set(), "ecs": set(), "auth_resids": set()}
                )
                mid = (row.get("M-CSA ID") or "").strip()
                ec = (row.get("EC") or "").strip()
                if mid:
                    ent["mcsa_ids"].add(mid)
                if EC4_RE.match(ec):
                    ent["ecs"].add(ec)
                ent["auth_resids"].add(rid)

    # 1. Assemble pre-structure candidate records for Blocks A, B, C
    pre_a = [
        rec
        for c in fetched["block_a_candidates"]
        if (
            rec := _build_candidate_record(
                c,
                "natural_triplets",
                uniprot_dir=uniprot_dir,
                tax_map=tax_map,
                cds_map=cds_map,
                gql_map=gql_map,
                mcsa_by_pc=mcsa_by_pc,
            )
        )
        is not None
    ]
    pre_b = [
        rec
        for c in fetched["block_b_candidates"]
        if (
            rec := _build_candidate_record(
                c,
                "convergent_nise",
                uniprot_dir=uniprot_dir,
                tax_map=tax_map,
                cds_map=cds_map,
                gql_map=gql_map,
                mcsa_by_pc=mcsa_by_pc,
            )
        )
        is not None
    ]
    pre_c = [
        rec
        for c in fetched["block_c_candidates"]
        if (
            rec := _build_candidate_record(
                c,
                "denovo_folds",
                uniprot_dir=uniprot_dir,
                tax_map=tax_map,
                cds_map=cds_map,
                gql_map=gql_map,
                mcsa_by_pc=mcsa_by_pc,
            )
        )
        is not None
    ]

    # 2. Extract 3D structural features from experimental mmCIFs
    enr_all = _enrich_with_structure(
        pre_a + pre_b + pre_c,
        mmcif_dir,
        struct_cache_path=cache_dir / "struct_features_cache.json.gz",
        workers=args.workers,
    )
    enr_a = [r for r in enr_all if r["block"] == "natural_triplets"]
    enr_b = [r for r in enr_all if r["block"] == "convergent_nise"]
    enr_c = [r for r in enr_all if r["block"] == "denovo_folds"]

    # 3. Curate each block cleanly with zero cross-block protein overlap
    block_a = curate_block_a(enr_a, target_total=args.block_a_target, seed=args.seed)
    used_a_accs = {r["uniprot_acc"] for r in block_a}
    used_a_pcs = {(r["pdb_id"], r["chain_id"]) for r in block_a}

    block_b, nise_pair_objs, block_b_meta = curate_block_b(
        enr_b,
        used_a_accs,
        used_a_pcs,
        target_min=args.block_b_min,
        target_max=args.block_b_max,
    )
    block_c = curate_block_c(
        enr_c, block_a + block_b, target_total=args.block_c_target, workers=args.workers
    )

    all_records = block_a + block_b + block_c
    # Assign deterministic unique protein_id = "{PDB}_{CHAIN}"
    seen_pids: set[str] = set()
    for r in all_records:
        base_pid = f"{r['pdb_id']}_{r['chain_id']}"
        if base_pid in seen_pids:
            raise RuntimeError(f"Duplicate protein_id across blocks: {base_pid}")
        seen_pids.add(base_pid)
        r["protein_id"] = base_pid
        r["matched_natural_id"] = ""
        r["matched_length_diff"] = None
        r["matched_ss_class"] = ""

    # 4. Deterministic 40/60 homology-disjoint & EC-disjoint split
    split_audit = build_strict_disjoint_split(all_records, seed=args.seed, workers=args.workers)

    # 5. Optimal 1-to-1 matching of Block C de novo folds to Block A naturals STRICTLY within each split
    denovo_matched_pairs: list[dict[str, Any]] = []
    for sp in ("exploration", "validation"):
        sp_c = [r for r in block_c if r["split"] == sp]
        sp_a = [r for r in block_a if r["split"] == sp]
        denovo_matched_pairs.extend(match_denovo_to_natural(sp_c, sp_a, split_name=sp))
    denovo_matched_pairs.sort(key=lambda x: (x["split"], x["denovo_protein_id"]))

    # Sort final records deterministically by (block_order, split, protein_id)
    block_ord = {"natural_triplets": 0, "convergent_nise": 1, "denovo_folds": 2}
    all_records.sort(key=lambda r: (block_ord[r["block"]], r["split"], r["protein_id"]))

    # Finalize explicit Block B cross-topology pair table with splits
    nise_pairs_json: list[dict[str, Any]] = []
    for p in nise_pair_objs:
        ra, rb = p["rec_a"], p["rec_b"]
        if ra["split"] != rb["split"]:
            raise RuntimeError(
                f"Block B cross-topology pair split mismatch for EC {p['ec_number']}: "
                f"{ra['protein_id']}({ra['split']}) vs {rb['protein_id']}({rb['split']})"
            )
        if ra["pdb_id"] == rb["pdb_id"]:
            raise RuntimeError(
                f"Block B NISE pair shares PDB {ra['pdb_id']}: {ra['protein_id']} vs {rb['protein_id']}"
            )
        shared_mcsa = set(ra["mcsa_ids"]) & set(rb["mcsa_ids"])
        if shared_mcsa:
            raise RuntimeError(
                f"Block B NISE pair shares M-CSA {sorted(shared_mcsa)}: "
                f"{ra['protein_id']} vs {rb['protein_id']}"
            )
        nise_pairs_json.append(
            {
                "ec_number": p["ec_number"],
                "protein_id_a": ra["protein_id"],
                "protein_id_b": rb["protein_id"],
                "uniprot_a": ra["uniprot_acc"],
                "uniprot_b": rb["uniprot_acc"],
                "cath_t_a": ra["cath_t"],
                "cath_t_b": rb["cath_t"],
                "cath_h_a": ra["cath_h"],
                "cath_h_b": rb["cath_h"],
                "seq_identity": p["seq_identity"],
                "split": ra["split"],
                "cross_topology_verified": bool(
                    set(ra["cath_all_t"]).isdisjoint(set(rb["cath_all_t"]))
                ),
            }
        )
    nise_pairs_json.sort(key=lambda x: (x["ec_number"], x["protein_id_a"], x["protein_id_b"]))

    # Save full per-residue long-range contact edge lists into gitignored cache for C05/C06/C07
    contacts_cache_path = cache_dir / "bioknow_triplets_v1_contacts.json.gz"
    contacts_payload = {r["protein_id"]: r["lr_contacts_canon0"] for r in all_records}
    with gzip.open(contacts_cache_path, "wt", encoding="utf-8") as gz_fh:
        json.dump(contacts_payload, gz_fh, sort_keys=True)

    # 6. Write lightweight versioned metadata CSV
    csv_columns = [
        "protein_id",
        "block",
        "split",
        "homology_cluster_id",
        "uniprot_acc",
        "pdb_id",
        "chain_id",
        "resolution",
        "experimental_method",
        "struct_coverage",
        "length",
        "protein_seq",
        "cds_verified",
        "cds_accession",
        "cds_source",
        "genetic_code",
        "gc_content",
        "cds_dna",
        "ss_class",
        "helix_frac",
        "sheet_frac",
        "coil_frac",
        "ss3_seq",
        "mean_rsa",
        "buried_frac",
        "exposed_frac",
        "rsa_decile_seq",
        "mw_da",
        "gravy",
        "aromatic_frac",
        "charged_frac",
        "net_charge_ph74",
        "rg_angstrom",
        "mean_wcn",
        "n_long_range_contacts",
        "long_range_contact_density",
        "mean_lr_contact_sep",
        "relative_contact_order",
        "cath_id",
        "cath_c",
        "cath_a",
        "cath_t",
        "cath_h",
        "cath_all_t",
        "cath_all_h",
        "cath_domain_id",
        "cath_domain_count",
        "is_enzyme",
        "ec_number",
        "ec_class",
        "n_active_sites",
        "active_site_positions",
        "active_site_source",
        "mcsa_id",
        "ncbi_taxid",
        "tax_domain",
        "tax_phylum",
        "tax_class",
        "organism_name",
        "matched_natural_id",
        "matched_length_diff",
        "matched_ss_class",
    ]
    rows_for_csv: list[dict[str, Any]] = []
    for r in all_records:
        rows_for_csv.append(
            {
                **{k: r.get(k) for k in csv_columns},
                "cath_all_t": ";".join(r["cath_all_t"]),
                "cath_all_h": ";".join(r["cath_all_h"]),
                "active_site_positions": ";".join(str(p) for p in r["active_site_positions"]),
                "mcsa_id": ";".join(r["mcsa_ids"]),
            }
        )
    df = pd.DataFrame(rows_for_csv, columns=csv_columns)
    metadata_csv_path = manifests_dir / "bioknow_triplets_v1_metadata.csv"
    df.to_csv(metadata_csv_path, index=False)

    # 7. Write bioknow_triplets_v1_splits.json
    splits_path = manifests_dir / "bioknow_triplets_v1_splits.json"
    splits_payload = {
        "corpus_name": "BioKnow-Triplets v1",
        "seed": args.seed,
        "split_strategy": {
            "target_exploration_cath_h_fraction": 0.40,
            "target_validation_cath_h_fraction": 0.60,
            "zero_cath_h_overlap": True,
            "zero_block_b_ec_overlap": True,
            "max_cross_split_seq_identity_threshold": 0.30,
            "within_split_denovo_natural_matching": True,
        },
        "summary": {
            "total_proteins": len(all_records),
            "by_block": dict(Counter(r["block"] for r in all_records)),
            "by_split": dict(Counter(r["split"] for r in all_records)),
            "by_block_and_split": {
                blk: {
                    sp: sum(1 for r in all_records if r["block"] == blk and r["split"] == sp)
                    for sp in ("exploration", "validation")
                }
                for blk in ("natural_triplets", "convergent_nise", "denovo_folds")
            },
            "unique_cath_h_total": len(split_audit["exp_cath_h"]) + len(split_audit["val_cath_h"]),
            "unique_cath_h_exploration": len(split_audit["exp_cath_h"]),
            "unique_cath_h_validation": len(split_audit["val_cath_h"]),
            "block_b_unique_ec4_total": len(split_audit["exp_b_ecs"]) + len(split_audit["val_b_ecs"]),
            "block_b_unique_ec4_exploration": len(split_audit["exp_b_ecs"]),
            "block_b_unique_ec4_validation": len(split_audit["val_b_ecs"]),
            "block_b_cross_topology_pairs_count": len(nise_pairs_json),
            "block_c_matched_natural_pairs_count": len(denovo_matched_pairs),
            "block_c_matched_natural_pairs_by_split": {
                sp: sum(1 for p in denovo_matched_pairs if p["split"] == sp)
                for sp in ("exploration", "validation")
            },
            "block_c_same_split_matched_count": sum(
                1 for p in denovo_matched_pairs if p["same_split_verified"]
            ),
        },
        "partitions": {
            "exploration": {
                "protein_ids": [r["protein_id"] for r in all_records if r["split"] == "exploration"],
                "cath_h_superfamilies": split_audit["exp_cath_h"],
                "block_b_ec4_classes": split_audit["exp_b_ecs"],
            },
            "validation": {
                "protein_ids": [r["protein_id"] for r in all_records if r["split"] == "validation"],
                "cath_h_superfamilies": split_audit["val_cath_h"],
                "block_b_ec4_classes": split_audit["val_b_ecs"],
            },
        },
        "controls": {
            "cath_h_homology_split": split_audit["cath_h_control"],
            "block_b_ec_disjoint_split": split_audit["block_b_ec_control"],
            "homology_component_split": split_audit["homology_component_control"],
            "cross_split_seq_identity_audit": split_audit["cross_split_seq_identity_audit"],
        },
        "convergent_nise_pairs": nise_pairs_json,
        "denovo_natural_matched_pairs": denovo_matched_pairs,
    }
    write_json_atomic(splits_path, splits_payload)

    # 8. Write bioknow_triplets_v1_data_gaps.yaml (validated against DataGapRegistry)
    n_b_missing_cds = sum(1 for r in block_b if not r["cds_verified"])
    gaps: list[DataGapEntry] = []
    if n_b_missing_cds > 0:
        gaps.append(
            DataGapEntry(
                source_name="ENA/NCBI_CDS_for_Block_B_convergent_nise",
                reason=DataGapReason.UNAVAILABLE,
                access_requirement="Public ENA/NCBI CDS record matching canonical UniProt sequence 100.0%",
                impact=(
                    f"{n_b_missing_cds}/{len(block_b)} Block B convergent_nise enzymes lack a 100.0% "
                    "translation-verified public CDS (e.g., cleaved propeptide/isoform mismatch or "
                    "unannotated WGS CDS); stored with cds_dna='' and cds_verified=false without fabrication."
                ),
                resolution_status=GapResolutionStatus.MITIGATED,
                fallback_policy="keep_verified_protein_and_3d_record_with_empty_cds",
            )
        )
    gaps.append(
        DataGapEntry(
            source_name="Natural_CDS_for_Block_C_denovo_folds",
            reason=DataGapReason.UNAVAILABLE,
            access_requirement="Synthetic expression constructs are not natural genomic CDSs",
            impact=(
                f"All {len(block_c)} Block C de novo designed proteins have no natural genomic CDS "
                "(cds_dna='' and cds_verified=false); structural and protein-LM modalities are complete."
            ),
            resolution_status=GapResolutionStatus.MITIGATED,
            fallback_policy="expected_by_design_for_synthetic_constructs",
        )
    )
    data_gaps_path = manifests_dir / "bioknow_triplets_v1_data_gaps.yaml"
    if data_gaps_path.is_file():
        existing_raw = yaml.safe_load(data_gaps_path.read_text(encoding="utf-8")) or {}
        existing_reg = DataGapRegistry.model_validate(existing_raw)
        preserved_smoke_gaps = [
            g for g in existing_reg.gaps if g.source_name.startswith("CPU_smoke_model::")
        ]
        gaps.extend(preserved_smoke_gaps)
    data_gaps_registry = DataGapRegistry(
        case_study_id="bioknow_triplets_v1_foundation",
        checked_at=datetime.now(UTC).isoformat(),
        gaps=gaps,
    )
    data_gaps_path.write_text(
        yaml.safe_dump(data_gaps_registry.model_dump(mode="json"), sort_keys=False),
        encoding="utf-8",
    )

    # 9. Write bioknow_triplets_v1_provenance.yaml
    build_elapsed = round(time.time() - t_start, 2)
    covered_ec_classes = sorted({r["ec_class"] for r in block_b if r["ec_class"]})
    missing_ec_classes = sorted(set(EC_CLASS_NAMES) - set(covered_ec_classes))
    multi_chain_a = {
        pdb: cnt for pdb, cnt in sorted(Counter(r["pdb_id"] for r in block_a).items()) if cnt > 1
    }
    known_curatorial_notes = [
        (
            f"Block B covers top-level EC classes {covered_ec_classes}; EC classes {missing_ec_classes} "
            f"({', '.join(f'EC {c} {EC_CLASS_NAMES[c]}' for c in missing_ec_classes)}) have 0 "
            f"representatives under the <=350 aa, <={block_b_meta['resolution_max_angstrom']} A, "
            "active-site-annotated, cross-topology (<20% seq id) NISE filter."
        ),
        (
            f"Block B applied resolution <= {block_b_meta['resolution_max_angstrom']} A and coverage >= "
            f"{block_b_meta['struct_coverage_min']} (relaxed_tier_used={block_b_meta['relaxed_tier_used']}) "
            f"while rejecting {block_b_meta['rejected_same_pdb_mcsa_or_subunit_pairs']} same-PDB, "
            "same-M-CSA, or heteromeric-subunit candidate pairs and excluding obsolete/umbrella ECs "
            f"{sorted(EXCLUDED_UMBRELLA_OR_OBSOLETE_ECS)}."
        ),
        (
            f"Block A includes chains from multi-chain PDB complexes ({', '.join(f'{pdb} ({cnt} chains)' for pdb, cnt in multi_chain_a.items())}), "
            "notably 8 distinct archaeal 50S ribosomal subunit proteins from PDB 1VQ8 (Haloarcula marismortui), "
            "each with a distinct UniProt accession and CATH-H superfamily and zero cross-split leakage; "
            "monomeric RSA reflects isolated chains outside the ribosome."
        ),
    ]
    provenance_payload = {
        "corpus_name": "BioKnow-Triplets v1",
        "version": "1.0.1",
        "built_at_utc": datetime.now(UTC).isoformat(),
        "fetched_at_utc": fetched.get("fetched_at_utc"),
        "fetch_elapsed_seconds": fetched.get("elapsed_seconds"),
        "build_elapsed_seconds": build_elapsed,
        "seed": args.seed,
        "protocol_version": proto_check.protocol_version,
        "protocol_sha256": proto_check.actual_sha256,
        "claim_scope": "biological_inference",
        "zero_data_fabrication": True,
        "selection_criteria": {
            "length_min": 50,
            "length_max": 350,
            "standard_aa20_only": True,
            "block_a_resolution_max_angstrom": 2.5,
            "block_a_struct_coverage_min": 0.90,
            "block_a_cds_exact_translation_match": 1.0,
            "block_b_resolution_max_angstrom": block_b_meta["resolution_max_angstrom"],
            "block_b_struct_coverage_min": block_b_meta["struct_coverage_min"],
            "block_b_nise_cross_topology_seq_identity_max": 0.20,
            "block_b_require_active_site_annotation": True,
            "block_b_exclude_same_pdb_and_mcsa": True,
            "block_b_exclude_heteromeric_subunit_pairs": True,
            "block_c_monomeric_synthetic_denovo": True,
            "block_c_zero_cath_and_uniprot": True,
            "block_c_max_identity_to_naturals": 0.30,
            "block_c_within_split_matching": True,
            "split_zero_cath_h_overlap": True,
            "split_zero_block_b_ec4_overlap": True,
            "split_max_cross_split_seq_identity": 0.30,
        },
        "corpus_summary": {
            "total_proteins": len(all_records),
            "block_counts": dict(Counter(r["block"] for r in all_records)),
            "block_a_tax_domains": dict(Counter(r["tax_domain"] for r in block_a)),
            "block_a_unique_phyla": len({r["tax_phylum"] for r in block_a}),
            "block_a_unique_classes": len({r["tax_class"] for r in block_a}),
            "block_a_unique_cath_h": len({r["cath_h"] for r in block_a}),
            "block_a_enzymes": sum(1 for r in block_a if r["is_enzyme"]),
            "block_b_unique_ec4": len({r["ec_number"] for r in block_b}),
            "block_b_ec_classes_covered": covered_ec_classes,
            "block_b_ec_class_distribution": dict(Counter(r["ec_class"] for r in block_b)),
            "block_b_cross_topology_pairs": len(nise_pairs_json),
            "block_b_rejected_same_pdb_mcsa_or_subunit_pairs": block_b_meta[
                "rejected_same_pdb_mcsa_or_subunit_pairs"
            ],
            "block_b_cds_verified": sum(1 for r in block_b if r["cds_verified"]),
            "block_b_mcsa_annotated": sum(
                1 for r in block_b if "mcsa" in r["active_site_source"]
            ),
            "block_c_ss_class_distribution": dict(Counter(r["ss_class"] for r in block_c)),
            "block_c_same_split_matched_pairs": sum(
                1 for p in denovo_matched_pairs if p["same_split_verified"]
            ),
            "cath_class_distribution_all": dict(
                Counter(r["cath_c"] for r in all_records if r["cath_c"])
            ),
            "total_unique_cath_t": len({t for r in all_records for t in r["cath_all_t"] if t}),
            "total_unique_cath_h": len({h for r in all_records for h in r["cath_all_h"] if h}),
        },
        "known_curatorial_notes": known_curatorial_notes,
        "public_data_sources": {
            "flatfile_indexes": fetched.get("flatfile_indexes", {}),
            "apis": [
                {
                    "name": "RCSB PDB Search v2 & GraphQL API + mmCIF Archive",
                    "url": "https://data.rcsb.org/graphql",
                    "license": "CC0 1.0 Universal (RCSB PDB)",
                },
                {
                    "name": "UniProtKB REST API",
                    "url": "https://rest.uniprot.org/uniprotkb/",
                    "license": "CC-BY-4.0 (UniProt Consortium)",
                },
                {
                    "name": "ENA Browser CDS FASTA API",
                    "url": "https://www.ebi.ac.uk/ena/browser/api/fasta/",
                    "license": "Open Access (EMBL-EBI ENA)",
                },
                {
                    "name": "NCBI Entrez E-utilities (Taxonomy & Protein CDS fallback)",
                    "url": "https://eutils.ncbi.nlm.nih.gov/entrez/eutils/",
                    "license": "Public Domain (NCBI / NLM)",
                },
            ],
        },
        "reproduce_commands": [
            f".venv/bin/python scripts/foundation/fetch_bioknow_triplets.py --seed {args.seed}",
            f".venv/bin/python scripts/foundation/build_bioknow_manifest.py --seed {args.seed}",
            ".venv/bin/python scripts/foundation/verify_cpu_models_smoke.py",
        ],
    }
    provenance_path = manifests_dir / "bioknow_triplets_v1_provenance.yaml"
    provenance_path.write_text(
        yaml.safe_dump(provenance_payload, sort_keys=False), encoding="utf-8"
    )

    # 10. Write bioknow_triplets_v1_checksums.json and enforce < 3 MB total cap
    checksums_path = manifests_dir / "bioknow_triplets_v1_checksums.json"
    tracked_files = [
        metadata_csv_path,
        splits_path,
        provenance_path,
        data_gaps_path,
    ]
    file_entries: dict[str, dict[str, Any]] = {}
    total_bytes = 0
    for fp in tracked_files:
        rel = fp.relative_to(repo_root).as_posix()
        sz = fp.stat().st_size
        total_bytes += sz
        file_entries[rel] = {
            "size_bytes": sz,
            "sha256": sha256_file(fp),
        }

    checksums_payload = {
        "corpus_name": "BioKnow-Triplets v1",
        "generated_at_utc": datetime.now(UTC).isoformat(),
        "protocol_version": proto_check.protocol_version,
        "protocol_sha256": proto_check.actual_sha256,
        "max_total_manifest_bytes": MAX_MANIFEST_TOTAL_BYTES,
        "tracked_files": file_entries,
        "total_bytes_excluding_checksums_file": total_bytes,
    }
    write_json_atomic(checksums_path, checksums_payload)
    grand_total = total_bytes + checksums_path.stat().st_size
    if grand_total >= MAX_MANIFEST_TOTAL_BYTES:
        raise RuntimeError(
            f"Total versioned manifest size {grand_total:,} bytes exceeds 3 MB limit ({MAX_MANIFEST_TOTAL_BYTES:,})!"
        )

    print(
        f"[DONE] Built BioKnow-Triplets v1 manifests in {build_elapsed:.1f}s "
        f"(N={len(all_records)}, total manifest size={grand_total / 1e6:.2f} MB < 3.00 MB)",
        flush=True,
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
