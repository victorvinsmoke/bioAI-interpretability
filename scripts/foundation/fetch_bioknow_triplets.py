#!/usr/bin/env python3
"""Deterministic fetcher for BioKnow-Triplets v1 public biological datasets.

Downloads and caches real public records (zero fabrication) into gitignored
`data/raw/foundation/` and `data/cache/foundation/`:
  1. Authoritative flatfile indexes: CATH (`cath-b-newest-all.gz`), M-CSA
     (`curated_data.csv`), and SIFTS (`pdb_chain_uniprot`, `pdb_chain_cath_uniprot`,
     `pdb_chain_enzyme`, `pdb_chain_taxonomy`).
  2. Candidate metadata from RCSB PDB Search & GraphQL APIs and UniProtKB REST API.
  3. Authoritative taxonomic ranks & genetic code tables from NCBI Taxonomy (`efetch`).
  4. Paired nucleotide CDS sequences from ENA Browser API (with NCBI `efetch` fallback).
  5. Experimental 3D mmCIF structures from RCSB PDB (`files.rcsb.org`).
  6. Optional ProteinMPNN (`v_48_020`) weights & model utilities for CPU smoke tests.
"""

from __future__ import annotations

import argparse
import concurrent.futures
import csv
import gzip
import json
import re
import sys
import time
import urllib.parse
import xml.etree.ElementTree as ET
from collections import defaultdict
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

# Ensure local sibling import works regardless of working directory
SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

from common import (  # noqa: E402
    DEFAULT_SEED,
    extract_ena_protein_id_from_header,
    http_get_with_retry,
    http_post_json_with_retry,
    is_standard_protein,
    make_http_session,
    parse_fasta_text,
    sha256_file,
    verify_cds_translation,
    write_json_atomic,
)

from bioai_interp.controls import make_rng  # noqa: E402
from bioai_interp.protocol import find_repo_root  # noqa: E402

EC4_RE = re.compile(r"^\d+\.\d+\.\d+\.\d+$")

FLATFILE_INDEXES: dict[str, dict[str, str]] = {
    "cath_daily": {
        "filename": "cath-b-newest-all.gz",
        "url": "https://download.cathdb.info/cath/releases/daily-release/newest/cath-b-newest-all.gz",
        "license": "CC-BY-4.0 (CATH / UCL)",
        "description": "CATH daily structural domain classification (C.A.T.H + domain boundaries).",
    },
    "mcsa_curated": {
        "filename": "mcsa_curated_data.csv",
        "url": "https://www.ebi.ac.uk/thornton-srv/m-csa/media/flat_files/curated_data.csv",
        "license": "CC-BY-4.0 (M-CSA / EMBL-EBI)",
        "description": "Mechanism and Catalytic Site Atlas (M-CSA) curated catalytic residues and EC numbers.",
    },
    "sifts_uniprot": {
        "filename": "pdb_chain_uniprot.tsv.gz",
        "url": "https://ftp.ebi.ac.uk/pub/databases/msd/sifts/flatfiles/tsv/pdb_chain_uniprot.tsv.gz",
        "license": "CC0 / EBI Open Data (SIFTS)",
        "description": "SIFTS residue-level PDB chain to UniProtKB accession mapping.",
    },
    "sifts_cath_uniprot": {
        "filename": "pdb_chain_cath_uniprot.tsv.gz",
        "url": "https://ftp.ebi.ac.uk/pub/databases/msd/sifts/flatfiles/tsv/pdb_chain_cath_uniprot.tsv.gz",
        "license": "CC0 / EBI Open Data (SIFTS)",
        "description": "SIFTS PDB chain to CATH domain and UniProtKB mapping.",
    },
    "sifts_enzyme": {
        "filename": "pdb_chain_enzyme.tsv.gz",
        "url": "https://ftp.ebi.ac.uk/pub/databases/msd/sifts/flatfiles/tsv/pdb_chain_enzyme.tsv.gz",
        "license": "CC0 / EBI Open Data (SIFTS)",
        "description": "SIFTS PDB chain to 4-digit EC enzyme classification mapping.",
    },
    "sifts_taxonomy": {
        "filename": "pdb_chain_taxonomy.tsv.gz",
        "url": "https://ftp.ebi.ac.uk/pub/databases/msd/sifts/flatfiles/tsv/pdb_chain_taxonomy.tsv.gz",
        "license": "CC0 / EBI Open Data (SIFTS)",
        "description": "SIFTS PDB chain to NCBI Taxonomy ID mapping.",
    },
}

MPNN_ASSETS: dict[str, dict[str, str]] = {
    "proteinmpnn_v_48_020.pt": {
        "url": "https://files.ipd.uw.edu/pub/ligandmpnn/proteinmpnn_v_48_020.pt",
        "license": "MIT",
        "description": "ProteinMPNN v_48_020 pretrained weights (num_edges=48, noise=0.20).",
    },
    "model_utils.py": {
        "url": "https://raw.githubusercontent.com/dauparas/LigandMPNN/main/model_utils.py",
        "license": "MIT",
        "description": "Official LigandMPNN/ProteinMPNN architecture definition.",
    },
    "data_utils.py": {
        "url": "https://raw.githubusercontent.com/dauparas/LigandMPNN/main/data_utils.py",
        "license": "MIT",
        "description": "Official LigandMPNN/ProteinMPNN featurizer.",
    },
}

# Natural-scaffold exclusion tokens for Block C de novo verification
NATURAL_SCAFFOLD_EXCLUDE_TOKENS: tuple[str, ...] = (
    "ubiquitin",
    "lysozyme",
    "barnase",
    "chymotrypsin",
    "myoglobin",
    "hemoglobin",
    "cytochrome",
    "gfp",
    "green fluorescent",
    "luciferase",
    "calmodulin",
    "thioredoxin",
    "src sh3",
    "gb1",
    "protein g",
    "protein a",
    "immunoglobulin",
    "nanobody",
    "antibody",
    "fab ",
    "scfv",
    "insulin",
    "collagen",
    "amyloid",
    "prion",
    "histone",
    "ribosom",
    "ubiquit",
    "variant of",
    "mutant of",
    "chimera",
    "fusion with",
    "consensus",
    "ancestral",
)


def download_flatfiles(
    raw_idx_dir: Path,
    *,
    force: bool = False,
) -> dict[str, dict[str, Any]]:
    """Download and SHA-256 verify all 6 public flatfile indexes."""
    raw_idx_dir.mkdir(parents=True, exist_ok=True)
    session = make_http_session()
    records: dict[str, dict[str, Any]] = {}
    for key, meta in FLATFILE_INDEXES.items():
        dest = raw_idx_dir / meta["filename"]
        if not dest.is_file() or dest.stat().st_size == 0 or force:
            t0 = time.time()
            resp = http_get_with_retry(session, meta["url"], timeout=90, retries=6)
            if resp is None:
                raise RuntimeError(f"Failed to download required flatfile {key}: {meta['url']}")
            tmp = dest.with_suffix(dest.suffix + ".part")
            tmp.write_bytes(resp.content)
            tmp.replace(dest)
            print(
                f"[INDEX] {meta['filename']} ({len(resp.content) / 1e6:.2f} MB in {time.time() - t0:.1f}s)",
                flush=True,
            )
        else:
            print(
                f"[INDEX-CACHE] {meta['filename']} ({dest.stat().st_size / 1e6:.2f} MB)",
                flush=True,
            )
        header_comment = ""
        if dest.name.endswith(".tsv.gz"):
            with gzip.open(dest, "rt", encoding="utf-8", errors="ignore") as fh:
                first_line = fh.readline().strip()
                if first_line.startswith("#"):
                    header_comment = first_line.lstrip("# ").strip()
        records[key] = {
            "filename": meta["filename"],
            "url": meta["url"],
            "license": meta["license"],
            "description": meta["description"],
            "size_bytes": dest.stat().st_size,
            "sha256": sha256_file(dest),
            "header_release": header_comment,
        }
    return records


def download_mpnn_assets(mpnn_dir: Path, *, force: bool = False) -> dict[str, dict[str, Any]]:
    """Download ProteinMPNN v_48_020 weights and model/data utilities for CPU smoke test."""
    mpnn_dir.mkdir(parents=True, exist_ok=True)
    session = make_http_session()
    records: dict[str, dict[str, Any]] = {}
    for fname, meta in MPNN_ASSETS.items():
        dest = mpnn_dir / fname
        if not dest.is_file() or dest.stat().st_size == 0 or force:
            resp = http_get_with_retry(session, meta["url"], timeout=120, retries=5)
            if resp is None:
                raise RuntimeError(f"Failed to download MPNN asset {fname}: {meta['url']}")
            tmp = dest.with_suffix(dest.suffix + ".part")
            tmp.write_bytes(resp.content)
            tmp.replace(dest)
            print(f"[MPNN] {fname} ({len(resp.content) / 1e6:.2f} MB)", flush=True)
        else:
            print(f"[MPNN-CACHE] {fname} ({dest.stat().st_size / 1e6:.2f} MB)", flush=True)
        records[fname] = {
            "url": meta["url"],
            "license": meta["license"],
            "size_bytes": dest.stat().st_size,
            "sha256": sha256_file(dest),
        }
    return records


def load_local_indexes(raw_idx_dir: Path) -> dict[str, Any]:
    """Parse downloaded CATH, SIFTS, and M-CSA flatfiles into fast in-memory maps."""
    t0 = time.time()
    cath_by_pc: dict[tuple[str, str], list[tuple[str, str]]] = defaultdict(list)
    cath_pdbs: set[str] = set()
    with gzip.open(raw_idx_dir / "cath-b-newest-all.gz", "rt", encoding="utf-8", errors="ignore") as fh:
        for line in fh:
            parts = line.strip().split()
            if len(parts) < 4:
                continue
            dom_id, _ver, cath_id, bounds = parts[0], parts[1], parts[2], parts[3]
            pdb = dom_id[:4].lower()
            chain = bounds.split(":")[-1] if ":" in bounds else dom_id[4:5]
            cath_by_pc[(pdb, chain)].append((dom_id, cath_id))
            cath_pdbs.add(pdb)

    # Also mark any PDB in SIFTS pdb_chain_cath_uniprot so Block C excludes it strictly
    sifts_cath_pdbs: set[str] = set()
    with gzip.open(raw_idx_dir / "pdb_chain_cath_uniprot.tsv.gz", "rt", encoding="utf-8", errors="ignore") as fh:
        for line in fh:
            if line.startswith("#") or line.startswith("PDB\t"):
                continue
            parts = line.rstrip("\n").split("\t")
            if parts:
                sifts_cath_pdbs.add(parts[0].lower())

    # SIFTS pdb_chain_uniprot: aggregate SP_BEG, SP_END, covered span per (pdb, chain, uniprot)
    pc_sp_agg: dict[tuple[str, str, str], list[int]] = {}
    sifts_uniprot_pdbs: set[str] = set()
    with gzip.open(raw_idx_dir / "pdb_chain_uniprot.tsv.gz", "rt", encoding="utf-8", errors="ignore") as fh:
        for line in fh:
            if line.startswith("#") or line.startswith("PDB\t"):
                continue
            parts = line.rstrip("\n").split("\t")
            if len(parts) < 9:
                continue
            pdb, ch, acc = parts[0].lower(), parts[1], parts[2]
            sifts_uniprot_pdbs.add(pdb)
            try:
                s1, s2 = int(parts[7]), int(parts[8])
            except ValueError:
                continue
            k = (pdb, ch, acc)
            rec = pc_sp_agg.get(k)
            if rec is None:
                pc_sp_agg[k] = [s1, s2, max(0, s2 - s1 + 1)]
            else:
                if s1 < rec[0]:
                    rec[0] = s1
                if s2 > rec[1]:
                    rec[1] = s2
                rec[2] += max(0, s2 - s1 + 1)

    # Full-length candidate mapping (pdb, chain) -> (uniprot, sp_beg, sp_end, approx_cov)
    full_pc_uniprot: dict[tuple[str, str], tuple[str, int, int, float]] = {}
    for (pdb, ch, acc), (sb, se, cov) in pc_sp_agg.items():
        if sb <= 25 and 50 <= se <= 350:
            approx_cov = cov / max(1, se)
            if approx_cov >= 0.80:
                prev = full_pc_uniprot.get((pdb, ch))
                if prev is None or approx_cov > prev[3]:
                    full_pc_uniprot[(pdb, ch)] = (acc, sb, se, approx_cov)

    # SIFTS pdb_chain_taxonomy
    pc_taxid: dict[tuple[str, str], int] = {}
    with gzip.open(raw_idx_dir / "pdb_chain_taxonomy.tsv.gz", "rt", encoding="utf-8", errors="ignore") as fh:
        for line in fh:
            if line.startswith("#") or line.startswith("PDB\t"):
                continue
            parts = line.rstrip("\n").split("\t")
            if len(parts) >= 3:
                try:
                    pc_taxid[(parts[0].lower(), parts[1])] = int(parts[2])
                except ValueError:
                    continue

    # SIFTS pdb_chain_enzyme (exact 4-digit ECs only)
    pc_ecs: dict[tuple[str, str], set[str]] = defaultdict(set)
    with gzip.open(raw_idx_dir / "pdb_chain_enzyme.tsv.gz", "rt", encoding="utf-8", errors="ignore") as fh:
        for line in fh:
            if line.startswith("#") or line.startswith("PDB\t"):
                continue
            parts = line.rstrip("\n").split("\t")
            if len(parts) >= 4:
                ec = parts[3].strip()
                if EC4_RE.match(ec):
                    pc_ecs[(parts[0].lower(), parts[1])].add(ec)

    # M-CSA curated catalytic residues
    mcsa_by_pc: dict[tuple[str, str], dict[str, Any]] = {}
    mcsa_by_uniprot: dict[str, dict[str, Any]] = {}
    with (raw_idx_dir / "mcsa_curated_data.csv").open("r", encoding="utf-8", errors="ignore") as fh:
        reader = csv.DictReader(fh)
        for row in reader:
            if (row.get("residue/reactant/product/cofactor") or "").strip() != "residue":
                continue
            mcsa_id = (row.get("M-CSA ID") or "").strip()
            uniprots = [u.strip() for u in (row.get("Uniprot IDs") or "").split(",") if u.strip()]
            pdb = (row.get("PDB") or "").strip().lower()
            ch = (row.get("chain/kegg compound") or "").strip()
            ec = (row.get("EC") or "").strip()
            resid_raw = (row.get("resid/chebi id") or "").strip()
            if not pdb or not ch or not resid_raw:
                continue
            try:
                resid = int(resid_raw)
            except ValueError:
                continue
            key = (pdb, ch)
            entry = mcsa_by_pc.setdefault(
                key,
                {"mcsa_ids": set(), "ecs": set(), "uniprots": set(), "auth_resids": set()},
            )
            if mcsa_id:
                entry["mcsa_ids"].add(mcsa_id)
            if EC4_RE.match(ec):
                entry["ecs"].add(ec)
            entry["uniprots"].update(uniprots)
            entry["auth_resids"].add(resid)
            for u in uniprots:
                u_ent = mcsa_by_uniprot.setdefault(
                    u,
                    {"mcsa_ids": set(), "ecs": set(), "pdb_chains": set()},
                )
                if mcsa_id:
                    u_ent["mcsa_ids"].add(mcsa_id)
                if EC4_RE.match(ec):
                    u_ent["ecs"].add(ec)
                u_ent["pdb_chains"].add(f"{pdb.upper()}_{ch}")

    print(
        f"[PARSE] Indexes parsed in {time.time() - t0:.1f}s: "
        f"cath_pc={len(cath_by_pc):,}, full_uniprot_pc={len(full_pc_uniprot):,}, "
        f"mcsa_pc={len(mcsa_by_pc):,}",
        flush=True,
    )
    return {
        "cath_by_pc": cath_by_pc,
        "all_cath_pdbs": cath_pdbs | sifts_cath_pdbs,
        "sifts_uniprot_pdbs": sifts_uniprot_pdbs,
        "full_pc_uniprot": full_pc_uniprot,
        "pc_taxid": pc_taxid,
        "pc_ecs": pc_ecs,
        "mcsa_by_pc": mcsa_by_pc,
        "mcsa_by_uniprot": mcsa_by_uniprot,
    }


def rcsb_search_ids(
    session: Any,
    query: dict[str, Any],
    *,
    return_type: str = "entry",
    max_rows: int = 10000,
    sort_by_resolution: bool = True,
) -> list[str]:
    """Run paginated RCSB Search v2 query and return ordered identifier list."""
    out: list[str] = []
    page_size = min(2500, max_rows)
    start = 0
    while start < max_rows:
        rows = min(page_size, max_rows - start)
        req_opts: dict[str, Any] = {"paginate": {"start": start, "rows": rows}}
        if sort_by_resolution:
            req_opts["sort"] = [
                {"sort_by": "rcsb_entry_info.resolution_combined", "direction": "asc"}
            ]
        payload = {
            "query": query,
            "return_type": return_type,
            "request_options": req_opts,
        }
        data = http_post_json_with_retry(
            session, "https://search.rcsb.org/rcsbsearch/v2/query", payload, timeout=45
        )
        if not data or not data.get("result_set"):
            break
        batch = [str(item["identifier"]) for item in data["result_set"] if item.get("identifier")]
        out.extend(batch)
        total = int(data.get("total_count", len(out)))
        start += len(batch)
        if start >= total or not batch:
            break
    return out


def fetch_rcsb_graphql_entries(
    pdb_ids: list[str],
    cache_path: Path,
) -> dict[str, dict[str, Any]]:
    """Batch-fetch RCSB GraphQL entry + polymer_entity metadata with persistent disk cache."""
    cached: dict[str, dict[str, Any]] = {}
    if cache_path.is_file():
        cached = json.loads(cache_path.read_text(encoding="utf-8"))
    missing = sorted({p.upper() for p in pdb_ids if p.upper() not in cached})
    if not missing:
        return cached

    query = """
    query($ids: [String!]!) {
      entries(entry_ids: $ids) {
        rcsb_id
        struct { title }
        struct_keywords { pdbx_keywords text }
        rcsb_entry_info {
          resolution_combined
          experimental_method
          polymer_entity_count
          polymer_entity_count_protein
        }
        rcsb_accession_info { deposit_date }
        assemblies {
          rcsb_assembly_info {
            polymer_entity_instance_count
          }
        }
        polymer_entities {
          rcsb_polymer_entity_container_identifiers {
            entity_id
            auth_asym_ids
            uniprot_ids
          }
          entity_poly {
            pdbx_seq_one_letter_code_can
            rcsb_entity_polymer_type
            rcsb_sample_sequence_length
          }
          rcsb_entity_source_organism {
            ncbi_taxonomy_id
            ncbi_scientific_name
          }
        }
      }
    }
    """
    session = make_http_session()
    for start in range(0, len(missing), 80):
        batch = missing[start : start + 80]
        res = http_post_json_with_retry(
            session,
            "https://data.rcsb.org/graphql",
            {"query": query, "variables": {"ids": batch}},
            timeout=60,
        )
        entries = ((res or {}).get("data") or {}).get("entries") or []
        for ent in entries:
            if ent and ent.get("rcsb_id"):
                cached[ent["rcsb_id"].upper()] = ent
        for pid in batch:
            cached.setdefault(pid.upper(), {})
        if (start // 80) % 10 == 9:
            write_json_atomic(cache_path, cached)
    write_json_atomic(cache_path, cached)
    print(f"[RCSB-GQL] Cached {len(cached):,} entries (fetched {len(missing):,} new)", flush=True)
    return cached


def fetch_uniprot_entries(
    accessions: list[str],
    cache_dir: Path,
) -> dict[str, dict[str, Any]]:
    """Batch-fetch UniProtKB JSON entries (25/request) into individual cached JSON files."""
    cache_dir.mkdir(parents=True, exist_ok=True)
    results: dict[str, dict[str, Any]] = {}
    missing: list[str] = []
    for acc in sorted(set(accessions)):
        if not acc:
            continue
        cf = cache_dir / f"{acc}.json"
        if cf.is_file():
            data = json.loads(cf.read_text(encoding="utf-8"))
            if not data.get("_not_found"):
                results[acc] = data
            continue
        missing.append(acc)

    if not missing:
        return results

    session = make_http_session()
    fetched_new = 0
    for start in range(0, len(missing), 25):
        batch = missing[start : start + 25]
        q = urllib.parse.quote(" OR ".join(f"accession:{a}" for a in batch))
        url = f"https://rest.uniprot.org/uniprotkb/search?query={q}&format=json&size=100"
        resp = http_get_with_retry(session, url, timeout=45)
        found_in_batch: set[str] = set()
        if resp is not None:
            payload = resp.json()
            for item in payload.get("results") or []:
                prim = str(item.get("primaryAccession", "")).strip()
                secs = [str(s).strip() for s in (item.get("secondaryAccessions") or [])]
                all_ids = {prim} | set(secs)
                for a in batch:
                    if a in all_ids:
                        results[a] = item
                        found_in_batch.add(a)
                        (cache_dir / f"{a}.json").write_text(json.dumps(item), encoding="utf-8")
                        fetched_new += 1
        # Per-accession fallback for secondary/obsolete IDs not returned by batch
        for a in batch:
            if a in found_in_batch:
                continue
            r1 = http_get_with_retry(
                session, f"https://rest.uniprot.org/uniprotkb/{urllib.parse.quote(a)}.json", timeout=30
            )
            if r1 is not None:
                item = r1.json()
                if item.get("primaryAccession"):
                    results[a] = item
                    (cache_dir / f"{a}.json").write_text(json.dumps(item), encoding="utf-8")
                    fetched_new += 1
                    continue
            (cache_dir / f"{a}.json").write_text(json.dumps({"_not_found": True}), encoding="utf-8")
        time.sleep(0.15)
    print(f"[UNIPROT] Loaded {len(results):,} entries ({fetched_new:,} newly fetched)", flush=True)
    return results


def fetch_ncbi_taxonomy(
    taxids: list[int],
    cache_path: Path,
) -> dict[str, dict[str, Any]]:
    """Fetch authoritative NCBI Taxonomy lineage (Domain/Phylum/Class) and genetic code tables."""
    cached: dict[str, dict[str, Any]] = {}
    if cache_path.is_file():
        cached = json.loads(cache_path.read_text(encoding="utf-8"))
    missing = sorted({str(t) for t in taxids if t > 0 and str(t) not in cached})
    if not missing:
        return cached

    session = make_http_session()
    for start in range(0, len(missing), 100):
        batch = missing[start : start + 100]
        url = (
            "https://eutils.ncbi.nlm.nih.gov/entrez/eutils/efetch.fcgi"
            f"?db=taxonomy&id={','.join(batch)}&retmode=xml"
        )
        resp = http_get_with_retry(session, url, timeout=45)
        if resp is not None:
            try:
                root = ET.fromstring(resp.content)
                for taxon in root.findall("Taxon"):
                    tid = (taxon.findtext("TaxId") or "").strip()
                    if not tid:
                        continue
                    sci_name = (taxon.findtext("ScientificName") or "").strip()
                    gc_id = int(taxon.findtext("GeneticCode/GCId") or "1")
                    mgc_id = int(taxon.findtext("MitoGeneticCode/MGCId") or "1")
                    ranks: dict[str, str] = {}
                    for lin_tax in taxon.findall("LineageEx/Taxon"):
                        rank = (lin_tax.findtext("Rank") or "").strip().lower()
                        name = (lin_tax.findtext("ScientificName") or "").strip()
                        if rank and name:
                            ranks[rank] = name
                    domain = (
                        ranks.get("domain")
                        or ranks.get("superkingdom")
                        or ranks.get("acellular root")
                        or "Unknown"
                    )
                    phylum = ranks.get("phylum") or ranks.get("clade") or "Unclassified"
                    tax_class = ranks.get("class") or ranks.get("order") or "Unclassified"
                    cached[tid] = {
                        "ncbi_taxid": int(tid),
                        "scientific_name": sci_name,
                        "tax_domain": domain,
                        "tax_phylum": phylum,
                        "tax_class": tax_class,
                        "genetic_code": gc_id,
                        "mito_genetic_code": mgc_id,
                    }
            except ET.ParseError:
                pass
        time.sleep(0.38)
    write_json_atomic(cache_path, cached)
    print(f"[NCBI-TAX] Cached {len(cached):,} taxa ({len(missing):,} newly queried)", flush=True)
    return cached


def extract_embl_cds_protein_ids(uniprot_entry: dict[str, Any]) -> list[str]:
    """Extract clean ENA/EMBL CDS protein_id accessions from a UniProtKB JSON entry."""
    good: list[str] = []
    secondary: list[str] = []
    for xref in uniprot_entry.get("uniProtKBCrossReferences") or []:
        if xref.get("database") != "EMBL":
            continue
        props = {p.get("key"): p.get("value") for p in (xref.get("properties") or [])}
        pid = str(props.get("ProteinId") or "").strip()
        status = str(props.get("Status") or "").strip()
        mol_type = str(props.get("MoleculeType") or "").strip()
        if not pid or pid == "-":
            continue
        if status in {"NOT_ANNOTATED_CDS", "ALT_FRAME"}:
            continue
        if status == "-":
            if mol_type in {"Genomic_DNA", "mRNA"}:
                good.append(pid)
            else:
                secondary.append(pid)
        else:
            secondary.append(pid)
    # Deduplicate while preserving priority order (up to 4 candidates per protein)
    seen: set[str] = set()
    ordered: list[str] = []
    for pid in good + secondary:
        if pid not in seen:
            seen.add(pid)
            ordered.append(pid)
    return ordered[:4]


def fetch_and_verify_cds_batch(
    targets: list[dict[str, Any]],
    cds_cache_path: Path,
) -> dict[str, dict[str, Any]]:
    """Fetch paired CDS DNA sequences from ENA (with NCBI fallback) and verify 100.0% translation."""
    cached: dict[str, dict[str, Any]] = {}
    if cds_cache_path.is_file():
        cached = json.loads(cds_cache_path.read_text(encoding="utf-8"))

    pending = [t for t in targets if t["uniprot_acc"] not in cached]
    if not pending:
        return cached

    session = make_http_session()

    # Pass 1: ENA batch FASTA using primary protein_id candidates (25 IDs/call)
    # Try candidate index 0, then 1, then 2 for unresolved proteins
    unresolved: dict[str, dict[str, Any]] = {t["uniprot_acc"]: t for t in pending}
    for cand_idx in range(3):
        pid_to_accs: dict[str, list[str]] = defaultdict(list)
        for acc, item in unresolved.items():
            pids = item["embl_protein_ids"]
            if cand_idx < len(pids):
                pid_to_accs[pids[cand_idx]].append(acc)
        if not pid_to_accs:
            break
        all_pids = sorted(pid_to_accs.keys())
        for start in range(0, len(all_pids), 25):
            batch_pids = all_pids[start : start + 25]
            url = f"https://www.ebi.ac.uk/ena/browser/api/fasta/{','.join(batch_pids)}"
            resp = http_get_with_retry(session, url, timeout=45, retries=4)
            if resp is not None and resp.text.strip().startswith(">"):
                fasta_map = parse_fasta_text(resp.text)
                norm_map: dict[str, str] = {}
                for hdr, seq in fasta_map.items():
                    norm_id = extract_ena_protein_id_from_header(hdr)
                    norm_map[norm_id] = seq
                    norm_map[norm_id.split(".")[0]] = seq
                for pid in batch_pids:
                    dna = norm_map.get(pid) or norm_map.get(pid.split(".")[0])
                    if not dna:
                        continue
                    for acc in list(pid_to_accs[pid]):
                        if acc not in unresolved:
                            continue
                        item = unresolved[acc]
                        prot_seq = item["protein_seq"]
                        gc_candidates = [item["genetic_code"]]
                        if item["mito_genetic_code"] not in gc_candidates and item["is_organelle"]:
                            gc_candidates.insert(0, item["mito_genetic_code"])
                        for tbl in gc_candidates:
                            ok, has_stop, gc_val = verify_cds_translation(dna, prot_seq, tbl)
                            if ok:
                                cached[acc] = {
                                    "cds_verified": True,
                                    "cds_dna": dna,
                                    "cds_accession": pid,
                                    "cds_source": "ENA",
                                    "genetic_code": tbl,
                                    "cds_has_stop": has_stop,
                                    "gc_content": round(gc_val, 4),
                                }
                                del unresolved[acc]
                                break
            time.sleep(0.15)
        write_json_atomic(cds_cache_path, cached)

    # Pass 2: NCBI efetch fasta_cds_na fallback for remaining unresolved proteins
    if unresolved:
        pid_to_accs = defaultdict(list)
        for acc, item in unresolved.items():
            for pid in item["embl_protein_ids"][:2]:
                pid_to_accs[pid].append(acc)
        all_pids = sorted(pid_to_accs.keys())
        for start in range(0, len(all_pids), 30):
            batch_pids = all_pids[start : start + 30]
            url = (
                "https://eutils.ncbi.nlm.nih.gov/entrez/eutils/efetch.fcgi"
                f"?db=protein&id={','.join(batch_pids)}&rettype=fasta_cds_na&retmode=text"
            )
            resp = http_get_with_retry(session, url, timeout=45, retries=4)
            if resp is not None and ">" in resp.text:
                # Parse headers with [protein_id=XXX] and optional [transl_table=N]
                cur_pid = ""
                cur_tbl: int | None = None
                chunks: list[str] = []

                def _flush_ncbi(p_id: str, tbl_hint: int | None, seq_chunks: list[str]) -> None:
                    if not p_id or not seq_chunks:
                        return
                    dna = "".join(seq_chunks).upper()
                    for acc in list(pid_to_accs.get(p_id, [])):
                        if acc not in unresolved:
                            continue
                        item = unresolved[acc]
                        tbls: list[int] = []
                        if tbl_hint is not None:
                            tbls.append(tbl_hint)
                        if item["genetic_code"] not in tbls:
                            tbls.append(item["genetic_code"])
                        for tbl in tbls:
                            ok, has_stop, gc_val = verify_cds_translation(
                                dna, item["protein_seq"], tbl
                            )
                            if ok:
                                cached[acc] = {
                                    "cds_verified": True,
                                    "cds_dna": dna,
                                    "cds_accession": p_id,
                                    "cds_source": "NCBI_efetch",
                                    "genetic_code": tbl,
                                    "cds_has_stop": has_stop,
                                    "gc_content": round(gc_val, 4),
                                }
                                del unresolved[acc]
                                break

                for line in resp.text.splitlines():
                    if line.startswith(">"):
                        _flush_ncbi(cur_pid, cur_tbl, chunks)
                        chunks = []
                        m_pid = re.search(r"\[protein_id=([^\]]+)\]", line)
                        m_tbl = re.search(r"\[transl_table=(\d+)\]", line)
                        cur_pid = m_pid.group(1).strip() if m_pid else ""
                        cur_tbl = int(m_tbl.group(1)) if m_tbl else None
                    else:
                        chunks.append(line.strip())
                _flush_ncbi(cur_pid, cur_tbl, chunks)
            time.sleep(0.38)

    # Mark remaining unresolved entries explicitly so reruns are cached cleanly
    for acc in unresolved:
        cached[acc] = {
            "cds_verified": False,
            "cds_dna": "",
            "cds_accession": "",
            "cds_source": "",
            "genetic_code": unresolved[acc]["genetic_code"],
            "cds_has_stop": False,
            "gc_content": None,
        }
    write_json_atomic(cds_cache_path, cached)
    n_ok = sum(1 for v in cached.values() if v.get("cds_verified"))
    print(f"[CDS] Cached {len(cached):,} proteins ({n_ok:,} strictly verified 100.0% exact match)", flush=True)
    return cached


def download_mmcifs_concurrent(
    pdb_ids: list[str],
    mmcif_dir: Path,
    *,
    max_workers: int = 6,
) -> dict[str, bool]:
    """Download experimental mmCIF (.cif.gz) files from RCSB PDB with polite concurrency."""
    mmcif_dir.mkdir(parents=True, exist_ok=True)
    unique_pdbs = sorted({p.upper() for p in pdb_ids if p})
    missing = [
        p for p in unique_pdbs if not ((mmcif_dir / f"{p}.cif.gz").is_file() and (mmcif_dir / f"{p}.cif.gz").stat().st_size > 0)
    ]
    status: dict[str, bool] = {p: True for p in unique_pdbs if p not in set(missing)}
    if not missing:
        print(f"[MMCIF] All {len(unique_pdbs):,} structures already cached.", flush=True)
        return status

    print(f"[MMCIF] Downloading {len(missing):,} mmCIF structures ({len(status):,} cached)...", flush=True)
    t0 = time.time()

    def _fetch_one(pdb_id: str) -> tuple[str, bool]:
        session = make_http_session()
        url = f"https://files.rcsb.org/download/{pdb_id}.cif.gz"
        resp = http_get_with_retry(session, url, timeout=45, retries=4)
        if resp is None or len(resp.content) < 200:
            return pdb_id, False
        dest = mmcif_dir / f"{pdb_id}.cif.gz"
        tmp = dest.with_suffix(dest.suffix + ".part")
        tmp.write_bytes(resp.content)
        tmp.replace(dest)
        return pdb_id, True

    done = 0
    with concurrent.futures.ThreadPoolExecutor(max_workers=max_workers) as pool:
        for pdb_id, ok in pool.map(_fetch_one, missing):
            status[pdb_id] = ok
            done += 1
            if done % 150 == 0 or done == len(missing):
                ok_cnt = sum(1 for v in status.values() if v)
                print(
                    f"        mmCIF progress: {done}/{len(missing)} ({ok_cnt}/{len(unique_pdbs)} ok, {time.time() - t0:.1f}s)",
                    flush=True,
                )
    return status


def discover_block_a_candidates(
    indexes: dict[str, Any],
    *,
    per_domain_pool: int = 380,
    seed: int = DEFAULT_SEED,
) -> list[dict[str, Any]]:
    """Select a taxonomically balanced, CATH-diverse Block A candidate pool from RCSB + SIFTS + CATH."""
    session = make_http_session()
    cath_by_pc = indexes["cath_by_pc"]
    full_pc_uniprot = indexes["full_pc_uniprot"]
    pc_taxid = indexes["pc_taxid"]

    rng = make_rng(seed)
    candidates: list[dict[str, Any]] = []
    seen_uniprots: set[str] = set()

    for dom_name, lineage_id, max_search, dom_pool in [
        ("Archaea", "2157", 5000, per_domain_pool),
        ("Bacteria", "2", 12000, per_domain_pool),
        ("Eukaryota", "2759", 22000, max(per_domain_pool, 540)),
    ]:
        q = {
            "type": "group",
            "logical_operator": "and",
            "nodes": [
                {
                    "type": "terminal",
                    "service": "text",
                    "parameters": {
                        "attribute": "rcsb_entity_source_organism.taxonomy_lineage.id",
                        "operator": "exact_match",
                        "value": lineage_id,
                    },
                },
                {
                    "type": "terminal",
                    "service": "text",
                    "parameters": {
                        "attribute": "entity_poly.rcsb_entity_polymer_type",
                        "operator": "exact_match",
                        "value": "Protein",
                    },
                },
                {
                    "type": "terminal",
                    "service": "text",
                    "parameters": {
                        "attribute": "entity_poly.rcsb_sample_sequence_length",
                        "operator": "range",
                        "value": {"from": 50, "to": 350, "include_lower": True, "include_upper": True},
                    },
                },
                {
                    "type": "terminal",
                    "service": "text",
                    "parameters": {
                        "attribute": "rcsb_entry_info.resolution_combined",
                        "operator": "less_or_equal",
                        "value": 2.5,
                    },
                },
            ],
        }
        pdb_order = rcsb_search_ids(session, q, return_type="entry", max_rows=max_search)
        pdb_rank = {p.lower(): rank for rank, p in enumerate(pdb_order)}

        # Collect best (pdb, chain) per UniProt accession in this domain
        best_by_acc: dict[str, dict[str, Any]] = {}
        for (pdb, ch), (acc, sb, se, approx_cov) in full_pc_uniprot.items():
            if pdb not in pdb_rank or acc in seen_uniprots:
                continue
            if approx_cov < 0.88 or sb > 15:
                continue
            caths = cath_by_pc.get((pdb, ch))
            if not caths:
                continue
            # Sort CATH domains deterministically
            caths_sorted = sorted(caths, key=lambda x: (x[1], x[0]))
            primary_dom, primary_cath = caths_sorted[0]
            all_h = sorted({c for _, c in caths_sorted})
            all_t = sorted({".".join(c.split(".")[:3]) for c in all_h})
            taxid = pc_taxid.get((pdb, ch), 0)
            # Prefer single-domain, high coverage, best resolution rank
            score_tuple = (
                0 if len(all_h) == 1 else 1,
                -round(approx_cov, 2),
                pdb_rank[pdb],
                pdb,
                ch,
            )
            prev = best_by_acc.get(acc)
            if prev is None or score_tuple < prev["_score"]:
                best_by_acc[acc] = {
                    "_score": score_tuple,
                    "block": "natural_triplets",
                    "expected_domain": dom_name,
                    "uniprot_acc": acc,
                    "pdb_id": pdb.upper(),
                    "chain_id": ch,
                    "cath_domain_id": primary_dom,
                    "cath_id": primary_cath,
                    "cath_all_h": all_h,
                    "cath_all_t": all_t,
                    "cath_domain_count": len(caths_sorted),
                    "sifts_taxid": taxid,
                    "approx_cov": round(approx_cov, 4),
                    "approx_len": se,
                }

        # Stratified round-robin selection across distinct CATH-H superfamilies & taxa
        by_cath_h: dict[str, list[dict[str, Any]]] = defaultdict(list)
        for rec in best_by_acc.values():
            by_cath_h[rec["cath_id"]].append(rec)
        # Sort each CATH-H bucket prioritizing diverse taxids & best structural score
        for h_id in by_cath_h:
            by_cath_h[h_id].sort(key=lambda r: (r["_score"], r["uniprot_acc"]))

        h_keys = sorted(by_cath_h.keys())
        order_idx = rng.permutation(len(h_keys))
        h_keys_shuffled = [h_keys[int(i)] for i in order_idx]

        picked: list[dict[str, Any]] = []
        tax_counts: dict[int, int] = defaultdict(int)
        # Round-robin rounds across CATH-H superfamilies (max 3 per superfamily per domain)
        for _round_idx in range(3):
            for h_id in h_keys_shuffled:
                if len(picked) >= dom_pool:
                    break
                bucket = by_cath_h[h_id]
                # Pick first unused entry favoring rarer taxid
                unused = [r for r in bucket if r["uniprot_acc"] not in seen_uniprots]
                if not unused:
                    continue
                unused.sort(key=lambda r: (tax_counts[r["sifts_taxid"]], r["_score"]))
                chosen = dict(unused[0])
                chosen.pop("_score", None)
                picked.append(chosen)
                seen_uniprots.add(chosen["uniprot_acc"])
                tax_counts[chosen["sifts_taxid"]] += 1
            if len(picked) >= dom_pool:
                break

        print(
            f"[BLOCK-A-POOL] {dom_name:10s}: {len(best_by_acc):,} eligible UniProts across "
            f"{len(by_cath_h):,} CATH-H -> selected {len(picked)} candidates "
            f"({len({r['cath_id'] for r in picked})} CATH-H, {len({r['sifts_taxid'] for r in picked})} taxa)",
            flush=True,
        )
        candidates.extend(picked)

    return candidates


def discover_block_b_candidates(
    indexes: dict[str, Any],
    *,
    max_per_ec_topo: int = 3,
    max_total_pool: int = 900,
) -> list[dict[str, Any]]:
    """Discover real convergent NISE enzyme candidates (same 4-digit EC, disjoint CATH-T)."""
    cath_by_pc = indexes["cath_by_pc"]
    full_pc_uniprot = indexes["full_pc_uniprot"]
    pc_taxid = indexes["pc_taxid"]
    pc_ecs = indexes["pc_ecs"]
    mcsa_by_pc = indexes["mcsa_by_pc"]
    mcsa_by_uniprot = indexes["mcsa_by_uniprot"]

    # Map ec4 -> cath_t_set -> uniprot_acc -> best (pdb, chain) record
    ec_t_acc_best: dict[str, dict[frozenset[str], dict[str, dict[str, Any]]]] = defaultdict(
        lambda: defaultdict(dict)
    )

    for (pdb, ch), (acc, sb, _se, approx_cov) in full_pc_uniprot.items():
        if sb > 25 or approx_cov < 0.82:
            continue
        caths = cath_by_pc.get((pdb, ch))
        if not caths:
            continue
        ecs = set(pc_ecs.get((pdb, ch), set()))
        mcsa_pc = mcsa_by_pc.get((pdb, ch))
        if mcsa_pc:
            ecs.update(mcsa_pc["ecs"])
        if not ecs:
            continue

        caths_sorted = sorted(caths, key=lambda x: (x[1], x[0]))
        primary_dom, primary_cath = caths_sorted[0]
        all_h = sorted({c for _, c in caths_sorted})
        all_t = sorted({".".join(c.split(".")[:3]) for c in all_h})
        t_frozen = frozenset(all_t)
        has_mcsa_pc = 1 if mcsa_pc else 0
        has_mcsa_u = 1 if acc in mcsa_by_uniprot else 0
        rank_key = (
            -has_mcsa_pc,
            -has_mcsa_u,
            0 if len(all_t) == 1 else 1,
            -round(approx_cov, 2),
            pdb,
            ch,
        )

        for ec in sorted(ecs):
            prev = ec_t_acc_best[ec][t_frozen].get(acc)
            if prev is None or rank_key < prev["_rank"]:
                ec_t_acc_best[ec][t_frozen][acc] = {
                    "_rank": rank_key,
                    "block": "convergent_nise",
                    "ec_number_candidate": ec,
                    "uniprot_acc": acc,
                    "pdb_id": pdb.upper(),
                    "chain_id": ch,
                    "cath_domain_id": primary_dom,
                    "cath_id": primary_cath,
                    "cath_all_h": all_h,
                    "cath_all_t": all_t,
                    "cath_domain_count": len(caths_sorted),
                    "sifts_taxid": pc_taxid.get((pdb, ch), 0),
                    "approx_cov": round(approx_cov, 4),
                    "has_mcsa_pc": bool(has_mcsa_pc),
                    "has_mcsa_uniprot": bool(has_mcsa_u),
                    "mcsa_ids": sorted(mcsa_pc["mcsa_ids"]) if mcsa_pc else sorted((mcsa_by_uniprot.get(acc) or {}).get("mcsa_ids", [])),
                    "mcsa_auth_resids": sorted(mcsa_pc["auth_resids"]) if mcsa_pc else [],
                }

    # Keep only 4-digit EC classes with >= 2 strictly disjoint CATH-T sets
    # Prioritize ECs with M-CSA hits and crisp single-topology folds
    ec_scored: list[tuple[int, int, str]] = []
    for ec, tmap in ec_t_acc_best.items():
        tsets = list(tmap.keys())
        has_disjoint = any(
            tsets[i].isdisjoint(tsets[j])
            for i in range(len(tsets))
            for j in range(i + 1, len(tsets))
        )
        if not has_disjoint:
            continue
        n_mcsa_topos = sum(
            1
            for acc_map in tmap.values()
            if any(r["has_mcsa_pc"] or r["has_mcsa_uniprot"] for r in acc_map.values())
        )
        ec_scored.append((-n_mcsa_topos, -len(tmap), ec))

    ec_scored.sort()

    # Select candidates across diverse ECs (breadth-first across ECs, max 6 topologies per EC)
    selected: list[dict[str, Any]] = []
    seen_acc: set[str] = set()
    for _neg_mcsa, _neg_nt, ec in ec_scored:
        if len(selected) >= max_total_pool:
            break
        tmap = ec_t_acc_best[ec]
        # Order topologies: M-CSA topologies first, then single-domain, then deterministic
        ordered_topos = sorted(
            tmap.keys(),
            key=lambda ts: (
                -int(any(r["has_mcsa_pc"] or r["has_mcsa_uniprot"] for r in tmap[ts].values())),
                len(ts),
                sorted(ts),
            ),
        )
        # Keep pairwise-disjoint topologies preferentially (up to 6 per EC)
        picked_topos: list[frozenset[str]] = []
        for ts in ordered_topos:
            if len(picked_topos) >= 6:
                break
            if all(ts.isdisjoint(prev_ts) for prev_ts in picked_topos):
                picked_topos.append(ts)
        if len(picked_topos) < 2:
            continue

        ec_rows: list[dict[str, Any]] = []
        for ts in picked_topos:
            acc_recs = sorted(tmap[ts].values(), key=lambda r: (r["_rank"], r["uniprot_acc"]))
            added_here = 0
            for rec in acc_recs:
                if rec["uniprot_acc"] in seen_acc:
                    continue
                item = dict(rec)
                item.pop("_rank", None)
                ec_rows.append(item)
                added_here += 1
                if added_here >= max_per_ec_topo:
                    break
        # Only add this EC if >= 2 disjoint topologies have at least 1 unused UniProt
        surviving_topos = {frozenset(r["cath_all_t"]) for r in ec_rows}
        if len(surviving_topos) >= 2:
            for item in ec_rows:
                seen_acc.add(item["uniprot_acc"])
                selected.append(item)

    print(
        f"[BLOCK-B-POOL] Selected {len(selected):,} NISE enzyme candidates across "
        f"{len({r['ec_number_candidate'] for r in selected})} 4-digit EC classes",
        flush=True,
    )
    return selected


def discover_block_c_candidates(
    indexes: dict[str, Any],
    gql_cache_path: Path,
) -> list[dict[str, Any]]:
    """Discover monomeric experimental de novo designed proteins with ZERO CATH/UniProt hits."""
    session = make_http_session()
    q = {
        "type": "group",
        "logical_operator": "and",
        "nodes": [
            {
                "type": "terminal",
                "service": "text",
                "parameters": {
                    "attribute": "entity_poly.rcsb_entity_polymer_type",
                    "operator": "exact_match",
                    "value": "Protein",
                },
            },
            {
                "type": "terminal",
                "service": "text",
                "parameters": {
                    "attribute": "entity_poly.rcsb_sample_sequence_length",
                    "operator": "range",
                    "value": {"from": 50, "to": 350, "include_lower": True, "include_upper": True},
                },
            },
            {
                "type": "terminal",
                "service": "text",
                "parameters": {
                    "attribute": "rcsb_entry_info.polymer_entity_count",
                    "operator": "equals",
                    "value": 1,
                },
            },
            {
                "type": "terminal",
                "service": "text",
                "parameters": {
                    "attribute": "rcsb_assembly_info.polymer_entity_instance_count",
                    "operator": "equals",
                    "value": 1,
                },
            },
            {
                "type": "terminal",
                "service": "text",
                "parameters": {
                    "attribute": "struct_keywords.pdbx_keywords",
                    "operator": "contains_phrase",
                    "value": "DE NOVO PROTEIN",
                },
            },
            {
                "type": "terminal",
                "service": "text",
                "parameters": {
                    "attribute": "rcsb_entry_info.resolution_combined",
                    "operator": "less_or_equal",
                    "value": 2.5,
                },
            },
        ],
    }
    pdb_ids = rcsb_search_ids(session, q, return_type="entry", max_rows=1000)
    gql_map = fetch_rcsb_graphql_entries(pdb_ids, gql_cache_path)

    all_cath_pdbs: set[str] = indexes["all_cath_pdbs"]
    sifts_uniprot_pdbs: set[str] = indexes["sifts_uniprot_pdbs"]

    candidates: list[dict[str, Any]] = []
    seen_seqs: set[str] = set()
    for pid in pdb_ids:
        pid_u = pid.upper()
        pid_l = pid.lower()
        # Strict ZERO CATH & ZERO SIFTS UniProt exclusion
        if pid_l in all_cath_pdbs or pid_l in sifts_uniprot_pdbs:
            continue
        ent = gql_map.get(pid_u) or {}
        if not ent:
            continue
        einfo = ent.get("rcsb_entry_info") or {}
        if (einfo.get("polymer_entity_count") or 0) != 1:
            continue
        res_list = einfo.get("resolution_combined") or []
        if not res_list or float(res_list[0]) > 2.5:
            continue
        assemblies = ent.get("assemblies") or []
        if assemblies:
            inst_cnt = ((assemblies[0].get("rcsb_assembly_info") or {}).get("polymer_entity_instance_count")) or 1
            if int(inst_cnt) != 1:
                continue

        title = str((ent.get("struct") or {}).get("title") or "").lower()
        kw_text = str((ent.get("struct_keywords") or {}).get("text") or "").lower()
        combined_text = f"{title} {kw_text}"
        if any(tok in combined_text for tok in NATURAL_SCAFFOLD_EXCLUDE_TOKENS):
            continue

        poly_ents = ent.get("polymer_entities") or []
        if len(poly_ents) != 1:
            continue
        pe = poly_ents[0]
        cids = pe.get("rcsb_polymer_entity_container_identifiers") or {}
        if cids.get("uniprot_ids"):
            continue
        orgs = pe.get("rcsb_entity_source_organism") or []
        taxids = [int(o["ncbi_taxonomy_id"]) for o in orgs if o.get("ncbi_taxonomy_id") is not None]
        if taxids and any(t != 32630 for t in taxids):
            continue

        raw_seq = str((pe.get("entity_poly") or {}).get("pdbx_seq_one_letter_code_can") or "")
        seq = "".join(raw_seq.split()).upper()
        if not is_standard_protein(seq, 50, 350):
            continue
        if seq in seen_seqs:
            continue
        seen_seqs.add(seq)
        auth_chains = cids.get("auth_asym_ids") or ["A"]
        candidates.append(
            {
                "block": "denovo_folds",
                "pdb_id": pid_u,
                "chain_id": str(auth_chains[0]),
                "protein_seq": seq,
                "resolution": round(float(res_list[0]), 3),
                "experimental_method": str(einfo.get("experimental_method") or ""),
                "title": str((ent.get("struct") or {}).get("title") or ""),
                "keywords": str((ent.get("struct_keywords") or {}).get("pdbx_keywords") or ""),
                "ncbi_taxid": 32630,
                "deposit_date": str((ent.get("rcsb_accession_info") or {}).get("deposit_date") or "")[:10],
            }
        )

    print(
        f"[BLOCK-C-POOL] RCSB search={len(pdb_ids)} -> {len(candidates)} strictly CATH-free, "
        "UniProt-free monomeric de novo candidates (<=2.5 A)",
        flush=True,
    )
    return candidates


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Deterministically fetch and cache real public data for BioKnow-Triplets v1."
    )
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED, help="Deterministic RNG seed.")
    parser.add_argument(
        "--block-a-pool-per-domain",
        type=int,
        default=380,
        help="Candidate UniProt pool size per taxonomic domain (Bacteria/Archaea/Eukaryota).",
    )
    parser.add_argument(
        "--block-b-pool",
        type=int,
        default=900,
        help="Maximum candidate NISE enzyme pool size before active-site filtering.",
    )
    parser.add_argument("--workers", type=int, default=6, help="Concurrent mmCIF download threads.")
    parser.add_argument("--force-indexes", action="store_true", help="Re-download flatfile indexes.")
    parser.add_argument(
        "--skip-mpnn",
        action="store_true",
        help="Skip downloading ProteinMPNN v_48_020 assets.",
    )
    args = parser.parse_args()

    t_start = time.time()
    repo_root = find_repo_root(Path(__file__).resolve())
    raw_dir = repo_root / "data" / "raw" / "foundation"
    cache_dir = repo_root / "data" / "cache" / "foundation"
    raw_idx_dir = raw_dir / "indexes"
    mmcif_dir = raw_dir / "mmcif"
    uniprot_dir = cache_dir / "uniprot"
    gql_cache = cache_dir / "rcsb_graphql.json"
    tax_cache = cache_dir / "ncbi_taxonomy.json"
    cds_cache = cache_dir / "cds_verified.json"
    candidates_cache = cache_dir / "fetched_candidates.json"

    # 1. Flatfile indexes (+ optional ProteinMPNN assets)
    idx_records = download_flatfiles(raw_idx_dir, force=args.force_indexes)
    mpnn_records: dict[str, dict[str, Any]] = {}
    if not args.skip_mpnn:
        mpnn_records = download_mpnn_assets(raw_dir / "mpnn")

    indexes = load_local_indexes(raw_idx_dir)

    # 2. Discover candidate pools for Blocks A, B, C
    block_a_pool = discover_block_a_candidates(
        indexes, per_domain_pool=args.block_a_pool_per_domain, seed=args.seed
    )
    block_b_pool = discover_block_b_candidates(indexes, max_total_pool=args.block_b_pool)
    block_c_pool = discover_block_c_candidates(indexes, gql_cache)

    # Ensure Block B candidates do not duplicate UniProt accessions already in Block A pool
    # (keep Block B priority for NISE ECs so convergent enzymes stay in Block B)
    block_b_accs = {r["uniprot_acc"] for r in block_b_pool}
    block_a_pool = [r for r in block_a_pool if r["uniprot_acc"] not in block_b_accs]

    # 3. Fetch UniProtKB JSON for Block A + Block B
    all_uniprot_accs = sorted(
        {r["uniprot_acc"] for r in block_a_pool} | {r["uniprot_acc"] for r in block_b_pool}
    )
    uniprot_map = fetch_uniprot_entries(all_uniprot_accs, uniprot_dir)

    # 4. Collect all NCBI TaxIDs and fetch authoritative ranks + genetic codes
    all_taxids: set[int] = set()
    for r in block_a_pool + block_b_pool:
        if r.get("sifts_taxid"):
            all_taxids.add(int(r["sifts_taxid"]))
        u_ent = uniprot_map.get(r["uniprot_acc"])
        if u_ent:
            org_tid = (u_ent.get("organism") or {}).get("taxonId")
            if org_tid:
                all_taxids.add(int(org_tid))
    tax_map = fetch_ncbi_taxonomy(sorted(all_taxids), tax_cache)

    # 5. Prepare CDS fetch targets for all valid standard-AA 50..350 UniProt entries
    cds_targets: list[dict[str, Any]] = []
    seen_cds_acc: set[str] = set()
    for r in block_a_pool + block_b_pool:
        acc = r["uniprot_acc"]
        if acc in seen_cds_acc:
            continue
        u_ent = uniprot_map.get(acc)
        if not u_ent:
            continue
        seq = str((u_ent.get("sequence") or {}).get("value") or "").strip().upper()
        if not is_standard_protein(seq, 50, 350):
            continue
        org_tid = int((u_ent.get("organism") or {}).get("taxonId") or r.get("sifts_taxid") or 0)
        tinfo = tax_map.get(str(org_tid)) or {}
        gc = int(tinfo.get("genetic_code") or (11 if r.get("expected_domain") in {"Bacteria", "Archaea"} else 1))
        mgc = int(tinfo.get("mito_genetic_code") or 1)
        organelles = [str(g.get("value", "")).lower() for g in (u_ent.get("geneLocations") or [])]
        is_org = any("mitochon" in o or "plastid" in o or "chloroplast" in o for o in organelles)
        pids = extract_embl_cds_protein_ids(u_ent)
        if not pids:
            continue
        seen_cds_acc.add(acc)
        cds_targets.append(
            {
                "uniprot_acc": acc,
                "protein_seq": seq,
                "genetic_code": gc,
                "mito_genetic_code": mgc,
                "is_organelle": is_org,
                "embl_protein_ids": pids,
            }
        )
    cds_map = fetch_and_verify_cds_batch(cds_targets, cds_cache)

    # 6. Pre-filter candidates before downloading mmCIFs:
    #    - Block A: require verified 100% CDS match
    #    - Block B: require >=1 active site (M-CSA or UniProt Active site) and 50..350 std AA
    block_a_ready: list[dict[str, Any]] = []
    for r in block_a_pool:
        acc = r["uniprot_acc"]
        u_ent = uniprot_map.get(acc)
        cds = cds_map.get(acc)
        if not u_ent or not cds or not cds.get("cds_verified"):
            continue
        seq = str((u_ent.get("sequence") or {}).get("value") or "").strip().upper()
        if not is_standard_protein(seq, 50, 350):
            continue
        block_a_ready.append(r)

    block_b_ready: list[dict[str, Any]] = []
    for r in block_b_pool:
        acc = r["uniprot_acc"]
        u_ent = uniprot_map.get(acc)
        if not u_ent:
            continue
        seq = str((u_ent.get("sequence") or {}).get("value") or "").strip().upper()
        if not is_standard_protein(seq, 50, 350):
            continue
        u_active = [
            f for f in (u_ent.get("features") or []) if f.get("type") == "Active site"
        ]
        if not u_active and not r.get("mcsa_auth_resids"):
            continue
        block_b_ready.append(r)

    # 7. Fetch RCSB GraphQL metadata for Block A + Block B PDBs (Block C already cached)
    ab_pdbs = sorted({r["pdb_id"] for r in block_a_ready + block_b_ready})
    gql_map = fetch_rcsb_graphql_entries(ab_pdbs, gql_cache)

    # Filter Block A to resolution <= 2.5 A and Block B to resolution <= 2.8 A (prefer <= 2.5 A in builder)
    def _get_res(pdb_id: str) -> float | None:
        ent = gql_map.get(pdb_id.upper()) or {}
        res_list = (ent.get("rcsb_entry_info") or {}).get("resolution_combined") or []
        return float(res_list[0]) if res_list else None

    block_a_final = [r for r in block_a_ready if (_get_res(r["pdb_id"]) or 99.0) <= 2.5]
    block_b_final = [r for r in block_b_ready if (_get_res(r["pdb_id"]) or 99.0) <= 2.8]

    # 8. Download experimental mmCIF files for all surviving candidates
    all_mmcif_pdbs = sorted(
        {r["pdb_id"] for r in block_a_final}
        | {r["pdb_id"] for r in block_b_final}
        | {r["pdb_id"] for r in block_c_pool}
    )
    mmcif_status = download_mmcifs_concurrent(all_mmcif_pdbs, mmcif_dir, max_workers=args.workers)

    elapsed_s = round(time.time() - t_start, 2)
    payload = {
        "fetched_at_utc": datetime.now(UTC).isoformat(),
        "seed": args.seed,
        "elapsed_seconds": elapsed_s,
        "flatfile_indexes": idx_records,
        "mpnn_assets": mpnn_records,
        "counts": {
            "block_a_cds_verified_res25": len(block_a_final),
            "block_b_active_site_res28": len(block_b_final),
            "block_c_denovo_res25": len(block_c_pool),
            "mmcif_downloaded_ok": sum(1 for v in mmcif_status.values() if v),
            "mmcif_requested": len(all_mmcif_pdbs),
        },
        "block_a_candidates": block_a_final,
        "block_b_candidates": block_b_final,
        "block_c_candidates": block_c_pool,
    }
    write_json_atomic(candidates_cache, payload)
    print(
        f"[DONE] Fetch completed in {elapsed_s:.1f}s -> {candidates_cache}\n"
        f"       Block A ready: {len(block_a_final)}, Block B ready: {len(block_b_final)}, "
        f"Block C ready: {len(block_c_pool)}, mmCIFs ok: {payload['counts']['mmcif_downloaded_ok']}/{len(all_mmcif_pdbs)}",
        flush=True,
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
