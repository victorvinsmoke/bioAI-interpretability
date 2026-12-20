#!/usr/bin/env python3
"""Build per-residue biophysical annotations for all 217 ProteinGym v1.3 DMS assays.

Combines three orthogonal public real-data sources (zero fabrication):
  1. Monomer 3D geometry from `ProteinGym_AF2_structures.zip` (Biopython Shrake-Rupley RSA,
     pLDDT, Weighted Contact Number, 10 A contact count, buried-polar flag, C-alpha coords).
  2. Curated functional residue annotations from cached UniProtKB JSON entries mapped by
     explicit sequence alignment to each assay's `target_seq`.
  3. Experimental RCSB PDB biological assembly & holo ligand/metal annotations (via PDBe
     best_structures + RCSB GraphQL + biological assembly mmCIF files), filtering out
     standard crystallization buffers/solvents.
"""

from __future__ import annotations

import argparse
import concurrent.futures
import gzip
import io
import json
import sys
import time
import urllib.error
import urllib.request
import warnings
import zipfile
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from Bio.Align import PairwiseAligner
from Bio.PDB import MMCIFParser, PDBParser, ShrakeRupley
from Bio.PDB.Polypeptide import is_aa
from Bio.SeqUtils import seq1

from bioai_interp.protocol import find_repo_root

warnings.filterwarnings("ignore")

# Tien et al. (2013) PLoS ONE theoretical max ASA (Angstrom^2)
TIEN_MAX_ASA: dict[str, float] = {
    "A": 129.0, "R": 274.0, "N": 195.0, "D": 193.0, "C": 167.0,
    "Q": 225.0, "E": 223.0, "G": 104.0, "H": 224.0, "I": 197.0,
    "L": 201.0, "K": 236.0, "M": 224.0, "F": 240.0, "P": 159.0,
    "S": 155.0, "T": 172.0, "W": 285.0, "Y": 263.0, "V": 174.0,
}

POLAR_CHARGED_AA: frozenset[str] = frozenset("DEHKRNQSTYC")

# Unambiguous physiological divalent / transition metals and iron-sulfur clusters
PHYSIOLOGICAL_METALS: frozenset[str] = frozenset(
    {
        "ZN", "MG", "CA", "FE", "FE2", "MN", "CU", "CU1", "CO", "NI",
        "SF4", "FES", "F3S", "MO", "W", "V", "CD", "HG", "PT", "AU",
    }
)

# Common crystallization artifacts, precipitants, cryoprotectants, and buffer ions to EXCLUDE
CRYSTALLIZATION_ARTIFACTS: frozenset[str] = frozenset(
    {
        "HOH", "DOD", "WAT", "GOL", "EDO", "SO4", "PO4", "CL", "BR", "IOD", "F",
        "NA", "K", "CS", "RB", "LI", "NH4", "ACT", "ACY", "PEG", "PGE", "PG4",
        "1PE", "P6G", "P33", "2PE", "DMS", "DMSO", "MPD", "TRS", "EPE", "MES",
        "HEP", "CIT", "FLC", "FMT", "TAR", "TLA", "MLA", "UNX", "UNL", "ACE",
        "NH2", "NME", "BME", "DTT", "TCE", "SUC", "TRE", "GLC", "BGC", "BOG",
        "LDA", "DDM", "LMT", "C8E", "OLC", "OLA", "MYR", "PLM", "STE", "NO3",
        "SCN", "AZI", "CAC", "ARS", "MSE", "SEP", "TPO", "PTR", "CSO", "KCX",
        "PCA", "CSD", "CME", "OCS", "MLY", "M3L", "ALY", "HYP",
    }
)


def _make_aligner() -> PairwiseAligner:
    aligner = PairwiseAligner()
    aligner.mode = "global"
    aligner.match_score = 2.0
    aligner.mismatch_score = -1.0
    aligner.open_gap_score = -5.0
    aligner.extend_gap_score = -0.5
    aligner.open_left_gap_score = -0.1
    aligner.extend_left_gap_score = -0.05
    aligner.open_right_gap_score = -0.1
    aligner.extend_right_gap_score = -0.05
    return aligner


def map_query_to_target(query_seq: str, target_seq: str) -> dict[int, int]:
    """Map 0-based index in query_seq -> 0-based index in target_seq for identical residues."""
    q = query_seq.upper()
    t = target_seq.upper()
    if q == t:
        return {i: i for i in range(len(q))}
    # Fast exact substring check first
    idx = t.find(q)
    if idx != -1:
        return {i: idx + i for i in range(len(q))}
    idx2 = q.find(t)
    if idx2 != -1:
        return {idx2 + i: i for i in range(len(t))}

    if len(q) > 2500 or len(t) > 2500:
        # Guard against slow O(N*M) global alignment on huge polyproteins: align using exact 12-mer anchor
        k = 12
        t_pos = {t[i : i + k]: i for i in range(max(0, len(t) - k + 1))}
        best_offset = None
        best_hits = 0
        offset_counts: dict[int, int] = {}
        for i in range(max(0, len(q) - k + 1)):
            s = q[i : i + k]
            if s in t_pos:
                off = t_pos[s] - i
                offset_counts[off] = offset_counts.get(off, 0) + 1
                if offset_counts[off] > best_hits:
                    best_hits = offset_counts[off]
                    best_offset = off
        if best_offset is not None and best_hits >= 5:
            mapping: dict[int, int] = {}
            for i, ch in enumerate(q):
                j = i + best_offset
                if 0 <= j < len(t) and t[j] == ch:
                    mapping[i] = j
            return mapping
        return {}

    aligner = _make_aligner()
    aln = aligner.align(q, t)[0]
    q_blocks, t_blocks = aln.aligned
    mapping = {}
    matches = 0
    aligned_len = 0
    for (qs, qe), (ts, te) in zip(q_blocks, t_blocks, strict=False):
        length = min(qe - qs, te - ts)
        for d in range(length):
            aligned_len += 1
            if q[qs + d] == t[ts + d]:
                mapping[qs + d] = ts + d
                matches += 1
    if aligned_len == 0 or (matches / aligned_len) < 0.70:
        return {}
    return mapping


def _http_get_bytes(url: str, timeout: int = 25, retries: int = 3) -> bytes | None:
    req = urllib.request.Request(
        url,
        headers={"User-Agent": "bioAI-interpretability/0.1 (academic research)"},
    )
    for attempt in range(retries):
        try:
            with urllib.request.urlopen(req, timeout=timeout) as resp:
                return resp.read()
        except urllib.error.HTTPError as exc:
            if exc.code in {400, 404}:
                return None
            time.sleep(0.5 * (attempt + 1))
        except Exception:
            time.sleep(0.5 * (attempt + 1))
    return None


def _rcsb_graphql_metadata(pdb_ids: list[str], cache_file: Path) -> dict[str, dict[str, Any]]:
    if cache_file.is_file():
        cached = json.loads(cache_file.read_text(encoding="utf-8"))
        missing = [p for p in pdb_ids if p not in cached]
    else:
        cached = {}
        missing = list(pdb_ids)

    if not missing:
        return cached

    query = """
    query($ids: [String!]!) {
      entries(entry_ids: $ids) {
        rcsb_id
        rcsb_entry_info {
          resolution_combined
          polymer_entity_count
          nonpolymer_entity_count
          polymer_entity_count_DNA
          polymer_entity_count_RNA
          polymer_entity_count_protein
        }
        assemblies {
          rcsb_assembly_info {
            polymer_entity_instance_count
          }
        }
        nonpolymer_entities {
          pdbx_entity_nonpoly {
            comp_id
            name
          }
        }
      }
    }
    """
    for start in range(0, len(missing), 80):
        batch = missing[start : start + 80]
        payload = json.dumps({"query": query, "variables": {"ids": batch}}).encode("utf-8")
        req = urllib.request.Request(
            "https://data.rcsb.org/graphql",
            data=payload,
            headers={
                "Content-Type": "application/json",
                "User-Agent": "bioAI-interpretability/0.1",
            },
        )
        for attempt in range(3):
            try:
                with urllib.request.urlopen(req, timeout=30) as resp:
                    res = json.loads(resp.read().decode("utf-8"))
                for ent in (res.get("data") or {}).get("entries") or []:
                    if ent and ent.get("rcsb_id"):
                        cached[ent["rcsb_id"].upper()] = ent
                break
            except Exception:
                time.sleep(0.8 * (attempt + 1))
        for pid in batch:
            cached.setdefault(pid.upper(), {})

    cache_file.parent.mkdir(parents=True, exist_ok=True)
    cache_file.write_text(json.dumps(cached), encoding="utf-8")
    return cached


def _fetch_pdbe_best_structures(acc: str, cache_dir: Path) -> list[dict[str, Any]]:
    if not acc:
        return []
    cf = cache_dir / f"pdbe_{acc}.json"
    if cf.is_file():
        return json.loads(cf.read_text(encoding="utf-8"))
    raw = _http_get_bytes(f"https://www.ebi.ac.uk/pdbe/api/mappings/best_structures/{acc}")
    result: list[dict[str, Any]] = []
    if raw:
        try:
            parsed = json.loads(raw.decode("utf-8"))
            result = parsed.get(acc, [])[:15]
        except Exception:
            result = []
    cf.write_text(json.dumps(result), encoding="utf-8")
    return result


def _choose_representative_pdbs(
    entries: list[dict[str, Any]],
    rcsb_meta: dict[str, dict[str, Any]],
) -> list[str]:
    """Select up to 2 complementary experimental PDB structures per UniProt:
    (1) Best holo/ligand/metal structure (if any with good coverage),
    (2) Best oligomeric/complex assembly structure (if any with good coverage),
    falling back to highest-coverage high-resolution experimental structure."""
    if not entries:
        return []

    scored = []
    for e in entries:
        pid = str(e.get("pdb_id", "")).upper()
        cov = float(e.get("coverage", 0.0) or 0.0)
        res = float(e.get("resolution") or 4.5)
        if cov < 0.25 or not pid:
            continue
        meta = rcsb_meta.get(pid, {})
        if not meta:
            continue
        nonpoly = meta.get("nonpolymer_entities") or []
        comp_ids = {
            str((np_ent.get("pdbx_entity_nonpoly") or {}).get("comp_id", "")).upper()
            for np_ent in nonpoly
        }
        has_metal = bool(comp_ids & PHYSIOLOGICAL_METALS)
        has_cofactor = bool(comp_ids - CRYSTALLIZATION_ARTIFACTS - PHYSIOLOGICAL_METALS - {""})
        einfo = meta.get("rcsb_entry_info") or {}
        has_na = (einfo.get("polymer_entity_count_DNA") or 0) + (einfo.get("polymer_entity_count_RNA") or 0) > 0
        assemblies = meta.get("assemblies") or []
        asm_chains = 1
        if assemblies:
            asm_chains = int(((assemblies[0].get("rcsb_assembly_info") or {}).get("polymer_entity_instance_count")) or 1)
        is_oligomer = asm_chains > 1 or (einfo.get("polymer_entity_count") or 1) > 1
        scored.append(
            {
                "pid": pid,
                "cov": cov,
                "res": res,
                "has_metal": has_metal,
                "has_cofactor": has_cofactor or has_na,
                "is_oligomer": is_oligomer,
                "asm_chains": asm_chains,
            }
        )

    if not scored:
        return []

    chosen: list[str] = []
    # 1. Best holo + oligomer if available, else best holo
    holo_cands = [s for s in scored if s["has_metal"] or s["has_cofactor"]]
    if holo_cands:
        holo_cands.sort(key=lambda s: (-(1 if s["is_oligomer"] else 0), -(1 if s["has_metal"] else 0), -round(s["cov"], 1), s["res"]))
        chosen.append(holo_cands[0]["pid"])

    # 2. Best oligomeric/heterocomplex structure (if not already covered)
    olig_cands = [s for s in scored if s["is_oligomer"] and s["pid"] not in chosen]
    if olig_cands and (not chosen or not any(s["pid"] == chosen[0] and s["is_oligomer"] for s in scored)):
        olig_cands.sort(key=lambda s: (-round(s["cov"], 1), s["res"]))
        chosen.append(olig_cands[0]["pid"])

    # 3. Fallback to highest-coverage structure if none chosen yet
    if not chosen:
        scored.sort(key=lambda s: (-round(s["cov"], 1), s["res"]))
        chosen.append(scored[0]["pid"])

    return chosen[:2]


def _extract_pdb_assembly_contacts(
    pdb_id: str,
    target_seq: str,
    pdb_cache_dir: Path,
) -> dict[str, np.ndarray] | None:
    """Download RCSB biological assembly mmCIF and compute per-target-residue distances to:
      - physiological metals
      - biological non-buffer organic cofactors / ligands / nucleic acids
      - homomeric & heteromeric biological-assembly partner polymer chains
    """
    cif_path = pdb_cache_dir / f"{pdb_id}-assembly1.cif.gz"
    if not cif_path.is_file():
        data = _http_get_bytes(f"https://files.rcsb.org/download/{pdb_id}-assembly1.cif.gz", timeout=35)
        if not data:
            # Fallback to asymmetric unit mmCIF if assembly1 unavailable
            data = _http_get_bytes(f"https://files.rcsb.org/download/{pdb_id}.cif.gz", timeout=35)
        if not data:
            return None
        # Skip gigantic ribosome/viral capsid assemblies > 8 MB compressed to stay CPU-fast
        if len(data) > 8_000_000:
            cif_path.write_bytes(b"SKIP_TOO_LARGE")
            return None
        cif_path.write_bytes(data)

    raw_bytes = cif_path.read_bytes()
    if raw_bytes == b"SKIP_TOO_LARGE":
        return None

    try:
        with gzip.open(io.BytesIO(raw_bytes), "rt", encoding="utf-8", errors="ignore") as fh:
            parser = MMCIFParser(QUIET=True)
            structure = parser.get_structure(pdb_id, fh)
    except Exception:
        return None

    models = list(structure.get_models())
    if not models:
        return None

    # In RCSB biological assembly mmCIF, symmetry copies can be either separate chains
    # in model 0 OR multiple models! Handle BOTH cleanly!
    chain_records: list[dict[str, Any]] = []
    metal_coords_list: list[np.ndarray] = []
    cofactor_coords_list: list[np.ndarray] = []

    for m_idx, model in enumerate(models[:24]):  # Cap huge symmetric assemblies at 24 copies
        for chain in model:
            aa_residues = []
            aa_chars = []
            na_coords = []
            for res in chain:
                hetflag, _, _ = res.id
                resname = res.get_resname().strip().upper()
                if hetflag == " " and is_aa(res, standard=True):
                    coords = np.array([a.get_coord() for a in res.get_atoms() if a.element != "H"], dtype=np.float32)
                    if coords.size == 0:
                        continue
                    try:
                        aa1 = seq1(resname)
                    except Exception:
                        aa1 = "X"
                    aa_residues.append(coords)
                    aa_chars.append(aa1)
                elif hetflag == " " and resname in {"DA", "DT", "DG", "DC", "A", "U", "G", "C"}:
                    coords = np.array([a.get_coord() for a in res.get_atoms() if a.element != "H"], dtype=np.float32)
                    if coords.size > 0:
                        na_coords.append(coords)
                elif hetflag != " ":
                    if resname in PHYSIOLOGICAL_METALS:
                        coords = np.array([a.get_coord() for a in res.get_atoms() if a.element != "H"], dtype=np.float32)
                        if coords.size > 0:
                            metal_coords_list.append(coords)
                    elif resname not in CRYSTALLIZATION_ARTIFACTS and resname != "HOH":
                        coords = np.array([a.get_coord() for a in res.get_atoms() if a.element != "H"], dtype=np.float32)
                        if coords.size > 0:
                            cofactor_coords_list.append(coords)

            if aa_residues:
                chain_records.append(
                    {
                        "key": f"m{m_idx}_{chain.id}",
                        "seq": "".join(aa_chars),
                        "res_coords": aa_residues,
                        "all_coords": np.vstack(aa_residues),
                    }
                )
            if na_coords:
                cofactor_coords_list.append(np.vstack(na_coords))

    if not chain_records:
        return None

    # Find chains matching target_seq
    L = len(target_seq)
    mapped = np.zeros(L, dtype=np.int8)
    metal_dist = np.full(L, np.nan, dtype=np.float32)
    cofactor_dist = np.full(L, np.nan, dtype=np.float32)
    homo_dist = np.full(L, np.nan, dtype=np.float32)
    hetero_dist = np.full(L, np.nan, dtype=np.float32)

    metal_all = np.vstack(metal_coords_list) if metal_coords_list else None
    cofactor_all = np.vstack(cofactor_coords_list) if cofactor_coords_list else None

    # Identify which chains map to target_seq
    chain_maps: list[dict[int, int]] = [map_query_to_target(ch["seq"], target_seq) for ch in chain_records]
    matched_indices = [i for i, mp in enumerate(chain_maps) if len(mp) >= min(25, int(0.3 * L))]
    if not matched_indices:
        return None

    matched_set = set(matched_indices)
    # Use the best-mapped target chain (or up to 2 copies if asymmetric) to measure distances cleanly
    best_chain_idx = max(matched_indices, key=lambda i: len(chain_maps[i]))
    ch = chain_records[best_chain_idx]
    mp = chain_maps[best_chain_idx]

    homo_other = [chain_records[j]["all_coords"] for j in matched_indices if j != best_chain_idx]
    hetero_other = [chain_records[j]["all_coords"] for j in range(len(chain_records)) if j not in matched_set]
    homo_all = np.vstack(homo_other) if homo_other else None
    hetero_all = np.vstack(hetero_other) if hetero_other else None

    def _min_dist(res_atoms: np.ndarray, other_atoms: np.ndarray | None) -> float:
        if other_atoms is None or other_atoms.shape[0] == 0:
            return np.nan
        # Fast bounding-box prefilter (12 A margin)
        lo = res_atoms.min(axis=0) - 12.0
        hi = res_atoms.max(axis=0) + 12.0
        mask = np.all((other_atoms >= lo) & (other_atoms <= hi), axis=1)
        if not np.any(mask):
            return 99.0
        sub = other_atoms[mask]
        d2 = np.sum((res_atoms[:, None, :] - sub[None, :, :]) ** 2, axis=2)
        return float(np.sqrt(np.min(d2)))

    for q_idx, t_idx in mp.items():
        mapped[t_idx] = 1
        r_atoms = ch["res_coords"][q_idx]
        if metal_all is not None:
            metal_dist[t_idx] = _min_dist(r_atoms, metal_all)
        if cofactor_all is not None:
            cofactor_dist[t_idx] = _min_dist(r_atoms, cofactor_all)
        if homo_all is not None:
            homo_dist[t_idx] = _min_dist(r_atoms, homo_all)
        if hetero_all is not None:
            hetero_dist[t_idx] = _min_dist(r_atoms, hetero_all)

    return {
        "mapped": mapped,
        "metal_dist": metal_dist,
        "cofactor_dist": cofactor_dist,
        "homo_dist": homo_dist,
        "hetero_dist": hetero_dist,
    }


def compute_af2_geometry(pdb_text: str, target_seq: str) -> dict[str, np.ndarray]:
    """Compute per-residue Shrake-Rupley RSA, pLDDT, WCN, CN10, and CA coordinates."""
    L = len(target_seq)
    rsa = np.full(L, np.nan, dtype=np.float32)
    plddt = np.full(L, np.nan, dtype=np.float32)
    wcn = np.full(L, np.nan, dtype=np.float32)
    cn10 = np.full(L, np.nan, dtype=np.float32)
    ca_xyz = np.full((L, 3), np.nan, dtype=np.float32)

    parser = PDBParser(QUIET=True)
    structure = parser.get_structure("af2", io.StringIO(pdb_text))
    model = next(structure.get_models())
    sr = ShrakeRupley()
    sr.compute(model, level="R")

    residues = []
    aa_chars = []
    for chain in model:
        for res in chain:
            if res.id[0] == " " and is_aa(res, standard=True):
                try:
                    aa1 = seq1(res.get_resname())
                except Exception:
                    aa1 = "X"
                residues.append(res)
                aa_chars.append(aa1)

    if not residues:
        return {"rsa": rsa, "plddt": plddt, "wcn": wcn, "cn10": cn10, "ca_xyz": ca_xyz}

    pdb_seq = "".join(aa_chars)
    mp = map_query_to_target(pdb_seq, target_seq)

    # Extract CA coordinates for all PDB residues for WCN/CN10
    n_res = len(residues)
    all_ca = np.full((n_res, 3), np.nan, dtype=np.float64)
    for idx, res in enumerate(residues):
        if "CA" in res:
            all_ca[idx] = res["CA"].get_coord()
    valid_ca = ~np.isnan(all_ca[:, 0])
    dist_mat = np.full((n_res, n_res), np.inf, dtype=np.float64)
    if np.any(valid_ca):
        vcoords = all_ca[valid_ca]
        diff = vcoords[:, None, :] - vcoords[None, :, :]
        d = np.sqrt(np.sum(diff * diff, axis=2))
        np.fill_diagonal(d, np.inf)
        v_idx = np.where(valid_ca)[0]
        dist_mat[np.ix_(v_idx, v_idx)] = d

    for q_idx, t_idx in mp.items():
        res = residues[q_idx]
        aa1 = target_seq[t_idx]
        max_asa = TIEN_MAX_ASA.get(aa1, 180.0)
        sasa = float(getattr(res, "sasa", np.nan))
        rsa[t_idx] = float(np.clip(sasa / max_asa, 0.0, 1.0)) if np.isfinite(sasa) else np.nan
        if "CA" in res:
            plddt[t_idx] = float(res["CA"].get_bfactor())
            ca_xyz[t_idx] = res["CA"].get_coord()
        else:
            bf = [a.get_bfactor() for a in res.get_atoms()]
            plddt[t_idx] = float(np.mean(bf)) if bf else np.nan

        dists = dist_mat[q_idx]
        finite = np.isfinite(dists) & (dists > 0.1)
        if np.any(finite):
            wcn[t_idx] = float(np.sum(1.0 / (dists[finite] ** 2)))
            cn10[t_idx] = float(np.sum(dists[finite] <= 10.0))

    return {"rsa": rsa, "plddt": plddt, "wcn": wcn, "cn10": cn10, "ca_xyz": ca_xyz}


def extract_uniprot_residue_flags(entry: dict[str, Any] | None, target_seq: str) -> dict[str, np.ndarray]:
    L = len(target_seq)
    flags = {
        "uniprot_active_site": np.zeros(L, dtype=np.int8),
        "uniprot_metal_binding": np.zeros(L, dtype=np.int8),
        "uniprot_binding_site": np.zeros(L, dtype=np.int8),
        "uniprot_disulfide": np.zeros(L, dtype=np.int8),
        "uniprot_transmembrane": np.zeros(L, dtype=np.int8),
        "uniprot_ptm": np.zeros(L, dtype=np.int8),
        "uniprot_disordered": np.zeros(L, dtype=np.int8),
    }
    if not entry or entry.get("_not_found"):
        return flags

    u_seq = (entry.get("sequence") or {}).get("value", "")
    if not u_seq:
        return flags
    mp = map_query_to_target(u_seq, target_seq)
    if not mp:
        return flags

    for feat in entry.get("features", []):
        ftype = feat.get("type", "")
        loc = feat.get("location") or {}
        s_val = (loc.get("start") or {}).get("value")
        e_val = (loc.get("end") or {}).get("value")
        if s_val is None or e_val is None:
            continue
        start0, end0 = int(s_val) - 1, int(e_val) - 1

        target_keys: list[str] = []
        if ftype == "Active site":
            target_keys.append("uniprot_active_site")
        elif ftype == "Metal binding":
            target_keys.append("uniprot_metal_binding")
        elif ftype == "Binding site":
            target_keys.append("uniprot_binding_site")
            lig = str((feat.get("ligand") or {}).get("name", "")).lower()
            if any(tok in lig for tok in ("zn", "mg", "ca", "fe", "mn", "cu", "co", "ni", "metal", "cation", "heme")):
                target_keys.append("uniprot_metal_binding")
        elif ftype == "Disulfide bond":
            # Mark the two cysteine endpoints, not the entire spanning loop!
            for pos0 in (start0, end0):
                if pos0 in mp:
                    flags["uniprot_disulfide"][mp[pos0]] = 1
            continue
        elif ftype in {"Transmembrane", "Intramembrane"}:
            target_keys.append("uniprot_transmembrane")
        elif ftype in {"Modified residue", "Glycosylation", "Lipidation", "Cross-link"}:
            target_keys.append("uniprot_ptm")
        elif ftype == "Region" and "disorder" in str(feat.get("description", "")).lower():
            target_keys.append("uniprot_disordered")

        for k in target_keys:
            for pos0 in range(max(0, start0), min(len(u_seq), end0 + 1)):
                if pos0 in mp:
                    flags[k][mp[pos0]] = 1

    return flags


def main() -> int:
    parser = argparse.ArgumentParser(description="Build per-residue AF2 + UniProt + PDB holo/oligomer features.")
    parser.add_argument("--workers", type=int, default=8)
    args = parser.parse_args()

    repo_root = find_repo_root()
    dms_df = pd.read_csv(repo_root / "data" / "raw" / "proteingym_v1.3" / "DMS_substitutions.csv")
    split_df = pd.read_csv(repo_root / "case_studies" / "campaign01_splits" / "proteingym_homology_split.csv")
    uniprot_cache = repo_root / "data" / "cache" / "uniprot"
    pdbe_cache = repo_root / "data" / "cache" / "pdbe"
    pdb_cache = repo_root / "data" / "cache" / "pdb"
    pdbe_cache.mkdir(parents=True, exist_ok=True)
    pdb_cache.mkdir(parents=True, exist_ok=True)

    # 1. Fetch PDBe best structures for all unique primary accessions
    acc_map = (
        split_df[["UniProt_ID", "primary_accession"]]
        .drop_duplicates()
        .set_index("UniProt_ID")["primary_accession"]
        .fillna("")
        .to_dict()
    )
    unique_accs = sorted({a for a in acc_map.values() if a})
    print(f"[1/4] Fetching PDBe best_structures for {len(unique_accs)} UniProt accessions...", flush=True)
    pdbe_entries: dict[str, list[dict[str, Any]]] = {}
    with concurrent.futures.ThreadPoolExecutor(max_workers=args.workers) as ex:
        futs = {ex.submit(_fetch_pdbe_best_structures, acc, pdbe_cache): acc for acc in unique_accs}
        for fut in concurrent.futures.as_completed(futs):
            pdbe_entries[futs[fut]] = fut.result()

    all_pdb_ids = sorted({str(e.get("pdb_id", "")).upper() for ents in pdbe_entries.values() for e in ents if e.get("pdb_id")})
    print(f"[2/4] Querying RCSB GraphQL metadata for {len(all_pdb_ids)} candidate PDB entries...", flush=True)
    rcsb_meta = _rcsb_graphql_metadata(all_pdb_ids, pdbe_cache / "rcsb_graphql_meta.json")

    chosen_pdbs_by_acc = {
        acc: _choose_representative_pdbs(pdbe_entries.get(acc, []), rcsb_meta)
        for acc in unique_accs
    }
    n_with_pdb = sum(1 for v in chosen_pdbs_by_acc.values() if v)
    print(f"      Selected representative experimental PDBs for {n_with_pdb}/{len(unique_accs)} UniProt accessions.", flush=True)

    # 2. Index AF2 PDBs inside ProteinGym_AF2_structures.zip
    af2_zip_path = repo_root / "data" / "raw" / "proteingym_v1.3" / "ProteinGym_AF2_structures.zip"
    af2_members: dict[str, str] = {}
    with zipfile.ZipFile(af2_zip_path, "r") as zf:
        for name in zf.namelist():
            if name.endswith(".pdb"):
                af2_members[Path(name).name] = name

    print(f"[3/4] Computing AF2 geometry + UniProt features + PDB holo/oligomer contacts for {len(dms_df)} assays...", flush=True)

    # Cache PDB contacts per (UniProt_ID, target_seq) to avoid duplicate work across assays of same protein
    unique_seq_keys = (
        dms_df[["UniProt_ID", "target_seq", "pdb_file"]]
        .drop_duplicates()
        .reset_index(drop=True)
    )
    print(f"      Unique (UniProt_ID, target_seq, pdb_file) combinations: {len(unique_seq_keys)}", flush=True)

    # Read needed AF2 PDB texts into memory (19 MB zip -> tiny)
    af2_texts: dict[str, str] = {}
    with zipfile.ZipFile(af2_zip_path, "r") as zf:
        for pdb_file in unique_seq_keys["pdb_file"].dropna().unique():
            # pdb_file can contain pipe-separated multiple chunks for very long proteins (e.g. BRCA2)
            parts = [p.strip() for p in str(pdb_file).split("|") if p.strip()]
            for p in parts:
                if p in af2_members and p not in af2_texts:
                    af2_texts[p] = zf.read(af2_members[p]).decode("utf-8", errors="ignore")

    def _process_one_protein(row_dict: dict[str, Any]) -> tuple[tuple[str, str, str], pd.DataFrame, dict[str, Any]]:
        uid = row_dict["UniProt_ID"]
        tseq = row_dict["target_seq"]
        pdb_file = str(row_dict["pdb_file"])
        L = len(tseq)

        # AF2 monomer geometry (merge chunks if pipe-separated)
        rsa = np.full(L, np.nan, dtype=np.float32)
        plddt = np.full(L, np.nan, dtype=np.float32)
        wcn = np.full(L, np.nan, dtype=np.float32)
        cn10 = np.full(L, np.nan, dtype=np.float32)
        ca_xyz = np.full((L, 3), np.nan, dtype=np.float32)

        for p in [x.strip() for x in pdb_file.split("|") if x.strip()]:
            txt = af2_texts.get(p)
            if not txt:
                continue
            g = compute_af2_geometry(txt, tseq)
            fill_mask = np.isnan(rsa) & ~np.isnan(g["rsa"])
            rsa[fill_mask] = g["rsa"][fill_mask]
            plddt[fill_mask] = g["plddt"][fill_mask]
            wcn[fill_mask] = g["wcn"][fill_mask]
            cn10[fill_mask] = g["cn10"][fill_mask]
            ca_xyz[fill_mask] = g["ca_xyz"][fill_mask]

        # UniProt functional features
        u_json_path = uniprot_cache / f"{uid}.json"
        u_entry = json.loads(u_json_path.read_text(encoding="utf-8")) if u_json_path.is_file() else None
        u_flags = extract_uniprot_residue_flags(u_entry, tseq)

        # Experimental PDB holo + biological assembly contacts (take min distance across up to 2 chosen PDBs)
        acc = acc_map.get(uid, "")
        pdb_ids = chosen_pdbs_by_acc.get(acc, [])
        pdb_mapped = np.zeros(L, dtype=np.int8)
        metal_dist = np.full(L, np.nan, dtype=np.float32)
        cofactor_dist = np.full(L, np.nan, dtype=np.float32)
        homo_dist = np.full(L, np.nan, dtype=np.float32)
        hetero_dist = np.full(L, np.nan, dtype=np.float32)
        used_pdbs: list[str] = []

        for pid in pdb_ids:
            c = _extract_pdb_assembly_contacts(pid, tseq, pdb_cache)
            if c is None:
                continue
            used_pdbs.append(pid)
            pdb_mapped = np.maximum(pdb_mapped, c["mapped"])
            for arr, new_arr in (
                (metal_dist, c["metal_dist"]),
                (cofactor_dist, c["cofactor_dist"]),
                (homo_dist, c["homo_dist"]),
                (hetero_dist, c["hetero_dist"]),
            ):
                both = ~np.isnan(arr) & ~np.isnan(new_arr)
                only_new = np.isnan(arr) & ~np.isnan(new_arr)
                arr[both] = np.minimum(arr[both], new_arr[both])
                arr[only_new] = new_arr[only_new]

        pdb_metal_shell = ((~np.isnan(metal_dist)) & (metal_dist <= 5.0)).astype(np.int8)
        pdb_cofactor_shell = ((~np.isnan(cofactor_dist)) & (cofactor_dist <= 5.0)).astype(np.int8)
        pdb_homo_interface = ((~np.isnan(homo_dist)) & (homo_dist <= 5.0)).astype(np.int8)
        pdb_hetero_interface = ((~np.isnan(hetero_dist)) & (hetero_dist <= 5.0)).astype(np.int8)
        pdb_oligomer_interface = np.maximum(pdb_homo_interface, pdb_hetero_interface)

        # Continuous 3D distance in AF2 monomer to nearest annotated functional site (active/metal/cofactor/binding)
        func_mask = (
            (u_flags["uniprot_active_site"] == 1)
            | (u_flags["uniprot_metal_binding"] == 1)
            | (u_flags["uniprot_binding_site"] == 1)
            | (pdb_metal_shell == 1)
            | (pdb_cofactor_shell == 1)
        )
        dist_to_func = np.full(L, np.nan, dtype=np.float32)
        valid_ca = ~np.isnan(ca_xyz[:, 0])
        func_ca = func_mask & valid_ca
        if np.any(func_ca) and np.any(valid_ca):
            f_coords = ca_xyz[func_ca]
            v_idx = np.where(valid_ca)[0]
            v_coords = ca_xyz[v_idx]
            d = np.sqrt(np.sum((v_coords[:, None, :] - f_coords[None, :, :]) ** 2, axis=2))
            dist_to_func[v_idx] = np.min(d, axis=1).astype(np.float32)

        wt_list = list(tseq)
        buried_polar = np.array(
            [1 if (np.isfinite(rsa[i]) and rsa[i] < 0.15 and wt_list[i] in POLAR_CHARGED_AA) else 0 for i in range(L)],
            dtype=np.int8,
        )

        res_df = pd.DataFrame(
            {
                "pos1": np.arange(1, L + 1, dtype=np.int32),
                "wt_aa": wt_list,
                "af2_rsa": np.round(rsa, 4),
                "af2_plddt": np.round(plddt, 2),
                "af2_wcn": np.round(wcn, 4),
                "af2_cn10": cn10,
                "af2_ca_x": np.round(ca_xyz[:, 0], 3),
                "af2_ca_y": np.round(ca_xyz[:, 1], 3),
                "af2_ca_z": np.round(ca_xyz[:, 2], 3),
                "af2_is_idr": ((~np.isnan(plddt)) & (plddt < 70.0)).astype(np.int8),
                "af2_is_buried_polar": buried_polar,
                "uniprot_active_site": u_flags["uniprot_active_site"],
                "uniprot_metal_binding": u_flags["uniprot_metal_binding"],
                "uniprot_binding_site": u_flags["uniprot_binding_site"],
                "uniprot_disulfide": u_flags["uniprot_disulfide"],
                "uniprot_transmembrane": u_flags["uniprot_transmembrane"],
                "uniprot_ptm": u_flags["uniprot_ptm"],
                "uniprot_disordered": u_flags["uniprot_disordered"],
                "pdb_mapped": pdb_mapped,
                "pdb_metal_dist": np.round(metal_dist, 3),
                "pdb_cofactor_dist": np.round(cofactor_dist, 3),
                "pdb_homo_dist": np.round(homo_dist, 3),
                "pdb_hetero_dist": np.round(hetero_dist, 3),
                "pdb_metal_shell": pdb_metal_shell,
                "pdb_cofactor_shell": pdb_cofactor_shell,
                "pdb_homo_interface": pdb_homo_interface,
                "pdb_hetero_interface": pdb_hetero_interface,
                "pdb_oligomer_interface": pdb_oligomer_interface,
                "af2_dist_to_func_site": np.round(dist_to_func, 3),
            }
        )
        cov_info = {
            "UniProt_ID": uid,
            "primary_accession": acc,
            "seq_len": L,
            "af2_coverage": float(np.mean(~np.isnan(rsa))),
            "pdb_ids_used": ";".join(used_pdbs),
            "pdb_coverage": float(np.mean(pdb_mapped)),
            "n_metal_shell": int(pdb_metal_shell.sum()),
            "n_cofactor_shell": int(pdb_cofactor_shell.sum()),
            "n_homo_interface": int(pdb_homo_interface.sum()),
            "n_hetero_interface": int(pdb_hetero_interface.sum()),
            "n_uniprot_active": int(u_flags["uniprot_active_site"].sum()),
            "n_uniprot_metal": int(u_flags["uniprot_metal_binding"].sum()),
            "n_idr_residues": int(((~np.isnan(plddt)) & (plddt < 70.0)).sum()),
        }
        return (uid, tseq, pdb_file), res_df, cov_info

    results_map: dict[tuple[str, str, str], pd.DataFrame] = {}
    cov_rows: list[dict[str, Any]] = []

    row_dicts = unique_seq_keys.to_dict("records")
    with concurrent.futures.ThreadPoolExecutor(max_workers=args.workers) as ex:
        futs = [ex.submit(_process_one_protein, rd) for rd in row_dicts]
        for idx, fut in enumerate(concurrent.futures.as_completed(futs), start=1):
            key, res_df, cov_info = fut.result()
            results_map[key] = res_df
            cov_rows.append(cov_info)
            if idx % 30 == 0 or idx == len(row_dicts):
                print(f"      Processed {idx}/{len(row_dicts)} unique protein sequences", flush=True)

    # Expand to all 217 DMS_id rows cleanly
    all_frames = []
    for _, row in dms_df.iterrows():
        key = (row["UniProt_ID"], row["target_seq"], str(row["pdb_file"]))
        df_sub = results_map[key].copy()
        df_sub.insert(0, "DMS_id", row["DMS_id"])
        df_sub.insert(1, "UniProt_ID", row["UniProt_ID"])
        all_frames.append(df_sub)

    full_df = pd.concat(all_frames, ignore_index=True)
    out_dir = repo_root / "data" / "processed" / "campaign01"
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / "proteingym_residue_features.csv.gz"
    full_df.to_csv(out_path, index=False, compression="gzip")

    cov_df = pd.DataFrame(cov_rows).sort_values("UniProt_ID")
    cov_df.to_csv(out_dir / "protein_annotation_coverage.csv", index=False)

    print(f"\n[4/4] Saved {len(full_df):,} residue rows to {out_path}")
    print("Annotation coverage summary across unique protein sequences:")
    print(f"  AF2 geometry coverage > 50%:    {(cov_df['af2_coverage'] > 0.5).sum()}/{len(cov_df)}")
    print(f"  Experimental PDB mapped > 0%:   {(cov_df['pdb_coverage'] > 0).sum()}/{len(cov_df)}")
    print(f"  Proteins with PDB metal shell:  {(cov_df['n_metal_shell'] > 0).sum()}")
    print(f"  Proteins with PDB cofactor:     {(cov_df['n_cofactor_shell'] > 0).sum()}")
    print(f"  Proteins with PDB homo interf:  {(cov_df['n_homo_interface'] > 0).sum()}")
    print(f"  Proteins with PDB hetero interf:{(cov_df['n_hetero_interface'] > 0).sum()}")
    print(f"  Proteins with UniProt active:   {(cov_df['n_uniprot_active'] > 0).sum()}")
    print(f"  Proteins with IDR (pLDDT<70):   {(cov_df['n_idr_residues'] > 0).sum()}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
