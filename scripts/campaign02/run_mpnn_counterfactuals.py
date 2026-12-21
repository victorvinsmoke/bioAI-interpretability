#!/usr/bin/env python3
"""Causal apo-vs-holo counterfactual scoring with LigandMPNN and ProteinMPNN on CPU.

Holds every protein's target-chain backbone coordinates (N, CA, C, O), wild-type sequence,
and target decoding orders EXACTLY FIXED (0.000 A diff) across four physical contexts:
  1. `apo`:           target chain only (no partner chains, no metals/cofactors/NA)
  2. `holo`:          target chain + biological-assembly partners + physiological ligands/metals/NA
  3. `oligomer_only`: target chain + biological-assembly partner polymer chains only
  4. `ligand_only`:   target chain + physiological metals/cofactors/NA only

Runs four models identically on CPU (via isolated `uv run --no-project` with CPU PyTorch):
  - `ligandmpnn`      (trained `ligandmpnn_v_32_010_25.pt`)
  - `proteinmpnn`     (trained `proteinmpnn_v_48_020.pt`)
  - `ligandmpnn_rand` (untrained random-weight LigandMPNN control)
  - `proteinmpnn_rand`(untrained random-weight ProteinMPNN control)

Outputs:
  - `data/processed/campaign02/mpnn_counterfactual_sites.csv.gz`
  - `data/processed/campaign02/mpnn_counterfactual_paired.csv.gz`
  - `data/processed/campaign02/mpnn_counterfactual_summary.json`
"""

from __future__ import annotations

import argparse
import gzip
import io
import json
import sys
import time
import warnings
import zipfile
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch
from Bio.PDB import MMCIFParser
from Bio.PDB.Polypeptide import is_aa
from Bio.SeqUtils import seq1
from scipy import stats

warnings.filterwarnings("ignore")

# Reuse Campaign 01 artifact exclusions and alignment helper cleanly
REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT))
sys.path.insert(0, str(REPO_ROOT / "data" / "raw" / "campaign02" / "mpnn"))

import types  # noqa: E402

# `data_utils.py` imports `prody` only for PDB parsing; we parse mmCIF via Biopython.
if "prody" not in sys.modules:
    _prody_stub = types.ModuleType("prody")
    _prody_stub.confProDy = lambda **kwargs: None  # type: ignore[attr-defined]
    sys.modules["prody"] = _prody_stub

from data_utils import element_list as MPNN_ELEMENTS  # noqa: E402
from data_utils import featurize, restype_str_to_int  # noqa: E402
from model_utils import ProteinMPNN  # noqa: E402

ELEMENT_DICT: dict[str, int] = {el.upper(): idx for idx, el in enumerate(MPNN_ELEMENTS, start=1)}
AA20 = "ACDEFGHIKLMNPQRSTVWY"
AA20_IDX = {aa: restype_str_to_int[aa] for aa in AA20}

PHYSIOLOGICAL_METALS: frozenset[str] = frozenset(
    {
        "ZN", "MG", "CA", "FE", "FE2", "MN", "CU", "CU1", "CO", "NI",
        "SF4", "FES", "F3S", "MO", "W", "V", "CD", "HG", "PT", "AU",
    }
)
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


def map_query_to_target(query_seq: str, target_seq: str) -> dict[int, int]:
    """Map 0-based index in query_seq -> 0-based index in target_seq for identical residues."""
    from Bio.Align import PairwiseAligner

    q = query_seq.upper()
    t = target_seq.upper()
    if q == t:
        return {i: i for i in range(len(q))}
    idx = t.find(q)
    if idx != -1:
        return {i: idx + i for i in range(len(q))}
    idx2 = q.find(t)
    if idx2 != -1:
        return {idx2 + i: i for i in range(len(t))}

    if len(q) > 2500 or len(t) > 2500:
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
            return {
                i: i + best_offset
                for i, ch in enumerate(q)
                if 0 <= i + best_offset < len(t) and t[i + best_offset] == ch
            }
        return {}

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
    aln = aligner.align(q, t)[0]
    q_blocks, t_blocks = aln.aligned
    mapping: dict[int, int] = {}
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


def rank_normal(values: np.ndarray) -> np.ndarray:
    arr = np.asarray(values, dtype=np.float64)
    out = np.full(arr.shape, np.nan, dtype=np.float64)
    mask = np.isfinite(arr)
    n = int(np.sum(mask))
    if n < 5:
        return out
    ranks = stats.rankdata(arr[mask], method="average")
    out[mask] = stats.norm.ppf(ranks / (n + 1.0))
    return out


def parse_single_mutant(mut: str) -> tuple[str, int, str] | None:
    if not isinstance(mut, str) or ":" in mut or len(mut) < 3:
        return None
    wt, mt, ps = mut[0].upper(), mut[-1].upper(), mut[1:-1]
    if wt not in AA20_IDX or mt not in AA20_IDX or not ps.isdigit():
        return None
    return wt, int(ps), mt


def load_models(seed: int) -> dict[str, tuple[ProteinMPNN, str, int]]:
    mpnn_dir = REPO_ROOT / "data" / "raw" / "campaign02" / "mpnn"
    device = torch.device("cpu")

    # 1. Trained LigandMPNN
    ck_lig = torch.load(mpnn_dir / "ligandmpnn_v_32_010_25.pt", map_location=device, weights_only=False)
    lig_k = int(ck_lig["num_edges"])
    lig_ctx = int(ck_lig["atom_context_num"])
    m_lig = ProteinMPNN(
        node_features=128,
        edge_features=128,
        hidden_dim=128,
        num_encoder_layers=3,
        num_decoder_layers=3,
        k_neighbors=lig_k,
        device=device,
        atom_context_num=lig_ctx,
        model_type="ligand_mpnn",
        ligand_mpnn_use_side_chain_context=False,
    )
    m_lig.load_state_dict(ck_lig["model_state_dict"])
    m_lig.eval()

    # 2. Trained ProteinMPNN
    ck_prot = torch.load(mpnn_dir / "proteinmpnn_v_48_020.pt", map_location=device, weights_only=False)
    prot_k = int(ck_prot["num_edges"])
    m_prot = ProteinMPNN(
        node_features=128,
        edge_features=128,
        hidden_dim=128,
        num_encoder_layers=3,
        num_decoder_layers=3,
        k_neighbors=prot_k,
        device=device,
        atom_context_num=1,
        model_type="protein_mpnn",
    )
    m_prot.load_state_dict(ck_prot["model_state_dict"])
    m_prot.eval()

    # 3. Untrained random-weight LigandMPNN (fresh init, deterministic seed)
    torch.manual_seed(seed + 901)
    m_lig_rand = ProteinMPNN(
        node_features=128,
        edge_features=128,
        hidden_dim=128,
        num_encoder_layers=3,
        num_decoder_layers=3,
        k_neighbors=lig_k,
        device=device,
        atom_context_num=lig_ctx,
        model_type="ligand_mpnn",
        ligand_mpnn_use_side_chain_context=False,
    )
    m_lig_rand.eval()

    # 4. Untrained random-weight ProteinMPNN (fresh init, deterministic seed)
    torch.manual_seed(seed + 902)
    m_prot_rand = ProteinMPNN(
        node_features=128,
        edge_features=128,
        hidden_dim=128,
        num_encoder_layers=3,
        num_decoder_layers=3,
        k_neighbors=prot_k,
        device=device,
        atom_context_num=1,
        model_type="protein_mpnn",
    )
    m_prot_rand.eval()

    return {
        "ligandmpnn": (m_lig, "ligand_mpnn", lig_ctx),
        "proteinmpnn": (m_prot, "protein_mpnn", 1),
        "ligandmpnn_rand": (m_lig_rand, "ligand_mpnn", lig_ctx),
        "proteinmpnn_rand": (m_prot_rand, "protein_mpnn", 1),
    }


def _extract_bb_chain(chain_obj: Any) -> dict[str, Any] | None:
    bb_coords: list[np.ndarray] = []
    res_seq: list[str] = []
    res_nums: list[int] = []
    for idx_r, res in enumerate(chain_obj):
        hetflag, resseq_id, _ = res.id
        if hetflag != " " or not is_aa(res, standard=True):
            continue
        if not all(atom in res for atom in ("N", "CA", "C", "O")):
            continue
        try:
            aa1 = seq1(res.get_resname().strip().upper())
        except Exception:
            aa1 = "X"
        if aa1 not in restype_str_to_int:
            aa1 = "X"
        coords = np.stack([res[a].get_coord() for a in ("N", "CA", "C", "O")], axis=0).astype(np.float32)
        bb_coords.append(coords)
        res_seq.append(aa1)
        res_nums.append(int(resseq_id[1]) if isinstance(resseq_id, tuple) else int(idx_r + 1))
    if not bb_coords:
        return None
    X = np.stack(bb_coords, axis=0)  # [L, 4, 3]
    S = np.array([restype_str_to_int[a] for a in res_seq], dtype=np.int32)
    return {
        "seq": "".join(res_seq),
        "X": X,
        "S": S,
        "R_idx": np.array(res_nums, dtype=np.int32),
        "CA": X[:, 1, :],
    }


def parse_assembly_for_mpnn(
    pdb_id: str,
    target_seq: str,
    pdb_cache_dir: Path,
    *,
    partner_dist_cutoff: float = 16.0,
    max_partner_res: int = 1200,
) -> dict[str, Any] | None:
    cif_path = pdb_cache_dir / f"{pdb_id}-assembly1.cif.gz"
    if not cif_path.is_file():
        return None
    raw = cif_path.read_bytes()
    if raw == b"SKIP_TOO_LARGE":
        return None
    try:
        with gzip.open(io.BytesIO(raw), "rt", encoding="utf-8", errors="ignore") as fh:
            structure = MMCIFParser(QUIET=True).get_structure(pdb_id, fh)
    except Exception:
        return None

    models = list(structure.get_models())
    if not models:
        return None

    chains: list[dict[str, Any]] = []
    lig_coords: list[np.ndarray] = []
    lig_elems: list[int] = []
    lig_is_metal: list[int] = []

    for m_idx, model in enumerate(models[:24]):
        for chain in model:
            ch = _extract_bb_chain(chain)
            if ch is not None:
                ch["key"] = f"m{m_idx}_{chain.id}"
                chains.append(ch)
            for res in chain:
                hetflag, _, _ = res.id
                resname = res.get_resname().strip().upper()
                is_na = hetflag == " " and resname in {"DA", "DT", "DG", "DC", "A", "U", "G", "C"}
                is_metal = hetflag != " " and resname in PHYSIOLOGICAL_METALS
                is_cofactor = (
                    hetflag != " "
                    and resname not in PHYSIOLOGICAL_METALS
                    and resname not in CRYSTALLIZATION_ARTIFACTS
                    and resname != "HOH"
                )
                if not (is_na or is_metal or is_cofactor):
                    continue
                for atom in res.get_atoms():
                    el = str(atom.element).strip().upper()
                    if not el:
                        name = atom.get_name().strip().upper()
                        el = name[0] if name and name[0] in ELEMENT_DICT else ""
                    if el in {"H", "D", ""}:
                        continue
                    z_el = ELEMENT_DICT.get(el, 0)
                    if z_el <= 1:
                        continue
                    lig_coords.append(atom.get_coord().astype(np.float32))
                    lig_elems.append(z_el)
                    lig_is_metal.append(1 if is_metal else 0)

    if not chains:
        return None

    L_t = len(target_seq)
    maps = [map_query_to_target(ch["seq"], target_seq) for ch in chains]
    matched = [i for i, mp in enumerate(maps) if len(mp) >= min(25, int(0.3 * L_t))]
    if not matched:
        return None

    best_idx = max(matched, key=lambda i: len(maps[i]))
    tgt = chains[best_idx]
    tgt_map = maps[best_idx]
    tgt_ca = tgt["CA"]

    # Gather partner residues within partner_dist_cutoff of target CA (capped for CPU speed)
    partner_chunks: list[dict[str, Any]] = []
    partner_candidates: list[tuple[float, int, int]] = []
    for c_idx, ch in enumerate(chains):
        if c_idx == best_idx:
            continue
        # Fast pairwise distance to target CA
        p_ca = ch["CA"]
        # Bounding box prefilter
        lo = tgt_ca.min(axis=0) - partner_dist_cutoff
        hi = tgt_ca.max(axis=0) + partner_dist_cutoff
        bbox_mask = np.all((p_ca >= lo) & (p_ca <= hi), axis=1)
        if not np.any(bbox_mask):
            continue
        idxs = np.where(bbox_mask)[0]
        sub_ca = p_ca[idxs]
        d2 = np.sum((sub_ca[:, None, :] - tgt_ca[None, :, :]) ** 2, axis=2)
        min_d = np.sqrt(np.min(d2, axis=1))
        for local_k, md in enumerate(min_d):
            if md <= partner_dist_cutoff:
                partner_candidates.append((float(md), c_idx, int(idxs[local_k])))

    partner_candidates.sort(key=lambda x: x[0])
    partner_candidates = partner_candidates[:max_partner_res]

    if partner_candidates:
        by_chain: dict[int, list[int]] = {}
        for _, c_idx, r_idx in partner_candidates:
            by_chain.setdefault(c_idx, []).append(r_idx)
        for new_cid, (c_idx, r_list) in enumerate(sorted(by_chain.items()), start=1):
            r_arr = np.array(sorted(r_list), dtype=np.int32)
            ch = chains[c_idx]
            partner_chunks.append(
                {
                    "X": ch["X"][r_arr],
                    "S": ch["S"][r_arr],
                    "R_idx": ch["R_idx"][r_arr] + 10000 * new_cid,
                    "chain_label": new_cid,
                }
            )

    if lig_coords:
        Y = np.stack(lig_coords, axis=0)
        Y_t = np.array(lig_elems, dtype=np.int32)
        Y_m = np.ones(len(lig_elems), dtype=np.int32)
        # Keep ligand atoms within 25 A of target CA for speed & cleanliness
        lo = tgt_ca.min(axis=0) - 25.0
        hi = tgt_ca.max(axis=0) + 25.0
        lmask = np.all((Y >= lo) & (Y <= hi), axis=1)
        Y = Y[lmask]
        Y_t = Y_t[lmask]
        Y_m = Y_m[lmask]
        metal_flag = np.array(lig_is_metal, dtype=np.int32)[lmask]
    else:
        Y = np.zeros((0, 3), dtype=np.float32)
        Y_t = np.zeros((0,), dtype=np.int32)
        Y_m = np.zeros((0,), dtype=np.int32)
        metal_flag = np.zeros((0,), dtype=np.int32)

    # Compute exact per-target-residue min distance to fed ligand & partner atoms
    n_t = tgt["X"].shape[0]
    min_lig_dist = np.full(L_t, np.nan, dtype=np.float32)
    min_olig_dist = np.full(L_t, np.nan, dtype=np.float32)
    if Y.shape[0] > 0:
        d_l = np.sqrt(np.min(np.sum((tgt_ca[:, None, :] - Y[None, :, :]) ** 2, axis=2), axis=1))
        for q_i, t_i in tgt_map.items():
            min_lig_dist[t_i] = float(d_l[q_i])
    if partner_chunks:
        p_all = np.concatenate([p["X"][:, 1, :] for p in partner_chunks], axis=0)
        d_o = np.sqrt(np.min(np.sum((tgt_ca[:, None, :] - p_all[None, :, :]) ** 2, axis=2), axis=1))
        for q_i, t_i in tgt_map.items():
            min_olig_dist[t_i] = float(d_o[q_i])

    return {
        "pdb_id": pdb_id,
        "tgt_X": tgt["X"],
        "tgt_S": tgt["S"],
        "tgt_R_idx": tgt["R_idx"],
        "tgt_map": tgt_map,
        "n_tgt_res": n_t,
        "partner_chunks": partner_chunks,
        "n_partner_res": int(sum(p["X"].shape[0] for p in partner_chunks)),
        "Y": Y,
        "Y_t": Y_t,
        "Y_m": Y_m,
        "has_partners": len(partner_chunks) > 0,
        "has_ligands": Y.shape[0] > 0,
        "has_metals": bool(np.any(metal_flag == 1)),
        "n_ligand_atoms": int(Y.shape[0]),
        "min_lig_dist": min_lig_dist,
        "min_olig_dist": min_olig_dist,
    }


def _build_condition_input(
    parsed: dict[str, Any],
    *,
    include_partners: bool,
    include_ligands: bool,
    randn_tgt: torch.Tensor,
    randn_partners: torch.Tensor | None,
) -> tuple[dict[str, torch.Tensor], torch.Tensor]:
    n_t = parsed["n_tgt_res"]
    X_list = [parsed["tgt_X"]]
    S_list = [parsed["tgt_S"]]
    R_list = [parsed["tgt_R_idx"]]
    cl_list = [np.zeros(n_t, dtype=np.int32)]
    cm_list = [np.ones(n_t, dtype=np.float32)]

    if include_partners and parsed["has_partners"]:
        for p in parsed["partner_chunks"]:
            n_p = p["X"].shape[0]
            X_list.append(p["X"])
            S_list.append(p["S"])
            R_list.append(p["R_idx"])
            cl_list.append(np.full(n_p, p["chain_label"], dtype=np.int32))
            cm_list.append(np.zeros(n_p, dtype=np.float32))
        assert randn_partners is not None
        randn_full = torch.cat([randn_tgt, randn_partners], dim=1)
    else:
        randn_full = randn_tgt

    X = np.concatenate(X_list, axis=0)
    S = np.concatenate(S_list, axis=0)
    R_idx = np.concatenate(R_list, axis=0)
    chain_labels = np.concatenate(cl_list, axis=0)
    chain_mask = np.concatenate(cm_list, axis=0)
    mask = np.ones(X.shape[0], dtype=np.int32)

    if include_ligands and parsed["has_ligands"]:
        Y = parsed["Y"]
        Y_t = parsed["Y_t"]
        Y_m = parsed["Y_m"]
    else:
        Y = np.zeros((1, 3), dtype=np.float32)
        Y_t = np.zeros((1,), dtype=np.int32)
        Y_m = np.zeros((1,), dtype=np.int32)

    inp = {
        "X": torch.tensor(X, dtype=torch.float32),
        "S": torch.tensor(S, dtype=torch.int32),
        "R_idx": torch.tensor(R_idx, dtype=torch.int32),
        "chain_labels": torch.tensor(chain_labels, dtype=torch.int32),
        "chain_mask": torch.tensor(chain_mask, dtype=torch.float32),
        "mask": torch.tensor(mask, dtype=torch.int32),
        "Y": torch.tensor(Y, dtype=torch.float32),
        "Y_t": torch.tensor(Y_t, dtype=torch.int32),
        "Y_m": torch.tensor(Y_m, dtype=torch.int32),
    }
    return inp, randn_full


@torch.no_grad()
def score_one_assembly(
    parsed: dict[str, Any],
    models: dict[str, tuple[ProteinMPNN, str, int]],
    target_len: int,
    *,
    seed: int,
    n_orders: int = 4,
) -> dict[str, np.ndarray]:
    """Return mapping `model__cond` -> [target_len, 20] ΔLL = logP(mut) - logP(wt) array."""
    n_t = parsed["n_tgt_res"]
    n_p = parsed["n_partner_res"]
    tgt_map = parsed["tgt_map"]
    tgt_S = parsed["tgt_S"]

    gen = torch.Generator(device="cpu")
    gen.manual_seed(int(seed))
    # Keep target-chain randn IDENTICAL across apo/holo/oligomer_only/ligand_only!
    randn_tgt = torch.randn((n_orders, n_t), generator=gen, dtype=torch.float32)
    randn_partners = (
        torch.randn((n_orders, n_p), generator=gen, dtype=torch.float32) if n_p > 0 else None
    )

    cond_specs = [
        ("apo", False, False),
        ("holo", True, True),
        ("oligomer_only", True, False),
        ("ligand_only", False, True),
    ]
    raw_inputs = {
        cname: _build_condition_input(
            parsed,
            include_partners=inc_p,
            include_ligands=inc_l,
            randn_tgt=randn_tgt,
            randn_partners=randn_partners,
        )
        for cname, inc_p, inc_l in cond_specs
    }

    results: dict[str, np.ndarray] = {}
    for mname, (model, mtype, ctx_num) in models.items():
        allowed_conds = (
            ("apo", "holo") if mname.endswith("_rand") else ("apo", "holo", "oligomer_only", "ligand_only")
        )
        for cname in allowed_conds:
            # Exact shortcut? NO! Actually execute ProteinMPNN ligand_only too so smoke check verifies diff < 1e-6!
            if cname == "oligomer_only" and not parsed["has_partners"]:
                results[f"{mname}__{cname}"] = results[f"{mname}__apo"].copy()
                continue
            if cname == "ligand_only" and not parsed["has_ligands"]:
                results[f"{mname}__{cname}"] = results[f"{mname}__apo"].copy()
                continue
            if cname == "holo" and not parsed["has_partners"] and not parsed["has_ligands"]:
                results[f"{mname}__{cname}"] = results[f"{mname}__apo"].copy()
                continue

            inp, randn_full = raw_inputs[cname]
            use_atom_ctx = bool(cname in {"holo", "ligand_only"} and parsed["has_ligands"])
            feat = featurize(
                inp,
                cutoff_for_score=8.0,
                use_atom_context=use_atom_ctx,
                number_of_ligand_atoms=ctx_num,
                model_type=mtype,
            )
            # Duplicate features along batch dimension to match n_orders (score() expects batch_size=n_orders)
            feat["batch_size"] = n_orders
            feat["randn"] = randn_full
            feat["symmetry_residues"] = [[]]
            feat["symmetry_weights"] = [[]]

            out = model.score(feat, use_sequence=True)
            # log_probs: [n_orders, L_total, 21] -> average over K decoding orders, keep target chain [0:n_t, :20]
            lp = out["log_probs"][:, :n_t, :20].mean(dim=0).numpy()  # [n_t, 20]

            tbl = np.full((target_len, 20), np.nan, dtype=np.float32)
            for q_i, t_i in tgt_map.items():
                wt_int = int(tgt_S[q_i])
                if 0 <= wt_int < 20:
                    tbl[t_i, :] = lp[q_i, :] - lp[q_i, wt_int]
            results[f"{mname}__{cname}"] = tbl

    return results


def main() -> int:
    parser = argparse.ArgumentParser(description="Run causal apo-vs-holo LigandMPNN/ProteinMPNN counterfactuals.")
    parser.add_argument("--seed", type=int, default=202604)
    parser.add_argument("--n-orders", type=int, default=4)
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--max-proteins", type=int, default=0, help="0 = all PDB-mapped proteins.")
    parser.add_argument("--only-pdbs", nargs="*", default=None, help="Optional PDB IDs for smoke testing.")
    args = parser.parse_args()

    torch.set_num_threads(max(1, args.threads))
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)

    proc_c1 = REPO_ROOT / "data" / "processed" / "campaign01"
    out_dir = REPO_ROOT / "data" / "processed" / "campaign02"
    out_dir.mkdir(parents=True, exist_ok=True)
    pdb_cache = REPO_ROOT / "data" / "cache" / "pdb"

    dms_ref = pd.read_csv(REPO_ROOT / "data" / "raw" / "proteingym_v1.3" / "DMS_substitutions.csv")
    cov_df = pd.read_csv(proc_c1 / "protein_annotation_coverage.csv")
    split_df = pd.read_csv(REPO_ROOT / "case_studies" / "campaign01_splits" / "proteingym_homology_split.csv")

    paired_uniprots = set(
        dms_ref[dms_ref["coarse_selection_type"].isin(["Expression", "Stability"])]["UniProt_ID"]
    ) & set(
        dms_ref[dms_ref["coarse_selection_type"].isin(["Activity", "Binding", "OrganismalFitness"])]["UniProt_ID"]
    )

    # Map each UniProt_ID to candidate PDB IDs from Campaign 01
    pdb_map: dict[str, list[str]] = {}
    for _, row in cov_df.iterrows():
        raw_p = str(row.get("pdb_ids_used", "") or "").strip()
        if not raw_p or raw_p.lower() == "nan":
            continue
        pdb_map[str(row["UniProt_ID"])] = [p.strip().upper() for p in raw_p.split(";") if p.strip()]

    seq_groups = (
        dms_ref.groupby(["UniProt_ID", "target_seq"], sort=True)["DMS_id"]
        .apply(list)
        .reset_index()
    )
    seq_groups = seq_groups[seq_groups["UniProt_ID"].isin(pdb_map.keys())].reset_index(drop=True)
    if args.only_pdbs:
        want = {p.upper() for p in args.only_pdbs}
        seq_groups = seq_groups[
            seq_groups["UniProt_ID"].apply(lambda u: any(p in want for p in pdb_map.get(u, [])))
        ].reset_index(drop=True)
    if args.max_proteins > 0:
        seq_groups = seq_groups.head(args.max_proteins).reset_index(drop=True)

    print("Loading LigandMPNN & ProteinMPNN (trained + random-weight controls)...", flush=True)
    models = load_models(args.seed)
    print(f"Scoring {len(seq_groups)} PDB-mapped unique protein sequences (K={args.n_orders} fixed decoding orders)...", flush=True)

    zip_path = REPO_ROOT / "data" / "raw" / "proteingym_v1.3" / "zero_shot_substitutions_scores.zip"
    split_by_id = split_df.set_index("DMS_id").to_dict("index")
    ref_by_id = dms_ref.set_index("DMS_id").to_dict("index")

    site_frames: list[pd.DataFrame] = []
    paired_frames: list[pd.DataFrame] = []
    assay_checks: list[dict[str, Any]] = []
    max_pmpnn_lig_diff = 0.0
    max_lmpnn_lig_near = []
    max_lmpnn_lig_distal = []
    t0 = time.time()

    with zipfile.ZipFile(zip_path, "r") as zf:
        members = {Path(n).stem: n for n in zf.namelist() if n.endswith(".csv")}
        for idx, row in seq_groups.iterrows():
            uid = str(row["UniProt_ID"])
            tseq = str(row["target_seq"])
            dms_ids: list[str] = list(row["DMS_id"])
            cands = pdb_map.get(uid, [])
            if args.only_pdbs:
                want = {p.upper() for p in args.only_pdbs}
                cands = [p for p in cands if p in want] + [p for p in cands if p not in want]

            # Choose the candidate assembly with richest physiological context
            parsed_cands = []
            for pid in cands:
                p = parse_assembly_for_mpnn(pid, tseq, pdb_cache)
                if p is not None:
                    score_rich = (
                        (2 if p["has_metals"] else 0)
                        + (2 if p["has_ligands"] else 0)
                        + (2 if p["has_partners"] else 0)
                        + len(p["tgt_map"]) / max(len(tseq), 1)
                    )
                    parsed_cands.append((score_rich, p))
            if not parsed_cands:
                continue
            parsed_cands.sort(key=lambda x: -x[0])
            parsed = parsed_cands[0][1]

            # Deterministic per-sequence seed independent of split
            seq_seed = args.seed + 31 * (idx + 1)
            t_start = time.time()
            score_tbls = score_one_assembly(parsed, models, len(tseq), seed=seq_seed, n_orders=args.n_orders)
            dt = time.time() - t_start

            # Sanity check: ProteinMPNN MUST be blind to ligand_only vs apo!
            if parsed["has_ligands"]:
                diff_p = np.nanmax(np.abs(score_tbls["proteinmpnn__ligand_only"] - score_tbls["proteinmpnn__apo"]))
                if np.isfinite(diff_p):
                    max_pmpnn_lig_diff = max(max_pmpnn_lig_diff, float(diff_p))
                diff_l = np.nanmean(
                    np.abs(score_tbls["ligandmpnn__ligand_only"] - score_tbls["ligandmpnn__apo"]), axis=1
                )
                ld = parsed["min_lig_dist"]
                near_m = np.isfinite(ld) & (ld <= 5.0) & np.isfinite(diff_l)
                dist_m = np.isfinite(ld) & (ld > 15.0) & np.isfinite(diff_l)
                if np.any(near_m):
                    max_lmpnn_lig_near.append(float(np.mean(diff_l[near_m])))
                if np.any(dist_m):
                    max_lmpnn_lig_distal.append(float(np.mean(diff_l[dist_m])))

            for dms_id in dms_ids:
                if dms_id not in members:
                    continue
                raw_b = zf.read(members[dms_id])
                df = pd.read_csv(io.BytesIO(raw_b), usecols=["mutant", "DMS_score"])
                parsed_muts = [parse_single_mutant(m) for m in df["mutant"]]
                valid = [p is not None for p in parsed_muts]
                df = df.loc[valid].reset_index(drop=True)
                pms = [p for p in parsed_muts if p is not None]
                if len(df) < 20:
                    continue

                pos1 = np.array([p[1] for p in pms], dtype=np.int32)
                mt_int = np.array([AA20_IDX[p[2]] for p in pms], dtype=np.int32)
                in_bounds = (pos1 >= 1) & (pos1 <= len(tseq))
                df = df.loc[in_bounds].reset_index(drop=True)
                pos1 = pos1[in_bounds]
                mt_int = mt_int[in_bounds]
                p_idx0 = pos1 - 1

                vdf = pd.DataFrame(
                    {
                        "mutant": df["mutant"].to_numpy(),
                        "pos1": pos1,
                        "z_dms": rank_normal(df["DMS_score"].to_numpy(dtype=np.float64)),
                    }
                )
                for key, tbl in score_tbls.items():
                    vals = tbl[p_idx0, mt_int].astype(np.float64)
                    vdf[f"ll_{key}"] = vals
                    vdf[f"z_{key}"] = rank_normal(vals)

                # Keep only mapped target-chain variants for site aggregation
                vdf = vdf[np.isfinite(vdf["ll_ligandmpnn__apo"]) & np.isfinite(vdf["z_dms"])].copy()
                if len(vdf) < 10:
                    continue

                # Spearman sanity check
                r_lig_apo = float(stats.spearmanr(vdf["ll_ligandmpnn__apo"], vdf["z_dms"]).statistic)
                r_lig_holo = float(stats.spearmanr(vdf["ll_ligandmpnn__holo"], vdf["z_dms"]).statistic)
                r_prot_apo = float(stats.spearmanr(vdf["ll_proteinmpnn__apo"], vdf["z_dms"]).statistic)
                r_prot_holo = float(stats.spearmanr(vdf["ll_proteinmpnn__holo"], vdf["z_dms"]).statistic)
                assay_checks.append(
                    {
                        "DMS_id": dms_id,
                        "UniProt_ID": uid,
                        "pdb_id": parsed["pdb_id"],
                        "n_variants_mapped": int(len(vdf)),
                        "has_partners": bool(parsed["has_partners"]),
                        "has_ligands": bool(parsed["has_ligands"]),
                        "has_metals": bool(parsed["has_metals"]),
                        "spearman_lig_apo": round(r_lig_apo, 4),
                        "spearman_lig_holo": round(r_lig_holo, 4),
                        "spearman_prot_apo": round(r_prot_apo, 4),
                        "spearman_prot_holo": round(r_prot_holo, 4),
                    }
                )

                # Exact counterfactual deltas per variant
                for mname in ("ligandmpnn", "proteinmpnn", "ligandmpnn_rand", "proteinmpnn_rand"):
                    vdf[f"err_{mname}_apo"] = np.abs(vdf[f"z_{mname}__apo"] - vdf["z_dms"])
                    vdf[f"err_{mname}_holo"] = np.abs(vdf[f"z_{mname}__holo"] - vdf["z_dms"])
                    vdf[f"dll_{mname}_holo_minus_apo"] = vdf[f"ll_{mname}__holo"] - vdf[f"ll_{mname}__apo"]
                    vdf[f"dz_{mname}_holo_minus_apo"] = vdf[f"z_{mname}__holo"] - vdf[f"z_{mname}__apo"]
                    vdf[f"derr_{mname}_apo_minus_holo"] = vdf[f"err_{mname}_apo"] - vdf[f"err_{mname}_holo"]
                for mname in ("ligandmpnn", "proteinmpnn"):
                    vdf[f"err_{mname}_olig"] = np.abs(vdf[f"z_{mname}__oligomer_only"] - vdf["z_dms"])
                    vdf[f"err_{mname}_lig"] = np.abs(vdf[f"z_{mname}__ligand_only"] - vdf["z_dms"])
                    vdf[f"dll_{mname}_olig_minus_apo"] = vdf[f"ll_{mname}__oligomer_only"] - vdf[f"ll_{mname}__apo"]
                    vdf[f"dll_{mname}_lig_minus_apo"] = vdf[f"ll_{mname}__ligand_only"] - vdf[f"ll_{mname}__apo"]
                    vdf[f"dz_{mname}_olig_minus_apo"] = vdf[f"z_{mname}__oligomer_only"] - vdf[f"z_{mname}__apo"]
                    vdf[f"dz_{mname}_lig_minus_apo"] = vdf[f"z_{mname}__ligand_only"] - vdf[f"z_{mname}__apo"]
                    vdf[f"derr_{mname}_apo_minus_olig"] = vdf[f"err_{mname}_apo"] - vdf[f"err_{mname}_olig"]
                    vdf[f"derr_{mname}_apo_minus_lig"] = vdf[f"err_{mname}_apo"] - vdf[f"err_{mname}_lig"]

                if uid in paired_uniprots:
                    pf = vdf.copy()
                    pf.insert(0, "DMS_id", dms_id)
                    pf.insert(1, "UniProt_ID", uid)
                    pf.insert(2, "pdb_id", parsed["pdb_id"])
                    pf.insert(3, "split", split_by_id[dms_id]["split"])
                    pf.insert(4, "homology_cluster", split_by_id[dms_id]["homology_cluster"])
                    pf.insert(5, "coarse_selection_type", ref_by_id[dms_id]["coarse_selection_type"])
                    paired_frames.append(pf)

                # Aggregate to position level (DMS_id, pos1)
                num_cols = [c for c in vdf.columns if c not in {"mutant", "pos1"}]
                sdf = vdf.groupby("pos1", sort=True)[num_cols].mean().reset_index()
                sdf["n_muts_cf"] = vdf.groupby("pos1", sort=True)["mutant"].count().to_numpy(dtype=np.int32)
                sdf["DMS_id"] = dms_id
                sdf["UniProt_ID"] = uid
                sdf["cf_pdb_id"] = parsed["pdb_id"]
                sdf["cf_has_partners"] = int(parsed["has_partners"])
                sdf["cf_has_ligands"] = int(parsed["has_ligands"])
                sdf["cf_has_metals"] = int(parsed["has_metals"])
                sdf["cf_min_lig_dist"] = parsed["min_lig_dist"][sdf["pos1"].to_numpy() - 1]
                sdf["cf_min_olig_dist"] = parsed["min_olig_dist"][sdf["pos1"].to_numpy() - 1]
                sdf["cf_min_context_dist"] = np.fmin(sdf["cf_min_lig_dist"], sdf["cf_min_olig_dist"])
                site_frames.append(sdf)

            if (idx + 1) % 10 == 0 or idx == 0 or (idx + 1) == len(seq_groups):
                elapsed = time.time() - t0
                print(
                    f"  [{idx + 1:3d}/{len(seq_groups)}] {uid:14s} pdb={parsed['pdb_id']} "
                    f"L={parsed['n_tgt_res']:4d} P={parsed['n_partner_res']:4d} lig={parsed['n_ligand_atoms']:4d} "
                    f"({dt:.1f}s; total={elapsed:.1f}s)",
                    flush=True,
                )

    summary = {
        "seed": args.seed,
        "n_orders": args.n_orders,
        "n_sequences_scored": int(len({a["UniProt_ID"] for a in assay_checks})),
        "n_assays_scored": int(len(assay_checks)),
        "mean_spearman_lig_apo": round(float(np.mean([a["spearman_lig_apo"] for a in assay_checks])), 4) if assay_checks else None,
        "mean_spearman_lig_holo": round(float(np.mean([a["spearman_lig_holo"] for a in assay_checks])), 4) if assay_checks else None,
        "mean_spearman_prot_apo": round(float(np.mean([a["spearman_prot_apo"] for a in assay_checks])), 4) if assay_checks else None,
        "mean_spearman_prot_holo": round(float(np.mean([a["spearman_prot_holo"] for a in assay_checks])), 4) if assay_checks else None,
        "max_proteinmpnn_ligand_only_minus_apo": round(max_pmpnn_lig_diff, 8),
        "mean_abs_ligandmpnn_lig_shift_le5A": round(float(np.mean(max_lmpnn_lig_near)), 4) if max_lmpnn_lig_near else None,
        "mean_abs_ligandmpnn_lig_shift_gt15A": round(float(np.mean(max_lmpnn_lig_distal)), 4) if max_lmpnn_lig_distal else None,
        "runtime_seconds": round(time.time() - t0, 1),
    }

    print("\n=== MPNN COUNTERFACTUAL SUMMARY ===")
    print(json.dumps(summary, indent=2), flush=True)

    # Save tables only on full run (not smoke test) unless requested
    if args.max_proteins == 0 and not args.only_pdbs:
        c1_sites = pd.read_csv(proc_c1 / "proteingym_site_table.csv.gz")
        cf_all = pd.concat(site_frames, ignore_index=True)
        merged = cf_all.merge(
            c1_sites.drop(columns=["UniProt_ID", "z_dms"]),
            on=["DMS_id", "pos1"],
            how="inner",
        )
        merged.to_csv(out_dir / "mpnn_counterfactual_sites.csv.gz", index=False, compression="gzip")
        summary["n_site_rows_merged"] = int(len(merged))
        if paired_frames:
            paired_all = pd.concat(paired_frames, ignore_index=True)
            paired_all.to_csv(out_dir / "mpnn_counterfactual_paired.csv.gz", index=False, compression="gzip")
            summary["n_paired_variant_rows"] = int(len(paired_all))
            summary["n_paired_proteins"] = int(paired_all["UniProt_ID"].nunique())
        (out_dir / "mpnn_counterfactual_summary.json").write_text(
            json.dumps(summary, indent=2, sort_keys=True) + "\n", encoding="utf-8"
        )
        (out_dir / "mpnn_assay_checks.csv").write_text(
            pd.DataFrame(assay_checks).to_csv(index=False), encoding="utf-8"
        )
    else:
        for a in assay_checks:
            print("  smoke:", a, flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
