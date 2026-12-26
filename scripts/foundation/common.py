"""Shared deterministic utilities for BioKnow-Triplets v1 data curation and verification."""

from __future__ import annotations

import gzip
import hashlib
import io
import json
import math
import time
from pathlib import Path
from typing import TYPE_CHECKING, Any

import numpy as np
from scipy.spatial import cKDTree

if TYPE_CHECKING:
    import requests
    from Bio.Align import PairwiseAligner

DEFAULT_SEED: int = 42
MAX_MANIFEST_TOTAL_BYTES: int = 3 * 1024 * 1024  # 3 MiB hard cap for Git-tracked manifests

AA20: str = "ACDEFGHIKLMNPQRSTVWY"
AA20_SET: frozenset[str] = frozenset(AA20)
DNA4_SET: frozenset[str] = frozenset("ACGT")

# Tien et al. (2013) PLoS ONE theoretical maximum ASA (Angstrom^2)
TIEN_MAX_ASA: dict[str, float] = {
    "A": 129.0, "R": 274.0, "N": 195.0, "D": 193.0, "C": 167.0,
    "Q": 225.0, "E": 223.0, "G": 104.0, "H": 224.0, "I": 197.0,
    "L": 201.0, "K": 236.0, "M": 224.0, "F": 240.0, "P": 159.0,
    "S": 155.0, "T": 172.0, "W": 285.0, "Y": 263.0, "V": 174.0,
}

# Kyte & Doolittle (1982) hydropathy scale
KYTE_DOOLITTLE: dict[str, float] = {
    "A": 1.8, "R": -4.5, "N": -3.5, "D": -3.5, "C": 2.5,
    "Q": -3.5, "E": -3.5, "G": -0.4, "H": -3.2, "I": 4.5,
    "L": 3.8, "K": -3.9, "M": 1.9, "F": 2.8, "P": -1.6,
    "S": -0.8, "T": -0.7, "W": -0.9, "Y": -1.3, "V": 4.2,
}

# Average residue molecular weights (Da; water subtracted)
AA_RESIDUE_MW: dict[str, float] = {
    "A": 71.0788, "R": 156.1875, "N": 114.1038, "D": 115.0886, "C": 103.1388,
    "Q": 128.1307, "E": 129.1155, "G": 57.0519, "H": 137.1411, "I": 113.1594,
    "L": 113.1594, "K": 128.1741, "M": 131.1926, "F": 147.1766, "P": 97.1167,
    "S": 87.0782, "T": 101.1051, "W": 186.2132, "Y": 163.1760, "V": 99.1326,
}
H2O_MW: float = 18.01528

CATH_CLASS_NAMES: dict[str, str] = {
    "1": "Mainly Alpha",
    "2": "Mainly Beta",
    "3": "Alpha Beta",
    "4": "Few Secondary Structures",
    "6": "Special",
}

EC_CLASS_NAMES: dict[str, str] = {
    "1": "Oxidoreductases",
    "2": "Transferases",
    "3": "Hydrolases",
    "4": "Lyases",
    "5": "Isomerases",
    "6": "Ligases",
    "7": "Translocases",
}

USER_AGENT: str = "bioAI-interpretability/0.1 (BioKnow-Triplets-v1; academic research)"


def make_http_session() -> requests.Session:
    """Create a requests Session with a consistent research User-Agent."""
    import requests

    session = requests.Session()
    session.headers.update({"User-Agent": USER_AGENT})
    return session


def http_get_with_retry(
    session: requests.Session,
    url: str,
    *,
    timeout: int = 45,
    retries: int = 5,
    params: dict[str, Any] | None = None,
    headers: dict[str, str] | None = None,
) -> requests.Response | None:
    """GET with exponential backoff; returns None on definitive 400/404."""
    import requests

    for attempt in range(retries):
        try:
            resp = session.get(url, params=params, headers=headers, timeout=timeout)
            if resp.status_code == 200:
                return resp
            if resp.status_code in {400, 404}:
                return None
            wait_s = min(12.0, 1.0 * (2**attempt))
            if resp.status_code == 429:
                wait_s = max(wait_s, 3.0 * (attempt + 1))
            time.sleep(wait_s)
        except requests.RequestException:
            time.sleep(min(12.0, 1.0 * (2**attempt)))
    return None


def http_post_json_with_retry(
    session: requests.Session,
    url: str,
    payload: dict[str, Any],
    *,
    timeout: int = 45,
    retries: int = 5,
) -> dict[str, Any] | None:
    """POST JSON with exponential backoff; returns parsed JSON or None."""
    import requests

    for attempt in range(retries):
        try:
            resp = session.post(url, json=payload, timeout=timeout)
            if resp.status_code == 200:
                return resp.json()
            if resp.status_code in {400, 404}:
                return None
            time.sleep(min(12.0, 1.0 * (2**attempt)))
        except (requests.RequestException, json.JSONDecodeError):
            time.sleep(min(12.0, 1.0 * (2**attempt)))
    return None


def sha256_file(path: Path) -> str:
    """Compute lowercase hexadecimal SHA-256 digest of a file."""
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def is_standard_protein(seq: str, min_len: int = 50, max_len: int = 350) -> bool:
    """Return True iff seq uses strictly the 20 standard amino acids and min_len <= L <= max_len."""
    if not seq:
        return False
    s = seq.strip().upper()
    return (min_len <= len(s) <= max_len) and (set(s) <= AA20_SET)


_STD_CODON_TABLE: dict[str, str] = {
    "TTT": "F", "TTC": "F", "TTA": "L", "TTG": "L",
    "TCT": "S", "TCC": "S", "TCA": "S", "TCG": "S",
    "TAT": "Y", "TAC": "Y", "TAA": "*", "TAG": "*",
    "TGT": "C", "TGC": "C", "TGA": "*", "TGG": "W",
    "CTT": "L", "CTC": "L", "CTA": "L", "CTG": "L",
    "CCT": "P", "CCC": "P", "CCA": "P", "CCG": "P",
    "CAT": "H", "CAC": "H", "CAA": "Q", "CAG": "Q",
    "CGT": "R", "CGC": "R", "CGA": "R", "CGG": "R",
    "ATT": "I", "ATC": "I", "ATA": "I", "ATG": "M",
    "ACT": "T", "ACC": "T", "ACA": "T", "ACG": "T",
    "AAT": "N", "AAC": "N", "AAA": "K", "AAG": "K",
    "AGT": "S", "AGC": "S", "AGA": "R", "AGG": "R",
    "GTT": "V", "GTC": "V", "GTA": "V", "GTG": "V",
    "GCT": "A", "GCC": "A", "GCA": "A", "GCG": "A",
    "GAT": "D", "GAC": "D", "GAA": "E", "GAG": "E",
    "GGT": "G", "GGC": "G", "GGA": "G", "GGG": "G",
}

_NCBI_CODON_TABLES: dict[int, tuple[frozenset[str], frozenset[str], dict[str, str]]] = {
    1: (
        frozenset({"ATG", "TTG", "CTG"}),
        frozenset({"TAA", "TAG", "TGA"}),
        {},
    ),
    2: (
        frozenset({"ATT", "ATC", "ATA", "ATG", "GTG"}),
        frozenset({"TAA", "TAG", "AGA", "AGG"}),
        {"TGA": "W", "ATA": "M", "AGA": "*", "AGG": "*"},
    ),
    3: (
        frozenset({"ATA", "ATG", "GTG"}),
        frozenset({"TAA", "TAG"}),
        {"TGA": "W", "CTT": "T", "CTC": "T", "CTA": "T", "CTG": "T", "ATA": "M"},
    ),
    4: (
        frozenset({"TTA", "TTG", "CTG", "ATT", "ATC", "ATA", "ATG", "GTG"}),
        frozenset({"TAA", "TAG"}),
        {"TGA": "W"},
    ),
    5: (
        frozenset({"TTG", "ATT", "ATC", "ATA", "ATG", "GTG"}),
        frozenset({"TAA", "TAG"}),
        {"TGA": "W", "ATA": "M", "AGA": "S", "AGG": "S"},
    ),
    6: (
        frozenset({"ATG"}),
        frozenset({"TGA"}),
        {"TAA": "Q", "TAG": "Q"},
    ),
    11: (
        frozenset({"TTG", "CTG", "ATT", "ATC", "ATA", "ATG", "GTG"}),
        frozenset({"TAA", "TAG", "TGA"}),
        {},
    ),
    12: (
        frozenset({"CTG", "ATG"}),
        frozenset({"TAA", "TAG", "TGA"}),
        {"CTG": "S"},
    ),
}


def _translate_cds_pure_python(cds: str, tbl_id: int, *, has_stop: bool) -> str | None:
    """Exact pure-Python NCBI CDS translator matching Biopython `translate(cds=True)`."""
    spec = _NCBI_CODON_TABLES.get(tbl_id)
    if spec is None:
        return None
    start_codons, stop_codons, overrides = spec
    codons = [cds[i : i + 3] for i in range(0, len(cds), 3)]
    if not codons or codons[0] not in start_codons:
        return None
    if has_stop:
        if codons[-1] not in stop_codons:
            return None
        body_codons = codons[:-1]
    else:
        body_codons = codons
    if not body_codons:
        return None
    aa_chars: list[str] = ["M"]
    for codon in body_codons[1:]:
        if codon in stop_codons:
            return None
        aa = overrides.get(codon, _STD_CODON_TABLE.get(codon, "*"))
        if aa == "*":
            return None
        aa_chars.append(aa)
    return "".join(aa_chars)


def verify_cds_translation(
    cds_dna: str,
    protein_seq: str,
    genetic_code: int = 1,
) -> tuple[bool, bool, float]:
    """Strictly verify 100.0% exact translation of a DNA CDS into protein_seq.

    Uses NCBI genetic code table `genetic_code` (e.g., 1=Standard, 11=Bacterial/Archaeal)
    with official `cds=True` start/stop codon validation. Uses Biopython when installed,
    and falls back to an exact pure-Python NCBI table implementation for tables
    {1, 2, 3, 4, 5, 6, 11, 12} in minimal CPU CI environments.

    Returns:
        (is_exact_match, has_stop_codon, gc_content)
    """
    cds = cds_dna.strip().upper()
    prot = protein_seq.strip().upper()
    if not cds or not prot:
        return False, False, 0.0
    if not (set(cds) <= DNA4_SET):
        return False, False, 0.0
    if len(cds) % 3 != 0:
        return False, False, 0.0

    gc = float((cds.count("G") + cds.count("C")) / len(cds))
    expected_no_stop = 3 * len(prot)
    expected_with_stop = expected_no_stop + 3
    if len(cds) not in {expected_no_stop, expected_with_stop}:
        return False, False, gc

    has_stop = len(cds) == expected_with_stop
    try:
        tbl_id = int(genetic_code)
    except (TypeError, ValueError):
        return False, False, gc

    try:
        from Bio.Data import CodonTable
        from Bio.Seq import Seq

        try:
            table_obj = CodonTable.unambiguous_dna_by_id[tbl_id]
        except KeyError:
            return False, False, gc

        cds_for_translate = cds if has_stop else (cds + table_obj.stop_codons[0])
        try:
            translated = str(Seq(cds_for_translate).translate(table=tbl_id, cds=True))
        except Exception:
            return False, has_stop, gc
        return (translated == prot), has_stop, gc
    except ImportError:
        if tbl_id not in _NCBI_CODON_TABLES:
            return False, False, gc
        translated = _translate_cds_pure_python(cds, tbl_id, has_stop=has_stop)
        return (translated == prot), has_stop, gc


def compute_sequence_biophysics(protein_seq: str) -> dict[str, float]:
    """Compute deterministic sequence-level biophysical descriptors."""
    s = protein_seq.strip().upper()
    n = len(s)
    if n == 0:
        return {
            "mw_da": 0.0,
            "gravy": 0.0,
            "aromatic_frac": 0.0,
            "charged_frac": 0.0,
            "net_charge_ph74": 0.0,
        }
    mw = H2O_MW + sum(AA_RESIDUE_MW.get(aa, 110.0) for aa in s)
    gravy = sum(KYTE_DOOLITTLE.get(aa, 0.0) for aa in s) / n
    aromatic_frac = sum(1 for aa in s if aa in {"F", "W", "Y"}) / n
    pos_count = sum(1 for aa in s if aa in {"K", "R"})
    neg_count = sum(1 for aa in s if aa in {"D", "E"})
    his_count = s.count("H")
    charged_frac = (pos_count + neg_count + his_count) / n
    # Approximate Henderson-Hasselbalch net charge at pH 7.4 (N-term pKa 8.0, C-term 3.1,
    # D 3.9, E 4.1, H 6.0, C 8.3, Y 10.1, K 10.5, R 12.5)
    ph = 7.4
    pos = (
        1.0 / (1.0 + 10.0 ** (ph - 8.0))
        + s.count("K") / (1.0 + 10.0 ** (ph - 10.5))
        + s.count("R") / (1.0 + 10.0 ** (ph - 12.5))
        + his_count / (1.0 + 10.0 ** (ph - 6.0))
    )
    neg = (
        1.0 / (1.0 + 10.0 ** (3.1 - ph))
        + s.count("D") / (1.0 + 10.0 ** (3.9 - ph))
        + s.count("E") / (1.0 + 10.0 ** (4.1 - ph))
        + s.count("C") / (1.0 + 10.0 ** (8.3 - ph))
        + s.count("Y") / (1.0 + 10.0 ** (10.1 - ph))
    )
    return {
        "mw_da": round(float(mw), 2),
        "gravy": round(float(gravy), 4),
        "aromatic_frac": round(float(aromatic_frac), 4),
        "charged_frac": round(float(charged_frac), 4),
        "net_charge_ph74": round(float(pos - neg), 3),
    }


def _make_identity_aligner() -> PairwiseAligner:
    from Bio.Align import PairwiseAligner, substitution_matrices

    aligner = PairwiseAligner()
    aligner.mode = "global"
    aligner.substitution_matrix = substitution_matrices.load("BLOSUM62")
    aligner.open_gap_score = -10.0
    aligner.extend_gap_score = -0.5
    return aligner


_GLOBAL_IDENTITY_ALIGNER: PairwiseAligner | None = None


def compute_pairwise_seq_identity(seq_a: str, seq_b: str) -> float:
    """Compute standard Needleman-Wunsch (EMBOSS needle) global sequence identity.

    Defined as `exact_matches / aligned_columns` (including gaps) under BLOSUM62
    global alignment (`open=-10.0`, `extend=-0.5`), avoiding short-vs-long random
    scatter inflation while strictly capturing homologous similarity.
    """
    global _GLOBAL_IDENTITY_ALIGNER
    a = seq_a.strip().upper()
    b = seq_b.strip().upper()
    if not a or not b:
        return 0.0
    if a == b:
        return 1.0
    if _GLOBAL_IDENTITY_ALIGNER is None:
        _GLOBAL_IDENTITY_ALIGNER = _make_identity_aligner()

    aln = next(_GLOBAL_IDENTITY_ALIGNER.align(a, b))
    matches = int(aln.counts().identities)
    aligned_cols = int(aln.shape[1])
    return float(matches / aligned_cols) if aligned_cols > 0 else 0.0


def map_chain_to_canonical_exact(chain_seq: str, canonical_seq: str) -> dict[int, int]:
    """Map 0-based index in chain_seq -> 0-based index in canonical_seq for identical residues."""
    q = chain_seq.strip().upper()
    t = canonical_seq.strip().upper()
    if not q or not t:
        return {}
    if q == t:
        return {i: i for i in range(len(q))}
    idx = t.find(q)
    if idx != -1:
        return {i: idx + i for i in range(len(q))}
    idx2 = q.find(t)
    if idx2 != -1:
        return {idx2 + i: i for i in range(len(t))}

    from Bio.Align import PairwiseAligner

    aligner = PairwiseAligner()
    aligner.mode = "global"
    aligner.match_score = 2.0
    aligner.mismatch_score = -2.0
    aligner.open_gap_score = -6.0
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
        span = min(int(qe - qs), int(te - ts))
        for d in range(span):
            aligned_len += 1
            if q[qs + d] == t[ts + d]:
                mapping[qs + d] = ts + d
                matches += 1
    if aligned_len == 0 or (matches / aligned_len) < 0.85:
        return {}
    return mapping


def assign_ss3_kabsch_sander(
    coords_n: np.ndarray,
    coords_ca: np.ndarray,
    coords_c: np.ndarray,
    coords_o: np.ndarray,
    is_pro: np.ndarray,
) -> str:
    """Compute 3-state secondary structure (H/E/C) via exact Kabsch-Sander (1983) H-bonds.

    Pure-NumPy, deterministic, zero external binaries. Respects peptide chain breaks
    where d(C_{i-1}, N_i) > 2.0 A.
    """
    n_res = coords_ca.shape[0]
    if n_res == 0:
        return ""
    if n_res < 4:
        return "C" * n_res

    # Detect peptide chain breaks between i-1 and i
    cn_dist = np.linalg.norm(coords_n[1:] - coords_c[:-1], axis=1)
    is_break = np.zeros(n_res, dtype=bool)
    is_break[0] = True
    is_break[1:] = cn_dist > 2.0

    # Place amide H atoms on residues with valid donor geometry (not break, not Pro)
    valid_donor = (~is_break) & (~is_pro)
    coords_h = np.zeros_like(coords_n)
    prev_co = coords_c[:-1] - coords_o[:-1]
    prev_co_norm = np.linalg.norm(prev_co, axis=1, keepdims=True)
    prev_co_norm = np.where(prev_co_norm < 1e-6, 1.0, prev_co_norm)
    coords_h[1:] = coords_n[1:] + 1.01 * (prev_co / prev_co_norm)

    # Pairwise distances: donor j (N_j, H_j) -> acceptor i (C_i, O_i)
    def _pdist(a: np.ndarray, b: np.ndarray) -> np.ndarray:
        diff = a[:, None, :] - b[None, :, :]
        d = np.sqrt(np.sum(diff * diff, axis=2))
        return np.where(d < 0.5, 0.5, d)

    r_on = _pdist(coords_n, coords_o)  # [j, i]
    r_ch = _pdist(coords_h, coords_c)
    r_oh = _pdist(coords_h, coords_o)
    r_cn = _pdist(coords_n, coords_c)

    # Kabsch-Sander electrostatic energy E(j -> i) in kcal/mol (q1*q2*332 = 27.888)
    energy = 27.888 * (1.0 / r_on + 1.0 / r_ch - 1.0 / r_oh - 1.0 / r_cn)
    idx = np.arange(n_res)
    sep = np.abs(idx[:, None] - idx[None, :])
    hb = (energy < -0.5) & (sep >= 2) & valid_donor[:, None]

    # Precompute contiguous-segment mask so turns never span a chain break
    seg_id = np.cumsum(is_break.astype(np.int32))

    ss = ["C"] * n_res

    # 4-turns -> alpha-helix (H)
    t4 = np.zeros(n_res, dtype=bool)
    for i in range(n_res - 4):
        if seg_id[i] == seg_id[i + 4] and hb[i + 4, i]:
            t4[i] = True
    for i in range(1, n_res - 4):
        if t4[i - 1] and t4[i]:
            for k in range(i, i + 4):
                ss[k] = "H"

    # 3-turns -> 3_10 helix (mapped to H in 3-state Q3)
    t3 = np.zeros(n_res, dtype=bool)
    for i in range(n_res - 3):
        if seg_id[i] == seg_id[i + 3] and hb[i + 3, i]:
            t3[i] = True
    for i in range(1, n_res - 3):
        if t3[i - 1] and t3[i]:
            if all(ss[k] == "C" for k in range(i, i + 3)):
                for k in range(i, i + 3):
                    ss[k] = "H"

    # 5-turns -> pi helix (mapped to H in 3-state Q3)
    t5 = np.zeros(n_res, dtype=bool)
    for i in range(n_res - 5):
        if seg_id[i] == seg_id[i + 5] and hb[i + 5, i]:
            t5[i] = True
    for i in range(1, n_res - 5):
        if t5[i - 1] and t5[i]:
            if all(ss[k] == "C" for k in range(i, i + 5)):
                for k in range(i, i + 5):
                    ss[k] = "H"

    # Parallel and antiparallel beta bridges -> E
    bridge = np.zeros(n_res, dtype=bool)
    for i in range(1, n_res - 1):
        for j in range(i + 3, n_res - 1):
            same_i = (seg_id[i - 1] == seg_id[i]) and (seg_id[i] == seg_id[i + 1])
            same_j = (seg_id[j - 1] == seg_id[j]) and (seg_id[j] == seg_id[j + 1])
            if not (same_i and same_j):
                continue
            parallel = (hb[i, j - 1] and hb[j + 1, i]) or (hb[j, i - 1] and hb[i + 1, j])
            # hb[donor, acceptor]: wide-ring antiparallel flanking (i, j) has
            # donors j+1 -> acceptor i-1 and donor i+1 -> acceptor j-1 (Kabsch & Sander 1983).
            antiparallel = (hb[i, j] and hb[j, i]) or (hb[j + 1, i - 1] and hb[i + 1, j - 1])
            if parallel or antiparallel:
                bridge[i] = True
                bridge[j] = True

    for i in range(n_res):
        if bridge[i] and ss[i] == "C":
            ss[i] = "E"

    return "".join(ss)


def classify_ss_fold(helix_frac: float, sheet_frac: float) -> str:
    """Assign a coarse 4-category secondary-structure class for fold matching."""
    if helix_frac >= 0.30 and sheet_frac < 0.10:
        return "all_alpha"
    if sheet_frac >= 0.25 and helix_frac < 0.15:
        return "all_beta"
    if helix_frac >= 0.15 and sheet_frac >= 0.15:
        return "alpha_beta"
    if helix_frac > sheet_frac and helix_frac >= 0.20:
        return "all_alpha"
    if sheet_frac >= 0.15:
        return "all_beta"
    return "coil_rich"


AA3_TO_1: dict[str, str] = {
    "ALA": "A", "ARG": "R", "ASN": "N", "ASP": "D", "CYS": "C",
    "GLN": "Q", "GLU": "E", "GLY": "G", "HIS": "H", "ILE": "I",
    "LEU": "L", "LYS": "K", "MET": "M", "PHE": "F", "PRO": "P",
    "SER": "S", "THR": "T", "TRP": "W", "TYR": "Y", "VAL": "V",
}

# Precomputed deterministic 100-point golden-spiral unit sphere for Shrake-Rupley SASA
_SR_N_PTS: int = 100
_SR_K = np.arange(_SR_N_PTS, dtype=np.float64)
_SR_Y = 1.0 - (_SR_K / (_SR_N_PTS - 1)) * 2.0
_SR_RAD = np.sqrt(np.maximum(0.0, 1.0 - _SR_Y * _SR_Y))
_SR_THETA = (np.pi * (3.0 - np.sqrt(5.0))) * _SR_K
_SR_SPHERE_PTS: np.ndarray = np.stack(
    [np.cos(_SR_THETA) * _SR_RAD, _SR_Y, np.sin(_SR_THETA) * _SR_RAD], axis=1
)


def compute_monomer_shrake_rupley_sasa(
    atom_coords: np.ndarray,
    atom_elements: list[str],
    atom_res_idx: np.ndarray,
    n_residues: int,
    *,
    probe_radius: float = 1.40,
) -> np.ndarray:
    """Fast, deterministic, water-free monomeric Shrake-Rupley per-residue SASA (Angstrom^2)."""
    from Bio.PDB.SASA import ATOMIC_RADII

    sasa = np.zeros(n_residues, dtype=np.float64)
    if atom_coords.shape[0] == 0 or n_residues == 0:
        return sasa
    radii = np.array(
        [float(ATOMIC_RADII.get(el, 1.70)) + probe_radius for el in atom_elements],
        dtype=np.float64,
    )
    tree = cKDTree(atom_coords)
    nbrs = tree.query_ball_tree(tree, r=2.0 * float(radii.max()))
    const = 4.0 * np.pi / _SR_N_PTS
    for i in range(atom_coords.shape[0]):
        r_a = float(radii[i])
        nb = [j for j in nbrs[i] if j != i]
        if not nb:
            sasa[int(atom_res_idx[i])] += 4.0 * np.pi * r_a * r_a
            continue
        pts = atom_coords[i] + r_a * _SR_SPHERE_PTS
        nb_coords = atom_coords[nb]
        nb_r2 = radii[nb] ** 2
        d2 = np.sum((pts[:, None, :] - nb_coords[None, :, :]) ** 2, axis=2)
        exposed = int(np.sum(np.all(d2 >= nb_r2[None, :], axis=1)))
        sasa[int(atom_res_idx[i])] += const * r_a * r_a * exposed
    return sasa


def _parse_cif_polymer_chains_fast(
    cif_gz_path: Path,
    preferred_chain: str | None = None,
) -> dict[str, list[dict[str, Any]]]:
    """Fast streaming `_atom_site` parser extracting model-1 standard polymer ATOM records only.

    Excludes HETATMs, waters, and hydrogens cleanly; 20-50x faster than full Biopython DOM build.
    """
    col_names: list[str] = []
    in_atom_loop = False
    # chain_id -> ordered list of residue dicts keyed by (auth_seq_id, icode)
    chain_res_order: dict[str, list[tuple[int, str]]] = {}
    chain_res_map: dict[str, dict[tuple[int, str], dict[str, Any]]] = {}

    idx_group = idx_alt = idx_comp = idx_chain = idx_seq = idx_ins = -1
    idx_atom = idx_el = idx_x = idx_y = idx_z = idx_model = -1
    first_model: str | None = None
    cols_resolved = False

    with gzip.open(cif_gz_path, "rt", encoding="utf-8", errors="ignore") as fh:
        for line in fh:
            if line.startswith("_atom_site."):
                col_names.append(line.strip())
                in_atom_loop = True
                continue
            if not in_atom_loop:
                continue
            if not cols_resolved:
                col_idx = {name: i for i, name in enumerate(col_names)}
                idx_group = col_idx.get("_atom_site.group_PDB", 0)
                idx_alt = col_idx.get("_atom_site.label_alt_id", -1)
                idx_comp = col_idx.get(
                    "_atom_site.auth_comp_id", col_idx.get("_atom_site.label_comp_id", -1)
                )
                idx_chain = col_idx.get(
                    "_atom_site.auth_asym_id", col_idx.get("_atom_site.label_asym_id", -1)
                )
                idx_seq = col_idx.get(
                    "_atom_site.auth_seq_id", col_idx.get("_atom_site.label_seq_id", -1)
                )
                idx_ins = col_idx.get("_atom_site.pdbx_PDB_ins_code", -1)
                idx_atom = col_idx.get(
                    "_atom_site.auth_atom_id", col_idx.get("_atom_site.label_atom_id", -1)
                )
                idx_el = col_idx.get("_atom_site.type_symbol", -1)
                idx_x = col_idx.get("_atom_site.Cartn_x", -1)
                idx_y = col_idx.get("_atom_site.Cartn_y", -1)
                idx_z = col_idx.get("_atom_site.Cartn_z", -1)
                idx_model = col_idx.get("_atom_site.pdbx_PDB_model_num", -1)
                if min(idx_comp, idx_chain, idx_seq, idx_atom, idx_x, idx_y, idx_z) < 0:
                    return {}
                cols_resolved = True

            if line.startswith("ATOM "):
                parts = line.split()
                if len(parts) < len(col_names):
                    continue
                if parts[idx_group] != "ATOM":
                    continue
                if idx_model >= 0:
                    m_num = parts[idx_model]
                    if first_model is None:
                        first_model = m_num
                    elif m_num != first_model:
                        break
                if idx_alt >= 0 and parts[idx_alt] not in {".", "?", "A", "1"}:
                    continue
                aa1 = AA3_TO_1.get(parts[idx_comp].upper())
                if aa1 is None:
                    continue
                el = parts[idx_el].upper() if idx_el >= 0 else parts[idx_atom].strip('"')[0].upper()
                if el in {"H", "D"}:
                    continue
                ch_id = parts[idx_chain]
                try:
                    seq_id = int(parts[idx_seq])
                    xyz = (float(parts[idx_x]), float(parts[idx_y]), float(parts[idx_z]))
                except ValueError:
                    continue
                icode = parts[idx_ins] if idx_ins >= 0 else "?"
                atom_name = parts[idx_atom].strip('"')
                rkey = (seq_id, icode)
                cmap = chain_res_map.get(ch_id)
                if cmap is None:
                    cmap = {}
                    chain_res_map[ch_id] = cmap
                    chain_res_order[ch_id] = []
                rdict = cmap.get(rkey)
                if rdict is None:
                    rdict = {
                        "aa1": aa1,
                        "auth_seq_id": seq_id,
                        "bb": {},
                        "atoms": [],
                    }
                    cmap[rkey] = rdict
                    chain_res_order[ch_id].append(rkey)
                if atom_name in {"N", "CA", "C", "O", "CB"} and atom_name not in rdict["bb"]:
                    rdict["bb"][atom_name] = xyz
                rdict["atoms"].append((xyz, el))
            elif line.startswith(("HETATM", "ANISOU", "SIGUIJ")):
                continue
            elif line.startswith(("#", "loop_", "_")) and chain_res_map:
                break

    # Assemble complete-backbone residues per chain (prioritize preferred_chain first)
    chains_out: dict[str, list[dict[str, Any]]] = {}
    ordered_cids = list(chain_res_order.keys())
    if preferred_chain and preferred_chain in chain_res_order:
        ordered_cids = [preferred_chain] + [c for c in ordered_cids if c != preferred_chain]
    for cid in ordered_cids:
        cmap = chain_res_map[cid]
        res_list = [
            cmap[rk]
            for rk in chain_res_order[cid]
            if len(cmap[rk]["bb"]) >= 4
            and all(k in cmap[rk]["bb"] for k in ("N", "CA", "C", "O"))
        ]
        if res_list:
            chains_out[cid] = res_list
    return chains_out


def extract_structure_features_from_cif(
    cif_gz_path: Path,
    canonical_seq: str,
    preferred_chain: str | None = None,
) -> dict[str, Any] | None:
    """Parse an experimental mmCIF (.cif.gz) and extract Level 1 & Level 2 3D annotations.

    Extracts:
      - Exact mapped coverage onto `canonical_seq`
      - 3-state secondary structure (Kabsch-Sander H-bond DSSP)
      - Water-free monomeric Shrake-Rupley RSA normalized by Tien et al. (2013)
      - Long-range 3D contacts (CB-CB < 8.0 A, |i-j| >= 24; CA used for Gly)
      - Relative contact order, radius of gyration, weighted contact number
      - Mapping from PDB author residue numbers (`auth_seq_id`) to 1-based canonical indices
    """
    if not cif_gz_path.is_file() or cif_gz_path.stat().st_size == 0:
        return None
    try:
        chains_map = _parse_cif_polymer_chains_fast(cif_gz_path, preferred_chain=preferred_chain)
    except Exception:
        return None
    if not chains_map:
        return None

    L = len(canonical_seq)
    best_cid: str | None = None
    best_res: list[dict[str, Any]] | None = None
    best_map: dict[int, int] = {}

    # Fast path: check preferred_chain first; accept immediately if >= 95% exact coverage
    for cid, res_list in chains_map.items():
        chain_seq = "".join(r["aa1"] for r in res_list)
        mapping = map_chain_to_canonical_exact(chain_seq, canonical_seq)
        if not mapping:
            continue
        is_pref = preferred_chain is not None and cid == preferred_chain
        if is_pref and len(mapping) >= int(0.95 * L):
            best_cid, best_res, best_map = cid, res_list, mapping
            break
        if len(mapping) > len(best_map) or (
            is_pref and len(mapping) >= len(best_map) - 2 and len(mapping) > 0
        ):
            best_cid, best_res, best_map = cid, res_list, mapping

    if best_cid is None or best_res is None or not best_map:
        return None

    aa_chars = [r["aa1"] for r in best_res]
    auth_resnums = [int(r["auth_seq_id"]) for r in best_res]
    coords_n = np.asarray([r["bb"]["N"] for r in best_res], dtype=np.float64)
    coords_ca = np.asarray([r["bb"]["CA"] for r in best_res], dtype=np.float64)
    coords_c = np.asarray([r["bb"]["C"] for r in best_res], dtype=np.float64)
    coords_o = np.asarray([r["bb"]["O"] for r in best_res], dtype=np.float64)
    coords_cb = np.asarray(
        [r["bb"].get("CB", r["bb"]["CA"]) for r in best_res], dtype=np.float64
    )

    mapping = best_map
    n_res_mapped = len(mapping)
    struct_coverage = float(n_res_mapped / L)

    # Level 1a: Secondary structure via Kabsch-Sander H-bond DSSP
    is_pro = np.array([aa == "P" for aa in aa_chars], dtype=bool)
    chain_ss3 = assign_ss3_kabsch_sander(coords_n, coords_ca, coords_c, coords_o, is_pro)

    ss3_canon = ["-"] * L
    for q_i, t_i in mapping.items():
        ss3_canon[t_i] = chain_ss3[q_i]
    ss3_str = "".join(ss3_canon)
    helix_frac = sum(1 for c in ss3_canon if c == "H") / max(1, n_res_mapped)
    sheet_frac = sum(1 for c in ss3_canon if c == "E") / max(1, n_res_mapped)
    coil_frac = sum(1 for c in ss3_canon if c == "C") / max(1, n_res_mapped)
    ss_class = classify_ss_fold(helix_frac, sheet_frac)

    # Level 1b: Water-free monomeric Shrake-Rupley RSA normalized by Tien et al. (2013)
    atom_xyz: list[tuple[float, float, float]] = []
    atom_els: list[str] = []
    atom_ridx: list[int] = []
    for r_i, r in enumerate(best_res):
        for xyz, el in r["atoms"]:
            atom_xyz.append(xyz)
            atom_els.append(el)
            atom_ridx.append(r_i)
    res_sasa = compute_monomer_shrake_rupley_sasa(
        np.asarray(atom_xyz, dtype=np.float64),
        atom_els,
        np.asarray(atom_ridx, dtype=np.int32),
        len(best_res),
    )

    rsa_canon = np.full(L, np.nan, dtype=np.float64)
    rsa_decile = ["-"] * L
    for q_i, t_i in mapping.items():
        sasa = float(res_sasa[q_i])
        max_asa = TIEN_MAX_ASA.get(aa_chars[q_i], 180.0)
        if math.isfinite(sasa) and max_asa > 0:
            rsa_val = min(1.0, max(0.0, sasa / max_asa))
            rsa_canon[t_i] = rsa_val
            rsa_decile[t_i] = str(min(9, int(rsa_val * 10.0)))

    finite_rsa = rsa_canon[np.isfinite(rsa_canon)]
    mean_rsa = float(np.mean(finite_rsa)) if finite_rsa.size > 0 else float("nan")
    buried_frac = float(np.mean(finite_rsa < 0.20)) if finite_rsa.size > 0 else float("nan")
    exposed_frac = float(np.mean(finite_rsa >= 0.25)) if finite_rsa.size > 0 else float("nan")

    # Mapped canonical positions for 3D geometry & Level 2 long-range contacts
    mapped_q = sorted(mapping.keys(), key=lambda q: mapping[q])
    canon_pos = np.array([mapping[q] for q in mapped_q], dtype=np.int32)
    ca_mapped = coords_ca[mapped_q]
    cb_mapped = coords_cb[mapped_q]

    ca_center = np.mean(ca_mapped, axis=0, keepdims=True)
    rg_angstrom = float(np.sqrt(np.mean(np.sum((ca_mapped - ca_center) ** 2, axis=1))))

    diff_ca = ca_mapped[:, None, :] - ca_mapped[None, :, :]
    dist_ca = np.sqrt(np.sum(diff_ca * diff_ca, axis=2))
    np.fill_diagonal(dist_ca, np.inf)
    mean_wcn = float(np.mean(np.sum(1.0 / np.maximum(dist_ca, 1.0) ** 2, axis=1)))

    diff_cb = cb_mapped[:, None, :] - cb_mapped[None, :, :]
    dist_cb = np.sqrt(np.sum(diff_cb * diff_cb, axis=2))
    seq_sep = canon_pos[None, :] - canon_pos[:, None]  # positive for j > i

    # Level 2: Long-range 3D contacts CB-CB < 8.0 A with |i-j| >= 24
    lr_mask = (seq_sep >= 24) & (dist_cb < 8.0)
    lr_i, lr_j = np.where(lr_mask)
    n_long_range_contacts = int(lr_i.size)
    long_range_contact_density = float(n_long_range_contacts / L)
    mean_lr_sep = float(np.mean(seq_sep[lr_i, lr_j])) if lr_i.size > 0 else 0.0

    # Relative contact order (Plaxco et al. 1998; CB-CB < 8.0 A, |i-j| >= 6)
    co_mask = (seq_sep >= 6) & (dist_cb < 8.0)
    co_seps = seq_sep[co_mask]
    relative_contact_order = float(np.mean(co_seps) / L) if co_seps.size > 0 else 0.0

    # Auth resnum -> 1-based canonical position map (for mapping M-CSA PDB residue IDs)
    auth_to_canon1: dict[int, int] = {}
    for q_i, t_i in mapping.items():
        auth_to_canon1[auth_resnums[q_i]] = t_i + 1

    return {
        "resolved_chain": best_cid,
        "n_resolved_mapped": n_res_mapped,
        "struct_coverage": round(struct_coverage, 4),
        "ss3_seq": ss3_str,
        "helix_frac": round(helix_frac, 4),
        "sheet_frac": round(sheet_frac, 4),
        "coil_frac": round(coil_frac, 4),
        "ss_class": ss_class,
        "mean_rsa": round(mean_rsa, 4) if math.isfinite(mean_rsa) else None,
        "buried_frac": round(buried_frac, 4) if math.isfinite(buried_frac) else None,
        "exposed_frac": round(exposed_frac, 4) if math.isfinite(exposed_frac) else None,
        "rsa_decile_seq": "".join(rsa_decile),
        "rg_angstrom": round(rg_angstrom, 3),
        "mean_wcn": round(mean_wcn, 4),
        "n_long_range_contacts": n_long_range_contacts,
        "long_range_contact_density": round(long_range_contact_density, 4),
        "mean_lr_contact_sep": round(mean_lr_sep, 2),
        "relative_contact_order": round(relative_contact_order, 4),
        "auth_to_canon1": auth_to_canon1,
        "lr_contacts_canon0": [
            (int(canon_pos[a]), int(canon_pos[b])) for a, b in zip(lr_i, lr_j, strict=False)
        ],
    }


def write_json_atomic(path: Path, data: Any) -> None:
    """Write formatted deterministic JSON atomically."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(data, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    tmp.replace(path)


def parse_fasta_text(fasta_text: str) -> dict[str, str]:
    """Parse FASTA text into {header_token: sequence}."""
    records: dict[str, str] = {}
    cur_id: str | None = None
    chunks: list[str] = []
    for line in fasta_text.splitlines():
        line = line.strip()
        if not line:
            continue
        if line.startswith(">"):
            if cur_id is not None:
                records[cur_id] = "".join(chunks).upper()
            cur_id = line[1:].split()[0]
            chunks = []
        else:
            chunks.append(line)
    if cur_id is not None:
        records[cur_id] = "".join(chunks).upper()
    return records


def extract_ena_protein_id_from_header(header_token: str) -> str:
    """Normalize ENA FASTA header `ENA|CAA25113|CAA25113.1` -> `CAA25113.1`."""
    if "|" in header_token:
        parts = [p for p in header_token.split("|") if p]
        if parts:
            return parts[-1]
    return header_token


def build_kmer_index(seqs: list[str], k: int = 3) -> dict[str, list[int]]:
    """Build inverted k-mer index for fast candidate similarity screening."""
    inv: dict[str, list[int]] = {}
    for idx, seq in enumerate(seqs):
        seen = {seq[i : i + k] for i in range(max(0, len(seq) - k + 1))}
        for mer in seen:
            inv.setdefault(mer, []).append(idx)
    return inv


def extract_io_bytes_from_gzip(path: Path) -> io.BytesIO:
    """Decompress a .gz file into an in-memory BytesIO buffer."""
    with gzip.open(path, "rb") as fh:
        return io.BytesIO(fh.read())
