#!/usr/bin/env python3
"""Build the cross-domain DNA (EVEE/Evo 2) vs. Protein (ESM-1b/GEMME/EVE/PoET) ClinVar missense dataset.

Exact primary-key join across 5 public real-data sources (zero fabrication):
  1. Goodfire EVEE (`clinvar_fig1b_heldout.parquet`, MIT): gene-disjoint 5-fold held-out
     Evo 2 mean-probe pathogenicity score across GRCh38 `chr:pos:ref:alt` ClinVar SNVs.
  2. NCBI ClinVar GRCh38 VCF (`clinvar.vcf.gz`, Public Domain): exact map from GRCh38
     `chr:pos:ref:alt` -> ClinVar `VariationID`, review status (`CLNREVSTAT`), and MC.
  3. Goodfire MAPS (`variants.parquet`, CC BY 4.0): exact map from ClinVar `VariationID`
     -> RefSeq `(protein_id, wt_aa, pos1, mut_aa)`.
  4. ProteinGym v1.3 Clinical Zero-Shot (`zero_shot_clinical_substitutions_scores.zip`, MIT):
     unsupervised protein model scores (`ESM1b`, `GEMME`, `EVE`, `PoET`, `TranceptEVE_L`)
     and clinical baselines (`PrimateAI`, `REVEL`, `CADD`, `SIFT`, `PolyPhen2 (HDIV)`).
  5. GENCODE v46 Basic GTF (`gencode.v46.basic.annotation.gtf.gz`): exact bp distance to
     nearest internal 5' splice donor / 3' splice acceptor exon boundary (strictly excluding
     first-exon transcription start and last-exon cleavage end), exon length, and strand.
"""

from __future__ import annotations

import argparse
import gzip
import io
import json
import re
import sys
import urllib.parse
import urllib.request
import zipfile
from collections import defaultdict
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from scipy import stats

from bioai_interp.controls import verify_homology_disjoint_split
from bioai_interp.protocol import find_repo_root

# Standard BLOSUM62 & Grantham physicochemical matrices for confounder controls
_AA_ORDER = "ARNDCQEGHILKMFPSTWYV"
_BLOSUM62_ROWS = [
    [4, -1, -2, -2, 0, -1, -1, 0, -2, -1, -1, -1, -1, -2, -1, 1, 0, -3, -2, 0],
    [-1, 5, 0, -2, -3, 1, 0, -2, 0, -3, -2, 2, -1, -3, -2, -1, -1, -3, -2, -3],
    [-2, 0, 6, 1, -3, 0, 0, 0, 1, -3, -3, 0, -2, -3, -2, 1, 0, -4, -2, -3],
    [-2, -2, 1, 6, -3, 0, 2, -1, -1, -3, -4, -1, -3, -3, -1, 0, -1, -4, -3, -3],
    [0, -3, -3, -3, 9, -3, -4, -3, -3, -1, -1, -3, -1, -2, -3, -1, -1, -2, -2, -1],
    [-1, 1, 0, 0, -3, 5, 2, -2, 0, -3, -2, 1, 0, -3, -1, 0, -1, -2, -1, -2],
    [-1, 0, 0, 2, -4, 2, 5, -2, 0, -3, -3, 1, -2, -3, -1, 0, -1, -3, -2, -2],
    [0, -2, 0, -1, -3, -2, -2, 6, -2, -4, -4, -2, -3, -3, -2, 0, -2, -2, -3, -3],
    [-2, 0, 1, -1, -3, 0, 0, -2, 8, -3, -3, -1, -2, -1, -2, -1, -2, -2, 2, -3],
    [-1, -3, -3, -3, -1, -3, -3, -4, -3, 4, 2, -3, 1, 0, -3, -2, -1, -3, -1, 3],
    [-1, -2, -3, -4, -1, -2, -3, -4, -3, 2, 4, -2, 2, 0, -3, -2, -1, -2, -1, 1],
    [-1, 2, 0, -1, -3, 1, 1, -2, -1, -3, -2, 5, -1, -3, -1, 0, -1, -3, -2, -2],
    [-1, -1, -2, -3, -1, 0, -2, -3, -2, 1, 2, -1, 5, 0, -2, -1, -1, -1, -1, 1],
    [-2, -3, -3, -3, -2, -3, -3, -3, -1, 0, 0, -3, 0, 6, -4, -2, -2, 1, 3, -1],
    [-1, -2, -2, -1, -3, -1, -1, -2, -2, -3, -3, -1, -2, -4, 7, -1, -1, -4, -3, -2],
    [1, -1, 1, 0, -1, 0, 0, 0, -1, -2, -2, 0, -1, -2, -1, 4, 1, -3, -2, -2],
    [0, -1, 0, -1, -1, -1, -1, -2, -2, -1, -1, -1, -1, -2, -1, 1, 5, -2, -2, 0],
    [-3, -3, -4, -4, -2, -2, -3, -2, -2, -3, -2, -3, -1, 1, -4, -3, -2, 11, 2, -3],
    [-2, -2, -2, -3, -2, -1, -2, -3, 2, -1, -1, -2, -1, 3, -3, -2, -2, 2, 7, -1],
    [0, -3, -3, -3, -1, -2, -2, -3, -3, 3, 1, -2, 1, -1, -2, -2, 0, -3, -1, 4],
]
BLOSUM62: dict[tuple[str, str], float] = {
    (_AA_ORDER[i], _AA_ORDER[j]): float(_BLOSUM62_ROWS[i][j])
    for i in range(20)
    for j in range(20)
}

# Grantham (1974) amino-acid properties (composition c, polarity p, molecular volume v)
_GRANTHAM_CPV: dict[str, tuple[float, float, float]] = {
    "S": (1.42, 9.2, 32), "R": (0.65, 10.5, 124), "L": (0.00, 4.9, 111), "P": (0.39, 8.0, 32.5),
    "T": (0.71, 8.6, 61), "A": (0.00, 8.1, 31), "V": (0.00, 5.9, 84), "G": (0.74, 9.0, 3),
    "I": (0.00, 5.2, 111), "F": (0.00, 5.2, 132), "Y": (0.20, 6.2, 136), "C": (2.75, 5.5, 55),
    "H": (0.58, 10.4, 96), "Q": (0.89, 10.5, 85), "N": (1.33, 11.6, 56), "K": (0.33, 11.3, 119),
    "D": (1.38, 13.0, 54), "E": (0.92, 12.3, 83), "M": (0.00, 5.7, 105), "W": (0.13, 5.4, 170),
}


def grantham_distance(a: str, b: str) -> float:
    if a == b or a not in _GRANTHAM_CPV or b not in _GRANTHAM_CPV:
        return 0.0
    c1, p1, v1 = _GRANTHAM_CPV[a]
    c2, p2, v2 = _GRANTHAM_CPV[b]
    return float(50.723 * np.sqrt(1.833 * (c1 - c2) ** 2 + 0.1018 * (p1 - p2) ** 2 + 0.000399 * (v1 - v2) ** 2))


def parse_gencode_internal_splice_junctions(
    gtf_gz_path: Path,
    target_genes: set[str],
) -> dict[str, dict[str, Any]]:
    """Extract canonical MANE_Select / Ensembl_canonical transcript exon coordinates per gene."""
    gene_re = re.compile(r'gene_name "([^"]+)"')
    tx_re = re.compile(r'transcript_id "([^"]+)"')

    # gene -> transcript_id -> {is_mane, is_canon, chrom, strand, exons: [(start, end)]}
    tx_data: dict[str, dict[str, dict[str, Any]]] = defaultdict(dict)

    with gzip.open(gtf_gz_path, "rt", encoding="utf-8", errors="ignore") as fh:
        for line in fh:
            if line.startswith("#"):
                continue
            parts = line.split("\t", 8)
            if len(parts) < 9 or parts[2] != "exon":
                continue
            attrs = parts[8]
            gm = gene_re.search(attrs)
            if not gm:
                continue
            gname = gm.group(1)
            if gname not in target_genes:
                continue
            tm = tx_re.search(attrs)
            if not tm:
                continue
            txid = tm.group(1)
            d = tx_data[gname].get(txid)
            if d is None:
                d = {
                    "chrom": parts[0],
                    "strand": parts[6],
                    "is_mane": "MANE_Select" in attrs,
                    "is_canon": "Ensembl_canonical" in attrs,
                    "exons": [],
                }
                tx_data[gname][txid] = d
            d["exons"].append((int(parts[3]), int(parts[4])))

    # Pick single canonical transcript per gene (priority: MANE_Select > Ensembl_canonical > most exons/length)
    gene_geom: dict[str, dict[str, Any]] = {}
    for gname, tx_map in tx_data.items():
        best_tx = max(
            tx_map.values(),
            key=lambda d: (
                1 if d["is_mane"] else 0,
                1 if d["is_canon"] else 0,
                len(d["exons"]),
                sum(e - s + 1 for s, e in d["exons"]),
            ),
        )
        exons = sorted(best_tx["exons"], key=lambda x: x[0])
        strand = best_tx["strand"]
        n_exons = len(exons)
        # Identify INTERNAL exon boundaries only (true splice junctions!):
        # For genomic-sorted exons 0..n-1:
        #   - exon[0].start is TSS (+ strand) or TES (- strand) -> NOT a splice junction
        #   - exon[-1].end is TES (+ strand) or TSS (- strand) -> NOT a splice junction
        #   - For every exon i > 0: exon[i].start is an internal splice boundary (3' acceptor if '+', 5' donor if '-')
        #   - For every exon i < n-1: exon[i].end is an internal splice boundary (5' donor if '+', 3' acceptor if '-')
        donors: list[int] = []
        acceptors: list[int] = []
        for idx, (s, e) in enumerate(exons):
            if idx > 0:
                if strand == "+":
                    acceptors.append(s)
                else:
                    donors.append(s)
            if idx < n_exons - 1:
                if strand == "+":
                    donors.append(e)
                else:
                    acceptors.append(e)

        gene_geom[gname] = {
            "chrom": best_tx["chrom"],
            "strand": strand,
            "n_exons": n_exons,
            "exons": exons,
            "donors": np.array(sorted(donors), dtype=np.int64),
            "acceptors": np.array(sorted(acceptors), dtype=np.int64),
        }
    return gene_geom


def compute_splice_geometry(
    gene_name: str,
    pos: int,
    gene_geom: dict[str, dict[str, Any]],
) -> tuple[int, int, int, int, int, str]:
    """Return (min_dist_bp, donor_dist_bp, acceptor_dist_bp, exon_len_bp, n_exons, strand)."""
    g = gene_geom.get(gene_name)
    if g is None:
        return -1, -1, -1, -1, 0, ""

    donors = g["donors"]
    acceptors = g["acceptors"]
    d_donor = int(np.min(np.abs(donors - pos))) if donors.size > 0 else 999_999
    d_acc = int(np.min(np.abs(acceptors - pos))) if acceptors.size > 0 else 999_999
    d_min = min(d_donor, d_acc)

    exon_len = -1
    for s, e in g["exons"]:
        if s <= pos <= e:
            exon_len = e - s + 1
            break
    return d_min, d_donor, d_acc, exon_len, g["n_exons"], g["strand"]


def fetch_human_gene_pfam_map(genes: list[str], cache_file: Path) -> dict[str, list[str]]:
    """Fetch complete human reviewed gene -> Pfam mapping via UniProt single TSV stream."""
    if cache_file.is_file():
        cached = json.loads(cache_file.read_text(encoding="utf-8"))
        if any(bool(v) for v in cached.values()):
            return cached

    print("Fetching reviewed human gene -> Pfam table from UniProt stream...", flush=True)
    url = (
        "https://rest.uniprot.org/uniprotkb/stream?"
        "query=organism_id:9606+AND+reviewed:true&fields=gene_primary,gene_synonym,xref_pfam&format=tsv"
    )
    req = urllib.request.Request(url, headers={"User-Agent": "bioAI-interpretability/0.1"})
    with urllib.request.urlopen(req, timeout=60) as resp:
        text = resp.read().decode("utf-8", errors="replace")

    by_gene: dict[str, set[str]] = defaultdict(set)
    for line in text.splitlines()[1:]:
        parts = line.split("\t")
        if len(parts) < 3:
            continue
        primary = parts[0].strip()
        synonyms = [s.strip() for s in parts[1].split() if s.strip()]
        pfams = [p.strip() for p in parts[2].split(";") if p.strip()]
        if not pfams:
            continue
        if primary:
            by_gene[primary].update(pfams)
        for syn in synonyms:
            by_gene.setdefault(syn, set()).update(pfams)

    result = {g: sorted(by_gene.get(g, set())) for g in genes}
    cache_file.parent.mkdir(parents=True, exist_ok=True)
    cache_file.write_text(json.dumps(result, indent=2, sort_keys=True), encoding="utf-8")
    n_mapped = sum(1 for v in result.values() if v)
    print(f"      Mapped Pfam families for {n_mapped}/{len(genes)} ClinVar human genes.", flush=True)
    return result


def orient_higher_pathogenic(scores: np.ndarray, labels: np.ndarray) -> tuple[np.ndarray, float]:
    """Ensure every predictor score is oriented so higher = more pathogenic (verify via AUROC / Mann-Whitney sign)."""
    mask = np.isfinite(scores) & np.isfinite(labels)
    if mask.sum() < 20:
        return scores, 1.0
    s = scores[mask]
    y = labels[mask]
    r = stats.spearmanr(s, y).statistic
    sign = -1.0 if (np.isfinite(r) and r < 0) else 1.0
    return scores * sign, sign


def main() -> int:
    parser = argparse.ArgumentParser(description="Build joined DNA (EVEE/Evo2) vs Protein (ProteinGym Clinical) dataset.")
    parser.add_argument("--evee-csv", type=Path, required=True, help="Pre-exported EVEE missense CSV.")
    parser.add_argument("--maps-csv", type=Path, required=True, help="Pre-exported MAPS variants CSV.")
    args = parser.parse_args()

    repo_root = find_repo_root()
    raw_dir = repo_root / "data" / "raw"
    proc_dir = repo_root / "data" / "processed" / "campaign01"
    proc_dir.mkdir(parents=True, exist_ok=True)

    print("[1/6] Loading EVEE missense and MAPS variant tables...", flush=True)
    evee = pd.read_csv(args.evee_csv)
    evee = evee[evee["consequence_group"] == "Missense"].copy()
    print(f"      EVEE missense variants: {len(evee):,} across {evee['gene_name'].nunique():,} genes", flush=True)

    maps = pd.read_csv(args.maps_csv)
    maps = maps.dropna(subset=["VariationID", "protein_id", "pos1", "wt_aa", "mut_aa"]).copy()
    maps["VariationID"] = maps["VariationID"].astype(np.int64)
    maps["mutant"] = maps["wt_aa"].astype(str) + maps["pos1"].astype(int).astype(str) + maps["mut_aa"].astype(str)
    print(f"      MAPS variants with VariationID: {len(maps):,}", flush=True)

    # EVEE `variant_id` uses 0-based GRCh38 coordinates (pos0 = VCF_1based_pos - 1).
    # Build exact 1-based lookup key `chr:pos1:ref:alt` for VCF and GENCODE GTF matching!
    vid_parts_init = evee["variant_id"].str.split(":", expand=True)
    evee["chrom"] = vid_parts_init[0]
    evee["genomic_pos"] = vid_parts_init[1].astype(np.int64) + 1
    evee["ref_nt"] = vid_parts_init[2]
    evee["alt_nt"] = vid_parts_init[3]
    evee["vcf_key"] = (
        evee["chrom"] + ":" + evee["genomic_pos"].astype(str) + ":" + evee["ref_nt"] + ":" + evee["alt_nt"]
    )

    evee_key_set = set(evee["vcf_key"].tolist())
    print(f"[2/6] Streaming ClinVar GRCh38 VCF to map {len(evee_key_set):,} EVEE missense SNVs (1-based) -> VariationID...", flush=True)
    vcf_rows: list[tuple[str, int, str]] = []
    vcf_path = raw_dir / "clinvar" / "clinvar.vcf.gz"
    rev_re = re.compile(r"CLNREVSTAT=([^;]+)")
    with gzip.open(vcf_path, "rt", encoding="utf-8", errors="ignore") as fh:
        for line in fh:
            if line.startswith("#"):
                continue
            parts = line.split("\t", 8)
            if len(parts) < 8:
                continue
            chrom = parts[0] if parts[0].startswith("chr") else f"chr{parts[0]}"
            vkey = f"{chrom}:{parts[1]}:{parts[3]}:{parts[4]}"
            if vkey not in evee_key_set:
                continue
            if not parts[2].isdigit():
                continue
            rm = rev_re.search(parts[7])
            revstat = rm.group(1) if rm else ""
            vcf_rows.append((vkey, int(parts[2]), revstat))

    vcf_df = pd.DataFrame(vcf_rows, columns=["vcf_key", "VariationID", "clinvar_revstat"]).drop_duplicates("vcf_key")
    print(f"      Matched {len(vcf_df):,} EVEE missense SNVs in ClinVar GRCh38 VCF.", flush=True)

    # Join EVEE <-> ClinVar VCF <-> MAPS (exact VariationID primary key)
    joined = evee.merge(vcf_df, on="vcf_key", how="inner").merge(
        maps[["VariationID", "protein_id", "pos1", "wt_aa", "mut_aa", "mutant", "seq_len", "stars"]].drop_duplicates("VariationID"),
        on="VariationID",
        how="inner",
    )
    print(f"      Joined EVEE + ClinVar + MAPS: {len(joined):,} missense variants across {joined['protein_id'].nunique():,} RefSeq proteins.", flush=True)

    # 3. Load ProteinGym v1.3 Clinical Zero-Shot scores for matched proteins
    print("[3/6] Loading ProteinGym v1.3 clinical zero-shot protein model scores...", flush=True)
    needed_proteins = set(joined["protein_id"].unique().tolist())
    pg_cols = [
        "protein", "mutant", "DMS_bin_score",
        "ESM1b", "GEMME", "EVE", "PoET", "TranceptEVE_L",
        "PrimateAI", "REVEL", "CADD", "SIFT", "PolyPhen2 (HDIV)",
    ]
    pg_frames: list[pd.DataFrame] = []
    clin_zip = raw_dir / "proteingym_v1.3" / "zero_shot_clinical_substitutions_scores.zip"
    with zipfile.ZipFile(clin_zip, "r") as zf:
        for name in zf.namelist():
            if not name.endswith(".csv"):
                continue
            stem = Path(name).stem
            if stem not in needed_proteins:
                continue
            raw_b = zf.read(name)
            hdr = pd.read_csv(io.BytesIO(raw_b), nrows=0).columns.tolist()
            use = [c for c in pg_cols if c in hdr]
            df_p = pd.read_csv(io.BytesIO(raw_b), usecols=use)
            pg_frames.append(df_p)

    pg_df = pd.concat(pg_frames, ignore_index=True).rename(
        columns={"protein": "protein_id", "PolyPhen2 (HDIV)": "PolyPhen2_HDIV"}
    )
    pg_df = pg_df.drop_duplicates(subset=["protein_id", "mutant"])
    print(f"      Loaded ProteinGym clinical rows for {pg_df['protein_id'].nunique():,} matched RefSeq proteins ({len(pg_df):,} variants).", flush=True)

    full = joined.merge(pg_df, on=["protein_id", "mutant"], how="inner")
    # Sanity check: ensure ClinVar label in EVEE matches ProteinGym DMS_bin_score
    full["pg_label"] = (full["DMS_bin_score"] == "Pathogenic").astype(int)
    agree_rate = float((full["label"] == full["pg_label"]).mean())
    print(f"      Exact 4-way join: {len(full):,} missense variants across {full['gene_name'].nunique():,} genes (label agreement={agree_rate:.4f}).", flush=True)
    # Keep strictly concordant ClinVar labels only (no ambiguous/conflicting label reclassifications!)
    full = full[full["label"] == full["pg_label"]].copy().reset_index(drop=True)
    print(f"      Strictly label-concordant cohort: {len(full):,} missense variants across {full['gene_name'].nunique():,} genes.", flush=True)

    # 4. Orient all protein models cleanly so HIGHER = MORE PATHOGENIC (matching evo2_mean_probe and label=1)
    model_signs: dict[str, float] = {}
    for col in ["ESM1b", "GEMME", "EVE", "PoET", "TranceptEVE_L", "PrimateAI", "REVEL", "CADD", "SIFT", "PolyPhen2_HDIV"]:
        if col in full.columns:
            oriented, sign = orient_higher_pathogenic(
                full[col].to_numpy(dtype=np.float64),
                full["label"].to_numpy(dtype=np.float64),
            )
            full[f"{col}_path"] = oriented
            # Percentile rank across the cohort in [0, 1] (higher = more pathogenic)
            mask = np.isfinite(oriented)
            pct = np.full(len(full), np.nan, dtype=np.float64)
            pct[mask] = stats.rankdata(oriented[mask], method="average") / (mask.sum() + 1.0)
            full[f"pct_{col}"] = pct
            model_signs[col] = sign

    # EVEE percentile rank too
    ev_arr = full["evo2_mean_probe"].to_numpy(dtype=np.float64)
    full["pct_evo2"] = stats.rankdata(ev_arr, method="average") / (len(ev_arr) + 1.0)

    # Unsupervised protein consensus percentile (mean of available ESM1b, GEMME, EVE, PoET)
    prot_pct_cols = [c for c in ["pct_ESM1b", "pct_GEMME", "pct_EVE", "pct_PoET"] if c in full.columns]
    full["pct_protein_unsup_mean"] = np.nanmean(full[prot_pct_cols].to_numpy(dtype=np.float64), axis=1)
    full["pct_protein_unsup_max"] = np.nanmax(full[prot_pct_cols].to_numpy(dtype=np.float64), axis=1)
    full["dna_minus_protein_pct"] = full["pct_evo2"] - full["pct_protein_unsup_mean"]

    # 5. Compute exact GENCODE v46 internal exon-boundary splice distances & nucleotide/AA confounders
    print("[4/6] Computing exact GENCODE v46 internal exon-boundary splice distances...", flush=True)
    target_genes = set(full["gene_name"].unique().tolist())
    gene_geom = parse_gencode_internal_splice_junctions(
        raw_dir / "gencode" / "gencode.v46.basic.annotation.gtf.gz",
        target_genes,
    )
    print(f"      Resolved canonical GENCODE v46 exon structure for {len(gene_geom)}/{len(target_genes)} genes.", flush=True)

    # Use already-converted 1-based chrom, genomic_pos, ref_nt, alt_nt from above
    full["gc_delta"] = (
        full["alt_nt"].isin(["G", "C"]).astype(int) - full["ref_nt"].isin(["G", "C"]).astype(int)
    )
    full["is_transition"] = (
        ((full["ref_nt"] == "A") & (full["alt_nt"] == "G"))
        | ((full["ref_nt"] == "G") & (full["alt_nt"] == "A"))
        | ((full["ref_nt"] == "C") & (full["alt_nt"] == "T"))
        | ((full["ref_nt"] == "T") & (full["alt_nt"] == "C"))
    ).astype(int)
    full["blosum62"] = [BLOSUM62.get((w, m), 0.0) for w, m in zip(full["wt_aa"], full["mut_aa"], strict=False)]
    full["grantham_dist"] = [grantham_distance(w, m) for w, m in zip(full["wt_aa"], full["mut_aa"], strict=False)]

    geom_res = [
        compute_splice_geometry(g, int(p), gene_geom)
        for g, p in zip(full["gene_name"], full["genomic_pos"], strict=False)
    ]
    full["dist_to_splice_bp"] = [r[0] for r in geom_res]
    full["dist_to_donor_bp"] = [r[1] for r in geom_res]
    full["dist_to_acceptor_bp"] = [r[2] for r in geom_res]
    full["exon_len_bp"] = [r[3] for r in geom_res]
    full["n_exons"] = [r[4] for r in geom_res]
    full["strand"] = [r[5] for r in geom_res]
    full["is_splice_boundary_3bp"] = ((full["dist_to_splice_bp"] >= 0) & (full["dist_to_splice_bp"] <= 3)).astype(int)
    full["is_splice_proximal_10bp"] = ((full["dist_to_splice_bp"] >= 0) & (full["dist_to_splice_bp"] <= 10)).astype(int)
    full["is_splice_donor_1bp"] = ((full["dist_to_donor_bp"] >= 0) & (full["dist_to_donor_bp"] <= 1)).astype(int)

    # 6. Build Pfam-paralog-disjoint Exploration vs Validation split layered cleanly on EVEE folds
    print("[5/6] Building Pfam-paralog homology clusters for ClinVar genes...", flush=True)
    pfam_map = fetch_human_gene_pfam_map(
        sorted(target_genes),
        repo_root / "data" / "cache" / "uniprot" / "clinvar_human_gene_pfam.json",
    )
    # Connected components by shared Pfam domain so NO paralogs split across exploration/validation!
    parent = {g: g for g in target_genes}

    def find(x: str) -> str:
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    def union(a: str, b: str) -> None:
        ra, rb = find(a), find(b)
        if ra != rb:
            if ra < rb:
                parent[rb] = ra
            else:
                parent[ra] = rb

    by_pfam: dict[str, list[str]] = defaultdict(list)
    for g in sorted(target_genes):
        for pf in pfam_map.get(g, []):
            by_pfam[pf].append(g)
    for grp in by_pfam.values():
        for other in grp[1:]:
            union(grp[0], other)

    comp_map: dict[str, str] = {}
    roots = sorted({find(g) for g in target_genes})
    root_to_id = {r: f"CVCL_{i:04d}" for i, r in enumerate(roots, start=1)}
    for g in target_genes:
        comp_map[g] = root_to_id[find(g)]

    full["gene_homology_cluster"] = full["gene_name"].map(comp_map)

    # Assign each homology cluster strictly to exploration (EVEE folds {0,1} majority) or validation ({2,3,4})
    # guaranteeing ZERO Pfam/paralog AND ZERO gene overlap!
    cluster_fold_mode = (
        full.groupby("gene_homology_cluster")["full_gene_mean_fold"]
        .agg(lambda s: int(np.mean(s.isin([0, 1])) >= 0.5))
        .to_dict()
    )
    full["split"] = full["gene_homology_cluster"].map(
        lambda c: "exploration" if cluster_fold_mode[c] == 1 else "validation"
    )

    # Verify zero homology & gene overlap!
    exp_cl = full.loc[full["split"] == "exploration", "gene_homology_cluster"].tolist()
    val_cl = full.loc[full["split"] == "validation", "gene_homology_cluster"].tolist()
    ctrl_cl = verify_homology_disjoint_split({"exploration": exp_cl, "validation": val_cl})
    assert ctrl_cl.passed, f"ClinVar homology leakage: {ctrl_cl.details}"

    out_path = proc_dir / "clinvar_dna_vs_protein.csv.gz"
    full.to_csv(out_path, index=False, compression="gzip")

    tracked_dir = repo_root / "case_studies" / "campaign01_splits"
    tracked_dir.mkdir(parents=True, exist_ok=True)
    gene_split_df = (
        full[["gene_name", "protein_id", "gene_homology_cluster", "full_gene_mean_fold", "split"]]
        .drop_duplicates()
        .sort_values(["split", "gene_homology_cluster", "gene_name"])
    )
    gene_split_df.to_csv(tracked_dir / "clinvar_homology_split.csv", index=False)

    summary = {
        "n_variants": int(len(full)),
        "n_pathogenic": int(full["label"].sum()),
        "n_benign": int((full["label"] == 0).sum()),
        "n_genes": int(full["gene_name"].nunique()),
        "n_homology_clusters": int(full["gene_homology_cluster"].nunique()),
        "n_exploration_variants": int((full["split"] == "exploration").sum()),
        "n_validation_variants": int((full["split"] == "validation").sum()),
        "n_exploration_clusters": int(full.loc[full["split"] == "exploration", "gene_homology_cluster"].nunique()),
        "n_validation_clusters": int(full.loc[full["split"] == "validation", "gene_homology_cluster"].nunique()),
        "model_orientation_signs": model_signs,
        "gencode_mapped_fraction": float((full["dist_to_splice_bp"] >= 0).mean()),
    }
    (tracked_dir / "clinvar_homology_split_summary.json").write_text(
        json.dumps(summary, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    print("\n[6/6] === CLINVAR DNA vs PROTEIN TABLE BUILT ===")
    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
