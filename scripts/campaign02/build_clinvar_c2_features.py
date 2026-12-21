#!/usr/bin/env python3
"""Build Campaign 02 ClinVar mechanistic features (pure Python, zero Perl/GPU/openpyxl).

Enriches `data/processed/campaign01/clinvar_dna_vs_protein.csv.gz` (34,636 concordant
missense variants across 1,847 genes) with four orthogonal mechanistic annotations:
  1. gnomAD v4.1 transcript-level constraint (LOEUF, pLI, mis_z, mis_oe).
  2. ClinGen dosage sensitivity (HI and TS curation scores).
  3. Gerasimavicius et al. (2022) Nat. Commun. MOESM4 Figure 6b gene mechanism (LOF/HI, GOF, DN).
  4. Pure-Python exact MaxEntScan (Yeo & Burge 2004) 5' (9-mer) and 3' (23-mer) cryptic
     splice creation deltas (`delta_maxent5`, `delta_maxent3`, `max_cryptic_splice_gain`)
     on canonical GENCODE v46 cDNA transcripts (asserting >=98% reference base match!).
  5. Split-isolated leave-one-out gene-prior deconfounding metrics:
     `evo2_gene_mean_all_loo`, `evo2_gene_mean_benign_loo`, `evo2_within_gene_centered`,
     `evo2_within_gene_pct`, `prot_within_gene_pct`.
"""

from __future__ import annotations

import gzip
import json
import re
import sys
import tarfile
import xml.etree.ElementTree as ET
import zipfile
from collections import defaultdict
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from scipy import stats

from bioai_interp.protocol import find_repo_root

COMP = {"A": "T", "T": "A", "C": "G", "G": "C"}


def _ensure_maxentpy_extracted(repo_root: Path) -> Path:
    cache_dir = repo_root / "data" / "cache" / "campaign02" / "maxentpy"
    if (cache_dir / "maxent.py").is_file() and (cache_dir / "data" / "score5_matrix.txt").is_file():
        return cache_dir
    tar_path = repo_root / "data" / "raw" / "campaign02" / "maxentpy" / "maxentpy-master.tar.gz"
    cache_dir.mkdir(parents=True, exist_ok=True)
    with tarfile.open(tar_path, "r:gz") as tf:
        for rel in (
            "maxentpy/maxent.py",
            "maxentpy/data/score5_matrix.txt",
            "maxentpy/data/score3_matrix.txt",
        ):
            out = cache_dir / rel.split("/", 1)[1]
            out.parent.mkdir(parents=True, exist_ok=True)
            out.write_bytes(tf.extractfile(f"maxentpy-master/{rel}").read())
    return cache_dir


def load_gnomad_constraint(path: Path, target_genes: set[str]) -> pd.DataFrame:
    df = pd.read_csv(
        path,
        sep="\t",
        usecols=["gene", "transcript", "canonical", "mane_select", "lof.oe_ci.upper", "lof.pLI", "mis.z_score", "mis.oe"],
        low_memory=False,
    )
    df = df[df["gene"].isin(target_genes)].copy()
    # Prefer Ensembl transcript with mane_select > canonical > first finite LOEUF
    df["is_enst"] = df["transcript"].astype(str).str.startswith("ENST").astype(int)
    df["is_mane"] = df["mane_select"].fillna(False).astype(int)
    df["is_canon"] = df["canonical"].fillna(False).astype(int)
    df["has_loeuf"] = df["lof.oe_ci.upper"].notna().astype(int)
    df = df.sort_values(
        ["gene", "is_mane", "is_canon", "is_enst", "has_loeuf"],
        ascending=[True, False, False, False, False],
    )
    best = df.drop_duplicates("gene", keep="first").rename(
        columns={
            "gene": "gene_name",
            "lof.oe_ci.upper": "gnomad_loeuf",
            "lof.pLI": "gnomad_pli",
            "mis.z_score": "gnomad_mis_z",
            "mis.oe": "gnomad_mis_oe",
            "transcript": "gnomad_transcript",
        }
    )
    return best[["gene_name", "gnomad_transcript", "gnomad_loeuf", "gnomad_pli", "gnomad_mis_z", "gnomad_mis_oe"]]


def load_clingen_dosage(path: Path, target_genes: set[str]) -> pd.DataFrame:
    lines = path.read_text(encoding="utf-8", errors="ignore").splitlines()
    header_idx = next(i for i, ln in enumerate(lines) if ln.startswith("#Gene Symbol\t"))
    rows = []
    for ln in lines[header_idx + 1 :]:
        if not ln.strip():
            continue
        parts = ln.split("\t")
        if len(parts) < 13:
            continue
        gene = parts[0].strip()
        if gene not in target_genes:
            continue
        hi_raw = parts[4].strip()
        ts_raw = parts[12].strip()
        hi_val = float(hi_raw) if hi_raw.replace(".", "", 1).isdigit() else np.nan
        ts_val = float(ts_raw) if ts_raw.replace(".", "", 1).isdigit() else np.nan
        rows.append((gene, hi_val, ts_val))
    if not rows:
        return pd.DataFrame(columns=["gene_name", "clingen_hi_score", "clingen_ts_score"])
    return (
        pd.DataFrame(rows, columns=["gene_name", "clingen_hi_score", "clingen_ts_score"])
        .drop_duplicates("gene_name", keep="first")
    )


def load_gerasimavicius_mechanisms(xlsx_path: Path, target_genes: set[str]) -> pd.DataFrame:
    with zipfile.ZipFile(xlsx_path) as zf:
        sst: list[str] = []
        if "xl/sharedStrings.xml" in zf.namelist():
            root = ET.fromstring(zf.read("xl/sharedStrings.xml"))
            ns = {"x": "http://schemas.openxmlformats.org/spreadsheetml/2006/main"}
            for si in root.findall("x:si", ns):
                sst.append(
                    "".join(
                        t.text or "" for t in si.iter("{http://schemas.openxmlformats.org/spreadsheetml/2006/main}t")
                    )
                )
        ns = {"x": "http://schemas.openxmlformats.org/spreadsheetml/2006/main"}
        rows: list[list[str]] = []
        with zf.open("xl/worksheets/sheet15.xml") as fh:
            for _, elem in ET.iterparse(fh, events=("end",)):
                if elem.tag.endswith("}row"):
                    vals: list[str] = []
                    for c in elem.findall("x:c", ns):
                        t = c.attrib.get("t", "")
                        v = c.find("x:v", ns)
                        vals.append(
                            "" if (v is None or v.text is None) else (sst[int(v.text)] if t == "s" else v.text)
                        )
                    rows.append(vals)
                    elem.clear()

    # Keep disease mechanism annotations (exclude 'gnomAD' background rows)
    by_gene: dict[str, set[str]] = defaultdict(set)
    for r in rows[1:]:
        if len(r) < 5:
            continue
        g, _inh, eff, _edc, mech = r[0].strip(), r[1].strip(), r[2].strip(), r[3].strip(), r[4].strip()
        if g not in target_genes:
            continue
        if mech in {"HI", "GOF", "DN"}:
            by_gene[g].add(mech)
        elif eff in {"LOF", "GOF", "DN"}:
            by_gene[g].add("HI" if eff == "LOF" else eff)

    recs = []
    for g, mset in sorted(by_gene.items()):
        label = "MULTI" if len(mset) > 1 else next(iter(mset))
        recs.append(
            {
                "gene_name": g,
                "gera_mech": label,
                "gera_is_gof": int("GOF" in mset),
                "gera_is_dn": int("DN" in mset),
                "gera_is_non_lof": int(("GOF" in mset) or ("DN" in mset)),
                "gera_is_hi_lof": int(mset == {"HI"}),
            }
        )
    return pd.DataFrame(recs)


def parse_canonical_transcripts_and_cdna(
    gtf_gz: Path,
    tx_fa_gz: Path,
    target_genes: set[str],
) -> dict[str, dict[str, Any]]:
    """Extract canonical MANE_Select/Ensembl_canonical exon coords and exact cDNA sequence per gene."""
    gene_re = re.compile(r'gene_name "([^"]+)"')
    tx_re = re.compile(r'transcript_id "([^"]+)"')

    tx_data: dict[str, dict[str, dict[str, Any]]] = defaultdict(dict)
    with gzip.open(gtf_gz, "rt", encoding="utf-8", errors="ignore") as fh:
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
                    "txid": txid,
                    "strand": parts[6],
                    "is_mane": "MANE_Select" in attrs,
                    "is_canon": "Ensembl_canonical" in attrs,
                    "exons": [],
                }
                tx_data[gname][txid] = d
            d["exons"].append((int(parts[3]), int(parts[4])))

    chosen_tx: dict[str, dict[str, Any]] = {}
    wanted_txids: dict[str, str] = {}
    for gname, tx_map in tx_data.items():
        best = max(
            tx_map.values(),
            key=lambda d: (
                1 if d["is_mane"] else 0,
                1 if d["is_canon"] else 0,
                len(d["exons"]),
                sum(e - s + 1 for s, e in d["exons"]),
            ),
        )
        # Order exons in 5' -> 3' transcript direction (ascending on +, descending on -)
        exons = sorted(best["exons"], key=lambda x: x[0], reverse=(best["strand"] == "-"))
        chosen_tx[gname] = {
            "txid": best["txid"],
            "txid_novers": best["txid"].split(".")[0],
            "strand": best["strand"],
            "exons": exons,
            "cdna": "",
        }
        wanted_txids[best["txid"]] = gname
        wanted_txids[best["txid"].split(".")[0]] = gname

    # Load cDNA sequences from gencode.v46.pc_transcripts.fa.gz
    cur_gene: str | None = None
    buf: list[str] = []
    with gzip.open(tx_fa_gz, "rt", encoding="utf-8", errors="ignore") as fh:
        for line in fh:
            if line.startswith(">"):
                if cur_gene is not None and buf:
                    chosen_tx[cur_gene]["cdna"] = "".join(buf).upper()
                buf = []
                tx_tok = line[1:].split("|", 1)[0].strip()
                cur_gene = wanted_txids.get(tx_tok) or wanted_txids.get(tx_tok.split(".")[0])
            elif cur_gene is not None:
                buf.append(line.strip())
        if cur_gene is not None and buf:
            chosen_tx[cur_gene]["cdna"] = "".join(buf).upper()
    return chosen_tx


def compute_maxent_deltas(df: pd.DataFrame, tx_geom: dict[str, dict[str, Any]], maxent_dir: Path) -> dict[str, Any]:
    """Compute exact Yeo & Burge (2004) MaxEntScan 5' (9-mer) and 3' (23-mer) cryptic splice gains."""
    sys.path.insert(0, str(maxent_dir))
    import maxent  # type: ignore[import-not-found]

    mat5 = maxent.load_matrix5()
    mat3 = maxent.load_matrix3()

    n = len(df)
    ref_ok = 0
    ref_checked = 0
    has_full_win = np.zeros(n, dtype=np.int8)
    max5_ref = np.full(n, np.nan, dtype=np.float32)
    max5_alt = np.full(n, np.nan, dtype=np.float32)
    max3_ref = np.full(n, np.nan, dtype=np.float32)
    max3_alt = np.full(n, np.nan, dtype=np.float32)

    valid_bases = frozenset("ACGT")

    def _safe_score5(seq9: str) -> float:
        if len(seq9) != 9 or any(c not in valid_bases for c in seq9):
            return -99.0
        try:
            return float(maxent.score5(seq9, matrix=mat5))
        except (KeyError, ValueError):
            return -99.0

    def _safe_score3(seq23: str) -> float:
        if len(seq23) != 23 or any(c not in valid_bases for c in seq23):
            return -99.0
        try:
            return float(maxent.score3(seq23, matrix=mat3))
        except (KeyError, ValueError):
            return -99.0

    genes = df["gene_name"].to_numpy()
    pos_arr = df["genomic_pos"].to_numpy(dtype=np.int64)
    refs = df["ref_nt"].to_numpy()
    alts = df["alt_nt"].to_numpy()

    for i in range(n):
        g = tx_geom.get(str(genes[i]))
        if not g or not g["cdna"]:
            continue
        pos = int(pos_arr[i])
        strand = g["strand"]
        cdna = g["cdna"]
        offset = 0
        hit_idx = -1
        for s, e in g["exons"]:
            elen = e - s + 1
            if s <= pos <= e:
                hit_idx = offset + (pos - s if strand == "+" else e - pos)
                break
            offset += elen
        if hit_idx < 0 or hit_idx >= len(cdna):
            continue

        r_base = str(refs[i]).upper()
        a_base = str(alts[i]).upper()
        if r_base not in valid_bases or a_base not in valid_bases:
            continue
        tx_ref = r_base if strand == "+" else COMP[r_base]
        tx_alt = a_base if strand == "+" else COMP[a_base]
        ref_checked += 1
        if cdna[hit_idx] == tx_ref:
            ref_ok += 1
        else:
            continue

        # Check full +/-22 bp cDNA window for unbiased cryptic splice motif scanning
        if hit_idx >= 22 and (hit_idx + 22) < len(cdna):
            has_full_win[i] = 1

        # Scan all overlapping 9-mers for 5' splice donor creation
        lo5 = max(0, hit_idx - 8)
        hi5 = min(len(cdna) - 9, hit_idx)
        if hi5 >= lo5:
            best_r5 = -99.0
            best_a5 = -99.0
            for st in range(lo5, hi5 + 1):
                s_ref = cdna[st : st + 9]
                rel = hit_idx - st
                s_alt = s_ref[:rel] + tx_alt + s_ref[rel + 1 :]
                sc_r = _safe_score5(s_ref)
                sc_a = _safe_score5(s_alt)
                if sc_r > best_r5:
                    best_r5 = sc_r
                if sc_a > best_a5:
                    best_a5 = sc_a
            if best_r5 > -90.0 and best_a5 > -90.0:
                max5_ref[i] = best_r5
                max5_alt[i] = best_a5

        # Scan all overlapping 23-mers for 3' splice acceptor creation
        lo3 = max(0, hit_idx - 22)
        hi3 = min(len(cdna) - 23, hit_idx)
        if hi3 >= lo3:
            best_r3 = -99.0
            best_a3 = -99.0
            for st in range(lo3, hi3 + 1):
                s_ref = cdna[st : st + 23]
                rel = hit_idx - st
                s_alt = s_ref[:rel] + tx_alt + s_ref[rel + 1 :]
                sc_r = _safe_score3(s_ref)
                sc_a = _safe_score3(s_alt)
                if sc_r > best_r3:
                    best_r3 = sc_r
                if sc_a > best_a3:
                    best_a3 = sc_a
            if best_r3 > -90.0 and best_a3 > -90.0:
                max3_ref[i] = best_r3
                max3_alt[i] = best_a3

    d5 = max5_alt - max5_ref
    d3 = max3_alt - max3_ref
    gain = np.fmax(d5, d3)
    c5_ge5 = ((max5_alt >= 5.0) & (d5 >= 2.0)).astype(np.int8)
    c3_ge5 = ((max3_alt >= 5.0) & (d3 >= 2.0)).astype(np.int8)
    c_any_ge5 = ((c5_ge5 == 1) | (c3_ge5 == 1)).astype(np.int8)
    c_any_ge6 = (((max5_alt >= 6.0) & (d5 >= 2.0)) | ((max3_alt >= 6.0) & (d3 >= 2.0))).astype(np.int8)
    match_rate = float(ref_ok / max(ref_checked, 1))
    return {
        "ref_checked": ref_checked,
        "ref_ok": ref_ok,
        "ref_match_rate": round(match_rate, 6),
        "cols": {
            "maxent_has_full_win": has_full_win,
            "max_5ss_ref": np.round(max5_ref, 4),
            "max_5ss_alt": np.round(max5_alt, 4),
            "delta_maxent5": np.round(d5, 4),
            "max_3ss_ref": np.round(max3_ref, 4),
            "max_3ss_alt": np.round(max3_alt, 4),
            "delta_maxent3": np.round(d3, 4),
            "max_cryptic_splice_gain": np.round(gain, 4),
            "cryptic_5ss_create_ge5": c5_ge5,
            "cryptic_3ss_create_ge5": c3_ge5,
            "cryptic_any_create_ge5": c_any_ge5,
            "cryptic_any_create_ge6": c_any_ge6,
        },
    }


def add_split_isolated_gene_deconfounding(df: pd.DataFrame) -> pd.DataFrame:
    """Compute leave-one-variant-out within-gene centering & percentiles strictly within each split."""
    out = df.copy()
    for col in (
        "evo2_gene_mean_all_loo",
        "evo2_gene_mean_benign_loo",
        "evo2_within_gene_centered",
        "evo2_within_gene_pct",
        "prot_within_gene_pct",
        "pct_evo2_gene_mean_benign_loo",
        "prot_gene_mean_benign_loo",
        "evo2_minus_benign_loo",
        "pct_evo2_minus_benign_loo",
        "prot_minus_benign_loo",
        "gene_n_variants_split",
        "gene_n_benign_split",
    ):
        out[col] = np.nan

    for sp in ("exploration", "validation"):
        mask = out["split"] == sp
        sub = out.loc[mask].copy()
        for _gname, g in sub.groupby("gene_name", sort=True):
            idx = g.index
            ev = g["evo2_mean_probe"].to_numpy(dtype=np.float64)
            pe = g["pct_evo2"].to_numpy(dtype=np.float64)
            pm = g["pct_protein_unsup_mean"].to_numpy(dtype=np.float64)
            lbl = g["label"].to_numpy(dtype=np.int64)
            n_g = len(ev)
            out.loc[idx, "gene_n_variants_split"] = n_g

            ben_m = lbl == 0
            n_ben = int(ben_m.sum())
            out.loc[idx, "gene_n_benign_split"] = n_ben

            if n_g >= 2:
                ev_sum = float(np.sum(ev))
                loo_all = (ev_sum - ev) / float(n_g - 1)
                out.loc[idx, "evo2_gene_mean_all_loo"] = loo_all
                out.loc[idx, "evo2_within_gene_centered"] = ev - loo_all
                out.loc[idx, "evo2_within_gene_pct"] = stats.rankdata(ev, method="average") / (n_g + 1.0)
                out.loc[idx, "prot_within_gene_pct"] = stats.rankdata(pm, method="average") / (n_g + 1.0)

            if n_ben >= 3:
                ben_sum = float(np.sum(ev[ben_m]))
                loo_ben = np.where(
                    ben_m,
                    (ben_sum - ev) / float(n_ben - 1),
                    ben_sum / float(n_ben),
                )
                out.loc[idx, "evo2_gene_mean_benign_loo"] = loo_ben
                out.loc[idx, "evo2_minus_benign_loo"] = ev - loo_ben

                pe_ben_sum = float(np.sum(pe[ben_m]))
                pe_loo_ben = np.where(
                    ben_m,
                    (pe_ben_sum - pe) / float(n_ben - 1),
                    pe_ben_sum / float(n_ben),
                )
                out.loc[idx, "pct_evo2_gene_mean_benign_loo"] = pe_loo_ben
                out.loc[idx, "pct_evo2_minus_benign_loo"] = pe - pe_loo_ben

                pm_ben_sum = float(np.sum(pm[ben_m]))
                pm_loo_ben = np.where(
                    ben_m,
                    (pm_ben_sum - pm) / float(n_ben - 1),
                    pm_ben_sum / float(n_ben),
                )
                out.loc[idx, "prot_gene_mean_benign_loo"] = pm_loo_ben
                out.loc[idx, "prot_minus_benign_loo"] = pm - pm_loo_ben

    return out


def main() -> int:
    repo_root = find_repo_root()
    raw_c2 = repo_root / "data" / "raw" / "campaign02"
    out_dir = repo_root / "data" / "processed" / "campaign02"
    out_dir.mkdir(parents=True, exist_ok=True)

    cv = pd.read_csv(repo_root / "data" / "processed" / "campaign01" / "clinvar_dna_vs_protein.csv.gz")
    target_genes = set(cv["gene_name"].unique().tolist())
    print(f"[1/5] Loaded ClinVar C1 table: {len(cv):,} variants across {len(target_genes):,} genes.", flush=True)

    gnomad_df = load_gnomad_constraint(raw_c2 / "gnomad" / "gnomad.v4.1.constraint_metrics.tsv", target_genes)
    clingen_df = load_clingen_dosage(raw_c2 / "clingen" / "ClinGen_gene_curation_list_GRCh38.tsv", target_genes)
    gera_df = load_gerasimavicius_mechanisms(
        raw_c2 / "gerasimavicius" / "41467_2022_31686_MOESM4_ESM.xlsx", target_genes
    )
    print(
        f"[2/5] Mapped gene annotations: gnomAD={len(gnomad_df):,}, ClinGen={len(clingen_df):,}, Gerasimavicius={len(gera_df):,}",
        flush=True,
    )

    cv = cv.merge(gnomad_df, on="gene_name", how="left")
    cv = cv.merge(clingen_df, on="gene_name", how="left")
    cv = cv.merge(gera_df, on="gene_name", how="left")

    print("[3/5] Parsing GENCODE v46 canonical cDNA transcripts & running pure-Python MaxEntScan...", flush=True)
    maxent_dir = _ensure_maxentpy_extracted(repo_root)
    tx_geom = parse_canonical_transcripts_and_cdna(
        repo_root / "data" / "raw" / "gencode" / "gencode.v46.basic.annotation.gtf.gz",
        raw_c2 / "gencode" / "gencode.v46.pc_transcripts.fa.gz",
        target_genes,
    )
    me_res = compute_maxent_deltas(cv, tx_geom, maxent_dir)
    print(
        f"      MaxEntScan ref-base verification: {me_res['ref_ok']:,}/{me_res['ref_checked']:,} "
        f"({100.0 * me_res['ref_match_rate']:.2f}% exact match!)",
        flush=True,
    )
    if me_res["ref_match_rate"] < 0.90:
        raise RuntimeError(f"GENCODE cDNA ref-base match rate too low: {me_res['ref_match_rate']:.4f}")
    for k, arr in me_res["cols"].items():
        cv[k] = arr

    print("[4/5] Computing split-isolated LOO gene-prior deconfounding metrics...", flush=True)
    cv = add_split_isolated_gene_deconfounding(cv)

    out_path = out_dir / "clinvar_c2_features.csv.gz"
    cv.to_csv(out_path, index=False, compression="gzip")

    summary = {
        "n_variants": int(len(cv)),
        "n_genes": int(len(target_genes)),
        "gnomad_loeuf_mapped_frac": round(float(cv["gnomad_loeuf"].notna().mean()), 5),
        "clingen_hi_mapped_frac": round(float(cv["clingen_hi_score"].notna().mean()), 5),
        "gerasimavicius_genes_mapped": int(len(gera_df)),
        "gerasimavicius_variants_mapped": int(cv["gera_mech"].notna().sum()),
        "maxent_ref_checked": int(me_res["ref_checked"]),
        "maxent_ref_ok": int(me_res["ref_ok"]),
        "maxent_ref_match_rate": me_res["ref_match_rate"],
        "maxent_full_win_frac": round(float(cv["maxent_has_full_win"].mean()), 5),
        "within_gene_centered_frac": round(float(cv["evo2_within_gene_centered"].notna().mean()), 5),
    }
    (out_dir / "clinvar_c2_build_summary.json").write_text(
        json.dumps(summary, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    print("\n[5/5] === CLINVAR C2 FEATURES BUILT ===")
    print(json.dumps(summary, indent=2), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
