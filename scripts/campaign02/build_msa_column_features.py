#!/usr/bin/env python3
"""Stream ProteinGym v1.3 raw MSAs (DMS_msa_files.zip) to compute per-column gap/entropy features.

Computes exact alignment-column statistics aligned to 1-based `target_seq` positions (`pos1`)
without extracting the full multi-GB zip archive to disk.

CRITICAL A2M DETAIL: ProteinGym v1.3 `.a2m` files use fixed-width query-centered alignments
where BOTH uppercase letters (HMM match / focus columns) AND lowercase letters (non-focus
/ poorly covered columns, typically flexible tails or internal IDRs) are real residues of
`target_seq`. Both must be preserved so `pos1` aligns 1-to-1 with `target_seq` (verified
explicitly via WT amino-acid exact-match rate against `proteingym_site_table.csv.gz`).

Columns emitted:
  - `msa_n_seqs`: total sequences in MSA
  - `msa_col_is_focus_upper`: 1 if query residue is uppercase (match/focus column), 0 if lowercase
  - `msa_col_gap_frac`: fraction of sequences with `-` or `.` at column `pos1`
  - `msa_col_coverage`: 1 - msa_col_gap_frac
  - `msa_col_cov_rel_median`: msa_col_coverage - median(msa_col_coverage across protein)
  - `msa_col_shannon_entropy`: Shannon entropy (bits) of 20 standard AAs among non-gap residues
  - `msa_col_eff_aa`: 2 ** msa_col_shannon_entropy
  - `msa_col_wt_freq`: frequency of query WT AA among non-gap residues
  - `msa_col_insert_rate`: fraction of sequences with >=1 lowercase insertion immediately following column
"""

from __future__ import annotations

import json
import time
import zipfile
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from bioai_interp.protocol import find_repo_root

AA20 = "ACDEFGHIKLMNPQRSTVWY"
# Fast ASCII lookup table: 0..19 for standard AAs (upper & lower), 20 for gap ('-' or '.'), 21 for other alpha
_LUT = np.full(128, -1, dtype=np.int16)
for _i, _ch in enumerate(AA20):
    _LUT[ord(_ch)] = _i
    _LUT[ord(_ch.lower())] = _i
_LUT[ord("-")] = 20
_LUT[ord(".")] = 20
for _ch in "BJOUXZ":
    _LUT[ord(_ch)] = 21
    _LUT[ord(_ch.lower())] = 21


def _parse_a2m_streaming(
    raw_bytes: bytes,
    target_len: int,
    msa_start1: int,
    msa_end1: int,
) -> tuple[dict[str, np.ndarray] | None, str]:
    """Parse an A2M/A3M FASTA byte buffer into exact per-query-residue column counts."""
    lines = raw_bytes.splitlines()
    records: list[bytes] = []
    buf: list[bytes] = []
    for ln in lines:
        if ln.startswith(b">"):
            if buf:
                records.append(b"".join(buf))
                buf = []
        else:
            s = ln.strip()
            if s:
                buf.append(s)
    if buf:
        records.append(b"".join(buf))
    if not records:
        return None, "empty"

    q_bytes = np.frombuffer(records[0], dtype=np.uint8)
    q_len = int(q_bytes.size)
    n_seqs = len(records)
    same_len = all(len(rec) == q_len for rec in records)

    # All non-gap query residue columns (BOTH uppercase match and lowercase non-focus residues!)
    is_q_upper = (q_bytes >= 65) & (q_bytes <= 90)
    is_q_lower = (q_bytes >= 97) & (q_bytes <= 122)
    is_q_res = is_q_upper | is_q_lower
    q_res_cols = np.where(is_q_res)[0]
    L_q = int(q_res_cols.size)
    if L_q == 0:
        return None, "no_query_residues"

    q_res_chars = q_bytes[q_res_cols]
    is_focus_upper = is_q_upper[q_res_cols].astype(np.int8)
    q_wt_upper = np.where(q_res_chars >= 97, q_res_chars - 32, q_res_chars)

    counts = np.zeros((L_q, 22), dtype=np.int32)
    insert_counts = np.zeros(L_q, dtype=np.int32)

    if same_len:
        mode = "a2m_fixed"
        # Detect any non-query-residue columns between consecutive query residues (insertions relative to query)
        is_ins_between: list[tuple[int, int]] = []
        for k in range(L_q):
            start_i = int(q_res_cols[k]) + 1
            end_i = int(q_res_cols[k + 1]) if (k + 1 < L_q) else q_len
            is_ins_between.append((start_i, end_i))
        has_any_ins = any(e > s for s, e in is_ins_between)

        chunk_size = 512
        for start in range(0, n_seqs, chunk_size):
            end = min(n_seqs, start + chunk_size)
            mat = np.frombuffer(b"".join(records[start:end]), dtype=np.uint8).reshape(end - start, q_len)
            mmat = mat[:, q_res_cols]
            safe = np.where(mmat < 128, mmat, 0)
            codes = _LUT[safe]
            for c_val in range(22):
                counts[:, c_val] += np.sum(codes == c_val, axis=0, dtype=np.int32)
            if has_any_ins:
                for k, (si, ei) in enumerate(is_ins_between):
                    if ei > si:
                        seg = mat[:, si:ei]
                        insert_counts[k] += int(
                            np.sum(np.any(((seg >= 65) & (seg <= 90)) | ((seg >= 97) & (seg <= 122)), axis=1))
                        )
    else:
        mode = "a3m_var"
        # Variable-length A3M: match columns are uppercase or '-', lowercase are insertions
        is_q_match = is_q_upper | (q_bytes == 45)
        match_cols = np.where(is_q_match)[0]
        m_len = int(match_cols.size)
        m_counts = np.zeros((m_len, 22), dtype=np.int32)
        m_ins = np.zeros(m_len, dtype=np.int32)
        for rec in records:
            arr = np.frombuffer(rec, dtype=np.uint8)
            col_idx = 0
            ins_here = False
            for b in arr:
                if (97 <= b <= 122) or b == 46:
                    if 97 <= b <= 122:
                        ins_here = True
                    continue
                if col_idx >= m_len:
                    break
                if ins_here and col_idx > 0:
                    m_ins[col_idx - 1] += 1
                    ins_here = False
                code = _LUT[b] if b < 128 else 21
                m_counts[col_idx, code if code >= 0 else 21] += 1
                col_idx += 1
            if ins_here and 0 < col_idx <= m_len:
                m_ins[col_idx - 1] += 1
        # Map match columns onto q_res_cols where query is uppercase
        upper_idx = np.where(is_focus_upper == 1)[0]
        take = min(int(upper_idx.size), m_len)
        counts[upper_idx[:take], :] = m_counts[:take, :]
        insert_counts[upper_idx[:take]] = m_ins[:take]
        # Non-match lowercase query columns have full gap by A3M definition
        lower_idx = np.where(is_focus_upper == 0)[0]
        counts[lower_idx, 20] = n_seqs

    gap_cnt = counts[:, 20].astype(np.float64)
    aa20_cnt = counts[:, :20].astype(np.float64)
    nongap_aa20 = np.sum(aa20_cnt, axis=1)
    total = np.full(L_q, float(n_seqs), dtype=np.float64)

    gap_frac = np.clip(gap_cnt / np.maximum(total, 1.0), 0.0, 1.0)
    coverage = 1.0 - gap_frac
    med_cov = float(np.median(coverage))
    cov_rel = coverage - med_cov

    probs = aa20_cnt / np.maximum(nongap_aa20[:, None], 1.0)
    with np.errstate(divide="ignore", invalid="ignore"):
        log_p = np.where(probs > 0.0, np.log2(probs), 0.0)
    entropy = -np.sum(probs * log_p, axis=1)
    entropy = np.where(nongap_aa20 > 0, entropy, np.nan)
    eff_aa = np.where(np.isfinite(entropy), 2.0 ** entropy, np.nan)

    wt_freq = np.full(L_q, np.nan, dtype=np.float64)
    for k in range(L_q):
        qb = int(q_wt_upper[k])
        qc = int(_LUT[qb]) if qb < 128 else -1
        if 0 <= qc < 20 and nongap_aa20[k] > 0:
            wt_freq[k] = aa20_cnt[k, qc] / nongap_aa20[k]

    insert_rate = np.clip(insert_counts.astype(np.float64) / np.maximum(total, 1.0), 0.0, 1.0)

    out_start = max(1, int(msa_start1))
    use_len = min(L_q, max(0, target_len - out_start + 1))
    if msa_end1 >= msa_start1 and (msa_end1 - msa_start1 + 1) == L_q:
        use_len = L_q
    pos1 = np.arange(out_start, out_start + use_len, dtype=np.int32)
    q_wt_str = [chr(int(c)) for c in q_wt_upper[:use_len]]

    return {
        "pos1": pos1,
        "q_wt_aa": np.array(q_wt_str, dtype=object),
        "msa_n_seqs": np.full(use_len, n_seqs, dtype=np.int32),
        "msa_col_is_focus_upper": is_focus_upper[:use_len],
        "msa_col_gap_frac": np.round(gap_frac[:use_len], 5),
        "msa_col_coverage": np.round(coverage[:use_len], 5),
        "msa_col_cov_rel_median": np.round(cov_rel[:use_len], 5),
        "msa_col_shannon_entropy": np.round(entropy[:use_len], 5),
        "msa_col_eff_aa": np.round(eff_aa[:use_len], 4),
        "msa_col_wt_freq": np.round(wt_freq[:use_len], 5),
        "msa_col_insert_rate": np.round(insert_rate[:use_len], 5),
    }, mode


def main() -> int:
    repo_root = find_repo_root()
    msa_zip = repo_root / "data" / "raw" / "campaign02" / "proteingym" / "DMS_msa_files.zip"
    if not msa_zip.is_file():
        raise FileNotFoundError(f"Missing {msa_zip}; run fetch_c2_data.py first.")

    dms_ref = pd.read_csv(repo_root / "data" / "raw" / "proteingym_v1.3" / "DMS_substitutions.csv")
    out_dir = repo_root / "data" / "processed" / "campaign02"
    out_dir.mkdir(parents=True, exist_ok=True)

    msa_cache: dict[tuple[str, int, int, int], tuple[dict[str, np.ndarray] | None, str]] = {}
    frames: list[pd.DataFrame] = []
    mode_counts: dict[str, int] = {}
    t0 = time.time()

    with zipfile.ZipFile(msa_zip, "r") as zf:
        by_name: dict[str, str] = {}
        for name in zf.namelist():
            bn = Path(name).name
            if bn:
                by_name[bn] = name
                by_name[bn.lower()] = name

        print(f"Indexed {len(by_name) // 2} files in DMS_msa_files.zip. Processing {len(dms_ref)} ProteinGym assays...", flush=True)
        n_missing = 0
        for idx, row in dms_ref.iterrows():
            dms_id = str(row["DMS_id"])
            mfile = str(row["MSA_filename"]).strip()
            mstart = int(row["MSA_start"]) if pd.notna(row["MSA_start"]) else 1
            mend = int(row["MSA_end"]) if pd.notna(row["MSA_end"]) else int(row["seq_len"])
            seq_len = int(row["seq_len"])
            ckey = (mfile, mstart, mend, seq_len)

            if ckey not in msa_cache:
                member = by_name.get(mfile) or by_name.get(Path(mfile).name) or by_name.get(Path(mfile).name.lower())
                if member is None:
                    msa_cache[ckey] = (None, "missing")
                else:
                    parsed, mode = _parse_a2m_streaming(zf.read(member), seq_len, mstart, mend)
                    msa_cache[ckey] = (parsed, mode)
                    mode_counts[mode] = mode_counts.get(mode, 0) + 1

            parsed, _ = msa_cache[ckey]
            if parsed is None:
                n_missing += 1
                continue
            df_m = pd.DataFrame(parsed)
            df_m.insert(0, "DMS_id", dms_id)
            frames.append(df_m)

            if (idx + 1) % 40 == 0 or (idx + 1) == len(dms_ref):
                print(
                    f"  [{idx + 1:3d}/{len(dms_ref)}] unique_msas={len(msa_cache)} missing={n_missing} modes={mode_counts} ({time.time() - t0:.1f}s)",
                    flush=True,
                )

    out_df = pd.concat(frames, ignore_index=True)

    # Verify exact coverage AND WT-AA coordinate match against Campaign 01 site table
    c1_sites = pd.read_csv(
        repo_root / "data" / "processed" / "campaign01" / "proteingym_site_table.csv.gz",
        usecols=["DMS_id", "pos1", "wt_aa"],
    )
    matched = c1_sites.merge(
        out_df[["DMS_id", "pos1", "q_wt_aa", "msa_col_gap_frac", "msa_col_is_focus_upper"]],
        on=["DMS_id", "pos1"],
        how="left",
    )
    cov_frac = float(matched["msa_col_gap_frac"].notna().mean())
    valid_wt = matched[matched["q_wt_aa"].notna() & matched["wt_aa"].notna()]
    wt_match_rate = float((valid_wt["q_wt_aa"].astype(str).str.upper() == valid_wt["wt_aa"].astype(str).str.upper()).mean())
    focus_lower_frac = float((matched["msa_col_is_focus_upper"] == 0).mean())

    # Drop temporary verification column before saving
    out_df.drop(columns=["q_wt_aa"]).to_csv(
        out_dir / "proteingym_msa_col_features.csv.gz", index=False, compression="gzip"
    )

    summary: dict[str, Any] = {
        "n_assays_ref": int(len(dms_ref)),
        "n_assays_missing_msa": int(n_missing),
        "n_unique_msas_parsed": int(sum(v[0] is not None for v in msa_cache.values())),
        "msa_parse_modes": mode_counts,
        "n_msa_col_rows": int(len(out_df)),
        "c1_site_rows": int(len(c1_sites)),
        "c1_site_coverage_frac": round(cov_frac, 6),
        "wt_aa_match_rate": round(wt_match_rate, 6),
        "c1_sites_focus_lowercase_frac": round(focus_lower_frac, 5),
        "runtime_seconds": round(time.time() - t0, 1),
    }
    (out_dir / "proteingym_msa_col_summary.json").write_text(
        json.dumps(summary, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    print("\n=== MSA COLUMN FEATURES BUILT ===")
    print(json.dumps(summary, indent=2), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
