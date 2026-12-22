#!/usr/bin/env python3
"""Multi-seed Hurwitz-stable random-weight Evo 2 1B-Base & mutational-spectrum extractor.

Runs M=8 independent Hurwitz-stable random-weight Evo 2 1B-Base seeds across all
`in_cohort_7b == 1` variants (557 exploration / 1,115 validation = 1,672 total)
and extracts exact sense-strand 12-class SNV + CpG mutational-spectrum covariates
from `data/processed/campaign03/c3_cohort_seqs.csv.gz`.
"""

from __future__ import annotations

import argparse
import gc
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from transformers import AutoConfig, AutoModelForCausalLM

SCRIPT_DIR = Path(__file__).resolve().parent
REPO_ROOT = SCRIPT_DIR.parents[1]

RAND_SEEDS = [202611, 202612, 202613, 202614, 202615, 202616, 202617, 202618]


def _seq_log_probs(logits: torch.Tensor, input_ids: torch.Tensor) -> torch.Tensor:
    shift_logits = logits[:, :-1, :].float()
    shift_targets = input_ids[:, 1:]
    lp = F.log_softmax(shift_logits, dim=-1)
    tok_lp = lp.gather(dim=-1, index=shift_targets.unsqueeze(-1)).squeeze(-1)
    return F.pad(tok_lp, (1, 0), value=0.0)


@torch.inference_mode()
def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--pilot-exploration-only", action="store_true")
    parser.add_argument("--validation-only", action="store_true")
    parser.add_argument("--merge-with", type=str, default=None)
    parser.add_argument("--output-name", type=str, default="multiseed_rand_1b_scores.csv.gz")
    parser.add_argument("--batch-size", type=int, default=16)
    args = parser.parse_args()
    if args.pilot_exploration_only and args.validation_only:
        raise ValueError("Cannot pass both --pilot-exploration-only and --validation-only.")

    evo1b_dir = REPO_ROOT / "data" / "raw" / "campaign03" / "evo2_1b_base"
    proc3 = REPO_ROOT / "data" / "processed" / "campaign03"
    out_dir = REPO_ROOT / "data" / "processed" / "campaign04"
    out_dir.mkdir(parents=True, exist_ok=True)

    manifest = pd.read_csv(proc3 / "c3_cohort_manifest.csv.gz", low_memory=False)
    seqs = pd.read_csv(proc3 / "c3_cohort_seqs.csv.gz", low_memory=False)
    m = manifest[manifest["in_cohort_7b"] == 1].merge(
        seqs[["c3_idx", "ref_seq", "alt_seq"]], on="c3_idx", how="inner"
    ).sort_values("c3_idx").reset_index(drop=True)
    if args.pilot_exploration_only:
        m = m[m["split"] == "exploration"].reset_index(drop=True)
    elif args.validation_only:
        m = m[m["split"] == "validation"].reset_index(drop=True)

    n = len(m)
    seq_len = len(m["ref_seq"].iat[0])
    centers = m["sense_center_idx"].to_numpy(dtype=np.int32)
    ref_seqs = m["ref_seq"].tolist()
    alt_seqs = m["alt_seq"].tolist()

    # Exact sense-strand mutational-spectrum covariates
    ref_bases, alt_bases, mut_types, trinucs = [], [], [], []
    delta_gc, is_cpg_site, is_cpg_deam = [], [], []
    for rs, asq, c in zip(ref_seqs, alt_seqs, centers, strict=True):
        ci = int(c)
        rb = rs[ci].upper()
        ab = asq[ci].upper()
        ref_bases.append(rb)
        alt_bases.append(ab)
        mut_types.append(f"{rb}>{ab}")
        ctx = rs[max(0, ci - 1) : min(seq_len, ci + 2)].upper()
        trinucs.append(ctx)
        delta_gc.append((1 if ab in {"G", "C"} else 0) - (1 if rb in {"G", "C"} else 0))
        prev_b = rs[ci - 1].upper() if ci > 0 else "N"
        next_b = rs[ci + 1].upper() if ci + 1 < seq_len else "N"
        cpg = 1 if ((rb == "C" and next_b == "G") or (rb == "G" and prev_b == "C")) else 0
        is_cpg_site.append(cpg)
        deam = 1 if ((rb == "C" and ab == "T" and next_b == "G") or (rb == "G" and ab == "A" and prev_b == "C")) else 0
        is_cpg_deam.append(deam)

    out_df = pd.DataFrame({
        "c3_idx": m["c3_idx"].to_numpy(dtype=np.int32),
        "split": m["split"].to_numpy(),
        "ref_base": ref_bases,
        "alt_base": alt_bases,
        "mut_type": mut_types,
        "trinuc_context": trinucs,
        "delta_gc_base": delta_gc,
        "is_cpg_site": is_cpg_site,
        "is_cpg_deam": is_cpg_deam,
    })

    # Pre-tokenize on CPU once for speed
    all_ref_t = torch.tensor([list(s.encode("utf-8")) for s in ref_seqs], dtype=torch.long)
    all_alt_t = torch.tensor([list(s.encode("utf-8")) for s in alt_seqs], dtype=torch.long)

    rcfg = AutoConfig.from_pretrained(str(evo1b_dir), trust_remote_code=True)
    t_all = time.time()
    bs_cfg = int(args.batch_size)
    print(f"[RAND-MS] Running {len(RAND_SEEDS)} Hurwitz-stable random 1B seeds on n={n} variants (bs={bs_cfg})", flush=True)

    for s_idx, sd in enumerate(RAND_SEEDS):
        t0 = time.time()
        torch.manual_seed(sd)
        torch.cuda.manual_seed_all(sd)
        rm = AutoModelForCausalLM.from_config(rcfg, trust_remote_code=True)
        for name, param in rm.named_parameters():
            if name.endswith(".log_poles"):
                param.data.copy_(-param.data.abs() - 0.01)
        rm.to(device="cuda", dtype=torch.bfloat16).eval()

        dll_tot = np.empty(n, dtype=np.float32)
        dll_snv = np.empty(n, dtype=np.float32)
        for b0 in range(0, n, bs_cfg):
            b1 = min(n, b0 + bs_cfg)
            rid = all_ref_t[b0:b1].to("cuda", non_blocking=True)
            aid = all_alt_t[b0:b1].to("cuda", non_blocking=True)
            lpr = _seq_log_probs(rm(rid, output_hidden_states=False, use_cache=False).logits, rid).cpu()
            lpa = _seq_log_probs(rm(aid, output_hidden_states=False, use_cache=False).logits, aid).cpu()
            for j in range(b1 - b0):
                c = int(centers[b0 + j])
                dll_tot[b0 + j] = float((lpa[j, c:] - lpr[j, c:]).sum().item())
                dll_snv[b0 + j] = float((lpa[j, c] - lpr[j, c]).item())
            del rid, aid, lpr, lpa

        if not (np.isfinite(dll_tot).all() and np.isfinite(dll_snv).all()):
            raise RuntimeError(f"Non-finite values in random seed {sd}!")
        out_df[f"rand_s{sd}_dll_total"] = dll_tot
        out_df[f"rand_s{sd}_dll_snv"] = dll_snv
        del rm
        gc.collect()
        torch.cuda.empty_cache()
        print(f"[RAND-MS] seed {s_idx+1}/{len(RAND_SEEDS)} ({sd}) done in {time.time()-t0:.1f}s (total {time.time()-t_all:.1f}s)", flush=True)

    if args.merge_with:
        prev = pd.read_csv(out_dir / args.merge_with, low_memory=False)
        out_df = pd.concat([prev, out_df], ignore_index=True).drop_duplicates("c3_idx", keep="last").sort_values("c3_idx").reset_index(drop=True)
    out_path = out_dir / args.output_name
    out_df.to_csv(out_path, index=False, compression="gzip")
    print(f"[DONE] Saved {out_path} ({len(out_df)} rows)", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
