#!/usr/bin/env python3
"""Re-run Hurwitz-stable untrained random-weight Evo 2 1B-Base control.

The default `Evo2HyenaMixer.__init__` initializes `log_poles = randn * 0.02`,
so positive poles cause `exp(+0.02 * 1024)` to explode to Inf in Layer 2 (HCL).
This script enforces Hurwitz stability (`log_poles = -abs(log_poles) - 0.01`,
so every pole decays exponentially like real trained StripedHyena-2 systems)
and re-runs ALL 3,270 variants, saving finite fp32-clamped-to-fp16 activations
and exact zero-shot ΔLL in `evo2_1b_rand_stable.{npz,csv.gz}`.
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from transformers import AutoConfig, AutoModelForCausalLM

SCRIPT_DIR = Path(__file__).resolve().parent
REPO_ROOT = SCRIPT_DIR.parents[1]


def _seq_log_probs(logits: torch.Tensor, input_ids: torch.Tensor) -> torch.Tensor:
    shift_logits = logits[:, :-1, :].float()
    shift_targets = input_ids[:, 1:]
    lp = F.log_softmax(shift_logits, dim=-1)
    tok_lp = lp.gather(dim=-1, index=shift_targets.unsqueeze(-1)).squeeze(-1)
    return F.pad(tok_lp, (1, 0), value=0.0)


@torch.inference_mode()
def main() -> int:
    seed = 202607
    batch_size = 8
    evo1b_dir = REPO_ROOT / "data" / "raw" / "campaign03" / "evo2_1b_base"
    proc_dir = REPO_ROOT / "data" / "processed" / "campaign03"
    manifest = pd.read_csv(proc_dir / "c3_cohort_manifest.csv.gz", low_memory=False)
    seqs = pd.read_csv(proc_dir / "c3_cohort_seqs.csv.gz", low_memory=False)
    m = manifest[manifest["in_cohort_1b"] == 1].merge(
        seqs[["c3_idx", "ref_seq", "alt_seq"]], on="c3_idx", how="inner"
    ).sort_values("c3_idx").reset_index(drop=True)

    n = len(m)
    seq_len = len(m["ref_seq"].iat[0])
    centers = m["sense_center_idx"].to_numpy(dtype=np.int32)
    ref_seqs = m["ref_seq"].tolist()
    alt_seqs = m["alt_seq"].tolist()

    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    rcfg = AutoConfig.from_pretrained(str(evo1b_dir), trust_remote_code=True)
    rmodel = AutoModelForCausalLM.from_config(rcfg, trust_remote_code=True)
    # Enforce Hurwitz stability on HCL IIR poles (negative real log_poles)
    n_fixed = 0
    for name, param in rmodel.named_parameters():
        if name.endswith(".log_poles"):
            param.data.copy_(-param.data.abs() - 0.01)
            n_fixed += 1
    rmodel.to(device="cuda", dtype=torch.bfloat16).eval()
    print(f"[RAND-1B] Built Hurwitz-stable random Evo 2 1B (fixed {n_fixed} HCL log_poles tensors)", flush=True)

    num_layers = int(rcfg.num_layers)
    hidden = int(rcfg.hidden_size)
    rand_h_ref_win = np.empty((n, num_layers, hidden), dtype=np.float16)
    rand_dh_causal16 = np.empty((n, num_layers, hidden), dtype=np.float16)
    dll_total = np.empty(n, dtype=np.float32)
    dll_local32 = np.empty(n, dtype=np.float32)
    dll_snv = np.empty(n, dtype=np.float32)

    t0 = time.time()
    for b0 in range(0, n, batch_size):
        b1 = min(n, b0 + batch_size)
        bs = b1 - b0
        ref_ids = torch.tensor([list(s.encode("utf-8")) for s in ref_seqs[b0:b1]], dtype=torch.long, device="cuda")
        alt_ids = torch.tensor([list(s.encode("utf-8")) for s in alt_seqs[b0:b1]], dtype=torch.long, device="cuda")
        c_arr = centers[b0:b1]

        out_r = rmodel(ref_ids, output_hidden_states=True, use_cache=False)
        lp_r = _seq_log_probs(out_r.logits, ref_ids).cpu()
        ref_16_list = []
        for li in range(num_layers):
            hr = out_r.hidden_states[li + 1]
            r16_b = []
            for j in range(bs):
                c = int(c_arr[j])
                w0, w1 = max(0, c - 64), min(seq_len, c + 65)
                c16 = min(seq_len, c + 16)
                rv_w = hr[j, w0:w1].float().mean(dim=0).clamp(-65000.0, 65000.0).cpu()
                rand_h_ref_win[b0 + j, li] = rv_w.to(torch.float16).numpy()
                r16_b.append(hr[j, c:c16].float().cpu())
            ref_16_list.append(r16_b)
        del out_r

        out_a = rmodel(alt_ids, output_hidden_states=True, use_cache=False)
        lp_a = _seq_log_probs(out_a.logits, alt_ids).cpu()
        for j in range(bs):
            c = int(c_arr[j])
            c_end32 = min(seq_len, c + 33)
            dll_total[b0 + j] = float((lp_a[j, c:] - lp_r[j, c:]).sum().item())
            dll_local32[b0 + j] = float((lp_a[j, c:c_end32] - lp_r[j, c:c_end32]).sum().item())
            dll_snv[b0 + j] = float((lp_a[j, c] - lp_r[j, c]).item())
        for li in range(num_layers):
            ha = out_a.hidden_states[li + 1]
            for j in range(bs):
                c = int(c_arr[j])
                c16 = min(seq_len, c + 16)
                dv = (ha[j, c:c16].float().cpu() - ref_16_list[li][j]).mean(dim=0).clamp(-65000.0, 65000.0)
                rand_dh_causal16[b0 + j, li] = dv.to(torch.float16).numpy()
        del out_a, ref_16_list, lp_r, lp_a, ref_ids, alt_ids

        if (b0 // batch_size) % 40 == 0 or b1 == n:
            el = time.time() - t0
            print(f"[RAND-1B] {b1}/{n} ({el:.1f}s, {1000*el/b1:.1f} ms/var)", flush=True)

    # Verify ALL finite!
    n_bad_rw = int((~np.isfinite(rand_h_ref_win)).sum())
    n_bad_dh = int((~np.isfinite(rand_dh_causal16)).sum())
    n_bad_ll = int((~np.isfinite(dll_total)).sum())
    print(f"[RAND-1B] Finiteness check: bad_rw={n_bad_rw}, bad_dh={n_bad_dh}, bad_ll={n_bad_ll}", flush=True)
    if n_bad_rw > 0 or n_bad_dh > 0 or n_bad_ll > 0:
        raise RuntimeError(f"Non-finite values in Hurwitz-stable random 1B! rw={n_bad_rw}, dh={n_bad_dh}, ll={n_bad_ll}")

    np.savez(
        proc_dir / "evo2_1b_rand_stable.npz",
        c3_idx=m["c3_idx"].to_numpy(dtype=np.int32),
        rand_h_ref_win=rand_h_ref_win,
        rand_dh_causal16=rand_dh_causal16,
    )
    pd.DataFrame({
        "c3_idx": m["c3_idx"].to_numpy(dtype=np.int32),
        "variant_id": m["variant_id"],
        "split": m["split"],
        "rand_1b_dll_total": dll_total,
        "rand_1b_dll_local32": dll_local32,
        "rand_1b_dll_snv": dll_snv,
    }).to_csv(proc_dir / "evo2_1b_rand_stable_scores.csv.gz", index=False, compression="gzip")
    (proc_dir / "evo2_1b_rand_stable_summary.json").write_text(
        json.dumps({"n_variants": n, "seed": seed, "n_fixed_hcl_poles": n_fixed, "all_finite": True}, indent=2) + "\n",
        encoding="utf-8",
    )
    print("[DONE] Saved evo2_1b_rand_stable.{npz,csv.gz}", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
