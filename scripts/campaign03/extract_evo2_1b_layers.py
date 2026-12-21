#!/usr/bin/env python3
"""Extract all 25 layers of Evo 2 1B-Base + untrained random-weight control.

Runs in isolated `uv run --no-project --python 3.12 --with torch --with safetensors
--with transformers --with numpy --with pandas` on RTX 5070 GPU.

Saves:
  - `data/processed/campaign03/evo2_1b_scores.csv.gz` (per-variant zero-shot ΔLL & norms)
  - `data/processed/campaign03/evo2_1b_layer_acts.npz` (fp16 h_ref_win, dh_center,
    dh_causal16 across all 25 layers + untrained random-weight 1B control)
"""

from __future__ import annotations

import argparse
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
    """Return per-position causal log-prob of token t given <t: shape [B, L]."""
    # logits[:, t, :] predicts input_ids[:, t + 1]
    shift_logits = logits[:, :-1, :].float()
    shift_targets = input_ids[:, 1:]
    lp = F.log_softmax(shift_logits, dim=-1)
    tok_lp = lp.gather(dim=-1, index=shift_targets.unsqueeze(-1)).squeeze(-1)
    # Pad position 0 with 0.0 so index t corresponds directly to DNA position t
    return F.pad(tok_lp, (1, 0), value=0.0)


@torch.inference_mode()
def run_model_extraction(
    model: torch.nn.Module,
    ref_seqs: list[str],
    alt_seqs: list[str],
    centers: np.ndarray,
    *,
    batch_size: int = 16,
    label: str = "trained",
    device: str = "cuda",
) -> tuple[dict[str, np.ndarray], dict[str, np.ndarray]]:
    """Run ref/alt forward passes capturing all 25 decoder layers + exact ΔLL."""
    n = len(ref_seqs)
    seq_len = len(ref_seqs[0])
    num_layers = int(model.config.num_layers)
    hidden = int(model.config.hidden_size)

    h_ref_win = np.empty((n, num_layers, hidden), dtype=np.float16)
    h_ref_center = np.empty((n, num_layers, hidden), dtype=np.float16)
    dh_center = np.empty((n, num_layers, hidden), dtype=np.float16)
    dh_causal16 = np.empty((n, num_layers, hidden), dtype=np.float16)
    dh_center_norm = np.empty((n, num_layers), dtype=np.float32)
    dh_causal16_norm = np.empty((n, num_layers), dtype=np.float32)
    dh_center_cosdist = np.empty((n, num_layers), dtype=np.float32)

    ll_ref_total = np.empty(n, dtype=np.float32)
    ll_alt_total = np.empty(n, dtype=np.float32)
    dll_local32 = np.empty(n, dtype=np.float32)
    dll_snv = np.empty(n, dtype=np.float32)
    dll_full_seq = np.empty(n, dtype=np.float32)

    t0 = time.time()
    for b0 in range(0, n, batch_size):
        b1 = min(n, b0 + batch_size)
        bs = b1 - b0
        ref_ids = torch.tensor([list(s.encode("utf-8")) for s in ref_seqs[b0:b1]], dtype=torch.long, device=device)
        alt_ids = torch.tensor([list(s.encode("utf-8")) for s in alt_seqs[b0:b1]], dtype=torch.long, device=device)
        c_arr = centers[b0:b1]

        # Extract compact slices from ref immediately to CPU so VRAM stays <3.5 GB
        out_ref = model(ref_ids, output_hidden_states=True, use_cache=False)
        lp_ref = _seq_log_probs(out_ref.logits, ref_ids).cpu()
        hs_ref_raw = out_ref.hidden_states
        ref_slices_c: list[torch.Tensor] = []
        ref_slices_16: list[torch.Tensor] = []
        for li in range(num_layers):
            hr = hs_ref_raw[li + 1]  # [B, L, H]
            rc_list = []
            r16_list = []
            for j in range(bs):
                c = int(c_arr[j])
                w0, w1 = max(0, c - 64), min(seq_len, c + 65)
                c16 = min(seq_len, c + 16)
                rv_w = hr[j, w0:w1].float().mean(dim=0).cpu()
                rv_c = hr[j, c].float().cpu()
                rv_16 = hr[j, c:c16].float().cpu()
                h_ref_win[b0 + j, li] = rv_w.to(torch.float16).numpy()
                h_ref_center[b0 + j, li] = rv_c.to(torch.float16).numpy()
                rc_list.append(rv_c)
                r16_list.append(rv_16)
            ref_slices_c.append(torch.stack(rc_list, dim=0))
            ref_slices_16.append(torch.stack(r16_list, dim=0))
        del out_ref, hs_ref_raw

        out_alt = model(alt_ids, output_hidden_states=True, use_cache=False)
        lp_alt = _seq_log_probs(out_alt.logits, alt_ids).cpu()
        hs_alt_raw = out_alt.hidden_states

        # Causal log-likelihood deltas (alt - ref, negative means alt is less likely / more damaging)
        for j in range(bs):
            c = int(c_arr[j])
            c_end32 = min(seq_len, c + 33)
            r_tot = float(lp_ref[j, c:].sum().item())
            a_tot = float(lp_alt[j, c:].sum().item())
            ll_ref_total[b0 + j] = r_tot
            ll_alt_total[b0 + j] = a_tot
            dll_local32[b0 + j] = float((lp_alt[j, c:c_end32] - lp_ref[j, c:c_end32]).sum().item())
            dll_snv[b0 + j] = float((lp_alt[j, c] - lp_ref[j, c]).item())
            dll_full_seq[b0 + j] = float((lp_alt[j, 1:] - lp_ref[j, 1:]).sum().item())

        for li in range(num_layers):
            ha = hs_alt_raw[li + 1]
            rc_mat = ref_slices_c[li]
            r16_mat = ref_slices_16[li]
            for j in range(bs):
                c = int(c_arr[j])
                c16 = min(seq_len, c + 16)
                rv_c = rc_mat[j]
                av_c = ha[j, c].float().cpu()
                av_16 = ha[j, c:c16].float().cpu()
                dv_c = av_c - rv_c
                dv_16 = (av_16 - r16_mat[j]).mean(dim=0)

                dh_center[b0 + j, li] = dv_c.to(torch.float16).numpy()
                dh_causal16[b0 + j, li] = dv_16.to(torch.float16).numpy()
                dh_center_norm[b0 + j, li] = float(dv_c.norm().item())
                dh_causal16_norm[b0 + j, li] = float(dv_16.norm().item())
                cos = float(F.cosine_similarity(rv_c.unsqueeze(0), av_c.unsqueeze(0), dim=-1).item())
                dh_center_cosdist[b0 + j, li] = 1.0 - cos

        del out_alt, hs_alt_raw, ref_slices_c, ref_slices_16, lp_ref, lp_alt, ref_ids, alt_ids
        if (b0 // batch_size) % 20 == 0 or b1 == n:
            elapsed = time.time() - t0
            print(f"[1B-{label}] {b1}/{n} variants ({elapsed:.1f}s, {1000*elapsed/b1:.1f} ms/var)", flush=True)

    scores = {
        "ll_ref_total": ll_ref_total,
        "ll_alt_total": ll_alt_total,
        "dll_total": ll_alt_total - ll_ref_total,
        "dll_local32": dll_local32,
        "dll_snv": dll_snv,
        "dll_full_seq": dll_full_seq,
        "dh_center_norm": dh_center_norm,
        "dh_causal16_norm": dh_causal16_norm,
        "dh_center_cosdist": dh_center_cosdist,
    }
    acts = {
        "h_ref_win": h_ref_win,
        "h_ref_center": h_ref_center,
        "dh_center": dh_center,
        "dh_causal16": dh_causal16,
    }
    return scores, acts


def main() -> int:
    parser = argparse.ArgumentParser(description="Extract Evo 2 1B-Base layer activations + random control.")
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--seed", type=int, default=202607)
    parser.add_argument("--skip-random", action="store_true")
    args = parser.parse_args()

    evo1b_dir = REPO_ROOT / "data" / "raw" / "campaign03" / "evo2_1b_base"
    proc_dir = REPO_ROOT / "data" / "processed" / "campaign03"
    manifest = pd.read_csv(proc_dir / "c3_cohort_manifest.csv.gz", low_memory=False)
    seqs = pd.read_csv(proc_dir / "c3_cohort_seqs.csv.gz", low_memory=False)
    m = manifest[manifest["in_cohort_1b"] == 1].merge(
        seqs[["c3_idx", "ref_seq", "alt_seq"]], on="c3_idx", how="inner"
    ).sort_values("c3_idx").reset_index(drop=True)

    c3_idx = m["c3_idx"].to_numpy(dtype=np.int32)
    centers = m["sense_center_idx"].to_numpy(dtype=np.int32)
    ref_seqs = m["ref_seq"].tolist()
    alt_seqs = m["alt_seq"].tolist()
    print(f"[1B] Loaded {len(m)} variants (L={len(ref_seqs[0])})", flush=True)

    # 1. Pretrained Evo 2 1B-Base
    model = AutoModelForCausalLM.from_pretrained(
        str(evo1b_dir), trust_remote_code=True, dtype=torch.bfloat16
    ).to("cuda").eval()
    cfg = model.config
    layer_types = []
    for i in range(cfg.num_layers):
        if i in cfg.attn_layer_idxs:
            layer_types.append("attn")
        elif i in cfg.hcs_layer_idxs:
            layer_types.append("hcs")
        elif i in cfg.hcm_layer_idxs:
            layer_types.append("hcm")
        else:
            layer_types.append("hcl")

    tr_scores, tr_acts = run_model_extraction(
        model, ref_seqs, alt_seqs, centers, batch_size=args.batch_size, label="trained"
    )
    del model
    torch.cuda.empty_cache()

    # Save tabular scores
    out_df = m[["c3_idx", "variant_id", "split"]].copy()
    for k in ("ll_ref_total", "ll_alt_total", "dll_total", "dll_local32", "dll_snv", "dll_full_seq"):
        out_df[f"evo2_1b_{k}"] = tr_scores[k]
    for li in range(cfg.num_layers):
        out_df[f"evo2_1b_dh_norm_l{li:02d}"] = tr_scores["dh_center_norm"][:, li]
        out_df[f"evo2_1b_cosdist_l{li:02d}"] = tr_scores["dh_center_cosdist"][:, li]

    save_payload: dict[str, np.ndarray] = {
        "c3_idx": c3_idx,
        "layer_types": np.array(layer_types),
        "h_ref_win": tr_acts["h_ref_win"],
        "h_ref_center": tr_acts["h_ref_center"],
        "dh_center": tr_acts["dh_center"],
        "dh_causal16": tr_acts["dh_causal16"],
        "dh_center_norm": tr_scores["dh_center_norm"],
        "dh_causal16_norm": tr_scores["dh_causal16_norm"],
        "dh_center_cosdist": tr_scores["dh_center_cosdist"],
    }

    # 2. Untrained random-weight Evo 2 1B control (exact same architecture, deterministic seed)
    if not args.skip_random:
        torch.manual_seed(args.seed)
        torch.cuda.manual_seed_all(args.seed)
        rcfg = AutoConfig.from_pretrained(str(evo1b_dir), trust_remote_code=True)
        rmodel = AutoModelForCausalLM.from_config(rcfg, trust_remote_code=True).to(device="cuda", dtype=torch.bfloat16).eval()
        rn_scores, rn_acts = run_model_extraction(
            rmodel, ref_seqs, alt_seqs, centers, batch_size=args.batch_size, label="random"
        )
        del rmodel
        torch.cuda.empty_cache()

        for k in ("ll_ref_total", "ll_alt_total", "dll_total", "dll_local32", "dll_snv", "dll_full_seq"):
            out_df[f"rand_1b_{k}"] = rn_scores[k]
        # Store random activations at all 25 layers (h_ref_win & dh_causal16) for fair matched probes
        save_payload["rand_h_ref_win"] = rn_acts["h_ref_win"]
        save_payload["rand_dh_causal16"] = rn_acts["dh_causal16"]
        save_payload["rand_dh_center_norm"] = rn_scores["dh_center_norm"]
        save_payload["rand_dh_center_cosdist"] = rn_scores["dh_center_cosdist"]

    scores_path = proc_dir / "evo2_1b_scores.csv.gz"
    out_df.to_csv(scores_path, index=False, compression="gzip")

    acts_path = proc_dir / "evo2_1b_layer_acts.npz"
    np.savez(acts_path, **save_payload)

    meta = {
        "n_variants": int(len(m)),
        "num_layers": int(cfg.num_layers),
        "hidden_size": int(cfg.hidden_size),
        "layer_types": layer_types,
        "seed": args.seed,
        "has_random_control": not args.skip_random,
        "scores_path": str(scores_path.name),
        "acts_path": str(acts_path.name),
    }
    (proc_dir / "evo2_1b_summary.json").write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")
    print(f"[DONE] Saved {scores_path} & {acts_path} ({acts_path.stat().st_size / 1e6:.1f} MB)", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
