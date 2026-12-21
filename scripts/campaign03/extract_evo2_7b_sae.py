#!/usr/bin/env python3
"""Extract Evo 2 7B (262k) key layers, Goodfire Layer-26 SAE features, and causal h_26 cache.

Uses layer-by-layer streaming from `data/cache/campaign03/evo2_7b_262k_layers/`
so peak GPU VRAM stays well under 8 GB on RTX 5070 Laptop GPU.

To minimize disk I/O across 32 layers, we run ONE outer loop over `layer = 0..31`
holding the compact `bf16` residual stream of one chunk (e.g., 160 variants = 320
sequences x 1024 x 4096 x 2 B = ~2.6 GB CPU RAM, streamed to GPU in micro-batches
of `batch_size`). Each of the 32 layer files is loaded from NVMe ONLY ONCE per chunk!

Saves:
  - `data/processed/campaign03/evo2_7b_scores.csv.gz` (ΔLL, SAE R^2, anchor features)
  - `data/processed/campaign03/evo2_7b_key_layers.npz` (layers [3,10,17,23,24,25,26,27,30,31])
  - `data/processed/campaign03/evo2_7b_sae_sparse.npz` (compact sparse CSR over 32,768 latents)
  - `data/processed/campaign03/evo2_7b_sae_rand_sparse.npz` (real random-weight SAE control)
  - `data/cache/campaign03/h26_causal/h26_{c3_idx}.pt` (full bf16 h_26 ref & alt for causal subset)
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

SCRIPT_DIR = Path(__file__).resolve().parent
REPO_ROOT = SCRIPT_DIR.parents[1]
sys.path.insert(0, str(SCRIPT_DIR))

from evo2_streaming import (  # noqa: E402
    Evo2Streaming7B,
    apply_attention_layer_sd,
    apply_hyena_layer_sd,
    load_goodfire_sae,
    make_random_sae,
)

KEY_LAYERS = [3, 10, 17, 23, 24, 25, 26, 27, 30, 31]
ANCHOR_FIDS = {
    "f25666": 25666,  # exon end / 5' donor
    "f1050": 1050,    # exon start / 3' acceptor
    "f15680": 15680,  # ORF / CDS
    "f28339": 28339,  # intron
}


def _pack_topk_dense_to_csr(mat: np.ndarray, top_m: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Pack [N, D] into sparse (indptr, indices, data) keeping top_m by |value| per row."""
    n, _d = mat.shape
    indptr = np.zeros(n + 1, dtype=np.int32)
    idx_list: list[np.ndarray] = []
    val_list: list[np.ndarray] = []
    for i in range(n):
        row = mat[i]
        nz = np.flatnonzero(row != 0.0)
        if nz.size == 0:
            indptr[i + 1] = indptr[i]
            continue
        if nz.size > top_m:
            sub_abs = np.abs(row[nz])
            sel = np.argpartition(sub_abs, -top_m)[-top_m:]
            nz = nz[sel]
        nz = np.sort(nz)
        idx_list.append(nz.astype(np.uint16))
        val_list.append(row[nz].astype(np.float16))
        indptr[i + 1] = indptr[i] + nz.size
    indices = np.concatenate(idx_list) if idx_list else np.empty(0, dtype=np.uint16)
    data = np.concatenate(val_list) if val_list else np.empty(0, dtype=np.float16)
    return indptr, indices, data


def _extract_sae_stats_for_variant(
    f_ref: torch.Tensor,
    f_alt: torch.Tensor,
    center: int,
    seq_len: int,
    *,
    top_m_ref: int = 256,
    top_m_df: int = 128,
) -> tuple[dict[str, float], np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Compute anchor stats + sparse top-M summaries for ref_win, df_local, and df_peak."""
    w0, w1 = max(0, center - 64), min(seq_len, center + 65)
    l0, l1 = max(0, center - 4), min(seq_len, center + 17)
    p0, p1 = max(0, center - 4), min(seq_len, center + 13)
    c16 = min(seq_len, center + 16)

    # Compute directly on GPU for speed!
    f_ref_f = f_ref.float()
    f_alt_f = f_alt.float()
    df_loc = f_alt_f[l0:l1] - f_ref_f[l0:l1]  # [21, 32768]

    ref_win_vec = f_ref_f[w0:w1].mean(dim=0)  # [32768]
    df_mean_vec = df_loc.mean(dim=0)          # [32768]
    # Signed max-abs delta in local splice/coding window [center-4..center+16]
    abs_loc = df_loc.abs()
    arg_max = abs_loc.argmax(dim=0)           # [32768]
    df_peak_vec = df_loc.gather(0, arg_max.unsqueeze(0)).squeeze(0)

    anchor_dict: dict[str, float] = {}
    for name, fid in ANCHOR_FIDS.items():
        r_c = float(f_ref_f[center, fid].item())
        a_c = float(f_alt_f[center, fid].item())
        r_pmax = float(f_ref_f[p0:p1, fid].max().item())
        a_pmax = float(f_alt_f[p0:p1, fid].max().item())
        r_m16 = float(f_ref_f[center:c16, fid].mean().item())
        a_m16 = float(f_alt_f[center:c16, fid].mean().item())
        r_w = float(ref_win_vec[fid].item())
        a_w = float(f_alt_f[w0:w1, fid].mean().item())
        anchor_dict[f"{name}_ref_c"] = r_c
        anchor_dict[f"{name}_alt_c"] = a_c
        anchor_dict[f"{name}_d_c"] = a_c - r_c
        anchor_dict[f"{name}_ref_pmax"] = r_pmax
        anchor_dict[f"{name}_alt_pmax"] = a_pmax
        anchor_dict[f"{name}_d_pmax"] = a_pmax - r_pmax
        anchor_dict[f"{name}_d_m16"] = a_m16 - r_m16
        anchor_dict[f"{name}_ref_win"] = r_w
        anchor_dict[f"{name}_d_win"] = a_w - r_w

    # Top-M sparse vectors on GPU -> tiny CPU arrays
    def _gpu_topm(vec: torch.Tensor, m: int) -> tuple[np.ndarray, np.ndarray]:
        vals, idx = torch.topk(vec.abs(), min(m, vec.numel()))
        keep = vals > 0
        idx = idx[keep]
        raw_v = vec[idx]
        order = torch.argsort(idx)
        return idx[order].cpu().to(torch.int32).numpy().astype(np.uint16), raw_v[order].cpu().to(torch.float16).numpy()

    rw_i, rw_v = _gpu_topm(ref_win_vec, top_m_ref)
    dm_i, dm_v = _gpu_topm(df_mean_vec, top_m_df)
    dp_i, dp_v = _gpu_topm(df_peak_vec, top_m_df)
    return anchor_dict, rw_i, rw_v, dm_i, dm_v, dp_i, dp_v


@torch.inference_mode()
def main() -> int:
    parser = argparse.ArgumentParser(description="Extract Evo 2 7B key layers + Layer-26 SAE features.")
    parser.add_argument("--chunk-variants", type=int, default=128, help="Variants per disk-streaming chunk (2*chunk seqs in RAM).")
    parser.add_argument("--micro-batch", type=int, default=16, help="Sequences per GPU micro-batch.")
    parser.add_argument("--seed", type=int, default=202607)
    parser.add_argument("--skip-random-sae", action="store_true")
    parser.add_argument("--no-cache-h26", action="store_true")
    args = parser.parse_args()

    layers_dir = REPO_ROOT / "data" / "cache" / "campaign03" / "evo2_7b_262k_layers"
    sae_path = REPO_ROOT / "data" / "raw" / "campaign03" / "sae" / "sae-layer26-mixed-expansion_8-k_64.pt"
    proc_dir = REPO_ROOT / "data" / "processed" / "campaign03"
    h26_dir = REPO_ROOT / "data" / "cache" / "campaign03" / "h26_causal"
    if not args.no_cache_h26:
        h26_dir.mkdir(parents=True, exist_ok=True)

    manifest = pd.read_csv(proc_dir / "c3_cohort_manifest.csv.gz", low_memory=False)
    seqs = pd.read_csv(proc_dir / "c3_cohort_seqs.csv.gz", low_memory=False)
    m = manifest[manifest["in_cohort_7b"] == 1].merge(
        seqs[["c3_idx", "ref_seq", "alt_seq"]], on="c3_idx", how="inner"
    ).sort_values("c3_idx").reset_index(drop=True)

    n = len(m)
    seq_len = len(m["ref_seq"].iat[0])
    n_kl = len(KEY_LAYERS)
    hidden = 4096
    print(f"[7B] Processing {n} variants (L={seq_len}, causal={int(m['in_cohort_causal'].sum())}, chunk={args.chunk_variants}, mb={args.micro_batch})", flush=True)

    model = Evo2Streaming7B(layers_dir, device="cuda", dtype=torch.bfloat16)
    sae = load_goodfire_sae(sae_path, d_in=4096, expansion_factor=8, k=64, device="cuda", dtype=torch.bfloat16)
    w_mean_norm = float(torch.linalg.norm(sae.W.float(), dim=0, ord=2).mean().item())
    sae_rand = None if args.skip_random_sae else make_random_sae(
        d_in=4096, expansion_factor=8, k=64, seed=args.seed, device="cuda", dtype=torch.bfloat16, match_w_norm=w_mean_norm
    )
    print(f"[7B] Loaded Goodfire L26 SAE (mean ||W_col||={w_mean_norm:.4f}) & random SAE={sae_rand is not None}", flush=True)

    # Preallocate outputs
    c3_idx_arr = m["c3_idx"].to_numpy(dtype=np.int32)
    h_ref_win = np.empty((n, n_kl, hidden), dtype=np.float16)
    h_ref_center = np.empty((n, n_kl, hidden), dtype=np.float16)
    dh_center = np.empty((n, n_kl, hidden), dtype=np.float16)
    dh_causal16 = np.empty((n, n_kl, hidden), dtype=np.float16)
    dh_center_norm = np.empty((n, n_kl), dtype=np.float32)
    dh_causal16_norm = np.empty((n, n_kl), dtype=np.float32)
    dh_center_cosdist = np.empty((n, n_kl), dtype=np.float32)

    ll_ref_total = np.empty(n, dtype=np.float32)
    ll_alt_total = np.empty(n, dtype=np.float32)
    dll_local32 = np.empty(n, dtype=np.float32)
    dll_snv = np.empty(n, dtype=np.float32)
    dll_full_seq = np.empty(n, dtype=np.float32)
    sae_r2_ref = np.empty(n, dtype=np.float32)
    sae_r2_alt = np.empty(n, dtype=np.float32)
    sae_l2_dh = np.empty(n, dtype=np.float32)
    sae_rand_r2_ref = np.empty(n, dtype=np.float32)

    anchor_rows: list[dict[str, float]] = [{} for _ in range(n)]
    rand_anchor_rows: list[dict[str, float]] = [{} for _ in range(n)]

    # Sparse CSR collectors
    rw_indptr, rw_idx, rw_val = [0], [], []
    dm_indptr, dm_idx, dm_val = [0], [], []
    dp_indptr, dp_idx, dp_val = [0], [], []

    rrw_indptr, rrw_idx, rrw_val = [0], [], []
    rdm_indptr, rdm_idx, rdm_val = [0], [], []
    rdp_indptr, rdp_idx, rdp_val = [0], [], []

    key_pos = {li: p for p, li in enumerate(KEY_LAYERS)}
    t_start = time.time()

    for c0 in range(0, n, args.chunk_variants):
        c1 = min(n, c0 + args.chunk_variants)
        cv = c1 - c0
        t_chunk = time.time()
        sub = m.iloc[c0:c1]

        # Build [2*cv, L] input ids: first cv = ref, next cv = alt
        ref_ids_np = np.array([list(s.encode("utf-8")) for s in sub["ref_seq"].tolist()], dtype=np.int64)
        alt_ids_np = np.array([list(s.encode("utf-8")) for s in sub["alt_seq"].tolist()], dtype=np.int64)
        ids_cpu = torch.from_numpy(np.concatenate([ref_ids_np, alt_ids_np], axis=0))  # [2*cv, L]
        centers = sub["sense_center_idx"].to_numpy(dtype=np.int32)
        causal_flags = sub["in_cohort_causal"].to_numpy(dtype=np.int32)
        sub_c3 = sub["c3_idx"].to_numpy(dtype=np.int32)

        # Residual stream kept on CPU in bf16 (~2*cv*1024*4096*2B = 2.1 GB for cv=128)
        resid_cpu = F.embedding(ids_cpu.to("cuda"), model.embed_weight).cpu()
        total_seqs = 2 * cv

        for layer_idx in range(model.num_layers):
            sd = model._load_layer(layer_idx)
            lt = model.layer_type(layer_idx)
            for mb0 in range(0, total_seqs, args.micro_batch):
                mb1 = min(total_seqs, mb0 + args.micro_batch)
                x = resid_cpu[mb0:mb1].to("cuda", dtype=torch.bfloat16)
                if lt == "attn":
                    y = apply_attention_layer_sd(
                        x, sd, num_heads=model.num_heads, eps=model.eps,
                        layer_idx=layer_idx, evo2_style_activations=model.evo2_style,
                    )
                else:
                    y = apply_hyena_layer_sd(
                        x, sd, ftype=lt, eps=model.eps,
                        layer_idx=layer_idx, evo2_style_activations=model.evo2_style,
                    )
                resid_cpu[mb0:mb1].copy_(y.cpu())
            del sd

            # Record key-layer representations
            if layer_idx in key_pos:
                kp = key_pos[layer_idx]
                for j in range(cv):
                    c = int(centers[j])
                    w0, w1 = max(0, c - 64), min(seq_len, c + 65)
                    c16 = min(seq_len, c + 16)
                    hr = resid_cpu[j].float()
                    ha = resid_cpu[cv + j].float()
                    rv_w = hr[w0:w1].mean(dim=0)
                    rv_c = hr[c]
                    av_c = ha[c]
                    dv_c = av_c - rv_c
                    dv_16 = (ha[c:c16] - hr[c:c16]).mean(dim=0)

                    h_ref_win[c0 + j, kp] = rv_w.to(torch.float16).numpy()
                    h_ref_center[c0 + j, kp] = rv_c.to(torch.float16).numpy()
                    dh_center[c0 + j, kp] = dv_c.to(torch.float16).numpy()
                    dh_causal16[c0 + j, kp] = dv_16.to(torch.float16).numpy()
                    dh_center_norm[c0 + j, kp] = float(dv_c.norm().item())
                    dh_causal16_norm[c0 + j, kp] = float(dv_16.norm().item())
                    cos = float(F.cosine_similarity(rv_c.unsqueeze(0), av_c.unsqueeze(0), dim=-1).item())
                    dh_center_cosdist[c0 + j, kp] = 1.0 - cos

            # At Layer 26: run Goodfire SAE + random SAE + cache causal h_26!
            if layer_idx == 26:
                for j in range(cv):
                    c = int(centers[j])
                    hr_gpu = resid_cpu[j].to("cuda", dtype=torch.bfloat16)
                    ha_gpu = resid_cpu[cv + j].to("cuda", dtype=torch.bfloat16)
                    if causal_flags[j] == 1 and not args.no_cache_h26:
                        torch.save(
                            {"h26_ref": hr_gpu.cpu(), "h26_alt": ha_gpu.cpu(), "center": int(c), "c3_idx": int(sub_c3[j])},
                            str(h26_dir / f"h26_{int(sub_c3[j])}.pt"),
                        )

                    fr = sae.encode_per_token_topk(hr_gpu)
                    fa = sae.encode_per_token_topk(ha_gpu)
                    rr = sae.decode(fr)
                    ra = sae.decode(fa)

                    # Reconstruction R^2
                    def _r2(h: torch.Tensor, r: torch.Tensor) -> float:
                        hf, rf = h.float(), r.float()
                        vt = ((hf - hf.mean(dim=0, keepdim=True)) ** 2).sum().item()
                        ve = ((hf - rf) ** 2).sum().item()
                        return float(1.0 - ve / max(vt, 1e-12))

                    sae_r2_ref[c0 + j] = _r2(hr_gpu, rr)
                    sae_r2_alt[c0 + j] = _r2(ha_gpu, ra)
                    sae_l2_dh[c0 + j] = float((fa[c].float() - fr[c].float()).norm().item())

                    ad, ri, rv, di, dv, pi, pv = _extract_sae_stats_for_variant(fr, fa, c, seq_len)
                    anchor_rows[c0 + j] = ad
                    rw_idx.append(ri)
                    rw_val.append(rv)
                    rw_indptr.append(rw_indptr[-1] + len(ri))
                    dm_idx.append(di)
                    dm_val.append(dv)
                    dm_indptr.append(dm_indptr[-1] + len(di))
                    dp_idx.append(pi)
                    dp_val.append(pv)
                    dp_indptr.append(dp_indptr[-1] + len(pi))

                    if sae_rand is not None:
                        rfr = sae_rand.encode_per_token_topk(hr_gpu)
                        rfa = sae_rand.encode_per_token_topk(ha_gpu)
                        sae_rand_r2_ref[c0 + j] = _r2(hr_gpu, sae_rand.decode(rfr))
                        rad, rri, rrv, rdi, rdv, rpi, rpv = _extract_sae_stats_for_variant(rfr, rfa, c, seq_len)
                        rand_anchor_rows[c0 + j] = rad
                        rrw_idx.append(rri)
                        rrw_val.append(rrv)
                        rrw_indptr.append(rrw_indptr[-1] + len(rri))
                        rdm_idx.append(rdi)
                        rdm_val.append(rdv)
                        rdm_indptr.append(rdm_indptr[-1] + len(rdi))
                        rdp_idx.append(rpi)
                        rdp_val.append(rpv)
                        rdp_indptr.append(rdp_indptr[-1] + len(rpi))
                    del hr_gpu, ha_gpu, fr, fa, rr, ra

        # Compute exact Evo 2 7B log-likelihoods after Layer 31
        for mb0 in range(0, cv, max(1, args.micro_batch // 2)):
            mb1 = min(cv, mb0 + max(1, args.micro_batch // 2))
            xr = resid_cpu[mb0:mb1].to("cuda", dtype=torch.bfloat16)
            xa = resid_cpu[cv + mb0 : cv + mb1].to("cuda", dtype=torch.bfloat16)
            # RMSNorm
            def _lp(xh: torch.Tensor, ids_sub: torch.Tensor) -> torch.Tensor:
                den = xh.norm(2, dim=-1, keepdim=True) * (hidden ** -0.5) + model.eps
                xf = (xh / den) * model.final_norm_weight
                logits = F.linear(xf, model.lm_head_weight).float()
                lp = F.log_softmax(logits[:, :-1, :], dim=-1)
                tgt = ids_sub[:, 1:].to("cuda")
                tok_lp = lp.gather(dim=-1, index=tgt.unsqueeze(-1)).squeeze(-1)
                return F.pad(tok_lp, (1, 0), value=0.0)

            lpr = _lp(xr, ids_cpu[mb0:mb1])
            lpa = _lp(xa, ids_cpu[cv + mb0 : cv + mb1])
            for jj in range(mb1 - mb0):
                j = mb0 + jj
                c = int(centers[j])
                c_end32 = min(seq_len, c + 33)
                rt = float(lpr[jj, c:].sum().item())
                at = float(lpa[jj, c:].sum().item())
                ll_ref_total[c0 + j] = rt
                ll_alt_total[c0 + j] = at
                dll_local32[c0 + j] = float((lpa[jj, c:c_end32] - lpr[jj, c:c_end32]).sum().item())
                dll_snv[c0 + j] = float((lpa[jj, c] - lpr[jj, c]).item())
                dll_full_seq[c0 + j] = float((lpa[jj, 1:] - lpr[jj, 1:]).sum().item())
            del xr, xa, lpr, lpa

        del resid_cpu, ids_cpu
        torch.cuda.empty_cache()
        dt_c = time.time() - t_chunk
        dt_tot = time.time() - t_start
        eta_min = ((dt_tot / c1) * (n - c1)) / 60.0
        print(f"[7B] Chunk {c1}/{n} done in {dt_c:.1f}s | elapsed={dt_tot/60:.2f}m | ETA={eta_min:.1f}m | mean R2={float(sae_r2_ref[c0:c1].mean()):.4f}", flush=True)

    # Save tabular scores + anchor features
    out_df = m[["c3_idx", "variant_id", "split", "in_cohort_causal"]].copy()
    out_df["evo2_7b_ll_ref_total"] = ll_ref_total
    out_df["evo2_7b_ll_alt_total"] = ll_alt_total
    out_df["evo2_7b_dll_total"] = ll_alt_total - ll_ref_total
    out_df["evo2_7b_dll_local32"] = dll_local32
    out_df["evo2_7b_dll_snv"] = dll_snv
    out_df["evo2_7b_dll_full_seq"] = dll_full_seq
    out_df["sae_r2_ref"] = sae_r2_ref
    out_df["sae_r2_alt"] = sae_r2_alt
    out_df["sae_l2_dh_center"] = sae_l2_dh
    if sae_rand is not None:
        out_df["sae_rand_r2_ref"] = sae_rand_r2_ref

    for p, li in enumerate(KEY_LAYERS):
        out_df[f"evo2_7b_dh_norm_l{li:02d}"] = dh_center_norm[:, p]
        out_df[f"evo2_7b_cosdist_l{li:02d}"] = dh_center_cosdist[:, p]

    anc_df = pd.DataFrame(anchor_rows)
    out_df = pd.concat([out_df, anc_df], axis=1)
    if sae_rand is not None:
        ranc_df = pd.DataFrame(rand_anchor_rows).add_prefix("rand_")
        out_df = pd.concat([out_df, ranc_df], axis=1)

    scores_path = proc_dir / "evo2_7b_scores.csv.gz"
    out_df.to_csv(scores_path, index=False, compression="gzip")

    kl_path = proc_dir / "evo2_7b_key_layers.npz"
    np.savez(
        kl_path,
        c3_idx=c3_idx_arr,
        key_layers=np.array(KEY_LAYERS, dtype=np.int32),
        h_ref_win=h_ref_win,
        h_ref_center=h_ref_center,
        dh_center=dh_center,
        dh_causal16=dh_causal16,
        dh_center_norm=dh_center_norm,
        dh_causal16_norm=dh_causal16_norm,
        dh_center_cosdist=dh_center_cosdist,
    )

    sae_npz = proc_dir / "evo2_7b_sae_sparse.npz"
    np.savez(
        sae_npz,
        c3_idx=c3_idx_arr,
        n_latents=np.array([32768], dtype=np.int32),
        rw_indptr=np.array(rw_indptr, dtype=np.int32),
        rw_indices=np.concatenate(rw_idx) if rw_idx else np.empty(0, dtype=np.uint16),
        rw_data=np.concatenate(rw_val) if rw_val else np.empty(0, dtype=np.float16),
        dm_indptr=np.array(dm_indptr, dtype=np.int32),
        dm_indices=np.concatenate(dm_idx) if dm_idx else np.empty(0, dtype=np.uint16),
        dm_data=np.concatenate(dm_val) if dm_val else np.empty(0, dtype=np.float16),
        dp_indptr=np.array(dp_indptr, dtype=np.int32),
        dp_indices=np.concatenate(dp_idx) if dp_idx else np.empty(0, dtype=np.uint16),
        dp_data=np.concatenate(dp_val) if dp_val else np.empty(0, dtype=np.float16),
    )

    if sae_rand is not None:
        rsae_npz = proc_dir / "evo2_7b_sae_rand_sparse.npz"
        np.savez(
            rsae_npz,
            c3_idx=c3_idx_arr,
            n_latents=np.array([32768], dtype=np.int32),
            rw_indptr=np.array(rrw_indptr, dtype=np.int32),
            rw_indices=np.concatenate(rrw_idx) if rrw_idx else np.empty(0, dtype=np.uint16),
            rw_data=np.concatenate(rrw_val) if rrw_val else np.empty(0, dtype=np.float16),
            dm_indptr=np.array(rdm_indptr, dtype=np.int32),
            dm_indices=np.concatenate(rdm_idx) if rdm_idx else np.empty(0, dtype=np.uint16),
            dm_data=np.concatenate(rdm_val) if rdm_val else np.empty(0, dtype=np.float16),
            dp_indptr=np.array(rdp_indptr, dtype=np.int32),
            dp_indices=np.concatenate(rdp_idx) if rdp_idx else np.empty(0, dtype=np.uint16),
            dp_data=np.concatenate(rdp_val) if rdp_val else np.empty(0, dtype=np.float16),
        )

    meta = {
        "n_variants": int(n),
        "n_causal_cached": int(m["in_cohort_causal"].sum()) if not args.no_cache_h26 else 0,
        "window_len": int(seq_len),
        "key_layers": KEY_LAYERS,
        "mean_sae_r2_ref": round(float(sae_r2_ref.mean()), 5),
        "mean_sae_r2_alt": round(float(sae_r2_alt.mean()), 5),
        "mean_sae_rand_r2_ref": round(float(sae_rand_r2_ref.mean()), 5) if sae_rand is not None else None,
        "elapsed_minutes": round((time.time() - t_start) / 60.0, 2),
        "seed": args.seed,
    }
    (proc_dir / "evo2_7b_summary.json").write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")
    print(f"[DONE] Evo 2 7B extraction complete: {json.dumps(meta, indent=2)}", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
