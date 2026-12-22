#!/usr/bin/env python3
"""Causal Layer-26->31 triple SAE circuit dissection & gene-prior asymmetry (cs17, cs19).

Uses strictly frozen exploration circuits from `data/processed/campaign04/c4_exploration_circuits.json`
and cached `h_26` tensors from `data/cache/campaign03/h26_causal/`.

Pass 1 (pretrained L27..L31 pinned in VRAM, chunk <= 4):
  - Identity check (S = empty -> assert max_identity_abs_err < 1e-4)
  - Error-preserving surgical patches over [c-4, c+33) on h_alt:
      S_5ss_k25/k10/k50, S_3ss_k25, S_3ss_pure_k25, S_coding_k25/k10/k50
  - R=20 activity- & L2-norm-matched random-SAE controls from exp_active_latent_pool
  - Direct Logit Lens (L26 -> final_norm -> lm_head)
  - M=3 Haar-orthogonal Q in O(4096) rotation controls (seeds 202608, 202609, 202610)
  - Causal S_gene_prior_k25 full-window mean-ablation & lo/hi counterfactual swaps
    (plus R=20 random-SAE full-window mean-ablations & M=3 Haar-Q on deep missense)

Pass 2 (scale-normalized random-weight downstream control L27..L31 on CPU->GPU):
  - 2D+ linear weights ~ N(0, 0.02^2), Hurwitz-stable log_poles = -|randn*0.5|-0.05,
    mixer_norm = 1.0, mlp_norm = 1.0 (eliminates 10^14 overwrite explosion!).
"""

from __future__ import annotations

import argparse
import gc
import json
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F

SCRIPT_DIR = Path(__file__).resolve().parent
REPO_ROOT = SCRIPT_DIR.parents[1]
sys.path.insert(0, str(REPO_ROOT / "scripts" / "campaign03"))

from evo2_streaming import Evo2Streaming7B, _rmsnorm, load_goodfire_sae  # noqa: E402

HAAR_SEEDS = [202608, 202609, 202610]


def _seq_ll_batch(logits: torch.Tensor, ids: torch.Tensor, center: int) -> tuple[list[float], list[float]]:
    """Return (ll_total_ge_c, ll_local32) for each row in batch."""
    seq_len = logits.shape[1]
    c_end32 = min(seq_len, center + 33)
    lp = F.pad(
        F.log_softmax(logits[:, :-1, :].float(), dim=-1).gather(-1, ids[:, 1:].unsqueeze(-1)).squeeze(-1),
        (1, 0),
        value=0.0,
    )
    tot = lp[:, center:].sum(dim=-1).cpu().tolist()
    loc = lp[:, center:c_end32].sum(dim=-1).cpu().tolist()
    return [float(x) for x in tot], [float(x) for x in loc]


def _patch_delta(
    f_src: torch.Tensor,
    f_tgt: torch.Tensor,
    W_T_f32: torch.Tensor,
    fids: torch.Tensor,
    p0: int,
    p1: int,
) -> torch.Tensor:
    df = (f_tgt[p0:p1, fids] - f_src[p0:p1, fids]).float()
    return (df @ W_T_f32[fids]).to(f_src.dtype)


def _make_scale_norm_random_downstream_cpu(model: Evo2Streaming7B, seed: int) -> dict[int, dict[str, torch.Tensor]]:
    """Build scale-normalized Hurwitz-stable random layers 27..31 on CPU."""
    gen = torch.Generator(device="cpu").manual_seed(int(seed))
    rand_sds: dict[int, dict[str, torch.Tensor]] = {}
    for idx in range(27, 32):
        orig = model._load_layer(idx)
        rsd: dict[str, torch.Tensor] = {}
        for k, v in orig.items():
            if k in {"mixer_norm.weight", "mlp_norm.weight"}:
                rsd[k] = torch.ones_like(v, device="cpu", dtype=model.dtype)
            elif k.endswith(".log_poles"):
                r = -torch.randn(v.shape, generator=gen, dtype=torch.float32).abs() * 0.5 - 0.05
                rsd[k] = r
            elif k.endswith(".residues"):
                rsd[k] = torch.randn(v.shape, generator=gen, dtype=torch.float32) * 0.02
            elif k.endswith(".inv_freq"):
                rsd[k] = v.cpu().clone()
            elif k.endswith(".D"):
                rsd[k] = torch.randn(v.shape, generator=gen, dtype=torch.float32).to(dtype=model.dtype) * 0.02
            elif k.endswith(".weight") and v.dim() >= 2:
                r = torch.randn(v.shape, generator=gen, dtype=torch.float32) * 0.02
                rsd[k] = r.to(dtype=model.dtype)
            elif k.endswith(".bias"):
                rsd[k] = torch.zeros_like(v, device="cpu", dtype=model.dtype)
            else:
                rsd[k] = torch.randn(v.shape, generator=gen, dtype=torch.float32).to(dtype=model.dtype) * 0.02
        rand_sds[idx] = rsd
    return rand_sds


@torch.inference_mode()
def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--n-rand-controls", type=int, default=20)
    parser.add_argument("--seed", type=int, default=202608)
    parser.add_argument("--pilot-exploration-only", action="store_true")
    parser.add_argument("--validation-only", action="store_true")
    parser.add_argument("--merge-with", type=str, default=None)
    parser.add_argument("--output-name", type=str, default="c4_causal_circuits.csv.gz")
    args = parser.parse_args()
    if args.pilot_exploration_only and args.validation_only:
        raise ValueError("Cannot pass both --pilot-exploration-only and --validation-only.")

    layers_dir = REPO_ROOT / "data" / "cache" / "campaign03" / "evo2_7b_262k_layers"
    sae_path = REPO_ROOT / "data" / "raw" / "campaign03" / "sae" / "sae-layer26-mixed-expansion_8-k_64.pt"
    h26_dir = REPO_ROOT / "data" / "cache" / "campaign03" / "h26_causal"
    proc3 = REPO_ROOT / "data" / "processed" / "campaign03"
    out_dir = REPO_ROOT / "data" / "processed" / "campaign04"
    out_dir.mkdir(parents=True, exist_ok=True)

    circuits = json.loads((out_dir / "c4_exploration_circuits.json").read_text(encoding="utf-8"))
    manifest = pd.read_csv(proc3 / "c3_cohort_manifest.csv.gz", low_memory=False)
    seqs = pd.read_csv(proc3 / "c3_cohort_seqs.csv.gz", low_memory=False)
    m = manifest[manifest["in_cohort_causal"] == 1].merge(
        seqs[["c3_idx", "ref_seq", "alt_seq"]], on="c3_idx", how="inner"
    ).sort_values("c3_idx").reset_index(drop=True)
    if args.pilot_exploration_only:
        m = m[m["split"] == "exploration"].reset_index(drop=True)
    elif args.validation_only:
        m = m[m["split"] == "validation"].reset_index(drop=True)
    print(f"[C4-CAUSAL] Loaded {len(m)} variants (pilot_exp={args.pilot_exploration_only}, val_only={args.validation_only})", flush=True)

    model = Evo2Streaming7B(layers_dir, device="cuda", dtype=torch.bfloat16)
    model.pin_layers([27, 28, 29, 30, 31])
    sae = load_goodfire_sae(sae_path, d_in=4096, expansion_factor=8, k=64, device="cuda", dtype=torch.bfloat16)
    W_T_f32 = sae.W.detach().float().T.contiguous()

    # Keep scale-normalized random downstream layers on CPU until Pass 2
    rand_cpu = _make_scale_norm_random_downstream_cpu(model, seed=args.seed)

    # Build M=3 Haar-orthogonal matrices Q_m in O(4096) on CPU, move to GPU bf16 (~96 MB total)
    q_mats: list[torch.Tensor] = []
    for qs in HAAR_SEEDS:
        gen_q = torch.Generator(device="cpu").manual_seed(qs)
        a_mat = torch.randn(4096, 4096, generator=gen_q, dtype=torch.float32)
        q_mat, _ = torch.linalg.qr(a_mat)
        q_mats.append(q_mat.to(device="cuda", dtype=torch.bfloat16))
        del a_mat, q_mat

    def _fid_t(lst: list[int]) -> torch.Tensor:
        return torch.tensor(lst, dtype=torch.long, device="cuda")

    s5_25 = _fid_t(circuits["S_5ss_k25"])
    s5_10 = _fid_t(circuits["S_5ss_k10"])
    s5_50 = _fid_t(circuits["S_5ss_k50"])
    s3_25 = _fid_t(circuits["S_3ss_k25"])
    s3p_25 = _fid_t(circuits["S_3ss_pure_k25"])
    sc_25 = _fid_t(circuits["S_coding_k25"])
    sc_10 = _fid_t(circuits["S_coding_k10"])
    sc_50 = _fid_t(circuits["S_coding_k50"])
    sg_25 = _fid_t(circuits["S_gene_prior_k25"])

    mu_gp_all = torch.tensor(circuits["mu_gp25_all"], dtype=torch.float32, device="cuda")
    mu_gp_lo = torch.tensor(circuits["mu_gp25_lo"], dtype=torch.float32, device="cuda")
    mu_gp_hi = torch.tensor(circuits["mu_gp25_hi"], dtype=torch.float32, device="cuda")

    exp_pool = [int(x) for x in circuits["exp_active_latent_pool"]]
    exp_means = {int(k): float(v) for k, v in circuits["exp_active_latent_means"].items()}
    rng = np.random.default_rng(args.seed)
    n_r = int(args.n_rand_controls)
    rand_s5_sets = [_fid_t(rng.choice(exp_pool, size=25, replace=False).tolist()) for _ in range(n_r)]
    rand_s3_sets = [_fid_t(rng.choice(exp_pool, size=25, replace=False).tolist()) for _ in range(n_r)]
    rand_sc_sets = [_fid_t(rng.choice(exp_pool, size=25, replace=False).tolist()) for _ in range(n_r)]
    rand_gp_raw = [rng.choice(exp_pool, size=25, replace=False).tolist() for _ in range(n_r)]
    rand_gp_sets = [_fid_t(fl) for fl in rand_gp_raw]
    rand_gp_means = [
        torch.tensor([exp_means.get(int(f), 0.0) for f in fl], dtype=torch.float32, device="cuda")
        for fl in rand_gp_raw
    ]

    # Helper: exact bit-for-bit fast forward tail for pretrained Evo 2 7B (L27..L29 -> L30.mixer -> final_norm -> lm_head)
    # Verified to match full L27..L31 to 0.0000 nats in run_terminal_collapse_audit.py AND checked inline on first 5 variants!
    from evo2_streaming import _causal_depthwise_conv1d, _fft_conv_cached, _interleave

    def _run_l30_mixer(x: torch.Tensor) -> torch.Tensor:
        sd = model._resident[30]
        hidden = x.shape[-1]
        seq_len = x.shape[1]
        xn = _rmsnorm(x, sd["mixer_norm.weight"], eps=model.eps)
        z = F.linear(xn, sd["mixer.in_proj.weight"], sd.get("mixer.in_proj.bias")).permute(0, 2, 1)
        z = _causal_depthwise_conv1d(z, sd["mixer.short_conv_weight"], sd.get("mixer.short_conv_bias"))
        z = _interleave(z)
        x2, x1, v = z.split(hidden, dim=1)
        x1v = x1 * v
        kf_key = ("_hcl_kf_cache", seq_len)
        k_f = sd.get(kf_key)
        if k_f is None or k_f.device != x.device:
            log_poles = sd["mixer.log_poles"].to(device=x.device, dtype=torch.float32).squeeze(-1)
            residues = sd["mixer.residues"].to(device=x.device, dtype=torch.float32).squeeze(-1)
            t = torch.arange(seq_len, device=x.device, dtype=torch.float32)
            filt = torch.empty((hidden, 1, seq_len), device=x.device, dtype=torch.float32)
            for c0 in range(0, hidden, 512):
                c1 = min(hidden, c0 + 512)
                filt[c0:c1, 0, :] = torch.einsum("cs,cst->ct", residues[c0:c1], torch.exp(log_poles[c0:c1, :, None] * t[None, None, :]))
            n_fft = 2 * seq_len
            k_f = (torch.fft.rfft(filt, n=n_fft) / n_fft).reshape(-1, n_fft // 2 + 1).unsqueeze(0)
            del filt
            sd[kf_key] = k_f
        y = _fft_conv_cached(x1v, k_f, sd["mixer.D"]) * x2
        return F.linear(y.permute(0, 2, 1), sd["mixer.out_proj.weight"], sd.get("mixer.out_proj.bias")) + x

    def _run_chunked(tensors: list[torch.Tensor], ids_one: torch.Tensor, center: int, *, fast_tail: bool = True, chunk_sz: int = 8) -> tuple[list[float], list[float]]:
        tots: list[float] = []
        locs: list[float] = []
        for i0 in range(0, len(tensors), chunk_sz):
            chunk = torch.stack(tensors[i0 : i0 + chunk_sz], dim=0)
            if fast_tail:
                x = chunk.to(device=model.device, dtype=model.dtype)
                for li in (27, 28, 29):
                    x = model.run_layer(x, li)
                x = _run_l30_mixer(x)
                lg = F.linear(_rmsnorm(x, model.final_norm_weight, eps=model.eps), model.lm_head_weight).float()
            else:
                lg, _ = model.forward_from_layer(chunk, start_layer=27)
            lt, ll = _seq_ll_batch(lg, ids_one.expand(chunk.shape[0], -1), center)
            tots.extend(lt)
            locs.extend(ll)
        return tots, locs

    rows: list[dict[str, Any]] = []
    max_id_err = 0.0
    max_fast_tail_err = 0.0
    t0 = time.time()

    for idx_row, r in enumerate(m.itertuples(index=False)):
        c3_i = int(r.c3_idx)
        payload = torch.load(str(h26_dir / f"h26_{c3_i}.pt"), map_location="cuda", weights_only=True)
        h_ref = payload["h26_ref"].to(device="cuda", dtype=torch.bfloat16)
        h_alt = payload["h26_alt"].to(device="cuda", dtype=torch.bfloat16)
        c = int(payload["center"])
        seq_len = h_ref.shape[0]
        p0, p1 = max(0, c - 4), min(seq_len, c + 33)

        ids_r = torch.tensor([list(r.ref_seq.encode("utf-8"))], dtype=torch.long, device="cuda")
        ids_a = torch.tensor([list(r.alt_seq.encode("utf-8"))], dtype=torch.long, device="cuda")

        f_ref = sae.encode_per_token_topk(h_ref)
        f_alt = sae.encode_per_token_topk(h_alt)

        def _mk_patch(fids: torch.Tensor, match_norm_to: float | None = None, *, _ha: torch.Tensor = h_alt, _fa: torch.Tensor = f_alt, _fr: torch.Tensor = f_ref, _p0: int = p0, _p1: int = p1) -> tuple[torch.Tensor, float]:
            dh = _patch_delta(_fa, _fr, W_T_f32, fids, _p0, _p1)
            cn = float(dh.float().norm().item())
            if match_norm_to is not None and cn > 1e-8:
                dh = (dh.float() * (match_norm_to / cn)).to(_ha.dtype)
                eff = float(dh.float().norm().item())
            else:
                eff = cn
            out = _ha.clone()
            out[_p0:_p1] = out[_p0:_p1] + dh
            return out, eff

        def _mk_set_gp(h_in: torch.Tensor, f_in: torch.Tensor, fids: torch.Tensor, tgt: torch.Tensor, match_norm_to: float | None = None) -> tuple[torch.Tensor, float]:
            df = tgt.unsqueeze(0) - f_in[:, fids].float()
            dh = df @ W_T_f32[fids]
            cn = float(dh.norm().item())
            if match_norm_to is not None and cn > 1e-8:
                dh = dh * (match_norm_to / cn)
                eff = float(dh.norm().item())
            else:
                eff = cn
            return h_in + dh.to(h_in.dtype), eff

        h_id = h_alt.clone()
        h_s5_25, n_s5 = _mk_patch(s5_25)
        h_s5_10, _ = _mk_patch(s5_10)
        h_s5_50, _ = _mk_patch(s5_50)
        h_s3_25, n_s3 = _mk_patch(s3_25)
        h_s3p_25, _ = _mk_patch(s3p_25)
        h_sc_25, n_sc = _mk_patch(sc_25)
        h_sc_10, _ = _mk_patch(sc_10)
        h_sc_50, _ = _mk_patch(sc_50)

        # Full-window S_gene_prior_k25 ablation & counterfactual swaps
        h_gpr_all, n_gp_r = _mk_set_gp(h_ref, f_ref, sg_25, mu_gp_all)
        h_gpa_all, _ = _mk_set_gp(h_alt, f_alt, sg_25, mu_gp_all)
        h_gpr_lo, _ = _mk_set_gp(h_ref, f_ref, sg_25, mu_gp_lo)
        h_gpa_lo, _ = _mk_set_gp(h_alt, f_alt, sg_25, mu_gp_lo)
        h_gpr_hi, _ = _mk_set_gp(h_ref, f_ref, sg_25, mu_gp_hi)
        h_gpa_hi, _ = _mk_set_gp(h_alt, f_alt, sg_25, mu_gp_hi)

        cat = str(r.c3_category)
        do_r_s5 = cat in {"canon_5ss_pat", "canon_3ss_pat", "deep_cryptic_5ss", "deep_cryptic_3ss", "deep_missense_pat"}
        do_r_s3 = do_r_s5
        do_r_sc = cat in {"canon_5ss_pat", "canon_3ss_pat", "deep_missense_pat"}
        do_r_gp = cat in {"deep_missense_ben", "deep_missense_pat"}

        # Ref batch: [h_ref, h_gpr_all, h_gpr_lo, h_gpr_hi] + optional R=20 rand_gp on ref
        ref_list = [h_ref, h_gpr_all, h_gpr_lo, h_gpr_hi]
        if do_r_gp:
            ref_list.extend([_mk_set_gp(h_ref, f_ref, rf, rm, match_norm_to=n_gp_r)[0] for rf, rm in zip(rand_gp_sets, rand_gp_means, strict=True)])
        ll_ref_all, _ = _run_chunked(ref_list, ids_r, c)
        ll_r_cl = ll_ref_all[0]

        # Alt batch
        alt_list = [h_alt, h_id, h_s5_25, h_s5_10, h_s5_50, h_s3_25, h_s3p_25, h_sc_25, h_sc_10, h_sc_50, h_gpa_all, h_gpa_lo, h_gpa_hi]
        r_s5_list = [_mk_patch(rf, match_norm_to=n_s5)[0] for rf in rand_s5_sets] if do_r_s5 else []
        r_s3_list = [_mk_patch(rf, match_norm_to=n_s3)[0] for rf in rand_s3_sets] if do_r_s3 else []
        r_sc_list = [_mk_patch(rf, match_norm_to=n_sc)[0] for rf in rand_sc_sets] if do_r_sc else []
        alt_list.extend(r_s5_list + r_s3_list + r_sc_list)
        ll_alt_all, loc_alt_all = _run_chunked(alt_list, ids_a, c)
        ll_a_cl = ll_alt_all[0]
        id_err = abs(ll_alt_all[1] - ll_a_cl)
        max_id_err = max(max_id_err, id_err)
        if idx_row < 5:
            # Verify exact bit-for-bit equivalence of skipping L31+L30.mlp at matching batch size=1
            lg_chk_full, _ = model.forward_from_layer(h_alt.unsqueeze(0), start_layer=27)
            ft_full, _ = _seq_ll_batch(lg_chk_full, ids_a, c)
            ft_fast, _ = _run_chunked([h_alt], ids_a, c, fast_tail=True, chunk_sz=1)
            ft_err = abs(ft_full[0] - ft_fast[0])
            max_fast_tail_err = max(max_fast_tail_err, ft_err)
            if ft_err >= 1e-4:
                raise RuntimeError(f"Fast-tail mismatch on idx {c3_i}: {ft_err}")

        # Direct Logit Lens at L26
        dir_a = torch.stack([h_alt, h_s5_25, h_s3_25, h_sc_25], dim=0)
        lg_dir_a = F.linear(_rmsnorm(dir_a, model.final_norm_weight, eps=model.eps), model.lm_head_weight).float()
        dl_a, _ = _seq_ll_batch(lg_dir_a, ids_a.expand(4, -1), c)
        lg_dir_r = F.linear(_rmsnorm(h_ref.unsqueeze(0), model.final_norm_weight, eps=model.eps), model.lm_head_weight).float()
        dl_r, _ = _seq_ll_batch(lg_dir_r, ids_r, c)

        # M=3 Haar-orthogonal Q rotation controls (preserves exact ||h|| and ||dh||!)
        q_res_s5_l, q_res_s3_l, q_res_sc_l, q_sh_gp_l = [], [], [], []
        q_a_tensors = [dir_a @ q_mat for q_mat in q_mats]  # 3 x [4, L, 4096]
        bq_all = torch.cat(q_a_tensors, dim=0)  # [12, L, 4096]
        ll_qa_all: list[float] = []
        for i0 in range(0, 12, 6):
            xq = bq_all[i0 : i0 + 6]
            for li in (27, 28, 29):
                xq = model.run_layer(xq, li)
            xq = _run_l30_mixer(xq)
            lg_qa = F.linear(_rmsnorm(xq, model.final_norm_weight, eps=model.eps), model.lm_head_weight).float()
            lq_t, _ = _seq_ll_batch(lg_qa, ids_a.expand(xq.shape[0], -1), c)
            ll_qa_all.extend(lq_t)
        for m_i in range(len(q_mats)):
            base = m_i * 4
            q_res_s5_l.append(ll_qa_all[base + 1] - ll_qa_all[base])
            q_res_s3_l.append(ll_qa_all[base + 2] - ll_qa_all[base])
            q_res_sc_l.append(ll_qa_all[base + 3] - ll_qa_all[base])
        if do_r_gp:
            pair_r = torch.stack([h_ref, h_gpr_all], dim=0)
            bq_r_all = torch.cat([pair_r @ q_mat for q_mat in q_mats], dim=0)  # [6, L, 4096]
            xq_r = bq_r_all
            for li in (27, 28, 29):
                xq_r = model.run_layer(xq_r, li)
            xq_r = _run_l30_mixer(xq_r)
            lg_qr = F.linear(_rmsnorm(xq_r, model.final_norm_weight, eps=model.eps), model.lm_head_weight).float()
            ll_qr_all, _ = _seq_ll_batch(lg_qr, ids_r.expand(6, -1), c)
            for m_i in range(len(q_mats)):
                q_sh_gp_l.append(ll_qr_all[m_i * 2 + 1] - ll_qr_all[m_i * 2])

        rec: dict[str, Any] = {
            "c3_idx": c3_i,
            "variant_id": r.variant_id,
            "gene_name": r.gene_name,
            "gene_homology_cluster": r.gene_homology_cluster,
            "split": r.split,
            "c3_category": cat,
            "strand": r.strand,
            "label": int(r.label),
            "gnomad_loeuf": float(r.gnomad_loeuf) if pd.notna(r.gnomad_loeuf) else np.nan,
            "ll_ref_clean": ll_r_cl,
            "dll_clean": ll_a_cl - ll_r_cl,
            "identity_abs_err": id_err,
            "norm_dh_s5_25": n_s5,
            "norm_dh_s3_25": n_s3,
            "norm_dh_sc_25": n_sc,
            "norm_dh_gp25_ref": n_gp_r,
            "rescue_s5_25": ll_alt_all[2] - ll_a_cl,
            "rescue_s5_25_loc32": loc_alt_all[2] - loc_alt_all[0],
            "rescue_s5_10": ll_alt_all[3] - ll_a_cl,
            "rescue_s5_50": ll_alt_all[4] - ll_a_cl,
            "rescue_s3_25": ll_alt_all[5] - ll_a_cl,
            "rescue_s3_25_loc32": loc_alt_all[5] - loc_alt_all[0],
            "rescue_s3p_25": ll_alt_all[6] - ll_a_cl,
            "rescue_sc_25": ll_alt_all[7] - ll_a_cl,
            "rescue_sc_25_loc32": loc_alt_all[7] - loc_alt_all[0],
            "rescue_sc_10": ll_alt_all[8] - ll_a_cl,
            "rescue_sc_50": ll_alt_all[9] - ll_a_cl,
            "dir26_dll_clean": dl_a[0] - dl_r[0],
            "dir26_res_s5": dl_a[1] - dl_a[0],
            "dir26_res_s3": dl_a[2] - dl_a[0],
            "dir26_res_sc": dl_a[3] - dl_a[0],
            "q_res_s5": float(np.mean(q_res_s5_l)),
            "q_res_s3": float(np.mean(q_res_s3_l)),
            "q_res_sc": float(np.mean(q_res_sc_l)),
            "shift_gp25_ref": ll_ref_all[1] - ll_r_cl,
            "shift_gp25_alt": ll_alt_all[10] - ll_a_cl,
            "dll_ablate_gp25": ll_alt_all[10] - ll_ref_all[1],
            "shift_ref_to_lo": ll_ref_all[2] - ll_r_cl,
            "shift_ref_to_hi": ll_ref_all[3] - ll_r_cl,
            "dll_to_lo": ll_alt_all[11] - ll_ref_all[2],
            "dll_to_hi": ll_alt_all[12] - ll_ref_all[3],
            "q_shift_gp25_ref": float(np.mean(q_sh_gp_l)) if q_sh_gp_l else np.nan,
            "rand_gp25_mean_shift_ref": float(np.mean([x - ll_r_cl for x in ll_ref_all[4:]])) if do_r_gp else np.nan,
            "rand_gp25_mean_abs_shift_ref": float(np.mean([abs(x - ll_r_cl) for x in ll_ref_all[4:]])) if do_r_gp else np.nan,
        }

        off = 13
        if do_r_s5:
            vals = [x - ll_a_cl for x in ll_alt_all[off : off + n_r]]
            off += n_r
            rec["rand_s5_mean_rescue"] = float(np.mean(vals))
            rec["rand_s5_q95_rescue"] = float(np.quantile(vals, 0.95))
        else:
            rec["rand_s5_mean_rescue"] = np.nan
            rec["rand_s5_q95_rescue"] = np.nan
        if do_r_s3:
            vals = [x - ll_a_cl for x in ll_alt_all[off : off + n_r]]
            off += n_r
            rec["rand_s3_mean_rescue"] = float(np.mean(vals))
            rec["rand_s3_q95_rescue"] = float(np.quantile(vals, 0.95))
        else:
            rec["rand_s3_mean_rescue"] = np.nan
            rec["rand_s3_q95_rescue"] = np.nan
        if do_r_sc:
            vals = [x - ll_a_cl for x in ll_alt_all[off : off + n_r]]
            off += n_r
            rec["rand_sc_mean_rescue"] = float(np.mean(vals))
            rec["rand_sc_q95_rescue"] = float(np.quantile(vals, 0.95))
        else:
            rec["rand_sc_mean_rescue"] = np.nan
            rec["rand_sc_q95_rescue"] = np.nan

        rows.append(rec)
        if (idx_row + 1) % 20 == 0 or (idx_row + 1) == len(m):
            dt = time.time() - t0
            print(f"[C4-CAUSAL] {idx_row+1}/{len(m)} ({dt:.1f}s, {1000*dt/(idx_row+1):.1f} ms/var) max_id={max_id_err:.2e} max_ft={max_fast_tail_err:.2e}", flush=True)

    if max_id_err >= 1e-4:
        raise RuntimeError(f"Identity sanity check FAILED: max_id_err={max_id_err}")

    # Free Q matrices and pretrained layers before Pass 2
    del q_mats
    model.clear_pinned()
    model._resident = {
        idx: {k: v.to(device=model.device) for k, v in sd.items()}
        for idx, sd in rand_cpu.items()
    }
    del rand_cpu
    gc.collect()
    torch.cuda.empty_cache()

    print(f"[C4-CAUSAL] Pass 2: scale-normalized random downstream L27..L31 on {len(m)} variants...", flush=True)
    for idx_row, r in enumerate(m.itertuples(index=False)):
        c3_i = int(r.c3_idx)
        payload = torch.load(str(h26_dir / f"h26_{c3_i}.pt"), map_location="cuda", weights_only=True)
        h_ref = payload["h26_ref"].to(device="cuda", dtype=torch.bfloat16)
        h_alt = payload["h26_alt"].to(device="cuda", dtype=torch.bfloat16)
        c = int(payload["center"])
        seq_len = h_ref.shape[0]
        p0, p1 = max(0, c - 4), min(seq_len, c + 33)
        ids_r = torch.tensor([list(r.ref_seq.encode("utf-8"))], dtype=torch.long, device="cuda")
        ids_a = torch.tensor([list(r.alt_seq.encode("utf-8"))], dtype=torch.long, device="cuda")
        f_ref = sae.encode_per_token_topk(h_ref)
        f_alt = sae.encode_per_token_topk(h_alt)

        h_s5 = h_alt.clone()
        h_s5[p0:p1] = h_s5[p0:p1] + _patch_delta(f_alt, f_ref, W_T_f32, s5_25, p0, p1)
        h_s3 = h_alt.clone()
        h_s3[p0:p1] = h_s3[p0:p1] + _patch_delta(f_alt, f_ref, W_T_f32, s3_25, p0, p1)
        h_sc = h_alt.clone()
        h_sc[p0:p1] = h_sc[p0:p1] + _patch_delta(f_alt, f_ref, W_T_f32, sc_25, p0, p1)
        h_gpr = h_ref + ((mu_gp_all.unsqueeze(0) - f_ref[:, sg_25].float()) @ W_T_f32[sg_25]).to(h_ref.dtype)

        rw_r, _ = _run_chunked([h_ref, h_gpr], ids_r, c, fast_tail=False, chunk_sz=4)
        rw_a, _ = _run_chunked([h_alt, h_s5, h_s3, h_sc], ids_a, c, fast_tail=False, chunk_sz=4)
        rows[idx_row]["rw_norm_dll_clean"] = rw_a[0] - rw_r[0]
        rows[idx_row]["rw_norm_res_s5"] = rw_a[1] - rw_a[0]
        rows[idx_row]["rw_norm_res_s3"] = rw_a[2] - rw_a[0]
        rows[idx_row]["rw_norm_res_sc"] = rw_a[3] - rw_a[0]
        rows[idx_row]["rw_norm_shift_gp25_ref"] = rw_r[1] - rw_r[0]
        if (idx_row + 1) % 100 == 0 or (idx_row + 1) == len(m):
            print(f"[C4-RW-NORM] {idx_row+1}/{len(m)} ({time.time()-t0:.1f}s)", flush=True)

    out_df = pd.DataFrame(rows)
    if args.merge_with:
        prev = pd.read_csv(out_dir / args.merge_with, low_memory=False)
        out_df = pd.concat([prev, out_df], ignore_index=True).drop_duplicates("c3_idx", keep="last").sort_values("c3_idx").reset_index(drop=True)
        max_id_err = max(max_id_err, float(out_df["identity_abs_err"].abs().max()))
    out_path = out_dir / args.output_name
    out_df.to_csv(out_path, index=False, compression="gzip")
    meta = {
        "n_variants": int(len(out_df)),
        "by_split": {str(k): int(v) for k, v in out_df["split"].value_counts().to_dict().items()},
        "max_identity_abs_err": float(max_id_err),
        "n_rand_controls": n_r,
        "haar_seeds": HAAR_SEEDS,
        "elapsed_seconds": round(time.time() - t0, 2),
        "output": args.output_name,
    }
    if not args.pilot_exploration_only:
        (out_dir / "c4_causal_summary.json").write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")
    print(f"[DONE] Saved {out_path} | {json.dumps(meta)}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
