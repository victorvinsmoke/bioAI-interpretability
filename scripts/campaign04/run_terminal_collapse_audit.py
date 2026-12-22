#!/usr/bin/env python3
"""Bi-scale weight collapse audit & causal layer-deletion suite (Evo 2 7B & 1B-Base).

Audits:
  1. Per-layer weight absmax & Frobenius norms across ALL 32 layers of Evo 2 7B
     (`data/cache/campaign03/evo2_7b_262k_layers/`) and ALL 25 layers of Evo 2 1B-Base
     (`data/raw/campaign03/evo2_1b_base/model.safetensors`).
  2. Evo 2 7B causal layer-deletion suite (cached `h_26` pairs in `h26_causal/`):
     - clean (full L27..31 + residual norms L26..L31)
     - skip_L31 (omit L31)
     - skip_L31_L30mlp (omit L30.mlp AND L31)
     - skip_L30mixer (omit active penultimate HCL mixer L30.mixer)
     - skip_L29, skip_L28, skip_L27
     - direct_logit_lens_L26 (skip all L27..L31)
  3. Evo 2 1B-Base causal layer-deletion suite (same variants, batch_size=8):
     - 1b_clean, 1b_skip_L24, 1b_skip_L24_L23mlp, 1b_skip_L23mixer, 1b_skip_L22, 1b_skip_L17
     - residual norms 1b_norm_L17..1b_norm_L24
  4. Hurwitz-stable random-weight Evo 2 1B control (seed=202608):
     - rw1b_clean, rw1b_skip_L24_L23mlp, rw1b_skip_L17, rw1b_norm_L23, rw1b_norm_L24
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
from safetensors.torch import load_file

SCRIPT_DIR = Path(__file__).resolve().parent
REPO_ROOT = SCRIPT_DIR.parents[1]
sys.path.insert(0, str(REPO_ROOT / "scripts" / "campaign03"))

from evo2_streaming import (  # noqa: E402
    Evo2Streaming7B,
    _causal_depthwise_conv1d,
    _fft_conv_cached,
    _interleave,
    _rmsnorm,
)


def _seq_ll_batch(logits: torch.Tensor, ids: torch.Tensor, centers: list[int]) -> list[float]:
    lp = F.pad(
        F.log_softmax(logits[:, :-1, :].float(), dim=-1).gather(-1, ids[:, 1:].unsqueeze(-1)).squeeze(-1),
        (1, 0),
        value=0.0,
    )
    return [float(lp[j, centers[j] :].sum().item()) for j in range(ids.shape[0])]


def _run_hyena_mixer_sd(x: torch.Tensor, sd: dict[str, torch.Tensor], ftype: str, eps: float = 1e-6) -> torch.Tensor:
    """Exact mixer residual output (x + mixer(norm(x))) matching evo2_streaming.py."""
    hidden = x.shape[-1]
    seq_len = x.shape[1]
    xn = _rmsnorm(x, sd["mixer_norm.weight"], eps=eps)
    z = F.linear(xn, sd["mixer.in_proj.weight"], sd.get("mixer.in_proj.bias")).permute(0, 2, 1)
    z = _causal_depthwise_conv1d(z, sd["mixer.short_conv_weight"], sd.get("mixer.short_conv_bias"))
    z = _interleave(z)
    x2, x1, v = z.split(hidden, dim=1)
    x1v = x1 * v
    if ftype == "s":
        h_filt = sd["mixer.long_filter"]
        if h_filt.dim() == 2:
            h_filt = h_filt.unsqueeze(1)
        if h_filt.shape[0] < hidden:
            h_filt = h_filt.repeat_interleave(hidden // h_filt.shape[0], dim=0)
        y = _causal_depthwise_conv1d(x1v, h_filt, bias=None) * x2
    elif ftype == "m":
        kf_key = ("_hcm_kf_cache", seq_len)
        k_f = sd.get(kf_key)
        if k_f is None or k_f.device != x.device:
            h_filt = sd["mixer.long_filter"]
            if h_filt.dim() == 2:
                h_filt = h_filt.unsqueeze(1)
            if h_filt.shape[0] < hidden:
                h_filt = h_filt.repeat_interleave(hidden // h_filt.shape[0], dim=0)
            k_len = h_filt.shape[-1]
            filt = h_filt[..., :seq_len] if k_len >= seq_len else F.pad(h_filt, (0, seq_len - k_len))
            n_fft = 2 * seq_len
            k_f = (torch.fft.rfft(filt.to(torch.float32), n=n_fft) / n_fft).reshape(-1, n_fft // 2 + 1).unsqueeze(0)
            sd[kf_key] = k_f
        y = _fft_conv_cached(x1v, k_f, sd["mixer.D"]) * x2
    else:
        kf_key = ("_hcl_kf_cache", seq_len)
        k_f = sd.get(kf_key)
        if k_f is None or k_f.device != x.device:
            log_poles = sd["mixer.log_poles"].to(device=x.device, dtype=torch.float32)
            residues = sd["mixer.residues"].to(device=x.device, dtype=torch.float32)
            if log_poles.dim() == 3 and log_poles.shape[-1] == 1:
                log_poles = log_poles.squeeze(-1)
            if residues.dim() == 3 and residues.shape[-1] == 1:
                residues = residues.squeeze(-1)
            t = torch.arange(seq_len, device=x.device, dtype=torch.float32)
            filt = torch.empty((hidden, 1, seq_len), device=x.device, dtype=torch.float32)
            for c0 in range(0, hidden, 512):
                c1 = min(hidden, c0 + 512)
                lp = log_poles[c0:c1]
                rs = residues[c0:c1]
                val = torch.einsum("cs,cst->ct", rs, torch.exp(lp[..., None] * t[None, None, :]))
                filt[c0:c1, 0, :] = val
            n_fft = 2 * seq_len
            k_f = (torch.fft.rfft(filt, n=n_fft) / n_fft).reshape(-1, n_fft // 2 + 1).unsqueeze(0)
            del filt
            sd[kf_key] = k_f
        y = _fft_conv_cached(x1v, k_f, sd["mixer.D"]) * x2
    return F.linear(y.permute(0, 2, 1), sd["mixer.out_proj.weight"], sd.get("mixer.out_proj.bias")) + x


def _run_mlp_sd(x: torch.Tensor, sd: dict[str, torch.Tensor], eps: float = 1e-6, layer_idx: int = 1) -> torch.Tensor:
    hn = _rmsnorm(x, sd["mlp_norm.weight"], eps=eps)
    gate = F.linear(hn, sd["mlp.gate_proj.weight"])
    if layer_idx == 0:
        gate = F.gelu(gate)
    up = F.linear(hn, sd["mlp.up_proj.weight"])
    return F.linear(gate * up, sd["mlp.down_proj.weight"]) + x


def _build_weight_collapse_profile(layers_dir: Path, evo1b_dir: Path, out_path: Path) -> dict[str, Any]:
    cfg7 = json.loads((layers_dir / "config.json").read_text(encoding="utf-8"))
    prof7: list[dict[str, Any]] = []
    for i in range(int(cfg7["num_layers"])):
        sd = load_file(str(layers_dir / f"layer_{i:02d}.safetensors"), device="cpu")
        lt = (
            "attn" if i in cfg7["attn_layer_idxs"]
            else ("hcs" if i in cfg7["hcs_layer_idxs"] else ("hcm" if i in cfg7["hcm_layer_idxs"] else "hcl"))
        )
        prof7.append({
            "layer": i,
            "type": lt,
            "mixer_norm_absmax": round(float(sd["mixer_norm.weight"].float().abs().max().item()), 6),
            "mixer_norm_frob": round(float(sd["mixer_norm.weight"].float().norm().item()), 6),
            "mlp_norm_absmax": round(float(sd["mlp_norm.weight"].float().abs().max().item()), 6),
            "mlp_norm_frob": round(float(sd["mlp_norm.weight"].float().norm().item()), 6),
            "mixer_out_absmax": round(float(sd["mixer.out_proj.weight"].float().abs().max().item()), 6),
            "mixer_out_frob": round(float(sd["mixer.out_proj.weight"].float().norm().item()), 6),
            "mlp_down_absmax": round(float(sd["mlp.down_proj.weight"].float().abs().max().item()), 6),
            "mlp_down_frob": round(float(sd["mlp.down_proj.weight"].float().norm().item()), 6),
            "mlp_gate_absmax": round(float(sd["mlp.gate_proj.weight"].float().abs().max().item()), 6),
        })
        del sd

    cfg1 = json.loads((evo1b_dir / "config.json").read_text(encoding="utf-8"))
    sd1 = load_file(str(evo1b_dir / "model.safetensors"), device="cpu")
    prof1: list[dict[str, Any]] = []
    for i in range(int(cfg1["num_layers"])):
        lt = (
            "attn" if i in cfg1["attn_layer_idxs"]
            else ("hcs" if i in cfg1["hcs_layer_idxs"] else ("hcm" if i in cfg1["hcm_layer_idxs"] else "hcl"))
        )
        p = f"model.layers.{i}"
        prof1.append({
            "layer": i,
            "type": lt,
            "mixer_norm_absmax": round(float(sd1[f"{p}.mixer_norm.weight"].float().abs().max().item()), 6),
            "mixer_norm_frob": round(float(sd1[f"{p}.mixer_norm.weight"].float().norm().item()), 6),
            "mlp_norm_absmax": round(float(sd1[f"{p}.mlp_norm.weight"].float().abs().max().item()), 6),
            "mlp_norm_frob": round(float(sd1[f"{p}.mlp_norm.weight"].float().norm().item()), 6),
            "mixer_out_absmax": round(float(sd1[f"{p}.mixer.out_proj.weight"].float().abs().max().item()), 6),
            "mixer_out_frob": round(float(sd1[f"{p}.mixer.out_proj.weight"].float().norm().item()), 6),
            "mlp_down_absmax": round(float(sd1[f"{p}.mlp.down_proj.weight"].float().abs().max().item()), 6),
            "mlp_down_frob": round(float(sd1[f"{p}.mlp.down_proj.weight"].float().norm().item()), 6),
            "mlp_gate_absmax": round(float(sd1[f"{p}.mlp.gate_proj.weight"].float().abs().max().item()), 6),
        })
    del sd1
    payload = {"evo2_7b": prof7, "evo2_1b": prof1}
    out_path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    return payload


@torch.inference_mode()
def _run_1b_layer_deletion(
    model_obj: Any,
    m: pd.DataFrame,
    *,
    prefix: str,
    batch_size: int = 8,
    run_full_suite: bool = True,
) -> dict[str, np.ndarray]:
    """Run explicit layer-skipping deletion suite on Evo 2 1B-Base (trained or random)."""
    n = len(m)
    ref_seqs = m["ref_seq"].tolist()
    alt_seqs = m["alt_seq"].tolist()
    centers = m["sense_center_idx"].to_numpy(dtype=np.int32)
    layers = model_obj.model.layers
    final_norm = model_obj.model.final_norm
    lm_head = model_obj.lm_head
    num_layers = len(layers)

    def _finish_logits(h: torch.Tensor) -> torch.Tensor:
        return lm_head(final_norm(h)).float()

    def _forward_skip(x0: torch.Tensor, pos_ids: torch.Tensor, *, skip_layer: int | None = None, skip_l23_mlp: bool = False, skip_l23_mixer: bool = False, stop_after: int | None = None) -> tuple[torch.Tensor, dict[int, float]]:
        h = x0
        norms: dict[int, float] = {}
        last = num_layers - 1 if stop_after is None else stop_after
        for li in range(last + 1):
            if skip_layer is not None and li == skip_layer:
                continue
            lyr = layers[li]
            if li == 23 and (skip_l23_mlp or skip_l23_mixer):
                if not skip_l23_mixer:
                    h = lyr.mixer(lyr.mixer_norm(h)) + h
                if not skip_l23_mlp:
                    h = lyr.mlp(lyr.mlp_norm(h)) + h
            else:
                h = lyr(h, position_ids=pos_ids, use_cache=False)
            if li >= 17 and stop_after is None and skip_layer is None and not skip_l23_mlp and not skip_l23_mixer:
                norms[li] = float(h[0].float().norm().item())
        return _finish_logits(h), norms

    keys = ["clean", "skip_L24_L23mlp", "skip_L17"]
    if run_full_suite:
        keys.extend(["skip_L24", "skip_L23mixer", "skip_L22"])
    out: dict[str, np.ndarray] = {f"{prefix}_{k}": np.empty(n, dtype=np.float64) for k in keys}
    norm_layers = list(range(17, 25)) if run_full_suite else [23, 24]
    for li in norm_layers:
        out[f"{prefix}_norm_L{li}"] = np.empty(n, dtype=np.float64)

    max_check_err = 0.0
    t0 = time.time()
    for b0 in range(0, n, batch_size):
        b1 = min(n, b0 + batch_size)
        bs = b1 - b0
        c_list = [int(x) for x in centers[b0:b1]]
        ids_r = torch.tensor([list(s.encode("utf-8")) for s in ref_seqs[b0:b1]], dtype=torch.long, device="cuda")
        ids_a = torch.tensor([list(s.encode("utf-8")) for s in alt_seqs[b0:b1]], dtype=torch.long, device="cuda")
        seq_len = ids_r.shape[1]
        pos_ids = torch.arange(seq_len, device="cuda").unsqueeze(0).expand(bs, -1)

        emb_r = model_obj.model.embed_tokens(ids_r)
        emb_a = model_obj.model.embed_tokens(ids_a)

        # Prefix up to L16 (shared across ALL conditions!)
        hr16 = emb_r
        ha16 = emb_a
        for li in range(17):
            hr16 = layers[li](hr16, position_ids=pos_ids, use_cache=False)
            ha16 = layers[li](ha16, position_ids=pos_ids, use_cache=False)

        def _tail(h_in: torch.Tensor, *, skip_l: int | None = None, skip_l23_mlp: bool = False, skip_l23_mixer: bool = False, stop_after: int | None = None, record_norms: bool = False, _bs: int = bs, _pos_ids: torch.Tensor = pos_ids) -> tuple[torch.Tensor, np.ndarray | None]:
            h = h_in
            last = num_layers - 1 if stop_after is None else stop_after
            nr = np.zeros((_bs, len(norm_layers)), dtype=np.float64) if record_norms else None
            for li in range(17, last + 1):
                if skip_l is not None and li == skip_l:
                    continue
                lyr = layers[li]
                if li == 23 and (skip_l23_mlp or skip_l23_mixer):
                    if not skip_l23_mixer:
                        h = lyr.mixer(lyr.mixer_norm(h)) + h
                    if not skip_l23_mlp:
                        h = lyr.mlp(lyr.mlp_norm(h)) + h
                else:
                    h = lyr(h, position_ids=_pos_ids, use_cache=False)
                if record_norms and li in norm_layers:
                    col = norm_layers.index(li)
                    # Frobenius norm over [L, D] per sequence in fp64 (prevents fp32 overflow > 1e19!)
                    nr[:, col] = h.double().flatten(1).norm(dim=-1).cpu().numpy()
            return _finish_logits(h), nr

        # Exact reference check on first batch
        lg_r_cl, nr_mat = _tail(hr16, record_norms=True)
        lg_a_cl, _ = _tail(ha16)
        ll_r_cl = _seq_ll_batch(lg_r_cl, ids_r, c_list)
        ll_a_cl = _seq_ll_batch(lg_a_cl, ids_a, c_list)
        dll_cl = [ll_a_cl[j] - ll_r_cl[j] for j in range(bs)]
        if b0 == 0:
            ref_r = model_obj(ids_r, use_cache=False).logits
            ref_a = model_obj(ids_a, use_cache=False).logits
            ref_llr = _seq_ll_batch(ref_r, ids_r, c_list)
            ref_lla = _seq_ll_batch(ref_a, ids_a, c_list)
            max_check_err = max(abs((ref_lla[j] - ref_llr[j]) - dll_cl[j]) for j in range(bs))
            print(f"[{prefix.upper()}] Exact clean helper check max_err={max_check_err:.3e}", flush=True)
            if max_check_err >= 1e-3:
                raise RuntimeError(f"{prefix} helper mismatch: {max_check_err}")
            del ref_r, ref_a

        out[f"{prefix}_clean"][b0:b1] = dll_cl
        for col, li in enumerate(norm_layers):
            out[f"{prefix}_norm_L{li}"][b0:b1] = nr_mat[:, col]

        def _eval_cond(name: str, _hr: torch.Tensor = hr16, _ha: torch.Tensor = ha16, _ir: torch.Tensor = ids_r, _ia: torch.Tensor = ids_a, _cl: list[int] = c_list, _b0: int = b0, _b1: int = b1, _bs: int = bs, **kw: Any) -> None:
            lgr, _ = _tail(_hr, **kw)
            lga, _ = _tail(_ha, **kw)
            llr = _seq_ll_batch(lgr, _ir, _cl)
            lla = _seq_ll_batch(lga, _ia, _cl)
            out[f"{prefix}_{name}"][_b0:_b1] = [lla[j] - llr[j] for j in range(_bs)]

        _eval_cond("skip_L24_L23mlp", stop_after=23, skip_l23_mlp=True)
        _eval_cond("skip_L17", skip_l=17)
        if run_full_suite:
            _eval_cond("skip_L24", stop_after=23)
            _eval_cond("skip_L23mixer", skip_l23_mixer=True)
            _eval_cond("skip_L22", skip_l=22)

        if (b0 // batch_size) % 20 == 0 or b1 == n:
            print(f"[{prefix.upper()}] {b1}/{n} ({time.time()-t0:.1f}s)", flush=True)
    return out


@torch.inference_mode()
def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--pilot-exploration-only", action="store_true")
    parser.add_argument("--validation-only", action="store_true")
    parser.add_argument("--merge-with", type=str, default=None)
    parser.add_argument("--output-name", type=str, default="terminal_collapse_results.csv.gz")
    parser.add_argument("--seed", type=int, default=202608)
    args = parser.parse_args()
    if args.pilot_exploration_only and args.validation_only:
        raise ValueError("Cannot pass both --pilot-exploration-only and --validation-only.")

    layers_dir = REPO_ROOT / "data" / "cache" / "campaign03" / "evo2_7b_262k_layers"
    evo1b_dir = REPO_ROOT / "data" / "raw" / "campaign03" / "evo2_1b_base"
    h26_dir = REPO_ROOT / "data" / "cache" / "campaign03" / "h26_causal"
    proc3 = REPO_ROOT / "data" / "processed" / "campaign03"
    out_dir = REPO_ROOT / "data" / "processed" / "campaign04"
    out_dir.mkdir(parents=True, exist_ok=True)

    prof_path = out_dir / "weight_collapse_profile.json"
    if not prof_path.is_file():
        print("[COLLAPSE] Building bi-scale weight collapse profile...", flush=True)
        _build_weight_collapse_profile(layers_dir, evo1b_dir, prof_path)

    manifest = pd.read_csv(proc3 / "c3_cohort_manifest.csv.gz", low_memory=False)
    seqs = pd.read_csv(proc3 / "c3_cohort_seqs.csv.gz", low_memory=False)
    m = manifest[manifest["in_cohort_causal"] == 1].merge(
        seqs[["c3_idx", "ref_seq", "alt_seq"]], on="c3_idx", how="inner"
    ).sort_values("c3_idx").reset_index(drop=True)
    if args.pilot_exploration_only:
        m = m[m["split"] == "exploration"].reset_index(drop=True)
    elif args.validation_only:
        m = m[m["split"] == "validation"].reset_index(drop=True)
    print(f"[COLLAPSE] Running on {len(m)} variants (pilot_exp={args.pilot_exploration_only}, val_only={args.validation_only})", flush=True)

    # Part A: Evo 2 7B causal layer-deletion suite
    model7 = Evo2Streaming7B(layers_dir, device="cuda", dtype=torch.bfloat16)
    model7.pin_layers([27, 28, 29, 30, 31])
    sds = model7._resident

    fn_w = model7.final_norm_weight
    lh_w = model7.lm_head_weight
    eps7 = model7.eps

    def _finish7(h: torch.Tensor, _fn: torch.Tensor = fn_w, _lh: torch.Tensor = lh_w, _eps: float = eps7) -> torch.Tensor:
        return F.linear(_rmsnorm(h, _fn, eps=_eps), _lh).float()

    rows: list[dict[str, Any]] = []
    max_7b_check_err = 0.0
    t0 = time.time()
    for i, r in enumerate(m.itertuples(index=False)):
        c3_i = int(r.c3_idx)
        p = torch.load(str(h26_dir / f"h26_{c3_i}.pt"), map_location="cuda", weights_only=True)
        h_ref = p["h26_ref"].to(device="cuda", dtype=torch.bfloat16)
        h_alt = p["h26_alt"].to(device="cuda", dtype=torch.bfloat16)
        c = int(p["center"])
        ids_r = torch.tensor([list(r.ref_seq.encode("utf-8"))], dtype=torch.long, device="cuda")
        ids_a = torch.tensor([list(r.alt_seq.encode("utf-8"))], dtype=torch.long, device="cuda")
        ids_pair = torch.cat([ids_r, ids_a], dim=0)
        pair = torch.stack([h_ref, h_alt], dim=0)  # [2, L, 4096]

        # Run full clean path capturing each layer output (and verify against forward_from_layer on first 5)
        caps: dict[int, torch.Tensor] = {26: pair}
        x = pair
        for li in range(27, 32):
            x = model7.run_layer(x, li)
            caps[li] = x
        ll_cl = _seq_ll_batch(_finish7(caps[31]), ids_pair, [c, c])
        dll_cl = ll_cl[1] - ll_cl[0]
        if i < 5:
            lg_ref, _ = model7.forward_from_layer(pair, start_layer=27)
            ll_ref = _seq_ll_batch(lg_ref, ids_pair, [c, c])
            err = abs((ll_ref[1] - ll_ref[0]) - dll_cl)
            max_7b_check_err = max(max_7b_check_err, err)
            if err >= 1e-3:
                raise RuntimeError(f"7B clean helper mismatch: {err}")

        # 1. skip_L31
        ll_s31 = _seq_ll_batch(_finish7(caps[30]), ids_pair, [c, c])
        # 2. skip_L31_L30mlp (run ONLY L30.mixer from caps[29] -> final_norm -> lm_head)
        h30_mix = _run_hyena_mixer_sd(caps[29], sds[30], ftype="l", eps=model7.eps)
        ll_s31_30m = _seq_ll_batch(_finish7(h30_mix), ids_pair, [c, c])
        # 3. skip_L30mixer (run ONLY L30.mlp from caps[29] -> L31 -> final_norm -> lm_head)
        h30_nomix = _run_mlp_sd(caps[29], sds[30], eps=model7.eps, layer_idx=30)
        h31_nomix = model7.run_layer(h30_nomix, 31)
        ll_s30_nomix = _seq_ll_batch(_finish7(h31_nomix), ids_pair, [c, c])
        # 4. skip_L29 (feed caps[28] into L30 -> L31)
        h_s29 = model7.run_layer(model7.run_layer(caps[28], 30), 31)
        ll_s29 = _seq_ll_batch(_finish7(h_s29), ids_pair, [c, c])
        # 5. skip_L28 (feed caps[27] into L29 -> L30 -> L31)
        h_s28 = model7.run_layer(model7.run_layer(model7.run_layer(caps[27], 29), 30), 31)
        ll_s28 = _seq_ll_batch(_finish7(h_s28), ids_pair, [c, c])
        # 6. skip_L27 (feed caps[26] into L28 -> L29 -> L30 -> L31)
        h_s27 = caps[26]
        for li in [28, 29, 30, 31]:
            h_s27 = model7.run_layer(h_s27, li)
        ll_s27 = _seq_ll_batch(_finish7(h_s27), ids_pair, [c, c])
        # 7. direct logit lens at L26
        ll_dir26 = _seq_ll_batch(_finish7(caps[26]), ids_pair, [c, c])

        rec: dict[str, Any] = {
            "c3_idx": c3_i,
            "variant_id": r.variant_id,
            "gene_name": r.gene_name,
            "gene_homology_cluster": r.gene_homology_cluster,
            "split": r.split,
            "c3_category": r.c3_category,
            "strand": r.strand,
            "label": int(r.label),
            "e7_dll_clean": dll_cl,
            "e7_dll_skip_L31": ll_s31[1] - ll_s31[0],
            "e7_dll_skip_L31_L30mlp": ll_s31_30m[1] - ll_s31_30m[0],
            "e7_dll_skip_L30mixer": ll_s30_nomix[1] - ll_s30_nomix[0],
            "e7_dll_skip_L29": ll_s29[1] - ll_s29[0],
            "e7_dll_skip_L28": ll_s28[1] - ll_s28[0],
            "e7_dll_skip_L27": ll_s27[1] - ll_s27[0],
            "e7_dll_dir26": ll_dir26[1] - ll_dir26[0],
        }
        for li in range(26, 32):
            rec[f"e7_norm_L{li}"] = float(caps[li][0].float().norm().item())
        rows.append(rec)

        if (i + 1) % 60 == 0 or (i + 1) == len(m):
            print(f"[7B-COLLAPSE] {i+1}/{len(m)} ({time.time()-t0:.1f}s, max_chk={max_7b_check_err:.2e})", flush=True)

    df = pd.DataFrame(rows)
    model7.clear_pinned()
    del model7, sds, fn_w, lh_w
    gc.collect()
    torch.cuda.empty_cache()

    # Part B: Evo 2 1B-Base trained causal deletion suite
    from transformers import AutoConfig, AutoModelForCausalLM

    print("[1B-COLLAPSE] Loading trained Evo 2 1B-Base...", flush=True)
    m1 = AutoModelForCausalLM.from_pretrained(
        str(evo1b_dir), trust_remote_code=True, dtype=torch.bfloat16
    ).to("cuda").eval()
    d1 = _run_1b_layer_deletion(m1, m, prefix="e1", batch_size=8, run_full_suite=True)
    for k, v in d1.items():
        df[k] = v
    del m1
    gc.collect()
    torch.cuda.empty_cache()

    # Part C: Hurwitz-stable random-weight Evo 2 1B control
    print(f"[RW1B-COLLAPSE] Building Hurwitz-stable random Evo 2 1B (seed={args.seed})...", flush=True)
    torch.manual_seed(args.seed)
    torch.cuda.manual_seed_all(args.seed)
    rcfg = AutoConfig.from_pretrained(str(evo1b_dir), trust_remote_code=True)
    rm = AutoModelForCausalLM.from_config(rcfg, trust_remote_code=True)
    for name, param in rm.named_parameters():
        if name.endswith(".log_poles"):
            param.data.copy_(-param.data.abs() - 0.01)
    rm.to(device="cuda", dtype=torch.bfloat16).eval()
    drw = _run_1b_layer_deletion(rm, m, prefix="rw1b", batch_size=8, run_full_suite=False)
    for k, v in drw.items():
        df[k] = v
    del rm
    gc.collect()
    torch.cuda.empty_cache()

    if args.merge_with:
        prev = pd.read_csv(out_dir / args.merge_with, low_memory=False)
        df = pd.concat([prev, df], ignore_index=True).drop_duplicates("c3_idx", keep="last").sort_values("c3_idx").reset_index(drop=True)
    out_path = out_dir / args.output_name
    df.to_csv(out_path, index=False, compression="gzip")
    print(f"[DONE] Saved {out_path} ({len(df)} rows)", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
