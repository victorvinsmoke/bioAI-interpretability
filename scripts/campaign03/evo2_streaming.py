#!/usr/bin/env python3
"""Memory-efficient streaming Evo 2 StripedHyena-2 runner and BatchTopK SAE.

Reimplements the exact forward math of Vortex / `Aquiles-ai/Evo2-transformers`
and Goodfire/Arc's `BatchTopKTiedSAE` so Evo 2 7B (`evo2_7b_262k`) runs cleanly
on an 8 GB VRAM GPU by streaming one decoder layer safetensors file at a time,
and keeps layers 27..31 + final_norm + tied lm_head permanently in VRAM (~2.6 GB)
for rapid Layer 26->31 causal SAE interventions.
"""

from __future__ import annotations

import json
from math import prod
from pathlib import Path
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F
from safetensors.torch import load_file


def _interleave(z: torch.Tensor) -> torch.Tensor:
    """Reorder [B, 3H, L] from strided (x1, x2, v) to grouped [x1; x2; v]."""
    x1 = z[:, 0::3, :]
    x2 = z[:, 1::3, :]
    v = z[:, 2::3, :]
    return torch.cat([x1, x2, v], dim=1)


def _causal_depthwise_conv1d(
    u: torch.Tensor, weight: torch.Tensor, bias: torch.Tensor | None
) -> torch.Tensor:
    """Causal depthwise 1D conv over [B, C, L] in fp32 (matches Vortex)."""
    k = weight.shape[-1]
    y = F.conv1d(
        u.to(torch.float32),
        weight.to(torch.float32),
        bias=None,
        stride=1,
        padding=k - 1,
        groups=u.shape[1],
    )[..., : u.shape[-1]]
    if bias is not None:
        y = y + bias.to(torch.float32)[None, :, None]
    return y.to(u.dtype)


def _fft_conv_cached(u: torch.Tensor, k_f: torch.Tensor, d_bias: torch.Tensor) -> torch.Tensor:
    """Causal FFT long convolution using precomputed rfft(k)/n_fft spectrum."""
    seq_len = u.shape[-1]
    n_fft = 2 * seq_len
    u32 = u.to(torch.float32)
    u_f = torch.fft.rfft(u32, n=n_fft)
    y = torch.fft.irfft(u_f * k_f, n=n_fft, norm="forward")[..., :seq_len]
    y = y + u32 * d_bias.to(torch.float32).unsqueeze(-1)
    return y.to(u.dtype)


def _rmsnorm(x: torch.Tensor, weight: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
    """Vortex-faithful RMSNorm (eps added after scaled norm)."""
    denom = x.norm(2, dim=-1, keepdim=True) * (x.shape[-1] ** -0.5) + eps
    return (x / denom) * weight


def _rotate_half(x: torch.Tensor) -> torch.Tensor:
    x1, x2 = x.chunk(2, dim=-1)
    return torch.cat((-x2, x1), dim=-1)


def apply_attention_layer_sd(
    x: torch.Tensor,
    sd: dict[str, torch.Tensor],
    num_heads: int,
    eps: float = 1e-6,
    layer_idx: int = 1,
    evo2_style_activations: bool = True,
) -> torch.Tensor:
    """Run one Evo 2 attention decoder layer directly from a state dict."""
    bsz, seq_len, hidden = x.shape
    head_dim = hidden // num_heads

    xn = _rmsnorm(x, sd["mixer_norm.weight"], eps=eps)
    qkv = F.linear(xn, sd["mixer.qkv_proj.weight"], sd.get("mixer.qkv_proj.bias"))
    q, k, v = qkv.split(hidden, dim=-1)
    q = q.view(bsz, seq_len, num_heads, head_dim)
    k = k.view(bsz, seq_len, num_heads, head_dim)
    v = v.view(bsz, seq_len, num_heads, head_dim)

    inv_freq = sd["mixer.rotary.inv_freq"].to(device=x.device, dtype=torch.float32)
    pos = torch.arange(seq_len, device=x.device, dtype=torch.float32)
    freqs = torch.outer(pos, inv_freq)
    emb = torch.cat([freqs, freqs], dim=-1)  # [L, D]
    cos = emb.cos().to(x.dtype)[None, :, None, :]
    sin = emb.sin().to(x.dtype)[None, :, None, :]
    q = q * cos + _rotate_half(q) * sin
    k = k * cos + _rotate_half(k) * sin

    q_t = q.transpose(1, 2)  # [B, H, L, D]
    k_t = k.transpose(1, 2)
    v_t = v.transpose(1, 2)
    attn_out = F.scaled_dot_product_attention(q_t, k_t, v_t, is_causal=True)
    attn_out = attn_out.transpose(1, 2).contiguous().view(bsz, seq_len, hidden)
    h = F.linear(attn_out, sd["mixer.out_proj.weight"], sd.get("mixer.out_proj.bias")) + x

    hn = _rmsnorm(h, sd["mlp_norm.weight"], eps=eps)
    gate = F.linear(hn, sd["mlp.gate_proj.weight"])
    if layer_idx == 0 or not evo2_style_activations:
        gate = F.gelu(gate)
    up = F.linear(hn, sd["mlp.up_proj.weight"])
    return F.linear(gate * up, sd["mlp.down_proj.weight"]) + h


def apply_hyena_layer_sd(
    x: torch.Tensor,
    sd: dict[str, torch.Tensor],
    ftype: str,
    eps: float = 1e-6,
    layer_idx: int = 1,
    evo2_style_activations: bool = True,
) -> torch.Tensor:
    """Run one Evo 2 Hyena (s/m/l) decoder layer directly from a state dict."""
    hidden = x.shape[-1]
    seq_len = x.shape[1]

    xn = _rmsnorm(x, sd["mixer_norm.weight"], eps=eps)
    z = F.linear(xn, sd["mixer.in_proj.weight"], sd.get("mixer.in_proj.bias"))
    z = z.permute(0, 2, 1)  # [B, 3H, L]

    # Expand grouped short-conv weights if needed (Vortex stores [num_groups, 1, K] or [3H, 1, K])
    sw = sd["mixer.short_conv_weight"]
    sb = sd.get("mixer.short_conv_bias")
    z = _causal_depthwise_conv1d(z, sw, sb)
    z = _interleave(z)
    x2, x1, v = z.split(hidden, dim=1)
    x1v = x1 * v

    if ftype == "s":
        h_filt = sd["mixer.long_filter"]  # [groups, 1, 7]
        if h_filt.dim() == 2:
            h_filt = h_filt.unsqueeze(1)
        n_groups = h_filt.shape[0]
        if n_groups < hidden:
            h_filt = h_filt.repeat_interleave(hidden // n_groups, dim=0)
        y = _causal_depthwise_conv1d(x1v, h_filt, bias=None) * x2
    elif ftype == "m":
        kf_key = ("_hcm_kf_cache", seq_len)
        k_f = sd.get(kf_key)
        if k_f is None or k_f.device != x.device:
            h_filt = sd["mixer.long_filter"]  # [groups, 1, 128]
            if h_filt.dim() == 2:
                h_filt = h_filt.unsqueeze(1)
            n_groups = h_filt.shape[0]
            if n_groups < hidden:
                h_filt = h_filt.repeat_interleave(hidden // n_groups, dim=0)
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
            chunk = 512
            for c0 in range(0, hidden, chunk):
                c1 = min(hidden, c0 + chunk)
                lp = log_poles[c0:c1]
                rs = residues[c0:c1]
                if torch.is_complex(lp) or torch.is_complex(rs):
                    val = torch.einsum("cs,cst->ct", rs.to(torch.complex64), torch.exp(lp.to(torch.complex64)[..., None] * t[None, None, :])).real
                else:
                    val = torch.einsum("cs,cst->ct", rs, torch.exp(lp[..., None] * t[None, None, :]))
                filt[c0:c1, 0, :] = val
            n_fft = 2 * seq_len
            k_f = (torch.fft.rfft(filt, n=n_fft) / n_fft).reshape(-1, n_fft // 2 + 1).unsqueeze(0)
            del filt
            sd[kf_key] = k_f
        y = _fft_conv_cached(x1v, k_f, sd["mixer.D"]) * x2
    h = F.linear(y.permute(0, 2, 1), sd["mixer.out_proj.weight"], sd.get("mixer.out_proj.bias")) + x

    hn = _rmsnorm(h, sd["mlp_norm.weight"], eps=eps)
    gate = F.linear(hn, sd["mlp.gate_proj.weight"])
    if layer_idx == 0 or not evo2_style_activations:
        gate = F.gelu(gate)
    up = F.linear(hn, sd["mlp.up_proj.weight"])
    return F.linear(gate * up, sd["mlp.down_proj.weight"]) + h


class Evo2Streaming7B:
    """Streams Evo 2 7B decoder layers from per-layer safetensors on disk."""

    def __init__(self, layers_dir: str | Path, device: str = "cuda", dtype: torch.dtype = torch.bfloat16) -> None:
        self.layers_dir = Path(layers_dir)
        self.device = torch.device(device)
        self.dtype = dtype
        self.cfg: dict[str, Any] = json.loads((self.layers_dir / "config.json").read_text(encoding="utf-8"))
        self.num_layers = int(self.cfg["num_layers"])
        self.num_heads = int(self.cfg["num_attention_heads"])
        self.hidden_size = int(self.cfg["hidden_size"])
        self.eps = float(self.cfg["eps"])
        self.evo2_style = bool(self.cfg.get("evo2_style_activations", True))
        self.attn_set = set(self.cfg["attn_layer_idxs"])
        self.hcs_set = set(self.cfg["hcs_layer_idxs"])
        self.hcm_set = set(self.cfg["hcm_layer_idxs"])
        self.hcl_set = set(self.cfg["hcl_layer_idxs"])

        embed_sd = load_file(str(self.layers_dir / "embed.safetensors"), device="cpu")
        self.embed_weight = embed_sd["model.embed_tokens.weight"].to(device=self.device, dtype=self.dtype)
        if "lm_head.weight" in embed_sd:
            self.lm_head_weight = embed_sd["lm_head.weight"].to(device=self.device, dtype=self.dtype)
        else:
            self.lm_head_weight = self.embed_weight
        norm_sd = load_file(str(self.layers_dir / "final_norm.safetensors"), device="cpu")
        self.final_norm_weight = norm_sd["model.final_norm.weight"].to(device=self.device, dtype=self.dtype)

        # Keep small pinned CPU dicts lazily? Loading safetensors directly is fast on NVMe.
        self._resident: dict[int, dict[str, torch.Tensor]] = {}

    def layer_type(self, idx: int) -> str:
        if idx in self.attn_set:
            return "attn"
        if idx in self.hcs_set:
            return "s"
        if idx in self.hcm_set:
            return "m"
        if idx in self.hcl_set:
            return "l"
        raise ValueError(f"Unknown layer idx {idx}")

    def _load_layer(self, idx: int) -> dict[str, torch.Tensor]:
        if idx in self._resident:
            return self._resident[idx]
        raw = load_file(str(self.layers_dir / f"layer_{idx:02d}.safetensors"), device="cpu")
        out: dict[str, torch.Tensor] = {}
        for k, v in raw.items():
            if k.endswith((".inv_freq", ".log_poles", ".residues")):
                out[k] = v.to(device=self.device, dtype=torch.float32, non_blocking=False)
            else:
                out[k] = v.to(device=self.device, dtype=self.dtype, non_blocking=False)
        return out

    def pin_layers(self, layer_indices: list[int]) -> None:
        """Keep selected layers resident in GPU VRAM (e.g., [27, 28, 29, 30, 31])."""
        for idx in layer_indices:
            if idx not in self._resident:
                self._resident[idx] = self._load_layer(idx)

    def clear_pinned(self) -> None:
        self._resident.clear()
        if self.device.type == "cuda":
            torch.cuda.empty_cache()

    def run_layer(self, x: torch.Tensor, idx: int) -> torch.Tensor:
        sd = self._load_layer(idx)
        lt = self.layer_type(idx)
        if lt == "attn":
            y = apply_attention_layer_sd(
                x, sd, num_heads=self.num_heads, eps=self.eps,
                layer_idx=idx, evo2_style_activations=self.evo2_style,
            )
        else:
            y = apply_hyena_layer_sd(
                x, sd, ftype=lt, eps=self.eps,
                layer_idx=idx, evo2_style_activations=self.evo2_style,
            )
        if idx not in self._resident:
            del sd
        return y

    @torch.inference_mode()
    def forward_stream(
        self,
        input_ids: torch.Tensor,
        *,
        stop_after: int | None = None,
        capture_layers: set[int] | None = None,
        compute_logits: bool = True,
    ) -> tuple[torch.Tensor | None, dict[int, torch.Tensor]]:
        """Stream from embedding through `stop_after` (or layer 31 + final_norm + lm_head).

        Returns `(logits_fp32_or_None, captured_layer_outputs)`.
        Layer `idx` output is the residual-stream tensor immediately AFTER block `idx`
        (matching Vortex `blocks-{idx}` hook convention).
        """
        last_idx = self.num_layers - 1 if stop_after is None else int(stop_after)
        x = F.embedding(input_ids.to(self.device), self.embed_weight)
        captured: dict[int, torch.Tensor] = {}
        for i in range(last_idx + 1):
            x = self.run_layer(x, i)
            if capture_layers and i in capture_layers:
                captured[i] = x.detach()
        if stop_after is not None and not compute_logits:
            return None, captured
        xf = _rmsnorm(x, self.final_norm_weight, eps=self.eps)
        logits = F.linear(xf, self.lm_head_weight).float() if compute_logits else None
        return logits, captured

    @torch.inference_mode()
    def forward_from_layer(
        self,
        h_in: torch.Tensor,
        *,
        start_layer: int = 27,
        capture_layers: set[int] | None = None,
    ) -> tuple[torch.Tensor, dict[int, torch.Tensor]]:
        """Run residual stream `h_in` through `start_layer..31` -> `final_norm` -> `lm_head`."""
        x = h_in.to(device=self.device, dtype=self.dtype)
        captured: dict[int, torch.Tensor] = {}
        for i in range(start_layer, self.num_layers):
            x = self.run_layer(x, i)
            if capture_layers and i in capture_layers:
                captured[i] = x.detach()
        xf = _rmsnorm(x, self.final_norm_weight, eps=self.eps)
        logits = F.linear(xf, self.lm_head_weight).float()
        return logits, captured


class BatchTopKTiedSAE(nn.Module):
    """Exact Goodfire/Arc BatchTopK tied-weight Sparse Autoencoder."""

    def __init__(
        self,
        d_in: int = 4096,
        d_hidden: int = 32768,
        k: int = 64,
        device: str = "cuda",
        dtype: torch.dtype = torch.bfloat16,
    ) -> None:
        super().__init__()
        self.d_in = d_in
        self.d_hidden = d_hidden
        self.k = k
        w_mat = torch.randn((d_in, d_hidden), dtype=torch.float32)
        w_mat = 0.1 * w_mat / torch.linalg.norm(w_mat, dim=0, ord=2, keepdim=True)
        self.W = nn.Parameter(w_mat)
        self.b_enc = nn.Parameter(torch.zeros(d_hidden, dtype=torch.float32))
        self.b_dec = nn.Parameter(torch.zeros(d_in, dtype=torch.float32))
        self.to(device=device, dtype=dtype)

    def encoder_pre(self, x: torch.Tensor) -> torch.Tensor:
        return x @ self.W + self.b_enc

    def encode_batch_topk(self, x: torch.Tensor) -> torch.Tensor:
        f = F.relu(self.encoder_pre(x))
        *input_shape, _ = f.shape
        numel = self.k * prod(input_shape)
        flat = f.reshape(-1)
        vals, idx = torch.topk(flat, numel, dim=-1)
        out = torch.zeros_like(flat)
        out.scatter_(-1, idx, vals)
        return out.reshape(f.shape)

    def encode_per_token_topk(self, x: torch.Tensor) -> torch.Tensor:
        f = F.relu(self.encoder_pre(x))
        vals, idx = torch.topk(f, self.k, dim=-1)
        out = torch.zeros_like(f)
        out.scatter_(-1, idx, vals)
        return out

    def decode(self, f: torch.Tensor) -> torch.Tensor:
        return f @ self.W.T + self.b_dec


def load_goodfire_sae(
    sae_path: str | Path,
    *,
    d_in: int = 4096,
    expansion_factor: int = 8,
    k: int = 64,
    device: str = "cuda",
    dtype: torch.dtype = torch.bfloat16,
) -> BatchTopKTiedSAE:
    """Load official Goodfire/Evo-2-Layer-26-Mixed BatchTopK SAE weights."""
    sd = torch.load(str(sae_path), weights_only=True, map_location="cpu")
    clean = {key.replace("_orig_mod.", "").replace("module.", ""): val for key, val in sd.items()}
    sae = BatchTopKTiedSAE(d_in=d_in, d_hidden=d_in * expansion_factor, k=k, device="cpu", dtype=dtype)
    sae.load_state_dict(clean)
    sae.to(device=device, dtype=dtype)
    sae.eval()
    return sae


def make_random_sae(
    *,
    d_in: int = 4096,
    expansion_factor: int = 8,
    k: int = 64,
    seed: int = 202607,
    device: str = "cuda",
    dtype: torch.dtype = torch.bfloat16,
    match_w_norm: float | None = None,
) -> BatchTopKTiedSAE:
    """Construct a deterministic untrained random-weight BatchTopK SAE control."""
    gen = torch.Generator(device="cpu").manual_seed(int(seed))
    d_hidden = d_in * expansion_factor
    sae = BatchTopKTiedSAE(d_in=d_in, d_hidden=d_hidden, k=k, device="cpu", dtype=torch.float32)
    with torch.no_grad():
        w = torch.randn((d_in, d_hidden), generator=gen, dtype=torch.float32)
        col_norm = match_w_norm if match_w_norm is not None else 0.1
        w = col_norm * w / torch.linalg.norm(w, dim=0, ord=2, keepdim=True)
        sae.W.copy_(w)
        sae.b_enc.zero_()
        sae.b_dec.zero_()
    sae.to(device=device, dtype=dtype)
    sae.eval()
    return sae


def token_ids_from_dna(seq: str) -> list[int]:
    """Vortex / Evo 2 byte-level tokenization."""
    return list(seq.encode("utf-8"))
