#!/usr/bin/env python3
"""Deterministic Wave 1 representation extractor for BioKnow-Triplets v1.0.1.

Designed for CPU-first Antigravity Remote Agents (`--cpu-dl`) and optional CUDA GPUs.
Extracts compact `float32` layerwise representations (`chain_mean`, `active_site_mean`,
`non_active_mean`, `non_active_k_matched_mean`) for BOTH `pretrained` and seed-matched
`random_weights` controls across the 5 Wave-0 verified biological AI model families:

  1. `esm2_t6_8m`          — `facebook/esm2_t6_8M_UR50D` (Protein Transformer, 6L)
  2. `ankh_base`           — `ElnaggarLab/ankh-base` (Protein T5 Encoder, 48L -> 7 sampled)
  3. `nt_v2_50m`           — `InstaDeepAI/nucleotide-transformer-v2-50m-multi-species` (DNA MLM, 12L -> 7 sampled)
  4. `hyenadna_tiny_1k`    — `LongSafari/hyenadna-tiny-1k-seqlen-hf` (DNA SSM, 2L)
  5. `proteinmpnn_v48_020` — `ProteinMPNN v_48_020` (3D Structure GNN, 3 enc + 3 dec)

Strictly zero heavy imports (`torch`, `transformers`, `Bio`, `pandas`, `requests`) at module
top level so `--dry-run` and unit tests run in <1 s under bare `--extras dev` CI.
"""

from __future__ import annotations

import argparse
import csv
import gc
import json
import os
import pickle
import sys
import time
import types
import zlib
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import numpy as np

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

from common import (  # noqa: E402
    DEFAULT_SEED,
    _parse_cif_polymer_chains_fast,
    map_chain_to_canonical_exact,
    sha256_file,
    write_json_atomic,
)

from bioai_interp.protocol import find_repo_root, verify_protocol_integrity  # noqa: E402

EXTRACTOR_VERSION: str = "1.0.0"
HYENADNA_MAX_NT: int = 1024


@dataclass(frozen=True)
class ModelSpec:
    """Declarative metadata for one Wave 1 foundation model family."""

    key: str
    model_id: str
    modality: str  # "protein" | "dna" | "structure_3d"
    total_layers: int
    layer_indices: tuple[int, ...]
    layer_names: tuple[str, ...]
    hidden_dim: int
    rand_seed_offset: int
    trust_remote_code: bool = False


MODEL_REGISTRY: dict[str, ModelSpec] = {
    "esm2_t6_8m": ModelSpec(
        key="esm2_t6_8m",
        model_id="facebook/esm2_t6_8M_UR50D",
        modality="protein",
        total_layers=6,
        layer_indices=(0, 1, 2, 3, 4, 5, 6),
        layer_names=("emb", "L1", "L2", "L3", "L4", "L5", "L6"),
        hidden_dim=320,
        rand_seed_offset=101,
    ),
    "ankh_base": ModelSpec(
        key="ankh_base",
        model_id="ElnaggarLab/ankh-base",
        modality="protein",
        total_layers=48,
        layer_indices=(0, 8, 16, 24, 32, 40, 48),
        layer_names=("emb", "L8", "L16", "L24", "L32", "L40", "L48"),
        hidden_dim=768,
        rand_seed_offset=102,
    ),
    "nt_v2_50m": ModelSpec(
        key="nt_v2_50m",
        model_id="InstaDeepAI/nucleotide-transformer-v2-50m-multi-species",
        modality="dna",
        total_layers=12,
        layer_indices=(0, 2, 4, 6, 8, 10, 12),
        layer_names=("emb", "L2", "L4", "L6", "L8", "L10", "L12"),
        hidden_dim=512,
        rand_seed_offset=103,
        trust_remote_code=True,
    ),
    "hyenadna_tiny_1k": ModelSpec(
        key="hyenadna_tiny_1k",
        model_id="LongSafari/hyenadna-tiny-1k-seqlen-hf",
        modality="dna",
        total_layers=2,
        layer_indices=(0, 1, 2),
        layer_names=("emb", "L1", "L2"),
        hidden_dim=128,
        rand_seed_offset=104,
        trust_remote_code=True,
    ),
    "proteinmpnn_v48_020": ModelSpec(
        key="proteinmpnn_v48_020",
        model_id="ProteinMPNN_v_48_020",
        modality="structure_3d",
        total_layers=6,
        layer_indices=(1, 2, 3, 4, 5, 6),
        layer_names=("enc_1", "enc_2", "enc_3", "dec_1_seq", "dec_2_seq", "dec_3_seq"),
        hidden_dim=128,
        rand_seed_offset=105,
    ),
}

VALID_CONDITIONS: tuple[str, ...] = ("pretrained", "random_weights")
VALID_SPLITS: tuple[str, ...] = ("exploration", "validation")


def parse_active_site_positions(raw_value: str, seq_len: int) -> list[int]:
    """Parse semicolon-delimited 1-based canonical active-site positions in [1, seq_len]."""
    if not raw_value:
        return []
    out: set[int] = set()
    for tok in str(raw_value).split(";"):
        tok = tok.strip()
        if not tok:
            continue
        pos1 = int(tok)
        if 1 <= pos1 <= seq_len:
            out.add(pos1)
    return sorted(out)


def deterministic_k_matched_indices(
    non_active_indices: list[int],
    k: int,
    protein_id: str,
    seed: int = DEFAULT_SEED,
) -> list[int]:
    """Deterministically sample up to `k` disjoint non-active token/residue indices."""
    if k <= 0 or not non_active_indices:
        return []
    if len(non_active_indices) <= k:
        return list(non_active_indices)
    sub_seed = (int(seed) ^ zlib.crc32(protein_id.encode("utf-8"))) & 0xFFFFFFFF
    rng = np.random.default_rng(sub_seed)
    chosen = rng.choice(len(non_active_indices), size=k, replace=False)
    return [non_active_indices[int(i)] for i in sorted(chosen)]


def align_esm2_tokens(
    tokens: list[str],
    protein_seq: str,
    active_pos1: list[int],
) -> tuple[list[int], list[int], list[int]]:
    """Map ESM-2 token stream `[<cls>, aa_0..aa_{L-1}, <eos>]` -> (body, active, non_active)."""
    L = len(protein_seq)
    if len(tokens) != L + 2:
        raise ValueError(f"ESM-2 token length {len(tokens)} != L+2 ({L + 2}).")
    if tokens[0] != "<cls>" or tokens[-1] != "<eos>":
        raise ValueError(f"Unexpected ESM-2 boundary tokens: {tokens[0]!r}, {tokens[-1]!r}.")
    reconstructed = "".join(tokens[1 : L + 1]).upper()
    if reconstructed != protein_seq.upper():
        raise ValueError("ESM-2 token stream does not match canonical protein_seq.")
    body = list(range(1, L + 1))
    act_set = {p for p in active_pos1 if 1 <= p <= L}
    act = sorted(act_set)
    non_act = [t for t in body if t not in act_set]
    return body, act, non_act


def align_ankh_tokens(
    tokens: list[str],
    protein_seq: str,
    active_pos1: list[int],
    eos_token: str = "</s>",
) -> tuple[list[int], list[int], list[int]]:
    """Map Ankh T5 token stream `[aa_0..aa_{L-1}, </s>]` -> (body, active, non_active)."""
    L = len(protein_seq)
    if len(tokens) != L + 1 or tokens[L] != eos_token:
        raise ValueError(
            f"Ankh token stream mismatch: len={len(tokens)} expected {L + 1} with trailing {eos_token!r}."
        )
    reconstructed = "".join(tokens[:L]).upper()
    if reconstructed != protein_seq.upper():
        raise ValueError("Ankh token stream does not match canonical protein_seq.")
    body = list(range(L))
    act_set = {p - 1 for p in active_pos1 if 1 <= p <= L}
    act = sorted(act_set)
    non_act = [t for t in body if t not in act_set]
    return body, act, non_act


def align_nt_v2_tokens(
    tokens: list[str],
    cds_dna: str,
    protein_len: int,
    active_pos1: list[int],
    special_tokens: set[str] | None = None,
) -> tuple[list[list[int]], list[int], list[int]]:
    """Reconstruct exact codon->token spans for NT-v2 (6-mer + trailing 1-mers).

    Returns:
      - `res_to_tokens`: length-`protein_len` list of overlapping token indices per residue
      - `act_tokens`: sorted token indices overlapping any active-site codon
      - `non_act_tokens`: sorted coding token indices strictly disjoint from `act_tokens`
        (prevents 6-mer leakage when an active codon shares a 6-mer with an adjacent residue)
    """
    specials = special_tokens if special_tokens is not None else {"<cls>", "<eos>", "<pad>", "<unk>", "<mask>"}
    cds_u = cds_dna.strip().upper()
    tok_spans: list[tuple[int, int, int]] = []  # (tok_idx, nt_start, nt_end)
    cur = 0
    rebuilt: list[str] = []
    for idx, raw_tok in enumerate(tokens):
        if raw_tok in specials:
            continue
        clean = raw_tok.strip().upper()
        if not clean:
            continue
        tok_spans.append((idx, cur, cur + len(clean)))
        rebuilt.append(clean)
        cur += len(clean)
    if "".join(rebuilt) != cds_u:
        raise ValueError(
            f"NT-v2 token reconstruction mismatch: len={cur} vs cds_dna len={len(cds_u)}."
        )

    res_to_tokens: list[list[int]] = []
    for pos0 in range(protein_len):
        c_start = 3 * pos0
        c_end = c_start + 3
        overlaps = [t_i for t_i, s, e in tok_spans if s < c_end and e > c_start]
        if not overlaps:
            raise ValueError(f"NT-v2 codon {pos0} ({c_start}:{c_end}) mapped to zero tokens.")
        res_to_tokens.append(overlaps)

    act_tok_set: set[int] = set()
    for p1 in active_pos1:
        if 1 <= p1 <= protein_len:
            act_tok_set.update(res_to_tokens[p1 - 1])
    coding_tok_set: set[int] = {t for span in res_to_tokens for t in span}
    act_tokens = sorted(act_tok_set)
    non_act_tokens = sorted(coding_tok_set - act_tok_set)
    return res_to_tokens, act_tokens, non_act_tokens


def align_hyenadna_tokens(
    tokens: list[str],
    cds_dna: str,
    protein_len: int,
    active_pos1: list[int],
    *,
    max_nt: int = HYENADNA_MAX_NT,
    special_tokens: set[str] | None = None,
) -> tuple[list[int], list[int], list[int], int, bool]:
    """Align HyenaDNA character-level tokens (with/without leading BOS) to coding codons.

    Returns `(body_tokens, active_tokens, non_active_tokens, n_residues_covered, truncated)`.
    """
    specials = (
        special_tokens
        if special_tokens is not None
        else {"[CLS]", "[BOS]", "[SEP]", "[EOS]", "[PAD]", "<cls>", "<bos>", "<eos>", "<pad>"}
    )
    cds_u = cds_dna.strip().upper()
    truncated = len(cds_u) > max_nt
    cds_used = cds_u[:max_nt]

    nt_to_tok: list[int] = []
    rebuilt: list[str] = []
    for idx, raw_tok in enumerate(tokens):
        if raw_tok in specials:
            continue
        clean = raw_tok.strip().upper()
        if len(clean) == 1 and clean in {"A", "C", "G", "T", "N"}:
            nt_to_tok.append(idx)
            rebuilt.append(clean)
    if "".join(rebuilt) != cds_used:
        raise ValueError(
            f"HyenaDNA token reconstruction mismatch: len={len(rebuilt)} vs expected {len(cds_used)}."
        )

    n_res_cov = min(protein_len, len(cds_used) // 3)
    act_pos0 = {p - 1 for p in active_pos1 if 1 <= p <= n_res_cov}
    body_tokens: list[int] = []
    act_tokens: list[int] = []
    non_act_tokens: list[int] = []
    for pos0 in range(n_res_cov):
        codon_toks = [nt_to_tok[3 * pos0], nt_to_tok[3 * pos0 + 1], nt_to_tok[3 * pos0 + 2]]
        body_tokens.extend(codon_toks)
        if pos0 in act_pos0:
            act_tokens.extend(codon_toks)
        else:
            non_act_tokens.extend(codon_toks)
    return body_tokens, act_tokens, non_act_tokens, n_res_cov, truncated


def align_mpnn_residues(
    q_to_canon1: dict[int, int],
    active_pos1: list[int],
) -> tuple[list[int], list[int], list[int]]:
    """Map ProteinMPNN resolved backbone indices -> (mapped_body_q, act_q, non_act_q)."""
    mapped_q = sorted(q_to_canon1.keys())
    act_set = set(active_pos1)
    act_q = [q for q in mapped_q if q_to_canon1[q] in act_set]
    non_act_q = [q for q in mapped_q if q_to_canon1[q] not in act_set]
    return mapped_q, act_q, non_act_q


def install_cpu_dl_compat_shims() -> dict[str, bool]:
    """Install minimal read-only runtime shims for legacy HF remote-code models on PyTorch 2.6+ / HF 5.x."""
    import torch
    import transformers.pytorch_utils as pu
    from transformers import PreTrainedModel

    applied: dict[str, bool] = {}

    if not hasattr(torch.jit, "script"):
        torch.jit.script = lambda fn, *args, **kwargs: fn  # type: ignore[attr-defined]
        applied["torch_jit_script_eager"] = True

    if not hasattr(pu, "find_pruneable_heads_and_indices"):
        def _find_pruneable(
            heads: Any, n_heads: int, head_size: int, already_pruned_heads: set[int]
        ) -> tuple[set[int], torch.Tensor]:
            mask = torch.ones(n_heads, head_size)
            rem = set(heads) - already_pruned_heads
            for head in rem:
                h_adj = head - sum(1 if h < head else 0 for h in already_pruned_heads)
                mask[h_adj] = 0
            idx = torch.arange(n_heads * head_size)[mask.view(-1).contiguous().eq(1)].long()
            return rem, idx

        pu.find_pruneable_heads_and_indices = _find_pruneable  # type: ignore[attr-defined]
        applied["transformers_find_pruneable_heads"] = True

    if not hasattr(pu, "prune_linear_layer"):
        pu.prune_linear_layer = lambda layer, index, dim=0: layer  # type: ignore[attr-defined]
        applied["transformers_prune_linear_layer"] = True

    if not hasattr(PreTrainedModel, "all_tied_weights_keys"):
        PreTrainedModel.all_tied_weights_keys = {}  # type: ignore[attr-defined]
        applied["transformers_all_tied_weights_keys"] = True

    if not hasattr(PreTrainedModel, "get_extended_attention_mask"):
        def _get_extended_attention_mask(
            self: Any,
            attention_mask: torch.Tensor,
            input_shape: tuple[int, ...],
            device: Any = None,
            dtype: torch.dtype | None = None,
        ) -> torch.Tensor:
            dt = dtype if dtype is not None else torch.float32
            if attention_mask.dim() == 2:
                ext = attention_mask[:, None, None, :]
            elif attention_mask.dim() == 3:
                ext = attention_mask[:, None, :, :]
            else:
                ext = attention_mask
            return (1.0 - ext.to(dtype=dt)) * torch.finfo(dt).min

        PreTrainedModel.get_extended_attention_mask = _get_extended_attention_mask  # type: ignore[attr-defined]
        applied["transformers_get_extended_attention_mask"] = True

    if not hasattr(PreTrainedModel, "get_head_mask"):
        def _get_head_mask(
            self: Any,
            head_mask: Any,
            num_hidden_layers: int,
            is_attention_chunked: bool = False,
        ) -> list[Any]:
            return [None] * num_hidden_layers if head_mask is None else head_mask

        PreTrainedModel.get_head_mask = _get_head_mask  # type: ignore[attr-defined]
        applied["transformers_get_head_mask"] = True

    return applied


def sanitize_tokenizer_for_model(model_key: str, tokenizer: Any) -> bool:
    """Apply minimal model-specific tokenizer compatibility fix for transformers 5.x.

    `ElnaggarLab/ankh-base` ships `tokenizer.json` with `pre_tokenizer: null`, but
    `transformers 5.x` attaches `WhitespaceSplit + Metaspace(prepend_scheme=always)` when
    loading `T5Tokenizer`, injecting a leading `▁` token that maps to `<unk>` (absent from
    Ankh's amino-acid Unigram vocabulary).
    """
    if model_key == "ankh_base":
        backend = getattr(tokenizer, "backend_tokenizer", None)
        if backend is not None and getattr(backend, "pre_tokenizer", None) is not None:
            backend.pre_tokenizer = None
            return True
    return False


def load_manifest_rows(manifest_path: Path, splits: set[str]) -> list[dict[str, str]]:
    """Load manifest CSV via stdlib csv preserving exact row order filtered to `splits`."""
    with manifest_path.open("r", encoding="utf-8", newline="") as fh:
        rows = [row for row in csv.DictReader(fh) if row["split"] in splits]
    if not rows:
        raise RuntimeError(f"No rows found in {manifest_path} for splits={sorted(splits)}.")
    return rows


def _save_npz_atomic(dest: Path, arrays: dict[str, Any]) -> None:
    """Atomically write compressed `.npz` using an open binary handle (avoids `.tmp.npz` suffix bug)."""
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_suffix(".npz.tmp")
    with tmp.open("wb") as fh:
        np.savez_compressed(fh, **arrays)
    tmp.replace(dest)


def _select_layer_stack(
    all_hidden_states: list[np.ndarray],
    layer_indices: tuple[int, ...],
) -> np.ndarray:
    """Stack selected `[T, D]` hidden states -> `[L_sel, T, D]` float32."""
    selected = [np.asarray(all_hidden_states[idx], dtype=np.float32) for idx in layer_indices]
    arr = np.stack(selected, axis=0)
    if not np.isfinite(arr).all():
        raise RuntimeError("Non-finite hidden activations encountered during extraction.")
    return arr


def _pool_token_layers(
    layer_tensor: np.ndarray,
    body_indices: list[int],
    act_indices: list[int],
    non_act_indices: list[int],
    protein_id: str,
    seed: int,
) -> tuple[np.ndarray, np.ndarray | None, np.ndarray | None, np.ndarray | None]:
    """Pool `[L_sel, T, D]` into `(chain_mean, active_mean, non_active_mean, k_matched_mean)`."""
    chain_mean = layer_tensor[:, body_indices, :].mean(axis=1)
    if act_indices and non_act_indices:
        act_mean = layer_tensor[:, act_indices, :].mean(axis=1)
        non_act_mean = layer_tensor[:, non_act_indices, :].mean(axis=1)
        k_idx = deterministic_k_matched_indices(non_act_indices, len(act_indices), protein_id, seed=seed)
        k_mean = layer_tensor[:, k_idx, :].mean(axis=1)
        return chain_mean, act_mean, non_act_mean, k_mean
    return chain_mean, None, None, None


def extract_hf_model(
    spec: ModelSpec,
    condition: str,
    rows: list[dict[str, str]],
    *,
    device_str: str,
    seed: int,
    revision: str | None = None,
    manifest_sha256: str,
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Run deterministic forward extraction for one HF model & condition."""
    import torch
    from transformers import (
        AutoConfig,
        AutoModel,
        AutoModelForMaskedLM,
        AutoTokenizer,
        T5EncoderModel,
    )

    t0 = time.time()
    rand_seed = int(seed + spec.rand_seed_offset)
    torch.manual_seed(rand_seed if condition == "random_weights" else int(seed))
    device = torch.device(device_str)

    hf_kwargs: dict[str, Any] = {"trust_remote_code": spec.trust_remote_code}
    if revision:
        hf_kwargs["revision"] = revision

    tokenizer = AutoTokenizer.from_pretrained(spec.model_id, **hf_kwargs)
    sanitize_tokenizer_for_model(spec.key, tokenizer)
    cfg = AutoConfig.from_pretrained(spec.model_id, **hf_kwargs)
    if spec.key == "nt_v2_50m":
        for attr, default in (
            ("is_decoder", False),
            ("add_cross_attention", False),
            ("chunk_size_feed_forward", 0),
        ):
            if not hasattr(cfg, attr):
                setattr(cfg, attr, default)

    if condition == "pretrained":
        if spec.key == "ankh_base":
            model = T5EncoderModel.from_pretrained(spec.model_id, **hf_kwargs)
        elif spec.key == "nt_v2_50m":
            model = AutoModelForMaskedLM.from_pretrained(spec.model_id, config=cfg, **hf_kwargs)
        else:
            model = AutoModel.from_pretrained(spec.model_id, **hf_kwargs)
    else:
        torch.manual_seed(rand_seed)
        if spec.key == "ankh_base":
            model = T5EncoderModel(cfg)
        elif spec.key == "nt_v2_50m":
            model = AutoModelForMaskedLM.from_config(cfg, trust_remote_code=spec.trust_remote_code)
        else:
            model = AutoModel.from_config(cfg, trust_remote_code=spec.trust_remote_code)

    model.to(device)
    model.eval()
    resolved_commit = getattr(getattr(model, "config", None), "_commit_hash", None)

    N = len(rows)
    L_sel = len(spec.layer_indices)
    D = spec.hidden_dim
    chain_mean = np.full((N, L_sel, D), np.nan, dtype=np.float32)
    active_mean = np.full((N, L_sel, D), np.nan, dtype=np.float32)
    non_active_mean = np.full((N, L_sel, D), np.nan, dtype=np.float32)
    k_matched_mean = np.full((N, L_sel, D), np.nan, dtype=np.float32)
    valid_mask = np.zeros(N, dtype=bool)
    active_valid_mask = np.zeros(N, dtype=bool)
    truncated_mask = np.zeros(N, dtype=bool)
    n_res_covered = np.zeros(N, dtype=np.int32)
    wt_log_prob = np.full(N, np.nan, dtype=np.float32)

    special_set = set(getattr(tokenizer, "all_special_tokens", []) or [])

    with torch.inference_mode():
        for i, row in enumerate(rows):
            pid = row["protein_id"]
            seq = row["protein_seq"].strip().upper()
            prot_len = len(seq)
            act_pos1 = parse_active_site_positions(row["active_site_positions"], prot_len)

            if spec.modality == "dna":
                if row["cds_verified"].strip().lower() != "true" or not row["cds_dna"].strip():
                    continue
                cds_raw = row["cds_dna"].strip().upper()
                text = cds_raw[:HYENADNA_MAX_NT] if spec.key == "hyenadna_tiny_1k" else cds_raw
            else:
                text = seq

            enc = tokenizer(text, return_tensors="pt", truncation=False)
            input_ids = enc["input_ids"].to(device)
            toks = tokenizer.convert_ids_to_tokens(enc["input_ids"][0].tolist())

            fwd_kwargs: dict[str, Any] = {"input_ids": input_ids, "output_hidden_states": True}
            if "attention_mask" in enc and spec.key != "hyenadna_tiny_1k":
                fwd_kwargs["attention_mask"] = enc["attention_mask"].to(device)

            # HyenaDNA fallback hooks if `out.hidden_states` is omitted by remote code
            hook_acts: list[np.ndarray] = []
            handles: list[Any] = []
            if spec.key == "hyenadna_tiny_1k":
                backbone = getattr(model, "backbone", None)
                if backbone is not None and hasattr(backbone, "embeddings") and hasattr(backbone, "layers"):
                    def _cap(_m: Any, _inp: Any, out_t: Any, _buf: list[np.ndarray] = hook_acts) -> None:
                        t_obj = out_t[0] if isinstance(out_t, tuple) else out_t
                        _buf.append(t_obj[0].detach().float().cpu().numpy())

                    handles.append(backbone.embeddings.register_forward_hook(_cap))
                    for layer_mod in backbone.layers:
                        handles.append(layer_mod.register_forward_hook(_cap))
            try:
                out = model(**fwd_kwargs)
            finally:
                for h in handles:
                    h.remove()

            hs_raw = getattr(out, "hidden_states", None)
            if hs_raw:
                all_hs = [h[0].detach().float().cpu().numpy() for h in hs_raw]
            elif hook_acts:
                all_hs = hook_acts
            else:
                raise RuntimeError(f"Model {spec.key} returned no hidden_states for {pid}.")

            layer_arr = _select_layer_stack(all_hs, spec.layer_indices)

            if spec.key == "esm2_t6_8m":
                body, act_idx, non_idx = align_esm2_tokens(toks, seq, act_pos1)
                c_vec, a_vec, n_vec, k_vec = _pool_token_layers(
                    layer_arr, body, act_idx, non_idx, pid, seed
                )
                n_res_covered[i] = prot_len
            elif spec.key == "ankh_base":
                eos_tok = str(getattr(tokenizer, "eos_token", "</s>") or "</s>")
                body, act_idx, non_idx = align_ankh_tokens(toks, seq, act_pos1, eos_token=eos_tok)
                c_vec, a_vec, n_vec, k_vec = _pool_token_layers(
                    layer_arr, body, act_idx, non_idx, pid, seed
                )
                n_res_covered[i] = prot_len
            elif spec.key == "nt_v2_50m":
                res_spans, act_idx, non_idx = align_nt_v2_tokens(
                    toks, cds_raw, prot_len, act_pos1, special_tokens=special_set or None
                )
                # Residue-balanced chain mean (handles 1YAR_O trailing 1-mers cleanly)
                res_vecs = np.stack(
                    [layer_arr[:, span, :].mean(axis=1) for span in res_spans], axis=1
                )
                c_vec = res_vecs.mean(axis=1)
                if act_idx and non_idx:
                    a_vec = layer_arr[:, act_idx, :].mean(axis=1)
                    n_vec = layer_arr[:, non_idx, :].mean(axis=1)
                    k_idx = deterministic_k_matched_indices(non_idx, len(act_idx), pid, seed=seed)
                    k_vec = layer_arr[:, k_idx, :].mean(axis=1)
                else:
                    a_vec = n_vec = k_vec = None
                n_res_covered[i] = prot_len
            elif spec.key == "hyenadna_tiny_1k":
                body, act_idx, non_idx, cov_res, is_trunc = align_hyenadna_tokens(
                    toks, cds_raw, prot_len, act_pos1, max_nt=HYENADNA_MAX_NT,
                    special_tokens=special_set or None,
                )
                c_vec, a_vec, n_vec, k_vec = _pool_token_layers(
                    layer_arr, body, act_idx, non_idx, pid, seed
                )
                n_res_covered[i] = cov_res
                truncated_mask[i] = is_trunc
            else:
                raise ValueError(f"Unsupported HF model key: {spec.key}")

            chain_mean[i] = c_vec
            valid_mask[i] = True
            if a_vec is not None and n_vec is not None and k_vec is not None:
                active_mean[i] = a_vec
                non_active_mean[i] = n_vec
                k_matched_mean[i] = k_vec
                active_valid_mask[i] = True

            if (i + 1) % 100 == 0 or (i + 1) == N:
                print(
                    f"  [{spec.key}:{condition}] {i + 1}/{N} ({time.time() - t0:.1f}s)",
                    flush=True,
                )

    del model
    gc.collect()
    if device_str == "cuda":
        torch.cuda.empty_cache()

    elapsed = round(time.time() - t0, 2)
    meta = {
        "model_key": spec.key,
        "model_id": spec.model_id,
        "modality": spec.modality,
        "condition": condition,
        "seed": int(seed),
        "rand_seed": rand_seed if condition == "random_weights" else None,
        "total_layers": spec.total_layers,
        "layer_indices": list(spec.layer_indices),
        "layer_names": list(spec.layer_names),
        "hidden_dim": D,
        "revision": revision or "unpinned",
        "resolved_commit_hash": resolved_commit,
        "manifest_sha256": manifest_sha256,
        "extractor_version": EXTRACTOR_VERSION,
        "n_total": N,
        "n_valid": int(valid_mask.sum()),
        "n_active_valid": int(active_valid_mask.sum()),
        "n_truncated": int(truncated_mask.sum()),
        "elapsed_seconds": elapsed,
    }
    arrays = {
        "protein_ids": np.asarray([r["protein_id"] for r in rows], dtype="<U16"),
        "layer_indices": np.asarray(spec.layer_indices, dtype=np.int32),
        "layer_depths": np.asarray(
            [idx / float(spec.total_layers) for idx in spec.layer_indices], dtype=np.float32
        ),
        "layer_names": np.asarray(spec.layer_names, dtype="<U16"),
        "chain_mean": chain_mean,
        "active_site_mean": active_mean,
        "non_active_mean": non_active_mean,
        "non_active_k_matched_mean": k_matched_mean,
        "valid_mask": valid_mask,
        "active_site_valid_mask": active_valid_mask,
        "truncated_mask": truncated_mask,
        "n_residues_covered": n_res_covered,
        "wt_log_prob": wt_log_prob,
        "metadata_json": np.asarray(json.dumps(meta, sort_keys=True)),
    }
    return arrays, meta


def extract_proteinmpnn_model(
    spec: ModelSpec,
    condition: str,
    rows: list[dict[str, str]],
    *,
    mpnn_dir: Path,
    mmcif_dir: Path,
    device_str: str,
    seed: int,
    expected_ckpt_sha256: str | None = None,
    auto_fetch_structures: bool = True,
    manifest_sha256: str,
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Run deterministic 3D backbone + sequence-conditioned extraction for ProteinMPNN v_48_020."""
    import torch

    t0 = time.time()
    if auto_fetch_structures:
        from fetch_bioknow_triplets import download_mmcifs_concurrent, download_mpnn_assets

        download_mpnn_assets(mpnn_dir)
        download_mmcifs_concurrent([r["pdb_id"] for r in rows], mmcif_dir, max_workers=6)

    if str(mpnn_dir) not in sys.path:
        sys.path.insert(0, str(mpnn_dir))
    if "prody" not in sys.modules:
        prody_stub = types.ModuleType("prody")
        prody_stub.confProDy = lambda **kwargs: None  # type: ignore[attr-defined]
        sys.modules["prody"] = prody_stub

    from data_utils import featurize, restype_str_to_int  # type: ignore[import-not-found]
    from model_utils import ProteinMPNN  # type: ignore[import-not-found]

    device = torch.device(device_str)
    rand_seed = int(seed + spec.rand_seed_offset)
    ckpt_path = mpnn_dir / "proteinmpnn_v_48_020.pt"
    ckpt_sha256 = sha256_file(ckpt_path) if ckpt_path.is_file() else None
    if condition == "pretrained":
        if not ckpt_path.is_file():
            raise FileNotFoundError(f"Missing ProteinMPNN checkpoint: {ckpt_path}")
        if expected_ckpt_sha256 and ckpt_sha256 != expected_ckpt_sha256.strip().lower():
            raise RuntimeError(
                f"ProteinMPNN SHA-256 mismatch: expected {expected_ckpt_sha256}, got {ckpt_sha256}"
            )
        try:
            ckpt = torch.load(ckpt_path, map_location=device, weights_only=True)
        except (pickle.UnpicklingError, RuntimeError):
            ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)
        k_neighbors = int(ckpt["num_edges"])
        model = ProteinMPNN(
            node_features=128,
            edge_features=128,
            hidden_dim=128,
            num_encoder_layers=3,
            num_decoder_layers=3,
            k_neighbors=k_neighbors,
            device=device,
            atom_context_num=1,
            model_type="protein_mpnn",
        )
        model.load_state_dict(ckpt["model_state_dict"])
    else:
        torch.manual_seed(rand_seed)
        model = ProteinMPNN(
            node_features=128,
            edge_features=128,
            hidden_dim=128,
            num_encoder_layers=3,
            num_decoder_layers=3,
            k_neighbors=48,
            device=device,
            atom_context_num=1,
            model_type="protein_mpnn",
        )
    model.to(device)
    model.eval()

    N = len(rows)
    L_sel = len(spec.layer_indices)
    D = spec.hidden_dim
    chain_mean = np.full((N, L_sel, D), np.nan, dtype=np.float32)
    active_mean = np.full((N, L_sel, D), np.nan, dtype=np.float32)
    non_active_mean = np.full((N, L_sel, D), np.nan, dtype=np.float32)
    k_matched_mean = np.full((N, L_sel, D), np.nan, dtype=np.float32)
    valid_mask = np.zeros(N, dtype=bool)
    active_valid_mask = np.zeros(N, dtype=bool)
    truncated_mask = np.zeros(N, dtype=bool)
    n_res_covered = np.zeros(N, dtype=np.int32)
    wt_log_prob = np.full(N, np.nan, dtype=np.float32)

    with torch.inference_mode():
        for i, row in enumerate(rows):
            pid = row["protein_id"]
            pdb_id = row["pdb_id"].upper()
            chain_id = row["chain_id"]
            seq = row["protein_seq"].strip().upper()
            prot_len = len(seq)
            act_pos1 = parse_active_site_positions(row["active_site_positions"], prot_len)

            cif_path = mmcif_dir / f"{pdb_id}.cif.gz"
            if not cif_path.is_file():
                raise FileNotFoundError(f"Missing cached mmCIF: {cif_path}")
            chains_map = _parse_cif_polymer_chains_fast(cif_path, preferred_chain=chain_id)
            if not chains_map:
                raise RuntimeError(f"Failed to parse polymer chains from {cif_path}")

            best_res: list[dict[str, Any]] | None = None
            best_map: dict[int, int] = {}
            for cid, res_list in chains_map.items():
                c_seq = "".join(r["aa1"] for r in res_list)
                mapping = map_chain_to_canonical_exact(c_seq, seq)
                if cid == chain_id and len(mapping) >= int(0.85 * prot_len):
                    best_res, best_map = res_list, mapping
                    break
                if len(mapping) > len(best_map):
                    best_res, best_map = res_list, mapping

            if best_res is None or len(best_map) / max(1, prot_len) < 0.85:
                raise RuntimeError(f"Low canonical coverage for {pid} in {cif_path}")

            bb_coords = np.stack(
                [
                    np.stack([r["bb"][a] for a in ("N", "CA", "C", "O")], axis=0)
                    for r in best_res
                ],
                axis=0,
            ).astype(np.float32)
            res_seq = [r["aa1"] if r["aa1"] in restype_str_to_int else "X" for r in best_res]
            res_nums = [int(r["auth_seq_id"]) for r in best_res]
            n_res = len(best_res)

            inp = {
                "X": torch.tensor(bb_coords, dtype=torch.float32, device=device),
                "S": torch.tensor([restype_str_to_int[a] for a in res_seq], dtype=torch.int32, device=device),
                "R_idx": torch.tensor(res_nums, dtype=torch.int32, device=device),
                "chain_labels": torch.zeros(n_res, dtype=torch.int32, device=device),
                "chain_mask": torch.ones(n_res, dtype=torch.float32, device=device),
                "mask": torch.ones(n_res, dtype=torch.int32, device=device),
                "Y": torch.zeros((1, 3), dtype=torch.float32, device=device),
                "Y_t": torch.zeros((1,), dtype=torch.int32, device=device),
                "Y_m": torch.zeros((1,), dtype=torch.int32, device=device),
            }
            feat = featurize(
                inp,
                cutoff_for_score=8.0,
                use_atom_context=0,
                number_of_ligand_atoms=1,
                model_type="protein_mpnn",
            )
            cpu_gen = torch.Generator(device="cpu").manual_seed(int(seed) + i)
            feat["randn"] = torch.randn((1, n_res), generator=cpu_gen, dtype=torch.float32).to(device)
            feat["batch_size"] = 1
            feat["symmetry_residues"] = [[]]
            feat["symmetry_weights"] = [[]]

            captured: list[np.ndarray] = []
            handles: list[Any] = []

            def _enc_hook(_m: Any, _inp: Any, out_t: Any, _buf: list[np.ndarray] = captured) -> None:
                h_v = out_t[0] if isinstance(out_t, tuple) else out_t
                _buf.append(h_v[0].detach().float().cpu().numpy())

            def _dec_hook(_m: Any, _inp: Any, out_t: Any, _buf: list[np.ndarray] = captured) -> None:
                h_v = out_t[0] if isinstance(out_t, tuple) else out_t
                _buf.append(h_v[0].detach().float().cpu().numpy())

            for enc_layer in model.encoder_layers:
                handles.append(enc_layer.register_forward_hook(_enc_hook))
            for dec_layer in model.decoder_layers:
                handles.append(dec_layer.register_forward_hook(_dec_hook))
            try:
                out = model.score(feat, use_sequence=True)
            finally:
                for h in handles:
                    h.remove()

            if len(captured) != L_sel:
                raise RuntimeError(f"Expected {L_sel} MPNN layer captures, got {len(captured)}.")
            layer_arr = np.stack(captured, axis=0).astype(np.float32)
            if not np.isfinite(layer_arr).all():
                raise RuntimeError(f"Non-finite ProteinMPNN activations for {pid}.")

            q_to_canon1 = {q_i: t_i + 1 for q_i, t_i in best_map.items()}
            mapped_q, act_q, non_act_q = align_mpnn_residues(q_to_canon1, act_pos1)
            c_vec, a_vec, n_vec, k_vec = _pool_token_layers(
                layer_arr, mapped_q, act_q, non_act_q, pid, seed
            )
            chain_mean[i] = c_vec
            valid_mask[i] = True
            n_res_covered[i] = len(mapped_q)
            if a_vec is not None and n_vec is not None and k_vec is not None:
                active_mean[i] = a_vec
                non_active_mean[i] = n_vec
                k_matched_mean[i] = k_vec
                active_valid_mask[i] = True

            log_probs = out["log_probs"].detach().float().cpu()
            wt_idx = inp["S"].detach().long().cpu().clamp(max=20)
            q_tensor = torch.tensor(mapped_q, dtype=torch.long)
            wt_log_prob[i] = float(log_probs[0, q_tensor, wt_idx[q_tensor]].mean().item())

            if (i + 1) % 100 == 0 or (i + 1) == N:
                print(
                    f"  [{spec.key}:{condition}] {i + 1}/{N} ({time.time() - t0:.1f}s)",
                    flush=True,
                )

    del model
    gc.collect()
    if device_str == "cuda":
        torch.cuda.empty_cache()

    elapsed = round(time.time() - t0, 2)
    meta = {
        "model_key": spec.key,
        "model_id": spec.model_id,
        "modality": spec.modality,
        "condition": condition,
        "seed": int(seed),
        "rand_seed": rand_seed if condition == "random_weights" else None,
        "total_layers": spec.total_layers,
        "layer_indices": list(spec.layer_indices),
        "layer_names": list(spec.layer_names),
        "encoder_layer_indices": [0, 1, 2],
        "decoder_layer_indices": [3, 4, 5],
        "hidden_dim": D,
        "checkpoint_sha256": ckpt_sha256,
        "manifest_sha256": manifest_sha256,
        "extractor_version": EXTRACTOR_VERSION,
        "n_total": N,
        "n_valid": int(valid_mask.sum()),
        "n_active_valid": int(active_valid_mask.sum()),
        "n_truncated": 0,
        "elapsed_seconds": elapsed,
    }
    arrays = {
        "protein_ids": np.asarray([r["protein_id"] for r in rows], dtype="<U16"),
        "layer_indices": np.asarray(spec.layer_indices, dtype=np.int32),
        "layer_depths": np.asarray(
            [idx / float(spec.total_layers) for idx in spec.layer_indices], dtype=np.float32
        ),
        "layer_names": np.asarray(spec.layer_names, dtype="<U16"),
        "chain_mean": chain_mean,
        "active_site_mean": active_mean,
        "non_active_mean": non_active_mean,
        "non_active_k_matched_mean": k_matched_mean,
        "valid_mask": valid_mask,
        "active_site_valid_mask": active_valid_mask,
        "truncated_mask": truncated_mask,
        "n_residues_covered": n_res_covered,
        "wt_log_prob": wt_log_prob,
        "metadata_json": np.asarray(json.dumps(meta, sort_keys=True)),
    }
    return arrays, meta


def run_dry_run_audit(
    model_keys: list[str],
    conditions: list[str],
    splits: list[str],
    rows: list[dict[str, str]],
    *,
    manifest_path: Path,
    output_dir: Path,
    seed: int,
) -> dict[str, Any]:
    """Verify manifest alignment math, truncation counts, and footprint with zero DL imports."""
    per_model: dict[str, dict[str, Any]] = {}
    est_bytes_total = 0

    for mk in model_keys:
        spec = MODEL_REGISTRY[mk]
        n_valid = 0
        n_active_valid = 0
        n_truncated = 0
        for row in rows:
            seq = row["protein_seq"].strip().upper()
            prot_len = len(seq)
            act_pos1 = parse_active_site_positions(row["active_site_positions"], prot_len)
            if spec.modality == "dna":
                if row["cds_verified"].strip().lower() != "true" or not row["cds_dna"].strip():
                    continue
                cds = row["cds_dna"].strip().upper()
                n_valid += 1
                if mk == "hyenadna_tiny_1k":
                    sim_toks = list(cds[:HYENADNA_MAX_NT]) + ["[SEP]"]
                    _, act_t, non_t, _cov, is_trunc = align_hyenadna_tokens(
                        sim_toks, cds, prot_len, act_pos1
                    )
                    if is_trunc:
                        n_truncated += 1
                    if act_t and non_t:
                        n_active_valid += 1
                else:
                    sim_toks = ["<cls>"] + [cds[j : j + 6] for j in range(0, len(cds) - (len(cds) % 6), 6)]
                    if len(cds) % 6:
                        sim_toks.extend(list(cds[len(cds) - (len(cds) % 6) :]))
                    _, act_t, non_t = align_nt_v2_tokens(sim_toks, cds, prot_len, act_pos1)
                    if act_t and non_t:
                        n_active_valid += 1
            elif spec.modality == "protein":
                n_valid += 1
                if mk == "esm2_t6_8m":
                    sim_toks = ["<cls>"] + list(seq) + ["<eos>"]
                    _, act_t, non_t = align_esm2_tokens(sim_toks, seq, act_pos1)
                else:
                    sim_toks = list(seq) + ["</s>"]
                    _, act_t, non_t = align_ankh_tokens(sim_toks, seq, act_pos1)
                if act_t and non_t:
                    n_active_valid += 1
            else:
                n_valid += 1
                ss3 = row["ss3_seq"]
                q_to_canon1 = {q: p0 + 1 for q, p0 in enumerate(i for i, c in enumerate(ss3) if c != "-")}
                _, act_q, non_q = align_mpnn_residues(q_to_canon1, act_pos1)
                if act_q and non_q:
                    n_active_valid += 1

        # Float32 uncompressed estimate for chain_mean + 3 active arrays (masked rows compress well)
        n_layers = len(spec.layer_indices)
        est_per_cond = (n_valid + 3 * n_active_valid) * n_layers * spec.hidden_dim * 4
        est_bytes_total += est_per_cond * len(conditions)
        per_model[mk] = {
            "model_id": spec.model_id,
            "modality": spec.modality,
            "n_total": len(rows),
            "n_valid": n_valid,
            "n_active_valid": n_active_valid,
            "n_truncated": n_truncated,
            "n_layers_selected": n_layers,
            "hidden_dim": spec.hidden_dim,
            "est_mb_per_condition": round(est_per_cond / 1e6, 2),
        }

    return {
        "mode": "dry_run",
        "extractor_version": EXTRACTOR_VERSION,
        "seed": int(seed),
        "splits": splits,
        "conditions": conditions,
        "manifest_path": str(manifest_path),
        "output_dir": str(output_dir),
        "n_rows": len(rows),
        "estimated_total_uncompressed_mb": round(est_bytes_total / 1e6, 2),
        "models": per_model,
    }


def _parse_csv_list(raw: str, allowed: tuple[str, ...], *, allow_all: bool = False) -> list[str]:
    tokens = [t.strip() for t in raw.split(",") if t.strip()]
    if allow_all and ("all" in tokens or not tokens):
        return list(allowed)
    invalid = [t for t in tokens if t not in allowed]
    if invalid:
        raise ValueError(f"Unsupported value(s) {invalid}; allowed: {list(allowed)}")
    return list(dict.fromkeys(tokens))


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Extract deterministic Wave 1 representations for BioKnow-Triplets v1.0.1."
    )
    parser.add_argument("--models", default="all", help="Comma-separated model keys or 'all'.")
    parser.add_argument(
        "--conditions",
        default="pretrained,random_weights",
        help="Comma-separated subset of {pretrained,random_weights}.",
    )
    parser.add_argument(
        "--splits",
        default="exploration,validation",
        help="Comma-separated subset of {exploration,validation}.",
    )
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED, help="Deterministic RNG seed.")
    parser.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    parser.add_argument("--output-dir", default="data/cache/wave1")
    parser.add_argument("--manifest", default="data/manifests/bioknow_triplets_v1_metadata.csv")
    parser.add_argument("--mmcif-dir", default="data/raw/foundation/mmcif")
    parser.add_argument("--mpnn-dir", default="data/raw/foundation/mpnn")
    parser.add_argument("--resume", action="store_true", help="Skip verified existing .npz caches.")
    parser.add_argument("--dry-run", action="store_true", help="Audit alignment & shapes with zero DL.")
    parser.add_argument("--no-auto-fetch-structures", action="store_true")
    parser.add_argument("--nt-v2-revision", default=os.environ.get("BIOAI_NT_V2_REVISION") or None)
    parser.add_argument(
        "--hyenadna-revision", default=os.environ.get("BIOAI_HYENADNA_REVISION") or None
    )
    parser.add_argument(
        "--mpnn-ckpt-sha256", default=os.environ.get("BIOAI_MPNN_CKPT_SHA256") or None
    )
    args = parser.parse_args(argv)

    repo_root = find_repo_root(Path(__file__).resolve())
    proto = verify_protocol_integrity(repo_root / "protocol")
    if not proto.valid:
        raise RuntimeError(f"Frozen protocol check failed: {proto.message}")

    model_keys = _parse_csv_list(args.models, tuple(MODEL_REGISTRY.keys()), allow_all=True)
    conditions = _parse_csv_list(args.conditions, VALID_CONDITIONS)
    splits = _parse_csv_list(args.splits, VALID_SPLITS)

    manifest_path = Path(args.manifest)
    if not manifest_path.is_absolute():
        manifest_path = repo_root / manifest_path
    output_dir = Path(args.output_dir)
    if not output_dir.is_absolute():
        output_dir = repo_root / output_dir
    mmcif_dir = Path(args.mmcif_dir)
    if not mmcif_dir.is_absolute():
        mmcif_dir = repo_root / mmcif_dir
    mpnn_dir = Path(args.mpnn_dir)
    if not mpnn_dir.is_absolute():
        mpnn_dir = repo_root / mpnn_dir

    rows = load_manifest_rows(manifest_path, set(splits))

    if args.dry_run:
        summary = run_dry_run_audit(
            model_keys,
            conditions,
            splits,
            rows,
            manifest_path=manifest_path,
            output_dir=output_dir,
            seed=args.seed,
        )
        print(json.dumps(summary, indent=2, sort_keys=True))
        return 0

    os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
    os.environ.setdefault("HF_HOME", str(repo_root / "data" / "cache" / "foundation" / "hf_cache"))

    import torch

    device_str = "cuda" if (args.device == "auto" and torch.cuda.is_available()) else (
        args.device if args.device != "auto" else "cpu"
    )
    shims_applied = install_cpu_dl_compat_shims() if any(
        MODEL_REGISTRY[k].modality != "structure_3d" for k in model_keys
    ) else {}

    manifest_sha = sha256_file(manifest_path)
    splits_path = repo_root / "data" / "manifests" / "bioknow_triplets_v1_splits.json"
    splits_sha = sha256_file(splits_path) if splits_path.is_file() else ""
    out_manifest_path = output_dir / "extraction_manifest.json"
    out_manifest: dict[str, Any] = {}
    if out_manifest_path.is_file():
        out_manifest = json.loads(out_manifest_path.read_text(encoding="utf-8"))
    entries: dict[str, Any] = dict(out_manifest.get("entries") or {})

    revisions = {
        "nt_v2_50m": args.nt_v2_revision,
        "hyenadna_tiny_1k": args.hyenadna_revision,
    }

    for mk in model_keys:
        spec = MODEL_REGISTRY[mk]
        for cond in conditions:
            entry_key = f"{mk}__{cond}"
            dest = output_dir / f"{entry_key}.npz"
            prev = entries.get(entry_key)
            if (
                args.resume
                and dest.is_file()
                and prev
                and prev.get("manifest_sha256") == manifest_sha
                and prev.get("seed") == int(args.seed)
                and prev.get("splits") == splits
                and sha256_file(dest) == prev.get("sha256")
            ):
                print(f"[RESUME-SKIP] {entry_key} verified ({dest.name})", flush=True)
                continue

            print(f"[EXTRACT] {entry_key} on {device_str} (N={len(rows)})...", flush=True)
            if spec.modality == "structure_3d":
                arrays, meta = extract_proteinmpnn_model(
                    spec,
                    cond,
                    rows,
                    mpnn_dir=mpnn_dir,
                    mmcif_dir=mmcif_dir,
                    device_str=device_str,
                    seed=args.seed,
                    expected_ckpt_sha256=args.mpnn_ckpt_sha256,
                    auto_fetch_structures=not args.no_auto_fetch_structures,
                    manifest_sha256=manifest_sha,
                )
            else:
                arrays, meta = extract_hf_model(
                    spec,
                    cond,
                    rows,
                    device_str=device_str,
                    seed=args.seed,
                    revision=revisions.get(mk),
                    manifest_sha256=manifest_sha,
                )
            _save_npz_atomic(dest, arrays)
            entries[entry_key] = {
                **meta,
                "filename": dest.name,
                "splits": splits,
                "size_bytes": dest.stat().st_size,
                "sha256": sha256_file(dest),
            }
            payload = {
                "extractor_version": EXTRACTOR_VERSION,
                "updated_at_utc": datetime.now(UTC).isoformat(),
                "protocol_version": proto.protocol_version,
                "protocol_sha256": proto.actual_sha256,
                "manifest_path": manifest_path.relative_to(repo_root).as_posix()
                if manifest_path.is_relative_to(repo_root)
                else str(manifest_path),
                "manifest_sha256": manifest_sha,
                "splits_sha256": splits_sha,
                "seed": int(args.seed),
                "device": device_str,
                "compat_shims_applied": shims_applied,
                "entries": entries,
            }
            write_json_atomic(out_manifest_path, payload)
            print(
                f"  [SAVED] {dest.name} ({dest.stat().st_size / 1e6:.2f} MB, "
                f"valid={meta['n_valid']}, active_valid={meta['n_active_valid']}, {meta['elapsed_seconds']}s)",
                flush=True,
            )
    return 0


if __name__ == "__main__":
    sys.exit(main())
