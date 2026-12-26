#!/usr/bin/env python3
"""CPU smoke test for BioKnow-Triplets v1 foundation biological AI models.

Verifies on 3 real verified triplet proteins from `data/manifests/bioknow_triplets_v1_metadata.csv`
(1 Bacteria, 1 Archaea, 1 Eukaryota; 80 <= L <= 220 so CDS <= 663 nt fits HyenaDNA-1k) that all
five target model families load and execute deterministic forward passes cleanly on 100% CPU:
  1. `facebook/esm2_t6_8M_UR50D`
  2. `InstaDeepAI/nucleotide-transformer-v2-50m-multi-species`
  3. `LongSafari/hyenadna-tiny-1k-seqlen-hf`
  4. `ElnaggarLab/ankh-base` (primary T5 protein LM; `Rostlab/prot_bert` legacy pickle gap logged)
  5. `ProteinMPNN` (`v_48_020`, no-`prody` pattern from Campaign 02)

Provides a reusable `install_cpu_dl_compat_shims()` helper for PyTorch 2.6+ (2.x) and
Transformers 5.x compatibility with remote-code DNA foundation models (`NT-v2`, `HyenaDNA`).
Any failed or substituted model is honestly documented in
`data/manifests/bioknow_triplets_v1_data_gaps.yaml` with synchronized checksums.
"""

from __future__ import annotations

import argparse
import gzip
import json
import os
import pickle
import sys
import time
import types
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import yaml
from Bio.PDB import MMCIFParser
from Bio.PDB.Polypeptide import is_aa
from Bio.SeqUtils import seq1

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

from common import (  # noqa: E402
    DEFAULT_SEED,
    sha256_file,
    write_json_atomic,
)
from fetch_bioknow_triplets import download_mpnn_assets  # noqa: E402

from bioai_interp.contracts import (  # noqa: E402
    DataGapEntry,
    DataGapReason,
    DataGapRegistry,
    GapResolutionStatus,
)
from bioai_interp.protocol import find_repo_root  # noqa: E402


def install_cpu_dl_compat_shims() -> dict[str, bool]:
    """Install minimal read-only runtime shims for legacy HF remote-code models on PyTorch 2.6+ (2.x) / Transformers 5.x.

    - `torch.jit.script` -> eager identity decorator (deprecated/unavailable in newer PyTorch 2.x builds; used by HyenaDNA).
    - `transformers.pytorch_utils.{find_pruneable_heads_and_indices, prune_linear_layer}` and
      `PreTrainedModel.{all_tied_weights_keys, get_extended_attention_mask, get_head_mask}`
      (removed in Transformers 5.x; required by Nucleotide Transformer v2 remote `modeling_esm.py`).
    """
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


def select_three_real_triplets(meta_df: pd.DataFrame) -> list[dict[str, Any]]:
    """Deterministically select 3 real Block A triplets (1 Bacteria, 1 Archaea, 1 Eukaryota)."""
    sub = meta_df[
        (meta_df["block"] == "natural_triplets")
        & (meta_df["cds_verified"].astype(bool))
        & (meta_df["length"] >= 80)
        & (meta_df["length"] <= 220)
    ].copy()
    if sub.empty:
        sub = meta_df[
            (meta_df["block"] == "natural_triplets") & (meta_df["cds_verified"].astype(bool))
        ].copy()
    sub = sub.sort_values(by=["length", "protein_id"], ascending=[True, True])

    selected: list[dict[str, Any]] = []
    for dom in ("Bacteria", "Archaea", "Eukaryota"):
        d_sub = sub[sub["tax_domain"] == dom]
        if not d_sub.empty:
            row = d_sub.iloc[len(d_sub) // 2].to_dict()
            selected.append(row)
    if len(selected) < 3:
        used = {r["protein_id"] for r in selected}
        for _, row in sub.iterrows():
            if row["protein_id"] not in used:
                selected.append(row.to_dict())
                used.add(row["protein_id"])
            if len(selected) == 3:
                break
    if len(selected) < 3:
        raise RuntimeError(f"Expected >= 3 verified Block A triplets, found {len(selected)}.")
    return selected[:3]


def _extract_hidden_tensor(outputs: Any) -> Any:
    """Extract primary hidden representation tensor from HuggingFace model output."""
    if hasattr(outputs, "last_hidden_state") and outputs.last_hidden_state is not None:
        return outputs.last_hidden_state
    if hasattr(outputs, "hidden_states") and outputs.hidden_states:
        return outputs.hidden_states[-1]
    if hasattr(outputs, "logits") and outputs.logits is not None:
        return outputs.logits
    if isinstance(outputs, (tuple, list)) and len(outputs) > 0:
        return outputs[0]
    raise RuntimeError(f"Unable to extract tensor from output type {type(outputs).__name__}")


def run_hf_model_smoke(
    model_id: str,
    modality: str,
    samples: list[dict[str, Any]],
    *,
    trust_remote_code: bool = False,
    revision: str | None = None,
    space_separate_aa: bool = False,
    use_masked_lm: bool = False,
    is_t5_encoder: bool = False,
    patch_nt_config: bool = False,
    seed: int = DEFAULT_SEED,
) -> dict[str, Any]:
    """Load a HuggingFace model on CPU and run forward passes on the 3 real samples."""
    import torch
    from transformers import (
        AutoConfig,
        AutoModel,
        AutoModelForMaskedLM,
        AutoTokenizer,
        T5EncoderModel,
    )

    torch.manual_seed(seed)
    t_load0 = time.time()
    common_hf_kwargs: dict[str, Any] = {"trust_remote_code": trust_remote_code}
    if revision:
        common_hf_kwargs["revision"] = revision
    tokenizer = AutoTokenizer.from_pretrained(model_id, **common_hf_kwargs)
    load_kwargs: dict[str, Any] = dict(common_hf_kwargs)
    if patch_nt_config:
        cfg = AutoConfig.from_pretrained(model_id, **common_hf_kwargs)
        for attr, default in (
            ("is_decoder", False),
            ("add_cross_attention", False),
            ("chunk_size_feed_forward", 0),
        ):
            if not hasattr(cfg, attr):
                setattr(cfg, attr, default)
        load_kwargs["config"] = cfg

    if use_masked_lm:
        model = AutoModelForMaskedLM.from_pretrained(model_id, **load_kwargs)
    elif is_t5_encoder:
        model = T5EncoderModel.from_pretrained(model_id, **load_kwargs)
    else:
        model = AutoModel.from_pretrained(model_id, **load_kwargs)
    model.to("cpu")
    model.eval()
    load_s = round(time.time() - t_load0, 3)

    per_sample: list[dict[str, Any]] = []
    t_inf0 = time.time()
    with torch.no_grad():
        for rec in samples:
            raw_text = str(rec["cds_dna"] if modality == "dna" else rec["protein_seq"]).strip()
            text = " ".join(list(raw_text)) if space_separate_aa else raw_text
            enc = tokenizer(text, return_tensors="pt", truncation=True)
            fwd_kwargs: dict[str, Any] = {"input_ids": enc["input_ids"]}
            if "attention_mask" in enc and "hyenadna" not in model_id.lower():
                fwd_kwargs["attention_mask"] = enc["attention_mask"]
            if use_masked_lm:
                fwd_kwargs["output_hidden_states"] = True
            t_s0 = time.time()
            out = model(**fwd_kwargs)
            s_elapsed = round(time.time() - t_s0, 3)
            tensor = _extract_hidden_tensor(out).detach().float()
            if not bool(torch.isfinite(tensor).all().item()):
                raise RuntimeError(f"Non-finite activations produced for {rec['protein_id']}")
            per_sample.append(
                {
                    "protein_id": rec["protein_id"],
                    "tax_domain": rec["tax_domain"],
                    "input_chars": len(raw_text),
                    "output_shape": [int(d) for d in tensor.shape],
                    "mean_abs_val": round(float(tensor.abs().mean().item()), 5),
                    "elapsed_seconds": s_elapsed,
                }
            )
    inf_s = round(time.time() - t_inf0, 3)
    return {
        "model_id": model_id,
        "modality": modality,
        "status": "passed",
        "trust_remote_code": trust_remote_code,
        "revision": revision or "unpinned",
        "resolved_commit_hash": getattr(getattr(model, "config", None), "_commit_hash", None),
        "load_seconds": load_s,
        "inference_seconds_total": inf_s,
        "samples": per_sample,
    }


def run_proteinmpnn_smoke(
    samples: list[dict[str, Any]],
    mpnn_dir: Path,
    mmcif_dir: Path,
    *,
    expected_ckpt_sha256: str | None = None,
    seed: int = DEFAULT_SEED,
) -> dict[str, Any]:
    """Run ProteinMPNN v_48_020 CPU forward pass using the Campaign 02 no-`prody` pattern."""
    import torch

    download_mpnn_assets(mpnn_dir)
    if str(mpnn_dir) not in sys.path:
        sys.path.insert(0, str(mpnn_dir))

    # Exact Campaign 02 pattern: stub `prody` since backbone coordinates are parsed via Biopython MMCIFParser
    if "prody" not in sys.modules:
        prody_stub = types.ModuleType("prody")
        prody_stub.confProDy = lambda **kwargs: None  # type: ignore[attr-defined]
        sys.modules["prody"] = prody_stub

    from data_utils import featurize, restype_str_to_int  # type: ignore[import-not-found]
    from model_utils import ProteinMPNN  # type: ignore[import-not-found]

    t_load0 = time.time()
    device = torch.device("cpu")
    ckpt_path = mpnn_dir / "proteinmpnn_v_48_020.pt"
    ckpt_sha256 = sha256_file(ckpt_path)
    if expected_ckpt_sha256 is not None:
        if ckpt_sha256.lower() != expected_ckpt_sha256.strip().lower():
            raise RuntimeError(
                f"ProteinMPNN checkpoint SHA-256 mismatch for {ckpt_path}: "
                f"expected {expected_ckpt_sha256}, got {ckpt_sha256}"
            )
    weights_only_load = True
    try:
        ckpt = torch.load(ckpt_path, map_location=device, weights_only=True)
    except (pickle.UnpicklingError, RuntimeError):
        weights_only_load = False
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
    model.eval()
    load_s = round(time.time() - t_load0, 3)

    per_sample: list[dict[str, Any]] = []
    t_inf0 = time.time()
    with torch.no_grad():
        for idx_s, rec in enumerate(samples):
            pdb_id = str(rec["pdb_id"]).upper()
            target_chain = str(rec["chain_id"])
            cif_path = mmcif_dir / f"{pdb_id}.cif.gz"
            if not cif_path.is_file():
                raise FileNotFoundError(f"Missing cached mmCIF: {cif_path}")
            with gzip.open(cif_path, "rt", encoding="utf-8", errors="ignore") as fh:
                structure = MMCIFParser(QUIET=True).get_structure(pdb_id, fh)
            model0 = next(iter(structure.get_models()))
            chain_obj = model0[target_chain]
            bb_coords: list[np.ndarray] = []
            res_seq: list[str] = []
            res_nums: list[int] = []
            for idx_r, res in enumerate(chain_obj):
                hetflag, resseq_id, _ = res.id
                if hetflag != " " or not is_aa(res, standard=True):
                    continue
                if not all(a in res for a in ("N", "CA", "C", "O")):
                    continue
                try:
                    aa1 = seq1(res.get_resname().strip().upper())
                except Exception:
                    aa1 = "X"
                if aa1 not in restype_str_to_int:
                    aa1 = "X"
                bb_coords.append(
                    np.stack([res[a].get_coord() for a in ("N", "CA", "C", "O")], axis=0).astype(
                        np.float32
                    )
                )
                res_seq.append(aa1)
                res_nums.append(int(resseq_id) if isinstance(resseq_id, int) else int(idx_r + 1))

            n_res = len(bb_coords)
            if n_res == 0:
                raise RuntimeError(f"No backbone residues parsed for {rec['protein_id']}")
            inp = {
                "X": torch.tensor(np.stack(bb_coords, axis=0), dtype=torch.float32),
                "S": torch.tensor([restype_str_to_int[a] for a in res_seq], dtype=torch.int32),
                "R_idx": torch.tensor(res_nums, dtype=torch.int32),
                "chain_labels": torch.zeros(n_res, dtype=torch.int32),
                "chain_mask": torch.ones(n_res, dtype=torch.float32),
                "mask": torch.ones(n_res, dtype=torch.int32),
                "Y": torch.zeros((1, 3), dtype=torch.float32),
                "Y_t": torch.zeros((1,), dtype=torch.int32),
                "Y_m": torch.zeros((1,), dtype=torch.int32),
            }
            feat = featurize(
                inp,
                cutoff_for_score=8.0,
                use_atom_context=0,
                number_of_ligand_atoms=1,
                model_type="protein_mpnn",
            )
            gen = torch.Generator(device="cpu")
            gen.manual_seed(seed + idx_s)
            feat["randn"] = torch.randn((1, n_res), generator=gen, dtype=torch.float32)
            feat["batch_size"] = 1
            feat["symmetry_residues"] = [[]]
            feat["symmetry_weights"] = [[]]
            t_s0 = time.time()
            out = model.score(feat, use_sequence=True)
            s_elapsed = round(time.time() - t_s0, 3)
            log_probs = out["log_probs"].detach().float()
            if not bool(torch.isfinite(log_probs).all().item()):
                raise RuntimeError(f"Non-finite ProteinMPNN log_probs for {rec['protein_id']}")
            wt_idx = inp["S"].long().clamp(max=20)
            wt_ll = log_probs[0, torch.arange(n_res), wt_idx].mean().item()
            per_sample.append(
                {
                    "protein_id": rec["protein_id"],
                    "tax_domain": rec["tax_domain"],
                    "n_backbone_residues": n_res,
                    "output_shape": [int(d) for d in log_probs.shape],
                    "mean_wt_log_prob": round(float(wt_ll), 5),
                    "elapsed_seconds": s_elapsed,
                }
            )
    inf_s = round(time.time() - t_inf0, 3)
    return {
        "model_id": "ProteinMPNN_v_48_020",
        "modality": "structure_3d",
        "status": "passed",
        "checkpoint_sha256": ckpt_sha256,
        "checkpoint_sha256_verified": expected_ckpt_sha256 is not None,
        "weights_only_load": weights_only_load,
        "load_seconds": load_s,
        "inference_seconds_total": inf_s,
        "samples": per_sample,
    }


def sync_smoke_gaps_and_checksums(
    repo_root: Path,
    smoke_gaps: list[DataGapEntry],
) -> None:
    """Replace any previous `CPU_smoke_model::*` entries cleanly and resync checksums.json."""
    manifests_dir = repo_root / "data" / "manifests"
    gaps_path = manifests_dir / "bioknow_triplets_v1_data_gaps.yaml"
    checksums_path = manifests_dir / "bioknow_triplets_v1_checksums.json"
    if not gaps_path.is_file():
        return
    raw = yaml.safe_load(gaps_path.read_text(encoding="utf-8")) or {}
    reg = DataGapRegistry.model_validate(raw)
    base_gaps = [g for g in reg.gaps if not g.source_name.startswith("CPU_smoke_model::")]
    reg.gaps = base_gaps + smoke_gaps
    reg.checked_at = datetime.now(UTC).isoformat()
    gaps_path.write_text(
        yaml.safe_dump(reg.model_dump(mode="json"), sort_keys=False), encoding="utf-8"
    )
    if checksums_path.is_file():
        ck = json.loads(checksums_path.read_text(encoding="utf-8"))
        rel = gaps_path.relative_to(repo_root).as_posix()
        ck["tracked_files"][rel] = {
            "size_bytes": gaps_path.stat().st_size,
            "sha256": sha256_file(gaps_path),
        }
        ck["total_bytes_excluding_checksums_file"] = sum(
            int(v["size_bytes"]) for v in ck["tracked_files"].values()
        )
        write_json_atomic(checksums_path, ck)


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Run CPU smoke tests for 5 biological AI models on 3 real BioKnow-Triplets proteins."
    )
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED, help="Deterministic RNG seed.")
    parser.add_argument(
        "--nt-v2-revision",
        default=os.environ.get("BIOAI_NT_V2_REVISION") or None,
        help="Optional HuggingFace commit SHA pinning Nucleotide Transformer v2 remote code.",
    )
    parser.add_argument(
        "--hyenadna-revision",
        default=os.environ.get("BIOAI_HYENADNA_REVISION") or None,
        help="Optional HuggingFace commit SHA pinning HyenaDNA remote code.",
    )
    parser.add_argument(
        "--mpnn-ckpt-sha256",
        default=os.environ.get("BIOAI_MPNN_CKPT_SHA256") or None,
        help="Optional expected SHA-256 hex digest for proteinmpnn_v_48_020.pt.",
    )
    args = parser.parse_args()

    repo_root = find_repo_root(Path(__file__).resolve())
    cache_dir = repo_root / "data" / "cache" / "foundation"
    hf_cache_dir = cache_dir / "hf_cache"
    hf_cache_dir.mkdir(parents=True, exist_ok=True)
    os.environ.setdefault("HF_HOME", str(hf_cache_dir))
    os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

    meta_path = repo_root / "data" / "manifests" / "bioknow_triplets_v1_metadata.csv"
    if not meta_path.is_file():
        raise FileNotFoundError(
            f"Missing {meta_path}. Run scripts/foundation/build_bioknow_manifest.py first."
        )
    meta_df = pd.read_csv(meta_path)
    samples = select_three_real_triplets(meta_df)
    print(
        "[SMOKE] Selected 3 real corpus triplets: "
        + ", ".join(
            f"{s['protein_id']} ({s['tax_domain']}, L={s['length']} aa, CDS={len(str(s['cds_dna']))} nt)"
            for s in samples
        ),
        flush=True,
    )

    shims_applied = install_cpu_dl_compat_shims()
    print(f"[SMOKE] CPU compatibility shims active: {sorted(shims_applied.keys())}", flush=True)

    t_all0 = time.time()
    model_specs: list[dict[str, Any]] = [
        {
            "key": "esm2_t6_8m",
            "model_id": "facebook/esm2_t6_8M_UR50D",
            "modality": "protein",
            "trust_remote_code": False,
            "space_separate_aa": False,
            "use_masked_lm": False,
            "is_t5_encoder": False,
            "patch_nt_config": False,
        },
        {
            "key": "nt_v2_50m",
            "model_id": "InstaDeepAI/nucleotide-transformer-v2-50m-multi-species",
            "modality": "dna",
            "trust_remote_code": True,
            "revision": args.nt_v2_revision,
            "space_separate_aa": False,
            "use_masked_lm": True,
            "is_t5_encoder": False,
            "patch_nt_config": True,
        },
        {
            "key": "hyenadna_tiny_1k",
            "model_id": "LongSafari/hyenadna-tiny-1k-seqlen-hf",
            "modality": "dna",
            "trust_remote_code": True,
            "revision": args.hyenadna_revision,
            "space_separate_aa": False,
            "use_masked_lm": False,
            "is_t5_encoder": False,
            "patch_nt_config": False,
        },
        {
            "key": "ankh_base",
            "model_id": "ElnaggarLab/ankh-base",
            "modality": "protein",
            "trust_remote_code": False,
            "space_separate_aa": False,
            "use_masked_lm": False,
            "is_t5_encoder": True,
            "patch_nt_config": False,
        },
    ]

    results: list[dict[str, Any]] = []
    smoke_gaps: list[DataGapEntry] = [
        DataGapEntry(
            source_name="CPU_smoke_model::Rostlab/prot_bert",
            reason=DataGapReason.UNAVAILABLE,
            access_requirement="SafeTensors checkpoint or legacy torch<2.6 weights_only=False pickle loading",
            impact=(
                "Rostlab/prot_bert distributes only a pre-PyTorch-1.6 non-zipfile pytorch_model.bin "
                "(lacking model_type in config.json and blocked by PyTorch >=2.6 weights_only=True); "
                "mitigated by verifying the approved alternative ElnaggarLab/ankh-base natively on CPU."
            ),
            resolution_status=GapResolutionStatus.MITIGATED,
            fallback_policy="use_ElnaggarLab_ankh_base_for_second_protein_LM_family",
        )
    ]

    for spec in model_specs:
        print(f"[SMOKE] Testing {spec['model_id']} ({spec['modality']}) on CPU...", flush=True)
        try:
            res = run_hf_model_smoke(
                spec["model_id"],
                spec["modality"],
                samples,
                trust_remote_code=spec["trust_remote_code"],
                revision=spec.get("revision"),
                space_separate_aa=spec["space_separate_aa"],
                use_masked_lm=spec["use_masked_lm"],
                is_t5_encoder=spec["is_t5_encoder"],
                patch_nt_config=spec["patch_nt_config"],
                seed=args.seed,
            )
            results.append(res)
            print(
                f"  [PASS] {spec['model_id']}: load={res['load_seconds']}s, "
                f"3-protein inference={res['inference_seconds_total']}s, "
                f"shapes={[s['output_shape'] for s in res['samples']]}",
                flush=True,
            )
        except Exception as exc:
            err_msg = f"{type(exc).__name__}: {exc}"
            print(f"  [FAIL] {spec['model_id']}: {err_msg}", flush=True)
            results.append(
                {
                    "model_id": spec["model_id"],
                    "modality": spec["modality"],
                    "status": "failed",
                    "error": err_msg,
                }
            )
            smoke_gaps.append(
                DataGapEntry(
                    source_name=f"CPU_smoke_model::{spec['model_id']}",
                    reason=DataGapReason.UNAVAILABLE,
                    access_requirement="CPU-compatible runtime dependencies and HuggingFace weights",
                    impact=f"Model {spec['model_id']} failed CPU smoke test: {err_msg[:240]}",
                    resolution_status=GapResolutionStatus.OPEN,
                    fallback_policy="document_gap_and_exclude_until_dependency_resolved",
                )
            )

    # 5. ProteinMPNN v_48_020 (no-prody pattern)
    print("[SMOKE] Testing ProteinMPNN (v_48_020, no-prody) on CPU...", flush=True)
    try:
        mpnn_res = run_proteinmpnn_smoke(
            samples,
            repo_root / "data" / "raw" / "foundation" / "mpnn",
            repo_root / "data" / "raw" / "foundation" / "mmcif",
            expected_ckpt_sha256=args.mpnn_ckpt_sha256,
            seed=args.seed,
        )
        results.append(mpnn_res)
        print(
            f"  [PASS] ProteinMPNN_v_48_020: load={mpnn_res['load_seconds']}s, "
            f"3-protein inference={mpnn_res['inference_seconds_total']}s, "
            f"shapes={[s['output_shape'] for s in mpnn_res['samples']]}",
            flush=True,
        )
    except Exception as exc:
        err_msg = f"{type(exc).__name__}: {exc}"
        print(f"  [FAIL] ProteinMPNN_v_48_020: {err_msg}", flush=True)
        results.append(
            {
                "model_id": "ProteinMPNN_v_48_020",
                "modality": "structure_3d",
                "status": "failed",
                "error": err_msg,
            }
        )
        smoke_gaps.append(
            DataGapEntry(
                source_name="CPU_smoke_model::ProteinMPNN_v_48_020",
                reason=DataGapReason.UNAVAILABLE,
                access_requirement="CPU PyTorch + IPD ProteinMPNN v_48_020 checkpoint",
                impact=f"ProteinMPNN_v_48_020 failed CPU smoke test: {err_msg[:240]}",
                resolution_status=GapResolutionStatus.OPEN,
                fallback_policy="document_gap_and_exclude_until_dependency_resolved",
            )
        )

    sync_smoke_gaps_and_checksums(repo_root, smoke_gaps)

    total_elapsed = round(time.time() - t_all0, 2)
    n_passed = sum(1 for r in results if r["status"] == "passed")
    n_failed = sum(1 for r in results if r["status"] != "passed")
    report = {
        "tested_at_utc": datetime.now(UTC).isoformat(),
        "seed": args.seed,
        "compat_shims_applied": shims_applied,
        "total_elapsed_seconds": total_elapsed,
        "sample_proteins": [
            {
                "protein_id": s["protein_id"],
                "uniprot_acc": s["uniprot_acc"],
                "tax_domain": s["tax_domain"],
                "length": int(s["length"]),
                "cds_nt_length": len(str(s["cds_dna"])),
            }
            for s in samples
        ],
        "models_passed": n_passed,
        "models_failed": n_failed,
        "results": results,
    }
    report_path = cache_dir / "cpu_models_smoke_report.json"
    write_json_atomic(report_path, report)
    print(
        f"[DONE] CPU smoke test completed in {total_elapsed:.1f}s: "
        f"{n_passed}/5 passed, {n_failed} failed -> {report_path}",
        flush=True,
    )
    return 0 if n_failed == 0 else 1


if __name__ == "__main__":
    sys.exit(main())
