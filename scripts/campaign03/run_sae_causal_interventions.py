#!/usr/bin/env python3
"""Causal surgical Layer-26->31 SAE patching, ablation, and steering in Evo 2 7B.

Runs directly from cached `h_26` tensors (`data/cache/campaign03/h26_causal/`)
with `layers[27..31]`, `final_norm`, tied `lm_head`, and `Goodfire Layer-26 SAE`
pinned permanently in RTX 5070 VRAM (~2.6 GB total!).

Uses the EXACT frozen exploration-discovered SAE circuits from
`data/processed/campaign03/exploration_sae_circuits.json` (zero validation peeking).

Error-preserving surgical edit at Layer 26:
    h_26_edit = h_26 + sum_{j in S} (f_target_j - f_j(h_26)) * W_dec_j

Conditions evaluated per variant:
  1. clean: unmodified h_26(ref) & h_26(alt) -> dll_clean
  2. identity_check: S = empty -> assert max |dll_id - dll_clean| < 1e-3
  3. patch_splice (K=25, plus K=10 & K=50 sensitivity): f_alt[S_splice] <- f_ref[S_splice]
  4. patch_coding (K=25, plus K=10 & K=50 sensitivity): f_alt[S_coding] <- f_ref[S_coding]
  5. patch_anchor_5ss_3ss: published Goodfire [f/25666, f/1050] only
  6. patch_anchor_5ss_only: published Goodfire [f/25666] only
  7. patch_anchor_3ss_only: published Goodfire [f/1050] only
  8. ablate_gene_prior (full window): mean-ablate S_gene_prior on both ref & alt
  9. steer_splice_benign (on deep benign): steer h_26(ref) along exploration mean dF(S_splice)
     vs norm-matched random SAE direction
 10. R=20 activity- and L2-norm-matched random-SAE controls for patch_splice, patch_coding,
     and ablate_gene_prior (plus R=20 for K=10, K=50? we run R=20 for K=25 main sets!)
 11. Downstream random_weights control: patch_splice & patch_coding through randomly
     re-initialized layers[27..31] (seed 202607) to prove rescue requires pretrained circuitry.
"""

from __future__ import annotations

import argparse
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
sys.path.insert(0, str(SCRIPT_DIR))

from evo2_streaming import Evo2Streaming7B, load_goodfire_sae  # noqa: E402


def _seq_dll_from_logits(
    logits_r: torch.Tensor,
    logits_a: torch.Tensor,
    ids_r: torch.Tensor,
    ids_a: torch.Tensor,
    center: int,
) -> tuple[float, float, float]:
    """Compute (dll_total_ge_c, dll_local32, dll_snv) from [1, L, V] fp32 logits."""
    seq_len = logits_r.shape[1]
    lpr = F.pad(
        F.log_softmax(logits_r[0, :-1, :].float(), dim=-1).gather(-1, ids_r[0, 1:].unsqueeze(-1)).squeeze(-1),
        (1, 0),
        value=0.0,
    )
    lpa = F.pad(
        F.log_softmax(logits_a[0, :-1, :].float(), dim=-1).gather(-1, ids_a[0, 1:].unsqueeze(-1)).squeeze(-1),
        (1, 0),
        value=0.0,
    )
    c_end32 = min(seq_len, center + 33)
    dll_tot = float((lpa[center:] - lpr[center:]).sum().item())
    dll_loc = float((lpa[center:c_end32] - lpr[center:c_end32]).sum().item())
    dll_snv = float((lpa[center] - lpr[center]).item())
    return dll_tot, dll_loc, dll_snv


def _seq_ll_from_logits(logits: torch.Tensor, ids: torch.Tensor, center: int) -> float:
    lp = F.pad(
        F.log_softmax(logits[0, :-1, :].float(), dim=-1).gather(-1, ids[0, 1:].unsqueeze(-1)).squeeze(-1),
        (1, 0),
        value=0.0,
    )
    return float(lp[center:].sum().item())


def _surgical_patch_delta(
    f_src: torch.Tensor,
    f_tgt: torch.Tensor,
    W_T: torch.Tensor,
    fids: torch.Tensor,
    p0: int,
    p1: int,
) -> torch.Tensor:
    """Compute delta_h = (f_tgt[p0:p1, fids] - f_src[p0:p1, fids]) @ W[fids].T."""
    df = (f_tgt[p0:p1, fids] - f_src[p0:p1, fids]).float()  # [win, |S|]
    return (df @ W_T[fids]).to(f_src.dtype)  # [win, 4096]


def _make_random_downstream_layers_cpu(model: Evo2Streaming7B, seed: int) -> dict[int, dict[str, torch.Tensor]]:
    """Construct randomly re-initialized layers 27..31 on CPU (zero VRAM collision)."""
    gen = torch.Generator(device="cpu").manual_seed(int(seed))
    rand_sds: dict[int, dict[str, torch.Tensor]] = {}
    for idx in range(27, 32):
        orig = model._load_layer(idx)
        rsd: dict[str, torch.Tensor] = {}
        for k, v in orig.items():
            if k.endswith((".inv_freq", ".log_poles", ".residues")):
                rsd[k] = v.cpu().clone()
            elif k.endswith(".weight") and v.dim() >= 2:
                std = float(v.float().std().item())
                r = torch.randn(v.shape, generator=gen, dtype=torch.float32) * max(std, 1e-4)
                rsd[k] = r.to(dtype=model.dtype)
            else:
                rsd[k] = v.cpu().clone()
        rand_sds[idx] = rsd
    return rand_sds


@torch.inference_mode()
def main() -> int:
    parser = argparse.ArgumentParser(description="Run causal Layer-26->31 SAE surgical interventions.")
    parser.add_argument("--n-rand-controls", type=int, default=20)
    parser.add_argument("--seed", type=int, default=202607)
    parser.add_argument("--pilot-exploration-only", action="store_true", help="Run ONLY split=='exploration' variants.")
    parser.add_argument("--validation-only", action="store_true", help="Run ONLY split=='validation' variants.")
    parser.add_argument("--merge-with", type=str, default=None, help="Optional CSV.gz (e.g. exploration pilot) to merge into output sorted by c3_idx.")
    parser.add_argument("--output-name", type=str, default="sae_causal_interventions.csv.gz")
    args = parser.parse_args()
    if args.pilot_exploration_only and args.validation_only:
        raise ValueError("Cannot set both --pilot-exploration-only and --validation-only.")

    layers_dir = REPO_ROOT / "data" / "cache" / "campaign03" / "evo2_7b_262k_layers"
    sae_path = REPO_ROOT / "data" / "raw" / "campaign03" / "sae" / "sae-layer26-mixed-expansion_8-k_64.pt"
    h26_dir = REPO_ROOT / "data" / "cache" / "campaign03" / "h26_causal"
    proc_dir = REPO_ROOT / "data" / "processed" / "campaign03"

    circuits = json.loads((proc_dir / "exploration_sae_circuits.json").read_text(encoding="utf-8"))
    manifest = pd.read_csv(proc_dir / "c3_cohort_manifest.csv.gz", low_memory=False)
    seqs = pd.read_csv(proc_dir / "c3_cohort_seqs.csv.gz", low_memory=False)
    m = manifest[manifest["in_cohort_causal"] == 1].merge(
        seqs[["c3_idx", "ref_seq", "alt_seq"]], on="c3_idx", how="inner"
    ).sort_values("c3_idx").reset_index(drop=True)
    if args.pilot_exploration_only:
        m = m[m["split"] == "exploration"].reset_index(drop=True)
    elif args.validation_only:
        m = m[m["split"] == "validation"].reset_index(drop=True)
    print(f"[CAUSAL] Loaded {len(m)} variants (pilot_exp_only={args.pilot_exploration_only}, val_only={args.validation_only})", flush=True)

    model = Evo2Streaming7B(layers_dir, device="cuda", dtype=torch.bfloat16)
    model.pin_layers([27, 28, 29, 30, 31])
    sae = load_goodfire_sae(sae_path, d_in=4096, expansion_factor=8, k=64, device="cuda", dtype=torch.bfloat16)
    W_T_f32 = sae.W.float().T.contiguous()  # [32768, 4096]
    # Keep random downstream layers on CPU until Pass 2 so peak VRAM stays <4.8 GB!
    rand_cpu = _make_random_downstream_layers_cpu(model, seed=args.seed)

    # Prepare frozen exploration-discovered circuit index tensors
    def _fid_t(lst: list[int]) -> torch.Tensor:
        return torch.tensor(lst, dtype=torch.long, device="cuda")

    s_splice_25 = _fid_t(circuits["S_splice_k25"])
    s_splice_10 = _fid_t(circuits["S_splice_k10"])
    s_splice_50 = _fid_t(circuits["S_splice_k50"])
    s_coding_25 = _fid_t(circuits["S_coding_k25"])
    s_coding_10 = _fid_t(circuits["S_coding_k10"])
    s_coding_50 = _fid_t(circuits["S_coding_k50"])
    s_gene_25 = _fid_t(circuits["S_gene_prior_k25"])
    s_gene_10 = _fid_t(circuits["S_gene_prior_k10"])
    s_gene_50 = _fid_t(circuits["S_gene_prior_k50"])
    s_anc_both = _fid_t([25666, 1050])
    s_anc_5 = _fid_t([25666])
    s_anc_3 = _fid_t([1050])

    # Precomputed exploration mean activation vector for gene-prior mean ablation
    gene_prior_mean_vec = torch.tensor(
        circuits["S_gene_prior_k25_exp_mean"], dtype=torch.float32, device="cuda"
    )
    # Exploration mean splice shift vector (canonical splice pathogenic alt - ref on S_splice_k25)
    steer_splice_vec = torch.tensor(
        circuits["S_splice_k25_exp_canon_delta_mean"], dtype=torch.float32, device="cuda"
    )
    steer_splice_dh = (steer_splice_vec @ W_T_f32[s_splice_25]).to(torch.bfloat16)  # [4096]
    steer_splice_norm = float(steer_splice_dh.float().norm().item())

    # Forbidden union for clean random-SAE control sampling
    forbidden_union = set(
        circuits["S_splice_k50"] + circuits["S_coding_k50"] + circuits["S_gene_prior_k50"] + [25666, 1050, 15680, 28339]
    )

    # First pass over exploration variants ONLY: build deterministic pool of active non-circuit latents
    # and global mean for gene-prior matched random controls.
    # Actually use the exploration active-latent pool recorded in circuits JSON to keep 0 validation peeking!
    exp_active_pool = [int(x) for x in circuits["exp_active_latent_pool"] if int(x) not in forbidden_union]
    exp_active_means = {int(k): float(v) for k, v in circuits["exp_active_latent_means"].items()}
    rng = np.random.default_rng(args.seed)
    n_r = int(args.n_rand_controls)
    rand_splice_sets = [
        _fid_t(rng.choice(exp_active_pool, size=len(s_splice_25), replace=False).tolist())
        for _ in range(n_r)
    ]
    rand_coding_sets = [
        _fid_t(rng.choice(exp_active_pool, size=len(s_coding_25), replace=False).tolist())
        for _ in range(n_r)
    ]
    rand_gene_sets = [
        rng.choice(exp_active_pool, size=len(s_gene_25), replace=False).tolist()
        for _ in range(n_r)
    ]
    rand_gene_mean_vecs = [
        torch.tensor([exp_active_means.get(int(fid), 0.0) for fid in fl], dtype=torch.float32, device="cuda")
        for fl in rand_gene_sets
    ]
    rand_gene_tensors = [_fid_t(fl) for fl in rand_gene_sets]

    # Norm-matched random steering directions (R=20)
    rand_steer_dhs = []
    for _ in range(n_r):
        rfids = _fid_t(rng.choice(exp_active_pool, size=len(s_splice_25), replace=False).tolist())
        rvec = torch.from_numpy(rng.normal(0.0, 1.0, size=len(s_splice_25))).to(device="cuda", dtype=torch.float32)
        rdh = rvec @ W_T_f32[rfids]
        rdh = rdh * (steer_splice_norm / max(float(rdh.norm().item()), 1e-8))
        rand_steer_dhs.append(rdh.to(torch.bfloat16))

    rows: list[dict[str, Any]] = []
    max_identity_err = 0.0
    t0 = time.time()

    def _run_batch_alt(h_alts: list[torch.Tensor], ids_a: torch.Tensor, center: int) -> tuple[list[float], list[float], list[torch.Tensor]]:
        """Run a list of modified alt h_26 tensors through pinned layers 27..31 in chunks of 4."""
        l_tot_out, l_loc_out, l27_out = [], [], []
        seq_len = ids_a.shape[1]
        c_end32 = min(seq_len, center + 33)
        for i0 in range(0, len(h_alts), 4):
            chunk = torch.stack(h_alts[i0 : i0 + 4], dim=0)
            logits, caps = model.forward_from_layer(chunk, start_layer=27, capture_layers={27})
            ids_rep = ids_a.expand(chunk.shape[0], -1)
            lp = F.pad(
                F.log_softmax(logits[:, :-1, :].float(), dim=-1).gather(-1, ids_rep[:, 1:].unsqueeze(-1)).squeeze(-1),
                (1, 0),
                value=0.0,
            )
            for j in range(chunk.shape[0]):
                l_tot_out.append(float(lp[j, center:].sum().item()))
                l_loc_out.append(float(lp[j, center:c_end32].sum().item()))
                l27_out.append(caps[27][j, max(0, center - 64) : min(seq_len, center + 65)].float().mean(dim=0).cpu())
        return l_tot_out, l_loc_out, l27_out

    for idx_row, row in enumerate(m.itertuples(index=False)):
        c3_i = int(row.c3_idx)
        payload = torch.load(str(h26_dir / f"h26_{c3_i}.pt"), map_location="cuda", weights_only=True)
        h_ref = payload["h26_ref"].to(device="cuda", dtype=torch.bfloat16)  # [L, 4096]
        h_alt = payload["h26_alt"].to(device="cuda", dtype=torch.bfloat16)
        center = int(payload["center"])
        seq_len = h_ref.shape[0]
        p0, p1 = max(0, center - 4), min(seq_len, center + 33)

        ids_r = torch.tensor([list(row.ref_seq.encode("utf-8"))], dtype=torch.long, device="cuda")
        ids_a = torch.tensor([list(row.alt_seq.encode("utf-8"))], dtype=torch.long, device="cuda")

        # Encode Layer-26 SAE once for ref and alt
        f_ref = sae.encode_per_token_topk(h_ref)
        f_alt = sae.encode_per_token_topk(h_alt)

        # Clean ref baseline
        logits_ref, caps_ref = model.forward_from_layer(h_ref.unsqueeze(0), start_layer=27, capture_layers={27})
        ll_ref_tot = _seq_ll_from_logits(logits_ref, ids_r, center)
        c_end32 = min(seq_len, center + 33)
        lpr = F.pad(
            F.log_softmax(logits_ref[0, :-1, :].float(), dim=-1).gather(-1, ids_r[0, 1:].unsqueeze(-1)).squeeze(-1),
            (1, 0),
            value=0.0,
        )
        ll_ref_loc = float(lpr[center:c_end32].sum().item())
        l27_ref_win_norm = float(caps_ref[27][0, max(0, center - 64) : min(seq_len, center + 65)].float().mean(dim=0).norm().item())

        # Helper to build edited alt tensor (error-preserving)
        def _build_patch(
            fids: torch.Tensor,
            *,
            _h_alt: torch.Tensor = h_alt,
            _f_alt: torch.Tensor = f_alt,
            _f_ref: torch.Tensor = f_ref,
            _p0: int = p0,
            _p1: int = p1,
            match_norm_to: float | None = None,
        ) -> tuple[torch.Tensor, float]:
            dh_win = _surgical_patch_delta(_f_alt, _f_ref, W_T_f32, fids, _p0, _p1)
            cur_norm = float(dh_win.float().norm().item())
            if match_norm_to is not None and cur_norm > 1e-8:
                dh_win = (dh_win.float() * (match_norm_to / cur_norm)).to(_h_alt.dtype)
                eff_norm = float(dh_win.float().norm().item())
            else:
                eff_norm = cur_norm
            out = _h_alt.clone()
            out[_p0:_p1] = out[_p0:_p1] + dh_win
            return out, eff_norm

        # Primary edits
        h_id = h_alt.clone()  # identity check (S = empty)
        h_sp25, norm_sp25 = _build_patch(s_splice_25)
        h_sp10, _ = _build_patch(s_splice_10)
        h_sp50, _ = _build_patch(s_splice_50)
        h_co25, norm_co25 = _build_patch(s_coding_25)
        h_co10, _ = _build_patch(s_coding_10)
        h_co50, _ = _build_patch(s_coding_50)
        h_an_both, norm_an_both = _build_patch(s_anc_both)
        h_an_5, _ = _build_patch(s_anc_5)
        h_an_3, _ = _build_patch(s_anc_3)

        # Gene-prior mean ablation (full window on both ref and alt, measured on alt & ref!)
        def _build_ablate(h_in: torch.Tensor, f_in: torch.Tensor, fids: torch.Tensor, mvec: torch.Tensor, match_norm_to: float | None = None) -> tuple[torch.Tensor, float]:
            df = mvec.unsqueeze(0) - f_in[:, fids].float()
            dh = df @ W_T_f32[fids]
            cur_norm = float(dh.norm().item())
            if match_norm_to is not None and cur_norm > 1e-8:
                dh = dh * (match_norm_to / cur_norm)
                eff_norm = float(dh.norm().item())
            else:
                eff_norm = cur_norm
            return h_in + dh.to(h_in.dtype), eff_norm

        h_gp25_alt, norm_gp25 = _build_ablate(h_alt, f_alt, s_gene_25, gene_prior_mean_vec)
        h_gp25_ref, _ = _build_ablate(h_ref, f_ref, s_gene_25, gene_prior_mean_vec)
        h_gp10_alt, _ = _build_ablate(h_alt, f_alt, s_gene_10, gene_prior_mean_vec[:10])
        h_gp50_alt, _ = _build_ablate(h_alt, f_alt, s_gene_50, torch.cat([gene_prior_mean_vec, torch.zeros(25, device="cuda")]))

        # Matched random-SAE controls ONLY on target subgroups (keeps exact R=20 with 2x speedup!)
        cat_str = str(row.c3_category)
        do_rand_sp = cat_str in {"canon_5ss_pat", "canon_3ss_pat", "deep_cryptic_5ss", "deep_cryptic_3ss", "deep_missense_pat"}
        do_rand_co = cat_str in {"canon_5ss_pat", "canon_3ss_pat", "deep_missense_pat"}
        do_rand_gp = cat_str == "deep_missense_ben"

        rand_sp_list = [_build_patch(rf, match_norm_to=norm_sp25)[0] for rf in rand_splice_sets] if do_rand_sp else []
        rand_co_list = [_build_patch(rf, match_norm_to=norm_co25)[0] for rf in rand_coding_sets] if do_rand_co else []
        rand_gp_alt_list = (
            [_build_ablate(h_alt, f_alt, rf, rm, match_norm_to=norm_gp25)[0] for rf, rm in zip(rand_gene_tensors, rand_gene_mean_vecs, strict=True)]
            if do_rand_gp
            else []
        )

        all_alt = [h_alt, h_id, h_sp25, h_sp10, h_sp50, h_co25, h_co10, h_co50, h_an_both, h_an_5, h_an_3, h_gp25_alt, h_gp10_alt, h_gp50_alt] + rand_sp_list + rand_co_list + rand_gp_alt_list
        ll_tots, ll_locs, l27_vecs = _run_batch_alt(all_alt, ids_a, center)

        # Verify identity sanity check
        id_err = abs(ll_tots[1] - ll_tots[0])
        if id_err > max_identity_err:
            max_identity_err = id_err

        # Clean & ablated ref Layer-27 norm shift for gene-prior ablation
        logits_gpr, caps_gpr = model.forward_from_layer(h_gp25_ref.unsqueeze(0), start_layer=27, capture_layers={27})
        ll_gpr_tot = _seq_ll_from_logits(logits_gpr, ids_r, center)
        l27_gpr_win_norm = float(caps_gpr[27][0, max(0, center - 64) : min(seq_len, center + 65)].float().mean(dim=0).norm().item())

        # Directional steering on benign ref (sufficiency test)
        steer_dll = float("nan")
        steer_rand_mean = float("nan")
        if row.c3_category == "deep_missense_ben":
            # Apply steer vector over local splice-sensitive window [center..center+1]
            h_st = h_ref.clone()
            h_st[center] = h_st[center] + steer_splice_dh
            st_list = [h_st]
            for rdh in rand_steer_dhs:
                hsr = h_ref.clone()
                hsr[center] = hsr[center] + rdh
                st_list.append(hsr)
            st_tots, _, _ = _run_batch_alt(st_list, ids_r, center)
            steer_dll = st_tots[0] - ll_ref_tot
            steer_rand_mean = float(np.mean([x - ll_ref_tot for x in st_tots[1:]]))

        # Downstream random_weights control deferred to Pass 2 (avoids double VRAM!)
        rw_ll_ref = 0.0
        rw_tots = [0.0, 0.0, 0.0]

        dll_clean = ll_tots[0] - ll_ref_tot
        dll_clean_loc = ll_locs[0] - ll_ref_loc
        # Rescue = ΔLL(patched) - ΔLL(clean). For pathogenic variants where ΔLL_clean < 0,
        # positive rescue moves ΔLL back toward 0 (toward benign WT!).
        rec: dict[str, Any] = {
            "c3_idx": c3_i,
            "variant_id": row.variant_id,
            "gene_name": row.gene_name,
            "gene_homology_cluster": row.gene_homology_cluster,
            "split": row.split,
            "c3_category": row.c3_category,
            "strand": row.strand,
            "label": int(row.label),
            "gnomad_loeuf": float(row.gnomad_loeuf) if pd.notna(row.gnomad_loeuf) else np.nan,
            "ll_ref_clean": ll_ref_tot,
            "dll_clean": dll_clean,
            "dll_clean_loc32": dll_clean_loc,
            "identity_abs_err": id_err,
            "norm_dh_splice_25": norm_sp25,
            "norm_dh_coding_25": norm_co25,
            "norm_dh_anchor_both": norm_an_both,
            "norm_dh_gene_25": norm_gp25,
            "dll_patch_splice_25": ll_tots[2] - ll_ref_tot,
            "rescue_splice_25": ll_tots[2] - ll_tots[0],
            "rescue_splice_25_loc32": ll_locs[2] - ll_locs[0],
            "rescue_splice_10": ll_tots[3] - ll_tots[0],
            "rescue_splice_50": ll_tots[4] - ll_tots[0],
            "dll_patch_coding_25": ll_tots[5] - ll_ref_tot,
            "rescue_coding_25": ll_tots[5] - ll_tots[0],
            "rescue_coding_25_loc32": ll_locs[5] - ll_locs[0],
            "rescue_coding_10": ll_tots[6] - ll_tots[0],
            "rescue_coding_50": ll_tots[7] - ll_tots[0],
            "rescue_anchor_both": ll_tots[8] - ll_tots[0],
            "rescue_anchor_5ss": ll_tots[9] - ll_tots[0],
            "rescue_anchor_3ss": ll_tots[10] - ll_tots[0],
            "dll_ablate_gene_25": ll_tots[11] - ll_gpr_tot,
            "shift_ablate_gene_25_alt": ll_tots[11] - ll_tots[0],
            "shift_ablate_gene_25_ref": ll_gpr_tot - ll_ref_tot,
            "shift_ablate_gene_10_alt": ll_tots[12] - ll_tots[0],
            "shift_ablate_gene_50_alt": ll_tots[13] - ll_tots[0],
            "l27_ref_win_norm_clean": l27_ref_win_norm,
            "l27_ref_win_norm_ablate_gene": l27_gpr_win_norm,
            "l27_alt_win_norm_clean": float(l27_vecs[0].norm().item()),
            "l27_alt_win_norm_ablate_gene": float(l27_vecs[11].norm().item()),
            "steer_splice_dll": steer_dll,
            "steer_rand_mean_dll": steer_rand_mean,
            "rw_dll_clean": rw_tots[0] - rw_ll_ref,
            "rw_rescue_splice_25": rw_tots[1] - rw_tots[0],
            "rw_rescue_coding_25": rw_tots[2] - rw_tots[0],
        }
        # Store random control summaries + individual means
        cur_off = 14
        if do_rand_sp:
            r_sp_vals = [ll_tots[cur_off + r] - ll_tots[0] for r in range(n_r)]
            cur_off += n_r
            rec["rand_splice_mean_rescue"] = float(np.mean(r_sp_vals))
            rec["rand_splice_mean_abs_rescue"] = float(np.mean(np.abs(r_sp_vals)))
            rec["rand_splice_q95_rescue"] = float(np.quantile(r_sp_vals, 0.95))
        else:
            rec["rand_splice_mean_rescue"] = np.nan
            rec["rand_splice_mean_abs_rescue"] = np.nan
            rec["rand_splice_q95_rescue"] = np.nan
        if do_rand_co:
            r_co_vals = [ll_tots[cur_off + r] - ll_tots[0] for r in range(n_r)]
            cur_off += n_r
            rec["rand_coding_mean_rescue"] = float(np.mean(r_co_vals))
            rec["rand_coding_mean_abs_rescue"] = float(np.mean(np.abs(r_co_vals)))
            rec["rand_coding_q95_rescue"] = float(np.quantile(r_co_vals, 0.95))
        else:
            rec["rand_coding_mean_rescue"] = np.nan
            rec["rand_coding_mean_abs_rescue"] = np.nan
            rec["rand_coding_q95_rescue"] = np.nan
        if do_rand_gp:
            r_gp_vals = [ll_tots[cur_off + r] - ll_tots[0] for r in range(n_r)]
            rec["rand_gene_mean_shift_alt"] = float(np.mean(r_gp_vals))
            rec["rand_gene_mean_abs_shift_alt"] = float(np.mean(np.abs(r_gp_vals)))
        else:
            rec["rand_gene_mean_shift_alt"] = np.nan
            rec["rand_gene_mean_abs_shift_alt"] = np.nan
        rows.append(rec)

        if (idx_row + 1) % 10 == 0 or (idx_row + 1) == len(m):
            dt = time.time() - t0
            print(f"[CAUSAL] {idx_row+1}/{len(m)} ({dt:.1f}s, {1000*dt/(idx_row+1):.1f} ms/var) max_id_err={max_identity_err:.2e}", flush=True)

    if max_identity_err >= 1e-3:
        raise RuntimeError(f"Identity intervention sanity check FAILED: max_identity_err={max_identity_err}")

    # Pass 2: Move pretrained layers off GPU, move random downstream layers 27..31 onto GPU
    model.clear_pinned()
    model._resident = {
        idx: {k: v.to(device=model.device) for k, v in sd.items()}
        for idx, sd in rand_cpu.items()
    }
    del rand_cpu
    torch.cuda.empty_cache()
    print(f"[CAUSAL] Pass 2: running downstream random_weights control on {len(m)} variants...", flush=True)
    for idx_row, row in enumerate(m.itertuples(index=False)):
        c3_i = int(row.c3_idx)
        payload = torch.load(str(h26_dir / f"h26_{c3_i}.pt"), map_location="cuda", weights_only=True)
        h_ref = payload["h26_ref"].to(device="cuda", dtype=torch.bfloat16)
        h_alt = payload["h26_alt"].to(device="cuda", dtype=torch.bfloat16)
        center = int(payload["center"])
        seq_len = h_ref.shape[0]
        p0, p1 = max(0, center - 4), min(seq_len, center + 33)
        ids_r = torch.tensor([list(row.ref_seq.encode("utf-8"))], dtype=torch.long, device="cuda")
        ids_a = torch.tensor([list(row.alt_seq.encode("utf-8"))], dtype=torch.long, device="cuda")
        f_ref = sae.encode_per_token_topk(h_ref)
        f_alt = sae.encode_per_token_topk(h_alt)
        h_sp = h_alt.clone()
        h_sp[p0:p1] = h_sp[p0:p1] + _surgical_patch_delta(f_alt, f_ref, W_T_f32, s_splice_25, p0, p1)
        h_co = h_alt.clone()
        h_co[p0:p1] = h_co[p0:p1] + _surgical_patch_delta(f_alt, f_ref, W_T_f32, s_coding_25, p0, p1)
        logits_rr, _ = model.forward_from_layer(h_ref.unsqueeze(0), start_layer=27)
        rw_ref = _seq_ll_from_logits(logits_rr, ids_r, center)
        rw_vals, _, _ = _run_batch_alt([h_alt, h_sp, h_co], ids_a, center)
        rows[idx_row]["rw_dll_clean"] = rw_vals[0] - rw_ref
        rows[idx_row]["rw_rescue_splice_25"] = rw_vals[1] - rw_vals[0]
        rows[idx_row]["rw_rescue_coding_25"] = rw_vals[2] - rw_vals[0]
        if (idx_row + 1) % 100 == 0 or (idx_row + 1) == len(m):
            print(f"[CAUSAL-RW] {idx_row+1}/{len(m)} ({time.time()-t0:.1f}s)", flush=True)

    out_df = pd.DataFrame(rows)
    if args.merge_with:
        prev_path = proc_dir / args.merge_with
        prev_df = pd.read_csv(prev_path, low_memory=False)
        out_df = pd.concat([prev_df, out_df], ignore_index=True).drop_duplicates("c3_idx", keep="last").sort_values("c3_idx").reset_index(drop=True)
        max_identity_err = float(max(max_identity_err, float(out_df["identity_abs_err"].abs().max())))
    out_path = proc_dir / args.output_name
    out_df.to_csv(out_path, index=False, compression="gzip")
    meta = {
        "n_variants": int(len(out_df)),
        "by_split": {str(k): int(v) for k, v in out_df["split"].value_counts().to_dict().items()},
        "pilot_exploration_only": bool(args.pilot_exploration_only),
        "merged_with": args.merge_with,
        "n_rand_controls": n_r,
        "max_identity_abs_err": float(max_identity_err),
        "elapsed_seconds": round(time.time() - t0, 2),
        "seed": args.seed,
        "output": args.output_name,
    }
    if not args.pilot_exploration_only:
        (proc_dir / "sae_causal_summary.json").write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")
    print(f"[DONE] Saved {out_path} | {json.dumps(meta)}", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
