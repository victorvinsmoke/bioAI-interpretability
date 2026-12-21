#!/usr/bin/env python3
"""Convert `evo2_7b_262k.pt` layer-by-layer (zero OOM) and run the mandatory calibration gate.

Steps:
  1. Convert official Arc Institute `evo2_7b_262k.pt` using mmap streaming into compact
     per-layer safetensors under `data/cache/campaign03/evo2_7b_262k_layers/` (<2 GB RAM).
  2. Verify `hg38.2bit` reference bases against ALL 34,636 ClinVar variants in
     `data/processed/campaign02/clinvar_c2_features.csv.gz` (hard gate: >= 99.5% exact match).
  3. Run mandatory Goodfire Layer-26 SAE calibration gate on:
       (a) Exact 1 kb chr17 calibration sequence from ArcInstitute/evo2 notebook.
       (b) 20 real GRCh38 multi-exon sense-oriented exploration gene windows (1024 bp).
     Record reconstruction R^2, cosine similarity, and biological anchor enrichment for
     f/25666 (exon end / 5' donor), f/1050 (exon start / 3' acceptor), f/15680 (ORF/CDS),
     and f/28339 (intron). Also verify saved Wqkv ordering matches calibration best.
  4. Benchmark RTX 5070 throughput for Evo 2 1B-Base and streaming Evo 2 7B 262k at
     L=1024 (batch=16) and L=2048 (batch=8).
"""

from __future__ import annotations

import gzip
import io
import json
import re
import sys
import time
from collections import defaultdict
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch
from safetensors.torch import save_file

SCRIPT_DIR = Path(__file__).resolve().parent
REPO_ROOT = SCRIPT_DIR.parents[1]
sys.path.insert(0, str(SCRIPT_DIR))

from evo2_streaming import Evo2Streaming7B, load_goodfire_sae, token_ids_from_dna  # noqa: E402
from twobit_reader import TwoBitReader, revcomp  # noqa: E402

# Exact 1 kb chr17 human sequence from ArcInstitute/evo2 notebooks/sparse_autoencoder/sparse_autoencoder.ipynb
ARC_CHR17_CAL_SEQ = (
    "TCTGAAAGGACAGTTTTATTGTAGGTACACATGGCTGCCATTTCAAATGTAACTCACAGCTTGTCCATCAGTCCTTGGAGGTCTTTCTATGAAAGGAGCTTGGTGGCGTCCAAACACCACCCAATGTCCACTTAGAAGTAAGCACCGTGTCTGCCCTGAGCTGACTCCTTTTCCAAGGAAGGGGTTGGATCGCTGAGTGTTTTTCCAGGTGTCTACTTGTTGTTAATTAATAGCAATGACAAAGCAGAAGGTTCATGCGTAGCTCGGCTTTCTGGTATTTGCTGCCCGTTGACCAATGGAAGATAAACCTTTGCCTCAGGTGGCACCACTAGCTGGTTAAGAGGCACTTTGTCCTTTCACCCAGGAGCAAACGCACATCACCTGTGTCCTCATCTGATGGCCCTGGTGTGGGGCACAGTCGTGTTGGCAGGGAGGGAGGTGGGGTTGGTCCCCTTTGTGGGTTTGTTGCGAGGCCGTGTTCCAGCTGTTTCCACAGGGAGCGATTTTCAGCTCCACAGGACACTGCTCCCCAGTTCCTCCTGAGAACAAAAGGGGGCGCTGGGGAGAGGCCACCGTTCTGAGGGCTCACTGTATGTGTTCCAGAATCTCCCCTGCAGACCCCCACTGAGGACGGATCTGAGGAACCGGGCTCTGAAACCTCTGATGCTAAGAGCACTCCAACAGCGGAAGGTGGGCCCCCCTTCAGACGCCCCCTCCATGCCTCCAGCCTGTGCTTAGCCGTGCTTTGAGCCTCCCTCCTGGCTGCATCTGCTGCTCCCCCTGGCTGAGAGATGTGCTCACTCCTTCGGTGCTTTGCAGGACAGCGTGGTGGGAGCTGAGCCTTGCGTCGATGCCTTGCTTGCTGGTGCTGAGTGTGGGCACCTTCATCCCGTGTGTGCTCTGGAGGCAGCCACCCTTGGACAGTCCCGCGCACAGCTCCACAAAGCCCCGCTCCATACGATTGTCCTCCCACACCCCCTTCAAAAGCCCCCTCCTCTCT"
)

EVO2_7B_262K_CFG: dict[str, Any] = {
    "hidden_size": 4096,
    "num_filters": 4096,
    "num_layers": 32,
    "inner_mlp_size": 11008,
    "num_attention_heads": 32,
    "attn_layer_idxs": [3, 10, 17, 24, 31],
    "hcs_layer_idxs": [0, 4, 7, 11, 14, 18, 21, 25, 28],
    "hcm_layer_idxs": [1, 5, 8, 12, 15, 19, 22, 26, 29],
    "hcl_layer_idxs": [2, 6, 9, 13, 16, 20, 23, 27, 30],
    "hcs_filter_groups": 256,
    "hcm_filter_groups": 256,
    "hcl_filter_groups": 4096,
    "hcs_filter_length": 7,
    "hcm_filter_length": 128,
    "short_filter_length": 3,
    "state_size": 16,
    "rotary_emb_base": 10000.0,
    "rotary_emb_scaling_factor": 32.0,
    "use_interpolated_rotary_pos_emb": True,
    "evo2_style_activations": True,
    "tie_word_embeddings": True,
    "eps": 1e-6,
    "vocab_size": 512,
    "max_position_embeddings": 262144,
}

ANCHOR_FEATURES = {
    "f25666_exon_end_5ss": 25666,
    "f1050_exon_start_3ss": 1050,
    "f15680_orf_cds": 15680,
    "f28339_intron": 28339,
}


def _group_qkv_rows(w: torch.Tensor, num_heads: int, head_dim: int) -> torch.Tensor:
    """Savanna head-interleaved [H, 3, D] -> grouped [Q; K; V]."""
    hidden = w.shape[1]
    t = w.t().reshape(hidden, num_heads, 3, head_dim)
    q, k, v = t.unbind(dim=2)
    return torch.cat([q.reshape(hidden, -1), k.reshape(hidden, -1), v.reshape(hidden, -1)], dim=-1).t().contiguous()


def _group_qkv_bias(b: torch.Tensor, num_heads: int, head_dim: int) -> torch.Tensor:
    t = b.reshape(num_heads, 3, head_dim)
    q, k, v = t.unbind(dim=1)
    return torch.cat([q.reshape(-1), k.reshape(-1), v.reshape(-1)], dim=0).contiguous()


def convert_vortex_7b_per_layer(
    vortex_pt: Path,
    out_dir: Path,
    *,
    wqkv_order: str = "savanna",
    force: bool = False,
) -> dict[str, Any]:
    """Stream-convert vortex evo2_7b_262k.pt into per-layer safetensors with <2 GB RAM."""
    marker = out_dir / "conversion_meta.json"
    if marker.is_file() and not force:
        meta = json.loads(marker.read_text(encoding="utf-8"))
        if meta.get("wqkv_order") == wqkv_order and (out_dir / "layer_31.safetensors").is_file():
            print(f"[SKIP] Per-layer safetensors already ready ({wqkv_order}) in {out_dir}", flush=True)
            return meta

    out_dir.mkdir(parents=True, exist_ok=True)
    try:
        torch.serialization.add_safe_globals([io.BytesIO])
    except Exception:
        pass
    try:
        from transformer_engine.common.recipe import DelayedScaling, Format
        torch.serialization.add_safe_globals([DelayedScaling, Format])
    except Exception:
        pass

    print(f"[CONVERT] mmap loading {vortex_pt} (wqkv_order={wqkv_order})...", flush=True)
    t0 = time.time()
    sd = torch.load(str(vortex_pt), map_location="cpu", mmap=True, weights_only=True)
    print(f"[CONVERT] {len(sd)} vortex keys discovered in {time.time() - t0:.1f}s", flush=True)

    cfg = EVO2_7B_262K_CFG
    heads = cfg["num_attention_heads"]
    head_dim = cfg["hidden_size"] // heads
    attn_set = set(cfg["attn_layer_idxs"])
    hcs_set = set(cfg["hcs_layer_idxs"])
    hcm_set = set(cfg["hcm_layer_idxs"])
    consumed: set[str] = set()

    def take(key: str) -> torch.Tensor:
        if key not in sd:
            raise KeyError(f"Missing vortex key: {key}")
        consumed.add(key)
        return sd[key]

    # Embedding / unembed check
    emb = take("embedding_layer.weight").to(torch.bfloat16).contiguous()
    embed_out: dict[str, torch.Tensor] = {"model.embed_tokens.weight": emb}
    tied = True
    if "unembed.weight" in sd:
        unemb_raw = take("unembed.weight")
        if unemb_raw.shape != emb.shape or not torch.equal(
            unemb_raw.to(torch.float32), sd["embedding_layer.weight"].to(torch.float32)
        ):
            tied = False
            embed_out["lm_head.weight"] = unemb_raw.to(torch.bfloat16).contiguous()
            print("[CONVERT] WARNING: unembed.weight differs from embedding_layer.weight -> saving separately", flush=True)
    save_file(embed_out, str(out_dir / "embed.safetensors"))
    del embed_out

    # Per-layer conversion
    counts = {"attn": 0, "s": 0, "m": 0, "l": 0}
    has_saved_inv_freq = False
    for i in range(cfg["num_layers"]):
        src = f"blocks.{i}"
        layer_out: dict[str, torch.Tensor] = {
            "mixer_norm.weight": take(f"{src}.pre_norm.scale").to(torch.bfloat16).contiguous(),
            "mlp_norm.weight": take(f"{src}.post_norm.scale").to(torch.bfloat16).contiguous(),
            "mlp.gate_proj.weight": take(f"{src}.mlp.l1.weight").to(torch.bfloat16).contiguous(),
            "mlp.up_proj.weight": take(f"{src}.mlp.l2.weight").to(torch.bfloat16).contiguous(),
            "mlp.down_proj.weight": take(f"{src}.mlp.l3.weight").to(torch.bfloat16).contiguous(),
        }
        if i in attn_set:
            counts["attn"] += 1
            w = take(f"{src}.inner_mha_cls.Wqkv.weight")
            if wqkv_order == "savanna":
                w = _group_qkv_rows(w, heads, head_dim)
            layer_out["mixer.qkv_proj.weight"] = w.to(torch.bfloat16).contiguous()
            bkey = f"{src}.inner_mha_cls.Wqkv.bias"
            if bkey in sd:
                b = take(bkey)
                if wqkv_order == "savanna":
                    b = _group_qkv_bias(b, heads, head_dim)
                layer_out["mixer.qkv_proj.bias"] = b.to(torch.bfloat16).contiguous()
            layer_out["mixer.out_proj.weight"] = take(f"{src}.inner_mha_cls.out_proj.weight").to(torch.bfloat16).contiguous()
            obkey = f"{src}.inner_mha_cls.out_proj.bias"
            if obkey in sd:
                layer_out["mixer.out_proj.bias"] = take(obkey).to(torch.bfloat16).contiguous()
            inv_key = f"{src}.inner_mha_cls.rotary_emb.inv_freq"
            if inv_key in sd:
                has_saved_inv_freq = True
                layer_out["mixer.rotary.inv_freq"] = take(inv_key).to(torch.float32).contiguous()
            else:
                inv = 1.0 / (cfg["rotary_emb_base"] ** (torch.arange(0, head_dim, 2, dtype=torch.float32) / head_dim))
                inv = inv / float(cfg["rotary_emb_scaling_factor"])
                layer_out["mixer.rotary.inv_freq"] = inv.contiguous()
        else:
            ftype = "s" if i in hcs_set else ("m" if i in hcm_set else "l")
            counts[ftype] += 1
            layer_out["mixer.in_proj.weight"] = take(f"{src}.projections.weight").to(torch.bfloat16).contiguous()
            pkey = f"{src}.projections.bias"
            if pkey in sd:
                layer_out["mixer.in_proj.bias"] = take(pkey).to(torch.bfloat16).contiguous()
            layer_out["mixer.short_conv_weight"] = take(f"{src}.filter.short_filter_weight").to(torch.bfloat16).contiguous()
            skey = f"{src}.filter.short_filter_bias"
            if skey in sd:
                layer_out["mixer.short_conv_bias"] = take(skey).to(torch.bfloat16).contiguous()
            if ftype in ("s", "m"):
                layer_out["mixer.long_filter"] = take(f"{src}.filter.h").to(torch.bfloat16).contiguous()
            else:
                layer_out["mixer.log_poles"] = take(f"{src}.filter.log_poles").to(torch.float32).contiguous()
                layer_out["mixer.residues"] = take(f"{src}.filter.residues").to(torch.float32).contiguous()
                tkey = f"{src}.mixer.mixer.filter.t"
                if tkey in sd:
                    consumed.add(tkey)
            if f"{src}.filter.D" in sd:
                layer_out["mixer.D"] = take(f"{src}.filter.D").to(torch.bfloat16).contiguous()
            layer_out["mixer.out_proj.weight"] = take(f"{src}.out_filter_dense.weight").to(torch.bfloat16).contiguous()
            if f"{src}.out_filter_dense.bias" in sd:
                layer_out["mixer.out_proj.bias"] = take(f"{src}.out_filter_dense.bias").to(torch.bfloat16).contiguous()

        save_file(layer_out, str(out_dir / f"layer_{i:02d}.safetensors"))
        del layer_out

    norm_w = take("norm.scale").to(torch.bfloat16).contiguous()
    save_file({"model.final_norm.weight": norm_w}, str(out_dir / "final_norm.safetensors"))

    leftover = sorted(k for k in sd.keys() if k not in consumed and not k.endswith("._extra_state"))
    if leftover:
        raise RuntimeError(f"{len(leftover)} unconsumed vortex keys! Examples: {leftover[:10]}")

    (out_dir / "config.json").write_text(json.dumps(cfg, indent=2) + "\n", encoding="utf-8")
    meta = {
        "source_checkpoint": str(vortex_pt.name),
        "wqkv_order": wqkv_order,
        "tied_embeddings": tied,
        "has_saved_inv_freq": has_saved_inv_freq,
        "layer_counts": counts,
        "leftover_keys": 0,
        "convert_seconds": round(time.time() - t0, 2),
    }
    marker.write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")
    print(f"[CONVERT] Done in {meta['convert_seconds']}s: {meta}", flush=True)
    return meta


def verify_hg38_clinvar_ref_bases(twobit_path: Path, clinvar_csv: Path) -> dict[str, Any]:
    """Verify hg38.2bit matches ref_nt across ALL 34,636 ClinVar variants."""
    df = pd.read_csv(clinvar_csv, usecols=["chrom", "genomic_pos", "ref_nt", "split"], low_memory=False)
    n_total = len(df)
    n_match = 0
    n_missing_chr = 0
    mismatches: list[dict[str, Any]] = []
    with TwoBitReader(twobit_path) as tb:
        avail = set(tb.chroms)
        for row in df.itertuples(index=False):
            chrom = str(row.chrom)
            if not chrom.startswith("chr"):
                chrom = "chr" + chrom
            if chrom not in avail:
                n_missing_chr += 1
                continue
            pos0 = int(row.genomic_pos) - 1
            base = tb.fetch(chrom, pos0, pos0 + 1)
            if base == str(row.ref_nt).upper():
                n_match += 1
            elif len(mismatches) < 10:
                mismatches.append({"chrom": chrom, "pos1": int(row.genomic_pos), "vcf_ref": str(row.ref_nt), "hg38": base})
    frac = n_match / max(1, n_total)
    res = {
        "n_total": int(n_total),
        "n_match": int(n_match),
        "n_missing_chr": int(n_missing_chr),
        "match_fraction": round(frac, 6),
        "sample_mismatches": mismatches,
    }
    print(f"[HG38] Reference base match: {n_match}/{n_total} ({frac * 100:.4f}%)", flush=True)
    if frac < 0.995:
        raise RuntimeError(f"hg38.2bit ref-base match {frac:.4f} < 0.995! Sample mismatches: {mismatches[:5]}")
    return res


def extract_exploration_exon_windows(
    twobit_path: Path,
    gtf_gz: Path,
    clinvar_csv: Path,
    *,
    n_windows: int = 20,
    window_len: int = 1024,
) -> list[dict[str, Any]]:
    """Build 20 real GRCh38 sense-strand exploration exon/intron boundary windows."""
    df = pd.read_csv(clinvar_csv, usecols=["gene_name", "split", "strand", "chrom"], low_memory=False)
    exp_genes = set(df.loc[df["split"] == "exploration", "gene_name"].dropna().unique())
    gene_re = re.compile(r'gene_name "([^"]+)"')
    tx_re = re.compile(r'transcript_id "([^"]+)"')

    # Collect MANE_Select/canonical internal exons for exploration genes
    exons_by_tx: dict[tuple[str, str, str, str], list[tuple[int, int]]] = defaultdict(list)
    tx_rank: dict[str, int] = {}
    with gzip.open(gtf_gz, "rt", encoding="utf-8", errors="ignore") as fh:
        for line in fh:
            if line.startswith("#"):
                continue
            parts = line.split("\t")
            if len(parts) < 9 or parts[2] != "exon":
                continue
            gm = gene_re.search(parts[8])
            if not gm:
                continue
            g = gm.group(1)
            if g not in exp_genes:
                continue
            tm = tx_re.search(parts[8])
            if not tm:
                continue
            tid = tm.group(1)
            if "MANE_Select" not in parts[8] and "Ensembl_canonical" not in parts[8]:
                continue
            rank = 2 if "MANE_Select" in parts[8] else 1
            if rank > tx_rank.get(g, 0):
                tx_rank[g] = rank
            exons_by_tx[(g, tid, parts[0], parts[6])].append((int(parts[3]) - 1, int(parts[4])))

    # Pick one clean internal exon per gene (length 80..260 bp) so both 3' acceptor and 5' donor sit inside 1024 bp!
    candidates: list[dict[str, Any]] = []
    seen_genes: set[str] = set()
    for (g, tid, chrom, strand), ex_list in sorted(exons_by_tx.items()):
        if g in seen_genes or len(ex_list) < 4:
            continue
        ex_list = sorted(ex_list)
        # Pick middle internal exon
        mid = ex_list[len(ex_list) // 2]
        ex_s, ex_e = mid
        ex_len = ex_e - ex_s
        if 80 <= ex_len <= 260:
            # Ensure flanking introns are reasonably wide (not colliding with neighbors)
            prev_e = ex_list[len(ex_list) // 2 - 1][1]
            next_s = ex_list[len(ex_list) // 2 + 1][0]
            if (ex_s - prev_e) >= 250 and (next_s - ex_e) >= 250:
                candidates.append({
                    "gene_name": g,
                    "transcript_id": tid,
                    "chrom": chrom,
                    "strand": strand,
                    "exon_start0": ex_s,
                    "exon_end0": ex_e,
                    "exon_len": ex_len,
                })
                seen_genes.add(g)

    # Spread across + and - strand genes
    plus = [c for c in candidates if c["strand"] == "+"][: n_windows // 2]
    minus = [c for c in candidates if c["strand"] == "-"][: n_windows - len(plus)]
    chosen = plus + minus
    if len(chosen) < n_windows:
        chosen = candidates[:n_windows]

    windows: list[dict[str, Any]] = []
    with TwoBitReader(twobit_path) as tb:
        for c in chosen:
            center0 = (c["exon_start0"] + c["exon_end0"]) // 2
            w_start0 = center0 - window_len // 2
            w_end0 = w_start0 + window_len
            raw_seq = tb.fetch(c["chrom"], w_start0, w_end0)
            if "N" in raw_seq:
                continue
            if c["strand"] == "+":
                seq = raw_seq
                local_s = c["exon_start0"] - w_start0  # first base of exon (3' acceptor boundary)
                local_e = c["exon_end0"] - 1 - w_start0  # last base of exon (5' donor boundary)
            else:
                seq = revcomp(raw_seq)
                local_s = (w_end0 - 1) - (c["exon_end0"] - 1)
                local_e = (w_end0 - 1) - c["exon_start0"]
            assert 100 <= local_s < local_e <= window_len - 100
            windows.append({
                **c,
                "seq": seq,
                "local_exon_start": int(local_s),
                "local_exon_end": int(local_e),
            })
    print(f"[CAL] Built {len(windows)} real GRCh38 exploration exon/intron windows (+={sum(w['strand']=='+' for w in windows)}, -={sum(w['strand']=='-' for w in windows)})", flush=True)
    return windows


def _auc_binary(pos: np.ndarray, neg: np.ndarray) -> float:
    from scipy.stats import rankdata
    s = np.concatenate([pos, neg])
    if len(pos) == 0 or len(neg) == 0:
        return float("nan")
    ranks = rankdata(s)
    r_pos = ranks[: len(pos)].sum()
    n1, n0 = len(pos), len(neg)
    return float((r_pos - n1 * (n1 + 1) / 2.0) / (n1 * n0))


@torch.inference_mode()
def run_calibration_gate(
    layers_dir: Path,
    sae_path: Path,
    windows: list[dict[str, Any]],
) -> dict[str, Any]:
    """Verify Layer-26 SAE R^2 and published biological splice/ORF/intron anchors."""
    model = Evo2Streaming7B(layers_dir, device="cuda", dtype=torch.bfloat16)
    sae = load_goodfire_sae(sae_path, d_in=4096, expansion_factor=8, k=64, device="cuda", dtype=torch.bfloat16)

    # 1. Arc chr17 calibration sequence
    tok_chr17 = torch.tensor([token_ids_from_dna(ARC_CHR17_CAL_SEQ)], dtype=torch.long)
    _, caps_17 = model.forward_stream(tok_chr17, stop_after=26, capture_layers={26}, compute_logits=False)
    h26_17 = caps_17[26].to(torch.bfloat16)
    f_btk_17 = sae.encode_batch_topk(h26_17)
    r_btk_17 = sae.decode(f_btk_17)
    f_tok_17 = sae.encode_per_token_topk(h26_17)
    r_tok_17 = sae.decode(f_tok_17)

    def _recon_stats(h: torch.Tensor, r: torch.Tensor) -> dict[str, float]:
        hf = h.float().reshape(-1, h.shape[-1])
        rf = r.float().reshape(-1, r.shape[-1])
        var_tot = ((hf - hf.mean(dim=0, keepdim=True)) ** 2).sum().item()
        var_err = ((hf - rf) ** 2).sum().item()
        r2 = 1.0 - var_err / max(var_tot, 1e-12)
        cos = torch.nn.functional.cosine_similarity(hf, rf, dim=-1).mean().item()
        return {"r2": round(r2, 5), "cos_sim": round(cos, 5)}

    chr17_btk = _recon_stats(h26_17, r_btk_17)
    chr17_tok = _recon_stats(h26_17, r_tok_17)
    print(f"[CAL] Arc chr17 SAE recon: batch_topk={chr17_btk} | per_token={chr17_tok}", flush=True)

    # 2. 20 real GRCh38 exploration exon/intron windows (batched!)
    tok_mat = torch.tensor([token_ids_from_dna(w["seq"]) for w in windows], dtype=torch.long)
    _, caps_w = model.forward_stream(tok_mat, stop_after=26, capture_layers={26}, compute_logits=False)
    h26_w = caps_w[26].to(torch.bfloat16)
    f_tok_w = sae.encode_per_token_topk(h26_w)
    r_tok_w = sae.decode(f_tok_w)
    win_tok = _recon_stats(h26_w, r_tok_w)
    f_btk_w = sae.encode_batch_topk(h26_w)
    r_btk_w = sae.decode(f_btk_w)
    win_btk = _recon_stats(h26_w, r_btk_w)
    print(f"[CAL] GRCh38 20-exon SAE recon: batch_topk={win_btk} | per_token={win_tok}", flush=True)

    # Extract anchor feature profiles (use per-token topk for position-comparable stats)
    feats_np = {
        name: f_tok_w[:, :, fid].float().cpu().numpy()
        for name, fid in ANCHOR_FEATURES.items()
    }
    donor_peak, donor_bg = [], []
    acc_peak, acc_bg = [], []
    exon_orf, intron_orf = [], []
    exon_int, intron_int = [], []
    rel_donor_profile = np.zeros(21, dtype=np.float64)  # -10..+10 around exon_end
    rel_acc_profile = np.zeros(21, dtype=np.float64)    # -10..+10 around exon_start

    for i, w in enumerate(windows):
        ls, le = w["local_exon_start"], w["local_exon_end"]
        d_arr = feats_np["f25666_exon_end_5ss"][i]
        a_arr = feats_np["f1050_exon_start_3ss"][i]
        o_arr = feats_np["f15680_orf_cds"][i]
        in_arr = feats_np["f28339_intron"][i]

        rel_donor_profile += d_arr[le - 10 : le + 11]
        rel_acc_profile += a_arr[ls - 10 : ls + 11]

        donor_peak.append(float(np.max(d_arr[le - 1 : le + 3])))
        donor_bg.extend(np.concatenate([d_arr[ls + 15 : le - 15], d_arr[le + 20 : le + 120]]).tolist())
        acc_peak.append(float(np.max(a_arr[ls - 2 : ls + 3])))
        acc_bg.extend(np.concatenate([a_arr[ls + 15 : le - 15], a_arr[ls - 120 : ls - 20]]).tolist())

        exon_orf.extend(o_arr[ls + 5 : le - 5].tolist())
        intron_orf.extend(np.concatenate([o_arr[ls - 200 : ls - 30], o_arr[le + 30 : le + 200]]).tolist())
        exon_int.extend(in_arr[ls + 5 : le - 5].tolist())
        intron_int.extend(np.concatenate([in_arr[ls - 200 : ls - 30], in_arr[le + 30 : le + 200]]).tolist())

    rel_donor_profile /= len(windows)
    rel_acc_profile /= len(windows)

    anchors = {
        "f25666_exon_end_5ss": {
            "peak_mean": round(float(np.mean(donor_peak)), 4),
            "bg_mean": round(float(np.mean(donor_bg)), 4),
            "auroc": round(_auc_binary(np.array(donor_peak), np.array(donor_bg)), 4),
            "argmax_offset_from_exon_end": int(np.argmax(rel_donor_profile) - 10),
            "profile_m10_p10": [round(float(x), 4) for x in rel_donor_profile],
        },
        "f1050_exon_start_3ss": {
            "peak_mean": round(float(np.mean(acc_peak)), 4),
            "bg_mean": round(float(np.mean(acc_bg)), 4),
            "auroc": round(_auc_binary(np.array(acc_peak), np.array(acc_bg)), 4),
            "argmax_offset_from_exon_start": int(np.argmax(rel_acc_profile) - 10),
            "profile_m10_p10": [round(float(x), 4) for x in rel_acc_profile],
        },
        "f15680_orf_cds": {
            "exon_mean": round(float(np.mean(exon_orf)), 4),
            "intron_mean": round(float(np.mean(intron_orf)), 4),
            "exon_vs_intron_auroc": round(_auc_binary(np.array(exon_orf), np.array(intron_orf)), 4),
        },
        "f28339_intron": {
            "intron_mean": round(float(np.mean(intron_int)), 4),
            "exon_mean": round(float(np.mean(exon_int)), 4),
            "intron_vs_exon_auroc": round(_auc_binary(np.array(intron_int), np.array(exon_int)), 4),
        },
    }
    print(f"[CAL] Anchors: {json.dumps({k: {kk: vv for kk, vv in v.items() if kk != 'profile_m10_p10'} for k, v in anchors.items()}, indent=2)}", flush=True)

    # Also test exact sanity check: does any top-activating feature spike even stronger if offset differs?
    del model, sae, h26_17, h26_w, f_tok_w, f_btk_w
    torch.cuda.empty_cache()

    return {
        "arc_chr17_recon": {"batch_topk": chr17_btk, "per_token_topk": chr17_tok},
        "grch38_20exon_recon": {"batch_topk": win_btk, "per_token_topk": win_tok},
        "anchors": anchors,
        "n_windows": len(windows),
    }


@torch.inference_mode()
def benchmark_throughput(layers_dir: Path, evo1b_dir: Path) -> dict[str, Any]:
    """Measure exact RTX 5070 wall-clock ms/seq for Evo 2 1B and streaming 7B."""
    from transformers import AutoModelForCausalLM
    bench: dict[str, Any] = {}

    # Evo 2 7B streaming benchmark
    model_7b = Evo2Streaming7B(layers_dir, device="cuda", dtype=torch.bfloat16)
    for seq_len, bs in [(1024, 16), (2048, 8)]:
        ids = torch.full((bs, seq_len), 65, dtype=torch.long)
        # Warmup once
        _, _ = model_7b.forward_stream(ids[:1], stop_after=31, compute_logits=True)
        torch.cuda.synchronize()
        t0 = time.time()
        _, _ = model_7b.forward_stream(ids, stop_after=31, capture_layers={26}, compute_logits=True)
        torch.cuda.synchronize()
        dt = time.time() - t0
        bench[f"evo2_7b_L{seq_len}_B{bs}"] = {
            "batch_seconds": round(dt, 3),
            "ms_per_seq": round(1000.0 * dt / bs, 2),
            "est_min_for_3200_seqs_ref_alt": round((dt / bs) * 3200 / 60.0, 2),
            "est_min_for_1600_seqs_ref_alt": round((dt / bs) * 1600 / 60.0, 2),
        }
        print(f"[BENCH] 7B L={seq_len} B={bs}: {dt:.2f}s/batch ({1000*dt/bs:.1f} ms/seq)", flush=True)
    del model_7b
    torch.cuda.empty_cache()

    # Evo 2 1B-Base benchmark
    model_1b = AutoModelForCausalLM.from_pretrained(str(evo1b_dir), trust_remote_code=True, torch_dtype=torch.bfloat16)
    model_1b.to("cuda").eval()
    for seq_len, bs in [(1024, 16), (2048, 8)]:
        ids = torch.full((bs, seq_len), 65, dtype=torch.long, device="cuda")
        _ = model_1b(ids[:1])
        torch.cuda.synchronize()
        t0 = time.time()
        _ = model_1b(ids, output_hidden_states=True)
        torch.cuda.synchronize()
        dt = time.time() - t0
        bench[f"evo2_1b_L{seq_len}_B{bs}"] = {
            "batch_seconds": round(dt, 3),
            "ms_per_seq": round(1000.0 * dt / bs, 2),
            "est_min_for_6400_seqs_ref_alt": round((dt / bs) * 6400 / 60.0, 2),
        }
        print(f"[BENCH] 1B L={seq_len} B={bs}: {dt:.2f}s/batch ({1000*dt/bs:.1f} ms/seq)", flush=True)
    del model_1b
    torch.cuda.empty_cache()
    return bench


def main() -> int:
    import argparse
    parser = argparse.ArgumentParser(description="Convert evo2_7b_262k.pt per-layer and run calibration gate.")
    parser.add_argument("--convert-only", action="store_true", help="CPU-only per-layer safetensors conversion.")
    args = parser.parse_args()

    raw_c3 = REPO_ROOT / "data" / "raw" / "campaign03"
    vortex_pt = raw_c3 / "evo2_7b_262k" / "evo2_7b_262k.pt"
    layers_dir = REPO_ROOT / "data" / "cache" / "campaign03" / "evo2_7b_262k_layers"
    sae_path = raw_c3 / "sae" / "sae-layer26-mixed-expansion_8-k_64.pt"
    twobit_path = raw_c3 / "genome" / "hg38.2bit"
    gtf_gz = REPO_ROOT / "data" / "raw" / "gencode" / "gencode.v46.basic.annotation.gtf.gz"
    clinvar_csv = REPO_ROOT / "data" / "processed" / "campaign02" / "clinvar_c2_features.csv.gz"
    evo1b_dir = raw_c3 / "evo2_1b_base"
    out_json = REPO_ROOT / "data" / "processed" / "campaign03" / "calibration_gate.json"
    out_json.parent.mkdir(parents=True, exist_ok=True)

    # 1. Verify hg38.2bit reference bases across all 34,636 ClinVar variants
    hg38_check = verify_hg38_clinvar_ref_bases(twobit_path, clinvar_csv)

    # 2. Convert evo2_7b_262k.pt per layer (Savanna head-interleaved Wqkv default)
    conv_meta = convert_vortex_7b_per_layer(vortex_pt, layers_dir, wqkv_order="savanna", force=False)
    if args.convert_only:
        print("[DONE] --convert-only complete.", flush=True)
        return 0

    # 3. Extract 20 real GRCh38 exploration exon/intron windows and run calibration gate
    windows = extract_exploration_exon_windows(twobit_path, gtf_gz, clinvar_csv, n_windows=20, window_len=1024)
    cal = run_calibration_gate(layers_dir, sae_path, windows)

    # If R^2 < 0.60, automatically check wqkv_order="grouped" before declaring failure
    if cal["grch38_20exon_recon"]["per_token_topk"]["r2"] < 0.60:
        print("[CAL] R^2 < 0.60 with savanna Wqkv order; testing wqkv_order='grouped'...", flush=True)
        conv_alt = convert_vortex_7b_per_layer(vortex_pt, layers_dir, wqkv_order="grouped", force=True)
        cal_alt = run_calibration_gate(layers_dir, sae_path, windows)
        if cal_alt["grch38_20exon_recon"]["per_token_topk"]["r2"] > cal["grch38_20exon_recon"]["per_token_topk"]["r2"]:
            conv_meta, cal = conv_alt, cal_alt
        else:
            # Revert to savanna
            conv_meta = convert_vortex_7b_per_layer(vortex_pt, layers_dir, wqkv_order="savanna", force=True)

    # 4. Benchmark throughput on RTX 5070
    bench = benchmark_throughput(layers_dir, evo1b_dir)

    gate_pass = (
        hg38_check["match_fraction"] >= 0.995
        and max(cal["grch38_20exon_recon"]["batch_topk"]["r2"], cal["grch38_20exon_recon"]["per_token_topk"]["r2"]) >= 0.60
        and cal["anchors"]["f25666_exon_end_5ss"]["auroc"] >= 0.70
        and cal["anchors"]["f1050_exon_start_3ss"]["auroc"] >= 0.70
    )

    payload = {
        "gate_pass": bool(gate_pass),
        "hg38_ref_check": hg38_check,
        "conversion": conv_meta,
        "sae_calibration": cal,
        "throughput_benchmark": bench,
    }
    out_json.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    print(f"[DONE] Calibration gate saved to {out_json} | gate_pass={gate_pass}", flush=True)
    if not gate_pass:
        print("[FAIL] Calibration gate did not meet thresholds! Hand back before extraction.", flush=True)
        return 2
    return 0


if __name__ == "__main__":
    sys.exit(main())
