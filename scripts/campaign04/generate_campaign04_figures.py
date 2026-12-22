#!/usr/bin/env python3
"""Generate 5 deterministic 200-DPI figures + summary_tables.json for Campaign 04."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

SCRIPT_DIR = Path(__file__).resolve().parent
REPO_ROOT = SCRIPT_DIR.parents[1]

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 9.5,
    "axes.titlesize": 10.8,
    "axes.titleweight": "bold",
    "axes.labelsize": 9.5,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "figure.facecolor": "#ffffff",
    "axes.facecolor": "#fafbfd",
    "grid.color": "#dfe4ea",
    "grid.linewidth": 0.7,
})

COLORS = {
    "navy": "#1d3557",
    "blue": "#457b9d",
    "teal": "#2a9d8f",
    "amber": "#e9c46a",
    "orange": "#f4a261",
    "red": "#e63946",
    "slate": "#6c757d",
    "purple": "#6d597a",
    "light_gray": "#cfd8dc",
}


def _load_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def _fig1_cs16(cs16: dict[str, Any], wprof: dict[str, Any], out: Path) -> None:
    fig, axes = plt.subplots(1, 3, figsize=(15.5, 4.9), constrained_layout=True)

    # Panel A: Bi-scale weight absmax profile (final 8 layers of 7B and 1B)
    p7 = wprof["evo2_7b"][-8:]
    p1 = wprof["evo2_1b"][-8:]
    x = np.arange(8)
    ax = axes[0]
    ax.plot(x, [d["mixer_norm_absmax"] for d in p7], "-o", color=COLORS["navy"], lw=2.0, label="7B mixer_norm")
    ax.plot(x, [d["mlp_down_absmax"] for d in p7], "--s", color=COLORS["teal"], lw=1.7, label="7B mlp.down")
    ax.plot(x, [d["mixer_out_absmax"] for d in p7], ":^", color=COLORS["blue"], lw=1.6, label="7B mixer.out")
    ax.plot(x, [d["mixer_norm_absmax"] for d in p1], "-D", color=COLORS["red"], lw=1.8, alpha=0.85, label="1B mixer_norm")
    ax.plot(x, [d["mlp_down_absmax"] for d in p1], "--v", color=COLORS["orange"], lw=1.5, alpha=0.9, label="1B mlp.down")
    ax.set_xticks(x)
    ax.set_xticklabels([f"-{7-i}" for i in range(8)])
    ax.set_yscale("log")
    ax.set_ylim(3e-5, 15)
    ax.grid(True, axis="y", alpha=0.7)
    ax.set_xlabel("Posición relativa al final (0 = última capa atención)")
    ax.set_ylabel("Peso absmax (escala log)")
    ax.set_title("A. Perfil de pesos en capas finales (7B y 1B)")
    ax.legend(fontsize=7.5, loc="lower left", ncol=2, frameon=True)

    # Panel B: 7B residual norm overwrite cascade (L26 -> L31)
    ax = axes[1]
    layers7 = ["L26\n(HCM)", "L27\n(HCL)", "L28\n(HCS)", "L29\n(HCM)", "L30\n(HCL)", "L31\n(Attn)"]
    norms7 = [cs16[f"val_7b_e7_norm_l{li}_mean"] for li in range(26, 32)]
    bars = ax.bar(layers7, norms7, color=[COLORS["blue"], COLORS["teal"], COLORS["orange"], COLORS["orange"], COLORS["red"], COLORS["light_gray"]], edgecolor="#333", lw=0.6)
    ax.set_yscale("log")
    ax.set_ylim(5e2, 2e15)
    ax.grid(True, axis="y", alpha=0.7)
    for b, v in zip(bars, norms7, strict=True):
        ax.text(b.get_x() + b.get_width() / 2, v * 1.45, f"{v:.1e}", ha="center", va="bottom", fontsize=7.6, rotation=0)
    ax.set_ylabel("Norma Frobenius residual media (log)")
    ax.set_title(f"B. Cascada de sobrescritura 7B (L30/L26 = {cs16['val_7b_l30_over_l26_norm_ratio']:.2e}×)")

    # Panel C: Causal layer-deletion error (mean |ΔLL_del - ΔLL_clean|)
    ax = axes[2]
    labels_c = [
        "7B skip L31", "7B skip L31+30mlp", "7B skip L30.mix", "7B skip L28",
        "1B skip L24+23mlp", "1B skip L17 (attn)", "rw1B L24+23mlp", "rw1B L17",
    ]
    vals_c = [
        cs16["val_7b_skip_l31_mean_abs_dll_err"],
        cs16["val_7b_skip_l31_l30mlp_mean_abs_dll_err"],
        cs16["val_7b_skip_l30mixer_mean_abs_dll_err"],
        cs16["val_7b_skip_l28_mean_abs_dll_err"],
        cs16["val_1b_skip_l24_l23mlp_mean_abs_dll_err"],
        cs16["val_1b_skip_l17attn_mean_abs_dll_err"],
        cs16["val_rw1b_skip_l24_l23mlp_mean_abs_dll_err"],
        cs16["val_rw1b_skip_l17attn_mean_abs_dll_err"],
    ]
    cols_c = [COLORS["teal"], COLORS["teal"], COLORS["red"], COLORS["red"], COLORS["blue"], COLORS["navy"], COLORS["slate"], COLORS["slate"]]
    y = np.arange(len(labels_c))[::-1]
    ax.barh(y, vals_c, color=cols_c, edgecolor="#333", lw=0.6)
    ax.set_yticks(y)
    ax.set_yticklabels(labels_c, fontsize=8.3)
    for yi, v in zip(y, vals_c, strict=True):
        ax.text(v + 1.5, yi, f"{v:.4f}" if v < 0.01 else f"{v:.2f}", va="center", fontsize=7.8)
    ax.set_xlim(0, max(vals_c) * 1.18)
    ax.grid(True, axis="x", alpha=0.7)
    ax.set_xlabel("Error medio |ΔLL_podado − ΔLL_limpio| (nats)")
    ax.set_title("C. Redundancia terminal exacta vs capas activas")

    fig.suptitle("CS16 — Colapso terminal bi-escala y cascada HCL de sobrescritura en Evo 2 (validación held-out)", fontsize=12.5, fontweight="bold")
    fig.savefig(out, dpi=200, bbox_inches="tight")
    plt.close(fig)


def _fig2_cs17(cs17: dict[str, Any], out: Path) -> None:
    fig, axes = plt.subplots(1, 3, figsize=(15.5, 4.9), constrained_layout=True)

    # Panel A: 5 x 3 causal rescue heatmap (circuits x categories)
    cats = ["canon_5ss", "canon_3ss", "deep_mp", "cryptic_5ss", "cryptic_3ss"]
    cat_labels = ["Canónico 5'", "Canónico 3'", "Missense prof.", "Críptico 5'", "Críptico 3'"]
    mat = np.array([
        [cs17["val_c5_s5_rescue"], cs17["val_c5_s3_rescue"], cs17["val_c5_sc_rescue"]],
        [cs17["val_c3_s5_rescue"], cs17["val_c3_s3_rescue"], cs17["val_c3_sc_rescue"]],
        [cs17["val_mp_s5_rescue"], cs17["val_mp_s3_rescue"], cs17["val_mp_sc_rescue"]],
        [cs17["val_cry5_s5_rescue"], cs17["val_cry5_s3_rescue"], np.nan],
        [cs17["val_cry3_s5_rescue"], cs17["val_cry3_s3_rescue"], np.nan],
    ])
    ax = axes[0]
    im = ax.imshow(mat, cmap="YlGnBu", aspect="auto", vmin=0.0, vmax=3.0)
    ax.set_xticks([0, 1, 2])
    ax.set_xticklabels(["S_5ss_k25", "S_3ss_k25", "S_coding_k25"])
    ax.set_yticks(range(len(cats)))
    ax.set_yticklabels(cat_labels)
    for i in range(mat.shape[0]):
        for j in range(mat.shape[1]):
            if np.isfinite(mat[i, j]):
                val = mat[i, j]
                ax.text(j, i, f"{val:+.3f}", ha="center", va="center", color="white" if val > 1.6 else "#111", fontsize=8.8, fontweight="bold")
            else:
                ax.text(j, i, "n/e", ha="center", va="center", color="#777", fontsize=8.0)
    fig.colorbar(im, ax=ax, shrink=0.82, label="Rescate medio ΔLL (nats)")
    ax.set_title(f"A. Triple disociación (dd = {cs17['val_s5_sc_double_dissoc']:+.2f} nats)")

    # Panel B: Specific circuit vs all causal controls
    ax = axes[1]
    groups = ["Canónico 5'\n(S_5ss_k25)", "Missense prof.\n(S_coding_k25)"]
    series = [
        ("Circuito SAE real", [cs17["val_c5_s5_rescue"], cs17["val_mp_sc_rescue"]], COLORS["teal"]),
        ("R=20 SAE aleatorio", [cs17["val_c5_s5_rand_mean"], cs17["val_mp_sc_rand_mean"]], COLORS["slate"]),
        ("M=3 Rotación Haar-Q", [cs17["val_c5_s5_haar_q"], cs17["val_mp_sc_haar_q"]], COLORS["orange"]),
        ("Logit Lens L26", [cs17["val_c5_s5_dir26"], cs17["val_mp_sc_dir26"]], COLORS["amber"]),
        ("rw_norm L27-31", [cs17["val_c5_s5_rw_norm"], cs17["val_mp_sc_rw_norm"]], COLORS["red"]),
    ]
    xg = np.arange(len(groups))
    w = 0.155
    for idx_s, (lbl, vals, col) in enumerate(series):
        off = (idx_s - 2) * w
        bars = ax.bar(xg + off, vals, width=w, color=col, edgecolor="#333", lw=0.5, label=lbl)
        for b, v in zip(bars, vals, strict=True):
            ax.text(b.get_x() + b.get_width() / 2, v + (0.08 if v >= 0 else -0.22), f"{v:+.2f}", ha="center", va="bottom" if v >= 0 else "top", fontsize=6.5, rotation=90)
    ax.axhline(0.0, color="#222", lw=0.8)
    ax.set_xticks(xg)
    ax.set_xticklabels(groups)
    ax.set_ylim(-3.4, 3.85)
    ax.grid(True, axis="y", alpha=0.7)
    ax.set_ylabel("Rescate medio ΔLL (nats)")
    ax.set_title("B. Circuito congelado vs todos los controles")
    ax.legend(fontsize=7.3, loc="lower left", frameon=True)

    # Panel C: Circuit-size K scaling & local32 window
    ax = axes[2]
    ks = [10, 25, 50]
    y_s5 = [cs17["val_c5_s5_k10"], cs17["val_c5_s5_rescue"], cs17["val_c5_s5_k50"]]
    y_sc = [cs17["val_mp_sc_k10"], cs17["val_mp_sc_rescue"], cs17["val_mp_sc_k50"]]
    ax.plot(ks, y_s5, "-o", color=COLORS["blue"], lw=2.1, markersize=7, label="S_5ss en canónico 5'")
    ax.plot(ks, y_sc, "-s", color=COLORS["navy"], lw=2.1, markersize=7, label="S_coding en missense prof.")
    ax.scatter([25], [cs17["val_c5_s5_loc32"]], marker="D", s=65, color=COLORS["teal"], zorder=5, label=f"S_5ss local32 ({cs17['val_c5_s5_loc32']:+.2f})")
    ax.scatter([25], [cs17["val_mp_sc_loc32"]], marker="^", s=65, color=COLORS["orange"], zorder=5, label=f"S_coding local32 ({cs17['val_mp_sc_loc32']:+.2f})")
    ax.set_xticks(ks)
    ax.set_xticklabels(["K=10", "K=25", "K=50"])
    ax.grid(True, axis="y", alpha=0.7)
    ax.set_ylabel("Rescate medio ΔLL (nats)")
    ax.set_title(f"C. Escala K y localización local32 (5'vs3' = {cs17['val_c5_vs_c3_splice_dissoc']:+.2f})")
    ax.legend(fontsize=7.6, loc="center right", frameon=True)

    fig.suptitle("CS17 — Disección causal triple (5', 3', codificante) en Evo 2 7B SAE L26 (validación held-out)", fontsize=12.5, fontweight="bold")
    fig.savefig(out, dpi=200, bbox_inches="tight")
    plt.close(fig)


def _fig3_cs18(cs18: dict[str, Any], out: Path) -> None:
    fig, axes = plt.subplots(1, 3, figsize=(15.5, 4.8), constrained_layout=True)

    seeds = list(cs18["per_seed"].keys())
    gc_rhos = [cs18["per_seed"][s]["rho_delta_gc"] for s in seeds]
    lo_rhos = [cs18["per_seed"][s]["cluster_rho_neg_loeuf"] for s in seeds]
    aurocs = [cs18["per_seed"][s]["clinvar_auroc"] for s in seeds]
    xs = np.arange(len(seeds))

    # Panel A: Per-seed delta_GC vs -LOEUF correlations
    ax = axes[0]
    w = 0.36
    ax.bar(xs - w / 2, gc_rhos, width=w, color=COLORS["orange"], edgecolor="#333", lw=0.5, label="ρ(ΔGC base)")
    ax.bar(xs + w / 2, lo_rhos, width=w, color=COLORS["blue"], edgecolor="#333", lw=0.5, label="ρ_clúster(−LOEUF)")
    ax.axhline(0.0, color="#222", lw=0.8)
    ax.axhline(cs18["val_rand1b_multiseed_loeuf_rho"], color=COLORS["red"], ls="--", lw=1.6, label=f"Media M=8 (−LOEUF={cs18['val_rand1b_multiseed_loeuf_rho']:+.3f})")
    ax.set_xticks(xs)
    ax.set_xticklabels([s[-2:] for s in seeds])
    ax.set_xlabel("Semilla aleatoria Hurwitz-estable (2026XX)")
    ax.set_ylabel("Spearman ρ (benignas profundas)")
    ax.grid(True, axis="y", alpha=0.7)
    ax.set_title("A. Sesgo GC y colapso de signo en M=8 semillas")
    ax.legend(fontsize=7.4, loc="lower left", frameon=True)

    # Panel B: ClinVar AUROC (trained 7B vs all 8 random seeds)
    ax = axes[1]
    lbls_b = [f"r{s[-2:]}" for s in seeds] + ["Evo 2 7B\nzero-shot"]
    vals_b = aurocs + [cs18["val_zs7b_clinvar_auroc"]]
    cols_b = [COLORS["slate"]] * len(seeds) + [COLORS["teal"]]
    ax.bar(range(len(lbls_b)), vals_b, color=cols_b, edgecolor="#333", lw=0.5)
    ax.axhline(0.5, color="#222", ls=":", lw=1.0)
    ax.text(len(seeds), cs18["val_zs7b_clinvar_auroc"] + 0.015, f"{cs18['val_zs7b_clinvar_auroc']:.3f}", ha="center", fontsize=8.3, fontweight="bold")
    ax.set_xticks(range(len(lbls_b)))
    ax.set_xticklabels(lbls_b, fontsize=8.0)
    ax.set_ylim(0.35, 0.90)
    ax.grid(True, axis="y", alpha=0.7)
    ax.set_ylabel("AUROC ClinVar (held-out)")
    ax.set_title(f"B. Evo 2 7B vs mejor aleatoria (+{cs18['val_zs7b_minus_rand1b_max_clinvar_auroc']:.3f})")

    # Panel C: S_gene_prior_k25 incremental R^2 beyond composition & 12-class SNV+CpG spectrum
    ax = axes[2]
    cats_c = ["Solo comp.+\nespectro SNV/CpG", "Comp.+espectro\n+ S_gene_prior_k25", "Lift neto\n(sobre espectro)", "Lift neto\n(solo comp.)"]
    vals_c = [
        cs18["val_sae_gp25_spectrum_r2_comp_spec"],
        cs18["val_sae_gp25_spectrum_r2_joint"],
        cs18["val_sae_gp25_spectrum_r2_lift"],
        cs18["val_sae_gp25_comp_only_r2_lift"],
    ]
    cols_c = [COLORS["slate"], COLORS["navy"], COLORS["teal"], COLORS["blue"]]
    bars = ax.bar(range(len(cats_c)), vals_c, color=cols_c, edgecolor="#333", lw=0.6)
    for b, v in zip(bars, vals_c, strict=True):
        ax.text(b.get_x() + b.get_width() / 2, v + (0.008 if v >= 0 else -0.016), f"{v:+.3f}", ha="center", fontsize=8.2, fontweight="bold")
    ax.axhline(0.0, color="#222", lw=0.8)
    ax.set_xticks(range(len(cats_c)))
    ax.set_xticklabels(cats_c, fontsize=7.8)
    ax.set_ylim(min(-0.02, min(vals_c) - 0.04), max(vals_c) + 0.06)
    ax.grid(True, axis="y", alpha=0.7)
    ax.set_ylabel("R² fuera de muestra (−LOEUF)")
    ax.set_title(f"C. Señal génica real más allá del espectro (p={cs18['val_sae_gp25_spectrum_perm_p']:.4f})")

    fig.suptitle("CS18 — Desconfusión multi-semilla aleatoria y espectro mutacional 12-clases/CpG (validación held-out)", fontsize=12.5, fontweight="bold")
    fig.savefig(out, dpi=200, bbox_inches="tight")
    plt.close(fig)


def _fig4_cs19(cs19: dict[str, Any], out: Path) -> None:
    fig, axes = plt.subplots(1, 3, figsize=(15.5, 4.8), constrained_layout=True)

    # Panel A: Ablation WT shift (lo vs hi) & DID controls
    ax = axes[0]
    lbls_a = ["lo − hi\nbruto (WT)", "DID lo − hi\nvs R=20 rand", "DID lo − hi\nvs Haar-Q", "WT shift\n(lo, |x|)", "ΔLL shift\n(lo, |x|)"]
    vals_a = [
        cs19["val_gp25_ablate_ref_lo_minus_hi_diff"],
        cs19["val_gp25_did_lo_minus_hi_over_rand"],
        cs19["val_gp25_did_lo_minus_hi_over_haar_q"],
        cs19["val_gp25_lo_abs_wt_shift"],
        cs19["val_gp25_lo_abs_dll_shift"],
    ]
    cols_a = [COLORS["blue"], COLORS["red"], COLORS["orange"], COLORS["navy"], COLORS["slate"]]
    bars = ax.bar(range(len(lbls_a)), vals_a, color=cols_a, edgecolor="#333", lw=0.6)
    for b, v in zip(bars, vals_a, strict=True):
        ax.text(b.get_x() + b.get_width() / 2, v + (0.05 if v >= 0 else -0.10), f"{v:+.3f}" if v < 0 else f"{v:.3f}", ha="center", va="bottom" if v >= 0 else "top", fontsize=7.8, fontweight="bold")
    ax.axhline(0.0, color="#222", lw=0.8)
    ax.axhline(-0.35, color=COLORS["red"], ls=":", lw=1.1, label="Umbral DID (−0.35)")
    ax.set_xticks(range(len(lbls_a)))
    ax.set_xticklabels(lbls_a, fontsize=7.7)
    ax.set_ylim(-1.15, 1.55)
    ax.grid(True, axis="y", alpha=0.7)
    ax.set_ylabel("Magnitud (nats)")
    ax.set_title(f"A. Ablación S_gene_prior_k25 (WT/ΔLL={cs19['val_gp25_wt_shift_over_dll_shift_ratio']:.2f}×)")
    ax.legend(fontsize=7.4, loc="lower right", frameon=True)

    # Panel B: Pure-WT gene-identity shortcut (distributed!)
    ax = axes[1]
    lbls_b = ["WT puro\n(h_ref_26)", "WT − gp50\n(ablación SAE)", "WT − R=20\nrand50", "Local\n(dh_26)", "both26\n(EVEE-like)", "both26\n(WT neutr.)"]
    vals_b = [
        cs19["val_wt_only_h_ref26_clinvar_auroc"],
        cs19["val_wt_only_nogp50_clinvar_auroc"],
        cs19["val_wt_only_rand50_mean_auroc"],
        cs19["val_dh26_pat_auroc"],
        cs19["val_both26_pat_auroc"],
        cs19["val_both26_wt_neutralized_pat_auroc"],
    ]
    cols_b = [COLORS["red"], COLORS["orange"], COLORS["slate"], COLORS["teal"], COLORS["navy"], COLORS["blue"]]
    bars = ax.bar(range(len(lbls_b)), vals_b, color=cols_b, edgecolor="#333", lw=0.6)
    for b, v in zip(bars, vals_b, strict=True):
        ax.text(b.get_x() + b.get_width() / 2, v + 0.012, f"{v:.3f}", ha="center", fontsize=7.6, fontweight="bold")
    ax.axhline(0.5, color="#222", ls=":", lw=1.0)
    ax.set_xticks(range(len(lbls_b)))
    ax.set_xticklabels(lbls_b, fontsize=7.4)
    ax.set_ylim(0.45, 0.90)
    ax.grid(True, axis="y", alpha=0.7)
    ax.set_ylabel("AUROC ClinVar (missense prof.)")
    ax.set_title(f"B. Shortcut WT distribuido (caída gp50 = {cs19['val_wt_only_ablate_gp50_auroc_drop']:.4f})")

    # Panel C: Adversarial ClinVar quadrant (constrained ben vs unconstrained path)
    ax = axes[2]
    lbls_c = ["both26\n(estándar)", "both26\n(adversarial)", "both26 WT-neutr.\n(adversarial)", "Evo 2 7B\nzero-shot (adv.)"]
    vals_c = [
        cs19["val_both26_pat_auroc"],
        cs19["val_both26_adv_auroc"],
        cs19["val_both26_wt_neutralized_adv_auroc"],
        cs19["val_zs7b_adv_auroc"],
    ]
    cols_c = [COLORS["navy"], COLORS["purple"], COLORS["orange"], COLORS["teal"]]
    bars = ax.bar(range(len(lbls_c)), vals_c, color=cols_c, edgecolor="#333", lw=0.6)
    for b, v in zip(bars, vals_c, strict=True):
        ax.text(b.get_x() + b.get_width() / 2, v + 0.012, f"{v:.3f}", ha="center", fontsize=8.0, fontweight="bold")
    ax.set_xticks(range(len(lbls_c)))
    ax.set_xticklabels(lbls_c, fontsize=7.9)
    ax.set_ylim(0.60, 0.92)
    ax.grid(True, axis="y", alpha=0.7)
    ax.set_ylabel("AUROC ClinVar")
    ax.set_title(f"C. Cuadrante adversarial (swap ρ={cs19['val_gp25_swap_lo_minus_hi_loeuf_rho']:+.3f})")

    fig.suptitle("CS19 — Asimetría causal distribuida del prior génico y shortcut WT (REFUTADA en DID vs rand)", fontsize=12.5, fontweight="bold")
    fig.savefig(out, dpi=200, bbox_inches="tight")
    plt.close(fig)


def _fig5_synthesis(
    cs16: dict[str, Any], cs17: dict[str, Any], cs18: dict[str, Any], cs19: dict[str, Any],
    audit: dict[str, Any], statuses: dict[str, str], out: Path,
) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(13.8, 4.7), constrained_layout=True)

    # Panel A: Popperian scorecard across Campaign 04
    ax = axes[0]
    items = [
        ("CS16: Colapso terminal\n(7B/1B + HCL L30)", statuses["cs16"], f"max|err|=0.0000 | L30mix={cs16['val_7b_skip_l30mixer_mean_abs_dll_err']:.1f} nats"),
        ("CS17: Triple disociación\n(5', 3', codificante)", statuses["cs17"], f"dd={cs17['val_s5_sc_double_dissoc']:+.2f} | 5'vs3'={cs17['val_c5_vs_c3_splice_dissoc']:+.2f} nats"),
        ("CS18: M=8 semillas rand\n+ espectro SNV/CpG", statuses["cs18"], f"M8 ρ={cs18['val_rand1b_multiseed_loeuf_rho']:+.3f} | lift={cs18['val_sae_gp25_spectrum_r2_lift']:+.3f}"),
        ("CS19: Asimetría causal\ndel prior génico", statuses["cs19"], f"DID_rn={cs19['val_gp25_did_lo_minus_hi_over_rand']:+.3f} (p={cs19['val_gp25_did_lo_minus_hi_over_rand_p']:.3f})"),
    ]
    y = np.arange(len(items))[::-1]
    for yi, (name, st, detail) in zip(y, items, strict=True):
        col = COLORS["teal"] if st == "CORROBORADA" else COLORS["red"]
        ax.barh(yi, 1.0, color=col, alpha=0.88, edgecolor="#333", lw=0.7, height=0.58)
        ax.text(0.03, yi, f"{name}  —  [{st}]  ({detail})", va="center", ha="left", fontsize=8.5, color="white", fontweight="bold")
    ax.set_yticks([])
    ax.set_xticks([])
    ax.set_xlim(0, 1.0)
    for sp in ("left", "bottom", "top", "right"):
        ax.spines[sp].set_visible(False)
    ax.set_title("A. Balance Popperiano pre-registrado de Campaña 04")

    # Panel B: LOCO & Strand audit stability
    ax = axes[1]
    lbls_l = ["CS16\nL30mix−term", "CS17\nc5 S_5ss−rand", "CS17\nmp S_cod−rand", "CS19\nDID_rn (lo)"]
    mids = [
        audit["cs16_audit"]["active_minus_terminal_obs"],
        audit["cs17_audit"]["c5_s5_over_rand_obs"],
        audit["cs17_audit"]["mp_sc_over_rand_obs"],
        float(np.mean(audit["cs19_audit"]["lo_loco_range"])),
    ]
    los = [
        audit["cs16_audit"]["loco_range"][0],
        audit["cs17_audit"]["c5_loco_range"][0],
        audit["cs17_audit"]["mp_loco_range"][0],
        audit["cs19_audit"]["lo_loco_range"][0],
    ]
    his = [
        audit["cs16_audit"]["loco_range"][1],
        audit["cs17_audit"]["c5_loco_range"][1],
        audit["cs17_audit"]["mp_loco_range"][1],
        audit["cs19_audit"]["lo_loco_range"][1],
    ]
    # Normalize each bar to % of point estimate or plot symlog
    xl = np.arange(len(lbls_l))
    yerr = np.array([[max(0.0, m - lo) for m, lo in zip(mids, los, strict=True)], [max(0.0, hi - m) for m, hi in zip(mids, his, strict=True)]])
    ax.bar(xl, mids, yerr=yerr, capsize=5, color=[COLORS["navy"], COLORS["teal"], COLORS["blue"], COLORS["red"]], edgecolor="#333", lw=0.6)
    ax.axhline(0.0, color="#222", lw=0.8)
    ax.set_xticks(xl)
    ax.set_xticklabels(lbls_l, fontsize=8.4)
    for xi, m, lo, hi in zip(xl, mids, los, his, strict=True):
        ax.text(xi, max(hi, 0.0) + 0.6, f"{m:+.2f}\n[{lo:.2f},{hi:.2f}]", ha="center", va="bottom", fontsize=7.0)
    ax.set_ylim(-2.5, max(his) + 4.5)
    ax.grid(True, axis="y", alpha=0.7)
    ax.set_ylabel("Efecto medio ± rango LOCO (nats)")
    ax.set_title("B. Estabilidad Leave-One-Cluster-Out (LOCO)")

    fig.suptitle("Síntesis y auditoría adversarial independiente — Campaña 04", fontsize=12.5, fontweight="bold")
    fig.savefig(out, dpi=200, bbox_inches="tight")
    plt.close(fig)


def main() -> int:
    fig_dir = REPO_ROOT / "reports" / "campaign04" / "figures"
    fig_dir.mkdir(parents=True, exist_ok=True)
    proc4 = REPO_ROOT / "data" / "processed" / "campaign04"

    cs16 = _load_json(REPO_ROOT / "case_studies" / "cs16_evo2_terminal_collapse_and_overwrite_cascade" / "metrics.json")
    cs17 = _load_json(REPO_ROOT / "case_studies" / "cs17_evo2_causal_5ss_3ss_coding_dissociation" / "metrics.json")
    cs18 = _load_json(REPO_ROOT / "case_studies" / "cs18_evo2_mutational_spectrum_and_multiseed_rand_deconfounding" / "metrics.json")
    cs19 = _load_json(REPO_ROOT / "case_studies" / "cs19_evo2_gene_prior_vs_local_causal_asymmetry" / "metrics.json")
    wprof = _load_json(proc4 / "weight_collapse_profile.json")
    audit = _load_json(proc4 / "independent_validation_audit.json")

    def _status(cid: str) -> str:
        return "REFUTADA" if (REPO_ROOT / "case_studies" / cid / "rejected_hypotheses.yaml").is_file() else "CORROBORADA"

    statuses = {
        "cs16": _status("cs16_evo2_terminal_collapse_and_overwrite_cascade"),
        "cs17": _status("cs17_evo2_causal_5ss_3ss_coding_dissociation"),
        "cs18": _status("cs18_evo2_mutational_spectrum_and_multiseed_rand_deconfounding"),
        "cs19": _status("cs19_evo2_gene_prior_vs_local_causal_asymmetry"),
    }

    _fig1_cs16(cs16, wprof, fig_dir / "fig1_cs16_terminal_collapse_and_cascade.png")
    _fig2_cs17(cs17, fig_dir / "fig2_cs17_triple_causal_dissociation.png")
    _fig3_cs18(cs18, fig_dir / "fig3_cs18_multiseed_rand_and_spectrum.png")
    _fig4_cs19(cs19, fig_dir / "fig4_cs19_gene_prior_causal_asymmetry.png")
    _fig5_synthesis(cs16, cs17, cs18, cs19, audit, statuses, fig_dir / "fig5_campaign04_synthesis_and_audit.png")

    summary_tables = {
        "campaign": "04",
        "statuses": statuses,
        "cs16": cs16,
        "cs17": cs17,
        "cs18": cs18,
        "cs19": cs19,
        "audit": audit,
    }
    (REPO_ROOT / "reports" / "campaign04" / "summary_tables.json").write_text(
        json.dumps(summary_tables, indent=2) + "\n", encoding="utf-8"
    )
    print(f"Generated 5 figures + summary_tables.json under {REPO_ROOT / 'reports' / 'campaign04'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
