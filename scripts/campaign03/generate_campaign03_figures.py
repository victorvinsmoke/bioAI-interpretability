#!/usr/bin/env python3
"""Generate 5 deterministic 200-DPI publication figures for Campaign 03.

Reads strictly from verified `case_studies/cs12..cs15/metrics.json`,
`data/processed/campaign03/calibration_gate.json`, and
`data/processed/campaign03/independent_validation_audit.json`.
Outputs:
  - `reports/campaign03/figures/fig1_cs12_layer_circuit_anatomy.png`
  - `reports/campaign03/figures/fig2_cs13_sae_monosemantic_map.png`
  - `reports/campaign03/figures/fig3_cs14_causal_sae_interventions.png`
  - `reports/campaign03/figures/fig4_cs15_cryptic_5ss_vs_3ss_and_zeroshot_vs_evee.png`
  - `reports/campaign03/figures/fig5_campaign03_synthesis_and_audit.png`
  - `reports/campaign03/summary_tables.json`
"""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any

os.environ.setdefault("MPLBACKEND", "Agg")
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import yaml

from bioai_interp.protocol import find_repo_root

PNG_META = {"Software": "bioAI-interpretability-matplotlib"}

# Clean accessible scientific palette
C_BLUE = "#1d4ed8"
C_TEAL = "#0f766e"
C_AMBER = "#b45309"
C_RED = "#b91c1c"
C_PURPLE = "#6d28d9"
C_SLATE = "#475569"
C_GRAY = "#94a3b8"
C_LIGHT = "#e2e8f0"
C_GREEN = "#15803d"


def _style_ax(ax: plt.Axes) -> None:
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.grid(axis="y", color="#e2e8f0", linewidth=0.7, alpha=0.8)
    ax.set_axisbelow(True)


def _save(fig: plt.Figure, out_path: Path) -> None:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=200, bbox_inches="tight", facecolor="white", metadata=PNG_META)
    plt.close(fig)


def make_fig1_cs12(m12: dict[str, Any], out_path: Path) -> None:
    """25-layer Evo 2 1B + Evo 2 7B key-layer depth anatomy & subspace orthogonality."""
    fig, axes = plt.subplots(1, 3, figsize=(15.5, 4.6))
    fig.patch.set_facecolor("white")

    # Panel A: Evo 2 1B (25 layers, skipping fp16 overflow L23)
    ax = axes[0]
    _style_ax(ax)
    c1 = m12["curves_1b"]
    xs, sp, dp, gp, r_gp = [], [], [], [], []
    for li in range(25):
        rec = c1.get(f"l{li:02d}", {})
        if rec.get("skipped_fp16_overflow"):
            continue
        xs.append(li)
        sp.append(rec["splice_auroc"])
        dp.append(rec["path_local_auroc"])
        gp.append(rec["gene_prior_cluster_rho"])
        r_gp.append(rec["rand_gene_prior_cluster_rho"])
        if rec.get("type") == "attn":
            ax.axvspan(li - 0.4, li + 0.4, color="#dbeafe", alpha=0.55, zorder=0)
    ax.plot(xs, sp, "-o", ms=3.5, lw=2.0, color=C_TEAL, label="Splicing (AUROC)")
    ax.plot(xs, dp, "-s", ms=3.5, lw=2.0, color=C_PURPLE, label="Missense local (AUROC)")
    ax.plot(xs, gp, "-^", ms=4.0, lw=2.2, color=C_AMBER, label="Prior genico -LOEUF (rho)")
    ax.plot(xs, r_gp, "--", lw=1.5, color=C_GRAY, label="Aleatorio Hurwitz (rho)")
    ax.axvline(23, color=C_RED, ls=":", lw=1.1, alpha=0.7)
    ax.text(23, 0.72, "L23\nfp16", color=C_RED, fontsize=6.5, ha="center")
    ax.set_title("A. Evo 2 1B-Base (25 capas)\nBandas azules = bloques Atención", fontsize=10.5, fontweight="bold")
    ax.set_xlabel("Capa StripedHyena-2")
    ax.set_ylabel("Metrica held-out (validacion)")
    ax.set_ylim(-0.02, 0.85)
    ax.legend(fontsize=7.2, frameon=True, facecolor="white", framealpha=0.9, loc="upper left")

    # Panel B: Evo 2 7B key layers (L03-L27)
    ax = axes[1]
    _style_ax(ax)
    c7 = m12["curves_7b"]
    xs7, sp7, dp7, gp7 = [], [], [], []
    for li in [3, 10, 17, 23, 24, 25, 26, 27]:
        rec = c7.get(f"l{li:02d}", {})
        if rec.get("skipped_fp16_overflow"):
            continue
        xs7.append(li)
        sp7.append(rec["splice_auroc"])
        dp7.append(rec["path_local_auroc"])
        gp7.append(rec["gene_prior_cluster_rho"])
    ax.axvspan(23.5, 27.5, color="#fef3c7", alpha=0.45, zorder=0)
    ax.plot(xs7, sp7, "-o", ms=5.5, lw=2.3, color=C_TEAL, label="Splicing (AUROC)")
    ax.plot(xs7, dp7, "-s", ms=5.5, lw=2.3, color=C_PURPLE, label="Missense local (AUROC)")
    ax.plot(xs7, gp7, "-^", ms=6.0, lw=2.4, color=C_AMBER, label="Prior genico WT -LOEUF (rho)")
    ax.text(25.5, 0.12, "Zona critica\nL24-L27\n(SAE=L26, EVEE=L27)", fontsize=7.0, ha="center", color="#92400e")
    ax.set_title("B. Evo 2 7B (262k) — salto en L23-L27\nValidacion disjunta por clusters", fontsize=10.5, fontweight="bold")
    ax.set_xlabel("Capa clave (L30-L31 excluidas por fp16)")
    ax.set_ylabel("Metrica held-out")
    ax.set_xticks(xs7)
    ax.set_ylim(0.0, 0.92)
    ax.legend(fontsize=7.5, frameon=True, facecolor="white", loc="center left")

    # Panel C: Subspace orthogonality & composition contrast (dense probe vs sparse SAE)
    ax = axes[2]
    _style_ax(ax)
    labels = ["|cos(w_gp, w_dp)|\n(L26)", "|cos(w_gp, w_sp)|\n(L26)", "L26 - L03\n(delta rho)", "1B - Aleat.\n(L05 rho)"]
    vals = [
        m12["val_e7_l26_abs_cos_gp_dp"],
        m12["val_e7_l26_abs_cos_gp_sp"],
        m12["val_e7_l26_vs_l03_depth_surge_rho"],
        m12["val_e1_peak_minus_rand_gene_prior_rho"],
    ]
    colors = [C_BLUE, C_TEAL, C_AMBER, C_GREEN]
    bars = ax.bar(np.arange(len(labels)), vals, color=colors, width=0.62, edgecolor="#1e293b", linewidth=0.7)
    for b, v in zip(bars, vals, strict=True):
        ax.text(b.get_x() + b.get_width() / 2, v + 0.008, f"{v:.4f}", ha="center", va="bottom", fontsize=8.0, fontweight="bold")
    ax.axhline(0.20, color=C_RED, ls="--", lw=1.0, alpha=0.8)
    ax.text(0.5, 0.206, "Limite ortog. |cos|<=0.20", fontsize=6.7, color=C_RED, ha="center")
    ax.set_title("C. Ortogonalidad y controles (cs12)\nRefutada en R2_comp=-0.0032", fontsize=10.5, fontweight="bold")
    ax.set_xticks(np.arange(len(labels)))
    ax.set_xticklabels(labels, fontsize=7.6)
    ax.set_ylim(0.0, 0.25)
    ax.set_ylabel("Magnitud")

    fig.suptitle("cs12 — Anatomia lineal por capas en Evo 2 1B y 7B: emergencia tardia y subespacios casi ortogonales", fontsize=12.5, fontweight="bold", y=1.03)
    fig.tight_layout()
    _save(fig, out_path)


def make_fig2_cs13(m13: dict[str, Any], cal: dict[str, Any], out_path: Path) -> None:
    """Goodfire Layer-26 SAE anchor calibration, out-of-sample replication & modularity."""
    fig, axes = plt.subplots(1, 3, figsize=(15.5, 4.6))
    fig.patch.set_facecolor("white")

    # Panel A: Positional profiles on 20 real GRCh38 exploration exons
    ax = axes[0]
    _style_ax(ax)
    pos = np.arange(-10, 11)
    p_25666 = cal["sae_calibration"]["anchors"]["f25666_exon_end_5ss"]["profile_m10_p10"]
    p_1050 = cal["sae_calibration"]["anchors"]["f1050_exon_start_3ss"]["profile_m10_p10"]
    ax.plot(pos, p_25666, "-o", ms=4.5, lw=2.3, color=C_RED, label="f/25666 fin exon (5' donor, AUROC=0.9996)")
    ax.plot(pos, p_1050, "-s", ms=4.0, lw=2.2, color=C_BLUE, label="f/1050 inicio exon (rampa +8, 40x)")
    ax.axvline(0, color="#334155", ls="--", lw=1.0)
    ax.set_title("A. Anclas biologicas de Goodfire (L26)\n20 exones reales GRCh38 (+10 / -10)", fontsize=10.5, fontweight="bold")
    ax.set_xlabel("Posicion relativa a la union exon/intron (pb)")
    ax.set_ylabel("Activacion media SAE (per-token k=64)")
    ax.legend(fontsize=7.3, frameon=True, facecolor="white", loc="upper left")

    # Panel B: Clinical disruption specificity of published anchors (validation)
    ax = axes[1]
    _style_ax(ax)
    x = np.arange(3)
    w = 0.36
    v25666 = [m13["val_f25666_canon_5ss_d_pmax"], m13["val_f25666_canon_3ss_d_pmax"], m13["val_f25666_deep_plain_d_pmax"]]
    v1050 = [m13["val_f1050_canon_5ss_d_pmax"], m13["val_f1050_canon_3ss_d_pmax"], 0.0]
    b1 = ax.bar(x - w / 2, v25666, width=w, color=C_RED, edgecolor="#1e293b", lw=0.7, label="f/25666 (5' donor)")
    b2 = ax.bar(x + w / 2, v1050, width=w, color=C_BLUE, edgecolor="#1e293b", lw=0.7, label="f/1050 (3' acceptor)")
    ax.axhline(0, color="#334155", lw=0.9)
    for b, v in zip(list(b1) + list(b2), v25666 + v1050, strict=True):
        va = "top" if v < 0 else "bottom"
        off = -0.012 if v < 0 else 0.008
        ax.text(b.get_x() + b.get_width() / 2, v + off, f"{v:.3f}", ha="center", va=va, fontsize=7.5, fontweight="bold")
    ax.set_xticks(x)
    ax.set_xticklabels(["Canonico 5'\n(patogenico)", "Canonico 3'\n(patogenico)", "Exon profundo\n(control)"], fontsize=8.2)
    ax.set_ylim(-0.49, 0.08)
    ax.set_ylabel("Cambio pico alt - ref (Δf)")
    ax.set_title("B. Especificidad clinica exacta\nValidacion held-out", fontsize=10.5, fontweight="bold")
    ax.legend(fontsize=7.5, frameon=True, facecolor="white", loc="lower right")

    # Panel C: Out-of-sample replication rates & random SAE control
    ax = axes[2]
    _style_ax(ax)
    cats = ["S_splice\n(25/25)", "S_coding\n(24/25)", "S_gene_prior\n(25/25)", "R2 SAE\nentrenado", "R2 SAE\naleatorio"]
    vals = [
        m13["val_sae_splice_k25_rep_frac"],
        m13["val_sae_coding_k25_rep_frac"],
        m13["val_sae_gene_prior_k25_rep_frac"],
        m13["val_sae_r2_ref"],
        m13["val_sae_rand_r2_ref"],
    ]
    cols = [C_TEAL, C_PURPLE, C_AMBER, C_GREEN, C_GRAY]
    bars = ax.bar(np.arange(len(cats)), vals, color=cols, width=0.62, edgecolor="#1e293b", lw=0.7)
    for b, v in zip(bars, vals, strict=True):
        ax.text(b.get_x() + b.get_width() / 2, v + 0.02, f"{v:.3f}", ha="center", va="bottom", fontsize=8.0, fontweight="bold")
    ax.set_xticks(np.arange(len(cats)))
    ax.set_xticklabels(cats, fontsize=7.8)
    ax.set_ylim(0, 1.15)
    ax.set_ylabel("Fraccion replicada (FDR<0.05) / R2")
    ax.set_title("C. Replicacion fuera de muestra (6/6 OK)\nJaccard(Sp, GP) = 0.000 | R2_lift=+0.105", fontsize=10.5, fontweight="bold")

    fig.suptitle("cs13 — Diseccion monosemantica del SAE Goodfire Capa 26 (32,768 latentes): CORROBORADA", fontsize=12.5, fontweight="bold", y=1.03)
    fig.tight_layout()
    _save(fig, out_path)


def make_fig3_cs14(m14: dict[str, Any], out_path: Path) -> None:
    """Causal surgical Layer-26->31 SAE patching rescues, double dissociation & steering."""
    fig, axes = plt.subplots(1, 3, figsize=(15.5, 4.6))
    fig.patch.set_facecolor("white")

    # Panel A: Canonical splice pathogenic rescue comparison
    ax = axes[0]
    _style_ax(ax)
    lbls = ["S_splice\n(K=25)", "Random SAE\n(R=20, =norma)", "S_coding\n(K=25)", "Capas 27-31\naleatorias", "Anclas\n[25666,1050]"]
    vals = [
        m14["val_canon_splice_rescue_s_splice_25"],
        m14["val_canon_splice_rescue_rand_sae_mean"],
        m14["val_canon_splice_rescue_s_coding_25"],
        m14["val_canon_splice_rescue_rw_downstream"],
        m14["val_anchor_both_rescue_on_canon"],
    ]
    cols = [C_TEAL, C_GRAY, C_PURPLE, C_RED, C_BLUE]
    bars = ax.bar(np.arange(len(lbls)), vals, color=cols, width=0.62, edgecolor="#1e293b", lw=0.7)
    ax.axhline(0, color="#334155", lw=0.9)
    for b, v in zip(bars, vals, strict=True):
        off = 0.08 if v >= 0 else -0.10
        va = "bottom" if v >= 0 else "top"
        ax.text(b.get_x() + b.get_width() / 2, v + off, f"{v:+.2f}", ha="center", va=va, fontsize=8.0, fontweight="bold")
    lo = min(vals)
    hi = max(vals)
    pad = max(1.0, (hi - lo) * 0.25)
    ax.set_ylim(lo - pad, hi + pad)
    ax.set_xticks(np.arange(len(lbls)))
    ax.set_xticklabels(lbls, fontsize=7.6)
    ax.set_ylabel("Rescate causal ΔLL (nats)")
    ax.set_title(f"A. Rescate en splicing canonico\nOver rand={m14['val_canon_splice_rescue_over_rand_sae']:+.2f} nats (p={m14['val_canon_splice_vs_rand_wilcoxon_p']:.4f})", fontsize=10.0, fontweight="bold")

    # Panel B: 2x2 Double Dissociation Heatmap
    ax = axes[1]
    mat = np.array([
        [m14["val_canon_splice_rescue_s_splice_25"], m14["val_canon_splice_rescue_s_coding_25"]],
        [m14["val_deep_mp_rescue_s_splice_25"], m14["val_deep_mp_rescue_s_coding_25"]],
    ])
    vmax = max(0.5, float(np.max(np.abs(mat))))
    im = ax.imshow(mat, cmap="RdBu_r", vmin=-vmax, vmax=vmax, aspect="auto")
    for r in range(2):
        for c in range(2):
            ax.text(c, r, f"{mat[r, c]:+.2f} nats", ha="center", va="center", fontsize=11.0, fontweight="bold",
                    color="white" if abs(mat[r, c]) > 0.55 * vmax else "#0f172a")
    ax.set_xticks([0, 1])
    ax.set_xticklabels(["Parche S_splice\n(K=25)", "Parche S_coding\n(K=25)"], fontsize=9.0)
    ax.set_yticks([0, 1])
    ax.set_yticklabels(["Splicing canonico\n(patogenico)", "Missense profundo\n(patogenico)"], fontsize=9.0)
    ax.set_title(f"B. Doble disociacion causal\nInteraccion = {m14['val_canon_splice_double_dissoc_interaction']:+.2f} nats", fontsize=10.0, fontweight="bold")
    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04, label="Rescate ΔLL (nats)")

    # Panel C: Secondary causal probes (cryptic 5'/3', steering, gene-prior ablation)
    ax = axes[2]
    _style_ax(ax)
    lbls_c = ["S_splice en\ncrip. 5'", "S_splice en\ncrip. 3'", "Steering\nsplice-aleat.", "Ablacion GP\nLOEUF<=0.35", "Ablacion GP\nLOEUF>=1.0"]
    vals_c = [
        m14["val_s_splice_rescue_on_cry5"],
        m14["val_s_splice_rescue_on_cry3"],
        m14["val_steer_splice_minus_rand_dll"],
        m14["val_ablate_gene_shift_ben_lo"],
        m14["val_ablate_gene_shift_ben_hi"],
    ]
    cols_c = [C_RED, C_BLUE, C_PURPLE, C_AMBER, C_GRAY]
    bars_c = ax.bar(np.arange(len(lbls_c)), vals_c, color=cols_c, width=0.62, edgecolor="#1e293b", lw=0.7)
    ax.axhline(0, color="#334155", lw=0.9)
    for b, v in zip(bars_c, vals_c, strict=True):
        va = "bottom" if v >= 0 else "top"
        off = 0.04 * max(0.5, float(np.max(np.abs(vals_c)))) * (1 if v >= 0 else -1)
        ax.text(b.get_x() + b.get_width() / 2, v + off, f"{v:+.2f}", ha="center", va=va, fontsize=7.8, fontweight="bold")
    span = max(0.5, float(np.max(np.abs(vals_c))) * 1.35)
    ax.set_ylim(-span, span)
    ax.set_xticks(np.arange(len(lbls_c)))
    ax.set_xticklabels(lbls_c, fontsize=7.5)
    ax.set_ylabel("Desplazamiento causal ΔLL (nats)")
    ax.set_title(f"C. Intervenciones secundarias\nmax_id_err = {m14['max_identity_abs_err']:.1e}", fontsize=10.0, fontweight="bold")

    fig.suptitle("cs14 — Intervencion causal quirurgica en Capa 26→31 de Evo 2 7B (error-preserving SAE)", fontsize=12.5, fontweight="bold", y=1.03)
    fig.tight_layout()
    _save(fig, out_path)


def make_fig4_cs15(m15: dict[str, Any], audit15: dict[str, Any], out_path: Path) -> None:
    """Deep-exonic cryptic 5' vs 3' asymmetry & zero-shot Evo 2 vs supervised EVEE."""
    fig, axes = plt.subplots(1, 2, figsize=(13.2, 4.8))
    fig.patch.set_facecolor("white")

    # Panel A: Cryptic 5' vs 3' asymmetry
    ax = axes[0]
    _style_ax(ax)
    metrics_a = ["Tasa patog.\nClinVar (%)", "Dano Evo 2 7B\n(-ΔLL, nats)", "EVEE medio\n(x100)"]
    c5 = [m15["val_c5_pat_rate"] * 100.0, m15["val_c5_mean_dmg7b"], m15["val_c5_mean_evee"] * 100.0]
    c3 = [m15["val_c3_pat_rate"] * 100.0, m15["val_c3_mean_dmg7b"], m15["val_c3_mean_evee"] * 100.0]
    # Plot twin-axis cleanly: Panel A = ΔLL + patog side by side using normalized or 2 mini axes
    x = np.arange(2)
    w = 0.34
    ax.bar(x - w / 2, [m15["val_c5_mean_dmg7b"], m15["val_c5_pat_rate"] * 25.0], width=w, color=C_RED, edgecolor="#1e293b", lw=0.7, label=f"Criptico 5' donador (n={m15['val_n_c5']})")
    ax.bar(x + w / 2, [m15["val_c3_mean_dmg7b"], m15["val_c3_pat_rate"] * 25.0], width=w, color=C_BLUE, edgecolor="#1e293b", lw=0.7, label=f"Criptico 3' aceptor (n={m15['val_n_c3']})")
    ax.text(0 - w / 2, c5[1] + 0.4, f"{c5[1]:.2f}\nnats", ha="center", va="bottom", fontsize=8.0, fontweight="bold")
    ax.text(0 + w / 2, c3[1] + 0.4, f"{c3[1]:.2f}\nnats", ha="center", va="bottom", fontsize=8.0, fontweight="bold")
    ax.text(1 - w / 2, c5[0] / 4 + 0.4, f"{c5[0]:.1f}%", ha="center", va="bottom", fontsize=8.0, fontweight="bold")
    ax.text(1 + w / 2, c3[0] / 4 + 0.4, f"{c3[0]:.1f}%", ha="center", va="bottom", fontsize=8.0, fontweight="bold")
    ax.set_xticks(x)
    ax.set_xticklabels([f"Dano zero-shot 7B\n(Δ={m15['val_c5_minus_c3_dll7b_damage']:+.2f} nats, p={m15['val_c5_minus_c3_dmg7b_p']:.4f})", f"Patogenicidad ClinVar\n(Δ={m15['val_c5_minus_c3_pat_rate']*100:+.1f} pp, escala x25)"], fontsize=8.5)
    ax.set_ylim(0, 22.5)
    ax.set_ylabel("Magnitud (nats; tasa escalada a 25)")
    ax.set_title("A. Asimetria criptica en exon profundo (>10 pb)\nDonador 5' vs Aceptor 3' (sin tracto polipirimidinico)", fontsize=10.5, fontweight="bold")
    ax.legend(fontsize=8.2, frameon=True, facecolor="white", loc="upper right")
    _ = metrics_a

    # Panel B: Benign -LOEUF Spearman rho across models/readouts (solves cs09!)
    ax = axes[1]
    _style_ax(ax)
    aw = audit15["alt_dll_window_benign_rho"]
    lbls_b = ["EVEE\nsupervisado", "Evo 2 7B\nzero-shot ΔLL", "Evo 2 7B\nlocal32", "Evo 2 7B\nsolo SNV", "Evo 2 1B\nzero-shot ΔLL", "Aleatorio 1B\n(Hurwitz)"]
    vals_b = [
        m15["val_benign_evee_cluster_loeuf_rho"],
        m15["val_benign_zeroshot7b_cluster_loeuf_rho"],
        aw["zs7_local32"],
        aw["zs7_snv"],
        m15["val_benign_zeroshot1b_cluster_loeuf_rho"],
        m15["val_benign_rand1b_cluster_loeuf_rho"],
    ]
    cols_b = [C_AMBER, C_TEAL, C_BLUE, "#3b82f6", C_PURPLE, C_GRAY]
    bars_b = ax.bar(np.arange(len(lbls_b)), vals_b, color=cols_b, width=0.62, edgecolor="#1e293b", lw=0.7)
    for b, v in zip(bars_b, vals_b, strict=True):
        ax.text(b.get_x() + b.get_width() / 2, v + 0.008, f"{v:.3f}", ha="center", va="bottom", fontsize=8.0, fontweight="bold")
    ax.axhline(0, color="#334155", lw=0.9)
    ax.set_xticks(np.arange(len(lbls_b)))
    ax.set_xticklabels(lbls_b, fontsize=7.8)
    ax.set_ylim(-0.04, 0.28)
    ax.set_ylabel("Spearman rho vs -gnomAD LOEUF (clusters benignos)")
    ax.set_title(f"B. Origen del prior genico de cs09 en benignas\nEVEE - zs7 = {m15['val_benign_evee_minus_zeroshot7b_loeuf_rho']:+.3f} (p={m15['val_benign_evee_vs_zeroshot7b_perm_p']:.3f})", fontsize=10.5, fontweight="bold")

    fig.suptitle("cs15 — Asimetria 5' vs 3' en splicing criptico y origen preentrenado del sesgo genico", fontsize=12.5, fontweight="bold", y=1.03)
    fig.tight_layout()
    _save(fig, out_path)


def make_fig5_synthesis(
    scorecard: list[dict[str, Any]],
    audit: dict[str, Any],
    out_path: Path,
) -> None:
    """Overall Popperian scorecard & adversarial robustness summary."""
    fig, axes = plt.subplots(1, 2, figsize=(13.5, 4.6))
    fig.patch.set_facecolor("white")

    # Panel A: Passed vs falsified pre-registered criteria
    ax = axes[0]
    _style_ax(ax)
    ids = [r["short_id"] for r in scorecard]
    passed = [r["n_passed"] for r in scorecard]
    failed = [r["n_failed"] for r in scorecard]
    x = np.arange(len(ids))
    ax.bar(x, passed, color=C_GREEN, width=0.55, edgecolor="#1e293b", lw=0.7, label="Criterios superados")
    ax.bar(x, failed, bottom=passed, color=C_RED, width=0.55, edgecolor="#1e293b", lw=0.7, label="Criterios refutados")
    for i, (p, f, st) in enumerate(zip(passed, failed, [r["verdict"] for r in scorecard], strict=True)):
        ax.text(i, p + f + 0.15, f"{p}/{p+f}\n{st}", ha="center", va="bottom", fontsize=8.0, fontweight="bold",
                color=C_GREEN if f == 0 else C_RED)
    ax.set_xticks(x)
    ax.set_xticklabels(ids, fontsize=8.5)
    ax.set_ylim(0, 7.6)
    ax.set_ylabel("Numero de criterios preregistrados")
    ax.set_title("A. Marcador popperiano estricto (cs12-cs15)\nHipotesis congeladas antes de validacion", fontsize=10.5, fontweight="bold")
    ax.legend(fontsize=8.0, frameon=True, facecolor="white", loc="upper right")

    # Panel B: LOCO jackknife & strand invariance summary
    ax = axes[1]
    _style_ax(ax)
    a12 = audit["cs12"]["loco_e7_l26_gene_prior_rho"]
    a14 = audit["cs14"]["loco_canon_rescue_over_rand"]
    a15 = audit["cs15"]["loco_benign_evee_minus_zs7_rho"]
    lbls = ["cs12\nL26 GP rho\n(+/-)", "cs14\nRescate-rand\n(nats)", "cs15\nEVEE-zs7\n(rho)", "cs12\nHebra +\n(rho)", "cs12\nHebra -\n(rho)"]
    mids = [a12["full"], a14["full"] / 5.0 if abs(a14["full"]) > 1.0 else a14["full"], a15["full"], audit["cs12"]["strand_invariance_rho"]["+"], audit["cs12"]["strand_invariance_rho"]["-"]]
    scale_note = " (÷5)" if abs(a14["full"]) > 1.0 else ""
    errs_lo = [a12["full"] - a12["min"], (a14["full"] - a14["min"]) / (5.0 if abs(a14["full"]) > 1.0 else 1.0), a15["full"] - a15["min"], 0.0, 0.0]
    errs_hi = [a12["max"] - a12["full"], (a14["max"] - a14["full"]) / (5.0 if abs(a14["full"]) > 1.0 else 1.0), a15["max"] - a15["full"], 0.0, 0.0]
    lbls[1] = f"cs14\nRescate-rand\n(nats{scale_note})"
    cols = [C_AMBER, C_TEAL, C_BLUE, C_PURPLE, "#8b5cf6"]
    ax.bar(np.arange(len(lbls)), mids, color=cols, width=0.58, edgecolor="#1e293b", lw=0.7)
    ax.errorbar(np.arange(len(lbls)), mids, yerr=[errs_lo, errs_hi], fmt="none", ecolor="#0f172a", capsize=5, lw=1.4)
    for i, (mv, raw_v) in enumerate(zip(mids, [a12["full"], a14["full"], a15["full"], audit["cs12"]["strand_invariance_rho"]["+"], audit["cs12"]["strand_invariance_rho"]["-"]], strict=True)):
        off = 0.02 if mv >= 0 else -0.02
        va = "bottom" if mv >= 0 else "top"
        ax.text(i, mv + off, f"{raw_v:.3f}", ha="center", va=va, fontsize=8.0, fontweight="bold")
    ax.axhline(0, color="#334155", lw=0.9)
    ax.set_xticks(np.arange(len(lbls)))
    ax.set_xticklabels(lbls, fontsize=7.8)
    ax.set_ylabel("Estimacion (intervalo LOCO jackknife)")
    ax.set_title("B. Auditoria adversarial independiente\nJackknife LOCO e invariancia de hebra (+/-)", fontsize=10.5, fontweight="bold")

    fig.suptitle("Sintesis de Campana 3 — Rigor popperiano, estabilidad LOCO e invariancia biologica", fontsize=12.5, fontweight="bold", y=1.03)
    fig.tight_layout()
    _save(fig, out_path)


def main() -> int:
    repo_root = find_repo_root(Path(__file__).resolve())
    proc = repo_root / "data" / "processed" / "campaign03"
    fig_dir = repo_root / "reports" / "campaign03" / "figures"
    fig_dir.mkdir(parents=True, exist_ok=True)

    cs_map = {
        "cs12": "cs12_evo2_layer_circuit_anatomy",
        "cs13": "cs13_evo2_sae_monosemantic_dissection",
        "cs14": "cs14_evo2_causal_sae_ablation_and_patching",
        "cs15": "cs15_evo2_splicing_5ss_vs_3ss_and_evee_probe_deconfounding",
    }
    metrics = {k: json.loads((repo_root / "case_studies" / v / "metrics.json").read_text(encoding="utf-8")) for k, v in cs_map.items()}
    cal = json.loads((proc / "calibration_gate.json").read_text(encoding="utf-8"))
    audit = json.loads((proc / "independent_validation_audit.json").read_text(encoding="utf-8"))

    scorecard = []
    for short, cid in cs_map.items():
        cs_dir = repo_root / "case_studies" / cid
        hyp = yaml.safe_load((cs_dir / "hypothesis.yaml").read_text(encoding="utf-8"))
        rej_p = cs_dir / "rejected_hypotheses.yaml"
        n_crit = len(hyp["falsification_criteria"])
        if rej_p.is_file():
            rej = yaml.safe_load(rej_p.read_text(encoding="utf-8")).get("rejected_hypotheses", [])
            n_fail = len(rej)
            verdict = "REFUTADA"
            trig = [r["falsified_by_criterion"] for r in rej]
        else:
            n_fail = 0
            verdict = "CORROBORADA"
            trig = []
        claims = yaml.safe_load((cs_dir / "claims.yaml").read_text(encoding="utf-8")).get("claims", [])
        scorecard.append({
            "short_id": short,
            "case_study_id": cid,
            "claim_type": hyp["claim_type"],
            "n_criteria": n_crit,
            "n_passed": n_crit - n_fail,
            "n_failed": n_fail,
            "verdict": verdict,
            "n_claims": len(claims),
            "triggered": trig,
        })

    make_fig1_cs12(metrics["cs12"], fig_dir / "fig1_cs12_layer_circuit_anatomy.png")
    make_fig2_cs13(metrics["cs13"], cal, fig_dir / "fig2_cs13_sae_monosemantic_map.png")
    make_fig3_cs14(metrics["cs14"], fig_dir / "fig3_cs14_causal_sae_interventions.png")
    make_fig4_cs15(metrics["cs15"], audit["cs15"], fig_dir / "fig4_cs15_cryptic_5ss_vs_3ss_and_zeroshot_vs_evee.png")
    make_fig5_synthesis(scorecard, audit, fig_dir / "fig5_campaign03_synthesis_and_audit.png")

    summary = {
        "scorecard": scorecard,
        "calibration_summary": {
            "hg38_match": f"{cal['hg38_ref_check']['n_match']}/{cal['hg38_ref_check']['n_total']}",
            "sae_r2_grch38_per_token": cal["sae_calibration"]["grch38_20exon_recon"]["per_token_topk"]["r2"],
            "f25666_auroc": cal["sae_calibration"]["anchors"]["f25666_exon_end_5ss"]["auroc"],
            "f25666_offset": cal["sae_calibration"]["anchors"]["f25666_exon_end_5ss"]["argmax_offset_from_exon_end"],
            "f1050_offset": cal["sae_calibration"]["anchors"]["f1050_exon_start_3ss"]["argmax_offset_from_exon_start"],
        },
        "cs12_key": {k: v for k, v in metrics["cs12"].items() if k not in ("curves_7b", "curves_1b")},
        "cs13_key": {k: v for k, v in metrics["cs13"].items() if not k.startswith("per_feature")},
        "cs14_key": metrics["cs14"],
        "cs15_key": metrics["cs15"],
        "audit": audit,
    }
    (repo_root / "reports" / "campaign03" / "summary_tables.json").write_text(
        json.dumps(summary, indent=2) + "\n", encoding="utf-8"
    )
    print(f"[DONE] Generated 5 deterministic PNGs in {fig_dir} and summary_tables.json")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
