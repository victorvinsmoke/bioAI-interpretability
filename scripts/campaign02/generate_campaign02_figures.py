#!/usr/bin/env python3
"""Generate deterministic 200-DPI publication figures and summary tables for Campaign 02."""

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
import pandas as pd

from bioai_interp.protocol import find_repo_root

# Okabe-Ito colorblind-safe palette
C_BLUE = "#0072B2"
C_ORANGE = "#D55E00"
C_GREEN = "#009E73"
C_SKY = "#56B4E9"
C_GOLD = "#E69F00"
C_PURPLE = "#CC79A7"
C_GRAY = "#6B7280"
C_DARK = "#1F2937"


def _style_ax(ax: plt.Axes) -> None:
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.spines["left"].set_color("#9CA3AF")
    ax.spines["bottom"].set_color("#9CA3AF")
    ax.grid(axis="y", linestyle="--", linewidth=0.6, alpha=0.35, color="#9CA3AF")
    ax.set_axisbelow(True)


def fig1_cs07(m7: dict[str, Any], out_path: Path) -> None:
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.6, 4.8), dpi=200)
    fig.patch.set_facecolor("white")

    # Panel A: Causal |dLL| near (<=5A) - distal (>10A)
    labels = [
        "LigandMPNN\n(holo vs apo)",
        "LigandMPNN\n(ligand_only)",
        "ProteinMPNN\n(oligomer_only)",
        "LigandMPNN\n(pesos aleat.)",
        "ProteinMPNN\n(ligand_only)*",
    ]
    vals = [
        m7["val_holo_causal_dll_shift_near_minus_distal"],
        m7["val_lig_only_near_minus_distal"],
        m7["val_olig_only_pmpnn_near_minus_distal"],
        m7["random_weights_untrained_mean"],
        m7["val_proteinmpnn_ligand_only_max_abs_diff"],
    ]
    colors = [C_BLUE, C_SKY, C_GREEN, C_GRAY, C_DARK]
    x = np.arange(len(labels))
    bars = ax1.bar(x, vals, color=colors, width=0.62, edgecolor="white", linewidth=0.8)
    ax1.axhline(0, color=C_DARK, linewidth=0.8)
    ax1.set_xticks(x)
    ax1.set_xticklabels(labels, fontsize=8.3)
    ax1.set_ylabel("Δ|ΔLL| emparejado por RSA (≤5 Å − >10 Å, nats)", fontsize=9.2)
    ax1.set_title("A. Intervención causal sobre contexto 3D\n(espalda y orden de decodificación fijos)", fontsize=10.5, fontweight="bold", pad=10)
    ax1.set_ylim(-0.1, 1.82)
    for b, v in zip(bars, vals, strict=True):
        ax1.text(b.get_x() + b.get_width() / 2, v + 0.04, f"{v:.3f}", ha="center", va="bottom", fontsize=8.2, fontweight="bold", color=C_DARK)
    ax1.text(0.02, 0.93, "*Máx. dif. absoluta (control negativo exacto)", transform=ax1.transAxes, fontsize=7.6, color=C_GRAY)
    _style_ax(ax1)

    # Panel B: Paired held-out validation proteins (derr_act vs derr_exp at <=5A)
    pv = m7["val_paired_proteins_summary"]
    prots = sorted(pv.keys())
    p_short = [p.split("_")[0] for p in prots]
    d_act = [pv[p]["near_derr_act"] for p in prots]
    d_exp = [pv[p]["near_derr_exp"] for p in prots]
    xp = np.arange(len(prots))
    w = 0.34
    ax2.bar(xp - w / 2, d_act, width=w, color=C_GREEN, label="Actividad / Unión (≤5 Å)")
    ax2.bar(xp + w / 2, d_exp, width=w, color=C_ORANGE, label="Expresión / Estabilidad (≤5 Å)")
    ax2.axhline(0, color=C_DARK, linewidth=0.9)
    ax2.set_xticks(xp)
    ax2.set_xticklabels([f"{s}\n(n={pv[p]['n_near_5A']})" for s, p in zip(p_short, prots, strict=True)], fontsize=8.5)
    ax2.set_ylabel("Reducción de error |apo| − |holo| (z)", fontsize=9.2)
    ax2.set_title("B. Efecto doble filo en proteínas emparejadas\n(Δglobal=+0.133, p=0.108 → refutada al umbral 0.05)", fontsize=10.5, fontweight="bold", pad=10)
    ax2.set_ylim(-0.68, 0.36)
    ax2.legend(frameon=False, fontsize=8.2, loc="lower left")
    for i, (a, e) in enumerate(zip(d_act, d_exp, strict=True)):
        ax2.text(xp[i] - w / 2, a + (0.015 if a >= 0 else -0.02), f"{a:+.2f}", ha="center", va="bottom" if a >= 0 else "top", fontsize=7.0, color=C_DARK)
        ax2.text(xp[i] + w / 2, e + (0.015 if e >= 0 else -0.02), f"{e:+.2f}", ha="center", va="bottom" if e >= 0 else "top", fontsize=7.0, color=C_DARK)
    _style_ax(ax2)

    fig.tight_layout(pad=2.0)
    fig.savefig(out_path, dpi=200, bbox_inches="tight")
    plt.close(fig)


def fig2_cs08(m8: dict[str, Any], out_path: Path) -> None:
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.6, 4.8), dpi=200)
    fig.patch.set_facecolor("white")

    # Panel A: 2x2 factorial (IDR vs Struct x HighGap vs LowGap)
    cats = ["IDR\nGaps ≥50%", "Estructurado\nGaps ≥50%", "IDR\nGaps <20%", "Estructurado\nGaps <20%"]
    vals = [
        m8["val_cell_idr_highgap_esmc_gemme"],
        m8["val_cell_struct_highgap_esmc_gemme"],
        m8["val_cell_idr_lowgap_esmc_gemme"],
        m8["val_cell_struct_lowgap_esmc_gemme"],
    ]
    colors = [C_ORANGE, C_BLUE, C_GOLD, C_SKY]
    x = np.arange(len(cats))
    bars = ax1.bar(x, vals, color=colors, width=0.60, edgecolor="white")
    ax1.axhline(0, color=C_DARK, linewidth=0.9)
    ax1.set_xticks(x)
    ax1.set_xticklabels(cats, fontsize=8.8)
    ax1.set_ylabel("Ventaja media ESMC-600M sobre GEMME (z)", fontsize=9.2)
    ax1.set_title("A. Diseño factorial 2×2 en validación\n(la brecha sigue a los gaps, no al desorden)", fontsize=10.5, fontweight="bold", pad=10)
    ax1.set_ylim(-0.12, 0.27)
    for b, v in zip(bars, vals, strict=True):
        ax1.text(b.get_x() + b.get_width() / 2, v + (0.008 if v >= 0 else -0.009), f"{v:+.3f}", ha="center", va="bottom" if v >= 0 else "top", fontsize=8.4, fontweight="bold", color=C_DARK)
    _style_ax(ax1)

    # Panel B: Paired within-cluster highgap-lowgap & controls
    p_labels = [
        "ESMC > GEMME\n(estructurado)",
        "ESMC > EVE\n(estructurado)",
        "ESM2 > GEMME\n(estructurado)",
        "Focus lower−upper\n(estruct. GEMME)",
        "Residual IDR−Struct\n(gaps <20%)",
        "Control pesos\naleat. (sec vs sec)",
    ]
    p_vals = [
        m8["val_struct_highgap_minus_lowgap_esmc_over_gemme"],
        m8["val_struct_highgap_minus_lowgap_esmc_over_eve"],
        m8["val_struct_highgap_minus_lowgap_esm2_over_gemme"],
        m8["val_struct_focus_lower_minus_upper_esmc_over_gemme"],
        m8["val_idr_lowgap_minus_struct_lowgap_esmc_over_gemme"],
        m8["random_weights_untrained_mean"],
    ]
    p_cols = [C_BLUE, C_GREEN, C_SKY, C_PURPLE, C_GOLD, C_GRAY]
    y = np.arange(len(p_labels))[::-1]
    bars2 = ax2.barh(y, p_vals, color=p_cols, height=0.58)
    ax2.axvline(0, color=C_DARK, linewidth=0.9)
    ax2.axvline(0.05, color=C_ORANGE, linestyle=":", linewidth=1.1, label="Umbral prereg. (+0.05)")
    ax2.set_yticks(y)
    ax2.set_yticklabels(p_labels, fontsize=8.3)
    ax2.set_xlabel("Diferencia emparejada por clúster de homología (z)", fontsize=9.2)
    ax2.set_title("B. Replicación entre arquitecturas (CORROBORADA)\n(todos los criterios y 5/5 controles superados)", fontsize=10.5, fontweight="bold", pad=10)
    ax2.set_xlim(-0.08, 0.24)
    ax2.legend(frameon=False, fontsize=8.0, loc="lower right")
    for b, v in zip(bars2, p_vals, strict=True):
        ax2.text(v + (0.005 if v >= 0 else -0.005), b.get_y() + b.get_height() / 2, f"{v:+.3f}", va="center", ha="left" if v >= 0 else "right", fontsize=8.0, fontweight="bold", color=C_DARK)
    _style_ax(ax2)

    fig.tight_layout(pad=2.0)
    fig.savefig(out_path, dpi=200, bbox_inches="tight")
    plt.close(fig)


def fig3_cs09(m9: dict[str, Any], repo_root: Path, out_path: Path) -> None:
    df = pd.read_csv(repo_root / "data/processed/campaign02/clinvar_c2_features.csv.gz")
    vb = df[(df["split"] == "validation") & (df["label"] == 0) & (df["dist_to_splice_bp"] > 10.0)]
    vc = vb["gene_name"].value_counts()
    vb5 = vb[vb["gene_name"].isin(vc[vc >= 5].index)]
    g = vb5.groupby("gene_name", as_index=False).agg(
        cl=("gene_homology_cluster", "first"),
        diff=("dna_minus_protein_pct", "mean"),
        loeuf=("gnomad_loeuf", "first"),
        mis_z=("gnomad_mis_z", "first"),
    ).groupby("cl", as_index=False)[["diff", "loeuf", "mis_z"]].mean()
    g = g.dropna(subset=["loeuf"])

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.6, 4.8), dpi=200)
    fig.patch.set_facecolor("white")

    # Panel A: Cluster-level scatter benign (Evo2 - Prot) vs gnomAD LOEUF
    ax1.scatter(g["loeuf"], g["diff"], alpha=0.62, s=30, color=C_BLUE, edgecolors="white", linewidth=0.35)
    z = np.polyfit(g["loeuf"], g["diff"], 1)
    xs = np.linspace(float(g["loeuf"].min()), float(g["loeuf"].max()), 100)
    ax1.plot(xs, z[0] * xs + z[1], color=C_ORANGE, linewidth=2.0, linestyle="-")
    ax1.axhline(0, color=C_GRAY, linestyle="--", linewidth=0.8)
    ax1.set_xlabel("gnomAD v4.1 LOEUF (menor = gen más constreñido)", fontsize=9.2)
    ax1.set_ylabel("Sesgo benigno medio (pct Evo 2 − pct Proteína)", fontsize=9.2)
    ax1.set_title(
        f"A. Sesgo de Evo 2 en variantes benignas vs LOEUF\n(n={m9['val_n_benign_clusters_ge5']} clústeres; −ρ={m9['val_benign_diff_vs_loeuf_neg_rho']:.3f}, p={m9['val_cluster_label_shuffle_p']:.3f}*)",
        fontsize=10.3, fontweight="bold", pad=10,
    )
    ax1.text(
        0.03, 0.90,
        f"mis_z: ρ={m9['val_benign_diff_vs_mis_z_rho']:+.3f} (p={m9['val_benign_diff_vs_mis_z_p']:.3f})\nR² lift={m9['composition_null_r2_lift']:+.3f} (p={m9['composition_null_p']:.3f})",
        transform=ax1.transAxes, fontsize=7.9, color=C_DARK,
        bbox={"boxstyle": "round,pad=0.3", "facecolor": "#F8FAFC", "edgecolor": "#CBD5E1"},
    )
    _style_ax(ax1)

    # Panel B: Raw vs Benign-LOO deconfounded AUROC
    cats = ["Evo 2\n(global)", "Evo 2\n(−media benigna)", "Proteína\n(global)", "Proteína\n(−media benigna)"]
    vals = [
        m9["val_auroc_evo2_raw"],
        m9["val_auroc_evo2_benign_loo_deconf"],
        m9["val_auroc_prot_raw"],
        m9["val_auroc_prot_benign_loo_deconf"],
    ]
    colors = [C_ORANGE, "#F29E74", C_BLUE, C_SKY]
    x = np.arange(len(cats))
    bars = ax2.bar(x, vals, color=colors, width=0.58)
    ax2.set_xticks(x)
    ax2.set_xticklabels(cats, fontsize=8.6)
    ax2.set_ylabel("AUROC en ClinVar exónico profundo (>10 pb)", fontsize=9.2)
    ax2.set_ylim(0.86, 0.975)
    ax2.set_title(
        f"B. Asimetría al descontar la línea base benigna\n(ΔProt−ΔEvo2 = +{m9['val_deconf_auroc_asymmetry_prot_minus_evo2']:.4f}; n={m9['val_deconf_n_variants']:,} var.)",
        fontsize=10.3, fontweight="bold", pad=10,
    )
    for b, v in zip(bars, vals, strict=True):
        ax2.text(b.get_x() + b.get_width() / 2, v + 0.0025, f"{v:.4f}", ha="center", va="bottom", fontsize=8.1, fontweight="bold", color=C_DARK)
    ax2.text(0.03, 0.05, "*Refutada por p_perm(LOEUF)=0.060 ≥ 0.05", transform=ax2.transAxes, fontsize=7.6, color=C_GRAY)
    _style_ax(ax2)

    fig.tight_layout(pad=2.0)
    fig.savefig(out_path, dpi=200, bbox_inches="tight")
    plt.close(fig)


def fig4_cs10(m10: dict[str, Any], out_path: Path) -> None:
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.6, 4.8), dpi=200)
    fig.patch.set_facecolor("white")

    # Panel A: Functional cryptic splice creation rates (alt>=5 & alt>=6, delta>=2)
    groups = ["DNA_win\n(patog., n=874)", "Prot_win\n(patog., n=968)", "Benignas\n(n=9,962)"]
    r5 = [
        100.0 * m10["val_dna_win_cryptic_ge5_rate"],
        100.0 * m10["val_prot_win_cryptic_ge5_rate"],
        100.0 * m10["val_benign_cryptic_ge5_rate"],
    ]
    r6 = [
        100.0 * m10["val_dna_win_cryptic_ge6_rate"],
        100.0 * m10["val_prot_win_cryptic_ge6_rate"],
        100.0 * m10["val_benign_cryptic_ge6_rate"],
    ]
    x = np.arange(len(groups))
    w = 0.34
    b1 = ax1.bar(x - w / 2, r5, width=w, color=C_SKY, label="MaxEnt alt ≥ 5, Δ ≥ 2")
    b2 = ax1.bar(x + w / 2, r6, width=w, color=C_BLUE, label="MaxEnt alt ≥ 6, Δ ≥ 2")
    ax1.set_xticks(x)
    ax1.set_xticklabels(groups, fontsize=8.8)
    ax1.set_ylabel("% variantes con sitio críptico de novo", fontsize=9.2)
    ax1.set_title("A. Splicing críptico exónico profundo (REFUTADA)\n(control pos. ≤3 pb: ΔMaxEnt5 = −1.33)", fontsize=10.3, fontweight="bold", pad=10)
    ax1.set_ylim(0, 6.0)
    ax1.legend(frameon=False, fontsize=8.2)
    for bars in (b1, b2):
        for b in bars:
            v = b.get_height()
            ax1.text(b.get_x() + b.get_width() / 2, v + 0.12, f"{v:.2f}%", ha="center", va="bottom", fontsize=7.9, fontweight="bold", color=C_DARK)
    ax1.text(
        0.03, 0.72,
        f"OR vs Benign = {m10['val_or_dna_win_vs_benign']:.2f} (p_cl={m10['val_cluster_label_shuffle_p']:.3f})\nOR vs Prot_win = {m10['val_or_dna_win_vs_prot_win']:.2f} (p={m10['val_fisher_p_dna_win_vs_prot_win']:.3f})\nR² lift = {m10['composition_null_r2_lift']:+.4f}",
        transform=ax1.transAxes, fontsize=7.7, color=C_DARK,
        bbox={"boxstyle": "round,pad=0.3", "facecolor": "#FEF2F2", "edgecolor": "#FECACA"},
    )
    _style_ax(ax1)

    # Panel B: Gerasimavicius non-LoF (GoF/DN) share across deep-exonic quadrants
    gq = ["DNA_win\n(n=78)", "Both_right\n(n=838)", "Prot_win\n(n=128)"]
    gv = [
        100.0 * m10["val_gera_dna_win_non_lof_frac"],
        100.0 * m10["val_gera_both_right_non_lof_frac"],
        100.0 * m10["val_gera_prot_win_non_lof_frac"],
    ]
    bars_g = ax2.bar(np.arange(len(gq)), gv, color=[C_ORANGE, C_GRAY, C_GREEN], width=0.56)
    ax2.set_xticks(np.arange(len(gq)))
    ax2.set_xticklabels(gq, fontsize=9.0)
    ax2.set_ylabel("% variantes en genes no-LoF (GoF / DN)", fontsize=9.2)
    ax2.set_ylim(0, 82)
    ax2.set_title(
        f"B. Mecanismos Gerasimavicius 2022 ({m10['val_gera_n_genes']} genes val.)\n(sin enriquecimiento GoF/DN en DNA_win; p={m10['val_gera_fisher_p']:.3f})",
        fontsize=10.3, fontweight="bold", pad=10,
    )
    for b, v in zip(bars_g, gv, strict=True):
        ax2.text(b.get_x() + b.get_width() / 2, v + 1.5, f"{v:.1f}%", ha="center", va="bottom", fontsize=8.6, fontweight="bold", color=C_DARK)
    _style_ax(ax2)

    fig.tight_layout(pad=2.0)
    fig.savefig(out_path, dpi=200, bbox_inches="tight")
    plt.close(fig)


def fig5_cs11(m11: dict[str, Any], out_path: Path) -> None:
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.6, 4.8), dpi=200)
    fig.patch.set_facecolor("white")

    # Panel A: By assay type (buried core adv GEMME - ESM-IF1)
    order = ["Stability", "Binding", "Expression", "Activity", "OrganismalFitness"]
    es_labels = ["Estabilidad\n(n=21 cl.)", "Unión\n(n=5 cl.)", "Expresión\n(n=7 cl.)", "Actividad\n(n=15 cl.)", "Fitness org.\n(n=26 cl.)"]
    bt = m11["val_by_assay_type"]
    vals = [bt[k]["core_adv_gemme_esmif1"] for k in order]
    cols = [C_ORANGE if v < 0 else C_BLUE for v in vals]
    x = np.arange(len(order))
    bars = ax1.bar(x, vals, color=cols, width=0.60)
    ax1.axhline(0, color=C_DARK, linewidth=0.9)
    ax1.set_xticks(x)
    ax1.set_xticklabels(es_labels, fontsize=8.5)
    ax1.set_ylabel("Ventaja en núcleo enterrado: GEMME − ESM-IF1 (z)", fontsize=9.1)
    ax1.set_title("A. Inversión de modalidad según tipo de ensayo\n(ActFit − Stab = +0.250, p=0.00025*)", fontsize=10.3, fontweight="bold", pad=10)
    ax1.set_ylim(-0.18, 0.22)
    for b, v in zip(bars, vals, strict=True):
        ax1.text(b.get_x() + b.get_width() / 2, v + (0.007 if v >= 0 else -0.008), f"{v:+.3f}", ha="center", va="bottom" if v >= 0 else "top", fontsize=8.1, fontweight="bold", color=C_DARK)
    ax1.text(0.03, 0.05, "*Refutada por R² lift global=0.00054 < 0.005", transform=ax1.transAxes, fontsize=7.6, color=C_GRAY)
    _style_ax(ax1)

    # Panel B: Paired same-protein double dissociation (validation)
    pv = m11["val_paired_proteins_summary"]
    prots = [p for p in sorted(pv) if pv[p]["func_z_dms_act_minus_exp"] is not None]
    p_short = [p.split("_")[0] for p in prots]
    f_d = [pv[p]["func_z_dms_act_minus_exp"] for p in prots]
    c_d = [pv[p]["core_z_dms_act_minus_exp"] for p in prots]
    xp = np.arange(len(prots))
    w = 0.34
    ax2.bar(xp - w / 2, c_d, width=w, color=C_SKY, label="Núcleo enterrado")
    ax2.bar(xp + w / 2, f_d, width=w, color=C_ORANGE, label="Sitios funcionales / holo")
    ax2.axhline(0, color=C_DARK, linewidth=0.9)
    ax2.set_xticks(xp)
    ax2.set_xticklabels(p_short, fontsize=8.8)
    ax2.set_ylabel("z_DMS(Actividad/Unión) − z_DMS(Expresión)", fontsize=9.1)
    ax2.set_title("B. Doble disociación en la misma proteína\n(interacción global = +1.090, p=0.00025)", fontsize=10.3, fontweight="bold", pad=10)
    ax2.set_ylim(-1.22, 0.36)
    ax2.legend(frameon=False, fontsize=8.2, loc="lower right")
    for i, (cd, fd) in enumerate(zip(c_d, f_d, strict=True)):
        ax2.text(xp[i] - w / 2, cd + (0.025 if cd >= 0 else -0.025), f"{cd:+.2f}", ha="center", va="bottom" if cd >= 0 else "top", fontsize=7.2, color=C_DARK)
        ax2.text(xp[i] + w / 2, fd + (0.025 if fd >= 0 else -0.025), f"{fd:+.2f}", ha="center", va="bottom" if fd >= 0 else "top", fontsize=7.2, color=C_DARK)
    _style_ax(ax2)

    fig.tight_layout(pad=2.0)
    fig.savefig(out_path, dpi=200, bbox_inches="tight")
    plt.close(fig)


def main() -> int:
    repo_root = find_repo_root(Path(__file__).resolve())
    out_dir = repo_root / "reports" / "campaign02"
    fig_dir = out_dir / "figures"
    fig_dir.mkdir(parents=True, exist_ok=True)

    m7 = json.loads((repo_root / "case_studies/cs07_causal_holo_mpnn_intervention/metrics.json").read_text(encoding="utf-8"))
    m8 = json.loads((repo_root / "case_studies/cs08_idr_msa_gap_mediation/metrics.json").read_text(encoding="utf-8"))
    m9 = json.loads((repo_root / "case_studies/cs09_clinvar_gene_prior_deconfounding/metrics.json").read_text(encoding="utf-8"))
    m10 = json.loads((repo_root / "case_studies/cs10_deep_exonic_cryptic_splice_and_gof/metrics.json").read_text(encoding="utf-8"))
    m11 = json.loads((repo_root / "case_studies/cs11_assay_vs_evolution_misalignment/metrics.json").read_text(encoding="utf-8"))
    audit = json.loads((repo_root / "data/processed/campaign02/independent_validation_audit.json").read_text(encoding="utf-8"))

    fig1_cs07(m7, fig_dir / "fig1_cs07_causal_holo_mpnn.png")
    fig2_cs08(m8, fig_dir / "fig2_cs08_idr_msa_gap_mediation.png")
    fig3_cs09(m9, repo_root, fig_dir / "fig3_cs09_clinvar_gene_prior.png")
    fig4_cs10(m10, fig_dir / "fig4_cs10_cryptic_splice_and_gof.png")
    fig5_cs11(m11, fig_dir / "fig5_cs11_assay_vs_evolution.png")

    summary: dict[str, Any] = {
        "cs07": m7,
        "cs08": m8,
        "cs09": m9,
        "cs10": m10,
        "cs11": m11,
        "audit": audit,
    }
    (out_dir / "summary_tables.json").write_text(json.dumps(summary, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(f"Generated 5 figures + summary_tables.json under {out_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
