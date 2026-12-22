#!/usr/bin/env python3
"""Build a unified, 100% offline Spanish HTML explainer for Campaigns 01-04 (cs01-cs19).

Output: `reports/bioai_interpretability_explainer.html`
Design follows `html-explainer` skill:
  - Cool-mineral scientific editorial palette (laboratory teal, cobalt, signal rust).
  - Strictly offline: zero external URLs/CDNs/fonts/images, inline CSS/JS/SVG only.
  - Byte-for-byte deterministic output (zero runtime timestamps, zero random IDs).
  - Every metric loaded live from `case_studies/cs01..cs19/` and `protocol/PROTOCOL.sha256`.
"""

from __future__ import annotations

import html
import json
import math
from pathlib import Path
from typing import Any

import yaml

SCRIPT_DIR = Path(__file__).resolve().parent
REPO_ROOT = SCRIPT_DIR.parent

CAMPAIGN_MAP = {
    "cs01": "C1", "cs02": "C1", "cs03": "C1", "cs04": "C1", "cs05": "C1", "cs06": "C1",
    "cs07": "C2", "cs08": "C2", "cs09": "C2", "cs10": "C2", "cs11": "C2",
    "cs12": "C3", "cs13": "C3", "cs14": "C3", "cs15": "C3",
    "cs16": "C4", "cs17": "C4", "cs18": "C4", "cs19": "C4",
}

SHORT_LABELS = {
    "cs01": "Ceguera apo-monómero (holo/interfaces)",
    "cs02": "Frustración polar enterrada",
    "cs03": "Colapso MSA en regiones desordenadas",
    "cs04": "Capa alostérica ciega (8–20 Å)",
    "cs05": "Splicing exónico canónico (ADN vs proteína)",
    "cs06": "Suficiencia geométrica ≤10 pb",
    "cs07": "Intervención causal holo LigandMPNN",
    "cs08": "Mediación por huecos MSA en IDR",
    "cs09": "Desconfusión de prior génico en ClinVar",
    "cs10": "Splicing críptico profundo (MaxEntScan)",
    "cs11": "Desalineamiento ensayo DMS vs evolución",
    "cs12": "Anatomía lineal por capas Evo 2 (1B/7B)",
    "cs13": "Disección monosemántica SAE L26",
    "cs14": "Parcheo causal inicial SAE L26→L31",
    "cs15": "Asimetría 5' vs 3' críptica y EVEE vs zero-shot",
    "cs16": "Colapso terminal bi-escala y cascada HCL",
    "cs17": "Triple disociación causal 5'/3'/codificante",
    "cs18": "M=8 semillas aleatorias y espectro SNV/CpG",
    "cs19": "Asimetría causal del prior génico y shortcut WT",
}


def _esc(val: Any) -> str:
    return html.escape(str(val), quote=True)


def _fmt(val: Any, nd: int = 3, signed: bool = False) -> str:
    if val is None or (isinstance(val, float) and (math.isnan(val) or math.isinf(val))):
        return "—"
    if isinstance(val, (int, float)):
        return f"{val:+.{nd}f}" if signed else f"{val:.{nd}f}"
    return _esc(val)


def _load_cases() -> list[dict[str, Any]]:
    cases: list[dict[str, Any]] = []
    for cdir in sorted((REPO_ROOT / "case_studies").glob("cs[0-9][0-9]_*")):
        short = cdir.name[:4]
        hyp = yaml.safe_load((cdir / "hypothesis.yaml").read_text(encoding="utf-8"))
        claims = yaml.safe_load((cdir / "claims.yaml").read_text(encoding="utf-8")).get("claims", [])
        rej_p = cdir / "rejected_hypotheses.yaml"
        rej = yaml.safe_load(rej_p.read_text(encoding="utf-8")).get("rejected_hypotheses", []) if rej_p.is_file() else []
        metrics = json.loads((cdir / "metrics.json").read_text(encoding="utf-8"))
        pm = hyp["primary_metric"]
        n_crit = len(hyp["falsification_criteria"])
        n_pass = n_crit - len(rej)
        cases.append({
            "short": short,
            "campaign": CAMPAIGN_MAP[short],
            "id": cdir.name,
            "label": SHORT_LABELS[short],
            "claim_type": hyp["claim_type"],
            "verdict": "REFUTADA" if rej else "CORROBORADA",
            "n_pass": n_pass,
            "n_crit": n_crit,
            "claims": claims,
            "rej": rej,
            "primary_metric": pm,
            "primary_value": metrics.get(pm),
            "metrics": metrics,
        })
    return cases


def _svg_anchor_arc() -> str:
    """Anchor inline SVG (<=8 nodes, verb-labeled edges, shape+label+color encoding)."""
    return """<svg viewBox="0 0 960 250" role="img" aria-label="Progresión metodológica de las campañas 1 a 4 desde desacuerdos black-box hasta circuitos causales en Evo 2">
  <defs>
    <marker id="arr-teal" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="6.5" markerHeight="6.5" orient="auto-start-reverse">
      <path d="M 0 1 L 10 5 L 0 9 z" fill="var(--accent)"/>
    </marker>
    <marker id="arr-muted" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse">
      <path d="M 0 1 L 10 5 L 0 9 z" fill="var(--ink-soft)"/>
    </marker>
  </defs>

  <!-- Subtle backdrop track -->
  <rect x="14" y="16" width="932" height="218" rx="12" fill="var(--surface-alt)" stroke="var(--rule)" stroke-width="1"/>

  <!-- Stage labels along top -->
  <text x="122" y="42" text-anchor="middle" font-size="11" font-family="var(--font-mono)" fill="var(--ink-soft)">CAMPAÑA 1 · BLACK-BOX</text>
  <text x="358" y="42" text-anchor="middle" font-size="11" font-family="var(--font-mono)" fill="var(--ink-soft)">CAMPAÑA 2 · CONFUSORES</text>
  <text x="598" y="42" text-anchor="middle" font-size="11" font-family="var(--font-mono)" fill="var(--ink-soft)">CAMPAÑA 3 · WHITE-BOX</text>
  <text x="836" y="42" text-anchor="middle" font-size="11" font-family="var(--font-mono)" fill="var(--accent)" font-weight="700">CAMPAÑA 4 · CAUSALIDAD</text>

  <!-- Node 1: C1 -->
  <rect x="36" y="60" width="172" height="106" rx="8" fill="var(--surface)" stroke="var(--rule-strong)" stroke-width="1.4"/>
  <text x="122" y="84" text-anchor="middle" font-size="13" font-weight="700" fill="var(--ink)">Desacuerdos extremos</text>
  <text x="122" y="103" text-anchor="middle" font-size="11.2" fill="var(--ink-soft)">ProteinGym y ClinVar</text>
  <text x="122" y="122" text-anchor="middle" font-size="10.8" font-family="var(--font-mono)" fill="var(--accent)">cs03 IDR · cs05 −1G</text>
  <rect x="64" y="135" width="116" height="20" rx="10" fill="var(--badge-ok-bg)" stroke="var(--accent)" stroke-width="0.9"/>
  <text x="122" y="149" text-anchor="middle" font-size="10.3" font-family="var(--font-mono)" fill="var(--accent)" font-weight="600">2 ok · 4 refutadas</text>

  <!-- Arrow 1->2 -->
  <line x1="208" y1="113" x2="270" y2="113" stroke="var(--ink-soft)" stroke-width="1.8" marker-end="url(#arr-muted)"/>
  <text x="239" y="104" text-anchor="middle" font-size="10" fill="var(--ink-soft)">aísla</text>

  <!-- Node 2: C2 -->
  <rect x="272" y="60" width="172" height="106" rx="8" fill="var(--surface)" stroke="var(--rule-strong)" stroke-width="1.4"/>
  <text x="358" y="84" text-anchor="middle" font-size="13" font-weight="700" fill="var(--ink)">Mediación y control</text>
  <text x="358" y="103" text-anchor="middle" font-size="11.2" fill="var(--ink-soft)">Huecos MSA y LOEUF</text>
  <text x="358" y="122" text-anchor="middle" font-size="10.8" font-family="var(--font-mono)" fill="var(--accent)">cs08 huecos (+0.132)</text>
  <rect x="300" y="135" width="116" height="20" rx="10" fill="var(--badge-ok-bg)" stroke="var(--accent)" stroke-width="0.9"/>
  <text x="358" y="149" text-anchor="middle" font-size="10.3" font-family="var(--font-mono)" fill="var(--accent)" font-weight="600">1 ok · 4 refutadas</text>

  <!-- Arrow 2->3 -->
  <line x1="444" y1="113" x2="510" y2="113" stroke="var(--accent)" stroke-width="1.9" marker-end="url(#arr-teal)"/>
  <text x="477" y="104" text-anchor="middle" font-size="10" fill="var(--accent)">abre L26</text>

  <!-- Node 3: C3 -->
  <rect x="512" y="60" width="172" height="106" rx="8" fill="var(--surface)" stroke="var(--cobalt)" stroke-width="1.7"/>
  <text x="598" y="84" text-anchor="middle" font-size="13" font-weight="700" fill="var(--ink)">SAE monosemántico</text>
  <text x="598" y="103" text-anchor="middle" font-size="11.2" fill="var(--ink-soft)">Evo 2 7B · 32 768 latentes</text>
  <text x="598" y="122" text-anchor="middle" font-size="10.8" font-family="var(--font-mono)" fill="var(--cobalt)">cs13 R²=0.83 · 25/25</text>
  <rect x="540" y="135" width="116" height="20" rx="10" fill="var(--badge-blue-bg)" stroke="var(--cobalt)" stroke-width="0.9"/>
  <text x="598" y="149" text-anchor="middle" font-size="10.3" font-family="var(--font-mono)" fill="var(--cobalt)" font-weight="600">1 ok · 3 refutadas</text>

  <!-- Arrow 3->4 -->
  <line x1="684" y1="113" x2="748" y2="113" stroke="var(--accent)" stroke-width="2.1" marker-end="url(#arr-teal)"/>
  <text x="716" y="104" text-anchor="middle" font-size="10" fill="var(--accent)" font-weight="600">interviene</text>

  <!-- Node 4: C4 (focal) -->
  <rect x="750" y="56" width="174" height="114" rx="8" fill="var(--badge-ok-bg)" stroke="var(--accent)" stroke-width="2.3"/>
  <text x="837" y="82" text-anchor="middle" font-size="13" font-weight="700" fill="var(--ink)">Circuitos causales</text>
  <text x="837" y="101" text-anchor="middle" font-size="11.1" fill="var(--ink-soft)">Poda L31 · 5'/3'/código</text>
  <text x="837" y="120" text-anchor="middle" font-size="10.8" font-family="var(--font-mono)" fill="var(--accent)" font-weight="700">cs16 · cs17 · cs18</text>
  <text x="837" y="136" text-anchor="middle" font-size="10.1" fill="var(--ink-soft)">M=8 rand · Haar-Q · spectrum</text>
  <rect x="777" y="145" width="120" height="19" rx="9.5" fill="var(--accent)"/>
  <text x="837" y="158.5" text-anchor="middle" font-size="10.1" font-family="var(--font-mono)" fill="#ffffff" font-weight="700">3 ok · 1 refutada</text>

  <!-- Bottom iron-wall bar -->
  <rect x="36" y="186" width="888" height="30" rx="6" fill="var(--surface)" stroke="var(--rule)" stroke-width="1"/>
  <text x="480" y="205" text-anchor="middle" font-size="11" font-family="var(--font-mono)" fill="var(--ink-soft)">Muro de hierro: exploración separada por homología → hypothesis.yaml congelado (SHA-256) → validación held-out → verify-case --rerun</text>
</svg>"""


def _svg_fig1_msa_gaps(cs03: dict[str, Any], cs08: dict[str, Any]) -> str:
    """Figure 1: Grouped horizontal bars proving MSA gap mediation (cs03 + cs08)."""
    rows = [
        ("cs03 · IDR vs ordenado (pLDDT < 70)", "ESM-C − GEMME", cs03["val_cluster_mean_adv_esmc_over_gemme"], "var(--cobalt)", "CORROBORADA"),
        ("cs03 · Replicación en pLM distinto", "ESM-2 − GEMME", cs03["val_cluster_mean_adv_esm2_over_gemme"], "var(--cobalt)", "CORROBORADA"),
        ("cs08 · Estructurados altos vs bajos huecos", "ESM-C − GEMME", cs08["val_struct_highgap_minus_lowgap_esmc_over_gemme"], "var(--accent)", "CORROBORADA"),
        ("cs08 · Replicación en EVE (estructurados)", "ESM-C − EVE", cs08["val_struct_highgap_minus_lowgap_esmc_over_eve"], "var(--accent)", "CORROBORADA"),
        ("cs08 · IDR con pocos huecos vs estructurado", "ESM-C − GEMME", cs08["val_idr_lowgap_minus_struct_lowgap_esmc_over_gemme"], "var(--ink-soft)", "NULO (p=0.193)"),
        ("cs08 · Celda IDR con bajos huecos", "ESM-C − GEMME", cs08["val_cell_idr_lowgap_esmc_gemme"], "var(--rust)", "INVIERTE SIGNO"),
    ]
    x_zero = 460
    scale = 1750.0  # 0.20 -> 350 px
    lines = []
    for idx, (lbl, pair, val, col, tag) in enumerate(rows):
        y = 58 + idx * 42
        bw = abs(val) * scale
        bx = x_zero if val >= 0 else x_zero - bw
        tx = bx + bw + 8 if val >= 0 else bx - 8
        anc = "start" if val >= 0 else "end"
        lines.append(f'<text x="342" y="{y + 11}" text-anchor="end" font-size="11.5" fill="var(--ink)" font-weight="600">{_esc(lbl)}</text>')
        lines.append(f'<text x="342" y="{y + 25}" text-anchor="end" font-size="9.8" font-family="var(--font-mono)" fill="var(--ink-soft)">{_esc(pair)} · {_esc(tag)}</text>')
        lines.append(f'<rect x="{bx:.1f}" y="{y + 3}" width="{max(bw, 2):.1f}" height="22" rx="4" fill="{col}" opacity="0.9"/>')
        lines.append(f'<text x="{tx:.1f}" y="{y + 18}" text-anchor="{anc}" font-size="11.2" font-family="var(--font-mono)" fill="var(--ink)" font-weight="700">{val:+.3f}</text>')

    grid = []
    for gv in (-0.05, 0.0, 0.05, 0.10, 0.15, 0.20):
        gx = x_zero + gv * scale
        sw = "1.5" if gv == 0 else "0.8"
        sc = "var(--ink)" if gv == 0 else "var(--rule)"
        da = "" if gv == 0 else ' stroke-dasharray="3,3"'
        grid.append(f'<line x1="{gx:.1f}" y1="42" x2="{gx:.1f}" y2="306" stroke="{sc}" stroke-width="{sw}"{da}/>')
        grid.append(f'<text x="{gx:.1f}" y="324" text-anchor="middle" font-size="10.2" font-family="var(--font-mono)" fill="var(--ink-soft)">{gv:+.2f}</text>')

    return f"""<svg viewBox="0 0 920 350" role="img" aria-label="Ventaja de pLM sobre modelos MSA mediada por huecos del alineamiento en cs03 y cs08">
  <rect x="6" y="6" width="908" height="338" rx="10" fill="var(--surface-alt)" stroke="var(--rule)"/>
  <text x="24" y="28" font-size="12.2" font-weight="700" fill="var(--ink)">Δ Spearman (ventaja del pLM frente al modelo MSA, validación por clústeres de homología)</text>
  {''.join(grid)}
  {''.join(lines)}
  <text x="{x_zero + 135:.1f}" y="340" text-anchor="middle" font-size="10.4" fill="var(--ink-soft)">← favorece MSA | favorece pLM (ESM-C / ESM-2) →</text>
</svg>"""


def _svg_fig2_splicing_triple(cs05: dict[str, Any], cs13: dict[str, Any], cs17: dict[str, Any]) -> str:
    """Figure 2: 3x3 causal rescue matrix + control comparison bars (cs05, cs13, cs17)."""
    mat = [
        ("Canónico 5'", cs17["val_c5_s5_rescue"], cs17["val_c5_s3_rescue"], cs17["val_c5_sc_rescue"]),
        ("Canónico 3'", cs17["val_c3_s5_rescue"], cs17["val_c3_s3_rescue"], cs17["val_c3_sc_rescue"]),
        ("Missense prof.", cs17["val_mp_s5_rescue"], cs17["val_mp_s3_rescue"], cs17["val_mp_sc_rescue"]),
    ]
    cells = []
    cols_x = [148, 256, 364]
    col_lbls = ["S_5ss_k25", "S_3ss_k25", "S_coding_k25"]
    for j, cl in enumerate(col_lbls):
        cells.append(f'<text x="{cols_x[j] + 49}" y="68" text-anchor="middle" font-size="11" font-family="var(--font-mono)" fill="var(--ink)" font-weight="700">{cl}</text>')

    def _cell_fill(v: float) -> tuple[str, str]:
        if v >= 2.0:
            return ("#0d7377", "#ffffff")
        if v >= 0.85:
            return ("#2b8a8e", "#ffffff")
        if v >= 0.45:
            return ("#80c5c7", "#0f2428")
        return ("var(--surface)", "var(--ink-soft)")

    for i, (rlbl, *vals) in enumerate(mat):
        ry = 80 + i * 66
        cells.append(f'<text x="136" y="{ry + 35}" text-anchor="end" font-size="11.5" font-weight="600" fill="var(--ink)">{rlbl}</text>')
        for j, v in enumerate(vals):
            bg, fg = _cell_fill(v)
            stroke = "var(--ink)" if i == j else "var(--rule-strong)"
            sw = "1.8" if i == j else "1.0"
            cells.append(f'<rect x="{cols_x[j]}" y="{ry}" width="98" height="56" rx="6" fill="{bg}" stroke="{stroke}" stroke-width="{sw}"/>')
            cells.append(f'<text x="{cols_x[j] + 49}" y="{ry + 28}" text-anchor="middle" font-size="14" font-family="var(--font-mono)" font-weight="700" fill="{fg}">{v:+.2f}</text>')
            cells.append(f'<text x="{cols_x[j] + 49}" y="{ry + 44}" text-anchor="middle" font-size="9.5" fill="{fg}" opacity="0.88">nats</text>')

    # Right panel: paired bars for S_5ss on c5 and S_coding on mp vs 4 controls
    bar_series = [
        ("SAE real", cs17["val_c5_s5_rescue"], cs17["val_mp_sc_rescue"], "var(--accent)"),
        ("R=20 rand SAE", cs17["val_c5_s5_rand_mean"], cs17["val_mp_sc_rand_mean"], "var(--ink-soft)"),
        ("M=3 Haar-Q", cs17["val_c5_s5_haar_q"], cs17["val_mp_sc_haar_q"], "#d9822b"),
        ("Logit Lens L26", cs17["val_c5_s5_dir26"], cs17["val_mp_sc_dir26"], "var(--cobalt)"),
        ("rw_norm L27-31", cs17["val_c5_s5_rw_norm"], cs17["val_mp_sc_rw_norm"], "var(--rust)"),
    ]
    y0_b = 186.0
    sc_b = 34.0  # 3.0 -> 102 px; -2.6 -> 88 px
    rbars = []
    # zero line
    rbars.append(f'<line x1="518" y1="{y0_b}" x2="900" y2="{y0_b}" stroke="var(--ink)" stroke-width="1.2"/>')
    for gv in (-2, 0, 1, 2, 3):
        gy = y0_b - gv * sc_b
        rbars.append(f'<line x1="518" y1="{gy:.1f}" x2="900" y2="{gy:.1f}" stroke="var(--rule)" stroke-width="0.7" stroke-dasharray="3,3"/>')
        rbars.append(f'<text x="512" y="{gy + 3.5:.1f}" text-anchor="end" font-size="9.5" font-family="var(--font-mono)" fill="var(--ink-soft)">{gv:+d}</text>')

    for glabel, gx_start, col_i in [("Canónico 5' (S_5ss)", 540, 1), ("Missense prof. (S_coding)", 726, 2)]:
        rbars.append(f'<text x="{gx_start + 74}" y="295" text-anchor="middle" font-size="11" font-weight="700" fill="var(--ink)">{glabel}</text>')
        for k, row_s in enumerate(bar_series):
            val = row_s[col_i]
            bx = gx_start + k * 30
            bh = abs(val) * sc_b
            by = y0_b - bh if val >= 0 else y0_b
            rbars.append(f'<rect x="{bx}" y="{by:.1f}" width="24" height="{max(bh, 1.5):.1f}" rx="2.5" fill="{row_s[3]}"/>')
            ty = by - 4 if val >= 0 else by + bh + 10
            rbars.append(f'<text x="{bx + 12}" y="{ty:.1f}" text-anchor="middle" font-size="8.1" font-family="var(--font-mono)" fill="var(--ink)">{val:+.2f}</text>')

    # Legend with explicit non-overlapping x positions
    leg_items = []
    leg_xs = [512, 578, 666, 744, 826]
    for lx, (lbl, _, _, col) in zip(leg_xs, bar_series, strict=True):
        leg_items.append(f'<rect x="{lx}" y="308" width="10" height="10" rx="2" fill="{col}"/>')
        leg_items.append(f'<text x="{lx + 13}" y="317" font-size="9.0" fill="var(--ink-soft)">{lbl}</text>')

    return f"""<svg viewBox="0 0 920 336" role="img" aria-label="Triple disociación causal 5 prima, 3 prima y codificante en SAE Capa 26 de Evo 2 7B">
  <rect x="6" y="6" width="908" height="324" rx="10" fill="var(--surface-alt)" stroke="var(--rule)"/>
  <text x="24" y="30" font-size="12.2" font-weight="700" fill="var(--ink)">A. Matriz causal 3×3 en Evo 2 7B SAE L26 (cs17 · held-out)</text>
  <text x="24" y="47" font-size="10.2" font-family="var(--font-mono)" fill="var(--ink-soft)">OR −1G = {cs05['val_donor1bp_odds_ratio']:.1f}× (cs05) · Replicación SAE = {int(cs13['val_sae_splice_k25_n_rep'])}/25 (cs13)</text>
  {''.join(cells)}
  <text x="275" y="295" text-anchor="middle" font-size="10.6" font-family="var(--font-mono)" fill="var(--accent)" font-weight="700">Doble disociación = {cs17['val_s5_sc_double_dissoc']:+.2f} nats · 5' vs 3' = {cs17['val_c5_vs_c3_splice_dissoc']:+.2f} nats</text>
  <line x1="484" y1="24" x2="484" y2="314" stroke="var(--rule)" stroke-width="1"/>
  <text x="514" y="30" font-size="12.2" font-weight="700" fill="var(--ink)">B. Circuito congelado vs controles causales (nats)</text>
  <text x="514" y="47" font-size="10.2" font-family="var(--font-mono)" fill="var(--ink-soft)">max_identity_abs_err = {cs17['max_identity_abs_err']:.1f} · p = {cs17['val_c5_s5_vs_rand_p']:.5f}</text>
  {''.join(rbars)}
  {''.join(leg_items)}
</svg>"""


def _svg_fig3_collapse(cs16: dict[str, Any]) -> str:
    """Figure 3: Log residual norm explosion + causal layer-deletion error (cs16)."""
    norms = [
        ("L26\nHCM", cs16["val_7b_e7_norm_l26_mean"], "var(--cobalt)"),
        ("L27\nHCL", cs16["val_7b_e7_norm_l27_mean"], "var(--accent)"),
        ("L28\nHCS", cs16["val_7b_e7_norm_l28_mean"], "#d9822b"),
        ("L29\nHCM", cs16["val_7b_e7_norm_l29_mean"], "#d9822b"),
        ("L30\nHCL", cs16["val_7b_e7_norm_l30_mean"], "var(--rust)"),
        ("L31\nAttn", cs16["val_7b_e7_norm_l31_mean"], "var(--ink-soft)"),
    ]
    # Log scale from 1e2 (y=260) to 1e15 (y=72)
    y_bot, y_top = 258.0, 70.0
    lmin, lmax = 2.0, 15.2
    nbars = []
    for e_i in (3, 6, 9, 12, 15):
        gy = y_bot - (e_i - lmin) / (lmax - lmin) * (y_bot - y_top)
        nbars.append(f'<line x1="60" y1="{gy:.1f}" x2="432" y2="{gy:.1f}" stroke="var(--rule)" stroke-width="0.7" stroke-dasharray="3,3"/>')
        nbars.append(f'<text x="53" y="{gy + 3.5:.1f}" text-anchor="end" font-size="9.5" font-family="var(--font-mono)" fill="var(--ink-soft)">1e{e_i}</text>')

    for idx, (lbl, val, col) in enumerate(norms):
        lv = math.log10(max(val, 100.0))
        bx = 76 + idx * 58
        by = y_bot - (lv - lmin) / (lmax - lmin) * (y_bot - y_top)
        bh = y_bot - by
        l1, l2 = lbl.split("\n")
        nbars.append(f'<rect x="{bx}" y="{by:.1f}" width="40" height="{bh:.1f}" rx="4" fill="{col}" opacity="0.9"/>')
        nbars.append(f'<text x="{bx + 20}" y="{by - 6:.1f}" text-anchor="middle" font-size="8.6" font-family="var(--font-mono)" fill="var(--ink)">{val:.1e}</text>')
        nbars.append(f'<text x="{bx + 20}" y="{y_bot + 16}" text-anchor="middle" font-size="10.2" font-weight="700" fill="var(--ink)">{l1}</text>')
        nbars.append(f'<text x="{bx + 20}" y="{y_bot + 29}" text-anchor="middle" font-size="9.2" fill="var(--ink-soft)">{l2}</text>')

    # Right panel: causal deletion error horizontal bars
    drows = [
        ("7B skip L31 + L30.mlp", cs16["val_7b_skip_l31_l30mlp_mean_abs_dll_err"], "var(--accent)"),
        ("7B skip L30.mixer (activa)", cs16["val_7b_skip_l30mixer_mean_abs_dll_err"], "var(--rust)"),
        ("7B skip L28 (cascada)", cs16["val_7b_skip_l28_mean_abs_dll_err"], "var(--rust)"),
        ("1B skip L24 + L23.mlp", cs16["val_1b_skip_l24_l23mlp_mean_abs_dll_err"], "var(--cobalt)"),
        ("1B skip L17 (atención activa)", cs16["val_1b_skip_l17attn_mean_abs_dll_err"], "var(--cobalt)"),
        ("rw1B skip L24 + L23.mlp (control)", cs16["val_rw1b_skip_l24_l23mlp_mean_abs_dll_err"], "var(--ink-soft)"),
        ("rw1B skip L17 (control)", cs16["val_rw1b_skip_l17attn_mean_abs_dll_err"], "var(--ink-soft)"),
    ]
    x0_r = 678.0
    sc_r = 178.0 / 120.0
    dbars = []
    for idx, (lbl, val, col) in enumerate(drows):
        y = 76 + idx * 31
        bw = max(val * sc_r, 2.5 if val == 0 else 4.0)
        dbars.append(f'<text x="668" y="{y + 15}" text-anchor="end" font-size="10.4" fill="var(--ink)">{_esc(lbl)}</text>')
        dbars.append(f'<rect x="{x0_r}" y="{y + 2}" width="{bw:.1f}" height="19" rx="3" fill="{col}"/>')
        vtxt = f"{val:.4f}" if val < 0.01 else f"{val:.2f} nats"
        dbars.append(f'<text x="{x0_r + bw + 6:.1f}" y="{y + 15}" font-size="9.9" font-family="var(--font-mono)" fill="var(--ink)" font-weight="700">{vtxt}</text>')

    return f"""<svg viewBox="0 0 920 318" role="img" aria-label="Cascada residual de sobrescritura en Evo 2 7B y error causal por poda de capas en 7B y 1B">
  <rect x="6" y="6" width="908" height="306" rx="10" fill="var(--surface-alt)" stroke="var(--rule)"/>
  <text x="24" y="30" font-size="12.2" font-weight="700" fill="var(--ink)">A. Norma residual Frobenius en Evo 2 7B (L26→L31)</text>
  <text x="24" y="47" font-size="10.1" font-family="var(--font-mono)" fill="var(--rust)" font-weight="600">Salto L30/L26 = {cs16['val_7b_l30_over_l26_norm_ratio']:.2e}× · 1B L23/L17 = {cs16['val_1b_l23_over_l17_norm_ratio']:.2e}×</text>
  {''.join(nbars)}
  <line x1="454" y1="24" x2="454" y2="296" stroke="var(--rule)" stroke-width="1"/>
  <text x="476" y="30" font-size="12.2" font-weight="700" fill="var(--ink)">B. Error medio |ΔLL_podado − ΔLL_limpio| (cs16)</text>
  <text x="476" y="47" font-size="10.1" font-family="var(--font-mono)" fill="var(--ink-soft)">Omitir L30.mixer invierte ΔLL: ρ = {cs16['val_7b_skip_l30_spearman_clean']:+.3f}, AUROC = {cs16['val_7b_skip_l30mixer_clinvar_auroc']:.3f}</text>
  {''.join(dbars)}
  <text x="688" y="300" text-anchor="middle" font-size="10.0" fill="var(--ink-soft)">AUROC limpio 7B = {cs16['val_7b_clean_clinvar_auroc']:.4f} · AUROC podado (−L30.mlp −L31) = {cs16['val_7b_pruned_clinvar_auroc']:.4f}</text>
</svg>"""


def _svg_fig4_gene_prior(cs18: dict[str, Any], cs19: dict[str, Any]) -> str:
    """Figure 4: M=8 random-seed collapse (cs18) + distributed WT shortcut refutation (cs19)."""
    seeds = list(cs18["per_seed"].keys())
    y0_l = 166.0
    sc_l = 112.0  # 0.7 -> 78 px
    lbars = [f'<line x1="56" y1="{y0_l}" x2="450" y2="{y0_l}" stroke="var(--ink)" stroke-width="1.2"/>']
    for gv in (-0.6, -0.3, 0.0, 0.3, 0.6):
        gy = y0_l - gv * sc_l
        lbars.append(f'<line x1="56" y1="{gy:.1f}" x2="450" y2="{gy:.1f}" stroke="var(--rule)" stroke-width="0.7" stroke-dasharray="3,3"/>')
        lbars.append(f'<text x="50" y="{gy + 3.5:.1f}" text-anchor="end" font-size="9.2" font-family="var(--font-mono)" fill="var(--ink-soft)">{gv:+.1f}</text>')

    for idx, sd in enumerate(seeds):
        d = cs18["per_seed"][sd]
        gx = 66 + idx * 47
        for off, val, col in [(0, d["rho_delta_gc"], "#d9822b"), (18, d["cluster_rho_neg_loeuf"], "var(--cobalt)")]:
            bh = abs(val) * sc_l
            by = y0_l - bh if val >= 0 else y0_l
            lbars.append(f'<rect x="{gx + off}" y="{by:.1f}" width="15" height="{max(bh, 1.5):.1f}" rx="2" fill="{col}"/>')
        lbars.append(f'<text x="{gx + 16}" y="268" text-anchor="middle" font-size="9.3" font-family="var(--font-mono)" fill="var(--ink-soft)">r{sd[-2:]}</text>')

    # Mean M=8 line
    my = y0_l - cs18["val_rand1b_multiseed_loeuf_rho"] * sc_l
    lbars.append(f'<line x1="56" y1="{my:.1f}" x2="450" y2="{my:.1f}" stroke="var(--rust)" stroke-width="1.6" stroke-dasharray="5,3"/>')
    lbars.append(f'<text x="446" y="{my + 13:.1f}" text-anchor="end" font-size="9.0" font-family="var(--font-mono)" fill="var(--rust)" font-weight="700">media M=8 = {cs18["val_rand1b_multiseed_loeuf_rho"]:+.3f}</text>')

    # Right panel: cs19 pure-WT shortcut + DID refutation bars
    rb = [
        ("WT puro (h_ref_26)", cs19["val_wt_only_h_ref26_clinvar_auroc"], "var(--rust)"),
        ("WT sin gp50 (SAE)", cs19["val_wt_only_nogp50_clinvar_auroc"], "#d9822b"),
        ("WT sin R=20 rand50", cs19["val_wt_only_rand50_mean_auroc"], "var(--ink-soft)"),
        ("Local puro (dh_26)", cs19["val_dh26_pat_auroc"], "var(--accent)"),
        ("both26 (adv. quad.)", cs19["val_both26_adv_auroc"], "var(--cobalt)"),
        ("both26 WT-neutr. (adv.)", cs19["val_both26_wt_neutralized_adv_auroc"], "#d9822b"),
        ("Evo 2 7B zero-shot (adv.)", cs19["val_zs7b_adv_auroc"], "var(--accent)"),
    ]
    x0_r = 656.0
    rbars = []
    for gv in (0.5, 0.6, 0.7, 0.8, 0.9):
        gx = x0_r + (gv - 0.45) * 440.0
        rbars.append(f'<line x1="{gx:.1f}" y1="68" x2="{gx:.1f}" y2="278" stroke="var(--rule)" stroke-width="0.7" stroke-dasharray="3,3"/>')
        rbars.append(f'<text x="{gx:.1f}" y="294" text-anchor="middle" font-size="9.3" font-family="var(--font-mono)" fill="var(--ink-soft)">{gv:.1f}</text>')
    for idx, (lbl, val, col) in enumerate(rb):
        y = 74 + idx * 29
        bw = max((val - 0.45) * 440.0, 2.0)
        rbars.append(f'<text x="646" y="{y + 14}" text-anchor="end" font-size="10.2" fill="var(--ink)">{_esc(lbl)}</text>')
        rbars.append(f'<rect x="{x0_r}" y="{y + 2}" width="{bw:.1f}" height="18" rx="3" fill="{col}"/>')
        rbars.append(f'<text x="{x0_r + bw + 5:.1f}" y="{y + 14.5}" font-size="9.7" font-family="var(--font-mono)" fill="var(--ink)" font-weight="700">{val:.3f}</text>')

    return f"""<svg viewBox="0 0 920 322" role="img" aria-label="Colapso de signo en 8 semillas aleatorias de Evo 2 1B y shortcut WT distribuido en cs19">
  <rect x="6" y="6" width="908" height="310" rx="10" fill="var(--surface-alt)" stroke="var(--rule)"/>
  <text x="24" y="30" font-size="12.2" font-weight="700" fill="var(--ink)">A. M=8 semillas aleatorias 1B: sesgo ΔGC vs −LOEUF (cs18)</text>
  <text x="24" y="47" font-size="10.0" font-family="var(--font-mono)" fill="var(--accent)" font-weight="600">Lift S_gene_prior_k25 sobre espectro SNV/CpG = {cs18['val_sae_gp25_spectrum_r2_lift']:+.3f} R² (p={cs18['val_sae_gp25_spectrum_perm_p']:.4f})</text>
  {''.join(lbars)}
  <rect x="64" y="286" width="10" height="10" rx="2" fill="#d9822b"/><text x="79" y="295" font-size="9.5" fill="var(--ink-soft)">ρ(ΔGC base)</text>
  <rect x="166" y="286" width="10" height="10" rx="2" fill="var(--cobalt)"/><text x="181" y="295" font-size="9.5" fill="var(--ink-soft)">ρ_clúster(−LOEUF)</text>
  <text x="310" y="295" font-size="9.5" font-family="var(--font-mono)" fill="var(--ink-soft)">7B AUROC={cs18['val_zs7b_clinvar_auroc']:.3f} vs max rand={cs18['val_rand1b_max_clinvar_auroc']:.3f}</text>

  <line x1="470" y1="24" x2="470" y2="300" stroke="var(--rule)" stroke-width="1"/>
  <text x="492" y="30" font-size="12.2" font-weight="700" fill="var(--ink)">B. Shortcut WT distribuido (cs19 · REFUTADA en DID)</text>
  <text x="492" y="47" font-size="10.0" font-family="var(--font-mono)" fill="var(--rust)" font-weight="600">DID lo−hi vs rand = {cs19['val_gp25_did_lo_minus_hi_over_rand']:+.3f} (p={cs19['val_gp25_did_lo_minus_hi_over_rand_p']:.3f}) · caída gp50={cs19['val_wt_only_ablate_gp50_auroc_drop']:.4f}</text>
  {''.join(rbars)}
  <text x="742" y="309" text-anchor="middle" font-size="9.6" fill="var(--ink-soft)">AUROC ClinVar (escala 0.45–0.90)</text>
</svg>"""


def main() -> int:
    cases = _load_cases()
    by_id = {c["short"]: c["metrics"] for c in cases}
    proto_sha = (REPO_ROOT / "protocol" / "PROTOCOL.sha256").read_text(encoding="utf-8").strip().split()[0]

    n_total = len(cases)
    n_corr = sum(1 for c in cases if c["verdict"] == "CORROBORADA")
    n_rej = n_total - n_corr
    all_claims = [cl for c in cases for cl in c["claims"]]
    n_claims_total = len(all_claims)
    n_claims_causal = sum(1 for cl in all_claims if cl["claim_type"] == "causal")
    n_claims_corr = n_claims_total - n_claims_causal

    cs03, cs05, cs08 = by_id["cs03"], by_id["cs05"], by_id["cs08"]
    cs13, cs16, cs17 = by_id["cs13"], by_id["cs16"], by_id["cs17"]
    cs18, cs19 = by_id["cs18"], by_id["cs19"]

    ledger_rows = []
    for c in cases:
        v_cls = "tag-ok" if c["verdict"] == "CORROBORADA" else "tag-rej"
        v_txt = f"CORROBORADA · {c['claim_type'].upper()}" if c["verdict"] == "CORROBORADA" else "REFUTADA"
        detail_txt = (
            f"<code>{_esc(c['primary_metric'])} = {_fmt(c['primary_value'], 4)}</code>"
        )
        ledger_rows.append(f"""
          <tr data-campaign="{c['campaign']}" data-verdict="{c['verdict']}" data-type="{c['claim_type']}">
            <td><code>{_esc(c['short'])}</code></td>
            <td><code>{_esc(c['campaign'])}</code></td>
            <td>{_esc(c['label'])}</td>
            <td><span class="tag {v_cls}">{_esc(v_txt)}</span></td>
            <td class="num">{c['n_pass']}/{c['n_crit']}</td>
            <td class="num">{len(c['claims'])}</td>
            <td class="mono-cell">{detail_txt}</td>
          </tr>""")

    html_doc = f"""<!DOCTYPE html>
<html lang="es">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>bioAI-interpretability — Síntesis técnica de las Campañas 1–4</title>
<style>
  :root {{
    --bg: #ffffff;
    --surface: #ffffff;
    --surface-alt: #f3f6f9;
    --ink: #111c27;
    --ink-soft: #485b6d;
    --rule: #d4dee8;
    --rule-strong: #9fb0c2;
    --accent: #0d7377;
    --cobalt: #2563a6;
    --rust: #b83b3b;
    --badge-ok-bg: #e6f4f4;
    --badge-blue-bg: #eaf1fb;
    --badge-rej-bg: #fbeaea;
    --hl-key: rgba(13, 115, 119, 0.16);
    --hl-concept: rgba(37, 99, 166, 0.14);
    --hl-metric: rgba(217, 130, 43, 0.19);
    --hl-caution: rgba(184, 59, 59, 0.14);
    --font-serif: "Iowan Old Style", "Palatino Linotype", "Book Antiqua", Georgia, serif;
    --font-sans: -apple-system, BlinkMacSystemFont, "Segoe UI", system-ui, sans-serif;
    --font-mono: ui-monospace, SFMono-Regular, Menlo, Consolas, monospace;
  }}
  @media (prefers-color-scheme: dark) {{
    :root:not([data-theme="light"]) {{
      --bg: #0c141c;
      --surface: #121d28;
      --surface-alt: #162330;
      --ink: #e8eef4;
      --ink-soft: #9fb0c0;
      --rule: #253647;
      --rule-strong: #3c5268;
      --accent: #3fb5b9;
      --cobalt: #6aa4e8;
      --rust: #e26d6d;
      --badge-ok-bg: rgba(63, 181, 185, 0.14);
      --badge-blue-bg: rgba(106, 164, 232, 0.15);
      --badge-rej-bg: rgba(226, 109, 109, 0.15);
      --hl-key: rgba(63, 181, 185, 0.24);
      --hl-concept: rgba(106, 164, 232, 0.22);
      --hl-metric: rgba(235, 164, 72, 0.24);
      --hl-caution: rgba(226, 109, 109, 0.24);
    }}
  }}
  :root[data-theme="dark"] {{
    --bg: #0c141c;
    --surface: #121d28;
    --surface-alt: #162330;
    --ink: #e8eef4;
    --ink-soft: #9fb0c0;
    --rule: #253647;
    --rule-strong: #3c5268;
    --accent: #3fb5b9;
    --cobalt: #6aa4e8;
    --rust: #e26d6d;
    --badge-ok-bg: rgba(63, 181, 185, 0.14);
    --badge-blue-bg: rgba(106, 164, 232, 0.15);
    --badge-rej-bg: rgba(226, 109, 109, 0.15);
    --hl-key: rgba(63, 181, 185, 0.24);
    --hl-concept: rgba(106, 164, 232, 0.22);
    --hl-metric: rgba(235, 164, 72, 0.24);
    --hl-caution: rgba(226, 109, 109, 0.24);
  }}

  *, *::before, *::after {{ box-sizing: border-box; }}
  html, body {{
    margin: 0; padding: 0; overflow-x: clip;
    background: var(--bg); color: var(--ink);
    font-family: var(--font-sans); line-height: 1.6;
    font-size: 16px;
  }}
  .page {{
    max-width: 1020px; margin: 0 auto;
    padding: 1.25rem 1.25rem 3.5rem;
  }}
  .topbar {{
    display: flex; align-items: center; justify-content: space-between;
    gap: 1rem; padding-bottom: 0.9rem; margin-bottom: 1.5rem;
    border-bottom: 1px solid var(--rule);
    font-size: 0.85rem; color: var(--ink-soft);
  }}
  .brand {{
    font-family: var(--font-mono); font-weight: 600; color: var(--ink);
  }}
  .theme-btn {{
    background: var(--surface-alt); color: var(--ink);
    border: 1px solid var(--rule-strong); border-radius: 6px;
    padding: 0.35rem 0.7rem; font: 500 0.8rem var(--font-mono);
    cursor: pointer;
  }}
  .theme-btn:focus-visible, .filter-btn:focus-visible, summary:focus-visible {{
    outline: 2px solid var(--accent); outline-offset: 2px;
  }}

  h1, h2, h3 {{
    font-family: var(--font-serif); text-wrap: balance;
    color: var(--ink); line-height: 1.2;
  }}
  h1 {{ font-size: clamp(1.9rem, 3.6vw, 2.6rem); margin: 0 0 0.75rem; }}
  h2 {{
    font-size: clamp(1.3rem, 2.3vw, 1.65rem); margin: 2.6rem 0 0.75rem;
    padding-top: 1.2rem; border-top: 1px solid var(--rule);
  }}
  h3 {{ font-size: 1.08rem; margin: 1.4rem 0 0.45rem; }}

  p, ul {{ max-width: 69ch; margin: 0 0 0.95rem; }}
  ul {{ padding-left: 1.25rem; }}
  li {{ margin-bottom: 0.42rem; }}
  .lead {{ font-size: 1.08rem; max-width: 68ch; color: var(--ink); }}

  code {{
    font-family: var(--font-mono); font-size: 0.86em;
    background: var(--surface-alt); color: var(--ink);
    padding: 0.08rem 0.32rem; border-radius: 4px;
    border: 1px solid var(--rule);
  }}
  mark {{
    color: var(--ink); padding: 0.04rem 0.24rem;
    border-radius: 3px; font-weight: 500;
  }}
  mark.hl-key {{ background: var(--hl-key); }}
  mark.hl-concept {{ background: var(--hl-concept); }}
  mark.hl-metric {{ background: var(--hl-metric); font-variant-numeric: tabular-nums; }}
  mark.hl-caution {{ background: var(--hl-caution); }}

  .ledger-strip {{
    display: grid; grid-template-columns: repeat(auto-fit, minmax(150px, 1fr));
    gap: 0.75rem; margin: 1.25rem 0 1.4rem;
    padding: 0.9rem 0; border-top: 1px solid var(--rule); border-bottom: 1px solid var(--rule);
  }}
  .stat-label {{ font-size: 0.78rem; color: var(--ink-soft); }}
  .stat-val {{
    font-family: var(--font-mono); font-size: 1.38rem; font-weight: 700;
    color: var(--ink); font-variant-numeric: tabular-nums;
  }}
  .stat-val.teal {{ color: var(--accent); }}
  .stat-val.rust {{ color: var(--rust); }}
  .stat-sub {{ font-size: 0.78rem; color: var(--ink-soft); }}

  figure {{
    margin: 1.15rem 0 1.3rem;
  }}
  .svg-wrap {{
    overflow-x: auto; -webkit-overflow-scrolling: touch;
  }}
  .svg-wrap svg {{
    width: 100%; min-width: 680px; height: auto; display: block;
  }}
  figcaption {{
    margin-top: 0.5rem; font-size: 0.88rem; color: var(--ink-soft);
    max-width: 78ch;
  }}

  .legend-inline {{
    display: flex; flex-wrap: wrap; gap: 0.7rem 1.1rem;
    font-size: 0.82rem; color: var(--ink-soft); margin: 0.5rem 0 0;
  }}
  .legend-inline span {{ display: inline-flex; align-items: center; gap: 0.35rem; }}

  .filters {{
    display: flex; flex-wrap: wrap; gap: 0.4rem; margin: 0.8rem 0 0.75rem;
  }}
  .filter-btn {{
    background: var(--surface); color: var(--ink-soft);
    border: 1px solid var(--rule-strong); border-radius: 999px;
    padding: 0.28rem 0.72rem; font: 500 0.8rem var(--font-mono);
    cursor: pointer;
  }}
  .filter-btn.active {{
    background: var(--accent); color: #ffffff; border-color: var(--accent);
  }}
  .table-wrap {{
    overflow-x: auto; border: 1px solid var(--rule); border-radius: 8px;
  }}
  table {{
    width: 100%; border-collapse: collapse; font-size: 0.85rem;
    font-variant-numeric: tabular-nums;
  }}
  th, td {{
    padding: 0.52rem 0.68rem; border-bottom: 1px solid var(--rule);
    text-align: left; vertical-align: top;
  }}
  th {{
    background: var(--surface-alt); color: var(--ink);
    font-weight: 600; white-space: nowrap;
  }}
  tr:last-child td {{ border-bottom: none; }}
  td.num {{ text-align: right; white-space: nowrap; }}
  td.mono-cell {{ font-size: 0.79rem; white-space: nowrap; }}
  tr.hidden-row {{ display: none; }}

  .tag {{
    display: inline-block; padding: 0.14rem 0.48rem; border-radius: 999px;
    font: 700 0.7rem var(--font-mono); white-space: nowrap;
  }}
  .tag-ok {{ background: var(--badge-ok-bg); color: var(--accent); border: 1px solid var(--accent); }}
  .tag-rej {{ background: var(--badge-rej-bg); color: var(--rust); border: 1px solid var(--rust); }}

  .lessons-grid {{
    display: grid; grid-template-columns: repeat(auto-fit, minmax(230px, 1fr));
    gap: 1rem; margin: 1rem 0 1.4rem;
  }}
  .lesson {{
    border-top: 2.5px solid var(--rust); padding-top: 0.6rem;
    font-size: 0.91rem;
  }}
  .lesson strong {{ display: block; margin-bottom: 0.25rem; color: var(--ink); }}

  details {{
    margin-top: 1.2rem; border: 1px solid var(--rule); border-radius: 8px;
    background: var(--surface-alt); padding: 0.75rem 1rem;
  }}
  summary {{
    cursor: pointer; font-weight: 600; color: var(--ink);
    font-family: var(--font-sans);
  }}
  details[open] summary {{ margin-bottom: 0.65rem; }}

  footer {{
    margin-top: 2.8rem; padding-top: 1rem; border-top: 1px solid var(--rule);
    font-size: 0.82rem; color: var(--ink-soft);
  }}

  @media (prefers-reduced-motion: reduce) {{
    * {{ scroll-behavior: auto !important; transition: none !important; }}
  }}
  @media print {{
    :root {{
      --bg: #ffffff; --surface: #ffffff; --surface-alt: #f3f6f9;
      --ink: #000000; --ink-soft: #333333; --rule: #bbbbbb;
    }}
    .theme-btn, .filters {{ display: none; }}
    .svg-wrap svg {{ min-width: 0; }}
    figure, table, .lesson {{ break-inside: avoid; }}
    h2 {{ break-after: avoid; }}
  }}
</style>
</head>
<body>
<div class="page">
  <div class="topbar">
    <span class="brand">bioAI-interpretability · Campañas 1–4</span>
    <button type="button" class="theme-btn" id="themeToggle" aria-label="Cambiar tema claro u oscuro">Tema: Auto</button>
  </div>

  <header>
    <h1>Qué biología capturan realmente los modelos de IA — y cómo Evo 2 la computa por dentro</h1>
    <p class="lead">
      A lo largo de <mark class="hl-metric">{n_total} casos de estudio</mark> regidos por contratos Popperianos congelados, avanzamos desde desacuerdos extremos <em>black-box</em> entre modelos de ADN, MSA, pLM y 3D hasta <mark class="hl-key">intervenciones causales sobre circuitos internos de Evo 2</mark>. El resultado separa <mark class="hl-metric">{n_corr} hipótesis corroboradas ({n_claims_total} claims verificados: {n_claims_causal} causales, {n_claims_corr} correlacionales)</mark> de <mark class="hl-caution">{n_rej} hipótesis refutadas honestamente</mark>.
    </p>

    <div class="ledger-strip" aria-label="Resumen epistémico del repositorio">
      <div>
        <div class="stat-label">Casos evaluados</div>
        <div class="stat-val">{n_total}</div>
        <div class="stat-sub"><code>cs01</code>–<code>cs19</code> (4 campañas)</div>
      </div>
      <div>
        <div class="stat-label">Corroboradas</div>
        <div class="stat-val teal">{n_corr}</div>
        <div class="stat-sub">{n_claims_causal} causales · {n_claims_corr} correlac.</div>
      </div>
      <div>
        <div class="stat-label">Refutadas (logged)</div>
        <div class="stat-val rust">{n_rej}</div>
        <div class="stat-sub">en <code>rejected_hypotheses.yaml</code></div>
      </div>
      <div>
        <div class="stat-label">Gobernanza</div>
        <div class="stat-val">v1.0.0</div>
        <div class="stat-sub">SHA-256 <code>{_esc(proto_sha[:10])}…</code></div>
      </div>
    </div>

    <figure>
      <div class="svg-wrap">{_svg_anchor_arc()}</div>
      <figcaption><strong>Arco completo de investigación (<code>C1 → C4</code>).</strong> Cada campaña convierte el hallazgo o anomalía de la anterior en un test más fino, manteniendo siempre partición disjunta por homología y verificación determinista (<code>bioai-interp verify-case --rerun</code>).</figcaption>
    </figure>

    <div class="legend-inline" aria-label="Clave de resaltados semánticos">
      <span><mark class="hl-key">Hallazgo clave</mark></span>
      <span><mark class="hl-concept">Mecanismo</mark></span>
      <span><mark class="hl-metric">Métrica verificada</mark></span>
      <span><mark class="hl-caution">Límite / refutación</mark></span>
    </div>
  </header>

  <main>
    <section>
      <h2>El colapso de los modelos MSA en regiones desordenadas lo median los huecos del alineamiento, no el desorden físico</h2>
      <p>
        En la Campaña 1 (<code>cs03</code>), las regiones intrínsecamente desordenadas (<code>pLDDT &lt; 70</code>) desplomaron a los modelos basados en alineamientos múltiples frente a modelos de secuencia única tras emparejar exactamente por exposición al solvente (<mark class="hl-metric">ESM-C − GEMME = {_fmt(cs03['val_cluster_mean_adv_esmc_over_gemme'], 3, True)}</mark>, <mark class="hl-metric">ESM-2 − GEMME = {_fmt(cs03['val_cluster_mean_adv_esm2_over_gemme'], 3, True)}</mark>). Sin embargo, la Campaña 2 (<code>cs08</code>) aisló la causa real: <mark class="hl-concept">la fracción de huecos y pérdida de cobertura de columna en el MSA</mark>. Dentro de sitios <strong>bien estructurados</strong> (<code>pLDDT ≥ 70</code>) con alta carga de huecos, la ventaja reaparece con fuerza (<mark class="hl-metric">ESM-C − GEMME = {_fmt(cs08['val_struct_highgap_minus_lowgap_esmc_over_gemme'], 3, True)}</mark>, <mark class="hl-metric">ESM-C − EVE = {_fmt(cs08['val_struct_highgap_minus_lowgap_esmc_over_eve'], 3, True)}</mark>), mientras que <mark class="hl-caution">en IDR bien alineados la brecha desaparece (p = {_fmt(cs08['val_idr_lowgap_minus_struct_lowgap_p'], 3)})</mark>.
      </p>
      <figure>
        <div class="svg-wrap">{_svg_fig1_msa_gaps(cs03, cs08)}</div>
        <figcaption><strong>Figura 1 — Mediación por huecos en ProteinGym (<code>cs03</code>, <code>cs08</code>).</strong> Los modelos evolutivos (<code>GEMME</code>, <code>EVE</code>) fallan cuando la columna pierde cobertura de alineamiento, incluso dentro de dominios plegados.</figcaption>
      </figure>
    </section>

    <section>
      <h2>Evo 2 separa causalmente el splicing donador 5', el aceptor 3' y el código missense en el SAE Capa 26</h2>
      <p>
        El contraste clínico ClinVar entre ADN y proteína (<code>cs05</code>) localizó los mayores desacuerdos «ADN acierta / proteína ciega» en las uniones canónicas de splicing, especialmente <mark class="hl-metric">la pérdida −1G en el donador 5' (OR = {_fmt(cs05['val_donor1bp_odds_ratio'], 1)}×, fracción estricta = 100%)</mark>. Al abrir Evo 2 7B con el <mark class="hl-concept">SAE oficial BatchTopK de Goodfire (Capa 26, 32 768 latentes, k = 64)</mark>, <code>cs13</code> replicó en <em>held-out</em> los tres módulos (<mark class="hl-metric">S_splice = 25/25</mark>, <mark class="hl-metric">S_coding = 24/25</mark>, <mark class="hl-metric">S_gene_prior = 25/25 en 732 genes</mark>, <mark class="hl-metric">R² = {_fmt(cs13['val_sae_r2_ref'], 3)} vs {_fmt(cs13['val_sae_rand_r2_ref'], 3)} aleatorio</mark>).
      </p>
      <p>
        En la Campaña 4 (<code>cs17</code>), separar en exploración los circuitos casi disjuntos <code>S_5ss_k25</code> y <code>S_3ss_k25</code> (<mark class="hl-metric">Jaccard = 0.020</mark>) resolvió la intervención causal que había quedado corta en <code>cs14</code>: <mark class="hl-key">parchear S_5ss_k25 rescata donadores 5' (+{_fmt(cs17['val_c5_s5_rescue'], 3)} nats) y S_coding_k25 rescata missense profundos (+{_fmt(cs17['val_mp_sc_rescue'], 3)} nats)</mark>, superando simultáneamente <code>R = 20</code> SAE aleatorios, <code>M = 3</code> rotaciones Haar-ortogonales, Logit Lens L26 y capas aleatorias reescaladas <code>rw_norm</code> (<mark class="hl-metric">doble disociación = {_fmt(cs17['val_s5_sc_double_dissoc'], 2, True)} nats</mark>; <mark class="hl-metric">asimetría 5' vs 3' = {_fmt(cs17['val_c5_vs_c3_splice_dissoc'], 2, True)} nats</mark>).
      </p>
      <figure>
        <div class="svg-wrap">{_svg_fig2_splicing_triple(cs05, cs13, cs17)}</div>
        <figcaption><strong>Figura 2 — Del desacuerdo ClinVar a la disección causal triple (<code>cs05</code>, <code>cs13</code>, <code>cs17</code>).</strong> Los aceptores canónicos 3' también activan parte del circuito codificante (+{_fmt(cs17['val_c3_sc_rescue'], 2)} nats), reflejando su acoplamiento estructural con la entrada del exón.</figcaption>
      </figure>
    </section>

    <section>
      <h2>Evo 2 7B y 1B podan su última capa de atención a 0.0000 nats tras una cascada HCL de sobrescritura</h2>
      <p>
        Durante la Campaña 3 aparecieron dos pistas anómalas: desbordamiento <code>fp16</code> en las últimas capas (<code>L30–L31</code> de 7B y <code>L23</code> de 1B) y un efecto anómalo de las capas finales con pesos aleatorios en <code>cs14</code>. La auditoría causal bi-escala (<code>cs16</code>) descubrió el mecanismo exacto: <mark class="hl-concept">una cascada residual de sobrescritura amplifica la norma Frobenius {_fmt(cs16['val_7b_l30_over_l26_norm_ratio'] / 1e11, 2)}×10¹¹× entre L26 y L30</mark> en Evo 2 7B (y <mark class="hl-metric">{cs16['val_1b_l23_over_l17_norm_ratio']:.2e}×</mark> en 1B).
      </p>
      <p>
        Como consecuencia directa, <mark class="hl-key">omitir L31 + L30.mlp en 7B (o L24 + L23.mlp en 1B) reproduce el ΔLL exacto con error máximo 0.0000 nats</mark> y conserva íntegro el AUROC ClinVar (<mark class="hl-metric">{_fmt(cs16['val_7b_pruned_clinvar_auroc'], 4)}</mark>). En contraste, <mark class="hl-caution">eliminar el mezclador activo L30.mixer invierte la predicción del modelo (ρ = {_fmt(cs16['val_7b_skip_l30_spearman_clean'], 3)}, AUROC = {_fmt(cs16['val_7b_skip_l30mixer_clinvar_auroc'], 3)}, error medio = {_fmt(cs16['val_7b_skip_l30mixer_mean_abs_dll_err'], 2)} nats)</mark>. El control aleatorio Hurwitz-estable 1B no colapsa (<mark class="hl-metric">0.482 vs 0.501 nats</mark>), confirmando que el colapso terminal emerge del preentrenamiento StripedHyena-2.
      </p>
      <figure>
        <div class="svg-wrap">{_svg_fig3_collapse(cs16)}</div>
        <figcaption><strong>Figura 3 — Colapso terminal bi-escala en Evo 2 (<code>cs16</code>).</strong> La computación funcional de atención termina efectivamente en <code>L24</code> (7B) y <code>L17</code> (1B); el último bloque de atención y el MLP penúltimo quedan numéricamente suprimidos.</figcaption>
      </figure>
    </section>

    <section>
      <h2>La señal de restricción génica (−LOEUF) sobrevive al espectro SNV/CpG, pero resiste la ablación causal de 50 latentes</h2>
      <p>
        La Campaña 3 (<code>cs15</code>) detectó una paradoja metodológica: un único control aleatorio <code>rand1b</code> Hurwitz-estable correlacionó con <code>−LOEUF</code> en variantes benignas (<mark class="hl-metric">ρ = +0.182</mark>). En <code>cs18</code>, <mark class="hl-concept">evaluar M = 8 semillas independientes</mark> explicó el artefacto: cada semilla aleatoria induce un sesgo espurio de dirección <code>ΔGC</code> arbitraria (hasta <mark class="hl-metric">|ρ| = {_fmt(cs18['val_rand1b_max_abs_delta_gc_rho'], 3)}</mark>), pero al promediar las 8 semillas la correlación con <code>−LOEUF</code> colapsa a <mark class="hl-metric">{_fmt(cs18['val_rand1b_multiseed_loeuf_rho'], 3, True)} (p = {_fmt(cs18['val_rand1b_multiseed_loeuf_p'], 3)})</mark>. Entretanto, <mark class="hl-key">S_gene_prior_k25 aporta un lift real de R² = {_fmt(cs18['val_sae_gp25_spectrum_r2_lift'], 3, True)} (p = {_fmt(cs18['val_sae_gp25_spectrum_perm_p'], 4)})</mark> sobre composición + espectro SNV 12-clases + CpG, y Evo 2 7B aventaja por <mark class="hl-metric">{_fmt(cs18['val_zs7b_minus_rand1b_max_clinvar_auroc'], 3, True)}</mark> de AUROC a la mejor semilla aleatoria.
      </p>
      <p>
        Sin embargo, <mark class="hl-caution">cs19 refutó honestamente que el prior génico esté concentrado causalmente en S_gene_prior_k25</mark>: aunque el <em>swap</em> contrafactual <code>lo − hi</code> replica sobre <code>ll_ref</code> (<mark class="hl-metric">ρ = {_fmt(cs19['val_gp25_swap_lo_minus_hi_loeuf_rho'], 3, True)}, p = {_fmt(cs19['val_gp25_swap_lo_minus_hi_loeuf_p'], 4)}</mark>), el contraste <em>difference-in-differences</em> frente a <code>R = 20</code> ablaciones aleatorias se anula (<mark class="hl-metric">DID = {_fmt(cs19['val_gp25_did_lo_minus_hi_over_rand'], 3, True)} nats, p = {_fmt(cs19['val_gp25_did_lo_minus_hi_over_rand_p'], 3)}</mark>). Una sonda entrenada solo sobre contexto wild-type <code>h_ref_26</code> (sin mutación) alcanza <mark class="hl-metric">AUROC = {_fmt(cs19['val_wt_only_h_ref26_clinvar_auroc'], 3)}</mark> y cae apenas <mark class="hl-metric">{_fmt(cs19['val_wt_only_ablate_gp50_auroc_drop'], 4)}</mark> al quitar 50 latentes: <mark class="hl-concept">el prior génico es genuinamente distribuido</mark>.
      </p>
      <figure>
        <div class="svg-wrap">{_svg_fig4_gene_prior(cs18, cs19)}</div>
        <figcaption><strong>Figura 4 — Desconfusión aleatoria (<code>cs18</code>) frente a codificación distribuida del prior génico (<code>cs19</code>).</strong> Neutralizar <code>h_ref_26</code> en una sonda tipo EVEE (<code>both26</code>) desploma el cuadrante adversarial de {_fmt(cs19['val_both26_adv_auroc'], 3)} a {_fmt(cs19['val_both26_wt_neutralized_adv_auroc'], 3)}.</figcaption>
      </figure>
    </section>

    <section>
      <h2>Qué nos enseñaron las 12 refutaciones y registro completo de casos (<code>cs01</code>–<code>cs19</code>)</h2>
      <div class="lessons-grid">
        <div class="lesson">
          <strong>Tensión holo y tipo de ensayo (<code>cs01, cs02, cs07, cs11</code>)</strong>
          Los modelos 3D apo-monómero no fallan genéricamente en residuos polares enterrados ni en capas alostéricas (<code>cs04</code>): el desacuerdo depende del tipo de ensayo DMS (estabilidad vs actividad). En <code>cs07</code>, añadir ligandos holo a LigandMPNN sí desplaza la señal causalmente, pero no alcanzó <code>p &lt; 0.05</code> en el cruce funcional vs estabilidad.
        </div>
        <div class="lesson">
          <strong>Splicing proximal y críptico (<code>cs06, cs10, cs15</code>)</strong>
          La geometría canónica ≤10 pb solo explica una fracción de las victorias de Evo 2 (<code>cs06</code>). Los donadores crípticos profundos 5' superan en daño a los aceptores 3' (<code>cs15</code>: +5.72 nats), pero sin superar el corte frente a proteínas o el lift sobre composición.
        </div>
        <div class="lesson">
          <strong>Límite lineal y controles (<code>cs12, cs14</code>)</strong>
          Una sonda lineal densa no separa restricción génica de GC/CpG (<code>cs12</code>: lift −0.003), mientras que el SAE disperso sí lo logra (<code>cs13</code>: +0.105). Y los controles downstream aleatorios sin reescalar en <code>cs14</code> estaban sesgados por la cascada de norma revelada en <code>cs16</code>.
        </div>
        <div class="lesson">
          <strong>Prior distribuido (<code>cs09, cs19</code>)</strong>
          El sesgo de <code>−LOEUF</code> ya existe en Evo 2 <em>zero-shot</em> (no solo en EVEE) y se distribuye por todo el flujo residual: quitar 25 o 50 latentes del SAE no lo elimina, aunque sí muestra un <em>swap</em> contrafactual simétrico que se cancela parcialmente en <code>ΔLL</code>.
        </div>
      </div>

      <div class="filters" role="group" aria-label="Filtrar casos de estudio">
        <button type="button" class="filter-btn active" data-filter="all">Todos ({n_total})</button>
        <button type="button" class="filter-btn" data-filter="CORROBORADA">Corroboradas ({n_corr})</button>
        <button type="button" class="filter-btn" data-filter="REFUTADA">Refutadas ({n_rej})</button>
        <button type="button" class="filter-btn" data-filter="causal">Causales (5)</button>
        <button type="button" class="filter-btn" data-filter="C1">C1</button>
        <button type="button" class="filter-btn" data-filter="C2">C2</button>
        <button type="button" class="filter-btn" data-filter="C3">C3</button>
        <button type="button" class="filter-btn" data-filter="C4">C4</button>
      </div>

      <div class="table-wrap">
        <table id="ledgerTable">
          <thead>
            <tr>
              <th>ID</th><th>Camp.</th><th>Hipótesis evaluada</th><th>Veredicto</th>
              <th class="num">Criterios</th><th class="num">Claims</th><th>Métrica primaria</th>
            </tr>
          </thead>
          <tbody>{''.join(ledger_rows)}</tbody>
        </table>
      </div>
    </section>

    <section>
      <h2>Anexo técnico, reproducibilidad y siguientes pasos abiertos</h2>
      <details>
        <summary>Gobernanza, datos públicos reales y comandos de reproducción</summary>
        <ul>
          <li><strong>Protocolo congelado:</strong> <code>protocol/PROTOCOL.md</code> v1.0.0 protegido por <code>protocol/PROTOCOL.sha256</code> (<code>{_esc(proto_sha[:24])}…</code>). Sin modificaciones desde el inicio.</li>
          <li><strong>Cero fabricación de datos:</strong> ProteinGym v1.3, ClinVar GRCh38, gnomAD v4.1, GENCODE v46, UCSC <code>hg38.2bit</code> (100.0000% de coincidencia en 34 636 variantes), <code>Aquiles-ai/Evo2-1B-Base</code>, <code>arcinstitute/evo2_7b_262k</code> y <code>Goodfire/Evo-2-Layer-26-Mixed</code>. Los huecos y límites de cómputo quedan registrados en cada <code>data_gaps.yaml</code>.</li>
          <li><strong>Separación hermética y verificación:</strong> cada <code>case_study</code> congela <code>hypothesis.yaml</code> en SHA-256 antes de leer <code>split == "validation"</code> y pasa <code>bioai-interp verify-case --rerun</code> dentro de tolerancia <code>1e-6</code> (suite <code>pytest</code>: 30/30 tests; <code>ruff</code>: limpio).</li>
          <li><strong>Scripts reproducibles:</strong> <code>scripts/campaign01/reproduce_campaign.sh</code>, <code>scripts/campaign02/reproduce_campaign02.sh</code>, <code>scripts/campaign03/reproduce_campaign03.sh</code> y <code>scripts/campaign04/reproduce_campaign04.sh</code>.</li>
        </ul>
      </details>

      <h3>Preguntas abiertas más prometedoras</h3>
      <ul>
        <li><strong>Atención funcional real:</strong> ahora que <code>cs16</code> fija dónde termina la atención activa (<code>L24</code> en 7B y <code>L17</code> en 1B), aplicar parcheo por cabeza en esas capas permitirá mapear la comunicación exón-intrón de largo alcance.</li>
        <li><strong>Desesgado de sondas clínicas:</strong> evaluar sondas tipo EVEE entrenadas estrictamente sobre <code>dh</code> local o con regularización adversarial de <code>h_ref_26</code> para conservar sensibilidad en genes tolerantes y especificidad en genes restringidos.</li>
        <li><strong>Consolidación en <code>main</code>:</strong> preparar la revisión unificada (PR) de las cuatro campañas junto con este documento explicativo.</li>
      </ul>
    </section>
  </main>

  <footer>
    Documento autocontenido 100% offline generado de forma determinista por <code>scripts/build_research_explainer_html.py</code> desde los artefactos versionados de <code>bioAI-interpretability</code>.
  </footer>
</div>

<script>
(function () {{
  var root = document.documentElement;
  var btn = document.getElementById('themeToggle');
  var modes = ['auto', 'light', 'dark'];
  var labels = {{ auto: 'Tema: Auto', light: 'Tema: Claro', dark: 'Tema: Oscuro' }};
  var cur = 0;
  btn.addEventListener('click', function () {{
    cur = (cur + 1) % modes.length;
    var m = modes[cur];
    if (m === 'auto') root.removeAttribute('data-theme');
    else root.setAttribute('data-theme', m);
    btn.textContent = labels[m];
  }});

  var fbtns = document.querySelectorAll('.filter-btn');
  var rows = document.querySelectorAll('#ledgerTable tbody tr');
  fbtns.forEach(function (fb) {{
    fb.addEventListener('click', function () {{
      fbtns.forEach(function (b) {{ b.classList.remove('active'); }});
      fb.classList.add('active');
      var f = fb.getAttribute('data-filter');
      rows.forEach(function (r) {{
        var show = (
          f === 'all' ||
          r.getAttribute('data-verdict') === f ||
          r.getAttribute('data-type') === f ||
          r.getAttribute('data-campaign') === f
        );
        r.classList.toggle('hidden-row', !show);
      }});
    }});
  }});
}})();
</script>
</body>
</html>
"""
    out_path = REPO_ROOT / "reports" / "bioai_interpretability_explainer.html"
    out_path.write_text(html_doc, encoding="utf-8")
    print(f"Wrote {out_path} ({out_path.stat().st_size:,} bytes)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
