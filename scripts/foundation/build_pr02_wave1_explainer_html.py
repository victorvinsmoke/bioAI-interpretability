#!/usr/bin/env python3
"""Build self-contained, 100% offline light-mode HTML explainer for PR #2 (Wave 1: cs20-cs22).

Reads verified `metrics.json`, `evidence_bundle.yaml`, `rejected_hypotheses.yaml`,
`claims.yaml`, `independent_validation.json`, and `block_c_rcsb_era_metadata.json` directly
from `case_studies/cs20..cs22` and emits `reports/pr02_wave1_bioknow_explainer.html`.

Zero external URLs/CDNs, light-only editorial palette, installed crisp sans stack
(`Lato` / `Noto Sans`), custom pedagogical SVG drawings ("dibujos"), and data-driven SVG charts.
"""

from __future__ import annotations

import html
import json
import sys
from pathlib import Path
from typing import Any

import yaml

REPO_ROOT = Path(__file__).resolve().parents[2]

OLD_PR2_SNAPSHOT: dict[str, Any] = {
    "cs20": {
        "comp_lift": 0.246988,
        "rand_lift": 0.198213,
        "rho": -0.429099,
        "spec_margin": 0.314414,
        "bss": 0.527915,
        "ankh_l4_val": 1.0,
        "ankh_l4_rand": 1.0,
        "ankh_l4_comp": 0.985915,
        "ankh_l4_depth": 0.0,
        "esm_l4_val": 1.0,
        "esm_l4_rand": 1.0,
        "esm_l4_depth": 0.0,
    },
    "cs21": {
        "selected_model": "ankh_base",
        "selected_readout": "active_site_mean",
        "val_auroc": 0.561854,
        "comp_auroc": 0.697952,
        "rand_auroc": 0.693477,
        "q_fdr": 0.171495,
        "mpnn_chain_p": 0.000999,
    },
    "cs22": {
        "plm_delta": 0.097625,
        "did": 0.071134,
        "comp_resid": 0.119302,
        "rw_lift": -0.099589,
        "p_flip": 0.085957,
        "pre_ai_did": 0.009707,
        "ai_explicit_n": 11,
        "post_unver_n": 31,
        "pre_ai_n": 18,
    },
}

MODEL_LABELS: dict[str, str] = {
    "nt_v2_50m": "NT-v2 (50M, ADN)",
    "hyenadna_tiny_1k": "HyenaDNA (1k, ADN)",
    "esm2_t6_8m": "ESM-2 (8M, Proteína)",
    "ankh_base": "Ankh-base (T5, Proteína)",
    "proteinmpnn_v48_020": "ProteinMPNN (Grafo 3D)",
}

MODEL_SHORT: dict[str, str] = {
    "nt_v2_50m": "NT-v2",
    "hyenadna_tiny_1k": "HyenaDNA",
    "esm2_t6_8m": "ESM-2 8M",
    "ankh_base": "Ankh-base",
    "proteinmpnn_v48_020": "ProteinMPNN",
}

MODALITY_COLORS: dict[str, tuple[str, str]] = {
    "dna": ("#1b4d7a", "#e8f0f8"),
    "protein": ("#1f6f54", "#e6f4ee"),
    "structure_3d": ("#a66312", "#fbf1e3"),
}


def _esc(val: Any) -> str:
    return html.escape(str(val))


def _fmt(val: float, digits: int = 3, signed: bool = False) -> str:
    if signed:
        return f"{val:+.{digits}f}"
    return f"{val:.{digits}f}"


def _load_case(rel: str) -> dict[str, Any]:
    cdir = REPO_ROOT / rel
    metrics = json.loads((cdir / "metrics.json").read_text(encoding="utf-8"))
    bundle = yaml.safe_load((cdir / "evidence_bundle.yaml").read_text(encoding="utf-8"))
    hyp = yaml.safe_load((cdir / "hypothesis.yaml").read_text(encoding="utf-8"))
    claims = yaml.safe_load((cdir / "claims.yaml").read_text(encoding="utf-8"))
    rej_path = cdir / "rejected_hypotheses.yaml"
    rej = yaml.safe_load(rej_path.read_text(encoding="utf-8")) if rej_path.is_file() else {"rejected_hypotheses": []}
    ind_path = cdir / "independent_validation.json"
    ind = json.loads(ind_path.read_text(encoding="utf-8")) if ind_path.is_file() else {}
    return {
        "dir": cdir,
        "metrics": metrics,
        "bundle": bundle,
        "hyp": hyp,
        "claims": claims,
        "rejected": rej.get("rejected_hypotheses", []),
        "ind": ind,
    }


def _svg_campaign_overview(cs20: dict[str, Any], cs21: dict[str, Any], cs22: dict[str, Any]) -> str:
    """Anchor pedagogical drawing: Wave 0 (3 biological blocks) -> 5 AI models -> 3 Wave 1 verdicts."""
    v20 = "FALSIFICADO" if cs20["rejected"] else "CORROBORADO"
    v21 = "FALSIFICADO" if cs21["rejected"] else "CORROBORADO"
    v22 = "FALSIFICADO" if cs22["rejected"] else "CORROBORADO"
    c20_fill = "#fbe9ec" if cs20["rejected"] else "#e6f4ee"
    c20_stroke = "#9e2f44" if cs20["rejected"] else "#1f6f54"
    c21_fill = "#fbe9ec" if cs21["rejected"] else "#e6f4ee"
    c21_stroke = "#9e2f44" if cs21["rejected"] else "#1f6f54"
    c22_fill = "#fbe9ec" if cs22["rejected"] else "#e6f4ee"
    c22_stroke = "#9e2f44" if cs22["rejected"] else "#1f6f54"

    n_rej_20 = len(cs20["rejected"])
    n_tot_20 = len(cs20["hyp"]["falsification_criteria"])
    n_rej_21 = len(cs21["rejected"])
    n_tot_21 = len(cs21["hyp"]["falsification_criteria"])
    n_rej_22 = len(cs22["rejected"])
    n_tot_22 = len(cs22["hyp"]["falsification_criteria"])

    return f"""
<svg viewBox="0 0 980 390" role="img" aria-label="Arquitectura general de las Olas 0 y 1 sobre BioKnow-Triplets">
  <defs>
    <marker id="arr" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse">
      <path d="M 0 1.5 L 8.5 5 L 0 8.5 z" fill="#52606d"/>
    </marker>
  </defs>

  <!-- Stage headers -->
  <text x="155" y="26" text-anchor="middle" font-size="13" font-weight="700" fill="#1b4d7a">OLA 0 (PR #1) · CORPUS REAL</text>
  <text x="485" y="26" text-anchor="middle" font-size="13" font-weight="700" fill="#1f6f54">EXTRACCIÓN EN NUBE · 5 MODELOS</text>
  <text x="820" y="26" text-anchor="middle" font-size="13" font-weight="700" fill="#9e2f44">OLA 1 (PR #2) · JUEZ POPPERIANO</text>

  <!-- Column 1: 3 Biological Blocks with mini-drawings -->
  <!-- Block A -->
  <rect x="20" y="44" width="270" height="98" rx="10" fill="#f4f8fc" stroke="#b9cfe4" stroke-width="1.5"/>
  <!-- Mini DNA->AA->3D icon -->
  <path d="M36 70 Q44 60 52 70 T68 70" fill="none" stroke="#1b4d7a" stroke-width="2.2"/>
  <path d="M36 78 Q44 88 52 78 T68 78" fill="none" stroke="#5b87b2" stroke-width="2.2"/>
  <circle cx="44" cy="108" r="5" fill="#1f6f54"/><circle cx="56" cy="104" r="5" fill="#1f6f54"/><circle cx="64" cy="114" r="5" fill="#a66312"/>
  <line x1="44" y1="108" x2="56" y2="104" stroke="#1f6f54" stroke-width="2"/>
  <line x1="56" y1="104" x2="64" y2="114" stroke="#a66312" stroke-width="2"/>
  <text x="84" y="68" font-size="13.5" font-weight="700" fill="#1c2228">Bloque A · 540 Tripletas</text>
  <text x="84" y="88" font-size="12.2" fill="#43505c">ADN + Secuencia + Cristal 3D</text>
  <text x="84" y="106" font-size="12" fill="#52606d">Archaea · Bacteria · Eukaryota</text>
  <text x="84" y="124" font-size="12" font-weight="600" fill="#1b4d7a">0 % homología entre particiones</text>

  <!-- Block B -->
  <rect x="20" y="158" width="270" height="98" rx="10" fill="#f3faf6" stroke="#add6c4" stroke-width="1.5"/>
  <!-- Convergent folds icon: helix bundle vs beta sheet pointing to same star -->
  <rect x="36" y="180" width="12" height="28" rx="5" fill="#1f6f54" opacity="0.85"/>
  <polygon points="36,225 52,225 44,213" fill="#a66312"/>
  <circle cx="64" cy="205" r="7" fill="#fdf2e9" stroke="#9e2f44" stroke-width="2"/>
  <circle cx="64" cy="205" r="2.5" fill="#9e2f44"/>
  <text x="84" y="182" font-size="13.5" font-weight="700" fill="#1c2228">Bloque B · 93 Enzimas NISE</text>
  <text x="84" y="202" font-size="12.2" fill="#43505c">Misma reacción química (29 EC)</text>
  <text x="84" y="220" font-size="12" fill="#52606d">Pliegues 3D distintos (&lt; 20 % id.)</text>
  <text x="84" y="238" font-size="12" font-weight="600" fill="#1f6f54">84 pares de evolución convergente</text>

  <!-- Block C -->
  <rect x="20" y="272" width="270" height="98" rx="10" fill="#fcf7f0" stroke="#e3c598" stroke-width="1.5"/>
  <!-- Synthetic cube/blueprint icon -->
  <rect x="38" y="300" width="26" height="26" rx="4" fill="none" stroke="#a66312" stroke-width="2" stroke-dasharray="4 2"/>
  <circle cx="51" cy="313" r="5" fill="#a66312"/>
  <text x="84" y="296" font-size="13.5" font-weight="700" fill="#1c2228">Bloque C · 100 De novo</text>
  <text x="84" y="316" font-size="12.2" fill="#43505c">Proteínas artificiales sin evolución</text>
  <text x="84" y="334" font-size="12" fill="#52606d">Emparejadas 1:1 con naturales</text>
  <text x="84" y="352" font-size="12" font-weight="600" fill="#a66312">Estratificadas pre-IA vs. era IA</text>

  <!-- Arrows Col 1 -> Col 2 -->
  <line x1="292" y1="93" x2="346" y2="145" stroke="#52606d" stroke-width="1.6" marker-end="url(#arr)"/>
  <line x1="292" y1="207" x2="346" y2="207" stroke="#52606d" stroke-width="1.6" marker-end="url(#arr)"/>
  <line x1="292" y1="321" x2="346" y2="268" stroke="#52606d" stroke-width="1.6" marker-end="url(#arr)"/>
  <text x="319" y="196" text-anchor="middle" font-size="12" fill="#43505c">extrae</text>

  <!-- Column 2: 5 Model families + 5 Null Controls -->
  <rect x="352" y="54" width="266" height="214" rx="12" fill="#ffffff" stroke="#cbd5e1" stroke-width="1.6"/>
  <text x="485" y="78" text-anchor="middle" font-size="13" font-weight="700" fill="#1c2228">3 Modalidades × (Entrenado vs. Azar)</text>

  <rect x="368" y="92" width="234" height="46" rx="7" fill="#e8f0f8" stroke="#b9cfe4"/>
  <text x="380" y="111" font-size="12.5" font-weight="700" fill="#1b4d7a">Modelos de ADN</text>
  <text x="380" y="128" font-size="12" fill="#334e68">NT-v2 (50M) · HyenaDNA-tiny (1k)</text>

  <rect x="368" y="148" width="234" height="46" rx="7" fill="#e6f4ee" stroke="#add6c4"/>
  <text x="380" y="167" font-size="12.5" font-weight="700" fill="#1f6f54">Modelos de Proteína (pLMs)</text>
  <text x="380" y="184" font-size="12" fill="#234e3f">ESM-2 (8M, 6 capas) · Ankh-base (48 capas)</text>

  <rect x="368" y="204" width="234" height="48" rx="7" fill="#fbf1e3" stroke="#e3c598"/>
  <text x="380" y="223" font-size="12.5" font-weight="700" fill="#a66312">Grafo Geométrico 3D</text>
  <text x="380" y="240" font-size="12" fill="#6b420c">ProteinMPNN v_48_020 (3 enc + 3 dec)</text>

  <!-- Firewall box below models -->
  <rect x="352" y="282" width="266" height="86" rx="10" fill="#f8fafc" stroke="#94a3b8" stroke-dasharray="5 3" stroke-width="1.4"/>
  <text x="485" y="304" text-anchor="middle" font-size="12.5" font-weight="700" fill="#1c2228">5 Controles Nulos Obligatorios</text>
  <text x="485" y="324" text-anchor="middle" font-size="12" fill="#43505c">Pesos aleatorios · Composición AA/GC</text>
  <text x="485" y="342" text-anchor="middle" font-size="12" fill="#43505c">Permutación de etiquetas (FDR) · Prior BSS</text>
  <text x="485" y="359" text-anchor="middle" font-size="12" font-weight="600" fill="#1b4d7a">Partición ciega sin homología (semilla 42)</text>

  <!-- Arrows Col 2 -> Col 3 -->
  <line x1="620" y1="130" x2="676" y2="94" stroke="#52606d" stroke-width="1.6" marker-end="url(#arr)"/>
  <line x1="620" y1="207" x2="676" y2="207" stroke="#52606d" stroke-width="1.6" marker-end="url(#arr)"/>
  <line x1="620" y1="280" x2="676" y2="320" stroke="#52606d" stroke-width="1.6" marker-end="url(#arr)"/>
  <text x="648" y="196" text-anchor="middle" font-size="12" fill="#43505c">evalúa</text>

  <!-- Column 3: 3 Case Studies & Verdicts -->
  <rect x="682" y="44" width="278" height="98" rx="10" fill="{c20_fill}" stroke="{c20_stroke}" stroke-width="1.8"/>
  <text x="698" y="68" font-size="13.5" font-weight="700" fill="#1c2228">cs20 · Jerarquía L1–L5</text>
  <text x="698" y="88" font-size="12.2" font-weight="700" fill="{c20_stroke}">{v20} ({n_rej_20}/{n_tot_20} criterios fallan)</text>
  <text x="698" y="107" font-size="12" fill="#334155">Especialización multimodal clara,</text>
  <text x="698" y="124" font-size="12" fill="#334155">pero sin orden monótono por capas.</text>

  <rect x="682" y="158" width="278" height="98" rx="10" fill="{c21_fill}" stroke="{c21_stroke}" stroke-width="1.8"/>
  <text x="698" y="182" font-size="13.5" font-weight="700" fill="#1c2228">cs21 · Convergencia NISE</text>
  <text x="698" y="202" font-size="12.2" font-weight="700" fill="{c21_stroke}">{v21} ({n_rej_21}/{n_tot_21} criterios fallan)</text>
  <text x="698" y="221" font-size="12" fill="#334155">Ningún modelo supera composición AA;</text>
  <text x="698" y="238" font-size="12" fill="#334155">el pliegue 3D domina sobre la química.</text>

  <rect x="682" y="272" width="278" height="98" rx="10" fill="{c22_fill}" stroke="{c22_stroke}" stroke-width="1.8"/>
  <text x="698" y="296" font-size="13.5" font-weight="700" fill="#1c2228">cs22 · De novo vs. Natural</text>
  <text x="698" y="316" font-size="12.2" font-weight="700" fill="{c22_stroke}">{v22} ({n_rej_22}/{n_tot_22} criterios fallan)</text>
  <text x="698" y="335" font-size="12" fill="#334155">El preentrenamiento amortigua el salto</text>
  <text x="698" y="352" font-size="12" fill="#334155">y destapa circularidad en diseños IA.</text>
</svg>
"""


def _svg_cs20_drawing_and_matrix(cs20: dict[str, Any]) -> str:
    """Drawing of the 5 biological levels + empirical modality winner chart + L4 k-matched fix drawing."""
    m = cs20["metrics"]
    pm = m["per_model_results"]
    models = ["nt_v2_50m", "hyenadna_tiny_1k", "esm2_t6_8m", "ankh_base", "proteinmpnn_v48_020"]
    levels = ["L1", "L2", "L3", "L4", "L5"]
    level_titles = {
        "L1": "L1 · Gramática ADN (GC / GC3)",
        "L2": "L2 · Estructura local (Hélice / Lámina / RSA)",
        "L3": "L3 · Pliegue global 3D (CATH / Contactos)",
        "L4": "L4 · Bolsillo catalítico (Activos vs. k no-activos)",
        "L5": "L5 · Función enzimática (Enzima + Clase EC)",
    }

    # Build clean horizontal dot/bar comparison per level (5 rows x 5 models + composition baseline)
    rows_svg: list[str] = []
    y0 = 228
    row_h = 56
    x_bar0 = 335
    bar_w = 520

    def _x(score: float) -> float:
        s_clamped = max(0.0, min(1.0, score))
        return x_bar0 + s_clamped * bar_w

    # Grid ticks 0.0 .. 1.0
    for tick in (0.0, 0.25, 0.50, 0.75, 1.0):
        xt = _x(tick)
        rows_svg.append(
            f'<line x1="{xt:.1f}" y1="{y0 - 18}" x2="{xt:.1f}" y2="{y0 + 5 * row_h - 10}" '
            f'stroke="#e2e8f0" stroke-width="1"/>'
            f'<text x="{xt:.1f}" y="{y0 - 24}" text-anchor="middle" font-size="12" fill="#64748b">{tick:.2f}</text>'
        )

    model_colors = {
        "nt_v2_50m": "#1b4d7a",
        "hyenadna_tiny_1k": "#5b87b2",
        "esm2_t6_8m": "#3b9b78",
        "ankh_base": "#155e43",
        "proteinmpnn_v48_020": "#b86b11",
    }

    for idx_l, lv in enumerate(levels):
        yc = y0 + idx_l * row_h + 14
        comp_s = float(pm["ankh_base"]["levels"][lv]["composition_null_score"])
        xc = _x(comp_s)
        sel_m = m["selected_primary_models"][lv]
        sel_val = float(pm[sel_m]["levels"][lv]["val_score"])

        rows_svg.append(
            f'<rect x="16" y="{yc - 20}" width="948" height="44" rx="7" fill="{"#f8fafc" if idx_l % 2 == 0 else "#ffffff"}"/>'
            f'<text x="28" y="{yc + 4}" font-size="12.6" font-weight="700" fill="#1c2228">{_esc(level_titles[lv])}</text>'
            f'<line x1="{x_bar0}" y1="{yc}" x2="{x_bar0 + bar_w}" y2="{yc}" stroke="#cbd5e1" stroke-width="1.5"/>'
            f'<line x1="{xc:.1f}" y1="{yc - 14}" x2="{xc:.1f}" y2="{yc + 14}" stroke="#9e2f44" stroke-width="2" stroke-dasharray="3 2"/>'
        )
        # Plot each model point (with tiny vertical jitter if close)
        jitters = {"nt_v2_50m": -7, "hyenadna_tiny_1k": 7, "esm2_t6_8m": -6, "ankh_base": 6, "proteinmpnn_v48_020": 0}
        for mk in models:
            sc = float(pm[mk]["levels"][lv]["val_score"])
            xm = _x(sc)
            ym = yc + jitters[mk]
            r = 7.2 if mk == sel_m else 5.2
            sw = 2.2 if mk == sel_m else 1.0
            stroke = "#1c2228" if mk == sel_m else "#ffffff"
            rows_svg.append(
                f'<circle cx="{xm:.1f}" cy="{ym:.1f}" r="{r}" fill="{model_colors[mk]}" stroke="{stroke}" stroke-width="{sw}"/>'
            )
        rows_svg.append(
            f'<text x="872" y="{yc + 4}" font-size="12" font-weight="700" fill="{model_colors[sel_m]}">'
            f'{_esc(MODEL_SHORT[sel_m])}: {sel_val:.2f}</text>'
        )

    return f"""
<svg viewBox="0 0 980 530" role="img" aria-label="Dibujo de los 5 niveles biológicos en cs20 y rendimiento comparado por modalidad">
  <!-- Top biological drawing: 5 levels along a single gene-to-enzyme cartoon -->
  <rect x="16" y="12" width="948" height="142" rx="10" fill="#f5f8fb" stroke="#d5e0eb"/>
  <text x="32" y="34" font-size="13" font-weight="700" fill="#1b4d7a">DIBUJO MECANÍSTICO · LOS 5 NIVELES SOBRE UNA MISMA MOLÉCULA (BLOQUE A, 540 PROTEÍNAS)</text>

  <!-- L1 DNA double helix cartoon -->
  <g transform="translate(36, 48)">
    <rect x="0" y="0" width="164" height="92" rx="8" fill="#ffffff" stroke="#b9cfe4"/>
    <path d="M18 32 C34 14, 50 50, 66 32 C82 14, 98 50, 114 32 C130 14, 142 42, 148 32" fill="none" stroke="#1b4d7a" stroke-width="2.4"/>
    <path d="M18 44 C34 62, 50 26, 66 44 C82 62, 98 26, 114 44 C130 62, 142 34, 148 44" fill="none" stroke="#6aa0d2" stroke-width="2.4"/>
    <line x1="34" y1="24" x2="34" y2="52" stroke="#94a3b8" stroke-width="1.4"/>
    <line x1="66" y1="32" x2="66" y2="44" stroke="#94a3b8" stroke-width="1.4"/>
    <line x1="98" y1="24" x2="98" y2="52" stroke="#94a3b8" stroke-width="1.4"/>
    <text x="82" y="72" text-anchor="middle" font-size="12" font-weight="700" fill="#1b4d7a">L1 · Codones / GC3</text>
    <text x="82" y="86" text-anchor="middle" font-size="12" fill="#52606d">3.ª letra sinónima del ADN</text>
  </g>

  <!-- L2 Secondary structure cartoon (helix + beta strand) -->
  <g transform="translate(220, 48)">
    <rect x="0" y="0" width="168" height="92" rx="8" fill="#ffffff" stroke="#e3c598"/>
    <path d="M18 36 C24 18, 32 54, 38 36 C44 18, 52 54, 58 36 C64 18, 72 54, 78 36" fill="none" stroke="#b86b11" stroke-width="3"/>
    <polygon points="94,30 134,30 134,24 148,36 134,48 134,42 94,42" fill="#d98a2b"/>
    <text x="84" y="72" text-anchor="middle" font-size="12" font-weight="700" fill="#a66312">L2 · Geometría local</text>
    <text x="84" y="86" text-anchor="middle" font-size="12" fill="#52606d">Hélice α, lámina β y agua</text>
  </g>

  <!-- L3 Global 3D topology cartoon -->
  <g transform="translate(408, 48)">
    <rect x="0" y="0" width="168" height="92" rx="8" fill="#ffffff" stroke="#e3c598"/>
    <ellipse cx="84" cy="35" rx="44" ry="20" fill="#fdf3e6" stroke="#b86b11" stroke-width="2"/>
    <path d="M52 35 Q84 12 116 35 Q84 56 52 35" fill="none" stroke="#a66312" stroke-width="1.8"/>
    <circle cx="62" cy="31" r="3.5" fill="#9e2f44"/><circle cx="104" cy="38" r="3.5" fill="#9e2f44"/>
    <line x1="62" y1="31" x2="104" y2="38" stroke="#9e2f44" stroke-width="1.5" stroke-dasharray="3 2"/>
    <text x="84" y="72" text-anchor="middle" font-size="12" font-weight="700" fill="#a66312">L3 · Pliegue 3D global</text>
    <text x="84" y="86" text-anchor="middle" font-size="12" fill="#52606d">Clase CATH y contactos lejanos</text>
  </g>

  <!-- L4 Catalytic pocket cartoon -->
  <g transform="translate(596, 48)">
    <rect x="0" y="0" width="168" height="92" rx="8" fill="#ffffff" stroke="#add6c4"/>
    <path d="M40 20 C40 54, 128 54, 128 20" fill="#eef8f3" stroke="#1f6f54" stroke-width="2.2"/>
    <circle cx="66" cy="39" r="4.5" fill="#9e2f44"/>
    <circle cx="84" cy="44" r="4.5" fill="#9e2f44"/>
    <circle cx="102" cy="38" r="4.5" fill="#9e2f44"/>
    <text x="84" y="72" text-anchor="middle" font-size="12" font-weight="700" fill="#1f6f54">L4 · Sitio activo</text>
    <text x="84" y="86" text-anchor="middle" font-size="12" fill="#52606d">Tríada vs. k residuos</text>
  </g>

  <!-- L5 Enzyme EC reaction cartoon -->
  <g transform="translate(784, 48)">
    <rect x="0" y="0" width="164" height="92" rx="8" fill="#ffffff" stroke="#add6c4"/>
    <circle cx="42" cy="35" r="11" fill="#1b4d7a" opacity="0.85"/>
    <line x1="58" y1="35" x2="96" y2="35" stroke="#1f6f54" stroke-width="2.2" marker-end="url(#arr)"/>
    <polygon points="110,24 126,24 118,36" fill="#1f6f54"/>
    <polygon points="112,38 128,38 120,49" fill="#a66312"/>
    <text x="82" y="72" text-anchor="middle" font-size="12" font-weight="700" fill="#1f6f54">L5 · Clase química EC</text>
    <text x="82" y="86" text-anchor="middle" font-size="12" fill="#52606d">¿Enzima y qué reacción?</text>
  </g>

  <!-- Legend for bottom chart -->
  <text x="28" y="178" font-size="12.5" font-weight="700" fill="#1c2228">Puntuación en validación ciega (R² / Macro-F1 / AUROC) frente al techo trivial de composición:</text>
  <circle cx="350" cy="508" r="5.5" fill="#1b4d7a"/><text x="362" y="512" font-size="12" fill="#334155">NT-v2 (ADN)</text>
  <circle cx="458" cy="508" r="5.5" fill="#5b87b2"/><text x="470" y="512" font-size="12" fill="#334155">HyenaDNA</text>
  <circle cx="556" cy="508" r="5.5" fill="#3b9b78"/><text x="568" y="512" font-size="12" fill="#334155">ESM-2 8M</text>
  <circle cx="652" cy="508" r="5.5" fill="#155e43"/><text x="664" y="512" font-size="12" fill="#334155">Ankh-base</text>
  <circle cx="754" cy="508" r="5.5" fill="#b86b11"/><text x="766" y="512" font-size="12" fill="#334155">ProteinMPNN</text>
  <line x1="864" y1="502" x2="864" y2="515" stroke="#9e2f44" stroke-width="2" stroke-dasharray="3 2"/>
  <text x="872" y="512" font-size="12" font-weight="600" fill="#9e2f44">Nulo comp.</text>

  {"".join(rows_svg)}
</svg>
"""


def _svg_cs20_depth_and_l4_bug(cs20: dict[str, Any]) -> str:
    """Two-panel visual: Left = drawing of the L4 sample-size shrinkage bug we fixed; Right = depth trajectory L2-L5."""
    pm = cs20["metrics"]["per_model_results"]
    esm_d = [float(pm["esm2_t6_8m"]["levels"][f"L{k}"]["best_layer_depth"]) for k in (2, 3, 4, 5)]
    ank_d = [float(pm["ankh_base"]["levels"][f"L{k}"]["best_layer_depth"]) for k in (2, 3, 4, 5)]
    rho_val = float(cs20["metrics"]["val_plm_depth_order_spearman_rho_l2_l5"])

    # Right panel coordinates: x from 560..920 for L2, L3, L4, L5; y from 230 (depth 0.0) to 78 (depth 1.0)
    xs = [585, 690, 795, 900]

    def _yd(d: float) -> float:
        return 232.0 - d * 148.0

    esm_pts = " ".join(f"{x},{_yd(d):.1f}" for x, d in zip(xs, esm_d, strict=False))
    ank_pts = " ".join(f"{x},{_yd(d):.1f}" for x, d in zip(xs, ank_d, strict=False))
    esm_circles_list = []
    ank_circles_list = []
    for x, de, da in zip(xs, esm_d, ank_d, strict=False):
        same = abs(de - da) < 0.03
        dx = -6.0 if same else 0.0
        ey_lbl = (_yd(de) + 21.0) if (not same and da >= de) else (_yd(de) - 11.0)
        ay_lbl = (_yd(da) - 11.0) if (not same and da >= de) else (_yd(da) + 21.0)
        esm_circles_list.append(
            f'<circle cx="{x + dx:.1f}" cy="{_yd(de):.1f}" r="6" fill="#3b9b78" stroke="#ffffff" stroke-width="1.5"/>'
            f'<text x="{x + dx:.1f}" y="{ey_lbl:.1f}" text-anchor="middle" font-size="12" font-weight="700" fill="#1f6f54">{de:.2f}</text>'
        )
        ank_circles_list.append(
            f'<rect x="{x - dx - 5.5:.1f}" y="{_yd(da) - 5.5:.1f}" width="11" height="11" rx="2" fill="#1b4d7a" stroke="#ffffff" stroke-width="1.5"/>'
            f'<text x="{x - dx:.1f}" y="{ay_lbl:.1f}" text-anchor="middle" font-size="12" font-weight="700" fill="#1b4d7a">{da:.2f}</text>'
        )
    esm_circles = "".join(esm_circles_list)
    ank_circles = "".join(ank_circles_list)

    ank_l4_new = float(pm["ankh_base"]["levels"]["L4"]["val_score"])
    ank_l4_rnd_new = float(pm["ankh_base"]["levels"]["L4"]["random_weights_score"])

    return f"""
<svg viewBox="0 0 980 295" role="img" aria-label="Corrección del sesgo de tamaño muestral en L4 y curva de profundidad óptima L2 a L5">
  <!-- Left panel: Drawing of the L4 sample-size variance bug fixed in our audit -->
  <rect x="16" y="14" width="468" height="266" rx="10" fill="#ffffff" stroke="#cbd5e1"/>
  <text x="34" y="38" font-size="13" font-weight="700" fill="#9e2f44">ERROR CORREGIDO EN L4 · SESGO DE TAMAÑO MUESTRAL (1/k vs. 1/200)</text>

  <!-- Before box -->
  <rect x="34" y="54" width="432" height="94" rx="8" fill="#fbe9ec" stroke="#e4b4be"/>
  <text x="48" y="74" font-size="12.2" font-weight="700" fill="#9e2f44">Antes en PR #2 (sesgado): 3 sitios activos vs. 200 residuos restantes</text>
  <!-- 3 dots wide scatter vs 200 dots tight cluster -->
  <circle cx="88" cy="107" r="22" fill="none" stroke="#9e2f44" stroke-dasharray="3 2"/>
  <circle cx="79" cy="100" r="4" fill="#9e2f44"/><circle cx="99" cy="114" r="4" fill="#9e2f44"/><circle cx="90" cy="94" r="4" fill="#9e2f44"/>
  <text x="88" y="141" text-anchor="middle" font-size="12" fill="#7f1d1d">Media k≈3</text>

  <circle cx="204" cy="107" r="7" fill="#9e2f44" opacity="0.25"/>
  <circle cx="204" cy="107" r="3.5" fill="#7f1d1d"/>
  <text x="204" y="141" text-anchor="middle" font-size="12" fill="#7f1d1d">Media 200 (65×)</text>

  <text x="296" y="98" font-size="12" font-weight="700" fill="#9e2f44">Ruido gaussiano:</text>
  <text x="296" y="116" font-size="12.5" font-weight="700" fill="#7f1d1d">AUROC = 1.000</text>
  <text x="296" y="134" font-size="12" fill="#7f1d1d">Satura en capa 0</text>

  <!-- After box -->
  <rect x="34" y="162" width="432" height="102" rx="8" fill="#e6f4ee" stroke="#add6c4"/>
  <text x="48" y="182" font-size="12.2" font-weight="700" fill="#1f6f54">Corregido: 3 sitios activos vs. 3 no-activos emparejados (k-matched)</text>
  <circle cx="92" cy="216" r="21" fill="none" stroke="#1f6f54" stroke-dasharray="3 2"/>
  <circle cx="83" cy="210" r="4" fill="#1f6f54"/><circle cx="102" cy="222" r="4" fill="#1f6f54"/><circle cx="94" cy="204" r="4" fill="#1f6f54"/>
  <text x="92" y="252" text-anchor="middle" font-size="12" fill="#155e43">k activos</text>

  <circle cx="218" cy="216" r="21" fill="none" stroke="#1b4d7a" stroke-dasharray="3 2"/>
  <circle cx="209" cy="221" r="4" fill="#1b4d7a"/><circle cx="226" cy="209" r="4" fill="#1b4d7a"/><circle cx="219" cy="225" r="4" fill="#1b4d7a"/>
  <text x="218" y="252" text-anchor="middle" font-size="12" fill="#1b4d7a">k no-activos (igual varianza)</text>

  <text x="292" y="205" font-size="12" font-weight="700" fill="#155e43">Ankh L4 real: {ank_l4_new:.3f}</text>
  <text x="292" y="223" font-size="12" fill="#234e3f">vs. pesos azar: {ank_l4_rnd_new:.3f}</text>
  <text x="292" y="241" font-size="12" fill="#234e3f">Ruido puro cae a ~0.50</text>

  <!-- Right panel: Optimal normalized layer depth d* = l*/L across L2->L5 -->
  <rect x="502" y="14" width="462" height="266" rx="10" fill="#ffffff" stroke="#cbd5e1"/>
  <text x="522" y="38" font-size="13" font-weight="700" fill="#1b4d7a">PROFUNDIDAD ÓPTIMA DE CAPA (d* = l*/L) · ρ MEDIO = {rho_val:+.3f}</text>

  <!-- Y axis grid -->
  <line x1="552" y1="84" x2="932" y2="84" stroke="#e2e8f0"/><text x="542" y="88" text-anchor="end" font-size="12" fill="#64748b">1.0</text>
  <line x1="552" y1="158" x2="932" y2="158" stroke="#e2e8f0"/><text x="542" y="162" text-anchor="end" font-size="12" fill="#64748b">0.5</text>
  <line x1="552" y1="232" x2="932" y2="232" stroke="#cbd5e1"/><text x="542" y="236" text-anchor="end" font-size="12" fill="#64748b">0.0</text>

  <!-- Ideal monotonic diagonal reference -->
  <line x1="585" y1="210" x2="900" y2="92" stroke="#94a3b8" stroke-width="1.6" stroke-dasharray="5 4"/>
  <text x="772" y="122" font-size="12" fill="#64748b" transform="rotate(-20 772 122)">Hipótesis monótona esperada</text>

  <polyline points="{esm_pts}" fill="none" stroke="#3b9b78" stroke-width="2.6"/>
  <polyline points="{ank_pts}" fill="none" stroke="#1b4d7a" stroke-width="2.6"/>
  {esm_circles}
  {ank_circles}

  <text x="585" y="256" text-anchor="middle" font-size="12" font-weight="700" fill="#334155">L2 Local</text>
  <text x="690" y="256" text-anchor="middle" font-size="12" font-weight="700" fill="#334155">L3 Pliegue</text>
  <text x="795" y="256" text-anchor="middle" font-size="12" font-weight="700" fill="#334155">L4 Activo</text>
  <text x="900" y="256" text-anchor="middle" font-size="12" font-weight="700" fill="#334155">L5 Clase EC</text>

  <circle cx="570" cy="272" r="5" fill="#3b9b78"/><text x="581" y="276" font-size="12" fill="#334155">ESM-2 (6 capas)</text>
  <rect x="705" y="267" width="10" height="10" rx="2" fill="#1b4d7a"/><text x="721" y="276" font-size="12" fill="#334155">Ankh-base (48 capas)</text>
</svg>
"""


def _svg_cs21_convergent_nise(cs21: dict[str, Any]) -> str:
    """Left: pedagogical drawing of convergent evolution (NISE) vs fold distractors; Right: AUROC vs composition null."""
    m = cs21["metrics"]
    pm = m["per_model_results"]
    comp_chain = float(m.get("composition_null_chain_val_auroc", m["composition_null_val_auroc"]))
    comp_pock = float(m.get("composition_null_pocket_ceiling_val_auroc", m["composition_null_val_auroc"]))

    entries = [
        ("Ankh-base · bolsillo", float(pm["ankh_base"]["active_site_mean"]["val_auroc"]), float(pm["ankh_base"]["active_site_mean"]["val_random_weights_auroc"]), "#155e43"),
        ("ESM-2 · bolsillo (eleg.)", float(pm["esm2_t6_8m"]["active_site_mean"]["val_auroc"]), float(pm["esm2_t6_8m"]["active_site_mean"]["val_random_weights_auroc"]), "#3b9b78"),
        ("ProteinMPNN · bolsillo", float(pm["proteinmpnn_v48_020"]["active_site_mean"]["val_auroc"]), float(pm["proteinmpnn_v48_020"]["active_site_mean"]["val_random_weights_auroc"]), "#b86b11"),
        ("HyenaDNA · bolsillo", float(pm["hyenadna_tiny_1k"]["active_site_mean"]["val_auroc"]), float(pm["hyenadna_tiny_1k"]["active_site_mean"]["val_random_weights_auroc"]), "#5b87b2"),
        ("ESM-2 · cadena", float(pm["esm2_t6_8m"]["chain_mean"]["val_auroc"]), float(pm["esm2_t6_8m"]["chain_mean"]["val_random_weights_auroc"]), "#68b396"),
        ("NT-v2 · cadena", float(pm["nt_v2_50m"]["chain_mean"]["val_auroc"]), float(pm["nt_v2_50m"]["chain_mean"]["val_random_weights_auroc"]), "#1b4d7a"),
    ]

    x0 = 648.0
    w_scale = 252.0  # maps [0.40 .. 0.85] -> [648 .. 900]

    def _xb(auc: float) -> float:
        cl = max(0.40, min(0.85, auc))
        return x0 + ((cl - 0.40) / 0.45) * w_scale

    bars: list[str] = []
    for tick in (0.50, 0.60, 0.70, 0.80):
        xt = _xb(tick)
        bars.append(
            f'<line x1="{xt:.1f}" y1="62" x2="{xt:.1f}" y2="270" stroke="#e2e8f0"/>'
            f'<text x="{xt:.1f}" y="54" text-anchor="middle" font-size="12" fill="#64748b">{tick:.2f}</text>'
        )

    x_comp = _xb(comp_pock)
    x_chance = _xb(0.50)
    bars.append(f'<line x1="{x_chance:.1f}" y1="60" x2="{x_chance:.1f}" y2="270" stroke="#94a3b8" stroke-dasharray="3 3"/>')
    bars.append(
        f'<line x1="{x_comp:.1f}" y1="58" x2="{x_comp:.1f}" y2="272" stroke="#9e2f44" stroke-width="2.2" stroke-dasharray="5 3"/>'
        f'<text x="{x_comp:.1f}" y="288" text-anchor="middle" font-size="12" font-weight="700" fill="#9e2f44">'
        f'Techo composición AA ({comp_pock:.3f})</text>'
    )

    for idx, (lbl, val_a, rnd_a, col) in enumerate(entries):
        yb = 76 + idx * 33
        xv = _xb(val_a)
        xr = _xb(rnd_a)
        bars.append(
            f'<text x="638" y="{yb + 12}" text-anchor="end" font-size="12" font-weight="600" fill="#1c2228">{_esc(lbl)}</text>'
            f'<rect x="{x0:.1f}" y="{yb}" width="{max(2.0, xv - x0):.1f}" height="16" rx="4" fill="{col}" opacity="0.88"/>'
            f'<circle cx="{xr:.1f}" cy="{yb + 8}" r="4.5" fill="#ffffff" stroke="#1c2228" stroke-width="1.8"/>'
            f'<text x="{max(xv, xr) + 8:.1f}" y="{yb + 12}" font-size="12" font-weight="700" fill="#334155">{val_a:.3f}</text>'
        )

    return f"""
<svg viewBox="0 0 980 312" role="img" aria-label="Dibujo de enzimas convergentes NISE frente a distractores de mismo pliegue y resultados AUROC">
  <!-- Left panel: Biological drawing of NISE convergent enzymes -->
  <rect x="16" y="14" width="430" height="284" rx="10" fill="#f5f9f7" stroke="#c3ddd1"/>
  <text x="32" y="38" font-size="13" font-weight="700" fill="#1f6f54">DIBUJO · ¿QUÉ PIDE LA PRUEBA NISE (cs21)?</text>

  <!-- Enzyme A: helical fold -->
  <rect x="34" y="56" width="166" height="96" rx="9" fill="#ffffff" stroke="#1b4d7a" stroke-width="1.6"/>
  <text x="117" y="76" text-anchor="middle" font-size="12.2" font-weight="700" fill="#1b4d7a">Enzima A · Barril α/β</text>
  <rect x="52" y="88" width="12" height="32" rx="5" fill="#1b4d7a"/>
  <rect x="70" y="88" width="12" height="32" rx="5" fill="#5b87b2"/>
  <rect x="88" y="88" width="12" height="32" rx="5" fill="#1b4d7a"/>
  <!-- Catalytic triad star -->
  <circle cx="142" cy="104" r="15" fill="#fbe9ec" stroke="#9e2f44" stroke-width="1.8"/>
  <text x="142" y="108" text-anchor="middle" font-size="12" font-weight="700" fill="#9e2f44">EC x</text>
  <text x="117" y="140" text-anchor="middle" font-size="12" fill="#43505c">Misma reacción química</text>

  <!-- Enzyme B: all-beta fold, <20% seq id, SAME EC -->
  <rect x="260" y="56" width="168" height="96" rx="9" fill="#ffffff" stroke="#a66312" stroke-width="1.6"/>
  <text x="344" y="76" text-anchor="middle" font-size="12.2" font-weight="700" fill="#a66312">Enzima B · Pliegue todo-β</text>
  <polygon points="276,92 314,92 314,87 324,96 314,105 314,100 276,100" fill="#b86b11"/>
  <polygon points="322,110 284,110 284,105 274,114 284,123 284,118 322,118" fill="#d98a2b"/>
  <circle cx="382" cy="104" r="15" fill="#fbe9ec" stroke="#9e2f44" stroke-width="1.8"/>
  <text x="382" y="108" text-anchor="middle" font-size="12" font-weight="700" fill="#9e2f44">EC x</text>
  <text x="344" y="140" text-anchor="middle" font-size="12" fill="#43505c">&lt; 20 % identidad con A</text>

  <!-- Link A <-> B -->
  <line x1="202" y1="104" x2="258" y2="104" stroke="#1f6f54" stroke-width="2.2"/>
  <text x="230" y="96" text-anchor="middle" font-size="12" font-weight="700" fill="#1f6f54">¿Se acercan?</text>

  <!-- Distractor C: SAME helical fold as A, DIFFERENT EC -->
  <rect x="34" y="186" width="394" height="96" rx="9" fill="#ffffff" stroke="#94a3b8" stroke-dasharray="4 3" stroke-width="1.5"/>
  <rect x="52" y="210" width="12" height="32" rx="5" fill="#1b4d7a"/>
  <rect x="70" y="210" width="12" height="32" rx="5" fill="#5b87b2"/>
  <rect x="88" y="210" width="12" height="32" rx="5" fill="#1b4d7a"/>
  <circle cx="142" cy="226" r="15" fill="#eef2f6" stroke="#475569" stroke-width="1.6"/>
  <text x="142" y="230" text-anchor="middle" font-size="12" font-weight="700" fill="#475569">EC y</text>
  <text x="174" y="215" font-size="12.2" font-weight="700" fill="#9e2f44">Distractor C: mismo pliegue α/β, otra química</text>
  <text x="174" y="235" font-size="12" fill="#334155">Lo que ocurre en los 5 modelos: A se parece tanto o más</text>
  <text x="174" y="252" font-size="12" fill="#334155">a C (por compartir andamio 3D) que a B, y ninguno bate</text>
  <text x="174" y="269" font-size="12" font-weight="600" fill="#9e2f44">el simple recuento de aminoácidos ({comp_chain:.3f}–{comp_pock:.3f}).</text>

  <!-- Right panel: Horizontal AUROC chart -->
  <rect x="462" y="14" width="502" height="284" rx="10" fill="#ffffff" stroke="#cbd5e1"/>
  <text x="480" y="36" font-size="13" font-weight="700" fill="#1c2228">AUROC EN VALIDACIÓN CIEGA (○ = PESOS ALEATORIOS)</text>
  {"".join(bars)}
</svg>
"""


def _svg_cs22_denovo_and_circularity(cs22: dict[str, Any]) -> str:
    """Left: pedagogical drawing of Pre-AI physics vs Post-2022 AI generative circularity; Right: empirical bars."""
    m = cs22["metrics"]
    eb = m.get("era_stratum_breakdown", {})
    pre_s = eb.get("pre_ai_physics_era", {"n_pairs": 18, "plm_mean_degradation": 0.074, "mpnn_mean_degradation": 0.064, "plm_minus_3d_did": 0.010})
    ai_s = eb.get("ai_design_explicit", {"n_pairs": 12, "plm_mean_degradation": 0.118, "mpnn_mean_degradation": -0.008, "plm_minus_3d_did": 0.126})
    unv_s = eb.get("post_2022_method_unverified", {"n_pairs": 30, "plm_mean_degradation": 0.104, "mpnn_mean_degradation": 0.017, "plm_minus_3d_did": 0.087})

    pm = m["per_model_results"]
    ank_pre = float(pm["ankh_base"]["val_mean_nmae_degradation"])
    ank_rnd = float(pm["ankh_base"]["val_random_weights_degradation"])
    esm_pre = float(pm["esm2_t6_8m"]["val_mean_nmae_degradation"])
    esm_rnd = float(pm["esm2_t6_8m"]["val_random_weights_degradation"])

    # Right chart: grouped horizontal bars of degradation (SD units, scale -0.05 .. +0.22)
    x_zero = 648.0
    px_per_sd = 840.0  # 0.20 SD -> 168 px (648 + 168 = 816)

    def _xw(val: float) -> tuple[float, float]:
        if val >= 0:
            return x_zero, max(2.0, val * px_per_sd)
        w = abs(val) * px_per_sd
        return x_zero - w, max(2.0, w)

    strata_rows = [
        (f"Pre-IA física (n={pre_s['n_pairs']})", float(pre_s["plm_mean_degradation"]), float(pre_s["mpnn_mean_degradation"]), float(pre_s["plm_minus_3d_did"])),
        (f"Diseño IA explícito (n={ai_s['n_pairs']})", float(ai_s["plm_mean_degradation"]), float(ai_s["mpnn_mean_degradation"]), float(ai_s["plm_minus_3d_did"])),
        (f"Post-2022 s/método (n={unv_s['n_pairs']})", float(unv_s["plm_mean_degradation"]), float(unv_s["mpnn_mean_degradation"]), float(unv_s["plm_minus_3d_did"])),
    ]

    chart_els: list[str] = []
    for tick in (-0.05, 0.0, 0.05, 0.10, 0.15, 0.20):
        xt = x_zero + tick * px_per_sd
        chart_els.append(
            f'<line x1="{xt:.1f}" y1="60" x2="{xt:.1f}" y2="292" stroke="{"#94a3b8" if tick == 0 else "#e2e8f0"}" stroke-width="{"1.6" if tick == 0 else "1"}"/>'
            f'<text x="{xt:.1f}" y="53" text-anchor="middle" font-size="12" fill="#64748b">{tick:+.2f}</text>'
        )

    for i_s, (lbl, plm_v, mpn_v, did_v) in enumerate(strata_rows):
        ys = 70 + i_s * 50
        x_p, w_p = _xw(plm_v)
        x_m, w_m = _xw(mpn_v)
        chart_els.append(
            f'<text x="602" y="{ys + 11}" text-anchor="end" font-size="12" font-weight="600" fill="#1c2228">{_esc(lbl)}</text>'
            f'<rect x="{x_p:.1f}" y="{ys}" width="{w_p:.1f}" height="12" rx="3" fill="#1f6f54"/>'
            f'<rect x="{x_m:.1f}" y="{ys + 15}" width="{w_m:.1f}" height="12" rx="3" fill="#b86b11"/>'
            f'<text x="842" y="{ys + 19}" font-size="12" font-weight="700" fill="{"#9e2f44" if did_v > 0.05 else "#475569"}">DiD {did_v:+.3f}</text>'
        )

    # Divider + random weights inversion mini-comparison at bottom of right panel
    chart_els.append('<line x1="480" y1="220" x2="948" y2="220" stroke="#cbd5e1" stroke-dasharray="4 3"/>')
    chart_els.append('<text x="482" y="238" font-size="12" font-weight="700" fill="#1b4d7a">INVERSIÓN DE PESOS ALEATORIOS (DEGRADACIÓN SD):</text>')

    rw_rows = [
        ("ESM-2 8M", esm_pre, esm_rnd, "#3b9b78"),
        ("Ankh-base", ank_pre, ank_rnd, "#155e43"),
    ]
    for j_r, (rlbl, pre_d, rnd_d, col) in enumerate(rw_rows):
        yr = 248 + j_r * 25
        xp, wp = _xw(pre_d)
        xr, wr = _xw(rnd_d)
        chart_els.append(
            f'<text x="602" y="{yr + 11}" text-anchor="end" font-size="12" fill="#334155">{_esc(rlbl)}</text>'
            f'<rect x="{xr:.1f}" y="{yr + 2}" width="{wr:.1f}" height="10" rx="3" fill="#cbd5e1"/>'
            f'<rect x="{xp:.1f}" y="{yr + 2}" width="{wp:.1f}" height="10" rx="3" fill="{col}"/>'
            f'<text x="{xr + wr + 8:.1f}" y="{yr + 11}" font-size="12" fill="#475569">{pre_d:+.3f} vs. azar {rnd_d:+.3f}</text>'
        )

    return f"""
<svg viewBox="0 0 980 320" role="img" aria-label="Dibujo de circularidad generativa en proteínas de novo y degradación por era histórica">
  <!-- Left panel: Drawing of Physics Era vs AI Generative Circularity -->
  <rect x="16" y="14" width="434" height="292" rx="10" fill="#fcf8f2" stroke="#e3c598"/>
  <text x="32" y="38" font-size="13" font-weight="700" fill="#a66312">DIBUJO · LA TRAMPA DE CIRCULARIDAD GENERATIVA (cs22)</text>

  <!-- Top path: Pre-2022 Physics design -->
  <rect x="32" y="54" width="402" height="104" rx="8" fill="#ffffff" stroke="#cbd5e1"/>
  <text x="46" y="74" font-size="12.2" font-weight="700" fill="#1c2228">1. Era Física (&lt; junio 2022 · Rosetta / Foldit)</text>
  <rect x="46" y="88" width="110" height="44" rx="6" fill="#eef2f6" stroke="#94a3b8"/>
  <text x="101" y="108" text-anchor="middle" font-size="12" font-weight="600" fill="#334155">Energía física</text>
  <text x="101" y="123" text-anchor="middle" font-size="12" fill="#64748b">Rosetta / Foldit</text>
  <line x1="158" y1="110" x2="198" y2="110" stroke="#52606d" stroke-width="1.6" marker-end="url(#arr)"/>
  <rect x="202" y="88" width="96" height="44" rx="6" fill="#fbf1e3" stroke="#d98a2b"/>
  <text x="250" y="108" text-anchor="middle" font-size="12" font-weight="600" fill="#a66312">Pliegue nuevo</text>
  <text x="250" y="123" text-anchor="middle" font-size="12" fill="#6b420c">Sin rastro IA</text>
  <text x="312" y="105" font-size="12" font-weight="700" fill="#1f6f54">pLM: {float(pre_s['plm_mean_degradation']):+.3f}</text>
  <text x="312" y="122" font-size="12" font-weight="700" fill="#a66312">MPNN: {float(pre_s['mpnn_mean_degradation']):+.3f}</text>
  <text x="312" y="139" font-size="12" font-weight="700" fill="#475569">Brecha ≈ 0</text>

  <!-- Bottom path: Post-2022 AI loop -->
  <rect x="32" y="172" width="402" height="118" rx="8" fill="#ffffff" stroke="#e4b4be" stroke-width="1.6"/>
  <text x="46" y="192" font-size="12.2" font-weight="700" fill="#9e2f44">2. Era IA Generativa (≥ 2022 · RFdiffusion + ProteinMPNN)</text>
  <rect x="46" y="206" width="118" height="46" rx="6" fill="#fbe9ec" stroke="#9e2f44"/>
  <text x="105" y="226" text-anchor="middle" font-size="12" font-weight="700" fill="#9e2f44">Generador IA</text>
  <text x="105" y="241" text-anchor="middle" font-size="12" fill="#7f1d1d">RFdiffusion / MPNN</text>
  <line x1="166" y1="229" x2="202" y2="229" stroke="#9e2f44" stroke-width="1.8" marker-end="url(#arr)"/>
  <rect x="206" y="206" width="96" height="46" rx="6" fill="#fbe9ec" stroke="#9e2f44"/>
  <text x="254" y="226" text-anchor="middle" font-size="12" font-weight="700" fill="#9e2f44">Evaluador 3D</text>
  <text x="254" y="241" text-anchor="middle" font-size="12" fill="#7f1d1d">¡ProteinMPNN!</text>
  <!-- Circularity feedback arc -->
  <path d="M254 254 C220 282, 130 282, 105 254" fill="none" stroke="#9e2f44" stroke-width="1.6" stroke-dasharray="3 2" marker-end="url(#arr)"/>
  <text x="180" y="279" text-anchor="middle" font-size="12" font-weight="600" fill="#9e2f44">Geometría «en casa» para MPNN</text>
  <text x="314" y="222" font-size="12" font-weight="700" fill="#1f6f54">pLM: {float(ai_s['plm_mean_degradation']):+.3f}</text>
  <text x="314" y="239" font-size="12" font-weight="700" fill="#a66312">MPNN: {float(ai_s['mpnn_mean_degradation']):+.3f}</text>
  <text x="314" y="256" font-size="12" font-weight="700" fill="#9e2f44">DiD: {float(ai_s['plm_minus_3d_did']):+.3f}</text>

  <!-- Right panel: Stratified empirical degradation bars -->
  <rect x="464" y="14" width="500" height="292" rx="10" fill="#ffffff" stroke="#cbd5e1"/>
  <text x="480" y="36" font-size="12.8" font-weight="700" fill="#1c2228">DEGRADACIÓN DE ERROR EN DE NOVO (SD · VERDE=pLM, OCRE=MPNN)</text>
  {"".join(chart_els)}
</svg>
"""


def build_html() -> str:
    cs20 = _load_case("case_studies/cs20_bioknow_five_level_abstraction")
    cs21 = _load_case("case_studies/cs21_bioknow_nise_catalytic_invariance")
    cs22 = _load_case("case_studies/cs22_bioknow_denovo_physics_vs_evolution")

    m20, m21, m22 = cs20["metrics"], cs21["metrics"], cs22["metrics"]
    ind20 = cs20["ind"]

    n_falsified = sum(1 for c in (cs20, cs21, cs22) if c["rejected"])
    cs20_LiftComp = float(m20["val_primary_modality_mean_lift_over_composition_null"])
    cs20_Spec = float(m20["val_modality_specialization_margin"])
    cs20_Rho = float(m20["val_plm_depth_order_spearman_rho_l2_l5"])

    cs21_SelM = MODEL_SHORT.get(m21["selected_model"], m21["selected_model"])
    cs21_Val = float(m21["val_foldpair_weighted_cross_fold_auroc"])
    cs21_Comp = float(m21["composition_null_val_auroc"])

    cs22_DiD = float(m22["val_plm_minus_3d_nat_minus_denovo_interaction"])
    cs22_PreDiD = float(m22["val_pre_ai_physics_era_plm_minus_3d_interaction"])
    cs22_PlmD = float(m22["val_plm_nat_minus_denovo_delta"])
    cs22_RwLift = float(m22["val_plm_nat_minus_denovo_lift_over_random_weights"])
    cs22_RndD = cs22_PlmD - cs22_RwLift
    cs22_P = float(m22["val_paired_origin_label_shuffle_p"])
    eb22 = m22.get("era_stratum_breakdown", {})
    ai_did = float(eb22.get("ai_design_explicit", {}).get("plm_minus_3d_did", 0.126))

    ank_l4 = m20["per_model_results"]["ankh_base"]["levels"]["L4"]

    # Build exhaustive table rows for <details> annex
    cs20_rows_html = []
    for mk in ("nt_v2_50m", "hyenadna_tiny_1k", "esm2_t6_8m", "ankh_base", "proteinmpnn_v48_020"):
        for lv in ("L1", "L2", "L3", "L4", "L5"):
            r = m20["per_model_results"][mk]["levels"][lv]
            is_sel = m20["selected_primary_models"][lv] == mk
            tag = ' <span class="pill pill-blue">primario</span>' if is_sel else ""
            cs20_rows_html.append(
                f"<tr><td>{_esc(MODEL_LABELS[mk])}{tag}</td><td>{lv}</td>"
                f"<td class='num'>{r['best_layer_depth']:.2f}</td>"
                f"<td class='num'>{r['val_score']:.3f}</td>"
                f"<td class='num'>{r['composition_null_score']:.3f}</td>"
                f"<td class='num'>{r['random_weights_score']:.3f}</td>"
                f"<td class='num'>{r['lift_over_composition_null']:+.3f}</td>"
                f"<td class='num'>{r['label_shuffle_q_fdr']:.4f}</td></tr>"
            )

    cs21_rows_html = []
    for mk in ("ankh_base", "esm2_t6_8m", "proteinmpnn_v48_020", "nt_v2_50m", "hyenadna_tiny_1k"):
        for rd_key, rd_lbl in (("active_site_mean", "Sitio activo"), ("chain_mean", "Cadena completa")):
            r = m21["per_model_results"][mk][rd_key]
            is_sel = (m21["selected_model"] == mk and m21["selected_readout"] == rd_key)
            tag = ' <span class="pill pill-plum">elegido exp.</span>' if is_sel else ""
            cs21_rows_html.append(
                f"<tr><td>{_esc(MODEL_LABELS[mk])}{tag}</td><td>{rd_lbl}</td>"
                f"<td class='num'>{r['n_val_pairs']}</td>"
                f"<td class='num'>{r['exp_auroc']:.3f}</td>"
                f"<td class='num'>{r['val_auroc']:.3f}</td>"
                f"<td class='num'>{r.get('val_composition_null_auroc', cs21_Comp):.3f}</td>"
                f"<td class='num'>{r['val_random_weights_auroc']:.3f}</td>"
                f"<td class='num'>{r['val_clean12_cos_margin']:+.3f}</td>"
                f"<td class='num'>{r['val_label_shuffle_q_fdr']:.3f}</td></tr>"
            )

    mpnn_enc_l1 = ind20.get("proteinmpnn_pure_3d_encoder_only_val_scores", {}).get("L1")
    mpnn_enc_note = (
        f"Al restringir ProteinMPNN a su codificador 3D puro sin secuencia (<em>enc_1..3</em>), su R² en L1 cae a {_fmt(mpnn_enc_l1, 3)}."
        if isinstance(mpnn_enc_l1, (int, float))
        else ""
    )

    return f"""<!DOCTYPE html>
<html lang="es">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Informe y Auditoría de la Ola 1 (PR #2) — BioKnow-Triplets v1.0.1</title>
<style>
  :root {{
    --bg: #fafbfc;
    --surface: #ffffff;
    --surface-soft: #f2f6fa;
    --surface-warm: #fbf7f0;
    --ink: #1c2228;
    --ink-muted: #4a5562;
    --ink-faint: #687685;
    --border: #d8e1ea;
    --border-strong: #b0c0d0;

    --primary: #1b4d7a;
    --primary-soft: #e8f0f8;
    --forest: #1f6f54;
    --forest-soft: #e6f4ee;
    --ochre: #a66312;
    --ochre-soft: #fbf1e3;
    --plum: #9e2f44;
    --plum-soft: #fbe9ec;

    --hl-key: rgba(31, 111, 84, 0.14);
    --hl-concept: rgba(27, 77, 122, 0.13);
    --hl-metric: rgba(166, 99, 18, 0.16);
    --hl-caution: rgba(158, 47, 68, 0.14);

    --font-sans: "Lato", "Noto Sans", "Inter", "Plus Jakarta Sans", "IBM Plex Sans", -apple-system, "Segoe UI", sans-serif;
    --font-mono: "Noto Mono", "IBM Plex Mono", "Ubuntu Sans Mono", "Liberation Mono", Consolas, monospace;

    --max-w: 1060px;
    --prose-w: 68ch;
    --radius: 10px;
  }}

  *, *::before, *::after {{ box-sizing: border-box; }}

  html, body {{
    margin: 0;
    padding: 0;
    overflow-x: clip;
    background: var(--bg);
    color: var(--ink);
    font-family: var(--font-sans);
    font-size: 16.5px;
    line-height: 1.65;
    -webkit-font-smoothing: antialiased;
  }}

  :focus-visible {{
    outline: 2px solid var(--primary);
    outline-offset: 2px;
  }}

  .topbar {{
    position: sticky;
    top: 0;
    z-index: 30;
    background: rgba(250, 251, 252, 0.94);
    backdrop-filter: blur(8px);
    border-bottom: 1px solid var(--border);
  }}
  .topbar-inner {{
    max-width: var(--max-w);
    margin: 0 auto;
    padding: 0.6rem 1.25rem;
    display: flex;
    align-items: center;
    justify-content: space-between;
    gap: 1rem;
    flex-wrap: wrap;
  }}
  .brand {{
    font-weight: 700;
    font-size: 0.92rem;
    color: var(--primary);
    letter-spacing: -0.01em;
  }}
  .nav {{
    display: flex;
    flex-wrap: wrap;
    gap: 0.35rem;
  }}
  .nav a {{
    color: var(--ink-muted);
    text-decoration: none;
    font-size: 0.86rem;
    font-weight: 600;
    padding: 0.25rem 0.6rem;
    border-radius: 6px;
  }}
  .nav a:hover {{
    background: var(--surface-soft);
    color: var(--primary);
  }}

  main {{
    max-width: var(--max-w);
    margin: 0 auto;
    padding: 1.8rem 1.25rem 4rem;
  }}

  h1, h2, h3 {{
    font-family: var(--font-sans);
    color: var(--ink);
    letter-spacing: -0.015em;
    text-wrap: balance;
    margin: 0;
  }}
  h1 {{
    font-size: clamp(1.75rem, 3vw, 2.35rem);
    font-weight: 700;
    line-height: 1.2;
    margin-bottom: 0.75rem;
  }}
  h2 {{
    font-size: clamp(1.3rem, 2.1vw, 1.62rem);
    font-weight: 700;
    line-height: 1.26;
    margin-bottom: 0.55rem;
  }}
  h3 {{
    font-size: 1.06rem;
    font-weight: 700;
    line-height: 1.32;
    margin-bottom: 0.4rem;
  }}

  p {{
    max-width: var(--prose-w);
    margin: 0 0 0.95rem;
  }}
  .lead {{
    font-size: 1.07rem;
    color: var(--ink-muted);
    max-width: 72ch;
    margin-bottom: 1.1rem;
  }}

  code {{
    font-family: var(--font-mono);
    font-size: 0.85em;
    background: var(--surface-soft);
    padding: 0.1em 0.35em;
    border-radius: 4px;
  }}

  mark {{
    color: inherit;
    padding: 0.08em 0.28em;
    border-radius: 4px;
  }}
  mark.hl-key {{ background: var(--hl-key); }}
  mark.hl-concept {{ background: var(--hl-concept); }}
  mark.hl-metric {{ background: var(--hl-metric); font-variant-numeric: tabular-nums; }}
  mark.hl-caution {{ background: var(--hl-caution); }}

  .legend-bar {{
    display: flex;
    flex-wrap: wrap;
    gap: 0.5rem 1rem;
    font-size: 0.82rem;
    color: var(--ink-muted);
    margin: 0.6rem 0 1.2rem;
  }}

  .hero {{
    padding-bottom: 1.6rem;
    border-bottom: 1px solid var(--border);
    margin-bottom: 2.3rem;
  }}

  .anchor-strip {{
    display: grid;
    grid-template-columns: repeat(auto-fit, minmax(230px, 1fr));
    gap: 0.85rem;
    margin: 1.1rem 0 1.3rem;
  }}
  .metric-box {{
    background: var(--surface);
    border: 1px solid var(--border);
    border-left: 4px solid var(--primary);
    border-radius: 8px;
    padding: 0.8rem 1rem;
  }}
  .metric-box.forest {{ border-left-color: var(--forest); }}
  .metric-box.plum {{ border-left-color: var(--plum); }}
  .metric-box.ochre {{ border-left-color: var(--ochre); }}
  .metric-num {{
    font-size: 1.42rem;
    font-weight: 700;
    font-variant-numeric: tabular-nums;
    color: var(--ink);
    line-height: 1.2;
  }}
  .metric-title {{
    font-size: 0.86rem;
    font-weight: 700;
    color: var(--ink);
    margin-top: 0.2rem;
  }}
  .metric-comp {{
    font-size: 0.8rem;
    color: var(--ink-muted);
    margin-top: 0.15rem;
  }}

  section {{
    margin-bottom: 2.9rem;
    scroll-margin-top: 4.2rem;
  }}
  .sec-header {{
    border-bottom: 1px solid var(--border);
    padding-bottom: 0.5rem;
    margin-bottom: 1.1rem;
    display: flex;
    justify-content: space-between;
    align-items: baseline;
    gap: 1rem;
    flex-wrap: wrap;
  }}

  .pill {{
    display: inline-block;
    font-size: 0.76rem;
    font-weight: 700;
    padding: 0.15rem 0.55rem;
    border-radius: 999px;
    white-space: nowrap;
  }}
  .pill-blue {{ background: var(--primary-soft); color: var(--primary); }}
  .pill-green {{ background: var(--forest-soft); color: var(--forest); }}
  .pill-ochre {{ background: var(--ochre-soft); color: var(--ochre); }}
  .pill-plum {{ background: var(--plum-soft); color: var(--plum); }}

  figure {{
    margin: 1.1rem 0 1.4rem;
    background: var(--surface);
    border: 1px solid var(--border);
    border-radius: var(--radius);
    padding: 1rem 1.1rem 0.85rem;
  }}
  .fig-stage {{
    overflow-x: auto;
    width: 100%;
  }}
  figure svg {{
    display: block;
    width: 100%;
    min-width: 660px;
    height: auto;
  }}
  figcaption {{
    margin-top: 0.75rem;
    padding-top: 0.6rem;
    border-top: 1px solid var(--border);
    font-size: 0.87rem;
    color: var(--ink-muted);
    line-height: 1.5;
  }}
  figcaption strong {{ color: var(--ink); }}

  .cols-2 {{
    display: grid;
    grid-template-columns: repeat(auto-fit, minmax(300px, 1fr));
    gap: 1rem;
    margin: 1rem 0;
  }}
  .cols-3 {{
    display: grid;
    grid-template-columns: repeat(auto-fit, minmax(250px, 1fr));
    gap: 0.9rem;
    margin: 1rem 0;
  }}
  .box {{
    background: var(--surface);
    border: 1px solid var(--border);
    border-radius: var(--radius);
    padding: 1rem 1.15rem;
  }}
  .box-soft {{
    background: var(--surface-soft);
    border: 1px solid var(--border);
    border-radius: var(--radius);
    padding: 1rem 1.15rem;
  }}
  .box p:last-child, .box-soft p:last-child {{ margin-bottom: 0; }}

  .table-wrap {{
    overflow-x: auto;
    margin: 0.9rem 0 1.2rem;
    background: var(--surface);
    border: 1px solid var(--border);
    border-radius: var(--radius);
  }}
  table {{
    width: 100%;
    border-collapse: collapse;
    font-size: 0.88rem;
    font-variant-numeric: tabular-nums;
  }}
  th, td {{
    text-align: left;
    padding: 0.58rem 0.78rem;
    border-bottom: 1px solid var(--border);
    vertical-align: top;
  }}
  th {{
    background: var(--surface-soft);
    font-weight: 700;
    color: var(--ink);
    white-space: nowrap;
  }}
  tr:last-child td {{ border-bottom: none; }}
  td.num, th.num {{
    text-align: right;
    white-space: nowrap;
    font-variant-numeric: tabular-nums;
  }}

  details {{
    margin: 1rem 0;
    background: var(--surface);
    border: 1px solid var(--border);
    border-radius: var(--radius);
    padding: 0.75rem 1rem;
  }}
  summary {{
    cursor: pointer;
    font-weight: 700;
    color: var(--primary);
    font-size: 0.94rem;
  }}
  details[open] summary {{
    margin-bottom: 0.75rem;
    padding-bottom: 0.5rem;
    border-bottom: 1px solid var(--border);
  }}

  .tab-bar {{
    display: flex;
    flex-wrap: wrap;
    gap: 0.45rem;
    margin: 0.8rem 0;
  }}
  .tab-btn {{
    border: 1px solid var(--border-strong);
    background: var(--surface);
    color: var(--ink-muted);
    font-family: var(--font-sans);
    font-size: 0.87rem;
    font-weight: 700;
    padding: 0.4rem 0.85rem;
    border-radius: 6px;
    cursor: pointer;
  }}
  .tab-btn[aria-selected="true"] {{
    background: var(--primary);
    color: #ffffff;
    border-color: var(--primary);
  }}
  .tab-pane[hidden] {{ display: none; }}

  @media (prefers-reduced-motion: reduce) {{
    * {{ transition: none !important; scroll-behavior: auto !important; }}
  }}

  @media print {{
    .topbar, .tab-bar {{ display: none; }}
    .tab-pane[hidden] {{ display: block !important; }}
    body {{ background: #ffffff; font-size: 11pt; }}
    figure, .box, details {{ break-inside: avoid; }}
  }}
</style>
</head>
<body>

<header class="topbar">
  <div class="topbar-inner">
    <div class="brand">bioAI-interpretability · Ola 1 (PR #2 Auditada)</div>
    <nav class="nav" aria-label="Secciones">
      <a href="#contexto">Contexto general</a>
      <a href="#cs20">cs20 · 5 niveles</a>
      <a href="#cs21">cs21 · Convergencia</a>
      <a href="#cs22">cs22 · De novo</a>
      <a href="#auditoria">Errores corregidos</a>
    </nav>
  </div>
</header>

<main>
  <section class="hero" id="inicio">
    <h1>Las modalidades de IA biológica se especializan por escala física, pero las tres hipótesis fuertes de la Ola 1 quedan falsificadas</h1>
    <p class="lead">
      Tras construir de forma autónoma un corpus real de 733 proteínas con su gen codificante y su estructura cristalográfica 3D, los agentes evaluaron cinco modelos de ADN, proteína y estructura bajo contratos Popperianos ciegos. <mark class="hl-key">Los tres experimentos (<em>cs20</em>, <em>cs21</em> y <em>cs22</em>) activaron criterios de falsificación pre-registrados</mark> —incluso después de corregir tres errores estadísticos detectados en nuestra revisión de la PR #2—, dejando al descubierto <mark class="hl-concept">dónde reside realmente la señal biológica y dónde dominan los atajos de composición o la circularidad generativa</mark>.
    </p>

    <div class="legend-bar" aria-label="Leyenda de resaltados">
      <span><mark class="hl-key">Hallazgo verificado</mark></span>
      <span><mark class="hl-concept">Mecanismo biológico / método</mark></span>
      <span><mark class="hl-metric">Comparación cuantitativa</mark></span>
      <span><mark class="hl-caution">Límite / falsificación</mark></span>
    </div>

    <div class="anchor-strip">
      <div class="metric-box forest">
        <div class="metric-num">{_fmt(cs20_LiftComp, 2, signed=True)} sobre composición</div>
        <div class="metric-title">cs20 · Especialización multimodal real, sin orden por capas</div>
        <div class="metric-comp">Supera los 5 controles nulos (margen {_fmt(cs20_Spec, 2, signed=True)}), pero falla monotonicidad de profundidad (<em>ρ</em> = {_fmt(cs20_Rho, 2, signed=True)} ≤ 0).</div>
      </div>
      <div class="metric-box plum">
        <div class="metric-num">AUROC {_fmt(cs21_Val, 2)} vs. {_fmt(cs21_Comp, 2)}</div>
        <div class="metric-title">cs21 · El pliegue 3D eclipsa la química convergente</div>
        <div class="metric-comp">El modelo elegido ({_esc(cs21_SelM)}) y los otros 4 quedan por debajo del simple recuento de aminoácidos ({_fmt(cs21_Comp, 2)}).</div>
      </div>
      <div class="metric-box ochre">
        <div class="metric-num">Brecha {_fmt(cs22_PreDiD, 3, signed=True)} pre-IA vs. {_fmt(ai_did, 3, signed=True)} IA</div>
        <div class="metric-title">cs22 · Circularidad generativa en proteínas de novo</div>
        <div class="metric-comp">La ventaja aparente de ProteinMPNN desaparece en diseños físicos anteriores a 2022 y falla permutación (<em>p</em> = {_fmt(cs22_P, 3)}).</div>
      </div>
    </div>

    <figure>
      <div class="fig-stage">
        {_svg_campaign_overview(cs20, cs21, cs22)}
      </div>
      <figcaption>
        <strong>Figura 1 · Mapa completo del trabajo autónomo (Ola 0 → Ola 1).</strong> La Ola 0 (PR #1) ensambló 733 proteínas reales divididas en tres bloques experimentales sin homología compartida entre exploración y validación. La Ola 1 (PR #2) extrajo las activaciones internas de cinco modelos (entrenados frente a los mismos modelos con pesos aleatorios) y las sometió a criterios cuantitativos de falsificación bajo el protocolo congelado v1.0.0 ({n_falsified}/3 hipótesis rechazadas sin emitir afirmaciones positivas infundadas).
      </figcaption>
    </figure>
  </section>

  <section id="contexto">
    <div class="sec-header">
      <h2>Qué han estado haciendo los agentes sin supervisión: de campañas aisladas a un banco multimodal común</h2>
      <span class="pill pill-blue">Contexto general</span>
    </div>
    <p>
      En las campañas previas del repositorio (Campañas 01–04, estudios <em>cs01</em>–<em>cs19</em>), los experimentos analizaban desacuerdos puntuales entre modelos sobre variantes clínicas (ClinVar), mutagénesis profunda (ProteinGym) o circuitos internos de Evo 2 en empalme de ARN. Faltaba una prueba limpia que respondiera a una pregunta más básica: <mark class="hl-concept">cuando miramos exactamente la misma proteína desde su gen de ADN, su cadena de aminoácidos y su estructura 3D, ¿qué aprende cada familia de modelos por encima de estadísticas triviales?</mark>
    </p>
    <div class="cols-3">
      <div class="box-soft">
        <h3>1. Ola 0 (PR #1 ya integrada)</h3>
        <p>Construyó <strong>BioKnow-Triplets v1.0.1</strong> cruzando bases públicas (RCSB PDB, UniProtKB, CATH, M-CSA y ENA/NCBI): 540 proteínas naturales con ADN verificado al 100 %, 93 enzimas convergentes y 100 proteínas artificiales <em>de novo</em>.</p>
      </div>
      <div class="box-soft">
        <h3>2. Reglas del juego (antes de medir)</h3>
        <p>En <code>main</code> se fijaron tres contratos Popperianos (<em>cs20</em>, <em>cs21</em>, <em>cs22</em>): cada hipótesis definió de antemano qué número exacto en validación ciega la refutaría, prohibiendo ajustar umbrales después de ver los datos.</p>
      </div>
      <div class="box-soft">
        <h3>3. Ola 1 en la nube + revisión local</h3>
        <p>El agente remoto descargó los modelos y estructuras, calculó las representaciones y abrió la PR #2. En esta revisión local detectamos y corregimos tres sesgos estadísticos en el evaluador y re-verificamos todo desde cero.</p>
      </div>
    </div>
  </section>

  <section id="cs20">
    <div class="sec-header">
      <h2>cs20 · Cada modalidad domina su escala física, pero la abstracción no sube escalón a escalón con la profundidad</h2>
      <span class="pill pill-plum">Falsificado por 1 de 6 criterios · 5/5 controles nulos superados</span>
    </div>
    <p>
      La hipótesis <em>h20</em> ponía a prueba dos ideas a la vez sobre las 540 proteínas naturales del Bloque A (220 para elegir la mejor capa y ajustar sondas lineales; 320 blindadas para validar): primero, que <mark class="hl-key">cada tipo de modelo decodifica linealmente su nivel natural muy por encima del recuento de aminoácidos/nucleótidos y de una red con pesos al azar</mark>; segundo, que en los modelos de lenguaje de proteínas (ESM-2 y Ankh) los niveles más abstractos (L2 → L3 → L4 → L5) alcanzarían su pico en capas cada vez más profundas, igual que ocurre en modelos de lenguaje humano.
    </p>

    <figure>
      <div class="fig-stage">
        {_svg_cs20_drawing_and_matrix(cs20)}
      </div>
      <figcaption>
        <strong>Figura 2 · Especialización multimodal a lo largo de los cinco niveles biológicos (validación ciega, n = 320).</strong> Los modelos de ADN rozan la perfección en gramática de codones L1 (NT-v2 alcanza 0.995 frente a 0.607 del nulo de composición), el grafo 3D ProteinMPNN domina geometría local L2 (0.950 vs. 0.442) y topología global L3 (0.611 vs. 0.359), y Ankh-base encabeza bolsillos catalíticos L4 ({_fmt(float(ank_l4['val_score']), 3)}) y función enzimática L5 ({_fmt(float(m20['per_model_results']['ankh_base']['levels']['L5']['val_score']), 3)}). {mpnn_enc_note}
      </figcaption>
    </figure>

    <p>
      La primera mitad de la hipótesis se confirma con holgura: <mark class="hl-metric">la ganancia media sobre el nulo de composición es {_fmt(cs20_LiftComp, 3, signed=True)}</mark> (umbral exigido &gt; +0.05) y el margen de especialización entre modalidades sube a <mark class="hl-metric">{_fmt(cs20_Spec, 3, signed=True)}</mark>. Al corregir el sesgo de tamaño muestral en L4 emergió un patrón muy revelador: <mark class="hl-concept">en ESM-2 los tres niveles estructurales y catalíticos sí progresan hacia capas más profundas (L2 = 0.50 → L3 = 0.83 → L4 = 1.00)</mark>, pero <mark class="hl-caution">la hipótesis global sigue falsificada (<em>ρ</em> medio = {_fmt(cs20_Rho, 3, signed=True)} ≤ 0.0) porque la clase enzimática global L5 se decodifica pronto en ESM-2 (capa 2/6, <em>d*</em> = 0.33) mientras que Ankh concentra L2–L5 en su última capa normalizada (L48, <em>d*</em> = 1.00)</mark>.
    </p>

    <figure>
      <div class="fig-stage">
        {_svg_cs20_depth_and_l4_bug(cs20)}
      </div>
      <figcaption>
        <strong>Figura 3 · Izquierda: corrección del sesgo 1/<em>k</em> en L4. Derecha: profundidad óptima real en ESM-2 y Ankh-base.</strong> Comparar la media de ~3 residuos activos frente a ~200 no-activos encogía la varianza del fondo 65 veces y permitía que hasta ruido gaussiano obtuviera AUROC = 1.000 en la capa 0. Al comparar <em>k</em> activos contra <em>k</em> no-activos emparejados, ambos modelos alcanzan su máximo catalítico L4 en su capa final (<em>d*</em> = 1.00; Ankh {_fmt(float(ank_l4['val_score']), 3)} vs. azar {_fmt(float(ank_l4['random_weights_score']), 3)}), pero L5 rompe la escalera monótona al decodificarse desde capas tempranas en ESM-2.
      </figcaption>
    </figure>
  </section>

  <section id="cs21">
    <div class="sec-header">
      <h2>cs21 · En evolución convergente, ningún modelo supera por margen válido el recuento de aminoácidos del bolsillo</h2>
      <span class="pill pill-plum">Falsificado por {len(cs21['rejected'])} de {len(cs21['hyp']['falsification_criteria'])} criterios</span>
    </div>
    <p>
      Las enzimas isofuncionales no homólogas (NISE, Bloque B) son el experimento natural más exigente para separar función química de forma 3D: son parejas de enzimas que evolucionaron por separado desde pliegues tridimensionales completamente distintos (menos del 20 % de identidad de secuencia y distinta topología CATH) para catalizar exactamente la misma reacción química (mismo código EC de 4 dígitos). Si una red neuronal codificara «química pura» en el bolsillo activo, debería agrupar dos enzimas convergentes por encima de proteínas que solo comparten el mismo andamio 3D pero hacen otra reacción.
    </p>

    <figure>
      <div class="fig-stage">
        {_svg_cs21_convergent_nise(cs21)}
      </div>
      <figcaption>
        <strong>Figura 4 · Prueba de convergencia catalítica en 19 clases EC ciegas de validación (59 pares entre pliegues distintos).</strong> La línea discontinua roja marca el techo obtenido usando únicamente frecuencias de aminoácidos de la secuencia y del bolsillo ({_fmt(cs21_Comp, 3)}). Ningún modelo logra el salto mínimo exigido (+0.05) sobre ese nulo trivial ni sobre pesos aleatorios.
      </figcaption>
    </figure>

    <p>
      Corregir la normalización unitaria previa al centrado destapó una dicotomía mecanística limpia entre capas superficiales y profundas. <mark class="hl-key">El candidato ganador en exploración ({_esc(cs21_SelM)} en sitio activo) selecciona su capa 0 de letras crudas sin contexto y obtiene AUROC {_fmt(cs21_Val, 3)}</mark>, prácticamente idéntico a sus propios pesos aleatorios (<mark class="hl-metric">{_fmt(float(m21['per_model_results']['esm2_t6_8m']['active_site_mean']['val_random_weights_auroc']), 3)}</mark>, ganancia +0.002 ≤ 0.05) e inferior a la composición de aminoácidos (<mark class="hl-metric">{_fmt(cs21_Comp, 3)}</mark>). En el extremo opuesto, <mark class="hl-caution">Ankh-base en su capa final L48 sube de 0.562 a {_fmt(float(m21['per_model_results']['ankh_base']['active_site_mean']['val_auroc']), 3)} al eliminar la distorsión de norma, pero empata con composición (+0.001) y cae a un margen coseno negativo frente a distractores del mismo pliegue (<em>clean12</em> = {_fmt(float(m21['per_model_results']['ankh_base']['active_site_mean']['val_clean12_cos_margin']), 3, signed=True)})</mark>: contextualizar la secuencia acopla el sitio activo al andamio 3D en lugar de volverlo invariante al pliegue.
    </p>
  </section>

  <section id="cs22">
    <div class="sec-header">
      <h2>cs22 · Las proteínas artificiales destapan circularidad generativa post-2022 y un efecto protector del preentrenamiento</h2>
      <span class="pill pill-plum">Falsificado por 2 de 7 criterios · Hallazgo metodológico clave</span>
    </div>
    <p>
      El estudio <em>cs22</em> entrenó sondas geométricas (hélices, láminas, exposición al agua, orden de contactos y radio de giro) exclusivamente sobre proteínas naturales y midió cuánto empeora su error al pasar a 60 parejas de validación de proteínas <em>de novo</em> (diseñadas por humanos desde cero, sin ancestros evolutivos, emparejadas 1 a 1 en longitud y clase estructural con proteínas naturales). La hipótesis predecía que los modelos de secuencia (ESM-2, Ankh) sufrirían un desplome evolutivo mucho mayor que el codificador geométrico 3D puro de ProteinMPNN.
    </p>

    <figure>
      <div class="fig-stage">
        {_svg_cs22_denovo_and_circularity(cs22)}
      </div>
      <figcaption>
        <strong>Figura 5 · Degradación estructural en proteínas <em>de novo</em> estratificada por época de diseño en RCSB PDB (60 pares, 53 clústeres).</strong> En proteínas físicas diseñadas antes de junio de 2022 (Rosetta/Foldit), tanto los modelos de secuencia como ProteinMPNN sufren una degradación moderada casi idéntica (diferencia de diferencias {_fmt(cs22_PreDiD, 3, signed=True)} SD). La brecha global ({_fmt(cs22_DiD, 3, signed=True)} SD, <em>p</em> = {_fmt(cs22_P, 3)}) procede de proteínas modernas diseñadas con herramientas de IA de la propia familia MPNN/RFdiffusion.
      </figcaption>
    </figure>

    <div class="cols-2">
      <div class="box">
        <h3>Por qué se falsifica la hipótesis original</h3>
        <p>
          Fallan dos controles decisivos: primero, la interacción global ({_fmt(cs22_DiD, 3, signed=True)} SD) <mark class="hl-caution">no alcanza significación estadística al agrupar por clústeres de diseño (<em>p</em> = {_fmt(cs22_P, 3)} ≥ 0.05)</mark>. Segundo, el control de pesos aleatorios se invierte (<mark class="hl-metric">{_fmt(cs22_RwLift, 3, signed=True)} SD</mark>): las redes sin entrenar se degradan el doble (<mark class="hl-metric">{_fmt(cs22_RndD, 3, signed=True)} SD</mark>) que ESM-2 y Ankh entrenados (<mark class="hl-metric">{_fmt(cs22_PlmD, 3, signed=True)} SD</mark>), demostrando que <mark class="hl-key">el preentrenamiento evolutivo ayuda a generalizar a pliegues artificiales en vez de impedirlo</mark>.
        </p>
      </div>
      <div class="box">
        <h3>La lección sobre circularidad generativa</h3>
        <p>
          Evaluar modelos estructurales modernos sobre proteínas <em>de novo</em> depositadas en PDB después de 2022 introduce un sesgo circular: <mark class="hl-concept">muchas de esas estructuras fueron generadas optimizando las propias probabilidades de ProteinMPNN o RFdiffusion</mark>. Por eso ProteinMPNN parece «inmune» en diseños IA explícitos (error {_fmt(float(eb22.get('ai_design_explicit', {}).get('mpnn_mean_degradation', -0.008)), 3, signed=True)} SD), pero en diseños físicos pre-IA se degrada ({_fmt(float(eb22.get('pre_ai_physics_era', {}).get('mpnn_mean_degradation', 0.064)), 3, signed=True)} SD) casi igual que los modelos de secuencia.
        </p>
      </div>
    </div>
  </section>

  <section id="auditoria">
    <div class="sec-header">
      <h2>Auditoría de la PR #2: qué errores tenía el trabajo en la nube y cómo cambiaron las métricas al corregirlos</h2>
      <span class="pill pill-green">Verificado con verify-case --rerun</span>
    </div>
    <p>
      El agente en la nube respetó escrupulosamente el protocolo congelado (no fabricó datos, no editó contratos y solucionó bien un bug real del tokenizador de Ankh en <code>transformers 5.x</code> y la caché SVD). Sin embargo, al inspeccionar matemáticamente el motor estadístico <code>wave1_eval.py</code> detectamos tres defectos metodológicos heredados y dos huecos de trazabilidad, todos corregidos y re-ejecutados sobre las 10 cachés reales de activaciones:
    </p>

    <div class="tab-bar" role="tablist" aria-label="Comparador de correcciones">
      <button class="tab-btn" role="tab" aria-selected="true" data-tab="t-bugs">1. Tres errores estadísticos corregidos</button>
      <button class="tab-btn" role="tab" aria-selected="false" data-tab="t-beforeafter">2. Impacto numérico antes vs. después</button>
      <button class="tab-btn" role="tab" aria-selected="false" data-tab="t-next">3. Qué implica para la Ola 2</button>
    </div>

    <div class="tab-pane" id="t-bugs">
      <div class="table-wrap">
        <table>
          <thead>
            <tr>
              <th>Componente</th>
              <th>Defecto encontrado en PR #2</th>
              <th>Efecto que producía</th>
              <th>Corrección verificada</th>
            </tr>
          </thead>
          <tbody>
            <tr>
              <td><strong>cs20 · Nivel L4</strong></td>
              <td>Promediaba ~200 residuos no-activos en vez de la muestra emparejada de <em>k</em> residuos ya extraída, y permutaba solo un sub-objetivo por nivel.</td>
              <td>Al normalizar L2, hasta ruido gaussiano daba AUROC = 1.000, saturando ESM-2 y Ankh en la capa 0 (profundidad 0.0).</td>
              <td>Comparación equilibrada <em>k</em> contra <em>k</em> tanto en representaciones como en composición AA, más permutación exacta sobre la métrica compuesta L1–L5.</td>
            </tr>
            <tr>
              <td><strong>cs21 · Similitud y permutación</strong></td>
              <td>Restaba la media antes de normalizar normas (sensible a escalas 10<sup>5</sup>–10<sup>6</sup> de T5/Ankh), permutaba ~1 800 aristas como independientes y solo medía composición de cadena completa.</td>
              <td>Colapsaba Ankh en L24 (0.562 vs. azar 0.693), rompía la estructura de grafo entre enzimas y desalineaba pares de ADN (45 vs. 59).</td>
              <td>Normalización unitaria previa al centrado, permutación Monte Carlo de etiquetas EC a nivel de enzima (62 nodos), CV agrupada por EC y techo de composición secuencia+bolsillo en la misma máscara.</td>
            </tr>
            <tr>
              <td><strong>cs22 · Filtro de era IA</strong></td>
              <td>Los bordes de palabra de la expresión regular fallaban ante guiones bajos y dígitos de versión (<em>hcy129_mpnn5</em> en 8UQF; <em>RFdiffusion2</em> y <em>AlphaFold3</em> en 9PYL).</td>
              <td>Clasificaba diseños explícitamente generados con MPNN o RFdiffusion2 como «método no verificado».</td>
              <td>Bordes seguros frente a guiones bajos y sufijos numéricos (sube la brecha IA explícita a +0.134 SD), desglose por era en <code>metrics.json</code> y validación multi-semilla (137, 2027).</td>
            </tr>
          </tbody>
        </table>
      </div>
    </div>

    <div class="tab-pane" id="t-beforeafter" hidden>
      <div class="table-wrap">
        <table>
          <thead>
            <tr>
              <th>Métrica clave</th>
              <th class="num">PR #2 original (nube)</th>
              <th class="num">PR #2 corregida</th>
              <th>Lectura científica del cambio</th>
            </tr>
          </thead>
          <tbody>
            <tr>
              <td><strong>cs20</strong> · Ankh L4 validación / pesos azar</td>
              <td class="num">1.000 / 1.000</td>
              <td class="num">{_fmt(float(ank_l4['val_score']), 3)} / {_fmt(float(ank_l4['random_weights_score']), 3)}</td>
              <td>Desaparece la saturación espuria del peso aleatorio y aflora ganancia real del preentrenamiento en bolsillo activo.</td>
            </tr>
            <tr>
              <td><strong>cs20</strong> · Correlación de profundidad <em>ρ</em> (L2–L5)</td>
              <td class="num">{_fmt(OLD_PR2_SNAPSHOT['cs20']['rho'], 3, signed=True)}</td>
              <td class="num">{_fmt(cs20_Rho, 3, signed=True)}</td>
              <td>La falsificación de monotonicidad por capas se mantiene firme incluso sin el artefacto de empate en L4.</td>
            </tr>
            <tr>
              <td><strong>cs21</strong> · Ankh-base bolsillo (AUROC validación)</td>
              <td class="num">0.562 (capa L24)</td>
              <td class="num">{_fmt(float(m21['per_model_results']['ankh_base']['active_site_mean']['val_auroc']), 3)} (capa L48)</td>
              <td>Normalizar antes de centrar elimina el colapso por normas 10<sup>5</sup> de T5 (+0.149 AUROC), aunque sigue empatado con composición ({_fmt(cs21_Comp, 3)}).</td>
            </tr>
            <tr>
              <td><strong>cs21</strong> · Modelo ganador exp. / criterios fallidos</td>
              <td class="num">Ankh (0.562) · 6/8 fallan</td>
              <td class="num">{_esc(cs21_SelM)} ({_fmt(cs21_Val, 3)}) · {len(cs21['rejected'])}/8 fallan</td>
              <td>ESM-2 elige su capa 0 (letras sin contexto: {_fmt(cs21_Val, 3)} vs. azar {_fmt(float(m21['per_model_results']['esm2_t6_8m']['active_site_mean']['val_random_weights_auroc']), 3)}), confirmando que la señal proviene de composición AA.</td>
            </tr>
            <tr>
              <td><strong>cs22</strong> · Pares validación era IA explícita / no verificada</td>
              <td class="num">11 / 31 (pre-IA 18)</td>
              <td class="num">{m22['era_stratum_counts'].get('ai_design_explicit', 12)} / {m22['era_stratum_counts'].get('post_2022_method_unverified', 30)} (pre-IA {m22['era_stratum_counts'].get('pre_ai_physics_era', 18)})</td>
              <td><code>8UQF</code> (<code>hcy129_mpnn5</code>) pasa a diseño IA explícito; el estrato pre-IA y el veredicto permanecen invariantes.</td>
            </tr>
          </tbody>
        </table>
      </div>
    </div>

    <div class="tab-pane" id="t-next" hidden>
      <div class="cols-3">
        <div class="box">
          <h3>Escala de modelos (GPU)</h3>
          <p>ESM-2 de 8M parámetros es el escalón más pequeño de su familia. Conviene comprobar en Ola 2 si la falta de invarianza catalítica en <em>cs21</em> persiste en ESM-2 650M y ESM-IF1 o si es un límite fundamental del entrenamiento por homología.</p>
        </div>
        <div class="box">
          <h3>Intervenciones causales</h3>
          <p>En <em>cs20</em> la especialización multimodal (ADN en L1, 3D en L2–L3, proteína en L4–L5) superó los cinco controles nulos. Es el candidato limpio para pasar de sondas correlacionales a ablación y parcheo causal de activaciones.</p>
        </div>
        <div class="box">
          <h3>Filtro anti-circularidad</h3>
          <p>Cualquier benchmark futuro sobre proteínas diseñadas debe separar por protocolo diseños pre-IA (&lt; 2022) o cruzar familias generativas independientes para no confundir física aprendida con autoevaluación de ProteinMPNN.</p>
        </div>
      </div>
    </div>

    <details>
      <summary>Anexo A · Tabla completa de resultados cs20 (5 modelos × 5 niveles, validación ciega)</summary>
      <div class="table-wrap">
        <table>
          <thead>
            <tr>
              <th>Modelo</th>
              <th>Nivel</th>
              <th class="num">Prof. óptima d*</th>
              <th class="num">Validación</th>
              <th class="num">Nulo comp.</th>
              <th class="num">Pesos azar</th>
              <th class="num">Lift vs. comp.</th>
              <th class="num">q<sub>FDR</sub></th>
            </tr>
          </thead>
          <tbody>
            {"".join(cs20_rows_html)}
          </tbody>
        </table>
      </div>
    </details>

    <details>
      <summary>Anexo B · Tabla completa de resultados cs21 (5 modelos × 2 lecturas, convergencia NISE)</summary>
      <div class="table-wrap">
        <table>
          <thead>
            <tr>
              <th>Modelo</th>
              <th>Lectura</th>
              <th class="num">Pares val.</th>
              <th class="num">AUROC exp.</th>
              <th class="num">AUROC val.</th>
              <th class="num">Nulo comp.</th>
              <th class="num">Pesos azar</th>
              <th class="num">Margen clean12</th>
              <th class="num">q<sub>FDR</sub></th>
            </tr>
          </thead>
          <tbody>
            {"".join(cs21_rows_html)}
          </tbody>
        </table>
      </div>
    </details>
  </section>
</main>

<script>
  (function () {{
    var buttons = document.querySelectorAll('.tab-btn');
    buttons.forEach(function (btn) {{
      btn.addEventListener('click', function () {{
        var target = btn.getAttribute('data-tab');
        buttons.forEach(function (b) {{
          b.setAttribute('aria-selected', b === btn ? 'true' : 'false');
        }});
        document.querySelectorAll('.tab-pane').forEach(function (pane) {{
          if (pane.id === target) {{
            pane.removeAttribute('hidden');
          }} else {{
            pane.setAttribute('hidden', '');
          }}
        }});
      }});
    }});
  }})();
</script>
</body>
</html>
"""


def main() -> int:
    out_path = REPO_ROOT / "reports" / "pr02_wave1_bioknow_explainer.html"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(build_html(), encoding="utf-8")
    print(f"[HTML] Wrote {out_path} ({out_path.stat().st_size / 1024:.1f} KiB)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
