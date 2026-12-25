#!/usr/bin/env python3
"""Build a self-explanatory, richly visual, animated 100% offline Spanish HTML explainer.

Covers all work across Campaigns 01-04 (`cs01`-`cs19`) in `bioAI-interpretability`.
Output: `reports/bioai_interpretability_explainer.html`

Key properties:
  - Self-explanatory from zero prior context: visual onboarding of the 4 AI model
    families, plain-Spanish visual glossary, intuitive analogies paired with exact math.
  - Rich visuals: 6 bespoke illustrated & animated inline SVGs + 7 base64-embedded
    200-DPI empirical validation figures from Campaigns 01-04 with click-to-zoom lightbox.
  - Purposeful animations & interactive simulators (multimodal mutation scenarios,
    Layer-26 SAE causal surgery lab, L26->L31 overwrite & pruning simulator, M=1..8
    random-seed cancellation player), with a global pause toggle and reduced-motion support.
  - Strictly 100% offline (zero external URLs/CDNs/fonts) and byte-for-byte deterministic.
"""

from __future__ import annotations

import base64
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

CASE_EXPLANATIONS: dict[str, tuple[str, str]] = {
    "cs01": (
        "Ceguera apo-monómero en sitios holo/interfaces",
        "Los modelos 3D sin ligando no pierden precisión global frente a MSA tras controlar exposición (RSA) y tipo de ensayo.",
    ),
    "cs02": (
        "Frustración polar enterrada",
        "Los residuos polares enterrados por sí solos no hacen fallar sistemáticamente al plegamiento inverso 3D.",
    ),
    "cs03": (
        "Colapso MSA en regiones desordenadas (IDR)",
        "ESM-C y ESM-2 superan con claridad a GEMME y EVE en regiones con pLDDT < 70 a igual exposición al solvente.",
    ),
    "cs04": (
        "Capa alostérica intermedia (8–20 Å)",
        "La capa de 8–20 Å alrededor de sitios activos no concentra puntos ciegos universales de las 4 familias.",
    ),
    "cs05": (
        "Splicing exónico canónico (ADN vs proteína)",
        "Evo 2 detecta mutaciones patogénicas en bordes de exón (−1G del donador 5', OR 18.2×) invisibles para proteínas.",
    ),
    "cs06": (
        "Auditoría de suficiencia ≤10 pb",
        "Solo ~36% de las victorias clínicas de ADN ocurren a ≤10 pb del borde exónico; el resto nace dentro del exón.",
    ),
    "cs07": (
        "Intervención causal holo en LigandMPNN",
        "Añadir ligandos/metales reales mueve la verosimilitud local (+1.42), pero la separación funcional vs estabilidad dio p=0.108.",
    ),
    "cs08": (
        "Mediación real por huecos del MSA",
        "El fallo de GEMME/EVE no se debe al desorden físico, sino a columnas con huecos evolutivos (incluso en dominios 3D plegados).",
    ),
    "cs09": (
        "Sesgo de restricción génica (LOEUF) en ClinVar",
        "Las puntuaciones de ADN siguen la intolerancia del gen en variantes benignas, rozando significación por clúster (p=0.061).",
    ),
    "cs10": (
        "Splicing críptico exónico profundo",
        "Crear motivos donadores 5' profundos eleva riesgo vs benignas (OR 1.78×), pero no bastó frente a victorias de proteína.",
    ),
    "cs11": (
        "Desalineamiento ensayo DMS vs evolución",
        "ESM-IF1 domina ensayos de estabilidad pura y GEMME los de actividad (+0.250), pero sin superar el umbral R² incremental.",
    ),
    "cs12": (
        "Anatomía lineal por capas en Evo 2 (1B y 7B)",
        "L26 decodifica −LOEUF (ρ=0.370) ortogonal al daño local, pero una sonda lineal densa no supera al control de composición GC/CpG.",
    ),
    "cs13": (
        "Disección monosemántica con SAE Capa 26",
        "El SAE disperso (32 768 latentes) separa circuitos puros de splicing (25/25), código (24/25) y gen (25/25) superando GC/CpG.",
    ),
    "cs14": (
        "Primer parcheo causal SAE L26→L31",
        "Rescató splicing (+0.408 nats, p=0.00025), pero quedó bajo el corte 0.50 por mezclar 5'/3' y por explosión del control aleatorio L27–31.",
    ),
    "cs15": (
        "Asimetría críptica 5' vs 3' y origen zero-shot",
        "Los donadores crípticos 5' dañan +5.72 nats más que los 3', y Evo 2 zero-shot ya contiene el prior génico sin supervisión EVEE.",
    ),
    "cs16": (
        "Colapso terminal bi-escala y cascada HCL",
        "Evo 2 7B y 1B amplifican la norma >10¹¹× y anulan su última atención + MLP penúltimo (error 0.0000 nats al podarlos).",
    ),
    "cs17": (
        "Triple disociación causal 5', 3' y código",
        "Separar S_5ss, S_3ss y S_coding logra rescate causal selectivo (+3.67 nats doble disociación) frente a todos los controles.",
    ),
    "cs18": (
        "Desconfusión con M=8 semillas y espectro SNV/CpG",
        "Promediar 8 semillas aleatorias anula el falso −LOEUF (−0.094), mientras S_gene_prior_k25 mantiene +0.093 R² sobre el espectro mutacional.",
    ),
    "cs19": (
        "Prior génico distribuido y atajo wild-type",
        "El ADN sano sin mutación predice ClinVar (AUROC 0.727), pero quitar 50 latentes SAE no lo borra y el DID vs aleatorio da −0.026 (distribuido).",
    ),
}


def _esc(val: Any) -> str:
    return html.escape(str(val), quote=True)


def _fmt(val: Any, nd: int = 3, signed: bool = False) -> str:
    if val is None or (isinstance(val, float) and (math.isnan(val) or math.isinf(val))):
        return "—"
    if isinstance(val, (int, float)):
        return f"{val:+.{nd}f}" if signed else f"{val:.{nd}f}"
    return _esc(val)


def _png_b64(rel_path: str) -> str:
    p = REPO_ROOT / rel_path
    raw = p.read_bytes()
    return "data:image/png;base64," + base64.b64encode(raw).decode("ascii")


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
        title_es, explain_es = CASE_EXPLANATIONS[short]
        cases.append({
            "short": short,
            "campaign": CAMPAIGN_MAP[short],
            "id": cdir.name,
            "label": title_es,
            "explain": explain_es,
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


def _svg_hero_multimodal() -> str:
    """Animated biological & multimodal schematic: 1 mutation viewed by 4 AI families."""
    return """<svg viewBox="0 0 960 330" role="img" aria-label="Esquema animado de cómo las cuatro familias de modelos biológicos observan una misma mutación desde el ADN hasta la estructura 3D">
  <defs>
    <marker id="h-arr" viewBox="0 0 10 10" refX="8.5" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse">
      <path d="M 0 1 L 10 5 L 0 9 z" fill="var(--accent)"/>
    </marker>
  </defs>

  <rect x="8" y="8" width="944" height="314" rx="12" fill="var(--surface-alt)" stroke="var(--rule)"/>

  <!-- Biological dogma spine on top -->
  <text x="28" y="34" font-size="11.5" font-family="var(--font-mono)" font-weight="700" fill="var(--ink-soft)">NIVEL BIOLÓGICO REAL (UNA MISMA MUTACIÓN HUMANA VISTA A DISTINTA ESCALA)</text>

  <!-- Exon 1 -->
  <rect x="30" y="52" width="145" height="36" rx="6" fill="var(--badge-blue-bg)" stroke="var(--cobalt)" stroke-width="1.6"/>
  <text x="102" y="74" text-anchor="middle" font-size="12" font-weight="700" fill="var(--ink)">Exón 1 (codificante)</text>

  <!-- Intron with splice sites -->
  <line x1="175" y1="70" x2="365" y2="70" stroke="var(--ink-soft)" stroke-width="2.2" stroke-dasharray="6,5" class="anim-flow"/>
  <rect x="166" y="47" width="54" height="20" rx="4" fill="var(--accent)"/>
  <text x="193" y="61" text-anchor="middle" font-size="10.2" font-family="var(--font-mono)" font-weight="700" fill="#ffffff">−1G|GT</text>
  <text x="270" y="62" text-anchor="middle" font-size="10.5" fill="var(--ink-soft)">Intrón (se corta)</text>
  <rect x="322" y="47" width="44" height="20" rx="4" fill="var(--cobalt)"/>
  <text x="344" y="61" text-anchor="middle" font-size="10.2" font-family="var(--font-mono)" font-weight="700" fill="#ffffff">AG|G</text>

  <!-- Pulsing mutation beacon -->
  <circle id="heroMutRing" cx="175" cy="70" r="14" fill="none" stroke="var(--rust)" stroke-width="2.2" class="anim-pulse"/>
  <circle id="heroMutDot" cx="175" cy="70" r="5.5" fill="var(--rust)"/>

  <!-- Exon 2 -->
  <rect x="365" y="52" width="155" height="36" rx="6" fill="var(--badge-blue-bg)" stroke="var(--cobalt)" stroke-width="1.6"/>
  <text x="442" y="74" text-anchor="middle" font-size="12" font-weight="700" fill="var(--ink)">Exón 2 (codones)</text>

  <!-- Arrow to translated protein & 3D -->
  <line x1="524" y1="70" x2="588" y2="70" stroke="var(--accent)" stroke-width="2" class="anim-flow" marker-end="url(#h-arr)"/>
  <text x="556" y="60" text-anchor="middle" font-size="9.8" fill="var(--accent)" font-weight="600">traduce</text>

  <!-- Amino acid chain + MSA -->
  <rect x="594" y="48" width="166" height="44" rx="7" fill="var(--surface)" stroke="var(--rule-strong)" stroke-width="1.4"/>
  <text x="677" y="67" text-anchor="middle" font-size="11.5" font-weight="700" fill="var(--ink)">Cadena de aminoácidos</text>
  <text x="677" y="83" text-anchor="middle" font-size="10" font-family="var(--font-mono)" fill="var(--ink-soft)">M-K-V-[A→T]-L---G-P</text>

  <line x1="762" y1="70" x2="808" y2="70" stroke="var(--accent)" stroke-width="2" class="anim-flow" marker-end="url(#h-arr)"/>
  <text x="785" y="60" text-anchor="middle" font-size="9.8" fill="var(--accent)" font-weight="600">pliega</text>

  <!-- 3D structure box -->
  <rect x="812" y="48" width="120" height="44" rx="7" fill="var(--surface)" stroke="var(--rule-strong)" stroke-width="1.4"/>
  <text x="872" y="67" text-anchor="middle" font-size="11.5" font-weight="700" fill="var(--ink)">Estructura 3D</text>
  <text x="872" y="83" text-anchor="middle" font-size="10" font-family="var(--font-mono)" fill="var(--ink-soft)">coordenadas Å</text>

  <!-- Vertical sightlines from biology to the 4 AI model cards -->
  <line x1="175" y1="92" x2="132" y2="144" stroke="var(--accent)" stroke-width="1.8" stroke-dasharray="4,4" class="anim-flow"/>
  <line x1="650" y1="94" x2="364" y2="144" stroke="var(--ink-soft)" stroke-width="1.5" stroke-dasharray="4,4" class="anim-flow"/>
  <line x1="695" y1="94" x2="596" y2="144" stroke="var(--ink-soft)" stroke-width="1.5" stroke-dasharray="4,4" class="anim-flow"/>
  <line x1="872" y1="94" x2="828" y2="144" stroke="var(--ink-soft)" stroke-width="1.5" stroke-dasharray="4,4" class="anim-flow"/>

  <!-- 4 Model Family Cards -->
  <g id="famCardDna">
    <rect id="famRectDna" x="28" y="146" width="208" height="128" rx="9" fill="var(--badge-ok-bg)" stroke="var(--accent)" stroke-width="2.2"/>
    <text x="132" y="169" text-anchor="middle" font-size="12.5" font-weight="700" fill="var(--ink)">1. IA de ADN Genómico</text>
    <text x="132" y="186" text-anchor="middle" font-size="10.5" font-family="var(--font-mono)" fill="var(--accent)" font-weight="600">Evo 2 (1B / 7B) · EVEE</text>
    <text x="132" y="206" text-anchor="middle" font-size="10.5" fill="var(--ink-soft)">Ve exones + intrones + contexto</text>
    <text x="132" y="222" text-anchor="middle" font-size="10.5" fill="var(--ink-soft)">del gen completo (A, C, G, T)</text>
    <rect id="famBadgeDna" x="48" y="236" width="168" height="24" rx="12" fill="var(--accent)"/>
    <text id="famStatusDna" x="132" y="252" text-anchor="middle" font-size="10.2" font-family="var(--font-mono)" font-weight="700" fill="#ffffff">DETECTA SPLICING (18.2×)</text>
  </g>

  <g id="famCardMsa">
    <rect id="famRectMsa" x="260" y="146" width="208" height="128" rx="9" fill="var(--surface)" stroke="var(--rule-strong)" stroke-width="1.4"/>
    <text x="364" y="169" text-anchor="middle" font-size="12.5" font-weight="700" fill="var(--ink)">2. IA Evolutiva (MSA)</text>
    <text x="364" y="186" text-anchor="middle" font-size="10.5" font-family="var(--font-mono)" fill="var(--cobalt)" font-weight="600">GEMME · EVE · MSA-Transf.</text>
    <text x="364" y="206" text-anchor="middle" font-size="10.5" fill="var(--ink-soft)">Compara columnas de especies</text>
    <text x="364" y="222" text-anchor="middle" font-size="10.5" fill="var(--ink-soft)">homólogas (sin ver intrones)</text>
    <rect id="famBadgeMsa" x="280" y="236" width="168" height="24" rx="12" fill="var(--surface-alt)" stroke="var(--rule-strong)"/>
    <text id="famStatusMsa" x="364" y="252" text-anchor="middle" font-size="10.2" font-family="var(--font-mono)" font-weight="700" fill="var(--ink-soft)">CIEGO A INTRONES</text>
  </g>

  <g id="famCardPlm">
    <rect id="famRectPlm" x="492" y="146" width="208" height="128" rx="9" fill="var(--surface)" stroke="var(--rule-strong)" stroke-width="1.4"/>
    <text x="596" y="169" text-anchor="middle" font-size="12.5" font-weight="700" fill="var(--ink)">3. Lenguaje Proteico (pLM)</text>
    <text x="596" y="186" text-anchor="middle" font-size="10.5" font-family="var(--font-mono)" fill="var(--cobalt)" font-weight="600">ESM-C · ESM-2 · ESM-1b</text>
    <text x="596" y="206" text-anchor="middle" font-size="10.5" fill="var(--ink-soft)">Lee solo la proteína humana</text>
    <text x="596" y="222" text-anchor="middle" font-size="10.5" fill="var(--ink-soft)">sin necesitar alineamiento MSA</text>
    <rect id="famBadgePlm" x="512" y="236" width="168" height="24" rx="12" fill="var(--surface-alt)" stroke="var(--rule-strong)"/>
    <text id="famStatusPlm" x="596" y="252" text-anchor="middle" font-size="10.2" font-family="var(--font-mono)" font-weight="700" fill="var(--ink-soft)">CIEGO A INTRONES</text>
  </g>

  <g id="famCard3d">
    <rect id="famRect3d" x="724" y="146" width="208" height="128" rx="9" fill="var(--surface)" stroke="var(--rule-strong)" stroke-width="1.4"/>
    <text x="828" y="169" text-anchor="middle" font-size="12.5" font-weight="700" fill="var(--ink)">4. Estructura 3D Inversa</text>
    <text x="828" y="186" text-anchor="middle" font-size="10.5" font-family="var(--font-mono)" fill="var(--cobalt)" font-weight="600">ESM-IF1 · Protein/LigandMPNN</text>
    <text x="828" y="206" text-anchor="middle" font-size="10.5" fill="var(--ink-soft)">Evalúa estabilidad termodinámica</text>
    <text x="828" y="222" text-anchor="middle" font-size="10.5" fill="var(--ink-soft)">sobre el esqueleto 3D plegado</text>
    <rect id="famBadge3d" x="744" y="236" width="168" height="24" rx="12" fill="var(--surface-alt)" stroke="var(--rule-strong)"/>
    <text id="famStatus3d" x="828" y="252" text-anchor="middle" font-size="10.2" font-family="var(--font-mono)" font-weight="700" fill="var(--ink-soft)">VE CAMBIO SUPERFICIAL</text>
  </g>

  <!-- Live explanation caption bar inside SVG -->
  <rect x="28" y="284" width="904" height="28" rx="6" fill="var(--surface)" stroke="var(--rule)"/>
  <text id="heroSvgCaption" x="480" y="302" text-anchor="middle" font-size="11.1" fill="var(--ink)" font-weight="600">Escenario activo: Mutación −1G en borde de exón — rompe el corte del intrón (Evo 2 acierta), aunque el aminoácido aislado parecía benigno.</text>
</svg>"""


def _svg_anchor_arc() -> str:
    """Animated 4-campaign progression SVG."""
    return """<svg viewBox="0 0 960 236" role="img" aria-label="Mapa animado de las 4 campañas de investigación desde desacuerdos black-box hasta circuitos causales">
  <defs>
    <marker id="arc-arr" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="6.5" markerHeight="6.5" orient="auto-start-reverse">
      <path d="M 0 1 L 10 5 L 0 9 z" fill="var(--accent)"/>
    </marker>
  </defs>
  <rect x="10" y="10" width="940" height="216" rx="12" fill="var(--surface-alt)" stroke="var(--rule)"/>

  <text x="122" y="36" text-anchor="middle" font-size="10.8" font-family="var(--font-mono)" fill="var(--ink-soft)">FASE 1 · ¿DÓNDE CHOCAN?</text>
  <text x="358" y="36" text-anchor="middle" font-size="10.8" font-family="var(--font-mono)" fill="var(--ink-soft)">FASE 2 · ¿ES UN CONFUSOR?</text>
  <text x="598" y="36" text-anchor="middle" font-size="10.8" font-family="var(--font-mono)" fill="var(--cobalt)" font-weight="600">FASE 3 · ¿QUÉ NEURONAS?</text>
  <text x="836" y="36" text-anchor="middle" font-size="10.8" font-family="var(--font-mono)" fill="var(--accent)" font-weight="700">FASE 4 · PRUEBA CAUSAL</text>

  <!-- Node 1 -->
  <rect x="34" y="48" width="176" height="118" rx="9" fill="var(--surface)" stroke="var(--rule-strong)" stroke-width="1.5"/>
  <text x="122" y="71" text-anchor="middle" font-size="13" font-weight="700" fill="var(--ink)">Campaña 1 (cs01–06)</text>
  <text x="122" y="90" text-anchor="middle" font-size="11" fill="var(--ink-soft)">Contradicciones extremas</text>
  <text x="122" y="106" text-anchor="middle" font-size="11" fill="var(--ink-soft)">en ProteinGym y ClinVar</text>
  <text x="122" y="125" text-anchor="middle" font-size="10.4" font-family="var(--font-mono)" fill="var(--accent)">IDR (+0.108) · −1G (18.2×)</text>
  <rect x="58" y="137" width="128" height="20" rx="10" fill="var(--badge-ok-bg)" stroke="var(--accent)"/>
  <text x="122" y="151" text-anchor="middle" font-size="10" font-family="var(--font-mono)" font-weight="700" fill="var(--accent)">2 ok · 4 refutadas</text>

  <line x1="210" y1="107" x2="268" y2="107" stroke="var(--accent)" stroke-width="2.2" stroke-dasharray="5,4" class="anim-flow" marker-end="url(#arc-arr)"/>
  <text x="239" y="97" text-anchor="middle" font-size="9.8" fill="var(--ink-soft)">desconfunde</text>

  <!-- Node 2 -->
  <rect x="270" y="48" width="176" height="118" rx="9" fill="var(--surface)" stroke="var(--rule-strong)" stroke-width="1.5"/>
  <text x="358" y="71" text-anchor="middle" font-size="13" font-weight="700" fill="var(--ink)">Campaña 2 (cs07–11)</text>
  <text x="358" y="90" text-anchor="middle" font-size="11" fill="var(--ink-soft)">Huecos MSA, ligandos holo</text>
  <text x="358" y="106" text-anchor="middle" font-size="11" fill="var(--ink-soft)">y sesgo génico LOEUF</text>
  <text x="358" y="125" text-anchor="middle" font-size="10.4" font-family="var(--font-mono)" fill="var(--accent)">cs08 huecos (+0.132)</text>
  <rect x="294" y="137" width="128" height="20" rx="10" fill="var(--badge-ok-bg)" stroke="var(--accent)"/>
  <text x="358" y="151" text-anchor="middle" font-size="10" font-family="var(--font-mono)" font-weight="700" fill="var(--accent)">1 ok · 4 refutadas</text>

  <line x1="446" y1="107" x2="508" y2="107" stroke="var(--accent)" stroke-width="2.2" stroke-dasharray="5,4" class="anim-flow" marker-end="url(#arc-arr)"/>
  <text x="477" y="97" text-anchor="middle" font-size="9.8" fill="var(--cobalt)" font-weight="600">abre Evo 2</text>

  <!-- Node 3 -->
  <rect x="510" y="48" width="176" height="118" rx="9" fill="var(--surface)" stroke="var(--cobalt)" stroke-width="1.8"/>
  <text x="598" y="71" text-anchor="middle" font-size="13" font-weight="700" fill="var(--ink)">Campaña 3 (cs12–15)</text>
  <text x="598" y="90" text-anchor="middle" font-size="11" fill="var(--ink-soft)">Microscopio SAE Capa 26</text>
  <text x="598" y="106" text-anchor="middle" font-size="11" fill="var(--ink-soft)">(32 768 conceptos puros)</text>
  <text x="598" y="125" text-anchor="middle" font-size="10.4" font-family="var(--font-mono)" fill="var(--cobalt)">R²=0.830 · 25/25 réplica</text>
  <rect x="534" y="137" width="128" height="20" rx="10" fill="var(--badge-blue-bg)" stroke="var(--cobalt)"/>
  <text x="598" y="151" text-anchor="middle" font-size="10" font-family="var(--font-mono)" font-weight="700" fill="var(--cobalt)">1 ok · 3 refutadas</text>

  <line x1="686" y1="107" x2="746" y2="107" stroke="var(--accent)" stroke-width="2.4" stroke-dasharray="5,4" class="anim-flow" marker-end="url(#arc-arr)"/>
  <text x="716" y="97" text-anchor="middle" font-size="9.8" fill="var(--accent)" font-weight="700">opera L26→31</text>

  <!-- Node 4 -->
  <rect x="748" y="44" width="178" height="126" rx="9" fill="var(--badge-ok-bg)" stroke="var(--accent)" stroke-width="2.3"/>
  <text x="837" y="68" text-anchor="middle" font-size="13" font-weight="700" fill="var(--ink)">Campaña 4 (cs16–19)</text>
  <text x="837" y="87" text-anchor="middle" font-size="11" fill="var(--ink-soft)">Colapso terminal L31,</text>
  <text x="837" y="103" text-anchor="middle" font-size="11" fill="var(--ink-soft)">cirugía 5'/3'/código y M=8</text>
  <text x="837" y="122" text-anchor="middle" font-size="10.4" font-family="var(--font-mono)" fill="var(--accent)" font-weight="700">0.0000 err · +3.67 nats</text>
  <rect x="773" y="139" width="128" height="21" rx="10.5" fill="var(--accent)"/>
  <text x="837" y="153" text-anchor="middle" font-size="10" font-family="var(--font-mono)" font-weight="700" fill="#ffffff">3 ok · 1 refutada</text>

  <!-- Strict protocol bar -->
  <rect x="34" y="182" width="892" height="30" rx="6" fill="var(--surface)" stroke="var(--rule)"/>
  <text x="480" y="201" text-anchor="middle" font-size="10.8" font-family="var(--font-mono)" fill="var(--ink-soft)">Regla de oro en los 19 estudios: descubrir solo en Exploración → congelar hypothesis.yaml (SHA-256) → validar una sola vez en genes disjuntos</text>
</svg>"""


def _svg_msa_visual_schematic(cs03: dict[str, Any], cs08: dict[str, Any]) -> str:
    """Visual side-by-side alignment matrix illustration + quantitative bar chart (cs03 & cs08)."""
    # Build two miniature visual sequence alignments (6 species x 8 columns)
    species = ["Humano", "Ratón", "Pez cebra", "Mosca", "Levadura", "Planta"]
    left_blocks = []
    right_blocks = []
    cols_left = ["M", "D", "S", "P", "E", "K", "R", "Q"]
    cols_right = ["W", "V", "I", "G", "L", "F", "A", "Y"]
    for r_i, sp in enumerate(species):
        y = 78 + r_i * 22
        left_blocks.append(f'<text x="72" y="{y + 13}" text-anchor="end" font-size="9.5" fill="var(--ink-soft)">{sp}</text>')
        right_blocks.append(f'<text x="530" y="{y + 13}" text-anchor="end" font-size="9.5" fill="var(--ink-soft)">{sp}</text>')
        for c_i in range(8):
            lx = 80 + c_i * 22
            rx = 538 + c_i * 22
            is_focus = c_i == 4
            # Left: disordered region (flexible loop) WITH full alignment coverage (zero gaps!)
            l_bg = "var(--badge-blue-bg)" if not is_focus else "var(--accent)"
            l_fg = "var(--ink)" if not is_focus else "#ffffff"
            left_blocks.append(f'<rect x="{lx}" y="{y}" width="19" height="18" rx="3" fill="{l_bg}" stroke="var(--rule-strong)" stroke-width="0.8"/>')
            left_blocks.append(f'<text x="{lx + 9.5}" y="{y + 13}" text-anchor="middle" font-size="9.5" font-family="var(--font-mono)" font-weight="700" fill="{l_fg}">{cols_left[c_i]}</text>')

            # Right: structured 3D domain (pLDDT>=70) WITH evolutionary gap collapse in columns 3..5 for species >=1!
            is_gap = (r_i >= 1) and (3 <= c_i <= 5)
            if is_gap:
                right_blocks.append(f'<rect x="{rx}" y="{y}" width="19" height="18" rx="3" fill="var(--badge-rej-bg)" stroke="var(--rust)" stroke-width="0.9" stroke-dasharray="2,2"/>')
                right_blocks.append(f'<text x="{rx + 9.5}" y="{y + 13}" text-anchor="middle" font-size="10.5" font-family="var(--font-mono)" font-weight="700" fill="var(--rust)">−</text>')
            else:
                r_bg = "var(--surface)" if not is_focus else "var(--rust)"
                r_fg = "var(--ink)" if not is_focus else "#ffffff"
                right_blocks.append(f'<rect x="{rx}" y="{y}" width="19" height="18" rx="3" fill="{r_bg}" stroke="var(--rule-strong)" stroke-width="0.8"/>')
                right_blocks.append(f'<text x="{rx + 9.5}" y="{y + 13}" text-anchor="middle" font-size="9.5" font-family="var(--font-mono)" font-weight="700" fill="{r_fg}">{cols_right[c_i]}</text>')

    # Quantitative bars at the bottom
    q_rows = [
        ("Aparente ventaja IDR global (cs03)", cs03["val_cluster_mean_adv_esmc_over_gemme"], "var(--cobalt)"),
        ("IDR bien alineado sin huecos (cs08)", cs08["val_cell_idr_lowgap_esmc_gemme"], "var(--ink-soft)"),
        ("Dominio 3D plegado CON huecos vs sin huecos (GEMME)", cs08["val_struct_highgap_minus_lowgap_esmc_over_gemme"], "var(--accent)"),
        ("Dominio 3D plegado CON huecos vs sin huecos (EVE)", cs08["val_struct_highgap_minus_lowgap_esmc_over_eve"], "var(--accent)"),
    ]
    x0 = 435.0
    sc = 1750.0
    q_svg = [f'<line x1="{x0}" y1="266" x2="{x0}" y2="394" stroke="var(--ink)" stroke-width="1.3"/>']
    for idx, (lbl, val, col) in enumerate(q_rows):
        y = 274 + idx * 30
        bw = abs(val) * sc
        bx = x0 if val >= 0 else x0 - bw
        tx = bx + bw + 7 if val >= 0 else bx - 7
        anc = "start" if val >= 0 else "end"
        q_svg.append(f'<text x="422" y="{y + 14}" text-anchor="end" font-size="10.6" font-weight="600" fill="var(--ink)">{_esc(lbl)}</text>')
        q_svg.append(f'<rect x="{bx:.1f}" y="{y + 2}" width="{max(bw, 2.5):.1f}" height="18" rx="3.5" fill="{col}"/>')
        q_svg.append(f'<text x="{tx:.1f}" y="{y + 15}" text-anchor="{anc}" font-size="10.5" font-family="var(--font-mono)" font-weight="700" fill="var(--ink)">{val:+.3f} Δρ</text>')

    return f"""<svg viewBox="0 0 920 416" role="img" aria-label="Comparación visual entre una región desordenada sin huecos y un dominio plegado con huecos en el alineamiento MSA">
  <rect x="6" y="6" width="908" height="404" rx="10" fill="var(--surface-alt)" stroke="var(--rule)"/>

  <!-- Left visual case -->
  <rect x="20" y="20" width="430" height="222" rx="8" fill="var(--surface)" stroke="var(--rule)"/>
  <text x="34" y="42" font-size="12" font-weight="700" fill="var(--ink)">Caso A · Región desordenada (IDR), pero SIN huecos</text>
  <text x="34" y="58" font-size="10.2" fill="var(--ink-soft)">Columna completa en las 6 especies → GEMME tiene estadística sólida</text>
  <rect x="166" y="72" width="23" height="136" rx="4" fill="none" stroke="var(--accent)" stroke-width="2" class="anim-pulse"/>
  {''.join(left_blocks)}
  <rect x="272" y="92" width="162" height="96" rx="7" fill="var(--badge-ok-bg)" stroke="var(--accent)"/>
  <text x="353" y="116" text-anchor="middle" font-size="11" font-weight="700" fill="var(--accent)">Resultado real (cs08)</text>
  <text x="353" y="136" text-anchor="middle" font-size="10.3" fill="var(--ink)">La ventaja del pLM</text>
  <text x="353" y="151" text-anchor="middle" font-size="10.3" fill="var(--ink)">desaparece (p = 0.193):</text>
  <text x="353" y="172" text-anchor="middle" font-size="11.5" font-family="var(--font-mono)" font-weight="700" fill="var(--ink)">ESM-C − GEMME = {cs08['val_cell_idr_lowgap_esmc_gemme']:+.3f}</text>

  <!-- Right visual case -->
  <rect x="470" y="20" width="430" height="222" rx="8" fill="var(--surface)" stroke="var(--rust)" stroke-width="1.4"/>
  <text x="484" y="42" font-size="12" font-weight="700" fill="var(--ink)">Caso B · Dominio 3D bien plegado, pero CON huecos (−)</text>
  <text x="484" y="58" font-size="10.2" fill="var(--ink-soft)">Faltan homólogos en la columna mutada → MSA queda a ciegas</text>
  <rect x="624" y="72" width="23" height="136" rx="4" fill="none" stroke="var(--rust)" stroke-width="2.2" class="anim-pulse"/>
  {''.join(right_blocks)}
  <rect x="726" y="92" width="160" height="96" rx="7" fill="var(--badge-rej-bg)" stroke="var(--rust)"/>
  <text x="806" y="116" text-anchor="middle" font-size="11" font-weight="700" fill="var(--rust)">Colapso MSA (cs08)</text>
  <text x="806" y="136" text-anchor="middle" font-size="10.3" fill="var(--ink)">ESM-C rescata la precisión</text>
  <text x="806" y="151" text-anchor="middle" font-size="10.3" fill="var(--ink)">sin necesitar el MSA:</text>
  <text x="806" y="172" text-anchor="middle" font-size="11.5" font-family="var(--font-mono)" font-weight="700" fill="var(--accent)">+{cs08['val_struct_highgap_minus_lowgap_esmc_over_gemme']:.3f} / +{cs08['val_struct_highgap_minus_lowgap_esmc_over_eve']:.3f}</text>

  <text x="26" y="262" font-size="11.3" font-family="var(--font-mono)" font-weight="700" fill="var(--ink-soft)"> PRUEBA CUANTITATIVA EN CLÚSTERES DE HOMOLOGÍA HELD-OUT (Δ CORRELACIÓN SPEARMAN CON ENSAYOS DMS)</text>
  {''.join(q_svg)}
</svg>"""


def _svg_sae_surgery_lab() -> str:
    """Interactive animated SVG for Layer-26 SAE causal surgery (cs13 + cs17)."""
    return """<svg viewBox="0 0 920 310" role="img" aria-label="Simulador interactivo de cirugía causal sobre los circuitos SAE de la Capa 26 de Evo 2 7B">
  <defs>
    <marker id="sae-arr" viewBox="0 0 10 10" refX="8.5" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse">
      <path d="M 0 1 L 10 5 L 0 9 z" fill="var(--accent)"/>
    </marker>
  </defs>
  <rect x="6" y="6" width="908" height="298" rx="10" fill="var(--surface-alt)" stroke="var(--rule)"/>

  <!-- Column 1: DNA Mutation Locus -->
  <text x="115" y="30" text-anchor="middle" font-size="11" font-family="var(--font-mono)" font-weight="700" fill="var(--ink-soft)">1. MUTACIÓN EN EL ADN</text>
  <rect id="simLocus3ss" x="26" y="50" width="178" height="62" rx="7" fill="var(--surface)" stroke="var(--rule-strong)" stroke-width="1.4"/>
  <text x="115" y="73" text-anchor="middle" font-size="11.5" font-weight="700" fill="var(--ink)">Aceptor canónico 3' (AG|)</text>
  <text x="115" y="92" text-anchor="middle" font-size="9.8" font-family="var(--font-mono)" fill="var(--ink-soft)">Entrada al exón · ΔLL −14.2</text>

  <rect id="simLocus5ss" x="26" y="124" width="178" height="62" rx="7" fill="var(--badge-rej-bg)" stroke="var(--rust)" stroke-width="2.2"/>
  <text x="115" y="147" text-anchor="middle" font-size="11.5" font-weight="700" fill="var(--ink)">Donador canónico 5' (−1G|GT)</text>
  <text x="115" y="166" text-anchor="middle" font-size="9.8" font-family="var(--font-mono)" fill="var(--rust)" font-weight="600">Salida del exón · ΔLL −10.7</text>

  <rect id="simLocusMp" x="26" y="198" width="178" height="62" rx="7" fill="var(--surface)" stroke="var(--rule-strong)" stroke-width="1.4"/>
  <text x="115" y="221" text-anchor="middle" font-size="11.5" font-weight="700" fill="var(--ink)">Missense exónico profundo</text>
  <text x="115" y="240" text-anchor="middle" font-size="9.8" font-family="var(--font-mono)" fill="var(--ink-soft)">Codón interno (&gt;10 pb) · −20.0</text>

  <!-- Connectors Locus -> SAE -->
  <line id="simWireIn" x1="206" y1="155" x2="292" y2="155" stroke="var(--rust)" stroke-width="2.4" stroke-dasharray="6,4" class="anim-flow"/>

  <!-- Column 2: Layer-26 Goodfire SAE Microscope -->
  <text x="415" y="30" text-anchor="middle" font-size="11" font-family="var(--font-mono)" font-weight="700" fill="var(--cobalt)">2. CIRUGÍA EN SAE CAPA 26 (32 768 LATENTES)</text>
  <rect x="294" y="42" width="242" height="232" rx="10" fill="var(--surface)" stroke="var(--cobalt)" stroke-width="1.8"/>

  <rect id="simModS3" x="312" y="56" width="206" height="52" rx="6" fill="var(--surface-alt)" stroke="var(--rule-strong)"/>
  <text id="simTxtS3" x="415" y="77" text-anchor="middle" font-size="11.2" font-family="var(--font-mono)" font-weight="700" fill="var(--ink)">Circuito S_3ss_k25</text>
  <text x="415" y="95" text-anchor="middle" font-size="9.6" fill="var(--ink-soft)">25 latentes aceptor 3' (ancla f/1050)</text>

  <rect id="simModS5" x="312" y="118" width="206" height="52" rx="6" fill="var(--badge-ok-bg)" stroke="var(--accent)" stroke-width="2.2"/>
  <text id="simTxtS5" x="415" y="139" text-anchor="middle" font-size="11.2" font-family="var(--font-mono)" font-weight="700" fill="var(--accent)">Circuito S_5ss_k25 (ACTIVO)</text>
  <text x="415" y="157" text-anchor="middle" font-size="9.6" fill="var(--ink)">25 latentes donador 5' (ancla f/25666)</text>

  <rect id="simModSc" x="312" y="180" width="206" height="52" rx="6" fill="var(--surface-alt)" stroke="var(--rule-strong)"/>
  <text id="simTxtSc" x="415" y="201" text-anchor="middle" font-size="11.2" font-family="var(--font-mono)" font-weight="700" fill="var(--ink)">Circuito S_coding_k25</text>
  <text x="415" y="219" text-anchor="middle" font-size="9.6" fill="var(--ink-soft)">25 latentes marco/codón (f/15680)</text>

  <text id="simCtrlNote" x="415" y="256" text-anchor="middle" font-size="9.7" font-family="var(--font-mono)" fill="var(--accent)" font-weight="600">Parche quirúrgico: restaura solo 25/32 768 latentes</text>

  <!-- Connector SAE -> L27..L30 -> Rescue Gauge -->
  <line id="simWireOut" x1="538" y1="155" x2="622" y2="155" stroke="var(--accent)" stroke-width="2.8" stroke-dasharray="6,4" class="anim-flow" marker-end="url(#sae-arr)"/>
  <text x="580" y="143" text-anchor="middle" font-size="9.5" font-family="var(--font-mono)" fill="var(--accent)" font-weight="700">L27→L30</text>

  <!-- Column 3: Rescue Output Meter -->
  <text x="762" y="30" text-anchor="middle" font-size="11" font-family="var(--font-mono)" font-weight="700" fill="var(--ink-soft)">3. RESCATE CAUSAL MEDIDO (HELD-OUT)</text>
  <rect x="626" y="42" width="270" height="232" rx="10" fill="var(--surface)" stroke="var(--rule-strong)" stroke-width="1.5"/>

  <text x="761" y="72" text-anchor="middle" font-size="11" fill="var(--ink-soft)">Cambio en log-verosimilitud (ΔLL rescatado)</text>
  <text id="simRescueBig" x="761" y="114" text-anchor="middle" font-size="30" font-family="var(--font-mono)" font-weight="700" fill="var(--accent)">+0.916 nats</text>

  <!-- Horizontal meter track -->
  <rect x="652" y="134" width="218" height="22" rx="11" fill="var(--surface-alt)" stroke="var(--rule-strong)"/>
  <line x1="696" y1="130" x2="696" y2="160" stroke="var(--ink)" stroke-width="1.3"/>
  <rect id="simMeterFill" x="696" y="137" width="54" height="16" rx="8" fill="var(--accent)" style="transition: width 0.35s ease, x 0.35s ease;"/>
  <text x="696" y="172" text-anchor="middle" font-size="9" font-family="var(--font-mono)" fill="var(--ink-soft)">0.0</text>
  <text x="862" y="172" text-anchor="end" font-size="9" font-family="var(--font-mono)" fill="var(--ink-soft)">+3.0 nats</text>

  <text id="simExplainLine1" x="761" y="202" text-anchor="middle" font-size="10.8" font-weight="700" fill="var(--ink)">Rescate específico del donador 5'</text>
  <text id="simExplainLine2" x="761" y="220" text-anchor="middle" font-size="10.1" fill="var(--ink-soft)">Supera R=20 SAE aleatorios (+0.200)</text>
  <text id="simExplainLine3" x="761" y="237" text-anchor="middle" font-size="10.1" fill="var(--ink-soft)">y rotación ortogonal Haar-Q (+0.054).</text>
  <text x="761" y="261" text-anchor="middle" font-size="9.5" font-family="var(--font-mono)" fill="var(--accent)">Identidad vacía exacta: error = 0.0000 nats</text>
</svg>"""


def _svg_cascade_simulator(cs16: dict[str, Any]) -> str:
    """Interactive animated SVG of Evo 2 L26->L31 norm overwrite cascade & terminal pruning."""
    return f"""<svg viewBox="0 0 920 296" role="img" aria-label="Radiografía animada de las capas L26 a L31 de Evo 2 7B mostrando la cascada de amplificación y la poda exacta de L31">
  <rect x="6" y="6" width="908" height="284" rx="10" fill="var(--surface-alt)" stroke="var(--rule)"/>
  <text x="24" y="30" font-size="12" font-weight="700" fill="var(--ink)">Flujo residual L26 → L31 en Evo 2 7B (la altura de barra muestra log₁₀ de la norma Frobenius real)</text>

  <!-- Layer pillars L26..L31 -->
  <!-- L26 -->
  <rect x="38" y="168" width="92" height="52" rx="6" fill="var(--surface)" stroke="var(--cobalt)" stroke-width="1.6"/>
  <text x="84" y="190" text-anchor="middle" font-size="11.5" font-weight="700" fill="var(--ink)">L26 (HCM)</text>
  <text x="84" y="207" text-anchor="middle" font-size="9.8" font-family="var(--font-mono)" fill="var(--cobalt)">1.26×10³</text>

  <!-- L27 -->
  <rect x="156" y="164" width="92" height="56" rx="6" fill="var(--surface)" stroke="var(--cobalt)" stroke-width="1.6"/>
  <text x="202" y="188" text-anchor="middle" font-size="11.5" font-weight="700" fill="var(--ink)">L27 (HCL)</text>
  <text x="202" y="206" text-anchor="middle" font-size="9.8" font-family="var(--font-mono)" fill="var(--cobalt)">1.42×10³</text>

  <!-- L28 -->
  <rect x="274" y="132" width="92" height="88" rx="6" fill="var(--surface)" stroke="#d9822b" stroke-width="1.8"/>
  <text x="320" y="168" text-anchor="middle" font-size="11.5" font-weight="700" fill="var(--ink)">L28 (HCS)</text>
  <text x="320" y="188" text-anchor="middle" font-size="9.8" font-family="var(--font-mono)" fill="#d9822b" font-weight="700">4.00×10⁵</text>

  <!-- L29 -->
  <rect x="392" y="98" width="92" height="122" rx="6" fill="var(--surface)" stroke="#d9822b" stroke-width="2.0"/>
  <text x="438" y="148" text-anchor="middle" font-size="11.5" font-weight="700" fill="var(--ink)">L29 (HCM)</text>
  <text x="438" y="168" text-anchor="middle" font-size="9.8" font-family="var(--font-mono)" fill="#d9822b" font-weight="700">2.77×10⁸</text>

  <!-- L30.mixer (GIANT OVERWRITE GATE) -->
  <rect id="casL30Box" x="510" y="52" width="114" height="168" rx="7" fill="var(--badge-ok-bg)" stroke="var(--accent)" stroke-width="2.4"/>
  <text x="567" y="96" text-anchor="middle" font-size="12" font-weight="700" fill="var(--ink)">L30.mixer</text>
  <text x="567" y="114" text-anchor="middle" font-size="10.2" fill="var(--accent)" font-weight="700">Compuerta HCL</text>
  <text x="567" y="136" text-anchor="middle" font-size="10.8" font-family="var(--font-mono)" font-weight="700" fill="var(--rust)">2.40×10¹⁴</text>
  <text x="567" y="154" text-anchor="middle" font-size="9.3" fill="var(--ink-soft)">Sobrescribe flujo</text>
  <text x="567" y="168" text-anchor="middle" font-size="9.3" fill="var(--ink-soft)">1.90×10¹¹ veces</text>

  <!-- L30.mlp + L31 (VESTIGIAL / DEAD) -->
  <g id="casDeadGroup">
    <rect id="casDeadBox" x="650" y="140" width="118" height="80" rx="7" fill="var(--surface)" stroke="var(--ink-soft)" stroke-width="1.4" stroke-dasharray="4,3"/>
    <text x="709" y="167" text-anchor="middle" font-size="11" font-weight="700" fill="var(--ink-soft)">L30.mlp + L31</text>
    <text x="709" y="184" text-anchor="middle" font-size="9.6" font-family="var(--font-mono)" fill="var(--ink-soft)">pesos ≤ 0.0005</text>
    <text x="709" y="201" text-anchor="middle" font-size="9.5" fill="var(--ink-soft)">Δ = 0.0000 nats</text>
  </g>

  <!-- Output Readout -->
  <rect id="casOutBox" x="794" y="112" width="102" height="108" rx="8" fill="var(--badge-ok-bg)" stroke="var(--accent)" stroke-width="2.0"/>
  <text x="845" y="142" text-anchor="middle" font-size="11.2" font-weight="700" fill="var(--ink)">Salida ΔLL</text>
  <text id="casOutErr" x="845" y="164" text-anchor="middle" font-size="11.2" font-family="var(--font-mono)" font-weight="700" fill="var(--accent)">err = 0.0000</text>
  <text id="casOutAuc" x="845" y="184" text-anchor="middle" font-size="10.2" font-family="var(--font-mono)" fill="var(--ink)">AUROC {cs16['val_7b_clean_clinvar_auroc']:.4f}</text>
  <text id="casOutTag" x="845" y="203" text-anchor="middle" font-size="9.4" font-weight="700" fill="var(--accent)">INTACTO</text>

  <!-- Animated flow path through cascade -->
  <path id="casMainWave" d="M 130 194 L 156 194 M 248 190 L 274 176 M 366 165 L 392 145 M 484 135 L 510 118" stroke="var(--accent)" stroke-width="2.6" stroke-dasharray="6,4" fill="none" class="anim-flow"/>
  <path id="casTailNormal" d="M 624 180 L 650 180 M 768 180 L 794 168" stroke="var(--ink-soft)" stroke-width="2.0" stroke-dasharray="5,4" fill="none" class="anim-flow"/>
  <!-- Bypass arc when terminal layers are pruned -->
  <path id="casBypassArc" d="M 624 108 Q 709 52 794 132" stroke="var(--accent)" stroke-width="3.0" stroke-dasharray="7,4" fill="none" class="anim-flow" opacity="0.0"/>

  <!-- Status banner bottom -->
  <rect x="24" y="240" width="872" height="34" rx="6" fill="var(--surface)" stroke="var(--rule)"/>
  <text id="casStatusText" x="460" y="261" text-anchor="middle" font-size="10.9" font-weight="600" fill="var(--ink)">Modo activo: Modelo completo (32 capas) — idéntico en 1B (L24+L23.mlp = 0.0000 nats; salto L23/L17 = 6.26×10¹⁶×).</text>
</svg>"""


def _svg_seed_and_shortcut(cs18: dict[str, Any], cs19: dict[str, Any]) -> str:
    """Animated M=1..8 random-seed cancellation + 2x2 WT gene-fame shortcut schematic."""
    seeds = list(cs18["per_seed"].keys())
    seed_bars = []
    y0 = 154.0
    sc = 105.0
    seed_bars.append(f'<line x1="48" y1="{y0}" x2="438" y2="{y0}" stroke="var(--ink)" stroke-width="1.2"/>')
    for idx, sd in enumerate(seeds):
        d = cs18["per_seed"][sd]
        gx = 58 + idx * 46
        v_gc = d["rho_delta_gc"]
        v_lo = d["cluster_rho_neg_loeuf"]
        bh1 = abs(v_gc) * sc
        by1 = y0 - bh1 if v_gc >= 0 else y0
        bh2 = abs(v_lo) * sc
        by2 = y0 - bh2 if v_lo >= 0 else y0
        seed_bars.append(
            f'<g class="seed-col" data-seed-idx="{idx}">'
            f'<rect x="{gx}" y="{by1:.1f}" width="15" height="{max(bh1, 1.5):.1f}" rx="2" fill="#d9822b"/>'
            f'<rect x="{gx + 17}" y="{by2:.1f}" width="15" height="{max(bh2, 1.5):.1f}" rx="2" fill="var(--cobalt)"/>'
            f'<text x="{gx + 16}" y="246" text-anchor="middle" font-size="9.2" font-family="var(--font-mono)" fill="var(--ink-soft)">#{idx + 1}</text>'
            f'</g>'
        )

    return f"""<svg viewBox="0 0 920 318" role="img" aria-label="Cancelación del sesgo aleatorio al promediar 8 semillas en cs18 y diagrama del atajo wild-type distribuido en cs19">
  <rect x="6" y="6" width="908" height="306" rx="10" fill="var(--surface-alt)" stroke="var(--rule)"/>

  <!-- Left panel: M=1..8 random seeds -->
  <text x="24" y="30" font-size="12" font-weight="700" fill="var(--ink)">A. Por qué 1 semilla aleatoria engaña y M=8 lo corrige (cs18)</text>
  <text id="seedSubText" x="24" y="48" font-size="10.2" font-family="var(--font-mono)" fill="var(--accent)" font-weight="700">Promediando K = 8 semillas → ρ_media(−LOEUF) = {cs18['val_rand1b_multiseed_loeuf_rho']:+.3f} (nulo, p=0.301)</text>
  {''.join(seed_bars)}
  <line id="seedMeanLine" x1="48" y1="{y0 - cs18['val_rand1b_multiseed_loeuf_rho'] * sc:.1f}" x2="438" y2="{y0 - cs18['val_rand1b_multiseed_loeuf_rho'] * sc:.1f}" stroke="var(--rust)" stroke-width="2.2" stroke-dasharray="5,3"/>
  <rect x="56" y="264" width="10" height="10" rx="2" fill="#d9822b"/><text x="71" y="273" font-size="9.4" fill="var(--ink-soft)">Sesgo ΔGC de esa semilla</text>
  <rect x="214" y="264" width="10" height="10" rx="2" fill="var(--cobalt)"/><text x="229" y="273" font-size="9.4" fill="var(--ink-soft)">Falsa ρ(−LOEUF)</text>
  <text x="56" y="295" font-size="9.8" font-family="var(--font-mono)" fill="var(--ink)">Señal real S_gene_prior_k25 tras restar espectro 12-SNV+CpG: <tspan fill="var(--accent)" font-weight="700">{cs18['val_sae_gp25_spectrum_r2_lift']:+.3f} R² (p={cs18['val_sae_gp25_spectrum_perm_p']:.4f})</tspan></text>

  <line x1="462" y1="22" x2="462" y2="296" stroke="var(--rule)"/>

  <!-- Right panel: Visual 2x2 shortcut explanation (cs19) -->
  <text x="482" y="30" font-size="12" font-weight="700" fill="var(--ink)">B. El «atajo por fama del gen» está distribuido (cs19 · REFUTADA)</text>
  <text x="482" y="48" font-size="10.1" fill="var(--ink-soft)">Una sonda que lee SOLO ADN sano (sin ver la mutación) logra AUROC = {cs19['val_wt_only_h_ref26_clinvar_auroc']:.3f}</text>

  <!-- 2x2 visual cards -->
  <rect x="484" y="66" width="198" height="82" rx="7" fill="var(--badge-rej-bg)" stroke="var(--rust)" stroke-width="1.5"/>
  <text x="583" y="87" text-anchor="middle" font-size="11" font-weight="700" fill="var(--rust)">Gen muy intolerante (LOEUF≤0.35)</text>
  <text x="583" y="105" text-anchor="middle" font-size="10" fill="var(--ink)">Sonda con contexto WT asume</text>
  <text x="583" y="120" text-anchor="middle" font-size="10" fill="var(--ink)">«culpable por defecto» → infla</text>
  <text x="583" y="136" text-anchor="middle" font-size="10" font-family="var(--font-mono)" font-weight="700" fill="var(--rust)">falsos positivos en benignas</text>

  <rect x="698" y="66" width="198" height="82" rx="7" fill="var(--badge-blue-bg)" stroke="var(--cobalt)" stroke-width="1.4"/>
  <text x="797" y="87" text-anchor="middle" font-size="11" font-weight="700" fill="var(--cobalt)">Gen tolerante (LOEUF≥1.0)</text>
  <text x="797" y="105" text-anchor="middle" font-size="10" fill="var(--ink)">Al borrar h_ref_26 (WT neutr.),</text>
  <text x="797" y="120" text-anchor="middle" font-size="10" fill="var(--ink)">el cuadrante adversarial cae</text>
  <text x="797" y="136" text-anchor="middle" font-size="10.2" font-family="var(--font-mono)" font-weight="700" fill="var(--cobalt)">{cs19['val_both26_adv_auroc']:.3f} → {cs19['val_both26_wt_neutralized_adv_auroc']:.3f} AUROC</text>

  <!-- Refutation box -->
  <rect x="484" y="162" width="412" height="132" rx="8" fill="var(--surface)" stroke="var(--rust)" stroke-width="1.6"/>
  <text x="690" y="184" text-anchor="middle" font-size="11.2" font-weight="700" fill="var(--rust)">¿Basta apagar 25–50 latentes del SAE para borrar este atajo? NO.</text>
  <text x="690" y="205" text-anchor="middle" font-size="10.3" fill="var(--ink)">• Quitar los 50 latentes top (gp50) apenas baja el atajo WT de {cs19['val_wt_only_h_ref26_clinvar_auroc']:.3f} a {cs19['val_wt_only_nogp50_clinvar_auroc']:.3f} (−{cs19['val_wt_only_ablate_gp50_auroc_drop']:.4f}).</text>
  <text x="690" y="224" text-anchor="middle" font-size="10.3" fill="var(--ink)">• El contraste causal DID frente a R=20 SAE aleatorios dio {cs19['val_gp25_did_lo_minus_hi_over_rand']:+.3f} nats (p={cs19['val_gp25_did_lo_minus_hi_over_rand_p']:.3f}).</text>
  <text x="690" y="245" text-anchor="middle" font-size="10.3" font-weight="600" fill="var(--accent)">• Conclusión verificada: el splicing 5' y el código son circuitos locales dispersos,</text>
  <text x="690" y="262" text-anchor="middle" font-size="10.3" font-weight="600" fill="var(--accent)">mientras que la identidad/restricción del gen viaja distribuida por todo el vector residual.</text>
  <text x="690" y="282" text-anchor="middle" font-size="9.5" font-family="var(--font-mono)" fill="var(--rust)">cs19 registrada honestamente en rejected_hypotheses.yaml (claims: [])</text>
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

    # Load 7 high-resolution empirical validation PNGs as offline base64 data URIs
    emp_imgs = {
        "c1_splice": _png_b64("reports/campaign01/figures/fig2_clinvar_dna_vs_protein_splicing.png"),
        "c2_gaps": _png_b64("reports/campaign02/figures/fig2_cs08_idr_msa_gap_mediation.png"),
        "c3_sae": _png_b64("reports/campaign03/figures/fig2_cs13_sae_monosemantic_map.png"),
        "c4_cs16": _png_b64("reports/campaign04/figures/fig1_cs16_terminal_collapse_and_cascade.png"),
        "c4_cs17": _png_b64("reports/campaign04/figures/fig2_cs17_triple_causal_dissociation.png"),
        "c4_cs18": _png_b64("reports/campaign04/figures/fig3_cs18_multiseed_rand_and_spectrum.png"),
        "c4_cs19": _png_b64("reports/campaign04/figures/fig4_cs19_gene_prior_causal_asymmetry.png"),
    }

    # Pre-serialize interactive simulation datasets from real validated metrics
    sae_sim_data = {
        "c5": {
            "title": "Donador canónico 5' (−1G|GT)",
            "clean": -10.66,
            "s5": (cs17["val_c5_s5_rescue"], "Rescate causal selectivo del donador 5'", f"Supera R=20 SAE aleatorios ({cs17['val_c5_s5_rand_mean']:+.3f}) y rotación Haar-Q ({cs17['val_c5_s5_haar_q']:+.3f})."),
            "s3": (cs17["val_c5_s3_rescue"], "Efecto cruzado mínimo del circuito 3'", "Los latentes de aceptor 3' apenas rescatan un donador 5' (circuitos casi disjuntos, Jaccard 0.020)."),
            "sc": (cs17["val_c5_sc_rescue"], "Efecto cruzado mínimo del circuito codificante", "Restaurar latentes de aminoácido/codón no repara una rotura del sitio donador 5'."),
            "rand": (cs17["val_c5_s5_rand_mean"], "Control R=20 SAE aleatorio de igual norma", "Parchear 25 latentes activos cualesquiera con idéntica energía L2 apenas mueve ΔLL."),
            "haar": (cs17["val_c5_s5_haar_q"], "Control M=3 rotación ortogonal Haar-Q", "Rotar el vector en O(4096) conservando su norma exacta destruye la alineación con L27–L30."),
            "dir26": (cs17["val_c5_s5_dir26"], "Logit Lens directo en Capa 26 (sin L27–L30)", "En Capa 26 el rescate aún es ~0: necesita ser procesado por las capas Hyena L27–L30."),
        },
        "c3": {
            "title": "Aceptor canónico 3' (AG|inicio exón)",
            "clean": -14.21,
            "s5": (cs17["val_c3_s5_rescue"], "Cero rescate cruzado desde 5'", "El circuito donador 5' tiene efecto nulo (+0.007 nats) sobre mutaciones aceptoras 3'."),
            "s3": (cs17["val_c3_s3_rescue"], "Rescate del circuito aceptor 3' (S_3ss_k25)", f"Triplica con creces al control aleatorio ({cs17['val_c3_s3_rand_mean']:+.3f} nats) sobre el borde de entrada al exón."),
            "sc": (cs17["val_c3_sc_rescue"], "Acoplamiento biológico 3' → marco de lectura", "Romper el aceptor 3' altera el arranque del exón codificante; por eso S_coding también rescata +1.08 nats."),
            "rand": (cs17["val_c3_s3_rand_mean"], "Control R=20 SAE aleatorio en 3'", "Nivel base de perturbación aleatoria de igual norma sobre aceptores 3'."),
            "haar": (-0.04, "Rotación ortogonal Haar-Q en 3'", "Sin alineación geométrica con las capas L27–L30 el rescate desaparece."),
            "dir26": (0.00, "Logit Lens directo en Capa 26", "La lectura directa sin pasar por L27–L30 no recupera la señal aceptora."),
        },
        "mp": {
            "title": "Missense exónico profundo (>10 pb)",
            "clean": -20.04,
            "s5": (cs17["val_mp_s5_rescue"], "Cero rescate del circuito de splicing 5'", "Una mutación codificante interna no se repara tocando latentes de borde donador 5' (+0.049 nats)."),
            "s3": (cs17["val_mp_s3_rescue"], "Solapamiento parcial exónico (7/25 latentes)", "S_3ss comparte 7 latentes de contexto exónico con S_coding y produce un rescate intermedio."),
            "sc": (cs17["val_mp_sc_rescue"], "Rescate masivo del circuito codificante", f"Recupera +{cs17['val_mp_sc_rescue']:.2f} nats (p=0.00025), muy por encima del control aleatorio (+{cs17['val_mp_sc_rand_mean']:.2f})."),
            "rand": (cs17["val_mp_sc_rand_mean"], "Control R=20 SAE aleatorio de igual norma", "Parte del cambio se debe a suavizar una perturbación grande, pero queda 2.16 nats por debajo de S_coding."),
            "haar": (cs17["val_mp_sc_haar_q"], "Control M=3 rotación ortogonal Haar-Q", "Al rotar el espacio latente preservando la norma exacta, el rescate cae a −0.082 nats."),
            "dir26": (cs17["val_mp_sc_dir26"], "Logit Lens directo en Capa 26", "Solo +0.135 nats en Capa 26 vs +2.946 nats tras L27–L30: las capas finales computan el daño de codón."),
        },
    }

    seed_list_json = json.dumps([
        {
            "seed": sd,
            "gc": cs18["per_seed"][sd]["rho_delta_gc"],
            "lo": cs18["per_seed"][sd]["cluster_rho_neg_loeuf"],
            "auroc": cs18["per_seed"][sd]["clinvar_auroc"],
        }
        for sd in cs18["per_seed"]
    ])

    ledger_rows = []
    for c in cases:
        v_cls = "tag-ok" if c["verdict"] == "CORROBORADA" else "tag-rej"
        v_txt = f"CORROBORADA · {c['claim_type'].upper()}" if c["verdict"] == "CORROBORADA" else "REFUTADA"
        ledger_rows.append(f"""
          <tr data-campaign="{c['campaign']}" data-verdict="{c['verdict']}" data-type="{c['claim_type']}">
            <td><code>{_esc(c['short'])}</code></td>
            <td><code>{_esc(c['campaign'])}</code></td>
            <td>
              <strong>{_esc(c['label'])}</strong>
              <div class="row-explain">{_esc(c['explain'])}</div>
            </td>
            <td><span class="tag {v_cls}">{_esc(v_txt)}</span></td>
            <td class="num">{c['n_pass']}/{c['n_crit']}</td>
            <td class="num">{len(c['claims'])}</td>
            <td class="mono-cell"><code>{_esc(c['primary_metric'])} = {_fmt(c['primary_value'], 4)}</code></td>
          </tr>""")

    html_doc = f"""<!DOCTYPE html>
<html lang="es">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>bioAI-interpretability — Guía Visual Interactiva de las Campañas 1–4</title>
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
      --badge-ok-bg: rgba(63, 181, 185, 0.15);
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
    --badge-ok-bg: rgba(63, 181, 185, 0.15);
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
    font-family: var(--font-sans); line-height: 1.62; font-size: 16px;
  }}
  .page {{ max-width: 1060px; margin: 0 auto; padding: 1rem 1.25rem 3.5rem; }}

  /* Sticky utility topbar */
  .topbar {{
    position: sticky; top: 0; z-index: 50;
    display: flex; flex-wrap: wrap; align-items: center; justify-content: space-between;
    gap: 0.75rem; padding: 0.65rem 0.9rem; margin-bottom: 1.4rem;
    background: var(--bg); border-bottom: 1px solid var(--rule);
    font-size: 0.84rem; color: var(--ink-soft);
  }}
  .brand {{ font-family: var(--font-mono); font-weight: 700; color: var(--ink); }}
  .top-actions {{ display: flex; flex-wrap: wrap; gap: 0.45rem; align-items: center; }}
  .ctrl-btn {{
    background: var(--surface-alt); color: var(--ink);
    border: 1px solid var(--rule-strong); border-radius: 6px;
    padding: 0.32rem 0.68rem; font: 600 0.78rem var(--font-mono);
    cursor: pointer;
  }}
  .ctrl-btn.active {{ background: var(--accent); color: #ffffff; border-color: var(--accent); }}
  .ctrl-btn:focus-visible, .filter-btn:focus-visible, summary:focus-visible, input:focus-visible {{
    outline: 2px solid var(--accent); outline-offset: 2px;
  }}

  /* Keyframe animations */
  @keyframes dashFlow {{
    to {{ stroke-dashoffset: -28; }}
  }}
  @keyframes beaconPulse {{
    0%, 100% {{ transform: scale(1); opacity: 0.95; }}
    50% {{ transform: scale(1.32); opacity: 0.35; }}
  }}
  @keyframes gentleFadeUp {{
    from {{ opacity: 0.01; transform: translateY(10px); }}
    to {{ opacity: 1; transform: translateY(0); }}
  }}
  .anim-flow {{
    animation: dashFlow 1.35s linear infinite;
  }}
  .anim-pulse {{
    transform-box: fill-box;
    transform-origin: center;
    animation: beaconPulse 1.9s ease-in-out infinite;
  }}
  .chapter-anim {{
    animation: gentleFadeUp 0.45s ease-out both;
  }}
  :root[data-motion="paused"] .anim-flow,
  :root[data-motion="paused"] .anim-pulse,
  :root[data-motion="paused"] .chapter-anim {{
    animation: none !important;
  }}

  h1, h2, h3 {{
    font-family: var(--font-serif); text-wrap: balance;
    color: var(--ink); line-height: 1.22;
  }}
  h1 {{ font-size: clamp(1.85rem, 3.5vw, 2.55rem); margin: 0 0 0.75rem; }}
  h2 {{
    font-size: clamp(1.32rem, 2.3vw, 1.68rem); margin: 2.5rem 0 0.7rem;
    padding-top: 1.25rem; border-top: 1px solid var(--rule);
  }}
  h3 {{ font-size: 1.08rem; margin: 1.25rem 0 0.45rem; }}

  p, ul {{ max-width: 70ch; margin: 0 0 0.9rem; }}
  ul {{ padding-left: 1.25rem; }}
  li {{ margin-bottom: 0.4rem; }}
  .lead {{ font-size: 1.07rem; max-width: 70ch; }}

  code {{
    font-family: var(--font-mono); font-size: 0.85em;
    background: var(--surface-alt); color: var(--ink);
    padding: 0.08rem 0.32rem; border-radius: 4px; border: 1px solid var(--rule);
  }}
  mark {{ color: var(--ink); padding: 0.05rem 0.24rem; border-radius: 3px; font-weight: 500; }}
  mark.hl-key {{ background: var(--hl-key); }}
  mark.hl-concept {{ background: var(--hl-concept); }}
  mark.hl-metric {{ background: var(--hl-metric); font-variant-numeric: tabular-nums; }}
  mark.hl-caution {{ background: var(--hl-caution); }}

  .ledger-strip {{
    display: grid; grid-template-columns: repeat(auto-fit, minmax(155px, 1fr));
    gap: 0.75rem; margin: 1.15rem 0 1.25rem;
    padding: 0.85rem 0; border-top: 1px solid var(--rule); border-bottom: 1px solid var(--rule);
  }}
  .stat-label {{ font-size: 0.78rem; color: var(--ink-soft); }}
  .stat-val {{
    font-family: var(--font-mono); font-size: 1.38rem; font-weight: 700;
    font-variant-numeric: tabular-nums;
  }}
  .stat-val.teal {{ color: var(--accent); }}
  .stat-val.rust {{ color: var(--rust); }}
  .stat-sub {{ font-size: 0.78rem; color: var(--ink-soft); }}

  /* Glossary grid for zero-context readers */
  .glossary-grid {{
    display: grid; grid-template-columns: repeat(auto-fit, minmax(235px, 1fr));
    gap: 0.8rem; margin: 1rem 0 1.4rem;
  }}
  .g-item {{
    background: var(--surface-alt); border: 1px solid var(--rule);
    border-left: 3.5px solid var(--cobalt); border-radius: 7px;
    padding: 0.7rem 0.85rem; font-size: 0.87rem;
  }}
  .g-item strong {{ display: block; color: var(--ink); margin-bottom: 0.2rem; font-size: 0.91rem; }}
  .g-item span {{ color: var(--ink-soft); }}

  /* Interactive simulator control bars */
  .sim-panel {{
    background: var(--surface-alt); border: 1px solid var(--rule);
    border-radius: 10px; padding: 0.85rem 1rem; margin: 1rem 0 1.2rem;
  }}
  .sim-toolbar {{
    display: flex; flex-wrap: wrap; align-items: center; gap: 0.45rem;
    margin-bottom: 0.65rem;
  }}
  .sim-label {{
    font-size: 0.8rem; font-family: var(--font-mono); font-weight: 700;
    color: var(--ink-soft); margin-right: 0.25rem;
  }}

  figure {{ margin: 0.9rem 0 1.2rem; }}
  .svg-wrap {{ overflow-x: auto; -webkit-overflow-scrolling: touch; }}
  .svg-wrap svg {{ width: 100%; min-width: 680px; height: auto; display: block; }}
  figcaption {{ margin-top: 0.5rem; font-size: 0.87rem; color: var(--ink-soft); max-width: 80ch; }}

  /* Empirical high-res figure drawers / cards */
  .emp-grid {{
    display: grid; grid-template-columns: repeat(auto-fit, minmax(300px, 1fr));
    gap: 0.9rem; margin: 0.9rem 0 1.2rem;
  }}
  .emp-card {{
    background: var(--surface-alt); border: 1px solid var(--rule);
    border-radius: 9px; padding: 0.65rem;
  }}
  .emp-card img {{
    width: 100%; height: auto; display: block; border-radius: 6px;
    background: #ffffff; cursor: zoom-in;
    transition: transform 0.2s ease;
  }}
  .emp-card img:hover {{ transform: scale(1.01); }}
  .emp-cap {{
    margin-top: 0.45rem; font-size: 0.82rem; color: var(--ink-soft);
  }}
  .zoom-hint {{
    display: inline-block; font-family: var(--font-mono); font-size: 0.73rem;
    color: var(--accent); font-weight: 600; margin-top: 0.2rem;
  }}

  /* Explain box */
  .intuition-box {{
    background: var(--badge-ok-bg); border-left: 4px solid var(--accent);
    padding: 0.75rem 1rem; border-radius: 0 8px 8px 0;
    margin: 0.75rem 0 1rem; max-width: 72ch; font-size: 0.93rem;
  }}
  .caution-box {{
    background: var(--badge-rej-bg); border-left: 4px solid var(--rust);
    padding: 0.75rem 1rem; border-radius: 0 8px 8px 0;
    margin: 0.75rem 0 1rem; max-width: 72ch; font-size: 0.92rem;
  }}

  .filters {{ display: flex; flex-wrap: wrap; gap: 0.4rem; margin: 0.8rem 0 0.75rem; }}
  .filter-btn {{
    background: var(--surface); color: var(--ink-soft);
    border: 1px solid var(--rule-strong); border-radius: 999px;
    padding: 0.28rem 0.72rem; font: 500 0.8rem var(--font-mono); cursor: pointer;
  }}
  .filter-btn.active {{ background: var(--accent); color: #ffffff; border-color: var(--accent); }}

  .table-wrap {{ overflow-x: auto; border: 1px solid var(--rule); border-radius: 8px; }}
  table {{ width: 100%; border-collapse: collapse; font-size: 0.84rem; font-variant-numeric: tabular-nums; }}
  th, td {{ padding: 0.55rem 0.68rem; border-bottom: 1px solid var(--rule); text-align: left; vertical-align: top; }}
  th {{ background: var(--surface-alt); color: var(--ink); font-weight: 600; white-space: nowrap; }}
  tr:last-child td {{ border-bottom: none; }}
  td.num {{ text-align: right; white-space: nowrap; }}
  td.mono-cell {{ font-size: 0.78rem; white-space: nowrap; }}
  .row-explain {{ font-size: 0.8rem; color: var(--ink-soft); margin-top: 0.15rem; max-width: 46ch; }}
  tr.hidden-row {{ display: none; }}

  .tag {{
    display: inline-block; padding: 0.14rem 0.48rem; border-radius: 999px;
    font: 700 0.69rem var(--font-mono); white-space: nowrap;
  }}
  .tag-ok {{ background: var(--badge-ok-bg); color: var(--accent); border: 1px solid var(--accent); }}
  .tag-rej {{ background: var(--badge-rej-bg); color: var(--rust); border: 1px solid var(--rust); }}

  .lessons-grid {{
    display: grid; grid-template-columns: repeat(auto-fit, minmax(230px, 1fr));
    gap: 1rem; margin: 1rem 0 1.4rem;
  }}
  .lesson {{ border-top: 2.5px solid var(--rust); padding-top: 0.55rem; font-size: 0.9rem; }}
  .lesson strong {{ display: block; margin-bottom: 0.22rem; color: var(--ink); }}

  details {{
    margin-top: 1rem; border: 1px solid var(--rule); border-radius: 8px;
    background: var(--surface-alt); padding: 0.75rem 1rem;
  }}
  summary {{ cursor: pointer; font-weight: 600; color: var(--ink); }}
  details[open] summary {{ margin-bottom: 0.65rem; }}

  /* Fullscreen Lightbox */
  #lightbox {{
    display: none; position: fixed; inset: 0; z-index: 9999;
    background: rgba(10, 18, 28, 0.92);
    align-items: center; justify-content: center; flex-direction: column;
    padding: 1.25rem; cursor: zoom-out;
  }}
  #lightbox img {{
    max-width: 96vw; max-height: 85vh; border-radius: 6px; background: #ffffff;
  }}
  #lightbox p {{
    color: #e8eef4; margin-top: 0.7rem; font-size: 0.92rem; text-align: center; max-width: 80ch;
  }}

  footer {{
    margin-top: 2.6rem; padding-top: 1rem; border-top: 1px solid var(--rule);
    font-size: 0.82rem; color: var(--ink-soft);
  }}

  @media (prefers-reduced-motion: reduce) {{
    *, *::before, *::after {{
      animation-duration: 0.001ms !important;
      animation-iteration-count: 1 !important;
      transition-duration: 0.001ms !important;
      scroll-behavior: auto !important;
    }}
  }}
  @media print {{
    :root {{
      --bg: #ffffff; --surface: #ffffff; --surface-alt: #f3f6f9;
      --ink: #000000; --ink-soft: #333333; --rule: #bbbbbb;
    }}
    .topbar, .filters, .sim-toolbar {{ display: none; }}
    .svg-wrap svg {{ min-width: 0; }}
    figure, table, .lesson, .emp-card {{ break-inside: avoid; }}
    h2 {{ break-after: avoid; }}
  }}
</style>
</head>
<body>
<div class="page">
  <nav class="topbar" aria-label="Controles de visualización">
    <span class="brand">bioAI-interpretability · Guía Visual Autoexplicativa (C1–C4)</span>
    <div class="top-actions">
      <button type="button" class="ctrl-btn" id="motionToggle" aria-label="Pausar o reanudar animaciones">Animaciones: Activas</button>
      <button type="button" class="ctrl-btn" id="themeToggle" aria-label="Cambiar tema claro u oscuro">Tema: Auto</button>
    </div>
  </nav>

  <header class="chapter-anim">
    <h1>¿Qué biología entienden realmente las IAs — y dónde están ciegas o hacen trampa?</h1>
    <p class="lead">
      Cuando una mutación humana enferma a un paciente, distintas inteligencias artificiales biológicas pueden dar diagnósticos opuestos porque <mark class="hl-concept">cada familia «lee» un nivel distinto de la vida</mark> (ADN completo, evolución entre especies, cadena de aminoácidos o estructura 3D). En vez de promediar rankings, usamos esos <mark class="hl-key">choques extremos como un bisturí</mark> a lo largo de <mark class="hl-metric">{n_total} experimentos con hipótesis pre-registradas</mark> —hasta abrir el modelo genómico <strong>Evo 2</strong> por dentro e intervenir quirúrgicamente sus circuitos internos.
    </p>

    <div class="ledger-strip" aria-label="Balance global verificado">
      <div>
        <div class="stat-label">Experimentos (C1–C4)</div>
        <div class="stat-val">{n_total}</div>
        <div class="stat-sub">100% datos públicos reales</div>
      </div>
      <div>
        <div class="stat-label">Hipótesis corroboradas</div>
        <div class="stat-val teal">{n_corr}</div>
        <div class="stat-sub">{n_claims_total} hallazgos ({n_claims_causal} causales · {n_claims_corr} correl.)</div>
      </div>
      <div>
        <div class="stat-label">Hipótesis refutadas</div>
        <div class="stat-val rust">{n_rej}</div>
        <div class="stat-sub">publicadas sin maquillar</div>
      </div>
      <div>
        <div class="stat-label">Protocolo inmutable</div>
        <div class="stat-val">v1.0.0</div>
        <div class="stat-sub">SHA-256 <code>{_esc(proto_sha[:10])}…</code></div>
      </div>
    </div>

    <!-- Interactive Animated Multimodal Simulator -->
    <div class="sim-panel">
      <div class="sim-toolbar" role="group" aria-label="Probar escenarios biológicos reales en las 4 familias de IA">
        <span class="sim-label">PRUEBA UN CASO REAL:</span>
        <button type="button" class="ctrl-btn active" data-hero-sc="splice">1. Borde de exón (−1G splicing · cs05)</button>
        <button type="button" class="ctrl-btn" data-hero-sc="gaps">2. Columna con huecos evolutivos (cs08)</button>
        <button type="button" class="ctrl-btn" data-hero-sc="loeuf">3. Variante benigna en gen famoso (cs09/cs19)</button>
        <button type="button" class="ctrl-btn" id="heroAutoBtn">Auto-rotar: Sí</button>
      </div>
      <div class="svg-wrap">{_svg_hero_multimodal()}</div>
    </div>

    <h3>Diccionario visual rápido (para leer todo sin jerga previa)</h3>
    <div class="glossary-grid">
      <div class="g-item">
        <strong>Splicing (corte de intrones: 5' GT y 3' AG)</strong>
        <span>Antes de fabricar una proteína, la célula corta los <em>intrones</em> del ARN y pega los <em>exones</em>. La señal <code>−1G|GT</code> marca el final del exón (donador 5') y <code>AG|</code> marca el inicio del siguiente (aceptor 3').</span>
      </div>
      <div class="g-item">
        <strong>MSA vs. pLM (dos formas de ver proteínas)</strong>
        <span>Un modelo <strong>MSA</strong> (<code>GEMME</code>, <code>EVE</code>) compara la misma posición en cientos de especies. Un <strong>pLM</strong> (<code>ESM-C</code>, <code>ESM-2</code>) lee solo la proteína humana como si fuera un idioma químico.</span>
      </div>
      <div class="g-item">
        <strong>ΔLL medido en «nats» (termómetro de daño)</strong>
        <span>Mide cuánto cae la probabilidad que Evo 2 asigna al ADN mutado frente al sano. <code>ΔLL = −20 nats</code> significa «mutación muy anómala»; un <strong>rescate positivo (+nats)</strong> al operar neuronas significa haber reparado el daño.</span>
      </div>
      <div class="g-item">
        <strong>LOEUF (cuánto tolera fallar un gen)</strong>
        <span>Índice poblacional de gnomAD. Un gen con <code>LOEUF ≤ 0.35</code> es tan vital que casi nadie sano tiene copias rotas; <code>LOEUF ≥ 1.0</code> indica un gen tolerante a variaciones.</span>
      </div>
      <div class="g-item">
        <strong>SAE (microscopio de 32 768 conceptos)</strong>
        <span>En la Capa 26 de Evo 2 7B, cada neurona mezcla muchas ideas. El <em>Sparse Autoencoder</em> de Goodfire la despliega en <code>32 768</code> conceptos casi puros (activando solo 64 a la vez), como «fin de exón» o «codón dañado».</span>
      </div>
      <div class="g-item">
        <strong>Muro de hierro Popperiano</strong>
        <span>Descubrimos patrones en un subconjunto de genes (<em>exploración</em>), congelamos con huella criptográfica qué resultado nos daría por equivocados, y medimos una sola vez en familias de genes nunca vistas (<em>validación</em>).</span>
      </div>
    </div>

    <figure>
      <div class="svg-wrap">{_svg_anchor_arc()}</div>
      <figcaption><strong>Mapa de ruta de las 4 campañas.</strong> Ningún hallazgo se aceptó por simple correlación visual: las 12 hipótesis que fallaron un control nulo se registraron como refutadas y guiaron el experimento siguiente.</figcaption>
    </figure>
  </header>

  <main>
    <!-- CHAPTER 1 -->
    <section class="chapter-anim">
      <h2>1. El misterio de las proteínas flexibles: los modelos evolutivos no fallan por el desorden físico, sino porque se quedan sin especies que comparar</h2>
      <div class="intuition-box">
        <strong>La intuición en una frase:</strong> Creíamos que los modelos evolutivos (<code>GEMME</code>, <code>EVE</code>) fallaban en zonas flexibles de las proteínas porque esas zonas no tienen forma 3D fija; descubrimos que en realidad fallan cuando el alineamiento entre especies tiene <strong>agujeros («huecos»)</strong>, aunque la proteína sea rígida como una roca.
      </div>
      <p>
        En la Campaña 1 (<code>cs03</code>) comparamos mutaciones medidas en laboratorio (<em>ProteinGym</em>) y vimos que, en regiones desordenadas, los modelos de lenguaje proteico superaban claramente a los evolutivos (<mark class="hl-metric">ESM-C − GEMME = {_fmt(cs03['val_cluster_mean_adv_esmc_over_gemme'], 3, True)}</mark>). Pero en la Campaña 2 (<code>cs08</code>) separamos dos factores que solían ir juntos: <mark class="hl-concept">¿la región está físicamente desordenada o simplemente está llena de huecos (<code>-</code>) en el alineamiento MSA?</mark> El esquema inferior muestra el giro completo: <mark class="hl-key">cuando un dominio 3D bien plegado tiene huecos evolutivos, el modelo MSA se desploma igual (+{_fmt(cs08['val_struct_highgap_minus_lowgap_esmc_over_gemme'], 3)} en GEMME; +{_fmt(cs08['val_struct_highgap_minus_lowgap_esmc_over_eve'], 3)} en EVE)</mark>, mientras que <mark class="hl-caution">si la región es desordenada pero el alineamiento está completo, la ventaja desaparece (p = {_fmt(cs08['val_idr_lowgap_minus_struct_lowgap_p'], 3)})</mark>.
      </p>

      <figure>
        <div class="svg-wrap">{_svg_msa_visual_schematic(cs03, cs08)}</div>
        <figcaption><strong>Esquema visual 1 — Desorden físico vs. huecos del alineamiento (<code>cs03</code> → <code>cs08</code>).</strong> El marco pulsante señala la columna mutada: sin homólogos alineados (derecha), <code>GEMME</code> y <code>EVE</code> pierden su base estadística; <code>ESM-C</code> mantiene la predicción leyendo la secuencia humana directa.</figcaption>
      </figure>

      <div class="emp-grid">
        <div class="emp-card">
          <img src="{emp_imgs['c2_gaps']}" alt="Evidencia empírica cs08 mediación por huecos del MSA en ProteinGym" onclick="openLightbox(this.src, 'Campaña 2 (cs08) — Mediación por huecos del MSA en sitios estructurados vs desordenados (validación held-out)')" />
          <div class="emp-cap"><strong>Evidencia empírica real (<code>cs08</code>):</strong> estratificación 2×2 estructura × huecos en clústeres de validación independientes.<br><span class="zoom-hint">⊕ Clic para ampliar a resolución completa</span></div>
        </div>
      </div>
    </section>

    <!-- CHAPTER 2 -->
    <section class="chapter-anim">
      <h2>2. Abriendo Evo 2 por dentro: tres circuitos quirúrgicos separados para el donador 5', el aceptor 3' y el código de aminoácidos</h2>
      <div class="intuition-box">
        <strong>La intuición en una frase:</strong> Algunas mutaciones clínicas parecen cambiar un solo aminoácido sin importancia, pero en realidad rompen la «tijera» genética que corta los intrones; al abrir Evo 2 7B encontramos las 25 neuronas exactas de cada mecanismo y comprobamos que <strong>repararlas restaura la predicción del modelo</strong>.
      </div>
      <p>
        Primero, en 26 636 variantes clínicas humanas de <em>ClinVar</em> (<code>cs05</code>), aislamos los casos donde todos los modelos de proteína decían «benigna» pero Evo 2 acertaba que era patogénica: se concentraron masivamente en el último nucleótido del exón (<mark class="hl-metric">pérdida −1G del donador 5', Odds Ratio = {_fmt(cs05['val_donor1bp_odds_ratio'], 1)}×</mark>). Después, en la Campaña 3 (<code>cs13</code>), conectamos el microscopio SAE de la Capa 26 y descubrimos tres grupos de conceptos que replicaron en genes nunca vistos (<mark class="hl-metric">25/25 en splicing</mark>, <mark class="hl-metric">24/25 en código</mark> y <mark class="hl-metric">25/25 en restricción génica</mark>, con reconstrucción <mark class="hl-metric">R² = {_fmt(cs13['val_sae_r2_ref'], 3)}</mark>).
      </p>
      <p>
        Finalmente, en la Campaña 4 (<code>cs17</code>), dividimos el splicing en <mark class="hl-concept">dos micro-circuitos casi sin solapamiento (Jaccard = 0.020): salida de exón 5' (<code>S_5ss_k25</code>) y entrada de exón 3' (<code>S_3ss_k25</code>)</mark>, frente al circuito de aminoácidos internos (<code>S_coding_k25</code>). Usa los botones del laboratorio inferior para ejecutar cada cirugía real medida en validación: <mark class="hl-key">cada circuito rescata selectivamente su propia lesión biológica (+{_fmt(cs17['val_s5_sc_double_dissoc'], 2)} nats de doble disociación)</mark> y aplasta a cuatro familias de controles nulos.
      </p>

      <!-- Interactive Causal SAE Surgery Lab -->
      <div class="sim-panel" id="saeSim">
        <div class="sim-toolbar" role="group" aria-label="Seleccionar tipo de mutación clínica">
          <span class="sim-label">A. ELIGE LA MUTACIÓN:</span>
          <button type="button" class="ctrl-btn active" data-sae-mut="c5">Donador 5' (−1G|GT)</button>
          <button type="button" class="ctrl-btn" data-sae-mut="c3">Aceptor 3' (AG|exón)</button>
          <button type="button" class="ctrl-btn" data-sae-mut="mp">Missense profundo (&gt;10 pb)</button>
        </div>
        <div class="sim-toolbar" role="group" aria-label="Seleccionar intervención quirúrgica en Capa 26">
          <span class="sim-label">B. OPERA EN CAPA 26:</span>
          <button type="button" class="ctrl-btn active" data-sae-op="s5">Parchear S_5ss_k25</button>
          <button type="button" class="ctrl-btn" data-sae-op="s3">Parchear S_3ss_k25</button>
          <button type="button" class="ctrl-btn" data-sae-op="sc">Parchear S_coding_k25</button>
          <button type="button" class="ctrl-btn" data-sae-op="rand">Control R=20 aleatorio</button>
          <button type="button" class="ctrl-btn" data-sae-op="haar">Control rotación Haar-Q</button>
          <button type="button" class="ctrl-btn" data-sae-op="dir26">Logit Lens L26</button>
        </div>
        <div class="svg-wrap">{_svg_sae_surgery_lab()}</div>
      </div>

      <div class="emp-grid">
        <div class="emp-card">
          <img src="{emp_imgs['c1_splice']}" alt="ClinVar ADN vs proteína en bordes de splicing cs05" onclick="openLightbox(this.src, 'Campaña 1 (cs05) — Enriquecimiento extremo de mutaciones −1G de splicing donde Evo 2 acierta y los modelos proteicos quedan ciegos')" />
          <div class="emp-cap"><strong>1. Señal clínica en ClinVar (<code>cs05</code>):</strong> localización exacta en bordes exón-intrón.<br><span class="zoom-hint">⊕ Clic para ampliar</span></div>
        </div>
        <div class="emp-card">
          <img src="{emp_imgs['c3_sae']}" alt="Mapa monosemántico del SAE Goodfire Capa 26 cs13" onclick="openLightbox(this.src, 'Campaña 3 (cs13) — Calibración en exones GRCh38 reales y replicación 25/25 de circuitos monosemánticos en el SAE Capa 26')" />
          <div class="emp-cap"><strong>2. Microscopio SAE Capa 26 (<code>cs13</code>):</strong> anclas <code>f/25666</code> (fin de exón) y <code>f/1050</code> (inicio).<br><span class="zoom-hint">⊕ Clic para ampliar</span></div>
        </div>
        <div class="emp-card">
          <img src="{emp_imgs['c4_cs17']}" alt="Triple disociación causal 5 prima 3 prima y codificante cs17" onclick="openLightbox(this.src, 'Campaña 4 (cs17) — Matriz causal 5×3, controles R=20/Haar-Q/rw_norm y escalado K=10→25→50 en validación held-out')" />
          <div class="emp-cap"><strong>3. Prueba causal triple (<code>cs17</code>):</strong> rescate selectivo y controles ortogonales.<br><span class="zoom-hint">⊕ Clic para ampliar</span></div>
        </div>
      </div>
    </section>

    <!-- CHAPTER 3 -->
    <section class="chapter-anim">
      <h2>3. Sorpresa arquitectónica en Evo 2 (7B y 1B): una avalancha de 10¹¹× sobrescribe el flujo final y deja «muerta» la última capa de atención</h2>
      <div class="intuition-box">
        <strong>La intuición en una frase:</strong> Descubrimos que tanto Evo 2 7B (32 capas) como Evo 2 1B (25 capas) apagan por completo su última capa de atención durante el entrenamiento: <strong>puedes extirparla entera con error exactamente 0.0000</strong>, porque justo antes una compuerta llamada <code>L30.mixer</code> amplifica la señal cien mil millones de veces y decide la lectura final.
      </div>
      <p>
        Al investigar por qué las últimas capas desbordaban la precisión estándar <code>fp16</code>, la auditoría causal <code>cs16</code> destapó un fenómeno idéntico en ambas escalas del modelo: entre <code>L26</code> y <code>L30</code> de Evo 2 7B, <mark class="hl-concept">las capas Hyena multiplican la norma del vector residual {_fmt(cs16['val_7b_l30_over_l26_norm_ratio'] / 1e11, 2)}×10¹¹ veces</mark> (de <code>1.26×10³</code> a <code>2.40×10¹⁴</code>), mientras que los pesos de <code>L30.mlp</code> y de toda la capa final de 32 cabezas de atención <code>L31</code> quedaron reducidos a <code>≤ 0.0005</code>.
      </p>
      <p>
        Pulsa los tres modos del simulador inferior para ver el efecto exacto sobre las 459 variantes de validación: <mark class="hl-key">podar L30.mlp + L31 en 7B (o L24 + L23.mlp en 1B) produce 0.0000 nats de diferencia máxima</mark> y mantiene idéntico el AUROC ClinVar (<mark class="hl-metric">{_fmt(cs16['val_7b_pruned_clinvar_auroc'], 4)}</mark>). Pero si tocas el verdadero interruptor final (<mark class="hl-caution">omitir L30.mixer), el error salta a {_fmt(cs16['val_7b_skip_l30mixer_mean_abs_dll_err'], 2)} nats y las predicciones se invierten al revés (ρ = {_fmt(cs16['val_7b_skip_l30_spearman_clean'], 3)})</mark>.
      </p>

      <div class="sim-panel" id="cascadeSim">
        <div class="sim-toolbar" role="group" aria-label="Simular ablación de capas finales en Evo 2 7B">
          <span class="sim-label">PRUEBA A EXTIRPAR CAPAS EN VIVO:</span>
          <button type="button" class="ctrl-btn active" data-cas-mode="full">1. Modelo completo (32 capas)</button>
          <button type="button" class="ctrl-btn" data-cas-mode="prune">2. Podar L30.mlp + L31 atención (ahorro gratis)</button>
          <button type="button" class="ctrl-btn" data-cas-mode="break">3. Eliminar L30.mixer (colapso e inversión)</button>
        </div>
        <div class="svg-wrap">{_svg_cascade_simulator(cs16)}</div>
      </div>

      <div class="emp-grid">
        <div class="emp-card">
          <img src="{emp_imgs['c4_cs16']}" alt="Perfil de pesos y cascada de sobrescritura en Evo 2 7B y 1B cs16" onclick="openLightbox(this.src, 'Campaña 4 (cs16) — Perfil bi-escala de pesos (7B y 1B), explosión residual L26→L30 y error causal al omitir capas frente al control aleatorio Hurwitz-estable')" />
          <div class="emp-cap"><strong>Evidencia empírica bi-escala (<code>cs16</code>):</strong> comparación exacta entre Evo 2 7B, Evo 2 1B-Base y el control no entrenado <code>rw1B</code> (que no colapsa).<br><span class="zoom-hint">⊕ Clic para ampliar</span></div>
        </div>
      </div>
    </section>

    <!-- CHAPTER 4 -->
    <section class="chapter-anim">
      <h2>4. Cuando la IA «adivina por la fama del gen»: desconfusión con 8 semillas aleatorias y por qué este atajo está repartido por toda la red</h2>
      <div class="intuition-box">
        <strong>La intuición en una frase:</strong> Si un clasificador clínico sabe que una mutación cae en un gen vital e intolerante a fallos, tiende a llamarla «patogénica» <em>incluso cuando la mutación es inocua</em>; demostramos que Evo 2 codifica esa restricción génica de verdad (más allá de sesgos químicos GC/CpG), pero de forma <strong>distribuida</strong> en lugar de concentrada en unas pocas neuronas.
      </div>
      <p>
        En <code>cs15</code> apareció una señal desconcertante: ¡una red 1B con pesos totalmente aleatorios parecía correlacionar con la intolerancia del gen (<code>−LOEUF</code>)! En <code>cs18</code> resolvimos el enigma generando <mark class="hl-concept">M = 8 redes aleatorias independientes</mark>: por puro azar inicial, una semilla prefiere letras <code>G/C</code> y otra prefiere <code>A/T</code> (sesgo <mark class="hl-metric">|ρ(ΔGC)| hasta {_fmt(cs18['val_rand1b_max_abs_delta_gc_rho'], 3)}</mark>). Mueve el control deslizante inferior de <code>K = 1</code> a <code>K = 8</code> semillas para ver cómo <mark class="hl-key">el falso efecto aleatorio se cancela a {_fmt(cs18['val_rand1b_multiseed_loeuf_rho'], 3, True)} (p = {_fmt(cs18['val_rand1b_multiseed_loeuf_p'], 3)})</mark>, mientras el circuito entrenado <code>S_gene_prior_k25</code> conserva <mark class="hl-metric">{_fmt(cs18['val_sae_gp25_spectrum_r2_lift'], 3, True)} de R² neto (p = {_fmt(cs18['val_sae_gp25_spectrum_perm_p'], 4)})</mark> incluso tras descontar las 12 clases de sustitución <code>A/C/G/T</code> y sitios CpG.
      </p>
      <p>
        Ahora bien, cuando intentamos <em>borrar</em> causalmente ese atajo apagando solo 25 o 50 latentes del SAE (<code>cs19</code>), nuestro propio protocolo Popperiano <mark class="hl-caution">refutó la hipótesis de concentración (DID vs aleatorio = {_fmt(cs19['val_gp25_did_lo_minus_hi_over_rand'], 3, True)} nats, p = {_fmt(cs19['val_gp25_did_lo_minus_hi_over_rand_p'], 3)})</mark>. Una sonda que solo mira el ADN sano sin mutación logra <mark class="hl-metric">AUROC = {_fmt(cs19['val_wt_only_h_ref26_clinvar_auroc'], 3)}</mark> en ClinVar y apenas baja <mark class="hl-metric">{_fmt(cs19['val_wt_only_ablate_gp50_auroc_drop'], 4)}</mark> al quitar 50 latentes: a diferencia del splicing 5', la identidad del gen está repartida holográficamente por todo el vector de 4 096 dimensiones.
      </p>

      <div class="sim-panel" id="seedSim">
        <div class="sim-toolbar">
          <label class="sim-label" for="seedRange">PROMEDIAR K SEMILLAS ALEATORIAS (<span id="seedCountLbl">8</span>/8):</label>
          <input type="range" id="seedRange" min="1" max="8" value="8" style="accent-color: var(--accent); cursor: pointer;" />
          <button type="button" class="ctrl-btn" id="seedPlayBtn">▶ Animar K = 1 → 8</button>
        </div>
        <div class="svg-wrap">{_svg_seed_and_shortcut(cs18, cs19)}</div>
      </div>

      <div class="emp-grid">
        <div class="emp-card">
          <img src="{emp_imgs['c4_cs18']}" alt="Resultados multi-semilla M=8 y espectro mutacional SNV CpG cs18" onclick="openLightbox(this.src, 'Campaña 4 (cs18) — Oscilación de signo en 8 semillas aleatorias Hurwitz-estables, superioridad AUROC de Evo 2 7B (+0.209) y R² incremental sobre espectro mutacional')" />
          <div class="emp-cap"><strong>1. Desconfusión multi-semilla (<code>cs18</code> · CORROBORADA):</strong> colapso del artefacto aleatorio.<br><span class="zoom-hint">⊕ Clic para ampliar</span></div>
        </div>
        <div class="emp-card">
          <img src="{emp_imgs['c4_cs19']}" alt="Asimetría del prior génico y shortcut WT distribuido cs19" onclick="openLightbox(this.src, 'Campaña 4 (cs19 · REFUTADA en DID) — Cancelación simétrica WT/ΔLL (2.79×), atajo WT puro (AUROC 0.727) y caída en el cuadrante adversarial al neutralizar h_ref_26')" />
          <div class="emp-cap"><strong>2. Prior génico distribuido (<code>cs19</code> · REFUTADA):</strong> por qué quitar 50 latentes no basta.<br><span class="zoom-hint">⊕ Clic para ampliar</span></div>
        </div>
      </div>
    </section>

    <!-- CHAPTER 5: LESSONS FROM FALSIFICATIONS + FULL 19-CASE LEDGER -->
    <section class="chapter-anim">
      <h2>5. Por qué las 12 hipótesis refutadas valen tanto como las 7 corroboradas — y mapa completo (<code>cs01</code>–<code>cs19</code>)</h2>
      <div class="caution-box">
        <strong>Honestidad científica contra el sesgo de confirmación:</strong> En interpretabilidad de IA es muy fácil contar historias convincentes si solo enseñas lo que funcionó. Aquí cada vez que un efecto no superó a la composición básica de nucleótidos/aminoácidos o a un control aleatorio, <strong>se declaró refutado automáticamente</strong> (<code>claims: []</code>) y nos obligó a encontrar el mecanismo verdadero.
      </div>

      <div class="lessons-grid">
        <div class="lesson">
          <strong>1. Estructura 3D y tipo de experimento (<code>cs01, cs02, cs04, cs07, cs11</code>)</strong>
          Los modelos 3D sin cofactor no fallan de forma universal en residuos polares enterrados ni en anillos alostéricos de 8–20 Å. Su ventaja o desventaja depende de qué mide el laboratorio: los modelos 3D brillan si el ensayo mide <em>estabilidad física</em> y pierden frente a evolución si mide <em>actividad catalítica</em>.
        </div>
        <div class="lesson">
          <strong>2. Más allá del borde de 10 pares de bases (<code>cs06, cs10, cs15</code>)</strong>
          Refutar que el borde ≤10 pb explicara más de la mitad de las victorias de ADN (<code>cs06</code>: 36.4%) nos llevó a descubrir la fuerte asimetría interna entre donadores crípticos 5' y aceptores 3' (<code>cs15</code>: +5.72 nats de daño en Evo 2 7B).
        </div>
        <div class="lesson">
          <strong>3. Por qué hizo falta el SAE disperso (<code>cs12 → cs13</code>)</strong>
          Una regresión lineal densa en Capa 26 (<code>cs12</code>) quedó empatada con el contenido GC/CpG (−0.003 R²). Descomponer esa misma capa con el SAE disperso (<code>cs13</code>) desbloqueó +0.105 de R² limpio sobre la composición.
        </div>
        <div class="lesson">
          <strong>4. De un control roto al hallazgo de la cascada (<code>cs14 → cs16/cs17</code>)</strong>
          El fallo del control aleatorio downstream en <code>cs14</code> fue la pista clave que destapó la cascada de amplificación <code>10¹¹×</code> de <code>L28–L30</code> (<code>cs16</code>) y nos permitió diseñar los controles ortogonales exactos Haar-Q de <code>cs17</code>.
        </div>
      </div>

      <div class="filters" role="group" aria-label="Filtrar los 19 casos de estudio">
        <button type="button" class="filter-btn active" data-filter="all">Todos ({n_total})</button>
        <button type="button" class="filter-btn" data-filter="CORROBORADA">Corroboradas ({n_corr})</button>
        <button type="button" class="filter-btn" data-filter="REFUTADA">Refutadas ({n_rej})</button>
        <button type="button" class="filter-btn" data-filter="causal">Causales (5)</button>
        <button type="button" class="filter-btn" data-filter="C1">Campaña 1</button>
        <button type="button" class="filter-btn" data-filter="C2">Campaña 2</button>
        <button type="button" class="filter-btn" data-filter="C3">Campaña 3</button>
        <button type="button" class="filter-btn" data-filter="C4">Campaña 4</button>
      </div>

      <div class="table-wrap">
        <table id="ledgerTable">
          <thead>
            <tr>
              <th>Caso</th><th>Camp.</th><th>Qué pusimos a prueba y qué ocurrió (en claro)</th><th>Veredicto</th>
              <th class="num">Criterios</th><th class="num">Claims</th><th>Métrica principal</th>
            </tr>
          </thead>
          <tbody>{''.join(ledger_rows)}</tbody>
        </table>
      </div>
    </section>

    <!-- CHAPTER 6 -->
    <section class="chapter-anim">
      <h2>6. Garantías de reproducibilidad y próximos pasos</h2>
      <details>
        <summary>Ver detalles técnicos de verificación, fuentes de datos y comandos para reproducir todo desde cero</summary>
        <ul>
          <li><strong>Protocolo científico sellado:</strong> <code>protocol/PROTOCOL.md</code> (v1.0.0) verificado mediante hash SHA-256 <code>{_esc(proto_sha[:24])}…</code> antes de certificar cualquier resultado.</li>
          <li><strong>Bases de datos públicas reales (cero datos sintéticos como evidencia):</strong> ensayos DMS de <em>ProteinGym v1.3</em>, variantes clínicas humanas <em>ClinVar GRCh38</em>, restricción poblacional <em>gnomAD v4.1</em>, anotación exónica <em>GENCODE v46</em>, genoma humano de referencia <em>UCSC hg38.2bit</em> (100.0000% verificado en 34 636 variantes), pesos abiertos <code>Evo2-1B-Base</code> y <code>evo2_7b_262k</code> (Arc Institute) y el autoencodificador disperso <code>Goodfire/Evo-2-Layer-26-Mixed</code>.</li>
          <li><strong>Re-ejecución determinista en CPU:</strong> los 19 estudios pasan <code>.venv/bin/bioai-interp verify-case case_studies/&lt;id&gt; --rerun</code> con tolerancia numérica <code>1e-6</code>, además de <code>pytest</code> (30/30 tests) y <code>ruff</code> sin advertencias.</li>
          <li><strong>Guiones maestros por campaña:</strong> <code>scripts/campaign01/reproduce_campaign.sh</code>, <code>scripts/campaign02/reproduce_campaign02.sh</code>, <code>scripts/campaign03/reproduce_campaign03.sh</code> y <code>scripts/campaign04/reproduce_campaign04.sh</code>.</li>
        </ul>
      </details>

      <h3>Siguientes preguntas científicas abiertas</h3>
      <ul>
        <li><strong>Mapear la última atención verdaderamente activa (<code>L24</code> en 7B y <code>L17</code> en 1B):</strong> sabiendo por <code>cs16</code> que <code>L31</code> y <code>L24(1B)</code> son capas vestigiales, podemos intervenir cabeza por cabeza en <code>L24(7B)</code> para ver cómo viaja la señal entre el donador 5' y el aceptor 3' a través del intrón.</li>
        <li><strong>Clasificadores clínicos sin sesgo de «fama del gen»:</strong> entrenar lecturas diagnósticas sobre cambios locales (<code>dh</code> / circuitos SAE locales) neutralizando <code>h_ref_26</code> para evitar falsas alarmas en genes muy restringidos.</li>
      </ul>
    </section>
  </main>

  <footer>
    Guía visual 100% offline generada de forma determinista por <code>scripts/build_research_explainer_html.py</code> a partir de los artefactos verificados de <code>bioAI-interpretability</code>.
  </footer>
</div>

<!-- Lightbox modal for full-res empirical figures -->
<div id="lightbox" onclick="this.style.display='none'">
  <img id="lbImg" src="" alt="" />
  <p id="lbCap"></p>
</div>

<script>
function openLightbox(src, cap) {{
  var lb = document.getElementById('lightbox');
  document.getElementById('lbImg').src = src;
  document.getElementById('lbCap').textContent = cap;
  lb.style.display = 'flex';
}}
document.addEventListener('keydown', function (e) {{
  if (e.key === 'Escape') document.getElementById('lightbox').style.display = 'none';
}});

(function () {{
  var root = document.documentElement;

  /* 1. Theme toggle */
  var themeBtn = document.getElementById('themeToggle');
  var modes = ['auto', 'light', 'dark'];
  var modeLabels = {{ auto: 'Tema: Auto', light: 'Tema: Claro', dark: 'Tema: Oscuro' }};
  var curTheme = 0;
  themeBtn.addEventListener('click', function () {{
    curTheme = (curTheme + 1) % modes.length;
    var m = modes[curTheme];
    if (m === 'auto') root.removeAttribute('data-theme');
    else root.setAttribute('data-theme', m);
    themeBtn.textContent = modeLabels[m];
  }});

  /* 2. Global animation pause/resume toggle */
  var motionBtn = document.getElementById('motionToggle');
  var paused = false;
  motionBtn.addEventListener('click', function () {{
    paused = !paused;
    if (paused) {{
      root.setAttribute('data-motion', 'paused');
      motionBtn.textContent = 'Animaciones: Pausadas';
    }} else {{
      root.removeAttribute('data-motion');
      motionBtn.textContent = 'Animaciones: Activas';
    }}
  }});

  /* 3. Hero Multimodal 3-Scenario Interactive + Auto-Cycle */
  var heroScenarios = {{
    splice: {{
      cx: 175, cy: 70,
      caption: 'Escenario 1: Mutación −1G en borde de exón — rompe el corte del intrón (Evo 2 acierta 18.2×), aunque el aminoácido aislado parecía benigno.',
      cards: {{
        Dna: ['var(--badge-ok-bg)', 'var(--accent)', '2.2', 'var(--accent)', '#ffffff', 'DETECTA SPLICING (18.2×)'],
        Msa: ['var(--surface)', 'var(--rule-strong)', '1.4', 'var(--surface-alt)', 'var(--ink-soft)', 'CIEGO A INTRONES'],
        Plm: ['var(--surface)', 'var(--rule-strong)', '1.4', 'var(--surface-alt)', 'var(--ink-soft)', 'CIEGO A INTRONES'],
        '3d': ['var(--surface)', 'var(--rule-strong)', '1.4', 'var(--surface-alt)', 'var(--ink-soft)', 'VE CAMBIO SUPERFICIAL']
      }}
    }},
    gaps: {{
      cx: 705, cy: 70,
      caption: 'Escenario 2: Mutación en columna con huecos evolutivos (cs08) — GEMME/EVE pierden cobertura y fallan; ESM-C rescata la precisión (+0.132 / +0.183).',
      cards: {{
        Dna: ['var(--surface)', 'var(--rule-strong)', '1.4', 'var(--surface-alt)', 'var(--ink-soft)', 'SEÑAL MODERADA'],
        Msa: ['var(--badge-rej-bg)', 'var(--rust)', '2.2', 'var(--rust)', '#ffffff', 'COLAPSA POR HUECOS (−)'],
        Plm: ['var(--badge-ok-bg)', 'var(--accent)', '2.2', 'var(--accent)', '#ffffff', 'RESCATA (+0.132 / +0.183)'],
        '3d': ['var(--surface)', 'var(--rule-strong)', '1.4', 'var(--surface-alt)', 'var(--ink-soft)', 'SOLO VE ESTABILIDAD']
      }}
    }},
    loeuf: {{
      cx: 442, cy: 70,
      caption: 'Escenario 3: Variante BENIGNA en gen muy intolerante (LOEUF≤0.35) — sondas con contexto WT (h_ref_26) dan falsa alarma por la fama del gen (AUROC 0.727 sin mutación).',
      cards: {{
        Dna: ['var(--badge-rej-bg)', 'var(--rust)', '2.2', 'var(--rust)', '#ffffff', 'ATAJO POR FAMA DEL GEN'],
        Msa: ['var(--badge-ok-bg)', 'var(--accent)', '1.8', 'var(--accent)', '#ffffff', 'SIN SESGO DE GEN (BENIGNA)'],
        Plm: ['var(--badge-ok-bg)', 'var(--accent)', '1.8', 'var(--accent)', '#ffffff', 'EVALÚA CAMBIO LOCAL'],
        '3d': ['var(--badge-ok-bg)', 'var(--accent)', '1.8', 'var(--accent)', '#ffffff', 'ESTRUCTURA ESTABLE']
      }}
    }}
  }};

  var heroBtns = document.querySelectorAll('[data-hero-sc]');
  var heroKeys = ['splice', 'gaps', 'loeuf'];
  var heroIdx = 0;
  var heroAuto = true;

  function applyHeroScenario(key) {{
    var sc = heroScenarios[key];
    heroBtns.forEach(function (b) {{
      b.classList.toggle('active', b.getAttribute('data-hero-sc') === key);
    }});
    document.getElementById('heroMutRing').setAttribute('cx', sc.cx);
    document.getElementById('heroMutDot').setAttribute('cx', sc.cx);
    document.getElementById('heroSvgCaption').textContent = sc.caption;
    ['Dna', 'Msa', 'Plm', '3d'].forEach(function (k) {{
      var cfg = sc.cards[k];
      var r = document.getElementById('famRect' + k);
      var b = document.getElementById('famBadge' + k);
      var t = document.getElementById('famStatus' + k);
      r.setAttribute('fill', cfg[0]);
      r.setAttribute('stroke', cfg[1]);
      r.setAttribute('stroke-width', cfg[2]);
      b.setAttribute('fill', cfg[3]);
      t.setAttribute('fill', cfg[4]);
      t.textContent = cfg[5];
    }});
  }}

  heroBtns.forEach(function (btn) {{
    btn.addEventListener('click', function () {{
      heroAuto = false;
      document.getElementById('heroAutoBtn').textContent = 'Auto-rotar: No';
      var k = btn.getAttribute('data-hero-sc');
      heroIdx = heroKeys.indexOf(k);
      applyHeroScenario(k);
    }});
  }});

  var heroAutoBtn = document.getElementById('heroAutoBtn');
  heroAutoBtn.addEventListener('click', function () {{
    heroAuto = !heroAuto;
    heroAutoBtn.textContent = heroAuto ? 'Auto-rotar: Sí' : 'Auto-rotar: No';
  }});

  setInterval(function () {{
    if (!heroAuto || paused) return;
    heroIdx = (heroIdx + 1) % heroKeys.length;
    applyHeroScenario(heroKeys[heroIdx]);
  }}, 4600);

  /* 4. Interactive Layer-26 SAE Causal Surgery Lab (cs17) */
  var saeData = {json.dumps(sae_sim_data, ensure_ascii=False)};
  var curMut = 'c5';
  var curOp = 's5';
  var mutBtns = document.querySelectorAll('[data-sae-mut]');
  var opBtns = document.querySelectorAll('[data-sae-op]');

  function updateSaeLab() {{
    mutBtns.forEach(function (b) {{ b.classList.toggle('active', b.getAttribute('data-sae-mut') === curMut); }});
    opBtns.forEach(function (b) {{ b.classList.toggle('active', b.getAttribute('data-sae-op') === curOp); }});

    var locusMap = {{ c3: ['simLocus3ss', 81], c5: ['simLocus5ss', 155], mp: ['simLocusMp', 229] }};
    ['c3', 'c5', 'mp'].forEach(function (m) {{
      var el = document.getElementById(locusMap[m][0]);
      var on = (m === curMut);
      el.setAttribute('fill', on ? 'var(--badge-rej-bg)' : 'var(--surface)');
      el.setAttribute('stroke', on ? 'var(--rust)' : 'var(--rule-strong)');
      el.setAttribute('stroke-width', on ? '2.2' : '1.4');
    }});
    document.getElementById('simWireIn').setAttribute('y1', locusMap[curMut][1]);

    var modMap = {{
      s3: ['simModS3', 'simTxtS3', 'Circuito S_3ss_k25', 82],
      s5: ['simModS5', 'simTxtS5', 'Circuito S_5ss_k25', 144],
      sc: ['simModSc', 'simTxtSc', 'Circuito S_coding_k25', 206]
    }};
    ['s3', 's5', 'sc'].forEach(function (o) {{
      var el = document.getElementById(modMap[o][0]);
      var tx = document.getElementById(modMap[o][1]);
      var on = (o === curOp);
      el.setAttribute('fill', on ? 'var(--badge-ok-bg)' : 'var(--surface-alt)');
      el.setAttribute('stroke', on ? 'var(--accent)' : 'var(--rule-strong)');
      el.setAttribute('stroke-width', on ? '2.2' : '1.0');
      tx.setAttribute('fill', on ? 'var(--accent)' : 'var(--ink)');
      tx.textContent = modMap[o][2] + (on ? ' (ACTIVO)' : '');
    }});
    var ctrlNotes = {{
      s5: 'Parche quirúrgico: restaura solo S_5ss_k25 (25/32 768 latentes)',
      s3: 'Parche quirúrgico: restaura solo S_3ss_k25 (25/32 768 latentes)',
      sc: 'Parche quirúrgico: restaura solo S_coding_k25 (25/32 768 latentes)',
      rand: 'Control nulo: parchea R=20 subconjuntos SAE aleatorios de igual norma',
      haar: 'Control nulo: rotación ortogonal Haar-Q conservando norma exacta',
      dir26: 'Ablación downstream: lee Logit Lens en L26 sin pasar por L27–L30'
    }};
    document.getElementById('simCtrlNote').textContent = ctrlNotes[curOp];
    var yOut = modMap[curOp] ? modMap[curOp][3] : 155;
    document.getElementById('simWireIn').setAttribute('y2', yOut);
    document.getElementById('simWireOut').setAttribute('y1', yOut);

    var entry = saeData[curMut][curOp];
    var val = entry[0];
    var signStr = (val >= 0 ? '+' : '') + val.toFixed(3) + ' nats';
    var big = document.getElementById('simRescueBig');
    big.textContent = signStr;
    big.setAttribute('fill', val >= 0.45 ? 'var(--accent)' : (val < 0 ? 'var(--rust)' : 'var(--ink-soft)'));

    /* Meter zero at x=696; max +3.2 maps to width 168 */
    var fill = document.getElementById('simMeterFill');
    var px = Math.min(168, Math.max(3, Math.abs(val) * 52));
    if (val >= 0) {{
      fill.setAttribute('x', 696);
      fill.setAttribute('width', px);
      fill.setAttribute('fill', val >= 0.45 ? 'var(--accent)' : 'var(--cobalt)');
    }} else {{
      fill.setAttribute('x', Math.max(654, 696 - px));
      fill.setAttribute('width', px);
      fill.setAttribute('fill', 'var(--rust)');
    }}

    document.getElementById('simExplainLine1').textContent = entry[1];
    var msg = entry[2];
    if (msg.length > 52) {{
      var cut = msg.lastIndexOf(' ', 52);
      document.getElementById('simExplainLine2').textContent = msg.slice(0, cut);
      document.getElementById('simExplainLine3').textContent = msg.slice(cut + 1);
    }} else {{
      document.getElementById('simExplainLine2').textContent = msg;
      document.getElementById('simExplainLine3').textContent = '';
    }}
  }}

  mutBtns.forEach(function (b) {{
    b.addEventListener('click', function () {{
      curMut = b.getAttribute('data-sae-mut');
      /* Auto-select matching circuit when clicking a mutation so user immediately sees rescue, or let them change op freely */
      updateSaeLab();
    }});
  }});
  opBtns.forEach(function (b) {{
    b.addEventListener('click', function () {{
      curOp = b.getAttribute('data-sae-op');
      updateSaeLab();
    }});
  }});

  /* 5. Layer-26..31 Overwrite Cascade & Pruning Simulator (cs16) */
  var casBtns = document.querySelectorAll('[data-cas-mode]');
  casBtns.forEach(function (btn) {{
    btn.addEventListener('click', function () {{
      var mode = btn.getAttribute('data-cas-mode');
      casBtns.forEach(function (b) {{ b.classList.toggle('active', b === btn); }});
      var l30 = document.getElementById('casL30Box');
      var dead = document.getElementById('casDeadGroup');
      var arc = document.getElementById('casBypassArc');
      var tail = document.getElementById('casTailNormal');
      var outBox = document.getElementById('casOutBox');
      var outErr = document.getElementById('casOutErr');
      var outAuc = document.getElementById('casOutAuc');
      var outTag = document.getElementById('casOutTag');
      var st = document.getElementById('casStatusText');

      if (mode === 'full') {{
        l30.setAttribute('opacity', '1');
        l30.setAttribute('stroke', 'var(--accent)');
        dead.setAttribute('opacity', '1');
        tail.setAttribute('opacity', '1');
        arc.setAttribute('opacity', '0');
        outBox.setAttribute('fill', 'var(--badge-ok-bg)');
        outBox.setAttribute('stroke', 'var(--accent)');
        outErr.textContent = 'err = 0.0000';
        outErr.setAttribute('fill', 'var(--accent)');
        outAuc.textContent = 'AUROC {cs16["val_7b_clean_clinvar_auroc"]:.4f}';
        outTag.textContent = 'INTACTO';
        outTag.setAttribute('fill', 'var(--accent)');
        st.textContent = 'Modo 1: Modelo completo (32 capas) — L30.mixer domina el flujo (2.40×10¹⁴) y L31 no altera un solo decimal.';
      }} else if (mode === 'prune') {{
        l30.setAttribute('opacity', '1');
        l30.setAttribute('stroke', 'var(--accent)');
        dead.setAttribute('opacity', '0.28');
        tail.setAttribute('opacity', '0.15');
        arc.setAttribute('opacity', '1');
        outBox.setAttribute('fill', 'var(--badge-ok-bg)');
        outBox.setAttribute('stroke', 'var(--accent)');
        outErr.textContent = 'max = 0.0000';
        outErr.setAttribute('fill', 'var(--accent)');
        outAuc.textContent = 'AUROC {cs16["val_7b_pruned_clinvar_auroc"]:.4f}';
        outTag.textContent = 'PODA EXACTA';
        outTag.setAttribute('fill', 'var(--accent)');
        st.textContent = 'Modo 2: Poda terminal (−L30.mlp −L31) — ahorra toda la última capa de atención con 0.0000 nats de error en las 459 variantes.';
      }} else {{
        l30.setAttribute('opacity', '0.25');
        l30.setAttribute('stroke', 'var(--rust)');
        dead.setAttribute('opacity', '1');
        tail.setAttribute('opacity', '1');
        arc.setAttribute('opacity', '0');
        outBox.setAttribute('fill', 'var(--badge-rej-bg)');
        outBox.setAttribute('stroke', 'var(--rust)');
        outErr.textContent = 'err = {cs16["val_7b_skip_l30mixer_mean_abs_dll_err"]:.2f}';
        outErr.setAttribute('fill', 'var(--rust)');
        outAuc.textContent = 'AUROC {cs16["val_7b_skip_l30mixer_clinvar_auroc"]:.4f}';
        outTag.textContent = 'SEÑAL INVERTIDA';
        outTag.setAttribute('fill', 'var(--rust)');
        st.textContent = 'Modo 3: Sin L30.mixer — el modelo colapsa (error medio 22.15 nats) e invierte el signo de ΔLL (ρ = {cs16["val_7b_skip_l30_spearman_clean"]:+.3f}).';
      }}
    }});
  }});

  /* 6. M=1..8 Random-Seed Cancellation Player (cs18) */
  var seedArr = {seed_list_json};
  var seedRange = document.getElementById('seedRange');
  var seedCountLbl = document.getElementById('seedCountLbl');
  var seedCols = document.querySelectorAll('.seed-col');
  var seedMeanLine = document.getElementById('seedMeanLine');
  var seedSubText = document.getElementById('seedSubText');
  var seedTimer = null;

  function updateSeedView(k) {{
    seedRange.value = k;
    seedCountLbl.textContent = k;
    var sumLo = 0;
    seedCols.forEach(function (g, idx) {{
      var active = idx < k;
      g.setAttribute('opacity', active ? '1.0' : '0.18');
      if (active) sumLo += seedArr[idx].lo;
    }});
    var meanLo = (k === 8) ? {cs18['val_rand1b_multiseed_loeuf_rho']:.6f} : (sumLo / k);
    var yLine = 154.0 - meanLo * 105.0;
    seedMeanLine.setAttribute('y1', yLine.toFixed(1));
    seedMeanLine.setAttribute('y2', yLine.toFixed(1));
    var sign = meanLo >= 0 ? '+' : '';
    if (k === 1) {{
      seedSubText.textContent = 'Con K = 1 sola semilla aleatoria → ρ(−LOEUF) = ' + sign + meanLo.toFixed(3) + ' (¡parece señal real por puro sesgo ΔGC!)';
    }} else if (k < 8) {{
      seedSubText.textContent = 'Promediando K = ' + k + ' semillas aleatorias → ρ_media(−LOEUF) = ' + sign + meanLo.toFixed(3) + ' (los signos opuestos empiezan a anularse)';
    }} else {{
      seedSubText.textContent = 'Promediando las K = 8 semillas → ρ_ensamble(−LOEUF) = {cs18["val_rand1b_multiseed_loeuf_rho"]:+.3f} (nulo, p=0.301; el espejismo desaparece)';
    }}
  }}

  seedRange.addEventListener('input', function () {{
    if (seedTimer) {{ clearInterval(seedTimer); seedTimer = null; }}
    updateSeedView(parseInt(seedRange.value, 10));
  }});

  document.getElementById('seedPlayBtn').addEventListener('click', function () {{
    if (seedTimer) {{ clearInterval(seedTimer); seedTimer = null; }}
    var k = 1;
    updateSeedView(1);
    seedTimer = setInterval(function () {{
      k += 1;
      if (k > 8) {{
        clearInterval(seedTimer);
        seedTimer = null;
        return;
      }}
      updateSeedView(k);
    }}, 700);
  }});

  /* 7. Filterable 19-case Popperian ledger */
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
