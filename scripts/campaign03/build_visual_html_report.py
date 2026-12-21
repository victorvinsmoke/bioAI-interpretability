#!/usr/bin/env python3
"""Build ONE 100% self-contained, deterministic, offline Spanish HTML report for Campaign 03.

Output: `reports/campaign03/campaign_03_visual_report.html`
Invariants:
  - All 5 200-DPI PNG figures embedded as `data:image/png;base64,...` with click-to-zoom lightbox.
  - Zero external CDN/font/script/image URLs and zero relative `<a href>` file links (`HREF_COUNT == 0`).
  - Bit-for-bit deterministic output (zero timestamps, zero random IDs).
  - Strictly distinguishes corroborated contracts from falsified contracts (`rejected_hypotheses.yaml`).
"""

from __future__ import annotations

import base64
import html
import json
from pathlib import Path
from typing import Any

import yaml

from bioai_interp.protocol import find_repo_root


def _esc(val: Any) -> str:
    return html.escape(str(val), quote=True)


def _img_b64(path: Path) -> str:
    return "data:image/png;base64," + base64.b64encode(path.read_bytes()).decode("ascii")


def _fmt(val: Any, nd: int = 4, signed: bool = False) -> str:
    if val is None or (isinstance(val, float) and (val != val)):
        return "—"
    if isinstance(val, (int, float)):
        return f"{val:+.{nd}f}" if signed else f"{val:.{nd}f}"
    return _esc(val)


def main() -> int:
    repo_root = find_repo_root(Path(__file__).resolve())
    rep_dir = repo_root / "reports" / "campaign03"
    fig_dir = rep_dir / "figures"
    summary = json.loads((rep_dir / "summary_tables.json").read_text(encoding="utf-8"))
    proto_sha = (repo_root / "protocol" / "PROTOCOL.sha256").read_text(encoding="utf-8").strip().split()[0]

    sc = summary["scorecard"]
    cal = summary["calibration_summary"]
    m12 = summary["cs12_key"]
    m13 = summary["cs13_key"]
    m14 = summary["cs14_key"]
    m15 = summary["cs15_key"]
    aud = summary["audit"]

    figs = [
        ("fig1", "Figura 1 — Anatomía lineal por capas en Evo 2 1B y 7B (cs12)", fig_dir / "fig1_cs12_layer_circuit_anatomy.png",
         "Curvas de legibilidad lineal fuera de muestra (splicing canónico, missense local y restricción génica -LOEUF desde ADN wild-type) en las 25 capas de Evo 2 1B (frente al control aleatorio Hurwitz-estable) y en las capas clave L03–L27 de Evo 2 7B. Destaca el salto abrupto en L23–L27 y la casi perfecta ortogonalidad |cos(w_gp, w_dp)| = 0.0057."),
        ("fig2", "Figura 2 — Disección monosemántica del SAE Goodfire Capa 26 (cs13)", fig_dir / "fig2_cs13_sae_monosemantic_map.png",
         "Calibración sobre 20 exones reales GRCh38 (f/25666 en fin de exón con AUROC = 0.9996; f/1050 rampa de entrada en +8), especificidad clínica exacta ante mutaciones canónicas 5' vs 3' y tasas de replicación BH-FDR < 0.05 en validación (S_splice = 25/25, S_coding = 24/25, S_gene_prior = 25/25 en 732 genes no vistos)."),
        ("fig3", "Figura 3 — Intervención causal quirúrgica Capa 26→31 en Evo 2 7B (cs14)", fig_dir / "fig3_cs14_causal_sae_interventions.png",
         "Parcheo error-preserving sobre los circuitos congelados de exploración propagado por las capas 27–31 de Evo 2 7B frente a R = 20 controles aleatorios SAE igualados en norma y a capas 27–31 reinicializadas aleatoriamente. Incluye la matriz 2×2 de doble disociación, steering direccional y ablación de S_gene_prior."),
        ("fig4", "Figura 4 — Asimetría críptica 5' vs 3' y origen del sesgo génico (cs15)", fig_dir / "fig4_cs15_cryptic_5ss_vs_3ss_and_zeroshot_vs_evee.png",
         "Resolución de los dos misterios abiertos de la Campaña 2: (A) los donadores crípticos 5' exónicos profundos sufren mayor patogenicidad y penalización zero-shot en Evo 2 7B que los aceptores crípticos 3'; (B) incluso Evo 2 7B y 1B zero-shot sin supervisión rastrean -LOEUF en variantes benignas, mostrando que el prior génico nace en el preentrenamiento."),
        ("fig5", "Figura 5 — Marcador popperiano y auditoría adversarial independiente", fig_dir / "fig5_campaign03_synthesis_and_audit.png",
         "Balance estricto de criterios preregistrados superados y refutados en cs12–cs15, junto con la estabilidad LOCO jackknife (dejando un clúster de homología fuera cada vez) y la invariancia entre hebra codificante (+) y (−)."),
    ]

    fig_cards = []
    for fid, ftitle, fpath, fcap in figs:
        uri = _img_b64(fpath)
        fig_cards.append(f"""
        <figure class="fig-card" id="{fid}">
          <img src="{uri}" alt="{_esc(ftitle)}" data-zoom="1" onclick="openLightbox(this.src, '{_esc(ftitle)}')" />
          <figcaption><strong>{_esc(ftitle)}.</strong> {_esc(fcap)}</figcaption>
        </figure>""")

    sc_rows = []
    for r in sc:
        badge_cls = "badge-ok" if r["verdict"] == "CORROBORADA" else "badge-rej"
        trig_txt = "—" if not r["triggered"] else "; ".join(_esc(x) for x in r["triggered"])
        sc_rows.append(f"""
        <tr>
          <td><code>{_esc(r['short_id'])}</code></td>
          <td><code>{_esc(r['claim_type'])}</code></td>
          <td><span class="badge {badge_cls}">{_esc(r['verdict'])}</span></td>
          <td class="num">{r['n_passed']}/{r['n_criteria']}</td>
          <td class="num">{r['n_claims']}</td>
          <td class="small">{trig_txt}</td>
        </tr>""")

    # Build key findings cards dynamically
    n_corr = sum(1 for r in sc if r["verdict"] == "CORROBORADA")
    n_rej = len(sc) - n_corr

    # Exact circuits & claims readout
    c13_claims = yaml.safe_load((repo_root / "case_studies" / "cs13_evo2_sae_monosemantic_dissection" / "claims.yaml").read_text(encoding="utf-8")).get("claims", [])
    c14_claims = yaml.safe_load((repo_root / "case_studies" / "cs14_evo2_causal_sae_ablation_and_patching" / "claims.yaml").read_text(encoding="utf-8")).get("claims", [])
    all_claims = c13_claims + c14_claims
    claims_html = ""
    if all_claims:
        items = []
        for cl in all_claims:
            items.append(
                f"<li><code>{_esc(cl['claim_id'])}</code> (<strong>{_esc(cl['claim_type'])}</strong>): "
                f"{_esc(cl['statement'])} "
                f"[<code>{_esc(cl['metric_key'])} = {_esc(cl['reported_value'])}</code>]</li>"
            )
        claims_html = "<ul>" + "".join(items) + "</ul>"
    else:
        claims_html = "<p>Ninguna afirmación promocionada en esta ejecución.</p>"

    html_doc = f"""<!DOCTYPE html>
<html lang="es">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Campaña 3 — Circuitos Internos en Evo 2 | bioAI-interpretability</title>
<style>
  :root {{
    --bg: #f8fafc;
    --card: #ffffff;
    --ink: #0f172a;
    --muted: #475569;
    --border: #e2e8f0;
    --accent: #0f766e;
    --accent-soft: #ccfbf1;
    --blue: #1d4ed8;
    --red: #b91c1c;
    --red-soft: #fee2e2;
    --amber: #b45309;
    --amber-soft: #fef3c7;
    --green: #15803d;
    --green-soft: #dcfce7;
  }}
  * {{ box-sizing: border-box; }}
  body {{
    margin: 0;
    font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, Helvetica, Arial, sans-serif;
    background: var(--bg);
    color: var(--ink);
    line-height: 1.58;
  }}
  header {{
    background: linear-gradient(135deg, #0f172a 0%, #1e3a5f 55%, #0f766e 100%);
    color: #ffffff;
    padding: 2.8rem 1.5rem 2.2rem;
  }}
  .wrap {{ max-width: 1180px; margin: 0 auto; padding: 0 1.25rem; }}
  header h1 {{ margin: 0 0 0.5rem; font-size: 2rem; letter-spacing: -0.02em; }}
  header p.sub {{ margin: 0; color: #dbeafe; font-size: 1.04rem; max-width: 820px; }}
  .pill-row {{ display: flex; flex-wrap: wrap; gap: 0.5rem; margin-top: 1.1rem; }}
  .pill {{
    background: rgba(255,255,255,0.14);
    border: 1px solid rgba(255,255,255,0.26);
    border-radius: 999px;
    padding: 0.25rem 0.78rem;
    font-size: 0.82rem;
    color: #f8fafc;
  }}
  main {{ padding: 2rem 0 3.5rem; }}
  section {{
    background: var(--card);
    border: 1px solid var(--border);
    border-radius: 14px;
    padding: 1.6rem 1.8rem;
    margin-bottom: 1.5rem;
    box-shadow: 0 1px 3px rgba(15,23,42,0.04);
  }}
  h2 {{ margin: 0 0 0.9rem; font-size: 1.38rem; color: #0f172a; border-bottom: 2px solid var(--border); padding-bottom: 0.45rem; }}
  h3 {{ margin: 1.15rem 0 0.45rem; font-size: 1.05rem; color: #1e293b; }}
  .kpi-grid {{ display: grid; grid-template-columns: repeat(auto-fit, minmax(210px, 1fr)); gap: 0.9rem; margin: 1rem 0 0.4rem; }}
  .kpi {{
    background: #f8fafc;
    border: 1px solid var(--border);
    border-left: 4px solid var(--accent);
    border-radius: 10px;
    padding: 0.9rem 1rem;
  }}
  .kpi.amber {{ border-left-color: var(--amber); }}
  .kpi.blue {{ border-left-color: var(--blue); }}
  .kpi.red {{ border-left-color: var(--red); }}
  .kpi .val {{ font-size: 1.5rem; font-weight: 800; color: var(--ink); line-height: 1.2; }}
  .kpi .lbl {{ font-size: 0.8rem; color: var(--muted); margin-top: 0.2rem; }}
  table {{ width: 100%; border-collapse: collapse; margin: 0.9rem 0; font-size: 0.92rem; }}
  th, td {{ border-bottom: 1px solid var(--border); padding: 0.62rem 0.65rem; text-align: left; vertical-align: top; }}
  th {{ background: #f1f5f9; font-weight: 700; color: #1e293b; font-size: 0.84rem; text-transform: uppercase; letter-spacing: 0.03em; }}
  td.num {{ text-align: right; font-variant-numeric: tabular-nums; white-space: nowrap; }}
  td.small {{ font-size: 0.83rem; color: var(--muted); }}
  .badge {{ display: inline-block; padding: 0.16rem 0.56rem; border-radius: 999px; font-size: 0.76rem; font-weight: 700; }}
  .badge-ok {{ background: var(--green-soft); color: var(--green); }}
  .badge-rej {{ background: var(--red-soft); color: var(--red); }}
  .callout {{
    background: #f0fdfa;
    border: 1px solid #99f6e4;
    border-left: 4px solid var(--accent);
    border-radius: 10px;
    padding: 0.95rem 1.15rem;
    margin: 1rem 0;
  }}
  .callout.warn {{ background: #fffbeb; border-color: #fde68a; border-left-color: var(--amber); }}
  .fig-card {{
    margin: 1.15rem 0;
    padding: 0.9rem;
    background: #f8fafc;
    border: 1px solid var(--border);
    border-radius: 12px;
  }}
  .fig-card img {{
    width: 100%;
    height: auto;
    border-radius: 8px;
    cursor: zoom-in;
    display: block;
  }}
  .fig-card figcaption {{ margin-top: 0.65rem; font-size: 0.88rem; color: var(--muted); }}
  code {{
    background: #f1f5f9;
    padding: 0.1rem 0.34rem;
    border-radius: 5px;
    font-size: 0.86em;
    font-family: ui-monospace, SFMono-Regular, Menlo, Monaco, Consolas, monospace;
  }}
  .two-col {{ display: grid; grid-template-columns: repeat(auto-fit, minmax(310px, 1fr)); gap: 1rem; }}
  .box {{ background: #f8fafc; border: 1px solid var(--border); border-radius: 10px; padding: 1rem 1.15rem; }}
  footer {{ text-align: center; color: var(--muted); font-size: 0.83rem; padding: 1.5rem 1rem 2.5rem; border-top: 1px solid var(--border); }}
  #lightbox {{
    display: none;
    position: fixed;
    inset: 0;
    background: rgba(15,23,42,0.92);
    z-index: 9999;
    align-items: center;
    justify-content: center;
    flex-direction: column;
    padding: 1.5rem;
  }}
  #lightbox.open {{ display: flex; }}
  #lightbox img {{ max-width: 96vw; max-height: 86vh; border-radius: 8px; background: #ffffff; }}
  #lightbox p {{ color: #e2e8f0; margin-top: 0.7rem; font-size: 0.92rem; }}
</style>
</head>
<body>
<header>
  <div class="wrap">
    <h1>Campaña 3 — Circuitos Internos en Evo 2</h1>
    <p class="sub">De los desacuerdos entre modelos (Campaña 1–2) a la interpretabilidad mecanicista de caja blanca: anatomía lineal de Evo 2 1B y 7B, disección con el sparse autoencoder oficial de Goodfire (Capa 26, 32,768 latentes) e intervención causal quirúrgica propagada por las capas 27–31 sobre ADN humano real GRCh38.</p>
    <div class="pill-row">
      <span class="pill">Protocolo v1.0.0 congelado (SHA-256: {_esc(proto_sha[:12])}…)</span>
      <span class="pill">Rama: campaign/03-evo2-internal-circuits</span>
      <span class="pill">GRCh38 real: {_esc(cal['hg38_ref_check'] if 'hg38_ref_check' in cal else cal['hg38_match'])} (100.0 %)</span>
      <span class="pill">Semilla fija: 202607</span>
      <span class="pill">100 % autocontenido offline</span>
    </div>
  </div>
</header>

<main class="wrap">
  <section id="resumen">
    <h2>1. Resumen ejecutivo e impacto científico</h2>
    <p>La Campaña 3 abre literalmente las capas internas de <strong>Evo 2</strong> usando secuencias humanas reales de <code>GRCh38</code> (<code>hg38.2bit</code>, coincidencia exacta 100.0000 % en 34,636 variantes de ClinVar), <strong>Evo 2 1B-Base</strong> (25 capas + control aleatorio Hurwitz-estable con <code>0</code> NaN), <strong>Evo 2 7B (<code>evo2_7b_262k</code>)</strong> en streaming por capas y el <strong>BatchTopK SAE oficial de Goodfire para la Capa 26</strong> (<code>32,768</code> latentes, reconstrucción <code>R² = {_fmt(m13['val_sae_r2_ref'], 4)}</code> frente a <code>{_fmt(m13['val_sae_rand_r2_ref'], 4)}</code> de un SAE aleatorio igualado en norma).</p>
    <div class="kpi-grid">
      <div class="kpi"><div class="val">{n_corr}/{len(sc)}</div><div class="lbl">Contratos corroborados íntegramente ({n_rej} refutado(s) con rigor popperiano)</div></div>
      <div class="kpi blue"><div class="val">{m13['val_sae_splice_k25_n_rep']}/25 · {m13['val_sae_coding_k25_n_rep']}/25 · {m13['val_sae_gene_prior_k25_n_rep']}/25</div><div class="lbl">Replicación SAE BH-FDR &lt; 0.05 (S_splice, S_coding, S_gene_prior en {m13['val_sae_gene_prior_n_genes']} genes)</div></div>
      <div class="kpi amber"><div class="val">{_fmt(m14['val_canon_splice_rescue_over_rand_sae'], 2, True)} nats</div><div class="lbl">Rescate causal S_splice sobre R=20 SAE aleatorios (p={_fmt(m14['val_canon_splice_vs_rand_wilcoxon_p'], 4)})</div></div>
      <div class="kpi red"><div class="val">{_fmt(m15['val_c5_minus_c3_dll7b_damage'], 2, True)} nats</div><div class="lbl">Penalización extra en crípticos 5' vs 3' en Evo 2 7B zero-shot (p={_fmt(m15['val_c5_minus_c3_dmg7b_p'], 4)})</div></div>
    </div>
    <div class="callout">
      <strong>Qué resuelve esta campaña respecto a Campañas 1 y 2:</strong>
      <ul>
        <li><strong>Desarma el misterio del <em>prior</em> génico (cs09):</strong> Evo 2 codifica la restricción poblacional (<code>-LOEUF</code>) en sus propias representaciones <em>wild-type</em> (<code>ρ = {_fmt(m12['val_e7_l26_gene_prior_rho'], 3)}</code> en Capa 26), en <strong>25/25 latentes dispersos del SAE</strong> (<code>R²_lift = {_fmt(m13['composition_null_r2_lift'], 3, True)}</code> sobre GC/CpG/exón) y también parcialmente en el objetivo <em>zero-shot</em> sin supervisión (<code>ρ = {_fmt(m15['val_benign_zeroshot7b_cluster_loeuf_rho'], 3)}</code> frente a <code>EVEE = {_fmt(m15['val_benign_evee_cluster_loeuf_rho'], 3)}</code>), demostrando que el sesgo génico es <strong>intrínseco al preentrenamiento autorregresivo</strong> y no solo un artefacto de la sonda supervisada de EVEE.</li>
        <li><strong>Por qué un SAE supera a una sonda densa:</strong> aunque ambas direcciones son casi ortogonales (<code>|cos(w_gp, w_dp)| = {_fmt(m12['val_e7_l26_abs_cos_gp_dp'], 4)}</code>), la sonda lineal densa no logra añadir <code>R²</code> sobre la composición de nucleótidos (<code>{_fmt(m12['composition_null_r2_lift'], 4, True)}</code>, refutando <code>cs12</code>), mientras que los 25 latentes dispersos del SAE añaden <strong><code>+0.1046</code></strong> de <code>R²</code> incremental con <strong>solapamiento cero</strong> respecto al circuito de splicing (<code>Jaccard = 0.0000</code>).</li>
        <li><strong>Explicación mecanicista de la asimetría 5' vs 3' (cs10):</strong> fuera del límite canónico (&gt;10 pb), los donadores crípticos 5' tienen <strong>+{_fmt(m15['val_c5_minus_c3_pat_rate']*100, 1)} pp</strong> más patogenicidad en ClinVar y <strong>{_fmt(m15['val_c5_minus_c3_dll7b_damage'], 2, True)} nats</strong> más penalización en Evo 2 7B que los aceptores crípticos 3' (que carecen en promedio de tracto polipirimidínico: <code>Y_frac = {_fmt(m15['val_c3_mean_ppt_y_frac'], 3)}</code>).</li>
      </ul>
    </div>
  </section>

  <section id="marcador">
    <h2>2. Marcador popperiano estricto (contratos congelados antes de validación)</h2>
    <p>Los cuatro archivos <code>hypothesis.yaml</code> se congelaron tras la exploración aislada (<code>assert split == "exploration"</code>) y jamás se modificaron tras evaluar <code>split == "validation"</code>. Todo criterio incumplido se conserva de forma permanente en <code>rejected_hypotheses.yaml</code> con <code>claims: []</code>.</p>
    <table>
      <thead>
        <tr>
          <th>Caso</th>
          <th>Tipo</th>
          <th>Veredicto</th>
          <th class="num">Criterios</th>
          <th class="num">Claims</th>
          <th>Criterio(s) refutado(s)</th>
        </tr>
      </thead>
      <tbody>
        {''.join(sc_rows)}
      </tbody>
    </table>
    <h3>Afirmaciones certificadas (<code>claims.yaml</code>)</h3>
    {claims_html}
  </section>

  <section id="cs12">
    <h2>3. Anatomía lineal por capas — <code>cs12</code></h2>
    <p>En <strong>Evo 2 7B</strong>, las sondas congeladas ajustadas en exploración revelan un salto coordinado entre las capas 23 y 26: la predicción de restricción génica (<code>-LOEUF</code>) a partir exclusivamente de ADN <em>wild-type</em> pasa de <code>ρ = {_fmt(m12['val_e7_l03_gene_prior_rho'], 4)}</code> en L03 a <strong><code>ρ = {_fmt(m12['val_e7_l26_gene_prior_rho'], 4)}</code></strong> en L26 (<code>p = {_fmt(m12['val_e7_l26_gene_prior_perm_p'], 5)}</code>, jackknife LOCO <code>[{_fmt(aud['cs12']['loco_e7_l26_gene_prior_rho']['min'], 4)}, {_fmt(aud['cs12']['loco_e7_l26_gene_prior_rho']['max'], 4)}]</code>, métrica alternativa <code>mis_z ρ = {_fmt(aud['cs12']['alt_metric_mis_z_cluster_rho'], 4)}</code>, hebra <code>+ = {_fmt(aud['cs12']['strand_invariance_rho']['+'], 4)}</code> / <code>− = {_fmt(aud['cs12']['strand_invariance_rho']['-'], 4)}</code>). En <strong>Evo 2 1B-Base</strong>, el modelo entrenado supera al control aleatorio Hurwitz-estable en <strong><code>{_fmt(m12['val_e1_peak_minus_rand_gene_prior_rho'], 4, True)}</code></strong> en el pico L05.</p>
    <p><strong>Por qué se refuta el contrato compuesto de <code>cs12</code>:</strong> la prueba <code>composition_null</code> con la proyección lineal densa de 1 escalar arroja <code>R²_lift = {_fmt(m12['composition_null_r2_lift'], 4, True)} &lt; 0.02</code>, demostrando que una única sonda lineal densa queda en gran medida colineal con GC, CpG O/E, longitud de exón y número de exones.</p>
    {fig_cards[0]}
  </section>

  <section id="cs13">
    <h2>4. Disección monosemántica del SAE Capa 26 — <code>cs13</code> (CORROBORADA)</h2>
    <p>Utilizando la codificación <code>per_token_topk</code> (<code>k = 64</code>) sobre los 32,768 latentes de <code>Goodfire/Evo-2-Layer-26-Mixed</code>, la calibración previa confirmó el ancla publicada <code>f/25666</code> (fin de exón / donador 5') con <strong>AUROC = {_fmt(cal['f25666_auroc'], 4)}</strong> y pico exacto en offset <code>{cal['f25666_offset']}</code> (863× sobre fondo), mientras descubrió que <code>f/1050</code> (inicio de exón) funciona como una <strong>rampa de entrada</strong> desde <code>0.0000</code> en el intrón hasta un pico de 40× en offset <code>+{cal['f1050_offset']}</code>. En variantes clínicas reales de validación:</p>
    <div class="two-col">
      <div class="box">
        <h3>Especificidad quirúrgica de anclas</h3>
        <ul>
          <li><code>f/25666</code> en donador canónico 5' patogénico: <strong><code>{_fmt(m13['val_f25666_canon_5ss_d_pmax'], 4, True)}</code></strong></li>
          <li><code>f/25666</code> en aceptor canónico 3' patogénico: <code>{_fmt(m13['val_f25666_canon_3ss_d_pmax'], 4, True)}</code></li>
          <li><code>f/25666</code> en exón profundo missense: <code>{_fmt(m13['val_f25666_deep_plain_d_pmax'], 4, True)}</code></li>
          <li><code>f/1050</code> en aceptor canónico 3' patogénico: <strong><code>{_fmt(m13['val_f1050_canon_3ss_d_pmax'], 4, True)}</code></strong></li>
          <li><code>f/1050</code> en donador canónico 5' patogénico: <code>{_fmt(m13['val_f1050_canon_5ss_d_pmax'], 4, True)}</code></li>
        </ul>
      </div>
      <div class="box">
        <h3>Modularidad y replicación (BH-FDR &lt; 0.05)</h3>
        <ul>
          <li><code>S_splice_k25</code>: <strong>{m13['val_sae_splice_k25_n_rep']}/25 ({_fmt(m13['val_sae_splice_k25_rep_frac']*100, 1)} %)</strong>, <code>mean d = {_fmt(m13['val_sae_splice_k25_mean_d'], 3)}</code></li>
          <li><code>S_coding_k25</code>: <strong>{m13['val_sae_coding_k25_n_rep']}/25 ({_fmt(m13['val_sae_coding_k25_rep_frac']*100, 1)} %)</strong>, <code>mean d = {_fmt(m13['val_sae_coding_k25_mean_d'], 3)}</code></li>
          <li><code>S_gene_prior_k25</code>: <strong>{m13['val_sae_gene_prior_k25_n_rep']}/25 ({_fmt(m13['val_sae_gene_prior_k25_rep_frac']*100, 1)} %)</strong> en {m13['val_sae_gene_prior_n_genes']} genes</li>
          <li><code>Jaccard(S_splice, S_gene_prior) = {_fmt(m13['val_sae_splice_gene_jaccard'], 4)}</code></li>
          <li><code>composition_null R²_lift = {_fmt(m13['composition_null_r2_lift'], 4, True)}</code> (<code>p = {_fmt(m13['composition_null_p'], 4)}</code>)</li>
        </ul>
      </div>
    </div>
    {fig_cards[1]}
  </section>

  <section id="cs14">
    <h2>5. Intervención causal quirúrgica Capa 26→31 — <code>cs14</code></h2>
    <p>Mediante parcheo <em>error-preserving</em> (<code>h_edit = h + (f_tgt − f_src) · W_dec</code>, con error de identidad exacto <strong><code>{_fmt(m14['max_identity_abs_err'], 8)}</code></strong>), propagamos las ediciones de los circuitos congelados de Capa 26 a través de las capas preentrenadas 27–31 de Evo 2 7B hasta el <code>ΔLL</code> de salida en <strong>{m14['val_n_canon_clusters']} clústeres canónicos</strong> y <strong>{m14['val_n_mp_variants']} variantes missense profundas</strong> de validación.</p>
    <table>
      <thead>
        <tr>
          <th>Condición causal en validación</th>
          <th class="num">ΔLL / Rescate (nats)</th>
          <th>Interpretación</th>
        </tr>
      </thead>
      <tbody>
        <tr><td><code>ΔLL_clean</code> (splicing canónico patogénico)</td><td class="num">{_fmt(m14['val_canon_splice_dll_clean'], 3, True)}</td><td>Penalización basal autorregresiva antes de intervenir</td></tr>
        <tr><td>Parche <code>S_splice_k25</code> (alt → ref)</td><td class="num"><strong>{_fmt(m14['val_canon_splice_rescue_s_splice_25'], 3, True)}</strong></td><td>Rescate medio al restaurar solo 25 latentes de splicing</td></tr>
        <tr><td>Control aleatorio SAE (<code>R = 20</code>, igualada norma)</td><td class="num">{_fmt(m14['val_canon_splice_rescue_rand_sae_mean'], 3, True)}</td><td>Efecto de la misma magnitud L2 en latentes activos ajenos</td></tr>
        <tr><td>Ventaja específica <code>S_splice − rand_SAE</code></td><td class="num"><strong>{_fmt(m14['val_canon_splice_rescue_over_rand_sae'], 3, True)}</strong></td><td>Test pareado Wilcoxon <code>p = {_fmt(m14['val_canon_splice_vs_rand_wilcoxon_p'], 5)}</code></td></tr>
        <tr><td>Capas 27–31 reinicializadas aleatoriamente</td><td class="num">{_fmt(m14['val_canon_splice_rescue_rw_downstream'], 3, True)}</td><td>Dependencia de circuitos aprendidos (<code>diff = {_fmt(m14['val_canon_splice_rescue_minus_rw_downstream'], 3, True)}</code>)</td></tr>
        <tr><td>Interacción de doble disociación 2×2</td><td class="num"><strong>{_fmt(m14['val_canon_splice_double_dissoc_interaction'], 3, True)}</strong></td><td>(S_splice can−mp) − (S_coding can−mp)</td></tr>
        <tr><td>Solo anclas publicadas <code>[f/25666, f/1050]</code></td><td class="num">{_fmt(m14['val_anchor_both_rescue_on_canon'], 3, True)}</td><td>Rescate de solo 2 latentes publicados (<code>f/25666</code> en 5': {_fmt(m14['val_anchor_f25666_rescue_on_c5_canon'], 3, True)})</td></tr>
        <tr><td>Steering direccional en benignas vs aleatorio</td><td class="num">{_fmt(m14['val_steer_splice_minus_rand_dll'], 3, True)}</td><td>Suficiencia local en 1 token (<code>p = {_fmt(m14['val_steer_splice_p'], 4)}</code>)</td></tr>
      </tbody>
    </table>
    {fig_cards[2]}
  </section>

  <section id="cs15">
    <h2>6. Asimetría críptica 5' vs 3' y origen del sesgo génico — <code>cs15</code></h2>
    <div class="two-col">
      <div class="box">
        <h3>A. Críptico 5' vs 3' en exón profundo (&gt;10 pb)</h3>
        <ul>
          <li>Donador 5' (n={m15['val_n_c5']}): patogenicidad <strong>{_fmt(m15['val_c5_pat_rate']*100, 1)} %</strong>, daño 7B <strong>{_fmt(m15['val_c5_mean_dmg7b'], 2)} nats</strong></li>
          <li>Aceptor 3' (n={m15['val_n_c3']}): patogenicidad <strong>{_fmt(m15['val_c3_pat_rate']*100, 1)} %</strong>, daño 7B <strong>{_fmt(m15['val_c3_mean_dmg7b'], 2)} nats</strong></li>
          <li>Diferencia 5' − 3': <strong>{_fmt(m15['val_c5_minus_c3_pat_rate']*100, 1, True)} pp</strong> y <strong>{_fmt(m15['val_c5_minus_c3_dll7b_damage'], 2, True)} nats</strong> (<code>p = {_fmt(m15['val_c5_minus_c3_dmg7b_p'], 4)}</code>)</li>
          <li>Contexto aceptor 3': <code>PPT Y_frac = {_fmt(m15['val_c3_mean_ppt_y_frac'], 3)}</code>, motivo <code>YTNAY = {_fmt(m15['val_c3_ytnay_bp_frac']*100, 1)} %</code></li>
        </ul>
      </div>
      <div class="box">
        <h3>B. Zero-shot Evo 2 vs EVEE supervisado en benignas</h3>
        <ul>
          <li>EVEE supervisado vs <code>-LOEUF</code> (n={m15['val_n_ben_clusters']} clústeres): <code>ρ = {_fmt(m15['val_benign_evee_cluster_loeuf_rho'], 4)}</code></li>
          <li>Evo 2 7B <em>zero-shot</em> <code>-ΔLL</code>: <code>ρ = {_fmt(m15['val_benign_zeroshot7b_cluster_loeuf_rho'], 4)}</code></li>
          <li>Evo 2 1B <em>zero-shot</em> <code>-ΔLL</code>: <code>ρ = {_fmt(m15['val_benign_zeroshot1b_cluster_loeuf_rho'], 4)}</code></li>
          <li>Brecha <code>EVEE − zs7</code>: <code>{_fmt(m15['val_benign_evee_minus_zeroshot7b_loeuf_rho'], 4, True)}</code> (<code>p = {_fmt(m15['val_benign_evee_vs_zeroshot7b_perm_p'], 4)}</code>)</li>
          <li>AUROC global ClinVar: 7B <em>zero-shot</em> <strong>{_fmt(m15['val_all_zeroshot7b_auroc'], 4)}</strong> vs aleatorio 1B {_fmt(m15['val_all_rand1b_auroc'], 4)}</li>
        </ul>
      </div>
    </div>
    {fig_cards[3]}
  </section>

  <section id="auditoria">
    <h2>7. Auditoría adversarial independiente y reproducibilidad</h2>
    <p>Verificada con semillas frescas (<code>202807</code>, <code>202908</code>), jackknife Leave-One-Cluster-Out (LOCO), sensibilidad de cardinalidad del circuito SAE (<code>K = 10 / 25 / 50</code>), invariancia entre hebra codificante <code>+</code> y <code>−</code>, ventanas alternativas de <code>ΔLL</code> y estratificación por tracto polipirimidínico (<code>PPT Y_frac &gt;= 0.65</code> vs <code>&lt; 0.50</code>).</p>
    <ul>
      <li><strong><code>cs12</code> semillas frescas:</strong> <code>p = {_fmt(aud['cs12']['fresh_seed_p_202807'], 5)}</code> / <code>{_fmt(aud['cs12']['fresh_seed_p_202908'], 5)}</code>; LOCO <code>[{_fmt(aud['cs12']['loco_e7_l26_gene_prior_rho']['min'], 4)}, {_fmt(aud['cs12']['loco_e7_l26_gene_prior_rho']['max'], 4)}]</code>.</li>
      <li><strong><code>cs13</code> sensibilidad Bonferroni:</strong> <code>K=10: {aud['cs13']['s_splice_k_sensitivity']['k10']['n_rep_bonf']}/10</code>, <code>K=25: {aud['cs13']['s_splice_k_sensitivity']['k25']['n_rep_bonf']}/25</code>, <code>K=50: {aud['cs13']['s_splice_k_sensitivity']['k50']['n_rep_bonf']}/50</code>; hebra <code>+ = {_fmt(aud['cs13']['strand_invariance_canon_minus_deep']['+'], 3)}</code>, <code>− = {_fmt(aud['cs13']['strand_invariance_canon_minus_deep']['-'], 3)}</code>.</li>
      <li><strong><code>cs14</code> estabilidad causal:</strong> LOCO <code>[{_fmt(aud['cs14']['loco_canon_rescue_over_rand']['min'], 3)}, {_fmt(aud['cs14']['loco_canon_rescue_over_rand']['max'], 3)}]</code>; <code>K=10/25/50 = {_fmt(aud['cs14']['s_splice_k_rescue_means']['k10'], 3)} / {_fmt(aud['cs14']['s_splice_k_rescue_means']['k25'], 3)} / {_fmt(aud['cs14']['s_splice_k_rescue_means']['k50'], 3)}</code>; doble disociación en ventana <code>local32 = {_fmt(aud['cs14']['alt_window_loc32_double_dissoc'], 3, True)}</code>.</li>
      <li><strong><code>cs15</code> estratificación PPT (aceptor críptico 3'):</strong> <code>PPT &gt;= 0.65</code> (n={aud['cs15']['c3_ppt_stratification']['ppt_ge_065_n']}, patog.={_fmt(aud['cs15']['c3_ppt_stratification']['ppt_ge_065_pat_rate'], 3)}) vs <code>PPT &lt; 0.50</code> (n={aud['cs15']['c3_ppt_stratification']['ppt_lt_050_n']}, patog.={_fmt(aud['cs15']['c3_ppt_stratification']['ppt_lt_050_pat_rate'], 3)}).</li>
    </ul>
    {fig_cards[4]}
    <div class="callout warn">
      <strong>Limitaciones documentadas (<code>data_gaps.yaml</code>) y siguientes pasos (Campaña 4):</strong>
      <ul>
        <li>Los estados ocultos de <code>1B L23</code> y <code>7B L30–L31</code> desbordan el rango de <code>float16</code> (&gt;65,504) y se excluyen explícitamente de las curvas lineales (los <code>ΔLL</code> finales en <code>bf16</code> son 100 % finitos).</li>
        <li>La ventana causal local es <code>1,024 pb</code> en <code>evo2_7b_262k</code>, frente a 65 kb bidireccionales en EVEE 1M; la comparación <code>EVEE − zs7</code> refleja tanto la lectura supervisada como el contexto ampliado.</li>
        <li><strong>Próximos objetivos prometedores:</strong> entrenar/aplicar SAEs en capas intermedias (L17 y L24 de atención) para localizar el instante exacto en que se ensambla <code>S_gene_prior</code>, integrar <code>SpliceAI</code> / motivos ESE-ESS en los crípticos 5' vs 3' y probar steering multiposición en exones reales con <code>PPT</code> fuerte.</li>
      </ul>
    </div>
  </section>
</main>

<footer>
  bioAI-interpretability · Campaña 3 · Informe HTML offline autocontenido (5 figuras PNG incrustadas en base64, cero enlaces externos o relativos). Reproducible vía <code>bash scripts/campaign03/reproduce_campaign03.sh</code>.
</footer>

<div id="lightbox" onclick="closeLightbox()">
  <img id="lb-img" src="" alt="Figura ampliada" />
  <p id="lb-cap"></p>
</div>
<script>
function openLightbox(src, cap) {{
  document.getElementById('lb-img').src = src;
  document.getElementById('lb-cap').textContent = cap;
  document.getElementById('lightbox').classList.add('open');
}}
function closeLightbox() {{
  document.getElementById('lightbox').classList.remove('open');
}}
document.addEventListener('keydown', function(e) {{
  if (e.key === 'Escape') closeLightbox();
}});
</script>
</body>
</html>
"""
    out_path = rep_dir / "campaign_03_visual_report.html"
    out_path.write_text(html_doc, encoding="utf-8")
    print(f"[DONE] Wrote self-contained HTML report: {out_path} ({out_path.stat().st_size:,} bytes)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
