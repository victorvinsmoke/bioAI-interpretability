#!/usr/bin/env python3
"""Build a single 100% self-contained offline Spanish visual HTML report for Campaign 02.

Embeds all 5 PNG figures as base64 data URIs with click-to-zoom lightbox, zero external
or relative links, and deterministic byte-for-byte SHA-256 output (no timestamps).
"""

from __future__ import annotations

import base64
import html
import json
from pathlib import Path
from typing import Any

from bioai_interp.protocol import find_repo_root


def _b64_png(path: Path) -> str:
    data = base64.b64encode(path.read_bytes()).decode("ascii")
    return f"data:image/png;base64,{data}"


def _esc(val: Any) -> str:
    return html.escape(str(val), quote=True)


def _fmt_f(val: Any, nd: int = 3, signed: bool = False) -> str:
    if val is None:
        return "—"
    return f"{float(val):+{'.' + str(nd) + 'f'}}" if signed else f"{float(val):.{nd}f}"


def _build_html(summary: dict[str, Any], figs: dict[str, str]) -> str:
    m7 = summary["cs07"]
    m8 = summary["cs08"]
    m9 = summary["cs09"]
    m10 = summary["cs10"]
    m11 = summary["cs11"]
    aud = summary["audit"]

    # Real constrained benign-inflated validation genes table rows
    ex_genes = aud["cs09_audit"]["example_constrained_benign_inflated_genes"]
    gene_rows = "\n".join(
        f"<tr>"
        f"<td><strong>{_esc(g['gene_name'])}</strong></td>"
        f"<td>{g['n_benign_deep']}</td>"
        f"<td>{_fmt_f(g['mean_pct_evo2'], 3)}</td>"
        f"<td>{_fmt_f(g['mean_pct_prot'], 3)}</td>"
        f"<td><strong>{_fmt_f(g['mean_diff'], 3, signed=True)}</strong></td>"
        f"<td>{_fmt_f(g['gnomad_loeuf'], 3)}</td>"
        f"<td>{_fmt_f(g['gnomad_mis_z'], 2) if g['gnomad_mis_z'] is not None else '—'}</td>"
        f"<td>{_esc(g['clingen_hi']) if g['clingen_hi'] is not None else '—'}</td>"
        f"</tr>"
        for g in ex_genes
    )

    # Paired validation table for cs07 + cs11
    pv7 = m7["val_paired_proteins_summary"]
    pv11 = m11["val_paired_proteins_summary"]
    paired_names = sorted(set(pv7) | set(pv11))
    paired_rows = []
    for p in paired_names:
        r7 = pv7.get(p, {})
        r11 = pv11.get(p, {})
        if r7.get("n_near_5A", 0) == 0 and r11.get("func_z_dms_act_minus_exp") is None:
            continue
        paired_rows.append(
            f"<tr>"
            f"<td><strong>{_esc(p)}</strong></td>"
            f"<td>{_esc(r7.get('n_near_5A', '—'))}</td>"
            f"<td>{_fmt_f(r7.get('near_derr_act'), 3, signed=True)}</td>"
            f"<td>{_fmt_f(r7.get('near_derr_exp'), 3, signed=True)}</td>"
            f"<td>{_fmt_f(r11.get('core_z_dms_act_minus_exp'), 3, signed=True)}</td>"
            f"<td>{_fmt_f(r11.get('func_z_dms_act_minus_exp'), 3, signed=True)}</td>"
            f"</tr>"
        )
    paired_rows_html = "\n".join(paired_rows)

    loco7_dll = aud["cs07_audit"]["loco_abs_dll_near_minus_dist"]
    loco7_dis = aud["cs07_audit"]["loco_func_vs_stab_derr"]
    no_spike_d = aud["cs07_audit"]["without_spike_func_vs_stab_derr"]
    no_spike_p = aud["cs07_audit"]["without_spike_perm_p"]
    loco8 = aud["cs08_audit"]["loco_struct_hg_lg_esmc_gemme"]
    loco8_res = aud["cs08_audit"]["loco_idr_lg_minus_struct_lg"]
    loco9_l = aud["cs09_audit"]["loco_diff_vs_loeuf_neg_rho"]
    loco9_m = aud["cs09_audit"]["loco_diff_vs_mis_z_rho"]
    core_r2 = aud["cs11_audit"]["buried_core_only_r2_diagnostic"]
    loco11 = aud["cs11_audit"]["loco_core_adv_actfit_minus_stab"]

    return f"""<!DOCTYPE html>
<html lang="es">
<head>
<meta charset="UTF-8">
<meta name="viewport" content="width=device-width, initial-scale=1.0">
<title>Campaña 2 — Mecanismos causales, mediación y auditoría de modelos biológicos de IA</title>
<style>
  :root {{
    --bg: #F8FAFC;
    --card: #FFFFFF;
    --ink: #0F172A;
    --muted: #475569;
    --border: #E2E8F0;
    --blue: #0072B2;
    --green: #009E73;
    --green-bg: #ECFDF5;
    --amber: #B45309;
    --amber-bg: #FFFBEB;
    --red: #B91C1C;
    --red-bg: #FEF2F2;
    --slate: #F1F5F9;
  }}
  * {{ box-sizing: border-box; }}
  body {{
    margin: 0;
    font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, Helvetica, Arial, sans-serif;
    background: var(--bg);
    color: var(--ink);
    line-height: 1.58;
  }}
  .hero {{
    background: linear-gradient(135deg, #0F172A 0%, #1E3A5F 100%);
    color: #F8FAFC;
    padding: 40px 24px 36px;
  }}
  .wrap {{ max-width: 1120px; margin: 0 auto; }}
  .hero h1 {{ margin: 0 0 10px; font-size: 28px; line-height: 1.25; }}
  .hero p {{ margin: 0; max-width: 820px; color: #CBD5E1; font-size: 15.5px; }}
  .pill-row {{ display: flex; flex-wrap: wrap; gap: 8px; margin-top: 16px; }}
  .pill {{
    background: rgba(255,255,255,0.12);
    border: 1px solid rgba(255,255,255,0.22);
    border-radius: 999px;
    padding: 4px 12px;
    font-size: 12.5px;
    color: #E2E8F0;
  }}
  main {{ padding: 28px 24px 56px; }}
  section {{ margin-bottom: 28px; }}
  h2 {{ font-size: 20px; margin: 0 0 12px; color: #0F172A; }}
  h3 {{ font-size: 16.5px; margin: 0 0 8px; color: #0F172A; }}
  .card {{
    background: var(--card);
    border: 1px solid var(--border);
    border-radius: 14px;
    padding: 22px 24px;
    margin-bottom: 20px;
    box-shadow: 0 1px 2px rgba(15,23,42,0.04);
  }}
  .kpi-grid {{
    display: grid;
    grid-template-columns: repeat(auto-fit, minmax(210px, 1fr));
    gap: 14px;
    margin: 16px 0 6px;
  }}
  .kpi {{
    background: var(--slate);
    border: 1px solid var(--border);
    border-radius: 10px;
    padding: 14px 16px;
  }}
  .kpi .val {{ font-size: 24px; font-weight: 800; color: var(--blue); line-height: 1.15; }}
  .kpi .lbl {{ font-size: 12.5px; color: var(--muted); margin-top: 4px; }}
  .badge {{
    display: inline-block;
    border-radius: 999px;
    padding: 3px 10px;
    font-size: 11.5px;
    font-weight: 700;
    letter-spacing: 0.02em;
    vertical-align: middle;
  }}
  .b-pass {{ background: var(--green-bg); color: #047857; border: 1px solid #A7F3D0; }}
  .b-part {{ background: var(--amber-bg); color: var(--amber); border: 1px solid #FDE68A; }}
  .b-fail {{ background: var(--red-bg); color: var(--red); border: 1px solid #FECACA; }}
  table {{
    width: 100%;
    border-collapse: collapse;
    font-size: 13.5px;
    margin-top: 10px;
  }}
  th, td {{
    text-align: left;
    padding: 9px 10px;
    border-bottom: 1px solid var(--border);
    vertical-align: top;
  }}
  th {{ background: var(--slate); font-weight: 700; font-size: 12.5px; color: #334155; }}
  tr:last-child td {{ border-bottom: none; }}
  .fig-box {{
    margin: 14px 0 4px;
    text-align: center;
    background: #FFFFFF;
    border: 1px solid var(--border);
    border-radius: 10px;
    padding: 10px;
  }}
  .fig-box img {{
    max-width: 100%;
    height: auto;
    border-radius: 6px;
    cursor: zoom-in;
  }}
  .caption {{ font-size: 12.5px; color: var(--muted); margin-top: 8px; text-align: left; }}
  .callout {{
    border-left: 4px solid var(--blue);
    background: #EFF6FF;
    padding: 12px 15px;
    border-radius: 0 8px 8px 0;
    font-size: 13.8px;
    margin: 12px 0;
  }}
  .callout-amber {{ border-left-color: #D97706; background: var(--amber-bg); }}
  .callout-red {{ border-left-color: #DC2626; background: var(--red-bg); }}
  .grid-2 {{
    display: grid;
    grid-template-columns: repeat(auto-fit, minmax(290px, 1fr));
    gap: 16px;
  }}
  .impact-card {{
    background: var(--slate);
    border: 1px solid var(--border);
    border-radius: 10px;
    padding: 15px 17px;
  }}
  .impact-card h4 {{ margin: 0 0 6px; font-size: 14.5px; color: #0F172A; }}
  .impact-card p {{ margin: 0; font-size: 13.4px; color: var(--muted); }}
  .mono {{ font-family: ui-monospace, SFMono-Regular, Menlo, Consolas, monospace; font-size: 12.2px; }}
  footer {{
    border-top: 1px solid var(--border);
    padding: 20px 24px 36px;
    color: var(--muted);
    font-size: 12.5px;
  }}
  /* Lightbox */
  #lb {{
    display: none;
    position: fixed;
    inset: 0;
    background: rgba(15,23,42,0.92);
    z-index: 999;
    align-items: center;
    justify-content: center;
    padding: 24px;
    cursor: zoom-out;
  }}
  #lb.open {{ display: flex; }}
  #lb img {{ max-width: 96vw; max-height: 92vh; border-radius: 8px; background: #fff; }}
</style>
</head>
<body>

<header class="hero">
  <div class="wrap">
    <h1>Campaña 2 · De correlaciones a mecanismos causales en modelos biológicos de IA</h1>
    <p>Auditoría reproducible y pre-registrada en CPU sobre 5 frentes independientes: intervenciones causales <em>apo vs. holo</em> con <strong>LigandMPNN / ProteinMPNN</strong>, mediación por gaps de alineamiento en <strong>IDRs</strong>, sesgo por constricción génica (<strong>gnomAD v4.1</strong>) en <strong>Evo 2</strong>, creación de <em>splicing</em> críptico (<strong>MaxEntScan</strong>) y doble disociación entre <strong>estabilidad y función</strong> en ProteinGym.</p>
    <div class="pill-row">
      <span class="pill">Protocolo congelado v1.0.0</span>
      <span class="pill">Splits disjuntos por homología</span>
      <span class="pill">100% offline · 5 figuras base64</span>
      <span class="pill">Cero fabricación de datos</span>
      <span class="pill">Rama: campaign/02-causal-mechanisms</span>
    </div>
  </div>
</header>

<main class="wrap">

  <section class="card">
    <h2>Resumen en lenguaje claro: ¿qué añade la Campaña 2 sobre la Campaña 1?</h2>
    <p>La Campaña 1 descubrió <em>dónde</em> discrepan las grandes familias de IA biológica (secuencia evolutiva, estructura 3D inversa, modelos de lenguaje de proteína y ADN genómico). La Campaña 2 da el salto mecanístico: <strong>manipular directamente la entrada física</strong> (añadir/quitar metales, cofactores y parejas oligoméricas manteniendo la misma cadena principal), <strong>medir columnas exactas de alineamiento</strong> en los 44,807 sitios de ProteinGym, <strong>separar el gen de la variante</strong> en ClinVar usando gnomAD v4.1 y ClinGen, y <strong>someter cada hipótesis a criterios Popperianos congelados antes de ver el conjunto de validación</strong>.</p>
    <div class="kpi-grid">
      <div class="kpi">
        <div class="val">1 / 5</div>
        <div class="lbl">Hipótesis íntegramente corroborada con todos sus criterios y controles (<strong>cs08</strong>)</div>
      </div>
      <div class="kpi">
        <div class="val">3 / 5</div>
        <div class="lbl">Señal mecanística fuerte replicada, pero refutadas en 1 umbral estricto (<strong>cs07, cs09, cs11</strong>)</div>
      </div>
      <div class="kpi">
        <div class="val">1 / 5</div>
        <div class="lbl">Refutación limpia en 3 de 5 criterios preregistrados (<strong>cs10</strong>)</div>
      </div>
      <div class="kpi">
        <div class="val">100.0%</div>
        <div class="lbl">Cobertura MSA (44,807 sitios, WT exacto) y bases de referencia MaxEntScan (34,402/34,402)</div>
      </div>
    </div>
    <div class="callout">
      <strong>Por qué reportar 4 refutaciones parciales/totales aumenta la credibilidad:</strong> ningún umbral de <span class="mono">hypothesis.yaml</span> se modificó tras mirar <span class="mono">split == "validation"</span>. Cada hipótesis que falló siquiera un único criterio quedó registrada en <span class="mono">rejected_hypotheses.yaml</span> con <span class="mono">claims: []</span>, manteniendo separados los descubrimientos verificados en los sub-experimentos de los veredictos globales preregistrados.
    </div>
  </section>

  <section class="card">
    <h2>Cuadro de mando de auditoría Popperiana (validación independiente disjunta)</h2>
    <table>
      <thead>
        <tr>
          <th>Estudio</th>
          <th>Pregunta mecanística</th>
          <th>Métrica primaria en validación</th>
          <th>Veredicto preregistrado</th>
          <th>Criterio(s) que refutan / estado</th>
        </tr>
      </thead>
      <tbody>
        <tr>
          <td><strong>cs07</strong><br><span class="mono">causal</span></td>
          <td>Intervención causal <em>apo → holo</em> con LigandMPNN vs ProteinMPNN</td>
          <td>Δ|ΔLL| = <strong>{_fmt_f(m7['val_holo_causal_dll_shift_near_minus_distal'], 3, True)}</strong> nats (p={_fmt_f(m7['val_cluster_label_shuffle_p'], 4)});<br>ProtMPNN <span class="mono">ligand_only</span> = <strong>0.000</strong></td>
          <td><span class="badge b-part">REFUTADA (1/6)</span></td>
          <td>La interacción global actividad vs estabilidad tuvo magnitud +0.133 (≥0.05) pero <span class="mono">p=0.1077 ≥ 0.05</span> (muy influida por <span class="mono">SPIKE_SARS2</span>).</td>
        </tr>
        <tr>
          <td><strong>cs08</strong><br><span class="mono">correlational</span></td>
          <td>Mediación por gaps/columnas minúsculas en la ventaja pLM sobre MSA en IDRs</td>
          <td>Estructurado altos vs bajos gaps:<br><strong>{_fmt_f(m8['val_struct_highgap_minus_lowgap_esmc_over_gemme'], 3, True)}</strong> (GEMME) · <strong>{_fmt_f(m8['val_struct_highgap_minus_lowgap_esmc_over_eve'], 3, True)}</strong> (EVE)</td>
          <td><span class="badge b-pass">CORROBORADA</span></td>
          <td><strong>5/5 criterios y 5/5 controles superados</strong> (incl. control simétrico secuencia-vs-secuencia: nulo −0.036, lift +0.168, p&lt;0.001).</td>
        </tr>
        <tr>
          <td><strong>cs09</strong><br><span class="mono">correlational</span></td>
          <td>Sesgo de Evo 2 en variantes benignas ligado a constricción génica (gnomAD v4.1)</td>
          <td>−ρ(LOEUF) = <strong>{_fmt_f(m9['val_benign_diff_vs_loeuf_neg_rho'], 3)}</strong> · ρ(mis_z) = <strong>{_fmt_f(m9['val_benign_diff_vs_mis_z_rho'], 3, True)}</strong> (p={_fmt_f(m9['val_benign_diff_vs_mis_z_p'], 3)})</td>
          <td><span class="badge b-part">REFUTADA (1/5)</span></td>
          <td>Magnitudes superadas (incl. R² lift +0.0385 y asimetría AUROC +0.0183), pero permutación estricta por clúster en LOEUF dio <span class="mono">p=0.0605 ≥ 0.05</span>.</td>
        </tr>
        <tr>
          <td><strong>cs10</strong><br><span class="mono">correlational</span></td>
          <td>Creación de <em>splicing</em> críptico (MaxEntScan) y GoF/DN en <span class="mono">DNA_win</span> exónico profundo</td>
          <td>OR vs benignas = <strong>{_fmt_f(m10['val_or_dna_win_vs_benign'], 2)}</strong> (Fisher p={_fmt_f(m10['val_fisher_p_dna_win_vs_benign'], 4)});<br>OR vs <span class="mono">Prot_win</span> = <strong>{_fmt_f(m10['val_or_dna_win_vs_prot_win'], 2)}</strong></td>
          <td><span class="badge b-fail">REFUTADA (3/5)</span></td>
          <td>Falla permutación por clúster (<span class="mono">p=0.134</span>), especificidad frente a <span class="mono">Prot_win</span> (<span class="mono">OR=1.24</span>) y R² lift (<span class="mono">−0.0063</span>).</td>
        </tr>
        <tr>
          <td><strong>cs11</strong><br><span class="mono">correlational</span></td>
          <td>Doble disociación ensayo experimental vs evolución en núcleo y sitios funcionales</td>
          <td>Núcleo ActFit−Estab = <strong>{_fmt_f(m11['val_core_adv_gemme_esmif1_actfit_minus_stab'], 3, True)}</strong> (p={_fmt_f(m11['val_cluster_label_shuffle_p'], 4)});<br>Interacción func/core = <strong>{_fmt_f(m11['val_func_vs_core_z_dms_stab_minus_actfit'], 3, True)}</strong></td>
          <td><span class="badge b-part">REFUTADA (1/5)</span></td>
          <td>Doble disociación masiva (todos p=0.00025), pero el <span class="mono">R² lift</span> global sobre los 24,967 sitios fue <span class="mono">0.00054 &lt; 0.005</span> (diluido fuera del núcleo).</td>
        </tr>
      </tbody>
    </table>
  </section>

  <!-- CS07 -->
  <section class="card">
    <h3>cs07 · Intervención causal <em>apo vs. holo</em> (LigandMPNN vs. ProteinMPNN) <span class="badge b-part">REFUTADA GLOBAL · SEÑAL CAUSAL FUERTE</span></h3>
    <p>Se evaluaron <strong>103 secuencias únicas mapeadas a PDB (125 ensayos, 26,400 sitios)</strong> manteniendo idénticas las coordenadas de la cadena principal (N, CA, C, O), la secuencia wild-type y los 4 órdenes de decodificación entre <span class="mono">apo</span>, <span class="mono">holo</span>, <span class="mono">ligand_only</span> y <span class="mono">oligomer_only</span>, junto con controles reales de pesos aleatorios en PyTorch.</p>
    <ul>
      <li><strong>Causalidad espacial inequívoca:</strong> restaurar el contexto físico produce un cambio de <strong>{_fmt_f(m7['val_holo_causal_dll_shift_near_minus_distal'], 3, True)} nats</strong> en ≤5 Å frente a &gt;10 Å emparejados por RSA (p={_fmt_f(m7['val_cluster_label_shuffle_p'], 5)}, IC95 [{_fmt_f(m7['val_cluster_ci95_low'], 3)}, {_fmt_f(m7['val_cluster_ci95_high'], 3)}], R² lift=<strong>{_fmt_f(m7['composition_null_r2_lift'], 3, True)}</strong>), frente a solo <strong>{_fmt_f(m7['random_weights_untrained_mean'], 3)}</strong> en pesos aleatorios y exactamente <strong>0.00000000</strong> en <span class="mono">ProteinMPNN ligand_only</span>.</li>
      <li><strong>Efecto de doble filo según el ensayo:</strong> añadir ligandos empuja hacia abajo la puntuación predicha en sitios de contacto (sesgo medio en función: <span class="mono">{_fmt_f(m7['val_func_lig_bias_apo'], 3, True)} → {_fmt_f(m7['val_func_lig_bias_holo'], 3, True)}</span>). Eso <em>reduce</em> el error en actividad/unión (<span class="mono">CP2C9</span>, <span class="mono">HXK4</span>, <span class="mono">OXDA</span>) pero lo <em>empeora</em> en expresión/estabilidad. Sin embargo, al incluir los 27 clústeres funcionales vs 16 de plegamiento en validación (incluido <span class="mono">SPIKE_SARS2</span>), el test bilateral global dio p={_fmt_f(m7['val_func_vs_stab_derr_perm_p'], 4)} (sin <span class="mono">SPIKE_SARS2</span>: Δ={_fmt_f(no_spike_d, 3, True)}, p={_fmt_f(no_spike_p, 4)}).</li>
      <li><strong>Auditoría LOCO:</strong> Δ|ΔLL| se mantiene entre <strong>{_fmt_f(loco7_dll['min'], 3)}</strong> y <strong>{_fmt_f(loco7_dll['max'], 3)}</strong> nats; la disociación funcional−estabilidad entre <strong>{_fmt_f(loco7_dis['min'], 3)}</strong> y <strong>{_fmt_f(loco7_dis['max'], 3)}</strong> (peor al quitar <span class="mono">{_esc(loco7_dis['min_when_dropping'])}</span>).</li>
    </ul>
    <div class="fig-box">
      <img src="{figs['fig1']}" alt="Intervención causal LigandMPNN vs ProteinMPNN" onclick="openLb(this.src)">
      <div class="caption">Figura 1. (A) Desplazamiento causal emparejado por RSA en validación para condiciones <em>holo</em>, <em>ligand_only</em> y <em>oligomer_only</em> frente a pesos aleatorios y el control negativo arquitectónico exacto de ProteinMPNN. (B) Efecto asimétrico en las 5 proteínas emparejadas de validación. Haz clic para ampliar.</div>
    </div>
  </section>

  <!-- CS08 -->
  <section class="card">
    <h3>cs08 · Mediación por colapso de gaps MSA en regiones desordenadas (IDRs) <span class="badge b-pass">CORROBORADA (5/5)</span></h3>
    <p>Al corregir la lectura de archivos <span class="mono">.a2m</span> de ancho fijo en ProteinGym v1.3 (preservando tanto columnas en mayúsculas como residuos reales en minúsculas no-<em>focus</em>), logramos cobertura del <strong>100.00% (44,807/44,807 sitios, 100.00% coincidencia exacta de aminoácido WT)</strong>. El 8.87% de los sitios eran columnas en minúsculas.</p>
    <ul>
      <li><strong>La causa es el alineamiento, no el desorden intrínseco:</strong> incluso <em>dentro</em> de regiones bien estructuradas (<span class="mono">pLDDT ≥ 70</span>), las columnas con gaps ≥50% dan a <span class="mono">ESMC-600M</span> una ventaja emparejada de <strong>{_fmt_f(m8['val_struct_highgap_minus_lowgap_esmc_over_gemme'], 3, True)}</strong> sobre <span class="mono">GEMME</span> (p={_fmt_f(m8['val_cluster_label_shuffle_p'], 5)}, n=49 clústeres; LOCO [{_fmt_f(loco8['min'], 3)}, {_fmt_f(loco8['max'], 3)}]), replicada con <strong>EVE ({_fmt_f(m8['val_struct_highgap_minus_lowgap_esmc_over_eve'], 3, True)})</strong> y <strong>ESM2-650M ({_fmt_f(m8['val_struct_highgap_minus_lowgap_esm2_over_gemme'], 3, True)})</strong>.</li>
      <li><strong>El efecto residual de IDR se desploma:</strong> en columnas bien alineadas (gaps &lt;20%), la diferencia IDR − estructurado cae a <strong>{_fmt_f(m8['val_idr_lowgap_minus_struct_lowgap_esmc_over_gemme'], 3, True)}</strong> (p={_fmt_f(m8['val_idr_lowgap_minus_struct_lowgap_p'], 3)}, LOCO [{_fmt_f(loco8_res['min'], 3)}, {_fmt_f(loco8_res['max'], 3)}]), por debajo del umbral preregistrado de 0.08.</li>
      <li><strong>Explicación de Campaña 1:</strong> las IDRs terminales (alta tasa de gaps) favorecen a ESMC ({_fmt_f(m8['val_idr_terminal_adv_esmc_gemme'], 3, True)}), mientras que las IDRs internas bien cubiertas no ({_fmt_f(m8['val_idr_internal_adv_esmc_gemme'], 3, True)}).</li>
    </ul>
    <div class="fig-box">
      <img src="{figs['fig2']}" alt="Mediación por gaps MSA en IDRs" onclick="openLb(this.src)">
      <div class="caption">Figura 2. (A) Diseño factorial 2×2 en validación: la ventaja de ESMC-600M sobre GEMME salta únicamente cuando los gaps son ≥50%, tanto en IDR como en estructura ordenada. (B) Contrastes emparejados por clúster y control simétrico de pesos aleatorios secuencia-vs-secuencia. Haz clic para ampliar.</div>
    </div>
  </section>

  <!-- CS09 -->
  <section class="card">
    <h3>cs09 · Sesgo por constricción génica (gnomAD v4.1) en ClinVar <span class="badge b-part">REFUTADA EN p(LOEUF)=0.060</span></h3>
    <p>Se anotaron <strong>34,636 variantes ClinVar (1,847 genes)</strong> con métricas de constricción poblacional <strong>gnomAD v4.1</strong> (89.8% mapeado) y sensibilidad a dosis <strong>ClinGen</strong> (49.9% mapeado), y se calculó la línea base benigna LOO estrictamente aislada dentro de cada split.</p>
    <ul>
      <li><strong>Inflación de benignas en genes constreñidos:</strong> en validación (664 genes, 198 clústeres independientes con ≥5 benignas profundas), el exceso <span class="mono">Evo 2 − Proteína</span> sobre variantes <em>benignas</em> correlaciona con <strong>mis_z (ρ={_fmt_f(m9['val_benign_diff_vs_mis_z_rho'], 3, True)}, p={_fmt_f(m9['val_benign_diff_vs_mis_z_p'], 3)})</strong> y con <strong>LOEUF (−ρ={_fmt_f(m9['val_benign_diff_vs_loeuf_neg_rho'], 3)}, R² lift={_fmt_f(m9['composition_null_r2_lift'], 3, True)}, p={_fmt_f(m9['composition_null_p'], 3)})</strong>, mientras que los modelos de proteína son planos (LOEUF −ρ={_fmt_f(m9['val_prot_ben_vs_loeuf_neg_rho'], 3, True)}). La varianza entre genes en benignas es mayor en Evo 2 ({_fmt_f(m9['val_benign_between_gene_r2_evo2'], 3)}) que en proteína ({_fmt_f(m9['val_benign_between_gene_r2_prot'], 3)}).</li>
      <li><strong>Asimetría al descontar el gen:</strong> restar la media benigna LOO reduce ligeramente el AUROC de Evo 2 ({_fmt_f(m9['val_auroc_evo2_raw'], 4)} → {_fmt_f(m9['val_auroc_evo2_benign_loo_deconf'], 4)}) pero <em>mejora</em> el de proteína ({_fmt_f(m9['val_auroc_prot_raw'], 4)} → {_fmt_f(m9['val_auroc_prot_benign_loo_deconf'], 4)}), generando una asimetría de <strong>+{_fmt_f(m9['val_deconf_auroc_asymmetry_prot_minus_evo2'], 4)}</strong>.</li>
      <li><strong>Por qué quedó refutada preregistradamente:</strong> la permutación estricta a nivel de clúster de homología génica para LOEUF arrojó <strong>p={_fmt_f(m9['val_cluster_label_shuffle_p'], 4)}</strong> (bordeando el límite 0.05; LOCO −ρ [{_fmt_f(loco9_l['min'], 3)}, {_fmt_f(loco9_l['max'], 3)}], mis_z [{_fmt_f(loco9_m['min'], 3)}, {_fmt_f(loco9_m['max'], 3)}]). En análisis de sensibilidad con ≥3 benignas por gen (n=942 genes, 320 clústeres), LOEUF alcanza −ρ=<strong>{_fmt_f(aud['cs09_audit']['min_benign_sensitivity']['n_ben_ge_3']['diff_vs_loeuf_neg_rho'], 3)}</strong> (<span class="mono">p={_fmt_f(aud['cs09_audit']['min_benign_sensitivity']['n_ben_ge_3']['diff_vs_loeuf_p'], 4)}</span>) y mis_z ρ=<strong>{_fmt_f(aud['cs09_audit']['min_benign_sensitivity']['n_ben_ge_3']['diff_vs_mis_z_rho'], 3, True)}</strong> (<span class="mono">p={_fmt_f(aud['cs09_audit']['min_benign_sensitivity']['n_ben_ge_3']['diff_vs_mis_z_p'], 4)}</span>).</li>
    </ul>
    <div class="fig-box">
      <img src="{figs['fig3']}" alt="Sesgo génico de Evo 2 en variantes benignas" onclick="openLb(this.src)">
      <div class="caption">Figura 3. (A) Sesgo medio (pct Evo 2 − pct Proteína) en variantes benignas profundas frente a gnomAD v4.1 LOEUF por clúster de homología génica. (B) Efecto asimétrico de restar la línea base benigna LOO del gen sobre el AUROC global. Haz clic para ampliar.</div>
    </div>
    <h4 style="margin:14px 0 6px;font-size:14px;">Ejemplos reales en validación: genes constreñidos (LOEUF &lt; 0.5) con mayor inflación benigna en Evo 2</h4>
    <table>
      <thead>
        <tr>
          <th>Gen</th><th>n benignas (&gt;10 pb)</th><th>pct Evo 2</th><th>pct Proteína</th><th>Sesgo (Evo2−Prot)</th><th>LOEUF</th><th>mis_z</th><th>ClinGen HI</th>
        </tr>
      </thead>
      <tbody>{gene_rows}</tbody>
    </table>
  </section>

  <!-- CS10 -->
  <section class="card">
    <h3>cs10 · <em>Splicing</em> críptico exónico profundo (MaxEntScan) y GoF/DN <span class="badge b-fail">REFUTADA LIMPIAMENTE (3/5)</span></h3>
    <p>Se ejecutó <strong>MaxEntScan puro en Python</strong> (5' 9-mer y 3' 23-mer) sobre transcritos canónicos <strong>GENCODE v46</strong> con <strong>100.00% de coincidencia exacta de base de referencia (34,402/34,402)</strong>. El control positivo en límites canónicos ≤3 pb funcionó exactamente como dicta la biología (<span class="mono">ΔMaxEnt5 = {_fmt_f(m10['val_pos_ctrl_splice3bp_delta_maxent5'], 3)}</span>, n={m10['val_pos_ctrl_splice3bp_n']}).</p>
    <div class="callout callout-red">
      <strong>Resultado negativo honesto:</strong> fuera de los bordes de exón (&gt;10 pb), ni la creación de motivos crípticos locales (MaxEntScan) ni la etiqueta de mecanismo no-LoF de Gerasimavicius 2022 explican por qué Evo 2 supera a los modelos de proteína. Aunque la razón cruda frente a benignas fue OR={_fmt_f(m10['val_or_dna_win_vs_benign'], 2)} (3.43% vs 1.96%), no sobrevive a la permutación por clúster (<span class="mono">p={_fmt_f(m10['val_cluster_label_shuffle_p'], 3)}</span>), no se diferencia de <span class="mono">Prot_win</span> (<span class="mono">OR={_fmt_f(m10['val_or_dna_win_vs_prot_win'], 2)}, p={_fmt_f(m10['val_fisher_p_dna_win_vs_prot_win'], 3)}</span>) y su <span class="mono">R² lift</span> es negativo (<span class="mono">{_fmt_f(m10['composition_null_r2_lift'], 4)}</span>). La señal continua (AUROC={_fmt_f(m10['val_continuous_gain_auroc_path_vs_ben'], 3)}) es plana. <em>Hallazgo exploratorio post-hoc para Campaña 3:</em> al separar donadores 5' de aceptores 3', los donadores crípticos 5' (<span class="mono">alt≥6, Δ≥2</span>) mostraron OR=<strong>{_fmt_f(aud['cs10_audit']['donor_vs_acceptor_ge6']['5ss_ge6']['or'], 2)}</strong> (<span class="mono">p=9e-6</span>) frente a aceptores 3' completamente nulos (OR={_fmt_f(aud['cs10_audit']['donor_vs_acceptor_ge6']['3ss_ge6']['or'], 2)}, <span class="mono">p=0.866</span>).
    </div>
    <div class="fig-box">
      <img src="{figs['fig4']}" alt="Auditoría de splicing críptico exónico profundo" onclick="openLb(this.src)">
      <div class="caption">Figura 4. (A) Tasas de creación de sitios crípticos funcionales (MaxEntScan alt≥5/6 y Δ≥2) en variantes exónicas profundas (&gt;10 pb). (B) Proporción de genes no-LoF (GoF/DN) en el subconjunto Gerasimavicius 2022 (58 genes en validación). Haz clic para ampliar.</div>
    </div>
  </section>

  <!-- CS11 -->
  <section class="card">
    <h3>cs11 · Doble disociación entre ensayo experimental y evolución <span class="badge b-part">REFUTADA EN R² GLOBAL</span></h3>
    <p>Al comparar el núcleo hidrofóbico enterrado (RSA &lt; 0.15, no funcional, pLDDT ≥ 70) frente a los sitios funcionales/holo a lo largo de los 5 tipos de ensayo de ProteinGym v1.3 en validación (24,967 sitios), emerge una <strong>doble disociación biofísica espectacular</strong>:</p>
    <ul>
      <li><strong>Inversión de ganador en el núcleo enterrado:</strong> en ensayos de <em>Estabilidad</em> gana <strong>ESM-IF1</strong> ({_fmt_f(m11['val_stab_core_adv_mean'], 3, True)}), mientras que en <em>Actividad / Fitness org.</em> gana <strong>GEMME</strong> ({_fmt_f(m11['val_actfit_core_adv_mean'], 3, True)}). Brecha neta: <strong>{_fmt_f(m11['val_core_adv_gemme_esmif1_actfit_minus_stab'], 3, True)}</strong> (p={_fmt_f(m11['val_cluster_label_shuffle_p'], 5)}, LOCO [{_fmt_f(loco11['min'], 3)}, {_fmt_f(loco11['max'], 3)}]).</li>
      <li><strong>Desacoplamiento experimental de sitios funcionales:</strong> la interacción <span class="mono">(func−core) Estab − (func−core) ActFit</span> alcanza <strong>{_fmt_f(m11['val_func_vs_core_z_dms_stab_minus_actfit'], 3, True)} z</strong> (p={_fmt_f(m11['val_func_vs_core_z_dms_perm_p'], 5)}), y el núcleo en <em>Estabilidad</em> es <strong>{_fmt_f(m11['val_stab_core_z_dms_minus_gemme'], 3, True)} z</strong> más severo que lo predicho por evolución (p={_fmt_f(m11['val_stab_core_z_dms_minus_gemme_p'], 5)}).</li>
      <li><strong>Diagnóstico honesto del fallo en R² global:</strong> la interacción añadió <span class="mono">R² lift = 0.00054</span> (p=0.0020) sobre los 24,967 sitios —por debajo del umbral preregistrado 0.005— porque la señal se concentra en el subconjunto enterrado ({core_r2['n_val_core_sites']} sitios, donde el lift sobre geometría es <strong>{_fmt_f(core_r2['r2_lift_inside_core'], 4, True)}</strong>).</li>
    </ul>
    <div class="fig-box">
      <img src="{figs['fig5']}" alt="Doble disociación entre ensayo experimental y evolución" onclick="openLb(this.src)">
      <div class="caption">Figura 5. (A) Ventaja de GEMME sobre ESM-IF1 en el núcleo enterrado según el tipo de lectura experimental DMS. (B) Contraste intra-proteína en las proteínas emparejadas de validación: el mismo residuo mutado castiga más la actividad en sitios funcionales y más la expresión en el núcleo. Haz clic para ampliar.</div>
    </div>
    <h4 style="margin:14px 0 6px;font-size:14px;">Proteínas emparejadas reales en validación (cs07 y cs11 combinados)</h4>
    <table>
      <thead>
        <tr>
          <th>UniProt_ID</th><th>Sitios ≤5 Å (cs07)</th><th>Δerr Actividad (cs07)</th><th>Δerr Expresión (cs07)</th><th>Núcleo z_act−z_exp (cs11)</th><th>Func. z_act−z_exp (cs11)</th>
        </tr>
      </thead>
      <tbody>{paired_rows_html}</tbody>
    </table>
  </section>

  <section class="card">
    <h2>Impacto práctico y preguntas abiertas para la Campaña 3</h2>
    <div class="grid-2">
      <div class="impact-card">
        <h4>1. Ingeniería de proteínas con contexto holo</h4>
        <p>Añadir ligandos en LigandMPNN corrige el sesgo en función (+1.42 nats localizados), pero <strong>puede degradar predicciones de estabilidad/expresión</strong>. Nunca uses puntuaciones <em>holo</em> para filtrar variantes termoestabilizantes sin separar el eje de plegamiento.</p>
      </div>
      <div class="impact-card">
        <h4>2. Comparativas justas pLM vs MSA</h4>
        <p>Antes de afirmar que un pLM "entiende mejor el desorden", reporta la fracción de gaps y el estatus mayúscula/minúscula del alineamiento. En columnas bien alineadas, la ventaja sobre GEMME/EVE prácticamente desaparece.</p>
      </div>
      <div class="impact-card">
        <h4>3. Interpretación clínica de variantes</h4>
        <p>Evaluar Evo 2 en ClinVar sin descontar el nivel de constricción del gen (<span class="mono">gnomAD</span>) infla falsos positivos benignos en genes constreñidos. Calibrar con variantes benignas intra-gen beneficia especialmente a los modelos de proteína.</p>
      </div>
      <div class="impact-card">
        <h4>4. Próximo paso (Campaña 3)</h4>
        <p>El residuo <strong>exónico profundo de Evo 2</strong> sigue sin explicarse por MaxEntScan local ni por GoF/DN. Las fuentes más prometedoras (que requieren GPU o credenciales) son <strong>SpliceAI</strong> completo, <strong>reguladores ESE/ESS / branchpoints</strong> e <strong>inspección SAE directa de Evo 2</strong>.</p>
      </div>
    </div>
  </section>

</main>

<footer>
  <div class="wrap">
    <strong>Reproducibilidad determinista:</strong> regenerable de principio a fin mediante <span class="mono">bash scripts/campaign02/reproduce_campaign02.sh</span>. Todos los datos brutos y pesos de modelos permanecen fuera de Git con manifiesto SHA-256 en <span class="mono">data/raw/download_manifest_c2.json</span> (11 fuentes públicas). Protocolo <span class="mono">protocol/PROTOCOL.md</span> v1.0.0 intacto.
  </div>
</footer>

<div id="lb" onclick="this.classList.remove('open')">
  <img id="lb-img" src="" alt="Figura ampliada">
</div>
<script>
  function openLb(src) {{
    document.getElementById('lb-img').src = src;
    document.getElementById('lb').classList.add('open');
  }}
  document.addEventListener('keydown', function(e) {{
    if (e.key === 'Escape') document.getElementById('lb').classList.remove('open');
  }});
</script>
</body>
</html>
"""


def main() -> int:
    repo_root = find_repo_root(Path(__file__).resolve())
    rep_dir = repo_root / "reports" / "campaign02"
    fig_dir = rep_dir / "figures"
    summary = json.loads((rep_dir / "summary_tables.json").read_text(encoding="utf-8"))
    figs = {
        "fig1": _b64_png(fig_dir / "fig1_cs07_causal_holo_mpnn.png"),
        "fig2": _b64_png(fig_dir / "fig2_cs08_idr_msa_gap_mediation.png"),
        "fig3": _b64_png(fig_dir / "fig3_cs09_clinvar_gene_prior.png"),
        "fig4": _b64_png(fig_dir / "fig4_cs10_cryptic_splice_and_gof.png"),
        "fig5": _b64_png(fig_dir / "fig5_cs11_assay_vs_evolution.png"),
    }
    html_out = _build_html(summary, figs)
    out_path = rep_dir / "campaign_02_visual_report.html"
    out_path.write_text(html_out, encoding="utf-8")
    print(f"Wrote {out_path} ({len(html_out.encode('utf-8')):,} bytes)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
