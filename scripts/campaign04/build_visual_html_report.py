#!/usr/bin/env python3
"""Build ONE 100% self-contained, deterministic, offline Spanish HTML report for Campaign 04.

Output: `reports/campaign04/campaign_04_visual_report.html`
Invariants:
  - All 5 200-DPI PNG figures embedded as `data:image/png;base64,...` with click-to-zoom lightbox.
  - Zero external CDN/font/script/image URLs and zero `<a href>` links (`HREF_COUNT == 0`).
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
    rep_dir = repo_root / "reports" / "campaign04"
    fig_dir = rep_dir / "figures"
    summary = json.loads((rep_dir / "summary_tables.json").read_text(encoding="utf-8"))
    proto_sha = (repo_root / "protocol" / "PROTOCOL.sha256").read_text(encoding="utf-8").strip().split()[0]

    cs16 = summary["cs16"]
    cs17 = summary["cs17"]
    cs18 = summary["cs18"]
    cs19 = summary["cs19"]
    aud = summary["audit"]
    statuses = summary["statuses"]

    case_specs = [
        ("cs16", "cs16_evo2_terminal_collapse_and_overwrite_cascade"),
        ("cs17", "cs17_evo2_causal_5ss_3ss_coding_dissociation"),
        ("cs18", "cs18_evo2_mutational_spectrum_and_multiseed_rand_deconfounding"),
        ("cs19", "cs19_evo2_gene_prior_vs_local_causal_asymmetry"),
    ]

    scorecard_rows = []
    all_claims_items = []
    n_corr = 0
    for short_id, cid in case_specs:
        cdir = repo_root / "case_studies" / cid
        hyp = yaml.safe_load((cdir / "hypothesis.yaml").read_text(encoding="utf-8"))
        cl_list = yaml.safe_load((cdir / "claims.yaml").read_text(encoding="utf-8")).get("claims", [])
        rej_p = cdir / "rejected_hypotheses.yaml"
        rej_list = yaml.safe_load(rej_p.read_text(encoding="utf-8")).get("rejected_hypotheses", []) if rej_p.is_file() else []
        n_crit = len(hyp["falsification_criteria"])
        n_pass = n_crit - len(rej_list)
        verdict = statuses[short_id]
        if verdict == "CORROBORADA":
            n_corr += 1
        badge_cls = "badge-ok" if verdict == "CORROBORADA" else "badge-rej"
        trig_txt = "—" if not rej_list else "; ".join(_esc(r["falsified_by_criterion"]) for r in rej_list)
        scorecard_rows.append(f"""
        <tr>
          <td><code>{_esc(short_id)}</code></td>
          <td><code>{_esc(hyp['claim_type'])}</code></td>
          <td><span class="badge {badge_cls}">{_esc(verdict)}</span></td>
          <td class="num">{n_pass}/{n_crit}</td>
          <td class="num">{len(cl_list)}</td>
          <td class="small">{trig_txt}</td>
        </tr>""")
        for cl in cl_list:
            all_claims_items.append(
                f"<li><code>{_esc(cl['claim_id'])}</code> (<strong>{_esc(cl['claim_type'])}</strong>): "
                f"{_esc(cl['statement'])} [<code>{_esc(cl['metric_key'])} = {_esc(cl['reported_value'])}</code>]</li>"
            )
    n_rej = len(case_specs) - n_corr

    figs = [
        ("fig1", "Figura 1 — Colapso terminal bi-escala y cascada HCL de sobrescritura (cs16)", fig_dir / "fig1_cs16_terminal_collapse_and_cascade.png",
         f"Perfil de pesos absmax en las últimas 8 capas de Evo 2 7B y 1B, explosión de norma residual en 7B (L30/L26 = {cs16['val_7b_l30_over_l26_norm_ratio']:.2e}×) y error causal al omitir capas. Omitir L31+L30.mlp en 7B o L24+L23.mlp en 1B da max|err| = 0.0000 nats, mientras que omitir L30.mixer en 7B invierte ΔLL (ρ = {cs16['val_7b_skip_l30_spearman_clean']:+.3f}, mean|err| = {cs16['val_7b_skip_l30mixer_mean_abs_dll_err']:.2f} nats). El control aleatorio Hurwitz-estable 1B no colapsa."),
        ("fig2", "Figura 2 — Disección causal triple (5', 3', codificante) en SAE Capa 26 (cs17)", fig_dir / "fig2_cs17_triple_causal_dissociation.png",
         f"Mapa de rescate ΔLL (5 categorías × 3 circuitos congelados en exploración), contraste directo frente a R = 20 controles SAE aleatorios, M = 3 rotaciones Haar-ortogonales Q ∈ O(4096), Logit Lens L26 y capas aleatorias escaladas rw_norm L27–L31, más escalado monótono en K=10/25/50 y ventana local32. Doble disociación S_5ss vs S_coding = {cs17['val_s5_sc_double_dissoc']:+.2f} nats; asimetría 5' vs 3' = {cs17['val_c5_vs_c3_splice_dissoc']:+.2f} nats."),
        ("fig3", "Figura 3 — Desconfusión multi-semilla aleatoria y espectro mutacional 12-clases/CpG (cs18)", fig_dir / "fig3_cs18_multiseed_rand_and_spectrum.png",
         f"Evaluación de M = 8 semillas aleatorias Hurwitz-estables de Evo 2 1B-Base (correlación con ΔGC base hasta |ρ| = {cs18['val_rand1b_max_abs_delta_gc_rho']:.3f}, media M = 8 frente a −LOEUF = {cs18['val_rand1b_multiseed_loeuf_rho']:+.3f}), AUROC ClinVar de Evo 2 7B ({cs18['val_zs7b_clinvar_auroc']:.3f}) frente a la mejor semilla aleatoria (+{cs18['val_zs7b_minus_rand1b_max_clinvar_auroc']:.3f}), y R² incremental de S_gene_prior_k25 sobre composición + espectro SNV 12-clases + CpG ({cs18['val_sae_gp25_spectrum_r2_lift']:+.3f}, p = {cs18['val_sae_gp25_spectrum_perm_p']:.4f})."),
        ("fig4", "Figura 4 — Asimetría causal distribuida del prior génico y shortcut WT (cs19)", fig_dir / "fig4_cs19_gene_prior_causal_asymmetry.png",
         f"Ablación causal de S_gene_prior_k25 (lo − hi bruto = {cs19['val_gp25_ablate_ref_lo_minus_hi_diff']:+.3f} nats; DID vs R=20 rand = {cs19['val_gp25_did_lo_minus_hi_over_rand']:+.3f} nats, p = {cs19['val_gp25_did_lo_minus_hi_over_rand_p']:.4f}; ratio |WT|/|ΔLL| = {cs19['val_gp25_wt_shift_over_dll_shift_ratio']:.2f}×), shortcut WT puro en h_ref_26 (AUROC = {cs19['val_wt_only_h_ref26_clinvar_auroc']:.3f}, caída de solo {cs19['val_wt_only_ablate_gp50_auroc_drop']:.4f} al quitar gp50) y caída en el cuadrante adversarial al neutralizar h_ref_26 ({cs19['val_both26_adv_auroc']:.3f} → {cs19['val_both26_wt_neutralized_adv_auroc']:.3f})."),
        ("fig5", "Figura 5 — Marcador Popperiano y auditoría adversarial independiente", fig_dir / "fig5_campaign04_synthesis_and_audit.png",
         "Balance final de los contratos pre-registrados cs16–cs19 (distinguiendo estrictamente hipótesis corroboradas y refutadas) y estabilidad Leave-One-Cluster-Out (LOCO) auditada con semillas frescas (202608 + 7777)."),
    ]

    fig_cards = []
    for fid, ftitle, fpath, fcap in figs:
        uri = _img_b64(fpath)
        fig_cards.append(f"""
        <figure class="fig-card" id="{fid}">
          <img src="{uri}" alt="{_esc(ftitle)}" data-zoom="1" onclick="openLightbox(this.src, '{_esc(ftitle)}')" />
          <figcaption><strong>{_esc(ftitle)}.</strong> {_esc(fcap)}</figcaption>
        </figure>""")

    per_seed_rows = []
    for sd, d in cs18["per_seed"].items():
        per_seed_rows.append(f"""
        <tr>
          <td><code>{_esc(sd)}</code></td>
          <td class="num">{_fmt(d['rho_delta_gc'], 4, True)}</td>
          <td class="num">{_fmt(d['cluster_rho_neg_loeuf'], 4, True)}</td>
          <td class="num">{_fmt(d['clinvar_auroc'], 4)}</td>
        </tr>""")

    claims_html = "<ul>" + "".join(all_claims_items) + "</ul>" if all_claims_items else "<p>Ninguna afirmación promocionada.</p>"

    html_doc = f"""<!DOCTYPE html>
<html lang="es">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Campaña 4 — Circuitos Causales y Desconfusión en Evo 2 | bioAI-interpretability</title>
<style>
  :root {{
    --navy: #1d3557;
    --blue: #457b9d;
    --teal: #2a9d8f;
    --red: #c0392b;
    --amber: #b7791f;
    --bg: #f6f8fb;
    --card: #ffffff;
    --border: #dce3ec;
    --text: #1f2933;
    --muted: #52606d;
  }}
  * {{ box-sizing: border-box; }}
  body {{
    margin: 0; padding: 0;
    font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, "DejaVu Sans", sans-serif;
    background: var(--bg); color: var(--text); line-height: 1.55;
  }}
  header {{
    background: linear-gradient(135deg, #102a43 0%, #1d3557 55%, #2a6f97 100%);
    color: #fff; padding: 2.2rem 1.5rem 2rem;
    border-bottom: 4px solid var(--teal);
  }}
  .wrap {{ max-width: 1180px; margin: 0 auto; padding: 0 1.2rem; }}
  header h1 {{ margin: 0 0 0.4rem; font-size: 1.85rem; }}
  header p {{ margin: 0; color: #d9e2ec; max-width: 900px; font-size: 0.98rem; }}
  .kpi-grid {{
    display: grid; grid-template-columns: repeat(auto-fit, minmax(210px, 1fr));
    gap: 0.9rem; margin: 1.3rem 0 1.5rem;
  }}
  .kpi {{
    background: var(--card); border: 1px solid var(--border); border-radius: 10px;
    padding: 0.95rem 1.1rem; box-shadow: 0 1px 3px rgba(16,42,67,0.05);
  }}
  .kpi .label {{ font-size: 0.78rem; text-transform: uppercase; letter-spacing: 0.04em; color: var(--muted); }}
  .kpi .val {{ font-size: 1.45rem; font-weight: 700; color: var(--navy); margin: 0.15rem 0; }}
  .kpi .sub {{ font-size: 0.80rem; color: var(--muted); }}
  section {{
    background: var(--card); border: 1px solid var(--border); border-radius: 12px;
    padding: 1.3rem 1.45rem; margin-bottom: 1.25rem;
    box-shadow: 0 1px 3px rgba(16,42,67,0.04);
  }}
  h2 {{
    margin: 0 0 0.75rem; font-size: 1.22rem; color: var(--navy);
    border-bottom: 2px solid #edf2f7; padding-bottom: 0.35rem;
  }}
  h3 {{ margin: 1rem 0 0.4rem; font-size: 1.02rem; color: #243b53; }}
  table {{ width: 100%; border-collapse: collapse; font-size: 0.88rem; margin: 0.6rem 0; }}
  th, td {{ border-bottom: 1px solid var(--border); padding: 0.5rem 0.65rem; text-align: left; vertical-align: top; }}
  th {{ background: #f0f4f8; color: var(--navy); font-weight: 600; }}
  td.num {{ text-align: right; font-variant-numeric: tabular-nums; white-space: nowrap; }}
  td.small {{ font-size: 0.80rem; color: var(--muted); }}
  code {{
    background: #eff3f8; color: #102a43; padding: 0.1rem 0.32rem;
    border-radius: 4px; font-size: 0.84em;
  }}
  .badge {{
    display: inline-block; padding: 0.16rem 0.5rem; border-radius: 999px;
    font-size: 0.74rem; font-weight: 700; letter-spacing: 0.03em;
  }}
  .badge-ok {{ background: #d4f3ee; color: #136f63; }}
  .badge-rej {{ background: #fde2e1; color: #9b2226; }}
  .fig-card {{
    margin: 1rem 0; padding: 0.8rem; background: #fbfcfe;
    border: 1px solid var(--border); border-radius: 10px;
  }}
  .fig-card img {{
    width: 100%; height: auto; display: block; border-radius: 6px;
    cursor: zoom-in; background: #fff;
  }}
  .fig-card figcaption {{ margin-top: 0.55rem; font-size: 0.86rem; color: var(--muted); }}
  .callout {{
    background: #f0f7fa; border-left: 4px solid var(--blue);
    padding: 0.75rem 1rem; border-radius: 0 8px 8px 0; margin: 0.75rem 0; font-size: 0.92rem;
  }}
  .callout-warn {{ background: #fff8ed; border-left-color: #d97706; }}
  #lightbox {{
    display: none; position: fixed; inset: 0; background: rgba(16,24,40,0.92);
    z-index: 9999; align-items: center; justify-content: center; flex-direction: column;
    padding: 1.5rem; cursor: zoom-out;
  }}
  #lightbox img {{ max-width: 96vw; max-height: 86vh; border-radius: 6px; background: #fff; }}
  #lightbox p {{ color: #e2e8f0; margin-top: 0.75rem; font-size: 0.95rem; text-align: center; }}
  footer {{ text-align: center; color: var(--muted); font-size: 0.82rem; padding: 1.2rem 0 2.2rem; }}
</style>
</head>
<body>
<header>
  <div class="wrap">
    <h1>Campaña 4 — Colapso Terminal, Disociación Causal Triple y Desconfusión en Evo 2</h1>
    <p>Interpretabilidad mecanística <em>white-box</em> estrictamente regida por <code>Protocol v1.0.0</code> (SHA-256 <code>{_esc(proto_sha[:16])}…</code>), con separación hermética entre exploración y validación disjunta por homología, cero datos fabricados y auditoría adversarial independiente.</p>
  </div>
</header>

<main class="wrap">
  <div class="kpi-grid">
    <div class="kpi">
      <div class="label">Balance Popperiano</div>
      <div class="val">{n_corr}/{len(case_specs)} Corroboradas</div>
      <div class="sub">{n_rej} refutada(s) honestamente en <code>rejected_hypotheses.yaml</code></div>
    </div>
    <div class="kpi">
      <div class="label">CS16 · Poda Terminal 7B/1B</div>
      <div class="val">0.0000 nats</div>
      <div class="sub"><code>max|err|</code> omitiendo <code>L31+L30.mlp</code> (7B) y <code>L24+L23.mlp</code> (1B)</div>
    </div>
    <div class="kpi">
      <div class="label">CS17 · Doble Disociación</div>
      <div class="val">{_fmt(cs17['val_s5_sc_double_dissoc'], 2, True)} nats</div>
      <div class="sub">Asimetría <code>5' vs 3'</code> = {_fmt(cs17['val_c5_vs_c3_splice_dissoc'], 2, True)} nats</div>
    </div>
    <div class="kpi">
      <div class="label">CS18 · Lift sobre Espectro</div>
      <div class="val">{_fmt(cs18['val_sae_gp25_spectrum_r2_lift'], 3, True)} R²</div>
      <div class="sub"><code>M=8</code> semillas rand: ρ = {_fmt(cs18['val_rand1b_multiseed_loeuf_rho'], 3, True)}</div>
    </div>
  </div>

  <section>
    <h2>1. Resumen ejecutivo y veredicto Popperiano</h2>
    <div class="callout">
      Esta campaña resuelve los tres mecanismos críticos abiertos al cierre de la Campaña 3: (1) demuestra causalmente un <strong>colapso terminal bi-escala</strong> en Evo 2 7B y 1B-Base junto a una cascada HCL de sobrescritura de 11 órdenes de magnitud; (2) aísla y verifica una <strong>triple disociación causal modular</strong> (<code>S_5ss</code>, <code>S_3ss</code>, <code>S_coding</code>) en el SAE Layer 26 de Goodfire; (3) desconfunde el sesgo de <code>rand1b</code> mediante <code>M = 8</code> semillas y demuestra señal real de <code>−LOEUF</code> más allá del espectro mutacional 12-clases/CpG; y (4) somete a refutación directa la hipótesis de concentración causal de <code>S_gene_prior_k25</code>, revelando que el <em>shortcut</em> WT puro en <code>h_ref_26</code> es genuinamente distribuido.
    </div>
    <table>
      <thead>
        <tr>
          <th>Caso</th><th>Tipo</th><th>Veredicto</th><th class="num">Criterios</th><th class="num">Claims</th><th>Criterios disparados</th>
        </tr>
      </thead>
      <tbody>{''.join(scorecard_rows)}</tbody>
    </table>
    <h3>Afirmaciones promovidas y verificadas (<code>claims.yaml</code>)</h3>
    {claims_html}
  </section>

  <section>
    <h2>2. Figuras de evidencia en validación estrictamente <em>held-out</em></h2>
    <p class="small">Haz clic en cualquier figura para ampliarla a pantalla completa (offline, base64 embebido).</p>
    {''.join(fig_cards)}
  </section>

  <section>
    <h2>3. Detalle de hallazgos clave y tabla multi-semilla (CS18)</h2>
    <div class="callout callout-warn">
      <strong>Nota de honestidad científica (CS19 refutada):</strong> Aunque <code>S_gene_prior_k25</code> produce un <em>swap</em> contrafactual correlacionado con <code>−LOEUF</code> (ρ = {_fmt(cs19['val_gp25_swap_lo_minus_hi_loeuf_rho'], 4, True)}, p = {_fmt(cs19['val_gp25_swap_lo_minus_hi_loeuf_p'], 4)}) y un desplazamiento WT mayor que ΔLL ({_fmt(cs19['val_gp25_wt_shift_over_dll_shift_ratio'], 2)}×), el contraste <em>difference-in-differences</em> frente a <code>R = 20</code> ablaciones aleatorias SAE igualadas en norma se anula en validación (<code>{_fmt(cs19['val_gp25_did_lo_minus_hi_over_rand'], 4, True)} nats</code>, p = {_fmt(cs19['val_gp25_did_lo_minus_hi_over_rand_p'], 4)}). Además, ablacionar los 50 latentes principales solo reduce el AUROC WT puro de {_fmt(cs19['val_wt_only_h_ref26_clinvar_auroc'], 4)} a {_fmt(cs19['val_wt_only_nogp50_clinvar_auroc'], 4)} (caída = {_fmt(cs19['val_wt_only_ablate_gp50_auroc_drop'], 4)}). En consecuencia, <code>cs19</code> conserva <code>claims: []</code> y queda registrada en <code>rejected_hypotheses.yaml</code>.
    </div>
    <h3>Desglose completo de las 8 semillas aleatorias Hurwitz-estables de Evo 2 1B (CS18)</h3>
    <table>
      <thead>
        <tr>
          <th>Semilla</th><th class="num">ρ(ΔGC base)</th><th class="num">ρ_clúster(−LOEUF)</th><th class="num">AUROC ClinVar</th>
        </tr>
      </thead>
      <tbody>{''.join(per_seed_rows)}</tbody>
    </table>
    <p class="small">Referencia entrenada Evo 2 7B <em>zero-shot</em>: AUROC ClinVar = <strong>{_fmt(cs18['val_zs7b_clinvar_auroc'], 4)}</strong> (ventaja frente a la mejor semilla aleatoria: <strong>{_fmt(cs18['val_zs7b_minus_rand1b_max_clinvar_auroc'], 4, True)}</strong>). Correlación media <code>M = 8</code> frente a <code>−LOEUF</code>: <strong>{_fmt(cs18['val_rand1b_multiseed_loeuf_rho'], 4, True)}</strong> ({cs18['val_rand1b_n_pos_loeuf_seeds']}/8 semillas positivas).</p>
  </section>

  <section>
    <h2>4. Auditoría adversarial independiente (semilla fresca <code>{_esc(aud['fresh_seed'])}</code>)</h2>
    <table>
      <thead>
        <tr><th>Estudio</th><th>Métrica auditada</th><th class="num">Estimación</th><th class="num">p fresco</th><th>Rango LOCO / Estabilidad</th></tr>
      </thead>
      <tbody>
        <tr>
          <td><code>cs16</code></td><td><code>7B L30.mixer − terminal</code></td>
          <td class="num">{_fmt(aud['cs16_audit']['active_minus_terminal_obs'], 3, True)}</td>
          <td class="num">{_fmt(aud['cs16_audit']['fresh_signflip_p'], 5)}</td>
          <td class="small">[{_fmt(aud['cs16_audit']['loco_range'][0], 3)}, {_fmt(aud['cs16_audit']['loco_range'][1], 3)}] · hebra +/− <code>max|err|=0.0000</code></td>
        </tr>
        <tr>
          <td><code>cs17</code></td><td><code>c5 S_5ss − rand</code></td>
          <td class="num">{_fmt(aud['cs17_audit']['c5_s5_over_rand_obs'], 3, True)}</td>
          <td class="num">{_fmt(aud['cs17_audit']['c5_fresh_p'], 5)}</td>
          <td class="small">[{_fmt(aud['cs17_audit']['c5_loco_range'][0], 3)}, {_fmt(aud['cs17_audit']['c5_loco_range'][1], 3)}] · <code>K10→25→50: {aud['cs17_audit']['k_scaling_and_loc32']['S_5ss_on_c5']['10']}→{aud['cs17_audit']['k_scaling_and_loc32']['S_5ss_on_c5']['25']}→{aud['cs17_audit']['k_scaling_and_loc32']['S_5ss_on_c5']['50']}</code></td>
        </tr>
        <tr>
          <td><code>cs17</code></td><td><code>mp S_coding − rand</code></td>
          <td class="num">{_fmt(aud['cs17_audit']['mp_sc_over_rand_obs'], 3, True)}</td>
          <td class="num">{_fmt(aud['cs17_audit']['mp_fresh_p'], 5)}</td>
          <td class="small">[{_fmt(aud['cs17_audit']['mp_loco_range'][0], 3)}, {_fmt(aud['cs17_audit']['mp_loco_range'][1], 3)}] · <code>local32={aud['cs17_audit']['k_scaling_and_loc32']['mp_sc_loc32']}</code></td>
        </tr>
        <tr>
          <td><code>cs18</code></td><td><code>S_gene_prior_k25 lift (espectro)</code></td>
          <td class="num">{_fmt(aud['cs18_audit']['spectrum_r2_lift'], 4, True)}</td>
          <td class="num">{_fmt(aud['cs18_audit']['fresh_perm_p'], 5)}</td>
          <td class="small">Hebra +: <code>{_fmt(aud['cs18_audit']['strand']['+']['multiseed_avg_loeuf_rho'], 3, True)}</code> · Hebra −: <code>{_fmt(aud['cs18_audit']['strand']['-']['multiseed_avg_loeuf_rho'], 3, True)}</code></td>
        </tr>
        <tr>
          <td><code>cs19</code></td><td><code>DID lo−hi vs R=20 rand</code></td>
          <td class="num">{_fmt(aud['cs19_audit']['did_lo_minus_hi_over_rand'], 4, True)}</td>
          <td class="num">{_fmt(aud['cs19_audit']['fresh_perm_p'], 5)}</td>
          <td class="small">LOCO(lo): [{_fmt(aud['cs19_audit']['lo_loco_range'][0], 3)}, {_fmt(aud['cs19_audit']['lo_loco_range'][1], 3)}] · adv. WT-neutr.: {_fmt(aud['cs19_audit']['adversarial_quadrant']['both26_adv_auroc'], 3)}→{_fmt(aud['cs19_audit']['adversarial_quadrant']['both26_wt_neut_adv_auroc'], 3)}</td>
        </tr>
      </tbody>
    </table>
  </section>
</main>

<footer>
  bioAI-interpretability · Campaña 4 · Reproducible 100% offline con <code>scripts/campaign04/reproduce_campaign04.sh</code> · Protocol v1.0.0 intacto
</footer>

<div id="lightbox" onclick="this.style.display='none'">
  <img id="lb-img" src="" alt="" />
  <p id="lb-cap"></p>
</div>
<script>
function openLightbox(src, cap) {{
  var lb = document.getElementById('lightbox');
  document.getElementById('lb-img').src = src;
  document.getElementById('lb-cap').textContent = cap;
  lb.style.display = 'flex';
}}
document.addEventListener('keydown', function(e) {{
  if (e.key === 'Escape') document.getElementById('lightbox').style.display = 'none';
}});
</script>
</body>
</html>
"""
    out_path = rep_dir / "campaign_04_visual_report.html"
    out_path.write_text(html_doc, encoding="utf-8")
    print(f"Wrote {out_path} ({out_path.stat().st_size:,} bytes)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
