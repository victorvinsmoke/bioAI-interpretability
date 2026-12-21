#!/usr/bin/env python3
"""Independent adversarial validation audit for Campaign 02 (cs07..cs11).

Performs fresh-seed stability checks (202705, 202806), leave-one-cluster-out (LOCO)
jackknife tests, alternate biophysical threshold sensitivities, buried-core subset R^2
diagnostics, and collects real held-out validation examples for reporting.

Outputs:
  - `data/processed/campaign02/independent_validation_audit.json`
"""

from __future__ import annotations

import json
import subprocess
import sys
import tempfile
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from scipy import stats

from bioai_interp.controls import make_rng
from bioai_interp.protocol import find_repo_root


def _loco_mean(vals: dict[str, float]) -> dict[str, Any]:
    keys = sorted(vals.keys())
    if len(keys) < 3:
        return {"n_clusters": len(keys), "full_mean": None, "min": None, "max": None, "worst_dropped": None}
    arr = np.asarray([vals[k] for k in keys], dtype=np.float64)
    full = float(np.mean(arr))
    drops = []
    for i, k in enumerate(keys):
        rem = np.delete(arr, i)
        drops.append((float(np.mean(rem)), k))
    mn_val, mn_k = min(drops, key=lambda x: x[0])
    mx_val, mx_k = max(drops, key=lambda x: x[0])
    return {
        "n_clusters": len(keys),
        "full_mean": round(full, 6),
        "min": round(mn_val, 6),
        "max": round(mx_val, 6),
        "min_when_dropping": mn_k,
        "max_when_dropping": mx_k,
    }


def _loco_diff_means(a: dict[str, float], b: dict[str, float]) -> dict[str, Any]:
    ka, kb = sorted(a), sorted(b)
    if len(ka) < 3 or len(kb) < 3:
        return {"n_a": len(ka), "n_b": len(kb), "full_diff": None, "min": None, "max": None}
    aa = np.asarray([a[k] for k in ka], dtype=np.float64)
    bb = np.asarray([b[k] for k in kb], dtype=np.float64)
    full = float(np.mean(aa) - np.mean(bb))
    drops = []
    for i, k in enumerate(ka):
        drops.append((float(np.mean(np.delete(aa, i)) - np.mean(bb)), f"A:{k}"))
    for i, k in enumerate(kb):
        drops.append((float(np.mean(aa) - np.mean(np.delete(bb, i))), f"B:{k}"))
    mn_v, mn_k = min(drops, key=lambda x: x[0])
    mx_v, mx_k = max(drops, key=lambda x: x[0])
    return {
        "n_a": len(ka),
        "n_b": len(kb),
        "full_diff": round(full, 6),
        "min": round(mn_v, 6),
        "max": round(mx_v, 6),
        "min_when_dropping": mn_k,
        "max_when_dropping": mx_k,
    }


def _loco_spearman(x: np.ndarray, y: np.ndarray, labels: list[str], negate: bool = False) -> dict[str, Any]:
    m = np.isfinite(x) & np.isfinite(y)
    xv, yv = x[m], y[m]
    lv = [labels[i] for i, ok in enumerate(m) if ok]
    if xv.size < 5:
        return {"n": int(xv.size), "full_rho": None}
    sgn = -1.0 if negate else 1.0
    full = sgn * float(stats.spearmanr(xv, yv).statistic)
    drops = []
    for i, k in enumerate(lv):
        r = sgn * float(stats.spearmanr(np.delete(xv, i), np.delete(yv, i)).statistic)
        drops.append((r, k))
    mn_v, mn_k = min(drops, key=lambda z: z[0])
    mx_v, mx_k = max(drops, key=lambda z: z[0])
    return {
        "n": int(xv.size),
        "full_rho": round(full, 6),
        "min": round(mn_v, 6),
        "max": round(mx_v, 6),
        "min_when_dropping": mn_k,
        "max_when_dropping": mx_k,
    }


def _fresh_seed_checks(repo_root: Path, seeds: tuple[int, ...] = (202705, 202806)) -> dict[str, Any]:
    cases = [
        ("cs07_causal_holo_mpnn_intervention", ["val_holo_causal_dll_shift_near_minus_distal", "val_cluster_label_shuffle_p", "val_func_vs_stab_derr_dissociation", "val_func_vs_stab_derr_perm_p", "composition_null_r2_lift"]),
        ("cs08_idr_msa_gap_mediation", ["val_struct_highgap_minus_lowgap_esmc_over_gemme", "val_cluster_label_shuffle_p", "val_struct_highgap_minus_lowgap_esmc_over_eve", "val_idr_lowgap_minus_struct_lowgap_abs", "composition_null_r2_lift"]),
        ("cs09_clinvar_gene_prior_deconfounding", ["val_benign_diff_vs_loeuf_neg_rho", "val_cluster_label_shuffle_p", "val_benign_diff_vs_mis_z_rho", "val_deconf_auroc_asymmetry_prot_minus_evo2", "composition_null_r2_lift"]),
        ("cs10_deep_exonic_cryptic_splice_and_gof", ["val_or_dna_win_vs_benign", "val_cluster_label_shuffle_p", "val_or_dna_win_vs_prot_win", "composition_null_r2_lift", "val_dna_win_cryptic_ge6_rate"]),
        ("cs11_assay_vs_evolution_misalignment", ["val_core_adv_gemme_esmif1_actfit_minus_stab", "val_cluster_label_shuffle_p", "val_func_vs_core_z_dms_stab_minus_actfit", "val_stab_core_z_dms_minus_gemme", "composition_null_r2_lift"]),
    ]
    out: dict[str, Any] = {}
    with tempfile.TemporaryDirectory(prefix="c2_seed_audit_") as tmp:
        for cid, keys in cases:
            out[cid] = {}
            script = repo_root / "case_studies" / cid / "run_experiment.py"
            for sd in seeds:
                odir = Path(tmp) / cid / str(sd)
                subprocess.run([sys.executable, str(script), "--out", str(odir), "--seed", str(sd)], check=True, capture_output=True)
                met = json.loads((odir / "metrics.json").read_text(encoding="utf-8"))
                out[cid][str(sd)] = {k: met.get(k) for k in keys}
    return out


def _audit_cs07(repo_root: Path) -> dict[str, Any]:
    df = pd.read_csv(repo_root / "data/processed/campaign02/mpnn_counterfactual_sites.csv.gz")
    val = df[df["split"] == "validation"].copy()
    val["abs_dll"] = val["dll_ligandmpnn_holo_minus_apo"].abs()
    func_t = {"Activity", "Binding", "OrganismalFitness"}
    fold_t = {"Expression", "Stability"}

    near_d = val[val["cf_min_context_dist"] <= 5.0].groupby("homology_cluster")["abs_dll"].mean()
    dist_d = val[val["cf_min_context_dist"] > 10.0].groupby("homology_cluster")["abs_dll"].mean()
    sh = near_d.index.intersection(dist_d.index)
    loco_shift = _loco_mean({c: float(near_d[c] - dist_d[c]) for c in sh})

    func_cl = val[(val["cf_min_context_dist"] <= 5.0) & (val["coarse_selection_type"].isin(func_t))].groupby("homology_cluster")["derr_ligandmpnn_apo_minus_holo"].mean().to_dict()
    fold_cl = val[(val["cf_min_context_dist"] <= 5.0) & (val["coarse_selection_type"].isin(fold_t))].groupby("homology_cluster")["derr_ligandmpnn_apo_minus_holo"].mean().to_dict()
    loco_diss = _loco_diff_means(func_cl, fold_cl)

    # Check specifically dropping SPIKE_SARS2 cluster
    spike_cls = sorted(val[val["UniProt_ID"] == "SPIKE_SARS2"]["homology_cluster"].unique().tolist())
    no_spike_diff = None
    no_spike_p = None
    if spike_cls:
        sc = set(spike_cls)
        f_ns = np.asarray([v for k, v in func_cl.items() if k not in sc], dtype=np.float64)
        s_ns = np.asarray([v for k, v in fold_cl.items() if k not in sc], dtype=np.float64)
        no_spike_diff = round(float(np.mean(f_ns) - np.mean(s_ns)), 6)
        # 2-sample perm p without SPIKE
        pooled = np.concatenate([f_ns, s_ns])
        rng = make_rng(202604 + 77)
        obs = float(np.mean(f_ns) - np.mean(s_ns))
        ext = sum(1 for _ in range(4000) if float(np.mean((p := rng.permutation(pooled))[: f_ns.size]) - np.mean(p[f_ns.size :])) >= obs)
        no_spike_p = round(float((1 + ext) / 4001), 6)

    cutoffs: dict[str, Any] = {}
    for thr in (5.0, 6.0, 8.0):
        n_m = val[val["cf_min_context_dist"] <= thr].groupby("homology_cluster")["abs_dll"].mean()
        d_m = val[val["cf_min_context_dist"] > 10.0].groupby("homology_cluster")["abs_dll"].mean()
        s_c = n_m.index.intersection(d_m.index)
        fc = val[(val["cf_min_context_dist"] <= thr) & (val["coarse_selection_type"].isin(func_t))].groupby("homology_cluster")["derr_ligandmpnn_apo_minus_holo"].mean()
        sc_f = val[(val["cf_min_context_dist"] <= thr) & (val["coarse_selection_type"].isin(fold_t))].groupby("homology_cluster")["derr_ligandmpnn_apo_minus_holo"].mean()
        cutoffs[f"le_{int(thr)}A"] = {
            "n_clusters": int(len(s_c)),
            "abs_dll_near_minus_dist": round(float((n_m[s_c] - d_m[s_c]).mean()), 6),
            "func_minus_stab_derr": round(float(fc.mean() - sc_f.mean()), 6),
        }
    return {
        "loco_abs_dll_near_minus_dist": loco_shift,
        "loco_func_vs_stab_derr": loco_diss,
        "spike_sars2_clusters": spike_cls,
        "without_spike_func_vs_stab_derr": no_spike_diff,
        "without_spike_perm_p": no_spike_p,
        "distance_cutoff_sensitivity": cutoffs,
    }


def _audit_cs08(repo_root: Path) -> dict[str, Any]:
    c1 = pd.read_csv(repo_root / "data/processed/campaign01/proteingym_site_table.csv.gz")
    msa = pd.read_csv(repo_root / "data/processed/campaign02/proteingym_msa_col_features.csv.gz")
    val = c1[c1["split"] == "validation"].merge(msa, on=["DMS_id", "pos1"], how="inner")
    val["adv_esmc_over_eve"] = val["err_eve"] - val["err_esmc"]
    val["adv_esm2_over_gemme"] = val["err_gemme"] - val["err_esm2"]
    st = val[val["af2_plddt"] >= 70.0].copy()

    def _paired(col: str, thr: float = 0.50) -> dict[str, float]:
        hg = st[st["msa_col_gap_frac"] >= thr].groupby("homology_cluster")[col]
        lg = st[st["msa_col_gap_frac"] < 0.20].groupby("homology_cluster")[col]
        hm, hc = hg.mean(), hg.count()
        lm, lc = lg.mean(), lg.count()
        sh = [c for c in hm.index.intersection(lm.index) if hc[c] >= 2 and lc[c] >= 5]
        return {c: float(hm[c] - lm[c]) for c in sh}

    idr_lg = val[(val["af2_is_idr"] == 1) & (val["msa_col_gap_frac"] < 0.20)].groupby("homology_cluster")["adv_esmc_over_gemme"]
    str_lg = val[(val["af2_plddt"] >= 70.0) & (val["msa_col_gap_frac"] < 0.20)].groupby("homology_cluster")["adv_esmc_over_gemme"]
    sh_r = [c for c in idr_lg.mean().index.intersection(str_lg.mean().index) if idr_lg.count()[c] >= 2 and str_lg.count()[c] >= 5]
    res_map = {c: float(idr_lg.mean()[c] - str_lg.mean()[c]) for c in sh_r}

    gap_sens = {}
    for thr in (0.40, 0.50, 0.60):
        d = _paired("adv_esmc_over_gemme", thr)
        gap_sens[f"gap_ge_{thr:.2f}"] = {"n_clusters": len(d), "mean": round(float(np.mean(list(d.values()))), 6)}

    fl_lo = st[st["msa_col_is_focus_upper"] == 0].groupby("homology_cluster")["adv_esmc_over_gemme"]
    fl_hi = st[st["msa_col_is_focus_upper"] == 1].groupby("homology_cluster")["adv_esmc_over_gemme"]
    sh_fl = [c for c in fl_lo.mean().index.intersection(fl_hi.mean().index) if fl_lo.count()[c] >= 2 and fl_hi.count()[c] >= 5]
    fl_vals = np.asarray([float(fl_lo.mean()[c] - fl_hi.mean()[c]) for c in sh_fl], dtype=np.float64)

    return {
        "loco_struct_hg_lg_esmc_gemme": _loco_mean(_paired("adv_esmc_over_gemme")),
        "loco_struct_hg_lg_esmc_eve": _loco_mean(_paired("adv_esmc_over_eve")),
        "loco_struct_hg_lg_esm2_gemme": _loco_mean(_paired("adv_esm2_over_gemme")),
        "loco_idr_lg_minus_struct_lg": _loco_mean(res_map),
        "gap_cutoff_sensitivity": gap_sens,
        "focus_lower_minus_upper_n_clusters": len(sh_fl),
        "focus_lower_minus_upper_mean": round(float(np.mean(fl_vals)), 6) if fl_vals.size else None,
    }


def _audit_cs09(repo_root: Path) -> dict[str, Any]:
    df = pd.read_csv(repo_root / "data/processed/campaign02/clinvar_c2_features.csv.gz")
    val_b = df[(df["split"] == "validation") & (df["label"] == 0) & (df["dist_to_splice_bp"] > 10.0)].copy()

    def _run_min_ben(min_b: int) -> dict[str, Any]:
        vc = val_b["gene_name"].value_counts()
        sub = val_b[val_b["gene_name"].isin(vc[vc >= min_b].index)]
        g = sub.groupby("gene_name", as_index=False).agg(
            cl=("gene_homology_cluster", "first"),
            evo2=("pct_evo2", "mean"),
            prot=("pct_protein_unsup_mean", "mean"),
            diff=("dna_minus_protein_pct", "mean"),
            loeuf=("gnomad_loeuf", "first"),
            mis_z=("gnomad_mis_z", "first"),
            hi=("clingen_hi_score", "first"),
        )
        c = g.groupby("cl", as_index=False)[["evo2", "prot", "diff", "loeuf", "mis_z", "hi"]].mean()
        ml = c["loeuf"].notna()
        mm = c["mis_z"].notna()
        r_l = -float(stats.spearmanr(c.loc[ml, "diff"], c.loc[ml, "loeuf"]).statistic) if ml.sum() >= 5 else None
        p_l = float(stats.spearmanr(c.loc[ml, "diff"], c.loc[ml, "loeuf"]).pvalue) if ml.sum() >= 5 else None
        r_m = float(stats.spearmanr(c.loc[mm, "diff"], c.loc[mm, "mis_z"]).statistic) if mm.sum() >= 5 else None
        p_m = float(stats.spearmanr(c.loc[mm, "diff"], c.loc[mm, "mis_z"]).pvalue) if mm.sum() >= 5 else None
        return {
            "n_genes": int(len(g)),
            "n_clusters": int(len(c)),
            "diff_vs_loeuf_neg_rho": round(r_l, 6) if r_l is not None else None,
            "diff_vs_loeuf_p": round(p_l, 6) if p_l is not None else None,
            "diff_vs_mis_z_rho": round(r_m, 6) if r_m is not None else None,
            "diff_vs_mis_z_p": round(p_m, 6) if p_m is not None else None,
            "_c": c,
            "_g": g,
        }

    r3 = _run_min_ben(3)
    r5 = _run_min_ben(5)
    r10 = _run_min_ben(10)
    c5 = r5.pop("_c")
    g5 = r5.pop("_g")
    r3.pop("_c")
    r3.pop("_g")
    r10.pop("_c")
    r10.pop("_g")

    loco_loeuf = _loco_spearman(c5["diff"].to_numpy(), c5["loeuf"].to_numpy(), c5["cl"].tolist(), negate=True)
    loco_misz = _loco_spearman(c5["diff"].to_numpy(), c5["mis_z"].to_numpy(), c5["cl"].tolist(), negate=False)

    # ClinGen HI=3 vs HI=0 benign dna_minus_protein_pct contrast
    hi3 = g5[g5["hi"] == 3.0]["diff"].dropna()
    hi0 = g5[g5["hi"] == 0.0]["diff"].dropna()
    hi_diff = round(float(hi3.mean() - hi0.mean()), 6) if (len(hi3) >= 3 and len(hi0) >= 3) else None
    hi_p = round(float(stats.mannwhitneyu(hi3, hi0, alternative="greater").pvalue), 6) if (len(hi3) >= 3 and len(hi0) >= 3) else None

    # Concrete validation gene examples: constrained (LOEUF < 0.4) with >=5 benign variants and highest benign Evo2 - Protein gap
    vc5 = val_b["gene_name"].value_counts()
    ex_df = val_b[val_b["gene_name"].isin(vc5[vc5 >= 5].index)].groupby("gene_name", as_index=False).agg(
        n_ben=("label", "count"),
        mean_pct_evo2=("pct_evo2", "mean"),
        mean_pct_prot=("pct_protein_unsup_mean", "mean"),
        mean_diff=("dna_minus_protein_pct", "mean"),
        gnomad_loeuf=("gnomad_loeuf", "first"),
        gnomad_mis_z=("gnomad_mis_z", "first"),
        clingen_hi=("clingen_hi_score", "first"),
    )
    top_ex = ex_df[(ex_df["gnomad_loeuf"] < 0.5) & (ex_df["n_ben"] >= 10)].sort_values("mean_diff", ascending=False).head(6)
    examples = [
        {
            "gene_name": str(row["gene_name"]),
            "n_benign_deep": int(row["n_ben"]),
            "mean_pct_evo2": round(float(row["mean_pct_evo2"]), 4),
            "mean_pct_prot": round(float(row["mean_pct_prot"]), 4),
            "mean_diff": round(float(row["mean_diff"]), 4),
            "gnomad_loeuf": round(float(row["gnomad_loeuf"]), 3),
            "gnomad_mis_z": round(float(row["gnomad_mis_z"]), 2) if pd.notna(row["gnomad_mis_z"]) else None,
            "clingen_hi": int(row["clingen_hi"]) if pd.notna(row["clingen_hi"]) else None,
        }
        for _, row in top_ex.iterrows()
    ]

    return {
        "loco_diff_vs_loeuf_neg_rho": loco_loeuf,
        "loco_diff_vs_mis_z_rho": loco_misz,
        "min_benign_sensitivity": {"n_ben_ge_3": r3, "n_ben_ge_5": r5, "n_ben_ge_10": r10},
        "clingen_hi3_vs_hi0": {"n_hi3": int(len(hi3)), "n_hi0": int(len(hi0)), "mean_diff": hi_diff, "mwu_p": hi_p},
        "example_constrained_benign_inflated_genes": examples,
    }


def _audit_cs10(repo_root: Path) -> dict[str, Any]:
    df = pd.read_csv(repo_root / "data/processed/campaign02/clinvar_c2_features.csv.gz")
    val = df[(df["split"] == "validation") & (df["maxent_has_full_win"] == 1) & (df["dist_to_splice_bp"] > 10.0)].copy()
    dw = val[(val["label"] == 1) & (val["dna_minus_protein_pct"] >= 0.25)]
    pw = val[(val["label"] == 1) & (val["dna_minus_protein_pct"] <= -0.25)]
    bn = val[val["label"] == 0]

    cutoffs = {}
    for thr in (5.0, 6.0, 7.0):
        c_dw = int(((dw["max_5ss_alt"] >= thr) & (dw["delta_maxent5"] >= 2.0) | (dw["max_3ss_alt"] >= thr) & (dw["delta_maxent3"] >= 2.0)).sum())
        c_pw = int(((pw["max_5ss_alt"] >= thr) & (pw["delta_maxent5"] >= 2.0) | (pw["max_3ss_alt"] >= thr) & (pw["delta_maxent3"] >= 2.0)).sum())
        c_bn = int(((bn["max_5ss_alt"] >= thr) & (bn["delta_maxent5"] >= 2.0) | (bn["max_3ss_alt"] >= thr) & (bn["delta_maxent3"] >= 2.0)).sum())
        or_bn, p_bn = stats.fisher_exact([[c_dw, len(dw) - c_dw], [c_bn, len(bn) - c_bn]], alternative="greater")
        or_pw, p_pw = stats.fisher_exact([[c_dw, len(dw) - c_dw], [c_pw, len(pw) - c_pw]], alternative="greater")
        cutoffs[f"alt_ge_{int(thr)}"] = {
            "dna_win_rate": round(c_dw / len(dw), 5),
            "prot_win_rate": round(c_pw / len(pw), 5),
            "benign_rate": round(c_bn / len(bn), 5),
            "or_vs_benign": round(float(or_bn), 4),
            "p_vs_benign": round(float(p_bn), 6),
            "or_vs_prot_win": round(float(or_pw), 4),
            "p_vs_prot_win": round(float(p_pw), 6),
        }

    # Separate 5ss vs 3ss at alt>=6 & delta>=2
    sep = {}
    for sname, acol, dcol in [("5ss_ge6", "max_5ss_alt", "delta_maxent5"), ("3ss_ge6", "max_3ss_alt", "delta_maxent3")]:
        c_dw = int(((dw[acol] >= 6.0) & (dw[dcol] >= 2.0)).sum())
        c_bn = int(((bn[acol] >= 6.0) & (bn[dcol] >= 2.0)).sum())
        or_v, p_v = stats.fisher_exact([[c_dw, len(dw) - c_dw], [c_bn, len(bn) - c_bn]], alternative="greater")
        sep[sname] = {"dna_win_rate": round(c_dw / len(dw), 5), "benign_rate": round(c_bn / len(bn), 5), "or": round(float(or_v), 4), "p": round(float(p_v), 6)}

    # Gene-level bootstrap CI for Gerasimavicius non-LoF fraction difference (DNA_win - Prot_win)
    g_dw = dw[dw["gera_mech"].notna()].groupby("gene_name")["gera_is_non_lof"].mean()
    g_pw = pw[pw["gera_mech"].notna()].groupby("gene_name")["gera_is_non_lof"].mean()
    rng = make_rng(202604 + 109)
    boots = []
    a_v, b_v = g_dw.to_numpy(float), g_pw.to_numpy(float)
    for _ in range(2000):
        ba = rng.choice(a_v, size=a_v.size, replace=True)
        bb = rng.choice(b_v, size=b_v.size, replace=True)
        boots.append(float(np.mean(ba) - np.mean(bb)))

    return {
        "maxent_cutoff_sensitivity": cutoffs,
        "donor_vs_acceptor_ge6": sep,
        "gerasimavicius_gene_level": {
            "n_genes_dna_win": int(len(g_dw)),
            "n_genes_prot_win": int(len(g_pw)),
            "mean_non_lof_dna_win": round(float(np.mean(a_v)), 4),
            "mean_non_lof_prot_win": round(float(np.mean(b_v)), 4),
            "diff_ci95": [round(float(np.quantile(boots, 0.025)), 4), round(float(np.quantile(boots, 0.975)), 4)],
        },
    }


def _audit_cs11(repo_root: Path) -> dict[str, Any]:
    df = pd.read_csv(repo_root / "data/processed/campaign01/proteingym_site_table.csv.gz")
    is_func = (
        (df["af2_dist_to_func_site"] <= 5.0)
        | (df["pdb_metal_shell"] == 1)
        | (df["pdb_cofactor_shell"] == 1)
        | (df["uniprot_active_site"] == 1)
        | (df["uniprot_binding_site"] == 1)
    )
    is_core = (df["af2_rsa"] < 0.15) & (~is_func) & (df["af2_plddt"] >= 70.0)
    df["is_func"] = is_func.astype(int)
    df["is_core"] = is_core.astype(int)
    df["z_dms_minus_gemme"] = df["z_dms"] - df["z_GEMME"]

    val = df[df["split"] == "validation"].copy()
    af_core = val[(val["coarse_selection_type"].isin(["Activity", "OrganismalFitness"])) & (val["is_core"] == 1)].groupby("homology_cluster")["adv_gemme_over_esmif1"].mean().to_dict()
    st_core = val[(val["coarse_selection_type"] == "Stability") & (val["is_core"] == 1)].groupby("homology_cluster")["adv_gemme_over_esmif1"].mean().to_dict()
    st_zg = val[(val["coarse_selection_type"] == "Stability") & (val["is_core"] == 1)].groupby("homology_cluster")["z_dms_minus_gemme"].mean().to_dict()

    # Buried-core-only subset R^2 diagnostic (explains global R^2 dilution transparently)
    exp_core = df[(df["split"] == "exploration") & (df["is_core"] == 1) & (df["coarse_selection_type"].isin(["Activity", "OrganismalFitness", "Stability"]))].copy()
    val_core = val[(val["is_core"] == 1) & (val["coarse_selection_type"].isin(["Activity", "OrganismalFitness", "Stability"]))].copy()
    y_tr = exp_core["adv_gemme_over_esmif1"].to_numpy(float)
    y_ev = val_core["adv_gemme_over_esmif1"].to_numpy(float)
    m_tr, m_ev = np.isfinite(y_tr), np.isfinite(y_ev)
    exp_core, y_tr = exp_core.loc[m_tr], y_tr[m_tr]
    val_core, y_ev = val_core.loc[m_ev], y_ev[m_ev]
    # Base geometry only vs + assay type indicator (ActFit vs Stability) inside buried core!
    base_cols = ["af2_rsa", "af2_plddt", "af2_wcn", "af2_cn10"]
    Xb_tr = exp_core[base_cols].fillna(0.0).to_numpy(float)
    Xb_ev = val_core[base_cols].fillna(0.0).to_numpy(float)
    xa_tr = exp_core["coarse_selection_type"].isin(["Activity", "OrganismalFitness"]).astype(float).to_numpy()[:, None]
    xa_ev = val_core["coarse_selection_type"].isin(["Activity", "OrganismalFitness"]).astype(float).to_numpy()[:, None]
    Xj_tr, Xj_ev = np.hstack([Xb_tr, xa_tr]), np.hstack([Xb_ev, xa_ev])

    def _ridge_r2(Xtr: np.ndarray, ytr: np.ndarray, Xev: np.ndarray, yev: np.ndarray, alpha: float = 20.0) -> float:
        mu = Xtr.mean(axis=0, keepdims=True)
        sd = np.where(Xtr.std(axis=0, keepdims=True) < 1e-8, 1.0, Xtr.std(axis=0, keepdims=True))
        A, B = (Xtr - mu) / sd, (Xev - mu) / sd
        ym = ytr.mean()
        u, s, vt = np.linalg.svd(A, full_matrices=False)
        w = vt.T @ ((s / (s**2 + alpha)) * (u.T @ (ytr - ym)))
        pred = B @ w + ym
        ss_res = float(np.sum((yev - pred) ** 2))
        ss_tot = float(np.sum((yev - yev.mean()) ** 2))
        return 1.0 - ss_res / ss_tot if ss_tot > 0 else 0.0

    r2_base = _ridge_r2(Xb_tr, y_tr, Xb_ev, y_ev)
    r2_joint = _ridge_r2(Xj_tr, y_tr, Xj_ev, y_ev)

    return {
        "loco_core_adv_actfit_minus_stab": _loco_diff_means(af_core, st_core),
        "loco_stab_core_z_dms_minus_gemme": _loco_mean(st_zg),
        "buried_core_only_r2_diagnostic": {
            "n_exp_core_sites": int(len(exp_core)),
            "n_val_core_sites": int(len(val_core)),
            "r2_geometry_only": round(r2_base, 6),
            "r2_geometry_plus_assay": round(r2_joint, 6),
            "r2_lift_inside_core": round(r2_joint - r2_base, 6),
        },
    }


def main() -> int:
    repo_root = find_repo_root(Path(__file__).resolve())
    audit = {
        "fresh_seed_stability": _fresh_seed_checks(repo_root),
        "cs07_audit": _audit_cs07(repo_root),
        "cs08_audit": _audit_cs08(repo_root),
        "cs09_audit": _audit_cs09(repo_root),
        "cs10_audit": _audit_cs10(repo_root),
        "cs11_audit": _audit_cs11(repo_root),
    }
    out_path = repo_root / "data/processed/campaign02/independent_validation_audit.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(audit, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(f"Wrote {out_path}")
    print(json.dumps(audit, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
