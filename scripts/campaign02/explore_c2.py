#!/usr/bin/env python3
"""Strictly isolated EXPLORATION-ONLY diagnostic script for Campaign 02 (Fronts 1-5).

IRON WALL: Every loaded table is immediately restricted to `split == "exploration"`
with a hard assertion before any summary statistic, correlation, or test is computed.
Validation rows (`split == "validation"`) are NEVER inspected or logged.

Outputs:
  - `data/processed/campaign02/exploration_summary.json`
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from scipy import stats

from bioai_interp.protocol import find_repo_root


def _enforce_exploration(df: pd.DataFrame, name: str) -> pd.DataFrame:
    if "split" not in df.columns:
        raise ValueError(f"{name}: missing 'split' column")
    exp = df[df["split"] == "exploration"].copy()
    assert len(exp) > 0, f"{name}: zero exploration rows!"
    assert (exp["split"] == "exploration").all(), f"{name}: IRON WALL VIOLATION!"
    return exp


def _cluster_wilcoxon(vals: pd.Series | np.ndarray) -> dict[str, Any]:
    arr = np.asarray(vals, dtype=np.float64)
    arr = arr[np.isfinite(arr)]
    n = int(arr.size)
    if n < 3:
        return {"n": n, "mean": float(np.mean(arr)) if n else None, "median": float(np.median(arr)) if n else None, "p_wilcoxon": None}
    nonzero = arr[arr != 0.0]
    p_val = float(stats.wilcoxon(nonzero, alternative="two-sided").pvalue) if nonzero.size >= 3 else None
    return {
        "n": n,
        "mean": round(float(np.mean(arr)), 5),
        "median": round(float(np.median(arr)), 5),
        "frac_pos": round(float(np.mean(arr > 0)), 4),
        "p_wilcoxon": round(p_val, 6) if p_val is not None else None,
    }


def _safe_spearman(x: np.ndarray | pd.Series, y: np.ndarray | pd.Series) -> dict[str, Any]:
    xa = np.asarray(x, dtype=np.float64)
    ya = np.asarray(y, dtype=np.float64)
    m = np.isfinite(xa) & np.isfinite(ya)
    n = int(np.sum(m))
    if n < 5 or np.std(xa[m]) == 0 or np.std(ya[m]) == 0:
        return {"n": n, "rho": None, "p": None}
    res = stats.spearmanr(xa[m], ya[m])
    return {"n": n, "rho": round(float(res.statistic), 5), "p": round(float(res.pvalue), 6)}


def _safe_auroc(y_true: np.ndarray | pd.Series, y_score: np.ndarray | pd.Series) -> dict[str, Any]:
    yt = np.asarray(y_true, dtype=np.float64)
    ys = np.asarray(y_score, dtype=np.float64)
    m = np.isfinite(yt) & np.isfinite(ys)
    yt, ys = yt[m], ys[m]
    n_pos = int(np.sum(yt == 1))
    n_neg = int(np.sum(yt == 0))
    if n_pos < 5 or n_neg < 5:
        return {"n_pos": n_pos, "n_neg": n_neg, "auroc": None}
    ranks = stats.rankdata(ys, method="average")
    u = float(np.sum(ranks[yt == 1])) - n_pos * (n_pos + 1) / 2.0
    return {"n_pos": n_pos, "n_neg": n_neg, "auroc": round(u / (n_pos * n_neg), 5)}


def explore_front1_mpnn(proc_c2: Path) -> dict[str, Any]:
    sites_p = proc_c2 / "mpnn_counterfactual_sites.csv.gz"
    if not sites_p.is_file():
        return {"status": "missing", "path": str(sites_p.name)}
    df = _enforce_exploration(pd.read_csv(sites_p), "mpnn_counterfactual_sites")
    # Non-stability structural proteins for ligand/oligomer tests
    ns = df[df["coarse_selection_type"] != "Stability"].copy()

    def _summarize_mask(sub: pd.DataFrame, mask: pd.Series, label: str) -> dict[str, Any]:
        s = sub[mask]
        if len(s) == 0:
            return {"label": label, "n_sites": 0, "n_clusters": 0}
        out: dict[str, Any] = {
            "label": label,
            "n_sites": int(len(s)),
            "n_proteins": int(s["UniProt_ID"].nunique()),
            "n_clusters": int(s["homology_cluster"].nunique()),
        }
        cols = [
            "derr_ligandmpnn_apo_minus_holo",
            "derr_proteinmpnn_apo_minus_holo",
            "derr_ligandmpnn_rand_apo_minus_holo",
            "derr_proteinmpnn_rand_apo_minus_holo",
            "derr_ligandmpnn_apo_minus_lig",
            "derr_proteinmpnn_apo_minus_lig",
            "derr_ligandmpnn_apo_minus_olig",
            "derr_proteinmpnn_apo_minus_olig",
            "dz_ligandmpnn_holo_minus_apo",
            "dz_proteinmpnn_holo_minus_apo",
            "dz_ligandmpnn_lig_minus_apo",
            "dz_ligandmpnn_olig_minus_apo",
            "dll_ligandmpnn_holo_minus_apo",
            "dll_proteinmpnn_holo_minus_apo",
            "dll_ligandmpnn_lig_minus_apo",
            "dll_ligandmpnn_olig_minus_apo",
        ]
        cl_df = s.groupby("homology_cluster")[cols].mean()
        for c in cols:
            out[c] = _cluster_wilcoxon(cl_df[c])
        return out

    def _paired_vs_distal(sub: pd.DataFrame, near_mask: pd.Series, dist_mask: pd.Series, col: str, rsa_match: bool = True) -> dict[str, Any]:
        rows = []
        for cl, g in sub.groupby("homology_cluster"):
            gn = g[near_mask.loc[g.index]]
            gd = g[dist_mask.loc[g.index]]
            if len(gn) == 0 or len(gd) == 0:
                continue
            if rsa_match and gn["af2_rsa"].notna().any() and gd["af2_rsa"].notna().any():
                # Keep distal sites within +/- 0.15 of mean near RSA if >=3 exist
                target_rsa = float(gn["af2_rsa"].median())
                gd_m = gd[(gd["af2_rsa"] - target_rsa).abs() <= 0.15]
                if len(gd_m) >= 3:
                    gd = gd_m
            rows.append(
                {
                    "cluster": cl,
                    "near": float(gn[col].mean()),
                    "dist": float(gd[col].mean()),
                    "diff": float(gn[col].mean() - gd[col].mean()),
                }
            )
        if not rows:
            return {"n_clusters": 0}
        rdf = pd.DataFrame(rows)
        w = _cluster_wilcoxon(rdf["diff"])
        w["mean_near"] = round(float(rdf["near"].mean()), 5)
        w["mean_dist"] = round(float(rdf["dist"].mean()), 5)
        return w

    strata = {
        "metal_shell_nonstab": _summarize_mask(ns, ns["pdb_metal_shell"] == 1, "metal_shell"),
        "cofactor_shell_nonstab": _summarize_mask(ns, ns["pdb_cofactor_shell"] == 1, "cofactor_shell"),
        "lig_le5A_nonstab": _summarize_mask(ns, ns["cf_min_lig_dist"] <= 5.0, "lig_le5A"),
        "lig_le8A_nonstab": _summarize_mask(ns, ns["cf_min_lig_dist"] <= 8.0, "lig_le8A"),
        "olig_le5A_nonstab": _summarize_mask(ns, ns["cf_min_olig_dist"] <= 5.0, "olig_le5A"),
        "olig_le8A_nonstab": _summarize_mask(ns, ns["cf_min_olig_dist"] <= 8.0, "olig_le8A"),
        "homo_iface_nonstab": _summarize_mask(ns, ns["pdb_homo_interface"] == 1, "homo_iface"),
        "hetero_iface_nonstab": _summarize_mask(ns, ns["pdb_hetero_interface"] == 1, "hetero_iface"),
        "any_ctx_le5A_nonstab": _summarize_mask(ns, ns["cf_min_context_dist"] <= 5.0, "any_ctx_le5A"),
        "distal_gt10A_nonstab": _summarize_mask(ns, ns["cf_min_context_dist"] > 10.0, "distal_gt10A"),
        "any_ctx_le5A_all": _summarize_mask(df, df["cf_min_context_dist"] <= 5.0, "any_ctx_le5A_all"),
        "any_ctx_le5A_stability": _summarize_mask(
            df[df["coarse_selection_type"] == "Stability"],
            df[df["coarse_selection_type"] == "Stability"]["cf_min_context_dist"] <= 5.0,
            "any_ctx_le5A_stability",
        ),
    }

    # Specificity: near (<=5A) vs RSA-matched distal (>10A)
    near_lig = ns["cf_min_lig_dist"] <= 5.0
    near_lig8 = ns["cf_min_lig_dist"] <= 8.0
    dist_lig = ns["cf_min_lig_dist"] > 10.0
    near_olig = ns["cf_min_olig_dist"] <= 5.0
    dist_olig = ns["cf_min_olig_dist"] > 10.0
    near_any = ns["cf_min_context_dist"] <= 5.0
    dist_any = ns["cf_min_context_dist"] > 10.0

    specificity = {
        "lig_le5_vs_dist_gt10__derr_lmpnn_holo": _paired_vs_distal(ns, near_lig, dist_lig, "derr_ligandmpnn_apo_minus_holo"),
        "lig_le5_vs_dist_gt10__derr_lmpnn_lig": _paired_vs_distal(ns, near_lig, dist_lig, "derr_ligandmpnn_apo_minus_lig"),
        "lig_le5_vs_dist_gt10__derr_pmpnn_holo": _paired_vs_distal(ns, near_lig, dist_lig, "derr_proteinmpnn_apo_minus_holo"),
        "lig_le5_vs_dist_gt10__derr_lmpnn_rand": _paired_vs_distal(ns, near_lig, dist_lig, "derr_ligandmpnn_rand_apo_minus_holo"),
        "lig_le8_vs_dist_gt10__derr_lmpnn_lig": _paired_vs_distal(ns, near_lig8, dist_lig, "derr_ligandmpnn_apo_minus_lig"),
        "olig_le5_vs_dist_gt10__derr_pmpnn_olig": _paired_vs_distal(ns, near_olig, dist_olig, "derr_proteinmpnn_apo_minus_olig"),
        "olig_le5_vs_dist_gt10__derr_lmpnn_olig": _paired_vs_distal(ns, near_olig, dist_olig, "derr_ligandmpnn_apo_minus_olig"),
        "any_le5_vs_dist_gt10__derr_lmpnn_holo": _paired_vs_distal(ns, near_any, dist_any, "derr_ligandmpnn_apo_minus_holo"),
        "any_le5_vs_dist_gt10__derr_pmpnn_holo": _paired_vs_distal(ns, near_any, dist_any, "derr_proteinmpnn_apo_minus_holo"),
        "lig_le5_vs_dist_gt10__abs_dll_lmpnn_lig": _paired_vs_distal(
            ns.assign(abs_dll=ns["dll_ligandmpnn_lig_minus_apo"].abs()),
            near_lig,
            dist_lig,
            "abs_dll",
        ),
        "olig_le5_vs_dist_gt10__abs_dll_pmpnn_olig": _paired_vs_distal(
            ns.assign(abs_dll=ns["dll_proteinmpnn_olig_minus_apo"].abs()),
            near_olig,
            dist_olig,
            "abs_dll",
        ),
    }

    # Trained minus random-weight excess at near context sites
    ex_lig = (ns[near_lig].groupby("homology_cluster")[["derr_ligandmpnn_apo_minus_holo", "derr_ligandmpnn_rand_apo_minus_holo"]].mean())
    ex_olig = (ns[near_olig].groupby("homology_cluster")[["derr_proteinmpnn_apo_minus_holo", "derr_proteinmpnn_rand_apo_minus_holo"]].mean())
    ex_any = (ns[near_any].groupby("homology_cluster")[["derr_ligandmpnn_apo_minus_holo", "derr_ligandmpnn_rand_apo_minus_holo", "derr_proteinmpnn_apo_minus_holo", "derr_proteinmpnn_rand_apo_minus_holo"]].mean())

    # Model-vs-model causal delta on ligand_only (LigandMPNN minus ProteinMPNN)
    lmpnn_minus_pmpnn_lig = _cluster_wilcoxon(
        ns[near_lig].groupby("homology_cluster")["derr_ligandmpnn_apo_minus_lig"].mean()
        - ns[near_lig].groupby("homology_cluster")["derr_proteinmpnn_apo_minus_lig"].mean()
    ) if near_lig.any() else {"n": 0}

    # Paired Expression vs Activity proteins in exploration
    paired_summary: dict[str, Any] = {}
    paired_p = proc_c2 / "mpnn_counterfactual_paired.csv.gz"
    if paired_p.is_file():
        pdf = _enforce_exploration(pd.read_csv(paired_p), "mpnn_counterfactual_paired")
        # Map site-level cf distances from df
        dist_map = df.groupby(["UniProt_ID", "pos1"], as_index=False)[["cf_min_lig_dist", "cf_min_olig_dist", "cf_min_context_dist"]].first()
        pdf = pdf.merge(dist_map, on=["UniProt_ID", "pos1"], how="left")
        for uid, g in pdf.groupby("UniProt_ID"):
            exp_g = g[g["coarse_selection_type"].isin(["Expression", "Stability"])]
            act_g = g[g["coarse_selection_type"].isin(["Activity", "Binding", "OrganismalFitness"])]
            if len(exp_g) == 0 or len(act_g) == 0:
                continue
            exp_site = exp_g.groupby("pos1")[["z_dms", "derr_ligandmpnn_apo_minus_holo", "derr_proteinmpnn_apo_minus_holo", "cf_min_context_dist"]].mean()
            act_site = act_g.groupby("pos1")[["z_dms", "derr_ligandmpnn_apo_minus_holo", "derr_proteinmpnn_apo_minus_holo", "cf_min_context_dist"]].mean()
            joined = exp_site.join(act_site, suffixes=("_exp", "_act"), how="inner")
            near_j = joined[joined["cf_min_context_dist_act"] <= 5.0]
            dist_j = joined[joined["cf_min_context_dist_act"] > 10.0]
            paired_summary[str(uid)] = {
                "pdb_id": str(g["pdb_id"].iloc[0]),
                "exp_types": sorted(exp_g["coarse_selection_type"].unique().tolist()),
                "act_types": sorted(act_g["coarse_selection_type"].unique().tolist()),
                "n_shared_sites": int(len(joined)),
                "n_near_5A": int(len(near_j)),
                "n_dist_10A": int(len(dist_j)),
                "near_derr_lmpnn_act": round(float(near_j["derr_ligandmpnn_apo_minus_holo_act"].mean()), 5) if len(near_j) else None,
                "near_derr_lmpnn_exp": round(float(near_j["derr_ligandmpnn_apo_minus_holo_exp"].mean()), 5) if len(near_j) else None,
                "near_derr_pmpnn_act": round(float(near_j["derr_proteinmpnn_apo_minus_holo_act"].mean()), 5) if len(near_j) else None,
                "near_derr_pmpnn_exp": round(float(near_j["derr_proteinmpnn_apo_minus_holo_exp"].mean()), 5) if len(near_j) else None,
                "near_z_dms_act_minus_exp": round(float((near_j["z_dms_act"] - near_j["z_dms_exp"]).mean()), 5) if len(near_j) else None,
                "dist_z_dms_act_minus_exp": round(float((dist_j["z_dms_act"] - dist_j["z_dms_exp"]).mean()), 5) if len(dist_j) else None,
            }

    return {
        "n_exploration_sites": int(len(df)),
        "n_exploration_proteins": int(df["UniProt_ID"].nunique()),
        "n_exploration_clusters": int(df["homology_cluster"].nunique()),
        "n_nonstab_proteins": int(ns["UniProt_ID"].nunique()),
        "n_nonstab_clusters": int(ns["homology_cluster"].nunique()),
        "strata": strata,
        "specificity_near_vs_rsa_matched_distal": specificity,
        "trained_minus_random_near_lig_lmpnn": _cluster_wilcoxon(ex_lig["derr_ligandmpnn_apo_minus_holo"] - ex_lig["derr_ligandmpnn_rand_apo_minus_holo"]) if len(ex_lig) else {"n": 0},
        "trained_minus_random_near_olig_pmpnn": _cluster_wilcoxon(ex_olig["derr_proteinmpnn_apo_minus_holo"] - ex_olig["derr_proteinmpnn_rand_apo_minus_holo"]) if len(ex_olig) else {"n": 0},
        "trained_minus_random_near_any_lmpnn": _cluster_wilcoxon(ex_any["derr_ligandmpnn_apo_minus_holo"] - ex_any["derr_ligandmpnn_rand_apo_minus_holo"]) if len(ex_any) else {"n": 0},
        "trained_minus_random_near_any_pmpnn": _cluster_wilcoxon(ex_any["derr_proteinmpnn_apo_minus_holo"] - ex_any["derr_proteinmpnn_rand_apo_minus_holo"]) if len(ex_any) else {"n": 0},
        "ligandmpnn_minus_proteinmpnn_lig_only_near5A": lmpnn_minus_pmpnn_lig,
        "paired_proteins": paired_summary,
    }


def explore_front2_msa_idr(proc_c1: Path, proc_c2: Path) -> dict[str, Any]:
    msa_p = proc_c2 / "proteingym_msa_col_features.csv.gz"
    if not msa_p.is_file():
        return {"status": "missing", "path": str(msa_p.name)}
    c1 = _enforce_exploration(pd.read_csv(proc_c1 / "proteingym_site_table.csv.gz"), "proteingym_site_table")
    msa = pd.read_csv(msa_p)
    df = c1.merge(msa, on=["DMS_id", "pos1"], how="inner")
    assert (df["split"] == "exploration").all()

    df["rel_pos"] = (df["pos1"] - 1) / np.maximum(df["seq_len"] - 1, 1)
    df["is_terminal"] = ((df["rel_pos"] <= 0.10) | (df["rel_pos"] >= 0.90)).astype(int)
    df["is_internal"] = 1 - df["is_terminal"]
    df["err_msa_tr"] = (df["z_MSA_Transformer_ensemble"] - df["z_dms"]).abs()
    df["adv_esmc_over_msatr"] = df["err_msa_tr"] - df["err_esmc"]
    df["adv_esmc_over_eve"] = df["err_eve"] - df["err_esmc"]
    df["adv_esm2_over_gemme"] = df["err_gemme"] - df["err_esm2"]

    def _region_stats(sub: pd.DataFrame, label: str) -> dict[str, Any]:
        if len(sub) == 0:
            return {"label": label, "n_sites": 0, "n_clusters": 0}
        cols = [
            "msa_col_is_focus_upper",
            "msa_col_gap_frac",
            "msa_col_cov_rel_median",
            "msa_col_insert_rate",
            "msa_col_shannon_entropy",
            "msa_col_wt_freq",
            "af2_plddt",
            "err_esmc",
            "err_gemme",
            "err_msa_tr",
            "err_eve",
            "adv_esmc_over_gemme",
            "adv_esmc_over_msatr",
            "adv_esmc_over_eve",
            "adv_esm2_over_gemme",
        ]
        cl = sub.groupby("homology_cluster")[cols].mean()
        return {
            "label": label,
            "n_sites": int(len(sub)),
            "n_proteins": int(sub["UniProt_ID"].nunique()),
            "n_clusters": int(sub["homology_cluster"].nunique()),
            **{c: _cluster_wilcoxon(cl[c]) for c in cols},
        }

    regions = {
        "idr_terminal": _region_stats(df[(df["af2_is_idr"] == 1) & (df["is_terminal"] == 1)], "idr_terminal"),
        "idr_internal": _region_stats(df[(df["af2_is_idr"] == 1) & (df["is_internal"] == 1)], "idr_internal"),
        "struct_internal": _region_stats(df[(df["af2_plddt"] >= 70) & (df["is_internal"] == 1)], "struct_internal"),
        "struct_terminal": _region_stats(df[(df["af2_plddt"] >= 70) & (df["is_terminal"] == 1)], "struct_terminal"),
    }

    # Internal-only within-cluster IDR minus structured
    internal = df[df["is_internal"] == 1].copy()
    gap_bins = [
        ("gap_lt_0.2", internal["msa_col_gap_frac"] < 0.2),
        ("gap_0.2_to_0.5", (internal["msa_col_gap_frac"] >= 0.2) & (internal["msa_col_gap_frac"] < 0.5)),
        ("gap_ge_0.5", internal["msa_col_gap_frac"] >= 0.5),
    ]
    matched_gap: dict[str, Any] = {}
    for bname, bmask in gap_bins:
        sub = internal[bmask]
        idr_cl = sub[sub["af2_is_idr"] == 1].groupby("homology_cluster")[["adv_esmc_over_gemme", "adv_esmc_over_msatr", "adv_esmc_over_eve", "err_esmc", "err_gemme", "msa_col_shannon_entropy"]].mean()
        str_cl = sub[sub["af2_plddt"] >= 70].groupby("homology_cluster")[["adv_esmc_over_gemme", "adv_esmc_over_msatr", "adv_esmc_over_eve", "err_esmc", "err_gemme", "msa_col_shannon_entropy"]].mean()
        shared = idr_cl.index.intersection(str_cl.index)
        matched_gap[bname] = {
            "n_idr_sites": int((sub["af2_is_idr"] == 1).sum()),
            "n_struct_sites": int((sub["af2_plddt"] >= 70).sum()),
            "n_paired_clusters": int(len(shared)),
            "idr_mean_adv_esmc_gemme": round(float(idr_cl["adv_esmc_over_gemme"].mean()), 5) if len(idr_cl) else None,
            "struct_mean_adv_esmc_gemme": round(float(str_cl["adv_esmc_over_gemme"].mean()), 5) if len(str_cl) else None,
            "paired_diff_esmc_gemme": _cluster_wilcoxon(idr_cl.loc[shared, "adv_esmc_over_gemme"] - str_cl.loc[shared, "adv_esmc_over_gemme"]) if len(shared) else {"n": 0},
            "paired_diff_esmc_msatr": _cluster_wilcoxon(idr_cl.loc[shared, "adv_esmc_over_msatr"] - str_cl.loc[shared, "adv_esmc_over_msatr"]) if len(shared) else {"n": 0},
            "paired_diff_esmc_eve": _cluster_wilcoxon(idr_cl.loc[shared, "adv_esmc_over_eve"] - str_cl.loc[shared, "adv_esmc_over_eve"]) if len(shared) else {"n": 0},
        }

    # Unmatched paired internal IDR - internal structured
    idr_int_cl = internal[internal["af2_is_idr"] == 1].groupby("homology_cluster")[["msa_col_is_focus_upper", "msa_col_gap_frac", "msa_col_insert_rate", "msa_col_shannon_entropy", "adv_esmc_over_gemme", "adv_esmc_over_msatr", "adv_esmc_over_eve"]].mean()
    str_int_cl = internal[internal["af2_plddt"] >= 70].groupby("homology_cluster")[["msa_col_is_focus_upper", "msa_col_gap_frac", "msa_col_insert_rate", "msa_col_shannon_entropy", "adv_esmc_over_gemme", "adv_esmc_over_msatr", "adv_esmc_over_eve"]].mean()
    sh_int = idr_int_cl.index.intersection(str_int_cl.index)
    internal_paired = {
        "n_paired_clusters": int(len(sh_int)),
        **{c: _cluster_wilcoxon(idr_int_cl.loc[sh_int, c] - str_int_cl.loc[sh_int, c]) for c in idr_int_cl.columns},
    }

    # Within-protein Spearman correlations (internal sites)
    within_corrs = {"gap_vs_adv_esmc_gemme": [], "ent_vs_adv_esmc_gemme": [], "plddt_vs_adv_esmc_gemme": [], "gap_vs_plddt": []}
    for _cl, g in internal.groupby("homology_cluster"):
        if len(g) < 30:
            continue
        for k, (xa, ya) in [
            ("gap_vs_adv_esmc_gemme", ("msa_col_gap_frac", "adv_esmc_over_gemme")),
            ("ent_vs_adv_esmc_gemme", ("msa_col_shannon_entropy", "adv_esmc_over_gemme")),
            ("plddt_vs_adv_esmc_gemme", ("af2_plddt", "adv_esmc_over_gemme")),
            ("gap_vs_plddt", ("msa_col_gap_frac", "af2_plddt")),
        ]:
            sp = _safe_spearman(g[xa], g[ya])
            if sp["rho"] is not None:
                within_corrs[k].append(sp["rho"])

    # Also test partial / residualized relationship: among clusters with both internal IDR and >=20% low-gap internal IDR
    low_gap_idr = internal[(internal["af2_is_idr"] == 1) & (internal["msa_col_gap_frac"] < 0.2)]
    high_gap_idr = internal[(internal["af2_is_idr"] == 1) & (internal["msa_col_gap_frac"] >= 0.5)]
    high_gap_struct = internal[(internal["af2_plddt"] >= 70) & (internal["msa_col_gap_frac"] >= 0.5)]

    return {
        "n_exploration_sites": int(len(df)),
        "n_exploration_clusters": int(df["homology_cluster"].nunique()),
        "regions": regions,
        "internal_paired_idr_minus_struct": internal_paired,
        "internal_gap_matched_idr_minus_struct": matched_gap,
        "within_cluster_spearman_summary": {k: _cluster_wilcoxon(v) for k, v in within_corrs.items()},
        "subgroups": {
            "internal_idr_low_gap_lt0.2": _region_stats(low_gap_idr, "internal_idr_low_gap"),
            "internal_idr_high_gap_ge0.5": _region_stats(high_gap_idr, "internal_idr_high_gap"),
            "internal_struct_high_gap_ge0.5": _region_stats(high_gap_struct, "internal_struct_high_gap"),
            "internal_idr_focus_upper": _region_stats(internal[(internal["af2_is_idr"] == 1) & (internal["msa_col_is_focus_upper"] == 1)], "internal_idr_focus_upper"),
            "internal_idr_focus_lower": _region_stats(internal[(internal["af2_is_idr"] == 1) & (internal["msa_col_is_focus_upper"] == 0)], "internal_idr_focus_lower"),
            "internal_struct_focus_lower": _region_stats(internal[(internal["af2_plddt"] >= 70) & (internal["msa_col_is_focus_upper"] == 0)], "internal_struct_focus_lower"),
        },
    }


def explore_front3_gene_prior(proc_c2: Path) -> dict[str, Any]:
    df = _enforce_exploration(pd.read_csv(proc_c2 / "clinvar_c2_features.csv.gz"), "clinvar_c2_features")
    # Gene-level summary
    g_df = df.groupby("gene_name", as_index=False).agg(
        gene_cluster=("gene_homology_cluster", "first"),
        n_var=("label", "count"),
        n_path=("label", lambda s: int((s == 1).sum())),
        n_ben=("label", lambda s: int((s == 0).sum())),
        path_frac=("label", "mean"),
        evo2_mean=("evo2_mean_probe", "mean"),
        evo2_ben_mean=("evo2_gene_mean_benign_loo", "mean"),
        prot_mean=("pct_protein_unsup_mean", "mean"),
        full_gene_fold=("full_gene_mean_fold", "first"),
        gnomad_loeuf=("gnomad_loeuf", "first"),
        gnomad_pli=("gnomad_pli", "first"),
        gnomad_mis_z=("gnomad_mis_z", "first"),
        clingen_hi_score=("clingen_hi_score", "first"),
    )
    g_multi = g_df[g_df["n_var"] >= 5]
    g_both = g_df[(g_df["n_path"] >= 2) & (g_df["n_ben"] >= 2)]

    gene_corrs = {
        "all_genes_n5__evo2_mean_vs_loeuf": _safe_spearman(g_multi["evo2_mean"], g_multi["gnomad_loeuf"]),
        "all_genes_n5__evo2_mean_vs_pli": _safe_spearman(g_multi["evo2_mean"], g_multi["gnomad_pli"]),
        "all_genes_n5__evo2_mean_vs_mis_z": _safe_spearman(g_multi["evo2_mean"], g_multi["gnomad_mis_z"]),
        "all_genes_n5__evo2_mean_vs_clingen_hi": _safe_spearman(g_multi["evo2_mean"], g_multi["clingen_hi_score"]),
        "all_genes_n5__evo2_mean_vs_path_frac": _safe_spearman(g_multi["evo2_mean"], g_multi["path_frac"]),
        "all_genes_n5__prot_mean_vs_path_frac": _safe_spearman(g_multi["prot_mean"], g_multi["path_frac"]),
        "all_genes_n5__evo2_mean_vs_full_gene_fold": _safe_spearman(g_multi["evo2_mean"], g_multi["full_gene_fold"]),
        "all_genes_n5__full_gene_fold_vs_loeuf": _safe_spearman(g_multi["full_gene_fold"], g_multi["gnomad_loeuf"]),
        "genes_both_2p2b__evo2_ben_vs_path_frac": _safe_spearman(g_both["evo2_ben_mean"], g_both["path_frac"]),
        "genes_both_2p2b__evo2_ben_vs_loeuf": _safe_spearman(g_both["evo2_ben_mean"], g_both["gnomad_loeuf"]),
        "genes_both_2p2b__evo2_ben_vs_mis_z": _safe_spearman(g_both["evo2_ben_mean"], g_both["gnomad_mis_z"]),
        "genes_both_2p2b__evo2_ben_vs_clingen_hi": _safe_spearman(g_both["evo2_ben_mean"], g_both["clingen_hi_score"]),
    }

    # Check direction: pct_evo2 is deleteriousness percentile (higher = more deleterious)
    deep = df[df["dist_to_splice_bp"] > 10].copy()
    sp3 = df[df["is_splice_boundary_3bp"] == 1].copy()

    # Note: higher evo2_mean_probe = more deleterious (same direction as pct_evo2!)
    auroc_all = {
        "evo2_raw": _safe_auroc(df["label"], df["evo2_mean_probe"]),
        "pct_evo2_global": _safe_auroc(df["label"], df["pct_evo2"]),
        "evo2_wg_centered": _safe_auroc(df["label"], df["evo2_within_gene_centered"]),
        "evo2_wg_pct": _safe_auroc(df["label"], df["evo2_within_gene_pct"]),
        "prot_unsup_mean": _safe_auroc(df["label"], df["pct_protein_unsup_mean"]),
        "prot_wg_pct": _safe_auroc(df["label"], df["prot_within_gene_pct"]),
    }
    auroc_deep = {
        "evo2_raw": _safe_auroc(deep["label"], deep["evo2_mean_probe"]),
        "pct_evo2_global": _safe_auroc(deep["label"], deep["pct_evo2"]),
        "evo2_wg_centered": _safe_auroc(deep["label"], deep["evo2_within_gene_centered"]),
        "evo2_wg_pct": _safe_auroc(deep["label"], deep["evo2_within_gene_pct"]),
        "prot_unsup_mean": _safe_auroc(deep["label"], deep["pct_protein_unsup_mean"]),
        "prot_wg_pct": _safe_auroc(deep["label"], deep["prot_within_gene_pct"]),
    }

    # Mixed genes (>=3 path & >=3 benign deep exonic): mean within-gene AUROC
    wg_aurocs = {"raw": [], "wg_centered": [], "prot": []}
    for _gene, g in deep.groupby("gene_name"):
        if (g["label"] == 1).sum() >= 3 and (g["label"] == 0).sum() >= 3:
            a_r = _safe_auroc(g["label"], g["evo2_mean_probe"])["auroc"]
            a_p = _safe_auroc(g["label"], g["pct_protein_unsup_mean"])["auroc"]
            if a_r is not None:
                wg_aurocs["raw"].append(a_r)
            if a_p is not None:
                wg_aurocs["prot"].append(a_p)

    # DNA-FP vs DNA-TN among benign deep-exonic variants
    ben_deep = deep[deep["label"] == 0].copy()
    ben_fp = ben_deep[ben_deep["pct_evo2"] >= 0.70]
    ben_tn = ben_deep[ben_deep["pct_evo2"] < 0.70]
    ben_fp_adv = ben_deep[ben_deep["dna_minus_protein_pct"] >= 0.25]
    ben_tn_adv = ben_deep[ben_deep["dna_minus_protein_pct"] < 0.25]

    # DNA-win among pathogenic deep-exonic
    path_deep = deep[deep["label"] == 1].copy()
    path_dna_win = path_deep[path_deep["dna_minus_protein_pct"] >= 0.25]
    path_prot_win = path_deep[path_deep["dna_minus_protein_pct"] <= -0.25]
    path_tie = path_deep[path_deep["dna_minus_protein_pct"].abs() < 0.25]

    def _desc(s: pd.DataFrame) -> dict[str, Any]:
        return {
            "n_variants": int(len(s)),
            "n_genes": int(s["gene_name"].nunique()),
            "n_clusters": int(s["gene_homology_cluster"].nunique()),
            "mean_evo2_raw": round(float(s["evo2_mean_probe"].mean()), 5) if len(s) else None,
            "mean_evo2_wg_centered": round(float(s["evo2_within_gene_centered"].mean()), 5) if len(s) else None,
            "mean_evo2_wg_pct": round(float(s["evo2_within_gene_pct"].mean()), 5) if len(s) else None,
            "mean_pct_evo2": round(float(s["pct_evo2"].mean()), 5) if len(s) else None,
            "mean_pct_prot": round(float(s["pct_protein_unsup_mean"].mean()), 5) if len(s) else None,
            "mean_prot_wg_pct": round(float(s["prot_within_gene_pct"].mean()), 5) if len(s) else None,
            "mean_gnomad_loeuf": round(float(s["gnomad_loeuf"].mean()), 5) if s["gnomad_loeuf"].notna().any() else None,
            "median_gnomad_loeuf": round(float(s["gnomad_loeuf"].median()), 5) if s["gnomad_loeuf"].notna().any() else None,
            "mean_gnomad_mis_z": round(float(s["gnomad_mis_z"].mean()), 5) if s["gnomad_mis_z"].notna().any() else None,
            "frac_clingen_hi3": round(float((s["clingen_hi_score"] == 3).mean()), 4) if s["clingen_hi_score"].notna().any() else None,
            "mean_full_gene_mean_fold": round(float(s["full_gene_mean_fold"].mean()), 5) if s["full_gene_mean_fold"].notna().any() else None,
        }

    # Test gene-level difference between DNA-FP and DNA-TN benign variants
    # Within-gene fraction of benign variants that are DNA-FP vs LOEUF!
    ben_gene = ben_deep.groupby("gene_name").agg(
        n_ben=("label", "count"),
        fp_rate=("pct_evo2", lambda s: float((s >= 0.70).mean())),
        fp_adv_rate=("dna_minus_protein_pct", lambda s: float((s >= 0.25).mean())),
        gnomad_loeuf=("gnomad_loeuf", "first"),
        gnomad_mis_z=("gnomad_mis_z", "first"),
        clingen_hi=("clingen_hi_score", "first"),
        gene_path_frac=("gene_n_variants_split", "first"),
    )
    ben_gene_n5 = ben_gene[ben_gene["n_ben"] >= 5]

    # Benign-only baseline subtraction AUROC (deep-exonic genes with >=3 benign variants)
    deep_b3 = deep[deep["gene_n_benign_split"] >= 3].copy()
    auroc_deep_benign_sub = {
        "evo2_raw": _safe_auroc(deep_b3["label"], deep_b3["evo2_mean_probe"]),
        "evo2_minus_benign_loo": _safe_auroc(deep_b3["label"], deep_b3["evo2_minus_benign_loo"]),
        "pct_evo2_minus_benign_loo": _safe_auroc(deep_b3["label"], deep_b3["pct_evo2_minus_benign_loo"]),
        "prot_raw": _safe_auroc(deep_b3["label"], deep_b3["pct_protein_unsup_mean"]),
        "prot_minus_benign_loo": _safe_auroc(deep_b3["label"], deep_b3["prot_minus_benign_loo"]),
    }

    # Benign deep-exonic between-gene R^2 and gene-level constraint correlations (genes with >=5 benign)
    g_ben_counts = ben_deep["gene_name"].value_counts()
    ben_deep5 = ben_deep[ben_deep["gene_name"].isin(g_ben_counts[g_ben_counts >= 5].index)].copy()
    benign_between_gene_r2: dict[str, Any] = {}
    for col in [
        "pct_evo2",
        "evo2_mean_probe",
        "pct_ESM1b",
        "pct_GEMME",
        "pct_EVE",
        "pct_PoET",
        "pct_protein_unsup_mean",
    ]:
        sub_c = ben_deep5[["gene_name", col]].dropna()
        if len(sub_c) >= 10:
            gm = sub_c.groupby("gene_name")[col].transform("mean")
            ss_tot = float(((sub_c[col] - sub_c[col].mean()) ** 2).sum())
            ss_bet = float(((gm - sub_c[col].mean()) ** 2).sum())
            benign_between_gene_r2[col] = {
                "r2": round(ss_bet / ss_tot, 5) if ss_tot > 0 else None,
                "n_variants": int(len(sub_c)),
                "n_genes": int(sub_c["gene_name"].nunique()),
            }

    bg5 = ben_deep5.groupby("gene_name", as_index=False).agg(
        n_ben=("label", "count"),
        evo2_ben=("pct_evo2", "mean"),
        prot_ben=("pct_protein_unsup_mean", "mean"),
        gnomad_loeuf=("gnomad_loeuf", "first"),
        gnomad_mis_z=("gnomad_mis_z", "first"),
        gnomad_pli=("gnomad_pli", "first"),
        clingen_hi_score=("clingen_hi_score", "first"),
    )
    bg5["diff_ben"] = bg5["evo2_ben"] - bg5["prot_ben"]
    benign_gene_mean_corrs_n5 = {}
    for x in ("evo2_ben", "prot_ben", "diff_ben"):
        for y in ("gnomad_loeuf", "gnomad_mis_z", "gnomad_pli", "clingen_hi_score"):
            benign_gene_mean_corrs_n5[f"{x}_vs_{y}"] = _safe_spearman(bg5[x], bg5[y])

    return {
        "n_exploration_variants": int(len(df)),
        "n_exploration_genes": int(df["gene_name"].nunique()),
        "n_exploration_clusters": int(df["gene_homology_cluster"].nunique()),
        "gene_level_correlations": gene_corrs,
        "auroc_all": auroc_all,
        "auroc_deep_exonic": auroc_deep,
        "auroc_deep_exonic_benign_loo_sub": auroc_deep_benign_sub,
        "benign_deep_between_gene_r2_n5": benign_between_gene_r2,
        "benign_gene_mean_corrs_n5": benign_gene_mean_corrs_n5,
        "mixed_gene_within_gene_auroc": {
            "n_genes": int(len(wg_aurocs["raw"])),
            "mean_evo2_within_gene_auroc": round(float(np.mean(wg_aurocs["raw"])), 5) if wg_aurocs["raw"] else None,
            "mean_prot_within_gene_auroc": round(float(np.mean(wg_aurocs["prot"])), 5) if wg_aurocs["prot"] else None,
        },
        "groups": {
            "splice_3bp_path": _desc(sp3[sp3["label"] == 1]),
            "deep_path_dna_win_0.25": _desc(path_dna_win),
            "deep_path_prot_win_0.25": _desc(path_prot_win),
            "deep_path_tie": _desc(path_tie),
            "deep_benign_dna_fp_pct70": _desc(ben_fp),
            "deep_benign_dna_tn_pct70": _desc(ben_tn),
            "deep_benign_dna_fp_adv25": _desc(ben_fp_adv),
            "deep_benign_dna_tn_adv25": _desc(ben_tn_adv),
        },
        "benign_gene_fp_rate_corrs_n5": {
            "fp70_rate_vs_loeuf": _safe_spearman(ben_gene_n5["fp_rate"], ben_gene_n5["gnomad_loeuf"]),
            "fp70_rate_vs_mis_z": _safe_spearman(ben_gene_n5["fp_rate"], ben_gene_n5["gnomad_mis_z"]),
            "fp70_rate_vs_clingen_hi": _safe_spearman(ben_gene_n5["fp_rate"], ben_gene_n5["clingen_hi"]),
            "fp_adv25_rate_vs_loeuf": _safe_spearman(ben_gene_n5["fp_adv_rate"], ben_gene_n5["gnomad_loeuf"]),
            "fp_adv25_rate_vs_mis_z": _safe_spearman(ben_gene_n5["fp_adv_rate"], ben_gene_n5["gnomad_mis_z"]),
        },
    }


def explore_front4_splice_gof(proc_c2: Path) -> dict[str, Any]:
    df = _enforce_exploration(pd.read_csv(proc_c2 / "clinvar_c2_features.csv.gz"), "clinvar_c2_features")
    df_me = df[df["maxent_has_full_win"] == 1].copy()

    # Positive control: splice_boundary_3bp pathogenic vs deep-exonic benign
    sp3_p = df_me[(df_me["is_splice_boundary_3bp"] == 1) & (df_me["label"] == 1)]
    deep = df_me[df_me["dist_to_splice_bp"] > 10].copy()
    deep_p = deep[deep["label"] == 1].copy()
    deep_b = deep[deep["label"] == 0].copy()

    # Quadrant definitions (threshold 0.70)
    def _quad(s: pd.DataFrame) -> pd.Series:
        e_hi = s["pct_evo2"] >= 0.70
        p_hi = s["pct_protein_unsup_mean"] >= 0.70
        out = pd.Series("other", index=s.index)
        out.loc[(s["label"] == 1) & e_hi & ~p_hi] = "path_DNA_win"
        out.loc[(s["label"] == 1) & e_hi & p_hi] = "path_Both_right"
        out.loc[(s["label"] == 1) & ~e_hi & p_hi] = "path_Prot_win"
        out.loc[(s["label"] == 1) & ~e_hi & ~p_hi] = "path_Both_blind"
        out.loc[(s["label"] == 0) & e_hi & ~p_hi] = "benign_DNA_FP"
        out.loc[(s["label"] == 0) & ~e_hi & ~p_hi] = "benign_TN"
        return out

    deep["quad70"] = _quad(deep)
    # Also continuous DNA_win: dna_minus_protein_pct >= 0.25 among pathogenic
    deep_p["adv_grp"] = np.where(
        deep_p["dna_minus_protein_pct"] >= 0.25,
        "dna_win_adv25",
        np.where(deep_p["dna_minus_protein_pct"] <= -0.25, "prot_win_adv25", "tie"),
    )

    def _me_stats(s: pd.DataFrame) -> dict[str, Any]:
        g_sub = s[s["gera_mech"].notna()]
        return {
            "n_variants": int(len(s)),
            "n_genes": int(s["gene_name"].nunique()),
            "n_clusters": int(s["gene_homology_cluster"].nunique()),
            "mean_max_cryptic_gain": round(float(s["max_cryptic_splice_gain"].mean()), 4) if len(s) else None,
            "frac_cryptic_ge1": round(float((s["max_cryptic_splice_gain"] >= 1.0).mean()), 4) if len(s) else None,
            "frac_cryptic_ge2": round(float((s["max_cryptic_splice_gain"] >= 2.0).mean()), 4) if len(s) else None,
            "frac_cryptic_ge3": round(float((s["max_cryptic_splice_gain"] >= 3.0).mean()), 4) if len(s) else None,
            "frac_cryptic_any_ge5": round(float(s["cryptic_any_create_ge5"].mean()), 4) if len(s) else None,
            "frac_cryptic_any_ge6": round(float(s["cryptic_any_create_ge6"].mean()), 4) if len(s) else None,
            "frac_cryptic_5ss_ge5": round(float(s["cryptic_5ss_create_ge5"].mean()), 4) if len(s) else None,
            "frac_cryptic_3ss_ge5": round(float(s["cryptic_3ss_create_ge5"].mean()), 4) if len(s) else None,
            "mean_delta_maxent5": round(float(s["delta_maxent5"].mean()), 4) if len(s) else None,
            "mean_delta_maxent3": round(float(s["delta_maxent3"].mean()), 4) if len(s) else None,
            "n_gera_variants": int(len(g_sub)),
            "n_gera_genes": int(g_sub["gene_name"].nunique()) if len(g_sub) else 0,
            "gera_mech_counts": {str(k): int(v) for k, v in g_sub["gera_mech"].value_counts().items()},
            "gera_frac_gof": round(float(g_sub["gera_is_gof"].mean()), 4) if len(g_sub) else None,
            "gera_frac_dn": round(float(g_sub["gera_is_dn"].mean()), 4) if len(g_sub) else None,
            "gera_frac_non_lof": round(float(g_sub["gera_is_non_lof"].mean()), 4) if len(g_sub) else None,
            "gera_frac_hi_lof": round(float(g_sub["gera_is_hi_lof"].mean()), 4) if len(g_sub) else None,
        }

    # Check within-gene (evo2_within_gene_pct - prot_within_gene_pct >= 0.25) too
    deep_p["wg_adv_grp"] = np.where(
        (deep_p["evo2_within_gene_pct"] - deep_p["prot_within_gene_pct"]) >= 0.25,
        "wg_dna_win_25",
        np.where((deep_p["evo2_within_gene_pct"] - deep_p["prot_within_gene_pct"]) <= -0.25, "wg_prot_win_25", "wg_tie"),
    )

    # Distance to nearest splice site distribution in deep_exonic quadrants
    dist_stats = {
        q: {
            "median_dist_splice_bp": round(float(g["dist_to_splice_bp"].median()), 1),
            "frac_11_to_30bp": round(float(((g["dist_to_splice_bp"] > 10) & (g["dist_to_splice_bp"] <= 30)).mean()), 4),
            "mean_gc_delta": round(float(g["gc_delta"].mean()), 4),
            "frac_transition": round(float(g["is_transition"].mean()), 4),
        }
        for q, g in deep.groupby("quad70")
    }

    # Gerasimavicius gene-level coverage in exploration
    gera_all = df[df["gera_mech"].notna()]
    gera_gene_counts = gera_all.groupby("gera_mech")["gene_name"].nunique().to_dict()

    return {
        "n_exploration_maxent_variants": int(len(df_me)),
        "gera_unique_genes_in_exploration": {str(k): int(v) for k, v in gera_gene_counts.items()},
        "positive_control_splice_3bp_path": _me_stats(sp3_p),
        "deep_exonic_all_path": _me_stats(deep_p),
        "deep_exonic_all_benign": _me_stats(deep_b),
        "deep_exonic_quad70": {q: _me_stats(g) for q, g in deep.groupby("quad70")},
        "deep_exonic_path_adv25": {grp: _me_stats(g) for grp, g in deep_p.groupby("adv_grp")},
        "deep_exonic_path_wg_adv25": {grp: _me_stats(g) for grp, g in deep_p.groupby("wg_adv_grp")},
        "deep_exonic_quad70_confounders": dist_stats,
        "deep_exonic_path_cryptic_gain_auroc_vs_benign": _safe_auroc(deep["label"], deep["max_cryptic_splice_gain"]),
        "deep_exonic_dna_win_vs_both_right_spearman_cryptic": _safe_spearman(
            deep_p["dna_minus_protein_pct"], deep_p["max_cryptic_splice_gain"]
        ),
    }


def explore_front5_assay_mismatch(proc_c1: Path) -> dict[str, Any]:
    df = _enforce_exploration(pd.read_csv(proc_c1 / "proteingym_site_table.csv.gz"), "proteingym_site_table")
    is_func = (
        (df["af2_dist_to_func_site"] <= 5.0)
        | (df["pdb_metal_shell"] == 1)
        | (df["pdb_cofactor_shell"] == 1)
        | (df["uniprot_active_site"] == 1)
        | (df["uniprot_binding_site"] == 1)
    )
    is_core = (df["af2_rsa"] < 0.15) & (~is_func) & (df["af2_plddt"] >= 70)
    df["z_dms_minus_gemme"] = df["z_dms"] - df["z_GEMME"]
    df["z_dms_minus_esmif1"] = df["z_dms"] - df["z_ESM-IF1"]
    df["z_dms_minus_esmc"] = df["z_dms"] - df["z_ESMC-600M"]

    by_assay: dict[str, Any] = {}
    for atype, g in df.groupby("coarse_selection_type"):
        gf = g[is_func.loc[g.index]]
        gc = g[is_core.loc[g.index]]

        def _blk(sub: pd.DataFrame) -> dict[str, Any]:
            if len(sub) == 0:
                return {"n_sites": 0, "n_clusters": 0}
            cols = [
                "z_dms",
                "z_GEMME",
                "z_ESM-IF1",
                "z_dms_minus_gemme",
                "z_dms_minus_esmif1",
                "z_dms_minus_esmc",
                "adv_gemme_over_esmif1",
                "err_gemme",
                "err_esmif1",
                "flag_universal_false_benign",
                "flag_universal_false_deleterious",
            ]
            cl = sub.groupby("homology_cluster")[cols].mean()
            return {
                "n_sites": int(len(sub)),
                "n_assays": int(sub["DMS_id"].nunique()),
                "n_clusters": int(sub["homology_cluster"].nunique()),
                **{c: _cluster_wilcoxon(cl[c]) for c in cols},
            }

        by_assay[str(atype)] = {
            "func_sites": _blk(gf),
            "buried_core": _blk(gc),
        }

    # Direct paired proteins in exploration (Expression/Stability vs Activity/Binding/OrganismalFitness)
    paired_exp: dict[str, Any] = {}
    for uid, g in df.groupby("UniProt_ID"):
        exp_g = g[g["coarse_selection_type"].isin(["Expression", "Stability"])]
        act_g = g[g["coarse_selection_type"].isin(["Activity", "Binding", "OrganismalFitness"])]
        if len(exp_g) == 0 or len(act_g) == 0:
            continue
        em = exp_g.groupby("pos1")[["z_dms", "z_GEMME", "z_ESM-IF1", "err_gemme", "err_esmif1", "adv_gemme_over_esmif1"]].mean()
        am = act_g.groupby("pos1")[["z_dms", "z_GEMME", "z_ESM-IF1", "err_gemme", "err_esmif1", "adv_gemme_over_esmif1"]].mean()
        j = em.join(am, suffixes=("_exp", "_act"), how="inner")
        f_pos = set(g.loc[is_func.loc[g.index], "pos1"].unique())
        c_pos = set(g.loc[is_core.loc[g.index], "pos1"].unique())
        jf = j[j.index.isin(f_pos)]
        jc = j[j.index.isin(c_pos)]
        paired_exp[str(uid)] = {
            "exp_types": sorted(exp_g["coarse_selection_type"].unique().tolist()),
            "act_types": sorted(act_g["coarse_selection_type"].unique().tolist()),
            "n_shared": int(len(j)),
            "n_func": int(len(jf)),
            "n_core": int(len(jc)),
            "func_z_dms_act_minus_exp": round(float((jf["z_dms_act"] - jf["z_dms_exp"]).mean()), 4) if len(jf) else None,
            "func_adv_gemme_esmif1_act": round(float(jf["adv_gemme_over_esmif1_act"].mean()), 4) if len(jf) else None,
            "func_adv_gemme_esmif1_exp": round(float(jf["adv_gemme_over_esmif1_exp"].mean()), 4) if len(jf) else None,
            "func_err_gemme_act": round(float(jf["err_gemme_act"].mean()), 4) if len(jf) else None,
            "func_err_gemme_exp": round(float(jf["err_gemme_exp"].mean()), 4) if len(jf) else None,
            "core_z_dms_act_minus_exp": round(float((jc["z_dms_act"] - jc["z_dms_exp"]).mean()), 4) if len(jc) else None,
            "core_adv_gemme_esmif1_act": round(float(jc["adv_gemme_over_esmif1_act"].mean()), 4) if len(jc) else None,
            "core_adv_gemme_esmif1_exp": round(float(jc["adv_gemme_over_esmif1_exp"].mean()), 4) if len(jc) else None,
        }

    return {
        "by_coarse_selection_type": by_assay,
        "paired_proteins_exploration": paired_exp,
    }


def main() -> int:
    repo_root = find_repo_root()
    proc_c1 = repo_root / "data" / "processed" / "campaign01"
    proc_c2 = repo_root / "data" / "processed" / "campaign02"
    proc_c2.mkdir(parents=True, exist_ok=True)

    summary = {
        "scope_warning": "STRICTLY EXPLORATION SPLIT ONLY — NEVER REPORT AS INDEPENDENT VALIDATION",
        "front1_causal_mpnn": explore_front1_mpnn(proc_c2),
        "front2_idr_msa_gap": explore_front2_msa_idr(proc_c1, proc_c2),
        "front3_clinvar_gene_prior": explore_front3_gene_prior(proc_c2),
        "front4_clinvar_splice_gof": explore_front4_splice_gof(proc_c2),
        "front5_assay_vs_evolution": explore_front5_assay_mismatch(proc_c1),
    }

    out_path = proc_c2 / "exploration_summary.json"
    out_path.write_text(json.dumps(summary, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(f"Wrote {out_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
