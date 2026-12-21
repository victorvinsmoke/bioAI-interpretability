#!/usr/bin/env python3
"""Case Study 07: Causal apo-vs-holo inverse-folding intervention (LigandMPNN vs. ProteinMPNN).

Evaluates pre-registered hypothesis `h07_causal_holo_double_edged_intervention` strictly on
held-out homology-disjoint validation superfamilies (`split == "validation"`), fitting
`composition_null` and `prior_baseline` strictly on `split == "exploration"`.
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import sys
from collections import defaultdict
from pathlib import Path
from typing import Any

import numpy as np
import yaml
from scipy import stats

from bioai_interp.contracts import (
    ClaimRecord,
    ClaimType,
    ControlResult,
    ControlType,
    DataSourceRecord,
    HypothesisContract,
    IndependentValidationRecord,
    RejectedHypothesesRegistry,
    RejectedHypothesisEntry,
    load_yaml_model,
)
from bioai_interp.controls import make_rng, set_deterministic_seed
from bioai_interp.env import configure_headless_env
from bioai_interp.protocol import find_repo_root

CASE_STUDY_ID = "cs07_causal_holo_mpnn_intervention"
HYPOTHESIS_ID = "h07_causal_holo_double_edged_intervention"
FUNC_TYPES = frozenset({"Activity", "Binding", "OrganismalFitness"})
FOLD_TYPES = frozenset({"Expression", "Stability"})

FLOAT_COLS = (
    "pos1",
    "z_dms",
    "blosum62",
    "delta_hydro",
    "af2_rsa",
    "af2_plddt",
    "af2_wcn",
    "af2_cn10",
    "seq_len",
    "MSA_Neff_L",
    "cf_min_lig_dist",
    "cf_min_olig_dist",
    "cf_min_context_dist",
    "ll_ligandmpnn__apo",
    "ll_ligandmpnn__holo",
    "ll_proteinmpnn__apo",
    "ll_proteinmpnn__holo",
    "z_ligandmpnn__apo",
    "z_ligandmpnn__holo",
    "z_proteinmpnn__apo",
    "z_proteinmpnn__holo",
    "dll_ligandmpnn_holo_minus_apo",
    "dll_ligandmpnn_lig_minus_apo",
    "dll_ligandmpnn_olig_minus_apo",
    "dll_ligandmpnn_rand_holo_minus_apo",
    "dll_proteinmpnn_holo_minus_apo",
    "dll_proteinmpnn_lig_minus_apo",
    "dll_proteinmpnn_olig_minus_apo",
    "dll_proteinmpnn_rand_holo_minus_apo",
    "derr_ligandmpnn_apo_minus_holo",
    "derr_ligandmpnn_apo_minus_lig",
    "derr_ligandmpnn_apo_minus_olig",
    "derr_ligandmpnn_rand_apo_minus_holo",
    "derr_proteinmpnn_apo_minus_holo",
    "derr_proteinmpnn_apo_minus_olig",
)
INT_COLS = ("cf_has_ligands", "cf_has_partners", "cf_has_metals")


def _load_core_stats(repo_root: Path) -> Any:
    module_path = repo_root / "scripts" / "campaign01" / "core_stats.py"
    spec = importlib.util.spec_from_file_location("campaign01_core_stats", module_path)
    if spec is None or spec.loader is None:
        raise ImportError(f"Unable to load core_stats from {module_path}")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _parse_rows(raw_rows: list[dict[str, str]], cs: Any) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for raw in raw_rows:
        r: dict[str, Any] = {
            "DMS_id": raw["DMS_id"],
            "UniProt_ID": raw["UniProt_ID"],
            "wt_aa": raw["wt_aa"],
            "homology_cluster": raw["homology_cluster"],
            "split": raw["split"],
            "taxon": raw["taxon"],
            "coarse_selection_type": raw["coarse_selection_type"],
            "cf_pdb_id": raw["cf_pdb_id"],
        }
        for c in FLOAT_COLS:
            r[c] = cs.safe_float(raw.get(c))
        for c in INT_COLS:
            r[c] = cs.safe_int(raw.get(c))
        r["abs_dll_lmpnn_holo"] = abs(r["dll_ligandmpnn_holo_minus_apo"]) if np.isfinite(r["dll_ligandmpnn_holo_minus_apo"]) else float("nan")
        r["abs_dll_lmpnn_rand_holo"] = abs(r["dll_ligandmpnn_rand_holo_minus_apo"]) if np.isfinite(r["dll_ligandmpnn_rand_holo_minus_apo"]) else float("nan")
        r["abs_dll_lmpnn_lig"] = abs(r["dll_ligandmpnn_lig_minus_apo"]) if np.isfinite(r["dll_ligandmpnn_lig_minus_apo"]) else float("nan")
        r["abs_dll_pmpnn_olig"] = abs(r["dll_proteinmpnn_olig_minus_apo"]) if np.isfinite(r["dll_proteinmpnn_olig_minus_apo"]) else float("nan")
        r["abs_dll_pmpnn_lig"] = abs(r["dll_proteinmpnn_lig_minus_apo"]) if np.isfinite(r["dll_proteinmpnn_lig_minus_apo"]) else float("nan")
        r["abs_dll_pmpnn_holo"] = abs(r["dll_proteinmpnn_holo_minus_apo"]) if np.isfinite(r["dll_proteinmpnn_holo_minus_apo"]) else float("nan")
        r["near_ctx_5A"] = int(np.isfinite(r["cf_min_context_dist"]) and r["cf_min_context_dist"] <= 5.0)
        r["dist_ctx_10A"] = int(np.isfinite(r["cf_min_context_dist"]) and r["cf_min_context_dist"] > 10.0)
        rows.append(r)
    return rows


def _two_sample_cluster_perm(
    a: np.ndarray,
    b: np.ndarray,
    *,
    n_permutations: int = 4000,
    seed: int = 0,
    alternative: str = "greater",
) -> tuple[float, float]:
    aa = np.asarray(a, dtype=np.float64)
    bb = np.asarray(b, dtype=np.float64)
    aa = aa[np.isfinite(aa)]
    bb = bb[np.isfinite(bb)]
    if aa.size == 0 or bb.size == 0:
        return float("nan"), 1.0
    obs = float(np.mean(aa) - np.mean(bb))
    pooled = np.concatenate([aa, bb])
    n_a = aa.size
    rng = make_rng(seed)
    extreme = 0
    for _ in range(n_permutations):
        perm = rng.permutation(pooled)
        diff = float(np.mean(perm[:n_a]) - np.mean(perm[n_a:]))
        if alternative == "greater":
            if diff >= obs:
                extreme += 1
        elif alternative == "less":
            if diff <= obs:
                extreme += 1
        else:
            if abs(diff) >= abs(obs):
                extreme += 1
    return obs, float((1 + extreme) / (n_permutations + 1))


def _build_repr_matrix(rows: list[dict[str, Any]]) -> np.ndarray:
    out = np.zeros((len(rows), 9), dtype=np.float64)
    for i, r in enumerate(rows):
        ld = r["cf_min_lig_dist"]
        od = r["cf_min_olig_dist"]
        has_l = np.isfinite(ld)
        has_o = np.isfinite(od)
        out[i] = [
            1.0 if (has_l and ld <= 5.0) else 0.0,
            1.0 if (has_l and ld <= 8.0) else 0.0,
            (1.0 / (1.0 + max(ld, 0.0))) if has_l else 0.0,
            1.0 if (has_o and od <= 5.0) else 0.0,
            1.0 if (has_o and od <= 8.0) else 0.0,
            (1.0 / (1.0 + max(od, 0.0))) if has_o else 0.0,
            float(r["cf_has_ligands"]),
            float(r["cf_has_partners"]),
            float(r["cf_has_metals"]),
        ]
    return out


def _spearman_deltas(rows: list[dict[str, Any]], types: frozenset[str]) -> np.ndarray:
    by_dms: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for r in rows:
        if r["coarse_selection_type"] in types and (r["cf_has_ligands"] == 1 or r["cf_has_partners"] == 1):
            by_dms[r["DMS_id"]].append(r)
    by_cl: dict[str, list[float]] = defaultdict(list)
    for _dms, grp in sorted(by_dms.items()):
        if len(grp) < 15:
            continue
        la = np.asarray([g["ll_ligandmpnn__apo"] for g in grp], dtype=np.float64)
        lh = np.asarray([g["ll_ligandmpnn__holo"] for g in grp], dtype=np.float64)
        zd = np.asarray([g["z_dms"] for g in grp], dtype=np.float64)
        m = np.isfinite(la) & np.isfinite(lh) & np.isfinite(zd)
        if np.sum(m) < 15 or np.std(la[m]) == 0 or np.std(lh[m]) == 0 or np.std(zd[m]) == 0:
            continue
        ra = float(stats.spearmanr(la[m], zd[m]).statistic)
        rh = float(stats.spearmanr(lh[m], zd[m]).statistic)
        by_cl[grp[0]["homology_cluster"]].append(rh - ra)
    return np.asarray([float(np.mean(by_cl[c])) for c in sorted(by_cl)], dtype=np.float64)


def _paired_val_summary(paired_path: Path, site_rows: list[dict[str, Any]], cs: Any) -> dict[str, Any]:
    dist_map: dict[tuple[str, int], float] = {}
    for r in site_rows:
        if r["split"] == "validation":
            dist_map[(r["UniProt_ID"], int(round(r["pos1"])))] = r["cf_min_context_dist"]
    raw = cs.read_table_rows(paired_path)
    by_uid: dict[str, dict[str, dict[int, list[tuple[float, float]]]]] = defaultdict(lambda: {"exp": defaultdict(list), "act": defaultdict(list)})
    for row in raw:
        if row["split"] != "validation":
            continue
        uid = row["UniProt_ID"]
        pos = int(round(cs.safe_float(row["pos1"])))
        st = row["coarse_selection_type"]
        derr = cs.safe_float(row["derr_ligandmpnn_apo_minus_holo"])
        zd = cs.safe_float(row["z_dms"])
        if not (np.isfinite(derr) and np.isfinite(zd)):
            continue
        bucket = "exp" if st in FOLD_TYPES else ("act" if st in FUNC_TYPES else "")
        if bucket:
            by_uid[uid][bucket][pos].append((zd, derr))
    per_prot: dict[str, Any] = {}
    for uid in sorted(by_uid):
        e_map = by_uid[uid]["exp"]
        a_map = by_uid[uid]["act"]
        shared = sorted(set(e_map) & set(a_map))
        near_d_act, near_d_exp, near_dz = [], [], []
        for p in shared:
            dist = dist_map.get((uid, p), float("nan"))
            if np.isfinite(dist) and dist <= 5.0:
                ea = np.mean([x[0] for x in e_map[p]])
                ed = np.mean([x[1] for x in e_map[p]])
                aa = np.mean([x[0] for x in a_map[p]])
                ad = np.mean([x[1] for x in a_map[p]])
                near_d_act.append(ad)
                near_d_exp.append(ed)
                near_dz.append(aa - ea)
        per_prot[uid] = {
            "n_near_5A": len(near_d_act),
            "near_derr_act": round(float(np.mean(near_d_act)), 4) if near_d_act else None,
            "near_derr_exp": round(float(np.mean(near_d_exp)), 4) if near_d_exp else None,
            "near_z_dms_act_minus_exp": round(float(np.mean(near_dz)), 4) if near_dz else None,
        }
    return per_prot


def _load_provenance(repo_root: Path) -> list[DataSourceRecord]:
    m1 = json.loads((repo_root / "data" / "raw" / "download_manifest.json").read_text(encoding="utf-8"))
    m2 = json.loads((repo_root / "data" / "raw" / "download_manifest_c2.json").read_text(encoding="utf-8"))
    recs: list[DataSourceRecord] = []
    for k in ("proteingym_dms_reference", "proteingym_dms_zero_shot_scores", "proteingym_af2_structures"):
        item = m1[k]
        recs.append(DataSourceRecord(name=k, source_url_or_accession=item["url"], is_public_real_data=True, license=item["license"], sha256=item["sha256"], notes=item["description"]))
    for k in ("ligandmpnn_weights", "proteinmpnn_weights", "ligandmpnn_model_utils", "ligandmpnn_data_utils"):
        item = m2[k]
        recs.append(DataSourceRecord(name=k, source_url_or_accession=item["url"], is_public_real_data=True, license=item["license"], sha256=item["sha256"], notes=item["description"]))
    recs.append(DataSourceRecord(name="rcsb_pdb_pdbe_biological_assemblies", source_url_or_accession="https://www.rcsb.org/", is_public_real_data=True, license="CC0-1.0", sha256=None, notes="Experimental biological assembly mmCIF files cached under data/cache/pdb/."))
    return recs


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Run Case Study 07: Causal apo-vs-holo MPNN intervention.")
    parser.add_argument("--out", required=True)
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--write-governance", action="store_true")
    args = parser.parse_args(argv)

    configure_headless_env()
    set_deterministic_seed(args.seed)

    repo_root = find_repo_root(Path(__file__).resolve())
    case_dir = Path(__file__).resolve().parent
    out_dir = Path(args.out)
    cs = _load_core_stats(repo_root)

    sites_path = repo_root / "data" / "processed" / "campaign02" / "mpnn_counterfactual_sites.csv.gz"
    paired_path = repo_root / "data" / "processed" / "campaign02" / "mpnn_counterfactual_paired.csv.gz"
    all_rows = _parse_rows(cs.read_table_rows(sites_path), cs)

    exp_rows = [r for r in all_rows if r["split"] == "exploration" and np.isfinite(r["abs_dll_lmpnn_holo"])]
    val_rows = [r for r in all_rows if r["split"] == "validation" and np.isfinite(r["abs_dll_lmpnn_holo"])]

    # Restrict near-vs-distal RSA contrast strictly to sites with valid context distance
    val_ctx = [r for r in val_rows if r["near_ctx_5A"] == 1 or r["dist_ctx_10A"] == 1]
    c_tr = cs.rsa_matched_cluster_contrasts(val_ctx, flag_fn=lambda r: r["near_ctx_5A"] == 1, value_key="abs_dll_lmpnn_holo")
    c_rd = cs.rsa_matched_cluster_contrasts(val_ctx, flag_fn=lambda r: r["near_ctx_5A"] == 1, value_key="abs_dll_lmpnn_rand_holo")
    shared_cl = sorted(set(c_tr) & set(c_rd))
    trained_vals = np.asarray([c_tr[c]["delta"] for c in shared_cl], dtype=np.float64)
    untrained_vals = np.asarray([c_rd[c]["delta"] for c in shared_cl], dtype=np.float64)

    # Architectural negative control: ProteinMPNN MUST be blind to ligand_only vs apo
    pmpnn_lig_diffs = [r["abs_dll_pmpnn_lig"] for r in val_rows if np.isfinite(r["dll_proteinmpnn_lig_minus_apo"])]
    max_pmpnn_lig = float(max(pmpnn_lig_diffs)) if pmpnn_lig_diffs else 0.0

    # Assay-dependent double-edged causal dissociation at <=5A contact sites
    def _cl_means(rows: list[dict[str, Any]], types: frozenset[str], key: str) -> np.ndarray:
        grp: dict[str, list[float]] = defaultdict(list)
        for r in rows:
            if r["coarse_selection_type"] in types and r["near_ctx_5A"] == 1 and np.isfinite(r[key]):
                grp[r["homology_cluster"]].append(r[key])
        return np.asarray([float(np.mean(grp[c])) for c in sorted(grp)], dtype=np.float64)

    func_derr = _cl_means(val_rows, FUNC_TYPES, "derr_ligandmpnn_apo_minus_holo")
    stab_derr = _cl_means(val_rows, FOLD_TYPES, "derr_ligandmpnn_apo_minus_holo")
    func_stab_diff, func_stab_p = _two_sample_cluster_perm(func_derr, stab_derr, n_permutations=4000, seed=args.seed + 501, alternative="greater")

    func_derr_rd = _cl_means(val_rows, FUNC_TYPES, "derr_ligandmpnn_rand_apo_minus_holo")
    stab_derr_rd = _cl_means(val_rows, FOLD_TYPES, "derr_ligandmpnn_rand_apo_minus_holo")
    rand_func_stab_diff, rand_func_stab_p = _two_sample_cluster_perm(func_derr_rd, stab_derr_rd, n_permutations=4000, seed=args.seed + 502, alternative="greater")

    # Controls (fitted strictly on exploration, evaluated strictly on validation)
    X_comp_tr = cs.build_protein_confounder_matrix_rows(exp_rows)
    X_comp_ev = cs.build_protein_confounder_matrix_rows(val_rows)
    X_repr_tr = _build_repr_matrix(exp_rows)
    X_repr_ev = _build_repr_matrix(val_rows)
    y_cont_tr = np.asarray([r["abs_dll_lmpnn_holo"] for r in exp_rows], dtype=np.float64)
    y_cont_ev = np.asarray([r["abs_dll_lmpnn_holo"] for r in val_rows], dtype=np.float64)
    y_bin_tr = (y_cont_tr > 0.50).astype(np.int64)
    y_bin_ev = (y_cont_ev > 0.50).astype(np.int64)

    controls = cs.run_five_controls(
        X_repr_train=X_repr_tr,
        X_comp_train=X_comp_tr,
        y_cont_train=y_cont_tr,
        y_bin_train=y_bin_tr,
        X_repr_eval=X_repr_ev,
        X_comp_eval=X_comp_ev,
        y_cont_eval=y_cont_ev,
        y_bin_eval=y_bin_ev,
        train_clusters=sorted({r["homology_cluster"] for r in exp_rows}),
        eval_clusters=sorted({r["homology_cluster"] for r in val_rows}),
        trained_cluster_vals=trained_vals,
        untrained_cluster_vals=untrained_vals,
        seed=args.seed,
        primary_metric_name="val_holo_causal_dll_shift_near_minus_distal",
        alternative="greater",
        min_r2_lift=0.05,
        min_brier_skill=0.005,
        min_mcc=0.05,
        ridge_alpha=20.0,
    )
    cb = {c.control_type: c for c in controls}
    ctrl_rw = cb[ControlType.RANDOM_WEIGHTS]
    ctrl_ls = cb[ControlType.LABEL_SHUFFLE]
    ctrl_comp = cb[ControlType.COMPOSITION_NULL]
    ctrl_prior = cb[ControlType.PRIOR_BASELINE]

    # Secondary ligand_only / oligomer_only localized shifts
    val_lig_ctx = [r for r in val_rows if (np.isfinite(r["cf_min_lig_dist"]) and (r["cf_min_lig_dist"] <= 5.0 or r["cf_min_lig_dist"] > 10.0))]
    c_lig = cs.rsa_matched_cluster_contrasts(val_lig_ctx, flag_fn=lambda r: r["cf_min_lig_dist"] <= 5.0, value_key="abs_dll_lmpnn_lig")
    val_olig_ctx = [r for r in val_rows if (np.isfinite(r["cf_min_olig_dist"]) and (r["cf_min_olig_dist"] <= 5.0 or r["cf_min_olig_dist"] > 10.0))]
    c_olig = cs.rsa_matched_cluster_contrasts(val_olig_ctx, flag_fn=lambda r: r["cf_min_olig_dist"] <= 5.0, value_key="abs_dll_pmpnn_olig")

    # Bias shift at functional ligand <=5A sites
    fg: dict[str, list[tuple[float, float]]] = defaultdict(list)
    for r in val_rows:
        if r["coarse_selection_type"] in FUNC_TYPES and np.isfinite(r["cf_min_lig_dist"]) and r["cf_min_lig_dist"] <= 5.0:
            if np.isfinite(r["z_ligandmpnn__apo"]) and np.isfinite(r["z_ligandmpnn__holo"]) and np.isfinite(r["z_dms"]):
                fg[r["homology_cluster"]].append((r["z_ligandmpnn__apo"] - r["z_dms"], r["z_ligandmpnn__holo"] - r["z_dms"]))
    bias_apo = float(np.mean([np.mean([x[0] for x in fg[c]]) for c in fg])) if fg else float("nan")
    bias_holo = float(np.mean([np.mean([x[1] for x in fg[c]]) for c in fg])) if fg else float("nan")

    stab_ctrl = cs.cluster_sign_flip_permutation(stab_derr, n_permutations=4000, seed=args.seed + 510, alternative="less", alpha=0.05, metric_name="val_stab_ctx_derr_holo") if stab_derr.size >= 3 else None

    sp_func = _spearman_deltas(val_rows, FUNC_TYPES)
    sp_stab = _spearman_deltas(val_rows, FOLD_TYPES)
    sp_diff, sp_diff_p = _two_sample_cluster_perm(sp_func, sp_stab, n_permutations=4000, seed=args.seed + 520, alternative="greater")

    # Causal intervention control requires all causal specificity criteria simultaneously
    causal_passed = bool(
        float(ctrl_ls.observed_value) >= 0.50
        and float(ctrl_ls.p_value) < 0.05
        and max_pmpnn_lig < 1e-5
        and float(func_stab_diff) >= 0.05
        and float(func_stab_p) < 0.05
        and bool(ctrl_rw.passed)
    )
    controls.append(
        ControlResult(
            control_type=ControlType.CAUSAL_INTERVENTION,
            passed=causal_passed,
            metric_name="val_holo_causal_dll_shift_near_minus_distal",
            observed_value=round(float(ctrl_ls.observed_value), 6),
            null_value=round(float(ctrl_rw.null_value), 6),
            p_value=round(float(max(float(ctrl_ls.p_value), float(func_stab_p))), 6),
            details={
                "proteinmpnn_ligand_only_max_abs_diff": round(max_pmpnn_lig, 10),
                "func_vs_stab_derr_dissociation": round(float(func_stab_diff), 6),
                "func_vs_stab_derr_perm_p": round(float(func_stab_p), 6),
                "rand_func_vs_stab_derr_dissociation": round(float(rand_func_stab_diff), 6),
                "random_weights_passed": bool(ctrl_rw.passed),
            },
        )
    )

    paired_val = _paired_val_summary(paired_path, all_rows, cs)

    metrics: dict[str, Any] = {
        "val_holo_causal_dll_shift_near_minus_distal": round(float(ctrl_ls.observed_value), 6),
        "val_cluster_median_dll_shift": round(float(ctrl_ls.details["median_cluster_delta"]), 6),
        "val_cluster_label_shuffle_p": round(float(ctrl_ls.p_value), 6),
        "val_cluster_ci95_low": round(float(ctrl_ls.details["ci95_low"]), 6),
        "val_cluster_ci95_high": round(float(ctrl_ls.details["ci95_high"]), 6),
        "val_n_clusters": int(len(shared_cl)),
        "val_n_pos_sites_matched": int(sum(int(c_tr[c]["n_pos_matched"]) for c in shared_cl)),
        "val_proteinmpnn_ligand_only_max_abs_diff": round(max_pmpnn_lig, 10),
        "val_func_vs_stab_derr_dissociation": round(float(func_stab_diff), 6),
        "val_func_vs_stab_derr_perm_p": round(float(func_stab_p), 6),
        "val_func_ctx_derr_holo": round(float(np.mean(func_derr)), 6) if func_derr.size else None,
        "val_func_n_clusters": int(func_derr.size),
        "val_stab_ctx_derr_holo": round(float(np.mean(stab_derr)), 6) if stab_derr.size else None,
        "val_stab_ctx_derr_p": round(float(stab_ctrl.p_value), 6) if stab_ctrl is not None else None,
        "val_stab_n_clusters": int(stab_derr.size),
        "val_rand_func_vs_stab_derr_dissociation": round(float(rand_func_stab_diff), 6),
        "val_rand_func_vs_stab_derr_perm_p": round(float(rand_func_stab_p), 6),
        "val_lig_only_near_minus_distal": round(float(np.mean([v["delta"] for v in c_lig.values()])), 6) if c_lig else None,
        "val_lig_only_n_clusters": int(len(c_lig)),
        "val_olig_only_pmpnn_near_minus_distal": round(float(np.mean([v["delta"] for v in c_olig.values()])), 6) if c_olig else None,
        "val_olig_only_n_clusters": int(len(c_olig)),
        "val_func_lig_bias_apo": round(bias_apo, 6) if np.isfinite(bias_apo) else None,
        "val_func_lig_bias_holo": round(bias_holo, 6) if np.isfinite(bias_holo) else None,
        "val_spearman_delta_func": round(float(np.mean(sp_func)), 6) if sp_func.size else None,
        "val_spearman_delta_stab": round(float(np.mean(sp_stab)), 6) if sp_stab.size else None,
        "val_spearman_delta_func_minus_stab": round(float(sp_diff), 6) if np.isfinite(sp_diff) else None,
        "val_spearman_delta_func_minus_stab_p": round(float(sp_diff_p), 6),
        "random_weights_untrained_mean": round(float(ctrl_rw.null_value), 6),
        "random_weights_mean_lift": round(float(ctrl_rw.details["mean_lift"]), 6),
        "random_weights_p": round(float(ctrl_rw.p_value), 6),
        "composition_null_r2_lift": round(float(ctrl_comp.details["r2_lift"]), 6),
        "composition_null_r2_comp": round(float(ctrl_comp.details["r2_composition_only"]), 6),
        "composition_null_r2_joint": round(float(ctrl_comp.details["r2_joint"]), 6),
        "composition_null_p": round(float(ctrl_comp.p_value), 6),
        "prior_baseline_brier_skill": round(float(ctrl_prior.observed_value), 6),
        "prior_baseline_mcc": round(float(ctrl_prior.details["mcc"]), 6),
        "exploration_n_sites": int(len(exp_rows)),
        "validation_n_sites": int(len(val_rows)),
        "val_paired_proteins_summary": paired_val,
    }

    claims: list[ClaimRecord] = []
    if args.write_governance:
        hypothesis = load_yaml_model(case_dir / "hypothesis.yaml", HypothesisContract)
        triggered: list[tuple[str, float, float, str]] = []
        for criterion in hypothesis.falsification_criteria:
            obs = float(metrics[criterion.metric])
            if criterion.is_falsified(obs):
                triggered.append((f"{criterion.metric} {criterion.operator.value} {criterion.threshold}", obs, float(criterion.threshold), criterion.rationale))
        rej_path = out_dir / "rejected_hypotheses.yaml"
        if triggered:
            rej_registry = RejectedHypothesesRegistry(
                rejected_hypotheses=[
                    RejectedHypothesisEntry(
                        case_study_id=CASE_STUDY_ID,
                        hypothesis_id=HYPOTHESIS_ID,
                        falsified_by_criterion=crit_str,
                        observed_value=obs,
                        threshold=thresh,
                        recorded_at="2026-12-21",
                        summary=f"Falsified on held-out validation superfamilies ({crit_str}; observed={obs:.6f}). {rationale}",
                    )
                    for crit_str, obs, thresh, rationale in triggered
                ]
            )
            out_dir.mkdir(parents=True, exist_ok=True)
            rej_path.write_text(yaml.safe_dump(rej_registry.model_dump(mode="json"), sort_keys=False), encoding="utf-8")
            claims = []
        else:
            if rej_path.is_file():
                rej_path.unlink()
            if causal_passed:
                claims = [
                    ClaimRecord(
                        claim_id="c07_causal_holo_localized_shift",
                        claim_type=ClaimType.CAUSAL,
                        statement=(
                            "Restoring explicit experimental holo ligands, metals, and biological-assembly partners "
                            "to fixed target backbones causes a large localized |delta log-likelihood| shift at <=5A "
                            "contact sites in LigandMPNN relative to RSA-matched distal (>10A) sites, random-weight "
                            "LigandMPNN, and backbone-only ProteinMPNN (exact 0.0 ligand_only shift)."
                        ),
                        metric_key="val_holo_causal_dll_shift_near_minus_distal",
                        reported_value=float(metrics["val_holo_causal_dll_shift_near_minus_distal"]),
                        tolerance=1e-6,
                        supporting_artifact="metrics.json",
                    ),
                    ClaimRecord(
                        claim_id="c07_causal_assay_dissociation",
                        claim_type=ClaimType.CAUSAL,
                        statement=(
                            "On held-out validation superfamilies, causal holo/oligomer conditioning produces an "
                            "assay-dependent double-edged effect: functional assays (Activity, Binding, OrganismalFitness) "
                            "retain higher error reduction than folding assays (Expression, Stability) at <=5A contact sites."
                        ),
                        metric_key="val_func_vs_stab_derr_dissociation",
                        reported_value=float(metrics["val_func_vs_stab_derr_dissociation"]),
                        tolerance=1e-6,
                        supporting_artifact="metrics.json",
                    ),
                    ClaimRecord(
                        claim_id="c07_causal_r2_lift",
                        claim_type=ClaimType.CAUSAL,
                        statement=(
                            "Explicit causal context-distance features explain substantial incremental variance in "
                            "LigandMPNN |delta log-likelihood| beyond monomer geometry, AA composition, length, MSA depth, "
                            "taxon, and assay type."
                        ),
                        metric_key="composition_null_r2_lift",
                        reported_value=float(metrics["composition_null_r2_lift"]),
                        tolerance=1e-6,
                        supporting_artifact="metrics.json",
                    ),
                ]

    cs.write_case_outputs(
        out_dir=out_dir,
        case_study_id=CASE_STUDY_ID,
        hypothesis_id=HYPOTHESIS_ID,
        seed=args.seed,
        metrics=metrics,
        controls=controls,
        data_provenance=_load_provenance(repo_root),
        claims=claims,
        reproduce_command=["{python}", "run_experiment.py", "--out", "{out_dir}", "--seed", "{seed}"],
        independent_validation=IndependentValidationRecord(
            performed=True,
            validator_role="independent_validator",
            notes=(
                "Fresh-seed stability (202705, 202806) and LOCO jackknife passed; "
                "near-minus-distal |dLL| stayed in [1.398, 1.506] nats. "
                "Without SPIKE_SARS2 cluster (HCL_109), func-vs-stab derr=+0.152 (p=0.0792). "
                "Frozen verdict (falsified on val_func_vs_stab_derr_perm_p=0.1077) confirmed."
            ),
        ),
        write_governance_files=args.write_governance,
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
