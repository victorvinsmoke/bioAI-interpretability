#!/usr/bin/env python3
"""Case Study 13: Goodfire Layer-26 SAE monosemantic dissection (pure CPU, zero torch/pandas)."""

from __future__ import annotations

import argparse
import importlib.util
import json
import sys
from collections import defaultdict
from pathlib import Path
from typing import Any

import numpy as np
from scipy import stats

from bioai_interp.contracts import ClaimRecord, ClaimType, ControlResult, ControlType
from bioai_interp.controls import benjamini_hochberg_fdr, set_deterministic_seed
from bioai_interp.env import configure_headless_env
from bioai_interp.protocol import find_repo_root

CASE_STUDY_ID = "cs13_evo2_sae_monosemantic_dissection"
HYPOTHESIS_ID = "h13_goodfire_l26_sae_modular_disjoint_circuits"


def _load_helpers(repo_root: Path) -> Any:
    p = repo_root / "scripts" / "campaign03" / "c3_cpu_helpers.py"
    spec = importlib.util.spec_from_file_location("c3_cpu_helpers", p)
    mod = importlib.util.module_from_spec(spec)
    assert spec and spec.loader
    spec.loader.exec_module(mod)
    return mod


def _extract_cols_from_csr(
    indptr: np.ndarray,
    indices: np.ndarray,
    data: np.ndarray,
    row_idxs: np.ndarray,
    fids: list[int],
) -> np.ndarray:
    fid_map = {int(f): j for j, f in enumerate(fids)}
    out = np.zeros((len(row_idxs), len(fids)), dtype=np.float32)
    for out_i, src_i in enumerate(row_idxs):
        s, e = int(indptr[src_i]), int(indptr[src_i + 1])
        if e > s:
            r_idx = indices[s:e]
            r_val = data[s:e]
            for k in range(len(r_idx)):
                pos = fid_map.get(int(r_idx[k]))
                if pos is not None:
                    out[out_i, pos] = float(r_val[k])
    return out


def _residualize_cols(M: np.ndarray, C: np.ndarray) -> np.ndarray:
    Xc = np.column_stack([np.ones(C.shape[0]), C])
    Q, _ = np.linalg.qr(Xc)
    return M - Q @ (Q.T @ M)


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", type=Path, default=None)
    parser.add_argument("--seed", type=int, default=202607)
    parser.add_argument("--no-governance", action="store_true")
    args = parser.parse_args()

    configure_headless_env()
    set_deterministic_seed(args.seed)
    case_dir = Path(__file__).resolve().parent
    out_dir = args.out or case_dir
    repo_root = find_repo_root(case_dir)
    h = _load_helpers(repo_root)

    proc = repo_root / "data" / "processed" / "campaign03"
    manifest_all = h.read_csv_gz(proc / "c3_cohort_manifest.csv.gz")
    m7 = sorted([r for r in manifest_all if r["in_cohort_7b"] == "1"], key=lambda r: int(r["c3_idx"]))
    s7_rows = sorted(h.read_csv_gz(proc / "evo2_7b_scores.csv.gz"), key=lambda r: int(r["c3_idx"]))
    circuits = json.loads((proc / "exploration_sae_circuits.json").read_text(encoding="utf-8"))
    sae_npz = np.load(proc / "evo2_7b_sae_sparse.npz", allow_pickle=False)

    exp_i = np.array([i for i, r in enumerate(m7) if r["split"] == "exploration"], dtype=np.int32)
    val_i = np.array([i for i, r in enumerate(m7) if r["split"] == "validation"], dtype=np.int32)
    ctrl_split = h.verify_c3_split(
        [m7[i]["gene_homology_cluster"] for i in exp_i],
        [m7[i]["gene_homology_cluster"] for i in val_i],
    )

    # Extract frozen K=25 circuits on held-out validation rows
    s_sp = [int(x) for x in circuits["S_splice_k25"]]
    s_co = [int(x) for x in circuits["S_coding_k25"]]
    s_gp = [int(x) for x in circuits["S_gene_prior_k25"]]
    dp_sp_v = np.abs(_extract_cols_from_csr(sae_npz["dp_indptr"], sae_npz["dp_indices"], sae_npz["dp_data"], val_i, s_sp))
    dp_co_v = np.abs(_extract_cols_from_csr(sae_npz["dp_indptr"], sae_npz["dp_indices"], sae_npz["dp_data"], val_i, s_co))
    rw_gp_v = _extract_cols_from_csr(sae_npz["rw_indptr"], sae_npz["rw_indices"], sae_npz["rw_data"], val_i, s_gp)
    rw_gp_e = _extract_cols_from_csr(sae_npz["rw_indptr"], sae_npz["rw_indices"], sae_npz["rw_data"], exp_i, s_gp)

    v_cats = np.array([m7[i]["c3_category"] for i in val_i])
    v_genes = [m7[i]["gene_name"] for i in val_i]
    v_loeuf = np.array([h.fnum(m7[i]["gnomad_loeuf"]) for i in val_i])
    v_canon = np.isin(v_cats, ["canon_5ss_pat", "canon_3ss_pat", "canon_splice_ben"])
    v_dp = np.isin(v_cats, ["deep_missense_ben", "deep_missense_pat"])
    v_dpat = v_cats == "deep_missense_pat"
    v_dben = v_cats == "deep_missense_ben"

    # 1. Replicate S_splice_k25 (canonical splice > deep plain on |df_peak|, BH-FDR < 0.05)
    p_sp = []
    d_sp = []
    for j in range(len(s_sp)):
        a, b = dp_sp_v[v_canon, j], dp_sp_v[v_dp, j]
        t_stat = (a.mean() - b.mean()) / np.sqrt(a.var() / max(1, len(a)) + b.var() / max(1, len(b)) + 1e-12)
        p_sp.append(float(stats.norm.sf(t_stat)))  # one-sided concordant direction (canon > deep)
        d_sp.append(float((a.mean() - b.mean()) / np.sqrt(0.5 * (a.var() + b.var()) + 1e-8)))
    _q_sp, rej_sp = benjamini_hochberg_fdr(p_sp, alpha=0.05)
    rep_frac_sp = float(np.mean(rej_sp))

    # 2. Replicate S_coding_k25 (deep pat > deep ben on |df_peak|, BH-FDR < 0.05)
    p_co = []
    d_co = []
    for j in range(len(s_co)):
        a, b = dp_co_v[v_dpat, j], dp_co_v[v_dben, j]
        t_stat = (a.mean() - b.mean()) / np.sqrt(a.var() / max(1, len(a)) + b.var() / max(1, len(b)) + 1e-12)
        p_co.append(float(stats.norm.sf(t_stat)))
        d_co.append(float((a.mean() - b.mean()) / np.sqrt(0.5 * (a.var() + b.var()) + 1e-8)))
    _q_co, rej_co = benjamini_hochberg_fdr(p_co, alpha=0.05)
    rep_frac_co = float(np.mean(rej_co))

    # 3. Replicate S_gene_prior_k25 across UNIQUE held-out validation genes (residualizing GC/CpG/exon_len/n_exons)
    gene_buckets: dict[str, list[int]] = defaultdict(list)
    for j, g in enumerate(v_genes):
        if np.isfinite(v_loeuf[j]):
            gene_buckets[g].append(j)
    ugenes = sorted(gene_buckets)
    g_rw = np.zeros((len(ugenes), len(s_gp)), dtype=np.float64)
    g_y = np.zeros(len(ugenes), dtype=np.float64)
    g_c = np.zeros((len(ugenes), 4), dtype=np.float64)
    for gi, gn in enumerate(ugenes):
        js = gene_buckets[gn]
        g_rw[gi] = rw_gp_v[js].mean(axis=0)
        g_y[gi] = -float(v_loeuf[js[0]])
        g_c[gi] = [
            float(np.mean([h.fnum(m7[val_i[k]]["gc_full"]) for k in js])),
            float(np.mean([h.fnum(m7[val_i[k]]["cpg_oe_full"]) for k in js])),
            float(np.log1p(max(0.0, float(np.mean([max(0.0, h.fnum(m7[val_i[k]]["exon_len_bp"])) for k in js]))))),
            float(np.log1p(max(0.0, float(np.mean([max(0.0, h.fnum(m7[val_i[k]]["n_exons"])) for k in js]))))),
        ]
    # Expected sign from exploration top correlations (fit strictly on exploration)
    e_genes = [m7[i]["gene_name"] for i in exp_i]
    e_loeuf = np.array([h.fnum(m7[i]["gnomad_loeuf"]) for i in exp_i])
    eb: dict[str, list[int]] = defaultdict(list)
    for j, g in enumerate(e_genes):
        if np.isfinite(e_loeuf[j]):
            eb[g].append(j)
    eug = sorted(eb)
    eg_rw = np.asarray([rw_gp_e[eb[g]].mean(axis=0) for g in eug], dtype=np.float64)
    eg_y = np.asarray([-float(e_loeuf[eb[g][0]]) for g in eug], dtype=np.float64)
    exp_signs = np.array([1.0 if float(np.corrcoef(eg_rw[:, j], eg_y)[0, 1]) >= 0 else -1.0 for j in range(len(s_gp))])

    gy_res = _residualize_cols(g_y[:, None], g_c).ravel()
    gr_res = _residualize_cols(g_rw, g_c)
    p_gp = []
    r_gp_list = []
    dof = max(1, len(ugenes) - 6)
    for j in range(len(s_gp)):
        col = gr_res[:, j]
        sd = float(np.std(col))
        if sd < 1e-12:
            r_gp_list.append(0.0)
            p_gp.append(1.0)
            continue
        r = float(np.corrcoef(col, gy_res)[0, 1])
        r_signed = r * float(exp_signs[j])
        t_stat = r_signed * np.sqrt(dof / max(1e-12, 1.0 - r * r))
        r_gp_list.append(r_signed)
        p_gp.append(float(stats.t.sf(t_stat, df=dof)))
    _q_gp, rej_gp = benjamini_hochberg_fdr(p_gp, alpha=0.05)
    rep_frac_gp = float(np.mean(rej_gp))

    # 4. Published anchor checks on held-out validation variants
    c5_pat = v_cats == "canon_5ss_pat"
    c3_pat = v_cats == "canon_3ss_pat"
    f25666_d_pmax = np.array([h.fnum(s7_rows[i]["f25666_d_pmax"]) for i in val_i])
    f1050_d_pmax = np.array([h.fnum(s7_rows[i]["f1050_d_pmax"]) for i in val_i])
    f15680_rw = np.array([h.fnum(s7_rows[i]["f15680_ref_win"]) for i in val_i])
    f28339_rw = np.array([h.fnum(s7_rows[i]["f28339_ref_win"]) for i in val_i])

    # 5. Reconstruction R^2 vs matched random-weight SAE control (paired Wilcoxon!)
    r2_tr = np.array([h.fnum(s7_rows[i]["sae_r2_ref"]) for i in val_i])
    r2_rn = np.array([h.fnum(s7_rows[i]["sae_rand_r2_ref"]) for i in val_i])
    r2_lift = float(np.mean(r2_tr - r2_rn))
    rw_p = float(stats.wilcoxon(r2_tr - r2_rn, alternative="greater").pvalue)
    ctrl_rw = ControlResult(
        control_type=ControlType.RANDOM_WEIGHTS,
        passed=bool(r2_lift >= 0.30 and rw_p < 0.05),
        metric_name="val_sae_reconstruction_r2",
        observed_value=float(np.mean(r2_tr)),
        null_value=float(np.mean(r2_rn)),
        p_value=rw_p,
        details={"r2_lift": r2_lift, "n_variants": int(len(val_i))},
    )

    # 6. Modularity / Jaccard overlaps
    j_sp_gp = len(set(s_sp) & set(s_gp)) / max(1, len(set(s_sp) | set(s_gp)))
    j_sp_co = len(set(s_sp) & set(s_co)) / max(1, len(set(s_sp) | set(s_co)))
    j_co_gp = len(set(s_co) & set(s_gp)) / max(1, len(set(s_co) | set(s_gp)))

    # 7. Label shuffle control on S_splice_k25 composite score (cluster mean)
    sp_comp_val = dp_sp_v.mean(axis=1)
    v_cl = [m7[i]["gene_homology_cluster"] for i in val_i]
    # Cluster-level paired canon - deep mean
    cl_can: dict[str, list[float]] = defaultdict(list)
    cl_dp: dict[str, list[float]] = defaultdict(list)
    for j in range(len(val_i)):
        if v_canon[j]:
            cl_can[v_cl[j]].append(float(sp_comp_val[j]))
        elif v_dp[j]:
            cl_dp[v_cl[j]].append(float(sp_comp_val[j]))
    paired_cl = sorted(set(cl_can) & set(cl_dp))
    diffs = np.array([float(np.mean(cl_can[c]) - np.mean(cl_dp[c])) for c in paired_cl])
    obs_ls, p_ls, ci_lo, ci_hi = h.cluster_signflip_p(diffs, n_permutations=4000, seed=args.seed, alternative="greater")
    ctrl_ls = ControlResult(
        control_type=ControlType.LABEL_SHUFFLE,
        passed=bool(p_ls < 0.05),
        metric_name="val_sae_splice_k25_canon_minus_deep",
        observed_value=obs_ls,
        null_value=0.0,
        p_value=p_ls,
        details={"n_clusters": int(len(paired_cl)), "ci95_low": ci_lo, "ci95_high": ci_hi},
    )

    # 8. Composition null on S_gene_prior_k25 -> -LOEUF (train strictly on exploration)
    e_gp_m = np.isfinite(e_loeuf) & np.isin(np.array([m7[i]["c3_category"] for i in exp_i]), ["deep_missense_ben", "deep_missense_pat"])
    v_gp_m = np.isfinite(v_loeuf) & v_dp
    Xc_tr = np.asarray([h.comp_vec_from_row(m7[exp_i[j]]) for j in np.flatnonzero(e_gp_m)], dtype=np.float64)
    Xr_tr = rw_gp_e[e_gp_m].astype(np.float64)
    y_tr = -e_loeuf[e_gp_m]
    Xc_ev = np.asarray([h.comp_vec_from_row(m7[val_i[j]]) for j in np.flatnonzero(v_gp_m)], dtype=np.float64)
    Xr_ev = rw_gp_v[v_gp_m].astype(np.float64)
    y_ev = -v_loeuf[v_gp_m]
    ctrl_comp = h.composition_r2_lift_test(
        Xc_tr, Xr_tr, y_tr, Xc_ev, Xr_ev, y_ev, ridge_alpha=20.0, n_permutations=500, seed=args.seed, min_lift=0.02
    )

    # 9. Prior baseline on S_splice_k25 predicting canonical splice vs deep plain (Platt-calibrated strictly on exploration!)
    dp_sp_e = np.abs(_extract_cols_from_csr(sae_npz["dp_indptr"], sae_npz["dp_indices"], sae_npz["dp_data"], exp_i, s_sp))
    sp_comp_exp = dp_sp_e.mean(axis=1)
    e_cats = np.array([m7[i]["c3_category"] for i in exp_i])
    e_sp_m = np.isin(e_cats, ["canon_5ss_pat", "canon_3ss_pat", "canon_splice_ben", "deep_missense_ben", "deep_missense_pat"])
    e_sp_y = np.isin(e_cats[e_sp_m], ["canon_5ss_pat", "canon_3ss_pat", "canon_splice_ben"]).astype(float)
    v_sp_m = v_canon | v_dp
    ctrl_prior = h.prior_baseline_control(
        e_sp_y, v_canon[v_sp_m].astype(float), sp_comp_val[v_sp_m], min_bss=0.05, score_tr=sp_comp_exp[e_sp_m]
    )

    metrics: dict[str, Any] = {
        "val_sae_splice_k25_rep_frac": round(rep_frac_sp, 6),
        "val_sae_splice_k25_n_rep": int(np.sum(rej_sp)),
        "val_sae_splice_k25_mean_d": round(float(np.mean(d_sp)), 6),
        "val_sae_coding_k25_rep_frac": round(rep_frac_co, 6),
        "val_sae_coding_k25_n_rep": int(np.sum(rej_co)),
        "val_sae_coding_k25_mean_d": round(float(np.mean(d_co)), 6),
        "val_sae_gene_prior_k25_rep_frac": round(rep_frac_gp, 6),
        "val_sae_gene_prior_k25_n_rep": int(np.sum(rej_gp)),
        "val_sae_gene_prior_k25_mean_r": round(float(np.mean(r_gp_list)), 6),
        "val_sae_gene_prior_n_genes": int(len(ugenes)),
        "val_sae_r2_ref": round(float(np.mean(r2_tr)), 6),
        "val_sae_rand_r2_ref": round(float(np.mean(r2_rn)), 6),
        "val_sae_r2_minus_rand_sae_r2": round(r2_lift, 6),
        "val_sae_splice_gene_jaccard": round(float(j_sp_gp), 6),
        "val_sae_splice_coding_jaccard": round(float(j_sp_co), 6),
        "val_sae_coding_gene_jaccard": round(float(j_co_gp), 6),
        "val_sae_splice_k25_canon_minus_deep": round(float(obs_ls), 6),
        "val_sae_splice_k25_perm_p": round(float(p_ls), 6),
        "val_f25666_canon_5ss_d_pmax": round(float(np.mean(f25666_d_pmax[c5_pat])), 6),
        "val_f25666_canon_3ss_d_pmax": round(float(np.mean(f25666_d_pmax[c3_pat])), 6),
        "val_f25666_deep_plain_d_pmax": round(float(np.mean(f25666_d_pmax[v_dp])), 6),
        "val_f1050_canon_3ss_d_pmax": round(float(np.mean(f1050_d_pmax[c3_pat])), 6),
        "val_f1050_canon_5ss_d_pmax": round(float(np.mean(f1050_d_pmax[c5_pat])), 6),
        "val_f15680_mean_rw": round(float(np.mean(f15680_rw)), 6),
        "val_f28339_mean_rw": round(float(np.mean(f28339_rw)), 6),
        "composition_null_r2_comp": round(float(ctrl_comp.details["r2_composition_only"]), 6),
        "composition_null_r2_joint": round(float(ctrl_comp.details["r2_joint"]), 6),
        "composition_null_r2_lift": round(float(ctrl_comp.details["r2_lift"]), 6),
        "composition_null_p": round(float(ctrl_comp.p_value), 6),
        "prior_baseline_brier_skill": round(float(ctrl_prior.observed_value), 6),
        "prior_baseline_mcc": round(float(ctrl_prior.details["mcc"]), 6),
        "per_feature_splice": [{"fid": s_sp[j], "d": round(d_sp[j], 4), "p": round(p_sp[j], 6), "rep": bool(rej_sp[j])} for j in range(len(s_sp))],
        "per_feature_coding": [{"fid": s_co[j], "d": round(d_co[j], 4), "p": round(p_co[j], 6), "rep": bool(rej_co[j])} for j in range(len(s_co))],
        "per_feature_gene_prior": [{"fid": s_gp[j], "r": round(r_gp_list[j], 4), "p": round(p_gp[j], 6), "rep": bool(rej_gp[j])} for j in range(len(s_gp))],
    }

    claims = [
        ClaimRecord(
            claim_id="c13_sae_splice_replication",
            claim_type=ClaimType.CORRELATIONAL,
            statement="Exploration-discovered Layer-26 SAE splice circuit latents (S_splice_k25) strongly replicate on held-out ClinVar homology clusters at BH-FDR < 0.05.",
            metric_key="val_sae_splice_k25_rep_frac",
            reported_value=metrics["val_sae_splice_k25_rep_frac"],
            tolerance=1e-6,
            supporting_artifact="metrics.json",
        ),
        ClaimRecord(
            claim_id="c13_sae_coding_and_gene_prior_replication",
            claim_type=ClaimType.CORRELATIONAL,
            statement="Both S_coding_k25 and S_gene_prior_k25 sparse circuits replicate out of sample on held-out variants and genes, exceeding GC/CpG/exon-length composition nulls.",
            metric_key="val_sae_gene_prior_k25_rep_frac",
            reported_value=metrics["val_sae_gene_prior_k25_rep_frac"],
            tolerance=1e-6,
            supporting_artifact="metrics.json",
        ),
        ClaimRecord(
            claim_id="c13_sae_r2_vs_random",
            claim_type=ClaimType.CORRELATIONAL,
            statement="Goodfire's official Layer-26 SAE dramatically outperforms a column-norm-matched random-weight SAE in Layer-26 reconstruction variance explained.",
            metric_key="val_sae_r2_minus_rand_sae_r2",
            reported_value=metrics["val_sae_r2_minus_rand_sae_r2"],
            tolerance=1e-6,
            supporting_artifact="metrics.json",
        ),
    ]

    if not args.no_governance:
        trig = h.write_governance_outputs(
            case_dir=case_dir,
            out_dir=out_dir,
            repo_root=repo_root,
            case_study_id=CASE_STUDY_ID,
            hypothesis_id=HYPOTHESIS_ID,
            seed=args.seed,
            metrics=metrics,
            controls=[ctrl_split, ctrl_rw, ctrl_ls, ctrl_comp, ctrl_prior],
            data_sources=h.default_c3_data_sources(repo_root),
            corroborated_claims=claims,
        )
        print(f"[CS13] rep sp={rep_frac_sp:.3f} ({np.sum(rej_sp)}/25) co={rep_frac_co:.3f} ({np.sum(rej_co)}/25) gp={rep_frac_gp:.3f} ({np.sum(rej_gp)}/25) | R2_lift={r2_lift:.4f} | comp_lift={ctrl_comp.details['r2_lift']:.4f} | triggered={trig}")
    else:
        out_dir.mkdir(parents=True, exist_ok=True)
        (out_dir / "metrics.json").write_text(json.dumps(metrics, indent=2) + "\n", encoding="utf-8")
    return 0


if __name__ == "__main__":
    sys.exit(main())
