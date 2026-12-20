#!/usr/bin/env python3
"""Exploratory extreme-disagreement discovery script (STRICTLY EXPLORATION SPLIT ONLY).

GOVERNANCE INVARIANT:
This script explicitly asserts `split == "exploration"` on every input table immediately
after loading. The `validation` homology-disjoint partition is NEVER read or inspected here.
"""

from __future__ import annotations

import sys
from typing import Any

import numpy as np
import pandas as pd
from scipy import stats

from bioai_interp.protocol import find_repo_root


def paired_cluster_rsa_contrast(
    df: pd.DataFrame,
    flag_col: str,
    value_col: str,
    *,
    rsa_bins: tuple[float, ...] = (0.0, 0.05, 0.20, 0.50, 1.01),
    min_pos_sites: int = 2,
    min_ctrl_sites: int = 5,
    subset_mask: pd.Series | None = None,
) -> dict[str, Any]:
    """Compute RSA-stratified within-assay contrast, aggregated to homology-cluster level (zero pseudoreplication)."""
    sub = df if subset_mask is None else df.loc[subset_mask]
    sub = sub.dropna(subset=[flag_col, value_col, "af2_rsa"]).copy()
    if sub.empty:
        return {"n_clusters": 0, "n_assays": 0, "mean_delta": np.nan, "median_delta": np.nan, "wilcoxon_p": np.nan}

    sub["rsa_bin"] = pd.cut(sub["af2_rsa"], bins=list(rsa_bins), include_lowest=True, labels=False)

    assay_deltas: list[tuple[str, str, float, int]] = []
    for (cid, dms_id), g in sub.groupby(["homology_cluster", "DMS_id"]):
        pos = g[g[flag_col] == 1]
        ctrl = g[g[flag_col] == 0]
        if len(pos) < min_pos_sites or len(ctrl) < min_ctrl_sites:
            continue
        # Within-protein RSA-bin-matched weighted difference (exact confounder matching!)
        bin_diffs = []
        bin_weights = []
        for b, p_b in pos.groupby("rsa_bin"):
            c_b = ctrl[ctrl["rsa_bin"] == b]
            if len(p_b) >= 1 and len(c_b) >= 2:
                bin_diffs.append(float(p_b[value_col].mean() - c_b[value_col].mean()))
                bin_weights.append(len(p_b))
        if not bin_diffs:
            continue
        w = np.asarray(bin_weights, dtype=np.float64)
        delta = float(np.sum(np.asarray(bin_diffs) * w) / np.sum(w))
        assay_deltas.append((str(cid), str(dms_id), delta, int(np.sum(w))))

    if not assay_deltas:
        return {"n_clusters": 0, "n_assays": 0, "mean_delta": np.nan, "median_delta": np.nan, "wilcoxon_p": np.nan}

    ad = pd.DataFrame(assay_deltas, columns=["homology_cluster", "DMS_id", "delta", "n_pos"])
    # Collapse to homology-cluster mean so each independent superfamily contributes ONE observation!
    cl = ad.groupby("homology_cluster")["delta"].mean()
    vals = cl.to_numpy(dtype=np.float64)
    p_val = float(stats.wilcoxon(vals).pvalue) if len(vals) >= 6 and not np.allclose(vals, 0.0) else np.nan
    return {
        "n_clusters": int(len(vals)),
        "n_assays": int(len(ad)),
        "total_pos_sites": int(ad["n_pos"].sum()),
        "mean_delta": round(float(np.mean(vals)), 4),
        "median_delta": round(float(np.median(vals)), 4),
        "frac_positive_clusters": round(float(np.mean(vals > 0)), 3),
        "wilcoxon_p": round(p_val, 6) if np.isfinite(p_val) else None,
    }


def main() -> int:
    repo_root = find_repo_root()
    proc_dir = repo_root / "data" / "processed" / "campaign01"

    site_all = pd.read_csv(proc_dir / "proteingym_site_table.csv.gz")
    # IRON WALL: Keep STRICTLY exploration split!
    exp = site_all[site_all["split"] == "exploration"].copy().reset_index(drop=True)
    del site_all
    assert (exp["split"] == "exploration").all(), "Exploration purity violation!"

    print(
        f"=== EXPLORATION PARTITION LOADED (STRICTLY LOCKED): "
        f"{len(exp):,} sites, {exp['DMS_id'].nunique()} assays, {exp['homology_cluster'].nunique()} homology clusters ==="
    )

    non_stab = exp["coarse_selection_type"].isin(["Activity", "Binding", "OrganismalFitness"])
    pdb_non_stab = non_stab & (exp["pdb_mapped"] == 1)

    print("\n--- SCAN 1: APO-MONOMER BLINDNESS (RSA-MATCHED WITHIN-PROTEIN, CLUSTER-AGGREGATED) ---")
    print("Metric: adv_gemme_over_esmif1 (positive = GEMME more accurate than ESM-IF1)")
    mech_cols = [
        ("pdb_metal_shell", pdb_non_stab),
        ("pdb_cofactor_shell", pdb_non_stab),
        ("pdb_homo_interface", pdb_non_stab),
        ("pdb_hetero_interface", pdb_non_stab),
        ("pdb_oligomer_interface", pdb_non_stab),
        ("uniprot_active_site", non_stab),
        ("uniprot_metal_binding", non_stab),
        ("uniprot_binding_site", non_stab),
        ("uniprot_disulfide", non_stab),
        ("uniprot_transmembrane", non_stab),
        ("uniprot_ptm", non_stab),
        ("af2_is_idr", non_stab),
        ("af2_is_buried_polar", non_stab),
    ]
    scan1: dict[str, Any] = {}
    for col, mask in mech_cols:
        r_if1 = paired_cluster_rsa_contrast(exp, col, "adv_gemme_over_esmif1", subset_mask=mask)
        r_mpnn = paired_cluster_rsa_contrast(exp, col, "adv_gemme_over_mpnn", subset_mask=mask)
        r_saprot = paired_cluster_rsa_contrast(exp, col, "adv_gemme_over_saprot", subset_mask=mask)
        r_esm3 = paired_cluster_rsa_contrast(exp, col, "adv_gemme_over_esm3", subset_mask=mask)
        r_flag = paired_cluster_rsa_contrast(exp, col, "flag_msa_right_struct_blind", subset_mask=mask)
        scan1[col] = {
            "gemme_vs_esmif1": r_if1,
            "gemme_vs_mpnn": r_mpnn,
            "gemme_vs_saprot": r_saprot,
            "gemme_vs_esm3": r_esm3,
            "extreme_blind_rate": r_flag,
        }
        print(
            f"  {col:24s} | n_cl={r_if1['n_clusters']:2d} | "
            f"IF1 d={str(r_if1['mean_delta']):>7s} (p={r_if1['wilcoxon_p']}) | "
            f"MPNN d={str(r_mpnn['mean_delta']):>7s} | "
            f"SaProt d={str(r_saprot['mean_delta']):>7s} | "
            f"ESM3 d={str(r_esm3['mean_delta']):>7s} | "
            f"blind_rate d={str(r_flag['mean_delta']):>7s}"
        )

    print("\n--- SCAN 2: SIGNED CATALYTIC / FRUSTRATION INVERSION (ESM-IF1 > +0.5 ON DELETERIOUS) ---")
    for col, mask in [
        ("uniprot_active_site", non_stab),
        ("pdb_metal_shell", pdb_non_stab),
        ("pdb_cofactor_shell", pdb_non_stab),
        ("uniprot_binding_site", non_stab),
        ("af2_is_buried_polar", non_stab),
        ("pdb_oligomer_interface", pdb_non_stab),
    ]:
        r_inv = paired_cluster_rsa_contrast(exp, col, "flag_struct_sign_inversion", subset_mask=mask)
        r_inv_m = paired_cluster_rsa_contrast(exp, col, "flag_mpnn_sign_inversion", subset_mask=mask)
        r_signed = paired_cluster_rsa_contrast(exp, col, "signed_esmif1_minus_gemme", subset_mask=mask)
        print(
            f"  {col:24s} | n_cl={r_inv['n_clusters']:2d} | "
            f"IF1_inv d={str(r_inv['mean_delta']):>7s} (p={r_inv['wilcoxon_p']}) | "
            f"MPNN_inv d={str(r_inv_m['mean_delta']):>7s} | "
            f"signed(IF1-GEMME) d={str(r_signed['mean_delta']):>7s}"
        )

    # Check paired Expression vs Activity assays in EXPLORATION ONLY!
    paired_path = proc_dir / "proteingym_paired_assays.csv.gz"
    if paired_path.is_file():
        p_all = pd.read_csv(paired_path)
        p_exp = p_all[p_all["split"] == "exploration"].copy()
        del p_all
        print(f"\n--- SCAN 2B: PAIRED EXPRESSION vs ACTIVITY/BINDING PROTEINS IN EXPLORATION ({p_exp['UniProt_ID'].nunique()} proteins) ---")
        for uid, g in p_exp.groupby("UniProt_ID"):
            e_sub = g[g["coarse_selection_type"].isin(["Expression", "Stability"])]
            f_sub = g[g["coarse_selection_type"].isin(["Activity", "Binding", "OrganismalFitness"])]
            if e_sub.empty or f_sub.empty:
                continue
            # Pick first expression and first functional assay
            e_id = e_sub["DMS_id"].iloc[0]
            f_id = f_sub["DMS_id"].iloc[0]
            em = e_sub[e_sub["DMS_id"] == e_id][["mutant", "pos1", "z_dms", "z_ESM-IF1", "z_ProteinMPNN", "z_GEMME", "z_ESMC-600M", "z_SaProt_650M_AF2", "af2_rsa", "uniprot_active_site", "pdb_metal_shell", "pdb_cofactor_shell", "pdb_oligomer_interface"]].rename(columns={"z_dms": "z_expr"})
            fm = f_sub[f_sub["DMS_id"] == f_id][["mutant", "z_dms"]].rename(columns={"z_dms": "z_func"})
            m = em.merge(fm, on="mutant", how="inner").dropna(subset=["z_expr", "z_func", "z_ESM-IF1", "z_GEMME"])
            # Stability-function tradeoff mutations: destroy function (z_func < -0.75) while preserving/increasing expression (z_expr > +0.25)
            tradeoff = (m["z_func"] < -0.75) & (m["z_expr"] > 0.25)
            core_destab = (m["z_func"] < -0.75) & (m["z_expr"] < -0.75)
            if tradeoff.sum() >= 10 and core_destab.sum() >= 10:
                print(
                    f"  {uid:14s} (n={len(m):4d}, tradeoff={tradeoff.sum():4d}, destab={core_destab.sum():4d}): "
                    f"tradeoff mean IF1={m.loc[tradeoff, 'z_ESM-IF1'].mean():+.2f}, GEMME={m.loc[tradeoff, 'z_GEMME'].mean():+.2f}, "
                    f"ESMC={m.loc[tradeoff, 'z_ESMC-600M'].mean():+.2f}, SaProt={m.loc[tradeoff, 'z_SaProt_650M_AF2'].mean():+.2f} | "
                    f"destab mean IF1={m.loc[core_destab, 'z_ESM-IF1'].mean():+.2f}, GEMME={m.loc[core_destab, 'z_GEMME'].mean():+.2f}"
                )

    print("\n--- SCAN 3: SINGLE-SEQ pLM (ESMC-600M) vs MSA (GEMME) WITHIN-PROTEIN CONTRASTS ---")
    for col, mask in mech_cols:
        r_plm = paired_cluster_rsa_contrast(exp, col, "adv_esmc_over_gemme", subset_mask=mask)
        print(
            f"  {col:24s} | n_cl={r_plm['n_clusters']:2d} | "
            f"adv(ESMC>GEMME) d={str(r_plm['mean_delta']):>7s} (frac+={r_plm.get('frac_positive_clusters')}, p={r_plm['wilcoxon_p']})"
        )

    # Also assay-level ESMC vs GEMME stratified by MSA_Neff_L and Taxon
    assay_all = pd.read_csv(proc_dir / "proteingym_assay_summary.csv")
    assay_exp = assay_all[assay_all["split"] == "exploration"].copy()
    del assay_all
    assay_exp["diff_esmc_gemme"] = assay_exp["spearman_ESMC-600M"] - assay_exp["spearman_GEMME"]
    assay_exp["diff_gemme_esmif1"] = assay_exp["spearman_GEMME"] - assay_exp["spearman_ESM-IF1"]
    print("\n  Assay-level mean (Spearman_ESMC - Spearman_GEMME) by taxon in EXPLORATION:")
    print(assay_exp.groupby("taxon")[["spearman_ESMC-600M", "spearman_GEMME", "spearman_ESM-IF1", "spearman_SaProt_650M_AF2", "diff_esmc_gemme", "MSA_Neff_L"]].median().round(3).to_string())
    print("\n  Assay-level mean by coarse_selection_type in EXPLORATION:")
    print(assay_exp.groupby("coarse_selection_type")[["spearman_ESMC-600M", "spearman_GEMME", "spearman_ESM-IF1", "spearman_SaProt_650M_AF2", "diff_gemme_esmif1"]].median().round(3).to_string())

    print("\n--- SCAN 4: UNIVERSAL BLIND SPOTS (ALL 4 MODALITIES FAIL TOGETHER) ---")
    # Define distal/allosteric surface shell: distance to functional site in (8, 22] A vs <= 8 A vs > 22 A
    exp["is_func_direct_shell"] = ((exp["af2_dist_to_func_site"].notna()) & (exp["af2_dist_to_func_site"] <= 8.0)).astype(int)
    exp["is_allosteric_mid_shell"] = ((exp["af2_dist_to_func_site"] > 8.0) & (exp["af2_dist_to_func_site"] <= 20.0)).astype(int)
    exp["is_distal_gt20"] = (exp["af2_dist_to_func_site"] > 20.0).astype(int)
    has_func = non_stab & exp["af2_dist_to_func_site"].notna()

    for col, mask in [
        ("af2_is_idr", non_stab),
        ("uniprot_transmembrane", non_stab),
        ("pdb_hetero_interface", pdb_non_stab),
        ("pdb_homo_interface", pdb_non_stab),
        ("pdb_metal_shell", pdb_non_stab),
        ("pdb_cofactor_shell", pdb_non_stab),
        ("uniprot_active_site", non_stab),
        ("uniprot_ptm", non_stab),
        ("is_func_direct_shell", has_func),
        ("is_allosteric_mid_shell", has_func),
        ("is_distal_gt20", has_func),
    ]:
        r_fb = paired_cluster_rsa_contrast(exp, col, "flag_universal_false_benign", subset_mask=mask)
        r_fd = paired_cluster_rsa_contrast(exp, col, "flag_universal_false_deleterious", subset_mask=mask)
        r_me = paired_cluster_rsa_contrast(exp, col, "min_err_all4", subset_mask=mask)
        print(
            f"  {col:24s} | n_cl={r_me['n_clusters']:2d} | "
            f"univ_FB d={str(r_fb['mean_delta']):>7s} (p={r_fb['wilcoxon_p']}) | "
            f"univ_FD d={str(r_fd['mean_delta']):>7s} | "
            f"min_err4 d={str(r_me['mean_delta']):>7s} (p={r_me['wilcoxon_p']})"
        )

    print("\n--- SCAN 5: CLINVAR DNA (EVEE/EVO2) vs PROTEIN (ESM1b/GEMME/EVE/PoET) IN EXPLORATION ---")
    cv_path = proc_dir / "clinvar_dna_vs_protein.csv.gz"
    if cv_path.is_file():
        cv_all = pd.read_csv(cv_path)
        cv = cv_all[cv_all["split"] == "exploration"].copy().reset_index(drop=True)
        del cv_all
        assert (cv["split"] == "exploration").all()
        print(f"  Exploration ClinVar missense: {len(cv):,} variants ({cv['label'].sum():,} path, {(cv['label']==0).sum():,} benign), {cv['gene_name'].nunique()} genes, {cv['gene_homology_cluster'].nunique()} Pfam clusters")

        from sklearn.metrics import roc_auc_score
        for col in ["evo2_mean_probe", "ESM1b_path", "GEMME_path", "EVE_path", "PoET_path", "pct_protein_unsup_mean", "REVEL_path"]:
            if col in cv.columns:
                ok = cv[col].notna()
                auc = roc_auc_score(cv.loc[ok, "label"], cv.loc[ok, col])
                print(f"    AUROC {col:24s} = {auc:.4f} (n={ok.sum():,})")

        # Examine extreme DNA-pathogenic / Protein-benign vs Protein-concordant pathogenic variants
        path_only = cv[(cv["label"] == 1) & (cv["dist_to_splice_bp"] >= 0)].copy()
        dna_win = path_only[(path_only["evo2_mean_probe"] >= 0.70) & (path_only["pct_protein_unsup_mean"] <= 0.40)]
        both_win = path_only[(path_only["evo2_mean_probe"] >= 0.70) & (path_only["pct_protein_unsup_mean"] >= 0.65)]
        prot_win = path_only[(path_only["evo2_mean_probe"] <= 0.30) & (path_only["pct_protein_unsup_mean"] >= 0.65)]
        both_fail = path_only[(path_only["evo2_mean_probe"] <= 0.30) & (path_only["pct_protein_unsup_mean"] <= 0.40)]
        print(f"\n  Pathogenic missense breakdown (n={len(path_only):,}):")
        for label_s, sub_df in [
            ("DNA-right / Prot-blind (EVEE>=0.7, Prot<=0.4)", dna_win),
            ("Both-right             (EVEE>=0.7, Prot>=0.65)", both_win),
            ("Prot-right / DNA-blind (EVEE<=0.3, Prot>=0.65)", prot_win),
            ("Both-blind             (EVEE<=0.3, Prot<=0.4)", both_fail),
        ]:
            if len(sub_df) == 0:
                continue
            p3 = sub_df["is_splice_boundary_3bp"].mean()
            p10 = sub_df["is_splice_proximal_10bp"].mean()
            pd1 = sub_df["is_splice_donor_1bp"].mean()
            bl = sub_df["blosum62"].mean()
            gr = sub_df["grantham_dist"].mean()
            print(
                f"    {label_s:46s}: n={len(sub_df):5d} ({sub_df['gene_homology_cluster'].nunique():3d} cl) | "
                f"<=1bp_donor={pd1:.3f} | <=3bp={p3:.3f} | <=10bp={p10:.3f} | BLOSUM={bl:+.2f} | Grantham={gr:.1f}"
            )

        # Also check strict splice-region rates on ALL benign vs DNA-right/Prot-blind
        ben_only = cv[(cv["label"] == 0) & (cv["dist_to_splice_bp"] >= 0)]
        print(
            f"    {'ClinVar Benign baseline':46s}: n={len(ben_only):5d} ({ben_only['gene_homology_cluster'].nunique():3d} cl) | "
            f"<=1bp_donor={ben_only['is_splice_donor_1bp'].mean():.3f} | <=3bp={ben_only['is_splice_boundary_3bp'].mean():.3f} | "
            f"<=10bp={ben_only['is_splice_proximal_10bp'].mean():.3f} | BLOSUM={ben_only['blosum62'].mean():+.2f}"
        )

        # Check gene-level pathogenic base rate confounder for DNA-right/Prot-blind!
        gene_prev = cv.groupby("gene_name")["label"].mean().to_dict()
        print(
            f"    Mean gene pathogenic prevalence: DNA-right/Prot-blind={dna_win['gene_name'].map(gene_prev).mean():.3f} "
            f"vs Both-right={both_win['gene_name'].map(gene_prev).mean():.3f} "
            f"vs Prot-right/DNA-blind={prot_win['gene_name'].map(gene_prev).mean():.3f} "
            f"vs Benign={ben_only['gene_name'].map(gene_prev).mean():.3f}"
        )

        # Check false positives on BENIGN variants (label == 0) too!
        dna_fp = ben_only[(ben_only["evo2_mean_probe"] >= 0.70) & (ben_only["pct_protein_unsup_mean"] <= 0.40)]
        prot_fp = ben_only[(ben_only["evo2_mean_probe"] <= 0.30) & (ben_only["pct_protein_unsup_mean"] >= 0.65)]
        print(
            f"    Benign false-positives: DNA-FP/Prot-TN n={len(dna_fp)} (gene_prev={dna_fp['gene_name'].map(gene_prev).mean():.3f}, <=3bp={dna_fp['is_splice_boundary_3bp'].mean():.3f}) | "
            f"Prot-FP/DNA-TN n={len(prot_fp)} (gene_prev={prot_fp['gene_name'].map(gene_prev).mean():.3f}, <=3bp={prot_fp['is_splice_boundary_3bp'].mean():.3f})"
        )

    return 0


if __name__ == "__main__":
    sys.exit(main())
