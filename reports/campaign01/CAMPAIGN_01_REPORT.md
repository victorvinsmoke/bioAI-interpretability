# Campaign 01 Report: Dissecting Extreme Cross-Modality Disagreements Across Biological AI Models

- **Branch**: `campaign/01-modality-disagreements`
- **Protocol**: Frozen Governance Protocol `v1.0.0` (`protocol/PROTOCOL.md`, SHA-256 `37db37aeba4c1f1434405592ac78c9655072f8ddbc52f2cf5b8635ca4f63a693`)
- **Primary Seed**: `202604` (independent validation fresh seeds: `999001`, `314159`)
- **Epistemic Scope**: `claim_scope: biological_inference`, `claim_type: correlational` (100% public real biological datasets; zero synthetic substitution; zero GPU training)

---

## 1. Executive Summary

Instead of ranking biological AI models by leaderboard averages or building an ensemble, Campaign 01 used **extreme directional disagreements between architectural modalities**—pure 3D inverse folding (`ESM-IF1`, `ProteinMPNN`), phylogenetic & neural MSA evolutionary models (`GEMME`, `EVE`, `MSA_Transformer`, `PoET`), pure single-sequence protein language models (`ESMC-600M`, `ESM2-650M`, `ESM1b`), multimodal sequence+structure models (`SaProt-650M`, `ESM3`), and a genomic DNA foundation model (`EVEE / Evo 2`)—against real experimental Deep Mutational Scanning (ProteinGym v1.3: 217 assays, 186 proteins) and clinical human variant measurements (ClinVar: 34,636 strictly label-concordant missense variants across 1,847 genes).

To prevent post-hoc rationalization and data leakage, **all homology-disjoint splits were frozen blindly before inspecting any model scores**, all six Popperian hypotheses (`cs01`–`cs06`) were pre-registered in `hypothesis.yaml` using only the `exploration` partition, primary inference was evaluated strictly at the **independent homology-cluster unit** (zero variant-level pseudoreplication) on the sealed `validation` partition, and all candidate findings were subjected to adversarial stress-testing by an independent validator role (`independent-validator`).

![Campaign 01 Popperian Held-Out Validation Overview](figures/fig1_campaign_overview_verdicts.png)

### Headline Outcomes Across All Six Case Studies

| Case Study | Modality Contrast | Held-Out Primary Metric (95% Cluster CI) | Sign-Flip `p` | Pre-Reg Status | Independent Adversarial Audit Verdict |
| --- | --- | --- | --- | --- | --- |
| [`cs05_dna_vs_protein_exonic_splicing`](../../case_studies/cs05_dna_vs_protein_exonic_splicing/) | DNA (`EVEE/Evo 2`) vs. Protein (`ESM1b`, `GEMME`, `EVE`, `PoET`) | `<=3 bp` enrichment `+0.2683` `[+0.1872, +0.3554]` (`n=101` Pfam cl.) | `0.00025` | **VERIFIED** | **VERIFIED — BULLETPROOF.** Strengthens under ClinVar `>=2-star` (`+0.328`, OR `20.9×`), conservative `BLOSUM62 >= 0` (`OR = 23.6×`, `74/74 = 100% -1G`), exact within-gene pairing (`+0.232`), and zero shared `protein_id`s (`+0.275`). |
| [`cs03_idr_msa_collapse_vs_plm`](../../case_studies/cs03_idr_msa_collapse_vs_plm/) | Single-seq pLMs (`ESMC-600M`, `ESM2-650M`) vs. MSA (`GEMME`, `EVE`, `MSA_Transf`) & 3D (`ESM-IF1`, `ESM3`) | Full-length IDR `ESMC > GEMME`: `+0.1079` `[+0.0588, +0.1608]` (`n=44` cl.) | `0.00025` | **CORROBORATED (full-length)** | **SCOPED / TERMINAL-CONFOUNDED FOR GEMME.** Stripping N-/C-terminal 10% collapses `ESMC > GEMME` by 80% (`+0.0220, p=0.144`) and `err_gemme` to `+0.0075 (p=0.848)`; ordered terminal-10% alone gives `+0.0660 (p=0.0008)`. **Surviving internal-IDR (`10–90%`) split**: neural MSA (`MSA_Transformer` `+0.0882 p=0.0007`, `EVE` `+0.0673 p=0.0052`) and 3D models (`ESM-IF1` `+0.0938 p=0.014`, `ESM3` `+0.1127 p=0.0058`) genuinely collapse inside internal IDRs while `GEMME` and `ESMC-600M` do not. |
| [`cs01_apo_monomer_blindness`](../../case_studies/cs01_apo_monomer_blindness/) | MSA (`GEMME`) vs. Apo-3D (`ESM-IF1`, `ProteinMPNN`) & Multimodal (`SaProt`, `ESM3`) | Unsigned `GEMME > ESM-IF1`: `+0.0360` `[-0.0239, +0.0969]` (`n=29` cl.) | `0.1362` | **FALSIFIED** | **CONFIRMED FALSIFIED** (`MPNN +0.0113`, `ΔR² = -0.0006`). Exposed assay-vs-fitness misalignment on conserved metal sites (`ACE2`, `LGK`), while independently confirming a strong **signed benign optimism** (`+0.3876, p=0.0001`, 10/10 metal assays positive) and **6/6 paired Expression-vs-Activity trade-off** (`+0.2913, p=0.015`). |
| [`cs02_buried_polar_frustration`](../../case_studies/cs02_buried_polar_frustration/) | MSA (`GEMME`) vs. Apo-3D (`ESM-IF1`) on buried polar sites (`RSA < 0.15`) | Unsigned `GEMME > ESM-IF1`: `-0.0245` `[-0.0740, +0.0210]` (`n=40` cl.) | `0.8328` | **FALSIFIED** | **CONFIRMED FALSIFIED** (`ESM-IF1` slightly outperforms `GEMME` in unsigned error, despite `+0.3525 p=0.0001` signed benign shift and `+1.05%` sign-inversion uptick). |
| [`cs04_allosteric_shell_blindspot`](../../case_studies/cs04_allosteric_shell_blindspot/) | Universal all-4-modality failure (`ESM-IF1`, `GEMME`, `ESMC-600M`, `SaProt-650M`) | `8–20 Å` shell `min_err_all4`: `-0.0126` `[-0.0337, +0.0093]` (`n=30` cl.) | `0.8655` | **FALSIFIED** | **CONFIRMED FALSIFIED** (`univ_fb = +0.0006, p=0.319`; slight distal `>20 Å` uptick vanishes to `+0.0053, p=0.315` after removing IDRs). |
| [`cs06_splice_sufficiency_audit`](../../case_studies/cs06_splice_sufficiency_audit/) | DNA (`EVEE/Evo 2`) vs. Protein (`ESM1b`, `GEMME`, `EVE`, `PoET`) sufficiency test | Share within `<=10 bp` of splice junction: `0.3636` `[0.2853, 0.4417]` (`n=112` cl.) | `0.9990` | **FALSIFIED** | **CONFIRMED FALSIFIED** (`73.3%` variant / `63.6%` cluster deep-exonic `>10 bp`). Exposes dual residual: **supervised gene-prevalence calibration** (`95.4×` benign FP asymmetry: `859` DNA-FP vs `9` Prot-FP; `65.4%` in `>=80%`-pathogenic genes) + **GoF/dominant-negative disease genes** (`STAT3`, `MYH7`, `VCP`, `PTPN11`, `TUBA1A`, `TRPV4`). |

---

## 2. Dataset Decisions, Homology-Disjoint Architecture, and Logged Data Gaps

### Datasets Selected (All Public, Unauthenticated, SHA-256 Manifested)
1. **ProteinGym v1.3 DMS Substitutions & Zero-Shot Scores** (MIT License; 217 assays, 186 UniProt proteins, 44,807 mapped residue sites across 16 canonical models spanning 5 modalities, plus 117,247 variant rows across 11 paired Expression/Stability vs. Activity/Binding proteins). Selected over smaller bespoke DMS collections because it provides standardized directionality, uniform MSA metadata (`MSA_Neff_L`), and identical AF2 monomer structures across all model families on CPU.
2. **ProteinGym v1.3 AlphaFold2 Monomer Structures** (MIT License; 19.2 MB). Used to compute exact Biopython Shrake-Rupley Relative Solvent Accessibility (RSA normalized by Tien et al. 2013 max ASA), per-residue pLDDT, Weighted Contact Number (`WCN`), 10 Å contact count (`CN10`), and 3D Cα coordinates (185/187 unique sequences >50% coverage).
3. **UniProtKB & UniRef50 REST API + RCSB PDB / PDBe Biological Assembly mmCIFs** (CC BY 4.0 / CC0 1.0). Resolved 185/186 ProteinGym UniProt entries (only ancestral enzyme `ANCSZ` is absent from UniProtKB) and mapped 116/187 unique sequences to representative experimental holo and/or biological-assembly PDB structures, strictly excluding ~80 crystallization buffers/solvents (`GOL`, `EDO`, `SO4`, `PO4`, `PEG`, `CL`, `NA`, etc.) when calling physiological metal shells (`23` proteins), biological cofactor/ligand/NA shells (`67` proteins), homo-oligomer interfaces (`42` proteins), and hetero-complex interfaces (`48` proteins).
4. **Cross-Domain ClinVar DNA vs. Protein Cohort** (exact 4-way primary-key join across Goodfire EVEE `clinvar_fig1b_heldout.parquet` [MIT, 11.7 MB; converting EVEE's 0-based `variant_id` to 1-based GRCh38 coordinates, achieving 99.97% match = 125,051/125,092 SNVs], NCBI ClinVar GRCh38 VCF [Public Domain], Goodfire MAPS `variants.parquet` [CC BY 4.0], ProteinGym v1.3 Clinical Zero-Shot `ESM1b`/`GEMME`/`EVE`/`PoET`/`TranceptEVE_L` [MIT, 13.2 MB], and GENCODE v46 Basic GTF [Public Domain]). Yields **34,636 strictly label-concordant missense variants** (`99.99%` EVEE↔ProteinGym concordance; `19,698` pathogenic, `14,938` benign) across **1,847 human genes** (`99.90%` GENCODE v46 canonical internal splice-junction geometry, excluding transcription start/end boundaries).

### Datasets Discarded or Deferred (Logged in `data_gaps.yaml`)
- **FoldX Suite** (`license_restricted`): Proprietary registration/academic license; absent from ProteinGym v1.3.
- **Illumina BaseSpace SpliceAI raw VCFs** (`credentials_required`): Account authentication required (`bs auth`) + CC BY-NC 4.0 license; mitigated using exact GENCODE v46 internal splice-junction geometry and coding-strand `-1G` consensus.
- **Proteome-wide raw unsupervised Evo 2 (7B/40B) ClinVar $\Delta\text{LL}$** (`compute_exceeded`): No static archive published by Arc Institute; 7B/40B forward passes across 34.6k variants require multi-GPU hardware outside CPU-first bounds. Mitigated by using EVEE's gene-disjoint 5-fold out-of-fold Evo 2 mean probe and explicitly auditing supervised calibration asymmetry in `cs05` and `cs06`.
- **EVEE 35 GB Zenodo Parquet shards** (`compute_exceeded`): Replaced by the official 11.7 MB MIT held-out ClinVar benchmark artifact from `goodfire-ai/evee-manuscript`.
- **Raw ProteinGym MSA files (~10+ GB) & GPU apo-vs-holo inverse-folding re-scoring** (`compute_exceeded`): Deferred to Campaign 02 (explicitly restricting all Campaign 01 claims to `claim_type: correlational`).

### Independent Homology-Leakage Audit
- **ProteinGym v1.3**: Connected-component union-find over shared `UniRef50`, shared `Pfam`, and sequence 5-mer overlap $\ge 0.15$ produced **125 homology-disjoint superfamilies** (`62` exploration / `109` assays vs. `63` validation / `108` assays, balanced across all taxa and selection types). Independent audit across all `11,772` cross-split sequence pairs confirmed **0 shared UniProt IDs, 0 shared UniRef50, 0 shared Pfam, and max 5-mer overlap = `0.0571`** (`0` pairs $\ge 0.15$).
- **ClinVar DNA vs. Protein**: Union-find over reviewed human UniProt Pfam domains (`1,827/1,847` genes mapped) collapsed `1,847` genes into **763 Pfam-paralog-disjoint clusters** (`310` exploration / `7,966` variants vs. `453` validation / `26,670` variants) with **0 shared genes, 0 shared Pfam IDs, and 0 shared VariationIDs**. The independent validator flagged **14 shared RefSeq `protein_id`s** (`1.3%` of cohort) caused by overlapping/readthrough adjacent genomic loci (e.g., `IKBKG`/`G6PD`, `FTH1`/`BEST1`); dropping all 14 loci made `cs05` **stronger** (`+0.2748`, `OR = 19.20×`, `ΔR² = +0.0841`) and left `cs06` unchanged (`36.96%` cluster / `27.36%` variant).

---

## 3. Deep-Dive Mechanistic Findings

### 3.1 Verified Mechanism (`cs05`) & Sufficiency Falsification (`cs06`): Canonical Exonic `-1G` 5' Splice Donor Blindness vs. Supervised Calibration Asymmetry

On overall held-out ClinVar missense validation (`n = 26,636`), `EVEE / Evo 2` (`AUROC = 0.9110`) and unsupervised protein models (`ESM1b = 0.9120`, `GEMME = 0.9158`, `EVE = 0.9040`, `PoET = 0.9230`) appear virtually tied. Applying the extreme-disagreement scalpel (`DNA_win`: pathogenic with `EVEE >= 0.70` and `pct_protein_unsup_mean <= 0.40`, `n = 536`; `DNA_win_strict`: `EVEE >= 0.80` and all four protein models individually `<= 0.45`, `n = 199`) exposes a razor-sharp molecular mechanism—and an equally sharp methodological boundary:

![ClinVar Cross-Domain Disagreements (cs05 and cs06)](figures/fig2_clinvar_dna_vs_protein_splicing.png)

1. **Bulletproof Canonical `-1G` 5' Splice Donor Mechanism (`cs05`, VERIFIED):**
   - Across `101` paired held-out Pfam-paralog clusters, `DNA_win` pathogenic variants are enriched by **`+26.83` percentage points** (`95% CI [+18.72, +35.54]`, exact cluster sign-flip `p = 0.00025`) within `<=3 bp` of an internal exon–intron junction relative to `Both_right` pathogenic variants.
   - At `<=1 bp` of an internal 5' splice donor, the odds ratio is **`18.22×`** (`Fisher p = 3.81 × 10⁻⁶³`; `16.79%` in `DNA_win` and `26.63%` in `DNA_win_strict` vs. `1.10%` in `Both_right` and `0.59%` in `Benign`).
   - **100.0% Coding-Strand Specificity**: In held-out `DNA_win_strict`, **`46 / 46` (`100.0%`)** of exact `0 bp` 5' donor variants (`80 / 81 = 98.8%` in `DNA_win`) mutate the canonical coding-strand **`-1G`** base paired with U1 snRNA (`OR = 28.65×`, `p = 4.04 × 10⁻⁶⁶`), whereas non-G `0 bp` donor substitutions are non-significant (`p = 0.206`) and `0 bp` 3' splice acceptors are **depleted** (`OR = 0.48×`, `p = 0.963`).
   - **Why Protein Models Are Architecturally Blind**: These `DNA_win_strict` missense substitutions are chemically benign at the amino-acid level (`BLOSUM62 = -0.08`, `Grantham = 67.8`, virtually indistinguishable from ClinVar benign variants: `-0.06` / `66.1`, versus `Both_right`: `-1.51` / `104.9`). Even when restricting BOTH `DNA_win` and `Both_right` strictly to chemically conservative pathogenic substitutions (`BLOSUM62 >= 0`), the `<=1 bp` donor odds ratio jumps to **`23.63×`** (`74 / 74 = 100.0% -1G`)!
   - **Survives All Controls & Adversarial Audits**: `composition_null` `ΔR² = +0.0834` (`r2_comp = 0.0103 -> r2_joint = 0.0937`, `p = 0.0020`, controlling for WT/mut AA, BLOSUM62, Grantham, GC delta, transition, exon length, `n_exons`, `seq_len`, and LOO gene pathogenic prevalence); `random_weights` `p = 1.23 × 10⁻⁶`; ClinVar `>=2-star` strengthens to `+0.3275` (`OR = 20.92×`, `27/27 = 100% -1G`); exact within-gene pairing (`n = 220` genes) gives `+0.2325` (`p = 0.0001`).
2. **Splicing Sufficiency Falsified (`cs06`, FALSIFIED — Logged in `rejected_hypotheses.yaml`):**
   - Only **`36.36%`** of held-out `DNA_win` clusters (`95% CI [28.53%, 44.17%] < 50%`, `p = 0.999`) and **`26.68%`** (`143 / 536`) of variants lie within `<=10 bp` of an internal splice junction; **`73.32%` (`393 / 536`) sit deep inside exons (`>10 bp`)**.
   - **Critical Calibration & Mechanism Decomposition**: Whereas `<=10 bp` `DNA_win` variants have high genomic deleteriousness (`mean pct_CADD = 0.793`, moderate gene prevalence `0.663`), the `73.3%` deep-exonic residual has **low CADD (`0.475`) and low REVEL (`0.508`)** alongside elevated gene pathogenic prevalence (`0.771`; `65.4%` sit in `>=80%`-pathogenic ClinVar genes such as `VHL`, `G6PD`, `ALPL`, `GJB2`, `ACADM`, `GLA`). Crucially, on ClinVar **Benign** variants, `EVEE` produces **859 false positives** where protein models are true negatives versus only **9** in the reverse direction (**`95.4×` benign FP asymmetry**, with zero splice-boundary enrichment: `<=3 bp = 3.84%`). Yet deep-exonic `DNA_win` variants also concentrate in classic **gain-of-function / dominant-negative disease genes** (`STAT3` 17 variants, `MYH7` 14, `VCP` 7, `TUBA1A` 6, `PTPN11` 6, `TRPV4` 6) where conservation-based unsupervised protein models systematically undercall activating pathogenicity.

---

### 3.2 Confounder Catch & Architectural Split (`cs03`): N-/C-Terminal MSA Edges vs. True Internal-IDR Collapse of Neural MSA and 3D Models

On full-length held-out ProteinGym validation proteins (`n = 44` superfamilies, `70` assays, `2,516` RSA-matched IDR sites), `cs03_idr_msa_collapse_vs_plm` cleared all four pre-registered criteria (`val_cluster_mean_adv_esmc_over_gemme = +0.1079`, `p = 0.00025`, replicated by `ESM2-650M = +0.1030`, `err_gemme = +0.1436`, passing all 5 mandatory controls and surviving exclusion of Tsuboyama stability assays `+0.0914`, deep-MSA proteins `+0.1148`, and 10-decile RSA matching `+0.1119`).

**However, adversarial stress-testing by `independent-validator` prevented a major false generalization—and uncovered a deeper architectural split:**

![cs03 Terminal Confounder vs. Internal-IDR Architectural Dissociation](figures/fig3_idr_terminal_vs_internal_dissociation.png)

1. **Terminal-Edge Confounder Catches GEMME**: Excluding just the N- and C-terminal 10% of sequence (`0.10 <= pos1/seq_len <= 0.90`, `n = 32` clusters, `1,338` matched internal IDR sites) collapsed `adv_esmc_over_gemme` by **80%** (`+0.1079 -> +0.0220`, `p = 0.1439`, 95% CI `[-0.0173, +0.0605]`), collapsed `adv_esm2_over_gemme` to **`-0.0075` (`p = 0.5892`)**, and eliminated `GEMME`'s error increase entirely (`+0.1436 -> +0.0075`, `p = 0.8484`).
2. **Smoking Gun Control**: Restricting strictly to **ordered** (`pLDDT >= 70`) residues, the N-/C-terminal 10% alone showed **`adv_esmc_over_gemme = +0.0660` (`p = 0.0008`, `n = 57` clusters)** and **`err_gemme = +0.0700` (`p = 0.0024`)**. Furthermore, assay-demeaned within-protein `composition_null` `ΔR²` turned negative (`-0.0020`, `p = 1.0`). Even though zero validation sites fell outside `[MSA_start, MSA_end]`, terminal alignment coverage/overhang drop-off systematically degrades `GEMME` at protein ends, where IDRs disproportionately reside.
3. **Genuine Surviving Internal-IDR Architectural Dissociation (`10–90%`, `n = 32` superfamilies)**: Stripping terminal edges cleanly separated **phylogenetic/epistatic MSA (`GEMME`)** from **neural MSA (`MSA_Transformer`, `EVE`)** and **structure-conditioned models (`ESM-IF1`, `ESM3`)**:
   - `ESMC-600M vs. MSA_Transformer` (exact raw variant MAE): **`+0.0882` (`p = 0.0007`, CI `[+0.0420, +0.1343]`; excl. Tsuboyama `+0.0932, p = 0.0005`)**; `err_msa_transformer = +0.0736 (p = 0.0116)`.
   - `ESMC-600M vs. EVE_ensemble`: **`+0.0673` (`p = 0.0052`, CI `[+0.0213, +0.1118]`; excl. Tsuboyama `+0.0801, p = 0.0004`)**.
   - `ESMC-600M vs. ESM-IF1`: **`+0.0938` (`p = 0.0143`)** (`err_esmif1 = +0.0792, p = 0.0459`).
   - `ESMC-600M vs. ESM3`: **`+0.1127` (`p = 0.0058`)** (`err_esm3 = +0.0982, p = 0.0075`).
   - Meanwhile, `ESMC-600M` showed zero internal-IDR degradation (`err_esmc = -0.0146, p = 0.6633`).
   - **Biophysical interpretation**: Deep generative MSA encoders (`MSA_Transformer`, `EVE`) and apo-3D models (`ESM-IF1`, `ESM3`) break down inside internal disordered loops (where alignments are indel-rich and AF2 backbones are low-confidence), whereas pure single-sequence pLMs (`ESMC-600M`) and tree-based site-conservation/epistasis (`GEMME`) remain substantially more robust inside internal IDRs once terminal MSA-edge artifacts are removed.

---

### 3.3 Falsified Structural & Allosteric Hypotheses (`cs01`, `cs02`, `cs04`) and the Signed-vs-Unsigned Dissociation

![cs01 and cs02 Signed Optimism vs. Unsigned Accuracy and Paired Expression-Function Trade-Off](figures/fig4_apo_monomer_signed_vs_unsigned.png)

1. **Why Apo-Monomer Unsigned Blindness (`cs01`) Was Falsified—and What Replicated Instead**:
   - In exploration (`n = 25` clusters), `pdb_missing_context` (experimental PDB physiological metals, biological cofactors, and oligomeric assembly interfaces) showed `GEMME > ESM-IF1 = +0.0722 (p = 0.0020)` and `GEMME > ProteinMPNN = +0.0871 (p = 4.5 × 10⁻⁵)`, plus an apparent `uniprot_disulfide` reversal (`-0.1831`).
   - On the **29 unseen held-out validation superfamilies**, unsigned accuracy advantage attenuated to `+0.0360` (`p = 0.136`), `ProteinMPNN` dropped to `+0.0113` (`p = 0.357`), `composition_null` `ΔR² = -0.0006`, and `uniprot_disulfide` reversed sign (`+0.1204, n = 5, p = 0.94`)—demonstrating why blind homology-disjoint validation is indispensable against small-cluster false positives!
   - **Biophysical Root Cause of `pdb_metal_shell = -0.1613` (`n = 7` validation clusters)**: Independent assay-by-assay audit exposed **assay-vs-evolutionary-fitness misalignment** in 4/7 clusters! For example, in `ACE2_HUMAN` (`Chan 2020`, SARS-CoV-2 Spike binding assay), the conserved catalytic $\text{Zn}^{2+}$ metallopeptidase pocket is spatially distal to the Spike RBD interface—so mutating $\text{Zn}^{2+}$-coordinating residues is experimentally **tolerated/positive** for Spike binding (`z_dms = +0.504`), while evolutionary `GEMME` heavily penalizes those conserved residues (`z_gemme = -1.543`, `err_gemme = 2.05` vs `err_esmif1 = 1.58`), creating a `-0.418` unsigned advantage *against* `GEMME` (similarly in `LGK_LIPST`, `TPK1_HUMAN`, `KKA2_KLEPN`, offsetting `P53_HUMAN` Zn-binding domain `+0.331`, up to `+0.682` in `WT_Nutlin`).
   - **Crucial Replicated Secondary Signal (Signed Benign Optimism & Stability–Function Trade-Off)**: Despite unsigned error attenuation, **signed benign shift** (`z_ESM-IF1 − z_GEMME`) replicated with overwhelming consistency: **`+0.3876` (`p = 0.0001`, `82.8%` positive clusters, `10/10` metal-shell assays positive `+0.35` to `+1.42`)**, alongside elevated signed inversion (`+1.40%`, `p = 0.0018`). Even more cleanly, on the **6 completely unseen held-out validation proteins with paired Expression/Abundance + Activity/Binding DMS assays** (`1,705` stability–function trade-off mutations where `z_func < -0.75` yet `z_expr > +0.25`), **`ESM-IF1` scored strictly more benign than `GEMME` on `6 / 6` (`100%`) independent superfamilies** (`+0.2913, p = 0.0153`: `KCNE1 +0.593`, `CP2C9 +0.479`, `HXK4 +0.280`, `PTEN +0.232`, `OXDA +0.097`, `SPIKE_SARS2 +0.067`; `ProteinMPNN = +0.002` neutral!), while both agreed tightly on core-destabilizing mutations (`ESM-IF1 = -0.809`, `GEMME = -0.928`).
2. **Generic Buried Polar Frustration (`cs02`, FALSIFIED)**: Buried polar residues (`af2_rsa < 0.15`, `n = 40` clusters) yielded `adv_gemme_over_esmif1 = -0.0245` (`p = 0.833`), refuting the claim that buried polarity per se causes unsigned inverse-folding accuracy failure—while showing the same signed benign bias (`+0.3525, p = 0.0001`) and modest sign-inversion uptick (`+1.05%, p = 0.0033`).
3. **Static Geometric Allosteric Shells (`cs04`, FALSIFIED)**: Intermediate `8–20 Å` shells around annotated functional sites (`n = 30` clusters) showed zero universal error elevation (`min_err_all4 = -0.0126, p = 0.866`; `univ_fb = +0.0006, p = 0.319`), and the nominal distal `>20 Å` uptick (`+0.0279`) vanished completely once IDRs were excluded (`+0.0053, p = 0.315`).

---

## 4. Open Questions & High-Leverage Hypotheses for Campaign 02

1. **Causal Apo-vs-Holo & Monomer-vs-Complex Counterfactual Intervention (`claim_type: causal`)**: Using optional `[dl]` inference on the 116 PDB-mapped ProteinGym assemblies, re-score `ESM-IF1` / `ProteinMPNN` conditioned on **experimental holo/oligomeric assemblies vs. apo monomers** (paired with matched non-interface surface specificity controls) to test causally whether restoring missing partners eliminates the replicated **`+0.388` signed benign optimism** and **`+0.291` stability–function trade-off** gap without suffering from unsigned assay-misalignment noise.
2. **Pre-Registered Internal-IDR (`10–90%`) Neural-MSA vs. Phylogenetic-MSA Dissection**: Formally pre-register and test the architectural split discovered during `cs03`'s independent audit—testing *why* neural MSA encoders (`MSA_Transformer`, `EVE`) collapse inside internal disordered loops (`+0.088` / `+0.067`) while phylogenetic `GEMME` (`+0.008`) and single-sequence `ESMC-600M` (`-0.015`) do not, explicitly mediating by per-column MSA gap fraction and entropy from `DMS_msa_files.zip`.
3. **Decomposing the 73.3% Deep-Exonic ClinVar Residual (`cs06`)**: Compare **unsupervised Evo 2 $\Delta\text{LL}$** (on a targeted GPU-feasible subset of deep-exonic `DNA_win` vs. benign `DNA-FP` genes such as `STAT3`, `MYH7`, `VHL`, `G6PD`, `PTPN11`) against EVEE's supervised ClinVar probe and splice-motif PWMs to cleanly separate genuine **gain-of-function / deep cryptic splicing** from **supervised gene-prevalence calibration leakage**.
4. **Formal Assay-vs-Fitness Misalignment Predictor**: Systematically classify when evolutionary conservation (`GEMME`/`EVE`) is *anti-aligned* with biochemical/binding DMS assays (as discovered in `ACE2` Spike binding vs. catalytic $\text{Zn}^{2+}$ and `SPIKE_SARS2` ACE2 binding vs. viral conservation) using 3D spatial distance to the specific assayed interaction partner.

---

## 5. Deterministic Reproduction

All raw datasets remain outside Git under gitignored `data/raw/` (SHA-256 verified by `scripts/campaign01/fetch_campaign_data.py`). Every case study, independent audit, summary table, and figure is deterministically regenerated via:

```bash
# 1. Verify environment, frozen protocol SHA-256, and .agents/ configuration
.venv/bin/bioai-interp doctor

# 2. Verify all 6 case studies with clean-room seeded re-execution (tolerance 1e-6)
bash scripts/campaign01/reproduce_campaign.sh
```

Verified figure and table SHA-256 digests are recorded in [`artifact_checksums.json`](artifact_checksums.json) and [`campaign_summary_table.csv`](campaign_summary_table.csv).
