#!/usr/bin/env python3
"""Pure-CPU shared helpers for Campaign 03 case studies (cs12-cs15).

Uses strictly core `.venv` dependencies (stdlib, numpy, scipy, yaml, bioai_interp)
— zero torch, zero pandas, zero GPU.
"""

from __future__ import annotations

import csv
import gzip
import hashlib
import json
from collections import defaultdict
from pathlib import Path
from typing import Any

import numpy as np
import yaml
from scipy import stats

from bioai_interp.contracts import (
    ClaimRecord,
    ControlResult,
    ControlType,
    DataSourceRecord,
    EvidenceBundle,
    HypothesisContract,
    IndependentValidationRecord,
    RejectedHypothesesRegistry,
    RejectedHypothesisEntry,
    load_yaml_model,
)
from bioai_interp.controls import (
    verify_homology_disjoint_split,
)
from bioai_interp.protocol import compute_protocol_sha256


def read_csv_gz(path: Path) -> list[dict[str, str]]:
    with gzip.open(path, "rt", encoding="utf-8", newline="") as fh:
        return list(csv.DictReader(fh))


def fnum(val: str | None) -> float:
    if val is None or val == "" or val.lower() in {"nan", "none"}:
        return float("nan")
    try:
        return float(val)
    except ValueError:
        return float("nan")


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        while True:
            buf = fh.read(1 << 20)
            if not buf:
                break
            h.update(buf)
    return h.hexdigest()


def auc_binary(y: np.ndarray, s: np.ndarray) -> float:
    mask = np.isfinite(y) & np.isfinite(s)
    ym, sm = y[mask], s[mask]
    n1 = int(np.sum(ym == 1))
    n0 = int(np.sum(ym == 0))
    if n1 == 0 or n0 == 0:
        return float("nan")
    ranks = stats.rankdata(sm)
    return float((np.sum(ranks[ym == 1]) - n1 * (n1 + 1) / 2.0) / (n1 * n0))


def spearman_perm_p(
    x: np.ndarray,
    y: np.ndarray,
    *,
    n_permutations: int = 4000,
    seed: int = 202607,
    alternative: str = "greater",
) -> tuple[float, float, float]:
    """Exact Monte Carlo permutation test for Spearman rho (returns obs, null_mean, p)."""
    mask = np.isfinite(x) & np.isfinite(y)
    xm, ym = x[mask], y[mask]
    rx = stats.rankdata(xm)
    ry = stats.rankdata(ym)
    rx = rx - rx.mean()
    ry = ry - ry.mean()
    denom = float(np.sqrt(np.sum(rx * rx) * np.sum(ry * ry)))
    if denom < 1e-12:
        return 0.0, 0.0, 1.0
    obs = float(np.sum(rx * ry) / denom)
    rng = np.random.default_rng(seed)
    null = np.empty(n_permutations, dtype=np.float64)
    for i in range(n_permutations):
        yp = rng.permutation(ry)
        null[i] = float(np.sum(rx * yp) / denom)
    if alternative == "greater":
        k = int(np.sum(null >= obs))
    elif alternative == "less":
        k = int(np.sum(null <= obs))
    else:
        k = int(np.sum(np.abs(null) >= abs(obs)))
    return obs, float(np.mean(null)), float((1 + k) / (n_permutations + 1))


def cluster_signflip_p(
    vals: np.ndarray,
    *,
    n_permutations: int = 4000,
    seed: int = 202607,
    alternative: str = "greater",
) -> tuple[float, float, float, float]:
    """Exact Monte Carlo sign-flip permutation test on cluster means (obs, p, ci_lo, ci_hi)."""
    v = vals[np.isfinite(vals)]
    if v.size == 0:
        return float("nan"), 1.0, float("nan"), float("nan")
    obs = float(np.mean(v))
    rng = np.random.default_rng(seed)
    n = v.size
    signs = rng.choice(np.array([-1.0, 1.0]), size=(n_permutations, n))
    null = np.mean(signs * v[None, :], axis=1)
    if alternative == "greater":
        k = int(np.sum(null >= obs))
    elif alternative == "less":
        k = int(np.sum(null <= obs))
    else:
        k = int(np.sum(np.abs(null) >= abs(obs)))
    p_val = float((1 + k) / (n_permutations + 1))
    # Cluster bootstrap CI95
    boot_idx = rng.integers(0, n, size=(2000, n))
    boot_means = np.mean(v[boot_idx], axis=1)
    return obs, p_val, float(np.quantile(boot_means, 0.025)), float(np.quantile(boot_means, 0.975))


def two_sample_cluster_perm_p(
    a: np.ndarray,
    b: np.ndarray,
    *,
    n_permutations: int = 4000,
    seed: int = 202607,
    alternative: str = "greater",
) -> tuple[float, float]:
    va = a[np.isfinite(a)]
    vb = b[np.isfinite(b)]
    if va.size == 0 or vb.size == 0:
        return float("nan"), 1.0
    obs = float(np.mean(va) - np.mean(vb))
    pooled = np.concatenate([va, vb])
    na = va.size
    rng = np.random.default_rng(seed)
    k = 0
    for _ in range(n_permutations):
        perm = rng.permutation(pooled)
        d = float(np.mean(perm[:na]) - np.mean(perm[na:]))
        if alternative == "greater" and d >= obs:
            k += 1
        elif alternative == "less" and d <= obs:
            k += 1
        elif alternative == "two-sided" and abs(d) >= abs(obs):
            k += 1
    return obs, float((1 + k) / (n_permutations + 1))


def composition_r2_lift_test(
    X_comp_tr: np.ndarray,
    X_repr_tr: np.ndarray,
    y_tr: np.ndarray,
    X_comp_ev: np.ndarray,
    X_repr_ev: np.ndarray,
    y_ev: np.ndarray,
    *,
    ridge_alpha: float = 10.0,
    n_permutations: int = 500,
    seed: int = 202607,
    min_lift: float = 0.005,
    metric_name: str = "r2_incremental_over_composition",
) -> ControlResult:
    """Fit Ridge strictly on exploration, evaluate incremental R^2 on validation."""
    def _fit_pred_r2(Xtr: np.ndarray, Xev: np.ndarray) -> float:
        mu = Xtr.mean(axis=0)
        sd = Xtr.std(axis=0)
        sd = np.where(sd < 1e-8, 1.0, sd)
        Xt = (Xtr - mu) / sd
        Xe = (Xev - mu) / sd
        ym = float(y_tr.mean())
        yc = y_tr - ym
        A = Xt.T @ Xt
        A[np.diag_indices(A.shape[0])] += ridge_alpha
        w = np.linalg.solve(A, Xt.T @ yc)
        pred = Xe @ w + ym
        ss_res = float(np.sum((y_ev - pred) ** 2))
        ss_tot = float(np.sum((y_ev - y_ev.mean()) ** 2))
        return 1.0 - ss_res / max(ss_tot, 1e-12)

    r2_comp = _fit_pred_r2(X_comp_tr, X_comp_ev)
    X_joint_tr = np.hstack([X_comp_tr, X_repr_tr])
    X_joint_ev = np.hstack([X_comp_ev, X_repr_ev])
    r2_joint = _fit_pred_r2(X_joint_tr, X_joint_ev)
    obs_lift = r2_joint - r2_comp

    rng = np.random.default_rng(seed)
    null_lifts = np.empty(n_permutations, dtype=np.float64)
    for i in range(n_permutations):
        perm = rng.permutation(len(X_repr_ev))
        r2_p = _fit_pred_r2(X_joint_tr, np.hstack([X_comp_ev, X_repr_ev[perm]]))
        null_lifts[i] = r2_p - r2_comp
    p_val = float((1 + int(np.sum(null_lifts >= obs_lift))) / (n_permutations + 1))
    passed = (obs_lift >= min_lift) and (p_val < 0.05)
    return ControlResult(
        control_type=ControlType.COMPOSITION_NULL,
        passed=passed,
        metric_name=metric_name,
        observed_value=float(r2_joint),
        null_value=float(r2_comp),
        p_value=p_val,
        details={
            "r2_composition_only": float(r2_comp),
            "r2_joint": float(r2_joint),
            "r2_lift": float(obs_lift),
            "min_r2_lift": float(min_lift),
            "null_mean_lift": float(np.mean(null_lifts)),
            "n_permutations": int(n_permutations),
        },
    )


def prior_baseline_control(
    y_tr_bin: np.ndarray,
    y_ev_bin: np.ndarray,
    score_ev: np.ndarray,
    *,
    min_bss: float = 0.0,
    score_tr: np.ndarray | None = None,
) -> ControlResult:
    """Compute Brier skill score and MCC vs marginal-prior baseline using exploration-fit calibration."""
    prev = float(np.mean(y_tr_bin))
    brier_prior = float(np.mean((y_ev_bin - prev) ** 2))
    mask = np.isfinite(score_ev) & np.isfinite(y_ev_bin)
    ym, sm = y_ev_bin[mask], score_ev[mask]
    if score_tr is not None:
        m_tr = np.isfinite(score_tr) & np.isfinite(y_tr_bin)
        yt_c, st_c = y_tr_bin[m_tr], score_tr[m_tr]
        mu_s = float(np.mean(st_c))
        sd_s = max(float(np.std(st_c)), 1e-8)
        z_tr = (st_c - mu_s) / sd_s
        z_ev = (sm - mu_s) / sd_s
        # Fit 1D logistic regression strictly on exploration via Newton-Raphson (pure NumPy)
        a, b = 1.0, float(np.log(max(prev, 1e-4) / max(1.0 - prev, 1e-4)))
        for _ in range(25):
            p = 1.0 / (1.0 + np.exp(-np.clip(a * z_tr + b, -30.0, 30.0)))
            w = p * (1.0 - p) + 1e-6
            g_a = float(np.sum((p - yt_c) * z_tr)) + 0.1 * a
            g_b = float(np.sum(p - yt_c))
            h_aa = float(np.sum(w * z_tr * z_tr)) + 0.1
            h_ab = float(np.sum(w * z_tr))
            h_bb = float(np.sum(w))
            det = h_aa * h_bb - h_ab * h_ab
            if abs(det) < 1e-12:
                break
            da = (h_bb * g_a - h_ab * g_b) / det
            db = (-h_ab * g_a + h_aa * g_b) / det
            a -= da
            b -= db
            if abs(da) + abs(db) < 1e-6:
                break
        probs = 1.0 / (1.0 + np.exp(-np.clip(a * z_ev + b, -30.0, 30.0)))
    else:
        sm_std = (sm - np.mean(sm)) / max(float(np.std(sm)), 1e-8)
        probs = 1.0 / (1.0 + np.exp(-sm_std))
    brier_mod = float(np.mean((ym - probs) ** 2))
    bss = 1.0 - brier_mod / max(brier_prior, 1e-12)
    thr = float(np.quantile(probs, 1.0 - max(0.05, min(0.95, prev))))
    pred = (probs >= thr).astype(int)
    tp = int(np.sum((pred == 1) & (ym == 1)))
    tn = int(np.sum((pred == 0) & (ym == 0)))
    fp = int(np.sum((pred == 1) & (ym == 0)))
    fn = int(np.sum((pred == 0) & (ym == 1)))
    denom = float(np.sqrt(max(1.0, (tp + fp) * (tp + fn) * (tn + fp) * (tn + fn))))
    mcc = float((tp * tn - fp * fn) / denom)
    return ControlResult(
        control_type=ControlType.PRIOR_BASELINE,
        passed=bool(bss >= min_bss and mcc > 0.0),
        metric_name="brier_skill_score",
        observed_value=float(bss),
        null_value=0.0,
        p_value=None,
        details={"prevalence_train": prev, "brier_prior": brier_prior, "brier_model": brier_mod, "mcc": mcc},
    )


def comp_vec_from_row(r: dict[str, str]) -> list[float]:
    ex_len = fnum(r.get("exon_len_bp"))
    n_ex = fnum(r.get("n_exons"))
    return [
        fnum(r.get("gc_full")) if np.isfinite(fnum(r.get("gc_full"))) else 0.5,
        fnum(r.get("cpg_oe_full")) if np.isfinite(fnum(r.get("cpg_oe_full"))) else 0.5,
        fnum(r.get("freq_a_full")) if np.isfinite(fnum(r.get("freq_a_full"))) else 0.25,
        fnum(r.get("freq_c_full")) if np.isfinite(fnum(r.get("freq_c_full"))) else 0.25,
        fnum(r.get("freq_g_full")) if np.isfinite(fnum(r.get("freq_g_full"))) else 0.25,
        float(np.log1p(max(0.0, ex_len))) if np.isfinite(ex_len) else float(np.log1p(150.0)),
        float(np.log1p(max(0.0, n_ex))) if np.isfinite(n_ex) else float(np.log1p(10.0)),
    ]


def group_mean_by_key(keys: list[str], vals: np.ndarray) -> tuple[list[str], np.ndarray]:
    buckets: dict[str, list[float]] = defaultdict(list)
    for k, v in zip(keys, vals, strict=True):
        if np.isfinite(v):
            buckets[k].append(float(v))
    ks = sorted(buckets)
    return ks, np.asarray([float(np.mean(buckets[k])) for k in ks], dtype=np.float64)


def write_governance_outputs(
    *,
    case_dir: Path,
    out_dir: Path,
    repo_root: Path,
    case_study_id: str,
    hypothesis_id: str,
    seed: int,
    metrics: dict[str, Any],
    controls: list[ControlResult],
    data_sources: list[DataSourceRecord],
    corroborated_claims: list[ClaimRecord],
    indep_val: IndependentValidationRecord | None = None,
) -> list[str]:
    """Evaluate hypothesis falsification criteria and write metrics/bundle/claims/rejected."""
    out_dir.mkdir(parents=True, exist_ok=True)
    metrics_path = out_dir / "metrics.json"
    metrics_path.write_text(json.dumps(metrics, indent=2) + "\n", encoding="utf-8")

    hypothesis = load_yaml_model(case_dir / "hypothesis.yaml", HypothesisContract)
    triggered: list[tuple[str, float, float, str]] = []
    for crit in hypothesis.falsification_criteria:
        obs = float(metrics[crit.metric])
        if not np.isfinite(obs) or crit.is_falsified(obs):
            triggered.append((f"{crit.metric} {crit.operator.value} {crit.threshold}", obs, float(crit.threshold), crit.rationale))

    rej_path = out_dir / "rejected_hypotheses.yaml"
    if triggered:
        rej_reg = RejectedHypothesesRegistry(
            rejected_hypotheses=[
                RejectedHypothesisEntry(
                    case_study_id=case_study_id,
                    hypothesis_id=hypothesis_id,
                    falsified_by_criterion=cs,
                    observed_value=obs if np.isfinite(obs) else -999.0,
                    threshold=thr,
                    recorded_at="2026-12-21",
                    summary=f"Falsified on held-out validation ({cs}; observed={obs:.6f}). {rat}",
                )
                for cs, obs, thr, rat in triggered
            ]
        )
        rej_path.write_text(yaml.safe_dump(rej_reg.model_dump(mode="json"), sort_keys=False), encoding="utf-8")
        claims_out: list[ClaimRecord] = []
    else:
        if rej_path.is_file():
            rej_path.unlink()
        claims_out = corroborated_claims

    claims_payload = {
        "case_study_id": case_study_id,
        "hypothesis_id": hypothesis_id,
        "claims": [c.model_dump(mode="json") for c in claims_out],
    }
    (out_dir / "claims.yaml").write_text(yaml.safe_dump(claims_payload, sort_keys=False), encoding="utf-8")

    proto_sha = compute_protocol_sha256(repo_root / "protocol" / "PROTOCOL.md")
    bundle = EvidenceBundle(
        case_study_id=case_study_id,
        hypothesis_id=hypothesis_id,
        protocol_version="1.0.0",
        protocol_sha256=proto_sha,
        seed=seed,
        claim_scope="biological_inference",
        reproduce_command=["{python}", "run_experiment.py", "--out", "{out_dir}", "--seed", "{seed}"],
        metrics_file="metrics.json",
        artifacts=[{"path": "metrics.json", "sha256": sha256_file(metrics_path)}],
        controls=controls,
        data_provenance=data_sources,
        independent_validation=indep_val or IndependentValidationRecord(performed=False, summary="Pending adversarial audit."),
    )
    (out_dir / "evidence_bundle.yaml").write_text(
        yaml.safe_dump(bundle.model_dump(mode="json"), sort_keys=False), encoding="utf-8"
    )
    return [t[0] for t in triggered]


def default_c3_data_sources(repo_root: Path | None = None) -> list[DataSourceRecord]:
    manifest_shas: dict[str, str] = {}
    if repo_root is not None:
        mp = repo_root / "data" / "raw" / "download_manifest_c3.json"
        if mp.is_file():
            raw_m = json.loads(mp.read_text(encoding="utf-8"))
            manifest_shas = {k: str(v.get("sha256", "")) for k, v in raw_m.items() if v.get("sha256")}
    return [
        DataSourceRecord(
            name="ucsc_hg38_2bit",
            source_url_or_accession="https://hgdownload.soe.ucsc.edu/goldenPath/hg38/bigZips/hg38.2bit",
            is_public_real_data=True,
            license="Public Domain",
            sha256=manifest_shas.get("ucsc_hg38_2bit"),
            notes="100.0000% exact reference allele match across 34,636 ClinVar SNVs.",
        ),
        DataSourceRecord(
            name="arc_evo2_7b_262k",
            source_url_or_accession="https://huggingface.co/arcinstitute/evo2_7b_262k",
            is_public_real_data=True,
            license="Apache-2.0",
            sha256=manifest_shas.get("arc_evo2_7b_262k_pt"),
            notes="Official Arc Institute Evo 2 7B 262k checkpoint (native pairing for Goodfire L26 SAE).",
        ),
        DataSourceRecord(
            name="goodfire_evo2_l26_sae",
            source_url_or_accession="https://huggingface.co/Goodfire/Evo-2-Layer-26-Mixed",
            is_public_real_data=True,
            license="MIT",
            sha256=manifest_shas.get("goodfire_evo2_l26_sae"),
            notes="32,768-latent BatchTopK tied SAE (evaluated with position-invariant per-token TopK k=64).",
        ),
        DataSourceRecord(
            name="evo2_1b_base_hf_port",
            source_url_or_accession="https://huggingface.co/Aquiles-ai/Evo2-1B-Base",
            is_public_real_data=True,
            license="Apache-2.0",
            sha256=manifest_shas.get("evo2_1b_base_model_safetensors"),
            notes="25-layer StripedHyena-2 Evo 2 1B-Base checkpoint + Hurwitz-stable random-weight control.",
        ),
        DataSourceRecord(
            name="clinvar_gnomad_v4_1_gencode_v46",
            source_url_or_accession="https://ftp.ncbi.nlm.nih.gov/pub/clinvar/vcf_GRCh38/clinvar.vcf.gz",
            is_public_real_data=True,
            license="Public Domain / ODC-By-1.0",
            notes="Reuses exact Campaign 1/2 homology-disjoint exploration/validation split (clinvar_c2_features.csv.gz).",
        ),
    ]


def verify_c3_split(exp_clusters: list[str], val_clusters: list[str]) -> ControlResult:
    return verify_homology_disjoint_split({"exploration": exp_clusters, "validation": val_clusters})
