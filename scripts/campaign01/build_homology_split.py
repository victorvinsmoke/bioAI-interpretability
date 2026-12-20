#!/usr/bin/env python3
"""Fetch UniProtKB metadata/annotations and construct a blind homology-disjoint split.

CRITICAL GOVERNANCE INVARIANT:
This script uses ONLY sequence/taxonomy/assay metadata and UniProtKB Pfam/UniRef50
homology annotations — ZERO model zero-shot scores and ZERO DMS variant measurements —
to partition the 186 ProteinGym v1.3 UniProt proteins (217 assays) into strictly
homology-disjoint `exploration` and `validation` sets.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
import urllib.error
import urllib.parse
import urllib.request
from collections import defaultdict
from pathlib import Path
from typing import Any

import pandas as pd

from bioai_interp.controls import make_rng, verify_homology_disjoint_split
from bioai_interp.protocol import find_repo_root


def _http_get_json(url: str, retries: int = 5) -> tuple[int, dict[str, Any] | None]:
    req = urllib.request.Request(
        url,
        headers={
            "Accept": "application/json",
            "User-Agent": "bioAI-interpretability/0.1 (academic research)",
        },
    )
    last_status = 0
    for attempt in range(retries):
        try:
            with urllib.request.urlopen(req, timeout=25) as resp:
                return 200, json.loads(resp.read().decode("utf-8"))
        except urllib.error.HTTPError as exc:
            last_status = exc.code
            if exc.code in {400, 404}:
                return exc.code, None
            time.sleep(1.0 * (attempt + 1))
        except Exception:
            time.sleep(1.0 * (attempt + 1))
    return last_status, None


def fetch_uniprot_batch(uniprot_ids: list[str], cache_dir: Path) -> dict[str, dict[str, Any] | None]:
    """Fetch UniProtKB entries using batch search (25 IDs/call) + per-ID fallback, caching only valid hits/404s."""
    results: dict[str, dict[str, Any] | None] = {}
    missing: list[str] = []
    for uid in uniprot_ids:
        cf = cache_dir / f"{uid}.json"
        if cf.is_file():
            cached = json.loads(cf.read_text(encoding="utf-8"))
            if not cached.get("_not_found"):
                results[uid] = cached
                continue
        missing.append(uid)

    if not missing:
        return results

    # Batch search by id: (entry name) in chunks of 20
    for start in range(0, len(missing), 20):
        batch = missing[start : start + 20]
        q_terms = " OR ".join(f"id:{u}" for u in batch)
        q = urllib.parse.quote(q_terms)
        url = f"https://rest.uniprot.org/uniprotkb/search?query={q}&format=json&size=100"
        status, data = _http_get_json(url)
        if status == 200 and data and data.get("results"):
            by_id = {r.get("uniProtkbId", "").upper(): r for r in data["results"]}
            for u in batch:
                hit = by_id.get(u.upper())
                if hit is not None:
                    results[u] = hit
                    (cache_dir / f"{u}.json").write_text(json.dumps(hit), encoding="utf-8")
        time.sleep(0.25)

    # Individual fallback for accession-style or obsolete/renamed IDs
    still_missing = [u for u in missing if u not in results]
    for u in still_missing:
        candidates = [u]
        if "_" in u:
            prefix = u.split("_")[0]
            if len(prefix) >= 6:
                candidates.append(prefix)
        entry: dict[str, Any] | None = None
        definite_miss = True
        for cand in candidates:
            st, data = _http_get_json(f"https://rest.uniprot.org/uniprotkb/{urllib.parse.quote(cand)}.json")
            if st == 200 and data and "primaryAccession" in data:
                entry = data
                break
            if st not in {400, 404}:
                definite_miss = False
            q = urllib.parse.quote(f"id:{cand} OR accession:{cand}")
            st2, sdata = _http_get_json(f"https://rest.uniprot.org/uniprotkb/search?query={q}&format=json&size=1")
            if st2 == 200 and sdata and sdata.get("results"):
                entry = sdata["results"][0]
                break
            if st2 not in {200, 400, 404}:
                definite_miss = False
        results[u] = entry
        if entry is not None:
            (cache_dir / f"{u}.json").write_text(json.dumps(entry), encoding="utf-8")
        elif definite_miss:
            (cache_dir / f"{u}.json").write_text(json.dumps({"_not_found": True, "query_id": u}), encoding="utf-8")
        time.sleep(0.15)

    return results


def fetch_uniref50_batch(accs: list[str], cache_dir: Path) -> dict[str, str | None]:
    """Batch-resolve UniRef50 clusters (20 accessions/request)."""
    out: dict[str, str | None] = {}
    missing: list[str] = []
    for acc in accs:
        if not acc:
            continue
        cf = cache_dir / f"uniref50_{acc}.json"
        if cf.is_file():
            d = json.loads(cf.read_text(encoding="utf-8"))
            if d.get("cluster_id"):
                out[acc] = d["cluster_id"]
                continue
        missing.append(acc)

    for start in range(0, len(missing), 15):
        batch = missing[start : start + 15]
        q_terms = " OR ".join(f"uniprot_id:{a}" for a in batch)
        q = urllib.parse.quote(f"({q_terms}) AND identity:0.5")
        url = f"https://rest.uniprot.org/uniref/search?query={q}&format=json&size=100"
        st, data = _http_get_json(url)
        if st == 200 and data and data.get("results"):
            for cl in data["results"]:
                cid = cl.get("id")
                members = set(cl.get("members", []) or [])
                rep = (cl.get("representativeMember") or {}).get("accessions") or []
                members.update(rep)
                for a in batch:
                    if a in members or any(a in str(m) for m in members):
                        out[a] = cid
        # Fallback per-acc if any missed in batch
        for a in batch:
            if a not in out:
                q1 = urllib.parse.quote(f"uniprot_id:{a} AND identity:0.5")
                st1, d1 = _http_get_json(f"https://rest.uniprot.org/uniref/search?query={q1}&format=json&size=1")
                cid = d1["results"][0].get("id") if (st1 == 200 and d1 and d1.get("results")) else None
                out[a] = cid
            (cache_dir / f"uniref50_{a}.json").write_text(
                json.dumps({"primary_acc": a, "cluster_id": out.get(a)}), encoding="utf-8"
            )
        time.sleep(0.2)
    return out


def kmer_set(seq: str, k: int = 5) -> set[str]:
    s = str(seq).upper()
    if len(s) < k:
        return {s}
    return {s[i : i + k] for i in range(len(s) - k + 1)}


def extract_uniprot_summary(uniprot_id: str, entry: dict[str, Any] | None, uniref50: str | None) -> dict[str, Any]:
    if not entry or entry.get("_not_found"):
        return {
            "UniProt_ID": uniprot_id,
            "primary_accession": "",
            "uniprot_found": False,
            "uniref50_id": "",
            "pfam_ids": "",
            "interpro_ids": "",
            "pdb_ids": "",
            "n_active_sites": 0,
            "n_metal_sites": 0,
            "n_binding_sites": 0,
            "n_disulfide_bonds": 0,
            "n_transmembrane": 0,
            "n_disordered_regions": 0,
            "subcellular_locations": "",
            "subunit_comment": "",
            "cofactor_comment": "",
        }

    xrefs = entry.get("uniProtKBCrossReferences", [])
    pfams = sorted({x["id"] for x in xrefs if x.get("database") == "Pfam" and x.get("id")})
    interpros = sorted({x["id"] for x in xrefs if x.get("database") == "InterPro" and x.get("id")})
    pdbs = sorted({x["id"] for x in xrefs if x.get("database") == "PDB" and x.get("id")})

    feats = entry.get("features", [])
    n_active = sum(1 for f in feats if f.get("type") == "Active site")
    n_metal = sum(
        1
        for f in feats
        if f.get("type") == "Metal binding"
        or (
            f.get("type") == "Binding site"
            and any(
                tok in str(f.get("ligand", {}).get("name", "")).lower()
                for tok in ("zn", "mg", "ca", "fe", "mn", "cu", "co", "ni", "metal", "cation", "heme")
            )
        )
    )
    n_binding = sum(1 for f in feats if f.get("type") == "Binding site")
    n_disulfide = sum(1 for f in feats if f.get("type") == "Disulfide bond")
    n_tm = sum(1 for f in feats if f.get("type") in {"Transmembrane", "Intramembrane"})
    n_idr = sum(
        1
        for f in feats
        if f.get("type") == "Region" and "disorder" in str(f.get("description", "")).lower()
    )

    subcell: list[str] = []
    subunit_texts: list[str] = []
    cofactor_texts: list[str] = []
    for c in entry.get("comments", []):
        ctype = c.get("commentType", "")
        if ctype == "SUBCELLULAR LOCATION":
            for loc in c.get("subcellularLocations", []):
                val = loc.get("location", {}).get("value")
                if val:
                    subcell.append(val)
        elif ctype == "SUBUNIT":
            for txt in c.get("texts", []):
                if txt.get("value"):
                    subunit_texts.append(txt["value"])
        elif ctype == "COFACTOR":
            for cof in c.get("cofactors", []):
                if cof.get("name"):
                    cofactor_texts.append(cof["name"])

    return {
        "UniProt_ID": uniprot_id,
        "primary_accession": entry.get("primaryAccession", ""),
        "uniprot_found": True,
        "uniref50_id": uniref50 or "",
        "pfam_ids": ";".join(pfams),
        "interpro_ids": ";".join(interpros),
        "pdb_ids": ";".join(pdbs[:25]),
        "n_active_sites": n_active,
        "n_metal_sites": n_metal,
        "n_binding_sites": n_binding,
        "n_disulfide_bonds": n_disulfide,
        "n_transmembrane": n_tm,
        "n_disordered_regions": n_idr,
        "subcellular_locations": ";".join(sorted(set(subcell))),
        "subunit_comment": " | ".join(subunit_texts)[:500],
        "cofactor_comment": ";".join(sorted(set(cofactor_texts))),
    }


class UnionFind:
    def __init__(self, items: list[str]) -> None:
        self.parent = {x: x for x in items}

    def find(self, x: str) -> str:
        while self.parent[x] != x:
            self.parent[x] = self.parent[self.parent[x]]
            x = self.parent[x]
        return x

    def union(self, a: str, b: str) -> None:
        ra, rb = self.find(a), self.find(b)
        if ra != rb:
            if ra < rb:
                self.parent[rb] = ra
            else:
                self.parent[ra] = rb


def build_homology_clusters(dms_df: pd.DataFrame, meta_df: pd.DataFrame) -> dict[str, str]:
    """Build connected-component homology clusters via UniRef50, shared Pfam, or 5-mer Jaccard >= 0.15."""
    uniprots = sorted(dms_df["UniProt_ID"].unique().tolist())
    uf = UnionFind(uniprots)

    # 1. Link by UniRef50
    by_uniref: dict[str, list[str]] = defaultdict(list)
    by_pfam: dict[str, list[str]] = defaultdict(list)
    for _, row in meta_df.iterrows():
        u = row["UniProt_ID"]
        ur = str(row["uniref50_id"]).strip()
        if ur:
            by_uniref[ur].append(u)
        pf_str = str(row["pfam_ids"]).strip()
        if pf_str:
            for pf in pf_str.split(";"):
                if pf:
                    by_pfam[pf].append(u)

    for grp in by_uniref.values():
        for other in grp[1:]:
            uf.union(grp[0], other)
    for grp in by_pfam.values():
        for other in grp[1:]:
            uf.union(grp[0], other)

    # 2. Sequence 5-mer overlap guard (catches unmapped/de novo/synthetic homologs like Tsuboyama or viral variants)
    seq_by_u: dict[str, set[str]] = {}
    for u, g in dms_df.groupby("UniProt_ID"):
        km: set[str] = set()
        for seq in g["target_seq"].dropna().unique():
            km.update(kmer_set(seq, k=5))
        seq_by_u[u] = km

    for i in range(len(uniprots)):
        u1 = uniprots[i]
        k1 = seq_by_u[u1]
        if not k1:
            continue
        for j in range(i + 1, len(uniprots)):
            u2 = uniprots[j]
            k2 = seq_by_u[u2]
            if not k2:
                continue
            inter = len(k1 & k2)
            if inter == 0:
                continue
            overlap_min = inter / min(len(k1), len(k2))
            if overlap_min >= 0.15:
                uf.union(u1, u2)

    # Assign deterministic readable cluster IDs
    comp_members: dict[str, list[str]] = defaultdict(list)
    for u in uniprots:
        comp_members[uf.find(u)].append(u)

    u_to_cluster: dict[str, str] = {}
    for idx, root in enumerate(sorted(comp_members.keys()), start=1):
        cid = f"HCL_{idx:03d}"
        for u in comp_members[root]:
            u_to_cluster[u] = cid
    return u_to_cluster


def assign_stratified_split(
    dms_df: pd.DataFrame,
    u_to_cluster: dict[str, str],
    seed: int = 202604,
) -> dict[str, str]:
    """Deterministically assign homology clusters 50/50 into exploration vs validation,
    balanced across coarse_selection_type, taxon, and assay count."""
    rng = make_rng(seed)
    df = dms_df.copy()
    df["homology_cluster"] = df["UniProt_ID"].map(u_to_cluster)

    # Summarize each cluster by its assay counts across (coarse_selection_type, taxon)
    clusters = sorted(df["homology_cluster"].unique().tolist())
    # Sort clusters largest-first with seeded tie-breaking for balanced greedy stratified assignment
    perm = rng.permutation(len(clusters))
    tie_key = {clusters[i]: int(perm[i]) for i in range(len(clusters))}

    cluster_info = []
    for cid in clusters:
        sub = df[df["homology_cluster"] == cid]
        cluster_info.append(
            (
                -len(sub),
                -sub["UniProt_ID"].nunique(),
                tie_key[cid],
                cid,
                sub["coarse_selection_type"].value_counts().to_dict(),
                sub["taxon"].value_counts().to_dict(),
                int((sub["UniProt_ID"].isin(
                    df.groupby("UniProt_ID")["coarse_selection_type"].nunique().loc[lambda s: s > 1].index
                )).any()),
            )
        )
    cluster_info.sort()

    # Track counts for exploration vs validation
    counts = {
        "exploration": {"assays": 0, "multi_assay_proteins": 0, "stype": defaultdict(int), "taxon": defaultdict(int)},
        "validation": {"assays": 0, "multi_assay_proteins": 0, "stype": defaultdict(int), "taxon": defaultdict(int)},
    }
    cluster_split: dict[str, str] = {}

    for neg_n, _, _, cid, st_counts, tx_counts, has_multi in cluster_info:
        n_assays = -neg_n
        best_split = None
        best_cost = float("inf")
        for cand in ("exploration", "validation"):
            other = "validation" if cand == "exploration" else "exploration"
            cost = 0.0
            # Penalize total assay imbalance
            cost += 1.5 * ((counts[cand]["assays"] + n_assays) - counts[other]["assays"]) ** 2
            # Penalize paired multi-assay protein imbalance
            cost += 8.0 * ((counts[cand]["multi_assay_proteins"] + has_multi) - counts[other]["multi_assay_proteins"]) ** 2
            # Penalize selection-type imbalance
            for st, cnt in st_counts.items():
                cost += 3.0 * ((counts[cand]["stype"][st] + cnt) - counts[other]["stype"][st]) ** 2
            # Penalize taxon imbalance
            for tx, cnt in tx_counts.items():
                cost += 2.0 * ((counts[cand]["taxon"][tx] + cnt) - counts[other]["taxon"][tx]) ** 2
            if cost < best_cost:
                best_cost = cost
                best_split = cand

        assert best_split is not None
        cluster_split[cid] = best_split
        counts[best_split]["assays"] += n_assays
        counts[best_split]["multi_assay_proteins"] += has_multi
        for st, cnt in st_counts.items():
            counts[best_split]["stype"][st] += cnt
        for tx, cnt in tx_counts.items():
            counts[best_split]["taxon"][tx] += cnt

    return cluster_split


def main() -> int:
    parser = argparse.ArgumentParser(description="Build blind homology-disjoint split for ProteinGym v1.3.")
    parser.add_argument("--seed", type=int, default=202604)
    args = parser.parse_args()

    repo_root = find_repo_root()
    ref_path = repo_root / "data" / "raw" / "proteingym_v1.3" / "DMS_substitutions.csv"
    if not ref_path.is_file():
        raise FileNotFoundError(f"Run fetch_campaign_data.py first: missing {ref_path}")

    cache_dir = repo_root / "data" / "cache" / "uniprot"
    cache_dir.mkdir(parents=True, exist_ok=True)
    out_dir = repo_root / "data" / "processed" / "campaign01"
    out_dir.mkdir(parents=True, exist_ok=True)
    tracked_dir = repo_root / "case_studies" / "campaign01_splits"
    tracked_dir.mkdir(parents=True, exist_ok=True)

    dms_df = pd.read_csv(ref_path)
    uniprots = sorted(dms_df["UniProt_ID"].unique().tolist())
    print(f"Fetching UniProtKB + UniRef50 metadata for {len(uniprots)} unique UniProt IDs...", flush=True)

    entries_map = fetch_uniprot_batch(uniprots, cache_dir)
    accs = [
        entries_map[uid].get("primaryAccession", "")
        for uid in uniprots
        if entries_map.get(uid) and not entries_map[uid].get("_not_found")
    ]
    uniref_map = fetch_uniref50_batch(sorted(set(accs)), cache_dir)

    rows = []
    for uid in uniprots:
        entry = entries_map.get(uid)
        acc = entry.get("primaryAccession", "") if (entry and not entry.get("_not_found")) else ""
        ur50 = uniref_map.get(acc) if acc else None
        rows.append(extract_uniprot_summary(uid, entry, ur50))
    print(f"  Resolved {sum(r['uniprot_found'] for r in rows)}/{len(uniprots)} UniProt entries.", flush=True)

    meta_df = pd.DataFrame(rows)
    meta_df.to_csv(out_dir / "uniprot_protein_metadata.csv", index=False)

    u_to_cluster = build_homology_clusters(dms_df, meta_df)
    cluster_split = assign_stratified_split(dms_df, u_to_cluster, seed=args.seed)

    split_df = dms_df[["DMS_id", "UniProt_ID", "taxon", "coarse_selection_type", "seq_len", "MSA_Neff_L", "DMS_number_single_mutants"]].copy()
    split_df = split_df.merge(
        meta_df[["UniProt_ID", "primary_accession", "uniprot_found", "uniref50_id", "pfam_ids"]],
        on="UniProt_ID",
        how="left",
    )
    split_df["homology_cluster"] = split_df["UniProt_ID"].map(u_to_cluster)
    split_df["split"] = split_df["homology_cluster"].map(cluster_split)

    # Verify zero homology overlap (clusters, UniRef50, Pfam, and UniProt_ID!)
    exp_sub = split_df[split_df["split"] == "exploration"]
    val_sub = split_df[split_df["split"] == "validation"]

    ctrl_cluster = verify_homology_disjoint_split(
        {
            "exploration": exp_sub["homology_cluster"].tolist(),
            "validation": val_sub["homology_cluster"].tolist(),
        }
    )
    assert ctrl_cluster.passed, f"Homology cluster leakage detected: {ctrl_cluster.details}"

    exp_pfams = {p for s in exp_sub["pfam_ids"].fillna("") for p in s.split(";") if p}
    val_pfams = {p for s in val_sub["pfam_ids"].fillna("") for p in s.split(";") if p}
    assert len(exp_pfams & val_pfams) == 0, f"Pfam overlap detected: {exp_pfams & val_pfams}"

    exp_ur50 = {u for u in exp_sub["uniref50_id"].fillna("") if u}
    val_ur50 = {u for u in val_sub["uniref50_id"].fillna("") if u}
    assert len(exp_ur50 & val_ur50) == 0, f"UniRef50 overlap detected: {exp_ur50 & val_ur50}"

    out_csv = tracked_dir / "proteingym_homology_split.csv"
    split_df.to_csv(out_csv, index=False)

    summary = {
        "seed": args.seed,
        "total_assays": int(len(split_df)),
        "total_uniprot_ids": int(split_df["UniProt_ID"].nunique()),
        "total_homology_clusters": int(split_df["homology_cluster"].nunique()),
        "uniprot_resolved_count": int(meta_df["uniprot_found"].sum()),
        "exploration_assays": int(len(exp_sub)),
        "validation_assays": int(len(val_sub)),
        "exploration_clusters": int(exp_sub["homology_cluster"].nunique()),
        "validation_clusters": int(val_sub["homology_cluster"].nunique()),
        "pfam_overlap": 0,
        "uniref50_overlap": 0,
        "homology_cluster_overlap": 0,
        "exploration_by_selection_type": exp_sub["coarse_selection_type"].value_counts().to_dict(),
        "validation_by_selection_type": val_sub["coarse_selection_type"].value_counts().to_dict(),
        "exploration_by_taxon": exp_sub["taxon"].value_counts().to_dict(),
        "validation_by_taxon": val_sub["taxon"].value_counts().to_dict(),
    }
    (tracked_dir / "proteingym_homology_split_summary.json").write_text(
        json.dumps(summary, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    print("\n=== BLIND HOMOLOGY-DISJOINT SPLIT LOCKED ===")
    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
