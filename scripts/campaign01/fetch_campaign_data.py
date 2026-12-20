#!/usr/bin/env python3
"""Reproducible downloader for Campaign 01 public biological datasets.

Downloads all raw external datasets into gitignored `data/raw/` and records
verified SHA-256 digests in `data/raw/download_manifest.json`.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
import urllib.request
from dataclasses import dataclass
from pathlib import Path

from bioai_interp.protocol import find_repo_root


@dataclass(frozen=True)
class RemoteAsset:
    key: str
    url: str
    rel_path: str
    license_id: str
    description: str
    optional_heavy: bool = False


ASSETS: tuple[RemoteAsset, ...] = (
    RemoteAsset(
        key="proteingym_dms_reference",
        url="https://raw.githubusercontent.com/OATML-Markslab/ProteinGym/main/reference_files/DMS_substitutions.csv",
        rel_path="proteingym_v1.3/DMS_substitutions.csv",
        license_id="MIT",
        description="ProteinGym v1.3 DMS substitution assay metadata (217 assays, 186 UniProt IDs).",
    ),
    RemoteAsset(
        key="proteingym_dms_spearman_summary",
        url="https://raw.githubusercontent.com/OATML-Markslab/ProteinGym/main/benchmarks/DMS_zero_shot/substitutions/Spearman/DMS_substitutions_Spearman_DMS_level.csv",
        rel_path="proteingym_v1.3/DMS_substitutions_Spearman_DMS_level.csv",
        license_id="MIT",
        description="ProteinGym v1.3 assay-level Spearman correlations across 97 zero-shot models.",
    ),
    RemoteAsset(
        key="proteingym_model_summary",
        url="https://raw.githubusercontent.com/OATML-Markslab/ProteinGym/main/benchmarks/DMS_zero_shot/substitutions/Spearman/Summary_performance_DMS_substitutions_Spearman.csv",
        rel_path="proteingym_v1.3/Summary_performance_DMS_substitutions_Spearman.csv",
        license_id="MIT",
        description="ProteinGym v1.3 model metadata and family taxonomy.",
    ),
    RemoteAsset(
        key="proteingym_af2_structures",
        url="https://marks.hms.harvard.edu/proteingym/ProteinGym_v1.3/ProteinGym_AF2_structures.zip",
        rel_path="proteingym_v1.3/ProteinGym_AF2_structures.zip",
        license_id="MIT",
        description="ProteinGym v1.3 AlphaFold2 monomer PDB structures used by structure baselines.",
    ),
    RemoteAsset(
        key="proteingym_clinical_reference",
        url="https://raw.githubusercontent.com/OATML-Markslab/ProteinGym/main/reference_files/clinical_substitutions.csv",
        rel_path="proteingym_v1.3/clinical_substitutions.csv",
        license_id="MIT",
        description="ProteinGym v1.3 clinical substitution reference metadata (2,525 human genes).",
    ),
    RemoteAsset(
        key="proteingym_clinical_zero_shot",
        url="https://marks.hms.harvard.edu/proteingym/ProteinGym_v1.3/zero_shot_clinical_substitutions_scores.zip",
        rel_path="proteingym_v1.3/zero_shot_clinical_substitutions_scores.zip",
        license_id="MIT",
        description="ProteinGym v1.3 precomputed zero-shot clinical scores (ESM1b, GEMME, EVE, PoET, etc.).",
    ),
    RemoteAsset(
        key="evee_clinvar_heldout",
        url="https://raw.githubusercontent.com/goodfire-ai/evee-manuscript/main/artifacts/clinvar_fig1b_heldout.parquet",
        rel_path="evee/clinvar_fig1b_heldout.parquet",
        license_id="MIT",
        description="Goodfire EVEE gene-disjoint 5-fold held-out Evo 2 ClinVar SNV predictions (833,970 variants).",
    ),
    RemoteAsset(
        key="maps_clinvar_variants",
        url="https://huggingface.co/datasets/ching-goodfire/MAPS-ClinVar-VKS-Inputs/resolve/main/variants.parquet",
        rel_path="maps/variants.parquet",
        license_id="CC-BY-4.0",
        description="Goodfire MAPS ClinVar manifest mapping ClinVar VariationID to RefSeq protein_id and amino acid substitution.",
    ),
    RemoteAsset(
        key="gencode_v46_basic_gtf",
        url="https://ftp.ebi.ac.uk/pub/databases/gencode/Gencode_human/release_46/gencode.v46.basic.annotation.gtf.gz",
        rel_path="gencode/gencode.v46.basic.annotation.gtf.gz",
        license_id="Public Domain / GENCODE Open Access",
        description="GENCODE v46 human GRCh38 basic gene/exon annotation GTF for exact exon-boundary distances.",
    ),
    RemoteAsset(
        key="clinvar_grch38_vcf",
        url="https://ftp.ncbi.nlm.nih.gov/pub/clinvar/vcf_GRCh38/clinvar.vcf.gz",
        rel_path="clinvar/clinvar.vcf.gz",
        license_id="Public Domain (NCBI)",
        description="NCBI ClinVar GRCh38 VCF mapping genomic SNVs to RefSeq transcripts, protein changes, and review stars.",
    ),
    RemoteAsset(
        key="proteingym_dms_zero_shot_scores",
        url="https://marks.hms.harvard.edu/proteingym/ProteinGym_v1.3/zero_shot_substitutions_scores.zip",
        rel_path="proteingym_v1.3/zero_shot_substitutions_scores.zip",
        license_id="MIT",
        description="ProteinGym v1.3 per-variant zero-shot scores across 217 DMS assays and 95 models (~1.91 GB).",
        optional_heavy=True,
    ),
)


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def download_file(url: str, dest: Path, force: bool = False) -> None:
    dest.parent.mkdir(parents=True, exist_ok=True)
    if dest.is_file() and dest.stat().st_size > 0 and not force:
        print(f"[SKIP] {dest.name} ({dest.stat().st_size / 1e6:.2f} MB already present)", flush=True)
        return
    tmp = dest.with_suffix(dest.suffix + ".part")
    req = urllib.request.Request(url, headers={"User-Agent": "bioAI-interpretability/0.1"})
    print(f"[GET]  {url} -> {dest}", flush=True)
    with urllib.request.urlopen(req, timeout=300) as resp, tmp.open("wb") as out:
        total = int(resp.headers.get("Content-Length", 0) or 0)
        done = 0
        last_pct = -10
        while True:
            buf = resp.read(1 << 20)
            if not buf:
                break
            out.write(buf)
            done += len(buf)
            if total > 0:
                pct = int((done * 100) / total)
                if pct >= last_pct + 20:
                    print(f"       {dest.name}: {pct}% ({done / 1e6:.1f}/{total / 1e6:.1f} MB)", flush=True)
                    last_pct = pct
    tmp.replace(dest)
    print(f"[DONE] {dest.name} ({dest.stat().st_size / 1e6:.2f} MB)", flush=True)


def main() -> int:
    parser = argparse.ArgumentParser(description="Fetch Campaign 01 public datasets into data/raw/.")
    parser.add_argument("--include-heavy", action="store_true", help="Also download 1.91 GB full ProteinGym score zip.")
    parser.add_argument("--only", nargs="*", default=None, help="Specific asset keys to download.")
    parser.add_argument("--force", action="store_true", help="Re-download existing files.")
    args = parser.parse_args()

    repo_root = find_repo_root()
    raw_dir = repo_root / "data" / "raw"
    raw_dir.mkdir(parents=True, exist_ok=True)
    manifest_path = raw_dir / "download_manifest.json"
    manifest: dict[str, dict] = {}
    if manifest_path.is_file():
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))

    selected = []
    for asset in ASSETS:
        if args.only:
            if asset.key in args.only:
                selected.append(asset)
        else:
            if asset.optional_heavy and not args.include_heavy:
                continue
            selected.append(asset)

    for asset in selected:
        dest = raw_dir / asset.rel_path
        download_file(asset.url, dest, force=args.force)
        digest = sha256_file(dest)
        manifest[asset.key] = {
            "url": asset.url,
            "rel_path": asset.rel_path,
            "license": asset.license_id,
            "description": asset.description,
            "size_bytes": dest.stat().st_size,
            "sha256": digest,
        }
        manifest_path.write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n", encoding="utf-8")

    print(f"Updated manifest: {manifest_path} ({len(manifest)} entries)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
