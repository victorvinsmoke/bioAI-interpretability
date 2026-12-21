#!/usr/bin/env python3
"""Reproducible downloader for Campaign 02 public biological datasets.

Downloads all raw external datasets into gitignored `data/raw/campaign02/` and records
verified SHA-256 digests in `data/raw/download_manifest_c2.json`.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
import time
import urllib.error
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


ASSETS: tuple[RemoteAsset, ...] = (
    RemoteAsset(
        key="ligandmpnn_weights",
        url="https://files.ipd.uw.edu/pub/ligandmpnn/ligandmpnn_v_32_010_25.pt",
        rel_path="campaign02/mpnn/ligandmpnn_v_32_010_25.pt",
        license_id="MIT",
        description="LigandMPNN pretrained weights (num_edges=32, noise=0.10, atom_context_num=25).",
    ),
    RemoteAsset(
        key="proteinmpnn_weights",
        url="https://files.ipd.uw.edu/pub/ligandmpnn/proteinmpnn_v_48_020.pt",
        rel_path="campaign02/mpnn/proteinmpnn_v_48_020.pt",
        license_id="MIT",
        description="ProteinMPNN pretrained weights (num_edges=48, noise=0.20).",
    ),
    RemoteAsset(
        key="ligandmpnn_model_utils",
        url="https://raw.githubusercontent.com/dauparas/LigandMPNN/main/model_utils.py",
        rel_path="campaign02/mpnn/model_utils.py",
        license_id="MIT",
        description="Official LigandMPNN/ProteinMPNN architecture definition (model_utils.py).",
    ),
    RemoteAsset(
        key="ligandmpnn_data_utils",
        url="https://raw.githubusercontent.com/dauparas/LigandMPNN/main/data_utils.py",
        rel_path="campaign02/mpnn/data_utils.py",
        license_id="MIT",
        description="Official LigandMPNN/ProteinMPNN PDB parser and featurizer (data_utils.py).",
    ),
    RemoteAsset(
        key="gnomad_v4_1_constraint",
        url="https://storage.googleapis.com/gcp-public-data--gnomad/release/4.1/constraint/gnomad.v4.1.constraint_metrics.tsv",
        rel_path="campaign02/gnomad/gnomad.v4.1.constraint_metrics.tsv",
        license_id="ODC-By-1.0",
        description="gnomAD v4.1 transcript-level mutational constraint metrics (LOEUF, pLI, mis_z, mis_oe).",
    ),
    RemoteAsset(
        key="clingen_dosage_grch38",
        url="https://ftp.clinicalgenome.org/ClinGen_gene_curation_list_GRCh38.tsv",
        rel_path="campaign02/clingen/ClinGen_gene_curation_list_GRCh38.tsv",
        license_id="Public Domain (ClinGen)",
        description="ClinGen dosage sensitivity curation list GRCh38 (HI and TS scores).",
    ),
    RemoteAsset(
        key="gencode_v46_pc_transcripts",
        url="https://ftp.ebi.ac.uk/pub/databases/gencode/Gencode_human/release_46/gencode.v46.pc_transcripts.fa.gz",
        rel_path="campaign02/gencode/gencode.v46.pc_transcripts.fa.gz",
        license_id="Public Domain / GENCODE Open Access",
        description="GENCODE v46 human GRCh38 protein-coding transcript cDNA sequences.",
    ),
    RemoteAsset(
        key="gerasimavicius_2022_moesm4",
        url="https://static-content.springer.com/esm/art%3A10.1038%2Fs41467-022-31686-6/MediaObjects/41467_2022_31686_MOESM4_ESM.xlsx",
        rel_path="campaign02/gerasimavicius/41467_2022_31686_MOESM4_ESM.xlsx",
        license_id="CC-BY-4.0",
        description="Gerasimavicius et al. (2022) Nat. Commun. supplementary table of GoF/DN/LoF disease mechanisms.",
    ),
    RemoteAsset(
        key="maxentpy_repo_archive",
        url="https://github.com/kepbod/maxentpy/archive/refs/heads/master.tar.gz",
        rel_path="campaign02/maxentpy/maxentpy-master.tar.gz",
        license_id="MIT / Public Domain",
        description="Pure-Python MaxEntScan (Yeo & Burge 2004) implementation and 5'/3' splice matrices.",
    ),
    RemoteAsset(
        key="evee_deconf_benchmark",
        url="https://raw.githubusercontent.com/goodfire-ai/evee-manuscript/main/artifacts/deconf_benchmark.feather",
        rel_path="campaign02/evee/deconf_benchmark.feather",
        license_id="MIT",
        description="Goodfire EVEE deconfounding benchmark artifact.",
    ),
    RemoteAsset(
        key="proteingym_dms_msa_files",
        url="https://marks.hms.harvard.edu/proteingym/ProteinGym_v1.3/DMS_msa_files.zip",
        rel_path="campaign02/proteingym/DMS_msa_files.zip",
        license_id="MIT",
        description="ProteinGym v1.3 raw multiple sequence alignments for all 217 DMS assays (~1.50 GB).",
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
    req = urllib.request.Request(url, headers={"User-Agent": "bioAI-interpretability/0.2"})
    print(f"[GET]  {url} -> {dest}", flush=True)
    last_exc: Exception | None = None
    for attempt in range(4):
        try:
            with urllib.request.urlopen(req, timeout=600) as resp, tmp.open("wb") as out:
                total = int(resp.headers.get("Content-Length", 0) or 0)
                done = 0
                last_pct = -20
                while True:
                    buf = resp.read(1 << 20)
                    if not buf:
                        break
                    out.write(buf)
                    done += len(buf)
                    if total > 0:
                        pct = int((done * 100) / total)
                        if pct >= last_pct + 25:
                            print(f"       {dest.name}: {pct}% ({done / 1e6:.1f}/{total / 1e6:.1f} MB)", flush=True)
                            last_pct = pct
            last_exc = None
            break
        except (urllib.error.HTTPError, urllib.error.URLError, TimeoutError, OSError) as exc:
            last_exc = exc
            tmp.unlink(missing_ok=True)
            if isinstance(exc, urllib.error.HTTPError) and exc.code in {400, 401, 403, 404}:
                raise
            wait_s = 2.0 * (attempt + 1)
            print(f"[RETRY {attempt + 1}/4] {dest.name}: {exc} (sleeping {wait_s:.0f}s)", flush=True)
            time.sleep(wait_s)
    if last_exc is not None:
        raise last_exc
    if tmp.stat().st_size == 0:
        tmp.unlink(missing_ok=True)
        raise RuntimeError(f"Downloaded empty file from {url}")
    tmp.replace(dest)
    print(f"[DONE] {dest.name} ({dest.stat().st_size / 1e6:.2f} MB)", flush=True)


def main() -> int:
    parser = argparse.ArgumentParser(description="Fetch Campaign 02 public datasets into data/raw/.")
    parser.add_argument("--only", nargs="*", default=None, help="Specific asset keys to download.")
    parser.add_argument("--force", action="store_true", help="Re-download existing files.")
    args = parser.parse_args()

    repo_root = find_repo_root()
    raw_dir = repo_root / "data" / "raw"
    raw_dir.mkdir(parents=True, exist_ok=True)
    manifest_path = raw_dir / "download_manifest_c2.json"
    manifest: dict[str, dict] = {}
    if manifest_path.is_file():
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))

    selected = [a for a in ASSETS if (not args.only or a.key in args.only)]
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

    print(f"Updated manifest: {manifest_path} ({len(manifest)} entries)", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
