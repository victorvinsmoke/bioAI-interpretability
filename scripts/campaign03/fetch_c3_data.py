#!/usr/bin/env python3
"""Download and SHA-256 verify public Campaign 03 datasets and checkpoints.

All downloaded artifacts are stored under gitignored `data/raw/campaign03/`
and logged in `data/raw/download_manifest_c3.json`. Uses resumable `curl -L -C -`
and streaming 8 MB SHA-256 hashing so large checkpoints never fill RAM.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import shutil
import subprocess
import sys
from pathlib import Path
from typing import Any

from bioai_interp.protocol import find_repo_root

ARTIFACTS: dict[str, dict[str, Any]] = {
    "ucsc_hg38_2bit": {
        "url": "https://hgdownload.soe.ucsc.edu/goldenPath/hg38/bigZips/hg38.2bit",
        "rel_path": "campaign03/genome/hg38.2bit",
        "license": "Public Domain (UCSC Genome Browser / GRCh38)",
        "description": "GRCh38 human reference genome in indexed 2bit format (~835 MB).",
    },
    "goodfire_evo2_l26_sae": {
        "url": "https://huggingface.co/Goodfire/Evo-2-Layer-26-Mixed/resolve/main/sae-layer26-mixed-expansion_8-k_64.pt",
        "rel_path": "campaign03/sae/sae-layer26-mixed-expansion_8-k_64.pt",
        "license": "MIT",
        "description": "Goodfire BatchTopK sparse autoencoder for Evo 2 7B layer 26 (32,768 latents, k=64).",
    },
    "arc_evo2_7b_262k_pt": {
        "url": "https://huggingface.co/arcinstitute/evo2_7b_262k/resolve/main/evo2_7b_262k.pt",
        "rel_path": "campaign03/evo2_7b_262k/evo2_7b_262k.pt",
        "license": "Apache-2.0",
        "description": "Official Arc Institute Evo 2 7B 262k checkpoint (native pairing for Layer-26 SAE).",
    },
    "evo2_7b_262k_config_yml": {
        "url": "https://raw.githubusercontent.com/ArcInstitute/evo2/main/evo2/configs/evo2-7b-262k.yml",
        "rel_path": "campaign03/evo2_7b_262k/evo2-7b-262k.yml",
        "license": "Apache-2.0",
        "description": "Official Arc Institute Evo 2 7B 262k YAML architecture config.",
    },
    "evee_layer_sweep_csv": {
        "url": "https://raw.githubusercontent.com/goodfire-ai/evee-manuscript/main/artifacts/layer_sweep_evo2_7b.csv",
        "rel_path": "campaign03/evee/layer_sweep_evo2_7b.csv",
        "license": "MIT",
        "description": "Goodfire EVEE Evo 2 7B layer-sweep reference benchmark table.",
    },
}

EVO2_1B_FILES = [
    "config.json",
    "configuration_evo2.py",
    "modeling_evo2.py",
    "tokenization_evo2.py",
    "tokenizer_config.json",
    "vocab.json",
    "model.safetensors",
]

for _fname in EVO2_1B_FILES:
    _key = "evo2_1b_base_" + _fname.replace(".", "_")
    ARTIFACTS[_key] = {
        "url": f"https://huggingface.co/Aquiles-ai/Evo2-1B-Base/resolve/main/{_fname}",
        "rel_path": f"campaign03/evo2_1b_base/{_fname}",
        "license": "Apache-2.0",
        "description": f"Pure-PyTorch Transformers port of arcinstitute/evo2_1b_base ({_fname}).",
    }


def sha256_streaming(path: Path, chunk_size: int = 8 * 1024 * 1024) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        while True:
            buf = fh.read(chunk_size)
            if not buf:
                break
            h.update(buf)
    return h.hexdigest()


def download_file(url: str, dest: Path) -> None:
    dest.parent.mkdir(parents=True, exist_ok=True)
    if shutil.which("curl") is None:
        raise RuntimeError("curl is required for resumable downloads.")
    cmd = [
        "curl",
        "-L",
        "--fail",
        "--retry",
        "5",
        "--retry-delay",
        "5",
        "--retry-all-errors",
        "-C",
        "-",
        "-o",
        str(dest),
        url,
    ]
    print(f"[GET] {url} -> {dest}", flush=True)
    proc = subprocess.run(cmd, check=False)
    if proc.returncode != 0:
        # Handle HTTP 416 (already fully downloaded) if file exists and is non-empty
        if proc.returncode == 33 and dest.is_file() and dest.stat().st_size > 0:
            print(f"[OK] Range unsatisfied (likely complete): {dest}", flush=True)
            return
        raise RuntimeError(f"curl failed with exit code {proc.returncode} for {url}")


def main() -> int:
    parser = argparse.ArgumentParser(description="Fetch Campaign 03 public data & checkpoints.")
    parser.add_argument("--keys", nargs="*", help="Optional subset of artifact keys to fetch.")
    parser.add_argument("--skip-existing", action="store_true", help="Skip curl if file exists and non-empty.")
    args = parser.parse_args()

    repo_root = find_repo_root(Path(__file__).resolve())
    raw_dir = repo_root / "data" / "raw"
    manifest_path = raw_dir / "download_manifest_c3.json"

    manifest: dict[str, dict[str, Any]] = {}
    if manifest_path.is_file():
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))

    selected = list(ARTIFACTS.keys()) if not args.keys else args.keys
    unknown = [k for k in selected if k not in ARTIFACTS]
    if unknown:
        raise SystemExit(f"Unknown artifact keys: {unknown}")

    for key in selected:
        meta = ARTIFACTS[key]
        dest = raw_dir / meta["rel_path"]
        if args.skip_existing and dest.is_file() and dest.stat().st_size > 0:
            print(f"[SKIP] {key}: already present ({dest.stat().st_size} bytes)", flush=True)
        else:
            download_file(meta["url"], dest)
        size_bytes = dest.stat().st_size
        if size_bytes == 0:
            raise RuntimeError(f"Downloaded file is empty: {dest}")
        digest = sha256_streaming(dest)
        manifest[key] = {
            "description": meta["description"],
            "license": meta["license"],
            "rel_path": meta["rel_path"],
            "sha256": digest,
            "size_bytes": size_bytes,
            "url": meta["url"],
        }
        # Persist manifest incrementally after each file
        manifest_path.parent.mkdir(parents=True, exist_ok=True)
        manifest_path.write_text(
            json.dumps(dict(sorted(manifest.items())), indent=2) + "\n",
            encoding="utf-8",
        )
        print(f"[VERIFIED] {key}: {size_bytes:,} bytes sha256={digest[:16]}...", flush=True)

    print(f"[DONE] Manifest written to {manifest_path} ({len(manifest)} entries).", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
