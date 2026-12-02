#!/usr/bin/env python3
"""Download explicitly selected official checkpoints at fixed revisions and verify SHA-256."""
from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
import shutil
import tempfile
import urllib.parse
import urllib.request

ROOT = Path(__file__).resolve().parents[1]


def verify(path: Path, entry: dict) -> None:
    if path.stat().st_size != entry["bytes"]:
        raise ValueError(f"size mismatch: {path}")
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            digest.update(chunk)
    if digest.hexdigest() != entry["sha256"]:
        raise ValueError(f"SHA-256 mismatch: {path}")


def choose_source(config: dict, requested: str) -> str:
    if requested == "auto":
        return "modelscope" if config.get("gated") and config.get("modelscope") else "huggingface"
    if requested == "modelscope" and not config.get("modelscope"):
        raise ValueError("no verified ModelScope mirror is configured for this model")
    return requested


def download(config: dict, entry: dict, destination: Path, source: str) -> None:
    """Verify a staged download before publishing it without overwriting a file."""
    downloaded = None
    if source == "huggingface":
        from huggingface_hub import hf_hub_download
        downloaded = Path(hf_hub_download(repo_id=config["repo_id"],
            filename=entry["remote"], revision=config["revision"]))
        verify(downloaded, entry)
    destination.parent.mkdir(parents=True, exist_ok=True)
    staging = None
    try:
        with tempfile.NamedTemporaryFile(prefix=f".{destination.name}.",
                suffix=".tmp", dir=destination.parent, delete=False) as dest:
            staging = Path(dest.name)
            if downloaded is not None:
                with downloaded.open("rb") as src:
                    shutil.copyfileobj(src, dest, 8 * 1024 * 1024)
            else:
                mirror = config["modelscope"]
                query = urllib.parse.urlencode({"Revision": mirror["revision"],
                    "FilePath": entry.get("modelscope_remote", entry["remote"])})
                url = f"https://modelscope.cn/api/v1/models/{mirror['repo_id']}/repo?{query}"
                request = urllib.request.Request(url, headers={"User-Agent": "LoopVGGT-checkpoints"})
                with urllib.request.urlopen(request, timeout=120) as src:
                    shutil.copyfileobj(src, dest, 8 * 1024 * 1024)
        # Both providers must match the same pinned byte count and SHA-256.
        verify(staging, entry)
        try:
            os.link(staging, destination)
        except FileExistsError:
            pass
    finally:
        if staging is not None:
            staging.unlink(missing_ok=True)
    verify(destination, entry)


def main() -> None:
    models = json.loads((ROOT / "configs/checkpoints.json").read_text())["models"]
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True, choices=("all", *models))
    parser.add_argument("--output-dir", type=Path, default=ROOT / "checkpoints")
    parser.add_argument("--source", choices=("auto", "huggingface", "modelscope"), default="auto",
        help="auto uses Hugging Face, except gated models with a verified ModelScope mirror")
    parser.add_argument("--check-only", action="store_true", help="verify existing files without network access")
    args = parser.parse_args()
    selected = list(models) if args.model == "all" else [args.model]
    failures = []
    for name in selected:
        config = models[name]
        try:
            for entry in config["files"]:
                destination = args.output_dir / entry["local"]
                if not destination.exists():
                    if args.check_only:
                        raise FileNotFoundError(destination)
                    source = choose_source(config, args.source)
                    print(f"Downloading {name} from {source}")
                    download(config, entry, destination, source)
                verify(destination, entry)
                print(f"OK {name}: {destination}")
        except Exception as error:
            # Avoid printing HTTP exceptions which may contain authentication
            # details or signed download URLs.
            failures.append(name)
            print(f"FAILED {name}: {type(error).__name__}. Check local files and upstream access.")
            if config.get("gated"):
                print("Hugging Face requires access: https://huggingface.co/facebook/VGGT-Omega")
                if config.get("modelscope"):
                    print("An identical verified mirror is available with --model vggt-omega --source modelscope.")
    if failures:
        raise SystemExit("Incomplete checkpoints: " + ", ".join(failures))


if __name__ == "__main__":
    main()
