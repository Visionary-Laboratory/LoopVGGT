#!/usr/bin/env python3
"""Fetch pinned upstream source and register it in the active Python environment.

The common requirements install runtime libraries. Upstream demo/training package
metadata is deliberately not installed; see docs/installation.md.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import sysconfig
import tempfile

ROOT = Path(__file__).resolve().parents[1]


def git(path: Path, *args: str, capture: bool = True) -> str:
    result = subprocess.run(["git", "-C", str(path), *args], check=True,
                            text=True, stdout=subprocess.PIPE if capture else None)
    return result.stdout.strip() if capture else ""


def source_state(path: Path, source: dict) -> dict:
    return {"commit": git(path, "rev-parse", "HEAD"),
            "url": source["url"],
            "diff_sha256": hashlib.sha256(
                git(path, "diff", "--binary", "--full-index", "HEAD").encode()).hexdigest()}


def prepare_source(source: dict, target: Path, cache: Path | None, check: bool) -> Path:
    path = target / source["name"]
    record = path / ".git" / "loopvggt-source.json"
    if not path.exists():
        if check:
            raise RuntimeError(f"missing source: {path}; run setup_dependencies.py")
        target.mkdir(parents=True, exist_ok=True)
        # A failed fetch only leaves a removable temporary directory; it never
        # creates a half-populated final checkout or changes a source cache.
        with tempfile.TemporaryDirectory(prefix=f".{source['name']}-", dir=target) as tmp:
            staging = Path(tmp) / "source"
            cached = cache / source["name"] if cache else None
            if cached and (cached / ".git").is_dir():
                subprocess.run(["git", "clone", "--no-hardlinks", "--no-checkout",
                                str(cached), str(staging)], check=True)
                git(staging, "remote", "set-url", "origin", source["url"])
                git(staging, "checkout", "--detach", source["commit"], capture=False)
            else:
                staging.mkdir()
                git(staging, "init", capture=False)
                git(staging, "remote", "add", "origin", source["url"])
                git(staging, "fetch", "--depth", "1", "origin", source["commit"], capture=False)
                git(staging, "checkout", "--detach", "FETCH_HEAD", capture=False)
            if git(staging, "rev-parse", "HEAD") != source["commit"]:
                raise RuntimeError(f"unexpected revision: {source['name']}")
            if source.get("patch"):
                patch = ROOT / source["patch"]
                git(staging, "apply", "--check", str(patch))
                git(staging, "apply", str(patch))
            state = source_state(staging, source)
            if source.get("patch"):
                state["patch_sha256"] = hashlib.sha256((ROOT / source["patch"]).read_bytes()).hexdigest()
            (staging / ".git" / "loopvggt-source.json").write_text(json.dumps(state, indent=2) + "\n")
            staging.rename(path)
    if not record.is_file():
        raise RuntimeError(f"{path} was not created by this installer; use a fresh third_party directory")
    expected = json.loads(record.read_text())
    if expected["commit"] != source["commit"] or expected["url"] != source["url"]:
        raise RuntimeError(f"source manifest changed: {source['name']}")
    current = source_state(path, source)
    if any(current[key] != expected[key] for key in current):
        raise RuntimeError(f"tracked source changed: {path}; preserve it and install a fresh checkout")
    if source.get("patch") and expected.get("patch_sha256") != hashlib.sha256((ROOT / source["patch"]).read_bytes()).hexdigest():
        raise RuntimeError(f"release patch changed: {source['name']}; install a fresh checkout")
    print(f"OK {source['name']} {source['commit']}")
    return path


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true", help="verify existing source without downloads or writes")
    parser.add_argument("--source-cache", type=Path, help="optional directory of local Git repositories; never modified")
    parser.add_argument("--sources-only", action="store_true", help="prepare sources without writing this environment's .pth file")
    args = parser.parse_args()
    if sys.version_info[:2] != (3, 12):
        raise SystemExit("Use the common Python 3.12 loopvggt environment.")
    sources = json.loads((ROOT / "configs/upstream_sources.json").read_text())["sources"]
    paths = [ROOT]
    for source in sources:
        path = prepare_source(source, ROOT / "third_party", args.source_cache, args.check)
        if "python_path" in source:
            paths.append(path / source["python_path"])
    if args.check or args.sources_only:
        return
    if sys.prefix == sys.base_prefix and not os.environ.get("CONDA_PREFIX"):
        raise SystemExit("Activate the loopvggt Conda environment or a dedicated venv before registering source paths.")
    pth = Path(sysconfig.get_path("purelib")) / "loopvggt_sources.pth"
    content = "\n".join(str(path.resolve()) for path in paths) + "\n"
    if pth.exists() and pth.read_text() != content:
        raise SystemExit(f"{pth} belongs to another checkout; use a fresh environment.")
    pth.write_text(content)
    print("Registered source paths in the active environment. Run scripts/check_environment.py next.")


if __name__ == "__main__":
    main()
