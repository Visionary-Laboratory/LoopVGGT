"""Atomic run identities and completion records for portable benchmark suites."""

from __future__ import annotations

import fcntl
import hashlib
import importlib.metadata
import json
import os
from contextlib import contextmanager
from pathlib import Path

from validate_results import file_fingerprint, load_json, required_files, validate_task

ROOT = Path(__file__).resolve().parents[1]


def write_json(path: Path, value) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f"{path.name}.tmp-{os.getpid()}")
    try:
        with temporary.open("w", encoding="utf-8") as stream:
            json.dump(value, stream, indent=2, sort_keys=True, allow_nan=False)
            stream.write("\n")
            stream.flush()
            os.fsync(stream.fileno())
        temporary.replace(path)
    finally:
        temporary.unlink(missing_ok=True)


def identity(value) -> str:
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()).hexdigest()


@contextmanager
def run_lock(output: Path):
    output.mkdir(parents=True, exist_ok=True)
    with (output / ".run.lock").open("a") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as error:
            raise RuntimeError(f"another process is using {output}") from error
        try:
            yield
        finally:
            fcntl.flock(lock, fcntl.LOCK_UN)


def checkpoint_fingerprints(checkpoint: Path) -> dict:
    if checkpoint.is_file():
        return {checkpoint.name: file_fingerprint(checkpoint)}
    if checkpoint.is_dir():
        files = sorted(p for p in checkpoint.rglob("*") if p.is_file() and p.suffix in {".json", ".safetensors", ".pt", ".pth", ".bin"})
        if not files:
            raise FileNotFoundError(f"no model files in {checkpoint}")
        return {str(p.relative_to(checkpoint)): file_fingerprint(p) for p in files}
    raise FileNotFoundError(checkpoint)


def build_manifest(options, tasks) -> dict:
    source_paths = [ROOT / "eth3d_support.py"]
    for directory in ("scripts", "model_adapters", "looped_inference"):
        source_paths.extend(p for p in (ROOT / directory).rglob("*.py") if not p.name.startswith("test_"))
    source_paths.extend((ROOT / "configs").glob("*.json"))
    implementation = {str(p.relative_to(ROOT)): file_fingerprint(p) for p in sorted(set(source_paths)) if p.is_file()}
    versions = {}
    for name in ("torch", "torchvision", "numpy", "scipy", "open3d", "safetensors"):
        try:
            versions[name] = importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:
            versions[name] = None
    support_root = options.eth3d_support_root or options.data_root.parent / "eth3d_recon_support_v2"
    support = {p.name: file_fingerprint(p) for p in sorted(support_root.glob("*.json"))} if support_root.is_dir() else {}
    return {
        "schema_version": 1,
        "model": options.model,
        "mode": "loop" if options.loop_start is not None else "raw",
        "checkpoint": str(options.checkpoint),
        "checkpoint_files": checkpoint_fingerprints(options.checkpoint),
        "data_root": str(options.data_root),
        "eth3d_support_root": str(support_root),
        "eth3d_support_metadata": support,
        "device": options.device,
        "dtype": options.dtype,
        "tasks": [task.name for task in tasks],
        "scenes": options.scene,
        "loop": {key: getattr(options, key) for key in (
            "loop_start", "loop_end", "loop_stages", "loop_mode", "loop_unit", "token_scope", "anchor_beta")},
        "workers": {key: getattr(options, key) for key in (
            "num_fusion_workers", "num_metric_workers", "preprocess_workers", "save_workers")},
        "implementation": implementation,
        "versions": versions,
    }


def ensure_manifest(output: Path, manifest: dict) -> str:
    path = output / "run_manifest.json"
    if path.exists():
        if load_json(path) != manifest:
            raise RuntimeError(f"run identity changed: {path}; choose a new output directory")
    else:
        # Never adopt existing predictions or metrics whose provenance is unknown.
        unexpected = [p for p in output.iterdir() if p.name != ".run.lock"]
        if unexpected:
            raise RuntimeError(f"output has files without a run manifest: {output}; choose an empty output directory")
        write_json(path, manifest)
    return identity(manifest)


def result_fingerprints(work: Path, task: str) -> dict:
    return {relative: file_fingerprint(work / relative) for relative in required_files(task)}


def is_complete(work: Path, task: str, run_identity: str, options) -> bool:
    marker = work / ".complete.json"
    if not marker.exists():
        return False
    record = load_json(marker)
    if record.get("identity") != run_identity or record.get("task") != task:
        raise RuntimeError(f"completion identity mismatch: {marker}")
    if record.get("files") != result_fingerprints(work, task):
        raise RuntimeError(f"validated results changed: {work}")
    validate_task(work, task, options.scene, options.data_root)
    return True


def mark_complete(work: Path, task: str, run_identity: str, options) -> None:
    counts = validate_task(work, task, options.scene, options.data_root)
    write_json(work / ".complete.json", {
        "identity": run_identity, "task": task, "scene_counts": counts,
        "smoke_only": bool(options.scene), "files": result_fingerprints(work, task),
    })
