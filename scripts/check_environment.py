#!/usr/bin/env python3
"""Check one common environment, pinned source and model imports without loading weights."""
from __future__ import annotations

import argparse
import importlib
import importlib.metadata
import platform
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]
IMPORTS = (
    "torch", "torchvision", "xformers.ops", "cv2", "open3d", "scipy",
    "vggt.models.vggt", "pi3.models.pi3", "vggt_omega.models.vggt_omega",
    "depth_anything_3.api", "depth_anything_3.bench.utils",
    "mapanything.models", "uniception.models.info_sharing.alternating_attention_transformer",
    "model_adapters.da3", "model_adapters.mapanything", "model_adapters.pi3",
    "model_adapters.vggt_omega",
)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cpu-only", action="store_true", help="check installation/imports without probing a GPU")
    args = parser.parse_args()
    if platform.system() != "Linux" or sys.version_info[:2] != (3, 12):
        raise SystemExit("The shared environment targets Linux with Python 3.12.")
    errors = []
    for line in (ROOT / "requirements.txt").read_text().splitlines():
        line = line.strip()
        if not line or line.startswith(("#", "--")):
            continue
        name, expected = line.split("==", 1)
        try:
            actual = importlib.metadata.version(name)
            if actual.split("+", 1)[0] != expected:
                errors.append(f"{name}: expected {expected}, found {actual}")
        except importlib.metadata.PackageNotFoundError:
            errors.append(f"missing package: {name}")
    result = subprocess.run([sys.executable, str(ROOT / "scripts/setup_dependencies.py"), "--check"])
    if result.returncode:
        errors.append("source revision/patch verification failed")
    for name in IMPORTS:
        try:
            importlib.import_module(name)
            print(f"OK import {name}")
        except Exception as error:
            errors.append(f"{name}: {type(error).__name__}: {error}")
    result = subprocess.run([sys.executable, "-m", "pip", "check"])
    if result.returncode:
        errors.append("pip dependency check failed")
    try:
        import torch
        if torch.version.cuda != "12.1":
            errors.append(f"expected CUDA 12.1 wheel, found {torch.version.cuda}")
    except ImportError:
        pass  # The import failure is already included above.
    if not args.cpu_only:
        try:
            import torch
            if not torch.cuda.is_available():
                errors.append("CUDA is unavailable; check the NVIDIA driver or use --cpu-only on a preparation host")
            elif not torch.cuda.is_bf16_supported():
                errors.append("the shared benchmark protocol requires a GPU supporting bfloat16")
            else:
                print(f"OK CUDA device: {torch.cuda.get_device_name(0)}")
        except Exception as error:
            errors.append(f"CUDA check: {type(error).__name__}: {error}")
    if errors:
        raise SystemExit("Environment check failed:\n- " + "\n- ".join(errors))
    print("Environment checks passed. No checkpoints were loaded and no benchmark was run.")


if __name__ == "__main__":
    main()
