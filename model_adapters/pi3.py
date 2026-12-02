"""Official original Pi3 adapted to this project's compact benchmark protocol."""

from __future__ import annotations

import sys
import time
from collections import deque
from concurrent.futures import Future, ThreadPoolExecutor
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as functional
from PIL import Image
from safetensors.torch import load_file


VGGT = Path(__file__).resolve().parents[1]
PI3_SRC = VGGT / "third_party" / "pi3"
if str(PI3_SRC) not in sys.path:
    sys.path.insert(0, str(PI3_SRC))

from pi3.models.pi3 import Pi3


def _rigid_inverse(c2w: torch.Tensor) -> torch.Tensor:
    """Invert batched rigid C2W transforms into W2C transforms."""
    rotation = c2w[..., :3, :3]
    translation = c2w[..., :3, 3]
    inverse = torch.zeros_like(c2w)
    inverse[..., :3, :3] = rotation.transpose(-1, -2)
    inverse[..., :3, 3] = -torch.einsum(
        "...ij,...j->...i", rotation.transpose(-1, -2), translation
    )
    inverse[..., 3, 3] = 1
    return inverse


class Pi3BenchmarkAPI:
    """Minimal Pi3 inference adapter; no fake intrinsics are introduced."""

    def __init__(
        self,
        checkpoint: Path,
        device: str,
        dtype: torch.dtype,
        preprocess_workers: int = 1,
        save_workers: int = 0,
        image_width: int = 518,
    ) -> None:
        if preprocess_workers < 1:
            raise ValueError("preprocess_workers must be positive")
        if save_workers < 0:
            raise ValueError("save_workers must be non-negative")
        if image_width < 14:
            raise ValueError("image_width must be at least one Pi3 patch")
        self.device = torch.device(device)
        if self.device.type != "cuda":
            raise ValueError("the official Pi3 inference protocol requires CUDA")
        self.dtype = dtype
        self.image_width = image_width
        self.include_points = False
        self._preprocess_pool = (
            ThreadPoolExecutor(max_workers=preprocess_workers)
            if preprocess_workers > 1
            else None
        )
        self._save_pool = (
            ThreadPoolExecutor(max_workers=save_workers) if save_workers else None
        )
        self._pending_saves: deque[Future[None]] = deque()
        self._max_pending_saves = max(1, save_workers * 2)
        self._closed = False

        self.model = Pi3(pos_type="rope100", decoder_size="large")
        state = load_file(str(checkpoint), device="cpu")
        self.model.load_state_dict(state, strict=True)
        self.model.eval().to(self.device)

    def configure_output(
        self,
        *,
        include_points: bool,
        image_width: int | None = None,
    ) -> None:
        """Select task-required outputs without reloading the model."""
        self.include_points = include_points
        if image_width is not None:
            if image_width < 14:
                raise ValueError("image_width must be at least one Pi3 patch")
            self.image_width = image_width

    @staticmethod
    def _load_one(arguments: tuple[str, tuple[int, int]]) -> torch.Tensor:
        path, target = arguments
        with Image.open(path) as source:
            image = source.convert("RGB").resize(target, Image.Resampling.LANCZOS)
            array = np.asarray(image, dtype=np.float32) / 255.0
        return torch.from_numpy(array).permute(2, 0, 1)

    def _preprocess(self, paths: list[str]) -> torch.Tensor:
        if not paths:
            raise ValueError("Pi3 requires at least one image")
        with Image.open(paths[0]) as first:
            source_width, source_height = first.size
        resized_height = max(
            14,
            round(source_height * (self.image_width / source_width) / 14) * 14,
        )
        target = (self.image_width, resized_height)
        arguments = [(path, target) for path in paths]
        if self._preprocess_pool is None or len(paths) == 1:
            images = [self._load_one(argument) for argument in arguments]
        else:
            images = list(self._preprocess_pool.map(self._load_one, arguments))
        stacked = torch.stack(images)

        # Match Pi3 evaluation's load_and_resize14 exactly. Width 512 becomes
        # 504 after this step; width 518 is already 37 patches and is unchanged.
        patch_height = stacked.shape[-2] // 14
        patch_width = stacked.shape[-1] // 14
        shape = (patch_height * 14, patch_width * 14)
        if stacked.shape[-2:] != shape:
            stacked = functional.interpolate(
                stacked,
                shape,
                mode="bilinear",
                align_corners=False,
                antialias=True,
            )
        return stacked

    @staticmethod
    def _save_npz(output: Path, arrays: dict[str, np.ndarray]) -> None:
        started = time.perf_counter()
        np.savez_compressed(output, **arrays)
        print(
            f"[save-timing] seconds={time.perf_counter() - started:.3f} "
            f"bytes={output.stat().st_size} path={output}"
        )

    def _drain_saves(self, block: bool) -> None:
        while self._pending_saves and (
            block
            or self._pending_saves[0].done()
            or len(self._pending_saves) >= self._max_pending_saves
        ):
            self._pending_saves.popleft().result()

    def flush(self) -> None:
        self._drain_saves(block=True)

    def close(self) -> None:
        if self._closed:
            return
        self.flush()
        if self._save_pool is not None:
            self._save_pool.shutdown(wait=True)
        if self._preprocess_pool is not None:
            self._preprocess_pool.shutdown(wait=True)
        self._closed = True

    def inference(
        self,
        image,
        extrinsics=None,
        intrinsics=None,
        export_dir=None,
        export_format="mini_npz",
        ref_view_strategy="first",
        **_kwargs,
    ) -> None:
        if extrinsics is not None or intrinsics is not None:
            raise NotImplementedError("this experiment evaluates unposed Pi3 only")
        if export_format != "mini_npz":
            raise ValueError("Pi3BenchmarkAPI only writes compact mini_npz output")
        if ref_view_strategy != "first":
            raise ValueError("the frozen benchmark ordering uses the first input view")

        started = time.perf_counter()
        images = self._preprocess(list(image)).unsqueeze(0).to(self.device)
        preprocessed = time.perf_counter()
        with torch.inference_mode(), torch.autocast(
            device_type="cuda",
            dtype=self.dtype,
            enabled=self.dtype != torch.float32,
        ):
            prediction = self.model(images)
        torch.cuda.synchronize(self.device)
        forwarded = time.perf_counter()

        depth = prediction["local_points"][0, ..., 2].float().cpu().numpy()
        w2c = _rigid_inverse(prediction["camera_poses"])[0].float().cpu().numpy()
        confidence = prediction["conf"][0, ..., 0].float().sigmoid().cpu().numpy()
        save = {
            "depth": np.round(depth, 8),
            "extrinsics": w2c,
            "conf": np.round(confidence, 4),
            "preprocess_mode": np.asarray(f"pi3_width_{self.image_width}"),
        }
        if self.include_points:
            save["world_points"] = (
                prediction["points"][0].float().cpu().numpy()
            )
        decoded = time.perf_counter()

        output = Path(export_dir) / "exports" / "mini_npz" / "results.npz"
        output.parent.mkdir(parents=True, exist_ok=True)
        if self._save_pool is None:
            self._save_npz(output, save)
        else:
            self._drain_saves(block=False)
            self._pending_saves.append(
                self._save_pool.submit(self._save_npz, output, save)
            )
        enqueued = time.perf_counter()
        print(
            "[inference-timing] "
            f"preprocess={preprocessed - started:.3f}s "
            f"forward={forwarded - preprocessed:.3f}s "
            f"decode={decoded - forwarded:.3f}s "
            f"enqueue={enqueued - decoded:.3f}s "
            f"total={enqueued - started:.3f}s"
        )
