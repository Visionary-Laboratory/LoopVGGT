"""Official VGGT-Omega model adapted to this project's compact NPZ protocol."""

from __future__ import annotations

import sys
import time
from collections import deque
from concurrent.futures import Future, ThreadPoolExecutor
from pathlib import Path

import numpy as np
import torch


VGGT = Path(__file__).resolve().parents[1]
OMEGA_SRC = VGGT / "third_party" / "vggt-omega"
if str(OMEGA_SRC) not in sys.path:
    sys.path.insert(0, str(OMEGA_SRC))

from vggt_omega.models import VGGTOmega
from vggt_omega.utils.load_fn import load_and_preprocess_images
from vggt_omega.utils.pose_enc import encoding_to_camera


def _as_depth(array: torch.Tensor) -> np.ndarray:
    array = array[0]
    if array.ndim == 4 and array.shape[-1] == 1:
        array = array[..., 0]
    return array.float().cpu().numpy()


class VGGTOmegaBenchmarkAPI:
    """Thin official VGGT-Omega-to-benchmark output adapter."""

    def __init__(
        self,
        checkpoint: Path,
        device: str,
        dtype: torch.dtype,
        preprocess_workers: int = 1,
        save_workers: int = 0,
        image_resolution: int = 512,
    ) -> None:
        if dtype != torch.bfloat16:
            raise ValueError("the released VGGT-Omega protocol uses bfloat16 inference")
        if preprocess_workers < 1:
            raise ValueError("preprocess_workers must be positive")
        if save_workers < 0:
            raise ValueError("save_workers must be non-negative")
        if image_resolution <= 0 or image_resolution % 16:
            raise ValueError("image_resolution must be a positive multiple of 16")

        self.device = torch.device(device)
        if self.device.type != "cuda":
            raise ValueError("the official VGGT-Omega forward path requires CUDA")
        self.image_resolution = image_resolution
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

        self.model = VGGTOmega()
        state = torch.load(checkpoint, map_location="cpu", weights_only=True)
        if isinstance(state, dict) and "model" in state:
            state = state["model"]
        self.model.load_state_dict(state, strict=True)
        self.model.eval().to(self.device)

    def _load_one(self, path: str) -> torch.Tensor:
        return load_and_preprocess_images(
            [path], mode="balanced", image_resolution=self.image_resolution
        )[0]

    def _preprocess(self, paths: list[str]) -> tuple[torch.Tensor, np.ndarray]:
        if self._preprocess_pool is None:
            images = [self._load_one(path) for path in paths]
        else:
            images = list(self._preprocess_pool.map(self._load_one, paths))
        max_height = max(image.shape[1] for image in images)
        max_width = max(image.shape[2] for image in images)
        padded = []
        content_boxes = []
        for image in images:
            h_padding = max_height - image.shape[1]
            w_padding = max_width - image.shape[2]
            top = h_padding // 2
            left = w_padding // 2
            padded.append(
                torch.nn.functional.pad(
                    image,
                    (
                        left,
                        w_padding - left,
                        top,
                        h_padding - top,
                    ),
                    mode="constant",
                    value=1.0,
                )
            )
            content_boxes.append(
                (top, top + image.shape[1], left, left + image.shape[2])
            )
        return torch.stack(padded), np.asarray(content_boxes, dtype=np.int32)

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
            raise NotImplementedError("this experiment evaluates unposed VGGT-Omega only")
        if export_format != "mini_npz":
            raise ValueError("only the compact mini_npz output is supported")
        if ref_view_strategy != "first":
            raise ValueError("VGGT-Omega uses the first input as its reference view")

        started = time.perf_counter()
        images, content_boxes = self._preprocess(list(image))
        images = images.to(self.device)
        preprocessed = time.perf_counter()
        with torch.inference_mode():
            prediction = self.model(images)
        torch.cuda.synchronize(self.device)
        forwarded = time.perf_counter()

        extrinsics, intrinsics = encoding_to_camera(
            prediction["pose_enc"].float(), prediction["images"].shape[-2:]
        )
        save = {
            "depth": np.round(_as_depth(prediction["depth"]), 8),
            "extrinsics": extrinsics[0].float().cpu().numpy(),
            "intrinsics": intrinsics[0].float().cpu().numpy(),
            "conf": np.round(_as_depth(prediction["depth_conf"]), 2),
            "preprocess_mode": np.asarray("vggt_omega_balanced"),
            "content_boxes": content_boxes,
        }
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
