"""Evaluate the original VGGT checkpoint on the selected geometry benchmarks."""

from __future__ import annotations

import argparse
import copy
import json
import os
import sys
import time
from collections import deque
from concurrent.futures import Future, ThreadPoolExecutor
from pathlib import Path

import numpy as np
import torch


ROOT = Path(__file__).resolve().parents[1]
VGGT_SRC = ROOT / "third_party" / "vggt"
DA3_SRC = ROOT / "third_party" / "depth-anything-3" / "src"
for source in (ROOT, VGGT_SRC, DA3_SRC):
    if str(source) not in sys.path:
        sys.path.insert(0, str(source))


def benchmark_metadata() -> dict:
    """Read only public scene/frame identifiers and protocol parameters."""
    return json.loads((ROOT / "configs" / "benchmark_frames.json").read_text())


def configure_benchmark_dataset(dataset, name: str, data_root: Path) -> None:
    """Keep the exact input subset when users install complete public archives."""
    metadata = benchmark_metadata()
    dataset.SCENES = metadata["scenes"][name]
    frames = metadata["input_frames"].get(name)
    original_get_data = dataset.get_data
    cache = {}

    def get_data(scene):
        if scene in cache:
            return cache[scene]
        data = original_get_data(scene)
        if frames is None:
            expected = 49 if name == "dtu" else (500 if scene == "stairs" else 1000)
            if len(data.image_files) != expected:
                raise ValueError(f"{name}/{scene}: expected {expected} benchmark frames, got {len(data.image_files)}")
            cache[scene] = data
            return data
        if name == "scannetpp":
            base = data_root / name / scene / "merge_dslr_iphone" / "images"
        elif name == "eth3d":
            base = data_root / name / scene / "images"
        elif name == "hiroom":
            base = data_root / name / "data" / scene / "image"
        elif name == "dtu64":
            base = data_root / name / scene / "image"
        else:
            raise ValueError(f"unsupported static frame subset: {name}")
        available = {Path(path).relative_to(base).as_posix(): index
                     for index, path in enumerate(data.image_files)}
        missing = [path for path in frames[scene] if path not in available]
        if missing:
            raise FileNotFoundError(f"{name}/{scene}: missing benchmark input(s): {missing[:5]}")
        wanted = frames[scene]
        if name == "dtu64" and len(wanted) > 33:
            wanted = [wanted[33], *wanted[:33], *wanted[34:]]
        indices = [available[path] for path in wanted]
        count = len(data.image_files)
        selected = copy.copy(data)
        selected.image_files = [data.image_files[i] for i in indices]
        selected.extrinsics = data.extrinsics[indices]
        selected.intrinsics = data.intrinsics[indices]
        selected.aux = copy.copy(data.aux)
        for key, value in data.aux.items():
            if isinstance(value, list) and len(value) == count:
                selected.aux[key] = [value[i] for i in indices]
            elif isinstance(value, np.ndarray) and len(value) == count:
                selected.aux[key] = value[indices]
        cache[scene] = selected
        return selected

    dataset.get_data = get_data


def _configure_dataset_paths(data_root: Path) -> None:
    """Point DA3-BENCH's model-agnostic loaders at this project's data."""
    from depth_anything_3.utils import constants

    constants.ETH3D_EVAL_DATA_ROOT = str(data_root / "eth3d")
    constants.SEVENSCENES_EVAL_DATA_ROOT = str(data_root / "7scenes")
    constants.SCANNETPP_EVAL_DATA_ROOT = str(data_root / "scannetpp")
    constants.DTU_EVAL_DATA_ROOT = str(data_root / "dtu")
    constants.DTU64_EVAL_DATA_ROOT = str(data_root / "dtu64")
    constants.DTU64_CAMERA_ROOT = str(data_root / "dtu64" / "Cameras")
    constants.HIROOM_EVAL_DATA_ROOT = str(data_root / "hiroom" / "data")
    constants.HIROOM_GT_ROOT_PATH = str(data_root / "hiroom" / "fused_pcd")
    constants.HIROOM_SCENE_LIST_PATH = str(
        data_root / "hiroom" / "selected_scene_list_val.txt"
    )


def _validate_eth3d_fusion_support(data_root: Path, work_dir=None, support_root=None) -> None:
    """Require full GT-depth support, not merely an occlusion PNG."""
    from depth_anything_3.bench.datasets.eth3d import ETH3D
    from eth3d_support import FullDepthSupport
    from PIL import Image

    support_root = Path(support_root) if support_root else data_root.parent / 'eth3d_recon_support_v2'
    support = getattr(ETH3D, '_full_depth_support', None)
    if support is None or support.root.resolve() != support_root.resolve():
        support = FullDepthSupport(support_root)
    if not getattr(support, '_preflight_complete', False):
        dataset = ETH3D()
        configure_benchmark_dataset(dataset, "eth3d", data_root)
        for scene in dataset.SCENES:
            for image in dataset.get_data(scene).image_files:
                name = Path(image).name
                with Image.open(image) as frame:
                    support.load(scene, name, (frame.height, frame.width))
        support._preflight_complete = True
    support.install(ETH3D)
    if work_dir is not None:
        support.bind_work_dir(work_dir)


def _as_depth(array: torch.Tensor) -> np.ndarray:
    array = array[0]
    if array.ndim == 4 and array.shape[-1] == 1:
        array = array[..., 0]
    return array.float().cpu().numpy()


class VGGTBenchmarkAPI:
    """Thin VGGT-to-DA3-BENCH output adapter; no DA3 model code is used."""

    def __init__(
        self,
        checkpoint: Path,
        device: str,
        dtype: torch.dtype,
        preprocess_workers: int = 1,
        save_workers: int = 0,
    ):
        if preprocess_workers < 1:
            raise ValueError("preprocess_workers must be positive")
        if save_workers < 0:
            raise ValueError("save_workers must be non-negative")
        self.device = torch.device(device)
        self.dtype = dtype
        self.preprocess_workers = preprocess_workers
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

        # The selected metrics use the camera and depth heads only. Loading the
        # unused point and track heads would not change these predictions.
        from vggt.models.vggt import VGGT

        self.model = VGGT(enable_point=False, enable_track=False)
        state = torch.load(checkpoint, map_location="cpu", weights_only=True)
        if isinstance(state, dict) and "model" in state:
            state = state["model"]
        missing, unexpected = self.model.load_state_dict(state, strict=False)
        if missing:
            raise RuntimeError(f"checkpoint is missing model parameters: {missing[:8]}")
        bad = [
            key
            for key in unexpected
            if not key.startswith(("point_head.", "track_head."))
        ]
        if bad:
            raise RuntimeError(f"unexpected checkpoint parameters: {bad[:8]}")

        self.model.eval().to(self.device)

    @staticmethod
    def _load_one(path: str) -> torch.Tensor:
        from vggt.utils.load_fn import load_and_preprocess_images

        return load_and_preprocess_images([path], mode="crop")[0]

    def _preprocess(self, paths: list[str]) -> torch.Tensor:
        from vggt.utils.load_fn import load_and_preprocess_images

        if self._preprocess_pool is None or len(paths) == 1:
            return load_and_preprocess_images(paths, mode="crop")
        images = list(self._preprocess_pool.map(self._load_one, paths))
        shapes = {(image.shape[1], image.shape[2]) for image in images}
        if len(shapes) > 1:
            max_height = max(shape[0] for shape in shapes)
            max_width = max(shape[1] for shape in shapes)
            images = [
                torch.nn.functional.pad(
                    image,
                    (
                        (max_width - image.shape[2]) // 2,
                        max_width - image.shape[2] - (max_width - image.shape[2]) // 2,
                        (max_height - image.shape[1]) // 2,
                        max_height - image.shape[1] - (max_height - image.shape[1]) // 2,
                    ),
                    mode="constant",
                    value=1.0,
                )
                for image in images
            ]
        return torch.stack(images)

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
            raise NotImplementedError("this evaluator supports unposed VGGT only")
        if export_format != "mini_npz":
            raise ValueError("VGGTBenchmarkAPI only writes the required mini_npz output")
        if ref_view_strategy != "first":
            raise ValueError("VGGT uses the first input image as its reference view")

        started = time.perf_counter()
        images = self._preprocess(list(image)).to(self.device)
        preprocessed = time.perf_counter()
        with torch.inference_mode(), torch.autocast(
            device_type=self.device.type,
            dtype=self.dtype,
            enabled=self.device.type == "cuda" and self.dtype != torch.float32,
        ):
            prediction = self.model(images)
        if self.device.type == "cuda":
            torch.cuda.synchronize(self.device)
        forwarded = time.perf_counter()

        from vggt.utils.pose_enc import pose_encoding_to_extri_intri

        extri, intri = pose_encoding_to_extri_intri(
            prediction["pose_enc"].float(), image_size_hw=images.shape[-2:]
        )
        save = {
            "depth": np.round(_as_depth(prediction["depth"]), 8),
            "extrinsics": extri[0].float().cpu().numpy(),
            "intrinsics": intri[0].float().cpu().numpy(),
        }
        if prediction.get("depth_conf") is not None:
            save["conf"] = np.round(_as_depth(prediction["depth_conf"]), 2)
        decoded = time.perf_counter()

        output = Path(export_dir) / "exports" / "mini_npz" / "results.npz"
        output.parent.mkdir(parents=True, exist_ok=True)
        if self._save_pool is None:
            self._save_npz(output, save)
        else:
            self._drain_saves(block=False)
            future = self._save_pool.submit(self._save_npz, output, save)
            self._pending_saves.append(future)
        enqueued = time.perf_counter()
        print(
            "[inference-timing] "
            f"preprocess={preprocessed - started:.3f}s "
            f"forward={forwarded - preprocessed:.3f}s "
            f"decode={decoded - forwarded:.3f}s enqueue={enqueued - decoded:.3f}s "
            f"total={enqueued - started:.3f}s"
        )


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--dataset",
        choices=("hiroom", "eth3d", "dtu64", "dtu", "7scenes", "scannetpp"),
        required=True,
    )
    parser.add_argument("--mode", choices=("pose", "recon_unposed"), required=True)
    parser.add_argument(
        "--checkpoint", type=Path, default=ROOT / "checkpoints" / "VGGT-1B.pt"
    )
    parser.add_argument(
        "--data-root", type=Path, default=ROOT / "data" / "benchmarks"
    )
    parser.add_argument(
        "--work-dir", type=Path, default=ROOT / "results" / "baseline"
    )
    parser.add_argument("--eth3d-support-root", type=Path,
                        help="full-depth support directory prepared by eth3d_support.py")
    parser.add_argument("--max-frames", type=int, default=100)
    parser.add_argument(
        "--dtu-reference",
        type=int,
        default=33,
        choices=range(49),
        help="DTU view used as VGGT's first/reference frame",
    )
    parser.add_argument("--scene", action="append", default=None)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument(
        "--dtype", choices=("bfloat16", "float16", "float32"), default="bfloat16"
    )
    parser.add_argument(
        "--num-fusion-workers",
        type=int,
        default=1,
        help="parallel non-DTU TSDF fusion workers; DTU remains sequential",
    )
    parser.add_argument(
        "--num-metric-workers",
        type=int,
        default=1,
        help="SciPy KD-tree query workers for reconstruction metrics",
    )
    parser.add_argument("--preprocess-workers", type=int, default=1)
    parser.add_argument("--save-workers", type=int, default=0)
    parser.add_argument("--eval-only", action="store_true")
    parser.add_argument("--infer-only", action="store_true")
    parser.add_argument("--print-only", action="store_true")
    return parser.parse_args(argv)


def run(args: argparse.Namespace, api: VGGTBenchmarkAPI | None = None) -> None:
    if args.infer_only and args.eval_only:
        raise ValueError("--infer-only and --eval-only are mutually exclusive")
    if args.dataset == "dtu64" and args.mode != "pose":
        raise ValueError("DTU-64 supports pose evaluation only")
    if args.dataset == "dtu" and args.mode != "recon_unposed":
        raise ValueError("this benchmark uses DTU-49 for unposed reconstruction")
    if args.num_metric_workers < 1:
        raise ValueError("--num-metric-workers must be positive")
    os.environ["DA3_BENCH_KDTREE_WORKERS"] = str(args.num_metric_workers)

    if str(args.device).startswith("cuda") and torch.cuda.is_available():
        torch.cuda.set_device(args.device)
    torch.manual_seed(0)
    np.random.seed(0)
    torch.backends.cudnn.benchmark = False
    _configure_dataset_paths(args.data_root.resolve())

    if args.dataset == "eth3d" and args.mode == "recon_unposed":
        _validate_eth3d_fusion_support(args.data_root.resolve(), args.work_dir,
                                      getattr(args, "eth3d_support_root", None))

    if args.dataset == "dtu" and args.dtu_reference != 33:
        from depth_anything_3.bench.datasets.dtu import DTU

        original_get_data = DTU.get_data

        def get_data_with_reference(self, scene):
            data = original_get_data(self, scene)
            reference = next(
                i
                for i, path in enumerate(data.image_files)
                if int(Path(path).stem.split("_")[1]) - 1 == args.dtu_reference
            )
            order = [reference] + [i for i in range(len(data.image_files)) if i != reference]
            data.image_files = [data.image_files[i] for i in order]
            data.extrinsics = data.extrinsics[order]
            data.intrinsics = data.intrinsics[order]
            data.aux.mask_files = [data.aux.mask_files[i] for i in order]
            return data

        DTU.get_data = get_data_with_reference

    # Import after configuring constants: dataset modules bind these paths at
    # import time, and HiRoom also reads its scene list at import time.
    from depth_anything_3.bench.evaluator import Evaluator

    evaluator = Evaluator(
        work_dir=str(args.work_dir),
        datas=[args.dataset],
        modes=[args.mode],
        scenes=args.scene,
        max_frames=args.max_frames,
        num_fusion_workers=args.num_fusion_workers,
        ref_view_strategy="first",
    )
    configure_benchmark_dataset(evaluator.datasets[args.dataset], args.dataset, args.data_root.resolve())
    selected_scenes = evaluator._get_scenes(evaluator.datasets[args.dataset])
    if not selected_scenes or (args.scene and set(args.scene) - set(selected_scenes)):
        raise ValueError(f"unknown or empty scene selection: {args.scene}")
    if args.print_only:
        evaluator.print_metrics()
        return
    if args.eval_only:
        evaluator.print_metrics(evaluator.eval())
        return

    if not args.checkpoint.is_file():
        raise FileNotFoundError(args.checkpoint)
    owned_api = api is None
    if owned_api:
        dtype = getattr(torch, args.dtype)
        api = VGGTBenchmarkAPI(
            args.checkpoint,
            args.device,
            dtype,
            preprocess_workers=args.preprocess_workers,
            save_workers=args.save_workers,
        )
    evaluator.infer(api)
    api.flush()
    if owned_api:
        api.close()
    if args.infer_only:
        return
    evaluator.print_metrics(evaluator.eval())


def main(argv: list[str] | None = None, api: VGGTBenchmarkAPI | None = None) -> None:
    run(parse_args(argv), api=api)


if __name__ == "__main__":
    main()
