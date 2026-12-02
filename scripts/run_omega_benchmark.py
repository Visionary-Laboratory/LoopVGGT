"""Shared pose/depth evaluation for the fixed 10-frame benchmark protocol.

The paper states that ten frames are randomly sampled per scene but does not
publish the sampled frame IDs.  The default follows Pi3's released evaluator:
one seeded NumPy RNG is advanced across scenes and sampled IDs keep their random
order.  Every selected path is persisted so a run can be resumed exactly.
"""

from __future__ import annotations

import argparse
import json
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Callable

import cv2
import numpy as np
import torch
from PIL import Image
from scipy.spatial.transform import Rotation


ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
DA3_SRC = ROOT / "third_party" / "depth-anything-3" / "src"
if str(DA3_SRC) not in sys.path:
    sys.path.insert(0, str(DA3_SRC))

from run_benchmark import (
    VGGTBenchmarkAPI, _configure_dataset_paths,
    benchmark_metadata, configure_benchmark_dataset,
)


SINTEL_SCENES = (
    "alley_2", "ambush_4", "ambush_5", "ambush_6", "cave_2", "cave_4",
    "market_2", "market_5", "market_6", "shaman_3", "sleeping_1",
    "sleeping_2", "temple_2", "temple_3",
)
TUM_SCENES = (
    "rgbd_dataset_freiburg3_sitting_static",
    "rgbd_dataset_freiburg3_sitting_xyz",
    "rgbd_dataset_freiburg3_sitting_halfsphere",
    "rgbd_dataset_freiburg3_sitting_rpy",
    "rgbd_dataset_freiburg3_walking_static",
    "rgbd_dataset_freiburg3_walking_xyz",
    "rgbd_dataset_freiburg3_walking_halfsphere",
    "rgbd_dataset_freiburg3_walking_rpy",
)


@dataclass
class Scene:
    name: str
    images: list[Path]
    extrinsics: np.ndarray
    depths: list[Callable[[], np.ndarray] | None]
    max_depth: float | None = None
    post_clip_max: float | None = None


def _read_json(path: Path):
    with path.open() as f:
        return json.load(f)


def _write_json(path: Path, value) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w") as f:
        json.dump(value, f, indent=2, sort_keys=True)


def _safe_name(name: str) -> str:
    return name.replace("/", "__")


def _sample(
    scene: Scene,
    count: int,
    rng: np.random.RandomState,
    sampling: str,
    seed: int,
) -> Scene:
    if len(scene.images) < count:
        raise ValueError(f"{scene.name}: only {len(scene.images)} frames, need {count}")
    if sampling == "pi3_random_order":
        # Pi3's released sampling.py uses np.random.choice once per scene and
        # preserves the sampled order.  This matters for VGGT because the first
        # input view is the reference frame.
        ids = rng.choice(len(scene.images), count, replace=False).tolist()
    elif sampling == "legacy_sorted":
        # Compatibility with results produced before the protocol audit.
        import random

        ids = list(range(len(scene.images)))
        random.Random(seed).shuffle(ids)
        ids = sorted(ids[:count])
    else:
        raise ValueError(sampling)
    return Scene(
        scene.name,
        [scene.images[i] for i in ids],
        scene.extrinsics[ids],
        [scene.depths[i] for i in ids],
        scene.max_depth,
        scene.post_clip_max,
    )


def _static_scenes(dataset: str, data_root: Path) -> list[Scene]:
    _configure_dataset_paths(data_root)
    if dataset == "7scenes":
        from depth_anything_3.bench.datasets.sevenscenes import SevenScenes

        source = SevenScenes()
        max_depth = 10.0
    else:
        from depth_anything_3.bench.datasets.eth3d import ETH3D

        source = ETH3D()
        max_depth = 80.0

    configure_benchmark_dataset(source, dataset, data_root)
    scenes = []
    for name in source.SCENES:
        data = source.get_data(name)
        if dataset == "7scenes":
            readers = [
                (lambda p=Path(p): _read_depth_png_mm(p, invalid=65535))
                for p in data.aux.gt_depth_files
            ]
        else:
            readers = []
            for image, h, w in zip(
                data.image_files, data.aux.heights, data.aux.widths
            ):
                depth = (
                    data_root / "eth3d" / name / "ground_truth_depth"
                    / Path(image).relative_to(data_root / "eth3d" / name / "images")
                )
                readers.append(
                    lambda p=depth, hh=int(h), ww=int(w): _read_raw_float(p, hh, ww)
                )
        scenes.append(
            Scene(
                name,
                [Path(p) for p in data.image_files],
                np.asarray(data.extrinsics, dtype=np.float32),
                readers,
                max_depth=max_depth,
            )
        )
    return scenes


def _read_depth_png_mm(path: Path, invalid: int | None = None) -> np.ndarray:
    depth = np.asarray(Image.open(path))
    if invalid is not None:
        depth = np.where(depth == invalid, 0, depth)
    return np.nan_to_num(depth.astype(np.float32), nan=0.0) / 1000.0


def _read_raw_float(path: Path, height: int, width: int) -> np.ndarray:
    depth = np.fromfile(path, dtype=np.float32).reshape(height, width)
    return np.where(np.isfinite(depth), depth, 0).astype(np.float32)


def _nrgbd_scenes(data_root: Path) -> list[Scene]:
    root = data_root / "nrgbd"
    scenes = []
    subset = benchmark_metadata()["input_frames"]["nrgbd"]
    for name, selected_names in subset.items():
        folder = root / name
        images = sorted(
            (folder / "images").glob("img*.png"),
            key=lambda p: int(p.stem[3:]),
        )
        depths = sorted(
            (folder / "depth").glob("depth*.png"),
            key=lambda p: int(p.stem[5:]),
        )
        lines = [
            line.split()
            for line in (folder / "poses.txt").read_text().splitlines()
            if line.strip()
        ]
        poses = np.asarray(lines, dtype=np.float32).reshape(-1, 4, 4)
        poses[:, :, 1:3] *= -1.0  # OpenGL camera convention -> OpenCV.
        extrinsics = np.linalg.inv(poses).astype(np.float32)
        if not (len(images) == len(depths) == len(extrinsics)):
            raise ValueError(f"{folder.name}: mismatched RGB/depth/pose counts")
        image_index = {path.name: i for i, path in enumerate(images)}
        missing = [name for name in selected_names if name not in image_index]
        if missing:
            raise FileNotFoundError(f"NRGBD/{folder.name}: missing benchmark inputs {missing}")
        indices = [image_index[name] for name in selected_names]
        images = [images[i] for i in indices]
        depths = [depths[i] for i in indices]
        extrinsics = extrinsics[indices]
        scenes.append(
            Scene(
                folder.name,
                images,
                extrinsics,
                [lambda p=p: _read_depth_png_mm(p) for p in depths],
                max_depth=10.0,
            )
        )
    return scenes


TAG_FLOAT = np.float32(202021.25)


def _read_sintel_depth(path: Path) -> np.ndarray:
    with path.open("rb") as f:
        if np.fromfile(f, np.float32, 1)[0] != TAG_FLOAT:
            raise ValueError(f"invalid Sintel depth: {path}")
        width = int(np.fromfile(f, np.int32, 1)[0])
        height = int(np.fromfile(f, np.int32, 1)[0])
        return np.fromfile(f, np.float32).reshape(height, width)


def _read_sintel_camera(path: Path) -> np.ndarray:
    from depth_anything_3.utils.geometry import as_homogeneous

    with path.open("rb") as f:
        if np.fromfile(f, np.float32, 1)[0] != TAG_FLOAT:
            raise ValueError(f"invalid Sintel camera: {path}")
        np.fromfile(f, np.float64, 9)  # intrinsics are not needed here
        ext = np.fromfile(f, np.float64, 12).reshape(3, 4)
    return as_homogeneous(ext[None])[0].astype(np.float32)


def _sintel_scenes(data_root: Path) -> list[Scene]:
    root = data_root / "sintel" / "training"
    scenes = []
    subset = benchmark_metadata()["input_frames"]["sintel"]
    for name in SINTEL_SCENES:
        images = [root / "final" / name / frame for frame in subset[name]]
        depth_paths = [root / "depth" / name / Path(frame).with_suffix(".dpt") for frame in subset[name]]
        cameras = [root / "camdata_left" / name / Path(frame).with_suffix(".cam") for frame in subset[name]]
        for path in [*images, *depth_paths, *cameras]:
            if not path.is_file():
                raise FileNotFoundError(path)
        if not (len(images) == len(depth_paths) == len(cameras)):
            raise ValueError(f"{name}: mismatched RGB/depth/camera counts")
        scenes.append(
            Scene(
                name,
                images,
                np.stack([_read_sintel_camera(p) for p in cameras]),
                [lambda p=p: _read_sintel_depth(p) for p in depth_paths],
                max_depth=70.0,
                post_clip_max=70.0,
            )
        )
    return scenes


def _read_tum_list(path: Path) -> dict[float, list[str]]:
    rows = {}
    for line in path.read_text().splitlines():
        if not line or line.startswith("#"):
            continue
        fields = line.replace(",", " ").split()
        rows[float(fields[0])] = fields[1:]
    return rows


def _associate(first: dict, second: dict, max_difference: float) -> list[tuple[float, float]]:
    candidates = sorted(
        (abs(a - b), a, b)
        for a in first
        for b in second
        if abs(a - b) < max_difference
    )
    first_left, second_left, matches = set(first), set(second), []
    for _, a, b in candidates:
        if a in first_left and b in second_left:
            first_left.remove(a)
            second_left.remove(b)
            matches.append((a, b))
    return sorted(matches)


def _tum_scenes(data_root: Path) -> list[Scene]:
    root = data_root / "tum_dynamic"
    scenes = []
    for name in TUM_SCENES:
        folder = root / name
        rgb = _read_tum_list(folder / "rgb.txt")
        depth = _read_tum_list(folder / "depth.txt")
        pose = _read_tum_list(folder / "groundtruth.txt")
        rgb_pose = _associate(rgb, pose, 0.02)[::3][:90]
        depth_for_rgb = dict(_associate(rgb, depth, 0.02))
        images, depths, extrinsics = [], [], []
        for rgb_t, pose_t in rgb_pose:
            if rgb_t not in depth_for_rgb:
                continue
            values = np.asarray(pose[pose_t], dtype=np.float64)
            c2w = np.eye(4)
            c2w[:3, :3] = Rotation.from_quat(values[3:7]).as_matrix()
            c2w[:3, 3] = values[:3]
            images.append(folder / rgb[rgb_t][0])
            depth_path = folder / depth[depth_for_rgb[rgb_t]][0]
            depths.append(lambda p=depth_path: _read_tum_depth(p))
            extrinsics.append(np.linalg.inv(c2w).astype(np.float32))
        scenes.append(
            Scene(name, images, np.stack(extrinsics), depths, max_depth=70.0)
        )
    return scenes


def _read_tum_depth(path: Path) -> np.ndarray:
    depth = np.asarray(Image.open(path), dtype=np.float32) / 5000.0
    return np.where(depth > 0, depth, 0).astype(np.float32)


def _dycheck_scenes(data_root: Path) -> list[Scene]:
    root = data_root / "dycheck"
    scenes = []
    subset = benchmark_metadata()["input_frames"]["dycheck"]
    for name, selected_names in subset.items():
        folder = root / name
        dataset = _read_json(folder / "dataset.json")
        metadata = _read_json(folder / "metadata.json")
        factor = int(_read_json(folder / "extra.json")["factor"])
        frame_names = [
            frame for frame in dataset["ids"]
            if int(metadata[frame]["camera_id"]) == 0
        ]
        missing = [name for name in selected_names if name not in frame_names]
        if missing:
            raise FileNotFoundError(f"DyCheck/{folder.name}: missing camera-0 benchmark inputs {missing}")
        frame_names = selected_names
        images, depths, extrinsics = [], [], []
        for frame in frame_names:
            camera = _read_json(folder / "camera" / f"{frame}.json")
            rotation = np.asarray(camera["orientation"], dtype=np.float32)
            position = np.asarray(camera["position"], dtype=np.float32)
            ext = np.eye(4, dtype=np.float32)
            ext[:3, :3] = rotation
            ext[:3, 3] = -rotation @ position
            images.append(folder / "rgb" / f"{factor}x" / f"{frame}.png")
            depth_path = folder / "depth" / f"{factor}x" / f"{frame}.npy"
            depths.append(lambda p=depth_path: np.load(p).astype(np.float32).squeeze(-1))
            extrinsics.append(ext)
        scenes.append(
            Scene(folder.name, images, np.stack(extrinsics), depths, max_depth=3.0)
        )
    return scenes


def _load_scenes(dataset: str, data_root: Path) -> list[Scene]:
    if dataset in ("7scenes", "eth3d"):
        return _static_scenes(dataset, data_root)
    if dataset == "nrgbd":
        return _nrgbd_scenes(data_root)
    if dataset == "sintel":
        return _sintel_scenes(data_root)
    if dataset == "tum_dynamic":
        return _tum_scenes(data_root)
    if dataset == "dycheck":
        return _dycheck_scenes(data_root)
    raise ValueError(dataset)


def _vggt_pose_metrics(pred_se3: torch.Tensor, gt_se3: torch.Tensor) -> dict[str, float]:
    """Official VGGT relative-pose convention for world-to-camera matrices.

    DA3-BENCH's helper multiplies transforms in a different order.  VGGT-Omega
    states that it follows VGGT, so this compatibility runner mirrors VGGT's
    released ``evaluation/test_co3d.py`` instead.
    """
    from depth_anything_3.bench.utils import (
        build_pair_index, calculate_auc_np, closed_form_inverse_se3,
        rotation_angle, translation_angle,
    )

    i1, i2 = build_pair_index(len(pred_se3))
    rel_gt = gt_se3[i1].bmm(closed_form_inverse_se3(gt_se3[i2]))
    rel_pred = pred_se3[i1].bmm(closed_form_inverse_se3(pred_se3[i2]))
    rotation = rotation_angle(rel_gt[:, :3, :3], rel_pred[:, :3, :3]).cpu().numpy()
    translation = translation_angle(rel_gt[:, :3, 3], rel_pred[:, :3, 3]).cpu().numpy()
    return {
        f"auc{threshold:02d}": float(
            calculate_auc_np(rotation, translation, max_threshold=threshold)[0]
        )
        for threshold in (3, 5, 15, 30)
    }


def vggt_depth_target(gt: np.ndarray, width: int, height: int) -> np.ndarray:
    """Match the depth evaluation area to VGGT's portrait center crop."""
    resized_height = round(height * (518 / width) / 14) * 14
    if resized_height <= 518:
        return gt
    resized = cv2.resize(gt, (518, resized_height), interpolation=cv2.INTER_NEAREST)
    start = (resized_height - 518) // 2
    return resized[start : start + 518]


def _depth_metrics(
    predicted: np.ndarray,
    readers: list[Callable[[], np.ndarray] | None],
    image_paths: list[Path],
    max_depth: float | None,
    post_clip_max: float | None,
    preprocess_mode: str = "vggt_518",
    content_boxes: np.ndarray | None = None,
) -> dict[str, float]:
    pred_values, gt_values = [], []
    if content_boxes is None:
        content_boxes = np.zeros((len(predicted), 4), dtype=np.int32)
    for frame, (pred, read_gt, image_path) in enumerate(
        zip(predicted, readers, image_paths)
    ):
        if read_gt is None:
            continue
        gt = read_gt().astype(np.float32)
        with Image.open(image_path) as image:
            width, height = image.size
        if preprocess_mode == "vggt_omega_balanced":
            aspect_ratio = height / max(width, 1)
            if aspect_ratio < 0.5:
                crop_width = min(width, max(1, int(round(height / 0.5))))
                left = max((width - crop_width) // 2, 0)
                gt = gt[:, left : left + crop_width]
            elif aspect_ratio > 2.0:
                crop_height = min(height, max(1, int(round(width * 2.0))))
                top = max((height - crop_height) // 2, 0)
                gt = gt[top : top + crop_height]
            top, bottom, left, right = content_boxes[frame]
            pred = pred[top:bottom, left:right]
        elif preprocess_mode == 'da3_upper_bound_resize' or preprocess_mode.startswith("pi3_width_"):
            # Pi3 resizes every input directly to a shared aspect-ratio-preserving
            # grid, so there is no crop or padded border to remove from GT.
            pass
        elif preprocess_mode == 'mapanything_fixed_mapping':
            pass  # Native crop is inverted below, at the original GT resolution.
        elif preprocess_mode == "vggt_518":
            gt = vggt_depth_target(gt, width, height)
        else:
            raise ValueError(f"unknown preprocessing mode: {preprocess_mode}")
        resized = cv2.resize(pred, (gt.shape[1], gt.shape[0]), interpolation=cv2.INTER_CUBIC)
        valid = np.isfinite(gt) & (gt > 0)
        if preprocess_mode == 'mapanything_fixed_mapping':
            from model_adapters.benchmark_geometry import mapanything_depth_to_gt
            resized, fov = mapanything_depth_to_gt(pred, gt.shape, (height, width))
            valid &= fov
        if max_depth is not None:
            valid &= gt < max_depth
        pred_values.append(torch.from_numpy(resized[valid]))
        gt_values.append(torch.from_numpy(gt[valid]))
    if not pred_values:
        return {}
    pred = torch.cat(pred_values).cuda()
    gt = torch.cat(gt_values).cuda()

    # Pi3/CUT3R video-depth protocol: one L1 scale-and-shift fit per sequence.
    scale = torch.tensor(
        [(torch.median(gt) / torch.median(pred)).item()],
        device=pred.device,
        requires_grad=True,
    )
    shift = torch.tensor([0.0], device=pred.device, requires_grad=True)
    optimizer = torch.optim.Adam([scale, shift], lr=1e-4)
    previous = None
    for _ in range(1000):
        optimizer.zero_grad()
        loss = torch.abs(scale * pred + shift - gt).sum()
        loss.backward()
        optimizer.step()
        current = loss.detach().item()
        if previous is not None and abs(previous - current) < 1e-6:
            break
        previous = current
    aligned = scale.detach() * pred + shift.detach()
    if post_clip_max is not None:
        aligned.clamp_(max=post_clip_max)
    abs_rel = torch.mean(torch.abs(aligned - gt) / gt).item()
    aligned.clamp_(min=1e-5)
    ratio = torch.maximum(aligned / gt, gt / aligned)
    delta125 = torch.mean((ratio < 1.25).float()).item()
    return {
        "abs_rel": abs_rel,
        "delta_1.25": delta125,
        "valid_pixels": int(gt.numel()),
        "scale": float(scale.detach().item()),
        "shift": float(shift.detach().item()),
    }


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--dataset",
        choices=("7scenes", "eth3d", "nrgbd", "dycheck", "sintel", "tum_dynamic"),
        required=True,
    )
    parser.add_argument("--data-root", type=Path, default=ROOT / "data" / "benchmarks")
    parser.add_argument("--checkpoint", type=Path, default=ROOT / "checkpoints" / "VGGT-1B.pt")
    parser.add_argument("--work-dir", type=Path, required=True)
    parser.add_argument("--frames", type=int, default=10)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--sampling",
        choices=("pi3_random_order", "legacy_sorted"),
        default="pi3_random_order",
        help=(
            "10-frame sampling/order protocol; legacy_sorted reproduces the "
            "persisted ETH3D depth subset, while new experiments should use "
            "pi3_random_order"
        ),
    )
    parser.add_argument("--scene", action="append")
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--dtype", choices=("bfloat16", "float16", "float32"), default="bfloat16")
    parser.add_argument("--preprocess-workers", type=int, default=1)
    parser.add_argument("--save-workers", type=int, default=0)
    parser.add_argument("--infer-only", action="store_true")
    parser.add_argument("--eval-only", action="store_true")
    parser.add_argument(
        "--metrics",
        choices=("both", "pose", "depth"),
        default="both",
        help="metrics to evaluate; pose-only does not require GT depth maps",
    )
    return parser.parse_args(argv)


def run(args: argparse.Namespace, api: VGGTBenchmarkAPI | None = None) -> None:
    if args.frames != 10 or args.seed != 42:
        raise ValueError("the released benchmark requires --frames 10 and --seed 42")
    if args.infer_only and args.eval_only:
        raise ValueError("--infer-only and --eval-only are mutually exclusive")
    from depth_anything_3.utils.geometry import as_homogeneous

    if str(args.device).startswith("cuda") and torch.cuda.is_available():
        torch.cuda.set_device(args.device)
    torch.manual_seed(0)
    np.random.seed(0)
    rng = np.random.RandomState(args.seed)
    scenes = [
        _sample(s, args.frames, rng, args.sampling, args.seed)
        for s in _load_scenes(args.dataset, args.data_root.resolve())
    ]
    if args.scene:
        wanted = set(args.scene)
        unknown = wanted - {s.name for s in scenes}
        if unknown:
            raise ValueError(f"unknown scenes: {sorted(unknown)}")
        scenes = [s for s in scenes if s.name in wanted]
    if not scenes:
        raise ValueError("no scenes selected")

    samples = {
        scene.name: [str(path) for path in scene.images]
        for scene in scenes
    }
    samples_path = args.work_dir / "samples.json"
    if samples_path.exists() and _read_json(samples_path) != samples:
        raise RuntimeError(f"saved frame selection differs: {samples_path}")
    _write_json(samples_path, samples)

    if not args.eval_only:
        owned_api = api is None
        if owned_api:
            api = VGGTBenchmarkAPI(
                args.checkpoint,
                args.device,
                getattr(torch, args.dtype),
                preprocess_workers=args.preprocess_workers,
                save_workers=args.save_workers,
            )
        for index, scene in enumerate(scenes, 1):
            export_dir = args.work_dir / "predictions" / _safe_name(scene.name)
            result = export_dir / "exports" / "mini_npz" / "results.npz"
            if result.exists():
                print(f"[{index}/{len(scenes)}] skip {scene.name}: prediction exists")
                continue
            print(f"[{index}/{len(scenes)}] infer {scene.name}: {len(scene.images)} frames")
            api.inference(image=[str(p) for p in scene.images], export_dir=export_dir)
        api.flush()
        if owned_api:
            api.close()
    if args.infer_only:
        return

    per_scene = {}
    metric_suffix = "" if args.metrics == "both" else f"_{args.metrics}"
    per_scene_path = args.work_dir / f"metrics_per_scene{metric_suffix}.json"
    for index, scene in enumerate(scenes, 1):
        result = args.work_dir / "predictions" / _safe_name(scene.name) / "exports" / "mini_npz" / "results.npz"
        if not result.exists():
            raise FileNotFoundError(result)
        prediction = np.load(result)
        metrics = {}
        if args.metrics in ("both", "pose"):
            pose = _vggt_pose_metrics(
                torch.from_numpy(as_homogeneous(prediction["extrinsics"])),
                torch.from_numpy(as_homogeneous(scene.extrinsics)),
            )
            metrics.update(pose)
        if args.metrics in ("both", "depth"):
            preprocess_mode = (
                str(prediction["preprocess_mode"].item())
                if "preprocess_mode" in prediction
                else "vggt_518"
            )
            metrics.update(
                _depth_metrics(
                    prediction["depth"],
                    scene.depths,
                    scene.images,
                    scene.max_depth,
                    scene.post_clip_max,
                    preprocess_mode=preprocess_mode,
                    content_boxes=(
                        prediction["content_boxes"]
                        if "content_boxes" in prediction
                        else None
                    ),
                )
            )
        per_scene[scene.name] = metrics
        print(f"[{index}/{len(scenes)}] {scene.name}: {metrics}")
        _write_json(per_scene_path, per_scene)

    pose_keys = ("auc03", "auc05", "auc15", "auc30")
    summary = {}
    if args.metrics in ("both", "pose"):
        summary.update(
            {
                key: float(np.mean([value[key] for value in per_scene.values()]))
                for key in pose_keys
            }
        )
    depth_rows = [value for value in per_scene.values() if "valid_pixels" in value]
    if depth_rows:
        total = sum(value["valid_pixels"] for value in depth_rows)
        summary.update(
            {
                "abs_rel": sum(value["abs_rel"] * value["valid_pixels"] for value in depth_rows) / total,
                "delta_1.25": sum(value["delta_1.25"] * value["valid_pixels"] for value in depth_rows) / total,
                "valid_pixels": total,
            }
        )
    summary.update(
        {
            "frames_per_scene": args.frames,
            "sampling": args.sampling,
            "metrics": args.metrics,
            "seed": args.seed,
            "scenes": len(scenes),
        }
    )
    _write_json(args.work_dir / f"metrics_summary{metric_suffix}.json", summary)
    print(json.dumps(summary, indent=2, sort_keys=True))


def main(argv: list[str] | None = None, api: VGGTBenchmarkAPI | None = None) -> None:
    run(parse_args(argv), api=api)


if __name__ == "__main__":
    main()
