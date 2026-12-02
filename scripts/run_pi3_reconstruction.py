#!/usr/bin/env python3
"""Evaluate Pi3's native global point maps with DA3 reconstruction metrics.

Unlike VGGT, original Pi3 does not predict camera intrinsics. This runner
therefore never fabricates intrinsics or reprojects z-depth. It aligns Pi3's
predicted world point map to the GT camera trajectory with the same RANSAC
Umeyama Sim(3) used by DA3 unposed reconstruction, applies each dataset's GT
validity mask, and passes the resulting point cloud to the unchanged DA3
``eval3d`` metric implementation.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

import cv2
import numpy as np
from PIL import Image


SCRIPT_DIR = Path(__file__).resolve().parent
ROOT = SCRIPT_DIR.parent
DA3_SRC = ROOT / "third_party" / "depth-anything-3" / "src"
for source in (SCRIPT_DIR, ROOT, DA3_SRC):
    if str(source) not in sys.path:
        sys.path.insert(0, str(source))

import run_benchmark

EMPTY_CLOUD_EXIT = 42
NONFINITE_RECON_EXIT = 43


def check_finite_metrics(metrics: dict, scene: str) -> None:
    """Reject degenerate reconstruction, including cached partial scene metrics."""
    invalid = {key: value for key, value in metrics.items() if not np.isfinite(value)}
    if invalid:
        print(f'[invalid-reconstruction] non-finite reconstruction metric: {scene}: {invalid}', flush=True)
        raise SystemExit(NONFINITE_RECON_EXIT)


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--dataset",
        choices=("hiroom", "eth3d", "dtu", "7scenes", "scannetpp"),
        required=True,
    )
    parser.add_argument("--work-dir", type=Path, required=True)
    parser.add_argument(
        "--data-root", type=Path, default=ROOT / "data" / "benchmarks"
    )
    parser.add_argument("--eth3d-support-root", type=Path)
    parser.add_argument("--pi3-gt-sampling", action="store_true",
                        help="use the Open3D 0.16 GT face allocation from the Pi3 experiments")
    parser.add_argument("--max-frames", type=int, default=100)
    parser.add_argument("--scene", action="append")
    return parser.parse_args(argv)


def _resize_mask(mask: np.ndarray, shape: tuple[int, int]) -> np.ndarray:
    return cv2.resize(
        mask.astype(np.uint8),
        (shape[1], shape[0]),
        interpolation=cv2.INTER_NEAREST,
    ).astype(bool)


def _scene_masks(
    name: str,
    dataset,
    scene: str,
    full_data,
    image_files: list[str],
    shape: tuple[int, int],
    preprocess_mode: str = '',
) -> np.ndarray:
    indices = [full_data.image_files.index(path) for path in image_files]
    masks = []
    for path, index in zip(image_files, indices):
        if name == "hiroom":
            mask = dataset._load_gt_mask(
                full_data.aux.gt_depth_files[index],
                full_data.aux.aliasing_mask_files[index],
            )
        elif name == "eth3d":
            with Image.open(path) as image:
                width, height = image.size
            mask = dataset._load_gt_mask(
                scene, Path(path).name, (height, width)
            )
        elif name == "dtu":
            mask = dataset.load_masks([full_data.aux.mask_files[index]])[0]
        elif name in ("7scenes", "scannetpp"):
            mask = dataset._load_gt_mask(full_data.aux.gt_depth_files[index])
        else:
            raise ValueError(name)
        if mask is None:
            raise FileNotFoundError(f"missing GT validity mask for {name}/{scene}/{path}")
        if preprocess_mode == 'mapanything_fixed_mapping':
            from model_adapters.benchmark_geometry import mapanything_mask
            masks.append(mapanything_mask(mask, shape))
        else:
            masks.append(_resize_mask(mask, shape))
    return np.stack(masks)


def _write_aligned_cloud(
    name: str,
    dataset,
    scene: str,
    result_path: Path,
    gt_meta_path: Path,
    fuse_path: Path,
) -> None:
    import open3d as o3d
    from depth_anything_3.utils.constants import DTU_MAX_POINTS
    from depth_anything_3.utils.pose_align import align_poses_umeyama

    with np.load(result_path) as prediction:
        if "world_points" not in prediction:
            raise KeyError(f"{result_path} has no Pi3 world_points")
        points = prediction["world_points"].astype(np.float32, copy=False)
        pred_extrinsics = prediction["extrinsics"].astype(np.float64)
        preprocess_mode = str(prediction['preprocess_mode'].item()) if 'preprocess_mode' in prediction else ''
    with np.load(gt_meta_path, allow_pickle=True) as metadata:
        gt_extrinsics = metadata["extrinsics"].astype(np.float64)
        image_files = [str(path) for path in metadata["image_files"]]
    if len(points) != len(gt_extrinsics) or len(points) != len(pred_extrinsics):
        raise ValueError(
            f"frame-count mismatch for {name}/{scene}: "
            f"points={len(points)}, pred={len(pred_extrinsics)}, gt={len(gt_extrinsics)}"
        )

    rotation, translation, scale = align_poses_umeyama(
        gt_extrinsics,
        pred_extrinsics,
        ransac=True,
        random_state=42,
    )
    full_data = dataset.get_data(scene)
    valid = _scene_masks(
        name,
        dataset,
        scene,
        full_data,
        image_files,
        points.shape[1:3],
        preprocess_mode=preprocess_mode,
    )
    valid &= np.isfinite(points).all(axis=-1)
    points = points[valid]
    points = scale * (points @ rotation.T) + translation.reshape(1, 3)
    points = points[np.isfinite(points).all(axis=1)]
    if not len(points):
        raise ValueError(f"no valid Pi3 points for {name}/{scene}")

    if name == "dtu":
        points = dataset._cap_points(points, max_points=DTU_MAX_POINTS)
    cloud = o3d.geometry.PointCloud()
    cloud.points = o3d.utility.Vector3dVector(points.astype(np.float64, copy=False))
    voxel = float(getattr(dataset, "down_sample", 0.0))
    if voxel > 0:
        cloud = cloud.voxel_down_sample(voxel)
    fuse_path.parent.mkdir(parents=True, exist_ok=True)
    if not o3d.io.write_point_cloud(str(fuse_path), cloud):
        raise OSError(f"failed to write {fuse_path}")


def _has_complete_cloud(path: Path) -> bool:
    """Return true only for a readable, non-empty aligned point cloud."""
    import open3d as o3d

    if not path.is_file() or path.stat().st_size == 0:
        return False
    cloud = o3d.io.read_point_cloud(str(path))
    return len(cloud.points) > 0


def main(argv: list[str] | None = None) -> None:
    args = parse_args(argv)
    os.environ.setdefault("DA3_BENCH_KDTREE_WORKERS", "4")
    run_benchmark._configure_dataset_paths(args.data_root.resolve())
    if args.dataset == 'eth3d':
        run_benchmark._validate_eth3d_fusion_support(
            args.data_root.resolve(), args.work_dir, args.eth3d_support_root
        )
    from depth_anything_3.bench.evaluator import Evaluator

    evaluator = Evaluator(
        work_dir=str(args.work_dir),
        datas=[args.dataset],
        modes=["pose"],
        scenes=args.scene,
        max_frames=args.max_frames,
        ref_view_strategy="first",
    )
    dataset = evaluator.datasets[args.dataset]
    if args.pi3_gt_sampling:
        from pi3_gt_sampling import sample_gt_mesh
        dataset.sample_gt_mesh = sample_gt_mesh
    run_benchmark.configure_benchmark_dataset(dataset, args.dataset, args.data_root.resolve())
    scenes = evaluator._get_scenes(dataset)
    if not scenes or (args.scene and set(args.scene) - set(scenes)):
        raise ValueError(f"unknown or empty scene selection: {args.scene}")
    output = args.work_dir / "metric_results" / f"{args.dataset}_recon_unposed.json"
    partial = output.with_suffix(".partial.json")
    rows = {}
    if partial.is_file():
        with partial.open(encoding="utf-8") as handle:
            rows = {
                name: metrics
                for name, metrics in json.load(handle).items()
                if name in scenes
            }
    for index, scene in enumerate(scenes, 1):
        export_dir = Path(evaluator._export_dir(args.dataset, scene, posed=False))
        result_path = export_dir / "exports" / "mini_npz" / "results.npz"
        gt_meta_path = export_dir / "exports" / "gt_meta.npz"
        fuse_path = export_dir / "exports" / "fuse" / "pcd.ply"
        if scene not in rows:
            if not _has_complete_cloud(fuse_path):
                _write_aligned_cloud(
                    args.dataset, dataset, scene, result_path, gt_meta_path, fuse_path
                )
            try:
                metrics = evaluator._to_float_dict(dataset.eval3d(scene, str(fuse_path)))
            except ValueError as error:
                if 'Found array with 0 sample(s) (shape=(0, 3))' not in str(error):
                    raise
                print(f'[invalid-reconstruction] empty observed point cloud: {args.dataset}/{scene}: {error}', flush=True)
                raise SystemExit(EMPTY_CLOUD_EXIT) from error
            check_finite_metrics(metrics, f'{args.dataset}/{scene}')
            rows[scene] = metrics
            evaluator._dump_json(str(partial), rows)
        else:
            metrics = rows[scene]
            check_finite_metrics(metrics, f'{args.dataset}/{scene}')
        print(f"[{index}/{len(scenes)}] recon | {args.dataset} | {scene}: {metrics}")
    rows["mean"] = evaluator._mean_of_dicts(rows.values())
    evaluator._dump_json(str(output), rows)
    partial.unlink(missing_ok=True)
    print(f"wrote {output}")


if __name__ == "__main__":
    main()
