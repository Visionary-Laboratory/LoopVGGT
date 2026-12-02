#!/usr/bin/env python3
"""Validate benchmark metric schemas, aggregates and fixed frame protocols.

This module uses only the Python standard library. Scene subsets are explicitly
smoke tests; their metrics are checked separately from full benchmark results.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import statistics
import sys
from pathlib import Path
from typing import Any


HIROOM = (
    "20241230/828738/cam_sampled_08",
    "20241230/828744/cam_sampled_04",
    "20241230/828745/cam_sampled_05",
    "20241230/828749/cam_sampled_12",
    "20241230/828750/cam_sampled_08",
    "20241230/828757/cam_sampled_06",
    "20241230/828760/cam_sampled_04",
    "20241230/828761/cam_sampled_11",
    "20241230/828763/cam_sampled_12",
    "20241230/828766/cam_sampled_10",
    "20241230/828769/cam_sampled_11",
    "20241230/828770/cam_sampled_06",
    "20241230/828774/cam_sampled_23",
    "20241230/828777/cam_sampled_10",
    "20241230/828782/cam_sampled_09",
    "20241230/828784/cam_sampled_03",
    "20241230/828785/cam_sampled_12",
    "20241230/828786/cam_sampled_10",
    "20241230/828788/cam_sampled_13",
    "20241230/828790/cam_sampled_04",
    "20241230/828791/cam_sampled_12",
    "20241230/828792/cam_sampled_10",
    "20241230/828794/cam_sampled_10",
    "20241230/828805/cam_sampled_06",
    "20241230/828811/cam_sampled_02",
    "20241230/828812/cam_sampled_10",
    "20241230/828815/cam_sampled_04",
    "20241230/828816/cam_sampled_14",
    "20241230/828824/cam_sampled_08",
    "20241230/828825/cam_sampled_07",
)
ETH3D = (
    "courtyard", "electro", "kicker", "pipes", "relief", "delivery_area",
    "facade", "office", "playground", "relief_2", "terrains",
)
DTU64 = (
    "scan105", "scan114", "scan118", "scan122", "scan24", "scan37",
    "scan40", "scan55", "scan63", "scan65", "scan69", "scan83", "scan97",
)
DTU49 = (
    "scan1", "scan4", "scan9", "scan10", "scan11", "scan12", "scan13",
    "scan15", "scan23", "scan24", "scan29", "scan32", "scan33", "scan34",
    "scan48", "scan49", "scan62", "scan75", "scan77", "scan110",
    "scan114", "scan118",
)
SEVEN_SCENES = ("chess", "fire", "heads", "office", "pumpkin", "redkitchen", "stairs")
SCANNETPP = (
    "09c1414f1b", "1ada7a0617", "40aec5fffa", "3e8bba0176", "acd95847c5",
    "578511c8a9", "5f99900f09", "c4c04e6d6c", "f3d64c30f8", "7bc286c1b6",
    "c5439f4607", "286b55a2bf", "fb5a96b1a2", "7831862f02", "38d58a7a31",
    "bde1e479ad", "9071e139d9", "21d970d8de", "bcd2436daf", "cc5237fd77",
)
NRGBD = (
    "breakfast_room", "complete_kitchen", "green_room", "grey_white_room",
    "kitchen", "morning_apartment", "staircase", "thin_geometry", "whiteroom",
)
DYCHECK = (
    "apple", "backpack", "block", "creeper", "handwavy", "haru-sit",
    "mochi-high-five", "paper-windmill", "pillow", "space-out", "spin",
    "sriracha-tree", "teddy", "wheel",
)
SINTEL = (
    "alley_2", "ambush_4", "ambush_5", "ambush_6", "cave_2", "cave_4",
    "market_2", "market_5", "market_6", "shaman_3", "sleeping_1",
    "sleeping_2", "temple_2", "temple_3",
)
TUM_DYNAMIC = (
    "rgbd_dataset_freiburg3_sitting_static",
    "rgbd_dataset_freiburg3_sitting_xyz",
    "rgbd_dataset_freiburg3_sitting_halfsphere",
    "rgbd_dataset_freiburg3_sitting_rpy",
    "rgbd_dataset_freiburg3_walking_static",
    "rgbd_dataset_freiburg3_walking_xyz",
    "rgbd_dataset_freiburg3_walking_halfsphere",
    "rgbd_dataset_freiburg3_walking_rpy",
)

POSE_FIELDS = ("auc03", "auc05", "auc15", "auc30")
RECON_FIELDS = ("acc", "comp", "overall", "precision", "recall", "fscore")
DTU_RECON_FIELDS = ("acc", "comp", "overall")
DEPTH_FIELDS = ("abs_rel", "delta_1.25", "scale", "shift", "valid_pixels")
BOTH_FIELDS = POSE_FIELDS + DEPTH_FIELDS

DA3_TASKS: dict[str, tuple[tuple[str, tuple[str, ...], tuple[str, ...]], ...]] = {
    "da3-hiroom": (
        ("metric_results/hiroom_pose.json", HIROOM, POSE_FIELDS),
        ("metric_results/hiroom_recon_unposed.json", HIROOM, RECON_FIELDS),
    ),
    "da3-eth3d": (
        ("metric_results/eth3d_pose.json", ETH3D, POSE_FIELDS),
        ("metric_results/eth3d_recon_unposed.json", ETH3D, RECON_FIELDS),
    ),
    "da3-dtu64": (("metric_results/dtu64_pose.json", DTU64, POSE_FIELDS),),
    "da3-dtu49": (("metric_results/dtu_recon_unposed.json", DTU49, DTU_RECON_FIELDS),),
    "da3-7scenes": (
        ("metric_results/7scenes_pose.json", SEVEN_SCENES, POSE_FIELDS),
        ("metric_results/7scenes_recon_unposed.json", SEVEN_SCENES, RECON_FIELDS),
    ),
    "da3-scannetpp": (
        ("metric_results/scannetpp_pose.json", SCANNETPP, POSE_FIELDS),
        ("metric_results/scannetpp_recon_unposed.json", SCANNETPP, RECON_FIELDS),
    ),
}

OMEGA_TASKS: dict[str, dict[str, Any]] = {
    "omega-7scenes": {
        "scenes": SEVEN_SCENES,
        "metrics": "both",
        "sampling": "pi3_random_order",
        "sample_digest": "05b115bd1f639dbabacb4afa814a6991ea2151da82d3490dc79ce4279c6aaec5",
    },
    "omega-7scenes-depth": {
        "scenes": SEVEN_SCENES,
        "metrics": "depth",
        "sampling": "pi3_random_order",
        "sample_digest": "05b115bd1f639dbabacb4afa814a6991ea2151da82d3490dc79ce4279c6aaec5",
    },
    "omega-nrgbd": {
        "scenes": NRGBD,
        "metrics": "both",
        "sampling": "pi3_random_order",
        "sample_digest": "14ca00563b9d46148ab51760ae7361a8c38cb5481f2586c1d1cd458b3362deb4",
    },
    "omega-eth3d-legacy-depth": {
        "scenes": ETH3D,
        "metrics": "depth",
        "sampling": "legacy_sorted",
        "sample_digest": "7b21844b5d12dcde4c76a6231b78bdea7d4be6dc775c005c995e49e5099ddef2",
    },
    "omega-eth3d": {
        "scenes": ETH3D,
        "metrics": "both",
        "sampling": "pi3_random_order",
        "sample_digest": "2fdea0daff539c4cf452b1298ba0046fed7023f532c8a2b420cf46d3852f3de3",
    },
    "omega-dycheck": {
        "scenes": DYCHECK,
        "metrics": "both",
        "sampling": "pi3_random_order",
        "sample_digest": "d11dddf4bc15b9c86778fb988a630137d269e2bfa455b6db57bbdf3f34612bde",
    },
    "omega-sintel": {
        "scenes": SINTEL,
        "metrics": "both",
        "sampling": "pi3_random_order",
        "sample_digest": "2c15546bd14fc5772dbae8cef37ca68a5c1647c1002145d94990cb88f795a40b",
    },
    "omega-tum-dynamic": {
        "scenes": TUM_DYNAMIC,
        "metrics": "both",
        "sampling": "pi3_random_order",
        "sample_digest": "674cab79f0a4aa3e5ba606ef2b1f43f93d1e7482ce4b6a5d5246cb0bddb3cdfe",
    },
}
TASKS = tuple(DA3_TASKS) + tuple(OMEGA_TASKS)


class ValidationError(ValueError):
    """A result exists but does not satisfy the benchmark protocol."""


def _object_without_duplicates(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    result: dict[str, Any] = {}
    for key, value in pairs:
        if key in result:
            raise ValidationError(f"duplicate JSON key: {key!r}")
        result[key] = value
    return result


def load_json(path: Path) -> Any:
    try:
        with path.open("r", encoding="utf-8") as handle:
            return json.load(handle, object_pairs_hook=_object_without_duplicates)
    except (OSError, UnicodeError, json.JSONDecodeError) as error:
        raise ValidationError(f"cannot read valid JSON {path}: {error}") from error


def require_exact_keys(value: Any, expected: set[str], where: str) -> dict[str, Any]:
    if not isinstance(value, dict):
        raise ValidationError(f"{where}: expected object, got {type(value).__name__}")
    actual = set(value)
    if actual != expected:
        missing = sorted(expected - actual)
        extra = sorted(actual - expected)
        raise ValidationError(f"{where}: missing keys={missing}, extra keys={extra}")
    return value


def finite_number(value: Any, where: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValidationError(f"{where}: expected number, got {value!r}")
    number = float(value)
    if not math.isfinite(number):
        raise ValidationError(f"{where}: non-finite value {value!r}")
    return number


def validate_metric_value(field: str, value: Any, where: str) -> float:
    number = finite_number(value, where)
    if field in {*POSE_FIELDS, "precision", "recall", "fscore", "delta_1.25"}:
        if not 0.0 <= number <= 1.0:
            raise ValidationError(f"{where}: expected value in [0,1], got {number}")
    elif field in {"acc", "comp", "overall", "abs_rel"} and number < 0.0:
        raise ValidationError(f"{where}: expected non-negative value, got {number}")
    elif field == "valid_pixels":
        if number <= 0.0 or not number.is_integer():
            raise ValidationError(f"{where}: expected a positive integer, got {number}")
    return number


def close(actual: float, expected: float, where: str) -> None:
    if not math.isclose(actual, expected, rel_tol=1e-9, abs_tol=1e-12):
        raise ValidationError(f"{where}: aggregate mismatch, got {actual}, expected {expected}")


def validate_da3_file(
    path: Path,
    scenes: tuple[str, ...],
    fields: tuple[str, ...],
) -> int:
    data = require_exact_keys(load_json(path), set(scenes) | {"mean"}, str(path))
    rows: dict[str, dict[str, float]] = {}
    for scene in (*scenes, "mean"):
        row = require_exact_keys(data[scene], set(fields), f"{path}:{scene}")
        rows[scene] = {
            field: validate_metric_value(field, row[field], f"{path}:{scene}:{field}")
            for field in fields
        }
    for field in fields:
        expected = statistics.fmean(rows[scene][field] for scene in scenes)
        close(rows["mean"][field], expected, f"{path}:mean:{field}")
    return len(scenes)


def normalized_samples_digest(
    samples: dict[str, Any], path: Path, data_root: Path | None = None,
) -> str:
    normalized: dict[str, list[str]] = {}
    for scene, values in samples.items():
        if not isinstance(values, list) or len(values) != 10:
            raise ValidationError(f"{path}:{scene}: expected exactly 10 sampled frames")
        if any(not isinstance(value, str) or not value for value in values):
            raise ValidationError(f"{path}:{scene}: sampled frame paths must be non-empty strings")
        if len(set(values)) != 10:
            raise ValidationError(f"{path}:{scene}: sampled frame paths are not unique")
        relative_paths = []
        for value in values:
            frame = Path(value)
            if frame.is_absolute():
                if data_root is None:
                    raise ValidationError(f"{path}: --data-root is required for absolute sampled paths")
                try:
                    frame = frame.relative_to(data_root.resolve())
                except ValueError as error:
                    raise ValidationError(f"{path}: sampled frame outside data root: {value}") from error
            if ".." in frame.parts:
                raise ValidationError(f"{path}: sampled frame escapes data root: {value}")
            relative_paths.append(frame.as_posix())
        normalized[scene] = relative_paths
    payload = json.dumps(normalized, sort_keys=True, separators=(",", ":")).encode()
    return hashlib.sha256(payload).hexdigest()


def validate_omega(
    work: Path, task: str, spec: dict[str, Any],
    scene_subset: tuple[str, ...] | None = None, data_root: Path | None = None,
) -> dict[str, int]:
    scenes = scene_subset or tuple(spec["scenes"])
    metrics = str(spec["metrics"])
    suffix = "_depth" if metrics == "depth" else ""
    summary_path = work / f"metrics_summary{suffix}.json"
    per_scene_path = work / f"metrics_per_scene{suffix}.json"
    samples_path = work / "samples.json"
    metric_fields = DEPTH_FIELDS if metrics == "depth" else BOTH_FIELDS
    summary_fields = (
        ("abs_rel", "delta_1.25", "frames_per_scene", "metrics", "sampling", "scenes", "seed", "valid_pixels")
        if metrics == "depth"
        else ("abs_rel", *POSE_FIELDS, "delta_1.25", "frames_per_scene", "metrics", "sampling", "scenes", "seed", "valid_pixels")
    )

    per_scene = require_exact_keys(load_json(per_scene_path), set(scenes), str(per_scene_path))
    rows: dict[str, dict[str, float]] = {}
    for scene in scenes:
        row = require_exact_keys(per_scene[scene], set(metric_fields), f"{per_scene_path}:{scene}")
        rows[scene] = {
            field: validate_metric_value(field, row[field], f"{per_scene_path}:{scene}:{field}")
            for field in metric_fields
        }

    samples = require_exact_keys(load_json(samples_path), set(scenes), str(samples_path))
    digest = normalized_samples_digest(samples, samples_path, data_root)
    if scene_subset is None and digest != spec["sample_digest"]:
        raise ValidationError(
            f"{samples_path}: sampled-frame protocol digest {digest} != {spec['sample_digest']}"
        )

    summary = require_exact_keys(load_json(summary_path), set(summary_fields), str(summary_path))
    if summary["metrics"] != metrics:
        raise ValidationError(f"{summary_path}: metrics={summary['metrics']!r}, expected {metrics!r}")
    if summary["sampling"] != spec["sampling"]:
        raise ValidationError(
            f"{summary_path}: sampling={summary['sampling']!r}, expected {spec['sampling']!r}"
        )
    for field, expected in (("frames_per_scene", 10), ("seed", 42), ("scenes", len(scenes))):
        value = finite_number(summary[field], f"{summary_path}:{field}")
        if not value.is_integer() or int(value) != expected:
            raise ValidationError(f"{summary_path}:{field}: got {value}, expected {expected}")

    total_pixels = sum(int(rows[scene]["valid_pixels"]) for scene in scenes)
    summary_pixels = validate_metric_value("valid_pixels", summary["valid_pixels"], f"{summary_path}:valid_pixels")
    close(summary_pixels, float(total_pixels), f"{summary_path}:valid_pixels")
    for field in ("abs_rel", "delta_1.25"):
        actual = validate_metric_value(field, summary[field], f"{summary_path}:{field}")
        expected = sum(rows[scene][field] * rows[scene]["valid_pixels"] for scene in scenes) / total_pixels
        close(actual, expected, f"{summary_path}:{field}")
    if metrics == "both":
        for field in POSE_FIELDS:
            actual = validate_metric_value(field, summary[field], f"{summary_path}:{field}")
            expected = statistics.fmean(rows[scene][field] for scene in scenes)
            close(actual, expected, f"{summary_path}:{field}")
    return {str(per_scene_path.relative_to(work)): len(scenes)}


def required_files(task: str) -> tuple[str, ...]:
    if task in DA3_TASKS:
        return tuple(relative for relative, _scenes, _fields in DA3_TASKS[task])
    metrics = OMEGA_TASKS[task]["metrics"]
    suffix = "_depth" if metrics == "depth" else ""
    return (f"metrics_summary{suffix}.json", f"metrics_per_scene{suffix}.json", "samples.json")


def validate_task(
    work: Path, task: str, scenes: list[str] | tuple[str, ...] | None = None,
    data_root: Path | None = None,
) -> dict[str, int]:
    if task not in TASKS:
        raise ValidationError(f"unknown benchmark task: {task}")
    if not work.is_dir():
        raise ValidationError(f"missing task directory: {work}")
    expected_scenes = DA3_TASKS[task][0][1] if task in DA3_TASKS else OMEGA_TASKS[task]["scenes"]
    subset = tuple(scenes) if scenes else None
    if subset and (len(set(subset)) != len(subset) or not set(subset) <= set(expected_scenes)):
        raise ValidationError(f"{task}: invalid or duplicate scene subset: {subset}")
    counts: dict[str, int] = {}
    if task in DA3_TASKS:
        for relative, full_scenes, fields in DA3_TASKS[task]:
            counts[relative] = validate_da3_file(work / relative, subset or full_scenes, fields)
    else:
        counts.update(validate_omega(work, task, OMEGA_TASKS[task], subset, data_root))
    return counts


def file_fingerprint(path: Path) -> dict[str, Any]:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return {"bytes": path.stat().st_size, "sha256": digest.hexdigest()}



def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--task", required=True, choices=TASKS)
    parser.add_argument("--work-dir", required=True, type=Path)
    parser.add_argument("--data-root", type=Path)
    parser.add_argument("--scene", action="append")
    args = parser.parse_args()
    try:
        counts = validate_task(args.work_dir.resolve(), args.task, args.scene, args.data_root)
    except ValidationError as error:
        print(f"validation failed: {error}", file=sys.stderr)
        return 1
    print(json.dumps({"task": args.task, "scene_counts": counts, "smoke_only": bool(args.scene)}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
