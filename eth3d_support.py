"""Build and validate complete, versioned ETH3D reconstruction visibility masks.

Run ``python eth3d_support.py --data-root /path/to/benchmarks`` after installing
all ETH3D GT depth maps. The input is local data; this command never downloads.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent
DEFAULT_ROOT = ROOT / "data" / "eth3d_recon_support_v2"
PROTOCOL = "eth3d-full-gt-support-v2"


def valid_depth_mask(depth, occlusion=None):
    import numpy as np

    valid = np.isfinite(depth) & (depth > 0)
    if occlusion is not None:
        if occlusion.shape != depth.shape:
            raise ValueError("ETH3D occlusion/depth shape mismatch")
        valid &= occlusion != 1  # Preserve the released evaluator's mask rule.
    return valid


class FullDepthSupport:
    def __init__(self, root=DEFAULT_ROOT):
        self.root = Path(root)
        manifest = self.root / "manifest.json"
        if not manifest.is_file():
            raise FileNotFoundError(
                f"Missing full ETH3D reconstruction support: {manifest}. "
                "Run python eth3d_support.py --data-root /path/to/benchmarks "
                "--output /path/to/support using ALL calibrated GT depth maps."
            )
        payload = manifest.read_bytes()
        self.sha256 = hashlib.sha256(payload).hexdigest()
        metadata = json.loads(payload)
        if metadata["protocol"] != PROTOCOL:
            raise ValueError("unexpected ETH3D support protocol")
        self.rows = {(r["scene"], Path(r["image"]).name): r for r in metadata["frames"]}
        if len(self.rows) != len(metadata["frames"]):
            raise ValueError("duplicate ETH3D support frame")

    def load(self, scene, image_name, shape):
        import cv2
        import numpy as np

        key = (scene, Path(image_name).name)
        if key not in self.rows:
            raise ValueError(f"incomplete ETH3D full-depth support: {scene}/{image_name}")
        row = self.rows[key]
        relative = Path(row["mask"])
        if relative.is_absolute() or ".." in relative.parts:
            raise ValueError("ETH3D support masks must use safe relative paths")
        payload = (self.root / relative).read_bytes()
        if hashlib.sha256(payload).hexdigest() != row["mask_sha256"]:
            raise ValueError(f"ETH3D support checksum mismatch: {scene}/{image_name}")
        mask = cv2.imdecode(np.frombuffer(payload, np.uint8), cv2.IMREAD_GRAYSCALE)
        if (mask is None or tuple(mask.shape) != tuple(shape)
                or list(mask.shape) != row["shape"] or np.any(mask > 1)):
            raise ValueError(f"invalid ETH3D support shape/values: {scene}/{image_name}")
        return mask.astype(bool)

    def install(self, dataset_class):
        support = self

        def load(_dataset, scene, image_name, shape):
            return support.load(scene, image_name, shape)

        dataset_class._load_gt_mask = load
        dataset_class.reconstruction_support_sha256 = self.sha256
        dataset_class._full_depth_support = self

    def bind_work_dir(self, directory):
        """Never resume fused clouds/metrics made with a different support set."""
        directory = Path(directory)
        marker = directory / "eth3d_support.json"
        identity = dict(protocol=PROTOCOL, sha256=self.sha256)
        if marker.exists():
            if json.loads(marker.read_text()) != identity:
                raise ValueError(f"ETH3D support changed; use a new work-dir: {directory}")
            return
        old_metrics = directory / "metric_results"
        if (any(old_metrics.glob("eth3d_recon_unposed*.json"))
                or any(directory.glob("**/fuse/*.ply"))):
            raise ValueError(f"Unversioned ETH3D reconstruction; use a new work-dir: {directory}")
        directory.mkdir(parents=True, exist_ok=True)
        marker.write_text(json.dumps(identity, indent=2) + "\n")


def prepare(data_root: Path, output: Path) -> FullDepthSupport:
    """Generate the exact full-depth mask rule for all 377 benchmark views."""
    import cv2
    import numpy as np
    from PIL import Image

    metadata = json.loads((ROOT / "configs" / "benchmark_frames.json").read_text())
    expected = metadata["input_frames"]["eth3d"]
    tasks = []
    for scene in metadata["scenes"]["eth3d"]:
        scene_root = data_root / "eth3d" / scene
        calibration = scene_root / "dslr_calibration_jpg" / "images.txt"
        # Match DA3's parser and known-view exclusion before checking coverage.
        calibrated = []
        for index, line in enumerate(calibration.read_text().splitlines()[4:]):
            fields = line.split()
            if index % 2 or len(fields) < 10 or line.lstrip().startswith("#"):
                continue
            name = fields[9]
            if not any(name.endswith(suffix) for suffix in metadata["eth3d_filter_suffixes"].get(scene, [])):
                calibrated.append(name)
        if calibrated != expected[scene]:
            raise ValueError(f"{scene}: calibrated frame list differs from the benchmark protocol")
        optional = metadata["eth3d_optional_occlusion"][scene]
        for name in calibrated:
            image = scene_root / "images" / name
            depth = scene_root / "ground_truth_depth" / name
            occlusion = scene_root / "masks_for_images" / Path(name).with_suffix(".png")
            if not image.is_file() or not depth.is_file():
                raise FileNotFoundError(f"ETH3D full support requires RGB and GT depth: {scene}/{name}")
            if not occlusion.is_file() and name not in optional:
                raise FileNotFoundError(occlusion)
            tasks.append((scene, name, image, depth, occlusion))

    rows = []
    for index, (scene, name, image, depth, occlusion) in enumerate(tasks, 1):
        with Image.open(image) as frame:
            shape = (frame.height, frame.width)
        if depth.stat().st_size != shape[0] * shape[1] * 4:
            raise ValueError(f"wrong float32 ETH3D depth size: {depth}")
        values = np.fromfile(depth, dtype=np.float32).reshape(shape)
        mask = cv2.imread(str(occlusion), cv2.IMREAD_GRAYSCALE) if occlusion.is_file() else None
        if occlusion.is_file() and mask is None:
            raise ValueError(f"unreadable ETH3D occlusion mask: {occlusion}")
        valid = valid_depth_mask(values, mask)
        relative = Path("valid") / scene / Path(name).with_suffix(".png")
        destination = output / relative
        destination.parent.mkdir(parents=True, exist_ok=True)
        ok, encoded = cv2.imencode(".png", valid.astype(np.uint8))
        if not ok:
            raise RuntimeError(f"cannot encode ETH3D support: {scene}/{name}")
        payload = encoded.tobytes()
        temporary = destination.with_suffix(".tmp")
        temporary.write_bytes(payload)
        temporary.replace(destination)
        rows.append(dict(scene=scene, image=name, mask=relative.as_posix(),
                         mask_sha256=hashlib.sha256(payload).hexdigest(), shape=list(shape)))
        print(f"support {index}/{len(tasks)}: {scene}/{name}", flush=True)
    manifest = dict(protocol=PROTOCOL,
                    rule="finite(depth) & depth>0 & released_mask!=1", frames=rows)
    temporary = output / "manifest.json.tmp"
    temporary.write_text(json.dumps(manifest, indent=2) + "\n")
    temporary.replace(output / "manifest.json")
    return FullDepthSupport(output)


def install(root=DEFAULT_ROOT):
    from depth_anything_3.bench.datasets.eth3d import ETH3D

    support = FullDepthSupport(root)
    support.install(ETH3D)
    return support


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", type=Path, default=ROOT / "data" / "benchmarks")
    parser.add_argument("--output", type=Path,
                        help="default: a sibling eth3d_recon_support_v2 directory beside data-root")
    args = parser.parse_args(argv)
    data_root = args.data_root.resolve()
    output = (args.output or data_root.parent / "eth3d_recon_support_v2").resolve()
    support = prepare(data_root, output)
    print(f"prepared {len(support.rows)} full-depth masks: {support.root}")


if __name__ == "__main__":
    main()
