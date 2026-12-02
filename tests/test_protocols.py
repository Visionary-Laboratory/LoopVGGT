"""CPU protocol checks; no datasets, upstream checkouts, or weights are needed."""

import contextlib
import importlib.util
import io
import json
from pathlib import Path
import sys
import tempfile
import types
import unittest
from unittest.mock import patch

import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
HAS_OPENCV = importlib.util.find_spec("cv2") is not None


def load_local(name, relative):
    spec = importlib.util.spec_from_file_location(name, ROOT / relative)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


# The subset helper uses NumPy only. Keep the optional Torch stub scoped and
# load a private module object so later model tests receive their real imports.
with patch.dict(sys.modules, {"torch": types.ModuleType("torch")}):
    benchmark = load_local("protocol_benchmark", "scripts/run_benchmark.py")
support = load_local("protocol_support", "eth3d_support.py")


def scene_data(paths):
    count = len(paths)
    return types.SimpleNamespace(
        image_files=[str(path) for path in paths],
        extrinsics=np.arange(count * 16).reshape(count, 4, 4),
        intrinsics=np.arange(count * 9).reshape(count, 3, 3),
        aux={"per_frame_list": list(range(count)),
             "per_frame_array": np.arange(count), "constant": "unchanged"},
    )


def dataset_for(data):
    return types.SimpleNamespace(get_data=lambda scene: data)


class StaticSubsetTests(unittest.TestCase):
    def test_subset_reorders_camera_and_aux_data_without_mutating_source(self):
        names = benchmark.benchmark_metadata()["input_frames"]["scannetpp"]["09c1414f1b"]
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            image_root = root / "scannetpp/09c1414f1b/merge_dslr_iphone/images"
            data = scene_data([image_root / name for name in ["extra.jpg", *reversed(names)]])
            dataset = dataset_for(data)
            benchmark.configure_benchmark_dataset(dataset, "scannetpp", root)
            selected = dataset.get_data("09c1414f1b")
            expected = list(range(100, 0, -1))
            self.assertEqual(selected.image_files, [str(image_root / name) for name in names])
            np.testing.assert_array_equal(selected.extrinsics, data.extrinsics[expected])
            np.testing.assert_array_equal(selected.intrinsics, data.intrinsics[expected])
            self.assertEqual(selected.aux["per_frame_list"], expected)
            np.testing.assert_array_equal(selected.aux["per_frame_array"], expected)
            self.assertEqual(selected.aux["constant"], "unchanged")
            self.assertEqual(len(data.image_files), 101)
            self.assertEqual(data.aux["per_frame_list"], list(range(101)))
            missing = dataset_for(scene_data([image_root / name for name in names[:-1]]))
            benchmark.configure_benchmark_dataset(missing, "scannetpp", root)
            with self.assertRaisesRegex(FileNotFoundError, "missing benchmark input"):
                missing.get_data("09c1414f1b")

    def test_mixed_dtu64_keeps_reference_view_and_released_frame_counts(self):
        metadata = benchmark.benchmark_metadata()["input_frames"]["dtu64"]
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            for scene, count in [("scan24", 49), ("scan105", 64)]:
                with self.subTest(scene=scene):
                    names = metadata[scene]
                    self.assertEqual(len(names), count)
                    data = scene_data([root / "dtu64" / scene / "image" / name for name in names])
                    dataset = dataset_for(data)
                    benchmark.configure_benchmark_dataset(dataset, "dtu64", root)
                    selected = dataset.get_data(scene)
                    self.assertEqual(Path(selected.image_files[0]).name, names[33])
                    self.assertEqual(len(selected.image_files), count)
                    self.assertEqual(set(selected.image_files), set(data.image_files))
                    np.testing.assert_array_equal(selected.extrinsics[0], data.extrinsics[33])

    def test_incomplete_7scenes_and_dtu_are_rejected_before_sampling(self):
        for name, scene, required in [("7scenes", "chess", 1000),
                                      ("7scenes", "stairs", 500), ("dtu", "scan1", 49)]:
            with self.subTest(dataset=name, scene=scene):
                data = scene_data([Path(f"frame-{i}.png") for i in range(required - 1)])
                dataset = dataset_for(data)
                benchmark.configure_benchmark_dataset(dataset, name, ROOT)
                with self.assertRaisesRegex(ValueError, f"expected {required} benchmark frames"):
                    dataset.get_data(scene)


class ETH3DSupportTests(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)

    def test_valid_depth_and_occlusion_rule(self):
        depth = np.array([[1, 0, np.nan], [2, np.inf, 3]], dtype=np.float32)
        occlusion = np.array([[0, 0, 0], [1, 1, 255]], dtype=np.uint8)
        np.testing.assert_array_equal(support.valid_depth_mask(depth, occlusion),
                                      [[True, False, False], [False, False, True]])
        np.testing.assert_array_equal(support.valid_depth_mask(depth),
                                      [[True, False, False], [True, False, True]])
        with self.assertRaisesRegex(ValueError, "shape mismatch"):
            support.valid_depth_mask(depth, np.zeros((1, 1)))

    def make_inputs(self):
        names = ["nested/frame_a.JPG", "nested/frame_b.JPG"]
        config_root = self.root / "fixture"
        (config_root / "configs").mkdir(parents=True)
        metadata = {
            "scenes": {"eth3d": ["scene"]},
            "input_frames": {"eth3d": {"scene": names}},
            "eth3d_filter_suffixes": {},
            "eth3d_optional_occlusion": {"scene": [names[1]]},
        }
        (config_root / "configs/benchmark_frames.json").write_text(json.dumps(metadata))
        scene = self.root / "data/eth3d/scene"
        (scene / "dslr_calibration_jpg").mkdir(parents=True)
        calibration = "#\n" * 4
        for index, name in enumerate(names, 1):
            calibration += f"{index} 1 0 0 0 0 0 0 1 {name}\n0\n"
            image = scene / "images" / name
            image.parent.mkdir(parents=True, exist_ok=True)
            Image.new("RGB", (3, 2)).save(image)
            depth = scene / "ground_truth_depth" / name
            depth.parent.mkdir(parents=True, exist_ok=True)
            np.array([[1, 0, np.nan], [2, np.inf, 3]], dtype=np.float32).tofile(depth)
        (scene / "dslr_calibration_jpg/images.txt").write_text(calibration)
        occlusion = scene / "masks_for_images/nested/frame_a.png"
        occlusion.parent.mkdir(parents=True)
        Image.fromarray(np.array([[0, 0, 0], [1, 1, 255]], dtype=np.uint8)).save(occlusion)
        return config_root, scene, names

    @unittest.skipUnless(HAS_OPENCV, "OpenCV required for the production mask codec")
    def test_complete_support_roundtrip_shape_and_checksum(self):
        config_root, _, names = self.make_inputs()
        with patch.object(support, "ROOT", config_root), contextlib.redirect_stdout(io.StringIO()):
            prepared = support.prepare(self.root / "data", self.root / "support")
        np.testing.assert_array_equal(prepared.load("scene", names[0], (2, 3)),
                                      [[True, False, False], [False, False, True]])
        np.testing.assert_array_equal(prepared.load("scene", names[1], (2, 3)),
                                      [[True, False, False], [True, False, True]])
        self.assertNotIn(str(self.root), (prepared.root / "manifest.json").read_text())
        with self.assertRaisesRegex(ValueError, "shape/values"):
            prepared.load("scene", names[0], (3, 2))
        with self.assertRaisesRegex(ValueError, "incomplete"):
            prepared.load("scene", "absent.JPG", (2, 3))
        mask = prepared.root / prepared.rows[("scene", "frame_a.JPG")]["mask"]
        mask.write_bytes(b"corrupt")
        with self.assertRaisesRegex(ValueError, "checksum mismatch"):
            prepared.load("scene", names[0], (2, 3))

    @unittest.skipUnless(HAS_OPENCV, "OpenCV required for production support preparation")
    def test_missing_required_occlusion_or_full_depth_is_rejected(self):
        config_root, scene, names = self.make_inputs()
        mask = scene / "masks_for_images/nested/frame_a.png"
        original = mask.read_bytes()
        mask.unlink()
        with patch.object(support, "ROOT", config_root):
            with self.assertRaises(FileNotFoundError):
                support.prepare(self.root / "data", self.root / "support")
            mask.write_bytes(original)
            (scene / "ground_truth_depth" / names[1]).unlink()
            with self.assertRaisesRegex(FileNotFoundError, "full support requires RGB and GT depth"):
                support.prepare(self.root / "data", self.root / "support")

    def test_support_identity_blocks_stale_reconstruction_cache(self):
        manifest = {"protocol": support.PROTOCOL, "frames": []}
        (self.root / "manifest.json").write_text(json.dumps(manifest))
        prepared = support.FullDepthSupport(self.root)
        work = self.root / "work"
        prepared.bind_work_dir(work)
        prepared.bind_work_dir(work)
        (work / "eth3d_support.json").write_text("{}")
        with self.assertRaisesRegex(ValueError, "support changed"):
            prepared.bind_work_dir(work)
        stale = self.root / "stale/predictions/scene/fuse"
        stale.mkdir(parents=True)
        (stale / "cloud.ply").write_text("ply\n")
        with self.assertRaisesRegex(ValueError, "Unversioned"):
            prepared.bind_work_dir(self.root / "stale")


if __name__ == "__main__":
    unittest.main()
