import unittest
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))


class Pi3SamplingTest(unittest.TestCase):
    def test_rounded_face_quotas_include_half_ties(self):
        try:
            import numpy as np
            import open3d as o3d
        except ImportError:
            self.skipTest("run in the scientific environment for the mesh sampler check")
        from pi3_gt_sampling import sample_gt_mesh

        mesh = o3d.geometry.TriangleMesh()
        mesh.vertices = o3d.utility.Vector3dVector(
            [[10 * i + x, y, 0] for i in range(4) for x, y in [(0, 0), (1, 0), (0, 1)]])
        mesh.triangles = o3d.utility.Vector3iVector(np.arange(12).reshape(4, 3))
        cloud = sample_gt_mesh(mesh, 10)
        points = np.asarray(cloud.points)
        face = (points[:, 0] // 10).astype(int)
        self.assertEqual(np.bincount(face).tolist(), [3, 2, 3, 2])
        local_x = points[:, 0] - 10 * face
        self.assertTrue(np.all((local_x >= 0) & (points[:, 1] >= 0)))
        self.assertTrue(np.all(local_x + points[:, 1] <= 1 + 1e-12))
