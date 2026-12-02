"""GT surface sampling compatible with the Open3D 0.16 face allocation used for Pi3."""
import numpy as np


def sample_gt_mesh(mesh, num_points):
    import open3d as o3d

    vertices = np.asarray(mesh.vertices)
    triangles = np.asarray(mesh.triangles)
    areas = np.empty(len(triangles), dtype=np.float64)
    batch = 65536
    for start in range(0, len(triangles), batch):
        faces = vertices[triangles[start:start + batch]]
        cross = np.cross(faces[:, 1] - faces[:, 0], faces[:, 2] - faces[:, 0])
        areas[start:start + len(faces)] = np.linalg.norm(cross, axis=1) * 0.5
    total = areas.sum()
    if not np.isfinite(total) or total <= 0 or num_points <= 0:
        raise ValueError("GT surface area and sample count must be positive and finite")
    # Open3D 0.16 rounds the cumulative number of samples at each face boundary.
    ends = np.floor(np.cumsum(areas / total) * num_points + 0.5).astype(np.int64)
    ends[-1] = num_points
    points = np.empty((num_points, 3), dtype=np.float64)
    rng = np.random.default_rng()
    for start in range(0, num_points, batch):
        stop = min(start + batch, num_points)
        face_ids = np.searchsorted(ends, np.arange(start, stop), side="right")
        faces = vertices[triangles[face_ids]]
        u, v = rng.random((stop - start, 2)).T
        r = np.sqrt(u)
        points[start:stop] = ((1 - r)[:, None] * faces[:, 0]
                              + (r * (1 - v))[:, None] * faces[:, 1]
                              + (r * v)[:, None] * faces[:, 2])
    cloud = o3d.geometry.PointCloud()
    cloud.points = o3d.utility.Vector3dVector(points)
    return cloud
