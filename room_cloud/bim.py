from __future__ import annotations

from pathlib import Path

import numpy as np
import open3d as o3d

from room_cloud.config import BIMConfig
from room_cloud.io import make_point_cloud


def load_mesh(path: str | Path) -> o3d.geometry.TriangleMesh:
    mesh = o3d.io.read_triangle_mesh(str(path), enable_post_processing=True)
    if mesh.is_empty():
        raise ValueError(f"Failed to load mesh from {path}")
    mesh.compute_vertex_normals()
    return mesh


def align_point_cloud_to_mesh(
    xyz: np.ndarray,
    rgb: np.ndarray,
    mesh_path: str | Path,
    config: BIMConfig,
) -> dict[str, object]:
    mesh = load_mesh(mesh_path)
    sampled = mesh.sample_points_uniformly(number_of_points=config.sample_points)
    source = make_point_cloud(xyz, rgb)

    source_center = np.asarray(source.get_center())
    target_center = np.asarray(sampled.get_center())
    init = np.eye(4)
    init[:3, 3] = target_center - source_center

    result = o3d.pipelines.registration.registration_icp(
        source,
        sampled,
        config.icp_distance_threshold,
        init,
        o3d.pipelines.registration.TransformationEstimationPointToPoint(),
    )

    aligned = source.transform(result.transformation.copy())
    aligned_xyz = np.asarray(aligned.points, dtype=np.float32)
    return {
        "transformation": result.transformation.astype(float).tolist(),
        "fitness": float(result.fitness),
        "inlier_rmse": float(result.inlier_rmse),
        "aligned_xyz": aligned_xyz,
    }
