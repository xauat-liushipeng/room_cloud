from __future__ import annotations

import math

import numpy as np
import open3d as o3d
from scipy.spatial import cKDTree

from room_cloud.io import make_point_cloud


def voxel_downsample(xyz: np.ndarray, rgb: np.ndarray, voxel_size: float) -> tuple[np.ndarray, np.ndarray]:
    if voxel_size <= 0:
        return xyz.copy(), rgb.copy()

    cloud = make_point_cloud(xyz, rgb)
    down = cloud.voxel_down_sample(voxel_size=voxel_size)
    down_xyz = np.asarray(down.points, dtype=np.float32)
    down_rgb = np.asarray(down.colors, dtype=np.float32)
    if down_rgb.size == 0:
        down_rgb = np.zeros((down_xyz.shape[0], 3), dtype=np.float32)
    if down_rgb.max(initial=0.0) <= 1.0:
        down_rgb = np.clip(down_rgb * 255.0, 0, 255)
    return down_xyz.astype(np.float32), down_rgb.astype(np.uint8)


def limit_points(
    xyz: np.ndarray,
    rgb: np.ndarray,
    max_points: int | None,
    seed: int,
) -> tuple[np.ndarray, np.ndarray]:
    if max_points is None or xyz.shape[0] <= max_points:
        return xyz, rgb
    rng = np.random.default_rng(seed)
    choice = rng.choice(xyz.shape[0], size=max_points, replace=False)
    choice.sort()
    return xyz[choice], rgb[choice]


def remove_statistical_outliers(
    xyz: np.ndarray,
    rgb: np.ndarray,
    nb_neighbors: int,
    std_ratio: float,
) -> tuple[np.ndarray, np.ndarray]:
    cloud = make_point_cloud(xyz, rgb)
    filtered, indices = cloud.remove_statistical_outlier(nb_neighbors=nb_neighbors, std_ratio=std_ratio)
    keep = np.asarray(indices, dtype=np.int64)
    return np.asarray(filtered.points, dtype=np.float32), rgb[keep]


def estimate_normals(xyz: np.ndarray, radius: float, max_nn: int) -> np.ndarray:
    cloud = make_point_cloud(xyz)
    cloud.estimate_normals(
        search_param=o3d.geometry.KDTreeSearchParamHybrid(radius=radius, max_nn=max_nn)
    )
    cloud.normalize_normals()
    normals = np.asarray(cloud.normals, dtype=np.float32)
    centroid = xyz.mean(axis=0)
    vectors = xyz - centroid
    flip_mask = np.einsum("ij,ij->i", normals, vectors) > 0
    normals[flip_mask] *= -1.0
    return normals


def fit_plane_svd(points: np.ndarray) -> tuple[np.ndarray, float]:
    centroid = points.mean(axis=0)
    centered = points - centroid
    _, _, vh = np.linalg.svd(centered, full_matrices=False)
    normal = vh[-1]
    normal = normal / (np.linalg.norm(normal) + 1e-8)
    if normal[2] < 0:
        normal *= -1.0
    d = -float(np.dot(normal, centroid))
    return normal.astype(np.float32), d


def point_plane_distance(xyz: np.ndarray, normal: np.ndarray, d: float) -> np.ndarray:
    return np.abs(xyz @ normal + d)


def project_normals_to_xy(normals: np.ndarray) -> np.ndarray:
    xy = normals[:, :2].copy()
    norm = np.linalg.norm(xy, axis=1, keepdims=True)
    norm = np.clip(norm, 1e-8, None)
    return xy / norm


def yaw_from_normal(normal: np.ndarray) -> float:
    return math.atan2(float(normal[1]), float(normal[0]))


def build_tree(xyz: np.ndarray) -> cKDTree:
    return cKDTree(np.asarray(xyz, dtype=np.float64))


def nearest_transfer(
    source_xyz: np.ndarray,
    target_xyz: np.ndarray,
    values: dict[str, np.ndarray],
) -> dict[str, np.ndarray]:
    tree = build_tree(source_xyz)
    _, flat = tree.query(np.asarray(target_xyz, dtype=np.float64), k=1)
    return {name: array[flat] for name, array in values.items()}
