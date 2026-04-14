from __future__ import annotations

import math
from collections import Counter

import numpy as np
import open3d as o3d

from room_cloud.config import DirectionConfig, PlaneConfig, SemanticConfig
from room_cloud.constants import DIRECTION_UNKNOWN, SEMANTIC_NAME_TO_ID
from room_cloud.geometry import fit_plane_svd, point_plane_distance, project_normals_to_xy, yaw_from_normal
from room_cloud.io import make_point_cloud


def classify_semantics(
    xyz: np.ndarray,
    normals: np.ndarray,
    config: SemanticConfig,
) -> tuple[np.ndarray, np.ndarray]:
    nz = np.abs(normals[:, 2])
    z = xyz[:, 2]
    z_floor = float(np.quantile(z, config.floor_percentile))
    z_ceiling = float(np.quantile(z, config.ceiling_percentile))

    horizontal = nz >= config.horizontal_normal_z
    vertical = nz <= config.vertical_normal_z

    floor_mask = horizontal & (z <= z_floor + config.floor_band)
    ceiling_mask = horizontal & (z >= z_ceiling - config.ceiling_band)
    wall_mask = vertical & ~(floor_mask | ceiling_mask)

    labels = np.full(xyz.shape[0], SEMANTIC_NAME_TO_ID["other"], dtype=np.int32)
    labels[floor_mask] = SEMANTIC_NAME_TO_ID["floor"]
    labels[ceiling_mask] = SEMANTIC_NAME_TO_ID["ceiling"]
    labels[wall_mask] = SEMANTIC_NAME_TO_ID["wall"]

    confidence = np.zeros(xyz.shape[0], dtype=np.float32)
    confidence[floor_mask] = np.clip(
        (nz[floor_mask] - config.horizontal_normal_z) / (1.0 - config.horizontal_normal_z + 1e-6),
        0.0,
        1.0,
    )
    confidence[ceiling_mask] = np.clip(
        (nz[ceiling_mask] - config.horizontal_normal_z) / (1.0 - config.horizontal_normal_z + 1e-6),
        0.0,
        1.0,
    )
    confidence[wall_mask] = np.clip(1.0 - nz[wall_mask] / (config.vertical_normal_z + 1e-6), 0.0, 1.0)
    confidence[labels == SEMANTIC_NAME_TO_ID["other"]] = np.clip(1.0 - np.abs(nz[labels == SEMANTIC_NAME_TO_ID["other"]] - 0.5) * 2.0, 0.0, 0.5)
    return labels, confidence


def estimate_manhattan_axis(
    normals: np.ndarray,
    wall_mask: np.ndarray,
    config: DirectionConfig,
) -> float:
    wall_normals = project_normals_to_xy(normals[wall_mask])
    if wall_normals.shape[0] < config.min_wall_points:
        return 0.0

    angles = np.mod(np.arctan2(wall_normals[:, 1], wall_normals[:, 0]), math.pi)
    hist, edges = np.histogram(angles, bins=config.histogram_bins, range=(0.0, math.pi))
    peak_index = int(hist.argmax())
    return float((edges[peak_index] + edges[peak_index + 1]) * 0.5)


def assign_direction_labels(
    normals: np.ndarray,
    semantic_labels: np.ndarray,
    base_angle: float,
    config: DirectionConfig,
) -> np.ndarray:
    labels = np.full(normals.shape[0], DIRECTION_UNKNOWN, dtype=np.int32)
    wall_mask = semantic_labels == SEMANTIC_NAME_TO_ID["wall"]
    if not np.any(wall_mask):
        return labels

    wall_angles = np.mod(np.arctan2(normals[wall_mask, 1], normals[wall_mask, 0]) - base_angle, 2.0 * math.pi)
    sector = 2.0 * math.pi / config.num_bins
    labels[wall_mask] = np.mod(np.floor((wall_angles + sector * 0.5) / sector), config.num_bins).astype(np.int32)
    return labels


def _cluster_plane_components(points: np.ndarray, eps: float, min_points: int) -> np.ndarray:
    if points.shape[0] < min_points:
        return np.full(points.shape[0], -1, dtype=np.int32)
    cloud = make_point_cloud(points)
    labels = cloud.cluster_dbscan(eps=eps, min_points=min_points, print_progress=False)
    return np.asarray(labels, dtype=np.int32)


def extract_wall_planes(
    xyz: np.ndarray,
    normals: np.ndarray,
    semantic_labels: np.ndarray,
    direction_labels: np.ndarray,
    config: PlaneConfig,
) -> tuple[np.ndarray, list[dict[str, float | int | list[float]]]]:
    wall_mask = semantic_labels == SEMANTIC_NAME_TO_ID["wall"]
    wall_indices = np.flatnonzero(wall_mask)
    wall_xyz = xyz[wall_mask]
    wall_normals = normals[wall_mask]
    wall_dirs = direction_labels[wall_mask]

    instance_labels = np.full(xyz.shape[0], -1, dtype=np.int32)
    if wall_xyz.shape[0] < config.min_plane_points:
        return instance_labels, []

    remaining_xyz = wall_xyz.copy()
    remaining_normals = wall_normals.copy()
    remaining_dirs = wall_dirs.copy()
    remaining_global = wall_indices.copy()
    plane_records: list[dict[str, float | int | list[float]]] = []
    next_instance_id = 0

    for _ in range(config.max_planes):
        if remaining_xyz.shape[0] < config.min_plane_points:
            break

        cloud = make_point_cloud(remaining_xyz)
        model, inlier_local = cloud.segment_plane(
            distance_threshold=config.distance_threshold,
            ransac_n=config.ransac_n,
            num_iterations=config.num_iterations,
        )
        inlier_local = np.asarray(inlier_local, dtype=np.int64)
        if inlier_local.shape[0] < config.min_plane_points:
            break

        candidate_points = remaining_xyz[inlier_local]
        normal, d = fit_plane_svd(candidate_points)
        if abs(float(normal[2])) > config.vertical_normal_z_max:
            mask = np.ones(remaining_xyz.shape[0], dtype=bool)
            mask[inlier_local] = False
            remaining_xyz = remaining_xyz[mask]
            remaining_normals = remaining_normals[mask]
            remaining_dirs = remaining_dirs[mask]
            remaining_global = remaining_global[mask]
            continue

        distances = point_plane_distance(candidate_points, normal, d)
        aligned = np.abs(candidate_points @ normal + d) <= config.distance_threshold
        aligned &= np.abs(remaining_normals[inlier_local] @ normal) >= math.cos(math.radians(20.0))
        aligned_points = candidate_points[aligned]
        aligned_globals = remaining_global[inlier_local][aligned]
        aligned_dirs = remaining_dirs[inlier_local][aligned]

        if aligned_points.shape[0] < config.min_plane_points:
            mask = np.ones(remaining_xyz.shape[0], dtype=bool)
            mask[inlier_local] = False
            remaining_xyz = remaining_xyz[mask]
            remaining_normals = remaining_normals[mask]
            remaining_dirs = remaining_dirs[mask]
            remaining_global = remaining_global[mask]
            continue

        clusters = _cluster_plane_components(aligned_points, eps=config.dbscan_eps, min_points=config.dbscan_min_points)
        valid_clusters = [cluster_id for cluster_id in np.unique(clusters) if cluster_id >= 0]

        used_global: list[np.ndarray] = []
        if valid_clusters:
            for cluster_id in valid_clusters:
                cluster_mask = clusters == cluster_id
                cluster_points = aligned_points[cluster_mask]
                if cluster_points.shape[0] < config.min_plane_points:
                    continue

                cluster_normal, cluster_d = fit_plane_svd(cluster_points)
                cluster_globals = aligned_globals[cluster_mask]
                cluster_dirs = aligned_dirs[cluster_mask]
                direction_vote = Counter(cluster_dirs.tolist()).most_common(1)[0][0]
                yaw = yaw_from_normal(cluster_normal)
                instance_labels[cluster_globals] = next_instance_id
                used_global.append(cluster_globals)
                plane_records.append(
                    {
                        "instance_id": next_instance_id,
                        "point_count": int(cluster_points.shape[0]),
                        "normal": cluster_normal.astype(float).tolist(),
                        "d": float(cluster_d),
                        "yaw_rad": float(yaw),
                        "direction": int(direction_vote),
                        "rms_cm": float(point_plane_distance(cluster_points, cluster_normal, cluster_d).mean() * 100.0),
                    }
                )
                next_instance_id += 1
        elif config.assign_unclustered_to_nearest and aligned_points.shape[0] >= config.min_plane_points:
            direction_vote = Counter(aligned_dirs.tolist()).most_common(1)[0][0]
            yaw = yaw_from_normal(normal)
            instance_labels[aligned_globals] = next_instance_id
            used_global.append(aligned_globals)
            plane_records.append(
                {
                    "instance_id": next_instance_id,
                    "point_count": int(aligned_points.shape[0]),
                    "normal": normal.astype(float).tolist(),
                    "d": float(d),
                    "yaw_rad": float(yaw),
                    "direction": int(direction_vote),
                    "rms_cm": float(distances.mean() * 100.0),
                }
            )
            next_instance_id += 1

        if used_global:
            used_global_indices = np.concatenate(used_global)
            keep_mask = ~np.isin(remaining_global, used_global_indices)
        else:
            keep_mask = np.ones(remaining_xyz.shape[0], dtype=bool)
            keep_mask[inlier_local] = False

        remaining_xyz = remaining_xyz[keep_mask]
        remaining_normals = remaining_normals[keep_mask]
        remaining_dirs = remaining_dirs[keep_mask]
        remaining_global = remaining_global[keep_mask]

    return instance_labels, plane_records
