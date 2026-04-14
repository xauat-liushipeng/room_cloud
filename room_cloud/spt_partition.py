from __future__ import annotations

import numpy as np
from scipy.spatial import cKDTree


def build_superpoints(
    xyz: np.ndarray,
    normals: np.ndarray,
    semantic_labels: np.ndarray,
    direction_labels: np.ndarray,
    boundary_scores: np.ndarray,
    semantic_confidence: np.ndarray,
    rgb: np.ndarray,
    voxel_size: float,
    k_neighbors: int,
) -> dict[str, np.ndarray]:
    xyz = np.asarray(xyz, dtype=np.float32)
    normals = np.asarray(normals, dtype=np.float32)
    rgb = np.asarray(rgb, dtype=np.float32)
    semantic_labels = np.asarray(semantic_labels, dtype=np.int64)
    direction_labels = np.asarray(direction_labels, dtype=np.int64)
    boundary_scores = np.asarray(boundary_scores, dtype=np.float32)
    semantic_confidence = np.asarray(semantic_confidence, dtype=np.float32)

    shifted = xyz - xyz.min(axis=0, keepdims=True)
    voxels = np.floor(shifted / voxel_size).astype(np.int32)
    _, point_to_super = np.unique(voxels, axis=0, return_inverse=True)
    num_super = int(point_to_super.max()) + 1

    counts = np.bincount(point_to_super, minlength=num_super).astype(np.float32)

    def mean_reduce(values: np.ndarray) -> np.ndarray:
        out = np.zeros((num_super, values.shape[1]), dtype=np.float32)
        for dim in range(values.shape[1]):
            out[:, dim] = np.bincount(point_to_super, weights=values[:, dim], minlength=num_super)
        out /= counts[:, None].clip(min=1.0)
        return out

    centroid = mean_reduce(xyz)
    mean_rgb = mean_reduce(rgb / 255.0 if rgb.max(initial=0) > 1.0 else rgb)
    mean_normals = mean_reduce(normals)
    mean_normals /= np.linalg.norm(mean_normals, axis=1, keepdims=True).clip(min=1e-6)

    boundary_mean = np.bincount(point_to_super, weights=boundary_scores, minlength=num_super) / counts.clip(min=1.0)
    conf_mean = np.bincount(point_to_super, weights=semantic_confidence, minlength=num_super) / counts.clip(min=1.0)

    semantic_votes = np.zeros((num_super,), dtype=np.int64)
    direction_votes = np.zeros((num_super,), dtype=np.int64)
    for super_idx in range(num_super):
        point_mask = point_to_super == super_idx
        semantic_counts = np.bincount(semantic_labels[point_mask], minlength=int(semantic_labels.max()) + 1)
        semantic_votes[super_idx] = int(semantic_counts.argmax())
        dir_shifted = direction_labels[point_mask] + 1
        direction_counts = np.bincount(dir_shifted, minlength=int(dir_shifted.max()) + 1)
        direction_votes[super_idx] = int(direction_counts.argmax() - 1)

    point_count_feature = np.log1p(counts)[:, None]
    super_features = np.concatenate([centroid, mean_rgb, mean_normals, point_count_feature], axis=1).astype(np.float32)

    tree = cKDTree(centroid.astype(np.float64))
    query_k = min(k_neighbors + 1, num_super)
    distances, neighbors = tree.query(centroid.astype(np.float64), k=query_k)
    if query_k == 1:
        neighbors = neighbors[:, None]
        distances = distances[:, None]
    neighbors = neighbors[:, 1:] if query_k > 1 else np.full((num_super, 0), -1, dtype=np.int64)
    distances = distances[:, 1:] if query_k > 1 else np.zeros((num_super, 0), dtype=np.float32)

    if neighbors.shape[1] < k_neighbors:
        pad = k_neighbors - neighbors.shape[1]
        neighbors = np.pad(neighbors, ((0, 0), (0, pad)), constant_values=-1)
        distances = np.pad(distances, ((0, 0), (0, pad)), constant_values=0.0)

    return {
        "point_to_super": point_to_super.astype(np.int64),
        "super_centroid": centroid.astype(np.float32),
        "super_features": super_features,
        "super_normals": mean_normals.astype(np.float32),
        "super_semantic_labels": semantic_votes.astype(np.int64),
        "super_direction_labels": direction_votes.astype(np.int64),
        "super_boundary_scores": boundary_mean.astype(np.float32),
        "super_confidence": conf_mean.astype(np.float32),
        "super_counts": counts.astype(np.float32),
        "neighbors": neighbors.astype(np.int64),
        "neighbor_distances": distances.astype(np.float32),
    }
