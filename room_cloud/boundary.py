from __future__ import annotations

import numpy as np
from scipy.spatial import cKDTree

from room_cloud.config import BoundaryConfig
from room_cloud.constants import DIRECTION_UNKNOWN, SEMANTIC_NAME_TO_ID


def estimate_boundary_scores(
    xyz: np.ndarray,
    semantic_labels: np.ndarray,
    direction_labels: np.ndarray,
    instance_labels: np.ndarray,
    config: BoundaryConfig,
) -> np.ndarray:
    tree = cKDTree(np.asarray(xyz, dtype=np.float64))
    scores = np.zeros(xyz.shape[0], dtype=np.float32)
    wall_mask = semantic_labels == SEMANTIC_NAME_TO_ID["wall"]

    for start in range(0, xyz.shape[0], config.chunk_size):
        end = min(start + config.chunk_size, xyz.shape[0])
        neighborhoods = tree.query_ball_point(np.asarray(xyz[start:end], dtype=np.float64), r=config.radius)
        for offset, neighbors in enumerate(neighborhoods):
            idx = start + offset
            if len(neighbors) <= 1:
                continue
            neighbors = np.asarray(neighbors, dtype=np.int64)

            if wall_mask[idx]:
                different_instance = instance_labels[neighbors] != instance_labels[idx]
                different_direction = direction_labels[neighbors] != direction_labels[idx]
                wall_neighbors = semantic_labels[neighbors] == SEMANTIC_NAME_TO_ID["wall"]
                change_mask = (different_instance & wall_neighbors) | (
                    different_direction
                    & (direction_labels[idx] != DIRECTION_UNKNOWN)
                    & wall_neighbors
                )
            else:
                change_mask = semantic_labels[neighbors] != semantic_labels[idx]

            foreign_ratio = float(change_mask.mean())
            if foreign_ratio >= config.min_foreign_ratio:
                scores[idx] = min(1.0, foreign_ratio)

    return scores
