from __future__ import annotations

from collections import defaultdict

import numpy as np
from sklearn.metrics import confusion_matrix
from scipy.spatial import cKDTree

from room_cloud.constants import ID_TO_SEMANTIC_NAME, SEMANTIC_NAME_TO_ID
from room_cloud.geometry import fit_plane_svd, point_plane_distance
from room_cloud.io import read_reference_labels


def semantic_iou(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    class_ids: list[int],
) -> dict[str, float]:
    matrix = confusion_matrix(y_true, y_pred, labels=class_ids)
    metrics: dict[str, float] = {}
    ious: list[float] = []
    for idx, class_id in enumerate(class_ids):
        tp = float(matrix[idx, idx])
        fp = float(matrix[:, idx].sum() - tp)
        fn = float(matrix[idx, :].sum() - tp)
        denom = tp + fp + fn
        iou = tp / denom if denom > 0 else 0.0
        metrics[f"iou_{ID_TO_SEMANTIC_NAME[class_id]}"] = iou
        ious.append(iou)
    metrics["miou"] = float(np.mean(ious)) if ious else 0.0
    return metrics


def evaluate_semantics_against_reference(
    pred_xyz: np.ndarray,
    pred_semantic: np.ndarray,
    reference_root: str,
    match_radius: float,
) -> dict[str, float]:
    reference = read_reference_labels(reference_root)
    tree = cKDTree(np.asarray(pred_xyz, dtype=np.float64))
    distances, indices = tree.query(np.asarray(reference["xyz"], dtype=np.float64), k=1)
    valid = distances <= match_radius
    if not np.any(valid):
        raise ValueError("No reference points matched predictions within the radius.")

    class_ids = [
        SEMANTIC_NAME_TO_ID["other"],
        SEMANTIC_NAME_TO_ID["floor"],
        SEMANTIC_NAME_TO_ID["ceiling"],
        SEMANTIC_NAME_TO_ID["wall"],
        SEMANTIC_NAME_TO_ID["opening"],
    ]
    metrics = semantic_iou(reference["semantic"][valid], pred_semantic[indices[valid]], class_ids)
    metrics["matched_ratio"] = float(valid.mean())
    metrics["reference_points"] = int(reference["xyz"].shape[0])
    return metrics


def plane_quality_metrics(
    xyz: np.ndarray,
    semantic_labels: np.ndarray,
    instance_labels: np.ndarray,
    plane_records: list[dict[str, object]],
) -> dict[str, float]:
    wall_mask = semantic_labels == SEMANTIC_NAME_TO_ID["wall"]
    wall_points = xyz[wall_mask]
    wall_instances = instance_labels[wall_mask]

    rms_values: list[float] = []
    p95_values: list[float] = []
    verticality_values: list[float] = []
    points_per_plane: defaultdict[int, np.ndarray] = defaultdict(lambda: np.empty((0, 3), dtype=np.float32))

    for instance_id in np.unique(wall_instances):
        if instance_id < 0:
            continue
        points_per_plane[int(instance_id)] = wall_points[wall_instances == instance_id]

    for record in plane_records:
        instance_id = int(record["instance_id"])
        points = points_per_plane.get(instance_id)
        if points is None or points.shape[0] < 3:
            continue
        normal, d = fit_plane_svd(points)
        distances = point_plane_distance(points, normal, d)
        rms_values.append(float(np.sqrt(np.mean(distances**2)) * 100.0))
        p95_values.append(float(np.quantile(distances, 0.95) * 100.0))
        verticality_values.append(float(np.degrees(np.arcsin(abs(normal[2])))))

    return {
        "wall_plane_count": int(len(rms_values)),
        "wall_flatness_rms_cm": float(np.mean(rms_values)) if rms_values else 0.0,
        "wall_flatness_p95_cm": float(np.mean(p95_values)) if p95_values else 0.0,
        "wall_verticality_deg": float(np.mean(verticality_values)) if verticality_values else 0.0,
    }
