from __future__ import annotations

import time
from collections import Counter
from pathlib import Path

import numpy as np

from room_cloud.bim import align_point_cloud_to_mesh
from room_cloud.boundary import estimate_boundary_scores
from room_cloud.config import PipelineConfig
from room_cloud.constants import ID_TO_SEMANTIC_NAME
from room_cloud.evaluation import evaluate_semantics_against_reference, plane_quality_metrics
from room_cloud.geometry import (
    estimate_normals,
    limit_points,
    nearest_transfer,
    remove_statistical_outliers,
    voxel_downsample,
)
from room_cloud.io import (
    PointCloudData,
    colorize_directions,
    colorize_semantics,
    ensure_dir,
    read_las,
    save_colored_ply,
    save_json,
    save_npz,
)
from room_cloud.segmentation import (
    assign_direction_labels,
    classify_semantics,
    estimate_manhattan_axis,
    extract_wall_planes,
)


def _semantic_histogram(labels: np.ndarray) -> dict[str, int]:
    counts = Counter(labels.tolist())
    return {ID_TO_SEMANTIC_NAME[key]: int(value) for key, value in sorted(counts.items())}


def run_pipeline(config: PipelineConfig) -> dict[str, object]:
    t0 = time.time()
    output_dir = ensure_dir(config.output_dir)
    cloud: PointCloudData = read_las(config.input_path)
    original_xyz = cloud.xyz
    original_rgb = cloud.rgb

    work_xyz, work_rgb = voxel_downsample(original_xyz, original_rgb, config.preprocess.voxel_size)
    work_xyz, work_rgb = limit_points(work_xyz, work_rgb, config.preprocess.max_points, config.sample_seed)
    if config.preprocess.remove_statistical_outliers:
        work_xyz, work_rgb = remove_statistical_outliers(
            work_xyz,
            work_rgb,
            nb_neighbors=config.preprocess.outlier_nb_neighbors,
            std_ratio=config.preprocess.outlier_std_ratio,
        )

    normals = estimate_normals(work_xyz, radius=config.normals.radius, max_nn=config.normals.max_nn)
    semantic_labels, semantic_conf = classify_semantics(work_xyz, normals, config.semantics)
    base_angle = estimate_manhattan_axis(normals, semantic_labels == 3, config.direction)
    direction_labels = assign_direction_labels(normals, semantic_labels, base_angle, config.direction)
    instance_labels, plane_records = extract_wall_planes(
        work_xyz,
        normals,
        semantic_labels,
        direction_labels,
        config.planes,
    )
    boundary_scores = estimate_boundary_scores(
        work_xyz,
        semantic_labels,
        direction_labels,
        instance_labels,
        config.boundary,
    )

    transferred = nearest_transfer(
        work_xyz,
        original_xyz,
        {
            "semantic_labels": semantic_labels,
            "semantic_confidence": semantic_conf,
            "direction_labels": direction_labels,
            "instance_labels": instance_labels,
            "boundary_scores": boundary_scores,
        },
    )

    save_npz(
        output_dir / f"{config.input_name}_segmentation.npz",
        xyz=original_xyz,
        rgb=original_rgb,
        semantic_labels=transferred["semantic_labels"],
        semantic_confidence=transferred["semantic_confidence"],
        direction_labels=transferred["direction_labels"],
        instance_labels=transferred["instance_labels"],
        boundary_scores=transferred["boundary_scores"],
    )
    save_colored_ply(output_dir / f"{config.input_name}_semantic.ply", original_xyz, colorize_semantics(transferred["semantic_labels"]))
    save_colored_ply(output_dir / f"{config.input_name}_direction.ply", original_xyz, colorize_directions(transferred["direction_labels"]))

    metrics = plane_quality_metrics(work_xyz, semantic_labels, instance_labels, plane_records)
    metrics["semantic_histogram"] = _semantic_histogram(semantic_labels)
    metrics["base_angle_deg"] = float(np.degrees(base_angle))
    metrics["original_points"] = int(original_xyz.shape[0])
    metrics["working_points"] = int(work_xyz.shape[0])
    metrics["wall_instances"] = int(sum(1 for record in plane_records if record["point_count"] > 0))

    if config.evaluation.reference_root:
        try:
            metrics["reference_eval"] = evaluate_semantics_against_reference(
                original_xyz,
                transferred["semantic_labels"],
                config.evaluation.reference_root,
                config.evaluation.match_radius,
            )
        except Exception as exc:
            metrics["reference_eval_error"] = str(exc)

    if config.bim.run_alignment and config.bim.mesh_path:
        try:
            alignment = align_point_cloud_to_mesh(
                work_xyz,
                work_rgb,
                config.bim.mesh_path,
                config.bim,
            )
            save_npz(output_dir / f"{config.input_name}_aligned_to_bim.npz", xyz=alignment.pop("aligned_xyz"))
            metrics["bim_alignment"] = alignment
        except Exception as exc:
            metrics["bim_alignment_error"] = str(exc)

    metrics["runtime_sec"] = round(time.time() - t0, 3)
    save_json(
        output_dir / f"{config.input_name}_report.json",
        {
            "config": {
                "input_path": config.input_path,
                "output_dir": str(output_dir),
                "voxel_size": config.preprocess.voxel_size,
                "max_points": config.preprocess.max_points,
            },
            "plane_records": plane_records,
            "metrics": metrics,
        },
    )
    return metrics
