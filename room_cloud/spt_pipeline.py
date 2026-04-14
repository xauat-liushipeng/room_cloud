from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
import yaml
from torch.utils.data import DataLoader

from room_cloud.constants import SEMANTIC_NAME_TO_ID
from room_cloud.evaluation import semantic_iou
from room_cloud.geometry import estimate_normals, nearest_transfer
from room_cloud.io import colorize_directions, colorize_semantics, read_las, save_colored_ply, save_json, save_npz
from room_cloud.segmentation import assign_direction_labels, estimate_manhattan_axis, extract_wall_planes
from room_cloud.spt_data import SPTSceneDataset, collate_single_scene, prepare_scene_from_segmentation
from room_cloud.spt_partition import build_superpoints
from room_cloud.spt_model import SPTSegmenter
from room_cloud.spt_utils import ensure_dir, set_seed


@dataclass
class PrepareConfig:
    segmentation_npz: list[str]
    output_dir: str
    superpoint_voxel_size: float = 0.25
    k_neighbors: int = 16
    normal_radius: float = 0.18
    normal_max_nn: int = 32


@dataclass
class TrainConfig:
    train_scenes: list[str]
    val_scenes: list[str]
    output_dir: str
    seed: int = 42
    epochs: int = 30
    lr: float = 1e-3
    weight_decay: float = 1e-4
    hidden_dim: int = 96
    num_heads: int = 4
    num_layers: int = 4
    dropout: float = 0.1
    max_superpoints: int | None = None
    semantic_weight: float = 1.0
    direction_weight: float = 1.0
    boundary_weight: float = 1.0
    device: str = "cpu"


@dataclass
class InferConfig:
    input_path: str
    checkpoint_path: str
    output_dir: str
    voxel_size: float = 0.05
    normal_radius: float = 0.18
    normal_max_nn: int = 32
    superpoint_voxel_size: float = 0.25
    k_neighbors: int = 16
    plane_distance_threshold: float = 0.03
    plane_min_points: int = 1500
    device: str = "cpu"


def _load_yaml(path: str | Path) -> dict:
    with Path(path).open("r", encoding="utf-8") as handle:
        return yaml.safe_load(handle) or {}


def _train_config(path: str | Path) -> TrainConfig:
    return TrainConfig(**_load_yaml(path))


def _prepare_config(path: str | Path) -> PrepareConfig:
    return PrepareConfig(**_load_yaml(path))


def _infer_config(path: str | Path) -> InferConfig:
    return InferConfig(**_load_yaml(path))


def run_prepare(config_path: str | Path) -> dict[str, object]:
    config = _prepare_config(config_path)
    output_dir = ensure_dir(config.output_dir)
    outputs = []
    for item in config.segmentation_npz:
        prepared = prepare_scene_from_segmentation(
            segmentation_npz=item,
            output_dir=output_dir,
            voxel_size=config.superpoint_voxel_size,
            k_neighbors=config.k_neighbors,
            normal_radius=config.normal_radius,
            normal_max_nn=config.normal_max_nn,
        )
        outputs.append(str(prepared))
    report = {"prepared_scenes": outputs, "count": len(outputs)}
    save_json(output_dir / "prepare_report.json", report)
    return report


def _build_model(config: TrainConfig) -> SPTSegmenter:
    return SPTSegmenter(
        input_dim=10,
        hidden_dim=config.hidden_dim,
        num_heads=config.num_heads,
        num_layers=config.num_layers,
        num_semantic_classes=5,
        num_direction_classes=4,
        dropout=config.dropout,
    )


def _compute_losses(outputs: dict[str, torch.Tensor], batch: dict[str, torch.Tensor], config: TrainConfig) -> dict[str, torch.Tensor]:
    semantic_logits = outputs["semantic_logits"]
    direction_logits = outputs["direction_logits"]
    boundary_logits = outputs["boundary_logits"]

    semantic_labels = batch["semantic_labels"]
    direction_labels = batch["direction_labels"]
    confidence = batch["confidence"].clamp_min(0.05)
    wall_mask = batch["wall_mask"]
    direction_mask = batch["direction_mask"]

    semantic_loss_raw = F.cross_entropy(semantic_logits, semantic_labels, reduction="none")
    semantic_loss = (semantic_loss_raw * confidence).mean()

    if direction_mask.any():
        direction_loss_raw = F.cross_entropy(direction_logits[direction_mask], direction_labels[direction_mask], reduction="none")
        direction_loss = (direction_loss_raw * confidence[direction_mask]).mean()
    else:
        direction_loss = semantic_loss.new_tensor(0.0)

    boundary_target = batch["boundary_scores"].clamp(0.0, 1.0)
    boundary_loss = F.binary_cross_entropy_with_logits(boundary_logits, boundary_target)

    total = (
        config.semantic_weight * semantic_loss
        + config.direction_weight * direction_loss
        + config.boundary_weight * boundary_loss
    )
    return {
        "total": total,
        "semantic": semantic_loss.detach(),
        "direction": direction_loss.detach(),
        "boundary": boundary_loss.detach(),
    }


def _evaluate_model(model: SPTSegmenter, loader: DataLoader, device: torch.device) -> dict[str, float]:
    model.eval()
    semantic_targets: list[np.ndarray] = []
    semantic_preds: list[np.ndarray] = []
    direction_accs: list[float] = []
    with torch.no_grad():
        for batch in loader:
            features = batch["features"].to(device)
            neighbors = batch["neighbors"].to(device)
            outputs = model(features, neighbors)
            semantic_pred = outputs["semantic_logits"].argmax(dim=1).cpu().numpy()
            semantic_targets.append(batch["semantic_labels"].cpu().numpy())
            semantic_preds.append(semantic_pred)

            direction_mask = batch["direction_mask"]
            if direction_mask.any():
                direction_pred = outputs["direction_logits"].argmax(dim=1).cpu()
                acc = (direction_pred[direction_mask] == batch["direction_labels"][direction_mask]).float().mean().item()
                direction_accs.append(acc)

    y_true = np.concatenate(semantic_targets, axis=0)
    y_pred = np.concatenate(semantic_preds, axis=0)
    metrics = semantic_iou(y_true, y_pred, [0, 1, 2, 3, 4])
    metrics["direction_acc"] = float(np.mean(direction_accs)) if direction_accs else 0.0
    return metrics


def run_train(config_path: str | Path) -> dict[str, object]:
    config = _train_config(config_path)
    set_seed(config.seed)
    output_dir = ensure_dir(config.output_dir)
    device = torch.device(config.device)

    train_dataset = SPTSceneDataset(config.train_scenes, max_superpoints=config.max_superpoints)
    val_dataset = SPTSceneDataset(config.val_scenes, max_superpoints=config.max_superpoints)
    train_loader = DataLoader(train_dataset, batch_size=1, shuffle=True, collate_fn=collate_single_scene)
    val_loader = DataLoader(val_dataset, batch_size=1, shuffle=False, collate_fn=collate_single_scene)

    model = _build_model(config).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=config.lr, weight_decay=config.weight_decay)

    history: list[dict[str, float]] = []
    best_score = -1.0
    best_path = output_dir / "best_model.pt"

    for epoch in range(1, config.epochs + 1):
        model.train()
        epoch_losses = []
        for batch in train_loader:
            features = batch["features"].to(device)
            neighbors = batch["neighbors"].to(device)
            train_batch = {key: value.to(device) if torch.is_tensor(value) else value for key, value in batch.items()}
            outputs = model(features, neighbors)
            losses = _compute_losses(outputs, train_batch, config)
            optimizer.zero_grad()
            losses["total"].backward()
            optimizer.step()
            epoch_losses.append(float(losses["total"].item()))

        val_metrics = _evaluate_model(model, val_loader, device)
        record = {"epoch": epoch, "train_loss": float(np.mean(epoch_losses)), **val_metrics}
        history.append(record)
        if val_metrics["miou"] > best_score:
            best_score = val_metrics["miou"]
            torch.save(
                {
                    "model_state": model.state_dict(),
                    "config": config.__dict__,
                    "metrics": val_metrics,
                },
                best_path,
            )

    report = {
        "best_miou": best_score,
        "history": history,
        "best_checkpoint": str(best_path),
    }
    save_json(output_dir / "train_report.json", report)
    return report


def run_infer(config_path: str | Path) -> dict[str, object]:
    config = _infer_config(config_path)
    output_dir = ensure_dir(config.output_dir)
    device = torch.device(config.device)

    checkpoint = torch.load(config.checkpoint_path, map_location=device)
    train_cfg = TrainConfig(**checkpoint["config"])
    model = _build_model(train_cfg).to(device)
    model.load_state_dict(checkpoint["model_state"])
    model.eval()

    cloud = read_las(config.input_path)
    xyz = cloud.xyz
    rgb = cloud.rgb
    normals = estimate_normals(xyz, radius=config.normal_radius, max_nn=config.normal_max_nn)
    dummy_semantic = np.zeros(xyz.shape[0], dtype=np.int64)
    dummy_direction = np.full(xyz.shape[0], -1, dtype=np.int64)
    dummy_boundary = np.zeros(xyz.shape[0], dtype=np.float32)
    dummy_conf = np.ones(xyz.shape[0], dtype=np.float32)

    partition = build_superpoints(
        xyz=xyz,
        normals=normals,
        semantic_labels=dummy_semantic,
        direction_labels=dummy_direction,
        boundary_scores=dummy_boundary,
        semantic_confidence=dummy_conf,
        rgb=rgb,
        voxel_size=config.superpoint_voxel_size,
        k_neighbors=config.k_neighbors,
    )

    features = torch.from_numpy(partition["super_features"]).to(device)
    neighbors = torch.from_numpy(partition["neighbors"]).to(device)
    with torch.no_grad():
        outputs = model(features, neighbors)

    super_semantic = outputs["semantic_logits"].argmax(dim=1).cpu().numpy().astype(np.int32)
    super_direction = outputs["direction_logits"].argmax(dim=1).cpu().numpy().astype(np.int32)
    super_boundary = torch.sigmoid(outputs["boundary_logits"]).cpu().numpy().astype(np.float32)

    point_values = nearest_transfer(
        partition["super_centroid"],
        xyz,
        {
            "semantic_labels": super_semantic,
            "direction_labels": super_direction,
            "boundary_scores": super_boundary,
        },
    )

    instance_labels, plane_records = extract_wall_planes(
        xyz=xyz,
        normals=normals,
        semantic_labels=point_values["semantic_labels"],
        direction_labels=point_values["direction_labels"],
        config=type(
            "PlaneCfg",
            (),
            {
                "distance_threshold": config.plane_distance_threshold,
                "ransac_n": 3,
                "num_iterations": 1200,
                "min_plane_points": config.plane_min_points,
                "max_planes": 64,
                "dbscan_eps": 0.20,
                "dbscan_min_points": 120,
                "vertical_normal_z_max": 0.25,
                "assign_unclustered_to_nearest": True,
            },
        )(),
    )

    save_npz(
        output_dir / f"{Path(config.input_path).stem}_spt_segmentation.npz",
        xyz=xyz,
        rgb=rgb,
        normals=normals,
        semantic_labels=point_values["semantic_labels"],
        direction_labels=point_values["direction_labels"],
        boundary_scores=point_values["boundary_scores"],
        instance_labels=instance_labels,
    )
    save_colored_ply(
        output_dir / f"{Path(config.input_path).stem}_spt_semantic.ply",
        xyz,
        colorize_semantics(point_values["semantic_labels"]),
    )
    save_colored_ply(
        output_dir / f"{Path(config.input_path).stem}_spt_direction.ply",
        xyz,
        colorize_directions(point_values["direction_labels"]),
    )

    metrics = {
        "scene": str(Path(config.input_path).stem),
        "superpoints": int(partition["super_features"].shape[0]),
        "wall_points": int((point_values["semantic_labels"] == SEMANTIC_NAME_TO_ID["wall"]).sum()),
        "wall_instances": int(sum(record["point_count"] > 0 for record in plane_records)),
        "checkpoint": str(config.checkpoint_path),
    }
    save_json(output_dir / f"{Path(config.input_path).stem}_spt_report.json", {"metrics": metrics, "plane_records": plane_records})
    return metrics
