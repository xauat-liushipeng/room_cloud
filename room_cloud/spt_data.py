from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import Dataset

from room_cloud.constants import SEMANTIC_NAME_TO_ID
from room_cloud.geometry import estimate_normals
from room_cloud.spt_partition import build_superpoints
from room_cloud.spt_utils import ensure_dir


@dataclass
class PreparedScene:
    path: Path
    scene_id: str


def prepare_scene_from_segmentation(
    segmentation_npz: str | Path,
    output_dir: str | Path,
    voxel_size: float,
    k_neighbors: int,
    normal_radius: float,
    normal_max_nn: int,
) -> Path:
    output_dir = ensure_dir(output_dir)
    path = Path(segmentation_npz)
    data = np.load(path)

    xyz = data["xyz"].astype(np.float32)
    rgb = data["rgb"].astype(np.uint8)
    semantic_labels = data["semantic_labels"].astype(np.int64)
    direction_labels = data["direction_labels"].astype(np.int64)
    boundary_scores = data["boundary_scores"].astype(np.float32)
    semantic_confidence = data["semantic_confidence"].astype(np.float32)
    normals = estimate_normals(xyz, radius=normal_radius, max_nn=normal_max_nn)

    partition = build_superpoints(
        xyz=xyz,
        normals=normals,
        semantic_labels=semantic_labels,
        direction_labels=direction_labels,
        boundary_scores=boundary_scores,
        semantic_confidence=semantic_confidence,
        rgb=rgb,
        voxel_size=voxel_size,
        k_neighbors=k_neighbors,
    )

    scene_id = path.stem.replace("_segmentation", "")
    save_path = output_dir / f"{scene_id}_spt.npz"
    np.savez_compressed(
        save_path,
        scene_id=scene_id,
        xyz=xyz,
        rgb=rgb,
        normals=normals.astype(np.float32),
        semantic_labels=semantic_labels,
        direction_labels=direction_labels,
        boundary_scores=boundary_scores,
        semantic_confidence=semantic_confidence,
        **partition,
    )
    return save_path


class SPTSceneDataset(Dataset):
    def __init__(self, scene_paths: list[str], max_superpoints: int | None = None) -> None:
        self.scene_paths = [Path(path) for path in scene_paths]
        self.max_superpoints = max_superpoints

    def __len__(self) -> int:
        return len(self.scene_paths)

    def __getitem__(self, index: int) -> dict[str, torch.Tensor | str]:
        data = np.load(self.scene_paths[index], allow_pickle=True)

        features = data["super_features"].astype(np.float32)
        semantic_labels = data["super_semantic_labels"].astype(np.int64)
        direction_labels = data["super_direction_labels"].astype(np.int64)
        boundary_scores = data["super_boundary_scores"].astype(np.float32)
        confidence = data["super_confidence"].astype(np.float32)
        neighbors = data["neighbors"].astype(np.int64)
        point_to_super = data["point_to_super"].astype(np.int64)

        if self.max_superpoints is not None and features.shape[0] > self.max_superpoints:
            choice = np.random.choice(features.shape[0], size=self.max_superpoints, replace=False)
            choice.sort()
            remap = np.full(features.shape[0], -1, dtype=np.int64)
            remap[choice] = np.arange(choice.shape[0], dtype=np.int64)
            keep_points = np.isin(point_to_super, choice)
            point_to_super = remap[point_to_super[keep_points]]
            features = features[choice]
            semantic_labels = semantic_labels[choice]
            direction_labels = direction_labels[choice]
            boundary_scores = boundary_scores[choice]
            confidence = confidence[choice]
            neighbors = remap[neighbors[choice]]

        wall_mask = semantic_labels == SEMANTIC_NAME_TO_ID["wall"]
        direction_mask = wall_mask & (direction_labels >= 0)

        return {
            "scene_id": str(data["scene_id"]),
            "features": torch.from_numpy(features),
            "semantic_labels": torch.from_numpy(semantic_labels),
            "direction_labels": torch.from_numpy(direction_labels),
            "boundary_scores": torch.from_numpy(boundary_scores),
            "confidence": torch.from_numpy(confidence),
            "neighbors": torch.from_numpy(neighbors),
            "wall_mask": torch.from_numpy(wall_mask),
            "direction_mask": torch.from_numpy(direction_mask),
        }


def collate_single_scene(batch: list[dict[str, torch.Tensor | str]]) -> dict[str, torch.Tensor | str]:
    if len(batch) != 1:
        raise ValueError("Only batch_size=1 is supported for SPTSceneDataset.")
    return batch[0]
