from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable

import laspy
import numpy as np
import open3d as o3d

from room_cloud.constants import DIRECTION_COLORS, SEMANTIC_COLORS, semantic_from_filename


@dataclass
class PointCloudData:
    xyz: np.ndarray
    rgb: np.ndarray
    source_path: str


def read_las(path: str | Path) -> PointCloudData:
    las = laspy.read(path)
    xyz = np.column_stack((las.x, las.y, las.z)).astype(np.float32)

    if hasattr(las, "red") and hasattr(las, "green") and hasattr(las, "blue"):
        rgb = np.column_stack((las.red, las.green, las.blue)).astype(np.float32)
        if rgb.max(initial=0) > 255:
            rgb = np.clip(rgb / 256.0, 0, 255)
        rgb = rgb.astype(np.uint8)
    else:
        rgb = np.zeros((xyz.shape[0], 3), dtype=np.uint8)

    return PointCloudData(xyz=xyz, rgb=rgb, source_path=str(path))


def make_point_cloud(xyz: np.ndarray, rgb: np.ndarray | None = None) -> o3d.geometry.PointCloud:
    cloud = o3d.geometry.PointCloud()
    cloud.points = o3d.utility.Vector3dVector(np.asarray(xyz, dtype=np.float64))
    if rgb is not None:
        rgb_float = np.asarray(rgb, dtype=np.float64)
        if rgb_float.max(initial=0.0) > 1.0:
            rgb_float = rgb_float / 255.0
        cloud.colors = o3d.utility.Vector3dVector(rgb_float)
    return cloud


def ensure_dir(path: str | Path) -> Path:
    output = Path(path)
    output.mkdir(parents=True, exist_ok=True)
    return output


def save_json(path: str | Path, payload: dict) -> None:
    with Path(path).open("w", encoding="utf-8") as handle:
        json.dump(payload, handle, ensure_ascii=False, indent=2)


def save_npz(path: str | Path, **arrays: np.ndarray) -> None:
    np.savez_compressed(path, **arrays)


def colorize_semantics(labels: np.ndarray) -> np.ndarray:
    colors = np.zeros((labels.shape[0], 3), dtype=np.float32)
    for label, color in SEMANTIC_COLORS.items():
        colors[labels == label] = np.asarray(color, dtype=np.float32)
    return colors


def colorize_directions(labels: np.ndarray) -> np.ndarray:
    colors = np.zeros((labels.shape[0], 3), dtype=np.float32)
    for label, color in DIRECTION_COLORS.items():
        colors[labels == label] = np.asarray(color, dtype=np.float32)
    return colors


def save_colored_ply(path: str | Path, xyz: np.ndarray, colors: np.ndarray) -> None:
    cloud = make_point_cloud(xyz, colors)
    o3d.io.write_point_cloud(str(path), cloud, write_ascii=False)


def iter_labeled_txt_files(root: str | Path) -> Iterable[Path]:
    for path in sorted(Path(root).rglob("*.txt")):
        if path.name.startswith("."):
            continue
        yield path


def read_reference_labels(root: str | Path) -> dict[str, np.ndarray]:
    xyz_list: list[np.ndarray] = []
    semantic_list: list[np.ndarray] = []
    instance_list: list[np.ndarray] = []
    instance_counter = 0

    for txt_path in iter_labeled_txt_files(root):
        stem = txt_path.stem
        semantic_id = semantic_from_filename(stem)
        points = np.loadtxt(txt_path, dtype=np.float32, usecols=(0, 1, 2))
        if points.ndim == 1:
            points = points[None, :]
        xyz_list.append(points)
        semantic_list.append(np.full(points.shape[0], semantic_id, dtype=np.int32))
        instance_value = instance_counter if semantic_id == 3 else -1
        instance_list.append(np.full(points.shape[0], instance_value, dtype=np.int32))
        if semantic_id == 3:
            instance_counter += 1

    if not xyz_list:
        raise FileNotFoundError(f"No labeled txt files found under {root}")

    return {
        "xyz": np.concatenate(xyz_list, axis=0),
        "semantic": np.concatenate(semantic_list, axis=0),
        "instance": np.concatenate(instance_list, axis=0),
    }
