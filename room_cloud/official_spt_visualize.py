from __future__ import annotations

import sys
from dataclasses import dataclass
from pathlib import Path

import h5py
import numpy as np
import torch
import yaml
from scipy.spatial import cKDTree

from room_cloud.constants import DIRECTION_NAMES, ID_TO_SEMANTIC_NAME, SEMANTIC_COLORS
from room_cloud.io import colorize_directions, colorize_semantics, save_colored_ply, save_json


PROJECT_ROOT = Path(__file__).resolve().parents[1]
SPT_ROOT = PROJECT_ROOT / "third_party" / "superpoint_transformer"
if str(SPT_ROOT) not in sys.path:
    sys.path.insert(0, str(SPT_ROOT))

from src.data import Data, NAG  # noqa: E402
from src.datasets.roughrooms import read_rough_room  # noqa: E402
from src.visualization import show  # noqa: E402


@dataclass
class OfficialSPTVisualizationConfig:
    prediction_h5: str
    output_dir: str
    dataset: str = "roughrooms"
    title: str | None = None
    max_points: int = 120000
    voxel: float | None = None
    raw_room_dir: str | None = None


def _load_yaml(path: str | Path) -> dict:
    with Path(path).open("r", encoding="utf-8") as handle:
        return yaml.safe_load(handle) or {}


def _config(path: str | Path) -> OfficialSPTVisualizationConfig:
    return OfficialSPTVisualizationConfig(**_load_yaml(path))


def _saved_start_level(path: Path) -> int:
    with h5py.File(path, "r") as handle:
        return int(handle.attrs.get("start_i_level", 0))


def _semantic_class_names(dataset: str) -> list[str]:
    dataset = dataset.lower()
    if dataset == "roughrooms":
        return [ID_TO_SEMANTIC_NAME[i] for i in sorted(ID_TO_SEMANTIC_NAME)]
    if dataset == "s3dis":
        from src.datasets.s3dis_config import CLASS_NAMES
        return list(CLASS_NAMES[:-1])
    raise ValueError(f"Unsupported dataset for visualization: {dataset}")


def _semantic_class_colors(dataset: str) -> list[list[int]]:
    dataset = dataset.lower()
    if dataset == "roughrooms":
        colors = []
        for i in sorted(ID_TO_SEMANTIC_NAME):
            color = np.asarray(SEMANTIC_COLORS[i], dtype=np.float32)
            colors.append(np.round(color * 255).astype(np.uint8).tolist())
        return colors
    if dataset == "s3dis":
        from src.datasets.s3dis_config import CLASS_COLORS
        return np.asarray(CLASS_COLORS[:-1], dtype=np.uint8).tolist()
    raise ValueError(f"Unsupported dataset for visualization: {dataset}")


def _colorize_semantics_by_dataset(labels: np.ndarray, dataset: str) -> np.ndarray:
    dataset = dataset.lower()
    if dataset == "roughrooms":
        return colorize_semantics(labels)
    if dataset == "s3dis":
        palette = np.asarray(_semantic_class_colors(dataset), dtype=np.float32) / 255.0
        colors = np.zeros((labels.shape[0], 3), dtype=np.float32)
        valid = (labels >= 0) & (labels < palette.shape[0])
        colors[valid] = palette[labels[valid]]
        return colors
    raise ValueError(f"Unsupported dataset for visualization: {dataset}")


def _build_show_data(
    xyz: np.ndarray,
    rgb: np.ndarray | None,
    semantic_pred: np.ndarray,
    direction_pred: np.ndarray | None,
    boundary_prob: np.ndarray | None,
) -> Data:
    pos = torch.from_numpy(np.asarray(xyz, dtype=np.float32))
    data_kwargs = {
        "pos": pos,
        "pos_offset": torch.zeros_like(pos[0]),
    }
    if rgb is not None:
        data_kwargs["rgb"] = torch.from_numpy(np.asarray(rgb, dtype=np.float32))
    data = Data(**data_kwargs)
    data.semantic_pred = torch.from_numpy(semantic_pred.astype(np.int64))
    if direction_pred is not None:
        data.direction_pred = torch.from_numpy(direction_pred.astype(np.int64))
    if boundary_prob is not None:
        data.boundary_prob = torch.from_numpy(boundary_prob.astype(np.float32))
    return data


def _transfer_to_full_resolution(
    low_xyz: np.ndarray,
    low_semantic_pred: np.ndarray,
    low_direction_pred: np.ndarray | None,
    low_boundary_prob: np.ndarray | None,
    raw_room_dir: str,
) -> dict[str, np.ndarray]:
    raw_data = read_rough_room(raw_room_dir)
    raw_xyz = raw_data.pos.detach().cpu().numpy().astype(np.float32)
    raw_rgb = raw_data.rgb.detach().cpu().numpy().astype(np.float32)

    tree = cKDTree(np.asarray(low_xyz, dtype=np.float64))
    _, nn = tree.query(np.asarray(raw_xyz, dtype=np.float64), k=1)

    transferred = {
        "xyz": raw_xyz,
        "rgb": raw_rgb,
        "semantic_pred": low_semantic_pred[nn].astype(np.int32),
        "direction_pred": low_direction_pred[nn].astype(np.int32) if low_direction_pred is not None else None,
        "boundary_prob": low_boundary_prob[nn].astype(np.float32) if low_boundary_prob is not None else None,
    }
    return transferred


def run_visualize_official_spt(config_path: str | Path) -> dict[str, object]:
    config = _config(config_path)
    dataset = config.dataset.lower()
    output_dir = Path(config.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    prediction_path = Path(config.prediction_h5)
    lowest_level = _saved_start_level(prediction_path)
    nag = NAG.load(str(prediction_path), low=lowest_level, non_fp_to_long=True)
    data = nag[lowest_level]

    xyz = data.pos.detach().cpu().numpy()
    semantic_pred = getattr(data, "semantic_pred", None)
    if semantic_pred is None:
        raise ValueError(f"No 'semantic_pred' found at level {lowest_level} in {prediction_path}")
    semantic_pred_np = semantic_pred.detach().cpu().numpy().astype(np.int32)

    direction_pred = getattr(data, "direction_pred", None)
    boundary_prob = getattr(data, "boundary_prob", None)
    direction_pred_np = None
    if direction_pred is not None:
        direction_pred_np = direction_pred.detach().cpu().numpy().astype(np.int32)
        direction_pred_np = np.where(direction_pred_np == 4, -1, direction_pred_np)

    boundary_prob_np = None
    if boundary_prob is not None:
        boundary_prob_np = boundary_prob.detach().cpu().numpy().astype(np.float32)

    stem = prediction_path.stem
    title = config.title or stem
    html_path = output_dir / f"{stem}.html"
    semantic_ply = output_dir / f"{stem}_semantic_pred.ply"
    save_colored_ply(semantic_ply, xyz, _colorize_semantics_by_dataset(semantic_pred_np, dataset))

    direction_ply = None
    extra_keys: list[str] = []
    if direction_pred_np is not None:
        direction_ply = output_dir / f"{stem}_direction_pred.ply"
        save_colored_ply(direction_ply, xyz, colorize_directions(direction_pred_np))
        extra_keys.append("direction_pred")

    if boundary_prob_np is not None:
        extra_keys.append("boundary_prob")

    show_kwargs = {
        "path": str(html_path),
        "title": title,
        "display": False,
        "max_points": config.max_points,
        "keys": extra_keys,
        "class_names": _semantic_class_names(dataset),
        "class_colors": _semantic_class_colors(dataset),
    }
    if config.voxel is not None:
        show_kwargs["voxel"] = config.voxel

    show(data, **show_kwargs)

    fullres_report = None
    if config.raw_room_dir:
        transferred = _transfer_to_full_resolution(
            low_xyz=xyz,
            low_semantic_pred=semantic_pred_np,
            low_direction_pred=direction_pred_np,
            low_boundary_prob=boundary_prob_np,
            raw_room_dir=config.raw_room_dir,
        )
        fullres_stem = f"{stem}_fullres"
        fullres_html = output_dir / f"{fullres_stem}.html"
        fullres_semantic_ply = output_dir / f"{fullres_stem}_semantic_pred.ply"
        save_colored_ply(
            fullres_semantic_ply,
            transferred["xyz"],
            _colorize_semantics_by_dataset(transferred["semantic_pred"], dataset),
        )

        fullres_direction_ply = None
        fullres_keys: list[str] = []
        if transferred["direction_pred"] is not None:
            fullres_direction_ply = output_dir / f"{fullres_stem}_direction_pred.ply"
            save_colored_ply(
                fullres_direction_ply,
                transferred["xyz"],
                colorize_directions(transferred["direction_pred"]),
            )
            fullres_keys.append("direction_pred")
        if transferred["boundary_prob"] is not None:
            fullres_keys.append("boundary_prob")

        fullres_data = _build_show_data(
            xyz=transferred["xyz"],
            rgb=transferred["rgb"],
            semantic_pred=transferred["semantic_pred"],
            direction_pred=transferred["direction_pred"],
            boundary_prob=transferred["boundary_prob"],
        )
        fullres_show_kwargs = {
            "path": str(fullres_html),
            "title": f"{title}_fullres",
            "display": False,
            "max_points": config.max_points,
            "keys": fullres_keys,
            "class_names": _semantic_class_names(dataset),
            "class_colors": _semantic_class_colors(dataset),
        }
        if config.voxel is not None:
            fullres_show_kwargs["voxel"] = config.voxel
        show(fullres_data, **fullres_show_kwargs)

        fullres_report = {
            "raw_room_dir": str(config.raw_room_dir),
            "html": str(fullres_html),
            "semantic_ply": str(fullres_semantic_ply),
            "direction_ply": str(fullres_direction_ply) if fullres_direction_ply is not None else None,
            "points": int(transferred["xyz"].shape[0]),
            "transfer": "nearest_neighbor_from_level1",
        }

    report = {
        "prediction_h5": str(prediction_path),
        "dataset": dataset,
        "html": str(html_path),
        "semantic_ply": str(semantic_ply),
        "direction_ply": str(direction_ply) if direction_ply is not None else None,
        "points": int(xyz.shape[0]),
        "visualized_level": int(lowest_level),
        "has_direction": direction_pred_np is not None,
        "has_boundary": boundary_prob_np is not None,
        "direction_labels": DIRECTION_NAMES,
        "full_resolution": fullres_report,
    }
    save_json(output_dir / f"{stem}_viz_report.json", report)
    return report
