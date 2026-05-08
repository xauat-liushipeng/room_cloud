from __future__ import annotations

import os
import sys
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
import yaml
from hydra import compose, initialize_config_dir
from hydra.utils import instantiate
from omegaconf import OmegaConf
from scipy.spatial import cKDTree

from room_cloud.constants import DIRECTION_NAMES
from room_cloud.io import (
    colorize_directions,
    colorize_semantics,
    read_las,
    save_colored_ply,
    save_json,
    save_npz,
)


PROJECT_ROOT = Path(__file__).resolve().parents[1]
SPT_ROOT = PROJECT_ROOT / "third_party" / "superpoint_transformer"
if str(SPT_ROOT) not in sys.path:
    sys.path.insert(0, str(SPT_ROOT))

from src.data import Data  # noqa: E402
from src.transforms import NAGTo  # noqa: E402,F401
from src.visualization import show  # noqa: E402


@dataclass
class OfficialSPTInferLASConfig:
    checkpoint_path: str
    input_las: str
    output_dir: str
    experiment: str = "semantic/roughrooms_transfer_multitask"
    device: str = "cpu"
    max_points: int = 120000
    html_voxel: float | None = None
    save_lowres_html: bool = True


def _load_yaml(path: str | Path) -> dict:
    with Path(path).open("r", encoding="utf-8") as handle:
        return yaml.safe_load(handle) or {}


def _config(path: str | Path) -> OfficialSPTInferLASConfig:
    return OfficialSPTInferLASConfig(**_load_yaml(path))


def _build_show_data(
    xyz: np.ndarray,
    rgb: np.ndarray,
    semantic_pred: np.ndarray,
    direction_pred: np.ndarray | None,
    boundary_prob: np.ndarray | None,
) -> Data:
    pos = torch.from_numpy(np.asarray(xyz, dtype=np.float32))
    rgb_t = torch.from_numpy(np.asarray(rgb, dtype=np.float32) / 255.0)
    data = Data(pos=pos, pos_offset=torch.zeros_like(pos[0]), rgb=rgb_t)
    data.semantic_pred = torch.from_numpy(semantic_pred.astype(np.int64))
    if direction_pred is not None:
        data.direction_pred = torch.from_numpy(direction_pred.astype(np.int64))
    if boundary_prob is not None:
        data.boundary_prob = torch.from_numpy(boundary_prob.astype(np.float32))
    return data


def _load_train_cfg(experiment: str):
    config_dir = str(SPT_ROOT / "configs")
    os.environ.setdefault("PROJECT_ROOT", str(SPT_ROOT))
    if not OmegaConf.has_resolver("eval"):
        OmegaConf.register_new_resolver("eval", eval)
    with initialize_config_dir(version_base="1.2", config_dir=config_dir):
        return compose(config_name="train.yaml", overrides=[f"experiment={experiment}"])


def _prepare_input_data(input_las: str) -> tuple[np.ndarray, np.ndarray, Data]:
    cloud = read_las(input_las)
    xyz = cloud.xyz.astype(np.float32)
    rgb = cloud.rgb.astype(np.uint8)
    n = xyz.shape[0]
    data = Data(
        pos=torch.from_numpy(xyz),
        pos_offset=torch.zeros(3, dtype=torch.float32),
        rgb=torch.from_numpy(rgb.astype(np.float32) / 255.0),
        y=torch.zeros(n, dtype=torch.long),
        direction=torch.zeros(n, dtype=torch.long),
        boundary_target=torch.zeros(n, dtype=torch.float32),
    )
    return xyz, rgb, data


@torch.no_grad()
def run_infer_official_spt_las(config_path: str | Path) -> dict[str, object]:
    config = _config(config_path)
    output_dir = Path(config.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    cfg = _load_train_cfg(config.experiment)
    datamodule = instantiate(cfg.datamodule)
    model = instantiate(cfg.model)
    model = model._load_from_checkpoint(
        config.checkpoint_path,
        pretrained_ckpt_path=None,
    )
    device = torch.device(config.device)
    model = model.to(device)
    model.eval()

    original_xyz, original_rgb, raw_data = _prepare_input_data(config.input_las)
    nag = datamodule.pre_transform(raw_data)
    if getattr(model.net, "nano", False) and nag.start_i_level == 0:
        nag = nag[1:]
    nag = nag.to(device)
    if datamodule.on_device_val_transform is not None:
        nag = datamodule.on_device_val_transform(nag)

    output = model.forward(nag)
    level1 = nag[1]
    low_xyz = level1.pos.detach().cpu().numpy().astype(np.float32)
    low_semantic = output.semantic_pred().detach().cpu().numpy().astype(np.int32)
    low_direction = output.direction_logits.argmax(dim=1).detach().cpu().numpy().astype(np.int32)
    low_direction = np.where(low_direction == 4, -1, low_direction)
    low_boundary = torch.sigmoid(output.boundary_logits).detach().cpu().numpy().astype(np.float32)

    tree = cKDTree(np.asarray(low_xyz, dtype=np.float64))
    _, nn = tree.query(np.asarray(original_xyz, dtype=np.float64), k=1)
    full_semantic = low_semantic[nn].astype(np.int32)
    full_direction = low_direction[nn].astype(np.int32)
    full_boundary = low_boundary[nn].astype(np.float32)

    stem = Path(config.input_las).stem
    save_npz(
        output_dir / f"{stem}_official_spt_segmentation.npz",
        xyz=original_xyz,
        rgb=original_rgb,
        semantic_labels=full_semantic,
        direction_labels=full_direction,
        boundary_scores=full_boundary,
    )
    save_colored_ply(
        output_dir / f"{stem}_official_spt_semantic.ply",
        original_xyz,
        colorize_semantics(full_semantic),
    )
    save_colored_ply(
        output_dir / f"{stem}_official_spt_direction.ply",
        original_xyz,
        colorize_directions(full_direction),
    )

    fullres_data = _build_show_data(
        xyz=original_xyz,
        rgb=original_rgb,
        semantic_pred=full_semantic,
        direction_pred=full_direction,
        boundary_prob=full_boundary,
    )
    show_kwargs = {
        "path": str(output_dir / f"{stem}_official_spt_fullres.html"),
        "title": f"{stem}_official_spt_fullres",
        "display": False,
        "max_points": config.max_points,
        "keys": ["direction_pred", "boundary_prob"],
    }
    if config.html_voxel is not None:
        show_kwargs["voxel"] = config.html_voxel
    show(fullres_data, **show_kwargs)

    lowres_html = None
    if config.save_lowres_html:
        lowres_data = _build_show_data(
            xyz=low_xyz,
            rgb=np.zeros((low_xyz.shape[0], 3), dtype=np.uint8),
            semantic_pred=low_semantic,
            direction_pred=low_direction,
            boundary_prob=low_boundary,
        )
        lowres_html = output_dir / f"{stem}_official_spt_level1.html"
        show(
            lowres_data,
            path=str(lowres_html),
            title=f"{stem}_official_spt_level1",
            display=False,
            max_points=config.max_points,
            keys=["direction_pred", "boundary_prob"],
        )

    report = {
        "input_las": str(config.input_las),
        "checkpoint_path": str(config.checkpoint_path),
        "experiment": config.experiment,
        "output_dir": str(output_dir),
        "points_original": int(original_xyz.shape[0]),
        "points_level1": int(low_xyz.shape[0]),
        "npz": str(output_dir / f"{stem}_official_spt_segmentation.npz"),
        "semantic_ply": str(output_dir / f"{stem}_official_spt_semantic.ply"),
        "direction_ply": str(output_dir / f"{stem}_official_spt_direction.ply"),
        "fullres_html": str(output_dir / f"{stem}_official_spt_fullres.html"),
        "level1_html": str(lowres_html) if lowres_html is not None else None,
        "direction_labels": DIRECTION_NAMES,
        "transfer": "nearest_neighbor_from_level1_to_original_las",
    }
    save_json(output_dir / f"{stem}_official_spt_report.json", report)
    return report
