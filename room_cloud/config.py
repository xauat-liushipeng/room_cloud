from __future__ import annotations

from dataclasses import MISSING, dataclass, field, fields, is_dataclass
from pathlib import Path
from typing import Any, TypeVar

import yaml

T = TypeVar("T")


@dataclass
class PreprocessConfig:
    voxel_size: float = 0.05
    max_points: int | None = 900000
    remove_statistical_outliers: bool = True
    outlier_nb_neighbors: int = 24
    outlier_std_ratio: float = 2.0


@dataclass
class NormalConfig:
    radius: float = 0.18
    max_nn: int = 32


@dataclass
class SemanticConfig:
    horizontal_normal_z: float = 0.92
    vertical_normal_z: float = 0.25
    floor_percentile: float = 0.10
    ceiling_percentile: float = 0.90
    floor_band: float = 0.18
    ceiling_band: float = 0.18


@dataclass
class DirectionConfig:
    num_bins: int = 4
    histogram_bins: int = 180
    min_wall_points: int = 5000


@dataclass
class PlaneConfig:
    distance_threshold: float = 0.03
    ransac_n: int = 3
    num_iterations: int = 1200
    min_plane_points: int = 1500
    max_planes: int = 64
    dbscan_eps: float = 0.20
    dbscan_min_points: int = 120
    vertical_normal_z_max: float = 0.25
    assign_unclustered_to_nearest: bool = True


@dataclass
class BoundaryConfig:
    radius: float = 0.14
    min_foreign_ratio: float = 0.20
    chunk_size: int = 20000


@dataclass
class BIMConfig:
    mesh_path: str | None = None
    run_alignment: bool = False
    sample_points: int = 200000
    icp_distance_threshold: float = 0.30


@dataclass
class EvaluationConfig:
    reference_root: str | None = None
    match_radius: float = 0.05


@dataclass
class PipelineConfig:
    input_path: str
    output_dir: str
    sample_seed: int = 42
    preprocess: PreprocessConfig = field(default_factory=PreprocessConfig)
    normals: NormalConfig = field(default_factory=NormalConfig)
    semantics: SemanticConfig = field(default_factory=SemanticConfig)
    direction: DirectionConfig = field(default_factory=DirectionConfig)
    planes: PlaneConfig = field(default_factory=PlaneConfig)
    boundary: BoundaryConfig = field(default_factory=BoundaryConfig)
    bim: BIMConfig = field(default_factory=BIMConfig)
    evaluation: EvaluationConfig = field(default_factory=EvaluationConfig)

    @property
    def input_name(self) -> str:
        return Path(self.input_path).stem


def _dataclass_from_dict(cls: type[T], data: dict[str, Any]) -> T:
    kwargs: dict[str, Any] = {}
    for field_info in fields(cls):
        key = field_info.name
        if key not in data:
            continue
        value = data[key]
        if field_info.default_factory is not MISSING:
            default_value = field_info.default_factory()
        elif field_info.default is not MISSING:
            default_value = field_info.default
        else:
            default_value = None

        if is_dataclass(default_value) and isinstance(value, dict):
            kwargs[key] = _dataclass_from_dict(type(default_value), value)
        else:
            kwargs[key] = value
    return cls(**kwargs)


def load_config(path: str | Path) -> PipelineConfig:
    with Path(path).open("r", encoding="utf-8") as handle:
        raw = yaml.safe_load(handle) or {}
    config = _dataclass_from_dict(PipelineConfig, raw)
    config.output_dir = str(Path(config.output_dir))
    return config
