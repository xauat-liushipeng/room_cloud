from __future__ import annotations

from pathlib import Path
from typing import Iterable

import numpy as np
import torch


def set_seed(seed: int) -> None:
    np.random.seed(seed)
    torch.manual_seed(seed)


def ensure_dir(path: str | Path) -> Path:
    directory = Path(path)
    directory.mkdir(parents=True, exist_ok=True)
    return directory


def np_to_torch(array: np.ndarray, dtype: torch.dtype | None = None) -> torch.Tensor:
    tensor = torch.from_numpy(array)
    return tensor.to(dtype=dtype) if dtype is not None else tensor


def scatter_mean(features: torch.Tensor, index: torch.Tensor, dim_size: int) -> torch.Tensor:
    out = torch.zeros((dim_size, features.shape[1]), dtype=features.dtype, device=features.device)
    counts = torch.zeros((dim_size, 1), dtype=features.dtype, device=features.device)
    out.index_add_(0, index, features)
    counts.index_add_(0, index, torch.ones((index.shape[0], 1), dtype=features.dtype, device=features.device))
    return out / counts.clamp_min(1.0)


def scatter_sum(values: torch.Tensor, index: torch.Tensor, dim_size: int) -> torch.Tensor:
    out = torch.zeros((dim_size,), dtype=values.dtype, device=values.device)
    out.index_add_(0, index, values)
    return out


def gather_paths(items: Iterable[str]) -> list[str]:
    return [str(Path(item)) for item in items]
