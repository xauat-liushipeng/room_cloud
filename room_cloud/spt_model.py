from __future__ import annotations

import math

import torch
from torch import nn


class NeighborAttentionLayer(nn.Module):
    def __init__(self, hidden_dim: int, num_heads: int, dropout: float) -> None:
        super().__init__()
        if hidden_dim % num_heads != 0:
            raise ValueError("hidden_dim must be divisible by num_heads.")

        self.hidden_dim = hidden_dim
        self.num_heads = num_heads
        self.head_dim = hidden_dim // num_heads

        self.query = nn.Linear(hidden_dim, hidden_dim)
        self.key = nn.Linear(hidden_dim, hidden_dim)
        self.value = nn.Linear(hidden_dim, hidden_dim)
        self.pos_mlp = nn.Sequential(
            nn.Linear(3, hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, hidden_dim),
        )
        self.out = nn.Linear(hidden_dim, hidden_dim)
        self.norm1 = nn.LayerNorm(hidden_dim)
        self.norm2 = nn.LayerNorm(hidden_dim)
        self.ffn = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim * 4),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim * 4, hidden_dim),
        )
        self.dropout = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor, neighbors: torch.Tensor, positions: torch.Tensor) -> torch.Tensor:
        n_nodes, _ = x.shape
        safe_neighbors = neighbors.clamp_min(0)
        neighbor_x = x[safe_neighbors]
        rel_pos = positions[safe_neighbors] - positions[:, None, :]
        mask = neighbors >= 0

        q = self.query(x).view(n_nodes, self.num_heads, self.head_dim)
        k = self.key(neighbor_x).view(n_nodes, neighbors.shape[1], self.num_heads, self.head_dim)
        v = self.value(neighbor_x).view(n_nodes, neighbors.shape[1], self.num_heads, self.head_dim)
        pos_bias = self.pos_mlp(rel_pos).view(n_nodes, neighbors.shape[1], self.num_heads, self.head_dim)

        logits = ((q[:, None, :, :] * (k + pos_bias)).sum(dim=-1)) / math.sqrt(self.head_dim)
        logits = logits.masked_fill(~mask[:, :, None], -1e4)
        attn = torch.softmax(logits, dim=1)
        attn = self.dropout(attn)
        message = (attn[..., None] * (v + pos_bias)).sum(dim=1).reshape(n_nodes, self.hidden_dim)

        x = self.norm1(x + self.out(message))
        x = self.norm2(x + self.ffn(x))
        return x


class SPTSegmenter(nn.Module):
    def __init__(
        self,
        input_dim: int,
        hidden_dim: int,
        num_heads: int,
        num_layers: int,
        num_semantic_classes: int,
        num_direction_classes: int,
        dropout: float = 0.1,
    ) -> None:
        super().__init__()
        self.input_proj = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, hidden_dim),
        )
        self.layers = nn.ModuleList(
            [NeighborAttentionLayer(hidden_dim=hidden_dim, num_heads=num_heads, dropout=dropout) for _ in range(num_layers)]
        )
        self.semantic_head = nn.Sequential(nn.LayerNorm(hidden_dim), nn.Linear(hidden_dim, num_semantic_classes))
        self.direction_head = nn.Sequential(nn.LayerNorm(hidden_dim), nn.Linear(hidden_dim, num_direction_classes))
        self.boundary_head = nn.Sequential(nn.LayerNorm(hidden_dim), nn.Linear(hidden_dim, 1))

    def forward(self, features: torch.Tensor, neighbors: torch.Tensor) -> dict[str, torch.Tensor]:
        positions = features[:, :3]
        x = self.input_proj(features)
        for layer in self.layers:
            x = layer(x, neighbors, positions)
        return {
            "semantic_logits": self.semantic_head(x),
            "direction_logits": self.direction_head(x),
            "boundary_logits": self.boundary_head(x).squeeze(-1),
            "embeddings": x,
        }
