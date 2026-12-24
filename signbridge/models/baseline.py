"""Baseline Conv1D + BiGRU classifier for isolated ASL sign recognition."""

from __future__ import annotations

import torch
import torch.nn as nn


class SignConvGRU(nn.Module):
    """Compact temporal encoder with masked mean pooling."""

    def __init__(
        self,
        in_features: int = 570,
        hidden_dim: int = 256,
        num_classes: int = 250,
        dropout: float = 0.3,
    ) -> None:
        super().__init__()
        self.proj = nn.Sequential(
            nn.Linear(in_features, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
        )
        self.conv = nn.Sequential(
            nn.Conv1d(hidden_dim, hidden_dim, kernel_size=3, padding=1),
            nn.BatchNorm1d(hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Conv1d(hidden_dim, hidden_dim, kernel_size=3, padding=1),
            nn.BatchNorm1d(hidden_dim),
            nn.GELU(),
        )
        self.gru = nn.GRU(
            input_size=hidden_dim,
            hidden_size=hidden_dim // 2,
            num_layers=2,
            batch_first=True,
            bidirectional=True,
            dropout=dropout,
        )
        self.head = nn.Sequential(
            nn.LayerNorm(hidden_dim),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, num_classes),
        )

    def forward(self, x: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        # x: (B, T, D), mask: (B, T)
        h = self.proj(x)
        h_conv = self.conv(h.transpose(1, 2)).transpose(1, 2)
        h = h + h_conv
        h_gru, _ = self.gru(h)
        h = h + h_gru

        # Masked mean pooling over valid frames
        weights = mask.unsqueeze(-1).to(h.dtype)
        denom = weights.sum(dim=1).clamp(min=1.0)
        pooled = (h * weights).sum(dim=1) / denom
        logits: torch.Tensor = self.head(pooled)
        return logits