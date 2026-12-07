"""Hybrid 1D-CNN: learns patterns from 30 cycles of raw sensors and combines them
with simple trend features (last value, mean and slope of each sensor)."""

from __future__ import annotations

import torch
from torch import nn


class RULNet(nn.Module):
    def __init__(self, n_sensors: int = 14, n_features: int = 42, channels: int = 64, dropout: float = 0.2):
        super().__init__()
        self.conv = nn.Sequential(
            nn.Conv1d(n_sensors, 32, kernel_size=5, padding=2),
            nn.ReLU(),
            nn.Conv1d(32, channels, kernel_size=5, padding=2),
            nn.ReLU(),
            nn.AdaptiveAvgPool1d(1),
            nn.Flatten(),
        )
        self.features = nn.Sequential(nn.Linear(n_features, 64), nn.ReLU())
        self.head = nn.Sequential(nn.Dropout(dropout), nn.Linear(channels + 64, 64), nn.ReLU(), nn.Linear(64, 1))

    def forward(self, window: torch.Tensor, features: torch.Tensor) -> torch.Tensor:
        """window: (batch, cycles, sensors); features: (batch, 3 * sensors)."""
        z = torch.cat([self.conv(window.transpose(1, 2)), self.features(features)], dim=1)
        return self.head(z).squeeze(-1)
