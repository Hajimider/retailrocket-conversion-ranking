"""Small PyTorch models used by the RetailRocket experiment."""

from __future__ import annotations

import torch
from torch import nn


class MLP(nn.Module):
    def __init__(self, input_dim: int) -> None:
        super().__init__()
        self.network = nn.Sequential(
            nn.Linear(input_dim, 128), nn.ReLU(), nn.Dropout(0.2),
            nn.Linear(128, 64), nn.ReLU(), nn.Linear(64, 1),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.network(x).squeeze(1)


class DeepFM(nn.Module):
    def __init__(self, input_dim: int, factors: int = 8) -> None:
        super().__init__()
        self.linear = nn.Linear(input_dim, 1)
        self.factors = nn.Parameter(torch.randn(input_dim, factors) * 0.01)
        self.deep = nn.Sequential(nn.Linear(input_dim, 128), nn.ReLU(), nn.Dropout(0.2), nn.Linear(128, 1))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        summed = x @ self.factors
        fm = 0.5 * (summed.square() - x.square() @ self.factors.square()).sum(1)
        return self.linear(x).squeeze(1) + fm + self.deep(x).squeeze(1)
