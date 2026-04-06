import math

import torch
import torch.nn as nn
import torch.nn.functional as F


class PatchGraphEncoder(nn.Module):
    def __init__(self, dim: int = 1024, grid_size: int = 16, alpha: float = 0.5):
        super().__init__()
        self.dim = dim
        self.grid_size = grid_size
        self.alpha = alpha

        self.proj = nn.Linear(dim, dim)
        self.norm = nn.LayerNorm(dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        x: [B, T, D], T should be grid_size * grid_size
        return: [B, T, D]
        """
        b, t, d = x.shape

        if d != self.dim:
            raise ValueError(f"expected dim={self.dim}, got {d}")

        if t != self.grid_size * self.grid_size:
            raise ValueError(
                f"expected token num={self.grid_size * self.grid_size}, got {t}"
            )

        h = w = self.grid_size

        grid = x.view(b, h, w, d).permute(0, 3, 1, 2)   # [B, D, H, W]

        neighbor = F.avg_pool2d(
            grid,
            kernel_size=3,
            stride=1,
            padding=1,
        )  # [B, D, H, W]

        neighbor = neighbor.permute(0, 2, 3, 1).contiguous().view(b, t, d)  # [B, T, D]
        neighbor = self.proj(neighbor)

        out = x + self.alpha * neighbor
        out = self.norm(out)
        return out