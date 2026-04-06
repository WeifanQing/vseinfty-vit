import torch
import torch.nn as nn


class TokenGlobalFusion(nn.Module):
    def __init__(self, pool: str = "max"):
        super().__init__()
        assert pool in ["max", "mean"]
        self.pool = pool

    def pool_tokens(self, x: torch.Tensor, mask: torch.Tensor = None) -> torch.Tensor:
        if mask is None:
            if self.pool == "max":
                return x.max(dim=1).values
            return x.mean(dim=1)

        mask = mask.bool().unsqueeze(-1)  # [B, T, 1]

        if self.pool == "max":
            x = x.masked_fill(~mask, -1e4)
            return x.max(dim=1).values

        x = x * mask.float()
        denom = mask.float().sum(dim=1).clamp(min=1.0)
        return x.sum(dim=1) / denom

    def forward(
        self,
        tokens: torch.Tensor,
        enhanced_tokens: torch.Tensor,
        mask: torch.Tensor = None,
    ):
        global_base = self.pool_tokens(tokens, mask)
        global_mem = self.pool_tokens(enhanced_tokens, mask)
        fused = torch.cat([global_base, global_mem], dim=-1)
        return fused, global_base, global_mem