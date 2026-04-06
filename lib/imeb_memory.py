import torch
import torch.nn as nn
import torch.nn.functional as F


class SimpleMemoryBank(nn.Module):
    def __init__(self, num_items: int = 20, dim: int = 1024, momentum: float = 0.9):
        super().__init__()
        self.num_items = num_items
        self.dim = dim
        self.momentum = momentum

        self.memory = nn.Parameter(torch.randn(num_items, dim))
        nn.init.xavier_uniform_(self.memory)

    def read(self, x: torch.Tensor):
        """
        x: [B, T, D]
        return:
            enhanced: [B, T, D]
            weights:  [B, T, N]
        """
        x_norm = F.normalize(x, dim=-1)                 # [B, T, D]
        mem_norm = F.normalize(self.memory, dim=-1)     # [N, D]

        scores = torch.matmul(x_norm, mem_norm.t())     # [B, T, N]
        weights = F.softmax(scores, dim=-1)             # [B, T, N]
        readout = torch.matmul(weights, self.memory)    # [B, T, D]

        enhanced = x + readout
        return enhanced, weights

    @torch.no_grad()
    @torch.no_grad()
    def update(self, x: torch.Tensor, weights: torch.Tensor):
        """
        x: [B, T, D]
        weights: [B, T, N]
        soft update: 每个 memory item 都按权重接收当前 batch 的信息
        """
        x_flat = x.reshape(-1, x.size(-1))                 # [B*T, D]
        w_flat = weights.reshape(-1, weights.size(-1))     # [B*T, N]

        # 每个 memory item 的总使用量: [N]
        usage = w_flat.sum(dim=0)

        # 每个 memory item 接收到的加权 token 和: [N, D]
        weighted_sum = torch.matmul(w_flat.t(), x_flat)

        # 防止除零
        denom = usage.unsqueeze(-1).clamp(min=1e-6)

        # 每个 memory item 对应的加权平均 token: [N, D]
        token_mean = weighted_sum / denom

        # 只更新被真正用到的 memory item
        valid = usage > 1e-6
        if valid.any():
            self.memory.data[valid] = (
                self.momentum * self.memory.data[valid]
                + (1.0 - self.momentum) * token_mean[valid]
            )

        self.memory.data = F.normalize(self.memory.data, dim=-1)

    def forward(self, x: torch.Tensor, update: bool = False):
        enhanced, weights = self.read(x)

        if update and self.training:
            self.update(x.detach(), weights.detach())

        return enhanced, weights