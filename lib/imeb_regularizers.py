import torch
import torch.nn.functional as F


def diversity_loss(memory: torch.Tensor) -> torch.Tensor:
    """
    memory: [N, D]
    希望不同 memory item 彼此不要太相似
    """
    mem = F.normalize(memory, dim=-1)
    sim = torch.matmul(mem, mem.t())  # [N, N]

    n = sim.size(0)
    eye = torch.eye(n, device=sim.device, dtype=torch.bool)

    off_diag = sim.masked_select(~eye)
    loss = off_diag.pow(2).mean()
    return loss


def uniformity_loss(weights: torch.Tensor) -> torch.Tensor:
    """
    weights: [B, T, N]
    希望 memory item 的使用不要过度集中
    """
    usage = weights.mean(dim=(0, 1))          # [N]
    target = torch.full_like(usage, 1.0 / usage.numel())
    loss = F.mse_loss(usage, target)
    return loss