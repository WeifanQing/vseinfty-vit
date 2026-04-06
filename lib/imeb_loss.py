import torch
import torch.nn as nn
import torch.nn.functional as F


def l2norm(x: torch.Tensor, dim: int = -1):
    return F.normalize(x, p=2, dim=dim)


class ContrastiveRankingLoss(nn.Module):
    def __init__(self, margin: float = 0.2, max_violation: bool = False):
        super().__init__()
        self.margin = margin
        self.max_violation = max_violation

    def forward(self, img_emb: torch.Tensor, txt_emb: torch.Tensor):
        img_emb = l2norm(img_emb)
        txt_emb = l2norm(txt_emb)

        scores = torch.matmul(img_emb, txt_emb.t())   # [B, B]
        diagonal = scores.diag().view(img_emb.size(0), 1)

        cost_s = (self.margin + scores - diagonal).clamp(min=0)
        cost_im = (self.margin + scores - diagonal.t()).clamp(min=0)

        mask = torch.eye(scores.size(0), device=scores.device).bool()
        cost_s = cost_s.masked_fill(mask, 0)
        cost_im = cost_im.masked_fill(mask, 0)

        if self.max_violation:
            cost_s = cost_s.max(dim=1)[0]
            cost_im = cost_im.max(dim=0)[0]

        loss = cost_s.sum() + cost_im.sum()
        return loss, scores