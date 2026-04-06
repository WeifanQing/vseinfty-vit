import math

import torch
import torch.nn as nn


class CrossModalGraphEncoder(nn.Module):
    def __init__(self, dim: int = 1024, alpha: float = 0.5):
        super().__init__()
        self.dim = dim
        self.alpha = alpha

        self.vision_proj = nn.Linear(dim, dim)
        self.text_proj = nn.Linear(dim, dim)

        self.vision_norm = nn.LayerNorm(dim)
        self.text_norm = nn.LayerNorm(dim)

    def forward(self, vision_tokens: torch.Tensor, text_tokens: torch.Tensor, text_mask: torch.Tensor = None):
        """
        vision_tokens: [B, Nv, D]
        text_tokens:   [B, Nt, D]
        text_mask:     [B, Nt]
        """
        scale = math.sqrt(self.dim)

        scores = torch.matmul(vision_tokens, text_tokens.transpose(1, 2)) / scale   # [B, Nv, Nt]

        if text_mask is not None:
            mask = text_mask.bool().unsqueeze(1)   # [B, 1, Nt]
            scores_v2t = scores.masked_fill(~mask, -1e4)
        else:
            scores_v2t = scores

        attn_v2t = torch.softmax(scores_v2t, dim=-1)                  # [B, Nv, Nt]
        attn_t2v = torch.softmax(scores.transpose(1, 2), dim=-1)      # [B, Nt, Nv]

        vision_from_text = torch.matmul(attn_v2t, text_tokens)        # [B, Nv, D]
        text_from_vision = torch.matmul(attn_t2v, vision_tokens)      # [B, Nt, D]

        vision_out = self.vision_norm(
            vision_tokens + self.alpha * self.vision_proj(vision_from_text)
        )
        text_out = self.text_norm(
            text_tokens + self.alpha * self.text_proj(text_from_vision)
        )

        if text_mask is not None:
            text_out = text_out * text_mask.unsqueeze(-1).float()

        return vision_out, text_out, attn_v2t, attn_t2v