import torch
import torch.nn as nn

from lib.clip_backbones import CLIPTextLocalEncoder, CLIPVisionLocalEncoder
from lib.imeb_proj import TextProjection
from lib.imeb_memory import SimpleMemoryBank
from lib.imeb_fusion import TokenGlobalFusion
from lib.imeb_loss import ContrastiveRankingLoss
from lib.patch_graph import PatchGraphEncoder
from lib.cross_modal_graph import CrossModalGraphEncoder
from lib.imeb_regularizers import diversity_loss, uniformity_loss


class IMEBViTModel(nn.Module):
    def __init__(
        self,
        clip_path: str,
        embed_dim: int = 1024,
        memory_items: int = 20,
        margin: float = 0.2,
        lambda_d: float = 0.10,
        lambda_u: float = 0.15,
    ):
        super().__init__()

        self.vision_encoder = CLIPVisionLocalEncoder(
            clip_path,
            local_files_only=True,
            patch_only=True,
        )

        self.text_encoder = CLIPTextLocalEncoder(
            clip_path,
            local_files_only=True,
            keep_special_tokens=False,
        )

        self.text_proj = TextProjection(
            in_dim=768,
            out_dim=embed_dim,
        )

        self.vision_memory = SimpleMemoryBank(
            num_items=memory_items,
            dim=embed_dim,
        )

        self.text_memory = SimpleMemoryBank(
            num_items=memory_items,
            dim=embed_dim,
        )

        self.vision_fusion = TokenGlobalFusion(pool="max")
        self.text_fusion = TokenGlobalFusion(pool="max")

        self.criterion = ContrastiveRankingLoss(
            margin=margin,
            max_violation=False,
        )
        self.patch_graph = PatchGraphEncoder(
            dim=embed_dim,
            grid_size=16,
            alpha=0.5,
        )
        self.cross_modal_graph = CrossModalGraphEncoder(
            dim=embed_dim,
            alpha=0.5,
        )
        self.lambda_d = lambda_d
        self.lambda_u = lambda_u

    def forward_tokens(
        self,
        pixel_values,
        input_ids,
        attention_mask,
        use_cross_modal_graph=None,
        update_memory=None,
    ):
        vision_tokens = self.vision_encoder(pixel_values)
        vision_tokens = self.patch_graph(vision_tokens)

        text_tokens, text_mask = self.text_encoder(input_ids, attention_mask)
        text_tokens = self.text_proj(text_tokens)

        if use_cross_modal_graph is None:
            use_cross_modal_graph = self.training

        if update_memory is None:
            update_memory = self.training

        if use_cross_modal_graph:
            vision_tokens, text_tokens, attn_v2t, attn_t2v = self.cross_modal_graph(
                vision_tokens,
                text_tokens,
                text_mask,
            )
        else:
            attn_v2t, attn_t2v = None, None

        vision_enhanced, vision_weights = self.vision_memory(
            vision_tokens,
            update=update_memory,
        )
        text_enhanced, text_weights = self.text_memory(
            text_tokens,
            update=update_memory,
        )
        
        vision_fused, vision_base, vision_mem = self.vision_fusion(
            vision_tokens,
            vision_enhanced,
        )
        text_fused, text_base, text_mem = self.text_fusion(
            text_tokens,
            text_enhanced,
            text_mask,
        )

        return {
            "vision_tokens": vision_tokens,
            "text_tokens": text_tokens,
            "text_mask": text_mask,
            "vision_weights": vision_weights,
            "text_weights": text_weights,
            "vision_fused": vision_fused,
            "text_fused": text_fused,
            "vision_base": vision_base,
            "vision_mem": vision_mem,
            "text_base": text_base,
            "text_mem": text_mem,
            "attn_v2t": attn_v2t,
            "attn_t2v": attn_t2v,
        }

    def forward(self, pixel_values, input_ids, attention_mask):
        outputs = self.forward_tokens(pixel_values, input_ids, attention_mask)

        ranking_loss, scores = self.criterion(outputs["vision_fused"], outputs["text_fused"])

        vision_d = diversity_loss(self.vision_memory.memory)
        text_d = diversity_loss(self.text_memory.memory)
        vision_u = uniformity_loss(outputs["vision_weights"])
        text_u = uniformity_loss(outputs["text_weights"])

        d_loss = vision_d + text_d
        u_loss = vision_u + text_u

        total_loss = ranking_loss + self.lambda_d * d_loss + self.lambda_u * u_loss

        outputs["ranking_loss"] = ranking_loss
        outputs["diversity_loss"] = d_loss
        outputs["uniformity_loss"] = u_loss
        outputs["loss"] = total_loss
        outputs["scores"] = scores
        return outputs