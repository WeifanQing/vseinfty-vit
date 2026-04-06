from typing import Tuple

import torch
import torch.nn as nn
from transformers import AutoTokenizer, CLIPImageProcessor, CLIPTextModel, CLIPVisionModel

class CLIPVisionLocalEncoder(nn.Module):
    def __init__(self, model_name_or_path: str, local_files_only: bool = True, patch_only: bool = True):
        super().__init__()
        self.backbone = CLIPVisionModel.from_pretrained(
            model_name_or_path,
            local_files_only=local_files_only,
        )
        self.patch_only = patch_only

        cfg = self.backbone.config
        self.hidden_size = cfg.hidden_size
        self.image_size = cfg.image_size
        self.patch_size = cfg.patch_size

    def forward(self, images: torch.Tensor) -> torch.Tensor:
        outputs = self.backbone(pixel_values=images)
        tokens = outputs.last_hidden_state

        if self.patch_only:
            tokens = tokens[:, 1:, :]

        return tokens
    
class CLIPTextLocalEncoder(nn.Module):
    def __init__(self, model_name_or_path: str, local_files_only: bool = True, keep_special_tokens: bool = False):
        super().__init__()
        self.backbone = CLIPTextModel.from_pretrained(
            model_name_or_path,
            local_files_only=local_files_only,
        )
        self.keep_special_tokens = keep_special_tokens
        self.hidden_size = self.backbone.config.hidden_size

    def forward(self, input_ids: torch.Tensor, attention_mask: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        outputs = self.backbone(
            input_ids=input_ids,
            attention_mask=attention_mask,
        )
        tokens = outputs.last_hidden_state

        if not self.keep_special_tokens and tokens.size(1) >= 2:
            tokens = tokens[:, 1:-1, :]
            attention_mask = attention_mask[:, 1:-1]

        return tokens, attention_mask

    def build_clip_image_processor(model_name_or_path: str, local_files_only: bool = True):
        return CLIPImageProcessor.from_pretrained(
            model_name_or_path,
            local_files_only=local_files_only,
        )


    def build_clip_tokenizer(model_name_or_path: str, local_files_only: bool = True):
        return AutoTokenizer.from_pretrained(
            model_name_or_path,
            local_files_only=local_files_only,
        )