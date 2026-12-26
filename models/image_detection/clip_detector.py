import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT_ROOT))

import timm
import torch
import torch.nn as nn

from src.ai.device import DEVICE


class CLIPDetector(nn.Module):
    """OpenAI CLIP ViT-B/16 detector compatible with ImageNet-normalized inputs."""

    def __init__(self, num_classes: int = 2, pretrained: bool = True):
        super().__init__()
        self.model = timm.create_model(
            "vit_base_patch16_clip_224.openai",
            pretrained=pretrained,
            num_classes=num_classes,
        )

        # Register buffers to convert ImageNet-normalized tensors to CLIP normalization
        self.register_buffer(
            "imagenet_mean",
            torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1),
        )
        self.register_buffer(
            "imagenet_std",
            torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1),
        )
        self.register_buffer(
            "clip_mean",
            torch.tensor([0.48145466, 0.4578275, 0.40821073]).view(1, 3, 1, 1),
        )
        self.register_buffer(
            "clip_std",
            torch.tensor([0.26862954, 0.26130258, 0.27577711]).view(1, 3, 1, 1),
        )

        self.to(DEVICE)

    def forward(self, image: torch.Tensor) -> torch.Tensor:
        raw = image * self.imagenet_std + self.imagenet_mean
        clip_input = (raw - self.clip_mean) / self.clip_std
        return self.model(clip_input)
