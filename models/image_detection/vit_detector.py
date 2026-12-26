import torch
import torch.nn as nn
import timm

from pathlib import Path
import sys

PROJECT_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT_ROOT))

from src.ai.device import DEVICE


class ViTDetector(nn.Module):

    def __init__(self, num_classes=2):

        super().__init__()

        self.model = timm.create_model(
            "vit_tiny_patch16_224",
            pretrained=True,
            num_classes=num_classes
        )

        self.model = self.model.to(DEVICE)

    def forward(self, image):

        return self.model(image)


if __name__ == "__main__":

    detector = ViTDetector()
    detector.eval()

    dummy_input = torch.randn(2, 3, 224, 224).to(DEVICE)

    with torch.no_grad():
        output = detector(dummy_input)

    print("VERITAS ViT-Tiny initialized!")
    print("Device:", DEVICE)
    print("Output shape:", output.shape)
    print("Output classes: REAL, AI_GENERATED")