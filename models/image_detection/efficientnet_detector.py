import torch
import torch.nn as nn
from torchvision import models
from pathlib import Path
import sys

# Add VERITAS project root to Python path
PROJECT_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT_ROOT))

from src.ai.device import DEVICE


class EfficientNetDetector(nn.Module):

    def __init__(self, num_classes=2):
        super().__init__()

        self.model = models.efficientnet_b0(
            weights=models.EfficientNet_B0_Weights.DEFAULT
        )

        input_features = self.model.classifier[1].in_features

        self.model.classifier[1] = nn.Linear(
            input_features,
            num_classes
        )

        self.model = self.model.to(DEVICE)

    def forward(self, image):
        return self.model(image)


if __name__ == "__main__":

    detector = EfficientNetDetector()
    detector.eval()

    print("VERITAS EfficientNet-B0 initialized!")
    print("Device:", DEVICE)
    print("Output classes: REAL, AI_GENERATED")