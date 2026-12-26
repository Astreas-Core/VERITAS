import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT_ROOT))

import torch
import torch.nn.functional as F
import pandas as pd
import numpy as np

from tqdm import tqdm
from src.ai.device import DEVICE
from src.data.dataset_loader import get_data_loaders

from models.image_detection.efficientnet_detector import EfficientNetDetector
from models.image_detection.vit_detector import ViTDetector


print("\nVERITAS GA PREDICTION PREPARATION")
print("=" * 50)


# Load models
efficientnet = EfficientNetDetector()
vit = ViTDetector()

eff_checkpoint = torch.load(
    PROJECT_ROOT / "models/checkpoints/efficientnet_b0_finetuned.pth",
    map_location=DEVICE,
    weights_only=True
)

vit_checkpoint = torch.load(
    PROJECT_ROOT / "models/checkpoints/vit_tiny_finetuned.pth",
    map_location=DEVICE,
    weights_only=True
)

efficientnet.load_state_dict(eff_checkpoint["model_state_dict"])
vit.load_state_dict(vit_checkpoint["model_state_dict"])

efficientnet.eval()
vit.eval()

print("EfficientNet loaded!")
print("ViT-Tiny loaded!")


# Load validation data
_, validation_loader = get_data_loaders(batch_size=8)

eff_predictions = []
vit_predictions = []
actual_labels = []

with torch.no_grad():

    for images, labels in tqdm(
        validation_loader,
        desc="Collecting predictions"
    ):

        images = images.to(DEVICE)

        eff_output = efficientnet(images)
        vit_output = vit(images)

        eff_prob = F.softmax(eff_output, dim=1)[:, 1]
        vit_prob = F.softmax(vit_output, dim=1)[:, 1]

        eff_predictions.extend(eff_prob.cpu().numpy())
        vit_predictions.extend(vit_prob.cpu().numpy())
        actual_labels.extend(labels.numpy())


# Save prediction data
prediction_data = pd.DataFrame({
    "actual_label": actual_labels,
    "efficientnet_probability": eff_predictions,
    "vit_probability": vit_predictions
})

output_path = (
    PROJECT_ROOT / "experiments/ga_predictions_10.csv"
)

prediction_data.to_csv(output_path, index=False)

print("\nPREDICTION PREPARATION COMPLETED")
print("Total predictions:", len(prediction_data))
print("Output:", output_path)

print("\nFIRST FIVE ROWS")
print(prediction_data.head())

print("\nPrediction data saved successfully!")