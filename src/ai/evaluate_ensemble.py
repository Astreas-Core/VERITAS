import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT_ROOT))

import torch
import torch.nn.functional as F
import pandas as pd

from tqdm import tqdm
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
    classification_report
)

from models.image_detection.efficientnet_detector import EfficientNetDetector
from models.image_detection.vit_detector import ViTDetector

from src.data.dataset_loader import get_data_loaders
from src.ai.device import DEVICE


print("\nVERITAS ENSEMBLE EVALUATION")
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

efficientnet.load_state_dict(
    eff_checkpoint["model_state_dict"]
)

vit.load_state_dict(
    vit_checkpoint["model_state_dict"]
)

efficientnet.eval()
vit.eval()

print("EfficientNet loaded!")
print("ViT-Tiny loaded!")
print("Device:", DEVICE)


# Load validation data
_, validation_loader = get_data_loaders(batch_size=8)

all_predictions = []
all_labels = []

with torch.no_grad():

    for images, labels in tqdm(
        validation_loader,
        desc="Evaluating Ensemble"
    ):

        images = images.to(DEVICE)

        eff_output = efficientnet(images)
        vit_output = vit(images)

        eff_probabilities = F.softmax(eff_output, dim=1)
        vit_probabilities = F.softmax(vit_output, dim=1)

        # Equal-weight soft voting
        ensemble_probabilities = (
            0.5 * eff_probabilities +
            0.5 * vit_probabilities
        )

        predictions = torch.argmax(
            ensemble_probabilities,
            dim=1
        )

        all_predictions.extend(
            predictions.cpu().numpy()
        )

        all_labels.extend(
            labels.numpy()
        )


# Metrics
accuracy = accuracy_score(all_labels, all_predictions)
precision = precision_score(
    all_labels, all_predictions, zero_division=0
)
recall = recall_score(
    all_labels, all_predictions, zero_division=0
)
f1 = f1_score(
    all_labels, all_predictions, zero_division=0
)

print("\nENSEMBLE RESULTS")
print("=" * 40)

print(f"Accuracy:  {accuracy * 100:.2f}%")
print(f"Precision: {precision * 100:.2f}%")
print(f"Recall:    {recall * 100:.2f}%")
print(f"F1 Score:  {f1 * 100:.2f}%")

print("\nCONFUSION MATRIX")
print(confusion_matrix(all_labels, all_predictions))

print("\nCLASSIFICATION REPORT")
print(
    classification_report(
        all_labels,
        all_predictions,
        target_names=["REAL", "AI_GENERATED"],
        zero_division=0
    )
)


# Save results
results = pd.DataFrame({
    "actual": all_labels,
    "predicted": all_predictions
})

output_path = (
    PROJECT_ROOT / "experiments/ensemble_results_08.csv"
)

results.to_csv(output_path, index=False)

print("\nResults saved:", output_path)
print("Ensemble evaluation completed!")