import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT_ROOT))

import torch
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.metrics import (
    confusion_matrix,
    classification_report,
    accuracy_score
)

from models.image_detection.vit_detector import ViTDetector
from src.data.dataset_loader import get_data_loaders
from src.ai.device import DEVICE


CHECKPOINT = PROJECT_ROOT / "models/checkpoints/vit_tiny_baseline.pth"
OUTPUT_DIR = PROJECT_ROOT / "experiments"

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

BATCH_SIZE = 8

print("\nVERITAS ViT-TINY EVALUATION")
print("=" * 40)


# Load validation data
_, validation_loader = get_data_loaders(
    batch_size=BATCH_SIZE
)


# Load model
model = ViTDetector()

checkpoint = torch.load(
    CHECKPOINT,
    map_location=DEVICE,
    weights_only=True
)

model.load_state_dict(checkpoint["model_state_dict"])
model.eval()


all_predictions = []
all_labels = []

with torch.no_grad():

    for images, labels in validation_loader:

        images = images.to(DEVICE)

        outputs = model(images)

        predictions = torch.argmax(outputs, dim=1)

        all_predictions.extend(predictions.cpu().numpy())
        all_labels.extend(labels.numpy())


# Metrics
accuracy = accuracy_score(all_labels, all_predictions)

print(f"\nAccuracy: {accuracy * 100:.2f}%")

print("\nClassification Report:")
print(
    classification_report(
        all_labels,
        all_predictions,
        target_names=["REAL", "AI_GENERATED"],
        zero_division=0
    )
)


# Confusion matrix
cm = confusion_matrix(
    all_labels,
    all_predictions
)

print("\nConfusion Matrix:")
print(cm)

tn, fp, fn, tp = cm.ravel()

print("\nDetailed Results")
print("-" * 35)
print("True Negatives:", tn)
print("False Positives:", fp)
print("False Negatives:", fn)
print("True Positives:", tp)


# Save confusion matrix
plt.figure(figsize=(7, 6))

plt.imshow(cm)

plt.title("ViT-Tiny Confusion Matrix")
plt.xlabel("Predicted Label")
plt.ylabel("Actual Label")

plt.xticks([0, 1], ["REAL", "AI"])
plt.yticks([0, 1], ["REAL", "AI"])

for i in range(2):
    for j in range(2):
        plt.text(
            j,
            i,
            str(cm[i, j]),
            ha="center",
            va="center"
        )

plt.tight_layout()

plt.savefig(
    OUTPUT_DIR / "vit_confusion_matrix.png",
    dpi=300
)

plt.close()


# Save numerical results
results = {
    "metric": [
        "Accuracy",
        "True Negatives",
        "False Positives",
        "False Negatives",
        "True Positives"
    ],
    "value": [
        accuracy * 100,
        tn,
        fp,
        fn,
        tp
    ]
}

pd.DataFrame(results).to_csv(
    OUTPUT_DIR / "vit_evaluation_05.csv",
    index=False
)

print("\nEvaluation files saved successfully!")