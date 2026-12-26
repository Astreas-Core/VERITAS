import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import matplotlib.pyplot as plt

from sklearn.calibration import calibration_curve
from sklearn.metrics import brier_score_loss
from torch.utils.data import DataLoader

PROJECT_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT_ROOT))

from src.ai.device import DEVICE
from src.data.dataset_loader import VeritasDataset
from src.data.preprocessing import validation_transforms
from models.image_detection.efficientnet_detector import EfficientNetDetector
from models.image_detection.vit_detector import ViTDetector


# --------------------------------------------------
# CONFIGURATION
# --------------------------------------------------

VALIDATION_CSV = "dataset/image_detection/splits/validation.csv"

EFF_CHECKPOINT = "models/checkpoints/efficientnet_b0_finetuned.pth"
VIT_CHECKPOINT = "models/checkpoints/vit_tiny_finetuned.pth"

BATCH_SIZE = 8
NUM_BINS = 10

EFF_WEIGHT = 0.4928
VIT_WEIGHT = 0.5072
GA_THRESHOLD = 0.5161


# --------------------------------------------------
# LOAD DATA
# --------------------------------------------------

dataset = VeritasDataset(
    VALIDATION_CSV,
    transform=validation_transforms
)

loader = DataLoader(
    dataset,
    batch_size=BATCH_SIZE,
    shuffle=False,
    num_workers=0
)


# --------------------------------------------------
# LOAD MODELS
# --------------------------------------------------

efficientnet = EfficientNetDetector().to(DEVICE)
vit = ViTDetector().to(DEVICE)

eff_checkpoint = torch.load(
    EFF_CHECKPOINT,
    map_location=DEVICE,
    weights_only=True
)

vit_checkpoint = torch.load(
    VIT_CHECKPOINT,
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


# --------------------------------------------------
# COLLECT PREDICTIONS
# --------------------------------------------------

actual = []
eff_scores = []
vit_scores = []

print("\nCollecting predictions...")

with torch.no_grad():

    for images, labels in loader:

        images = images.to(DEVICE)

        eff_logits = efficientnet(images)
        vit_logits = vit(images)

        eff_prob = torch.softmax(
            eff_logits, dim=1
        )[:, 1]

        vit_prob = torch.softmax(
            vit_logits, dim=1
        )[:, 1]

        actual.extend(labels.numpy())

        eff_scores.extend(
            eff_prob.cpu().numpy()
        )

        vit_scores.extend(
            vit_prob.cpu().numpy()
        )


actual = np.array(actual)
eff_scores = np.array(eff_scores)
vit_scores = np.array(vit_scores)


# --------------------------------------------------
# ENSEMBLE SCORES
# --------------------------------------------------

fixed_scores = (
    0.5 * eff_scores +
    0.5 * vit_scores
)

ga_scores = (
    EFF_WEIGHT * eff_scores +
    VIT_WEIGHT * vit_scores
)


# --------------------------------------------------
# CONFIDENCE AND CALIBRATION
# --------------------------------------------------

def calculate_ece(y_true, probabilities, bins=10):

    bin_edges = np.linspace(0, 1, bins + 1)

    ece = 0.0

    for i in range(bins):

        lower = bin_edges[i]
        upper = bin_edges[i + 1]

        if i == bins - 1:
            mask = (
                (probabilities >= lower) &
                (probabilities <= upper)
            )
        else:
            mask = (
                (probabilities >= lower) &
                (probabilities < upper)
            )

        if np.any(mask):

            accuracy = np.mean(
                y_true[mask] ==
                (probabilities[mask] >= 0.5).astype(int)
            )

            confidence = np.mean(
                np.maximum(
                    probabilities[mask],
                    1 - probabilities[mask]
                )
            )

            ece += (
                np.sum(mask) / len(y_true)
            ) * abs(accuracy - confidence)

    return ece


models = {
    "EfficientNet": eff_scores,
    "ViT-Tiny": vit_scores,
    "Fixed Ensemble": fixed_scores,
    "GA Ensemble": ga_scores
}

results = []

for name, scores in models.items():

    predicted = (scores >= 0.5).astype(int)

    confidence = np.maximum(scores, 1 - scores)

    correct = (predicted == actual).astype(int)

    ece = calculate_ece(actual, scores, NUM_BINS)

    brier = brier_score_loss(actual, scores)

    results.append({
        "Model": name,
        "Mean Confidence (%)": np.mean(confidence) * 100,
        "Accuracy (%)": np.mean(correct) * 100,
        "ECE": ece,
        "Brier Score": brier
    })


results_df = pd.DataFrame(results)


# --------------------------------------------------
# SAVE RESULTS
# --------------------------------------------------

Path("experiments").mkdir(exist_ok=True)

results_df.to_csv(
    "experiments/calibration_results_13.csv",
    index=False
)


# --------------------------------------------------
# RELIABILITY DIAGRAMS
# --------------------------------------------------

plt.figure(figsize=(9, 7))

for name, scores in models.items():

    fraction_positive, mean_predicted = calibration_curve(
        actual,
        scores,
        n_bins=NUM_BINS,
        strategy="uniform"
    )

    plt.plot(
        mean_predicted,
        fraction_positive,
        marker="o",
        label=name
    )

plt.plot(
    [0, 1],
    [0, 1],
    linestyle="--",
    label="Perfect Calibration"
)

plt.xlabel("Mean Predicted Probability")
plt.ylabel("Fraction of Positive Samples")
plt.title("VERITAS Calibration Reliability Diagram")

plt.legend()
plt.grid(True)
plt.tight_layout()

plt.savefig(
    "experiments/calibration_reliability_13.png",
    dpi=300
)

plt.close()


# --------------------------------------------------
# FINAL OUTPUT
# --------------------------------------------------

print("\nVERITAS EXPERIMENT 13")
print("CONFIDENCE CALIBRATION ANALYSIS")
print("=" * 70)

print(results_df.round(4).to_string(index=False))

print("\nFILES SAVED:")
print("experiments/calibration_results_13.csv")
print("experiments/calibration_reliability_13.png")

print("\nEXPERIMENT 13 COMPLETED!")