import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
import matplotlib.pyplot as plt

from scipy.optimize import minimize_scalar
from sklearn.metrics import accuracy_score, brier_score_loss
from torch.utils.data import DataLoader

PROJECT_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT_ROOT))

from src.ai.device import DEVICE
from src.data.dataset_loader import VeritasDataset
from src.data.preprocessing import validation_transforms
from models.image_detection.efficientnet_detector import EfficientNetDetector
from models.image_detection.vit_detector import ViTDetector


# CONFIGURATION
VALIDATION_CSV = "dataset/image_detection/splits/validation.csv"

EFF_CHECKPOINT = "models/checkpoints/efficientnet_b0_finetuned.pth"
VIT_CHECKPOINT = "models/checkpoints/vit_tiny_finetuned.pth"

BATCH_SIZE = 8
NUM_BINS = 10

EFF_WEIGHT = 0.4928
VIT_WEIGHT = 0.5072


# LOAD DATA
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


# LOAD MODELS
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

efficientnet.load_state_dict(eff_checkpoint["model_state_dict"])
vit.load_state_dict(vit_checkpoint["model_state_dict"])

efficientnet.eval()
vit.eval()

print("Models loaded successfully!")
print("Device:", DEVICE)


# COLLECT LOGITS
actual = []
eff_logits_all = []
vit_logits_all = []

print("\nCollecting predictions...")

with torch.no_grad():
    for images, labels in loader:

        images = images.to(DEVICE)

        eff_logits = efficientnet(images)
        vit_logits = vit(images)

        actual.extend(labels.numpy())
        eff_logits_all.append(eff_logits.cpu())
        vit_logits_all.append(vit_logits.cpu())

actual = np.array(actual)

eff_logits_all = torch.cat(eff_logits_all)
vit_logits_all = torch.cat(vit_logits_all)

# Fit calibration parameters on development validation data.
# The official validation set remains untouched.


# TEMPERATURE OPTIMIZATION
def optimize_temperature(logits, labels):

    logits = logits.double()
    labels = torch.tensor(labels, dtype=torch.long)

    def objective(temperature):

        scaled_logits = logits / temperature

        return F.cross_entropy(
            scaled_logits,
            labels
        ).item()

    result = minimize_scalar(
        objective,
        bounds=(0.05, 10.0),
        method="bounded"
    )

    return result.x


eff_temperature = optimize_temperature(
    eff_logits_all, actual
)

vit_temperature = optimize_temperature(
    vit_logits_all, actual
)

print("\nOPTIMIZED TEMPERATURES")
print("EfficientNet:", round(eff_temperature, 4))
print("ViT-Tiny:", round(vit_temperature, 4))


# CALIBRATED PROBABILITIES
eff_original = torch.softmax(
    eff_logits_all, dim=1
).numpy()

vit_original = torch.softmax(
    vit_logits_all, dim=1
).numpy()

eff_calibrated = torch.softmax(
    eff_logits_all / eff_temperature, dim=1
).numpy()

vit_calibrated = torch.softmax(
    vit_logits_all / vit_temperature, dim=1
).numpy()


# ENSEMBLE PROBABILITIES
fixed_original = (
    0.5 * eff_original +
    0.5 * vit_original
)

ga_original = (
    EFF_WEIGHT * eff_original +
    VIT_WEIGHT * vit_original
)

fixed_calibrated = (
    0.5 * eff_calibrated +
    0.5 * vit_calibrated
)

ga_calibrated = (
    EFF_WEIGHT * eff_calibrated +
    VIT_WEIGHT * vit_calibrated
)


# ECE CALCULATION
def calculate_ece(labels, probabilities):

    predictions = np.argmax(probabilities, axis=1)
    confidence = np.max(probabilities, axis=1)
    correctness = (predictions == labels).astype(int)

    edges = np.linspace(0, 1, NUM_BINS + 1)
    ece = 0.0

    for i in range(NUM_BINS):

        mask = (
            (confidence >= edges[i]) &
            (confidence < edges[i + 1])
        )

        if i == NUM_BINS - 1:
            mask = (
                (confidence >= edges[i]) &
                (confidence <= edges[i + 1])
            )

        if np.any(mask):

            bin_accuracy = np.mean(correctness[mask])
            bin_confidence = np.mean(confidence[mask])

            ece += (
                np.sum(mask) / len(labels)
            ) * abs(bin_accuracy - bin_confidence)

    return ece


# EVALUATION
models = {
    "EfficientNet Original": eff_original,
    "EfficientNet Calibrated": eff_calibrated,
    "ViT Original": vit_original,
    "ViT Calibrated": vit_calibrated,
    "Fixed Ensemble Original": fixed_original,
    "Fixed Ensemble Calibrated": fixed_calibrated,
    "GA Ensemble Original": ga_original,
    "GA Ensemble Calibrated": ga_calibrated
}

results = []

for name, probabilities in models.items():

    predictions = np.argmax(probabilities, axis=1)

    results.append({
        "Model": name,
        "Accuracy (%)": accuracy_score(
            actual, predictions
        ) * 100,
        "ECE": calculate_ece(
            actual, probabilities
        ),
        "Brier Score": brier_score_loss(
            actual,
            probabilities[:, 1]
        )
    })

results_df = pd.DataFrame(results)


# SAVE RESULTS
Path("experiments").mkdir(exist_ok=True)

results_df.to_csv(
    "experiments/temperature_scaling_14.csv",
    index=False
)


# RELIABILITY DIAGRAM
plt.figure(figsize=(9, 7))

for name, probabilities in models.items():

    predictions = np.argmax(probabilities, axis=1)
    confidence = np.max(probabilities, axis=1)
    correctness = (predictions == actual).astype(int)

    bin_accuracy = []
    bin_confidence = []

    edges = np.linspace(0, 1, NUM_BINS + 1)

    for i in range(NUM_BINS):

        mask = (
            (confidence >= edges[i]) &
            (confidence < edges[i + 1])
        )

        if i == NUM_BINS - 1:
            mask = (
                (confidence >= edges[i]) &
                (confidence <= edges[i + 1])
            )

        if np.any(mask):
            bin_accuracy.append(
                np.mean(correctness[mask])
            )
            bin_confidence.append(
                np.mean(confidence[mask])
            )

    plt.plot(
        bin_confidence,
        bin_accuracy,
        marker="o",
        label=name
    )

plt.plot(
    [0, 1], [0, 1],
    linestyle="--",
    label="Perfect Calibration"
)

plt.xlabel("Mean Confidence")
plt.ylabel("Prediction Accuracy")
plt.title("VERITAS Temperature Scaling Reliability")
plt.legend(fontsize=7)
plt.grid(True)
plt.tight_layout()

plt.savefig(
    "experiments/temperature_reliability_14.png",
    dpi=300
)

plt.close()


# FINAL OUTPUT
print("\nVERITAS EXPERIMENT 14")
print("TEMPERATURE SCALING ANALYSIS")
print("=" * 75)

print(results_df.round(4).to_string(index=False))

print("\nFILES SAVED:")
print("experiments/temperature_scaling_14.csv")
print("experiments/temperature_reliability_14.png")

print("\nEXPERIMENT 14 COMPLETED!")
