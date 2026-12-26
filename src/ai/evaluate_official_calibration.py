import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from sklearn.metrics import accuracy_score, brier_score_loss
from torch.utils.data import DataLoader
from datasets import load_dataset

PROJECT_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT_ROOT))

from src.ai.device import DEVICE
from src.data.preprocessing import validation_transforms
from models.image_detection.efficientnet_detector import EfficientNetDetector
from models.image_detection.vit_detector import ViTDetector


# CONFIGURATION
BATCH_SIZE = 8
NUM_BINS = 10

EFF_TEMPERATURE = 0.8077
VIT_TEMPERATURE = 1.0991

EFF_WEIGHT = 0.4928
VIT_WEIGHT = 0.5072

EFF_CHECKPOINT = "models/checkpoints/efficientnet_b0_finetuned.pth"
VIT_CHECKPOINT = "models/checkpoints/vit_tiny_finetuned.pth"

HF_DATASET = "TheKernel01/Tiny-GenImage"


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


# LOAD OFFICIAL VALIDATION SHARDS
print("\nLoading official validation dataset...")

shards = [
    "data/validation-00000-of-00004.parquet",
    "data/validation-00001-of-00004.parquet",
    "data/validation-00002-of-00004.parquet",
    "data/validation-00003-of-00004.parquet"
]

actual = []
eff_original = []
vit_original = []

for shard in shards:

    print("\nReading:", shard)

    dataset = load_dataset(
        HF_DATASET,
        data_files={"validation": shard},
        split="validation"
    )

    def collate_fn(batch):

        images = []
        labels = []

        for item in batch:
            images.append(
                validation_transforms(
                    item["image"].convert("RGB")
                )
            )
            labels.append(item["label"])

        return (
            torch.stack(images),
            torch.tensor(labels, dtype=torch.long)
        )

    loader = DataLoader(
        dataset,
        batch_size=BATCH_SIZE,
        shuffle=False,
        num_workers=0,
        collate_fn=collate_fn
    )

    with torch.no_grad():

        for images, labels in loader:

            images = images.to(DEVICE)

            eff_logits = efficientnet(images)
            vit_logits = vit(images)

            eff_prob = torch.softmax(
                eff_logits, dim=1
            ).cpu().numpy()

            vit_prob = torch.softmax(
                vit_logits, dim=1
            ).cpu().numpy()

            actual.extend(labels.numpy())
            eff_original.extend(eff_prob)
            vit_original.extend(vit_prob)


actual = np.array(actual)
eff_original = np.array(eff_original)
vit_original = np.array(vit_original)

print("\nTotal official predictions:", len(actual))


# APPLY PREVIOUSLY LEARNED TEMPERATURES
eff_calibrated = torch.softmax(
    torch.tensor(eff_original) / EFF_TEMPERATURE,
    dim=1
).numpy()

vit_calibrated = torch.softmax(
    torch.tensor(vit_original) / VIT_TEMPERATURE,
    dim=1
).numpy()


# ENSEMBLES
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


# METRICS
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

            accuracy = np.mean(correctness[mask])
            mean_confidence = np.mean(confidence[mask])

            ece += (
                np.sum(mask) / len(labels)
            ) * abs(accuracy - mean_confidence)

    return ece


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

Path("experiments").mkdir(exist_ok=True)

results_df.to_csv(
    "experiments/official_calibration_15.csv",
    index=False
)


# FINAL RESULTS
print("\nVERITAS EXPERIMENT 15")
print("OFFICIAL CALIBRATION VERIFICATION")
print("=" * 80)

print(results_df.round(4).to_string(index=False))

print("\nFILES SAVED:")
print("experiments/official_calibration_15.csv")

print("\nEXPERIMENT 15 COMPLETED!")