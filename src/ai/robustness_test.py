import io
import sys
from pathlib import Path

import pandas as pd
import torch
from PIL import Image
from torch.utils.data import Dataset, DataLoader
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    balanced_accuracy_score
)
from tqdm import tqdm

PROJECT_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT_ROOT))

from src.ai.device import DEVICE
from models.image_detection.efficientnet_detector import EfficientNetDetector
from models.image_detection.vit_detector import ViTDetector
from src.data.preprocessing import validation_transforms

# --------------------------------------------------
# CONFIGURATION
# --------------------------------------------------

VALIDATION_CSV = "dataset/image_detection/splits/validation.csv"

EFF_CHECKPOINT = "models/checkpoints/efficientnet_b0_finetuned.pth"
VIT_CHECKPOINT = "models/checkpoints/vit_tiny_finetuned.pth"

BATCH_SIZE = 8

EFF_WEIGHT = 0.4928
VIT_WEIGHT = 0.5072
GA_THRESHOLD = 0.5161

# --------------------------------------------------
# IMAGE CORRUPTIONS
# --------------------------------------------------

def apply_corruption(image, corruption):

    if corruption == "Original":
        return image

    if corruption.startswith("JPEG"):
        quality = int(corruption.split("_")[1])

        buffer = io.BytesIO()
        image.save(buffer, format="JPEG", quality=quality)
        buffer.seek(0)

        return Image.open(buffer).convert("RGB")

    if corruption.startswith("Resolution"):
        size = int(corruption.split("_")[1])

        original_size = image.size

        image = image.resize(
            (size, size),
            Image.Resampling.BILINEAR
        )

        return image.resize(
            original_size,
            Image.Resampling.BILINEAR
        )

    return image


CORRUPTIONS = [
    "Original",
    "JPEG_90",
    "JPEG_70",
    "JPEG_50",
    "Resolution_128",
    "Resolution_64"
]

# --------------------------------------------------
# DATASET
# --------------------------------------------------

class RobustnessDataset(Dataset):

    def __init__(self, csv_path, corruption):

        self.data = pd.read_csv(csv_path)
        self.corruption = corruption

    def __len__(self):
        return len(self.data)

    def __getitem__(self, index):

        row = self.data.iloc[index]

        with Image.open(row["image_path"]) as img:
            image = img.convert("RGB")

        image = apply_corruption(image, self.corruption)

        image = validation_transforms(image)

        label = 0 if row["label"] == "real" else 1

        return image, label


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

efficientnet.load_state_dict(
    eff_checkpoint["model_state_dict"]
)

vit_checkpoint = torch.load(
    VIT_CHECKPOINT,
    map_location=DEVICE,
    weights_only=True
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
# EVALUATION
# --------------------------------------------------

def evaluate(corruption):

    dataset = RobustnessDataset(
        VALIDATION_CSV,
        corruption
    )

    loader = DataLoader(
        dataset,
        batch_size=BATCH_SIZE,
        shuffle=False,
        num_workers=0
    )

    actual = []
    eff_scores = []
    vit_scores = []

    with torch.no_grad():

        for images, labels in tqdm(
            loader,
            desc=corruption
        ):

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

    actual = pd.Series(actual).to_numpy()
    eff_scores = pd.Series(eff_scores).to_numpy()
    vit_scores = pd.Series(vit_scores).to_numpy()

    fixed_scores = (
        0.5 * eff_scores +
        0.5 * vit_scores
    )

    ga_scores = (
        EFF_WEIGHT * eff_scores +
        VIT_WEIGHT * vit_scores
    )

    predictions = {
        "EfficientNet": (eff_scores >= 0.5).astype(int),
        "ViT-Tiny": (vit_scores >= 0.5).astype(int),
        "Fixed Ensemble": (fixed_scores >= 0.5).astype(int),
        "GA Ensemble": (ga_scores >= GA_THRESHOLD).astype(int)
    }

    results = []

    for model_name, predicted in predictions.items():

        results.append({
            "Corruption": corruption,
            "Model": model_name,
            "Accuracy": accuracy_score(actual, predicted) * 100,
            "Precision": precision_score(
                actual, predicted, zero_division=0
            ) * 100,
            "Recall": recall_score(
                actual, predicted, zero_division=0
            ) * 100,
            "F1 Score": f1_score(
                actual, predicted, zero_division=0
            ) * 100,
            "Balanced Accuracy": balanced_accuracy_score(
                actual, predicted
            ) * 100
        })

    return results


# --------------------------------------------------
# MAIN EXPERIMENT
# --------------------------------------------------

print("\nVERITAS EXPERIMENT 12")
print("IMAGE ROBUSTNESS TESTING")
print("=" * 65)

all_results = []

for corruption in CORRUPTIONS:

    print("\nTesting:", corruption)

    results = evaluate(corruption)

    all_results.extend(results)

results_df = pd.DataFrame(all_results)

output_path = Path("experiments/robustness_results_12.csv")
output_path.parent.mkdir(parents=True, exist_ok=True)

results_df.to_csv(output_path, index=False)

print("\nROBUSTNESS RESULTS")
print("=" * 65)

print(
    results_df.round(2).to_string(index=False)
)

print("\nResults saved:", output_path.resolve())

print("\nEXPERIMENT 12 COMPLETED!")