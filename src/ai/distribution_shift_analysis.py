import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import matplotlib.pyplot as plt

from PIL import Image
from scipy.stats import ks_2samp
from torch.utils.data import Dataset, DataLoader
from datasets import load_dataset

PROJECT_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT_ROOT))

from src.ai.device import DEVICE
from src.data.preprocessing import validation_transforms
from models.image_detection.efficientnet_detector import EfficientNetDetector
from models.image_detection.vit_detector import ViTDetector


# --------------------------------------------------
# CONFIGURATION
# --------------------------------------------------

DEV_CSV = "dataset/image_detection/splits/validation.csv"

EFF_CHECKPOINT = "models/checkpoints/efficientnet_b0_finetuned.pth"
VIT_CHECKPOINT = "models/checkpoints/vit_tiny_finetuned.pth"

HF_DATASET = "TheKernel01/Tiny-GenImage"

OFFICIAL_SHARDS = [
    "data/validation-00000-of-00004.parquet",
    "data/validation-00001-of-00004.parquet",
    "data/validation-00002-of-00004.parquet",
    "data/validation-00003-of-00004.parquet"
]

BATCH_SIZE = 8

Path("experiments").mkdir(exist_ok=True)


# --------------------------------------------------
# DEVELOPMENT DATASET
# --------------------------------------------------

class DevelopmentDataset(Dataset):

    def __init__(self, csv_path):
        self.data = pd.read_csv(csv_path)

    def __len__(self):
        return len(self.data)

    def __getitem__(self, index):

        row = self.data.iloc[index]

        with Image.open(row["image_path"]) as img:
            image = img.convert("RGB")

        image = validation_transforms(image)

        label = 0 if row["label"] == "real" else 1

        return (
            image,
            label,
            str(row["generator"])
        )


def development_collate(batch):

    images = torch.stack([item[0] for item in batch])
    labels = torch.tensor([item[1] for item in batch])
    generators = [item[2] for item in batch]

    return images, labels, generators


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

print("Models loaded successfully!")
print("Device:", DEVICE)


# --------------------------------------------------
# PREDICTION COLLECTION
# --------------------------------------------------

def collect_predictions(loader, dataset_name):

    records = []

    print(f"\nProcessing {dataset_name}...")

    with torch.no_grad():

        for images, labels, generators in loader:

            images = images.to(DEVICE)

            eff_logits = efficientnet(images)
            vit_logits = vit(images)

            eff_probs = torch.softmax(
                eff_logits, dim=1
            ).cpu().numpy()

            vit_probs = torch.softmax(
                vit_logits, dim=1
            ).cpu().numpy()

            ensemble_probs = (
                0.5 * eff_probs +
                0.5 * vit_probs
            )

            for i in range(len(labels)):

                probabilities = {
                    "EfficientNet": eff_probs[i],
                    "ViT-Tiny": vit_probs[i],
                    "Fixed Ensemble": ensemble_probs[i]
                }

                for model_name, probs in probabilities.items():

                    prediction = int(np.argmax(probs))

                    records.append({
                        "dataset": dataset_name,
                        "generator": generators[i],
                        "actual_label": int(labels[i]),
                        "model": model_name,
                        "predicted_label": prediction,
                        "ai_probability": float(probs[1]),
                        "confidence": float(np.max(probs)),
                        "correct": int(
                            prediction == int(labels[i])
                        )
                    })

    return records


# --------------------------------------------------
# DEVELOPMENT PREDICTIONS
# --------------------------------------------------

dev_dataset = DevelopmentDataset(DEV_CSV)

dev_loader = DataLoader(
    dev_dataset,
    batch_size=BATCH_SIZE,
    shuffle=False,
    num_workers=0,
    collate_fn=development_collate
)

dev_records = collect_predictions(
    dev_loader,
    "Development"
)


# --------------------------------------------------
# OFFICIAL VALIDATION PREDICTIONS
# --------------------------------------------------

official_records = []

for shard in OFFICIAL_SHARDS:

    print("\nReading official shard:", shard)

    hf_data = load_dataset(
        HF_DATASET,
        data_files={"validation": shard},
        split="validation"
    )

    def official_collate(batch):

        images = []
        labels = []
        generators = []

        for item in batch:

            image = item["image"].convert("RGB")

            images.append(
                validation_transforms(image)
            )

            labels.append(item["label"])

            generator_id = item["generator"]

            generators.append(
                hf_data.features["generator"].int2str(
                    generator_id
                )
            )

        return (
            torch.stack(images),
            torch.tensor(labels),
            generators
        )

    official_loader = DataLoader(
        hf_data,
        batch_size=BATCH_SIZE,
        shuffle=False,
        num_workers=0,
        collate_fn=official_collate
    )

    official_records.extend(
        collect_predictions(
            official_loader,
            "Official"
        )
    )


# --------------------------------------------------
# SAVE PREDICTIONS
# --------------------------------------------------

all_records = dev_records + official_records

predictions_df = pd.DataFrame(all_records)

predictions_df.to_csv(
    "experiments/distribution_shift_predictions_16.csv",
    index=False
)

print("\nTotal prediction records:", len(predictions_df))


# --------------------------------------------------
# OVERALL DISTRIBUTION COMPARISON
# --------------------------------------------------

summary = []

for model_name in predictions_df["model"].unique():

    for dataset_name in ["Development", "Official"]:

        subset = predictions_df[
            (predictions_df["model"] == model_name) &
            (predictions_df["dataset"] == dataset_name)
        ]

        summary.append({
            "Model": model_name,
            "Dataset": dataset_name,
            "Images": len(subset),
            "Accuracy (%)": subset["correct"].mean() * 100,
            "Mean Confidence (%)": subset["confidence"].mean() * 100,
            "Mean AI Probability (%)": subset["ai_probability"].mean() * 100
        })


summary_df = pd.DataFrame(summary)

summary_df.to_csv(
    "experiments/distribution_shift_summary_16.csv",
    index=False
)


# --------------------------------------------------
# CLASS-WISE CONFIDENCE
# --------------------------------------------------

class_summary = (
    predictions_df
    .groupby(["model", "dataset", "actual_label"])
    .agg(
        Images=("actual_label", "size"),
        Mean_Confidence=("confidence", "mean"),
        Mean_AI_Probability=("ai_probability", "mean"),
        Accuracy=("correct", "mean")
    )
    .reset_index()
)

class_summary.to_csv(
    "experiments/distribution_shift_class_analysis_16.csv",
    index=False
)


# --------------------------------------------------
# GENERATOR-WISE ANALYSIS
# --------------------------------------------------

generator_summary = (
    predictions_df
    .groupby(["model", "dataset", "generator"])
    .agg(
        Images=("actual_label", "size"),
        Accuracy=("correct", "mean"),
        Mean_Confidence=("confidence", "mean"),
        Mean_AI_Probability=("ai_probability", "mean")
    )
    .reset_index()
)

generator_summary.to_csv(
    "experiments/distribution_shift_generators_16.csv",
    index=False
)


# --------------------------------------------------
# KS DISTRIBUTION TEST
# --------------------------------------------------

ks_results = []

for model_name in predictions_df["model"].unique():

    dev = predictions_df[
        (predictions_df["model"] == model_name) &
        (predictions_df["dataset"] == "Development")
    ]["confidence"]

    official = predictions_df[
        (predictions_df["model"] == model_name) &
        (predictions_df["dataset"] == "Official")
    ]["confidence"]

    statistic, p_value = ks_2samp(
        dev.to_numpy(),
        official.to_numpy()
    )

    ks_results.append({
        "Model": model_name,
        "KS Statistic": statistic,
        "P Value": p_value
    })


ks_df = pd.DataFrame(ks_results)

ks_df.to_csv(
    "experiments/distribution_shift_ks_16.csv",
    index=False
)


# --------------------------------------------------
# CONFIDENCE DISTRIBUTION PLOT
# --------------------------------------------------

for model_name in predictions_df["model"].unique():

    plt.figure(figsize=(9, 6))

    for dataset_name in ["Development", "Official"]:

        subset = predictions_df[
            (predictions_df["model"] == model_name) &
            (predictions_df["dataset"] == dataset_name)
        ]

        plt.hist(
            subset["confidence"],
            bins=30,
            alpha=0.5,
            density=True,
            label=dataset_name
        )

    plt.xlabel("Prediction Confidence")
    plt.ylabel("Density")
    plt.title(f"{model_name} Confidence Distribution")

    plt.legend()
    plt.grid(True)
    plt.tight_layout()

    filename = model_name.lower().replace(" ", "_")

    plt.savefig(
        f"experiments/{filename}_distribution_shift_16.png",
        dpi=300
    )

    plt.close()


# --------------------------------------------------
# FINAL OUTPUT
# --------------------------------------------------

print("\nVERITAS EXPERIMENT 16")
print("DISTRIBUTION SHIFT ANALYSIS")
print("=" * 85)

print("\nOVERALL RESULTS")
print(summary_df.round(4).to_string(index=False))

print("\nCLASS-WISE CONFIDENCE")
print(class_summary.round(4).to_string(index=False))

print("\nGENERATOR-WISE RESULTS")
print(generator_summary.round(4).to_string(index=False))

print("\nKS DISTRIBUTION TEST")
print(ks_df.round(6).to_string(index=False))

print("\nFILES SAVED:")
print("experiments/distribution_shift_predictions_16.csv")
print("experiments/distribution_shift_summary_16.csv")
print("experiments/distribution_shift_class_analysis_16.csv")
print("experiments/distribution_shift_generators_16.csv")
print("experiments/distribution_shift_ks_16.csv")

print("\nEXPERIMENT 16 COMPLETED!")
