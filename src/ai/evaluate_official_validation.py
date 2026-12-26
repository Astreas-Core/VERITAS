import sys
import io
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT_ROOT))

import torch
import torch.nn.functional as F
import numpy as np
import pandas as pd
import pyarrow.parquet as pq

from PIL import Image
from tqdm import tqdm
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    balanced_accuracy_score,
    confusion_matrix
)

from src.ai.device import DEVICE
from src.data.preprocessing import validation_transforms

from models.image_detection.efficientnet_detector import EfficientNetDetector
from models.image_detection.vit_detector import ViTDetector


# --------------------------------------------------
# CONFIGURATION
# --------------------------------------------------

DATA_DIR = Path(
    r"D:\VERITAS_DATA\hf_cache\datasets--TheKernel01--Tiny-GenImage"
    r"\snapshots\89c4fe9efd0ebc7ce5c7641ef57d578ccd639c69\data"
)

CHECKPOINT_DIR = PROJECT_ROOT / "models/checkpoints"
EXPERIMENT_DIR = PROJECT_ROOT / "experiments"

BATCH_SIZE = 8

# Average parameters from GA seeds 42, 21 and 7
EFF_WEIGHT = 0.4928
VIT_WEIGHT = 0.5072
GA_THRESHOLD = 0.5161

GENERATOR_NAMES = {
    0: "Real",
    1: "ADM",
    2: "BigGAN",
    3: "GLIDE",
    4: "Midjourney",
    6: "SD15",
    7: "VQDM",
    8: "Wukong"
}


# --------------------------------------------------
# LOAD MODELS
# --------------------------------------------------

print("\nVERITAS EXPERIMENT 11")
print("OFFICIAL VALIDATION EVALUATION")
print("=" * 55)

efficientnet = EfficientNetDetector()
vit = ViTDetector()

eff_checkpoint = torch.load(
    CHECKPOINT_DIR / "efficientnet_b0_finetuned.pth",
    map_location=DEVICE,
    weights_only=True
)

vit_checkpoint = torch.load(
    CHECKPOINT_DIR / "vit_tiny_finetuned.pth",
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
# FIND OFFICIAL VALIDATION SHARDS
# --------------------------------------------------

parquet_files = sorted(
    DATA_DIR.glob("validation-*.parquet")
)

if len(parquet_files) != 4:
    raise RuntimeError(
        f"Expected 4 validation shards, found {len(parquet_files)}"
    )

print("\nOfficial validation shards:", len(parquet_files))


# --------------------------------------------------
# COLLECT PREDICTIONS
# --------------------------------------------------

results = []

total_images = 0

with torch.inference_mode():

    for parquet_path in parquet_files:

        print("\nReading:", parquet_path.name)

        parquet_file = pq.ParquetFile(parquet_path)

        for record_batch in tqdm(
            parquet_file.iter_batches(batch_size=BATCH_SIZE),
            desc=parquet_path.name
        ):

            image_struct = record_batch.column(
                record_batch.schema.get_field_index("image")
            )

            image_bytes = image_struct.field("bytes")

            labels = record_batch.column(
                record_batch.schema.get_field_index("label")
            ).to_pylist()

            generators = record_batch.column(
                record_batch.schema.get_field_index("generator")
            ).to_pylist()

            image_tensors = []

            for index, raw_bytes in enumerate(
                image_bytes.to_pylist()
            ):

                if raw_bytes is None:
                    raise RuntimeError("Missing image bytes detected")

                try:
                    with Image.open(io.BytesIO(raw_bytes)) as img:
                        image = img.convert("RGB")
                        tensor = validation_transforms(image)

                    image_tensors.append(tensor)

                except Exception as error:
                    raise RuntimeError(
                        f"Image decoding failed in {parquet_path.name}, "
                        f"row {total_images + index}"
                    ) from error

            images = torch.stack(image_tensors).to(DEVICE)

            # Model inference
            eff_output = efficientnet(images)
            vit_output = vit(images)

            eff_scores = F.softmax(
                eff_output, dim=1
            )[:, 1]

            vit_scores = F.softmax(
                vit_output, dim=1
            )[:, 1]

            eff_scores = eff_scores.cpu().numpy()
            vit_scores = vit_scores.cpu().numpy()

            # Fixed ensemble
            fixed_scores = (
                0.5 * eff_scores
                + 0.5 * vit_scores
            )

            # GA-optimized ensemble
            ga_scores = (
                EFF_WEIGHT * eff_scores
                + VIT_WEIGHT * vit_scores
            )

            for i in range(len(labels)):

                results.append({
                    "actual_label": labels[i],
                    "generator_id": generators[i],
                    "efficientnet_score": eff_scores[i],
                    "vit_score": vit_scores[i],
                    "fixed_ensemble_score": fixed_scores[i],
                    "ga_ensemble_score": ga_scores[i]
                })

            total_images += len(labels)


# --------------------------------------------------
# SAVE PREDICTIONS
# --------------------------------------------------

df = pd.DataFrame(results)

if len(df) != 7000:
    raise RuntimeError(
        f"Expected 7000 images, processed {len(df)}"
    )

df["efficientnet_prediction"] = (
    df["efficientnet_score"] >= 0.5
).astype(int)

df["vit_prediction"] = (
    df["vit_score"] >= 0.5
).astype(int)

df["fixed_ensemble_prediction"] = (
    df["fixed_ensemble_score"] >= 0.5
).astype(int)

df["ga_prediction"] = (
    df["ga_ensemble_score"] >= GA_THRESHOLD
).astype(int)

prediction_path = (
    EXPERIMENT_DIR / "official_validation_predictions_11.csv"
)

df.to_csv(prediction_path, index=False)


# --------------------------------------------------
# METRICS
# --------------------------------------------------

def calculate_metrics(actual, predicted):

    tn, fp, fn, tp = confusion_matrix(
        actual,
        predicted,
        labels=[0, 1]
    ).ravel()

    return {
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
        ) * 100,
        "TN": tn,
        "FP": fp,
        "FN": fn,
        "TP": tp
    }


y_true = df["actual_label"]

models = {
    "EfficientNet": "efficientnet_prediction",
    "ViT-Tiny": "vit_prediction",
    "Fixed Ensemble": "fixed_ensemble_prediction",
    "GA Ensemble": "ga_prediction"
}

all_metrics = {}

for model_name, prediction_column in models.items():

    all_metrics[model_name] = calculate_metrics(
        y_true,
        df[prediction_column]
    )


# --------------------------------------------------
# GENERATOR-WISE GA RESULTS
# --------------------------------------------------

generator_results = []

for generator_id, generator_name in GENERATOR_NAMES.items():

    subset = df[df["generator_id"] == generator_id]

    if len(subset) == 0:
        continue

    metrics = calculate_metrics(
        subset["actual_label"],
        subset["ga_prediction"]
    )

    generator_results.append({
        "Generator": generator_name,
        "Images": len(subset),
        "Accuracy (%)": metrics["Accuracy"],
        "False Positives": metrics["FP"],
        "False Negatives": metrics["FN"]
    })


generator_df = pd.DataFrame(generator_results)

generator_df.to_csv(
    EXPERIMENT_DIR / "official_generator_analysis_11.csv",
    index=False
)


# --------------------------------------------------
# DISPLAY RESULTS
# --------------------------------------------------

comparison_df = pd.DataFrame(all_metrics).T

comparison_df.to_csv(
    EXPERIMENT_DIR / "official_model_comparison_11.csv"
)

print("\nTOTAL IMAGES PROCESSED:", len(df))

print("\nMODEL COMPARISON")
print("=" * 70)
print(comparison_df.round(2))

print("\nGA GENERATOR-WISE RESULTS")
print("=" * 70)
print(generator_df.round(2).to_string(index=False))

print("\nGA PARAMETERS USED")
print("EfficientNet:", EFF_WEIGHT)
print("ViT:", VIT_WEIGHT)
print("Threshold:", GA_THRESHOLD)

print("\nFILES SAVED")
print(prediction_path)
print(EXPERIMENT_DIR / "official_model_comparison_11.csv")
print(EXPERIMENT_DIR / "official_generator_analysis_11.csv")

print("\nEXPERIMENT 11 COMPLETED!")