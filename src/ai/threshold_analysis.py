import sys
from pathlib import Path

import torch
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from tqdm import tqdm

PROJECT_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT_ROOT))

from models.image_detection.efficientnet_detector import EfficientNetDetector
from src.data.dataset_loader import get_data_loaders
from src.ai.device import DEVICE


# ==========================================
# CONFIGURATION
# ==========================================

CHECKPOINT = "models/checkpoints/efficientnet_b0_finetuned.pth"

OUTPUT_CSV = "experiments/threshold_results_03.csv"
OUTPUT_PLOT = "experiments/threshold_analysis_03.png"
OUTPUT_REPORT = "experiments/threshold_analysis_03.txt"


# ==========================================
# LOAD MODEL
# ==========================================

print("VERITAS THRESHOLD ANALYSIS")
print("==========================")

model = EfficientNetDetector()

checkpoint = torch.load(
    CHECKPOINT,
    map_location=DEVICE,
    weights_only=True
)
model.load_state_dict(checkpoint["model_state_dict"])

model.eval()

print("Model loaded successfully!")
print("Device:", DEVICE)


# ==========================================
# LOAD VALIDATION DATA
# ==========================================

_, validation_loader = get_data_loaders(batch_size=16)

actual_labels = []
ai_probabilities = []

print("\nCollecting predictions...")

with torch.no_grad():

    for images, labels in tqdm(validation_loader):

        images = images.to(DEVICE)

        outputs = model(images)

        probabilities = torch.softmax(outputs, dim=1)

        ai_scores = probabilities[:, 1]

        actual_labels.extend(labels.numpy())
        ai_probabilities.extend(ai_scores.cpu().numpy())


actual_labels = np.array(actual_labels)
ai_probabilities = np.array(ai_probabilities)


# ==========================================
# THRESHOLD EVALUATION
# ==========================================

thresholds = np.arange(0.30, 0.751, 0.05)

results = []

for threshold in thresholds:

    predictions = (ai_probabilities >= threshold).astype(int)

    tp = np.sum((actual_labels == 1) & (predictions == 1))
    tn = np.sum((actual_labels == 0) & (predictions == 0))
    fp = np.sum((actual_labels == 0) & (predictions == 1))
    fn = np.sum((actual_labels == 1) & (predictions == 0))

    accuracy = (tp + tn) / len(actual_labels)

    precision = tp / (tp + fp) if (tp + fp) else 0

    recall = tp / (tp + fn) if (tp + fn) else 0

    f1 = (
        2 * precision * recall / (precision + recall)
        if (precision + recall)
        else 0
    )

    results.append({
        "Threshold": round(float(threshold), 2),
        "Accuracy": round(accuracy * 100, 2),
        "Precision": round(precision * 100, 2),
        "Recall": round(recall * 100, 2),
        "F1 Score": round(f1 * 100, 2),
        "False Positives": int(fp),
        "False Negatives": int(fn)
    })


# ==========================================
# SAVE RESULTS
# ==========================================

df = pd.DataFrame(results)

df.to_csv(OUTPUT_CSV, index=False)

print("\nTHRESHOLD RESULTS")
print("=================")

print(df.to_string(index=False))


# ==========================================
# BEST THRESHOLD
# ==========================================

best_row = df.loc[df["F1 Score"].idxmax()]

print("\nBEST F1 THRESHOLD")
print("=================")
print(best_row.to_string())


# ==========================================
# VISUALIZATION
# ==========================================

plt.figure(figsize=(10, 6))

plt.plot(df["Threshold"], df["Accuracy"], marker="o", label="Accuracy")
plt.plot(df["Threshold"], df["Precision"], marker="o", label="Precision")
plt.plot(df["Threshold"], df["Recall"], marker="o", label="Recall")
plt.plot(df["Threshold"], df["F1 Score"], marker="o", label="F1 Score")

plt.xlabel("Classification Threshold")
plt.ylabel("Performance (%)")
plt.title("VERITAS Threshold Optimization - Experiment 03")

plt.xticks(thresholds)
plt.ylim(0, 100)

plt.grid(True)
plt.legend()
plt.tight_layout()

plt.savefig(OUTPUT_PLOT, dpi=300)

plt.show()


# ==========================================
# SAVE REPORT
# ==========================================

with open(OUTPUT_REPORT, "w") as file:

    file.write("VERITAS - THRESHOLD ANALYSIS\n")
    file.write("============================\n\n")

    file.write("Experiment: 03\n")
    file.write("Model: EfficientNet-B0 Fine-Tuned\n")
    file.write("Checkpoint: efficientnet_b0_finetuned.pth\n\n")

    file.write("THRESHOLD RESULTS\n")
    file.write("-----------------\n")

    file.write(df.to_string(index=False))

    file.write("\n\nBEST F1 THRESHOLD\n")
    file.write("-----------------\n")

    file.write(best_row.to_string())

    file.write("\n\nSTATUS: COMPLETED\n")

print("\nResults saved successfully!")
print("CSV:", OUTPUT_CSV)
print("Plot:", OUTPUT_PLOT)
print("Report:", OUTPUT_REPORT)