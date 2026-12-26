import numpy as np
import pandas as pd

from pathlib import Path
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    balanced_accuracy_score,
    roc_auc_score,
    average_precision_score
)

# --------------------------------------------------
# CONFIGURATION
# --------------------------------------------------

INPUT_FILE = "experiments/distribution_shift_predictions_16.csv"

OUTPUT_FILE = "experiments/ensemble_weight_results_28.csv"
REPORT_FILE = "experiments/ensemble_weight_analysis_28.txt"

THRESHOLD = 0.50
WEIGHTS = np.round(np.arange(0.0, 1.01, 0.05), 2)

# --------------------------------------------------
# LOAD DATA
# --------------------------------------------------

df = pd.read_csv(INPUT_FILE)

results = []

report = [
    "VERITAS EXPERIMENT 28",
    "ENSEMBLE WEIGHT SENSITIVITY ANALYSIS",
    "=" * 75
]

# --------------------------------------------------
# EVALUATION FUNCTION
# --------------------------------------------------

def evaluate(labels, probabilities):

    predictions = (probabilities >= THRESHOLD).astype(int)

    return {
        "Accuracy": accuracy_score(labels, predictions),
        "Precision": precision_score(
            labels, predictions, zero_division=0
        ),
        "Recall": recall_score(
            labels, predictions, zero_division=0
        ),
        "F1": f1_score(
            labels, predictions, zero_division=0
        ),
        "Balanced Accuracy": balanced_accuracy_score(
            labels, predictions
        ),
        "ROC-AUC": roc_auc_score(labels, probabilities),
        "Average Precision": average_precision_score(
            labels, probabilities
        )
    }


# --------------------------------------------------
# PROCESS DEVELOPMENT AND OFFICIAL
# --------------------------------------------------

for dataset_name in ["Development", "Official"]:

    subset = df[df["dataset"] == dataset_name]

    eff = subset[
        subset["model"] == "EfficientNet"
    ].reset_index(drop=True)

    vit = subset[
        subset["model"] == "ViT-Tiny"
    ].reset_index(drop=True)

    if not (
        np.array_equal(
            eff["actual_label"].to_numpy(),
            vit["actual_label"].to_numpy()
        )
        and np.array_equal(
            eff["generator"].to_numpy(),
            vit["generator"].to_numpy()
        )
    ):
        raise ValueError("Model prediction alignment failed.")

    labels = eff["actual_label"].to_numpy()

    eff_probs = eff["ai_probability"].to_numpy()
    vit_probs = vit["ai_probability"].to_numpy()

    print(f"\nProcessing {dataset_name}...")

    for weight in WEIGHTS:

        vit_weight = 1.0 - weight

        ensemble_probs = (
            weight * eff_probs
            + vit_weight * vit_probs
        )

        metrics = evaluate(labels, ensemble_probs)

        results.append({
            "Dataset": dataset_name,
            "EfficientNet Weight": weight,
            "ViT Weight": vit_weight,
            "Threshold": THRESHOLD,
            **metrics
        })


# --------------------------------------------------
# RESULTS TABLE
# --------------------------------------------------

results_df = pd.DataFrame(results)

dev_results = results_df[
    results_df["Dataset"] == "Development"
].copy()

official_results = results_df[
    results_df["Dataset"] == "Official"
].copy()

# Select weight using Development F1 only.
best_dev = dev_results.loc[
    dev_results["F1"].idxmax()
]

best_weight = best_dev["EfficientNet Weight"]
best_vit_weight = best_dev["ViT Weight"]

# Retrieve the same locked weight on Official.
locked_official = official_results[
    official_results["EfficientNet Weight"] == best_weight
].iloc[0]

equal_dev = dev_results[
    dev_results["EfficientNet Weight"] == 0.50
].iloc[0]

equal_official = official_results[
    official_results["EfficientNet Weight"] == 0.50
].iloc[0]


# --------------------------------------------------
# REPORT
# --------------------------------------------------

report.extend([
    "",
    "CONFIGURATION",
    "-" * 75,
    f"Threshold: {THRESHOLD}",
    f"Weight combinations: {len(WEIGHTS)}",
    "",
    "BEST DEVELOPMENT WEIGHT",
    "-" * 75,
    f"EfficientNet: {best_weight:.2f}",
    f"ViT-Tiny: {best_vit_weight:.2f}",
    f"Development F1: {best_dev['F1']:.4f}",
    "",
    "LOCKED OFFICIAL PERFORMANCE",
    "-" * 75,
])

for metric in [
    "Accuracy",
    "Precision",
    "Recall",
    "F1",
    "Balanced Accuracy",
    "ROC-AUC",
    "Average Precision"
]:

    report.append(
        f"{metric}: {locked_official[metric]:.4f}"
    )

report.extend([
    "",
    "EQUAL-WEIGHT COMPARISON",
    "-" * 75,
    f"Development F1: {equal_dev['F1']:.4f}",
    f"Official F1: {equal_official['F1']:.4f}",
    "",
    "WEIGHT SENSITIVITY INTERPRETATION",
    "-" * 75,
])

if locked_official["F1"] > equal_official["F1"]:
    report.append(
        "Development-selected weights improved Official F1 "
        "relative to equal weights."
    )

elif locked_official["F1"] < equal_official["F1"]:
    report.append(
        "Equal weights performed better on Official validation."
    )

else:
    report.append(
        "Both configurations produced equal Official F1."
    )

report.extend([
    "",
    "IMPORTANT:",
    "Official validation was not used to select the weights.",
    "The selected weights were determined using Development only.",
    "Threshold remained fixed at 0.50.",
    "",
    "EXPERIMENT 28 COMPLETED!"
])


# --------------------------------------------------
# SAVE
# --------------------------------------------------

Path("experiments").mkdir(exist_ok=True)

results_df.to_csv(OUTPUT_FILE, index=False)

with open(REPORT_FILE, "w", encoding="utf-8") as file:
    file.write("\n".join(report))


# --------------------------------------------------
# DISPLAY
# --------------------------------------------------

print("\n" + "\n".join(report))

print("\nTOP 5 DEVELOPMENT WEIGHTS")

print(
    dev_results.sort_values(
        "F1", ascending=False
    ).head(5).round(4).to_string(index=False)
)

print("\nFILES SAVED:")
print(OUTPUT_FILE)
print(REPORT_FILE)