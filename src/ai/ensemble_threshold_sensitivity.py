from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
    balanced_accuracy_score
)

# ============================================================
# VERITAS EXPERIMENT 30
# ENSEMBLE THRESHOLD SENSITIVITY ANALYSIS
# ============================================================

ROOT = Path(__file__).resolve().parents[2]

INPUT_FILE = ROOT / "experiments" / "distribution_shift_predictions_16.csv"

OUTPUT_FILE = ROOT / "experiments" / "ensemble_threshold_results_30.csv"
REPORT_FILE = ROOT / "experiments" / "ensemble_threshold_analysis_30.txt"

EFFICIENTNET_WEIGHT = 0.45
VIT_WEIGHT = 0.55

THRESHOLDS = np.round(np.arange(0.05, 0.951, 0.01), 2)


# ============================================================
# LOAD AND ALIGN PREDICTIONS
# ============================================================

print("\nVERITAS EXPERIMENT 30")
print("ENSEMBLE THRESHOLD SENSITIVITY ANALYSIS")
print("=" * 75)

df = pd.read_csv(INPUT_FILE)

required_columns = {
    "dataset",
    "generator",
    "actual_label",
    "model",
    "ai_probability"
}

if not required_columns.issubset(df.columns):
    raise ValueError(
        f"Missing columns: {required_columns - set(df.columns)}"
    )

model_order = ["EfficientNet", "ViT-Tiny", "Fixed Ensemble"]

aligned_datasets = {}

for dataset_name in ["Development", "Official"]:

    subset = df[df["dataset"] == dataset_name].copy()
    subset = subset.reset_index(drop=True)

    if len(subset) % 3 != 0:
        raise ValueError(
            f"{dataset_name}: prediction rows are not divisible by 3."
        )

    subset["image_index"] = np.arange(len(subset)) // 3

    # Verify model order within every image triplet
    for start in range(0, len(subset), 3):
        models = subset.loc[
            start:start + 2, "model"
        ].tolist()

        if models != model_order:
            raise ValueError(
                f"Unexpected model order at row {start}: {models}"
            )

    grouped = subset.pivot(
        index="image_index",
        columns="model",
        values="ai_probability"
    )

    metadata = subset.groupby("image_index").first()

    aligned = pd.DataFrame({
        "actual_label": metadata["actual_label"],
        "generator": metadata["generator"],
        "efficientnet_probability": grouped["EfficientNet"],
        "vit_probability": grouped["ViT-Tiny"]
    })

    aligned_datasets[dataset_name] = aligned.reset_index(drop=True)

    print(
        f"{dataset_name}: {len(aligned):,} aligned images verified."
    )


# ============================================================
# CALCULATE 45:55 ENSEMBLE SCORES
# ============================================================

for dataset_name, data in aligned_datasets.items():

    data["ensemble_probability"] = (
        EFFICIENTNET_WEIGHT
        * data["efficientnet_probability"]
        +
        VIT_WEIGHT
        * data["vit_probability"]
    )

    aligned_datasets[dataset_name] = data


# ============================================================
# METRIC CALCULATION
# ============================================================

def calculate_metrics(y_true, probabilities, threshold):

    predictions = (probabilities >= threshold).astype(int)

    tn, fp, fn, tp = confusion_matrix(
        y_true,
        predictions,
        labels=[0, 1]
    ).ravel()

    specificity = tn / (tn + fp) if (tn + fp) else 0
    fpr = fp / (fp + tn) if (fp + tn) else 0

    return {
        "threshold": threshold,
        "accuracy": accuracy_score(y_true, predictions),
        "precision": precision_score(
            y_true, predictions, zero_division=0
        ),
        "recall": recall_score(
            y_true, predictions, zero_division=0
        ),
        "f1": f1_score(
            y_true, predictions, zero_division=0
        ),
        "balanced_accuracy": balanced_accuracy_score(
            y_true, predictions
        ),
        "specificity": specificity,
        "false_positive_rate": fpr,
        "TN": tn,
        "FP": fp,
        "FN": fn,
        "TP": tp
    }


# ============================================================
# DEVELOPMENT THRESHOLD SWEEP
# ============================================================

development = aligned_datasets["Development"]

y_dev = development["actual_label"].to_numpy()
p_dev = development["ensemble_probability"].to_numpy()

development_results = []

print("\nEvaluating Development thresholds...")

for threshold in THRESHOLDS:

    metrics = calculate_metrics(
        y_dev,
        p_dev,
        threshold
    )

    development_results.append(metrics)

development_results = pd.DataFrame(development_results)

# Highest F1; if tied, choose threshold closest to 0.50
best_f1 = development_results["f1"].max()

candidates = development_results[
    np.isclose(development_results["f1"], best_f1)
].copy()

candidates["distance_from_default"] = (
    candidates["threshold"] - 0.50
).abs()

best_row = candidates.sort_values(
    "distance_from_default"
).iloc[0]

selected_threshold = float(best_row["threshold"])

print("\nTOP 10 DEVELOPMENT THRESHOLDS")
print("=" * 75)

print(
    development_results.sort_values(
        "f1", ascending=False
    ).head(10).to_string(index=False)
)

print("\nSELECTED THRESHOLD")
print("-" * 75)
print(f"Selected threshold: {selected_threshold:.2f}")
print(f"Development F1: {best_row['f1'] * 100:.2f}%")


# ============================================================
# OFFICIAL EVALUATION
# ============================================================

official = aligned_datasets["Official"]

y_official = official["actual_label"].to_numpy()
p_official = official["ensemble_probability"].to_numpy()

official_default = calculate_metrics(
    y_official,
    p_official,
    0.50
)

official_selected = calculate_metrics(
    y_official,
    p_official,
    selected_threshold
)


# ============================================================
# GENERATOR-WISE OFFICIAL ANALYSIS
# ============================================================

generator_results = []

for generator in sorted(official["generator"].unique()):

    subset = official[official["generator"] == generator]

    y = subset["actual_label"].to_numpy()
    probabilities = subset["ensemble_probability"].to_numpy()

    metrics = calculate_metrics(
        y,
        probabilities,
        selected_threshold
    )

    generator_results.append({
        "generator": generator,
        "images": len(subset),
        "accuracy": metrics["accuracy"],
        "precision": metrics["precision"],
        "recall": metrics["recall"],
        "f1": metrics["f1"],
        "specificity": metrics["specificity"],
        "false_positive_rate": metrics["false_positive_rate"],
        "FP": metrics["FP"],
        "FN": metrics["FN"]
    })

generator_results = pd.DataFrame(generator_results)


# ============================================================
# SAVE THRESHOLD SWEEP RESULTS
# ============================================================

development_results.insert(
    0, "dataset", "Development"
)

development_results["selected_threshold"] = (
    development_results["threshold"] == selected_threshold
)

official_comparison = pd.DataFrame([
    {"dataset": "Official_Default_0.50", **official_default},
    {
        "dataset": f"Official_Selected_{selected_threshold:.2f}",
        **official_selected
    }
])

official_comparison["selected_threshold"] = [
    False, True
]

final_results = pd.concat(
    [development_results, official_comparison],
    ignore_index=True
)

final_results.to_csv(OUTPUT_FILE, index=False)

generator_results.to_csv(
    ROOT / "experiments" / "ensemble_threshold_generators_30.csv",
    index=False
)


# ============================================================
# REPORT
# ============================================================

def format_metrics(name, metrics):

    return (
        f"{name}\n"
        f"Accuracy:          {metrics['accuracy'] * 100:.2f}%\n"
        f"Precision:         {metrics['precision'] * 100:.2f}%\n"
        f"Recall:            {metrics['recall'] * 100:.2f}%\n"
        f"F1 Score:          {metrics['f1'] * 100:.2f}%\n"
        f"Balanced Accuracy: {metrics['balanced_accuracy'] * 100:.2f}%\n"
        f"Specificity:       {metrics['specificity'] * 100:.2f}%\n"
        f"False Positive Rate: {metrics['false_positive_rate'] * 100:.2f}%\n"
        f"TN: {metrics['TN']} | FP: {metrics['FP']} | "
        f"FN: {metrics['FN']} | TP: {metrics['TP']}\n"
    )


report = []

report.append("VERITAS EXPERIMENT 30")
report.append("ENSEMBLE THRESHOLD SENSITIVITY ANALYSIS")
report.append("=" * 75)

report.append(
    f"\nEnsemble weights: EfficientNet={EFFICIENTNET_WEIGHT:.2f}, "
    f"ViT-Tiny={VIT_WEIGHT:.2f}"
)

report.append(
    f"Threshold search: {THRESHOLDS[0]:.2f} to "
    f"{THRESHOLDS[-1]:.2f}"
)

report.append(
    "\nThreshold selection criterion: Maximum Development F1."
)

report.append(
    f"Selected threshold: {selected_threshold:.2f}"
)

report.append(
    f"Development F1: {best_row['f1'] * 100:.2f}%"
)

report.append("\n" + "=" * 75)
report.append(format_metrics("OFFICIAL DEFAULT THRESHOLD (0.50)", official_default))

report.append("\n" + "=" * 75)
report.append(
    format_metrics(
        f"OFFICIAL SELECTED THRESHOLD ({selected_threshold:.2f})",
        official_selected
    )
)

report.append("\n" + "=" * 75)
report.append("OFFICIAL GENERATOR-WISE RESULTS")
report.append(generator_results.to_string(index=False))

report.append("\n" + "=" * 75)
report.append("INTERPRETATION")
report.append(
    "The threshold was selected using Development data only. "
    "Official validation was evaluated using the locked threshold."
)

report.append(
    "Changing the threshold changes the precision-recall trade-off. "
    "A higher F1 score does not necessarily mean better performance "
    "for every application."
)

report.append(
    "This experiment evaluates a classification decision threshold. "
    "It does not establish probability calibration or authenticity."
)

REPORT_FILE.write_text(
    "\n".join(report),
    encoding="utf-8"
)

print("\nOFFICIAL VALIDATION COMPARISON")
print("=" * 75)

print(
    pd.DataFrame([
        {"Threshold": "0.50", **official_default},
        {
            "Threshold": f"{selected_threshold:.2f}",
            **official_selected
        }
    ]).to_string(index=False)
)

print("\nEXPERIMENT 30 COMPLETED")
print(f"Threshold results: {OUTPUT_FILE}")
print(f"Generator results: experiments/ensemble_threshold_generators_30.csv")
print(f"Report: {REPORT_FILE}")
