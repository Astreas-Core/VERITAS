import pandas as pd
import numpy as np
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]

INPUT = ROOT / "experiments/distribution_shift_predictions_16.csv"
OUTPUT = ROOT / "experiments/threshold_optimization_21.csv"
REPORT = ROOT / "experiments/threshold_optimization_21.txt"

df = pd.read_csv(INPUT)

thresholds = np.arange(0.05, 0.951, 0.01)

models = ["EfficientNet", "ViT-Tiny", "Fixed Ensemble"]

selected_thresholds = {}
results = []

print("\nVERITAS EXPERIMENT 21")
print("THRESHOLD OPTIMIZATION ANALYSIS")
print("=" * 75)

# Select thresholds using DEVELOPMENT data only.
for model in models:

    dev = df[
        (df["dataset"] == "Development") &
        (df["model"] == model)
    ]

    actual = dev["actual_label"].to_numpy()
    scores = dev["ai_probability"].to_numpy()

    candidates = []

    for threshold in thresholds:

        predicted = (scores >= threshold).astype(int)

        tp = int(((actual == 1) & (predicted == 1)).sum())
        tn = int(((actual == 0) & (predicted == 0)).sum())
        fp = int(((actual == 0) & (predicted == 1)).sum())
        fn = int(((actual == 1) & (predicted == 0)).sum())

        precision = tp / (tp + fp) if tp + fp else 0
        recall = tp / (tp + fn) if tp + fn else 0

        f1 = (
            2 * precision * recall / (precision + recall)
            if precision + recall else 0
        )

        fpr = fp / (fp + tn) if fp + tn else 0

        candidates.append({
            "threshold": round(float(threshold), 2),
            "precision": precision,
            "recall": recall,
            "f1": f1,
            "fpr": fpr,
            "accuracy": (tp + tn) / len(actual),
            "tp": tp,
            "tn": tn,
            "fp": fp,
            "fn": fn
        })

    eligible = [
        item for item in candidates
        if item["fpr"] <= 0.10
    ]

    if not eligible:
        raise RuntimeError(
            f"No threshold satisfies the 10% FPR limit for {model}"
        )

    # Maximize F1; use lower FPR as a tie-breaker.
    best = max(
        eligible,
        key=lambda x: (x["f1"], -x["fpr"])
    )

    selected_thresholds[model] = best["threshold"]

    print(f"\n{model}")
    print("-" * 50)
    print("Selected threshold:", best["threshold"])
    print("Development accuracy:", round(best["accuracy"] * 100, 2), "%")
    print("Development precision:", round(best["precision"] * 100, 2), "%")
    print("Development recall:", round(best["recall"] * 100, 2), "%")
    print("Development F1:", round(best["f1"] * 100, 2), "%")
    print("Development FPR:", round(best["fpr"] * 100, 2), "%")

# Evaluate locked thresholds on both datasets.
for dataset in ["Development", "Official"]:

    for model in models:

        subset = df[
            (df["dataset"] == dataset) &
            (df["model"] == model)
        ]

        actual = subset["actual_label"].to_numpy()
        scores = subset["ai_probability"].to_numpy()

        threshold = selected_thresholds[model]
        predicted = (scores >= threshold).astype(int)

        tp = int(((actual == 1) & (predicted == 1)).sum())
        tn = int(((actual == 0) & (predicted == 0)).sum())
        fp = int(((actual == 0) & (predicted == 1)).sum())
        fn = int(((actual == 1) & (predicted == 0)).sum())

        precision = tp / (tp + fp) if tp + fp else 0
        recall = tp / (tp + fn) if tp + fn else 0

        f1 = (
            2 * precision * recall / (precision + recall)
            if precision + recall else 0
        )

        fpr = fp / (fp + tn) if fp + tn else 0
        accuracy = (tp + tn) / len(actual)

        results.append({
            "Dataset": dataset,
            "Model": model,
            "Threshold": threshold,
            "Accuracy (%)": round(accuracy * 100, 2),
            "Precision (%)": round(precision * 100, 2),
            "Recall (%)": round(recall * 100, 2),
            "F1 (%)": round(f1 * 100, 2),
            "FPR (%)": round(fpr * 100, 2),
            "TP": tp,
            "TN": tn,
            "FP": fp,
            "FN": fn
        })

result_df = pd.DataFrame(results)

result_df.to_csv(OUTPUT, index=False)

print("\n\nLOCKED-THRESHOLD EVALUATION")
print("=" * 75)
print(result_df.to_string(index=False))

report = [
    "VERITAS EXPERIMENT 21",
    "THRESHOLD OPTIMIZATION ANALYSIS",
    "=" * 65,
    "",
    "Selection method:",
    "Thresholds selected using Development data only.",
    "Objective: Maximize F1 while maintaining FPR <= 10%.",
    "",
    "Official validation was not used for threshold selection.",
    "",
    "SELECTED THRESHOLDS",
    str(selected_thresholds),
    "",
    "RESULTS",
    result_df.to_string(index=False),
    "",
    "Interpretation:",
    "A higher threshold generally reduces false positives but can increase",
    "false negatives. A lower threshold generally increases AI recall but",
    "may also increase false positives.",
    "",
    "Official results measure how well the development-selected thresholds",
    "transfer to held-out validation data.",
    "",
    "These thresholds are experimental and are not automatically suitable",
    "for deployment."
]

REPORT.write_text("\n".join(report), encoding="utf-8")

print("\nEXPERIMENT 21 COMPLETED")
print("CSV:", OUTPUT)
print("Report:", REPORT)