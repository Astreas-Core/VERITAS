from pathlib import Path

import pandas as pd

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    balanced_accuracy_score,
    confusion_matrix,
    roc_auc_score,
    average_precision_score
)

ROOT = Path(__file__).resolve().parents[2]

INPUT = ROOT / "experiments/official_validation_predictions_11.csv"

OUTPUT = ROOT / "experiments/leakage_adjusted_metrics_33d.csv"

REPORT = ROOT / "experiments/leakage_adjusted_analysis_33d.txt"

DUPLICATE_INDEX = 66

print("\nVERITAS EXPERIMENT 33D")
print("LEAKAGE-ADJUSTED OFFICIAL EVALUATION")
print("=" * 75)

df = pd.read_csv(INPUT)

if len(df) != 7000:
    raise RuntimeError("Expected exactly 7000 predictions.")

duplicate = df.iloc[DUPLICATE_INDEX]

if duplicate["actual_label"] != 0:
    raise RuntimeError("Unexpected label at duplicate index.")

if duplicate["generator_id"] != 0:
    raise RuntimeError("Unexpected generator at duplicate index.")

print("\nExcluded record:")
print("Index:", DUPLICATE_INDEX)
print("Label:", duplicate["actual_label"])
print("Generator:", duplicate["generator_id"])

adjusted = df.drop(index=DUPLICATE_INDEX).reset_index(drop=True)

if len(adjusted) != 6999:
    raise RuntimeError("Adjusted dataset size is incorrect.")

models = {
    "EfficientNet": (
        "efficientnet_prediction",
        "efficientnet_score"
    ),
    "ViT-Tiny": (
        "vit_prediction",
        "vit_score"
    ),
    "Fixed Ensemble": (
        "fixed_ensemble_prediction",
        "fixed_ensemble_score"
    ),
    "GA Ensemble": (
        "ga_prediction",
        "ga_ensemble_score"
    )
}

actual = adjusted["actual_label"]

results = []

for name, (prediction_column, score_column) in models.items():

    predicted = adjusted[prediction_column]
    scores = adjusted[score_column]

    tn, fp, fn, tp = confusion_matrix(
        actual,
        predicted,
        labels=[0, 1]
    ).ravel()

    results.append({
        "Model": name,
        "Images": len(adjusted),
        "Accuracy (%)": accuracy_score(actual, predicted) * 100,
        "Precision (%)": precision_score(
            actual, predicted, zero_division=0
        ) * 100,
        "Recall (%)": recall_score(
            actual, predicted, zero_division=0
        ) * 100,
        "F1 (%)": f1_score(
            actual, predicted, zero_division=0
        ) * 100,
        "Balanced Accuracy (%)": balanced_accuracy_score(
            actual, predicted
        ) * 100,
        "ROC-AUC": roc_auc_score(actual, scores),
        "Average Precision": average_precision_score(
            actual, scores
        ),
        "TN": tn,
        "FP": fp,
        "FN": fn,
        "TP": tp
    })

results_df = pd.DataFrame(results)

results_df.to_csv(OUTPUT, index=False)

report = [
    "VERITAS EXPERIMENT 33D",
    "LEAKAGE-ADJUSTED OFFICIAL EVALUATION",
    "=" * 75,
    "",
    "Original Official Validation images: 7000",
    "Excluded confirmed duplicate images: 1",
    "Adjusted evaluation images: 6999",
    "Excluded prediction index: 66",
    "Original experiment results preserved.",
    "",
    "ADJUSTED MODEL RESULTS",
    results_df.round(5).to_string(index=False),
    "",
    "LIMITATIONS",
    "This adjustment excludes one confirmed visual duplicate.",
    "It does not establish complete source-level independence.",
    "The results remain limited to the dataset's represented generators."
]

REPORT.write_text("\n".join(report), encoding="utf-8")

print("\nLEAKAGE-ADJUSTED RESULTS")
print("=" * 75)
print(results_df.round(4).to_string(index=False))

print("\nFILES SAVED")
print(OUTPUT)
print(REPORT)

print("\nEXPERIMENT 33D COMPLETED")
