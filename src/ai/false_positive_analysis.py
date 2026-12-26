import pandas as pd
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]

INPUT = ROOT / "experiments/distribution_shift_predictions_16.csv"
OUTPUT = ROOT / "experiments/false_positive_analysis_19.csv"
REPORT = ROOT / "experiments/false_positive_analysis_19.txt"

df = pd.read_csv(INPUT)

# Only genuine images
real_df = df[df["actual_label"] == 0].copy()

results = []

for (dataset, model), group in real_df.groupby(["dataset", "model"]):

    total = len(group)

    false_positives = group[group["predicted_label"] == 1]

    fp_count = len(false_positives)

    results.append({
        "Dataset": dataset,
        "Model": model,
        "Real Images": total,
        "False Positives": fp_count,
        "False Positive Rate (%)": round(fp_count / total * 100, 2),
        "Specificity (%)": round((total - fp_count) / total * 100, 2),
        "Mean FP AI Probability (%)": round(
            false_positives["ai_probability"].mean() * 100, 2
        ) if fp_count else 0,
        "Mean FP Confidence (%)": round(
            false_positives["confidence"].mean() * 100, 2
        ) if fp_count else 0
    })

result_df = pd.DataFrame(results)

result_df.to_csv(OUTPUT, index=False)

print("\nVERITAS EXPERIMENT 19")
print("FALSE POSITIVE ANALYSIS")
print("=" * 75)

print(result_df.to_string(index=False))

print("\nGENUINE IMAGE MISCLASSIFICATION SUMMARY")
print("=" * 75)

for dataset in ["Development", "Official"]:

    subset = result_df[result_df["Dataset"] == dataset]

    print(f"\n{dataset.upper()}")

    for _, row in subset.iterrows():
        print(
            f"{row['Model']}: "
            f"{row['False Positives']}/{row['Real Images']} "
            f"({row['False Positive Rate (%)']}% FPR)"
        )

report_text = [
    "VERITAS EXPERIMENT 19",
    "FALSE POSITIVE ANALYSIS",
    "=" * 65,
    "",
    "Objective:",
    "Analyze genuine images incorrectly classified as AI-generated.",
    "",
    "Metrics:",
    "False positive rate, specificity and false-positive confidence.",
    "",
    result_df.to_string(index=False),
    "",
    "Interpretation:",
    "A false positive occurs when a genuine image is classified as AI-generated.",
    "Higher false-positive rates indicate weaker protection against incorrectly",
    "flagging genuine images.",
    "",
    "Mean FP AI probability measures the average AI-class score among false positives.",
    "It is a model score and should not automatically be interpreted as a calibrated probability.",
    "",
    "These results apply to the tested dataset, not all genuine images."
]

REPORT.write_text("\n".join(report_text), encoding="utf-8")

print("\nEXPERIMENT 19 COMPLETED")
print("CSV:", OUTPUT)
print("Report:", REPORT)