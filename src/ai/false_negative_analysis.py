import pandas as pd
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]

INPUT = ROOT / "experiments/distribution_shift_predictions_16.csv"
OUTPUT = ROOT / "experiments/false_negative_analysis_20.csv"
REPORT = ROOT / "experiments/false_negative_analysis_20.txt"

df = pd.read_csv(INPUT)

# Only AI-generated images
ai_df = df[df["actual_label"] == 1].copy()

results = []

for (dataset, generator, model), group in ai_df.groupby(
    ["dataset", "generator", "model"]
):

    total = len(group)

    false_negatives = group[group["predicted_label"] == 0]

    fn_count = len(false_negatives)

    results.append({
        "Dataset": dataset,
        "Generator": generator,
        "Model": model,
        "AI Images": total,
        "False Negatives": fn_count,
        "False Negative Rate (%)": round(fn_count / total * 100, 2),
        "AI Recall (%)": round((total - fn_count) / total * 100, 2),
        "Mean FN AI Probability (%)": round(
            false_negatives["ai_probability"].mean() * 100, 2
        ) if fn_count else 0,
        "Mean FN Confidence (%)": round(
            false_negatives["confidence"].mean() * 100, 2
        ) if fn_count else 0
    })

result_df = pd.DataFrame(results)

result_df.to_csv(OUTPUT, index=False)

print("\nVERITAS EXPERIMENT 20")
print("FALSE NEGATIVE ANALYSIS")
print("=" * 85)

for dataset in ["Development", "Official"]:

    subset = result_df[result_df["Dataset"] == dataset]

    print(f"\n{dataset.upper()} RESULTS")
    print("-" * 85)

    print(subset.to_string(index=False))

print("\nMOST DIFFICULT AI GENERATORS")
print("=" * 85)

hardest = (
    result_df.groupby(["Dataset", "Generator"])["False Negative Rate (%)"]
    .mean()
    .reset_index()
    .sort_values(["Dataset", "False Negative Rate (%)"], ascending=[True, False])
)

print(hardest.to_string(index=False))

report_text = [
    "VERITAS EXPERIMENT 20",
    "FALSE NEGATIVE ANALYSIS",
    "=" * 65,
    "",
    "Objective:",
    "Analyze AI-generated images incorrectly classified as genuine.",
    "",
    "Metrics:",
    "False negative rate, AI recall and false-negative confidence.",
    "",
    result_df.to_string(index=False),
    "",
    "MOST DIFFICULT AI GENERATORS",
    hardest.to_string(index=False),
    "",
    "Interpretation:",
    "A false negative occurs when an AI-generated image is classified as genuine.",
    "Higher false-negative rates indicate weaker detection of generated images.",
    "",
    "These results apply to the tested dataset, not all AI generators."
]

REPORT.write_text("\n".join(report_text), encoding="utf-8")

print("\nEXPERIMENT 20 COMPLETED")
print("CSV:", OUTPUT)
print("Report:", REPORT)