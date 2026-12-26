import pandas as pd
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]

INPUT_FILE = PROJECT_ROOT / "experiments/distribution_shift_predictions_16.csv"
OUTPUT_FILE = PROJECT_ROOT / "experiments/generator_generalization_17.csv"
REPORT_FILE = PROJECT_ROOT / "experiments/generator_generalization_17.txt"

df = pd.read_csv(INPUT_FILE)

results = []

for (dataset, generator, model), group in df.groupby(
    ["dataset", "generator", "model"]
):
    actual = group["actual_label"]
    predicted = group["predicted_label"]

    total = len(group)
    correct = int((actual == predicted).sum())

    fp = int(((actual == 0) & (predicted == 1)).sum())
    fn = int(((actual == 1) & (predicted == 0)).sum())

    real_count = int((actual == 0).sum())
    ai_count = int((actual == 1).sum())

    ai_recall = (
        (ai_count - fn) / ai_count * 100
        if ai_count else None
    )

    real_specificity = (
        (real_count - fp) / real_count * 100
        if real_count else None
    )

    results.append({
        "Dataset": dataset,
        "Generator": generator,
        "Model": model,
        "Images": total,
        "Accuracy (%)": round(correct / total * 100, 2),
        "AI Recall (%)": round(ai_recall, 2) if ai_recall is not None else "N/A",
        "Real Specificity (%)": round(real_specificity, 2)
        if real_specificity is not None else "N/A",
        "False Positives": fp,
        "False Negatives": fn
    })

result_df = pd.DataFrame(results)

result_df.to_csv(OUTPUT_FILE, index=False)

print("\nVERITAS EXPERIMENT 17")
print("GENERATOR GENERALIZATION ANALYSIS")
print("=" * 75)

for dataset in ["Development", "Official"]:
    print(f"\n{dataset.upper()} RESULTS")
    print("-" * 75)

    subset = result_df[result_df["Dataset"] == dataset]

    print(subset.to_string(index=False))

print("\nHARDEST AI GENERATORS")
print("=" * 75)

ai_results = result_df[
    result_df["Generator"] != "Real"
].copy()

ai_results["AI Recall (%)"] = pd.to_numeric(
    ai_results["AI Recall (%)"]
)

hardest = (
    ai_results.groupby(["Dataset", "Generator"])["AI Recall (%)"]
    .mean()
    .reset_index()
    .sort_values(["Dataset", "AI Recall (%)"])
)

print(hardest.to_string(index=False))

report = [
    "VERITAS EXPERIMENT 17",
    "GENERATOR GENERALIZATION ANALYSIS",
    "=" * 65,
    "",
    "Purpose:",
    "Analyze detection performance across different AI generators.",
    "",
    "Metrics:",
    "Accuracy, AI recall, real specificity, false positives and false negatives.",
    "",
    result_df.to_string(index=False),
    "",
    "HARDEST AI GENERATORS",
    hardest.to_string(index=False),
    "",
    "Interpretation:",
    "Lower AI recall indicates that more generated images were missed.",
    "Lower real specificity indicates more real images were incorrectly flagged.",
    "",
    "Note: These results measure performance on the tested dataset,",
    "not guaranteed performance on every real-world image source."
]

REPORT_FILE.write_text("\n".join(report), encoding="utf-8")

print("\nEXPERIMENT 17 ANALYSIS COMPLETED")
print("CSV:", OUTPUT_FILE)
print("Report:", REPORT_FILE)