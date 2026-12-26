import pandas as pd
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]

INPUT = ROOT / "experiments/distribution_shift_predictions_16.csv"
OUTPUT = ROOT / "experiments/model_disagreement_18.csv"
REPORT = ROOT / "experiments/model_disagreement_18.txt"

df = pd.read_csv(INPUT)

results = []

for (dataset, generator), group in df.groupby(
    ["dataset", "generator"]
):

    # Preserve original row alignment using grouped row order.
    eff = group[group["model"] == "EfficientNet"]["predicted_label"].to_numpy()
    vit = group[group["model"] == "ViT-Tiny"]["predicted_label"].to_numpy()
    ensemble = group[group["model"] == "Fixed Ensemble"]["predicted_label"].to_numpy()

    if not (len(eff) == len(vit) == len(ensemble)):
        raise ValueError(f"Prediction count mismatch: {dataset}, {generator}")

    actual = group[group["model"] == "EfficientNet"]["actual_label"].to_numpy()

    disagreement = eff != vit
    count = int(disagreement.sum())

    if count:
        eff_correct = int((eff[disagreement] == actual[disagreement]).sum())
        vit_correct = int((vit[disagreement] == actual[disagreement]).sum())
        ensemble_correct = int(
            (ensemble[disagreement] == actual[disagreement]).sum()
        )
    else:
        eff_correct = vit_correct = ensemble_correct = 0

    results.append({
        "Dataset": dataset,
        "Generator": generator,
        "Images": len(actual),
        "Disagreements": count,
        "Disagreement (%)": round(count / len(actual) * 100, 2),
        "EfficientNet Correct": eff_correct,
        "ViT Correct": vit_correct,
        "Ensemble Correct": ensemble_correct
    })

result_df = pd.DataFrame(results)
result_df.to_csv(OUTPUT, index=False)

print("\nVERITAS EXPERIMENT 18")
print("MODEL DISAGREEMENT ANALYSIS")
print("=" * 75)

print(result_df.to_string(index=False))

print("\nOVERALL DISAGREEMENT SUMMARY")
print("=" * 75)

for dataset in ["Development", "Official"]:
    subset = result_df[result_df["Dataset"] == dataset]

    total_images = subset["Images"].sum()
    total_disagreements = subset["Disagreements"].sum()

    print(f"\n{dataset}:")
    print("Total images:", total_images)
    print("Disagreements:", total_disagreements)
    print(
        "Disagreement rate:",
        round(total_disagreements / total_images * 100, 2), "%"
    )

    if total_disagreements:
        print(
            "EfficientNet correct during disagreements:",
            subset["EfficientNet Correct"].sum()
        )
        print(
            "ViT correct during disagreements:",
            subset["ViT Correct"].sum()
        )
        print(
            "Ensemble correct during disagreements:",
            subset["Ensemble Correct"].sum()
        )

report_text = [
    "VERITAS EXPERIMENT 18",
    "MODEL DISAGREEMENT ANALYSIS",
    "=" * 65,
    "",
    "Purpose:",
    "Measure complementary prediction behavior between EfficientNet and ViT-Tiny.",
    "",
    result_df.to_string(index=False),
    "",
    "Interpretation:",
    "Disagreements identify samples where model predictions differ.",
    "Correctness counts show which model performs better on those samples.",
    "Ensemble correctness measures whether soft voting resolves these cases.",
    "",
    "Note: Disagreement does not automatically mean that either model is wrong."
]

REPORT.write_text("\n".join(report_text), encoding="utf-8")

print("\nEXPERIMENT 18 COMPLETED")
print("CSV:", OUTPUT)
print("Report:", REPORT)