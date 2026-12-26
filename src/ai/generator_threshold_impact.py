from pathlib import Path

import numpy as np
import pandas as pd

# ============================================================
# VERITAS EXPERIMENT 31
# GENERATOR-WISE THRESHOLD IMPACT ANALYSIS
# ============================================================

ROOT = Path(__file__).resolve().parents[2]

INPUT_FILE = ROOT / "experiments" / "distribution_shift_predictions_16.csv"

OUTPUT_FILE = ROOT / "experiments" / "generator_threshold_impact_31.csv"

REPORT_FILE = ROOT / "experiments" / "generator_threshold_impact_31.txt"

EFF_WEIGHT = 0.45
VIT_WEIGHT = 0.55

THRESHOLDS = [0.50, 0.44]


# ============================================================
# LOAD PREDICTIONS
# ============================================================

print("\nVERITAS EXPERIMENT 31")
print("GENERATOR-WISE THRESHOLD IMPACT ANALYSIS")
print("=" * 75)

df = pd.read_csv(INPUT_FILE)

official = df[df["dataset"] == "Official"].copy()
official = official.reset_index(drop=True)

model_order = ["EfficientNet", "ViT-Tiny", "Fixed Ensemble"]

if len(official) % 3 != 0:
    raise ValueError("Official prediction rows are not divisible by 3.")

official["image_index"] = np.arange(len(official)) // 3

for start in range(0, len(official), 3):

    models = official.loc[start:start + 2, "model"].tolist()

    if models != model_order:
        raise ValueError(
            f"Invalid model order at row {start}: {models}"
        )

grouped = official.pivot(
    index="image_index",
    columns="model",
    values="ai_probability"
)

metadata = official.groupby("image_index").first()

data = pd.DataFrame({
    "actual_label": metadata["actual_label"],
    "generator": metadata["generator"],
    "efficientnet_probability": grouped["EfficientNet"],
    "vit_probability": grouped["ViT-Tiny"]
}).reset_index(drop=True)

data["ensemble_probability"] = (
    EFF_WEIGHT * data["efficientnet_probability"]
    + VIT_WEIGHT * data["vit_probability"]
)

print(f"Official images verified: {len(data):,}")


# ============================================================
# GENERATOR-WISE ANALYSIS
# ============================================================

results = []

for generator in sorted(data["generator"].unique()):

    subset = data[data["generator"] == generator]

    y = subset["actual_label"].to_numpy()
    probabilities = subset["ensemble_probability"].to_numpy()

    for threshold in THRESHOLDS:

        predictions = (probabilities >= threshold).astype(int)

        if np.all(y == 1):

            # AI-generated generator subset
            tp = int(np.sum((y == 1) & (predictions == 1)))
            fn = int(np.sum((y == 1) & (predictions == 0)))

            recall = tp / len(y) if len(y) else 0

            results.append({
                "generator": generator,
                "threshold": threshold,
                "images": len(y),
                "category": "AI-generated",
                "recall": recall,
                "false_negative_rate": 1 - recall,
                "specificity": np.nan,
                "false_positive_rate": np.nan,
                "FP": np.nan,
                "FN": fn
            })

        elif np.all(y == 0):

            # Genuine image subset
            tn = int(np.sum((y == 0) & (predictions == 0)))
            fp = int(np.sum((y == 0) & (predictions == 1)))

            specificity = tn / len(y) if len(y) else 0

            results.append({
                "generator": generator,
                "threshold": threshold,
                "images": len(y),
                "category": "Real",
                "recall": np.nan,
                "false_negative_rate": np.nan,
                "specificity": specificity,
                "false_positive_rate": 1 - specificity,
                "FP": fp,
                "FN": np.nan
            })

        else:
            raise ValueError(
                f"Unexpected mixed labels in generator group: {generator}"
            )

results_df = pd.DataFrame(results)


# ============================================================
# COMPARE THRESHOLDS
# ============================================================

comparison_rows = []

for generator in sorted(results_df["generator"].unique()):

    group = results_df[
        results_df["generator"] == generator
    ].set_index("threshold")

    default = group.loc[0.50]
    selected = group.loc[0.44]

    if default["category"] == "AI-generated":

        comparison_rows.append({
            "generator": generator,
            "category": "AI-generated",
            "default_recall": default["recall"],
            "selected_recall": selected["recall"],
            "recall_change": (
                selected["recall"] - default["recall"]
            ),
            "default_FN": default["FN"],
            "selected_FN": selected["FN"],
            "FN_change": selected["FN"] - default["FN"]
        })

    else:

        comparison_rows.append({
            "generator": generator,
            "category": "Real",
            "default_specificity": default["specificity"],
            "selected_specificity": selected["specificity"],
            "specificity_change": (
                selected["specificity"] - default["specificity"]
            ),
            "default_FP": default["FP"],
            "selected_FP": selected["FP"],
            "FP_change": selected["FP"] - default["FP"]
        })

comparison = pd.DataFrame(comparison_rows)

results_df.to_csv(OUTPUT_FILE, index=False)

comparison.to_csv(
    ROOT / "experiments" / "generator_threshold_comparison_31.csv",
    index=False
)


# ============================================================
# DISPLAY RESULTS
# ============================================================

print("\nGENERATOR-WISE THRESHOLD COMPARISON")
print("=" * 75)

print(comparison.to_string(index=False))


# ============================================================
# REPORT
# ============================================================

report = []

report.append("VERITAS EXPERIMENT 31")
report.append("GENERATOR-WISE THRESHOLD IMPACT ANALYSIS")
report.append("=" * 75)

report.append(f"\nOfficial images: {len(data)}")
report.append(f"EfficientNet weight: {EFF_WEIGHT}")
report.append(f"ViT-Tiny weight: {VIT_WEIGHT}")

report.append("\nThreshold comparison:")
report.append("Default threshold: 0.50")
report.append("Development-selected threshold: 0.44")

report.append("\n" + "=" * 75)
report.append("GENERATOR-WISE RESULTS")
report.append(comparison.to_string(index=False))

report.append("\n" + "=" * 75)
report.append("INTERPRETATION")

report.append(
    "For AI-generated generator subsets, recall and false-negative "
    "rates are reported. Genuine-image specificity is not applicable "
    "to these subsets."
)

report.append(
    "For the Real subset, specificity and false-positive counts are "
    "reported. AI recall is not applicable to this subset."
)

report.append(
    "A lower threshold may improve detection for some generators "
    "while increasing false positives on genuine images."
)

report.append(
    "This analysis evaluates the impact of two previously specified "
    "thresholds. It does not establish generalization to unseen generators."
)

REPORT_FILE.write_text(
    "\n".join(report),
    encoding="utf-8"
)

print("\nEXPERIMENT 31 COMPLETED")
print(f"Results: {OUTPUT_FILE}")
print("Comparison: experiments/generator_threshold_comparison_31.csv")
print(f"Report: {REPORT_FILE}")
