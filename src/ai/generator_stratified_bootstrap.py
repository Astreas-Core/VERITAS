import numpy as np
import pandas as pd

from pathlib import Path
from sklearn.metrics import roc_auc_score, average_precision_score


# --------------------------------------------------
# CONFIGURATION
# --------------------------------------------------

INPUT_FILE = "experiments/distribution_shift_predictions_16.csv"

OUTPUT_FILE = "experiments/generator_stratified_bootstrap_27.csv"
REPORT_FILE = "experiments/generator_stratified_bootstrap_27.txt"

BOOTSTRAP_ITERATIONS = 2000
RANDOM_SEED = 42

MODELS = [
    "EfficientNet",
    "ViT-Tiny",
    "Fixed Ensemble"
]

COMPARISONS = [
    ("Fixed Ensemble", "EfficientNet"),
    ("Fixed Ensemble", "ViT-Tiny")
]


# --------------------------------------------------
# LOAD DATA
# --------------------------------------------------

df = pd.read_csv(INPUT_FILE)

rng = np.random.default_rng(RANDOM_SEED)

results = []
report = []

report.append("VERITAS EXPERIMENT 27")
report.append("GENERATOR-STRATIFIED PAIRED BOOTSTRAP")
report.append("=" * 75)


# --------------------------------------------------
# PROCESS EACH DATASET
# --------------------------------------------------

for dataset_name in ["Development", "Official"]:

    print(f"\nProcessing {dataset_name}...")

    subset = df[df["dataset"] == dataset_name].copy()
    subset = subset.reset_index(drop=True)

    # Reconstruct image-level triplets.
    if len(subset) % 3 != 0:
        raise ValueError("Invalid prediction triplet count.")

    subset["image_index"] = np.arange(len(subset)) // 3

    expected = ["EfficientNet", "ViT-Tiny", "Fixed Ensemble"]

    records = []

    for image_index, group in subset.groupby("image_index", sort=True):

        if group["model"].tolist() != expected:
            raise ValueError(
                f"Invalid model order at image {image_index}"
            )

        if group["actual_label"].nunique() != 1:
            raise ValueError("Label mismatch detected.")

        if group["generator"].nunique() != 1:
            raise ValueError("Generator mismatch detected.")

        record = {
            "image_index": image_index,
            "generator": group["generator"].iloc[0],
            "actual_label": int(group["actual_label"].iloc[0])
        }

        for _, row in group.iterrows():
            record[row["model"]] = float(row["ai_probability"])

        records.append(record)

    image_df = pd.DataFrame(records)

    print("Images:", len(image_df))
    print("Generators:", image_df["generator"].nunique())

    # Confirm both classes are represented.
    if image_df["actual_label"].nunique() != 2:
        raise ValueError("Both classes are required.")

    generators = image_df["generator"].unique()

    # Store image indices belonging to each generator.
    generator_indices = {
        generator: np.where(
            image_df["generator"].to_numpy() == generator
        )[0]
        for generator in generators
    }

    labels = image_df["actual_label"].to_numpy()

    # --------------------------------------------------
    # ORIGINAL METRICS
    # --------------------------------------------------

    original_metrics = {}

    for model in MODELS:

        probabilities = image_df[model].to_numpy()

        original_metrics[model] = {
            "roc": roc_auc_score(labels, probabilities),
            "ap": average_precision_score(labels, probabilities)
        }

    # --------------------------------------------------
    # PAIRED STRATIFIED BOOTSTRAP
    # --------------------------------------------------

    bootstrap_differences = {
        comparison: {
            "roc": [],
            "ap": []
        }
        for comparison in COMPARISONS
    }

    for iteration in range(BOOTSTRAP_ITERATIONS):

        sampled_indices = []

        # Sample within each generator.
        for generator in generators:

            indices = generator_indices[generator]

            sampled = rng.choice(
                indices,
                size=len(indices),
                replace=True
            )

            sampled_indices.extend(sampled)

        sampled_indices = np.asarray(sampled_indices)

        sampled_labels = labels[sampled_indices]

        if np.unique(sampled_labels).size != 2:
            continue

        # All models use the same sampled images.
        sampled_scores = {
            model: image_df[model].to_numpy()[sampled_indices]
            for model in MODELS
        }

        sampled_metrics = {}

        for model in MODELS:

            sampled_metrics[model] = {
                "roc": roc_auc_score(
                    sampled_labels,
                    sampled_scores[model]
                ),
                "ap": average_precision_score(
                    sampled_labels,
                    sampled_scores[model]
                )
            }

        for comparison in COMPARISONS:

            better, baseline = comparison

            for metric in ["roc", "ap"]:

                difference = (
                    sampled_metrics[better][metric]
                    - sampled_metrics[baseline][metric]
                )

                bootstrap_differences[comparison][metric].append(
                    difference
                )

        if (iteration + 1) % 500 == 0:
            print(
                f"Bootstrap progress: "
                f"{iteration + 1}/{BOOTSTRAP_ITERATIONS}"
            )

    # --------------------------------------------------
    # SUMMARIZE RESULTS
    # --------------------------------------------------

    report.append("")
    report.append(f"DATASET: {dataset_name}")
    report.append("-" * 75)

    for comparison in COMPARISONS:

        better, baseline = comparison

        report.append("")
        report.append(f"{better} vs {baseline}")

        for metric in ["roc", "ap"]:

            differences = np.asarray(
                bootstrap_differences[comparison][metric]
            )

            if len(differences) == 0:
                raise ValueError("No valid bootstrap samples.")

            lower, upper = np.percentile(
                differences,
                [2.5, 97.5]
            )

            observed_difference = (
                original_metrics[better][metric]
                - original_metrics[baseline][metric]
            )

            metric_name = (
                "ROC-AUC" if metric == "roc"
                else "Average Precision"
            )

            results.append({
                "Dataset": dataset_name,
                "Comparison": f"{better} vs {baseline}",
                "Metric": metric_name,
                "Observed Difference": observed_difference,
                "CI Lower": lower,
                "CI Upper": upper,
                "Bootstrap Iterations": len(differences)
            })

            report.append(
                f"{metric_name} difference: "
                f"{observed_difference:.4f}"
            )

            report.append(
                f"95% CI: [{lower:.4f}, {upper:.4f}]"
            )

            report.append(
                f"Valid bootstrap samples: {len(differences)}"
            )

            if lower > 0:
                report.append(
                    "Interpretation: Positive difference "
                    "across the 95% confidence interval."
                )

            elif upper < 0:
                report.append(
                    "Interpretation: Negative difference "
                    "across the 95% confidence interval."
                )

            else:
                report.append(
                    "Interpretation: Confidence interval "
                    "includes zero."
                )


# --------------------------------------------------
# SAVE RESULTS
# --------------------------------------------------

results_df = pd.DataFrame(results)

Path("experiments").mkdir(exist_ok=True)

results_df.to_csv(OUTPUT_FILE, index=False)

with open(REPORT_FILE, "w", encoding="utf-8") as file:
    file.write("\n".join(report))

print("\n" + "\n".join(report))

print("\nFILES SAVED:")
print(OUTPUT_FILE)
print(REPORT_FILE)

print("\nEXPERIMENT 27 COMPLETED!")