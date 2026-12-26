import numpy as np
import pandas as pd

from sklearn.metrics import (
    roc_auc_score,
    average_precision_score
)

from pathlib import Path


# ============================================================
# VERITAS EXPERIMENT 24
# BOOTSTRAP CONFIDENCE INTERVAL ANALYSIS
# ============================================================

BASE_DIR = Path(__file__).resolve().parents[2]

INPUT_FILE = (
    BASE_DIR / "experiments"
    / "distribution_shift_predictions_16.csv"
)

OUTPUT_CSV = (
    BASE_DIR / "experiments"
    / "bootstrap_confidence_results_24.csv"
)

OUTPUT_REPORT = (
    BASE_DIR / "experiments"
    / "bootstrap_confidence_analysis_24.txt"
)

MODELS = [
    "EfficientNet",
    "ViT-Tiny",
    "Fixed Ensemble"
]

DATASETS = [
    "Development",
    "Official"
]

N_BOOTSTRAPS = 1000
CONFIDENCE_LEVEL = 95
RANDOM_SEED = 42


def stratified_bootstrap(y_true, y_score, rng):

    y_true = np.asarray(y_true)
    y_score = np.asarray(y_score)

    positive_indices = np.where(y_true == 1)[0]
    negative_indices = np.where(y_true == 0)[0]

    positive_sample = rng.choice(
        positive_indices,
        size=len(positive_indices),
        replace=True
    )

    negative_sample = rng.choice(
        negative_indices,
        size=len(negative_indices),
        replace=True
    )

    indices = np.concatenate([
        positive_sample,
        negative_sample
    ])

    rng.shuffle(indices)

    return (
        y_true[indices],
        y_score[indices]
    )


def calculate_confidence_intervals(y_true, y_score):

    rng = np.random.default_rng(RANDOM_SEED)

    auc_values = []
    ap_values = []

    for _ in range(N_BOOTSTRAPS):

        sample_true, sample_score = stratified_bootstrap(
            y_true,
            y_score,
            rng
        )

        auc_values.append(
            roc_auc_score(
                sample_true,
                sample_score
            )
        )

        ap_values.append(
            average_precision_score(
                sample_true,
                sample_score
            )
        )

    alpha = (100 - CONFIDENCE_LEVEL) / 2

    auc_lower, auc_upper = np.percentile(
        auc_values,
        [alpha, 100 - alpha]
    )

    ap_lower, ap_upper = np.percentile(
        ap_values,
        [alpha, 100 - alpha]
    )

    return {
        "ROC_AUC": roc_auc_score(y_true, y_score),
        "ROC_AUC_Lower_95": auc_lower,
        "ROC_AUC_Upper_95": auc_upper,
        "Average_Precision": average_precision_score(
            y_true,
            y_score
        ),
        "AP_Lower_95": ap_lower,
        "AP_Upper_95": ap_upper
    }


def main():

    df = pd.read_csv(INPUT_FILE)

    results = []

    print("\nVERITAS EXPERIMENT 24")
    print("BOOTSTRAP CONFIDENCE INTERVAL ANALYSIS")
    print("=" * 85)

    print("Bootstrap iterations:", N_BOOTSTRAPS)
    print("Confidence level:", CONFIDENCE_LEVEL, "%")

    for dataset in DATASETS:

        subset = df[df["dataset"] == dataset]

        for model in MODELS:

            model_data = subset[
                subset["model"] == model
            ]

            y_true = model_data[
                "actual_label"
            ].to_numpy()

            y_score = model_data[
                "ai_probability"
            ].to_numpy()

            metrics = calculate_confidence_intervals(
                y_true,
                y_score
            )

            row = {
                "Dataset": dataset,
                "Model": model,
                "Sample_Count": len(model_data),
                **metrics
            }

            results.append(row)

            print(
                f"\n{dataset} | {model}"
            )

            print(
                f"ROC-AUC: {metrics['ROC_AUC']:.4f} "
                f"[{metrics['ROC_AUC_Lower_95']:.4f}, "
                f"{metrics['ROC_AUC_Upper_95']:.4f}]"
            )

            print(
                f"Average Precision: "
                f"{metrics['Average_Precision']:.4f} "
                f"[{metrics['AP_Lower_95']:.4f}, "
                f"{metrics['AP_Upper_95']:.4f}]"
            )

    results_df = pd.DataFrame(results)

    results_df.to_csv(
        OUTPUT_CSV,
        index=False
    )

    report = []

    report.append("VERITAS EXPERIMENT 24")
    report.append("BOOTSTRAP CONFIDENCE INTERVAL ANALYSIS")
    report.append("=" * 75)

    report.append(
        f"\nBootstrap iterations: {N_BOOTSTRAPS}"
    )

    report.append(
        f"\nConfidence level: {CONFIDENCE_LEVEL}%"
    )

    report.append(
        "\nRESULTS\n"
    )

    report.append(
        results_df.to_string(index=False)
    )

    report.append("\n\nMETHODOLOGY AND LIMITATIONS")

    report.append(
        "\n1. Stratified bootstrap resampling preserves "
        "the positive and negative class counts."
    )

    report.append(
        "\n2. Percentile intervals are calculated from "
        "the bootstrap metric distributions."
    )

    report.append(
        "\n3. Development and Official datasets are "
        "analyzed separately."
    )

    report.append(
        "\n4. These intervals quantify image-level sampling "
        "uncertainty within the evaluated dataset."
    )

    report.append(
        "\n5. They do not measure uncertainty across "
        "different datasets or unseen generators."
    )

    report.append(
        "\n6. Model comparisons are not paired significance "
        "tests; image identifiers are unavailable in this CSV."
    )

    report.append(
        "\n7. Bootstrap intervals do not eliminate "
        "potential source-level or duplicate-image dependence."
    )

    with open(
        OUTPUT_REPORT,
        "w",
        encoding="utf-8"
    ) as file:

        file.write("\n".join(report))

    print("\n" + "=" * 85)
    print("EXPERIMENT 24 COMPLETED!")
    print("=" * 85)

    print("\nSaved files:")
    print(OUTPUT_CSV)
    print(OUTPUT_REPORT)


if __name__ == "__main__":
    main()
