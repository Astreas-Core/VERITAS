import numpy as np
import pandas as pd

from sklearn.metrics import (
    roc_auc_score,
    average_precision_score
)

from pathlib import Path


# ============================================================
# VERITAS EXPERIMENT 25
# PAIRED BOOTSTRAP MODEL COMPARISON
# ============================================================

BASE_DIR = Path(__file__).resolve().parents[2]

INPUT_FILE = (
    BASE_DIR / "experiments"
    / "distribution_shift_predictions_16.csv"
)

OUTPUT_CSV = (
    BASE_DIR / "experiments"
    / "paired_bootstrap_results_25.csv"
)

OUTPUT_REPORT = (
    BASE_DIR / "experiments"
    / "paired_bootstrap_analysis_25.txt"
)

N_BOOTSTRAPS = 2000
RANDOM_SEED = 42

MODELS = [
    "EfficientNet",
    "ViT-Tiny",
    "Fixed Ensemble"
]

DATASETS = [
    "Development",
    "Official"
]

COMPARISONS = [
    ("Fixed Ensemble", "EfficientNet"),
    ("Fixed Ensemble", "ViT-Tiny")
]


def bootstrap_indices(y, rng):

    positive = np.where(y == 1)[0]
    negative = np.where(y == 0)[0]

    positive_sample = rng.choice(
        positive,
        size=len(positive),
        replace=True
    )

    negative_sample = rng.choice(
        negative,
        size=len(negative),
        replace=True
    )

    indices = np.concatenate([
        positive_sample,
        negative_sample
    ])

    rng.shuffle(indices)

    return indices


def calculate_metrics(y, scores):

    return (
        roc_auc_score(y, scores),
        average_precision_score(y, scores)
    )


def paired_bootstrap(
    y,
    score_a,
    score_b,
    n_bootstraps,
    rng
):

    auc_differences = []
    ap_differences = []

    for _ in range(n_bootstraps):

        indices = bootstrap_indices(y, rng)

        sample_y = y[indices]

        auc_a, ap_a = calculate_metrics(
            sample_y,
            score_a[indices]
        )

        auc_b, ap_b = calculate_metrics(
            sample_y,
            score_b[indices]
        )

        auc_differences.append(auc_a - auc_b)
        ap_differences.append(ap_a - ap_b)

    return auc_differences, ap_differences


def summarize_difference(values):

    values = np.asarray(values)

    lower, upper = np.percentile(
        values,
        [2.5, 97.5]
    )

    # Approximate two-sided bootstrap tail probability
    p_value = min(
        1.0,
        2 * min(
            np.mean(values <= 0),
            np.mean(values >= 0)
        )
    )

    return {
        "Mean_Difference": np.mean(values),
        "CI_Lower_95": lower,
        "CI_Upper_95": upper,
        "Bootstrap_P_Value": p_value
    }


def main():

    df = pd.read_csv(INPUT_FILE)

    results = []

    rng = np.random.default_rng(RANDOM_SEED)

    print("\nVERITAS EXPERIMENT 25")
    print("PAIRED BOOTSTRAP MODEL COMPARISON")
    print("=" * 85)

    print("Bootstrap iterations:", N_BOOTSTRAPS)

    for dataset in DATASETS:

        print(f"\nDATASET: {dataset}")
        print("-" * 85)

        model_data = {}

        for model in MODELS:

            subset = df[
                (df["dataset"] == dataset) &
                (df["model"] == model)
            ].reset_index(drop=True)

            model_data[model] = subset

        reference = model_data["EfficientNet"]

        y = reference["actual_label"].to_numpy()

        # Confirm paired alignment before comparing
        for model in MODELS:

            current = model_data[model]

            if not reference["generator"].equals(
                current["generator"]
            ):
                raise ValueError(
                    f"Generator alignment failed: {dataset}, {model}"
                )

            if not reference["actual_label"].equals(
                current["actual_label"]
            ):
                raise ValueError(
                    f"Label alignment failed: {dataset}, {model}"
                )

        for model_a, model_b in COMPARISONS:

            score_a = model_data[
                model_a
            ]["ai_probability"].to_numpy()

            score_b = model_data[
                model_b
            ]["ai_probability"].to_numpy()

            auc_diffs, ap_diffs = paired_bootstrap(
                y,
                score_a,
                score_b,
                N_BOOTSTRAPS,
                rng
            )

            auc_summary = summarize_difference(
                auc_diffs
            )

            ap_summary = summarize_difference(
                ap_diffs
            )

            row = {
                "Dataset": dataset,
                "Model_A": model_a,
                "Model_B": model_b,
                "Metric": "ROC-AUC",
                **auc_summary
            }

            results.append(row)

            row = {
                "Dataset": dataset,
                "Model_A": model_a,
                "Model_B": model_b,
                "Metric": "Average Precision",
                **ap_summary
            }

            results.append(row)

            print(
                f"\n{model_a} vs {model_b}"
            )

            print(
                "ROC-AUC difference:",
                f"{auc_summary['Mean_Difference']:.4f}",
                f"[{auc_summary['CI_Lower_95']:.4f}, "
                f"{auc_summary['CI_Upper_95']:.4f}]",
                "p =",
                f"{auc_summary['Bootstrap_P_Value']:.4f}"
            )

            print(
                "AP difference:",
                f"{ap_summary['Mean_Difference']:.4f}",
                f"[{ap_summary['CI_Lower_95']:.4f}, "
                f"{ap_summary['CI_Upper_95']:.4f}]",
                "p =",
                f"{ap_summary['Bootstrap_P_Value']:.4f}"
            )

    results_df = pd.DataFrame(results)

    results_df.to_csv(
        OUTPUT_CSV,
        index=False
    )

    report = []

    report.append("VERITAS EXPERIMENT 25")
    report.append("PAIRED BOOTSTRAP MODEL COMPARISON")
    report.append("=" * 75)

    report.append(
        f"\nBootstrap iterations: {N_BOOTSTRAPS}"
    )

    report.append(
        "\nPositive differences favor Model A."
    )

    report.append(
        "\nRESULTS\n"
    )

    report.append(
        results_df.to_string(index=False)
    )

    report.append("\n\nMETHODOLOGICAL LIMITATIONS")

    report.append(
        "\n1. Models are compared using paired image-level resampling."
    )

    report.append(
        "\n2. Confidence intervals use the percentile bootstrap method."
    )

    report.append(
        "\n3. Bootstrap p-values are approximate and should be "
        "treated as exploratory."
    )

    report.append(
        "\n4. Multiple comparisons are not adjusted."
    )

    report.append(
        "\n5. Image-level resampling does not account for "
        "possible dependence among images from the same source."
    )

    report.append(
        "\n6. Official validation results do not establish "
        "generalization to external datasets."
    )

    with open(
        OUTPUT_REPORT,
        "w",
        encoding="utf-8"
    ) as file:

        file.write("\n".join(report))

    print("\n" + "=" * 85)
    print("EXPERIMENT 25 COMPLETED!")
    print("=" * 85)

    print("\nSaved files:")
    print(OUTPUT_CSV)
    print(OUTPUT_REPORT)


if __name__ == "__main__":
    main()
