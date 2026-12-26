import pandas as pd
import matplotlib.pyplot as plt

from sklearn.metrics import (
    precision_recall_curve,
    average_precision_score
)

from pathlib import Path


# ============================================================
# VERITAS EXPERIMENT 23
# PRECISION-RECALL CURVE AND AVERAGE PRECISION ANALYSIS
# ============================================================

BASE_DIR = Path(__file__).resolve().parents[2]

INPUT_FILE = (
    BASE_DIR / "experiments"
    / "distribution_shift_predictions_16.csv"
)

OUTPUT_CSV = (
    BASE_DIR / "experiments"
    / "precision_recall_results_23.csv"
)

OUTPUT_REPORT = (
    BASE_DIR / "experiments"
    / "precision_recall_analysis_23.txt"
)

OUTPUT_PLOT = (
    BASE_DIR / "experiments"
    / "precision_recall_curves_23.png"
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


def main():

    df = pd.read_csv(INPUT_FILE)

    results = []

    plt.figure(figsize=(10, 8))

    print("\nVERITAS EXPERIMENT 23")
    print("PRECISION-RECALL ANALYSIS")
    print("=" * 75)

    for dataset in DATASETS:

        subset = df[df["dataset"] == dataset]

        for model in MODELS:

            model_data = subset[
                subset["model"] == model
            ]

            y_true = model_data["actual_label"]
            y_score = model_data["ai_probability"]

            precision, recall, thresholds = (
                precision_recall_curve(
                    y_true,
                    y_score
                )
            )

            average_precision = (
                average_precision_score(
                    y_true,
                    y_score
                )
            )

            results.append({
                "Dataset": dataset,
                "Model": model,
                "Average_Precision": average_precision
            })

            print(
                f"{dataset:12} | "
                f"{model:16} | "
                f"Average Precision: {average_precision:.4f}"
            )

            plt.plot(
                recall,
                precision,
                label=(
                    f"{dataset} - {model} "
                    f"(AP={average_precision:.4f})"
                )
            )

    # Positive-class prevalence reference
    plt.axhline(
        y=0.5,
        linestyle="--",
        label="Random baseline (50%)"
    )

    plt.xlabel("Recall")
    plt.ylabel("Precision")

    plt.title(
        "VERITAS - Precision-Recall Curve Analysis"
    )

    plt.legend(loc="lower left")
    plt.grid(alpha=0.3)

    plt.xlim(0, 1)
    plt.ylim(0, 1.02)

    plt.tight_layout()

    plt.savefig(
        OUTPUT_PLOT,
        dpi=300
    )

    plt.close()

    results_df = pd.DataFrame(results)

    results_df.to_csv(
        OUTPUT_CSV,
        index=False
    )

    report = []

    report.append("VERITAS EXPERIMENT 23")
    report.append("PRECISION-RECALL ANALYSIS")
    report.append("=" * 70)

    report.append(
        "\nAverage Precision summarizes the precision-recall "
        "curve and evaluates positive-class retrieval."
    )

    report.append(
        "\nThe positive class is AI-generated images (label 1)."
    )

    report.append("\nRESULTS\n")

    report.append(
        results_df.to_string(index=False)
    )

    report.append("\n\nIMPORTANT NOTES")

    report.append(
        "\n1. Development and Official results are calculated separately."
    )

    report.append(
        "\n2. Official validation is not used for model tuning."
    )

    report.append(
        "\n3. Higher Average Precision indicates better "
        "precision-recall performance."
    )

    report.append(
        "\n4. The 50% random baseline applies because both "
        "evaluation datasets have balanced classes."
    )

    report.append(
        "\n5. Average Precision is not the same as ROC-AUC."
    )

    report.append(
        "\n6. Official validation is not an independent "
        "external-world benchmark."
    )

    with open(
        OUTPUT_REPORT,
        "w",
        encoding="utf-8"
    ) as file:

        file.write("\n".join(report))

    print("\n" + "=" * 75)
    print("EXPERIMENT 23 COMPLETED!")
    print("=" * 75)

    print("\nSaved files:")
    print(OUTPUT_CSV)
    print(OUTPUT_PLOT)
    print(OUTPUT_REPORT)


if __name__ == "__main__":
    main()
