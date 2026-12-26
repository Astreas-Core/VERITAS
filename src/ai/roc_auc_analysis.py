import pandas as pd
import matplotlib.pyplot as plt

from sklearn.metrics import (
    roc_curve,
    roc_auc_score
)

from pathlib import Path


# ============================================================
# VERITAS EXPERIMENT 22
# ROC CURVE AND AUC ANALYSIS
# ============================================================

BASE_DIR = Path(__file__).resolve().parents[2]

INPUT_FILE = BASE_DIR / "experiments" / "distribution_shift_predictions_16.csv"

OUTPUT_CSV = BASE_DIR / "experiments" / "roc_auc_results_22.csv"
OUTPUT_REPORT = BASE_DIR / "experiments" / "roc_auc_analysis_22.txt"
OUTPUT_PLOT = BASE_DIR / "experiments" / "roc_curves_22.png"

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

    print("\nVERITAS EXPERIMENT 22")
    print("ROC CURVE AND AUC ANALYSIS")
    print("=" * 75)

    for dataset in DATASETS:

        subset = df[df["dataset"] == dataset]

        for model in MODELS:

            model_data = subset[
                subset["model"] == model
            ]

            y_true = model_data["actual_label"]
            y_score = model_data["ai_probability"]

            fpr, tpr, thresholds = roc_curve(
                y_true,
                y_score
            )

            auc_score = roc_auc_score(
                y_true,
                y_score
            )

            results.append({
                "Dataset": dataset,
                "Model": model,
                "ROC_AUC": auc_score
            })

            print(
                f"{dataset:12} | "
                f"{model:16} | "
                f"ROC-AUC: {auc_score:.4f}"
            )

            plt.plot(
                fpr,
                tpr,
                label=f"{dataset} - {model} (AUC={auc_score:.4f})"
            )

    # Random classifier reference
    plt.plot(
        [0, 1],
        [0, 1],
        linestyle="--",
        label="Random Classifier"
    )

    plt.xlabel("False Positive Rate")
    plt.ylabel("True Positive Rate")

    plt.title("VERITAS - ROC Curve Analysis")

    plt.legend(loc="lower right")
    plt.grid(alpha=0.3)

    plt.tight_layout()
    plt.savefig(OUTPUT_PLOT, dpi=300)
    plt.close()

    results_df = pd.DataFrame(results)

    results_df.to_csv(
        OUTPUT_CSV,
        index=False
    )

    report = []

    report.append("VERITAS EXPERIMENT 22")
    report.append("ROC CURVE AND AUC ANALYSIS")
    report.append("=" * 70)

    report.append(
        "\nROC-AUC measures how effectively a model ranks "
        "AI-generated images above real images across thresholds."
    )

    report.append(
        "\nHigher AUC indicates better ranking discrimination. "
        "It does not establish image authenticity."
    )

    report.append(
        "\nRESULTS\n"
    )

    report.append(
        results_df.to_string(index=False)
    )

    report.append(
        "\n\nIMPORTANT NOTES"
    )

    report.append(
        "\n1. Development and Official AUC are calculated separately."
    )

    report.append(
        "\n2. Official validation is not used for model tuning."
    )

    report.append(
        "\n3. ROC-AUC is threshold-independent."
    )

    report.append(
        "\n4. Official validation is from the same dataset, "
        "not an independent external-world benchmark."
    )

    report.append(
        "\n5. AUC does not measure probability calibration."
    )

    with open(OUTPUT_REPORT, "w", encoding="utf-8") as file:
        file.write("\n".join(report))

    print("\n" + "=" * 75)
    print("EXPERIMENT 22 COMPLETED!")
    print("=" * 75)

    print("\nSaved files:")
    print(OUTPUT_CSV)
    print(OUTPUT_PLOT)
    print(OUTPUT_REPORT)


if __name__ == "__main__":
    main()