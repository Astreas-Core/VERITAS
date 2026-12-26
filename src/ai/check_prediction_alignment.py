import pandas as pd
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parents[2]

INPUT_FILE = (
    BASE_DIR / "experiments"
    / "distribution_shift_predictions_16.csv"
)

df = pd.read_csv(INPUT_FILE)

models = [
    "EfficientNet",
    "ViT-Tiny",
    "Fixed Ensemble"
]

print("\nVERITAS PREDICTION ALIGNMENT CHECK")
print("=" * 65)

for dataset in ["Development", "Official"]:

    groups = []

    for model in models:

        data = df[
            (df["dataset"] == dataset) &
            (df["model"] == model)
        ].reset_index(drop=True)

        groups.append(data)

    generator_aligned = (
        groups[0]["generator"].equals(groups[1]["generator"])
        and groups[0]["generator"].equals(groups[2]["generator"])
    )

    labels_aligned = (
        groups[0]["actual_label"].equals(groups[1]["actual_label"])
        and groups[0]["actual_label"].equals(groups[2]["actual_label"])
    )

    print(f"\nDataset: {dataset}")
    print("Generator alignment:", generator_aligned)
    print("Label alignment:", labels_aligned)

print("\nALIGNMENT CHECK COMPLETED!")
