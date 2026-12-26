import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT_ROOT))

import torch
import pandas as pd
import matplotlib.pyplot as plt
from tqdm import tqdm

from src.ai.device import DEVICE
from src.data.dataset_loader import get_data_loaders
from models.image_detection.efficientnet_detector import EfficientNetDetector


def main():

    print("\nVERITAS CONFIDENCE ANALYSIS")
    print("===========================")

    _, val_loader = get_data_loaders(batch_size=16)

    model = EfficientNetDetector(num_classes=2)

    checkpoint = torch.load(
        "models/checkpoints/efficientnet_b0_finetuned.pth",
        map_location=DEVICE,
        weights_only=True
    )

    model.load_state_dict(checkpoint["model_state_dict"])
    model.eval()

    records = []

    with torch.no_grad():

        for images, labels in tqdm(val_loader):

            images = images.to(DEVICE)

            outputs = model(images)
            probabilities = torch.softmax(outputs, dim=1)

            predictions = probabilities.argmax(dim=1).cpu()
            confidence = probabilities.max(dim=1).values.cpu()

            for actual, predicted, score in zip(
                labels, predictions, confidence
            ):

                if actual.item() == 0 and predicted.item() == 0:
                    category = "Real Correct"

                elif actual.item() == 0 and predicted.item() == 1:
                    category = "Real False Positive"

                elif actual.item() == 1 and predicted.item() == 1:
                    category = "AI Correct"

                else:
                    category = "AI False Negative"

                records.append({
                    "category": category,
                    "confidence": score.item()
                })

    df = pd.DataFrame(records)

    print("\nAVERAGE CONFIDENCE")
    print("==================")

    print(
        df.groupby("category")["confidence"]
        .agg(["count", "mean", "std"])
        .round(4)
    )

    output_csv = Path(
        "experiments/confidence_results_finetuned.csv"
    )

    df.to_csv(output_csv, index=False)

    plt.figure(figsize=(10, 6))

    df.boxplot(
        column="confidence",
        by="category",
        grid=False
    )

    plt.title("VERITAS Prediction Confidence")
    plt.suptitle("")
    plt.xlabel("Prediction Category")
    plt.ylabel("Softmax Confidence")
    plt.xticks(rotation=15)
    plt.tight_layout()

    output_image = Path(
        "experiments/confidence_analysis_finetuned.png"
    )

    plt.savefig(output_image, dpi=300)

    print("\nSaved:", output_csv)
    print("Saved:", output_image)

    plt.show()


if __name__ == "__main__":
    main()