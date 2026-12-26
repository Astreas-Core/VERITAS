import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT_ROOT))

import torch
import matplotlib.pyplot as plt
from sklearn.metrics import confusion_matrix, ConfusionMatrixDisplay, classification_report

from src.ai.device import DEVICE
from src.data.dataset_loader import get_data_loaders
from models.image_detection.efficientnet_detector import EfficientNetDetector


def main():

    print("VERITAS MODEL EVALUATION")
    print("========================")

    _, val_loader = get_data_loaders(batch_size=16)

    model = EfficientNetDetector(num_classes=2)

    checkpoint = torch.load(
        "models/checkpoints/efficientnet_b0_first.pth",
        map_location=DEVICE,
        weights_only=True
    )

    model.load_state_dict(checkpoint["model_state_dict"])
    model.eval()

    all_labels = []
    all_predictions = []

    with torch.no_grad():

        for images, labels in val_loader:

            images = images.to(DEVICE)

            outputs = model(images)
            predictions = outputs.argmax(dim=1).cpu()

            all_labels.extend(labels.tolist())
            all_predictions.extend(predictions.tolist())

    cm = confusion_matrix(
        all_labels,
        all_predictions,
        labels=[0, 1]
    )

    print("\nCONFUSION MATRIX")
    print("----------------")
    print("                 Predicted REAL   Predicted AI")
    print(f"Actual REAL          {cm[0][0]:5}          {cm[0][1]:5}")
    print(f"Actual AI            {cm[1][0]:5}          {cm[1][1]:5}")

    print("\nCLASSIFICATION REPORT")
    print("---------------------")

    print(classification_report(
        all_labels,
        all_predictions,
        target_names=["REAL", "AI_GENERATED"],
        digits=4
    ))

    display = ConfusionMatrixDisplay(
        confusion_matrix=cm,
        display_labels=["REAL", "AI_GENERATED"]
    )

    display.plot(cmap="Blues", values_format="d")

    plt.title("VERITAS - EfficientNet-B0 Confusion Matrix")
    plt.tight_layout()

    output_path = Path("experiments/effnet_confusion_matrix.png")
    plt.savefig(output_path, dpi=300)

    print("\nConfusion matrix saved:", output_path)

    plt.show()


if __name__ == "__main__":
    main()