import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT_ROOT))

import pandas as pd
import torch
from PIL import Image
from torch.utils.data import Dataset, DataLoader
from tqdm import tqdm

from src.ai.device import DEVICE
from src.data.preprocessing import validation_transforms
from models.image_detection.efficientnet_detector import EfficientNetDetector


class GeneratorDataset(Dataset):

    def __init__(self, csv_path):
        self.data = pd.read_csv(csv_path)

    def __len__(self):
        return len(self.data)

    def __getitem__(self, index):

        row = self.data.iloc[index]

        image_path = Path(row["image_path"])

        with Image.open(image_path) as img:
            image = img.convert("RGB")

        image = validation_transforms(image)

        label = 0 if row["label"] == "real" else 1
        generator = row["generator"]

        return image, label, generator


def main():

    print("\nVERITAS GENERATOR-WISE EVALUATION")
    print("================================")

    dataset = GeneratorDataset(
        "dataset/image_detection/splits/validation.csv"
    )

    loader = DataLoader(
        dataset,
        batch_size=16,
        shuffle=False,
        num_workers=0,
        pin_memory=torch.cuda.is_available()
    )

    model = EfficientNetDetector(num_classes=2)

    checkpoint = torch.load(
        "models/checkpoints/efficientnet_b0_finetuned.pth",
        map_location=DEVICE,
        weights_only=True
    )

    model.load_state_dict(checkpoint["model_state_dict"])
    model.eval()

    results = {}

    with torch.no_grad():

        for images, labels, generators in tqdm(
            loader,
            desc="Evaluating generators"
        ):

            images = images.to(DEVICE)

            outputs = model(images)
            predictions = outputs.argmax(dim=1).cpu().tolist()

            labels = labels.tolist()

            for generator, actual, predicted in zip(
                generators, labels, predictions
            ):

                if generator not in results:
                    results[generator] = {
                        "total": 0,
                        "correct": 0,
                        "false_positive": 0,
                        "false_negative": 0
                    }

                results[generator]["total"] += 1

                if actual == predicted:
                    results[generator]["correct"] += 1

                if actual == 0 and predicted == 1:
                    results[generator]["false_positive"] += 1

                if actual == 1 and predicted == 0:
                    results[generator]["false_negative"] += 1

    print("\nGENERATOR-WISE RESULTS")
    print("======================")

    report = []

    for generator, values in results.items():

        accuracy = (
            values["correct"] / values["total"]
        ) * 100

        report.append({
            "Generator": generator,
            "Images": values["total"],
            "Accuracy (%)": round(accuracy, 2),
            "False Positives": values["false_positive"],
            "False Negatives": values["false_negative"]
        })

    report_df = pd.DataFrame(report)

    print(report_df.to_string(index=False))

    output_path = Path(
        "experiments/generator_wise_finetuned.csv"
    )

    report_df.to_csv(output_path, index=False)

    print("\nResults saved to:", output_path)


if __name__ == "__main__":
    main()