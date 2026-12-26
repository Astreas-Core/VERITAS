import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT_ROOT))

import torch
import torch.nn.functional as F
import pandas as pd

from PIL import Image
from torch.utils.data import Dataset, DataLoader
from tqdm import tqdm

from sklearn.metrics import accuracy_score

from models.image_detection.efficientnet_detector import EfficientNetDetector
from models.image_detection.vit_detector import ViTDetector

from src.data.preprocessing import validation_transforms
from src.ai.device import DEVICE


class GeneratorDataset(Dataset):

    def __init__(self, manifest):
        self.data = pd.read_csv(manifest)

    def __len__(self):
        return len(self.data)

    def __getitem__(self, index):

        row = self.data.iloc[index]

        with Image.open(row["image_path"]) as img:
            image = img.convert("RGB")

        image = validation_transforms(image)

        label = 0 if row["label"] == "real" else 1

        return (
            image,
            label,
            row["generator"]
        )


print("\nVERITAS ENSEMBLE GENERATOR EVALUATION")
print("=" * 65)


# Load models
efficientnet = EfficientNetDetector()
vit = ViTDetector()

eff_checkpoint = torch.load(
    PROJECT_ROOT / "models/checkpoints/efficientnet_b0_finetuned.pth",
    map_location=DEVICE,
    weights_only=True
)

vit_checkpoint = torch.load(
    PROJECT_ROOT / "models/checkpoints/vit_tiny_finetuned.pth",
    map_location=DEVICE,
    weights_only=True
)

efficientnet.load_state_dict(eff_checkpoint["model_state_dict"])
vit.load_state_dict(vit_checkpoint["model_state_dict"])

efficientnet.eval()
vit.eval()

print("Both models loaded successfully!")
print("Device:", DEVICE)


# Dataset
dataset = GeneratorDataset(
    PROJECT_ROOT / "dataset/image_detection/splits/validation.csv"
)

loader = DataLoader(
    dataset,
    batch_size=8,
    shuffle=False,
    num_workers=0
)


results = {}

with torch.no_grad():

    for images, labels, generators in tqdm(
        loader,
        desc="Evaluating generators"
    ):

        images = images.to(DEVICE)

        eff_output = efficientnet(images)
        vit_output = vit(images)

        eff_prob = F.softmax(eff_output, dim=1)
        vit_prob = F.softmax(vit_output, dim=1)

        ensemble_prob = 0.5 * eff_prob + 0.5 * vit_prob

        predictions = torch.argmax(ensemble_prob, dim=1)

        predictions = predictions.cpu().tolist()
        labels = labels.tolist()

        for generator, actual, predicted in zip(
            generators, labels, predictions
        ):

            if generator not in results:
                results[generator] = {
                    "images": 0,
                    "correct": 0,
                    "false_positives": 0,
                    "false_negatives": 0
                }

            results[generator]["images"] += 1

            if actual == predicted:
                results[generator]["correct"] += 1

            if actual == 0 and predicted == 1:
                results[generator]["false_positives"] += 1

            if actual == 1 and predicted == 0:
                results[generator]["false_negatives"] += 1


# Generate report
report = []

for generator, values in results.items():

    accuracy = (
        values["correct"] / values["images"]
    ) * 100

    report.append({
        "Generator": generator,
        "Images": values["images"],
        "Accuracy (%)": round(accuracy, 2),
        "False Positives": values["false_positives"],
        "False Negatives": values["false_negatives"]
    })


df = pd.DataFrame(report)

df = df.sort_values(
    by="Generator"
)

print("\nGENERATOR-WISE ENSEMBLE RESULTS")
print("=" * 65)
print(df.to_string(index=False))

output_path = (
    PROJECT_ROOT / "experiments/ensemble_generators_09.csv"
)

df.to_csv(output_path, index=False)

print("\nResults saved:", output_path)
print("Evaluation completed!")