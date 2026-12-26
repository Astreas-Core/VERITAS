import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT_ROOT))

import torch
import pandas as pd
from PIL import Image
from tqdm import tqdm
from torch.utils.data import Dataset, DataLoader

from models.image_detection.vit_detector import ViTDetector
from src.data.preprocessing import validation_transforms
from src.ai.device import DEVICE


MANIFEST = PROJECT_ROOT / "dataset/image_detection/splits/validation.csv"
CHECKPOINT = PROJECT_ROOT / "models/checkpoints/vit_tiny_finetuned.pth"
OUTPUT = PROJECT_ROOT / "experiments/vit_generator_wise_07.csv"

BATCH_SIZE = 8


class GeneratorDataset(Dataset):

    def __init__(self, dataframe):
        self.data = dataframe.reset_index(drop=True)

    def __len__(self):
        return len(self.data)

    def __getitem__(self, index):
        row = self.data.iloc[index]

        with Image.open(row["image_path"]) as img:
            image = img.convert("RGB")

        image = validation_transforms(image)

        label = 0 if row["label"] == "real" else 1

        return image, label


print("\nVERITAS ViT-TINY GENERATOR-WISE EVALUATION")
print("=" * 50)

df = pd.read_csv(MANIFEST)

model = ViTDetector()

checkpoint = torch.load(
    CHECKPOINT,
    map_location=DEVICE,
    weights_only=True
)

model.load_state_dict(checkpoint["model_state_dict"])
model.eval()

results = []

for generator in sorted(df["generator"].unique()):

    subset = df[df["generator"] == generator]

    dataset = GeneratorDataset(subset)

    loader = DataLoader(
        dataset,
        batch_size=BATCH_SIZE,
        shuffle=False,
        num_workers=0
    )

    predictions = []
    labels = []

    with torch.no_grad():

        for images, targets in tqdm(
            loader,
            desc=f"Evaluating {generator}"
        ):

            images = images.to(DEVICE)

            outputs = model(images)

            predicted = torch.argmax(outputs, dim=1)

            predictions.extend(predicted.cpu().numpy())
            labels.extend(targets.numpy())

    predictions = pd.Series(predictions)
    labels = pd.Series(labels)

    correct = (predictions == labels).sum()

    fp = ((predictions == 1) & (labels == 0)).sum()
    fn = ((predictions == 0) & (labels == 1)).sum()

    accuracy = correct / len(labels) * 100

    results.append({
        "Generator": generator,
        "Images": len(labels),
        "Accuracy (%)": round(accuracy, 2),
        "False Positives": int(fp),
        "False Negatives": int(fn)
    })


results_df = pd.DataFrame(results)

print("\nGENERATOR-WISE RESULTS")
print("=" * 70)
print(results_df.to_string(index=False))

OUTPUT.parent.mkdir(parents=True, exist_ok=True)
results_df.to_csv(OUTPUT, index=False)

print("\nResults saved to:", OUTPUT)