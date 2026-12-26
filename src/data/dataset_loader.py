import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT_ROOT))

import pandas as pd
import torch
from PIL import Image
from torch.utils.data import Dataset, DataLoader

from src.data.preprocessing import (
    train_transforms,
    validation_transforms,
)


class VeritasDataset(Dataset):

    def __init__(self, manifest_path, transform=None):

        self.data = pd.read_csv(manifest_path)
        self.transform = transform

        self.label_map = {
            "real": 0,
            "ai_generated": 1,
        }

    def __len__(self):
        return len(self.data)

    def __getitem__(self, index):

        row = self.data.iloc[index]

        image_path = Path(row["image_path"])
        if not image_path.is_absolute():
            image_path = PROJECT_ROOT / image_path

        with Image.open(image_path) as img:
            image = img.convert("RGB")

        label = self.label_map[row["label"]]

        if self.transform:
            image = self.transform(image)

        return image, torch.tensor(label, dtype=torch.long)


def get_data_loaders(
    batch_size=32,
    num_workers=4,
    train_manifest="dataset/image_detection/splits/train.csv",
    val_manifest="dataset/image_detection/splits/validation.csv",
):

    train_dataset = VeritasDataset(
        PROJECT_ROOT / train_manifest,
        transform=train_transforms,
    )

    validation_dataset = VeritasDataset(
        PROJECT_ROOT / val_manifest,
        transform=validation_transforms,
    )

    use_cuda = torch.cuda.is_available()
    persistent = num_workers > 0

    train_loader = DataLoader(
        train_dataset,
        batch_size=batch_size,
        shuffle=True,
        num_workers=num_workers,
        pin_memory=use_cuda,
        persistent_workers=persistent,
    )

    validation_loader = DataLoader(
        validation_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=use_cuda,
        persistent_workers=persistent,
    )

    return train_loader, validation_loader


if __name__ == "__main__":

    train_loader, validation_loader = get_data_loaders()

    images, labels = next(iter(train_loader))

    print("VERITAS TRAINING PIPELINE")
    print("-------------------------")
    print("Training batches:", len(train_loader))
    print("Validation batches:", len(validation_loader))
    print("Batch shape:", images.shape)
    print("Labels:", labels)
    print("GPU available:", torch.cuda.is_available())
