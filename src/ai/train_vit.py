import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT_ROOT))

import torch
import torch.nn as nn
import torch.optim as optim

from tqdm import tqdm
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score

from models.image_detection.vit_detector import ViTDetector
from src.data.dataset_loader import get_data_loaders
from src.ai.device import DEVICE


# Configuration
BATCH_SIZE = 8
EPOCHS = 1
LEARNING_RATE = 0.001

CHECKPOINT_PATH = PROJECT_ROOT / "models/checkpoints/vit_tiny_baseline.pth"

print("\nVERITAS ViT-TINY BASELINE TRAINING")
print("=" * 45)
print("Device:", DEVICE)
print("Batch size:", BATCH_SIZE)
print("Epochs:", EPOCHS)


# Load data
train_loader, validation_loader = get_data_loaders(
    batch_size=BATCH_SIZE
)

print("Training batches:", len(train_loader))
print("Validation batches:", len(validation_loader))


# Initialize model
model = ViTDetector()

# Freeze the pretrained backbone
for parameter in model.model.parameters():
    parameter.requires_grad = False

# Unfreeze classification head
for parameter in model.model.head.parameters():
    parameter.requires_grad = True

trainable_parameters = sum(
    parameter.numel()
    for parameter in model.parameters()
    if parameter.requires_grad
)

print("Trainable parameters:", trainable_parameters)


# Loss and optimizer
criterion = nn.CrossEntropyLoss()

optimizer = optim.AdamW(
    filter(lambda p: p.requires_grad, model.parameters()),
    lr=LEARNING_RATE,
    weight_decay=0.01
)


# Training
model.train()

for epoch in range(EPOCHS):

    running_loss = 0.0

    progress = tqdm(
        train_loader,
        desc=f"Epoch {epoch + 1}/{EPOCHS}"
    )

    for images, labels in progress:

        images = images.to(DEVICE)
        labels = labels.to(DEVICE)

        optimizer.zero_grad()

        outputs = model(images)

        loss = criterion(outputs, labels)

        loss.backward()
        optimizer.step()

        running_loss += loss.item()

        progress.set_postfix(
            loss=f"{loss.item():.4f}"
        )

    train_loss = running_loss / len(train_loader)


    # Validation
    model.eval()

    val_loss = 0.0
    all_predictions = []
    all_labels = []

    with torch.no_grad():

        for images, labels in tqdm(
            validation_loader,
            desc="Validation"
        ):

            images = images.to(DEVICE)
            labels = labels.to(DEVICE)

            outputs = model(images)

            loss = criterion(outputs, labels)

            val_loss += loss.item()

            predictions = torch.argmax(outputs, dim=1)

            all_predictions.extend(
                predictions.cpu().numpy()
            )

            all_labels.extend(
                labels.cpu().numpy()
            )

    val_loss /= len(validation_loader)

    accuracy = accuracy_score(all_labels, all_predictions)
    precision = precision_score(
        all_labels, all_predictions, zero_division=0
    )
    recall = recall_score(
        all_labels, all_predictions, zero_division=0
    )
    f1 = f1_score(
        all_labels, all_predictions, zero_division=0
    )

    print("\nEPOCH RESULTS")
    print("-" * 35)
    print(f"Training Loss:   {train_loss:.4f}")
    print(f"Validation Loss: {val_loss:.4f}")
    print(f"Accuracy:        {accuracy * 100:.2f}%")
    print(f"Precision:       {precision * 100:.2f}%")
    print(f"Recall:          {recall * 100:.2f}%")
    print(f"F1 Score:        {f1 * 100:.2f}%")

    model.train()


# Save checkpoint
CHECKPOINT_PATH.parent.mkdir(
    parents=True,
    exist_ok=True
)

torch.save(
    {
        "model_state_dict": model.state_dict(),
        "accuracy": accuracy,
        "precision": precision,
        "recall": recall,
        "f1": f1,
        "epoch": EPOCHS
    },
    CHECKPOINT_PATH
)

print("\nViT-Tiny training completed!")
print("Checkpoint saved:", CHECKPOINT_PATH)