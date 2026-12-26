import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT_ROOT))

import torch
import torch.nn as nn
from torch.optim import AdamW
from tqdm import tqdm

from src.ai.device import DEVICE
from src.data.dataset_loader import get_data_loaders
from models.image_detection.efficientnet_detector import EfficientNetDetector


# Configuration
EPOCHS = 1
LEARNING_RATE = 0.001
BATCH_SIZE = 16

CHECKPOINT_DIR = Path("models/checkpoints")
CHECKPOINT_DIR.mkdir(parents=True, exist_ok=True)


def calculate_metrics(tp, fp, fn, correct, total):

    accuracy = correct / total
    precision = tp / (tp + fp) if tp + fp else 0
    recall = tp / (tp + fn) if tp + fn else 0

    f1 = (
        2 * precision * recall / (precision + recall)
        if precision + recall else 0
    )

    return accuracy, precision, recall, f1


def main():

    print("VERITAS TRAINING STARTED")
    print("Device:", DEVICE)

    train_loader, val_loader = get_data_loaders(
        batch_size=BATCH_SIZE
    )

    model = EfficientNetDetector(num_classes=2)

    # Freeze pretrained backbone
    for parameter in model.model.parameters():
        parameter.requires_grad = False

    # Enable training of classification head
    for parameter in model.model.classifier.parameters():
        parameter.requires_grad = True

    model.to(DEVICE)

    criterion = nn.CrossEntropyLoss()

    optimizer = AdamW(
        model.model.classifier.parameters(),
        lr=LEARNING_RATE
    )

    # Training
    model.train()

    total_loss = 0

    for images, labels in tqdm(train_loader, desc="Training"):

        images = images.to(DEVICE)
        labels = labels.to(DEVICE)

        optimizer.zero_grad()

        outputs = model(images)
        loss = criterion(outputs, labels)

        loss.backward()
        optimizer.step()

        total_loss += loss.item()

    train_loss = total_loss / len(train_loader)

    # Validation
    model.eval()

    val_loss = 0
    correct = 0
    total = 0

    tp = fp = fn = 0

    with torch.no_grad():

        for images, labels in tqdm(val_loader, desc="Validation"):

            images = images.to(DEVICE)
            labels = labels.to(DEVICE)

            outputs = model(images)
            loss = criterion(outputs, labels)

            val_loss += loss.item()

            predictions = outputs.argmax(dim=1)

            correct += (predictions == labels).sum().item()
            total += labels.size(0)

            tp += ((predictions == 1) & (labels == 1)).sum().item()
            fp += ((predictions == 1) & (labels == 0)).sum().item()
            fn += ((predictions == 0) & (labels == 1)).sum().item()

    val_loss /= len(val_loader)

    accuracy, precision, recall, f1 = calculate_metrics(
        tp, fp, fn, correct, total
    )

    # Save checkpoint
    checkpoint_path = CHECKPOINT_DIR / "efficientnet_b0_first.pth"

    torch.save({
        "model_state_dict": model.state_dict(),
        "optimizer_state_dict": optimizer.state_dict(),
        "validation_loss": val_loss,
        "accuracy": accuracy,
        "precision": precision,
        "recall": recall,
        "f1": f1
    }, checkpoint_path)

    print("\n========== VERITAS RESULTS ==========")
    print(f"Training Loss:   {train_loss:.4f}")
    print(f"Validation Loss: {val_loss:.4f}")
    print(f"Accuracy:        {accuracy:.4f}")
    print(f"Precision:       {precision:.4f}")
    print(f"Recall:          {recall:.4f}")
    print(f"F1 Score:        {f1:.4f}")
    print("Checkpoint:", checkpoint_path)
    print("TRAINING COMPLETE")


if __name__ == "__main__":
    main()