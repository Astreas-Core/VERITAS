import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT_ROOT))

from torch.optim import AdamW

from models.image_detection.efficientnet_detector import EfficientNetDetector
from src.ai.device import DEVICE
from src.ai.training_utils import set_seed, train_model
from src.data.dataset_loader import get_data_loaders

EPOCHS = 10
BATCH_SIZE = 32
EARLY_BACKBONE_LR = 1e-4
LATE_BACKBONE_LR = 2e-4
CLASSIFIER_LR = 5e-4
WEIGHT_DECAY = 1e-2

CHECKPOINT_PATH = PROJECT_ROOT / "models/checkpoints/efficientnet_b0_finetuned.pth"
CHECKPOINT_PATH.parent.mkdir(parents=True, exist_ok=True)


def main():
    set_seed(42)
    print("\nVERITAS EFFICIENTNET-B0 FULL FINE-TUNING")
    print("=" * 55)
    print(f"Device: {DEVICE} | Epochs: {EPOCHS} | Batch Size: {BATCH_SIZE}")

    train_loader, val_loader = get_data_loaders(batch_size=BATCH_SIZE, num_workers=4)

    model = EfficientNetDetector(num_classes=2)
    for param in model.parameters():
        param.requires_grad = True

    optimizer = AdamW(
        [
            {"params": model.model.features[:6].parameters(), "lr": EARLY_BACKBONE_LR},
            {"params": model.model.features[6:].parameters(), "lr": LATE_BACKBONE_LR},
            {"params": model.model.classifier.parameters(), "lr": CLASSIFIER_LR},
        ],
        weight_decay=WEIGHT_DECAY,
    )

    best_metrics = train_model(
        model=model,
        train_loader=train_loader,
        val_loader=val_loader,
        optimizer=optimizer,
        epochs=EPOCHS,
        device=DEVICE,
        checkpoint_path=CHECKPOINT_PATH,
    )

    print("\nEFFICIENTNET-B0 TRAINING COMPLETE")
    print(f"Best Epoch: {best_metrics['epoch']}")
    print(f"Best Val Acc: {best_metrics['accuracy'] * 100:.2f}% | F1: {best_metrics['f1'] * 100:.2f}% | AUC: {best_metrics['roc_auc']:.4f}")
    print(f"Checkpoint: {CHECKPOINT_PATH}")


if __name__ == "__main__":
    main()
