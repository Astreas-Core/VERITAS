import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT_ROOT))

from torch.optim import AdamW

from models.image_detection.vit_detector import ViTDetector
from src.ai.device import DEVICE
from src.ai.training_utils import set_seed, train_model
from src.data.dataset_loader import get_data_loaders

EPOCHS = 10
BATCH_SIZE = 32
EARLY_LR = 5e-5
LATE_LR = 1e-4
HEAD_LR = 3e-4
WEIGHT_DECAY = 1e-2

CHECKPOINT_PATH = PROJECT_ROOT / "models/checkpoints/vit_tiny_finetuned.pth"
CHECKPOINT_PATH.parent.mkdir(parents=True, exist_ok=True)


def main():
    set_seed(42)
    print("\nVERITAS ViT-TINY FULL FINE-TUNING")
    print("=" * 55)
    print(f"Device: {DEVICE} | Epochs: {EPOCHS} | Batch Size: {BATCH_SIZE}")

    train_loader, val_loader = get_data_loaders(batch_size=BATCH_SIZE, num_workers=4)

    model = ViTDetector(num_classes=2)
    for param in model.parameters():
        param.requires_grad = True

    early_params = (
        list(model.model.patch_embed.parameters())
        + list(model.model.blocks[:-4].parameters())
    )
    late_params = (
        list(model.model.blocks[-4:].parameters())
        + list(model.model.norm.parameters())
    )

    optimizer = AdamW(
        [
            {"params": early_params, "lr": EARLY_LR},
            {"params": late_params, "lr": LATE_LR},
            {"params": model.model.head.parameters(), "lr": HEAD_LR},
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

    print("\nViT-TINY TRAINING COMPLETE")
    print(f"Best Epoch: {best_metrics['epoch']}")
    print(f"Best Val Acc: {best_metrics['accuracy'] * 100:.2f}% | F1: {best_metrics['f1'] * 100:.2f}% | AUC: {best_metrics['roc_auc']:.4f}")
    print(f"Checkpoint: {CHECKPOINT_PATH}")


if __name__ == "__main__":
    main()
