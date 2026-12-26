import argparse
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT_ROOT))

import torch
from torch.optim import AdamW

from models.image_detection.efficientnet_detector import EfficientNetDetector
from models.image_detection.vit_detector import ViTDetector
from src.ai.device import DEVICE
from src.ai.training_utils import set_seed, train_model
from src.data.dataset_loader import get_data_loaders

TRAIN_MANIFEST = "dataset/image_detection/splits/train_v3.csv"
VAL_MANIFEST = "dataset/image_detection/splits/validation_v3.csv"


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", choices=["effnet", "vit"], required=True)
    parser.add_argument("--epochs", type=int, default=3)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--train-manifest", default=TRAIN_MANIFEST)
    parser.add_argument("--val-manifest", default=VAL_MANIFEST)
    args = parser.parse_args()

    set_seed(42)
    train_loader, val_loader = get_data_loaders(
        batch_size=args.batch_size,
        num_workers=4,
        train_manifest=args.train_manifest,
        val_manifest=args.val_manifest,
    )

    if args.model == "effnet":
        ckpt_path = PROJECT_ROOT / "models/checkpoints/efficientnet_b0_finetuned.pth"
        model = EfficientNetDetector(num_classes=2)
        model.load_state_dict(
            torch.load(ckpt_path, map_location=DEVICE, weights_only=True)["model_state_dict"]
        )
        for p in model.parameters():
            p.requires_grad = True
        optimizer = AdamW(
            [
                {"params": model.model.features[:6].parameters(), "lr": 2e-5},
                {"params": model.model.features[6:].parameters(), "lr": 5e-5},
                {"params": model.model.classifier.parameters(), "lr": 1e-4},
            ],
            weight_decay=1e-2,
        )
        title = "EFFICIENTNET-B0 SCREENSHOT ADAPTATION"
    else:
        ckpt_path = PROJECT_ROOT / "models/checkpoints/vit_tiny_finetuned.pth"
        model = ViTDetector(num_classes=2)
        model.load_state_dict(
            torch.load(ckpt_path, map_location=DEVICE, weights_only=True)["model_state_dict"]
        )
        for p in model.parameters():
            p.requires_grad = True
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
                {"params": early_params, "lr": 1.5e-5},
                {"params": late_params, "lr": 3e-5},
                {"params": model.model.head.parameters(), "lr": 8e-5},
            ],
            weight_decay=1e-2,
        )
        title = "ViT-TINY SCREENSHOT ADAPTATION"

    print(f"\nVERITAS {title}")
    print("=" * 60)
    print(f"Device: {DEVICE} | Epochs: {args.epochs} | Batch Size: {args.batch_size}")

    best_metrics = train_model(
        model=model,
        train_loader=train_loader,
        val_loader=val_loader,
        optimizer=optimizer,
        epochs=args.epochs,
        device=DEVICE,
        checkpoint_path=ckpt_path,
    )

    print(f"\n{title} COMPLETE")
    print(
        f"Best Epoch: {best_metrics['epoch']} | "
        f"Val Acc: {best_metrics['accuracy']*100:.2f}% | "
        f"F1: {best_metrics['f1']*100:.2f}% | "
        f"AUC: {best_metrics['roc_auc']:.4f}"
    )


if __name__ == "__main__":
    main()
