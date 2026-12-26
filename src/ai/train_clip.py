import argparse
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT_ROOT))

import torch
from torch.optim import AdamW

from models.image_detection.clip_detector import CLIPDetector
from src.ai.device import DEVICE
from src.ai.training_utils import set_seed, train_model
from src.data.dataset_loader import get_data_loaders

CHECKPOINT_PATH = PROJECT_ROOT / "models/checkpoints/clip_vit_b16_finetuned.pth"
CHECKPOINT_PATH.parent.mkdir(parents=True, exist_ok=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--epochs", type=int, default=2)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--train-manifest", default="dataset/image_detection/splits/train_v4.csv")
    parser.add_argument("--val-manifest", default="dataset/image_detection/splits/validation_v4.csv")
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()

    set_seed(42)
    print("\nVERITAS CLIP ViT-B/16 FINE-TUNING (v4 PORTRAIT DATASET)")
    print("=" * 60)
    print(f"Device: {DEVICE} | Epochs: {args.epochs} | Batch Size: {args.batch_size} | Resume: {args.resume}")

    train_loader, val_loader = get_data_loaders(
        batch_size=args.batch_size,
        num_workers=4,
        train_manifest=args.train_manifest,
        val_manifest=args.val_manifest,
    )

    model = CLIPDetector(num_classes=2, pretrained=not args.resume)
    if args.resume and CHECKPOINT_PATH.exists():
        model.load_state_dict(
            torch.load(CHECKPOINT_PATH, map_location=DEVICE, weights_only=True)["model_state_dict"]
        )
        backbone_lr, head_lr = 5e-6, 1e-4
    else:
        backbone_lr, head_lr = 1e-5, 2e-4

    for param in model.parameters():
        param.requires_grad = True

    backbone_params = [
        p for n, p in model.model.named_parameters() if not n.startswith("head.")
    ]
    head_params = list(model.model.head.parameters())

    optimizer = AdamW(
        [
            {"params": backbone_params, "lr": backbone_lr},
            {"params": head_params, "lr": head_lr},
        ],
        weight_decay=1e-2,
    )

    best_metrics = train_model(
        model=model,
        train_loader=train_loader,
        val_loader=val_loader,
        optimizer=optimizer,
        epochs=args.epochs,
        device=DEVICE,
        checkpoint_path=CHECKPOINT_PATH,
    )

    print("\nCLIP ViT-B/16 TRAINING COMPLETE")
    print(
        f"Best Epoch: {best_metrics['epoch']} | "
        f"Val Acc: {best_metrics['accuracy']*100:.2f}% | "
        f"F1: {best_metrics['f1']*100:.2f}% | "
        f"AUC: {best_metrics['roc_auc']:.4f}"
    )
    print(f"Checkpoint: {CHECKPOINT_PATH}")


if __name__ == "__main__":
    main()
