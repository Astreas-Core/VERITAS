import random
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.metrics import (
    accuracy_score,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from tqdm import tqdm


def set_seed(seed: int = 42) -> None:
    """Set random seeds for reproducible training."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def evaluate_model(model, loader, criterion, device):
    """Evaluate a binary classification model and return loss and metrics."""
    model.eval()
    total_loss = 0.0
    all_probs = []
    all_preds = []
    all_labels = []

    use_amp = device.type == "cuda"

    with torch.inference_mode():
        for images, labels in tqdm(loader, desc="Validation", leave=False):
            images = images.to(device, non_blocking=True)
            labels = labels.to(device, non_blocking=True)

            with torch.amp.autocast("cuda", enabled=use_amp):
                outputs = model(images)
                loss = criterion(outputs, labels)

            total_loss += loss.item()
            probs = F.softmax(outputs, dim=1)[:, 1]
            preds = outputs.argmax(dim=1)

            all_probs.extend(probs.float().cpu().numpy())
            all_preds.extend(preds.cpu().numpy())
            all_labels.extend(labels.cpu().numpy())

    avg_loss = total_loss / max(len(loader), 1)
    accuracy = accuracy_score(all_labels, all_preds)
    precision = precision_score(all_labels, all_preds, zero_division=0)
    recall = recall_score(all_labels, all_preds, zero_division=0)
    f1 = f1_score(all_labels, all_preds, zero_division=0)
    roc_auc = roc_auc_score(all_labels, all_probs)

    return {
        "loss": avg_loss,
        "accuracy": accuracy,
        "precision": precision,
        "recall": recall,
        "f1": f1,
        "roc_auc": roc_auc,
    }


def train_model(
    model,
    train_loader,
    val_loader,
    optimizer,
    epochs: int,
    device,
    checkpoint_path,
    label_smoothing: float = 0.05,
):
    """Train with AMP, cosine LR schedule with linear warmup, and best-AUC checkpointing."""
    criterion = nn.CrossEntropyLoss(label_smoothing=label_smoothing)
    use_amp = device.type == "cuda"
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)

    total_steps = epochs * len(train_loader)
    warmup_steps = min(len(train_loader), max(1, total_steps // 10))

    def lr_lambda(step: int) -> float:
        if step < warmup_steps:
            return float(step + 1) / float(warmup_steps)
        progress = float(step - warmup_steps) / float(max(1, total_steps - warmup_steps))
        return max(0.01, 0.5 * (1.0 + np.cos(np.pi * progress)))

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda=lr_lambda)

    best_score = -1.0
    best_metrics = None

    for epoch in range(epochs):
        model.train()
        running_loss = 0.0

        for images, labels in tqdm(
            train_loader,
            desc=f"Epoch {epoch + 1}/{epochs}",
            leave=False,
        ):
            images = images.to(device, non_blocking=True)
            labels = labels.to(device, non_blocking=True)

            optimizer.zero_grad(set_to_none=True)

            with torch.amp.autocast("cuda", enabled=use_amp):
                outputs = model(images)
                loss = criterion(outputs, labels)

            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            scaler.step(optimizer)
            scaler.update()
            scheduler.step()

            running_loss += loss.item()

        train_loss = running_loss / max(len(train_loader), 1)
        metrics = evaluate_model(model, val_loader, criterion, device)

        print(
            f"Epoch {epoch + 1:02d}/{epochs:02d} | "
            f"Train Loss: {train_loss:.4f} | "
            f"Val Loss: {metrics['loss']:.4f} | "
            f"Acc: {metrics['accuracy'] * 100:.2f}% | "
            f"Prec: {metrics['precision'] * 100:.2f}% | "
            f"Rec: {metrics['recall'] * 100:.2f}% | "
            f"F1: {metrics['f1'] * 100:.2f}% | "
            f"AUC: {metrics['roc_auc']:.4f}"
        )

        # Select best model primarily by ROC-AUC, then F1
        score = metrics["roc_auc"] + 0.01 * metrics["f1"]
        if score > best_score:
            best_score = score
            best_metrics = {"epoch": epoch + 1, **metrics}
            torch.save(
                {
                    "model_state_dict": model.state_dict(),
                    "epochs": epochs,
                    "best_epoch": epoch + 1,
                    "validation_loss": metrics["loss"],
                    "accuracy": metrics["accuracy"],
                    "precision": metrics["precision"],
                    "recall": metrics["recall"],
                    "f1": metrics["f1"],
                    "roc_auc": metrics["roc_auc"],
                },
                checkpoint_path,
            )
            print(f"  -> Saved best checkpoint (AUC={metrics['roc_auc']:.4f}, F1={metrics['f1'] * 100:.2f}%)")

    return best_metrics
