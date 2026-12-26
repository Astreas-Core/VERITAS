import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT_ROOT))

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from PIL import Image
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from torch.utils.data import DataLoader, Dataset
from tqdm import tqdm

from models.image_detection.efficientnet_detector import EfficientNetDetector
from models.image_detection.vit_detector import ViTDetector
from src.ai.device import DEVICE
from src.data.preprocessing import validation_transforms


VAL_CSV = PROJECT_ROOT / "dataset/image_detection/splits/validation_with_screenshots.csv"
HOLDOUT_CSV = PROJECT_ROOT / "dataset/image_detection/splits/screenshot_holdout_test.csv"
EFF_CKPT = PROJECT_ROOT / "models/checkpoints/efficientnet_b0_finetuned.pth"
VIT_CKPT = PROJECT_ROOT / "models/checkpoints/vit_tiny_finetuned.pth"
REPORT_TXT = PROJECT_ROOT / "experiments/retrained_ensemble_evaluation.txt"
RESULTS_CSV = PROJECT_ROOT / "experiments/retrained_ensemble_validation.csv"


class EvalDataset(Dataset):
    def __init__(self, df):
        self.df = df.reset_index(drop=True)
        self.label_map = {"real": 0, "ai_generated": 1}

    def __len__(self):
        return len(self.df)

    def __getitem__(self, idx):
        row = self.df.iloc[idx]
        p = Path(row["image_path"])
        if not p.is_absolute():
            p = PROJECT_ROOT / p
        with Image.open(p) as img:
            tensor = validation_transforms(img.convert("RGB"))
        return tensor, self.label_map[row["label"]]


def run_inference(df, eff, vit, desc="Evaluating"):
    loader = DataLoader(
        EvalDataset(df), batch_size=64, shuffle=False, num_workers=4, pin_memory=True
    )
    eff_probs, vit_probs, labels = [], [], []
    with torch.inference_mode():
        for images, y in tqdm(loader, desc=desc):
            images = images.to(DEVICE, non_blocking=True)
            with torch.amp.autocast("cuda", enabled=(DEVICE.type == "cuda")):
                e_out = eff(images)
                v_out = vit(images)
            eff_probs.extend(F.softmax(e_out, dim=1)[:, 1].float().cpu().numpy())
            vit_probs.extend(F.softmax(v_out, dim=1)[:, 1].float().cpu().numpy())
            labels.extend(y.numpy())
    return np.array(eff_probs), np.array(vit_probs), np.array(labels)


def compute_metrics(y_true, probs, threshold=0.5):
    preds = (probs >= threshold).astype(int)
    return {
        "accuracy": accuracy_score(y_true, preds),
        "precision": precision_score(y_true, preds, zero_division=0),
        "recall": recall_score(y_true, preds, zero_division=0),
        "f1": f1_score(y_true, preds, zero_division=0),
        "roc_auc": roc_auc_score(y_true, probs),
        "cm": confusion_matrix(y_true, preds),
    }


def main():
    val_df = pd.read_csv(VAL_CSV)
    holdout_df = pd.read_csv(HOLDOUT_CSV)

    eff = EfficientNetDetector(num_classes=2)
    vit = ViTDetector(num_classes=2)
    eff.load_state_dict(torch.load(EFF_CKPT, map_location=DEVICE, weights_only=True)["model_state_dict"])
    vit.load_state_dict(torch.load(VIT_CKPT, map_location=DEVICE, weights_only=True)["model_state_dict"])
    eff.eval()
    vit.eval()

    eff_probs, vit_probs, labels = run_inference(val_df, eff, vit, "Evaluating Val")
    h_eff, h_vit, h_labels = run_inference(holdout_df, eff, vit, "Evaluating Holdout")

    # Grid search optimal ensemble weight and threshold on validation_with_screenshots
    best_f1 = -1.0
    best_cfg = None
    for w_eff in np.linspace(0.2, 0.8, 31):
        ens = w_eff * eff_probs + (1.0 - w_eff) * vit_probs
        for thr in np.linspace(0.40, 0.65, 51):
            preds = (ens >= thr).astype(int)
            f1 = f1_score(labels, preds, zero_division=0)
            if f1 > best_f1:
                best_f1 = f1
                best_cfg = (float(w_eff), float(1.0 - w_eff), float(thr))

    w_eff, w_vit, best_thr = best_cfg
    opt_probs = w_eff * eff_probs + w_vit * vit_probs
    opt_m = compute_metrics(labels, opt_probs, best_thr)

    # Also evaluate Tiny-GenImage-only subset (excluding val screenshots)
    tg_mask = val_df["generator"] != "Real_Screenshot"
    tg_m = compute_metrics(labels[tg_mask], opt_probs[tg_mask], best_thr)

    # Evaluate completely unseen holdout screenshots
    h_probs = w_eff * h_eff + w_vit * h_vit
    h_preds = (h_probs >= best_thr).astype(int)
    h_fp = int((h_preds == 1).sum())
    h_total = len(h_preds)
    h_fpr = h_fp / h_total * 100.0

    val_df["eff_prob"] = eff_probs
    val_df["vit_prob"] = vit_probs
    val_df["ensemble_prob"] = opt_probs
    val_df["prediction"] = np.where(opt_probs >= best_thr, 1, 0)
    val_df["true_label"] = labels
    val_df.to_csv(RESULTS_CSV, index=False)

    lines = [
        "VERITAS RETRAINED ENSEMBLE EVALUATION (WITH SCREENSHOT ADAPTATION)",
        "=" * 68,
        f"Optimal Config: w_eff={w_eff:.4f}, w_vit={w_vit:.4f}, threshold={best_thr:.4f}",
        "",
        f"Tiny-GenImage Val ({tg_mask.sum()} imgs): Acc={tg_m['accuracy']*100:.2f}% | Prec={tg_m['precision']*100:.2f}% | Rec={tg_m['recall']*100:.2f}% | F1={tg_m['f1']*100:.2f}% | AUC={tg_m['roc_auc']:.4f}",
        f"Combined Val      ({len(val_df)} imgs): Acc={opt_m['accuracy']*100:.2f}% | Prec={opt_m['precision']*100:.2f}% | Rec={opt_m['recall']*100:.2f}% | F1={opt_m['f1']*100:.2f}% | AUC={opt_m['roc_auc']:.4f}",
        "",
        f"UNSEEN HOLDOUT SCREENSHOTS ({h_total} imgs): Classified REAL={h_total - h_fp} | False-Positive AI={h_fp} ({h_fpr:.2f}% FPR)",
        "",
        "GENERATOR-WISE ACCURACY:",
    ]
    for gen, grp in val_df.groupby("generator"):
        acc = (grp["prediction"] == grp["true_label"]).mean()
        lines.append(f"  {gen:<16} ({len(grp):>4} imgs): {acc*100:.2f}%")

    report_text = "\n".join(lines)
    REPORT_TXT.write_text(report_text, encoding="utf-8")
    print(report_text)


if __name__ == "__main__":
    main()
