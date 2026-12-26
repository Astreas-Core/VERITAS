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
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from torch.utils.data import DataLoader, Dataset
from tqdm import tqdm

from models.image_detection.clip_detector import CLIPDetector
from models.image_detection.efficientnet_detector import EfficientNetDetector
from models.image_detection.vit_detector import ViTDetector
from src.ai.device import DEVICE
from src.data.preprocessing import validation_transforms

VAL_CSV = PROJECT_ROOT / "dataset/image_detection/splits/validation_v4.csv"
SHOT_HOLDOUT_CSV = PROJECT_ROOT / "dataset/image_detection/splits/screenshot_holdout_test.csv"
MOD_HOLDOUT_CSV = PROJECT_ROOT / "dataset/image_detection/splits/modern_holdout_test.csv"
PORTRAIT_HOLDOUT_CSV = PROJECT_ROOT / "dataset/image_detection/splits/portrait_holdout_test.csv"

EFF_CKPT = PROJECT_ROOT / "models/checkpoints/efficientnet_b0_finetuned.pth"
VIT_CKPT = PROJECT_ROOT / "models/checkpoints/vit_tiny_finetuned.pth"
CLIP_CKPT = PROJECT_ROOT / "models/checkpoints/clip_vit_b16_finetuned.pth"

REPORT_TXT = PROJECT_ROOT / "experiments/v4_3model_ensemble_evaluation.txt"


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


def run_inference(df, eff, vit, clip, desc="Evaluating"):
    loader = DataLoader(
        EvalDataset(df), batch_size=64, shuffle=False, num_workers=4, pin_memory=True
    )
    eff_p, vit_p, clip_p, labels = [], [], [], []
    with torch.inference_mode():
        for images, y in tqdm(loader, desc=desc):
            images = images.to(DEVICE, non_blocking=True)
            with torch.amp.autocast("cuda", enabled=(DEVICE.type == "cuda")):
                e_out = eff(images)
                v_out = vit(images)
                c_out = clip(images)
            eff_p.extend(F.softmax(e_out, dim=1)[:, 1].float().cpu().numpy())
            vit_p.extend(F.softmax(v_out, dim=1)[:, 1].float().cpu().numpy())
            clip_p.extend(F.softmax(c_out, dim=1)[:, 1].float().cpu().numpy())
            labels.extend(y.numpy())
    return np.array(eff_p), np.array(vit_p), np.array(clip_p), np.array(labels)


def compute_metrics(y_true, probs, threshold=0.5):
    preds = (probs >= threshold).astype(int)
    return {
        "accuracy": accuracy_score(y_true, preds),
        "precision": precision_score(y_true, preds, zero_division=0),
        "recall": recall_score(y_true, preds, zero_division=0),
        "f1": f1_score(y_true, preds, zero_division=0),
        "roc_auc": roc_auc_score(y_true, probs),
    }


def main():
    val_df = pd.read_csv(VAL_CSV)
    shot_df = pd.read_csv(SHOT_HOLDOUT_CSV)
    mod_df = pd.read_csv(MOD_HOLDOUT_CSV)
    port_df = pd.read_csv(PORTRAIT_HOLDOUT_CSV)

    eff = EfficientNetDetector(num_classes=2)
    vit = ViTDetector(num_classes=2)
    clip = CLIPDetector(num_classes=2, pretrained=False)

    eff.load_state_dict(torch.load(EFF_CKPT, map_location=DEVICE, weights_only=True)["model_state_dict"])
    vit.load_state_dict(torch.load(VIT_CKPT, map_location=DEVICE, weights_only=True)["model_state_dict"])
    clip.load_state_dict(torch.load(CLIP_CKPT, map_location=DEVICE, weights_only=True)["model_state_dict"])
    eff.eval()
    vit.eval()
    clip.eval()

    v_eff, v_vit, v_clip, v_y = run_inference(val_df, eff, vit, clip, "Val v4")
    s_eff, s_vit, s_clip, _ = run_inference(shot_df, eff, vit, clip, "Screenshot Holdout")
    m_eff, m_vit, m_clip, m_y = run_inference(mod_df, eff, vit, clip, "Modern Holdout")
    p_eff, p_vit, p_clip, p_y = run_inference(port_df, eff, vit, clip, "Portrait Holdout")

    best_f1 = -1.0
    best_cfg = None
    for w_clip in np.linspace(0.65, 0.95, 7):
        rem = 1.0 - w_clip
        for frac_eff in np.linspace(0.3, 0.7, 5):
            w_eff = rem * frac_eff
            w_vit = rem * (1.0 - frac_eff)
            ens = w_eff * v_eff + w_vit * v_vit + w_clip * v_clip
            for thr in np.linspace(0.35, 0.60, 26):
                f1 = f1_score(v_y, (ens >= thr).astype(int), zero_division=0)
                if f1 > best_f1:
                    best_f1 = f1
                    best_cfg = (float(w_eff), float(w_vit), float(w_clip), float(thr))

    w_eff, w_vit, w_clip, thr = best_cfg

    v_ens = w_eff * v_eff + w_vit * v_vit + w_clip * v_clip
    s_ens = w_eff * s_eff + w_vit * s_vit + w_clip * s_clip
    m_ens = w_eff * m_eff + w_vit * m_vit + w_clip * m_clip
    p_ens = w_eff * p_eff + w_vit * p_vit + w_clip * p_clip

    ens_m = compute_metrics(v_y, v_ens, thr)
    mod_m = compute_metrics(m_y, m_ens, thr)
    port_m = compute_metrics(p_y, p_ens, thr)

    s_preds = (s_ens >= thr).astype(int)
    s_fp = int((s_preds == 1).sum())
    s_fpr = s_fp / len(s_preds) * 100.0

    port_df["pred"] = np.where(p_ens >= thr, 1, 0)
    port_df["true"] = p_y

    lines = [
        "VERITAS v4 3-MODEL ENSEMBLE EVALUATION (WITH FLUX & FACE PORTRAITS)",
        "=" * 72,
        f"Optimal Weights: w_eff={w_eff:.4f}, w_vit={w_vit:.4f}, w_clip={w_clip:.4f}, threshold={thr:.4f}",
        "",
        f"Validation v4      ({len(val_df)} imgs): Acc={ens_m['accuracy']*100:.2f}% | Prec={ens_m['precision']*100:.2f}% | Rec={ens_m['recall']*100:.2f}% | F1={ens_m['f1']*100:.2f}% | AUC={ens_m['roc_auc']:.4f}",
        f"Modern Holdout     ({len(mod_df)} imgs): Acc={mod_m['accuracy']*100:.2f}% | F1={mod_m['f1']*100:.2f}% | AUC={mod_m['roc_auc']:.4f}",
        f"Portrait Holdout   ({len(port_df)} imgs): Acc={port_m['accuracy']*100:.2f}% | Prec={port_m['precision']*100:.2f}% | Rec={port_m['recall']*100:.2f}% | F1={port_m['f1']*100:.2f}% | AUC={port_m['roc_auc']:.4f}",
        f"Screenshot Holdout ({len(shot_df)} imgs): REAL={len(shot_df)-s_fp}/{len(shot_df)} | False-Positive AI={s_fp} ({s_fpr:.2f}% FPR)",
        "",
        "PORTRAIT HOLDOUT BREAKDOWN:",
    ]
    for gen, grp in port_df.groupby("generator"):
        acc = (grp["pred"] == grp["true"]).mean()
        lines.append(f"  {gen:<16} ({len(grp):>4} imgs): {acc*100:.2f}%")

    report_text = "\n".join(lines)
    REPORT_TXT.write_text(report_text, encoding="utf-8")
    print(report_text)


if __name__ == "__main__":
    main()
