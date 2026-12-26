import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT_ROOT))

import pandas as pd
from datasets import load_dataset
from sklearn.model_selection import train_test_split
from tqdm import tqdm

OUT_IMG_DIR = PROJECT_ROOT / "dataset/modern_ai_vs_real"
SPLITS_DIR = PROJECT_ROOT / "dataset/image_detection/splits"

BASE_TRAIN = SPLITS_DIR / "train_with_screenshots.csv"
BASE_VAL = SPLITS_DIR / "validation_with_screenshots.csv"

OUT_TRAIN = SPLITS_DIR / "train_v3.csv"
OUT_VAL = SPLITS_DIR / "validation_v3.csv"
OUT_HOLDOUT = SPLITS_DIR / "modern_holdout_test.csv"

# Parveshiiii/AI-vs-Real: 0 -> AI-generated, 1 -> Real
HF_LABEL_TO_VERITAS = {
    0: "ai_generated",
    1: "real",
}


def main():
    (OUT_IMG_DIR / "ai_generated").mkdir(parents=True, exist_ok=True)
    (OUT_IMG_DIR / "real").mkdir(parents=True, exist_ok=True)

    print("Downloading Parveshiiii/AI-vs-Real from HuggingFace...")
    ds = load_dataset("Parveshiiii/AI-vs-Real", split="train", verification_mode="no_checks")
    print(f"Loaded {len(ds)} images.")

    rows = []
    for idx, item in enumerate(tqdm(ds, desc="Exporting images")):
        label_str = HF_LABEL_TO_VERITAS[int(item["binary_label"])]
        gen_str = "Modern_AI" if label_str == "ai_generated" else "Modern_Real"
        out_path = OUT_IMG_DIR / label_str / f"modern_{idx:05d}.jpg"
        if not out_path.exists():
            img = item["image"].convert("RGB")
            img.save(out_path, format="JPEG", quality=95)
        rows.append(
            {
                "image_path": str(out_path),
                "label": label_str,
                "generator": gen_str,
            }
        )

    modern_df = pd.DataFrame(rows)

    train_m, temp_m = train_test_split(
        modern_df,
        test_size=0.20,
        random_state=42,
        stratify=modern_df["label"],
    )
    val_m, holdout_m = train_test_split(
        temp_m,
        test_size=0.50,
        random_state=42,
        stratify=temp_m["label"],
    )

    base_train = pd.read_csv(BASE_TRAIN)
    base_val = pd.read_csv(BASE_VAL)

    for col in base_train.columns:
        if col not in train_m.columns:
            train_m = train_m.assign(**{col: ""})
            val_m = val_m.assign(**{col: ""})
            holdout_m = holdout_m.assign(**{col: ""})

    train_m = train_m[base_train.columns]
    val_m = val_m[base_val.columns]
    holdout_m = holdout_m[base_val.columns]

    train_v3 = pd.concat([base_train, train_m], ignore_index=True)
    val_v3 = pd.concat([base_val, val_m], ignore_index=True)

    train_v3.to_csv(OUT_TRAIN, index=False)
    val_v3.to_csv(OUT_VAL, index=False)
    holdout_m.to_csv(OUT_HOLDOUT, index=False)

    print("\nMODERN DATASET PREPARATION COMPLETE")
    print(f"  Modern Train:   {len(train_m)} ({train_m['label'].value_counts().to_dict()})")
    print(f"  Modern Val:     {len(val_m)} ({val_m['label'].value_counts().to_dict()})")
    print(f"  Modern Holdout: {len(holdout_m)} ({holdout_m['label'].value_counts().to_dict()})")
    print(f"  Total train_v3: {len(train_v3)}")
    print(f"  Total val_v3:   {len(val_v3)}")


if __name__ == "__main__":
    main()
