import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT_ROOT))

import pandas as pd
from sklearn.model_selection import train_test_split

SCREENSHOT_DIR = Path.home() / "Pictures" / "Screenshots"
BENCHMARK_DIR = PROJECT_ROOT / "dataset/real_world_benchmark/browser_screenshots"
SPLITS_DIR = PROJECT_ROOT / "dataset/image_detection/splits"

BASE_TRAIN_CSV = SPLITS_DIR / "train.csv"
BASE_VAL_CSV = SPLITS_DIR / "validation.csv"

OUT_TRAIN_CSV = SPLITS_DIR / "train_with_screenshots.csv"
OUT_VAL_CSV = SPLITS_DIR / "validation_with_screenshots.csv"
OUT_HOLDOUT_CSV = SPLITS_DIR / "screenshot_holdout_test.csv"

IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".webp", ".bmp"}
OVERSAMPLE_FACTOR = 3


def main():
    screenshots = sorted(
        p for p in SCREENSHOT_DIR.rglob("*")
        if p.is_file() and p.suffix.lower() in IMAGE_EXTENSIONS
    )
    benchmark_shots = sorted(
        p for p in BENCHMARK_DIR.rglob("*")
        if p.is_file() and p.suffix.lower() in IMAGE_EXTENSIONS
    )

    if not screenshots:
        raise RuntimeError(f"No screenshots found in {SCREENSHOT_DIR}")

    # 70% train, 15% val, 15% holdout test
    train_paths, temp_paths = train_test_split(
        screenshots, test_size=0.30, random_state=42
    )
    val_paths, test_paths = train_test_split(
        temp_paths, test_size=0.50, random_state=42
    )

    holdout_paths = test_paths + benchmark_shots

    def make_rows(paths):
        return [
            {
                "image_path": str(p),
                "label": "real",
                "generator": "Real_Screenshot",
            }
            for p in paths
        ]

    train_base = pd.read_csv(BASE_TRAIN_CSV)
    val_base = pd.read_csv(BASE_VAL_CSV)

    train_shot_df = pd.DataFrame(make_rows(train_paths) * OVERSAMPLE_FACTOR)
    val_shot_df = pd.DataFrame(make_rows(val_paths))
    holdout_df = pd.DataFrame(make_rows(holdout_paths))

    # Align columns with base manifests
    for col in train_base.columns:
        if col not in train_shot_df.columns:
            train_shot_df[col] = ""
            val_shot_df[col] = ""
            holdout_df[col] = ""

    train_shot_df = train_shot_df[train_base.columns]
    val_shot_df = val_shot_df[val_base.columns]
    holdout_df = holdout_df[val_base.columns]

    train_combined = pd.concat([train_base, train_shot_df], ignore_index=True)
    val_combined = pd.concat([val_base, val_shot_df], ignore_index=True)

    train_combined.to_csv(OUT_TRAIN_CSV, index=False)
    val_combined.to_csv(OUT_VAL_CSV, index=False)
    holdout_df.to_csv(OUT_HOLDOUT_CSV, index=False)

    print("SCREENSHOT SPLITS CREATED (NO LEAKAGE)")
    print(f"  Screenshots found: {len(screenshots)} (+ {len(benchmark_shots)} benchmark)")
    print(f"  Train screenshots: {len(train_paths)} (x{OVERSAMPLE_FACTOR} = {len(train_shot_df)} rows)")
    print(f"  Val screenshots:   {len(val_paths)}")
    print(f"  Holdout test:      {len(holdout_df)} (never seen in training/tuning)")
    print(f"  Total train rows:  {len(train_combined)}")
    print(f"  Total val rows:    {len(val_combined)}")


if __name__ == "__main__":
    main()
