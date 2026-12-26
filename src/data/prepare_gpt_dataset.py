import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT_ROOT))

import pandas as pd
from datasets import load_dataset
from sklearn.model_selection import train_test_split
from tqdm import tqdm

OUT_IMG_DIR = PROJECT_ROOT / "dataset/gpt_dalle_ai"
SPLITS_DIR = PROJECT_ROOT / "dataset/image_detection/splits"

BASE_TRAIN = SPLITS_DIR / "train_v4.csv"
BASE_VAL = SPLITS_DIR / "validation_v4.csv"

OUT_TRAIN = SPLITS_DIR / "train_v5.csv"
OUT_VAL = SPLITS_DIR / "validation_v5.csv"
OUT_HOLDOUT = SPLITS_DIR / "gpt_holdout_test.csv"


def save_pil(img, path: Path):
    if not path.exists():
        img.convert("RGB").save(path, format="JPEG", quality=95)


def stream_image_only(dataset_name: str, limit: int, folder: str, gen_name: str):
    ds = load_dataset(dataset_name, split="train", streaming=True)
    rows = []
    for idx, item in enumerate(tqdm(ds, total=limit, desc=gen_name)):
        if idx >= limit:
            break
        out_path = OUT_IMG_DIR / folder / f"{gen_name.lower()}_{idx:05d}.jpg"
        save_pil(item["image"], out_path)
        rows.append({
            "image_path": str(out_path),
            "label": "ai_generated",
            "generator": gen_name,
        })
    df = pd.DataFrame(rows)
    tr, tmp = train_test_split(df, test_size=0.20, random_state=42)
    va, te = train_test_split(tmp, test_size=0.50, random_state=42)
    return tr, va, te


def main():
    (OUT_IMG_DIR / "gpt_image_1").mkdir(parents=True, exist_ok=True)
    (OUT_IMG_DIR / "dalle3").mkdir(parents=True, exist_ok=True)
    (OUT_IMG_DIR / "real_extra").mkdir(parents=True, exist_ok=True)

    gpt_tr, gpt_va, gpt_te = stream_image_only(
        "Tungtom2004/Output_dataset_gptImage1", 1000, "gpt_image_1", "GPT_Image_1"
    )
    dalle_tr, dalle_va, dalle_te = stream_image_only(
        "ehristoforu/dalle-3-images", 1000, "dalle3", "DALLE3"
    )

    # Add 1,500 additional Real faces (offset past first 2,000) to balance
    ds_real = load_dataset("TheKernel01/140k-Real-and-Fake-Faces", split="train", streaming=True)
    real_rows = []
    seen_real = 0
    pbar = tqdm(total=1500, desc="Extra Real_Face")
    for item in ds_real:
        if int(item["label"]) == 0:
            seen_real += 1
            if seen_real <= 2000:
                continue
            idx = len(real_rows)
            p = OUT_IMG_DIR / "real_extra" / f"extra_real_{idx:05d}.jpg"
            save_pil(item["image"], p)
            real_rows.append({"image_path": str(p), "label": "real", "generator": "Real_Face"})
            pbar.update(1)
            if len(real_rows) >= 1500:
                break
    pbar.close()

    real_df = pd.DataFrame(real_rows)
    real_tr, real_tmp = train_test_split(real_df, test_size=0.20, random_state=42)
    real_va, real_te = train_test_split(real_tmp, test_size=0.50, random_state=42)

    tr_new = pd.concat([gpt_tr, dalle_tr, real_tr], ignore_index=True)
    va_new = pd.concat([gpt_va, dalle_va, real_va], ignore_index=True)
    te_new = pd.concat([gpt_te, dalle_te, real_te], ignore_index=True)

    base_train = pd.read_csv(BASE_TRAIN)
    base_val = pd.read_csv(BASE_VAL)

    for col in base_train.columns:
        if col not in tr_new.columns:
            tr_new = tr_new.assign(**{col: ""})
            va_new = va_new.assign(**{col: ""})
            te_new = te_new.assign(**{col: ""})

    tr_new = tr_new[base_train.columns]
    va_new = va_new[base_val.columns]
    te_new = te_new[base_val.columns]

    train_v5 = pd.concat([base_train, tr_new], ignore_index=True)
    val_v5 = pd.concat([base_val, va_new], ignore_index=True)

    train_v5.to_csv(OUT_TRAIN, index=False)
    val_v5.to_csv(OUT_VAL, index=False)
    te_new.to_csv(OUT_HOLDOUT, index=False)

    print("\nGPT + DALLE3 v5 DATASET COMPLETE")
    print(f"  New Train:   {len(tr_new)} ({tr_new['generator'].value_counts().to_dict()})")
    print(f"  New Val:     {len(va_new)} ({va_new['generator'].value_counts().to_dict()})")
    print(f"  GPT Holdout: {len(te_new)} ({te_new['generator'].value_counts().to_dict()})")
    print(f"  Total train_v5: {len(train_v5)}")
    print(f"  Total val_v5:   {len(val_v5)}")


if __name__ == "__main__":
    main()
