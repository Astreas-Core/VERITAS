import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT_ROOT))

import pandas as pd
from datasets import load_dataset
from sklearn.model_selection import train_test_split
from tqdm import tqdm

OUT_IMG_DIR = PROJECT_ROOT / "dataset/portrait_ai_vs_real"
SPLITS_DIR = PROJECT_ROOT / "dataset/image_detection/splits"

BASE_TRAIN = SPLITS_DIR / "train_v3.csv"
BASE_VAL = SPLITS_DIR / "validation_v3.csv"

OUT_TRAIN = SPLITS_DIR / "train_v4.csv"
OUT_VAL = SPLITS_DIR / "validation_v4.csv"
OUT_HOLDOUT = SPLITS_DIR / "portrait_holdout_test.csv"


def save_pil(img, path: Path):
    if not path.exists():
        img.convert("RGB").save(path, format="JPEG", quality=95)


def main():
    (OUT_IMG_DIR / "ai_generated").mkdir(parents=True, exist_ok=True)
    (OUT_IMG_DIR / "real").mkdir(parents=True, exist_ok=True)

    # 1. Stream 1,500 Flux.1-dev human portraits
    print("Streaming 1,500 Flux.1-dev human portraits...")
    flux_ds = load_dataset("gaunernst/flux-dev-portrait", split="train", streaming=True)
    flux_rows = []
    for idx, item in enumerate(tqdm(flux_ds, total=1500, desc="Flux Portraits")):
        if idx >= 1500:
            break
        out_path = OUT_IMG_DIR / "ai_generated" / f"flux_{idx:05d}.jpg"
        save_pil(item["webp"], out_path)
        flux_rows.append({
            "image_path": str(out_path),
            "label": "ai_generated",
            "generator": "Flux_Portrait",
        })

    flux_df = pd.DataFrame(flux_rows)
    flux_tr, flux_tmp = train_test_split(flux_df, test_size=0.20, random_state=42)
    flux_va, flux_te = train_test_split(flux_tmp, test_size=0.50, random_state=42)

    # 2. Stream Real & StyleGAN faces from TheKernel01/140k-Real-and-Fake-Faces
    def stream_faces(split_name: str, target_real: int, target_fake: int, prefix: str):
        ds = load_dataset("TheKernel01/140k-Real-and-Fake-Faces", split=split_name, streaming=True)
        rows = []
        c_real = c_fake = 0
        pbar = tqdm(total=target_real + target_fake, desc=f"140k Faces ({split_name})")
        for idx, item in enumerate(ds):
            lbl = int(item["label"])  # 0=real, 1=fake
            if lbl == 0 and c_real < target_real:
                p = OUT_IMG_DIR / "real" / f"{prefix}_real_{c_real:05d}.jpg"
                save_pil(item["image"], p)
                rows.append({"image_path": str(p), "label": "real", "generator": "Real_Face"})
                c_real += 1
                pbar.update(1)
            elif lbl == 1 and c_fake < target_fake:
                p = OUT_IMG_DIR / "ai_generated" / f"{prefix}_sgan_{c_fake:05d}.jpg"
                save_pil(item["image"], p)
                rows.append({"image_path": str(p), "label": "ai_generated", "generator": "StyleGAN_Face"})
                c_fake += 1
                pbar.update(1)
            if c_real >= target_real and c_fake >= target_fake:
                break
        pbar.close()
        return pd.DataFrame(rows)

    faces_tr = stream_faces("train", 2000, 1200, "tr")
    faces_va = stream_faces("validation", 250, 150, "va")
    faces_te = stream_faces("test", 250, 150, "te")

    portrait_tr = pd.concat([flux_tr, faces_tr], ignore_index=True)
    portrait_va = pd.concat([flux_va, faces_va], ignore_index=True)
    portrait_te = pd.concat([flux_te, faces_te], ignore_index=True)

    base_train = pd.read_csv(BASE_TRAIN)
    base_val = pd.read_csv(BASE_VAL)

    for col in base_train.columns:
        if col not in portrait_tr.columns:
            portrait_tr = portrait_tr.assign(**{col: ""})
            portrait_va = portrait_va.assign(**{col: ""})
            portrait_te = portrait_te.assign(**{col: ""})

    portrait_tr = portrait_tr[base_train.columns]
    portrait_va = portrait_va[base_val.columns]
    portrait_te = portrait_te[base_val.columns]

    train_v4 = pd.concat([base_train, portrait_tr], ignore_index=True)
    val_v4 = pd.concat([base_val, portrait_va], ignore_index=True)

    train_v4.to_csv(OUT_TRAIN, index=False)
    val_v4.to_csv(OUT_VAL, index=False)
    portrait_te.to_csv(OUT_HOLDOUT, index=False)

    print("\nPORTRAIT v4 DATASET COMPLETE")
    print(f"  Portrait Train:   {len(portrait_tr)} ({portrait_tr['generator'].value_counts().to_dict()})")
    print(f"  Portrait Val:     {len(portrait_va)} ({portrait_va['generator'].value_counts().to_dict()})")
    print(f"  Portrait Holdout: {len(portrait_te)} ({portrait_te['generator'].value_counts().to_dict()})")
    print(f"  Total train_v4:   {len(train_v4)}")
    print(f"  Total val_v4:     {len(val_v4)}")


if __name__ == "__main__":
    main()
