from pathlib import Path
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[2]
SPLITS_DIR = PROJECT_ROOT / "dataset/image_detection/splits"

OUT_CSV = SPLITS_DIR / "train_portrait_hardening.csv"

HARDENING_GENERATORS = {
    "Flux_Portrait",
    "GPT_Image_1",
    "DALLE3",
    "StyleGAN_Face",
    "Real_Face",
    "Real_Screenshot",
    "Modern_AI",
    "Modern_Real",
}


def main():
    df = pd.read_csv(SPLITS_DIR / "train_v5.csv")
    focus = df[df["generator"].isin(HARDENING_GENERATORS)].copy()
    anchor = df[~df["generator"].isin(HARDENING_GENERATORS)].sample(
        n=min(4000, len(df)), random_state=42
    )
    combined = pd.concat([focus, anchor], ignore_index=True).sample(frac=1, random_state=42)
    combined.to_csv(OUT_CSV, index=False)
    print(f"Created {OUT_CSV} with {len(combined)} images:")
    print(combined["label"].value_counts().to_dict())


if __name__ == "__main__":
    main()
