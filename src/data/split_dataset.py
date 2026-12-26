import pandas as pd
from pathlib import Path

MANIFEST = "dataset/image_detection/manifest_full.csv"

OUTPUT_DIR = Path("dataset/image_detection/splits")
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

df = pd.read_csv(MANIFEST)

# Reproducible 80:20 split within each generator
train_parts = []
val_parts = []

for generator, group in df.groupby("generator"):

    group = group.sample(frac=1, random_state=42)

    split_index = int(len(group) * 0.8)

    train_parts.append(group.iloc[:split_index])
    val_parts.append(group.iloc[split_index:])

train_df = pd.concat(train_parts).sample(
    frac=1, random_state=42
)

val_df = pd.concat(val_parts).sample(
    frac=1, random_state=42
)

train_df.to_csv(OUTPUT_DIR / "train.csv", index=False)
val_df.to_csv(OUTPUT_DIR / "validation.csv", index=False)

print("VERITAS DATASET SPLIT")
print("---------------------")

print("Training images:", len(train_df))
print("Validation images:", len(val_df))

print("\nTraining distribution:")
print(train_df["label"].value_counts())

print("\nValidation distribution:")
print(val_df["label"].value_counts())

print("\nGenerator distribution:")
print(pd.crosstab(val_df["generator"], val_df["label"]))

print("\nSplit files saved successfully!")