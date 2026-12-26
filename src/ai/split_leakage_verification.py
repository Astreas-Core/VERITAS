from pathlib import Path
import hashlib
import pandas as pd
from collections import defaultdict

ROOT = Path(__file__).resolve().parents[2]

SPLIT_DIR = ROOT / "dataset/image_detection/splits"
OUTPUT = ROOT / "experiments/split_leakage_32.csv"
REPORT = ROOT / "experiments/split_leakage_verification_32.txt"

print("\nVERITAS EXPERIMENT 32")
print("TRAIN / VALIDATION LEAKAGE VERIFICATION")
print("=" * 70)


def resolve_path(value):
    path = Path(str(value))
    return path if path.is_absolute() else ROOT / path


def sha256(path):
    digest = hashlib.sha256()

    with open(path, "rb") as file:
        for chunk in iter(lambda: file.read(1024 * 1024), b""):
            digest.update(chunk)

    return digest.hexdigest()


def load_split(name):
    file = SPLIT_DIR / f"{name}.csv"

    if not file.exists():
        raise FileNotFoundError(file)

    df = pd.read_csv(file)

    if "image_path" not in df.columns:
        raise ValueError(f"image_path missing in {file}")

    df["split"] = name
    df["resolved_path"] = df["image_path"].apply(resolve_path)

    return df


train = load_split("train")
validation = load_split("validation")

print(f"Training records: {len(train):,}")
print(f"Validation records: {len(validation):,}")

# ------------------------------------------------------------
# PATH OVERLAP
# ------------------------------------------------------------

train_paths = set(train["image_path"].astype(str))
validation_paths = set(validation["image_path"].astype(str))

path_overlap = train_paths.intersection(validation_paths)

# ------------------------------------------------------------
# HASH ALL SPLIT IMAGES
# ------------------------------------------------------------

hash_groups = defaultdict(list)

combined = pd.concat(
    [train, validation],
    ignore_index=True
)

missing_files = 0

print("\nCalculating hashes...")

for index, row in enumerate(combined.itertuples(), start=1):

    path = row.resolved_path

    if not path.is_file():
        missing_files += 1
        continue

    try:
        file_hash = sha256(path)

        hash_groups[file_hash].append({
            "image_path": row.image_path,
            "split": row.split,
            "label": getattr(row, "label", None),
            "generator": getattr(row, "generator", None)
        })

    except Exception as error:
        print(f"Hash error: {path} | {error}")

    if index % 2000 == 0:
        print(f"Processed {index:,}/{len(combined):,}")


# ------------------------------------------------------------
# DUPLICATE ANALYSIS
# ------------------------------------------------------------

duplicate_groups = []
cross_split_groups = 0
within_split_groups = 0

for file_hash, records in hash_groups.items():

    if len(records) <= 1:
        continue

    splits = {record["split"] for record in records}

    if len(splits) > 1:
        cross_split_groups += 1
    else:
        within_split_groups += 1

    for record in records:
        duplicate_groups.append({
            "sha256": file_hash,
            **record,
            "group_size": len(records),
            "cross_split": len(splits) > 1
        })


duplicates = pd.DataFrame(duplicate_groups)
duplicates.to_csv(OUTPUT, index=False)

# ------------------------------------------------------------
# RESULTS
# ------------------------------------------------------------

report = [
    "VERITAS EXPERIMENT 32",
    "TRAIN / VALIDATION LEAKAGE VERIFICATION",
    "=" * 70,
    f"Training records: {len(train):,}",
    f"Validation records: {len(validation):,}",
    f"Missing files: {missing_files:,}",
    f"Repeated paths across splits: {len(path_overlap):,}",
    f"Unique hashes: {len(hash_groups):,}",
    f"Duplicate groups within same split: {within_split_groups:,}",
    f"Duplicate groups crossing splits: {cross_split_groups:,}",
    "",
    "CROSS-SPLIT DUPLICATE DETAILS"
]

for record in duplicate_groups:
    if record["cross_split"]:
        report.append(str(record))

report += [
    "",
    "INTERPRETATION",
    "A cross-split exact duplicate indicates potential data leakage.",
    "Within-split duplicates do not directly contaminate validation,",
    "but may affect training sample diversity.",
    "This audit checks exact byte-level duplicates only.",
    "It does not establish absence of perceptual or source-level leakage."
]

REPORT.write_text("\n".join(report), encoding="utf-8")

print("\nLEAKAGE VERIFICATION RESULTS")
print("=" * 70)
print(f"Repeated paths across splits: {len(path_overlap)}")
print(f"Missing files: {missing_files}")
print(f"Duplicate groups within split: {within_split_groups}")
print(f"Duplicate groups crossing splits: {cross_split_groups}")

print("\nEXPERIMENT 32 SPLIT AUDIT COMPLETED")
print(f"CSV: {OUTPUT}")
print(f"Report: {REPORT}")
