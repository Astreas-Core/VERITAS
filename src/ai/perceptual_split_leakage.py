from pathlib import Path
from collections import defaultdict

import pandas as pd
import imagehash
from PIL import Image

# ============================================================
# VERITAS EXPERIMENT 32B
# PERCEPTUAL DUPLICATE / SPLIT LEAKAGE AUDIT
# ============================================================

ROOT = Path(__file__).resolve().parents[2]

SPLIT_DIR = ROOT / "dataset/image_detection/splits"

OUTPUT_FILE = ROOT / "experiments/perceptual_split_matches_32b.csv"
REPORT_FILE = ROOT / "experiments/perceptual_split_audit_32b.txt"

MAX_DISTANCE = 4

print("\nVERITAS EXPERIMENT 32B")
print("PERCEPTUAL SPLIT LEAKAGE AUDIT")
print("=" * 75)


# ============================================================
# LOAD DATASETS
# ============================================================

def resolve_path(value):
    path = Path(str(value))
    return path if path.is_absolute() else ROOT / path


train = pd.read_csv(SPLIT_DIR / "train.csv")
validation = pd.read_csv(SPLIT_DIR / "validation.csv")

train["resolved_path"] = train["image_path"].apply(resolve_path)
validation["resolved_path"] = validation["image_path"].apply(resolve_path)

print(f"Training images: {len(train):,}")
print(f"Development images: {len(validation):,}")


# ============================================================
# PERCEPTUAL HASHING
# ============================================================

def calculate_phash(path):

    with Image.open(path) as image:
        image = image.convert("RGB")
        return imagehash.phash(image)


def calculate_hashes(dataset, name):

    hashes = []

    print(f"\nCalculating {name} perceptual hashes...")

    for index, row in enumerate(dataset.itertuples(), start=1):

        path = row.resolved_path

        if not path.is_file():
            raise FileNotFoundError(path)

        try:
            value = calculate_phash(path)

            hashes.append({
                "image_path": row.image_path,
                "hash": int(str(value), 16)
            })

        except Exception as error:
            print(f"Hash error: {path} | {error}")
            raise

        if index % 2000 == 0:
            print(f"Processed {index:,}/{len(dataset):,}")

    return hashes


train_hashes = calculate_hashes(train, "Training")
validation_hashes = calculate_hashes(validation, "Development")


# ============================================================
# BK-TREE FOR EFFICIENT HAMMING DISTANCE SEARCH
# ============================================================

class BKTree:

    def __init__(self):
        self.root = None

    @staticmethod
    def distance(first, second):
        return (first ^ second).bit_count()

    def add(self, value, item):

        if self.root is None:
            self.root = {
                "value": value,
                "items": [item],
                "children": {}
            }
            return

        node = self.root

        while True:

            distance = self.distance(value, node["value"])

            if distance == 0:
                node["items"].append(item)
                return

            if distance not in node["children"]:

                node["children"][distance] = {
                    "value": value,
                    "items": [item],
                    "children": {}
                }
                return

            node = node["children"][distance]

    def search(self, value, max_distance):

        matches = []

        if self.root is None:
            return matches

        stack = [self.root]

        while stack:

            node = stack.pop()

            distance = self.distance(value, node["value"])

            if distance <= max_distance:

                for item in node["items"]:
                    matches.append((distance, item))

            lower = distance - max_distance
            upper = distance + max_distance

            for edge, child in node["children"].items():

                if lower <= edge <= upper:
                    stack.append(child)

        return matches


# ============================================================
# BUILD TRAINING HASH INDEX
# ============================================================

print("\nBuilding Training BK-tree...")

tree = BKTree()

for index, item in enumerate(train_hashes, start=1):

    tree.add(item["hash"], item)

    if index % 5000 == 0:
        print(f"Indexed {index:,}/{len(train_hashes):,}")


# ============================================================
# SEARCH DEVELOPMENT AGAINST TRAINING
# ============================================================

print("\nSearching for cross-split perceptual matches...")
print(f"Maximum Hamming distance: {MAX_DISTANCE}")

matches = []

for index, dev_item in enumerate(validation_hashes, start=1):

    nearby = tree.search(
        dev_item["hash"],
        MAX_DISTANCE
    )

    for distance, train_item in nearby:

        matches.append({
            "train_image": train_item["image_path"],
            "development_image": dev_item["image_path"],
            "hamming_distance": distance,
            "similarity_percent": (
                1 - distance / 64
            ) * 100
        })

    if index % 1000 == 0:
        print(f"Searched {index:,}/{len(validation_hashes):,}")

matches_df = pd.DataFrame(matches)

if not matches_df.empty:
    matches_df = matches_df.sort_values(
        "hamming_distance"
    )

matches_df.to_csv(OUTPUT_FILE, index=False)


# ============================================================
# DISTANCE DISTRIBUTION
# ============================================================

if matches_df.empty:

    distance_counts = {}

else:

    distance_counts = (
        matches_df["hamming_distance"]
        .value_counts()
        .sort_index()
        .to_dict()
    )


# ============================================================
# REPORT
# ============================================================

report = []

report.append("VERITAS EXPERIMENT 32B")
report.append("PERCEPTUAL SPLIT LEAKAGE AUDIT")
report.append("=" * 75)

report.append(f"\nTraining images: {len(train_hashes):,}")
report.append(f"Development images: {len(validation_hashes):,}")
report.append(f"Maximum Hamming distance: {MAX_DISTANCE}")

report.append(
    f"\nPotential cross-split matches: {len(matches_df):,}"
)

report.append("\nMATCHES BY HAMMING DISTANCE")

for distance in range(MAX_DISTANCE + 1):
    report.append(
        f"Distance {distance}: {distance_counts.get(distance, 0)}"
    )

report.append("\nIMPORTANT LIMITATIONS")

report.append(
    "Perceptual matches are candidates for manual review, "
    "not proof of dataset leakage."
)

report.append(
    "A low Hamming distance can occur between genuinely different "
    "images with similar visual composition."
)

report.append(
    "This audit compares Training and Development only. "
    "Official validation still requires a separate audit."
)

REPORT_FILE.write_text(
    "\n".join(report),
    encoding="utf-8"
)


# ============================================================
# SUMMARY
# ============================================================

print("\nPERCEPTUAL AUDIT SUMMARY")
print("=" * 75)

print(f"Potential cross-split matches: {len(matches_df):,}")

for distance in range(MAX_DISTANCE + 1):
    print(
        f"Distance {distance}: "
        f"{distance_counts.get(distance, 0)}"
    )

print("\nEXPERIMENT 32B COMPLETED")
print(f"Matches: {OUTPUT_FILE}")
print(f"Report: {REPORT_FILE}")
