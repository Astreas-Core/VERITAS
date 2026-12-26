from pathlib import Path
from collections import defaultdict
from io import BytesIO

import pandas as pd
import pyarrow.parquet as pq
import imagehash
from PIL import Image

ROOT = Path(__file__).resolve().parents[2]

SPLIT_DIR = ROOT / "dataset/image_detection/splits"
OUTPUT_DIR = ROOT / "experiments"

HF_DATA = Path(
    r"D:\VERITAS_DATA\hf_cache\datasets--TheKernel01--Tiny-GenImage"
    r"\snapshots\89c4fe9efd0ebc7ce5c7641ef57d578ccd639c69\data"
)

MAX_DISTANCE = 4

MATCH_FILE = OUTPUT_DIR / "official_validation_leakage_33.csv"
REPORT_FILE = OUTPUT_DIR / "official_validation_leakage_33.txt"

print("\nVERITAS EXPERIMENT 33")
print("OFFICIAL VALIDATION LEAKAGE AUDIT")
print("=" * 75)


# ============================================================
# BK TREE
# ============================================================

class BKTree:

    def __init__(self):
        self.root = None

    @staticmethod
    def distance(a, b):
        return (a ^ b).bit_count()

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

            for edge, child in node["children"].items():
                if (
                    distance - max_distance
                    <= edge
                    <= distance + max_distance
                ):
                    stack.append(child)

        return matches


# ============================================================
# HASH FUNCTIONS
# ============================================================

def hash_file(path):

    with Image.open(path) as image:
        return int(str(imagehash.phash(image.convert("RGB"))), 16)


def hash_bytes(data):

    with Image.open(BytesIO(data)) as image:
        return int(str(imagehash.phash(image.convert("RGB"))), 16)


# ============================================================
# LOAD TRAINING + DEVELOPMENT
# ============================================================

tree = BKTree()

for split_name in ["train", "validation"]:

    csv_path = SPLIT_DIR / f"{split_name}.csv"
    dataset = pd.read_csv(csv_path)

    print(f"\nIndexing {split_name}: {len(dataset):,} images")

    for index, row in enumerate(dataset.itertuples(), start=1):

        path = Path(str(row.image_path))

        if not path.is_absolute():
            path = ROOT / path

        if not path.is_file():
            raise FileNotFoundError(path)

        value = hash_file(path)

        tree.add(
            value,
            {
                "split": split_name,
                "image_path": row.image_path
            }
        )

        if index % 5000 == 0:
            print(f"Indexed {index:,}/{len(dataset):,}")


# ============================================================
# OFFICIAL VALIDATION SHARDS
# ============================================================

shards = sorted(HF_DATA.glob("validation-*.parquet"))

if len(shards) != 4:
    raise RuntimeError(
        f"Expected 4 validation shards, found {len(shards)}"
    )

matches = []
total_images = 0

print("\nProcessing Official Validation shards...")

for shard_number, shard_path in enumerate(shards, start=1):

    parquet = pq.ParquetFile(shard_path)

    print(
        f"\nShard {shard_number}/4: "
        f"{parquet.metadata.num_rows:,} records"
    )

    processed = 0

    for batch in parquet.iter_batches(batch_size=32):

        records = batch.to_pylist()

        for record in records:

            image_record = record["image"]

            image_data = image_record["bytes"]
            image_path = image_record["path"]

            value = hash_bytes(image_data)

            nearby = tree.search(value, MAX_DISTANCE)

            for distance, reference in nearby:

                matches.append({
                    "official_image": image_path,
                    "reference_image": reference["image_path"],
                    "reference_split": reference["split"],
                    "hamming_distance": distance,
                    "similarity_percent": (
                        1 - distance / 64
                    ) * 100,
                    "official_label": record["label"],
                    "official_generator": record["generator"]
                })

            processed += 1
            total_images += 1

            if total_images % 1000 == 0:
                print(
                    f"Processed {total_images:,}/7,000 "
                    "Official images"
                )


# ============================================================
# SAVE RESULTS
# ============================================================

matches_df = pd.DataFrame(matches)

if not matches_df.empty:
    matches_df = matches_df.sort_values(
        ["hamming_distance", "official_image"]
    )

matches_df.to_csv(MATCH_FILE, index=False)

distance_counts = {}

if not matches_df.empty:
    distance_counts = (
        matches_df["hamming_distance"]
        .value_counts()
        .to_dict()
    )

train_matches = 0
dev_matches = 0

if not matches_df.empty:
    train_matches = (
        matches_df["reference_split"] == "train"
    ).sum()

    dev_matches = (
        matches_df["reference_split"] == "validation"
    ).sum()


# ============================================================
# REPORT
# ============================================================

report = [
    "VERITAS EXPERIMENT 33",
    "OFFICIAL VALIDATION LEAKAGE AUDIT",
    "=" * 75,
    "",
    "Training images: 22,400",
    "Development images: 5,600",
    f"Official images processed: {total_images:,}",
    f"Maximum Hamming distance: {MAX_DISTANCE}",
    "",
    f"Potential matches: {len(matches_df):,}",
    f"Matches against Training: {train_matches}",
    f"Matches against Development: {dev_matches}",
    "",
    "MATCHES BY HAMMING DISTANCE"
]

for distance in range(MAX_DISTANCE + 1):
    report.append(
        f"Distance {distance}: "
        f"{distance_counts.get(distance, 0)}"
    )

report.extend([
    "",
    "LIMITATIONS",
    "Perceptual matches are candidates for inspection, not proof.",
    "This audit does not establish prompt-level or source-level independence.",
    "It does not compare duplicates within the Official dataset itself."
])

REPORT_FILE.write_text("\n".join(report), encoding="utf-8")


# ============================================================
# SUMMARY
# ============================================================

print("\nOFFICIAL VALIDATION AUDIT SUMMARY")
print("=" * 75)

print(f"Official images processed: {total_images:,}")
print(f"Potential matches: {len(matches_df):,}")
print(f"Matches against Training: {train_matches}")
print(f"Matches against Development: {dev_matches}")

for distance in range(MAX_DISTANCE + 1):
    print(
        f"Distance {distance}: "
        f"{distance_counts.get(distance, 0)}"
    )

print("\nEXPERIMENT 33 COMPLETED")
print(f"Matches: {MATCH_FILE}")
print(f"Report: {REPORT_FILE}")
