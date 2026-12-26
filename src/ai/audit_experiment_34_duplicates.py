import hashlib
import pandas as pd
from pathlib import Path
from collections import defaultdict

ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = ROOT / "dataset/image_detection/experiment_34"
OUTPUT_DIR = ROOT / "experiments/experiment_34"

SPLITS = {
    "Training": DATA_DIR / "train.csv",
    "Development": DATA_DIR / "development.csv",
    "Unseen Test": DATA_DIR / "unseen_test.csv"
}


def calculate_sha256(file_path):
    sha256 = hashlib.sha256()

    with open(file_path, "rb") as file:
        for chunk in iter(lambda: file.read(1024 * 1024), b""):
            sha256.update(chunk)

    return sha256.hexdigest()


def main():
    print("\nVERITAS EXPERIMENT 34")
    print("EXACT DUPLICATE AND DATA LEAKAGE AUDIT")
    print("=" * 65)

    hash_records = []
    total = sum(len(pd.read_csv(path)) for path in SPLITS.values())
    processed = 0

    for split_name, csv_path in SPLITS.items():
        df = pd.read_csv(csv_path)

        print(f"\nProcessing {split_name}: {len(df)} images")

        for _, row in df.iterrows():
            image_path = ROOT / row["image_path"]
            image_hash = calculate_sha256(image_path)

            hash_records.append({
                "split": split_name,
                "image_path": row["image_path"],
                "label": row["label"],
                "generator": row["generator"],
                "sha256": image_hash
            })

            processed += 1

            if processed % 2000 == 0:
                print(f"Processed: {processed}/{total}")

    results = pd.DataFrame(hash_records)

    groups = results.groupby("sha256")

    duplicate_records = []

    for image_hash, group in groups:
        if len(group) > 1:
            for _, row in group.iterrows():
                duplicate_records.append({
                    "sha256": image_hash,
                    "split": row["split"],
                    "image_path": row["image_path"],
                    "label": row["label"],
                    "generator": row["generator"],
                    "group_size": len(group)
                })

    duplicates = pd.DataFrame(duplicate_records)

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    duplicate_path = OUTPUT_DIR / "exact_duplicates.csv"
    duplicates.to_csv(duplicate_path, index=False)

    print("\n" + "=" * 65)
    print("AUDIT RESULTS")
    print("=" * 65)

    print("Total images audited:", len(results))
    print("Unique SHA-256 hashes:", results["sha256"].nunique())
    print("Duplicate groups:", len(duplicates) and duplicates["sha256"].nunique() or 0)

    if len(duplicates) > 0:
        print("\nDUPLICATE GROUPS")
        print("-" * 65)

        for image_hash, group in duplicates.groupby("sha256"):
            print("\nHash:", image_hash)
            print("Copies:", len(group))

            for _, row in group.iterrows():
                print(f"  {row['split']} | {row['label']} | "
                      f"{row['generator']} | {row['image_path']}")

    else:
        print("\nNo exact duplicates found.")

    cross_split_groups = 0

    if len(duplicates) > 0:
        for _, group in duplicates.groupby("sha256"):
            if group["split"].nunique() > 1:
                cross_split_groups += 1

    print("\nCross-split duplicate groups:", cross_split_groups)

    print("\nDuplicate report saved to:")
    print(duplicate_path)

    print("\nEXPERIMENT 34 DUPLICATE AUDIT COMPLETED!")


if __name__ == "__main__":
    main()