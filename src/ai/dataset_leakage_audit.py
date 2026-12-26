from pathlib import Path
import hashlib
import pandas as pd
from collections import defaultdict

# ============================================================
# VERITAS EXPERIMENT 32
# DATASET LEAKAGE AND DUPLICATE IMAGE AUDIT
# ============================================================

ROOT = Path(__file__).resolve().parents[2]

DATASET_DIR = ROOT / "dataset"
MANIFEST_FILE = DATASET_DIR / "image_detection" / "manifest_full.csv"

REPORT_FILE = ROOT / "experiments" / "dataset_leakage_audit_32.txt"

OUTPUT_FILE = ROOT / "experiments" / "dataset_duplicate_images_32.csv"


print("\nVERITAS EXPERIMENT 32")
print("DATASET LEAKAGE & DUPLICATE IMAGE AUDIT")
print("=" * 75)


# ============================================================
# LOAD MANIFEST
# ============================================================

if not MANIFEST_FILE.exists():
    raise FileNotFoundError(
        f"Manifest not found: {MANIFEST_FILE}"
    )

df = pd.read_csv(MANIFEST_FILE)

required_columns = {
    "image_path",
    "label",
    "generator"
}

missing = required_columns - set(df.columns)

if missing:
    raise ValueError(f"Missing manifest columns: {missing}")

print(f"\nManifest records: {len(df):,}")


# ============================================================
# CHECK REPEATED PATHS
# ============================================================

duplicate_paths = df[
    df.duplicated(subset=["image_path"], keep=False)
]

print("\nREPEATED IMAGE PATHS")
print("-" * 75)
print(f"Repeated records: {len(duplicate_paths):,}")
print(
    f"Unique repeated paths: "
    f"{duplicate_paths['image_path'].nunique():,}"
)


# ============================================================
# RESOLVE IMAGE PATHS
# ============================================================

def resolve_path(value):

    path = Path(str(value))

    if path.is_absolute():
        return path

    return ROOT / path


df["resolved_path"] = df["image_path"].apply(resolve_path)

missing_files = df[
    ~df["resolved_path"].apply(lambda p: p.is_file())
]

print("\nFILE EXISTENCE")
print("-" * 75)
print(f"Missing image files: {len(missing_files):,}")


# ============================================================
# SHA-256 HASHING
# ============================================================

def calculate_sha256(path):

    digest = hashlib.sha256()

    with open(path, "rb") as file:

        for chunk in iter(lambda: file.read(1024 * 1024), b""):
            digest.update(chunk)

    return digest.hexdigest()


hash_groups = defaultdict(list)

valid_df = df[
    df["resolved_path"].apply(lambda p: p.is_file())
].copy()

print("\nCalculating SHA-256 hashes...")

for index, row in enumerate(valid_df.itertuples(), start=1):

    try:

        file_hash = calculate_sha256(row.resolved_path)

        hash_groups[file_hash].append({
            "image_path": row.image_path,
            "label": row.label,
            "generator": row.generator
        })

    except Exception as error:

        print(
            f"Hash error: {row.image_path} | {error}"
        )

    if index % 2000 == 0:
        print(f"Processed {index:,}/{len(valid_df):,}")


# ============================================================
# EXACT DUPLICATE GROUPS
# ============================================================

duplicate_records = []

duplicate_group_count = 0
duplicate_image_count = 0
cross_label_groups = 0
cross_generator_groups = 0

for file_hash, records in hash_groups.items():

    if len(records) <= 1:
        continue

    duplicate_group_count += 1
    duplicate_image_count += len(records)

    labels = {record["label"] for record in records}
    generators = {record["generator"] for record in records}

    if len(labels) > 1:
        cross_label_groups += 1

    if len(generators) > 1:
        cross_generator_groups += 1

    for record in records:

        duplicate_records.append({
            "sha256": file_hash,
            "image_path": record["image_path"],
            "label": record["label"],
            "generator": record["generator"],
            "group_size": len(records)
        })


duplicate_df = pd.DataFrame(duplicate_records)

duplicate_df.to_csv(
    OUTPUT_FILE,
    index=False
)


# ============================================================
# SPLIT FILE DISCOVERY
# ============================================================

print("\nDISCOVERING DATASET SPLIT FILES")
print("-" * 75)

split_candidates = []

for csv_file in DATASET_DIR.rglob("*.csv"):

    try:

        columns = set(
            pd.read_csv(csv_file, nrows=0).columns
        )

        if "image_path" in columns and "label" in columns:

            split_candidates.append(csv_file)

            print(csv_file.relative_to(ROOT))

    except Exception:
        continue


# ============================================================
# REPORT
# ============================================================

report = []

report.append("VERITAS EXPERIMENT 32")
report.append("DATASET LEAKAGE & DUPLICATE IMAGE AUDIT")
report.append("=" * 75)

report.append(f"\nManifest records: {len(df):,}")
report.append(f"Valid image files: {len(valid_df):,}")
report.append(f"Missing image files: {len(missing_files):,}")

report.append(f"\nRepeated path records: {len(duplicate_paths):,}")
report.append(
    f"Unique repeated paths: "
    f"{duplicate_paths['image_path'].nunique():,}"
)

report.append(f"\nUnique SHA-256 hashes: {len(hash_groups):,}")
report.append(f"Exact duplicate groups: {duplicate_group_count:,}")
report.append(f"Images in duplicate groups: {duplicate_image_count:,}")

report.append(
    f"Duplicate groups crossing labels: {cross_label_groups:,}"
)

report.append(
    f"Duplicate groups crossing generators: "
    f"{cross_generator_groups:,}"
)

report.append("\nDataset split CSV candidates:")

for path in split_candidates:
    report.append(str(path.relative_to(ROOT)))

report.append("\n" + "=" * 75)

report.append(
    "IMPORTANT: This audit checks exact byte-level duplicates "
    "within the available full manifest."
)

report.append(
    "It does not establish the absence of visually similar images, "
    "near-duplicates, prompt-level leakage, or duplicates involving "
    "data not represented in this manifest."
)

REPORT_FILE.write_text(
    "\n".join(report),
    encoding="utf-8"
)


# ============================================================
# SUMMARY
# ============================================================

print("\nEXACT DUPLICATE SUMMARY")
print("=" * 75)

print(f"Unique SHA-256 hashes: {len(hash_groups):,}")
print(f"Exact duplicate groups: {duplicate_group_count:,}")
print(f"Images in duplicate groups: {duplicate_image_count:,}")
print(f"Cross-label duplicate groups: {cross_label_groups:,}")
print(f"Cross-generator duplicate groups: {cross_generator_groups:,}")

print("\nEXPERIMENT 32 INITIAL AUDIT COMPLETED")

print(f"Duplicate CSV: {OUTPUT_FILE}")
print(f"Report: {REPORT_FILE}")
