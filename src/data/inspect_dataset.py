from pathlib import Path
from collections import Counter
from PIL import Image
import hashlib

DATASET_DIR = Path("dataset/image_detection/raw")

folders = {
    "REAL": DATASET_DIR / "real",
    "AI_GENERATED": DATASET_DIR / "ai_generated"
}

total = 0
corrupted = []
dimensions = Counter()
hashes = {}
duplicates = []

for label, folder in folders.items():

    files = list(folder.glob("*.jpg"))
    print(f"\nChecking {label}: {len(files)} images")

    for file in files:
        total += 1

        try:
            with Image.open(file) as image:
                image.verify()

            with Image.open(file) as image:
                dimensions[image.size] += 1

            file_hash = hashlib.sha256(file.read_bytes()).hexdigest()

            if file_hash in hashes:
                duplicates.append((str(file), hashes[file_hash]))
            else:
                hashes[file_hash] = str(file)

        except Exception as error:
            corrupted.append((str(file), str(error)))

print("\n========== VERITAS DATASET REPORT ==========")
print("Total images:", total)

print("\nImage dimensions:")
for size, count in dimensions.most_common():
    print(f"{size}: {count}")

print("\nCorrupted images:", len(corrupted))
print("Exact duplicates:", len(duplicates))

if corrupted:
    print("\nCorrupted files:")
    for file, error in corrupted:
        print(file, error)

if duplicates:
    print("\nDuplicate files:")
    for duplicate, original in duplicates:
        print(duplicate, "==", original)

print("\n========== INSPECTION COMPLETE ==========")