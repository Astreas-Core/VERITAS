from pathlib import Path
from PIL import Image
from tqdm import tqdm

ROOT = Path("dataset/image_detection/raw_complete")

total = 0
corrupted = []

for folder in ["real", "ai_generated"]:

    images = list((ROOT / folder).glob("*.jpg"))

    print(f"\nChecking {folder}: {len(images)} images")

    for path in tqdm(images):

        try:
            with Image.open(path) as img:
                img.verify()

            total += 1

        except Exception:
            corrupted.append(str(path))

print("\n========== DATASET VERIFICATION ==========")
print("Valid images:", total)
print("Corrupted images:", len(corrupted))

if corrupted:
    print("\nFirst corrupted files:")
    for path in corrupted[:10]:
        print(path)