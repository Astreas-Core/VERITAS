from pathlib import Path
import csv

DATASET_DIR = Path("dataset/image_detection/raw")
OUTPUT_FILE = Path("dataset/image_detection/manifest.csv")

folders = {
    "real": DATASET_DIR / "real",
    "ai_generated": DATASET_DIR / "ai_generated"
}

rows = []

for label, folder in folders.items():

    for image_path in sorted(folder.glob("*.jpg")):

        # Extract generator ID from filename
        generator_id = image_path.stem.split("_gen_")[-1]

        rows.append({
            "image_path": str(image_path).replace("\\", "/"),
            "label": label,
            "generator_id": generator_id
        })

with open(OUTPUT_FILE, "w", newline="", encoding="utf-8") as file:

    writer = csv.DictWriter(
        file,
        fieldnames=["image_path", "label", "generator_id"]
    )

    writer.writeheader()
    writer.writerows(rows)

print("VERITAS DATASET MANIFEST CREATED")
print("Total records:", len(rows))
print("Saved to:", OUTPUT_FILE)