from pathlib import Path
from io import BytesIO
import hashlib

import pandas as pd
import pyarrow.parquet as pq
from PIL import Image, ImageDraw

ROOT = Path(__file__).resolve().parents[2]

CSV_PATH = ROOT / "experiments/official_validation_leakage_33.csv"

HF_DATA = Path(
    r"D:\VERITAS_DATA\hf_cache\datasets--TheKernel01--Tiny-GenImage"
    r"\snapshots\89c4fe9efd0ebc7ce5c7641ef57d578ccd639c69\data"
)

OUTPUT_DIR = ROOT / "experiments/official_duplicate_inspection_33"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

matches = pd.read_csv(CSV_PATH)

def sha256(data):
    return hashlib.sha256(data).hexdigest()

def get_dimensions(data):
    with Image.open(BytesIO(data)) as img:
        return img.size

def find_official_image(target):
    for shard in sorted(HF_DATA.glob("validation-*.parquet")):
        parquet = pq.ParquetFile(shard)

        for batch in parquet.iter_batches(batch_size=32):
            for record in batch.to_pylist():
                image = record["image"]

                if image["path"] == target:
                    return image["bytes"]

    raise FileNotFoundError(target)

results = []
visual_pairs = []

for index, row in matches.iterrows():

    official_bytes = find_official_image(row["official_image"])

    train_path = ROOT / row["reference_image"]
    train_bytes = train_path.read_bytes()

    official_hash = sha256(official_bytes)
    train_hash = sha256(train_bytes)

    official_dimensions = get_dimensions(official_bytes)
    train_dimensions = get_dimensions(train_bytes)

    exact_match = official_hash == train_hash

    official_output = OUTPUT_DIR / f"pair_{index + 1}_official.png"
    train_output = OUTPUT_DIR / f"pair_{index + 1}_training.png"

    with Image.open(BytesIO(official_bytes)) as img:
        img.convert("RGB").save(official_output)

    with Image.open(train_path) as img:
        img.convert("RGB").save(train_output)

    results.append({
        "official_image": row["official_image"],
        "training_image": row["reference_image"],
        "official_sha256": official_hash,
        "training_sha256": train_hash,
        "exact_file_match": exact_match,
        "official_dimensions": str(official_dimensions),
        "training_dimensions": str(train_dimensions),
        "official_label": row["official_label"],
    })

    visual_pairs.append((official_output, train_output))

    print(f"\nPAIR {index + 1}")
    print("Official SHA256:", official_hash)
    print("Training SHA256:", train_hash)
    print("Exact file match:", exact_match)
    print("Official dimensions:", official_dimensions)
    print("Training dimensions:", train_dimensions)

# Create contact sheet
width = 1100
height = 360

sheet = Image.new(
    "RGB",
    (width, height * len(visual_pairs)),
    "white"
)

draw = ImageDraw.Draw(sheet)

for index, (official_path, train_path) in enumerate(visual_pairs):

    y = index * height

    draw.text((10, y + 5), f"PAIR {index + 1} - OFFICIAL", fill="black")
    draw.text((560, y + 5), f"PAIR {index + 1} - TRAINING", fill="black")

    for path, position in [
        (official_path, (10, y + 30)),
        (train_path, (560, y + 30))
    ]:
        with Image.open(path) as img:
            img.thumbnail((500, 300))
            sheet.paste(img, position)

contact_path = OUTPUT_DIR / "official_duplicate_contact_sheet.png"
sheet.save(contact_path)

pd.DataFrame(results).to_csv(
    OUTPUT_DIR / "exact_duplicate_verification.csv",
    index=False
)

print("\nEXPERIMENT 33B COMPLETED")
print("Results:", OUTPUT_DIR / "exact_duplicate_verification.csv")
print("Contact sheet:", contact_path)