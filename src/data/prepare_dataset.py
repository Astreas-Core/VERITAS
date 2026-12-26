from pathlib import Path
import pyarrow.parquet as pq
from PIL import Image
from io import BytesIO

# Paths
PARQUET_PATH = Path(
    r"D:\VERITAS_DATA\hf_cache\datasets--TheKernel01--Tiny-GenImage"
    r"\snapshots\89c4fe9efd0ebc7ce5c7641ef57d578ccd639c69"
    r"\data\train-00000-of-00014.parquet"
)

OUTPUT_DIR = Path("dataset/image_detection/raw")

# Create output folders
REAL_DIR = OUTPUT_DIR / "real"
AI_DIR = OUTPUT_DIR / "ai_generated"

REAL_DIR.mkdir(parents=True, exist_ok=True)
AI_DIR.mkdir(parents=True, exist_ok=True)

# Read dataset
table = pq.read_table(PARQUET_PATH)

real_count = 0
ai_count = 0

print("Starting VERITAS dataset extraction...")

for index, row in enumerate(table.to_pylist()):

    image_data = row["image"]["bytes"]
    label = row["label"]
    generator = row["generator"]

    try:
        image = Image.open(BytesIO(image_data)).convert("RGB")

        if label == 0:
            output_dir = REAL_DIR
            real_count += 1
        else:
            output_dir = AI_DIR
            ai_count += 1

        filename = f"image_{index:05d}_gen_{generator}.jpg"

        image.save(output_dir / filename, quality=95)

    except Exception as error:
        print(f"Skipped image {index}: {error}")

print("\nEXTRACTION COMPLETE")
print("Real images:", real_count)
print("AI-generated images:", ai_count)
print("Total:", real_count + ai_count)