from pathlib import Path
from io import BytesIO
import csv

import pyarrow.parquet as pq
from huggingface_hub import hf_hub_download
from PIL import Image
from tqdm import tqdm


REPO_ID = "TheKernel01/Tiny-GenImage"
CACHE_DIR = "D:/VERITAS_DATA/hf_cache"

OUTPUT_DIR = Path("dataset/image_detection/raw_complete")

GENERATOR_NAMES = {
    0: "Real",
    1: "ADM",
    2: "BigGAN",
    3: "GLIDE",
    4: "Midjourney",
    5: "SD14",
    6: "SD15",
    7: "VQDM",
    8: "Wukong"
}

manifest = []
errors = 0

for shard in range(14):

    filename = f"data/train-{shard:05d}-of-00014.parquet"

    print(f"\nProcessing shard {shard + 1}/14")

    parquet_path = hf_hub_download(
        repo_id=REPO_ID,
        filename=filename,
        repo_type="dataset",
        cache_dir=CACHE_DIR
    )

    parquet_file = pq.ParquetFile(parquet_path)

    for batch in tqdm(
        parquet_file.iter_batches(
            batch_size=64,
            columns=["image", "label", "generator"]
        )
    ):

        for row_number, row in enumerate(batch.to_pylist()):

            try:
                image_data = row["image"]["bytes"]

                if not image_data:
                    errors += 1
                    continue

                label_id = row["label"]
                generator_id = row["generator"]

                label = "real" if label_id == 0 else "ai_generated"

                output_folder = OUTPUT_DIR / label
                output_folder.mkdir(parents=True, exist_ok=True)

                image_name = (
                    f"train_s{shard:02d}_"
                    f"{len(manifest):06d}_"
                    f"gen_{generator_id}.jpg"
                )

                image_path = output_folder / image_name

                with Image.open(BytesIO(image_data)) as img:
                    img.convert("RGB").save(
                        image_path,
                        "JPEG",
                        quality=95
                    )

                manifest.append({
                    "image_path": str(image_path),
                    "label": label,
                    "generator_id": generator_id,
                    "generator": GENERATOR_NAMES[generator_id],
                    "source_shard": shard,
                })

            except Exception as error:
                errors += 1
                print("Image extraction error:", error)


manifest_path = Path("dataset/image_detection/manifest_full.csv")
manifest_path.parent.mkdir(parents=True, exist_ok=True)

with open(manifest_path, "w", newline="", encoding="utf-8") as file:

    writer = csv.DictWriter(
        file,
        fieldnames=[
            "image_path",
            "label",
            "generator_id",
            "generator",
            "source_shard"
        ]
    )

    writer.writeheader()
    writer.writerows(manifest)


print("\n========== EXTRACTION COMPLETE ==========")
print("Extracted images:", len(manifest))
print("Extraction errors:", errors)
print("Manifest:", manifest_path)