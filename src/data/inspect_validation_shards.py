import pyarrow.parquet as pq
from huggingface_hub import hf_hub_download

REPO_ID = "TheKernel01/Tiny-GenImage"
CACHE_DIR = "D:/VERITAS_DATA/hf_cache"

total = 0

for i in range(4):
    filename = f"data/validation-{i:05d}-of-00004.parquet"

    path = hf_hub_download(
        repo_id=REPO_ID,
        filename=filename,
        repo_type="dataset",
        cache_dir=CACHE_DIR
    )

    table = pq.read_table(path, columns=["label", "generator"])
    df = table.to_pandas()

    print(f"\nVALIDATION SHARD {i + 1}")
    print("Images:", len(df))
    print(df.value_counts(["label", "generator"]).sort_index())

    total += len(df)

print("\nTOTAL VALIDATION IMAGES:", total)
print("\nVALIDATION INSPECTION COMPLETE")