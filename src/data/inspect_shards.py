from huggingface_hub import hf_hub_download
import pyarrow.parquet as pq
from collections import Counter

REPO = "TheKernel01/Tiny-GenImage"

GENERATORS = {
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

overall = Counter()

print("VERITAS: TRAINING SHARD INSPECTION")
print("=" * 45)

for i in range(14):

    filename = f"data/train-{i:05d}-of-00014.parquet"

    print(f"\nInspecting shard {i + 1}/14...")

    path = hf_hub_download(
        repo_id=REPO,
        filename=filename,
        repo_type="dataset",
        cache_dir="D:/VERITAS_DATA/hf_cache"
    )

    table = pq.read_table(
        path,
        columns=["label", "generator"]
    )

    counts = Counter(
        zip(table["label"].to_pylist(),
            table["generator"].to_pylist())
    )

    overall.update(counts)

    print("Images:", table.num_rows)

    for (label, generator), count in sorted(counts.items()):
        print(
            f"{GENERATORS[generator]:12} "
            f"{'REAL' if label == 0 else 'AI':5} "
            f"{count}"
        )

print("\n" + "=" * 45)
print("OVERALL TRAINING DISTRIBUTION")

for (label, generator), count in sorted(overall.items()):
    print(
        f"{GENERATORS[generator]:12} "
        f"{'REAL' if label == 0 else 'AI':5} "
        f"{count}"
    )

print("\nTotal images:", sum(overall.values()))
print("SD14 images:", overall[(1, 5)])
print("INSPECTION COMPLETE")