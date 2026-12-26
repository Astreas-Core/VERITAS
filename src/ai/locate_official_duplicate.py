from pathlib import Path
import pyarrow.parquet as pq

DATA = Path(
    r"D:\VERITAS_DATA\hf_cache\datasets--TheKernel01--Tiny-GenImage"
    r"\snapshots\89c4fe9efd0ebc7ce5c7641ef57d578ccd639c69\data"
)

TARGET = "ILSVRC2012_val_00000200.JPEG"

global_index = 0

for shard in sorted(DATA.glob("validation-*.parquet")):

    parquet = pq.ParquetFile(shard)

    for batch in parquet.iter_batches(batch_size=128):

        records = batch.to_pylist()

        for record in records:

            path = record["image"]["path"]

            if path == TARGET:
                print("\nDUPLICATE FOUND")
                print("Shard:", shard.name)
                print("Shard row:", global_index)
                print("Global validation index:", global_index)
                print("Label:", record["label"])
                print("Generator:", record["generator"])

                raise SystemExit

            global_index += 1

print("Target image not found.")
