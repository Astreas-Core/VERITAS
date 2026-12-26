import pandas as pd
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]

DATA_DIR = ROOT / "dataset/image_detection/experiment_34"

files = {
    "Training": DATA_DIR / "train.csv",
    "Development": DATA_DIR / "development.csv",
    "Unseen Test": DATA_DIR / "unseen_test.csv"
}


def main():

    print("\nVERITAS EXPERIMENT 34")
    print("SPLIT ISOLATION VERIFICATION")
    print("=" * 60)

    datasets = {
        name: pd.read_csv(path)
        for name, path in files.items()
    }

    # Check path overlap.
    for first, second in [
        ("Training", "Development"),
        ("Training", "Unseen Test"),
        ("Development", "Unseen Test")
    ]:

        paths_a = set(datasets[first]["image_path"])
        paths_b = set(datasets[second]["image_path"])

        overlap = paths_a.intersection(paths_b)

        print(f"\n{first} vs {second}")
        print("Overlapping paths:", len(overlap))

        assert len(overlap) == 0

    # Check missing images.
    print("\nIMAGE EXISTENCE CHECK")
    print("-" * 60)

    for name, df in datasets.items():

        missing = sum(
            not (ROOT / path).is_file()
            for path in df["image_path"]
        )

        print(f"{name}: {len(df)} images, {missing} missing")

        assert missing == 0

    # Verify unseen generator isolation.
    for name in ["Training", "Development"]:

        assert not datasets[name]["generator"].eq(
            "Midjourney"
        ).any()

    assert datasets["Unseen Test"]["generator"].eq(
        "Midjourney"
    ).sum() == 400

    print("\nALL CHECKS PASSED!")
    print("EXPERIMENT 34 DATASETS ARE READY.")


if __name__ == "__main__":
    main()