import pandas as pd
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]

TRAIN_PATH = PROJECT_ROOT / "dataset/image_detection/splits/train.csv"
VAL_PATH = PROJECT_ROOT / "dataset/image_detection/splits/validation.csv"

OUTPUT_DIR = PROJECT_ROOT / "dataset/image_detection/experiment_34"

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

RANDOM_SEED = 34
UNSEEN_GENERATOR = "Midjourney"


def main():

    print("\nVERITAS EXPERIMENT 34")
    print("LEAVE-ONE-GENERATOR-OUT DATASET PREPARATION")
    print("=" * 65)

    train = pd.read_csv(TRAIN_PATH)
    validation = pd.read_csv(VAL_PATH)

    # Remove Midjourney completely from training.
    train_new = train[
        train["generator"] != UNSEEN_GENERATOR
    ].copy()

    # Separate validation records.
    real_validation = validation[
        validation["label"] == "real"
    ].copy()

    ai_validation = validation[
        validation["label"] == "ai_generated"
    ].copy()

    # Hold out all Midjourney validation images.
    unseen_ai = ai_validation[
        ai_validation["generator"] == UNSEEN_GENERATOR
    ].copy()

    # Remaining six AI generators.
    development_ai = ai_validation[
        ai_validation["generator"] != UNSEEN_GENERATOR
    ].copy()

    # Deterministically select 400 real images for unseen testing.
    real_shuffled = real_validation.sample(
        frac=1,
        random_state=RANDOM_SEED
    )

    unseen_real = real_shuffled.iloc[:400].copy()
    development_real = real_shuffled.iloc[400:].copy()

    # Combine development and unseen test sets.
    development = pd.concat(
        [development_real, development_ai],
        ignore_index=True
    )

    unseen_test = pd.concat(
        [unseen_real, unseen_ai],
        ignore_index=True
    )

    # Shuffle development and test records.
    development = development.sample(
        frac=1,
        random_state=RANDOM_SEED
    ).reset_index(drop=True)

    unseen_test = unseen_test.sample(
        frac=1,
        random_state=RANDOM_SEED
    ).reset_index(drop=True)

    train_new = train_new.reset_index(drop=True)

    # Save independent CSV manifests.
    train_new.to_csv(
        OUTPUT_DIR / "train.csv",
        index=False
    )

    development.to_csv(
        OUTPUT_DIR / "development.csv",
        index=False
    )

    unseen_test.to_csv(
        OUTPUT_DIR / "unseen_test.csv",
        index=False
    )

    # Verify no Midjourney leakage into training/development.
    assert not train_new["generator"].eq(UNSEEN_GENERATOR).any()
    assert not development["generator"].eq(UNSEEN_GENERATOR).any()

    # Verify expected dataset sizes.
    assert len(train_new) == 20800
    assert len(development) == 4800
    assert len(unseen_test) == 800

    # Verify balanced classes.
    assert (train_new["label"] == "real").sum() == 11200
    assert (train_new["label"] == "ai_generated").sum() == 9600

    assert (development["label"] == "real").sum() == 2400
    assert (development["label"] == "ai_generated").sum() == 2400

    assert (unseen_test["label"] == "real").sum() == 400
    assert (unseen_test["label"] == "ai_generated").sum() == 400

    print("\nDATASET SUMMARY")
    print("-" * 65)

    for name, data in [
        ("Training", train_new),
        ("Development", development),
        ("Unseen Test", unseen_test)
    ]:

        print(f"\n{name}: {len(data)} images")

        print(
            data.groupby(
                ["label", "generator"]
            ).size().to_string()
        )

    print("\nFILES SAVED")
    print("-" * 65)

    print(OUTPUT_DIR / "train.csv")
    print(OUTPUT_DIR / "development.csv")
    print(OUTPUT_DIR / "unseen_test.csv")

    print("\nEXPERIMENT 34 SPLIT PREPARATION COMPLETED!")


if __name__ == "__main__":
    main()