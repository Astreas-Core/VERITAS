from pathlib import Path
import sys
import csv

import torch
import torch.nn.functional as F
from PIL import Image
from torchvision import transforms

PROJECT_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT_ROOT))

from models.image_detection.efficientnet_detector import EfficientNetDetector
from models.image_detection.vit_detector import ViTDetector
from src.ai.device import DEVICE
from src.data.preprocessing import validation_transforms


DATASET_DIR = Path.home() / "Pictures" / "Screenshots"
OUTPUT_DIR = PROJECT_ROOT / "experiments"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

OUTPUT_CSV = OUTPUT_DIR / "experiment_37_real_world_results.csv"

EFF_CHECKPOINT = (
    PROJECT_ROOT / "models/checkpoints/efficientnet_b0_finetuned.pth"
)

VIT_CHECKPOINT = (
    PROJECT_ROOT / "models/checkpoints/vit_tiny_finetuned.pth"
)

EFF_WEIGHT = 0.6000
VIT_WEIGHT = 0.4000
THRESHOLD = 0.4050

IMAGE_EXTENSIONS = {
    ".jpg", ".jpeg", ".png", ".webp", ".bmp"
}

TRANSFORM = validation_transforms


def load_models():

    print("\nLoading VERITAS models...")

    efficientnet = EfficientNetDetector()
    vit = ViTDetector()

    eff_checkpoint = torch.load(
        EFF_CHECKPOINT,
        map_location=DEVICE,
        weights_only=True
    )

    vit_checkpoint = torch.load(
        VIT_CHECKPOINT,
        map_location=DEVICE,
        weights_only=True
    )

    efficientnet.load_state_dict(
        eff_checkpoint["model_state_dict"]
    )

    vit.load_state_dict(
        vit_checkpoint["model_state_dict"]
    )

    efficientnet.eval()
    vit.eval()

    print("Models loaded successfully.")

    return efficientnet, vit


def predict(image_path, efficientnet, vit):

    with Image.open(image_path) as source:

        width, height = source.size
        image_format = source.format

        image = source.convert("RGB")
        tensor = TRANSFORM(image).unsqueeze(0).to(DEVICE)

    with torch.inference_mode():

        eff_output = efficientnet(tensor)
        vit_output = vit(tensor)

        eff_probability = F.softmax(
            eff_output, dim=1
        )[0, 1].item()

        vit_probability = F.softmax(
            vit_output, dim=1
        )[0, 1].item()

        ensemble_probability = (
            EFF_WEIGHT * eff_probability
            + VIT_WEIGHT * vit_probability
        )

    prediction = (
        "AI_GENERATED"
        if ensemble_probability >= THRESHOLD
        else "REAL"
    )

    return {
        "width": width,
        "height": height,
        "format": image_format,
        "eff_ai_probability": round(eff_probability * 100, 2),
        "vit_ai_probability": round(vit_probability * 100, 2),
        "ensemble_ai_probability": round(
            ensemble_probability * 100, 2
        ),
        "model_disagreement": round(
            abs(eff_probability - vit_probability) * 100, 2
        ),
        "prediction": prediction
    }


def main():

    if not DATASET_DIR.exists():
        print("Benchmark directory not found:", DATASET_DIR)
        return

    efficientnet, vit = load_models()

    image_paths = sorted(
        path for path in DATASET_DIR.rglob("*")
        if path.is_file()
        and path.suffix.lower() in IMAGE_EXTENSIONS
    )

    if not image_paths:
        print("\nNo images found.")
        return

    print("\n" + "=" * 70)
    print("VERITAS EXPERIMENT 37")
    print("REAL-WORLD BENCHMARK")
    print("=" * 70)

    print("Images found:", len(image_paths))

    results = []
    failures = 0

    for index, image_path in enumerate(image_paths, start=1):

        category = image_path.parent.name

        try:

            result = predict(
                image_path,
                efficientnet,
                vit
            )

            row = {
                "filename": image_path.name,
                "category": category,
                **result
            }

            results.append(row)

            print(
                f"[{index}/{len(image_paths)}] "
                f"{image_path.name} | "
                f"AI: {result['ensemble_ai_probability']}% | "
                f"{result['prediction']}"
            )

        except Exception as error:

            failures += 1

            print(
                f"[{index}/{len(image_paths)}] "
                f"FAILED: {image_path.name} | {error}"
            )

    if results:

        fieldnames = list(results[0].keys())

        with open(
            OUTPUT_CSV,
            "w",
            newline="",
            encoding="utf-8-sig"
        ) as file:

            writer = csv.DictWriter(
                file,
                fieldnames=fieldnames
            )

            writer.writeheader()
            writer.writerows(results)

    false_positives = sum(
        row["prediction"] == "AI_GENERATED"
        for row in results
    )

    print("\n" + "=" * 70)
    print("EXPERIMENT 37 SUMMARY")
    print("=" * 70)

    print("Total images:", len(image_paths))
    print("Successfully evaluated:", len(results))
    print("Failed images:", failures)
    print("Classified as AI:", false_positives)
    print("Classified as REAL:", len(results) - false_positives)

    if results:
        print(
            "False-positive rate:",
            f"{false_positives / len(results) * 100:.2f}%"
        )

    print("\nResults saved to:")
    print(OUTPUT_CSV)

    print("=" * 70)


if __name__ == "__main__":
    main()
