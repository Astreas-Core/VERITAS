from pathlib import Path
import sys

import torch
import torch.nn.functional as F

from PIL import Image, ImageOps
from torchvision import transforms

PROJECT_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT_ROOT))

from models.image_detection.efficientnet_detector import EfficientNetDetector
from models.image_detection.vit_detector import ViTDetector
from src.ai.device import DEVICE


EFF_CHECKPOINT = (
    PROJECT_ROOT / "models/checkpoints/efficientnet_b0_finetuned.pth"
)

VIT_CHECKPOINT = (
    PROJECT_ROOT / "models/checkpoints/vit_tiny_finetuned.pth"
)

EFF_WEIGHT = 0.4928
VIT_WEIGHT = 0.5072
THRESHOLD = 0.5161
IMAGE_SIZE = 224

NORMALIZE = transforms.Normalize(
    mean=[0.485, 0.456, 0.406],
    std=[0.229, 0.224, 0.225]
)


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

    print("Both models loaded successfully.")

    return efficientnet, vit


def preprocess_original(image):
    """Existing website preprocessing."""

    return transforms.Compose([
        transforms.Resize((IMAGE_SIZE, IMAGE_SIZE)),
        transforms.ToTensor(),
        NORMALIZE
    ])(image)


def preprocess_aspect_preserving(image):
    """Fit the complete image inside a square without distortion."""

    image = ImageOps.contain(
        image,
        (IMAGE_SIZE, IMAGE_SIZE)
    )

    background = Image.new(
        "RGB",
        (IMAGE_SIZE, IMAGE_SIZE),
        (124, 116, 104)
    )

    x = (IMAGE_SIZE - image.width) // 2
    y = (IMAGE_SIZE - image.height) // 2

    background.paste(image, (x, y))

    return transforms.Compose([
        transforms.ToTensor(),
        NORMALIZE
    ])(background)


def preprocess_center_crop(image):
    """Preserve aspect ratio, then take a center crop."""

    return transforms.Compose([
        transforms.Resize(IMAGE_SIZE),
        transforms.CenterCrop(IMAGE_SIZE),
        transforms.ToTensor(),
        NORMALIZE
    ])(image)


PREPROCESSING_METHODS = {
    "Original square resize": preprocess_original,
    "Aspect-preserving padding": preprocess_aspect_preserving,
    "Aspect-preserving center crop": preprocess_center_crop
}


def analyze(image_path, efficientnet, vit):

    image_path = Path(image_path)

    if not image_path.exists():
        print(f"\nImage not found: {image_path}")
        return

    with Image.open(image_path) as source:

        original_size = source.size
        image = source.convert("RGB")

    print("\n" + "=" * 85)
    print("VERITAS EXPERIMENT 36")
    print("PREPROCESSING SENSITIVITY ANALYSIS")
    print("=" * 85)

    print("Image:", image_path.name)
    print("Original dimensions:", original_size)

    print("-" * 85)

    header = (
        f"{'Preprocessing':<34}"
        f"{'Eff AI %':>12}"
        f"{'ViT AI %':>12}"
        f"{'Ensemble %':>14}"
        f"{'Prediction':>15}"
    )

    print(header)
    print("-" * 85)

    with torch.inference_mode():

        for method_name, preprocess in PREPROCESSING_METHODS.items():

            tensor = preprocess(image).unsqueeze(0).to(DEVICE)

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

            print(
                f"{method_name:<34}"
                f"{eff_probability * 100:>11.2f}%"
                f"{vit_probability * 100:>11.2f}%"
                f"{ensemble_probability * 100:>13.2f}%"
                f"{prediction:>15}"
            )

    print("-" * 85)
    print(f"Decision threshold: {THRESHOLD * 100:.2f}%")
    print("=" * 85)


def main():

    efficientnet, vit = load_models()

    while True:

        image_path = input(
            "\nEnter image path (or EXIT): "
        ).strip().strip('"')

        if image_path.upper() == "EXIT":
            break

        analyze(image_path, efficientnet, vit)


if __name__ == "__main__":
    main()
