from pathlib import Path
import sys

import torch
import torch.nn.functional as F
from PIL import Image
from torchvision import transforms

PROJECT_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT_ROOT))

from models.image_detection.efficientnet_detector import EfficientNetDetector
from models.image_detection.vit_detector import ViTDetector
from src.ai.device import DEVICE


EFF_CHECKPOINT = PROJECT_ROOT / "models/checkpoints/efficientnet_b0_finetuned.pth"
VIT_CHECKPOINT = PROJECT_ROOT / "models/checkpoints/vit_tiny_finetuned.pth"

EFF_WEIGHT = 0.4928
VIT_WEIGHT = 0.5072
THRESHOLD = 0.5161

TRANSFORM = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize(
        mean=[0.485, 0.456, 0.406],
        std=[0.229, 0.224, 0.225]
    )
])


def load_models():

    efficientnet = EfficientNetDetector()
    vit = ViTDetector()

    efficientnet.load_state_dict(
        torch.load(EFF_CHECKPOINT, map_location=DEVICE, weights_only=True)["model_state_dict"]
    )

    vit.load_state_dict(
        torch.load(VIT_CHECKPOINT, map_location=DEVICE, weights_only=True)["model_state_dict"]
    )

    efficientnet.eval()
    vit.eval()

    return efficientnet, vit


def analyze_image(image_path, efficientnet, vit):

    image_path = Path(image_path)

    if not image_path.exists():
        print(f"\nFile not found: {image_path}")
        return

    with Image.open(image_path) as image:

        original_size = image.size
        image_format = image.format
        image_mode = image.mode

        image = image.convert("RGB")
        tensor = TRANSFORM(image).unsqueeze(0).to(DEVICE)

    with torch.inference_mode():

        eff_output = efficientnet(tensor)
        vit_output = vit(tensor)

        eff_probability = F.softmax(eff_output, dim=1)[0, 1].item()
        vit_probability = F.softmax(vit_output, dim=1)[0, 1].item()

        ensemble_probability = (
            EFF_WEIGHT * eff_probability +
            VIT_WEIGHT * vit_probability
        )

    prediction = (
        "AI_GENERATED"
        if ensemble_probability >= THRESHOLD
        else "REAL"
    )

    print("\n" + "=" * 65)
    print("VERITAS EXPERIMENT 35")
    print("REAL-WORLD FALSE POSITIVE INVESTIGATION")
    print("=" * 65)

    print("Image:", image_path.name)
    print("Original dimensions:", original_size)
    print("Format:", image_format)
    print("Color mode:", image_mode)

    print("-" * 65)

    print(f"EfficientNet AI probability: {eff_probability * 100:.2f}%")
    print(f"ViT AI probability:          {vit_probability * 100:.2f}%")
    print(f"Ensemble AI probability:     {ensemble_probability * 100:.2f}%")

    print(f"Model disagreement:          {abs(eff_probability - vit_probability) * 100:.2f} percentage points")

    print("-" * 65)

    print("Threshold:", THRESHOLD)
    print("Prediction:", prediction)

    print("=" * 65)


def main():

    print("\nLoading VERITAS models...")

    efficientnet, vit = load_models()

    print("\nModels loaded successfully.")

    while True:

        image_path = input(
            "\nEnter image path (or type EXIT): "
        ).strip().strip('"')

        if image_path.upper() == "EXIT":
            break

        analyze_image(image_path, efficientnet, vit)


if __name__ == "__main__":
    main()