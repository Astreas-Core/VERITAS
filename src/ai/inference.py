import base64
from io import BytesIO
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image

from torchvision import transforms
from transformers import AutoImageProcessor, AutoModelForImageClassification

from models.image_detection.clip_detector import CLIPDetector
from models.image_detection.efficientnet_detector import EfficientNetDetector
from models.image_detection.vit_detector import ViTDetector
from src.ai.device import DEVICE
from src.data.preprocessing import IMAGENET_MEAN, IMAGENET_STD, validation_transforms


PROJECT_ROOT = Path(__file__).resolve().parents[2]

EFF_CHECKPOINT = (
    PROJECT_ROOT / "models/checkpoints/efficientnet_b0_finetuned.pth"
)

VIT_CHECKPOINT = (
    PROJECT_ROOT / "models/checkpoints/vit_tiny_finetuned.pth"
)

CLIP_CHECKPOINT = (
    PROJECT_ROOT / "models/checkpoints/clip_vit_b16_finetuned.pth"
)

# Validated v5 4-model ensemble configuration (CLIP + EfficientNet + ViT + Modern AI Specialist).
EFF_WEIGHT = 0.1050
VIT_WEIGHT = 0.1050
CLIP_WEIGHT = 0.3900
MODERN_AI_WEIGHT = 0.4000
MODERN_AI_MODEL_ID = "haywoodsloan/ai-image-detector-dev-deploy"
ENSEMBLE_THRESHOLD = 0.3600

IMAGE_TRANSFORM = validation_transforms
FULL_FRAME_TRANSFORM = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
])


def _cam_to_base64(cam_2d: np.ndarray, is_ai_map: bool = True) -> str:
    """Convert normalized [0,1] 2D saliency map into a translucent RGBA PNG data URL."""
    cam = np.clip(cam_2d, 0.0, 1.0)
    h, w = cam.shape
    rgba = np.zeros((h, w, 4), dtype=np.uint8)

    if is_ai_map:
        # Thermal amber-crimson ramp for AI-triggering regions
        rgba[..., 0] = np.clip(255 * np.power(cam, 0.65), 0, 255).astype(np.uint8)
        rgba[..., 1] = np.clip(200 * np.sin(cam * np.pi) * (1.0 - 0.55 * cam), 0, 255).astype(np.uint8)
        rgba[..., 2] = np.clip(40 * (1.0 - cam), 0, 255).astype(np.uint8)
    else:
        # Cool emerald-teal ramp for authentic natural-photo regions
        rgba[..., 0] = np.clip(30 * (1.0 - cam), 0, 255).astype(np.uint8)
        rgba[..., 1] = np.clip(230 * np.power(cam, 0.7), 0, 255).astype(np.uint8)
        rgba[..., 2] = np.clip(180 * np.power(cam, 0.85), 0, 255).astype(np.uint8)

    rgba[..., 3] = np.clip(205 * np.power(cam, 1.2), 0, 205).astype(np.uint8)

    overlay = Image.fromarray(rgba, mode="RGBA")
    buf = BytesIO()
    overlay.save(buf, format="PNG")
    b64 = base64.b64encode(buf.getvalue()).decode("ascii")
    return f"data:image/png;base64,{b64}"


class VeritasInference:

    def __init__(self):

        print("Initializing VERITAS inference service...")
        print("Device:", DEVICE)

        self.efficientnet = EfficientNetDetector()
        self.vit = ViTDetector()
        self.clip = CLIPDetector(pretrained=False)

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

        clip_checkpoint = torch.load(
            CLIP_CHECKPOINT,
            map_location=DEVICE,
            weights_only=True
        )

        self.efficientnet.load_state_dict(
            eff_checkpoint["model_state_dict"]
        )

        self.vit.load_state_dict(
            vit_checkpoint["model_state_dict"]
        )

        self.clip.load_state_dict(
            clip_checkpoint["model_state_dict"]
        )

        self.efficientnet.eval()
        self.vit.eval()
        self.clip.eval()

        self.modern_ai_proc = AutoImageProcessor.from_pretrained(MODERN_AI_MODEL_ID)
        self.modern_ai = (
            AutoModelForImageClassification.from_pretrained(MODERN_AI_MODEL_ID)
            .to(DEVICE)
            .eval()
        )
        id2label = getattr(self.modern_ai.config, "id2label", {0: "artificial", 1: "real"})
        self.modern_ai_idx = next(
            (int(k) for k, v in id2label.items() if "artif" in str(v).lower() or "ai" in str(v).lower()),
            0,
        )

        print("EfficientNet-B0 loaded.")
        print("ViT-Tiny loaded.")
        print("CLIP ViT-B/16 loaded.")
        print("Modern AI Specialist loaded.")
        print("VERITAS inference service ready.")

    def _compute_clip_saliency(self, tensor: torch.Tensor, target_class: int) -> str | None:
        """Compute 14x14 patch saliency from CLIP ViT-B/16's final transformer block."""
        activations = {}
        gradients = {}

        # Hook blocks[-2] so all 196 patch tokens flow into blocks[-1]'s CLS attention
        target_layer = self.clip.model.blocks[-2]

        def fwd_hook(_module, _inp, out):
            activations["value"] = out

        def bwd_hook(_module, _grad_in, grad_out):
            gradients["value"] = grad_out[0]

        h1 = target_layer.register_forward_hook(fwd_hook)
        h2 = target_layer.register_full_backward_hook(bwd_hook)

        try:
            self.clip.zero_grad(set_to_none=True)
            with torch.enable_grad():
                inp = tensor.detach().clone().requires_grad_(True)
                logits = self.clip(inp)
                logits[0, target_class].backward()

            act = activations.get("value")
            grad = gradients.get("value")
            if act is None or grad is None:
                return None

            # Drop CLS token -> 196 spatial tokens -> 14x14 grid
            patch_act = act[:, 1:, :]
            patch_grad = grad[:, 1:, :]
            saliency = F.relu((patch_act * patch_grad).sum(dim=-1))  # [1, 196]
            grid = int(saliency.shape[1] ** 0.5)
            saliency_2d = saliency.view(1, 1, grid, grid)
            saliency_2d = F.interpolate(
                saliency_2d, size=(224, 224), mode="bilinear", align_corners=False
            )
            cam_np = saliency_2d[0, 0].detach().cpu().numpy()
            max_val = cam_np.max()
            if max_val > 1e-8:
                cam_np = cam_np / max_val
            return _cam_to_base64(cam_np, is_ai_map=(target_class == 1))
        finally:
            h1.remove()
            h2.remove()
            self.clip.zero_grad(set_to_none=True)

    def predict(self, image: Image.Image, include_heatmap: bool = True):

        image = image.convert("RGB")
        # 2-view TTA: aspect-preserving center crop + full-frame view
        view_crop = IMAGE_TRANSFORM(image)
        view_full = FULL_FRAME_TRANSFORM(image)
        batch = torch.stack([view_crop, view_full], dim=0).to(DEVICE)

        with torch.inference_mode():

            eff_output = self.efficientnet(batch)
            vit_output = self.vit(batch)
            clip_output = self.clip(batch)

            eff_prob = F.softmax(eff_output, dim=1).mean(dim=0, keepdim=True)
            vit_prob = F.softmax(vit_output, dim=1).mean(dim=0, keepdim=True)
            clip_prob = F.softmax(clip_output, dim=1).mean(dim=0, keepdim=True)

            modern_inputs = self.modern_ai_proc(images=image, return_tensors="pt").to(DEVICE)
            modern_probs = F.softmax(self.modern_ai(**modern_inputs).logits, dim=-1)
            modern_ai_val = modern_probs[0, self.modern_ai_idx].item()

            ai_probability = (
                EFF_WEIGHT * eff_prob[0, 1].item()
                + VIT_WEIGHT * vit_prob[0, 1].item()
                + CLIP_WEIGHT * clip_prob[0, 1].item()
                + MODERN_AI_WEIGHT * modern_ai_val
            )

            prediction = (
                "AI_GENERATED"
                if ai_probability >= ENSEMBLE_THRESHOLD
                else "REAL"
            )

        target_cls = 1 if prediction == "AI_GENERATED" else 0
        heatmap_url = (
            self._compute_clip_saliency(view_crop.unsqueeze(0).to(DEVICE), target_cls)
            if include_heatmap else None
        )

        return {
            "prediction": prediction,
            "ai_probability": round(ai_probability * 100, 2),
            "real_probability": round(
                (1 - ai_probability) * 100, 2
            ),
            "threshold": ENSEMBLE_THRESHOLD,
            "device": str(DEVICE),
            "models": {
                "modern_ai": round(modern_ai_val * 100, 2),
                "clip_vit_b16": round(clip_prob[0, 1].item() * 100, 2),
                "efficientnet_b0": round(eff_prob[0, 1].item() * 100, 2),
                "vit_tiny": round(vit_prob[0, 1].item() * 100, 2),
            },
            "heatmap": heatmap_url,
        }
