from pathlib import Path
import cv2
import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
from transformers import AutoImageProcessor, AutoModelForImageClassification

from src.ai.device import DEVICE
from src.ai.inference import (
    CLIP_WEIGHT,
    EFF_WEIGHT,
    ENSEMBLE_THRESHOLD,
    IMAGE_TRANSFORM,
    MODERN_AI_WEIGHT,
    VIT_WEIGHT,
    VeritasInference,
)

YUNET_MODEL_PATH = Path("models/face_detection_yunet_2023mar.onnx")
DFDC_FACE_MODEL_ID = "hchcsuim/batch-size16_DFDC_opencv-1FPS_faces-expand30-aligned_unaugmentation"


class VeritasVideoInference:
    """Frame-level, YuNet face-crop, DFDC face-swap specialist, and temporal analyzer."""

    def __init__(self, image_service: VeritasInference):
        self.svc = image_service
        self.yunet = None
        if YUNET_MODEL_PATH.exists() and hasattr(cv2, "FaceDetectorYN"):
            self.yunet = cv2.FaceDetectorYN.create(
                str(YUNET_MODEL_PATH), "", (320, 320), 0.6, 0.3, 5000
            )

        cascade_cls = getattr(cv2, "CascadeClassifier", None)
        data_mod = getattr(cv2, "data", None)
        if cascade_cls is not None and data_mod is not None:
            cascade_path = data_mod.haarcascades + "haarcascade_frontalface_default.xml"
            self.face_cascade = cascade_cls(cascade_path)
        else:
            self.face_cascade = None

        self._dfdc_proc = None
        self._dfdc_model = None
        self._dfdc_fake_idx = 0

    def _ensure_dfdc(self):
        if self._dfdc_model is None:
            self._dfdc_proc = AutoImageProcessor.from_pretrained(DFDC_FACE_MODEL_ID)
            self._dfdc_model = (
                AutoModelForImageClassification.from_pretrained(DFDC_FACE_MODEL_ID)
                .to(DEVICE)
                .eval()
            )
            id2label = getattr(self._dfdc_model.config, "id2label", {0: "Fake", 1: "Real"})
            self._dfdc_fake_idx = next(
                (int(k) for k, v in id2label.items() if "fake" in str(v).lower()),
                0,
            )

    def _score_dfdc_faces(self, face_crops: list[Image.Image]) -> np.ndarray:
        """Scores 30%-expanded YuNet face crops using the DFDC face-swap detector."""
        self._ensure_dfdc()
        inputs = self._dfdc_proc(images=face_crops, return_tensors="pt").to(DEVICE)
        with torch.inference_mode():
            probs = F.softmax(self._dfdc_model(**inputs).logits, dim=-1).detach().cpu().numpy()
        return np.clip(probs[:, self._dfdc_fake_idx] * 100.0, 0.0, 100.0)

    def _score_batch(self, pil_images: list[Image.Image]) -> tuple[np.ndarray, np.ndarray]:
        tensors = torch.stack([IMAGE_TRANSFORM(img) for img in pil_images], dim=0).to(DEVICE)
        modern_inputs = self.svc.modern_ai_proc(images=pil_images, return_tensors="pt").to(DEVICE)
        with torch.inference_mode():
            eff_prob = F.softmax(self.svc.efficientnet(tensors), dim=1)[:, 1]
            vit_prob = F.softmax(self.svc.vit(tensors), dim=1)[:, 1]
            clip_prob = F.softmax(self.svc.clip(tensors), dim=1)[:, 1]
            modern_prob = F.softmax(self.svc.modern_ai(**modern_inputs).logits, dim=-1)[
                :, self.svc.modern_ai_idx
            ]
            ens_prob = (
                EFF_WEIGHT * eff_prob
                + VIT_WEIGHT * vit_prob
                + CLIP_WEIGHT * clip_prob
                + MODERN_AI_WEIGHT * modern_prob
            )
            # If Modern AI ViT is >88% on a full frame (like AI-generated reels), don't let older 3 models dilute it below cutoff
            ens_prob = torch.where(
                modern_prob >= 0.88,
                torch.maximum(ens_prob, modern_prob * 0.82),
                ens_prob,
            )
        return (
            ens_prob.detach().cpu().numpy() * 100.0,
            clip_prob.detach().cpu().numpy() * 100.0,
        )

    def _extract_primary_face(self, frame_rgb: np.ndarray) -> tuple[Image.Image | None, bool]:
        """Detect largest face via YuNet. Returns (crop_pil, is_verified_closeup_face)."""
        fh, fw = frame_rgb.shape[:2]
        if self.yunet is not None:
            frame_bgr = cv2.cvtColor(frame_rgb, cv2.COLOR_RGB2BGR)
            self.yunet.setInputSize((fw, fh))
            _, faces = self.yunet.detect(frame_bgr)
            if faces is not None and len(faces) > 0:
                best = max(faces, key=lambda b: b[2] * b[3])
                x, y, w, h, conf = int(best[0]), int(best[1]), int(best[2]), int(best[3]), float(best[14])
                pad_w, pad_h = int(w * 0.30), int(h * 0.30)
                crop = frame_rgb[
                    max(0, y - pad_h):min(fh, y + h + pad_h),
                    max(0, x - pad_w):min(fw, x + w + pad_w),
                ]
                if crop.size > 0:
                    face_lap = float(
                        cv2.Laplacian(cv2.cvtColor(crop, cv2.COLOR_RGB2GRAY), cv2.CV_64F).var()
                    )
                    is_verified = (
                        (face_lap >= 25.0)
                        and (h >= 96)
                        and ((w >= 140 and h >= 140 and conf >= 0.60) or (w >= 96 and conf >= 0.78))
                    )
                    return Image.fromarray(crop), is_verified

        if self.face_cascade is not None and not self.face_cascade.empty():
            gray = cv2.cvtColor(frame_rgb, cv2.COLOR_RGB2GRAY)
            faces = self.face_cascade.detectMultiScale(
                gray, scaleFactor=1.15, minNeighbors=5, minSize=(48, 48)
            )
            if len(faces) > 0:
                x, y, w, h = max(faces, key=lambda b: b[2] * b[3])
                pad_w, pad_h = int(w * 0.35), int(h * 0.35)
                crop = frame_rgb[
                    max(0, y - pad_h):min(fh, y + h + pad_h),
                    max(0, x - pad_w):min(fw, x + w + pad_w),
                ]
                if crop.size > 0:
                    return Image.fromarray(crop), (w >= 96 and h >= 96)

        # No face detected — do not blend blind background crops
        return None, False

    def analyze_video(self, video_path: str | Path, num_frames: int = 16) -> dict:
        cap = cv2.VideoCapture(str(video_path))
        if not cap.isOpened():
            raise ValueError("Unable to open video file.")

        try:
            total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
            fps = float(cap.get(cv2.CAP_PROP_FPS) or 0.0)
            width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH) or 0)
            height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT) or 0)
            duration_sec = round(total_frames / fps, 2) if fps > 0 and total_frames > 0 else 0.0

            if total_frames <= 0:
                raise ValueError("Video contains no readable frames.")

            indices = np.linspace(0, max(0, total_frames - 1), min(num_frames, total_frames), dtype=int)
            frames_pil = []
            frame_sharpness = []
            face_crops = []
            face_indices = []
            closeup_face_crops = []
            closeup_face_indices = []
            timestamps = []

            for idx in indices:
                cap.set(cv2.CAP_PROP_POS_FRAMES, int(idx))
                ok, frame_bgr = cap.read()
                if not ok or frame_bgr is None:
                    continue
                frame_rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
                pos = len(frames_pil)
                frames_pil.append(Image.fromarray(frame_rgb))
                gray = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2GRAY)
                frame_sharpness.append(float(cv2.Laplacian(gray, cv2.CV_64F).var()))
                face_img, is_closeup = self._extract_primary_face(frame_rgb)
                if face_img is not None:
                    face_crops.append(face_img)
                    face_indices.append(pos)
                    if is_closeup:
                        closeup_face_crops.append(face_img)
                        closeup_face_indices.append(pos)
                ts = round(float(idx) / fps, 2) if fps > 0 else float(idx)
                timestamps.append(ts)
        finally:
            cap.release()

        if not frames_pil:
            raise ValueError("Could not decode any frames from the video.")

        frame_probs, clip_probs = self._score_batch(frames_pil)

        # Blend in zoomed face-crop predictions when faces are detected
        if face_crops:
            face_ens, face_clip = self._score_batch(face_crops)
            for k, pos in enumerate(face_indices):
                blended_ens = 0.35 * frame_probs[pos] + 0.65 * face_ens[k]
                blended_clip = 0.35 * clip_probs[pos] + 0.65 * face_clip[k]
                frame_probs[pos] = max(frame_probs[pos], blended_ens)
                clip_probs[pos] = max(clip_probs[pos], blended_clip)

        # Fuse VERITAS (full-scene AI) + DFDC (face-swap specialist) ONLY on verified close-up faces (>=96px)
        if closeup_face_crops:
            dfdc_probs = self._score_dfdc_faces(closeup_face_crops)
            for k, pos in enumerate(closeup_face_indices):
                vp = float(frame_probs[pos])
                dp = float(dfdc_probs[k])
                frame_probs[pos] = 0.55 * max(vp, dp) + 0.45 * (0.5 * vp + 0.5 * dp)

        frame_probs_list = frame_probs.tolist()
        clip_probs_list = clip_probs.tolist()

        if len(frame_probs_list) > 1:
            diffs = np.abs(np.diff(frame_probs_list))
            flicker = float(np.mean(diffs))
            volatility = float(np.std(frame_probs_list))
        else:
            flicker = 0.0
            volatility = 0.0

        consistency_score = max(0.0, min(100.0, 100.0 - (flicker * 2.2 + volatility * 1.4)))

        sharp_arr = np.array(frame_sharpness, dtype=np.float64)
        med_sharp = float(np.median(sharp_arr)) if len(sharp_arr) > 0 else 1.0
        weights = np.clip(sharp_arr / max(med_sharp, 1e-5), 0.35, 1.35)

        weighted_mean_ai = float(np.average(frame_probs, weights=weights))
        median_ai = float(np.median(frame_probs_list))
        robust_ai = 0.55 * weighted_mean_ai + 0.45 * median_ai
        peak_ai = float(np.max(frame_probs_list))
        ai_frames = sum(1 for p in frame_probs_list if p >= 48.0)
        ai_ratio = ai_frames / len(frame_probs_list)

        # Flag as AI/Deepfake if robust score >= 48%, sustained splice peaks, or severe temporal deepfake collapse
        is_ai = (
            (robust_ai >= 48.0)
            or (weighted_mean_ai >= 38.0 and peak_ai >= 84.0 and ai_ratio >= 0.55)
            or (peak_ai >= 70.0 and consistency_score <= 10.0 and flicker >= 18.0)
        )

        return {
            "prediction": "AI_GENERATED" if is_ai else "REAL",
            "mean_ai_probability": round(weighted_mean_ai, 2),
            "peak_ai_probability": round(peak_ai, 2),
            "real_probability": round(100.0 - weighted_mean_ai, 2),
            "temporal_consistency": round(consistency_score, 1),
            "temporal_flicker": round(flicker, 2),
            "ai_frame_ratio": round(ai_ratio * 100.0, 1),
            "faces_inspected": len(face_crops),
            "sampled_frames": len(frame_probs_list),
            "video_meta": {
                "width": width,
                "height": height,
                "fps": round(fps, 2),
                "duration_sec": duration_sec,
                "total_frames": total_frames,
            },
            "timeline": [
                {
                    "frame_index": int(indices[i]),
                    "time_sec": timestamps[i],
                    "ai_prob": round(frame_probs_list[i], 2),
                    "clip_prob": round(clip_probs_list[i], 2),
                }
                for i in range(len(frame_probs_list))
            ],
        }
