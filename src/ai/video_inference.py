from pathlib import Path
import cv2
import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image

from src.ai.device import DEVICE
from src.ai.inference import (
    CLIP_WEIGHT,
    EFF_WEIGHT,
    ENSEMBLE_THRESHOLD,
    IMAGE_TRANSFORM,
    VIT_WEIGHT,
    VeritasInference,
)


class VeritasVideoInference:
    """Frame-level, face-crop, and temporal-consistency video deepfake analyzer."""

    def __init__(self, image_service: VeritasInference):
        self.svc = image_service
        cascade_cls = getattr(cv2, "CascadeClassifier", None)
        data_mod = getattr(cv2, "data", None)
        if cascade_cls is not None and data_mod is not None:
            cascade_path = data_mod.haarcascades + "haarcascade_frontalface_default.xml"
            self.face_cascade = cascade_cls(cascade_path)
        else:
            self.face_cascade = None

    def _score_batch(self, pil_images: list[Image.Image]) -> tuple[np.ndarray, np.ndarray]:
        tensors = torch.stack([IMAGE_TRANSFORM(img) for img in pil_images], dim=0).to(DEVICE)
        with torch.inference_mode():
            eff_prob = F.softmax(self.svc.efficientnet(tensors), dim=1)[:, 1]
            vit_prob = F.softmax(self.svc.vit(tensors), dim=1)[:, 1]
            clip_prob = F.softmax(self.svc.clip(tensors), dim=1)[:, 1]
            ens_prob = (
                EFF_WEIGHT * eff_prob
                + VIT_WEIGHT * vit_prob
                + CLIP_WEIGHT * clip_prob
            )
        return (
            ens_prob.detach().cpu().numpy() * 100.0,
            clip_prob.detach().cpu().numpy() * 100.0,
        )

    def _extract_primary_face(self, frame_rgb: np.ndarray) -> Image.Image | None:
        """Detect the largest face (or fallback to upper-center portrait crop)."""
        fh, fw = frame_rgb.shape[:2]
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
                    return Image.fromarray(crop)

        # Fallback: upper-center portrait crop (zooms into subject in vertical reels)
        y1, y2 = int(fh * 0.12), int(fh * 0.65)
        x1, x2 = int(fw * 0.18), int(fw * 0.82)
        crop = frame_rgb[y1:y2, x1:x2]
        return Image.fromarray(crop) if crop.size > 0 else None

    def analyze_video(self, video_path: str | Path, num_frames: int = 12) -> dict:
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
            face_crops = []
            face_indices = []
            timestamps = []

            for idx in indices:
                cap.set(cv2.CAP_PROP_POS_FRAMES, int(idx))
                ok, frame_bgr = cap.read()
                if not ok or frame_bgr is None:
                    continue
                frame_rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
                pos = len(frames_pil)
                frames_pil.append(Image.fromarray(frame_rgb))
                face_img = self._extract_primary_face(frame_rgb)
                if face_img is not None:
                    face_crops.append(face_img)
                    face_indices.append(pos)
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

        mean_ai = float(np.mean(frame_probs_list))
        peak_ai = float(np.max(frame_probs_list))
        ai_frames = sum(1 for p in frame_probs_list if p >= ENSEMBLE_THRESHOLD * 100.0)
        ai_ratio = ai_frames / len(frame_probs_list)

        # Flag as AI/Deepfake if average is high, OR if localized peak + temporal instability
        is_ai = (
            (mean_ai >= ENSEMBLE_THRESHOLD * 100.0)
            or (peak_ai >= 60.0 and (flicker >= 10.0 or consistency_score <= 55.0))
            or (peak_ai >= 70.0 and ai_ratio >= 0.15)
        )

        return {
            "prediction": "AI_GENERATED" if is_ai else "REAL",
            "mean_ai_probability": round(mean_ai, 2),
            "peak_ai_probability": round(peak_ai, 2),
            "real_probability": round(100.0 - mean_ai, 2),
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
