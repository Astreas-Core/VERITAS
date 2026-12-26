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
    """Frame-level + temporal consistency video deepfake analyzer."""

    def __init__(self, image_service: VeritasInference):
        self.svc = image_service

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
            timestamps = []

            for idx in indices:
                cap.set(cv2.CAP_PROP_POS_FRAMES, int(idx))
                ok, frame_bgr = cap.read()
                if not ok or frame_bgr is None:
                    continue
                frame_rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
                frames_pil.append(Image.fromarray(frame_rgb))
                ts = round(float(idx) / fps, 2) if fps > 0 else float(idx)
                timestamps.append(ts)
        finally:
            cap.release()

        if not frames_pil:
            raise ValueError("Could not decode any frames from the video.")

        tensors = torch.stack([IMAGE_TRANSFORM(img) for img in frames_pil], dim=0).to(DEVICE)

        with torch.inference_mode():
            eff_prob = F.softmax(self.svc.efficientnet(tensors), dim=1)[:, 1]
            vit_prob = F.softmax(self.svc.vit(tensors), dim=1)[:, 1]
            clip_prob = F.softmax(self.svc.clip(tensors), dim=1)[:, 1]

            ens_prob = (
                EFF_WEIGHT * eff_prob
                + VIT_WEIGHT * vit_prob
                + CLIP_WEIGHT * clip_prob
            )

        frame_probs = (ens_prob.detach().cpu().numpy() * 100.0).tolist()
        clip_probs = (clip_prob.detach().cpu().numpy() * 100.0).tolist()

        # Temporal consistency metrics
        if len(frame_probs) > 1:
            diffs = np.abs(np.diff(frame_probs))
            flicker = float(np.mean(diffs))
            volatility = float(np.std(frame_probs))
        else:
            flicker = 0.0
            volatility = 0.0

        consistency_score = max(0.0, min(100.0, 100.0 - (flicker * 2.2 + volatility * 1.4)))

        mean_ai = float(np.mean(frame_probs))
        peak_ai = float(np.max(frame_probs))
        ai_frames = sum(1 for p in frame_probs if p >= ENSEMBLE_THRESHOLD * 100.0)
        ai_ratio = ai_frames / len(frame_probs)

        is_ai = (mean_ai >= ENSEMBLE_THRESHOLD * 100.0) or (peak_ai >= 75.0 and ai_ratio >= 0.25)

        return {
            "prediction": "AI_GENERATED" if is_ai else "REAL",
            "mean_ai_probability": round(mean_ai, 2),
            "peak_ai_probability": round(peak_ai, 2),
            "real_probability": round(100.0 - mean_ai, 2),
            "temporal_consistency": round(consistency_score, 1),
            "temporal_flicker": round(flicker, 2),
            "ai_frame_ratio": round(ai_ratio * 100.0, 1),
            "sampled_frames": len(frame_probs),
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
                    "ai_prob": round(frame_probs[i], 2),
                    "clip_prob": round(clip_probs[i], 2),
                }
                for i in range(len(frame_probs))
            ],
        }
