"""Core Liveness Detection and Anti-Spoofing Inference Engine."""

import contextlib
import logging
import math
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import torch
import yaml

from app.config import settings
from app.core.nn import encoders
from app.core.transforms import LivenessTransform

logger = logging.getLogger(__name__)


class LivenessDetectorEngine:
    """Ensemble neural network engine for face anti-spoofing and liveness classification."""

    def __init__(
        self,
        config_files: list[str] | None = None,
        models_dir: str | Path | None = None,
        device: str | None = None,
    ) -> None:
        self.device = torch.device(device or settings.DEVICE)
        self.models_dir = Path(models_dir or settings.MODELS_DIR)
        if not self.models_dir.is_absolute():
            self.models_dir = Path(__file__).resolve().parent.parent.parent / self.models_dir

        self.configs: list[dict[str, Any]] = []
        self.models: list[torch.nn.Module] = []
        self.model_names: list[str] = []
        self.transforms: list[LivenessTransform] = []

        cfg_paths = config_files or [
            "densenet121_focal.yaml",
            "se_resnext50_focal.yaml",
        ]

        self._load_ensemble(cfg_paths)

    def _load_ensemble(self, cfg_paths: list[str]) -> None:
        """Instantiate models, load weights if present, and set to eval mode."""
        for cfg_item in cfg_paths:
            cfg_path = Path(cfg_item)
            if not cfg_path.is_absolute():
                cfg_path = self.models_dir / cfg_item

            if not cfg_path.exists():
                logger.warning(f"Liveness configuration file '{cfg_path}' not found, skipping.")
                continue

            try:
                with open(cfg_path, "r", encoding="utf-8") as f:
                    cfg = yaml.load(f, Loader=yaml.FullLoader)
            except (yaml.YAMLError, OSError) as e:
                logger.error(f"Failed to parse config '{cfg_path}': {e}")
                continue

            encoder_name = cfg.get("encoder")
            if not encoder_name or not hasattr(encoders, encoder_name):
                logger.warning(f"Encoder '{encoder_name}' not found in encoders module.")
                continue

            # Instantiate model
            encoder_fn = getattr(encoders, encoder_name)
            model = encoder_fn(device=self.device, out_features=cfg.get("out_features", 1), pretrained=False)

            # Attempt to load custom weights
            prefix = cfg.get("prefix", encoder_name)
            self._load_model_weights(model, prefix)

            model.eval()
            self.models.append(model)
            self.configs.append(cfg)
            self.model_names.append(prefix)
            self.transforms.append(LivenessTransform(input_size=cfg.get("input_size", 800)))

        logger.info(f"Initialized LivenessDetectorEngine with {len(self.models)} models: {self.model_names}")

    def _load_model_weights(self, model: torch.nn.Module, prefix: str) -> bool:
        """Locate and load .pth weights file if available."""
        weight_candidates = [
            self.models_dir / f"{prefix}_model_epoch_best.pth",
            self.models_dir / f"{prefix}.pth",
            Path("/app/models") / f"{prefix}_model_epoch_best.pth",
            Path("/app/models") / f"{prefix}.pth",
        ]

        for p in weight_candidates:
            if not p.exists():
                continue

            # Check if file is a Git LFS pointer text file (< 1000 bytes)
            if p.stat().st_size < 1000:
                with contextlib.suppress(OSError), open(p, "r", errors="ignore") as f:
                    header = f.read(128)
                    if "git-lfs" in header or "oid sha256" in header:
                        logger.info(f"Model weights '{p.name}' is a Git LFS pointer, using base weights.")
                        continue

            try:
                checkpoint = torch.load(p, map_location=self.device)
                state_dict = checkpoint.get("state_dict", checkpoint)
                model.load_state_dict(state_dict)
                logger.info(f"Loaded weights for '{prefix}' from {p}")
                return True
            except (RuntimeError, OSError) as e:
                logger.warning(f"Could not load weights from '{p}': {e}")

        logger.info(f"Running '{prefix}' with initialized weights.")
        return False

    @staticmethod
    def sample_video_frames(video_path: str, num_frame_samples: int = 10) -> list[np.ndarray]:
        """Extract uniformly sampled frames normalized to [0, 1] from a video file."""
        cap = cv2.VideoCapture(video_path)
        if not cap.isOpened():
            raise ValueError(f"Cannot open video file: {video_path}")

        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        if total_frames <= 0:
            # Fallback frame counting
            total_frames = 0
            while cap.isOpened():
                ret, _ = cap.read()
                if not ret:
                    break
                total_frames += 1
            cap.release()
            cap = cv2.VideoCapture(video_path)

        num_skip = max(1, math.ceil(total_frames / max(1, num_frame_samples)))
        frames: list[np.ndarray] = []
        frame_idx = 0

        while cap.isOpened():
            success, image = cap.read()
            if not success or image is None:
                break
            if frame_idx % num_skip == 0:
                frames.append(image.astype(np.float32) / 255.0)
                if len(frames) >= num_frame_samples:
                    break
            frame_idx += 1

        cap.release()
        if not frames:
            raise ValueError(f"No valid frames could be decoded from {video_path}")

        return frames

    def predict_frames(self, frames: list[np.ndarray]) -> dict[str, Any]:
        """Run ensemble inference on a list of normalized BGR frames."""
        if not frames:
            raise ValueError("Empty frame list passed to predict_frames")

        all_model_probabilities: list[np.ndarray] = []

        with torch.no_grad():
            for model, transform in zip(self.models, self.transforms):
                transformed_tensors = [transform(frame) for frame in frames]
                batch_tensor = torch.stack(transformed_tensors).to(self.device)

                # Forward pass
                logits = model(batch_tensor).view(-1)
                probabilities = torch.sigmoid(logits).cpu().numpy()
                all_model_probabilities.append(probabilities)

        if not all_model_probabilities:
            # Fallback if no models loaded
            ensemble_probs = np.zeros(len(frames), dtype=np.float32)
        else:
            ensemble_probs = np.mean(all_model_probabilities, axis=0)

        # Ensure array
        ensemble_probs = np.atleast_1d(ensemble_probs)

        # Spoof score: median probability across frames (0 = live, 1 = fake)
        spoof_score = float(np.median(ensemble_probs))
        # Liveness score: percentage (0..100) where 100 is fully live
        liveness_score = float(np.clip((1.0 - spoof_score) * 100.0, 0.0, 100.0))

        return {
            "spoof_score": round(spoof_score, 4),
            "liveness_score": round(liveness_score, 2),
            "frame_probabilities": [round(float(p), 4) for p in ensemble_probs.tolist()],
            "frames_processed": len(frames),
            "models_used": self.model_names,
        }

    def predict_image(self, image_bgr: np.ndarray, threshold: float = 50.0) -> dict[str, Any]:
        """Analyze a single still image for face spoofing."""
        normalized_frame = [image_bgr.astype(np.float32) / 255.0]
        result = self.predict_frames(normalized_frame)

        liveness_score = result["liveness_score"]
        is_live = liveness_score >= threshold
        confidence = round(abs(liveness_score - threshold) / max(threshold, 100.0 - threshold), 3)

        result.update(
            {
                "is_live": is_live,
                "classification": "REAL" if is_live else "SPOOF",
                "confidence": confidence,
                "media_type": "image",
            }
        )
        return result

    def predict_video(
        self,
        video_path: str,
        num_frame_samples: int = 10,
        threshold: float = 50.0,
    ) -> dict[str, Any]:
        """Analyze a video file by sampling frames across the duration."""
        frames = self.sample_video_frames(video_path, num_frame_samples=num_frame_samples)
        result = self.predict_frames(frames)

        liveness_score = result["liveness_score"]
        is_live = liveness_score >= threshold
        confidence = round(abs(liveness_score - threshold) / max(threshold, 100.0 - threshold), 3)

        result.update(
            {
                "is_live": is_live,
                "classification": "REAL" if is_live else "SPOOF",
                "confidence": confidence,
                "media_type": "video",
            }
        )
        return result
