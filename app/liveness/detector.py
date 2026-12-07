"""Liveness ensemble: load both models once, score frames.

Replaces legacy LivenessDetection.run_liveliness_model / run. The models are loaded once per
worker process (see celery_app's worker_process_init hook) and kept in eval mode.
"""

import logging
import time
from dataclasses import dataclass
from pathlib import Path
from statistics import median

import numpy as np
import torch

from app.liveness.encoders import ENCODERS

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class ModelSpec:
    name: str  # weight file prefix, e.g. densenet121_focal
    encoder: str  # key in ENCODERS

    def weight_file(self, models_dir: Path) -> Path:
        return models_dir / f"{self.name}_model_epoch_best.pth"


# The legacy ensemble (densenet121_focal.yaml, se_resnext50_focal.yaml): input 800, batch 8.
DEFAULT_MODELS = (
    ModelSpec("densenet121_focal", "densenet121"),
    ModelSpec("se_resnext50_focal", "se_resnext50"),
)


class ModelsMissing(RuntimeError):
    """A trained weight file is not where MODELS_DIR says it should be."""


@dataclass
class Prediction:
    frame_spoof: list[float]  # ensemble spoof probability per frame (0 = live, 1 = spoof)
    per_model_median: dict[str, float]  # each model's median spoof probability
    inference_ms: float

    @property
    def spoof_score(self) -> float:
        return float(median(self.frame_spoof))

    @property
    def liveness_score(self) -> float:
        return 1.0 - self.spoof_score


class LivenessDetector:
    def __init__(
        self,
        models_dir: str | Path,
        device: str = "cpu",
        batch_size: int = 1,
        flip_tta: bool = False,
        specs: tuple[ModelSpec, ...] = DEFAULT_MODELS,
        load_weights: bool = True,
    ):
        self.device = torch.device(device)
        self.batch_size = max(1, batch_size)
        self.flip_tta = flip_tta
        self.models: dict[str, torch.nn.Module] = {}
        models_dir = Path(models_dir)
        start = time.perf_counter()
        for spec in specs:
            model = ENCODERS[spec.encoder](out_features=1)
            if load_weights:
                path = spec.weight_file(models_dir)
                if not path.is_file():
                    raise ModelsMissing(f"liveness model weights not found: {path}")
                checkpoint = torch.load(path, map_location="cpu", weights_only=True)
                model.load_state_dict(checkpoint["state_dict"])
            # channels_last: ~40% faster on CPU for these CNNs, outputs unchanged (measured drift <= 1e-7).
            self.models[spec.name] = model.to(self.device, memory_format=torch.channels_last).eval()
        logger.info(
            "Liveness models loaded (%s) on %s in %.0fms",
            ", ".join(self.models),
            self.device,
            (time.perf_counter() - start) * 1000,
        )

    @torch.inference_mode()
    def _spoof_probabilities(self, model: torch.nn.Module, frames: np.ndarray) -> np.ndarray:
        out = []
        for i in range(0, len(frames), self.batch_size):
            batch = torch.from_numpy(frames[i : i + self.batch_size]).to(self.device)
            batch = batch.contiguous(memory_format=torch.channels_last)
            prob = torch.sigmoid(model(batch).view(-1))
            if self.flip_tta:
                prob = (prob + torch.sigmoid(model(torch.flip(batch, dims=[3])).view(-1))) / 2
            out.append(prob.float().cpu().numpy())
        return np.concatenate(out)

    def predict(self, frames: list[np.ndarray]) -> Prediction:
        if not frames:
            raise ValueError("no frames to score")
        stacked = np.stack(frames)
        start = time.perf_counter()
        per_model = {name: self._spoof_probabilities(m, stacked) for name, m in self.models.items()}
        ensemble = sum(per_model.values()) / len(per_model)
        return Prediction(
            frame_spoof=[round(float(p), 6) for p in ensemble],
            per_model_median={name: round(float(np.median(p)), 6) for name, p in per_model.items()},
            inference_ms=(time.perf_counter() - start) * 1000,
        )


_detector: LivenessDetector | None = None


def get_detector() -> LivenessDetector:
    """The process-wide detector, built from settings on first use."""
    global _detector
    if _detector is None:
        from app.config import settings

        if settings.TORCH_NUM_THREADS > 0:
            torch.set_num_threads(settings.TORCH_NUM_THREADS)
        _detector = LivenessDetector(
            models_dir=settings.models_path(),
            device=settings.DEVICE,
            batch_size=settings.BATCH_SIZE,
            flip_tta=settings.FLIP_TTA,
        )
    return _detector


def reset_detector() -> None:
    global _detector
    _detector = None
