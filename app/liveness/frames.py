"""Frame loading and preprocessing (legacy dataset_helper.VideoDatasetLoader and transform.Transforms).

Preprocessing matches what the models were trained with: OpenCV BGR frames scaled to 0-1,
squashed to input_size x input_size (no aspect-ratio crop), ImageNet mean/std normalisation.

Differences from the legacy code, all deliberate:
- No random horizontal flip at inference. Legacy test-time transforms flipped each frame with
  probability 0.5, so the same video could score differently on every run. flip_tta=True
  instead averages each frame with its flipped copy (deterministic, twice the compute).
- Frames are resized as they are read, so a long video is never held at full resolution.
- Skipped frames are grab()bed rather than decoded and converted.
"""

import math
from pathlib import Path

import cv2
import numpy as np

MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)


class FrameError(ValueError):
    """The media has no frames the model can use."""


def preprocess(image_bgr: np.ndarray, input_size: int) -> np.ndarray:
    """uint8 BGR HxWx3 -> float32 3xSxS, normalised like the legacy Transforms(train=False)."""
    # Scale before resizing, as the legacy loader did, so interpolation matches training exactly.
    image = cv2.resize(image_bgr.astype(np.float32) / 255.0, (input_size, input_size))
    image = (image - MEAN) / STD
    return np.ascontiguousarray(image.transpose(2, 0, 1))


def _frame_count(path: str) -> int:
    video = cv2.VideoCapture(path)
    try:
        count = int(video.get(cv2.CAP_PROP_FRAME_COUNT))
        if count > 0:
            return count
        # Containers such as browser-recorded WebM often carry no frame count: count by grabbing.
        count = 0
        while video.grab():
            count += 1
        return count
    finally:
        video.release()


def sample_video_frames(path: str | Path, num_samples: int, input_size: int) -> list[np.ndarray]:
    """Evenly spaced frames, the same indices the legacy loader picked."""
    path = str(path)
    probe = cv2.VideoCapture(path)
    opened = probe.isOpened()
    probe.release()
    if not opened:
        raise FrameError(f"cannot open video {path}")

    total = _frame_count(path)
    if total <= 0:
        raise FrameError(f"video {path} has no frames")
    step = max(1, math.ceil(total / num_samples))
    wanted = set(range(0, total, step))
    last = max(wanted)

    frames: list[np.ndarray] = []
    video = cv2.VideoCapture(path)
    try:
        for index in range(last + 1):
            if index in wanted:
                ok, image = video.read()
                if not ok:
                    break
                frames.append(preprocess(image, input_size))
            elif not video.grab():
                break
    finally:
        video.release()
    if not frames:
        raise FrameError(f"no frames could be decoded from video {path}")
    return frames


def load_image_frame(path: str | Path, input_size: int) -> list[np.ndarray]:
    image = cv2.imread(str(path), cv2.IMREAD_COLOR)
    if image is None:
        raise FrameError(f"cannot read image {path}")
    return [preprocess(image, input_size)]
