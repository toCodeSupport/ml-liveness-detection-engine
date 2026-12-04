"""Image transformations and preprocessing pipeline for liveness detection."""

from typing import Any

import cv2
import numpy as np
import torch


class Compose:
    """Compose multiple transform callables sequentially."""

    def __init__(self, transforms: list[Any]) -> None:
        self.transforms = transforms

    def __call__(self, image: np.ndarray) -> Any:
        for t in self.transforms:
            image = t(image)
        return image


class Resize:
    """Resize image to square (size, size)."""

    def __init__(self, size: int) -> None:
        self.size = size

    def __call__(self, image: np.ndarray) -> np.ndarray:
        return cv2.resize(image, (self.size, self.size))


class Normalize:
    """Normalize image pixels using ImageNet mean and std."""

    def __init__(self, mean: list[float] | None = None, std: list[float] | None = None) -> None:
        self.mean = np.array(mean or [0.485, 0.456, 0.406], dtype=np.float32)
        self.std = np.array(std or [0.229, 0.224, 0.225], dtype=np.float32)

    def __call__(self, image: np.ndarray) -> np.ndarray:
        return (image - self.mean) / self.std


class ToTensor:
    """Convert HWC numpy array to CHW PyTorch float tensor."""

    def __call__(self, image: np.ndarray) -> torch.Tensor:
        transposed = image.transpose((2, 0, 1))
        return torch.from_numpy(transposed).float()


class LivenessTransform:
    """Standard evaluation pipeline for face anti-spoofing."""

    def __init__(self, input_size: int = 800) -> None:
        self.pipeline = Compose(
            [
                Resize(input_size),
                Normalize(),
                ToTensor(),
            ]
        )

    def __call__(self, image: np.ndarray) -> torch.Tensor:
        return self.pipeline(image)
