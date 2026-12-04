"""Unit tests for LivenessDetectorEngine and LivenessTransform."""

import numpy as np
import torch

from app.core.detector import LivenessDetectorEngine
from app.core.transforms import LivenessTransform


def test_liveness_transform(sample_face_image_bgr: np.ndarray):
    transform = LivenessTransform(input_size=224)
    norm_frame = sample_face_image_bgr.astype(np.float32) / 255.0
    tensor = transform(norm_frame)

    assert isinstance(tensor, torch.Tensor)
    assert tensor.shape == (3, 224, 224)
    assert tensor.dtype == torch.float32


def test_detector_predict_image(sample_face_image_bgr: np.ndarray):
    detector = LivenessDetectorEngine(device="cpu")
    assert len(detector.models) > 0

    res = detector.predict_image(sample_face_image_bgr, threshold=50.0)
    assert "liveness_score" in res
    assert "spoof_score" in res
    assert "is_live" in res
    assert "classification" in res
    assert res["media_type"] == "image"
    assert res["frames_processed"] == 1
    assert 0.0 <= res["liveness_score"] <= 100.0
    assert 0.0 <= res["spoof_score"] <= 1.0


def test_detector_predict_video(sample_test_video: str):
    detector = LivenessDetectorEngine(device="cpu")
    res = detector.predict_video(sample_test_video, num_frame_samples=3, threshold=50.0)

    assert res["media_type"] == "video"
    assert res["frames_processed"] == 3
    assert len(res["frame_probabilities"]) == 3
    assert isinstance(res["is_live"], bool)
