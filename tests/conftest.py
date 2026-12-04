"""Pytest configuration and test fixtures for ML Liveness Detection Engine."""

import os
from pathlib import Path

import cv2
import numpy as np
import pytest

# Ensure SQLite in-memory DB is used for testing
os.environ["DATABASE_URL"] = "sqlite:///:memory:"
os.environ["APP_ENV"] = "test"


@pytest.fixture
def sample_face_image_bgr() -> np.ndarray:
    """Generate a synthetic 400x400 face-like test image."""
    img = np.full((400, 400, 3), 200, dtype=np.uint8)
    # Draw face oval
    cv2.ellipse(img, (200, 200), (120, 160), 0, 0, 360, (180, 150, 120), -1)
    # Eyes
    cv2.circle(img, (150, 160), 15, (50, 50, 50), -1)
    cv2.circle(img, (250, 160), 15, (50, 50, 50), -1)
    # Mouth
    cv2.ellipse(img, (200, 260), (40, 15), 0, 0, 180, (50, 50, 200), -1)
    return img


@pytest.fixture
def sample_test_video(tmp_path: Path, sample_face_image_bgr: np.ndarray) -> str:
    """Create a temporary 5-frame video file for testing."""
    video_path = str(tmp_path / "test_liveness.mp4")
    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    out = cv2.VideoWriter(video_path, fourcc, 10.0, (400, 400))
    for i in range(5):
        frame = sample_face_image_bgr.copy()
        # Slightly alter brightness per frame to simulate video motion
        frame = cv2.convertScaleAbs(frame, alpha=1.0, beta=i * 2)
        out.write(frame)
    out.release()
    return video_path
