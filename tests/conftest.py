"""Pytest configuration and test fixtures for ML Liveness Detection Engine."""

import os

import cv2
import numpy as np
import pytest
from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker

# Ensure SQLite in-memory DB is used for testing
os.environ["DATABASE_URL"] = "sqlite:///:memory:"
os.environ["APP_ENV"] = "test"

from app.config import settings
from app.liveness import detector as detector_module
from app.liveness.detector import LivenessDetector
from app.models import Base


@pytest.fixture
def test_db_session():
    """Create a temporary in-memory database session for tests."""
    engine = create_engine("sqlite:///:memory:", connect_args={"check_same_thread": False})
    Base.metadata.create_all(bind=engine)
    TestingSessionLocal = sessionmaker(autocommit=False, autoflush=False, bind=engine)
    session = TestingSessionLocal()
    try:
        yield session
    finally:
        session.close()


def write_video(path, frames=30, size=(96, 64), fourcc="mp4v"):
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*fourcc), 15, size)
    for i in range(frames):
        img = np.full((size[1], size[0], 3), (i * 8) % 256, dtype=np.uint8)
        writer.write(img)
    writer.release()
    return path


@pytest.fixture
def shared(tmp_path, monkeypatch):
    """Shared storage with a short video and an image; small input size so models run fast."""
    monkeypatch.setattr(settings, "ALLOWED_INPUT_ROOTS", str(tmp_path))
    monkeypatch.setattr(settings, "TEMP_DIR", str(tmp_path / "tmp"))
    monkeypatch.setattr(settings, "INPUT_SIZE", 64)
    write_video(tmp_path / "selfie.mp4")
    cv2.imwrite(str(tmp_path / "selfie.jpg"), np.full((64, 64, 3), 128, dtype=np.uint8))
    return tmp_path


@pytest.fixture
def untrained_detector(monkeypatch):
    """The real ensemble architecture with random weights (the trained weights are not in git)."""
    det = LivenessDetector(models_dir="unused", load_weights=False)
    monkeypatch.setattr(detector_module, "_detector", det)
    yield det
    detector_module.reset_detector()
