"""Unit tests for Celery task handlers."""

import base64

import cv2
import numpy as np
import pytest

from app.celery_app import celery_app
from app.tasks import process_liveness


def test_celery_task_registration():
    registered = celery_app.tasks.keys()
    assert "liveness.process" in registered


def test_process_liveness_with_image_base64(sample_face_image_bgr: np.ndarray):
    # Encode face image to JPEG base64
    _, buf = cv2.imencode(".jpg", sample_face_image_bgr)
    b64 = base64.b64encode(buf).decode("utf-8")

    payload = {
        "image_base64": b64,
        "threshold": 50.0,
    }

    result = process_liveness(job_id="job-image-test", payload=payload)
    assert result["status"] == "completed"
    assert result["job_id"] == "job-image-test"
    assert result["media_type"] == "image"
    assert "liveness_score" in result
    assert "is_live" in result


def test_process_liveness_with_video(sample_test_video: str):
    with open(sample_test_video, "rb") as f:
        vid_b64 = base64.b64encode(f.read()).decode("utf-8")

    payload = {
        "video_base64": vid_b64,
        "num_frame_samples": 3,
        "threshold": 50.0,
    }

    result = process_liveness(job_id="job-video-test", payload=payload)
    assert result["status"] == "completed"
    assert result["media_type"] == "video"
    assert result["frames_processed"] == 3


def test_process_liveness_invalid_payload():
    with pytest.raises(ValueError):
        process_liveness(job_id="job-err", payload={})
