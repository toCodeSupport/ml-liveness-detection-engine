"""Unit tests for Pydantic input/output schemas."""

import pytest
from pydantic import ValidationError

from app.schemas import LivenessPayload, LivenessResult


def test_backend_payload_is_accepted():
    """What the AIENDORSE LivenessAdapter sends."""
    p = LivenessPayload(file_path="/data/disk1/7/selfie.webm")
    assert p.file_path == "/data/disk1/7/selfie.webm"
    assert p.num_frame_samples is None and p.threshold is None


def test_orchestrator_offloaded_payload_is_accepted():
    p = LivenessPayload(file_path="/data/common/inputs/j_video.mp4", video_url="/data/common/inputs/j_video.mp4")
    assert p.video_url == p.file_path


@pytest.mark.parametrize(
    "payload,error",
    [
        ({}, "no image or video"),
        ({"file_path": "/a.mp4", "threshold": 150}, "less than or equal"),
        ({"file_path": "/a.mp4", "num_frame_samples": 0}, "greater than or equal"),
        ({"file_path": "/a.mp4", "media_type": "audio"}, "image"),
    ],
)
def test_invalid_payloads_are_rejected(payload, error):
    with pytest.raises(ValidationError, match=error):
        LivenessPayload(**payload)


def test_result_requires_real_values():
    with pytest.raises(ValidationError):
        LivenessResult(job_id="j")
    r = LivenessResult(
        job_id="j",
        is_live=False,
        liveness_score=0.2,
        spoof_score=0.8,
        liveness_percent=20.0,
        threshold=50.0,
        media_type="video",
        frames_evaluated=10,
        frame_probabilities=[0.8] * 10,
    )
    assert r.liveness_score == 0.2
