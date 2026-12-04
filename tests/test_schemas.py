"""Unit tests for Pydantic input/output schemas."""

import pytest
from pydantic import ValidationError

from app.schemas import LivenessPayload, LivenessResult


def test_liveness_payload_valid():
    payload = LivenessPayload(image_base64="dGVzdA==", threshold=45.0)
    assert payload.image_base64 == "dGVzdA=="
    assert payload.threshold == 45.0
    assert payload.num_frame_samples == 10


def test_liveness_payload_empty_fails():
    with pytest.raises(ValidationError) as exc:
        LivenessPayload()
    assert "at least one of" in str(exc.value)


def test_liveness_result_valid():
    result = LivenessResult(
        job_id="test-job-123",
        status="completed",
        is_live=True,
        liveness_score=85.5,
        spoof_score=0.145,
        classification="REAL",
        confidence=0.71,
        media_type="image",
        frames_processed=1,
        frame_probabilities=[0.145],
        models_used=["densenet121_focal", "se_resnext50_focal"],
        duration_ms=120.5,
    )
    assert result.is_live is True
    assert result.liveness_score == 85.5
    assert result.classification == "REAL"
