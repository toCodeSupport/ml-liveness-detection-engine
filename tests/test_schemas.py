"""Unit tests for Pydantic input/output schemas."""

from app.schemas import LivenessPayload, LivenessResult


def test_liveness_payload_valid():
    payload = LivenessPayload(image_base64="dGVzdA==", threshold=45.0)
    assert payload.image_base64 == "dGVzdA=="
    assert payload.threshold == 45.0
    assert payload.num_frame_samples == 10


def test_liveness_result_valid():
    result = LivenessResult(
        job_id="test-job-123",
        status="completed",
        message="welcome to ml-liveness-detection-engine",
        is_live=True,
        liveness_score=100.0,
    )
    assert result.is_live is True
    assert result.liveness_score == 100.0
    assert result.message == "welcome to ml-liveness-detection-engine"
