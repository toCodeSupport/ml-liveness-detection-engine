"""Pydantic data schemas for ML Liveness Detection Engine."""

from typing import Any

from pydantic import BaseModel, Field


class LivenessPayload(BaseModel):
    """Input payload for liveness detection task."""

    image_base64: str | None = Field(default=None, description="Base64 encoded snapshot or face image")
    image_url: str | None = Field(default=None, description="HTTP/HTTPS or file URL for face image")
    video_base64: str | None = Field(default=None, description="Base64 encoded video clip")
    video_url: str | None = Field(default=None, description="HTTP/HTTPS or file URL for video clip")
    media_base64: str | None = Field(default=None, description="Generic base64 encoded media (video or image)")
    media_url: str | None = Field(default=None, description="Generic media URL (video or image)")
    num_frame_samples: int = Field(default=10, ge=1, le=100, description="Number of video frames to sample")
    threshold: float = Field(default=50.0, ge=0.0, le=100.0, description="Liveness score cutoff percentage")
    extra: dict[str, Any] = Field(default_factory=dict, description="Additional custom metadata")


class LivenessResult(BaseModel):
    """Output result schema for liveness detection task."""

    job_id: str
    status: str = "completed"
    message: str = "welcome to ml-liveness-detection-engine"
    is_live: bool = True
    liveness_score: float = 100.0
    threshold: float = 50.0
    details: dict[str, Any] = Field(default_factory=dict)
