"""Pydantic schemas for ML Liveness Detection Engine requests and responses."""

from pydantic import BaseModel, Field, model_validator


class LivenessPayload(BaseModel):
    """Input payload for liveness anti-spoofing detection."""

    image_base64: str | None = Field(default=None, description="Base64 encoded snapshot or face image")
    image_url: str | None = Field(default=None, description="HTTP/HTTPS or file URL for face image")
    video_base64: str | None = Field(default=None, description="Base64 encoded video clip")
    video_url: str | None = Field(default=None, description="HTTP/HTTPS or file URL for video clip")
    media_base64: str | None = Field(default=None, description="Generic base64 encoded media (video or image)")
    media_url: str | None = Field(default=None, description="Generic media URL (video or image)")

    num_frame_samples: int = Field(default=10, ge=1, le=100, description="Number of video frames to sample")
    threshold: float = Field(
        default=50.0, ge=0.0, le=100.0, description="Liveness score cutoff percentage (>= threshold is LIVE)"
    )
    return_frame_probabilities: bool = Field(
        default=True, description="Whether to include per-frame spoof probabilities"
    )

    @model_validator(mode="after")
    def validate_inputs(self) -> LivenessPayload:
        has_media = any(
            [
                self.image_base64,
                self.image_url,
                self.video_base64,
                self.video_url,
                self.media_base64,
                self.media_url,
            ]
        )
        if not has_media:
            raise ValueError(
                "Liveness detection requires at least one of 'media_base64', 'video_base64', 'image_base64', "
                "'media_url', 'video_url', or 'image_url'."
            )
        return self


class LivenessResult(BaseModel):
    """Output result schema for liveness anti-spoofing detection."""

    job_id: str
    status: str = "completed"
    is_live: bool = Field(description="True if live person, False if spoof attack (print, replay, mask)")
    liveness_score: float = Field(ge=0.0, le=100.0, description="Score in 0..100 (higher = more likely real/live)")
    spoof_score: float = Field(ge=0.0, le=1.0, description="Spoof probability in 0..1 (higher = more likely fake)")
    classification: str = Field(description="'REAL' or 'SPOOF'")
    confidence: float = Field(ge=0.0, le=1.0, description="Decision confidence measure")
    media_type: str = Field(description="'image' or 'video'")
    frames_processed: int = Field(default=1, description="Number of frames analyzed")
    frame_probabilities: list[float] = Field(default_factory=list, description="Per-frame spoof probabilities")
    models_used: list[str] = Field(default_factory=list, description="Neural network architectures in ensemble")
    duration_ms: float = Field(default=0.0, description="Inference runtime in milliseconds")
    error: str | None = None
