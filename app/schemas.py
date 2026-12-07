"""Pydantic data schemas for ML Liveness Detection Engine.

Inputs: the backend (AIENDORSE ML_ORCHESTRATOR LivenessAdapter) sends file_path (the selfie
video on shared storage). The orchestrator replaces big base64 fields with files on shared
storage before queueing (video_base64 -> file_path + video_url, image_base64 -> image_path +
file_path + image_url), so *_url fields may hold local paths as well as http(s) URLs.

Scores in the result are 0-1 fractions (liveness_score, spoof_score) plus liveness_percent
(0-100). The backend converts fractions to percentages, and it reads any value <= 1 as a
fraction, so a percentage must never be sent in liveness_score.
"""

from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator

MediaKind = Literal["image", "video"]


class LivenessPayload(BaseModel):
    """Input payload for liveness detection task."""

    model_config = ConfigDict(extra="ignore")

    file_path: str | None = Field(default=None, description="Image or video on shared storage")
    video_path: str | None = Field(default=None, description="Video on shared storage")
    image_path: str | None = Field(default=None, description="Image on shared storage")
    image_base64: str | None = Field(default=None, description="Base64 encoded snapshot or face image")
    image_url: str | None = Field(default=None, description="HTTP/HTTPS or file URL for face image")
    video_base64: str | None = Field(default=None, description="Base64 encoded video clip")
    video_url: str | None = Field(default=None, description="HTTP/HTTPS or file URL for video clip")
    media_base64: str | None = Field(default=None, description="Generic base64 encoded media (video or image)")
    media_url: str | None = Field(default=None, description="Generic media URL (video or image)")
    media_type: MediaKind | None = Field(default=None, description="Override image/video detection")
    num_frame_samples: int | None = Field(default=None, ge=1, le=100, description="Video frames to score")
    threshold: float | None = Field(default=None, ge=0.0, le=100.0, description="Liveness percentage for is_live")
    extra: dict[str, Any] = Field(default_factory=dict, description="Additional custom metadata")

    @model_validator(mode="after")
    def _has_media(self):
        if not any(
            (
                self.file_path,
                self.video_path,
                self.image_path,
                self.image_base64,
                self.image_url,
                self.video_base64,
                self.video_url,
                self.media_base64,
                self.media_url,
            )
        ):
            raise ValueError("payload has no image or video (file_path, video_url, image_base64, ...)")
        return self


class LivenessResult(BaseModel):
    """Output result of a liveness detection task."""

    job_id: str
    status: str = "completed"
    message: str = ""
    is_live: bool
    liveness_score: float  # 0-1: 1 - median(frame spoof probability)
    spoof_score: float  # 0-1: median(frame spoof probability)
    liveness_percent: float  # 0-100, what the backend stores as AppIdVer.spoof_score
    threshold: float  # liveness percentage needed for is_live
    media_type: MediaKind
    frames_evaluated: int
    frame_probabilities: list[float]  # ensemble spoof probability per frame
    details: dict[str, Any] = Field(default_factory=dict)
