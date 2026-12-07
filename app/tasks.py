"""Celery task handlers for ML Liveness Detection Engine."""

import logging
import time
from typing import Any

from pydantic import ValidationError

from app.celery_app import celery_app
from app.config import settings
from app.database import record_job_completed, record_job_failed, record_job_started
from app.inputs import resolve_media
from app.liveness.detector import ModelsMissing, get_detector
from app.liveness.frames import load_image_frame, sample_video_frames
from app.schemas import LivenessPayload, LivenessResult

logger = logging.getLogger(__name__)

# Failures caused by the job itself (bad payload or media) or by missing model files: logged as
# one line, without a traceback. Anything else is a bug and keeps its traceback.
EXPECTED_ERRORS = (ValueError, ModelsMissing)


def run_liveness(job_id: str, payload: dict[str, Any]) -> dict[str, Any]:
    """Validate the payload, read frames, score them with the ensemble and build the result."""
    try:
        p = LivenessPayload(**(payload or {}))
    except ValidationError as exc:
        raise ValueError(f"invalid liveness payload: {exc.errors(include_url=False)}") from exc

    detector = get_detector()
    threshold = p.threshold if p.threshold is not None else settings.DEFAULT_THRESHOLD
    num_samples = p.num_frame_samples or settings.DEFAULT_NUM_FRAME_SAMPLES

    t0 = time.perf_counter()
    with resolve_media(p) as media:
        if media.kind == "image":
            frames = load_image_frame(media.path, settings.INPUT_SIZE)
        else:
            frames = sample_video_frames(media.path, num_samples, settings.INPUT_SIZE)
    decode_ms = (time.perf_counter() - t0) * 1000

    prediction = detector.predict(frames)
    liveness = round(prediction.liveness_score, 6)
    percent = round(liveness * 100.0, 4)
    is_live = percent >= threshold

    return LivenessResult(
        job_id=job_id,
        message="live" if is_live else "possible spoof",
        is_live=is_live,
        liveness_score=liveness,
        spoof_score=round(prediction.spoof_score, 6),
        liveness_percent=percent,
        threshold=threshold,
        media_type=media.kind,
        frames_evaluated=len(frames),
        frame_probabilities=prediction.frame_spoof,
        details={
            "models": prediction.per_model_median,
            "media_origin": media.origin,
            "media_bytes": media.size_bytes,
            "decode_ms": round(decode_ms, 1),
            "inference_ms": round(prediction.inference_ms, 1),
            "flip_tta": detector.flip_tta,
        },
    ).model_dump()


@celery_app.task(name="liveness.process", bind=True, throws=EXPECTED_ERRORS)
def process_liveness(self, job_id: str, payload: dict[str, Any]) -> dict[str, Any]:
    """Liveness job: report start, score the media, report completion or failure."""
    start_time = time.perf_counter()
    logger.info("Starting liveness task %s for job_id '%s'", self.request.id, job_id)
    record_job_started(job_id=job_id, attempt_id=self.request.id)

    try:
        result = run_liveness(job_id, payload)
    except Exception as exc:
        duration_ms = (time.perf_counter() - start_time) * 1000.0
        if isinstance(exc, EXPECTED_ERRORS):
            logger.warning("Liveness failed for job_id '%s': %s", job_id, exc)
        else:
            logger.exception("Liveness failed for job_id '%s'", job_id)
        record_job_failed(job_id=job_id, error_message=str(exc), duration_ms=duration_ms, attempt_id=self.request.id)
        raise

    duration_ms = (time.perf_counter() - start_time) * 1000.0
    record_job_completed(job_id=job_id, result=result, duration_ms=duration_ms, attempt_id=self.request.id)
    logger.info(
        "Completed liveness for job_id '%s' in %.0fms (decode %.0fms, inference %.0fms): "
        "live=%s liveness=%.2f%% frames=%d",
        job_id,
        duration_ms,
        result["details"]["decode_ms"],
        result["details"]["inference_ms"],
        result["is_live"],
        result["liveness_percent"],
        result["frames_evaluated"],
    )
    return result
