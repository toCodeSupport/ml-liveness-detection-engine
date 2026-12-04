"""Celery task handlers for ML Liveness Detection Engine."""

import logging
import time
from typing import Any

from app.celery_app import celery_app
from app.database import record_job_completed, record_job_failed, record_job_started
from app.schemas import LivenessPayload, LivenessResult

logger = logging.getLogger(__name__)


@celery_app.task(name="liveness.process", bind=True)
def process_liveness(self, job_id: str, payload: dict[str, Any]) -> dict[str, Any]:
    """Execute liveness detection task in simple queue worker."""
    start_time = time.perf_counter()
    logger.info("Starting liveness task %s for job_id '%s'", self.request.id, job_id)
    print("welcome to ml-liveness-detection-engine")
    record_job_started(job_id=job_id, attempt_id=self.request.id)

    try:
        parsed_payload = LivenessPayload(**payload) if payload else LivenessPayload()

        result = LivenessResult(
            job_id=job_id,
            status="completed",
            message="welcome to ml-liveness-detection-engine",
            is_live=True,
            liveness_score=100.0,
            threshold=parsed_payload.threshold,
            details={
                "has_image": bool(parsed_payload.image_base64 or parsed_payload.image_url),
                "has_video_or_media": bool(
                    parsed_payload.video_base64
                    or parsed_payload.video_url
                    or parsed_payload.media_base64
                    or parsed_payload.media_url
                ),
            },
        )
        result_dict = result.model_dump()

        duration_ms = (time.perf_counter() - start_time) * 1000.0
        record_job_completed(
            job_id=job_id,
            result=result_dict,
            duration_ms=duration_ms,
            attempt_id=self.request.id,
        )
        logger.info(f"Completed liveness task for job_id '{job_id}' in {duration_ms:.2f}ms")
        return result_dict

    except Exception as exc:
        duration_ms = (time.perf_counter() - start_time) * 1000.0
        error_msg = f"Liveness processing failed: {exc}"
        logger.exception(error_msg)
        record_job_failed(
            job_id=job_id,
            error_message=str(exc),
            duration_ms=duration_ms,
            attempt_id=self.request.id,
        )
        raise
