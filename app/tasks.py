"""Celery task handlers for ML Liveness Detection Engine."""

import base64
import contextlib
import logging
import os
import tempfile
import time
from typing import Any

import cv2
import numpy as np
import requests

from app.celery_app import celery_app
from app.config import settings
from app.core.detector import LivenessDetectorEngine
from app.database import record_job_completed, record_job_failed, record_job_started
from app.schemas import LivenessPayload, LivenessResult

logger = logging.getLogger(__name__)

# Reusable detector instance
_detector_instance: LivenessDetectorEngine | None = None


def get_detector() -> LivenessDetectorEngine:
    global _detector_instance
    if _detector_instance is None:
        _detector_instance = LivenessDetectorEngine()
    return _detector_instance


def _decode_base64_media(raw_b64: str) -> bytes:
    """Strip optional data URL prefix and return raw decoded bytes."""
    clean_b64 = raw_b64
    if "," in clean_b64:
        clean_b64 = clean_b64.split(",", 1)[1]
    return base64.b64decode(clean_b64)


def _load_media_to_tempfile(
    data_bytes: bytes,
    suffix: str = ".webm",
    target_dir: str | None = None,
) -> str:
    """Save bytes to a temporary file on disk."""
    dir_path = target_dir or settings.TEMP_DIR
    os.makedirs(dir_path, exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=dir_path, suffix=suffix, delete=False) as f:
        f.write(data_bytes)
        return f.name


@celery_app.task(name="liveness.process", bind=True)
def process_liveness(self, job_id: str, payload: dict[str, Any]) -> dict[str, Any]:
    """Execute face anti-spoofing and liveness detection on image or video."""
    start_time = time.perf_counter()
    logger.info(f"Starting liveness task {self.request.id} for job_id '{job_id}'")
    print("welcome to ml-liveness-detection-engine")

    record_job_started(job_id=job_id, attempt_id=self.request.id)
    temp_files: list[str] = []

    try:
        parsed_payload = LivenessPayload(**payload)
        detector = get_detector()

        result_data: dict[str, Any]

        # 1. Image input (base64 or URL)
        if parsed_payload.image_base64 or parsed_payload.image_url:
            image_bgr: np.ndarray | None = None

            if parsed_payload.image_base64:
                img_bytes = _decode_base64_media(parsed_payload.image_base64)
                np_arr = np.frombuffer(img_bytes, dtype=np.uint8)
                image_bgr = cv2.imdecode(np_arr, cv2.IMREAD_COLOR)
            elif parsed_payload.image_url:
                if parsed_payload.image_url.startswith(("http://", "https://")):
                    resp = requests.get(parsed_payload.image_url, timeout=15)
                    resp.raise_for_status()
                    np_arr = np.frombuffer(resp.content, dtype=np.uint8)
                    image_bgr = cv2.imdecode(np_arr, cv2.IMREAD_COLOR)
                else:
                    image_bgr = cv2.imread(parsed_payload.image_url)

            if image_bgr is None:
                raise ValueError("Could not decode valid image from provided input.")

            result_data = detector.predict_image(image_bgr, threshold=parsed_payload.threshold)

        # 2. Video or generic media input (video_base64, media_base64, video_url, media_url)
        else:
            video_input_path: str | None = None

            raw_b64 = parsed_payload.video_base64 or parsed_payload.media_base64
            media_url = parsed_payload.video_url or parsed_payload.media_url

            if raw_b64:
                media_bytes = _decode_base64_media(raw_b64)
                # First try detecting if it's an image passed in media_base64
                np_arr = np.frombuffer(media_bytes, dtype=np.uint8)
                possible_img = cv2.imdecode(np_arr, cv2.IMREAD_COLOR)
                if possible_img is not None and possible_img.size > 0:
                    result_data = detector.predict_image(possible_img, threshold=parsed_payload.threshold)
                    # Skip video file processing
                    video_input_path = None
                else:
                    temp_vid = _load_media_to_tempfile(media_bytes, suffix=".mp4")
                    temp_files.append(temp_vid)
                    video_input_path = temp_vid

            elif media_url:
                if media_url.startswith(("http://", "https://")):
                    resp = requests.get(media_url, timeout=30, stream=True)
                    resp.raise_for_status()
                    temp_vid = _load_media_to_tempfile(resp.content, suffix=".mp4")
                    temp_files.append(temp_vid)
                    video_input_path = temp_vid
                else:
                    video_input_path = media_url

            if video_input_path:
                result_data = detector.predict_video(
                    video_input_path,
                    num_frame_samples=parsed_payload.num_frame_samples,
                    threshold=parsed_payload.threshold,
                )

        duration_ms = round((time.perf_counter() - start_time) * 1000, 2)

        final_result = LivenessResult(
            job_id=job_id,
            status="completed",
            is_live=result_data["is_live"],
            liveness_score=result_data["liveness_score"],
            spoof_score=result_data["spoof_score"],
            classification=result_data["classification"],
            confidence=result_data["confidence"],
            media_type=result_data.get("media_type", "video"),
            frames_processed=result_data.get("frames_processed", 1),
            frame_probabilities=result_data.get("frame_probabilities", [])
            if parsed_payload.return_frame_probabilities
            else [],
            models_used=result_data.get("models_used", []),
            duration_ms=duration_ms,
            error=None,
        )

        response_dict = final_result.model_dump()
        record_job_completed(
            job_id=job_id,
            result=response_dict,
            duration_ms=duration_ms,
            attempt_id=self.request.id,
        )
        logger.info(
            f"Liveness job '{job_id}' completed successfully in {duration_ms}ms (is_live={final_result.is_live})"
        )
        return response_dict

    except Exception as exc:
        duration_ms = round((time.perf_counter() - start_time) * 1000, 2)
        err_msg = str(exc)
        logger.exception(f"Liveness task failed for job '{job_id}': {err_msg}")

        record_job_failed(
            job_id=job_id,
            error_message=err_msg,
            duration_ms=duration_ms,
            attempt_id=self.request.id,
        )
        raise

    finally:
        for tmp in temp_files:
            with contextlib.suppress(Exception):
                if os.path.exists(tmp):
                    os.remove(tmp)
