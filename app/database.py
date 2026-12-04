"""Centralized SQLAlchemy database session management and job recording operations."""

import logging
from collections.abc import Generator
from contextlib import contextmanager
from datetime import UTC, datetime
from typing import Any

import requests
from sqlalchemy import create_engine
from sqlalchemy.exc import SQLAlchemyError
from sqlalchemy.orm import Session, sessionmaker

from app.config import settings
from app.models import Job, JobAttempt, JobTimelineEvent

logger = logging.getLogger(__name__)

SessionLocal: sessionmaker[Session] | None = None
engine = None

if settings.DATABASE_URL:
    try:
        engine_kwargs: dict[str, Any] = {
            "pool_pre_ping": True,
        }
        if settings.DATABASE_URL.startswith("sqlite"):
            engine_kwargs["connect_args"] = {"check_same_thread": False}
        else:
            engine_kwargs["pool_size"] = 5
            engine_kwargs["max_overflow"] = 10
            engine_kwargs["pool_recycle"] = 3600

        engine = create_engine(settings.DATABASE_URL, **engine_kwargs)
        SessionLocal = sessionmaker(autocommit=False, autoflush=False, bind=engine)
        logger.info(f"Database session initialized with URL: {settings.DATABASE_URL}")
    except SQLAlchemyError as e:
        logger.warning(f"Could not initialize database engine for URL: {e}")


def utc_now() -> datetime:
    return datetime.now(UTC)


def _report_to_orchestrator(endpoint: str, payload: dict[str, Any], timeout: float = 5.0) -> bool:
    """Send job state update to orchestrator internal API to decouple worker from direct DB writes."""
    if not settings.ORCHESTRATOR_INTERNAL_URL:
        return False
    base_url = settings.ORCHESTRATOR_INTERNAL_URL.rstrip("/")
    url = f"{base_url}{endpoint}"
    headers: dict[str, str] = {
        "Content-Type": "application/json",
    }
    secret = getattr(settings, "INTERNAL_API_SECRET", None)
    if secret:
        headers["X-Internal-Token"] = secret
    try:
        resp = requests.post(url, json=payload, headers=headers, timeout=timeout)
        if resp.status_code in (200, 201):
            logger.info(f"Successfully reported job status to orchestrator via {url}")
            return True
        logger.warning(f"Orchestrator returned status {resp.status_code} for {url}: {resp.text}")
    except requests.RequestException as exc:
        logger.warning(f"Could not reach orchestrator at {url}: {exc}")
    return False


@contextmanager
def get_db_session() -> Generator[Session | None]:
    """Provide a transactional database session scope."""
    if not SessionLocal:
        yield None
        return
    session = SessionLocal()
    try:
        yield session
        session.commit()
    except Exception:
        session.rollback()
        raise
    finally:
        session.close()


def record_job_started(job_id: str, attempt_id: str | None = None) -> None:
    """Record job processing start via orchestrator API callback or fallback DB."""
    if _report_to_orchestrator(f"/internal/jobs/{job_id}/start", {"attempt_id": attempt_id}):
        return

    if not SessionLocal:
        return
    try:
        with get_db_session() as db:
            if not db:
                return
            now = utc_now()
            job = db.query(Job).filter(Job.id == job_id).first()
            if job:
                job.status = "processing"
                job.started_at = now
                job.updated_at = now

            if attempt_id:
                attempt = db.query(JobAttempt).filter(JobAttempt.id == attempt_id).first()
                if attempt:
                    attempt.status = "processing"
                    attempt.started_at = now

            event = JobTimelineEvent(
                job_id=job_id,
                attempt_id=attempt_id,
                event_type="STARTED",
                status_from="queued",
                status_to="processing",
                timestamp=now,
            )
            db.add(event)
    except SQLAlchemyError as e:
        logger.warning(f"Database update record_job_started failed for job '{job_id}': {e}")


def record_job_completed(
    job_id: str,
    result: dict[str, Any],
    duration_ms: float,
    attempt_id: str | None = None,
) -> None:
    """Record job completion via orchestrator API callback or fallback DB."""
    payload = {
        "attempt_id": attempt_id,
        "status": "completed",
        "result": result,
        "duration_ms": duration_ms,
    }
    if _report_to_orchestrator(f"/internal/jobs/{job_id}/completion", payload, timeout=10.0):
        return

    if not SessionLocal:
        return
    try:
        with get_db_session() as db:
            if not db:
                return
            now = utc_now()
            job = db.query(Job).filter(Job.id == job_id).first()
            if job:
                job.status = "completed"
                job.result = result
                job.progress = 1.0
                job.completed_at = now
                job.updated_at = now

            if attempt_id:
                attempt = db.query(JobAttempt).filter(JobAttempt.id == attempt_id).first()
                if attempt:
                    attempt.status = "completed"
                    attempt.duration_ms = duration_ms
                    attempt.completed_at = now

            event = JobTimelineEvent(
                job_id=job_id,
                attempt_id=attempt_id,
                event_type="COMPLETED",
                status_from="processing",
                status_to="completed",
                details={"duration_ms": duration_ms},
                timestamp=now,
            )
            db.add(event)
    except SQLAlchemyError as e:
        logger.warning(f"Database update record_job_completed failed for job '{job_id}': {e}")


def record_job_failed(
    job_id: str,
    error_message: str,
    duration_ms: float,
    attempt_id: str | None = None,
) -> None:
    """Record job failure via orchestrator API callback or fallback DB."""
    payload = {
        "attempt_id": attempt_id,
        "status": "failed",
        "error_code": "PROCESSING_ERROR",
        "error_message": error_message,
        "duration_ms": duration_ms,
    }
    if _report_to_orchestrator(f"/internal/jobs/{job_id}/failure", payload, timeout=10.0):
        return

    if not SessionLocal:
        return
    try:
        with get_db_session() as db:
            if not db:
                return
            now = utc_now()
            err_dict = {"error": error_message}
            job = db.query(Job).filter(Job.id == job_id).first()
            if job:
                job.status = "failed"
                job.error = err_dict
                job.updated_at = now

            if attempt_id:
                attempt = db.query(JobAttempt).filter(JobAttempt.id == attempt_id).first()
                if attempt:
                    attempt.status = "failed"
                    attempt.error_message = error_message
                    attempt.duration_ms = duration_ms
                    attempt.completed_at = now

            event = JobTimelineEvent(
                job_id=job_id,
                attempt_id=attempt_id,
                event_type="FAILED",
                status_from="processing",
                status_to="failed",
                details={"error": error_message, "duration_ms": duration_ms},
                timestamp=now,
            )
            db.add(event)
    except SQLAlchemyError as e:
        logger.warning(f"Database update record_job_failed failed for job '{job_id}': {e}")
