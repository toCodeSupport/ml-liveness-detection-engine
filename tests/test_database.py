"""Unit tests for database session and job recording operations."""

from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker

import app.database as db_mod
from app.models import Base, Job, JobAttempt, JobTimelineEvent


def setup_in_memory_db():
    engine = create_engine("sqlite:///:memory:")
    Base.metadata.create_all(engine)
    session_factory = sessionmaker(bind=engine)
    db_mod.engine = engine
    db_mod.SessionLocal = session_factory
    return session_factory


def test_record_job_lifecycle():
    SessionLocal = setup_in_memory_db()

    job_id = "test-live-job-1"
    att_id = "test-live-att-1"

    # Create initial records
    with SessionLocal() as db:
        job = Job(
            id=job_id,
            operation="liveness",
            status="queued",
            queue_name="liveness",
            payload={},
        )
        att = JobAttempt(
            id=att_id,
            job_id=job_id,
            attempt_number=1,
            status="queued",
        )
        db.add(job)
        db.add(att)
        db.commit()

    # 1. Record started
    db_mod.record_job_started(job_id=job_id, attempt_id=att_id)

    with SessionLocal() as db:
        j = db.query(Job).filter(Job.id == job_id).first()
        assert j.status == "processing"
        assert j.started_at is not None

        events = db.query(JobTimelineEvent).filter(JobTimelineEvent.job_id == job_id).all()
        assert any(e.event_type == "STARTED" for e in events)

    # 2. Record completed
    db_mod.record_job_completed(
        job_id=job_id,
        result={"is_live": True, "liveness_score": 92.0},
        duration_ms=45.2,
        attempt_id=att_id,
    )

    with SessionLocal() as db:
        j = db.query(Job).filter(Job.id == job_id).first()
        assert j.status == "completed"
        assert j.result["is_live"] is True
        assert j.progress == 1.0


def test_record_job_failed():
    SessionLocal = setup_in_memory_db()

    job_id = "test-fail-job-2"
    with SessionLocal() as db:
        job = Job(id=job_id, operation="liveness", status="queued", queue_name="liveness", payload={})
        db.add(job)
        db.commit()

    db_mod.record_job_failed(job_id=job_id, error_message="Media corrupted", duration_ms=10.0)

    with SessionLocal() as db:
        j = db.query(Job).filter(Job.id == job_id).first()
        assert j.status == "failed"
        assert j.error["error"] == "Media corrupted"
