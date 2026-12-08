"""Celery application entrypoint and configuration for ML Liveness Detection Engine."""

import logging

from celery import Celery
from celery.signals import worker_init, worker_process_init

from app.config import settings

logger = logging.getLogger(__name__)

celery_app = Celery(
    settings.APP_NAME,
    broker=settings.CELERY_BROKER_URL,
    backend=settings.CELERY_RESULT_BACKEND,
    include=["app.tasks"],
)

# Ensure tasks are registered upon import
import app.tasks  # noqa: F401

celery_app.conf.update(
    task_default_queue=settings.CELERY_TASK_DEFAULT_QUEUE,
    task_acks_late=settings.CELERY_TASK_ACKS_LATE,
    task_reject_on_worker_lost=settings.CELERY_TASK_REJECT_ON_WORKER_LOST,
    worker_prefetch_multiplier=settings.CELERY_WORKER_PREFETCH_MULTIPLIER,
    worker_max_tasks_per_child=getattr(settings, "CELERY_WORKER_MAX_TASKS_PER_CHILD", 100),
    task_time_limit=getattr(settings, "CELERY_TASK_TIME_LIMIT", 600),
    task_soft_time_limit=getattr(settings, "CELERY_TASK_SOFT_TIME_LIMIT", 540),
    task_serializer="json",
    result_serializer="json",
    accept_content=["json"],
    timezone="UTC",
    enable_utc=True,
    worker_concurrency=settings.CELERY_WORKER_CONCURRENCY,
)


@worker_init.connect
def _download_models(**_kwargs) -> None:
    """Fetch the models once, in the main worker process before it starts its children."""
    if not settings.MODELS_AUTO_DOWNLOAD:
        return
    from app.model_store import ModelDownloadError, ensure_models

    try:
        ensure_models(settings.models_path(), settings.MODELS_URL)
    except ModelDownloadError as exc:
        logger.critical("Model download failed: %s", exc)
        raise SystemExit(f"Model download failed: {exc} (or set MODELS_AUTO_DOWNLOAD=false)") from exc


@worker_process_init.connect
def _load_models(**_kwargs) -> None:
    """Load the liveness models once per worker process, before the first job arrives."""
    from app.liveness.detector import ModelsMissing, get_detector

    try:
        get_detector()
    except ModelsMissing as exc:
        logger.error("%s - liveness jobs will fail", exc)


if __name__ == "__main__":
    celery_app.start()
