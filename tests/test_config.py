"""Unit tests for configuration settings."""

from app.config import settings


def test_config_defaults():
    assert settings.APP_NAME == "ml-liveness-detection-engine"
    assert settings.CELERY_TASK_DEFAULT_QUEUE == "liveness"
    assert settings.DEFAULT_NUM_FRAME_SAMPLES == 10
    assert settings.DEFAULT_THRESHOLD == 50.0
    assert settings.INPUT_SIZE == 800
