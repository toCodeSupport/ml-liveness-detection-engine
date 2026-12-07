"""Unit tests for configuration settings."""

from pathlib import Path

from app.config import PROJECT_ROOT, Settings, settings


def test_config_defaults():
    assert settings.APP_NAME == "ml-liveness-detection-engine"
    assert settings.CELERY_TASK_DEFAULT_QUEUE == "liveness"
    assert settings.DEFAULT_NUM_FRAME_SAMPLES == 10
    assert settings.DEFAULT_THRESHOLD == 50.0


def test_shipped_inference_defaults():
    fields = Settings.model_fields
    assert fields["INPUT_SIZE"].default == 800  # what the models were trained at
    assert fields["BATCH_SIZE"].default == 1
    assert fields["FLIP_TTA"].default is False


def test_models_path_is_relative_to_project(monkeypatch):
    monkeypatch.setattr(settings, "MODELS_DIR", "models")
    assert settings.models_path() == PROJECT_ROOT / "models"
    monkeypatch.setattr(settings, "MODELS_DIR", "/opt/liveness")
    assert settings.models_path() == Path("/opt/liveness")


def test_allowed_input_roots(monkeypatch):
    monkeypatch.setattr(settings, "ALLOWED_INPUT_ROOTS", "")
    monkeypatch.setattr(settings, "SHARED_DATA_DIR", "/data/common")
    assert settings.allowed_input_roots() == [Path("/data/common").resolve()]
    monkeypatch.setattr(settings, "ALLOWED_INPUT_ROOTS", "/data/a, /data/b")
    assert settings.allowed_input_roots() == [Path("/data/a").resolve(), Path("/data/b").resolve()]
