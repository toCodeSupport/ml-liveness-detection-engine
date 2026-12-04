"""Unit tests for Celery task handlers."""

from app.celery_app import celery_app
from app.tasks import process_liveness


def test_celery_task_registration():
    registered = celery_app.tasks.keys()
    assert "liveness.process" in registered


def test_process_liveness_success(capsys):
    payload = {
        "image_base64": "base64_img_placeholder",
    }
    result = process_liveness(job_id="job-live-test", payload=payload)

    # Check output print
    captured = capsys.readouterr()
    assert "welcome to ml-liveness-detection-engine" in captured.out

    # Check returned result
    assert result["status"] == "completed"
    assert result["message"] == "welcome to ml-liveness-detection-engine"
    assert result["job_id"] == "job-live-test"
    assert result["is_live"] is True


def test_process_liveness_empty_payload(capsys):
    result = process_liveness(job_id="job-live-empty", payload={})
    captured = capsys.readouterr()
    assert "welcome to ml-liveness-detection-engine" in captured.out
    assert result["status"] == "completed"
    assert result["message"] == "welcome to ml-liveness-detection-engine"
