"""Unit tests for the liveness task, frame sampling and the model ensemble."""

import base64
import statistics

import cv2
import numpy as np
import pytest
from conftest import write_video

from app.celery_app import celery_app
from app.config import settings
from app.liveness import frames as frames_module
from app.liveness.detector import DEFAULT_MODELS, LivenessDetector, ModelsMissing
from app.liveness.frames import FrameError, preprocess, sample_video_frames
from app.tasks import process_liveness


def test_celery_task_registration():
    assert "liveness.process" in celery_app.tasks


# ------------------------------------------------------------ frames


def test_preprocess_matches_legacy_transform():
    """Legacy: /255 as float, resize to SxS, ImageNet mean/std on BGR, HWC -> CHW."""
    img = np.random.default_rng(0).integers(0, 256, (48, 64, 3), dtype=np.uint8)
    out = preprocess(img, 32)
    expected = cv2.resize(img / 255.0, (32, 32))
    expected = ((expected - [0.485, 0.456, 0.406]) / [0.229, 0.224, 0.225]).transpose(2, 0, 1)
    assert out.shape == (3, 32, 32) and out.dtype == np.float32
    assert np.allclose(out, expected, atol=1e-5)


def test_video_sampling_picks_legacy_frame_indices(tmp_path, monkeypatch):
    path = write_video(tmp_path / "v.mp4", frames=25)
    picked = []
    real = frames_module.preprocess
    monkeypatch.setattr(
        frames_module, "preprocess", lambda img, size: picked.append(int(img[0, 0, 0])) or real(img, size)
    )
    frames = sample_video_frames(path, num_samples=10, input_size=16)
    # 25 frames, 10 samples -> step ceil(2.5) = 3 -> indices 0,3,...,24 (9 frames), as legacy did
    assert len(frames) == 9
    assert picked == [pytest.approx((i * 8) % 256, abs=6) for i in range(0, 25, 3)]


def test_video_without_frame_count_is_counted(tmp_path, monkeypatch):
    path = write_video(tmp_path / "v.mp4", frames=12)
    real_get = cv2.VideoCapture.get
    monkeypatch.setattr(
        cv2.VideoCapture, "get", lambda self, prop: 0 if prop == cv2.CAP_PROP_FRAME_COUNT else real_get(self, prop)
    )
    assert len(sample_video_frames(path, num_samples=4, input_size=16)) == 4


def test_unreadable_video_fails(tmp_path):
    bad = tmp_path / "bad.mp4"
    bad.write_bytes(b"not a video")
    with pytest.raises(FrameError):
        sample_video_frames(bad, 10, 16)


# ------------------------------------------------------------ detector


def test_ensemble_is_mean_of_models_and_liveness_is_one_minus_median(untrained_detector):
    frames = [np.random.default_rng(i).standard_normal((3, 64, 64)).astype(np.float32) for i in range(5)]
    pred = untrained_detector.predict(frames)
    per_model = [
        untrained_detector._spoof_probabilities(m, np.stack(frames)) for m in untrained_detector.models.values()
    ]
    assert pred.frame_spoof == pytest.approx(list(sum(per_model) / 2), abs=1e-6)
    assert pred.liveness_score == pytest.approx(1 - statistics.median(pred.frame_spoof))
    assert set(pred.per_model_median) == {"densenet121_focal", "se_resnext50_focal"}


def test_batch_size_and_flip_do_not_break_shapes(untrained_detector):
    frames = [np.zeros((3, 64, 64), np.float32)] * 3
    untrained_detector.batch_size, untrained_detector.flip_tta = 2, True
    assert len(untrained_detector.predict(frames).frame_spoof) == 3


def test_missing_weights_are_reported(tmp_path):
    with pytest.raises(ModelsMissing, match="densenet121_focal_model_epoch_best.pth"):
        LivenessDetector(models_dir=tmp_path)


# ------------------------------------------------------------ task


def test_backend_video_payload(shared, untrained_detector):
    result = process_liveness(job_id="job-1", payload={"file_path": str(shared / "selfie.mp4")})
    assert result["status"] == "completed" and result["media_type"] == "video"
    assert result["frames_evaluated"] == 10 and len(result["frame_probabilities"]) == 10
    assert 0.0 <= result["liveness_score"] <= 1.0
    assert result["liveness_percent"] == pytest.approx(result["liveness_score"] * 100, abs=1e-3)
    assert result["spoof_score"] == pytest.approx(1 - result["liveness_score"], abs=1e-5)
    assert result["is_live"] == (result["liveness_percent"] >= 50.0)


def test_image_and_base64_inputs(shared, untrained_detector):
    result = process_liveness(job_id="job-2", payload={"image_url": str(shared / "selfie.jpg"), "threshold": 0})
    assert result["media_type"] == "image" and result["frames_evaluated"] == 1 and result["is_live"] is True

    b64 = base64.b64encode((shared / "selfie.mp4").read_bytes()).decode()
    result = process_liveness(job_id="job-3", payload={"video_base64": b64, "num_frame_samples": 5})
    assert result["media_type"] == "video" and result["frames_evaluated"] == 5
    assert result["details"]["media_origin"] == "base64"
    assert not list((shared / "tmp").iterdir())  # temporary copy removed


def test_orchestrator_offloaded_media(shared, untrained_detector):
    path = str(shared / "selfie.mp4")
    result = process_liveness(job_id="job-4", payload={"file_path": path, "video_url": path})
    assert result["details"]["media_origin"] == "path"


@pytest.mark.parametrize(
    "payload,error",
    [
        ({}, "invalid liveness payload"),
        ({"file_path": "/etc/hosts"}, "outside the allowed input folders"),
        ({"video_url": "/etc/hosts"}, "outside the allowed input folders"),
        ({"file_path": "{root}/missing.mp4"}, "does not exist"),
        ({"video_base64": "not base64!!"}, "not valid base64"),
        ({"video_url": "ftp://x/y.mp4"}, "http"),
    ],
)
def test_bad_inputs_fail_the_job(shared, untrained_detector, payload, error):
    payload = {k: v.replace("{root}", str(shared)) for k, v in payload.items()}
    with pytest.raises(ValueError, match=error):
        process_liveness(job_id="job-bad", payload=payload)


@pytest.mark.skipif(
    not all(spec.weight_file(settings.models_path()).is_file() for spec in DEFAULT_MODELS),
    reason="trained liveness weights are not in MODELS_DIR",
)
def test_trained_weights_load_and_score(tmp_path):
    det = LivenessDetector(models_dir=settings.models_path())
    write_video(tmp_path / "v.mp4", frames=6)
    pred = det.predict(sample_video_frames(tmp_path / "v.mp4", 2, 800))
    assert len(pred.frame_spoof) == 2 and all(0.0 <= p <= 1.0 for p in pred.frame_spoof)
