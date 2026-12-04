# ML Liveness Detection Engine (`ml-liveness-detection-engine`)

Production-ready Celery worker microservice for facial anti-spoofing, presentation attack detection (PAD), and biometric liveness verification across both static images and streaming video.

Powered by an ensemble of deep convolutional networks (**SE-ResNeXt50** and **DenseNet121**) trained with focal loss, integrated with OpenCV video frame sampling, PyTorch acceleration, and centralized SQLAlchemy job tracking.

---

## Architecture & Detection Pipeline

```
                                      +------------------------------------+
                                      |          ML Orchestrator           |
                                      |   POST /jobs (operation: liveness) |
                                      +-----------------+------------------+
                                                        |
                                                        | RabbitMQ (Queue: 'liveness')
                                                        v
+---------------------------------------------------------------------------------------------------------------------+
|                                          ml-liveness-detection-engine                                               |
|                                                (Celery Worker)                                                      |
|                                                                                                                     |
|  1. Ingestion:                                                                                                      |
|     Decode base64 payload (image_base64 / video_base64 / media_base64) or fetch remote media URL.                  |
|                                                                                                                     |
|  2. Media Decoding & Frame Extraction:                                                                              |
|     - For Images: OpenCV BGR decode -> spatial transform (800x800 input sizing).                                     |
|     - For Videos: OpenCV VideoCapture -> uniform temporal frame sampling (default: 10 frames).                      |
|                                                                                                                     |
|  3. PyTorch Deep Ensemble Inference:                                                                                |
|     +-----------------------------------------+   +-----------------------------------------+                       |
|     |     SE-ResNeXt50 (Focal Loss Model)     |   |       DenseNet121 (Focal Loss Model)    |                       |
|     |  - Squeeze-and-Excitation residual path |   |  - Dense feature reuse architecture     |                       |
|     |  - High frequency texture artifact check|   |  - Fine-grained moiré & edge analysis   |                       |
|     +--------------------+--------------------+   +--------------------+--------------------+                       |
|                          |                                             |                                            |
|                          +----------------------+----------------------+                                            |
|                                                 |                                                                   |
|  4. Probabilistic Aggregation:                  v                                                                   |
|     - Ensemble soft voting across model checkpoints.                                                                |
|     - Compute frame-level spoof probabilities and temporal moving average.                                          |
|     - Generate classification: REAL (Live Person) vs. SPOOF (Attack).                                               |
|     - Threshold comparison (0..100 cutoff percentage).                                                              |
|                                                                                                                     |
|  5. Central Database Recording:                                                                                     |
|     Records timeline status, per-frame probabilities, runtime duration, and structured JSON results in MySQL.       |
+---------------------------------------------------------------------------------------------------------------------+
```

---

## Anti-Spoofing Detection Capabilities

The engine protects biometric onboarding and authentication against:
1. **Printed Photo Attacks**: Paper printouts, glossy photo paper, curved photographs, and cutout eye/mouth masks.
2. **Screen Replay Attacks**: High-definition monitor replays, tablet screens, smartphone videos, and digital displays exhibiting moiré patterns.
3. **3D Masks & Physical Mannequins**: Synthetic silicone masks, latex face coverings, and mannequin faces.

---

## Directory Structure

```
ml-liveness-detection-engine/
├── app/
│   ├── __init__.py
│   ├── celery_app.py        # Celery application configuration & worker entrypoint
│   ├── config.py            # Pydantic Settings configuration (device, models, broker)
│   ├── database.py          # Centralized SQLAlchemy session & job lifecycle reporter
│   ├── models.py            # Standardized SQLAlchemy ORM models (Job, JobAttempt, Timeline)
│   ├── schemas.py           # Pydantic input/output schemas (LivenessPayload, LivenessResult)
│   ├── tasks.py             # Celery task handler (liveness.process)
│   └── core/
│       ├── __init__.py
│       ├── detector.py      # LivenessDetectorEngine ensemble coordinator
│       ├── transforms.py    # Torchvision and OpenCV image transformations
│       └── nn/              # Neural network backbone modules
│           ├── __init__.py
│           └── encoders.py  # SE-ResNeXt and DenseNet encoder definitions
├── models/                  # Model configurations and PyTorch checkpoints
│   ├── densenet121_focal.yaml
│   └── se_resnext50_focal.yaml
├── reference/               # Reference scripts and Gradio test utility
├── tests/                   # Pytest test suite
│   ├── conftest.py
│   ├── test_config.py
│   ├── test_database.py
│   ├── test_detector.py
│   ├── test_schemas.py
│   └── test_tasks.py
├── .env
├── Dockerfile
├── justfile
├── pyproject.toml
└── uv.lock
```

---

## Data Contracts & Schemas

### Input Payload (`LivenessPayload`)

Clients supply either a static image or a video clip via URL or base64:

```json
{
  "image_url": "https://example.com/live_face.jpg",
  "threshold": 50.0,
  "num_frame_samples": 10,
  "return_frame_probabilities": true
}
```

Or for video submissions:

```json
{
  "video_base64": "data:video/mp4;base64,AAAAHGZ0eXBtcDQyAAAA...",
  "threshold": 50.0,
  "num_frame_samples": 15
}
```

| Field | Type | Default | Description |
|---|---|---|---|
| `image_base64` | `str \| null` | `None` | Base64-encoded face snapshot or data URL. |
| `image_url` | `str \| null` | `None` | Public HTTP/HTTPS URL to image. |
| `video_base64` | `str \| null` | `None` | Base64-encoded video file. |
| `video_url` | `str \| null` | `None` | Public HTTP/HTTPS URL to video file. |
| `media_base64` | `str \| null` | `None` | Generic media fallback (video or image). |
| `media_url` | `str \| null` | `None` | Generic media URL fallback. |
| `threshold` | `float` | `50.0` | Cutoff score in `0..100`. Scores `>= threshold` classified as `REAL`. |
| `num_frame_samples` | `int` | `10` | Number of frames sampled uniformly from video (1..100). |
| `return_frame_probabilities` | `bool` | `true` | Include per-frame spoof probabilities in output. |

### Output Result (`LivenessResult`)

```json
{
  "job_id": "8f8c8502-36c9-4b68-b80c-25e24b74548d",
  "status": "completed",
  "is_live": true,
  "liveness_score": 96.84,
  "spoof_score": 0.0316,
  "classification": "REAL",
  "confidence": 0.9684,
  "media_type": "image",
  "frames_processed": 1,
  "frame_probabilities": [0.0316],
  "models_used": ["densenet121_focal", "se_resnext50_focal"],
  "duration_ms": 342.15,
  "error": null
}
```

---

## Configuration (`.env`)

Driven by environment variables managed with Pydantic:

| Variable | Description | Default |
|---|---|---|
| `APP_NAME` | Microservice identifier | `ml-liveness-detection-engine` |
| `APP_ENV` | Application environment (`development`, `production`) | `production` |
| `DEBUG` | Enable debug logs | `false` |
| `LOG_LEVEL` | Log verbosity level | `INFO` |
| `CELERY_BROKER_URL` | AMQP / RabbitMQ broker URL | `amqp://aiadmin:CHANGE_TO_STRONG_PASSWORD@rabbitmq:5672//` |
| `CELERY_TASK_DEFAULT_QUEUE` | Queue consumed by this worker | `liveness` |
| `CELERY_WORKER_CONCURRENCY` | Number of worker processes | `1` |
| `DATABASE_URL` | SQLAlchemy MySQL connection string | `mysql+pymysql://...` |
| `MODELS_DIR` | Directory containing model weights & YAML configs | `models` |
| `DEVICE` | Target hardware device (`cuda:0`, `mps`, `cpu`) | Auto-detected |
| `DEFAULT_THRESHOLD` | Default classification threshold | `50.0` |
| `INPUT_SIZE` | Input tensor dimension | `800` |
| `BATCH_SIZE` | Batch size for video frame inference | `8` |
| `TEMP_DIR` | Temporary scratch folder for decoded media | `/tmp/liveness_detection_engine` |

---

## Local Development & Testing Commands

Using `just` or `uv`:

```bash
# 1. Synchronize Python virtual environment
just sync-dev
# or: uv sync --all-groups

# 2. Run unit and integration tests (13 tests)
just test
# or: uv run pytest -v

# 3. Run code formatting and linting checks
just check
# or: uv run ruff check app tests && uv run ruff format --check app tests

# 4. Start the Celery worker locally
just worker
# or with debug logging:
just worker-debug
# or raw Celery command:
uv run celery --app=app.celery_app worker --queues=liveness --loglevel=INFO --concurrency=1
```
