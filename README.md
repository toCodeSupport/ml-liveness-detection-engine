# ML Liveness Detection Engine (`ml-liveness-detection-engine`)

Celery worker microservice scaffold for facial anti-spoofing and biometric liveness verification on the `tocode-ai-engine` platform.

It operates as an asynchronous Celery worker listening on the `liveness` queue with centralized SQLAlchemy job lifecycle reporting.

> **Branch Note:** The `main` branch contains the clean base worker scaffold with a `"welcome to ml-liveness-detection-engine"` placeholder in `app/tasks.py`. The previous full liveness detection implementation is preserved on the `old-code-base` branch.

---

## Architecture & Worker Flow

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
|     Receive job payload (image_base64 / image_url / video_base64 / video_url / media_base64 / media_url).           |
|                                                                                                                     |
|  2. Placeholder Task Execution (main branch scaffold):                                                              |
|     - Prints "welcome to ml-liveness-detection-engine"                                                              |
|     - Validates LivenessPayload and constructs LivenessResult                                                       |
|                                                                                                                     |
|  3. Central Database Recording:                                                                                     |
|     Records job start, completion/failure status, runtime duration, and structured JSON results in MySQL.           |
+---------------------------------------------------------------------------------------------------------------------+
```

---

## Directory Structure

```
ml-liveness-detection-engine/
├── app/
│   ├── __init__.py
│   ├── celery_app.py        # Celery application configuration & worker entrypoint
│   ├── config.py            # Pydantic Settings configuration (queue, DB, defaults)
│   ├── database.py          # Centralized SQLAlchemy session & job lifecycle reporter
│   ├── models.py            # Standardized SQLAlchemy ORM models (Job, JobAttempt, Timeline)
│   ├── schemas.py           # Pydantic input/output schemas (LivenessPayload, LivenessResult)
│   └── tasks.py             # Celery task handler (liveness.process)
├── tests/                   # Pytest test suite
│   ├── conftest.py
│   ├── test_config.py
│   ├── test_database.py
│   ├── test_schemas.py
│   └── test_tasks.py
├── .env.example
├── Dockerfile
├── justfile
├── pyproject.toml
└── uv.lock
```

---

## Data Contracts & Schemas

### Input Payload (`LivenessPayload`)

Clients supply an image or video via URL or base64 (or an empty payload `{}` for scaffold testing):

```json
{
  "image_url": "https://example.com/live_face.jpg",
  "threshold": 50.0,
  "num_frame_samples": 10,
  "extra": {
    "user_id": "usr_99812"
  }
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
| `image_base64` | `str \| null` | `None` | Base64-encoded snapshot or face image. |
| `image_url` | `str \| null` | `None` | HTTP/HTTPS or file URL for face image. |
| `video_base64` | `str \| null` | `None` | Base64-encoded video clip. |
| `video_url` | `str \| null` | `None` | HTTP/HTTPS or file URL for video clip. |
| `media_base64` | `str \| null` | `None` | Generic base64-encoded media (video or image). |
| `media_url` | `str \| null` | `None` | Generic media URL (video or image). |
| `num_frame_samples` | `int` | `10` | Number of video frames to sample (`1..100`). |
| `threshold` | `float` | `50.0` | Liveness score cutoff percentage (`0.0..100.0`). |
| `extra` | `dict` | `{}` | Additional custom metadata. |

### Output Result (`LivenessResult`)

```json
{
  "job_id": "8f8c8502-36c9-4b68-b80c-25e24b74548d",
  "status": "completed",
  "message": "welcome to ml-liveness-detection-engine",
  "is_live": true,
  "liveness_score": 100.0,
  "threshold": 50.0,
  "details": {
    "has_image": true,
    "has_video_or_media": false
  }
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
| `MODELS_DIR` | Directory for model artifacts | `models` |
| `DEVICE` | Target hardware device (`cuda:0`, `mps`, `cpu`) | `cpu` |
| `DEFAULT_NUM_FRAME_SAMPLES` | Default number of frames to sample | `10` |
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

# 2. Run unit tests (8 tests)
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
