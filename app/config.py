"""Configuration settings for ML Liveness Detection Engine loaded from .env."""

from pathlib import Path

from dotenv import load_dotenv
from pydantic import AliasChoices, Field
from pydantic_settings import BaseSettings, SettingsConfigDict

PROJECT_ROOT = Path(__file__).resolve().parent.parent

# Explicitly load environment variables from .env
load_dotenv(PROJECT_ROOT / ".env")
load_dotenv()


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=(str(PROJECT_ROOT / ".env"), ".env"),
        env_file_encoding="utf-8",
        extra="ignore",
    )

    # Application & Environment
    APP_NAME: str = "ml-liveness-detection-engine"
    APP_ENV: str = "production"
    DEBUG: bool = False
    LOG_LEVEL: str = "INFO"

    # Celery & Broker Settings
    CELERY_BROKER_URL: str = "amqp://aiadmin:CHANGE_TO_STRONG_PASSWORD@rabbitmq:5672//"
    CELERY_RESULT_BACKEND: str | None = None
    CELERY_TASK_DEFAULT_QUEUE: str = "liveness"
    CELERY_WORKER_CONCURRENCY: int = 1
    CELERY_TASK_ACKS_LATE: bool = True
    CELERY_TASK_REJECT_ON_WORKER_LOST: bool = True
    CELERY_WORKER_PREFETCH_MULTIPLIER: int = 1
    CELERY_WORKER_MAX_TASKS_PER_CHILD: int = 100
    CELERY_TASK_TIME_LIMIT: int = 600
    CELERY_TASK_SOFT_TIME_LIMIT: int = 540

    # Database integration (direct status update for jobs / fallback)
    DATABASE_URL: str | None = None

    # Storage & Shared Mounts
    SHARED_DATA_DIR: str = "/data/common"
    SHARED_INPUT_DIR: str = "/data/common/inputs"
    SHARED_PROCESSED_DIR: str = "/data/common/processed"
    TEMP_DIR: str = "/tmp/liveness_detection_engine"

    # Orchestrator Service Integration (Decoupled Worker Reporting)
    ORCHESTRATOR_INTERNAL_URL: str | None = None
    INTERNAL_API_SECRET: str = "ml-internal-secret-token"

    # Model & Inference Settings
    MODELS_DIR: str = "models"
    # Download the models in models/release.json when a worker starts and models/ does not hold
    # that version yet (resumable; see app/model_store.py).
    MODELS_AUTO_DOWNLOAD: bool = True
    # Presigned S3 URL of the model archive named in models/release.json. Only needed until the
    # models are installed; it expires, so get a fresh one for each new machine.
    MODELS_URL: str = ""
    DEFAULT_NUM_FRAME_SAMPLES: int = Field(
        default=10,
        validation_alias=AliasChoices("DEFAULT_NUM_FRAME_SAMPLES", "NUM_FRAME_SAMPLES"),
    )
    DEFAULT_THRESHOLD: float = 50.0  # liveness percentage (0-100) needed for is_live
    INPUT_SIZE: int = 800  # the models were trained at 800x800; do not change without retraining
    # Frames per forward pass. 1 is fastest on CPU (measured: batch 8 is ~10% slower); raise on GPU.
    BATCH_SIZE: int = 1
    DEVICE: str = "cpu"
    # CPU threads per worker process for PyTorch (0 = PyTorch default: all cores). With several
    # worker processes set this to cores / CELERY_WORKER_CONCURRENCY so they do not oversubscribe.
    TORCH_NUM_THREADS: int = 0
    # Average each frame with its mirror image (deterministic, doubles inference time).
    FLIP_TTA: bool = False

    # Inputs: file paths in the payload must be inside one of these folders (comma separated).
    # Empty means SHARED_DATA_DIR only. Add the backend's FILE_STORAGE roots when it shares disks.
    ALLOWED_INPUT_ROOTS: str = ""
    MAX_INPUT_BYTES: int = 200 * 1024 * 1024
    DOWNLOAD_TIMEOUT_SECONDS: float = 30.0

    def allowed_input_roots(self) -> list[Path]:
        raw = [p.strip() for p in self.ALLOWED_INPUT_ROOTS.split(",") if p.strip()] or [self.SHARED_DATA_DIR]
        return [Path(p).expanduser().resolve() for p in raw]

    def models_path(self) -> Path:
        path = Path(self.MODELS_DIR).expanduser()
        return path if path.is_absolute() else PROJECT_ROOT / path


settings = Settings()
