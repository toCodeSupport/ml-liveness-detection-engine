# ==============================================================================
# Justfile - ML Liveness Detection Engine (ml-liveness-detection-engine)
# ==============================================================================

# Default recipe: list available commands
default:
    @just --list

# ------------------------------------------------------------------------------
# Dependencies & Setup
# ------------------------------------------------------------------------------

# Sync dependencies using uv
sync:
    uv sync

# Install dependencies including dev/test/lint groups
sync-dev:
    uv sync --all-groups

# Download the model files from a presigned S3 URL (default: MODELS_URL); resumes an interrupted download.
# Needs only requests and pydantic-settings, not the engine's packages, so it works on any machine.
models url="":
    uv run --no-project --python 3.12 --with requests --with pydantic-settings --with python-dotenv python -m app.model_store download --url {{quote(url)}}

# Build the model archive for a new version and update models/release.json (e.g. just package-models models-v2)
package-models version:
    uv run --no-project --python 3.12 --with requests --with pydantic-settings --with python-dotenv python -m app.model_store package --version {{version}}

# Upload the archive built by package-models (e.g. just upload-models models-v2 s3://my-bucket/liveness)
upload-models version s3_folder:
    aws s3 cp dist/liveness-{{version}}.tar.gz {{s3_folder}}/liveness-{{version}}.tar.gz

# Print a presigned download URL for a version (seconds valid; 7 days at most)
presign-models version s3_folder expires="86400":
    aws s3 presign {{s3_folder}}/liveness-{{version}}.tar.gz --expires-in {{expires}}

# ------------------------------------------------------------------------------
# Celery Worker
# ------------------------------------------------------------------------------

# Start the Celery worker for the liveness queue
worker concurrency="1" loglevel="INFO":
    uv run celery --app=app.celery_app worker --queues=liveness --hostname=liveness@%h --concurrency={{concurrency}} --loglevel={{loglevel}}

# Start Celery worker in debug mode (concurrency=1, loglevel=DEBUG)
worker-debug:
    uv run celery --app=app.celery_app worker --queues=liveness --hostname=liveness-debug@%h --concurrency=1 --loglevel=DEBUG

# Display Celery configuration report and registered broker info
celery-report:
    uv run celery --app=app.celery_app report

# List registered celery tasks
celery-tasks:
    uv run python -c "from app.celery_app import celery_app; print('Registered tasks:\n  - ' + '\n  - '.join(sorted([t for t in celery_app.tasks.keys() if not t.startswith('celery.')])))"

# ------------------------------------------------------------------------------
# Testing & Quality
# ------------------------------------------------------------------------------

# Run unit and integration tests
test *args:
    uv run pytest {{args}}

# Run tests with verbose output
test-v:
    uv run pytest -v

# Run tests with short traceback on failures
test-q:
    uv run pytest -q

# Run Ruff linter checks
lint:
    uv run ruff check app tests

# Run Ruff linter with safe automatic fixes
lint-fix:
    uv run ruff check app tests --fix

# Auto-format codebase using Ruff
fmt:
    uv run ruff format app tests

# Check code formatting without writing changes
fmt-check:
    uv run ruff format --check app tests

# Run full quality check pipeline (lint, formatting check, and test suite)
check: lint fmt-check test
    @echo "All liveness detection engine quality checks passed!"

# ------------------------------------------------------------------------------
# Cleanup
# ------------------------------------------------------------------------------

# Remove temporary files and python caches
clean:
    find . -type d -name "__pycache__" -exec rm -rf {} +
    find . -type d -name ".pytest_cache" -exec rm -rf {} +
    find . -type d -name ".ruff_cache" -exec rm -rf {} +
    find . -type f -name "*.pyc" -delete
    find . -type f -name ".DS_Store" -delete
    @echo "Cleaned cache and temporary files."
