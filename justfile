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
