"""Model files from an S3 bucket: package, download (resumable) and install.

The model weights (two .pth files, about 125 MB) are not in git. They are uploaded once per version as one archive
to S3, and models/release.json (committed) says which archive and how to check it:

    {"version": "models-v1", "asset": "liveness-models-v1.tar.gz", "size": ..., "sha256": "...",
     "files": {"densenet121_focal_model_epoch_best.pth": 28317746, ...}}

The bucket is private. Whoever sets up a machine gets a presigned URL for that archive and passes
it as MODELS_URL (or `just models "<url>"`). The URL carries its own signature, so no AWS
credentials are needed here; it is never logged.

Download: the archive goes to models/.download/<asset>.part. A dropped connection is retried
with an HTTP Range request from the byte it stopped at, and a later run (or worker start)
continues the same .part file, so nothing already received is fetched twice. When the link
expires halfway, run again with a fresh one: the download continues where it stopped. The
finished file must match the size and SHA-256 in release.json, then it is unpacked into models/
and models/.installed records the version.

Commands:
    python -m app.model_store download [--url URL]        # what `just models` runs
    python -m app.model_store package --version models-v2  # build the archive, write release.json
"""

from __future__ import annotations

import argparse
import fcntl
import hashlib
import json
import logging
import os
import re
import shutil
import sys
import tarfile
import tempfile
import time
from collections.abc import Callable
from contextlib import contextmanager
from dataclasses import dataclass, field
from pathlib import Path
from urllib.parse import urlsplit

import requests

logger = logging.getLogger(__name__)

MANIFEST = "release.json"
MARKER = ".installed"
DOWNLOAD_DIR = ".download"
# The files the engine runs with (app/liveness/detector.py DEFAULT_MODELS).
MODEL_PATTERNS = ("*.pth",)

CHUNK = 1024 * 1024  # hashing block
# Network read block. A block that is cut short is lost (urllib3 drops a partial read), so it is
# kept small: a dropped connection costs at most this much to fetch again.
READ_CHUNK = 64 * 1024
CONNECT_TIMEOUT = 15
READ_TIMEOUT = 60  # seconds without a byte before the connection counts as dropped
MAX_FAILURES = 12  # attempts in a row that receive nothing; any progress resets the count
MAX_BACKOFF = 60


class ModelDownloadError(RuntimeError):
    """The models could not be downloaded or installed."""


@dataclass
class Manifest:
    version: str
    asset: str
    size: int
    sha256: str
    files: dict[str, int] = field(default_factory=dict)

    @classmethod
    def load(cls, models_dir: Path) -> Manifest | None:
        path = models_dir / MANIFEST
        if not path.is_file():
            return None
        data = json.loads(path.read_text())
        return cls(**{k: data[k] for k in ("version", "asset", "size", "sha256")}, files=data.get("files", {}))

    def save(self, models_dir: Path) -> None:
        (models_dir / MANIFEST).write_text(json.dumps(self.__dict__, indent=2, sort_keys=False) + "\n")

    @property
    def marker(self) -> str:
        return f"{self.version} {self.sha256}"


# ------------------------------------------------------------------ install state


def is_installed(models_dir: Path, manifest: Manifest) -> bool:
    """True when models/ holds this version: the marker says so, or every listed file is there
    with its size (a folder set up by hand before the download existed; the marker is then written)."""
    marker = models_dir / MARKER
    if marker.is_file() and marker.read_text().strip() == manifest.marker:
        return True
    if manifest.files and all(
        (models_dir / rel).is_file() and (models_dir / rel).stat().st_size == size
        for rel, size in manifest.files.items()
    ):
        marker.write_text(manifest.marker + "\n")
        return True
    return False


# ------------------------------------------------------------------ download link


def url_host(url: str) -> str:
    """The host of a download link, for logs: the query string holds the signature."""
    return urlsplit(url).netloc or "the download link"


def _total_size(resp: requests.Response) -> int | None:
    """The full size of the file the server is sending, from Content-Range or Content-Length."""
    match = re.search(r"/(\d+)$", resp.headers.get("Content-Range", ""))
    if match:
        return int(match.group(1))
    if resp.status_code == 200 and resp.headers.get("Content-Length", "").isdigit():
        return int(resp.headers["Content-Length"])
    return None


# ------------------------------------------------------------------ resumable download


def _fmt_mb(n: float) -> str:
    return f"{n / 1e6:,.0f} MB"


def download_resumable(
    url: str,
    dest: Path,
    size: int,
    *,
    headers: dict[str, str] | None = None,
    session: requests.Session | None = None,
    sleep: Callable[[float], None] = time.sleep,
    max_failures: int = MAX_FAILURES,
) -> Path:
    """Download url into dest (a .part file kept between runs) until it holds `size` bytes.

    Each attempt asks for the bytes from the current end of dest onward (Range). A server that
    ignores the range (200) restarts the file. Network errors are retried with backoff; only
    attempts that receive nothing count toward max_failures.
    """
    session = session or requests.Session()
    dest.parent.mkdir(parents=True, exist_ok=True)
    failures = 0
    last_logged = -1
    started = time.monotonic()
    while True:
        have = dest.stat().st_size if dest.exists() else 0
        if have > size:
            logger.warning("%s is larger than expected; starting over", dest.name)
            dest.unlink()
            have = 0
        if have == size:
            return dest
        req_headers = {**(headers or {}), "Accept": "application/octet-stream"}
        if have:
            req_headers["Range"] = f"bytes={have}-"
            if failures == 0:
                logger.info("Resuming %s at %s of %s", dest.name, _fmt_mb(have), _fmt_mb(size))
        before = have
        try:
            with session.get(url, headers=req_headers, stream=True, timeout=(CONNECT_TIMEOUT, READ_TIMEOUT)) as resp:
                if resp.status_code == 416:  # nothing left to send: the size check above decides
                    have = dest.stat().st_size if dest.exists() else 0
                    if have != size:
                        dest.unlink(missing_ok=True)
                    continue
                if resp.status_code in (400, 401, 403):
                    raise ModelDownloadError(
                        f"{url_host(url)} refused the download (HTTP {resp.status_code}): the link has "
                        f"probably expired. Get a new presigned URL and run again; the download continues "
                        f"from {_fmt_mb(have)}."
                    )
                if resp.status_code == 404:
                    raise ModelDownloadError(f"{url_host(url)} has no such file (HTTP 404): check the link")
                if resp.status_code not in (200, 206):
                    raise ModelDownloadError(f"Download failed: HTTP {resp.status_code} for {dest.name}")
                total = _total_size(resp)
                if total is not None and total != size:
                    raise ModelDownloadError(
                        f"The link serves a file of {total:,} bytes, but {dest.name} is {size:,} bytes: "
                        "it points at a different file or version"
                    )
                mode = "ab" if resp.status_code == 206 else "wb"
                if mode == "wb" and have:
                    logger.info("Server did not resume; downloading %s from the start", dest.name)
                    have = before = 0
                with open(dest, mode) as fh:
                    for chunk in resp.iter_content(READ_CHUNK):
                        fh.write(chunk)
                        have += len(chunk)
                        pct = int(have * 100 / size) if size else 100
                        if pct // 5 != last_logged:
                            last_logged = pct // 5
                            rate = (have - before) / max(time.monotonic() - started, 1e-3)
                            logger.info(
                                "%s: %d%% (%s of %s, %.1f MB/s)",
                                dest.name,
                                pct,
                                _fmt_mb(have),
                                _fmt_mb(size),
                                rate / 1e6,
                            )
        except requests.RequestException as exc:
            got = (dest.stat().st_size if dest.exists() else 0) - before
            failures = 0 if got > 0 else failures + 1
            if failures >= max_failures:
                raise ModelDownloadError(
                    f"Download of {dest.name} keeps failing ({exc}); run it again to continue from "
                    f"{_fmt_mb(dest.stat().st_size if dest.exists() else 0)}"
                ) from exc
            wait = min(2 ** max(failures, 1), MAX_BACKOFF)
            logger.warning("Connection lost (%s); retrying in %ds", type(exc).__name__, wait)
            sleep(wait)
            started = time.monotonic()
            continue
        failures = 0


def sha256_of(path: Path) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as fh:
        for block in iter(lambda: fh.read(CHUNK), b""):
            digest.update(block)
    return digest.hexdigest()


# ------------------------------------------------------------------ install


def install_archive(archive: Path, models_dir: Path) -> None:
    """Unpack into a temporary folder next to models/, then swap each model folder in."""
    with tempfile.TemporaryDirectory(dir=models_dir, prefix=".unpack-") as tmp:
        with tarfile.open(archive, "r:gz") as tar:
            tar.extractall(tmp, filter="data")
        for name in sorted(os.listdir(tmp)):
            target = models_dir / name
            if target.is_dir():
                shutil.rmtree(target)
            elif target.exists():
                target.unlink()
            shutil.move(os.path.join(tmp, name), target)


@contextmanager
def _lock(models_dir: Path):
    """One download per machine: other workers wait, then find the models installed."""
    (models_dir / DOWNLOAD_DIR).mkdir(parents=True, exist_ok=True)
    with open(models_dir / DOWNLOAD_DIR / "lock", "w") as fh:
        fcntl.flock(fh, fcntl.LOCK_EX)
        try:
            yield
        finally:
            fcntl.flock(fh, fcntl.LOCK_UN)


def ensure_models(
    models_dir: Path,
    url: str = "",
    *,
    session: requests.Session | None = None,
    sleep: Callable[[float], None] = time.sleep,
) -> bool:
    """Download and install the models in release.json unless models/ already holds them.

    url is a presigned link to the archive; it is only needed when something must be downloaded.
    Returns True when something was installed. Without models/release.json nothing happens
    (models set up by hand). Raises ModelDownloadError when it cannot finish.
    """
    manifest = Manifest.load(models_dir)
    if manifest is None:
        logger.info("No %s in %s: models are not downloaded automatically", MANIFEST, models_dir)
        return False
    if is_installed(models_dir, manifest):
        return False
    with _lock(models_dir):
        if is_installed(models_dir, manifest):  # another worker finished it while we waited
            return False
        if not url:
            raise ModelDownloadError(
                f"Models {manifest.version} are not in {models_dir}. Set MODELS_URL to a presigned URL "
                f'for {manifest.asset} (or run: just models "<url>")'
            )
        logger.info("Downloading models %s (%s) from %s", manifest.version, _fmt_mb(manifest.size), url_host(url))
        part = models_dir / DOWNLOAD_DIR / f"{manifest.asset}.part"
        download_resumable(url, part, manifest.size, session=session, sleep=sleep)
        logger.info("Checking %s", manifest.asset)
        if sha256_of(part) != manifest.sha256:
            part.unlink()
            raise ModelDownloadError(f"{manifest.asset} is corrupt (SHA-256 mismatch); it was deleted, run again")
        install_archive(part, models_dir)
        (models_dir / MARKER).write_text(manifest.marker + "\n")
        part.unlink()
        logger.info("Models %s installed in %s", manifest.version, models_dir)
        return True


# ------------------------------------------------------------------ packaging


def package(models_dir: Path, version: str, out_dir: Path) -> Path:
    """Build <out_dir>/liveness-models-<version>.tar.gz from the model weights, write
    models/release.json for it and mark this folder as holding that version."""
    if not version.startswith("models-"):
        raise ModelDownloadError(f"Model versions start with models- (e.g. models-v1), not {version!r}")
    paths = sorted({p for pattern in MODEL_PATTERNS for p in models_dir.glob(pattern) if p.is_file()})
    if not paths:
        raise ModelDownloadError(f"No model files ({', '.join(MODEL_PATTERNS)}) in {models_dir}")
    out_dir.mkdir(parents=True, exist_ok=True)
    asset = f"liveness-{version}.tar.gz"
    archive = out_dir / asset
    files: dict[str, int] = {}
    with tarfile.open(archive, "w:gz", compresslevel=6) as tar:
        for path in paths:
            rel = path.relative_to(models_dir).as_posix()
            files[rel] = path.stat().st_size
            tar.add(path, arcname=rel)
    manifest = Manifest(version, asset, archive.stat().st_size, sha256_of(archive), files)
    manifest.save(models_dir)
    (models_dir / MARKER).write_text(manifest.marker + "\n")
    return archive


# ------------------------------------------------------------------ command line


def main(argv: list[str] | None = None) -> int:
    from app.config import settings

    parser = argparse.ArgumentParser(prog="python -m app.model_store", description=__doc__.split("\n")[0])
    sub = parser.add_subparsers(dest="command", required=True)
    dl = sub.add_parser("download", help="download and install the models in models/release.json")
    dl.add_argument("--url", default="", help="presigned URL of the archive (default: MODELS_URL)")
    pkg = sub.add_parser("package", help="build the model archive and write models/release.json")
    pkg.add_argument("--version", required=True, help="model version, e.g. models-v2")
    pkg.add_argument("--out", default="dist", help="folder for the archive (default: dist)")
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(message)s")

    models_dir = settings.models_path()
    try:
        if args.command == "download":
            if not ensure_models(models_dir, args.url or settings.MODELS_URL):
                manifest = Manifest.load(models_dir)
                if manifest:
                    logger.info("Models %s are already installed in %s", manifest.version, models_dir)
            return 0
        archive = package(models_dir, args.version, Path(args.out))
        manifest = Manifest.load(models_dir)
        logger.info("Built %s (%s, sha256 %s)", archive, _fmt_mb(manifest.size), manifest.sha256)
        logger.info("Wrote %s. Upload the archive to S3 with:", models_dir / MANIFEST)
        logger.info("  just upload-models %s s3://<bucket>/<folder>", args.version)
        logger.info("then commit %s.", models_dir / MANIFEST)
        return 0
    except ModelDownloadError as exc:
        logger.error("%s", exc)
        return 1


if __name__ == "__main__":
    sys.exit(main())
