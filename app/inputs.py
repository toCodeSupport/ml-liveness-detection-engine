"""Resolve a liveness job's media to a local file OpenCV can open.

Paths from the payload must be inside the allowed input roots (an unchecked path would let
any job read any file the worker can see). Base64 and http(s) media are written to TEMP_DIR
and removed when the job ends.
"""

import base64
import binascii
import os
import tempfile
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path

import requests

from app.config import settings
from app.schemas import LivenessPayload

IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp", ".tif", ".tiff"}
VIDEO_EXTS = {".mp4", ".webm", ".mov", ".avi", ".mkv", ".m4v", ".3gp", ".mpeg", ".mpg", ".ogv"}


class InputError(ValueError):
    """The job's media cannot be used; retrying will not help."""


@dataclass(frozen=True)
class Media:
    path: Path
    kind: str  # "image" | "video"
    origin: str  # "path" | "base64" | "url"
    size_bytes: int


def _check_size(size: int, label: str) -> None:
    if size == 0:
        raise InputError(f"{label} is empty")
    if size > settings.MAX_INPUT_BYTES:
        raise InputError(f"{label} is {size} bytes; the limit is {settings.MAX_INPUT_BYTES}")


def _checked_path(raw: str, label: str) -> Path:
    path = Path(raw.removeprefix("file://")).expanduser().resolve()
    if not any(path.is_relative_to(root) for root in settings.allowed_input_roots()):
        raise InputError(f"{label} {raw!r} is outside the allowed input folders")
    if not path.is_file():
        raise InputError(f"{label} {raw!r} does not exist")
    _check_size(path.stat().st_size, label)
    return path


def _is_local(value: str) -> bool:
    return value.startswith("file://") or (Path(value).is_absolute() and not value.startswith(("http://", "https://")))


def _sniff_kind(data: bytes) -> str | None:
    if data[:3] == b"\xff\xd8\xff" or data[:8] == b"\x89PNG\r\n\x1a\n" or data[:2] == b"BM":
        return "image"
    if data[:4] == b"RIFF" and data[8:12] == b"WEBP":
        return "image"
    if data[:4] == b"\x1aE\xdf\xa3" or data[4:8] in (b"ftyp", b"moov", b"mdat", b"free", b"wide"):
        return "video"
    if data[:4] == b"RIFF" and data[8:12] == b"AVI ":
        return "video"
    return None


def _kind(hint: str | None, override: str | None, path: Path, head: bytes) -> str:
    if override:
        return override
    if hint:
        return hint
    ext = path.suffix.lower()
    if ext in IMAGE_EXTS:
        return "image"
    if ext in VIDEO_EXTS:
        return "video"
    return _sniff_kind(head) or "video"


def _write_temp(data: bytes, label: str) -> Path:
    os.makedirs(settings.TEMP_DIR, exist_ok=True)
    fd, name = tempfile.mkstemp(prefix="liveness_", dir=settings.TEMP_DIR)
    with os.fdopen(fd, "wb") as f:
        f.write(data)
    return Path(name)


def _decode_base64(raw: str, label: str) -> bytes:
    text = raw.split(",", 1)[1] if raw.startswith("data:") else raw
    try:
        data = base64.b64decode("".join(text.split()), validate=True)
    except (binascii.Error, ValueError) as exc:
        raise InputError(f"{label} is not valid base64: {exc}") from exc
    _check_size(len(data), label)
    return data


def _download(url: str, label: str) -> bytes:
    try:
        with requests.get(url, timeout=settings.DOWNLOAD_TIMEOUT_SECONDS, stream=True) as resp:
            resp.raise_for_status()
            chunks, total = [], 0
            for chunk in resp.iter_content(256 * 1024):
                total += len(chunk)
                if total > settings.MAX_INPUT_BYTES:
                    raise InputError(f"{label} is larger than {settings.MAX_INPUT_BYTES} bytes")
                chunks.append(chunk)
    except requests.RequestException as exc:
        raise InputError(f"could not download {label}: {exc}") from exc
    data = b"".join(chunks)
    _check_size(len(data), label)
    return data


@contextmanager
def resolve_media(p: LivenessPayload) -> Iterator[Media]:
    """Yield the job's media as a local file; temporary copies are deleted afterwards."""
    # (field name, value, kind implied by the field)
    paths = [
        ("video_path", p.video_path, "video"),
        ("image_path", p.image_path, "image"),
        ("file_path", p.file_path, None),
    ]
    urls = [("video_url", p.video_url, "video"), ("image_url", p.image_url, "image"), ("media_url", p.media_url, None)]
    blobs = [
        ("video_base64", p.video_base64, "video"),
        ("image_base64", p.image_base64, "image"),
        ("media_base64", p.media_base64, None),
    ]

    temp: Path | None = None
    try:
        media = None
        for label, value, hint in paths + [u for u in urls if u[1] and _is_local(u[1])]:
            if value:
                path = _checked_path(value, label)
                with open(path, "rb") as f:
                    head = f.read(16)
                media = Media(path, _kind(hint, p.media_type, path, head), "path", path.stat().st_size)
                break
        if media is None:
            for label, value, hint in urls:
                if value:
                    if not value.startswith(("http://", "https://")):
                        raise InputError(f"{label} must be an http(s) URL or an absolute path")
                    data = _download(value, label)
                    temp = _write_temp(data, label)
                    kind = _kind(hint, p.media_type, Path(value.split("?", 1)[0]), data[:16])
                    media = Media(temp, kind, "url", len(data))
                    break
        if media is None:
            for label, value, hint in blobs:
                if value:
                    data = _decode_base64(value, label)
                    temp = _write_temp(data, label)
                    media = Media(temp, _kind(hint, p.media_type, temp, data[:16]), "base64", len(data))
                    break
        if media is None:  # the schema guarantees one field is set
            raise InputError("payload has no image or video")
        yield media
    finally:
        if temp is not None:
            temp.unlink(missing_ok=True)
