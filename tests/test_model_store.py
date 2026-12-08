"""Model download from a presigned S3 URL: resume after a dropped connection, checksum, install.

A local HTTP server stands in for S3; it can cut the connection after N bytes.
"""

import hashlib
import io
import tarfile
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import pytest

from app import model_store
from app.model_store import Manifest, ModelDownloadError, download_resumable, ensure_models, package

DATA = bytes(range(256)) * 4096  # 1 MiB


class Server:
    """Serves self.body at /file with Range support; drop_after cuts each response short."""

    def __init__(self, body: bytes):
        self.body = body
        self.drop_after: list[int] = []  # one entry per request: bytes to send before cutting
        self.ranges: list[str | None] = []
        self.honor_range = True
        self.status: list[int] = []  # one entry per request: answer with this status instead
        server = self

        class Handler(BaseHTTPRequestHandler):
            def log_message(self, *args):
                pass

            def do_GET(self):
                rng = self.headers.get("Range")
                server.ranges.append(rng)
                if server.status:
                    self.send_response(server.status.pop(0))
                    self.send_header("Content-Length", "0")
                    self.end_headers()
                    return
                start = int(rng.split("=")[1].rstrip("-")) if rng and server.honor_range else 0
                if start >= len(server.body):
                    self.send_response(416)
                    self.end_headers()
                    return
                part = server.body[start:]
                self.send_response(206 if start else 200)
                self.send_header("Content-Length", str(len(part)))
                if start:
                    self.send_header("Content-Range", f"bytes {start}-{len(server.body) - 1}/{len(server.body)}")
                self.end_headers()
                cut = server.drop_after.pop(0) if server.drop_after else None
                self.wfile.write(part if cut is None else part[:cut])
                if cut is not None:
                    self.wfile.flush()
                    self.close_connection = True

        self.httpd = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        self.url = f"http://127.0.0.1:{self.httpd.server_port}/file"
        threading.Thread(target=self.httpd.serve_forever, daemon=True).start()

    def close(self):
        self.httpd.shutdown()


@pytest.fixture
def server():
    s = Server(DATA)
    yield s
    s.close()


def test_download_resumes_after_dropped_connections(server, tmp_path):
    server.drop_after = [300_000, 200_000]
    dest = tmp_path / "a.part"
    waits = []
    download_resumable(server.url, dest, len(DATA), sleep=waits.append)
    assert dest.read_bytes() == DATA
    # Each retry continues where the file ended; at most one read block is fetched again per drop.
    starts = [int(r.split("=")[1].rstrip("-")) for r in server.ranges[1:]]
    assert server.ranges[0] is None and len(starts) == 2
    assert 300_000 - model_store.READ_CHUNK <= starts[0] <= 300_000
    assert starts[0] + 200_000 - model_store.READ_CHUNK <= starts[1] <= starts[0] + 200_000
    assert len(waits) == 2


def test_download_continues_a_part_file_from_an_earlier_run(server, tmp_path):
    dest = tmp_path / "a.part"
    dest.write_bytes(DATA[:700_000])
    download_resumable(server.url, dest, len(DATA), sleep=lambda _: None)
    assert dest.read_bytes() == DATA and server.ranges == ["bytes=700000-"]


def test_download_restarts_when_the_server_ignores_the_range(server, tmp_path):
    server.honor_range = False
    dest = tmp_path / "a.part"
    dest.write_bytes(b"x" * 1000)
    download_resumable(server.url, dest, len(DATA), sleep=lambda _: None)
    assert dest.read_bytes() == DATA


def test_download_gives_up_when_nothing_arrives(tmp_path):
    dest = tmp_path / "a.part"
    with pytest.raises(ModelDownloadError, match="keeps failing"):
        download_resumable("http://127.0.0.1:9/none", dest, 10, sleep=lambda _: None, max_failures=3)


# ------------------------------------------------------------------ package + install


def _models(root: Path) -> Path:
    models = root / "models"
    for name, content in {
        "densenet121_focal_model_epoch_best.pth": b"dense" * 1000,
        "se_resnext50_focal_model_epoch_best.pth": b"se",
        "README.md": b"# notes",  # not a model: left out of the archive
    }.items():
        (models / name).parent.mkdir(parents=True, exist_ok=True)
        (models / name).write_bytes(content)
    return models


def test_package_then_download_and_install(tmp_path):
    src = _models(tmp_path / "src")
    archive = package(src, "models-v1", tmp_path / "dist")
    manifest = Manifest.load(src)
    assert archive.name == "liveness-models-v1.tar.gz" and manifest.asset == archive.name
    assert manifest.files == {
        "densenet121_focal_model_epoch_best.pth": 5000,
        "se_resnext50_focal_model_epoch_best.pth": 2,
    }
    assert manifest.size == archive.stat().st_size
    assert model_store.is_installed(src, manifest)  # the packaging folder counts as installed
    assert (src / ".installed").read_text().strip() == manifest.marker

    # A fresh checkout: only release.json is there.
    dst = tmp_path / "dst" / "models"
    dst.mkdir(parents=True)
    (dst / "release.json").write_text((src / "release.json").read_text())
    srv = Server(archive.read_bytes())
    srv.drop_after = [5000]
    try:
        installed = ensure_models(dst, srv.url + "?X-Amz-Signature=secret", sleep=lambda _: None)
    finally:
        srv.close()
    assert installed
    assert (dst / "densenet121_focal_model_epoch_best.pth").read_bytes() == b"dense" * 1000
    assert not (dst / "README.md").exists()
    assert (dst / ".installed").read_text().strip() == manifest.marker
    assert not (dst / ".download" / f"{manifest.asset}.part").exists()
    assert not ensure_models(dst)  # installed: no URL needed any more


def test_corrupt_download_is_deleted(tmp_path, server):
    models = tmp_path / "models"
    models.mkdir()
    Manifest("models-v1", "a.tar.gz", len(DATA), hashlib.sha256(b"other").hexdigest()).save(models)
    with pytest.raises(ModelDownloadError, match="corrupt"):
        ensure_models(models, server.url, sleep=lambda _: None)
    assert not (models / ".download" / "a.tar.gz.part").exists()


def test_without_release_json_nothing_is_downloaded(tmp_path):
    assert ensure_models(tmp_path, "http://127.0.0.1:9/never") is False


def test_hand_made_folder_with_the_listed_files_counts_as_installed(tmp_path):
    models = _models(tmp_path)
    files = {p.name: p.stat().st_size for p in models.glob("*.pth")}
    manifest = Manifest("models-v1", "a.tar.gz", 1, "abc", files)
    assert model_store.is_installed(models, manifest)
    assert (models / ".installed").read_text().strip() == manifest.marker


def test_archive_paths_cannot_escape_the_models_folder(tmp_path):
    archive = tmp_path / "evil.tar.gz"
    with tarfile.open(archive, "w:gz") as tar:
        info = tarfile.TarInfo("../escaped.txt")
        info.size = 2
        tar.addfile(info, io.BytesIO(b"hi"))
    models = tmp_path / "models"
    models.mkdir()
    with pytest.raises(tarfile.TarError):
        model_store.install_archive(archive, models)
    assert not (tmp_path / "escaped.txt").exists()


def test_package_needs_a_models_tag(tmp_path):
    with pytest.raises(ModelDownloadError, match="models-"):
        package(_models(tmp_path), "v1", tmp_path / "dist")


def _manifest_for(models: Path, body: bytes) -> Manifest:
    models.mkdir(parents=True, exist_ok=True)
    manifest = Manifest("models-v1", "a.tar.gz", len(body), hashlib.sha256(body).hexdigest())
    manifest.save(models)
    return manifest


def test_missing_url_says_what_to_set(tmp_path):
    _manifest_for(tmp_path / "models", DATA)
    with pytest.raises(ModelDownloadError, match="MODELS_URL"):
        ensure_models(tmp_path / "models", "")


def test_expired_link_keeps_the_part_file_and_a_new_link_continues(server, tmp_path):
    dest = tmp_path / "a.part"
    dest.write_bytes(DATA[:400_000])
    server.status = [403]
    with pytest.raises(ModelDownloadError, match="expired.*continues from"):
        download_resumable(server.url, dest, len(DATA), sleep=lambda _: None)
    assert dest.stat().st_size == 400_000
    download_resumable(server.url, dest, len(DATA), sleep=lambda _: None)  # the fresh link
    assert dest.read_bytes() == DATA and server.ranges[-1] == "bytes=400000-"


def test_link_to_a_different_file_is_refused(server, tmp_path):
    dest = tmp_path / "a.part"
    with pytest.raises(ModelDownloadError, match="different file"):
        download_resumable(server.url, dest, len(DATA) + 1, sleep=lambda _: None)
    assert not dest.exists() or dest.stat().st_size == 0


def test_the_signature_is_not_logged(server, tmp_path, caplog):
    models = tmp_path / "models"
    models.mkdir()
    Manifest("models-v1", "a.tar.gz", len(DATA), "0" * 64).save(models)
    caplog.set_level("INFO")
    with pytest.raises(ModelDownloadError, match="corrupt"):  # only the logs matter here
        ensure_models(models, server.url + "?X-Amz-Signature=secret", sleep=lambda _: None)
    assert "secret" not in caplog.text and "127.0.0.1" in caplog.text
