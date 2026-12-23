"""The first run fetches the released weights from a real HTTP server, here a local one."""

import hashlib
import json
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import pytest

from marktrace import download

RELEASED = b"weights" * 300_000


@pytest.fixture
def server(monkeypatch, tmp_path):
    class Handler(BaseHTTPRequestHandler):
        def do_GET(self):
            httpd.hits += 1
            self.send_response(200 if self.path == "/trustmark.pt" else 404)
            self.send_header("Content-Length", str(len(RELEASED)))
            self.end_headers()
            if self.path == "/trustmark.pt":
                self.wfile.write(httpd.body)

        def log_message(self, *args):
            pass

    httpd = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    httpd.hits, httpd.body = 0, RELEASED
    threading.Thread(target=httpd.serve_forever, daemon=True).start()
    package = tmp_path / "package"
    package.mkdir()
    (package / "trustmark.json").write_text(json.dumps({"sha256": hashlib.sha256(RELEASED).hexdigest()}))
    monkeypatch.setattr(download, "DEFAULT_WEIGHTS", package / "trustmark.pt")
    monkeypatch.setenv("MARKTRACE_CACHE", str(tmp_path / "cache"))
    monkeypatch.setenv("MARKTRACE_WEIGHTS_URL", f"http://127.0.0.1:{httpd.server_port}/trustmark.pt")
    httpd.cache = tmp_path / "cache"
    yield httpd
    httpd.shutdown()
    httpd.server_close()


def find():
    return download.find_weights(download.DEFAULT_WEIGHTS)


def test_first_run_downloads_once_then_works_offline(server, capsys):
    path, card = find()
    assert path.read_bytes() == RELEASED and card == download.DEFAULT_WEIGHTS.with_suffix(".json")
    printed = capsys.readouterr()
    assert "first run, downloading" in printed.err and not printed.out
    server.shutdown()
    server.server_close()
    assert find()[0] == path and server.hits == 1
    assert not capsys.readouterr().err


@pytest.mark.parametrize("body", [RELEASED[:-1], b"x" * len(RELEASED)], ids=["cut short", "another file"])
def test_a_file_with_another_checksum_is_not_kept(server, body):
    server.body = body
    with pytest.raises(ValueError, match="wrong SHA-256"):
        find()
    assert not list(server.cache.iterdir())


def test_a_damaged_cache_is_downloaded_again(server):
    path, _ = find()
    path.write_bytes(b"damaged")
    assert find()[0].read_bytes() == RELEASED and server.hits == 2


def test_offline_first_run_says_what_to_do(server):
    server.shutdown()
    server.server_close()
    with pytest.raises(OSError, match="network is needed for the first run only.*copy that file.*cache"):
        find()
    assert not list(server.cache.iterdir())


def test_missing_release_is_an_error_too(server, monkeypatch):
    monkeypatch.setenv("MARKTRACE_WEIGHTS_URL", f"http://127.0.0.1:{server.server_port}/gone.pt")
    with pytest.raises(OSError, match="404"):
        find()


def test_weights_given_by_hand_are_never_downloaded(server, tmp_path):
    with pytest.raises(FileNotFoundError, match="Pass --weights"):
        download.find_weights(tmp_path / "mine.pt")
    (tmp_path / "mine.pt").write_bytes(b"mine")
    (tmp_path / "mine.json").write_text("{}")
    assert download.find_weights(tmp_path / "mine.pt")[0] == tmp_path / "mine.pt" and server.hits == 0
