"""Shared setup for the Deep Truth regression suite.

Everything runs in isolation: a temporary SQLite database, temporary upload
and artifact folders, and an in-memory Redis (fakeredis) on a free local
port. No real case data, no real Redis and no model weights are touched, so
the suite can be run by an examiner on any machine with the Python
requirements installed.

The environment must be prepared *before* any server module is imported,
because those modules read their configuration at import time.
"""
from __future__ import annotations

import os
import socket
import sys
import tempfile
import threading
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]          # the deeptruth_pipeline package
SERVER = ROOT / "server"
MEDIA = ROOT / "TEST"


def _free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


# ── In-memory Redis ──────────────────────────────────────────────────────────
_PORT = _free_port()
from fakeredis import TcpFakeServer  # noqa: E402

_redis = TcpFakeServer(("127.0.0.1", _PORT), server_type="redis")
# Per-connection handler threads must not keep the interpreter alive once the
# tests finish (clients hold pooled connections open until exit).
_redis.daemon_threads = True
_redis.block_on_close = False
threading.Thread(target=_redis.serve_forever, daemon=True).start()

# ── Isolated configuration ───────────────────────────────────────────────────
TMP = Path(tempfile.mkdtemp(prefix="deeptruth-tests-"))
os.environ.update(
    DB_PATH=str(TMP / "test.db"),
    UPLOAD_DIR=str(TMP / "uploads"),
    ARTIFACT_DIR=str(TMP / "artifacts"),
    REDIS_URL=f"redis://127.0.0.1:{_PORT}/0",
    REDIS_NAMESPACE="dt-test",
    RATE_LIMIT_ENABLED="0",
    MAX_FILE_SIZE_MB="1",            # small, so the size limit can be exercised
    DEEPTRUTH_CACHE=str(TMP / "dtp_cache"),
    DEEPTRUTH_LOGS=str(TMP / "dtp_logs"),
)
sys.path.insert(0, str(SERVER))


from conftest_loader import load_pipeline_package  # noqa: E402,F401


@pytest.fixture(scope="session")
def client():
    from fastapi.testclient import TestClient
    from main import app
    with TestClient(app) as c:
        # Uploads need an account. The shared client signs in as one on the
        # top plan so the regression suites never hit the monthly quota;
        # test_accounts.py covers sign-in and limits explicitly.
        r = c.post("/api/auth/signup", json={"email": "suite@deeptruth.test",
                                             "password": "suite-password"})
        assert r.status_code == 201, r.text
        c.headers["Authorization"] = f"Bearer {r.json()['token']}"
        assert c.post("/api/billing/plan", json={"plan": "enterprise"}).status_code == 200
        yield c


@pytest.fixture(scope="session")
def jpeg_bytes() -> bytes:
    return (MEDIA / "image.jpeg").read_bytes()


@pytest.fixture()
def db():
    import sqlite3
    conn = sqlite3.connect(os.environ["DB_PATH"])
    conn.row_factory = sqlite3.Row
    yield conn
    conn.close()


def upload(client, data: bytes, *, name="evidence.jpg", ctype="image/jpeg",
           media_type="image", **form):
    return client.post("/api/cases",
                       data={"title": form.pop("title", "regression"),
                             "media_type": media_type, **form},
                       files={"file": (name, data, ctype)})
