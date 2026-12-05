"""Worker reliability: deleted cases, retries, checkpoint preflight (Phase 2/3)."""
import json
import os
import uuid
from pathlib import Path

import pytest

from conftest import load_pipeline_package


def _insert_case(case_db_id, file_url=None):
    from app.queue import tasks
    conn = tasks._connect()
    conn.execute("INSERT INTO cases (id, case_id, title, media_type, file_url)"
                 " VALUES (?,?,?,?,?)",
                 (case_db_id, "CASE-" + case_db_id[:8].upper(), "t", "image", file_url))
    conn.close()


def test_store_success_on_deleted_case_writes_nothing_and_does_not_raise():
    from app.queue import tasks
    rows = [{"id": str(uuid.uuid4()), "model_name": "m", "confidence": 1,
             "label": "X", "details": "{}"}]
    assert tasks._store_success(str(uuid.uuid4()), "authentic", 1, 1, rows) is False


def test_job_for_deleted_case_fails_fast_without_inference(monkeypatch, tmp_path):
    from app.queue import state, tasks
    called = []
    monkeypatch.setattr(tasks, "_run", lambda *a: called.append(a))
    f = tmp_path / "e.jpg"; f.write_bytes(b"\xff\xd8\xff" + b"0" * 300)
    gone = str(uuid.uuid4())
    out = tasks.analyze_case.apply(args=[gone, "image", str(f)]).get()
    assert out["status"] == "failed" and out["retryable"] is False
    assert called == []
    assert state.get_job(gone)["state"] == "failed"


def test_url_retry_reuses_the_already_downloaded_file(monkeypatch):
    """A retry used to download the URL again and leave another copy behind."""
    from app.queue import tasks
    upload_dir = Path(os.environ["UPLOAD_DIR"]); upload_dir.mkdir(parents=True, exist_ok=True)
    name = f"{uuid.uuid4().hex}.jpg"
    (upload_dir / name).write_bytes(b"\xff\xd8\xff" + b"1" * 400)
    case_id = str(uuid.uuid4())
    _insert_case(case_id, file_url=f"http://localhost:8000/uploads/{name}")

    def no_network(*a, **k):
        raise AssertionError("fetch() must not be called on a retry")
    import app.security.urlfetch as urlfetch
    monkeypatch.setattr(urlfetch, "fetch", no_network)

    path, sha, replayed = tasks._ingest_url(case_id, "image", "https://example.com/a.jpg")
    assert Path(path).name == name and len(sha) == 64 and replayed is None


def test_required_checkpoint_lists_match_the_fitted_heads():
    load_pipeline_package()
    from deeptruth_pipeline import fitted_heads
    from app.queue.tasks import REQUIRED_CHECKPOINTS
    assert set(REQUIRED_CHECKPOINTS["video"][2]) == set(fitted_heads.VIDEO)
    assert set(REQUIRED_CHECKPOINTS["image"][2]) == set(fitted_heads.IMAGE)
    assert set(REQUIRED_CHECKPOINTS["audio"][2]) == set(fitted_heads.AUDIO)


def test_missing_checkpoint_is_named_instead_of_keyerror(monkeypatch, tmp_path):
    """One missing adapter used to pass preflight and crash with KeyError."""
    from app.queue import tasks
    for name in ("celebdf_v2", "ffpp", "dfdc", "wilddeepfake", "deeperforensics"):
        d = tmp_path / f"{name}_lora_best"; d.mkdir()
        (d / "adapter_config.json").write_text("{}")
    monkeypatch.setenv("DEEPTRUTH_CHECKPOINTS", str(tmp_path))
    with pytest.raises(tasks.CheckpointsUnavailable, match="missing: genvideo"):
        tasks._preflight_checkpoints("video")


def test_installed_checkpoints_are_complete():
    """The real checkpoint folders shipped with the project."""
    from app.queue import tasks
    for media in ("video", "image", "audio"):
        root, missing = tasks.missing_checkpoints(media)
        if not root.exists():
            pytest.skip(f"{media} checkpoints not installed at {root}")
        assert missing == [], f"{media}: missing {missing}"


def test_retry_backoff_is_bounded():
    from app.queue import tasks
    for attempt in range(1, 8):
        d = tasks._backoff(attempt)
        assert tasks.RETRY_BASE_DELAY / 2 <= d <= tasks.RETRY_MAX_DELAY
