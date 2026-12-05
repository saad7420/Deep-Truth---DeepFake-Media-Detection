"""The test tables of report Chapter 5, as automated tests.

Each test is named after its table and row in Chapter 5 (UT = Unit Testing,
FT = Functional Testing, IT = Integration Testing), so an examiner can match
every row of the report to one line of the PowerShell evidence log.
"""
import json
import math
import uuid

import pytest

from conftest import load_pipeline_package, upload

JPEG_HEAD = b"\xff\xd8\xff\xe0" + b"\0" * 64
ZIP_HEAD = b"PK\x03\x04" + b"\0" * 64
MP4_HEAD = b"\0\0\0\x18ftypmp42" + b"\0" * 64


# ── Unit Testing 1: validate_signature() ─────────────────────────────────────
@pytest.mark.parametrize("row,data,media_type,accepted,phrase", [
    (1, JPEG_HEAD, "image", True, None),
    (2, ZIP_HEAD, "image", False, "do not match any supported media format"),
    (3, MP4_HEAD, "image", False, "MP4"),
    (4, b"", "image", False, "do not match any supported media format"),
])
def test_ut1_validate_signature(row, data, media_type, accepted, phrase):
    from app.security.media import validate_signature
    error = validate_signature(media_type, data)
    if accepted:
        assert error is None
    else:
        assert error and phrase in error


# ── Unit Testing 2: normalise_url() and content_hash() ───────────────────────
def test_ut2_cache_keys():
    from app.queue.cache import content_hash, normalise_url
    assert (normalise_url("https://Example.com/a.jpg?utm_source=x&b=2&a=1#top")
            == "https://example.com/a.jpg?a=1&b=2")
    assert normalise_url("blob:https://x.com/abc") is None
    assert normalise_url("") is None
    digest = content_hash(b"abc")
    assert len(digest) == 64 and all(c in "0123456789abcdef" for c in digest)


# ── Unit Testing 3: validate_url() ───────────────────────────────────────────
@pytest.mark.parametrize("row,url,accepted", [
    (1, "ftp://example.com/a.mp4", False),
    (2, "http://127.0.0.1:6379/", False),
    (3, "http://169.254.169.254/latest/meta-data", False),
    (4, "http://10.0.0.5/a.jpg", False),
    (5, "http://8.8.8.8/a.jpg", True),
])
def test_ut3_validate_url(row, url, accepted):
    from app.security.urlfetch import UrlRejected, validate_url
    if accepted:
        assert validate_url(url)
    else:
        with pytest.raises(UrlRejected):
            validate_url(url)


# ── Unit Testing 4: verdict banding and file validation ──────────────────────
@pytest.mark.parametrize("row,score,expected", [
    (1, 0.70, "manipulated"),
    (2, 0.60, "manipulated"),
    (3, 0.55, "inconclusive"),
    (4, 0.50, "inconclusive"),
    (5, 0.4999, "authentic"),
    (6, 0.10, "authentic"),
])
def test_ut4_status_bands(row, score, expected):
    from app.services.analyser import _status
    assert _status(score) == expected


def test_ut4_validate_file(monkeypatch):
    from app.services import analyser
    monkeypatch.setattr(analyser, "MAX_FILE_SIZE_MB", 500)   # production limit
    assert "not allowed for image" in analyser.validate_file("image", "image/gif", 1000)
    assert "File too large" in analyser.validate_file("video", "video/mp4", 600 * 1024 * 1024)
    assert analyser.validate_file("image", "image/jpeg", 1024 * 1024) is None


# ── Unit Testing 5: the trained fusion heads ─────────────────────────────────
def _heads():
    load_pipeline_package()
    from deeptruth_pipeline import fitted_heads
    return fitted_heads


def _features(names, value):
    out = {}
    for n in names:
        out[n + "_mean"] = out[n + "_peak"] = float(value)
    return out


def test_ut5_image_head_orders_real_below_fake():
    fh = _heads()
    real = fh.image_score({k: -8.0 for k in fh.IMAGE}, True)
    fake = fh.image_score({k: 8.0 for k in fh.IMAGE}, True)
    assert 0.0 <= real < 0.5 < fake <= 1.0


def test_ut5_image_head_ignores_facecrop_without_a_face():
    fh = _heads()
    m = {k: 1.0 for k in fh.IMAGE}
    a = fh.image_score({**m, "ffpp_facecrop": 9.0}, False)
    b = fh.image_score({**m, "ffpp_facecrop": -9.0}, False)
    assert a == b


def test_ut5_image_head_rejects_non_finite_margins():
    fh = _heads()
    with pytest.raises(ValueError):
        fh.image_score({**{k: 0.0 for k in fh.IMAGE}, "dff": math.nan}, True)


def test_ut5_video_head_orders_real_below_fake():
    fh = _heads()
    real, _ = fh.modality_score("video", _features(fh.VIDEO, -8))
    fake, _ = fh.modality_score("video", _features(fh.VIDEO, 8))
    assert real < 0.5 < fake


def test_ut5_av_head_returns_a_bounded_score():
    fh = _heads()
    score, ev = fh.av_score(_features(fh.AUDIO + fh.VIDEO, 0))
    assert 0.0 <= score <= 1.0 and "decision_cutoff" in ev


def test_ut5_audio_head_is_relative_to_each_checkpoint_known_limitation():
    """Recorded limitation, see Section 5.6: the audio head compares each
    checkpoint's margin with that checkpoint's usual range. The in-the-wild
    and fake-or-real checkpoints normally output margins near -10 and -22, so
    a margin of -3 from all four (each probability about 0.05) is unusual and
    the head scores it as manipulated."""
    fh = _heads()
    score, _ = fh.modality_score("audio", _features(fh.AUDIO, -3))
    assert score >= 0.6


# ── Unit Testing 6: queue helpers ────────────────────────────────────────────
def test_ut6_backoff_bounds():
    from app.queue.tasks import RETRY_BASE_DELAY, RETRY_MAX_DELAY, _backoff
    for attempt in (1, 2, 3):
        assert RETRY_BASE_DELAY / 2 <= _backoff(attempt) <= RETRY_MAX_DELAY


@pytest.mark.parametrize("row,confidence,expected", [(5, 0.0, False), (6, 0.8, True)])
def test_ut6_has_signal(row, confidence, expected):
    from app.queue.tasks import _has_signal
    rows = [{"details": json.dumps({"tier": "summary", "confidence": confidence})}]
    assert _has_signal(rows) is expected


def test_ut6_missing_evidence_is_a_permanent_failure():
    from app.queue.tasks import PermanentFailure, _run
    with pytest.raises(PermanentFailure):
        _run("x", "image", "C:/does/not/exist.jpg")


# ── Functional Testing 2: managing cases and reports ─────────────────────────
def test_ft2_case_lifecycle(client, jpeg_bytes):
    body = upload(client, jpeg_bytes + b"ft2", title="Lifecycle").json()
    cid = body["caseId"]

    listed = client.get("/api/cases")
    assert listed.status_code == 200 and listed.json()["total"] >= 1

    assert client.get(f"/api/cases/{cid}").status_code == 200
    assert client.get("/api/cases/CASE-NOPE").status_code == 404

    renamed = client.patch(f"/api/cases/{cid}", json={"title": "Renamed"})
    assert renamed.status_code == 200 and renamed.json()["title"] == "Renamed"

    assert client.patch(f"/api/cases/{cid}", json={"risk_score": 150}).status_code == 422

    stats = client.get("/api/stats")
    assert stats.status_code == 200 and stats.json()["totalCases"] >= 1

    assert client.delete(f"/api/cases/{cid}").status_code == 204
    assert client.get(f"/api/cases/{cid}").status_code == 404


# ── Functional Testing 3: rate limiting ──────────────────────────────────────
def test_ft3_upload_rate_limit(client, monkeypatch):
    from app.security import ratelimit
    monkeypatch.setattr(ratelimit, "ENABLED", True)
    monkeypatch.setattr(ratelimit.upload, "limit", 8)
    monkeypatch.setattr(ratelimit.upload, "scope", f"upload-test-{uuid.uuid4().hex}")
    codes = [upload(client, ZIP_HEAD).status_code for _ in range(9)]
    assert codes[:8] == [422] * 8          # refused requests still count
    limited = upload(client, ZIP_HEAD)
    assert codes[8] == 429 and limited.status_code == 429
    assert int(limited.headers["Retry-After"]) >= 1


# ── Integration Testing 1: re-submitting media that was already analysed ─────
def _cached_verdict(data: bytes, url: str | None = None):
    from app.queue import cache
    rows = [
        {"model_name": "Image Ensemble (fused)", "confidence": 88.0,
         "label": "Highly likely manipulated",
         "details": json.dumps({"tier": "summary", "confidence": 1.0, "verdict": "FAKE"})},
        {"model_name": "ntire", "confidence": 97.0, "label": "FAKE",
         "details": json.dumps({"tier": "checkpoint"})},
    ]
    payload = cache.build_payload(media_type="image", risk=88.0, likelihood=88.0,
                                  status="manipulated", rows=rows,
                                  source_case_id="seed")
    cache.store("image", cache.content_hash(data), payload, source_url=url)


def test_it1_repeat_upload_is_answered_from_cache(client, jpeg_bytes):
    data = jpeg_bytes + b"it1"
    _cached_verdict(data)
    r = upload(client, data)
    body = r.json()
    assert r.status_code == 201
    assert body["status"] == "manipulated" and body["riskScore"] == 88.0
    assert body["job"]["state"] == "cached"
    assert len(body["analysisResults"]) == 2


def test_it1_url_lookup_ignores_tracking_parameters(client, jpeg_bytes):
    # Indexed the way the worker indexes a URL it downloaded itself.
    _cached_verdict(jpeg_bytes + b"it1-url", url="https://news.example/photo.jpg")
    r = client.get("/api/cache/lookup", params={
        "media_type": "image", "url": "https://news.example/photo.jpg?utm_source=mail"})
    assert r.status_code == 200 and r.json()["hit"] is True


# ── Integration Testing 2: from result to report; queue overview ─────────────
def test_it2_queue_and_health(client):
    q = client.get("/api/queue")
    assert q.status_code == 200 and q.json()["redisOnline"] is True
    h = client.get("/api/health")
    assert h.status_code == 200 and h.json()["db"] == "ok"
