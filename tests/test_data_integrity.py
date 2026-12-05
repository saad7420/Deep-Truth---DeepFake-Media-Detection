"""Database and cache integrity (Phase 1 and 2)."""
import asyncio
import json
import uuid

from conftest import upload


def _finish(case_db_id, status="authentic", risk=10.0):
    """Write a verdict the way a worker does."""
    from app.queue import tasks
    rows = [{"id": str(uuid.uuid4()), "model_name": "Image Ensemble (fused)",
             "confidence": risk, "label": "AUTHENTIC",
             "details": json.dumps({"tier": "summary", "confidence": 1.0})}]
    assert tasks._store_success(case_db_id, status, risk, risk, rows) is True


def test_bug1_delete_cascades_to_analysis_results(client, jpeg_bytes, db):
    """BUG #1: deleting a case left its analysis_results rows behind."""
    body = upload(client, jpeg_bytes).json()
    _finish(body["id"])
    assert db.execute("SELECT COUNT(*) FROM analysis_results WHERE case_id=?",
                      (body["id"],)).fetchone()[0] == 1
    assert client.delete(f"/api/cases/{body['caseId']}").status_code == 204
    assert db.execute("SELECT COUNT(*) FROM analysis_results WHERE case_id=?",
                      (body["id"],)).fetchone()[0] == 0


def test_bug1_orphans_from_older_versions_are_purged(db):
    from app.database import purge_orphans
    db.execute("PRAGMA foreign_keys=OFF")
    db.execute("INSERT INTO analysis_results (id, case_id, model_name, confidence, label)"
               " VALUES ('orphan-1', 'no-such-case', 'm', 1, 'X')")
    db.commit()
    assert asyncio.run(purge_orphans()) >= 1
    assert db.execute("SELECT COUNT(*) FROM analysis_results WHERE id='orphan-1'"
                      ).fetchone()[0] == 0


def test_bug7_average_risk_ignores_processing_and_failed(client, jpeg_bytes, db):
    """BUG #7: processing/failed cases (risk 0) dragged the average down."""
    db.execute("DELETE FROM cases"); db.commit()
    done = upload(client, jpeg_bytes, title="done").json()
    _finish(done["id"], status="manipulated", risk=80.0)
    upload(client, jpeg_bytes + b"\0", title="still processing")
    stats = client.get("/api/stats").json()
    assert stats["processing"] == 1
    assert stats["avgRiskScore"] == 80.0


def test_bug6_client_source_url_is_not_indexed(client, jpeg_bytes):
    """BUG #6: any client could bind any verdict to any URL (cache poisoning)."""
    from app.queue import cache
    sha = cache.content_hash(jpeg_bytes)
    cache.store("image", sha, cache.build_payload(
        media_type="image", risk=90, likelihood=90, status="manipulated",
        rows=[], source_case_id="x", source_case_ref="CASE-X", source_file=None))
    victim = "https://news.example/genuine-photo.jpg"
    upload(client, jpeg_bytes, source_url=victim)
    hit = client.get("/api/cache/lookup",
                     params={"media_type": "image", "url": victim}).json()
    assert hit["hit"] is False


def test_bug6_worker_indexes_only_server_fetched_urls(monkeypatch, tmp_path):
    from app.queue import cache, tasks
    f = tmp_path / "e.jpg"; f.write_bytes(b"\xff\xd8\xff" + b"0" * 300)
    case_id = str(uuid.uuid4())
    _insert_case(case_id)
    monkeypatch.setattr(tasks, "_run", lambda *a: (
        12.0, 12.0, "authentic",
        [{"id": str(uuid.uuid4()), "model_name": "Image Ensemble (fused)",
          "confidence": 12.0, "label": "AUTHENTIC",
          "details": json.dumps({"tier": "summary", "confidence": 1.0})}]))
    claimed = "https://claimed.example/not-verified.jpg"
    out = tasks.analyze_case.apply(args=[case_id, "image", str(f), "deadbeef" * 8,
                                         claimed, ""]).get()
    assert out["status"] == "authentic"
    assert cache.lookup_by_url("image", claimed) == (None, None)


def _insert_case(case_db_id):
    from app.queue import tasks
    conn = tasks._connect()
    conn.execute("INSERT INTO cases (id, case_id, title, media_type) VALUES (?,?,?,?)",
                 (case_db_id, "CASE-" + case_db_id[:8].upper(), "t", "image"))
    conn.close()


def test_verdict_can_still_be_overridden_through_patch_known_limitation(client, jpeg_bytes):
    """Documented limitation (no authentication yet): PATCH can change status."""
    body = upload(client, jpeg_bytes).json()
    r = client.patch(f"/api/cases/{body['caseId']}", json={"status": "authentic"})
    assert r.status_code == 200 and r.json()["status"] == "authentic"
