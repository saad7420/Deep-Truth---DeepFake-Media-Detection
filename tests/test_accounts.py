"""Accounts, ownership and plan limits."""
import uuid

from conftest import upload

ANON = {"Authorization": ""}


def _signup(client, plan=None):
    email = f"u-{uuid.uuid4().hex[:8]}@deeptruth.test"
    r = client.post("/api/auth/signup", json={"email": email, "password": "correct-horse"},
                    headers=ANON)
    assert r.status_code == 201, r.text
    headers = {"Authorization": f"Bearer {r.json()['token']}"}
    if plan:
        assert client.post("/api/billing/plan", json={"plan": plan}, headers=headers).status_code == 200
    return email, headers


def test_console_upload_requires_sign_in(client, jpeg_bytes):
    r = client.post("/api/cases", data={"title": "x", "media_type": "image"},
                    files={"file": ("a.jpg", jpeg_bytes, "image/jpeg")}, headers=ANON)
    assert r.status_code == 401


def test_extension_may_still_upload_anonymously(client, jpeg_bytes):
    r = client.post("/api/cases", data={"title": "x", "media_type": "image"},
                    files={"file": ("a.jpg", jpeg_bytes, "image/jpeg")},
                    headers={**ANON, "Origin": "chrome-extension://abcdef"})
    assert r.status_code == 201
    assert r.json()["userId"] is None
    # ...and can poll it back without an account.
    assert client.get(f"/api/cases/{r.json()['caseId']}", headers=ANON).status_code == 200


def test_listing_cases_requires_sign_in(client):
    assert client.get("/api/cases", headers=ANON).status_code == 401


def test_new_account_starts_on_free_plan(client):
    _, h = _signup(client)
    me = client.get("/api/auth/me", headers=h).json()
    assert me["plan"] == "free"
    assert me["usage"] == {**me["usage"], "used": 0, "limit": 50, "maxMediaSeconds": 120}


def test_duplicate_email_rejected(client):
    email, _ = _signup(client)
    r = client.post("/api/auth/signup", json={"email": email.upper(), "password": "another-pass"},
                    headers=ANON)
    assert r.status_code == 409


def test_login_and_wrong_password(client):
    email, _ = _signup(client)
    ok = client.post("/api/auth/login", json={"email": email, "password": "correct-horse"}, headers=ANON)
    assert ok.status_code == 200 and ok.json()["token"]
    bad = client.post("/api/auth/login", json={"email": email, "password": "wrong-horse"}, headers=ANON)
    assert bad.status_code == 401
    missing = client.post("/api/auth/login", json={"email": "nobody@x.test", "password": "x" * 9}, headers=ANON)
    assert missing.status_code == 401
    assert bad.json()["detail"] == missing.json()["detail"]


def test_logout_ends_session(client):
    _, h = _signup(client)
    assert client.post("/api/auth/logout", headers=h).status_code == 204
    assert client.get("/api/auth/me", headers=h).status_code == 401


def test_short_password_rejected(client):
    r = client.post("/api/auth/signup", json={"email": "s@deeptruth.test", "password": "short"},
                    headers=ANON)
    assert r.status_code == 422


def test_upload_counts_against_quota_and_is_blocked_at_limit(client, jpeg_bytes, db):
    _, h = _signup(client)
    r = client.post("/api/cases", data={"title": "mine", "media_type": "image"},
                    files={"file": ("a.jpg", jpeg_bytes, "image/jpeg")}, headers=h)
    assert r.status_code == 201
    me = client.get("/api/auth/me", headers=h).json()
    assert me["usage"]["used"] == 1

    # Fill the rest of the month's Free allowance directly, then try again.
    uid = me["id"]
    for i in range(49):
        db.execute("INSERT INTO cases (id, case_id, title, media_type, status, user_id) "
                   "VALUES (?, ?, 't', 'image', 'authentic', ?)",
                   (str(uuid.uuid4()), f"CASE-Q{uuid.uuid4().hex[:7]}", uid))
    db.commit()
    blocked = client.post("/api/cases", data={"title": "over", "media_type": "image"},
                          files={"file": ("a.jpg", jpeg_bytes, "image/jpeg")}, headers=h)
    assert blocked.status_code == 402
    assert "Upgrade" in blocked.json()["detail"]

    # A (demo) upgrade lifts the limit.
    assert client.post("/api/billing/plan", json={"plan": "starter", "billing": "annual"},
                       headers=h).json()["usage"]["limit"] == 1000
    again = client.post("/api/cases", data={"title": "after", "media_type": "image"},
                        files={"file": ("a.jpg", jpeg_bytes, "image/jpeg")}, headers=h)
    assert again.status_code == 201


def test_failed_cases_do_not_use_quota(client, db):
    _, h = _signup(client)
    uid = client.get("/api/auth/me", headers=h).json()["id"]
    db.execute("INSERT INTO cases (id, case_id, title, media_type, status, user_id) "
               "VALUES (?, ?, 't', 'image', 'failed', ?)",
               (str(uuid.uuid4()), f"CASE-F{uuid.uuid4().hex[:7]}", uid))
    db.commit()
    assert client.get("/api/auth/me", headers=h).json()["usage"]["used"] == 0


def test_cases_are_private_to_their_owner(client, jpeg_bytes):
    _, alice = _signup(client)
    _, bob = _signup(client)
    case = client.post("/api/cases", data={"title": "alice-only", "media_type": "image"},
                       files={"file": ("a.jpg", jpeg_bytes, "image/jpeg")}, headers=alice).json()
    cid = case["caseId"]

    assert client.get(f"/api/cases/{cid}", headers=alice).status_code == 200
    assert client.get(f"/api/cases/{cid}", headers=bob).status_code == 404
    assert client.get(f"/api/cases/{cid}", headers=ANON).status_code == 404
    assert client.delete(f"/api/cases/{cid}", headers=bob).status_code == 404
    assert cid not in [c["caseId"] for c in client.get("/api/cases", headers=bob).json()["cases"]]
    assert cid in [c["caseId"] for c in client.get("/api/cases", headers=alice).json()["cases"]]
    assert client.get("/api/stats", headers=bob).json()["totalCases"] == 0


def test_plans_catalogue_is_public(client):
    body = client.get("/api/plans", headers=ANON).json()
    ids = [p["id"] for p in body["plans"]]
    assert ids == ["free", "starter", "business", "enterprise"]
    starter = body["plans"][1]
    assert starter["annualSavings"] == 120 and starter["popular"]
