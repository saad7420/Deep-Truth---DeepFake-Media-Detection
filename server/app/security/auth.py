"""Accounts: password hashing, bearer-token sessions and usage accounting.

* Passwords — scrypt (stdlib hashlib), random 16-byte salt, stored as
  ``scrypt$<n>$<r>$<p>$<salt hex>$<hash hex>`` so cost parameters can be
  raised later without invalidating existing hashes.
* Sessions — an opaque random token goes to the client; only its SHA-256 is
  stored, so the sessions table can't be replayed if the database leaks.
  Tokens travel in ``Authorization: Bearer <token>``.
* Usage — a "detection" is a case the user opened this calendar month (UTC)
  that did not fail. Failed analyses don't burn quota.
"""
# No `from __future__ import annotations`: FastAPI resolves these dependency
# signatures at runtime (see the note in ratelimit.py).
import hashlib
import hmac
import os
import re
import secrets
from datetime import datetime, timedelta, timezone
from typing import Optional

from fastapi import HTTPException, Request

from app import plans
from app.database import get_db

SESSION_DAYS = int(os.getenv("SESSION_DAYS", "30"))
_SCRYPT_N, _SCRYPT_R, _SCRYPT_P = 2 ** 14, 8, 1
EMAIL_RE = re.compile(r"^[^\s@]+@[^\s@]+\.[^\s@]+$")

#: Browser-extension origins, which may still submit cases anonymously.
EXTENSION_ORIGIN_RE = re.compile(
    os.getenv("ALLOWED_ORIGIN_REGEX", r"^(chrome-extension|moz-extension)://.*$"))


# ── Passwords ────────────────────────────────────────────────────────────────

def hash_password(password: str) -> str:
    salt = secrets.token_bytes(16)
    digest = hashlib.scrypt(password.encode(), salt=salt, n=_SCRYPT_N, r=_SCRYPT_R,
                            p=_SCRYPT_P, dklen=32)
    return f"scrypt${_SCRYPT_N}${_SCRYPT_R}${_SCRYPT_P}${salt.hex()}${digest.hex()}"


def verify_password(password: str, stored: str) -> bool:
    try:
        algo, n, r, p, salt_hex, hash_hex = stored.split("$")
        if algo != "scrypt":
            return False
        digest = hashlib.scrypt(password.encode(), salt=bytes.fromhex(salt_hex),
                                n=int(n), r=int(r), p=int(p), dklen=len(hash_hex) // 2)
        return hmac.compare_digest(digest.hex(), hash_hex)
    except (ValueError, TypeError):
        return False


# A real hash to verify against when the email is unknown, so a login for a
# missing account takes as long as one with a wrong password.
_DUMMY_HASH = hash_password(secrets.token_hex(8))


def burn_time(password: str) -> None:
    verify_password(password, _DUMMY_HASH)


# ── Sessions ─────────────────────────────────────────────────────────────────

def _token_hash(token: str) -> str:
    return hashlib.sha256(token.encode()).hexdigest()


async def create_session(user_id: str) -> str:
    token = secrets.token_urlsafe(32)
    expires = (datetime.now(timezone.utc) + timedelta(days=SESSION_DAYS)).strftime("%Y-%m-%d %H:%M:%S")
    db = await get_db()
    try:
        await db.execute(
            "INSERT INTO sessions (token_hash, user_id, expires_at) VALUES (?, ?, ?)",
            (_token_hash(token), user_id, expires))
        await db.commit()
    finally:
        await db.close()
    return token


async def delete_session(token: str) -> None:
    db = await get_db()
    try:
        await db.execute("DELETE FROM sessions WHERE token_hash = ?", (_token_hash(token),))
        await db.commit()
    finally:
        await db.close()


def bearer_token(request: Request) -> Optional[str]:
    header = request.headers.get("authorization", "")
    scheme, _, token = header.partition(" ")
    return token.strip() or None if scheme.lower() == "bearer" else None


async def optional_user(request: Request) -> Optional[dict]:
    """The signed-in user, or None. An invalid/expired token counts as none."""
    token = bearer_token(request)
    if not token:
        return None
    db = await get_db()
    try:
        async with db.execute(
            """
            SELECT u.* FROM sessions s JOIN users u ON u.id = s.user_id
            WHERE s.token_hash = ? AND s.expires_at > datetime('now')
            """,
            (_token_hash(token),),
        ) as cur:
            row = await cur.fetchone()
    finally:
        await db.close()
    return dict(row) if row else None


async def require_user(request: Request) -> dict:
    user = await optional_user(request)
    if user is None:
        raise HTTPException(401, "Sign in to continue.")
    return user


def is_extension_request(request: Request) -> bool:
    return bool(EXTENSION_ORIGIN_RE.match(request.headers.get("origin", "")))


# ── Usage ────────────────────────────────────────────────────────────────────

async def detections_used(user_id: str) -> int:
    start, end = plans.period_bounds()
    db = await get_db()
    try:
        async with db.execute(
            """
            SELECT COUNT(*) FROM cases
            WHERE user_id = ? AND status != 'failed'
              AND created_at >= ? AND created_at < ?
            """,
            (user_id, start, end),
        ) as cur:
            return (await cur.fetchone())[0]
    finally:
        await db.close()


async def public_user(user: dict) -> dict:
    """The account as the console sees it: profile, plan and this month's usage."""
    p = plans.plan(user["plan"])
    start, end = plans.period_bounds()
    first, last = user.get("first_name") or "", user.get("last_name") or ""
    name = f"{first} {last}".strip() or user["email"].split("@")[0]
    return {
        "id": user["id"],
        "email": user["email"],
        "firstName": first or None,
        "lastName": last or None,
        "name": name,
        "plan": user["plan"],
        "planName": p["name"],
        "billing": user["billing"],
        "createdAt": user["created_at"],
        "usage": {
            "used": await detections_used(user["id"]),
            "limit": p["detections_per_month"],
            "maxMediaSeconds": p["max_media_seconds"],
            "periodStart": start,
            "periodEnd": end,
        },
    }
