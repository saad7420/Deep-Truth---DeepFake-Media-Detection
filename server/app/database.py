"""
Async SQLite database layer.
Switch to PostgreSQL by replacing the DB_URL and driver.
"""

import os
import aiosqlite

DB_PATH = os.getenv("DB_PATH", "forensics.db")

CREATE_CASES_TABLE = """
CREATE TABLE IF NOT EXISTS cases (
    id              TEXT PRIMARY KEY,
    case_id         TEXT NOT NULL UNIQUE,
    title           TEXT NOT NULL,
    media_type      TEXT NOT NULL CHECK(media_type IN ('image','video','audio')),
    status          TEXT NOT NULL DEFAULT 'processing'
                        CHECK(status IN ('processing','authentic','manipulated','inconclusive','failed')),
    risk_score      REAL NOT NULL DEFAULT 0,
    synthetic_likelihood REAL NOT NULL DEFAULT 0,
    file_name       TEXT,
    file_url        TEXT,
    file_size       INTEGER,
    user_id         TEXT,
    notes           TEXT,
    created_at      TEXT NOT NULL DEFAULT (datetime('now')),
    updated_at      TEXT NOT NULL DEFAULT (datetime('now'))
);
"""

CREATE_ANALYSIS_TABLE = """
CREATE TABLE IF NOT EXISTS analysis_results (
    id              TEXT PRIMARY KEY,
    case_id         TEXT NOT NULL REFERENCES cases(id) ON DELETE CASCADE,
    model_name      TEXT NOT NULL,
    confidence      REAL NOT NULL,
    label           TEXT NOT NULL,
    details         TEXT,          -- JSON blob
    created_at      TEXT NOT NULL DEFAULT (datetime('now'))
);
"""

# ── Accounts ─────────────────────────────────────────────────────────────────
# Passwords are stored as scrypt hashes (app/security/auth.py). Sessions hold
# only the SHA-256 of the bearer token, so a leaked database can't be replayed
# as live logins.
CREATE_USERS_TABLE = """
CREATE TABLE IF NOT EXISTS users (
    id              TEXT PRIMARY KEY,
    email           TEXT NOT NULL UNIQUE COLLATE NOCASE,
    first_name      TEXT,
    last_name       TEXT,
    password_hash   TEXT NOT NULL,
    plan            TEXT NOT NULL DEFAULT 'free'
                        CHECK(plan IN ('free','starter','business','enterprise')),
    billing         TEXT NOT NULL DEFAULT 'monthly'
                        CHECK(billing IN ('monthly','annual')),
    plan_changed_at TEXT,
    created_at      TEXT NOT NULL DEFAULT (datetime('now'))
);
"""

CREATE_SESSIONS_TABLE = """
CREATE TABLE IF NOT EXISTS sessions (
    token_hash      TEXT PRIMARY KEY,
    user_id         TEXT NOT NULL REFERENCES users(id) ON DELETE CASCADE,
    created_at      TEXT NOT NULL DEFAULT (datetime('now')),
    expires_at      TEXT NOT NULL
);
"""

CREATE_INDEXES = (
    "CREATE INDEX IF NOT EXISTS idx_cases_user_created ON cases(user_id, created_at);",
    "CREATE INDEX IF NOT EXISTS idx_sessions_user ON sessions(user_id);",
)


async def get_db() -> aiosqlite.Connection:
    """Yield a connection; caller must close it."""
    conn = await aiosqlite.connect(DB_PATH)
    conn.row_factory = aiosqlite.Row
    # SQLite enforces foreign keys per connection, not per database. Without
    # this, ON DELETE CASCADE on analysis_results never fires and deleting a
    # case leaves its result rows behind.
    await conn.execute("PRAGMA foreign_keys=ON;")
    return conn


async def purge_orphans() -> int:
    """Delete analysis rows whose case no longer exists (left by older
    versions that deleted cases without foreign keys enabled)."""
    async with aiosqlite.connect(DB_PATH) as db:
        cur = await db.execute(
            "DELETE FROM analysis_results WHERE case_id NOT IN (SELECT id FROM cases)")
        await db.commit()
        return cur.rowcount or 0


async def init_db() -> None:
    """Create tables on first run."""
    async with aiosqlite.connect(DB_PATH) as db:
        db.row_factory = aiosqlite.Row
        await db.execute("PRAGMA journal_mode=WAL;")
        await db.execute("PRAGMA foreign_keys=ON;")
        await db.execute(CREATE_CASES_TABLE)
        await db.execute(CREATE_ANALYSIS_TABLE)
        await db.execute(CREATE_USERS_TABLE)
        await db.execute(CREATE_SESSIONS_TABLE)
        for stmt in CREATE_INDEXES:
            await db.execute(stmt)
        await db.execute("DELETE FROM sessions WHERE expires_at < datetime('now')")
        await db.commit()
    removed = await purge_orphans()
    print(f"[DB] Initialised at {DB_PATH}"
          + (f" (removed {removed} orphaned result rows)" if removed else ""))
