"""
App factory — wires up CORS, routes, startup/shutdown hooks.
"""

from contextlib import asynccontextmanager
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles
import os

from app.database import init_db
from app.routers import auth, cases, health, queue


@asynccontextmanager
async def lifespan(application: FastAPI):
    """Initialise the SQLite database on startup."""
    await init_db()
    yield


def create_app() -> FastAPI:
    application = FastAPI(
        title="ForensicsHub API",
        description="Deepfake & synthetic media detection backend.",
        version="1.0.0",
        lifespan=lifespan,
        docs_url="/api/docs",
        redoc_url="/api/redoc",
        openapi_url="/api/openapi.json",
    )

    # ── CORS ─────────────────────────────────────────────────────────────────
    # Two classes of caller reach this API from a browser:
    #   1. the Next.js console, on a normal http origin (ALLOWED_ORIGINS)
    #   2. the Chrome extension's service worker, whose Origin header is
    #      `chrome-extension://<id>` — an id that changes every time the
    #      unpacked extension is reloaded, so it can't be enumerated in .env
    #      and is matched by pattern instead.
    #
    # `allow_credentials=True` alongside `allow_origins=["*"]` is rejected by
    # every browser: the spec forbids echoing the wildcard on a credentialed
    # request. The wildcard therefore drops credentials rather than silently
    # producing a config that fails at runtime. Nothing here uses cookies —
    # the extension sends no credentials — so this costs nothing.
    raw_origins = os.getenv("ALLOWED_ORIGINS", "*")
    wildcard = raw_origins.strip() == "*"
    origins = [] if wildcard else [o.strip() for o in raw_origins.split(",") if o.strip()]

    extension_origin_re = os.getenv(
        "ALLOWED_ORIGIN_REGEX",
        r"^(chrome-extension|moz-extension)://.*$",
    )

    application.add_middleware(
        CORSMiddleware,
        allow_origins=["*"] if wildcard else origins,
        allow_origin_regex=None if wildcard else extension_origin_re,
        allow_credentials=not wildcard,
        allow_methods=["*"],
        allow_headers=["*"],
        expose_headers=["X-Request-ID"],
    )

    # ── Security headers ─────────────────────────────────────────────────────
    # Evidence is attacker-supplied content served from the API's own origin.
    # `nosniff` stops a browser guessing a script/HTML type from the bytes, and
    # the sandbox CSP means that even if a file were rendered as a document it
    # could not run script or reach this origin's storage. Neither header
    # affects <img>/<video>/<audio> embedding in the console.
    @application.middleware("http")
    async def security_headers(request, call_next):
        response = await call_next(request)
        response.headers.setdefault("X-Content-Type-Options", "nosniff")
        if request.url.path.startswith(("/uploads/", "/artifacts/")):
            response.headers["Content-Security-Policy"] = "default-src 'none'; sandbox"
            response.headers["Cross-Origin-Resource-Policy"] = "cross-origin"
        return response

    # ── Static file serving (uploaded evidence files) ────────────────────────
    upload_dir = os.getenv("UPLOAD_DIR", "uploads")
    os.makedirs(upload_dir, exist_ok=True)
    application.mount("/uploads", StaticFiles(directory=upload_dir), name="uploads")

    # Rendered artifact maps (M7 FE-3). Its own mount rather than a
    # subdirectory of uploads/: these are derived files, regenerable from the
    # preprocessing cache, and safe to delete wholesale — which is emphatically
    # not true of the evidence a case is built on.
    artifact_dir = os.getenv("ARTIFACT_DIR", "artifacts")
    os.makedirs(artifact_dir, exist_ok=True)
    application.mount("/artifacts", StaticFiles(directory=artifact_dir),
                      name="artifacts")

    # ── Routers ───────────────────────────────────────────────────────────────
    application.include_router(health.router, prefix="/api", tags=["health"])
    application.include_router(cases.router, prefix="/api", tags=["cases"])
    application.include_router(queue.router, prefix="/api", tags=["queue"])
    application.include_router(auth.router, prefix="/api", tags=["auth"])

    return application
