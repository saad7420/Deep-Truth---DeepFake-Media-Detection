"""
Accounts, plans and (demo) billing.

  POST /api/auth/signup   create an account, returns {token, user}
  POST /api/auth/login    exchange email + password for {token, user}
  POST /api/auth/logout   end this session
  GET  /api/auth/me       the signed-in account with plan + usage
  GET  /api/plans         the plan catalogue (public)
  POST /api/billing/plan  DEMO — switch plan without payment
"""

from __future__ import annotations

import uuid
from typing import Literal, Optional

from fastapi import APIRouter, Depends, HTTPException, Request
from pydantic import BaseModel, Field

from app import plans
from app.database import get_db
from app.security import ratelimit
from app.security.auth import (
    EMAIL_RE,
    bearer_token,
    burn_time,
    create_session,
    delete_session,
    hash_password,
    public_user,
    require_user,
    verify_password,
)

router = APIRouter()

MIN_PASSWORD = 8


class SignupBody(BaseModel):
    email: str = Field(..., max_length=254)
    password: str = Field(..., max_length=200)
    first_name: Optional[str] = Field(None, alias="firstName", max_length=80)
    last_name: Optional[str] = Field(None, alias="lastName", max_length=80)

    model_config = {"populate_by_name": True}


class LoginBody(BaseModel):
    email: str = Field(..., max_length=254)
    password: str = Field(..., max_length=200)


class PlanBody(BaseModel):
    plan: Literal["free", "starter", "business", "enterprise"]
    billing: Literal["monthly", "annual"] = "monthly"


async def _user_by_email(email: str) -> dict | None:
    db = await get_db()
    try:
        async with db.execute("SELECT * FROM users WHERE email = ?", (email,)) as cur:
            row = await cur.fetchone()
    finally:
        await db.close()
    return dict(row) if row else None


async def _user_by_id(user_id: str) -> dict:
    db = await get_db()
    try:
        async with db.execute("SELECT * FROM users WHERE id = ?", (user_id,)) as cur:
            return dict(await cur.fetchone())
    finally:
        await db.close()


@router.post("/auth/signup", status_code=201, dependencies=[Depends(ratelimit.write)])
async def signup(body: SignupBody):
    email = body.email.strip().lower()
    if not EMAIL_RE.match(email):
        raise HTTPException(422, "Enter a valid email address.")
    if len(body.password) < MIN_PASSWORD:
        raise HTTPException(422, f"Use at least {MIN_PASSWORD} characters for your password.")
    if await _user_by_email(email):
        raise HTTPException(409, "An account with this email already exists. Sign in instead.")

    user_id = str(uuid.uuid4())
    db = await get_db()
    try:
        await db.execute(
            "INSERT INTO users (id, email, first_name, last_name, password_hash) VALUES (?, ?, ?, ?, ?)",
            (user_id, email, (body.first_name or "").strip() or None,
             (body.last_name or "").strip() or None, hash_password(body.password)),
        )
        await db.commit()
    finally:
        await db.close()

    token = await create_session(user_id)
    return {"token": token, "user": await public_user(await _user_by_id(user_id))}


@router.post("/auth/login", dependencies=[Depends(ratelimit.write)])
async def login(body: LoginBody):
    user = await _user_by_email(body.email.strip().lower())
    if user is None:
        burn_time(body.password)
        raise HTTPException(401, "Incorrect email or password.")
    if not verify_password(body.password, user["password_hash"]):
        raise HTTPException(401, "Incorrect email or password.")
    token = await create_session(user["id"])
    return {"token": token, "user": await public_user(user)}


@router.post("/auth/logout", status_code=204)
async def logout(request: Request):
    token = bearer_token(request)
    if token:
        await delete_session(token)


@router.get("/auth/me", dependencies=[Depends(ratelimit.read)])
async def me(user: dict = Depends(require_user)):
    return await public_user(user)


@router.get("/plans", dependencies=[Depends(ratelimit.read)])
async def list_plans():
    return {"plans": plans.public_plans(), "annualDiscount": plans.ANNUAL_DISCOUNT, "demoBilling": True}


@router.post("/billing/plan", dependencies=[Depends(ratelimit.write)])
async def change_plan(body: PlanBody, user: dict = Depends(require_user)):
    """DEMO billing: switches the plan immediately and charges nothing.

    Swap for a payment provider's checkout session + webhook before going live.
    """
    billing = "monthly" if body.plan == "free" else body.billing
    db = await get_db()
    try:
        await db.execute(
            "UPDATE users SET plan = ?, billing = ?, plan_changed_at = datetime('now') WHERE id = ?",
            (body.plan, billing, user["id"]),
        )
        await db.commit()
    finally:
        await db.close()
    return await public_user(await _user_by_id(user["id"]))
