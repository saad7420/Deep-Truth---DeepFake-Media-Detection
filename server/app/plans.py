"""
Subscription plans — the single source of truth for pricing and limits.

The console's Plans page renders straight from GET /api/plans, and
POST /api/cases enforces `detections_per_month` and `max_media_seconds` from
here, so changing a number in this file changes both what is sold and what is
enforced.

Billing is a DEMO: POST /api/billing/plan switches a plan without taking
payment. Replace that endpoint with a payment provider's checkout + webhook
before charging anyone.
"""

from __future__ import annotations

from datetime import datetime, timezone

PLAN_ORDER = ("free", "starter", "business", "enterprise")

#: Annual billing is 20% off the monthly price (shown per month, billed yearly).
ANNUAL_DISCOUNT = 0.20

PLANS: dict[str, dict] = {
    "free": {
        "name": "Free",
        "tagline": "For trying out AI detection",
        "monthly_price": 0,
        "annual_price": 0,
        "detections_per_month": 50,
        "max_media_seconds": 120,
        "features": [
            "50 detections per month",
            "Up to 2 min voice per detection",
            "Up to 2 min video per detection",
            "Authentic / manipulated verdict",
            "Risk score (0–100)",
            "Web application access",
        ],
    },
    "starter": {
        "name": "Starter",
        "tagline": "For regular users",
        "monthly_price": 49,
        "annual_price": 39,
        "detections_per_month": 1_000,
        "max_media_seconds": 600,
        "popular": True,
        "features": [
            "1,000 detections per month",
            "Up to 10 min voice per detection",
            "Up to 10 min video per detection",
            "Per-checkpoint confidence scores",
            "PDF forensic reports",
            "API access",
            "Email support",
            "All Free features",
        ],
    },
    "business": {
        "name": "Business",
        "tagline": "For teams and organizations",
        "monthly_price": 199,
        "annual_price": 159,
        "detections_per_month": 5_000,
        "max_media_seconds": 600,
        "features": [
            "5,000 detections per month",
            "Up to 10 min voice per detection",
            "Up to 10 min video per detection",
            "API access",
            "Priority email support",
            "All Starter features",
        ],
    },
    "enterprise": {
        "name": "Enterprise",
        "tagline": "For large-scale operations",
        "monthly_price": 599,
        "annual_price": 479,
        "detections_per_month": 20_000,
        "max_media_seconds": 600,
        "features": [
            "20,000 detections per month",
            "Up to 10 min voice per detection",
            "Up to 10 min video per detection",
            "API access",
            "Priority email support",
            "All Business features",
        ],
    },
}


def plan(plan_id: str) -> dict:
    return PLANS.get(plan_id) or PLANS["free"]


def public_plans() -> list[dict]:
    """Plans in display order, camelCased for the console."""
    out = []
    for pid in PLAN_ORDER:
        p = PLANS[pid]
        out.append({
            "id": pid,
            "name": p["name"],
            "tagline": p["tagline"],
            "monthlyPrice": p["monthly_price"],
            "annualPrice": p["annual_price"],
            "annualSavings": (p["monthly_price"] - p["annual_price"]) * 12,
            "detectionsPerMonth": p["detections_per_month"],
            "maxMediaSeconds": p["max_media_seconds"],
            "popular": bool(p.get("popular")),
            "features": p["features"],
        })
    return out


def period_bounds(now: datetime | None = None) -> tuple[str, str]:
    """Current usage window: the calendar month in UTC, as SQLite datetimes."""
    now = now or datetime.now(timezone.utc)
    start = now.replace(day=1, hour=0, minute=0, second=0, microsecond=0)
    end = (start.replace(year=start.year + 1, month=1) if start.month == 12
           else start.replace(month=start.month + 1))
    fmt = "%Y-%m-%d %H:%M:%S"
    return start.strftime(fmt), end.strftime(fmt)
