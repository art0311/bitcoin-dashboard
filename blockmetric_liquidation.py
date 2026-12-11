"""Read-only Blockmetric liquidation buckets for BTC/ETH Streamlit dashboard.

Strongest buckets remain in long/short for backwards compatibility with
24-hour directional scoring. Nearby candidate buckets are separate fields.
Blockmetric reports tracked-position exposure, not worldwide liquidations.
"""
from datetime import datetime, timezone
import math
import os
import requests
import streamlit as st

API_BASE = "https://api.blockmetric.io/v1/liqmap"
MAX_AGE_SEC = 2 * 3600
NEAR_MAX_DISTANCE_PCT = 15.0  # research display window, not predicted move
NEAR_MIN_USD = 1_000_000      # minimum exposed value for 'significant'
NEAR_RELATIVE_THRESHOLD = 0.10  # at least 10% of strongest side bucket


def _finite_positive(value):
    try:
        v = float(value)
        return v if math.isfinite(v) and v > 0 else None
    except (ValueError, TypeError, OverflowError):
        return None


def _access_key():
    key = os.getenv("BLOCKMETRIC_API_KEY", "").strip()
    if key:
        return key
    try:
        return str(st.secrets.get("BLOCKMETRIC_API_KEY", "")).strip()
    except Exception:
        return ""


def _blank(reason="Unavailable"):
    return {
        "valid": False, "reason": reason, "price": None,
        "long": None, "short": None,  # backwards compatibility; largest USD bucket
        "long_near": None, "short_near": None,
        "long_top": [], "short_top": [],
        "long_near_candidates": [], "short_near_candidates": [],
        "near_search_pct": NEAR_MAX_DISTANCE_PCT,
        "near_min_usd": NEAR_MIN_USD,
        "asof": None, "version": "Blockmetric tracked-position map",
        "provider": "Blockmetric",
        "coverage": "Tracked DEX positions only; not global CEX liquidation exposure",
    }


def _parse_snapshot(payload, ticker, now=None):
    out = _blank()
    now = now or datetime.now(timezone.utc)
    if not isinstance(payload, dict) or not isinstance(payload.get("data"), dict):
        out["reason"] = "Blockmetric returned no usable data object."
        return out
    d = payload["data"]
    if str(d.get("coin", "")).upper() != ticker:
        out["reason"] = "Provider coin mismatch."
        return out
    mark = _finite_positive(d.get("mark"))
    if mark is None:
        out["reason"] = "Blockmetric mark price unavailable."
        return out
    out["price"] = mark
    try:
        observed = datetime.fromisoformat(str(d.get("updatedAt")).replace("Z", "+00:00"))
        if observed.tzinfo is None:
            raise ValueError("Missing timezone")
        age = (now - observed.astimezone(timezone.utc)).total_seconds()
        if age < -300 or age > MAX_AGE_SEC:
            out["reason"] = "Liquidation snapshot older than 2 hours or timestamp invalid."
            return out
        out["asof"] = observed.astimezone(timezone.utc).strftime("%Y-%m-%d %H:%M UTC")
    except (ValueError, TypeError, OverflowError):
        out["reason"] = "Snapshot timestamp missing or invalid."
        return out

    width = _finite_positive(d.get("bucketSize"))
    if width is None:
        out["reason"] = "Liquidation bucket size unavailable."
        return out
    buckets = d.get("buckets")
    if not isinstance(buckets, list):
        out["reason"] = "No liquidation price buckets in the response."
        return out

    by_side = {"long": [], "short": []}
    for item in buckets:
        if not isinstance(item, dict):
            continue
        lower = _finite_positive(item.get("px"))
        if lower is None:
            continue
        middle = lower + width / 2  # endpoint 'px' is lower bucket edge
        for side, amount_key in (("long", "longUsd"), ("short", "shortUsd")):
            amount = _finite_positive(item.get(amount_key))
            if amount is None:
                continue
            if (side == "long" and middle >= mark) or (side == "short" and middle <= mark):
                continue
            by_side[side].append({
                "price": middle, "usd": amount,
                "distance_pct": 100 * (middle / mark - 1),
                "bucket_low": lower, "bucket_high": lower + width,
            })

    for side in ("long", "short"):
        vals = by_side[side]
        if not vals:
            continue
        strongest = max(vals, key=lambda x: x["usd"])
        out[side] = strongest  # do not change legacy directional-score inputs
        out[f"{side}_top"] = sorted(vals, key=lambda x: x["usd"], reverse=True)[:3]
        threshold = max(NEAR_MIN_USD, NEAR_RELATIVE_THRESHOLD * strongest["usd"])
        near = [v for v in vals if abs(v["distance_pct"]) <= NEAR_MAX_DISTANCE_PCT and v["usd"] >= threshold]
        near.sort(key=lambda x: (abs(x["distance_pct"]), -x["usd"]))
        out[f"{side}_near_candidates"] = near[:3]
        out[f"{side}_near"] = near[0] if near else None

    out["valid"] = bool(out["long"] or out["short"])
    out["reason"] = "OK" if out["valid"] else "No qualifying liquidation buckets in tracked positions."
    return out


@st.cache_data(ttl=300, show_spinner=False)
def fetch_modeled_liquidation_zones(ticker):
    """Blockmetric tracked-position price buckets, cached for five minutes."""
    ticker = str(ticker).upper()
    if ticker not in ("BTC", "ETH"):
        return _blank("Unsupported asset")
    headers = {"Accept": "application/json", "User-Agent": "CryptoDashboard/1.0"}
    key = _access_key()
    if key:
        headers["Authorization"] = f"Bearer {key}"
    else:
        headers["X-Blockmetric-Access"] = "public"
    try:
        response = requests.get(f"{API_BASE}/{ticker}", headers=headers, timeout=15)
        if response.status_code in (401, 403, 429):
            return _blank(f"Blockmetric API HTTP {response.status_code}: check free key or request limits.")
        response.raise_for_status()
        return _parse_snapshot(response.json(), ticker)
    except (requests.RequestException, ValueError, TypeError) as exc:
        return _blank(f"Blockmetric API unavailable ({type(exc).__name__}).")
