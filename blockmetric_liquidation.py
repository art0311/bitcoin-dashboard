"""Read-only Blockmetric liquidation map adapter for Streamlit BTC/ETH dashboard.

This module is an isolated replacement for the Swolecharts function. It preserves
keys consumed by directional_score_core: valid, price, long, short, asof, version,
reason. 'long' and 'short' are the strongest USD buckets on each side, not
market-wide or Binance/Bybit liquidation estimates.

Optional Streamlit Secret: BLOCKMETRIC_API_KEY. Without it public trial limits
may be exceeded (see blockmetric.io/docs/api). Do not store credentials here.
"""
from datetime import datetime, timezone
import math
import os
import requests
import streamlit as st

API_BASE = "https://api.blockmetric.io/v1/liqmap"
MAX_AGE_SEC = 2 * 3600


def _finite_positive(value):
    try:
        v = float(value)
        return v if math.isfinite(v) and v > 0 else None
    except (ValueError, TypeError):
        return None


def _access_key():
    key = os.getenv("BLOCKMETRIC_API_KEY", "").strip()
    if key:
        return key
    try:
        return str(st.secrets.get("BLOCKMETRIC_API_KEY", "")).strip()
    except Exception:
        return ""


def _parse_snapshot(payload, ticker, now=None):
    out = {"valid": False, "reason": "Unavailable", "price": None,
           "long": None, "short": None, "asof": None, "version": "Blockmetric tracked-position map",
           "provider": "Blockmetric", "coverage": "Tracked DEX positions (not CEX estimates)"}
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
    stamp = d.get("updatedAt")
    try:
        observed = datetime.fromisoformat(str(stamp).replace("Z", "+00:00"))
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
    # px is documented as the bucket's LOWER EDGE, so display its midpoint
    # rather than implying px is an exact liquidation trigger price.
    if width is None:
        out["reason"] = "Liquidation bucket size unavailable."
        return out
    buckets = d.get("buckets")
    if not isinstance(buckets, list):
        out["reason"] = "No liquidation price buckets in the response."
        return out
    for item in buckets:
        if not isinstance(item, dict):
            continue
        lower = _finite_positive(item.get("px"))
        if lower is None:
            continue
        middle = lower + width/2
        for side, amount_key in (("long", "longUsd"), ("short", "shortUsd")):
            amount = _finite_positive(item.get(amount_key))
            if amount is None:
                continue
            if (side == "long" and middle >= mark) or (side == "short" and middle <= mark):
                continue
            candidate = {"price": middle, "usd": amount,
                         "distance_pct": 100 * (middle / mark - 1)}
            if out[side] is None or candidate["usd"] > out[side]["usd"]:
                out[side] = candidate
    out["valid"] = bool(out["long"] or out["short"])
    out["reason"] = "OK" if out["valid"] else "No qualifying liquidation buckets in tracked positions."
    return out


@st.cache_data(ttl=300, show_spinner=False)
def fetch_modeled_liquidation_zones(ticker):
    """Strongest estimated long and short liquidation buckets (USD) from Blockmetric."""
    ticker = str(ticker).upper()
    result = {"valid": False, "reason": "Unsupported asset", "price": None,
              "long": None, "short": None, "asof": None,
              "version": "Blockmetric tracked-position map", "provider": "Blockmetric"}
    if ticker not in ("BTC", "ETH"):
        return result
    headers = {"Accept": "application/json", "User-Agent": "CryptoDashboard/1.0"}
    key = _access_key()
    if key:
        headers["Authorization"] = f"Bearer {key}"
    else:
        headers["X-Blockmetric-Access"] = "public"
    try:
        response = requests.get(f"{API_BASE}/{ticker}", headers=headers, timeout=15)
        if response.status_code in (401, 403, 429):
            result["reason"] = f"Blockmetric API HTTP {response.status_code}: check free key or request limits."
            return result
        response.raise_for_status()
        return _parse_snapshot(response.json(), ticker)
    except (requests.RequestException, ValueError, TypeError) as exc:
        result["reason"] = f"Blockmetric API unavailable ({type(exc).__name__})."
        return result
