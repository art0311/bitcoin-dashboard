"""Read-only Ethereum 24-hour directional score test.

Development only. Calls the existing scoring function with ETH-specific feeds,
without importing the Supabase storage module, capturing records, or trading.
The ETH recording and liquidation feature flags deliberately remain OFF.
"""
from __future__ import annotations

import math
import os
from datetime import datetime, timezone

import pandas as pd
import yfinance as yf

from asset_config import get_asset
from directional_asset_sources import fetch_asset_derivatives, fetch_asset_etf_history
from directional_score_core import compute_directional_outlook
from directional_sources import fetch_modeled_liquidation_zones


def yahoo_closes(symbol: str, *, interval: str, period: str) -> pd.Series:
    raw = yf.download(symbol, interval=interval, period=period,
                      auto_adjust=True, progress=False, threads=False)
    if raw is None or raw.empty:
        raise RuntimeError(f"Yahoo {symbol} {interval} data unavailable")
    if isinstance(raw.columns, pd.MultiIndex):
        raw.columns = raw.columns.get_level_values(0)
    if "Close" not in raw.columns:
        raise RuntimeError(f"Yahoo {symbol} response missing Close")
    series = raw["Close"].dropna().astype(float)
    series.index = pd.to_datetime(series.index, utc=True)
    series = series[~series.index.duplicated(keep="last")].sort_index()
    if series.empty:
        raise RuntimeError(f"Yahoo {symbol} returned no closing prices")
    return series


def sanitize_derivatives(ctx: dict) -> dict:
    """Reuse the six-hour freshness rule from the BTC recorder."""
    ctx = dict(ctx)
    now = datetime.now(timezone.utc)
    for stamp_name in ("ratio_asof", "oi_asof"):
        value = ctx.get(stamp_name)
        if value:
            try:
                stamp = datetime.strptime(value, "%Y-%m-%d %H:%M UTC").replace(tzinfo=timezone.utc)
            except ValueError:
                stamp = None
            if stamp is None or abs((now - stamp).total_seconds()) > 6 * 3600:
                if stamp_name == "ratio_asof":
                    ctx["long_pct"] = ctx["short_pct"] = None
                else:
                    ctx["oi_usd"] = ctx["oi_change_pct"] = None
                print(f"WARNING: excluded stale {stamp_name}")
    return ctx


def main() -> None:
    asset = get_asset("ETH")
    # Explicitly reject accidental changes to production feature flags.
    if asset.directional_tracking_enabled or asset.modeled_liquidations_enabled:
        raise RuntimeError("Safety check failed: ETH production flags should remain disabled")
    key = os.environ.get("COINALYZE_API_KEY", "").strip()
    if not key:
        raise RuntimeError("COINALYZE_API_KEY is missing")

    intraday = yahoo_closes(asset.yahoo_symbol, interval="5m", period="2d")
    price = float(intraday.iloc[-1])
    price_at = intraday.index[-1].to_pydatetime()
    age_seconds = (datetime.now(timezone.utc) - price_at).total_seconds()
    if not (math.isfinite(price) and price > 0 and 0 <= age_seconds <= 1800):
        raise RuntimeError("ETH price unavailable or older than 30 minutes")
    daily = yahoo_closes(asset.yahoo_symbol, interval="1d", period="1mo")
    print(f"ETH Yahoo price ${price:,.2f} at {price_at.isoformat()}")

    context = sanitize_derivatives(fetch_asset_derivatives(asset, key))
    print("ETH derivatives: contract=", context.get("contract"),
          "available=", context.get("available"),
          "fatal=", context.get("fatal"), "notes=", context.get("notes"))

    # Deliberately use the previously validated RAW ETH model in this test only.
    # The configured adapter keeps ETH zones disabled in production.
    zones = fetch_modeled_liquidation_zones(asset.symbol)
    print("ETH modeled zones: valid=", zones.get("valid"),
          "asof=", zones.get("asof"), "reason=", zones.get("reason"))
    if zones.get("valid"):
        ref = float(zones["price"])
        deviation = abs(ref / price - 1) * 100
        print(f"ETH zone reference ${ref:,.2f}; deviation vs Yahoo {deviation:.2f}%")
        if not (math.isfinite(deviation) and deviation <= 5):
            raise RuntimeError("ETH liquidation reference price differs from Yahoo by >5%")
    else:
        print("WARNING: no qualifying zones; scoring may lack sufficient coverage")

    etf, etf_meta = fetch_asset_etf_history(asset)
    print("ETH ETF: observations=", len(etf), "fresh publication=", etf_meta.get("fresh"),
          "latest session=", etf_meta.get("latest_session"),
          "reason=", etf_meta.get("reason"))
    if etf:
        session_age = (datetime.now(timezone.utc).date() - pd.Timestamp(etf[-1][0]).date()).days
        print(f"ETH ETF latest session age: {session_age} days; scoring accepts 0–4 days")
        if session_age > 4:
            print("NOTE: ETF component will be excluded by the existing scoring function")

    outlook = compute_directional_outlook(context, zones, daily, etf)
    print(f"ETH directional scoring: ready={outlook['ready']} coverage={outlook['coverage']:.0%}")
    for part in outlook.get("components", []):
        print(f"  - {part['name']}: weight={part['weight']:.0%}; "
              f"signal={part['signal']:+.3f}; {part['detail']}")
    if not outlook["ready"]:
        raise RuntimeError("ETH directional score not ready: " + str(outlook["reason"]))
    print(f"ETH 24h signal: {outlook['direction']} | "
          f"upside {outlook['up_score']}/100 | downside {outlook['down_score']}/100")
    print("DRY RUN COMPLETE: no Supabase import, no database writes, no production flags changed")


if __name__ == "__main__":
    main()
