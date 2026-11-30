"""Read-only validation of modeled ETH liquidation zones.

Run in GitHub Actions against the development branch. Does not update
asset_config, run directional scoring, or access Supabase.
"""
from __future__ import annotations

from datetime import datetime, timezone
import math
import sys

import pandas as pd
import yfinance as yf

from asset_config import get_asset
from directional_sources import fetch_modeled_liquidation_zones
from directional_asset_sources import fetch_asset_liquidation_zones


def reference_price(symbol: str) -> tuple[float, str]:
    data = yf.download(symbol, period="2d", interval="5m", progress=False,
                       auto_adjust=True, threads=False)
    if data is None or data.empty:
        raise RuntimeError("Independent Yahoo ETH price unavailable")
    if isinstance(data.columns, pd.MultiIndex):
        data.columns = data.columns.get_level_values(0)
    series = data["Close"].dropna()
    if series.empty:
        raise RuntimeError("Independent Yahoo ETH close unavailable")
    timestamp = pd.to_datetime(series.index[-1], utc=True)
    age_seconds = (datetime.now(timezone.utc) - timestamp.to_pydatetime()).total_seconds()
    if not 0 <= age_seconds <= 1800:
        raise RuntimeError(f"Independent ETH quote stale/future ({age_seconds:.0f}s)")
    price = float(series.iloc[-1])
    if not math.isfinite(price) or price <= 0:
        raise RuntimeError("Independent ETH quote invalid")
    return price, timestamp.isoformat()


def main() -> int:
    asset = get_asset("ETH")
    assert not asset.directional_tracking_enabled, "ETH recording must stay disabled"
    assert not asset.modeled_liquidations_enabled, "ETH zones must stay disabled"

    # Test the raw provider directly: the configured adapter deliberately
    # blocks ETH zones until this provider has passed validation.
    zones = fetch_modeled_liquidation_zones("ETH")
    guarded = fetch_asset_liquidation_zones(asset)
    assert guarded["valid"] is False, "ETH adapter guard must remain off"
    print("ETH asset guard: PASS (liquidation zones disabled; recording disabled)")
    print("ETH raw provider valid:", zones.get("valid"))
    print("ETH raw provider reason:", zones.get("reason"))
    print("ETH model version:", zones.get("version"))
    print("ETH model snapshot UTC:", zones.get("asof"))
    print("ETH reference price:", zones.get("price"))
    print("ETH strongest long liquidation below:", zones.get("long"))
    print("ETH strongest short liquidation above:", zones.get("short"))

    if not zones.get("valid"):
        print("VALIDATION INCOMPLETE: no fresh, qualifying ETH modeled zones. Do not enable.")
        return 1

    ref = float(zones["price"])
    if not math.isfinite(ref) or ref <= 0:
        print("VALIDATION FAILED: unusable ETH reference price")
        return 1
    for side, expected in (("long", "below"), ("short", "above")):
        zone = zones.get(side)
        if zone is None:
            print(f"{side}: no qualifying zone (allowed if other side exists)")
            continue
        level, usd = float(zone["price"]), float(zone["usd"])
        correct_side = level < ref if side == "long" else level > ref
        if not correct_side or not math.isfinite(usd) or usd <= 0:
            print(f"VALIDATION FAILED: {side} level wrong side or amount invalid")
            return 1
        print(f"{side} directional relationship: PASS ({expected} reference)")

    try:
        independent, timestamp = reference_price(asset.yahoo_symbol)
    except (RuntimeError, ValueError, KeyError) as exc:
        print(f"VALIDATION INCOMPLETE: cannot independently compare ETH prices: {exc}")
        return 1
    deviation = abs(ref / independent - 1.0) * 100
    print(f"Independent {asset.yahoo_symbol} quote: ${independent:,.2f} at {timestamp}")
    print(f"Provider-vs-independent deviation: {deviation:.2f}%")
    if deviation > 5:
        print("VALIDATION FAILED: ETH reference differs from independent ETH quote by >5%")
        return 1

    print("VALIDATION PASS: ETH provider snapshot fresh and plausible; ")
    print("ETH production flags remain disabled. Modeled zones are estimates, not observed liquidations.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
