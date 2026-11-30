"""Asset-aware market-data adapters for the directional engine (development only).

This module does not capture predictions or write to Supabase. It deliberately
reuses the established BTC providers and delegates Coinalyze market discovery
rather than constructing exchange symbols. ETH ETF data is a separately
attributed published dataset; it is not represented as a live intraday feed.
"""
from __future__ import annotations

from datetime import date, datetime, timezone
import math
import re

import requests

from asset_config import AssetConfig, get_asset
from directional_sources import (
    fetch_bitcoin_etf_history,
    fetch_coinalyze_context,
    fetch_modeled_liquidation_zones,
)

ETH_ETF_DATASET_URL = "https://growyourethereum.com/datasets/eth-etf-flows.json"
ETH_ETF_ATTRIBUTION = (
    "GrowYourEthereum, Ethereum ETF flows (CC BY 4.0); "
    "underlying data: Farside Investors"
)


def _asset(asset: str | AssetConfig) -> AssetConfig:
    return asset if isinstance(asset, AssetConfig) else get_asset(asset)


def fetch_asset_derivatives(asset: str | AssetConfig, coinalyze_key: str) -> dict:
    """Fetch derivatives without assuming BTC contracts or exchanges."""
    config = _asset(asset)
    return fetch_coinalyze_context(config.coinalyze_base_asset, coinalyze_key)


def fetch_asset_liquidation_zones(asset: str | AssetConfig) -> dict:
    """Return unavailable until that asset's modeled zones are enabled."""
    config = _asset(asset)
    if not config.modeled_liquidations_enabled:
        return {
            "valid": False, "reason": f"{config.symbol} modeled zones not enabled",
            "price": None, "long": None, "short": None,
            "asof": None, "version": None,
        }
    return fetch_modeled_liquidation_zones(config.symbol)


def _parse_eth_etf_dataset(payload: dict) -> list[tuple[str, float]]:
    """Normalize ETH ETF flows to (YYYY-MM-DD, USD millions) oldest-first."""
    if not isinstance(payload, dict) or payload.get("units") != "US$ millions":
        raise ValueError("ETH ETF dataset missing expected US$ millions units")
    rows = payload.get("daily")
    if not isinstance(rows, list):
        raise ValueError("ETH ETF dataset has no daily rows")
    records: dict[str, float] = {}
    for row in rows:
        if not isinstance(row, dict):
            continue
        day = row.get("date")
        value = row.get("total")
        if not isinstance(day, str) or not re.fullmatch(r"\d{4}-\d{2}-\d{2}", day):
            continue
        try:
            date.fromisoformat(day)
            number = float(value)
        except (ValueError, TypeError):
            continue
        if math.isfinite(number):
            records[day] = number  # Already millions: no USD conversion here.
    if not records:
        raise ValueError("ETH ETF dataset returned no usable daily flows")
    return sorted(records.items())


def fetch_asset_etf_history(
    asset: str | AssetConfig, *, max_age_days: int = 10
) -> tuple[list[tuple[str, float]], dict]:
    """Fetch ETF history and provenance; never substitute BTC flows for ETH.

    If ETH dataset is unavailable/stale, return empty history with a reason.
    Dataset freshness and actual availability must be reviewed before enabling
    ETH scoring or production recording. No fabricated zero-flow days.
    """
    config = _asset(asset)
    if not config.spot_etf_supported:
        return [], {"source": None, "fresh": False, "reason": "ETF unsupported"}
    if config.symbol == "BTC":
        history = fetch_bitcoin_etf_history()  # Preserve existing BTC behavior.
        return history, {
            "source": "TFTC", "fresh": bool(history),
            "reason": None if history else "BTC ETF feed unavailable",
            "latest_session": history[-1][0] if history else None,
            "units": "USD millions",
        }
    if config.symbol != "ETH":
        return [], {"source": config.spot_etf_source, "fresh": False,
                    "reason": "ETF adapter not implemented for asset"}
    try:
        response = requests.get(
            ETH_ETF_DATASET_URL,
            timeout=20,
            headers={"User-Agent": "CryptoDashboard/1.0", "Accept": "application/json"},
        )
        response.raise_for_status()
        payload = response.json()
        history = _parse_eth_etf_dataset(payload)
        generated = date.fromisoformat(str(payload.get("generated", "")))
        now = datetime.now(timezone.utc).date()
        age = (now - generated).days
        if age < 0 or age > max_age_days:
            return [], {"source": ETH_ETF_ATTRIBUTION, "fresh": False,
                        "reason": f"ETH ETF dataset publication age {age} days exceeds freshness policy",
                        "latest_session": history[-1][0], "generated": generated.isoformat(),
                        "units": "USD millions"}
        return history, {"source": ETH_ETF_ATTRIBUTION, "fresh": True,
                         "reason": None, "latest_session": history[-1][0],
                         "generated": generated.isoformat(), "units": "USD millions"}
    except (requests.RequestException, ValueError, TypeError, OverflowError) as exc:
        return [], {"source": ETH_ETF_ATTRIBUTION, "fresh": False,
                    "reason": f"ETH ETF data unavailable ({type(exc).__name__})",
                    "units": "USD millions"}


if __name__ == "__main__":
    for symbol in ("BTC", "ETH"):
        config = get_asset(symbol)
        print(f"{config.symbol}: derivatives base={config.coinalyze_base_asset}, "
              f"ETF source={config.spot_etf_source}, "
              f"recording_enabled={config.directional_tracking_enabled}")
