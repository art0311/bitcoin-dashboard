"""Central asset registry for the crypto dashboard.

Phase 1 (configuration only): importing this module does not fetch data, run a
model, place orders, or write to Supabase. Existing BTC production behavior
is intentionally unchanged until other modules explicitly adopt this registry.

Do not store API keys or other credentials here.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Optional, Tuple


@dataclass(frozen=True)
class AssetConfig:
    symbol: str                    # Internal short identifier, e.g. BTC
    name: str                      # Display label
    yahoo_symbol: str              # Yahoo Finance market data symbol
    coinalyze_base_asset: str      # Base asset used when discovering futures markets
    spot_etf_source: Optional[str] # Informational label, not an API URL or credential
    spot_etf_supported: bool       # Existing dashboard has an ETF display source
    modeled_liquidations_enabled: bool  # Provider integration currently verified for asset
    directional_tracking_enabled: bool  # CURRENT production 24h tracker only
    daily_forecasting_enabled: bool     # Existing Phase 3 daily forecasting scope


# Keep this registry intentionally small until the shared engine is tested.
# A provider being listed does not guarantee that its latest dataset is fresh.
ASSETS: Dict[str, AssetConfig] = {
    "BTC": AssetConfig(
        symbol="BTC",
        name="Bitcoin",
        yahoo_symbol="BTC-USD",
        coinalyze_base_asset="BTC",
        spot_etf_source="TFTC",
        spot_etf_supported=True,
        modeled_liquidations_enabled=True,
        directional_tracking_enabled=True,
        daily_forecasting_enabled=True,
    ),
    "ETH": AssetConfig(
        symbol="ETH",
        name="Ethereum",
        yahoo_symbol="ETH-USD",
        coinalyze_base_asset="ETH",
        spot_etf_source="GrowYourEthereum",
        spot_etf_supported=True,
        modeled_liquidations_enabled=False,  # Not yet verified for ETH
        directional_tracking_enabled=False,  # Do not start ETH recording yet
        daily_forecasting_enabled=True,
    ),
}


def get_asset(symbol: str) -> AssetConfig:
    """Look up an asset by `BTC`, `ETH`, `BTC-USD`, etc.

    Raises ValueError for unknown assets: never silently substitute BTC.
    """
    normalized = str(symbol).strip().upper()
    if normalized.endswith("-USD"):
        normalized = normalized[:-4]
    try:
        return ASSETS[normalized]
    except KeyError as exc:
        raise ValueError(f"Unsupported asset: {symbol!r}") from exc


def list_assets(*, directional_only: bool = False) -> Tuple[AssetConfig, ...]:
    """Return configured assets; optionally restrict to enabled 24h tracking."""
    values = ASSETS.values()
    if directional_only:
        values = (asset for asset in values if asset.directional_tracking_enabled)
    return tuple(values)


if __name__ == "__main__":
    for asset in list_assets():
        print(f"{asset.symbol}: {asset.yahoo_symbol}; "
              f"24h tracking={'enabled' if asset.directional_tracking_enabled else 'not enabled'}")
