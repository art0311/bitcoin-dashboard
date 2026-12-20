import streamlit as st
import pandas as pd
import numpy as np
import yfinance as yf
from datetime import datetime, timezone
import requests
import plotly.graph_objects as go
import re


st.set_page_config(page_title="Crypto Live Dashboard", layout="wide")

# -----------------------------
# Helpers
# -----------------------------
def has_data(df, cols):
    return df is not None and not df.empty and all(c in df.columns for c in cols)

def safe_last(x):
    try:
        v = float(x.iloc[-1])
        return v if np.isfinite(v) else None
    except Exception:
        return None

def nearest_sr_from_lists(price: float, supports, resistances):
    """Return nearest valid support below price and resistance above price."""
    if price is None or not np.isfinite(price):
        return None, None

    valid_supports = sorted(float(x) for x in supports if np.isfinite(x) and float(x) < price)
    valid_resistances = sorted(float(x) for x in resistances if np.isfinite(x) and float(x) > price)

    nearest_support = valid_supports[-1] if valid_supports else None
    nearest_resistance = valid_resistances[0] if valid_resistances else None
    return nearest_support, nearest_resistance

def market_regime(btc: pd.DataFrame):
    if btc is None or btc.empty or len(btc) < 15:
        return "Unknown", "⚪", {}
    if not all(c in btc.columns for c in ["Close", "SMA_long", "MACD"]):
        return "Unknown", "⚪", {}

    close = btc["Close"].dropna()
    sma_long = btc["SMA_long"].dropna()
    macd = btc["MACD"].dropna()
    if close.empty or sma_long.empty or macd.empty:
        return "Unknown", "⚪", {}

    price = float(close.iloc[-1])
    smaL = float(sma_long.iloc[-1])
    macd_last = float(macd.iloc[-1])

    lookback = min(10, len(sma_long) - 1)
    slope = float(sma_long.iloc[-1] - sma_long.iloc[-1 - lookback]) if lookback >= 1 else 0.0

    if price > smaL and slope > 0 and macd_last > 0:
        return "Bull", "🟢", {"slope": slope, "macd": macd_last}
    if price < smaL and slope < 0 and macd_last < 0:
        return "Bear", "🔴", {"slope": slope, "macd": macd_last}
    return "Range / Transition", "🟡", {"slope": slope, "macd": macd_last}

def distance_from_sma_long_pct(btc: pd.DataFrame):
    if not has_data(btc, ["Close", "SMA_long"]):
        return None
    c = btc["Close"].dropna()
    s = btc["SMA_long"].dropna()
    if c.empty or s.empty:
        return None
    price = float(c.iloc[-1])
    smaL = float(s.iloc[-1])
    if smaL == 0:
        return None
    return (price - smaL) / smaL * 100.0

def market_strength_score(btc: pd.DataFrame):
    """
    Simple 0-100 score using signals you already have:
    +20 Price > SMA Long
    +20 SMA Long slope up
    +20 MACD > 0
    +20 OBV rising (vs 10 bars ago)
    +20 RSI >= 50
    """
    if btc is None or btc.empty or len(btc) < 15:
        return None, "Unknown"

    needed = ["Close", "SMA_long", "MACD", "OBV", "RSI"]
    if not all(c in btc.columns for c in needed):
        return None, "Unknown"

    close = btc["Close"].dropna()
    smaL = btc["SMA_long"].dropna()
    macd = btc["MACD"].dropna()
    obv = btc["OBV"].dropna()
    rsi = btc["RSI"].dropna()

    if close.empty or smaL.empty or macd.empty or obv.empty or rsi.empty:
        return None, "Unknown"

    price = float(close.iloc[-1])
    sma_last = float(smaL.iloc[-1])
    macd_last = float(macd.iloc[-1])
    rsi_last = float(rsi.iloc[-1])

    lookback = min(10, len(smaL) - 1)
    sma_slope = float(smaL.iloc[-1] - smaL.iloc[-1 - lookback]) if lookback >= 1 else 0.0

    obv_lookback = min(10, len(obv) - 1)
    obv_trend = float(obv.iloc[-1] - obv.iloc[-1 - obv_lookback]) if obv_lookback >= 1 else 0.0

    score = 0
    score += 20 if price > sma_last else 0
    score += 20 if sma_slope > 0 else 0
    score += 20 if macd_last > 0 else 0
    score += 20 if obv_trend > 0 else 0
    score += 20 if rsi_last >= 50 else 0

    if score >= 80:
        label = "Strong Bullish"
    elif score >= 60:
        label = "Bullish"
    elif score >= 40:
        label = "Neutral"
    elif score >= 20:
        label = "Bearish"
    else:
        label = "Strong Bearish"

    return score, label

# -----------------------------
# US spot Bitcoin ETF daily flows (USD millions).
# Free JSON from The Commoner Bitcoin ETF Tracker by TFTC (CC BY 4.0).
# For ETH, retain the legacy DefiLlama lookup for now rather than display BTC data as ETH.
# -----------------------------
ETF_BTC_FEED = "https://www.tftc.io/bitcoin-etf-flows/data.json"
ETF_BTC_SOURCE = "https://www.tftc.io/bitcoin-etf-flows"


@st.cache_data(ttl=3600, show_spinner=False)
def fetch_bitcoin_etf_history():
    """Return [(trading_date, net_flow_USD_millions), ...] oldest first."""
    try:
        response = requests.get(
            ETF_BTC_FEED,
            headers={"User-Agent": "CryptoDashboard/1.0", "Accept": "application/json"},
            timeout=20,
        )
        response.raise_for_status()
        payload = response.json()
        if not isinstance(payload, dict) or not isinstance(payload.get("days"), list):
            return []

        records = {}
        for row in payload["days"]:
            if not isinstance(row, dict):
                continue
            date = str(row.get("date", ""))[:10]
            value = row.get("netFlowUsd")
            if not re.fullmatch(r"\d{4}-\d{2}-\d{2}", date) or value is None:
                continue
            try:
                flow_usd = float(value)
            except (TypeError, ValueError):
                continue
            if not np.isfinite(flow_usd):
                continue
            # The provider marks a zero row without a fund breakdown as a holiday.
            if flow_usd == 0 and not row.get("perEtfUsd"):
                continue
            records[date] = flow_usd / 1_000_000.0
        return sorted(records.items())
    except (requests.RequestException, ValueError, TypeError):
        return []


ETF_ETH_FEED = "https://growyourethereum.com/datasets/eth-etf-flows.json"
ETF_ETH_SOURCE = "https://growyourethereum.com/data/ethereum-etf-flows"


@st.cache_data(ttl=3600, show_spinner=False)
def fetch_ethereum_etf_history():
    """Return dated US spot ETH ETF daily flow totals in USD millions, oldest first."""
    try:
        response = requests.get(
            ETF_ETH_FEED,
            headers={"User-Agent": "CryptoDashboard/1.0", "Accept": "application/json"},
            timeout=20,
        )
        response.raise_for_status()
        payload = response.json()
        if not isinstance(payload, dict) or not isinstance(payload.get("daily"), list):
            return []

        records = {}
        for row in payload["daily"]:
            if not isinstance(row, dict):
                continue
            date = str(row.get("date", ""))[:10]
            value = row.get("total")  # Feed already uses USD millions.
            if not re.fullmatch(r"\d{4}-\d{2}-\d{2}", date) or value is None:
                continue
            try:
                flow_usdm = float(value)
            except (ValueError, TypeError):
                continue
            if np.isfinite(flow_usdm):
                records[date] = flow_usdm
        return sorted(records.items())
    except (requests.RequestException, ValueError, TypeError):
        return []


# -----------------------------
# Derivatives-market context — Coinalyze authenticated read-only data.
# The API key is read ONLY from Streamlit Secrets, never placed in the repo.
# One supported perpetual contract is selected using provider metadata.
# No guessed liquidation heatmap values and no trading activity.
# -----------------------------
def _market_float(value):
    try:
        number = float(value)
        return number if np.isfinite(number) else None
    except (TypeError, ValueError):
        return None


def _coinalyze_time(seconds):
    """Format provider timestamps safely; absent/invalid values must never crash the app.

    Coinalyze may return no `update` field on some current-data endpoints.
    Date-only strings and Unix seconds/milliseconds are accepted, but anything
    implausible is treated as an unknown reporting timestamp.
    """
    if seconds is None or isinstance(seconds, bool):
        return None
    try:
        if isinstance(seconds, str) and not seconds.strip():
            return None
        timestamp = float(seconds)
        if not np.isfinite(timestamp):
            return None
        if timestamp > 1e11:  # Unix milliseconds, if a provider uses them
            timestamp /= 1000.0
        parsed = datetime.fromtimestamp(timestamp, tz=timezone.utc)
        if not (2000 <= parsed.year <= 2100):
            return None
        return parsed.strftime("%Y-%m-%d %H:%M UTC")
    except (TypeError, ValueError, OverflowError, OSError, NotImplementedError):
        return None


def _coinalyze_key():
    try:
        return str(st.secrets.get("COINALYZE_API_KEY", "")).strip()
    except Exception:
        return ""


class CoinalyzeDataError(Exception):
    pass


def _coinalyze_get(endpoint, key, params=None):
    try:
        response = requests.get(
            "https://api.coinalyze.net/v1/" + endpoint,
            params=params or {},
            headers={"api_key": key, "Accept": "application/json"},
            timeout=12,
        )
        if response.status_code == 401:
            raise CoinalyzeDataError("API key missing or rejected (HTTP 401)")
        if response.status_code == 429:
            raise CoinalyzeDataError("API rate limit reached (HTTP 429)")
        if response.status_code != 200:
            raise CoinalyzeDataError(f"{endpoint}: HTTP {response.status_code}")
        payload = response.json()
        if not isinstance(payload, list):
            raise CoinalyzeDataError(f"{endpoint}: unexpected response format")
        return payload
    except requests.RequestException as exc:
        raise CoinalyzeDataError(f"{endpoint}: network unavailable ({type(exc).__name__})") from exc
    except (ValueError, TypeError) as exc:
        raise CoinalyzeDataError(f"{endpoint}: invalid JSON response") from exc


@st.cache_data(ttl=21600, show_spinner=False)
def _coinalyze_market(ticker, key):
    markets = _coinalyze_get("future-markets", key)
    options = [m for m in markets if isinstance(m, dict)
               and m.get("base_asset", "").upper() == ticker
               and m.get("quote_asset", "").upper() == "USDT"
               and m.get("is_perpetual") is True
               and m.get("has_long_short_ratio_data") is True
               and m.get("symbol")]
    if not options:
        raise CoinalyzeDataError(f"No {ticker}/USDT perpetual with long/short data listed")
    # Prefer a known large exchange; never assume suffix letters identify venues.
    def sort_key(m):
        ex = str(m.get("exchange", "")).lower()
        priority = 0 if "binance" in ex else 1 if "bybit" in ex else 2
        return (priority, str(m.get("symbol")))
    return sorted(options, key=sort_key)[0]


def _coinalyze_latest_history(entries):
    if not isinstance(entries, list) or not entries:
        return []
    first = entries[0]
    if not isinstance(first, dict) or not isinstance(first.get("history"), list):
        return []
    return sorted((row for row in first["history"] if isinstance(row, dict)),
                  key=lambda row: row.get("t", 0))


@st.cache_data(ttl=300, show_spinner=False)
def fetch_coinalyze_context(ticker, key):
    result = {"exchange": "Coinalyze", "contract": None, "funding_pct": None,
              "long_pct": None, "short_pct": None, "oi_usd": None,
              "oi_change_pct": None, "oi_period": "1h", "asof": None,
              "ratio_asof": None, "oi_asof": None, "available": 0,
              "notes": [], "fatal": None}
    try:
        market = _coinalyze_market(ticker, key)
    except CoinalyzeDataError as exc:
        result["fatal"] = str(exc)
        return result
    symbol = str(market["symbol"])
    result["contract"] = symbol
    result["exchange"] = str(market.get("exchange") or "Exchange")
    result["oi_basis"] = str(market.get("oi_lq_vol_denominated_in") or "UNKNOWN")
    now = int(pd.Timestamp.now(tz="UTC").timestamp())
    common = {"symbols": symbol}

    try:
        rows = _coinalyze_get("funding-rate", key, common)
        if rows:
            value = _market_float(rows[0].get("value"))
            if value is not None:
                # Coinalyze presents funding rates as percentages, not fractions.
                result["funding_pct"] = value
                result["available"] += 1
            result["asof"] = _coinalyze_time(rows[0].get("update"))
    except CoinalyzeDataError as exc:
        result["notes"].append("Funding: " + str(exc))

    try:
        rows = _coinalyze_get("open-interest", key,
                              {**common, "convert_to_usd": "true"})
        if rows:
            value = _market_float(rows[0].get("value"))
            if value is not None:
                result["oi_usd"] = value
                result["available"] += 1
            result["oi_asof"] = _coinalyze_time(rows[0].get("update"))
    except CoinalyzeDataError as exc:
        result["notes"].append("Open interest: " + str(exc))

    history_params = {**common, "interval": "1hour", "from": now - 6 * 3600, "to": now}
    try:
        entries = _coinalyze_get("open-interest-history", key,
                                 {**history_params, "convert_to_usd": "true"})
        history = _coinalyze_latest_history(entries)
        if len(history) >= 2:
            current = _market_float(history[-1].get("c"))
            previous = _market_float(history[-2].get("c"))
            if current is not None and previous is not None and previous > 0:
                result["oi_change_pct"] = (current / previous - 1) * 100.0
    except CoinalyzeDataError as exc:
        result["notes"].append("OI change: " + str(exc))

    try:
        rows = _coinalyze_get("long-short-ratio-history", key, history_params)
        history = _coinalyze_latest_history(rows)
        if history:
            row = history[-1]
            longs, shorts = _market_float(row.get("l")), _market_float(row.get("s"))
            if longs is not None and shorts is not None and longs >= 0 and shorts >= 0 and (longs+shorts)>0:
                result["long_pct"] = 100 * longs / (longs+shorts)
                result["short_pct"] = 100 * shorts / (longs+shorts)
            else:
                ratio = _market_float(row.get("r"))
                if ratio is not None and ratio >= 0:
                    result["long_pct"] = 100 * ratio / (1+ratio)
                    result["short_pct"] = 100 / (1+ratio)
            if result["long_pct"] is not None:
                result["available"] += 1
                result["ratio_asof"] = _coinalyze_time(row.get("t"))
    except CoinalyzeDataError as exc:
        result["notes"].append("Long/short ratio: " + str(exc))

    return result



# -----------------------------
# Independent, public model-estimated liquidation clusters.
# No exchange publishes centralized users' true liquidation levels.
# Do not mix these estimates with Coinalyze contract-specific OI.
# -----------------------------
@st.cache_data(ttl=300, show_spinner=False)
def fetch_modeled_liquidation_zones(ticker):
    result = {"valid": False, "reason": "Unavailable", "price": None,
              "long": None, "short": None, "asof": None, "version": None}
    if ticker not in ("BTC", "ETH"):
        return result
    try:
        response = requests.get(
            f"https://swolecharts.com/api/liquidation-levels/{ticker}",
            params={"range": "24h"},
            headers={"Accept": "application/json", "User-Agent": "CryptoDashboard/1.0"},
            timeout=12,
        )
        response.raise_for_status()
        data = response.json()
        if not isinstance(data, dict) or data.get("estimated") is not True or data.get("has_data") is not True:
            result["reason"] = "Provider has no usable model snapshot."
            return result
        if str(data.get("coin", "")).upper() != ticker:
            result["reason"] = "Provider coin mismatch."
            return result
        reference = _market_float(data.get("price"))
        stamp = _market_float(data.get("as_of"))
        if reference is None or reference <= 0 or stamp is None:
            result["reason"] = "Missing price or timestamp."
            return result
        asof = datetime.fromtimestamp(stamp / 1000 if stamp > 1e11 else stamp, tz=timezone.utc)
        age = (datetime.now(timezone.utc) - asof).total_seconds()
        if age < -300 or age > 2 * 3600:
            result["reason"] = "Snapshot is older than 2 hours or its timestamp is invalid."
            return result
        levels = data.get("levels", {})
        if not isinstance(levels, dict):
            result["reason"] = "No levels in provider response."
            return result
        for side in ("long", "short"):
            candidates = []
            for item in levels.get(side, []):
                if not isinstance(item, dict):
                    continue
                mid = _market_float(item.get("mid"))
                usd = _market_float(item.get("usd"))
                if mid is None or usd is None or usd <= 0:
                    continue
                if (side == "long" and mid >= reference) or (side == "short" and mid <= reference):
                    continue
                # Select the most intense reported zone, not the nearest by price.
                candidates.append({"price": mid, "usd": usd,
                                   "distance_pct": 100 * (mid / reference - 1)})
            if candidates:
                result[side] = max(candidates, key=lambda x: x["usd"])
        result.update({"valid": bool(result["long"] or result["short"]),
                       "price": reference, "asof": asof.strftime("%Y-%m-%d %H:%M UTC"),
                       "version": str(data.get("model_version") or "unknown")[:70],
                       "reason": "No qualifying zones in the current estimate."})
        return result
    except (requests.RequestException, ValueError, TypeError, OverflowError, OSError) as exc:
        result["reason"] = f"Liquidation data request unavailable ({type(exc).__name__})."
        return result


def _compact_usd(value):
    if value is None:
        return "N/A"
    if abs(value) >= 1e9:
        return f"${value / 1e9:,.2f}B"
    if abs(value) >= 1e6:
        return f"${value / 1e6:,.1f}M"
    return f"${value:,.0f}"

# -----------------------------
# One-glance MARKET BIAS (24h heuristic, NOT a calibrated probability).
# Price momentum, modeled liquidation concentrations, account ratios,
# funding, and recent ETF flows are heterogeneous signals. A score measures
# their weighted directional lean; it does not forecast a success rate.
# -----------------------------
from directional_score_core import compute_directional_outlook


# -----------------------------
# Sidebar
# -----------------------------
st.sidebar.title("⚙️ Settings")
symbol = st.sidebar.selectbox(     "Asset",     ["BTC-USD", "ETH-USD", "DIS"],     index=0 )

# Asset labels
ASSET_TICKER = symbol.replace("-USD", "")
ASSET_NAME = {     "BTC-USD": "Bitcoin",     "ETH-USD": "Ethereum",     "DIS": "Disney", }[symbol]
ETF_ASSET_LABEL = "Bitcoin" if symbol == "BTC-USD" else ("Ethereum" if symbol == "ETH-USD" else None)

period = st.sidebar.selectbox(
    "Time Range",
    ["1d", "7d", "1mo", "1y", "2y", "5y", "max"],
    index=3
)

if symbol == "DIS":
    predict_steps = st.sidebar.slider(
        "Prediction Steps (future candles)",
        min_value=10,
        max_value=200,
        value=60,
        step=5
    )

# -----------------------------
# Sidebar: Display Controls
# -----------------------------
st.sidebar.markdown("---")
st.sidebar.subheader("🧩 Display Controls")

indicator_options = [
    "SMA Short",
    "SMA Medium",
    "SMA Long",
    "VWAP",
    "Bollinger Bands",
    "Support/Resistance",
]

show_indicators = st.sidebar.multiselect(
    "Indicators on price chart",
    indicator_options,
    default=indicator_options,
)

panel_options = ["Leverage & Liquidations", "Volume", "RSI", "OBV", "MACD", "AI Forecast"]
if symbol in ("BTC-USD", "ETH-USD"):
    panel_options.append("Optimized AI Forecasts")
show_panels = st.sidebar.multiselect(
    "Panels to show",
    panel_options,
    default=panel_options,
)
if symbol == "DIS":
    from dis_stock_panel import render_dis_stock_dashboard

    render_dis_stock_dashboard(
        period=period,
        predict_steps=predict_steps,
        show_indicators=show_indicators,
        show_panels=show_panels,
    )
    st.stop()



# -----------------------------
# Fear & Greed (Sidebar Gauge)
# -----------------------------
st.sidebar.markdown("---")
st.sidebar.subheader("🧠 Market Sentiment")

@st.cache_data(ttl=300)
def fetch_fng():
    try:
        r = requests.get("https://api.alternative.me/fng/", timeout=5)
        data = r.json()["data"][0]
        return int(data["value"]), data["value_classification"]
    except Exception:
        return None, "N/A"

sentiment_score, sentiment_label = fetch_fng()
if sentiment_score is not None:
    fig_gauge = go.Figure(go.Indicator(
        mode="gauge+number",
        value=sentiment_score,
        gauge={
            "axis": {"range": [0, 100]},
            "bar": {"color": "darkblue"},
            "steps": [
                {"range": [0, 24], "color": "red"},
                {"range": [25, 49], "color": "orange"},
                {"range": [50, 50], "color": "yellow"},
                {"range": [51, 74], "color": "lightgreen"},
                {"range": [75, 100], "color": "green"},
            ],
        },
        title={"text": sentiment_label}
    ))
    st.sidebar.plotly_chart(fig_gauge, use_container_width=True)
else:
    st.sidebar.info("Could not fetch sentiment data.")

st.sidebar.markdown("---")
st.sidebar.subheader(f"🏦 {ASSET_TICKER} ETF Flows")

# Free daily BTC ETF history, presented compactly in USD millions.
# Keep `flow` for the existing AI Action Hint calculations.
flow = None
if ASSET_TICKER == "BTC":
    etf_rows = fetch_bitcoin_etf_history()
    if etf_rows:
        latest_date, flow = etf_rows[-1]
        direction = "🔴 Outflow" if flow < 0 else ("🟢 Inflow" if flow > 0 else "🟡 Flat")
        st.sidebar.markdown(f"**Latest:** {flow:+,.1f}M · {direction}")
        st.sidebar.caption(f"As of {latest_date} · USD millions")

        if len(etf_rows) >= 7:
            current_sum = float(sum(value for _, value in etf_rows[-7:]))
            st.sidebar.markdown(f"**Last 7 sessions:** {current_sum:+,.1f}M")
            if len(etf_rows) >= 14:
                previous_sum = float(sum(value for _, value in etf_rows[-14:-7]))
                change = current_sum - previous_sum
                if abs(change) < 50:
                    trend = "🟡 Flat"
                elif change > 0:
                    trend = "🟢 Improving"
                else:
                    trend = "🔴 Weakening"
                st.sidebar.markdown(f"**Trend:** {trend} ({change:+,.1f}M)")
                st.sidebar.caption("Change vs previous 7 sessions")
        st.sidebar.caption("[Source: TFTC](https://www.tftc.io/bitcoin-etf-flows) · Daily, not live")
    else:
        st.sidebar.info("BTC ETF flows temporarily unavailable.")
        st.sidebar.caption("[Source: TFTC](https://www.tftc.io/bitcoin-etf-flows)")
else:
    # Same compact presentation as BTC, using ETH-specific dated daily flows.
    etf_rows = fetch_ethereum_etf_history()
    if etf_rows:
        latest_date, latest_flow = etf_rows[-1]
        direction = "🔴 Outflow" if latest_flow < 0 else ("🟢 Inflow" if latest_flow > 0 else "🟡 Flat")
        st.sidebar.markdown(f"**Latest:** {latest_flow:+,.1f}M · {direction}")
        st.sidebar.caption(f"As of {latest_date} · USD millions")

        if len(etf_rows) >= 7:
            current_sum = float(sum(value for _, value in etf_rows[-7:]))
            st.sidebar.markdown(f"**Last 7 sessions:** {current_sum:+,.1f}M")
            if len(etf_rows) >= 14:
                previous_sum = float(sum(value for _, value in etf_rows[-14:-7]))
                change = current_sum - previous_sum
                if abs(change) < 50:
                    trend = "🟡 Flat"
                elif change > 0:
                    trend = "🟢 Improving"
                else:
                    trend = "🔴 Weakening"
                st.sidebar.markdown(f"**Trend:** {trend} ({change:+,.1f}M)")
                st.sidebar.caption("Change vs previous 7 sessions")

        # ETH ETF information is secondary; only recent data should affect action hints.
        age_days = (pd.Timestamp.now(tz="UTC").date() - pd.Timestamp(latest_date).date()).days
        if age_days < 0 or age_days > 4:
            flow = None  # Display historical reading, but do not use a stale reading in action hints.
            st.sidebar.caption("⚠️ Older report · excluded from action hint")
        else:
            flow = latest_flow
        st.sidebar.caption("[Source: GrowYourEthereum](https://growyourethereum.com/data/ethereum-etf-flows) · Farside · Daily, not live")
    else:
        st.sidebar.info("ETH ETF flows temporarily unavailable.")
        st.sidebar.caption("[Source: GrowYourEthereum](https://growyourethereum.com/data/ethereum-etf-flows)")


# -----------------------------
# Data Loader
# -----------------------------
@st.cache_data(ttl=120)
def load_data(symbol, period):
    try:
        if period == "1d":
            df = yf.download(symbol, period=period, interval="5m", progress=False)
        elif period == "7d":
            df = yf.download(symbol, period=period, interval="15m", progress=False)
        else:
            df = yf.download(symbol, period=period, progress=False)

        if isinstance(df.columns, pd.MultiIndex):
            df.columns = df.columns.get_level_values(0)

        needed = ["Open", "High", "Low", "Close", "Volume"]
        for c in needed:
            if c not in df.columns:
                df[c] = np.nan

        df = df[needed].copy()
        df.dropna(subset=["Close", "High", "Low", "Volume"], inplace=True)
        return df
    except Exception:
        return pd.DataFrame()

btc = load_data(symbol, period)

# -----------------------------
# Indicators (INDEX-SAFE) + Adaptive SMA windows
# -----------------------------
if has_data(btc, ["Close", "High", "Low", "Volume"]) and len(btc) >= 2:
    close = btc["Close"].astype(float)
    high = btc["High"].astype(float)
    low = btc["Low"].astype(float)
    vol = btc["Volume"].astype(float)

    n = len(btc)

    # Better adaptive SMA windows (scale with data length)
    sma_short_w = int(max(5, round(n * 0.05)))
    sma_med_w   = int(max(10, round(n * 0.15)))
    sma_long_w  = int(max(20, round(n * 0.35)))
    sma_long_w = min(sma_long_w, max(30, n - 2))
    if sma_med_w <= sma_short_w:
        sma_med_w = sma_short_w + 1
    if sma_long_w <= sma_med_w:
        sma_long_w = sma_med_w + 1
    sma_short_w = min(sma_short_w, n)
    sma_med_w   = min(sma_med_w, n)
    sma_long_w  = min(sma_long_w, n)

    btc["SMA_short"]  = close.rolling(sma_short_w, min_periods=1).mean()
    btc["SMA_medium"] = close.rolling(sma_med_w,   min_periods=1).mean()
    btc["SMA_long"]   = close.rolling(sma_long_w,  min_periods=1).mean()

    # Bollinger Bands
    bb_w = max(5, min(20, n))
    bb_mid = close.rolling(bb_w, min_periods=1).mean()
    bb_std = close.rolling(bb_w, min_periods=2).std()
    btc["BB_upper"] = bb_mid + 2 * bb_std
    btc["BB_lower"] = bb_mid - 2 * bb_std

    # RSI
    rsi_w = max(5, min(14, n - 1))
    delta = close.diff()
    gain = delta.clip(lower=0)
    loss = (-delta).clip(lower=0)
    avg_gain = gain.rolling(rsi_w, min_periods=1).mean()
    avg_loss = loss.rolling(rsi_w, min_periods=1).mean()
    rs = avg_gain / avg_loss.replace(0, np.nan)
    btc["RSI"] = 100 - (100 / (1 + rs))

    # VWAP
    typical = (high + low + close) / 3.0
    denom = vol.replace(0, np.nan).cumsum()
    btc["VWAP"] = (typical * vol).cumsum() / denom

    # OBV
    direction = np.sign(close.diff()).fillna(0)
    btc["OBV"] = (direction * vol).fillna(0).cumsum()

    # MACD
    if period in ["1d", "7d"]:
        fast, slow, sig = 6, 13, 4
    else:
        fast, slow, sig = 12, 26, 9
    ema_fast = close.ewm(span=fast, adjust=False).mean()
    ema_slow = close.ewm(span=slow, adjust=False).mean()
    btc["MACD"] = ema_fast - ema_slow
    btc["MACD_Signal"] = btc["MACD"].ewm(span=sig, adjust=False).mean()
    btc["MACD_Hist"] = btc["MACD"] - btc["MACD_Signal"]

else:
    for c in ["SMA_short", "SMA_medium", "SMA_long", "BB_upper", "BB_lower", "RSI",
              "VWAP", "OBV", "MACD", "MACD_Signal", "MACD_Hist"]:
        btc[c] = np.nan


# -----------------------------
# Support & Resistance (separate supports/resistances)
# -----------------------------
def detect_support_resistance(series, window=20, tolerance=0.015, pivot_eps=0.002):
    prices = pd.Series(series).dropna().to_numpy(dtype=float)
    n = len(prices)
    if n < (2 * window + 1):
        return [], []

    supports = []
    resistances = []

    for i in range(window, n - window):
        seg = prices[i - window : i + window + 1]
        cur = prices[i]
        seg_min = float(np.min(seg))
        seg_max = float(np.max(seg))

        # Near-min / near-max pivots
        if cur <= seg_min * (1 + pivot_eps):
            supports.append(cur)
        if cur >= seg_max * (1 - pivot_eps):
            resistances.append(cur)

    def cluster(levels):
        if not levels:
            return []
        levels = sorted(levels)
        clustered = [levels[0]]
        for lvl in levels[1:]:
            if abs(lvl - clustered[-1]) / max(abs(clustered[-1]), 1e-9) > tolerance:
                clustered.append(lvl)
        return clustered

    return cluster(supports), cluster(resistances)


# Adaptive window per range (works across all)
supports, resistances = [], []
sr_window = None

if has_data(btc, ["Close"]):
    n = len(btc)
    sr_window = int(np.clip(n * 0.12, 4, 40))  # good across 1mo -> max
    sr_tol = 0.02 if n < 60 else 0.015

    supports, resistances = detect_support_resistance(
        btc["Close"],
        window=sr_window,
        tolerance=sr_tol,
        pivot_eps=0.002
    )



# -----------------------------
# Executive market overview (presentation only)
# -----------------------------
def executive_market_cards(btc, supports, resistances, period):
    """Reformat existing metrics without changing the underlying signals."""
    price = safe_last(btc["Close"]) if has_data(btc, ["Close"]) else None
    previous = safe_last(btc["Close"].iloc[:-1]) if has_data(btc, ["Close"]) and len(btc) >= 2 else None
    if price is not None and price <= 0:
        price = None
    change = (price - previous) / previous * 100.0 if price is not None and previous is not None and previous > 0 else None
    regime, _, _ = market_regime(btc) if price is not None else ("Unknown", "", {})
    score, score_label = market_strength_score(btc) if price is not None else (None, "Unknown")
    nearest_support, nearest_resistance = nearest_sr_from_lists(price, supports, resistances)

    def level_card(title, level, tone):
        if level is None or price is None:
            return (title, "Not established", "No detected level", "neutral", None)
        distance = (level - price) / price * 100.0
        return (title, f"${level:,.2f}", f"{distance:+.2f}% vs price", tone, None)

    change_label = f"{change:+.2f}% vs previous bar" if change is not None else "Previous price unavailable"
    regime_tone = {"Bull": "green", "Bear": "red", "Range / Transition": "amber"}.get(regime, "neutral")
    score_tone = {"Strong Bullish": "green", "Bullish": "green",
                  "Neutral": "amber", "Bearish": "red", "Strong Bearish": "red"}.get(score_label, "neutral")
    cards = [
        (f"{ASSET_TICKER} Price", f"${price:,.2f}" if price is not None else "Unavailable",
         change_label, "blue" if price is not None else "neutral", None),
        ("Market regime", regime, "Selected-range trend", regime_tone, None),
        ("Market strength", f"{score}/100" if score is not None else "Unavailable",
         score_label if score is not None else "Insufficient indicator data", score_tone, score),
        level_card("Nearest support", nearest_support, "green"),
        level_card("Nearest resistance", nearest_resistance, "red"),
    ]
    return cards


def render_executive_market_cards(cards):
    """Responsive, theme-aware cards with fixed colors and escaped text."""
    from html import escape
    from textwrap import dedent

    palette = {"blue": "#2563eb", "green": "#159c59", "red": "#dc3447",
               "amber": "#bd8407", "neutral": "#64748b"}
    css = """
    <style>
    .market-exec-grid {
      display:grid; grid-template-columns: repeat(auto-fit,minmax(min(100%,175px),1fr));
      gap:12px; margin:5px 0 14px;
    }
    .market-exec-card {
      min-width:0; box-sizing:border-box; border:1px solid rgba(128,128,128,.24);
      border-left:5px solid var(--market-tone); border-radius:12px;
      background:linear-gradient(125deg,var(--market-tint),transparent 92%);
      padding:14px 13px 13px; min-height:120px; display:flex;
      flex-direction:column; gap:6px;
    }
    .market-exec-label {
      font-size:.76rem; font-weight:750; letter-spacing:.025em;
      text-transform:uppercase; color:var(--market-tone);
    }
    .market-exec-value {
      font-size:clamp(1.05rem,1.5vw,1.65rem); line-height:1.18; font-weight:750;
      overflow-wrap:anywhere; font-variant-numeric:tabular-nums;
    }
    .market-exec-note {font-size:.81rem; line-height:1.35; opacity:.82; overflow-wrap:anywhere;}
    .market-exec-meter {height:6px; background:rgba(128,128,128,.18); border-radius:99px; overflow:hidden; margin-top:auto;}
    .market-exec-meter-fill {height:100%; background:var(--market-tone); border-radius:99px;}
    @media(max-width:600px){.market-exec-grid{grid-template-columns:repeat(2,minmax(0,1fr));gap:8px}
    .market-exec-card{padding:10px; min-height:105px}.market-exec-value{font-size:1rem}
    .market-exec-card:first-child{grid-column:1/-1}}
    </style>
    """
    pieces = [dedent(css).strip(), '<div class="market-exec-grid">']
    for title, value, note, tone, score in cards:
        color = palette.get(tone, palette["neutral"])
        meter = ""
        if score is not None:
            bounded = min(100, max(0, int(score)))
            meter = (f'<div class="market-exec-meter" role="progressbar" aria-label="Heuristic market strength" '
                     f'aria-valuemin="0" aria-valuemax="100" aria-valuenow="{bounded}">'
                     f'<div class="market-exec-meter-fill" style="width:{bounded}%"></div></div>')
        note_style = ""
        if title.endswith(" Price"):
            if note.startswith("+"):
                note_style = ' style="color:#159c59;opacity:1"'
            elif note.startswith("-"):
                note_style = ' style="color:#dc3447;opacity:1"'
        pieces.append(f'<div class="market-exec-card" style="--market-tone:{color};--market-tint:{color}14">'
                      f'<div class="market-exec-label">{escape(title)}</div>'
                      f'<div class="market-exec-value">{escape(value)}</div>'
                      f'<div class="market-exec-note"{note_style}>{escape(note)}</div>{meter}</div>')
    pieces.append("</div>")
    st.markdown("".join(pieces), unsafe_allow_html=True)


def market_source_caption(btc, period):
    interval = "5-minute" if period == "1d" else ("15-minute" if period == "7d" else "daily")
    prefix = f"Yahoo Finance · {period} range · {interval} bars"
    if not has_data(btc, ["Close"]):
        return prefix + " · data unavailable"
    try:
        stamp = pd.Timestamp(btc.index[-1])
        if pd.isna(stamp):
            raise ValueError("missing source timestamp")
        if period in ("1d", "7d"):
            if stamp.tzinfo is not None:
                asof = stamp.tz_convert("UTC").strftime("%Y-%m-%d %H:%M UTC")
            else:
                asof = stamp.strftime("%Y-%m-%d %H:%M") + " (source time)"
            return prefix + f" · last bar {asof} (may be in progress)"
        return prefix + f" · latest row {stamp:%Y-%m-%d} (may be in progress)"
    except (ValueError, TypeError, OverflowError):
        return prefix + " · source timestamp unavailable"


st.title(f"{ASSET_NAME} Market Dashboard")
st.caption(market_source_caption(btc, period))
render_executive_market_cards(executive_market_cards(btc, supports, resistances, period))
st.caption("Regime and strength reflect the selected chart range; strength is a heuristic score, not a probability.")

# -----------------------------
# Price + Overlays (with indicator toggles)
# -----------------------------
st.subheader("📈 Price + Indicators")

def render_market_chart(fig, ylabel, height=355, legend=False):
    """Presentation only: preserve the original indicator series and calculations."""
    fig.update_layout(height=height, xaxis_title="Market time", yaxis_title=ylabel,
                      hovermode="x unified", dragmode="zoom", showlegend=legend,
                      margin=dict(l=45, r=25, t=25, b=85 if legend else 45),
                      legend=dict(orientation="h", y=-0.20, x=0, font=dict(size=12)))
    fig.update_xaxes(showline=False, mirror=False, showspikes=True,
                     spikemode="across", spikesnap="cursor", spikedash="dot",
                     spikethickness=1, spikecolor="#888888")
    fig.update_yaxes(showline=False, mirror=False, tickformat=",.2f" if ylabel == "Price (USD)" else None)
    st.plotly_chart(fig, use_container_width=True,
                    config={"displayModeBar": True, "displaylogo": False, "scrollZoom": True})


if has_data(btc, ["Close"]):
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=btc.index, y=btc["Close"], name=f"{ASSET_TICKER} price",
                             mode="lines", line=dict(color="#0068c9", width=2),
                             hovertemplate="$%{y:,.2f}"))
    for option, column, color in [("SMA Short", "SMA_short", "#83c9ff"),
                                  ("SMA Medium", "SMA_medium", "#ff2b2b"),
                                  ("SMA Long", "SMA_long", "#ffabab"),
                                  ("VWAP", "VWAP", "#29b09d")]:
        if option in show_indicators and column in btc.columns:
            fig.add_trace(go.Scatter(x=btc.index, y=btc[column], name=option, mode="lines",
                                     line=dict(color=color, width=2), hovertemplate="$%{y:,.2f}"))
    if "Bollinger Bands" in show_indicators:
        for column, label, color in [("BB_upper", "BB Upper", "#83efb4"),
                                     ("BB_lower", "BB Lower", "#ff8700")]:
            if column in btc.columns:
                fig.add_trace(go.Scatter(x=btc.index, y=btc[column], name=label, mode="lines",
                                         line=dict(color=color, dash="dot"), hovertemplate="$%{y:,.2f}"))
    if "Support/Resistance" in show_indicators:
        price_now = float(btc["Close"].iloc[-1])
        nearest_support, nearest_resistance = nearest_sr_from_lists(price_now, supports, resistances)
        support_below = sorted([s for s in supports if np.isfinite(s) and s < price_now])[-3:]
        if not support_below and nearest_support is not None:
            support_below = [nearest_support]
        levels = [(lvl, "Support", "#12a86b") for lvl in support_below]
        if nearest_resistance is not None:
            levels.append((nearest_resistance, "Resistance", "#ed5466"))
        for lvl, label, color in levels:
            # Label the rightmost point on the same trace, so legend toggles
            # hide both the line and its price label together.
            prefix = "S" if label == "Support" else "R"
            end_label = f"<b>{prefix}: ${lvl:,.2f}</b>"
            fig.add_trace(go.Scatter(x=btc.index, y=[lvl]*len(btc), mode="lines+text",
                                     name=f"{label} · ${lvl:,.2f}",
                                     line=dict(color=color, width=2.4, dash="dash"),
                                     text=[""]*(len(btc)-1)+[end_label],
                                     textposition="top left",
                                     textfont=dict(color=color, size=16),
                                     hovertemplate="$%{y:,.2f}"))
    render_market_chart(fig, "Price (USD)", height=565, legend=True)
else:
    st.info("Not enough data to plot price.")

# -----------------------------
# Leverage & Liquidation Analysis — compact, read-only, no trading.
# Coinalyze metrics refer to ONE exchange perpetual; liquidation zones
# are independent modeled estimates of positions from multiple venues.
# -----------------------------
if "Leverage & Liquidations" in show_panels:
    st.subheader(f"⚖️ {ASSET_TICKER} Leverage & Liquidation Analysis")
    with st.expander("📊 Market pressure · Liquidation zones", expanded=True):
        api_key = _coinalyze_key()
        if not api_key:
            st.info("Add COINALYZE_API_KEY to your development Streamlit Secrets to show live futures metrics.")
            st.markdown("[Get your free Coinalyze key](https://coinalyze.net/account/api-key/)")
        else:
            ctx = fetch_coinalyze_context(ASSET_TICKER, api_key)
            if not ctx["available"]:
                st.warning("Futures metrics are currently unavailable.")
                if ctx.get("fatal"):
                    with st.expander("Connection diagnostics"):
                        st.caption(ctx["fatal"])
            else:
                funding = ctx["funding_pct"]
                change = ctx["oi_change_pct"]
                longs = ctx["long_pct"]
                shorts = ctx["short_pct"]
                a, b, c = st.columns(3)
                with a:
                    st.metric("Funding", f"{funding:+.4f}%" if funding is not None else "N/A")
                    if funding is not None:
                        st.caption("Longs pay shorts" if funding > 0 else
                                   "Shorts pay longs" if funding < 0 else "Neutral")
                with b:
                    st.metric("Open interest", _compact_usd(ctx["oi_usd"]),
                              delta=f"{change:+.2f}% / 1h" if change is not None else None)
                with c:
                    if longs is not None and shorts is not None:
                        st.metric("Long / Short accounts", f"{longs:.1f}% / {shorts:.1f}%")
                        st.progress(min(max(longs / 100, 0), 1))
                    else:
                        st.metric("Long / Short accounts", "N/A")
                if funding is not None and longs is not None:
                    if funding > 0 and longs >= 60:
                        pressure = "Long-heavy positioning with positive funding — watch for downside squeeze risk."
                    elif funding < 0 and shorts is not None and shorts >= 60:
                        pressure = "Short-heavy positioning with negative funding — watch for upside squeeze risk."
                    else:
                        pressure = "Mixed leverage signals — no clear directional edge."
                    st.caption("**Market pressure:** " + pressure)
                st.caption(f"[Coinalyze](https://coinalyze.net/) · {ctx['exchange']} · "
                           f"{ctx['contract']} · cached 5 min")
            if ctx.get("notes"):
                with st.expander("Connection diagnostics", expanded=False):
                    for note in ctx["notes"]:
                        st.caption(note)

        # Compact 24-hour directional heuristic. Never describe this as
        # a probability or a verified trading edge. Uses fresh sources only.
        daily_for_outlook = load_data(symbol, "1mo")
        daily_closes = (daily_for_outlook["Close"]
                        if has_data(daily_for_outlook, ["Close"]) else [])
        # Ensure ctx exists if Coinalyze is not configured.
        context_for_outlook = ctx if api_key else {}
        # Zones are retrieved once below, but cached across reruns.
        zones = fetch_modeled_liquidation_zones(ASSET_TICKER)
        outlook = compute_directional_outlook(
            context_for_outlook, zones, daily_closes,
            etf_rows if "etf_rows" in locals() else [],
        )
        st.markdown("**🧭 24-hour directional outlook**")
        if outlook["ready"]:
            left, right = st.columns([2, 1])
            with left:
                if outlook["direction"] == "Bullish lean":
                    st.markdown(f"### 🟢 {outlook['icon']} {outlook['direction']}")
                elif outlook["direction"] == "Bearish lean":
                    st.markdown(f"### 🔴 {outlook['icon']} {outlook['direction']}")
                else:
                    st.markdown(f"### 🟡 {outlook['icon']} {outlook['direction']}")
                st.caption("Rule-based reading of market pressure; not a trade recommendation.")
            with right:
                st.metric("Upside directional score", f"{outlook['up_score']}/100")
                st.caption(f"Downside: {outlook['down_score']}/100 · "
                           "NOT % chance of a move")
            st.progress(outlook["up_score"] / 100)
            st.caption(f"Data coverage: {outlook['coverage']:.0%} of configured signal weights"
                       " · Some inputs update less frequently than others.")
        else:
            st.info(outlook["reason"])
            st.caption(f"Data coverage: {outlook['coverage']:.0%} · "
                       "No directional score shown when too much information is missing.")
        with st.expander("🔎 Why this direction?", expanded=False):
            for component in outlook["components"]:
                lean = ("up" if component["signal"] > .05 else
                        "down" if component["signal"] < -.05 else "neutral")
                st.markdown(f"**{component['name']}** — {lean}: {component['detail']}")
            if context_for_outlook.get("oi_change_pct") is not None:
                st.caption("Open interest changes the strength of other signals; "
                           "it does not independently select a direction.")
            st.caption("Fixed heuristic weights: price 35%, modeled liquidation zones 30%, "
                       "ETF flows 15%, funding 10%, account positioning 10%. "
                       "Missing signals reduce coverage. This score is not calibrated "
                       "or validated on future returns.")
        st.divider()

        st.markdown("**Estimated liquidation zones (24h model)**")
        if zones["valid"]:
            z1, z2 = st.columns(2)
            with z1:
                level = zones["long"]
                if level:
                    st.metric("▼ Longs at risk below", f"${level['price']:,.0f}",
                              delta=f"{level['distance_pct']:+.2f}% vs model price", delta_color="off")
                    st.caption(f"Estimated cluster: {_compact_usd(level['usd'])}")
                else:
                    st.metric("▼ Longs at risk below", "N/A")
            with z2:
                level = zones["short"]
                if level:
                    st.metric("▲ Shorts at risk above", f"${level['price']:,.0f}",
                              delta=f"{level['distance_pct']:+.2f}% vs model price", delta_color="off")
                    st.caption(f"Estimated cluster: {_compact_usd(level['usd'])}")
                else:
                    st.metric("▲ Shorts at risk above", "N/A")
            st.caption(f"[Swolecharts modeled liquidation levels]"
                       f"(https://swolecharts.com/liquidation-map/{ASSET_TICKER})"
                       f" · snapshot {zones['asof']} · reference ${zones['price']:,.0f}"
                       f" · model {zones['version']}")
        else:
            st.caption("Live modeled zones unavailable: " + zones["reason"])
            st.markdown(f"[View the free {ASSET_TICKER} liquidation map]"
                        f"(https://swolecharts.com/liquidation-map/{ASSET_TICKER})")
        st.caption("Clusters are estimates, not actual orders or predicted price targets. "
                   "Different providers cover different markets.")

        with st.expander("📖 How to read these indicators", expanded=False):
            st.markdown("**Funding:** A positive rate means longs pay shorts; a negative rate "
                        "means shorts pay longs. It reflects the perpetual futures market, "
                        "not the probability of an up/down move.")
            st.markdown("**Open interest:** Total outstanding futures exposure. The hourly "
                        "change shows whether exposure is growing or shrinking, not which side wins.")
            st.markdown("**Long/short accounts:** Fraction of tracked accounts net long or short. "
                        "This is not the proportion of money on each side.")
            st.markdown("**Liquidation zones:** Modeled concentrations below price represent "
                        "longs at risk if price falls; concentrations above represent shorts "
                        "at risk if price rises. These are estimates and change over time.")
            st.caption("Coinalyze measures a single exchange contract. Swolecharts estimates "
                       "multiple exchanges using different data and assumptions. These "
                       "numbers cannot be summed or treated as a calibrated forecast.")
        st.caption("Read-only analysis. No trades or changes to scheduled forecasting.")

# -----------------------------
# Recorded forecasts — visible in the executive view
# -----------------------------
if "AI Forecast" in show_panels:
    from phase3_forecast_panel import render_phase3_forecast_panel

    render_phase3_forecast_panel(symbol)

# Independent, read-only experimental forecasts. Never used in trading signals.
if symbol in ("BTC-USD", "ETH-USD") and "Optimized AI Forecasts" in show_panels:
    try:
        from shadow_main_panel import render_shadow_main_panel
        render_shadow_main_panel(symbol)
    except Exception:
        st.warning("Optimized forecast panel temporarily unavailable. Existing forecasts are unaffected.")

# -----------------------------
# Detailed technical and research tools (opt-in, not a nested expander)
# -----------------------------
st.divider()
show_technical_details = st.checkbox(
    "Technical charts & historical backtesting",
    value=False,
    key="market_show_technical_details",
    help="Show moving averages, the Volume/RSI/OBV/MACD panels selected in the sidebar, and the optional historical AI backtest.",
)
if show_technical_details:
    # -----------------------------
    # Existing moving-average metrics (collapsed technical detail)
    # -----------------------------
    with st.expander("Moving-average details", expanded=False):
        ma_cols = st.columns(4)
        for col, label, field in zip(ma_cols[:3],
                                     ("SMA Short", "SMA Medium", "SMA Long"),
                                     ("SMA_short", "SMA_medium", "SMA_long")):
            value = safe_last(btc[field]) if has_data(btc, [field]) else None
            col.metric(label, f"${value:,.0f}" if value is not None else "N/A")
        dist = distance_from_sma_long_pct(btc)
        ma_cols[3].metric("Dist vs SMA Long", f"{dist:+.1f}%" if dist is not None else "N/A")

    # -----------------------------
    # Volume
    # -----------------------------
    if "Volume" in show_panels:
        st.subheader("📊 Volume")
        if has_data(btc, ["Volume"]):
            figv = go.Figure(go.Bar(x=btc.index, y=btc["Volume"], name="Volume", marker_color="#4b99d2"))
            render_market_chart(figv, "Volume")
        else:
            st.info("Not enough data for volume.")

    # -----------------------------
    # RSI
    # -----------------------------
    if "RSI" in show_panels:
        st.subheader("📉 RSI (Relative Strength Index)")
        st.caption(
            "Measures how fast and how far price has moved recently. "
            "Values above 70 suggest the asset may be overbought, "
            "while values below 30 suggest it may be oversold."
        )

        if has_data(btc, ["RSI"]) and btc["RSI"].notna().sum() >= 2:
            figr = go.Figure(go.Scatter(x=btc.index, y=btc["RSI"], name="RSI", mode="lines", line=dict(color="#0068c9", width=2.5)))
            figr.add_hline(y=70, line_dash="dash", line_color="#d66a65", annotation_text="70 · overbought", annotation_position="top left")
            figr.add_hline(y=30, line_dash="dash", line_color="#3887b6", annotation_text="30 · oversold", annotation_position="bottom left")
            figr.update_yaxes(range=[0, 100])
            render_market_chart(figr, "RSI")
        else:
            st.info("Not enough data for RSI.")

    # -----------------------------
    # OBV
    # -----------------------------
    if "OBV" in show_panels:
        st.subheader("💰 OBV (On-Balance Volume)")
        st.caption(
            "Tracks whether volume is flowing into or out of the asset. "
            "Rising OBV suggests buyers are in control, "
            "while falling OBV indicates selling pressure."
        )

        if has_data(btc, ["OBV"]) and btc["OBV"].notna().sum() >= 2:
            figo = go.Figure(go.Scatter(x=btc.index, y=btc["OBV"], name="OBV", mode="lines", line=dict(color="#0068c9", width=2.5)))
            render_market_chart(figo, "OBV")
        else:
            st.info("Not enough data for OBV.")

    # -----------------------------
    # MACD
    # -----------------------------
    if "MACD" in show_panels:
        st.subheader("📊 MACD (Moving Average Convergence Divergence)")
        st.caption(
            "Shows trend direction and momentum by comparing two moving averages. "
            "When MACD crosses above its signal line, momentum is turning bullish; "
            "a cross below suggests weakening or bearish momentum."
        )

        if has_data(btc, ["MACD", "MACD_Signal", "MACD_Hist"]) and btc["MACD"].notna().sum() >= 2:
            figm = go.Figure()
            figm.add_trace(go.Scatter(x=btc.index, y=btc["MACD"], name="MACD", mode="lines", line=dict(color="#0068c9", width=2.5)))
            figm.add_trace(go.Scatter(x=btc.index, y=btc["MACD_Signal"], name="Signal", mode="lines", line=dict(color="#ff8700", width=2.2)))
            figm.add_trace(go.Bar(x=btc.index, y=btc["MACD_Hist"], name="Histogram", marker_color=np.where(btc["MACD_Hist"] >= 0, "#12a86b", "#ed5466"), opacity=0.45))
            figm.add_hline(y=0, line_color="gray", line_width=1)
            render_market_chart(figm, "MACD", height=385, legend=True)
        else:
            st.info("Not enough data for MACD.")

    # Historical simulations stay separate from saved forecasts.
    if "AI Forecast" in show_panels:
        from phase3_backtest_panel import render_phase3_backtest_panel

        render_phase3_backtest_panel(symbol, load_data)
