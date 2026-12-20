"""Phase 11 Step 5: read-only cross-asset market watchlist.

No forecasts, database writes, broker calls or scheduled jobs. Yahoo Finance
daily bar labels are displayed as provided (not independently verified closes
or executable quotes). Stock/ETF and crypto calendars differ.
"""
from __future__ import annotations

from datetime import datetime, timezone
from html import escape
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st
import yfinance as yf


# Explicit USD universe; not a ranking, recommendation or Alpaca eligibility list.
ASSETS = {
    "BTC-USD": ("Bitcoin", "Crypto"),
    "ETH-USD": ("Ethereum", "Crypto"),
    "SOL-USD": ("Solana", "Crypto"),
    "XRP-USD": ("XRP", "Crypto"),
    "ADA-USD": ("Cardano", "Crypto"),
    "DOGE-USD": ("Dogecoin", "Crypto"),
    "AVAX-USD": ("Avalanche", "Crypto"),
    "LINK-USD": ("Chainlink", "Crypto"),
    "DIS": ("Disney", "US stock"),
    "AAPL": ("Apple", "US stock"),
    "MSFT": ("Microsoft", "US stock"),
    "NVDA": ("Nvidia", "US stock"),
    "AMZN": ("Amazon", "US stock"),
    "GOOGL": ("Alphabet", "US stock"),
    "META": ("Meta Platforms", "US stock"),
    "TSLA": ("Tesla", "US stock"),
    "AMD": ("AMD", "US stock"),
    "AVGO": ("Broadcom", "US stock"),
    "NFLX": ("Netflix", "US stock"),
    "JPM": ("JPMorgan Chase", "US stock"),
    "COIN": ("Coinbase", "US stock"),
    "MSTR": ("Strategy", "US stock"),
    "SPY": ("S&P 500 ETF", "ETF"),
    "QQQ": ("Nasdaq-100 ETF", "ETF"),
    "IWM": ("Russell 2000 ETF", "ETF"),
    "DIA": ("Dow Jones ETF", "ETF"),
    "GLD": ("Gold ETF", "ETF"),
    "SLV": ("Silver ETF", "ETF"),
    "TLT": ("Long Treasury ETF", "ETF"),
    "XLE": ("Energy sector ETF", "ETF"),
    "XLK": ("Technology sector ETF", "ETF"),
    "IBIT": ("Bitcoin ETF", "ETF"),
}
DEFAULTS = ("BTC-USD", "ETH-USD", "SOL-USD", "XRP-USD", "LINK-USD",
            "DIS", "AAPL", "MSFT", "NVDA", "AMZN", "TSLA", "SPY", "QQQ", "GLD")
MAX_SELECTIONS = 16
GREEN = "#15945b"
RED = "#dc3650"
BLUE = "#2164df"
PURPLE = "#8054d4"
GRAY = "#788396"
ET = ZoneInfo("America/New_York")


def display_symbol(symbol: str) -> str:
    return symbol.removesuffix("-USD")


def asset_label(symbol: str) -> str:
    name, kind = ASSETS[symbol]
    return f"{display_symbol(symbol)} · {name} ({kind})"


def local_day(symbol: str, now: datetime) -> pd.Timestamp:
    tz = timezone.utc if ASSETS[symbol][1] == "Crypto" else ET
    return pd.Timestamp(now.astimezone(tz).date())


def extract_close(raw: pd.DataFrame, symbol: str, requested: tuple[str, ...]) -> pd.Series:
    """Support ticker-first and field-first Yahoo columns, plus single-ticker flat data.

    Never forward-fill, mix tickers or use a different ticker as a fallback.
    """
    empty = pd.Series(dtype=float, name="Close")
    if not isinstance(raw, pd.DataFrame) or raw.empty:
        return empty
    if isinstance(raw.columns, pd.MultiIndex):
        matches = [i for i, parts in enumerate(raw.columns)
                   if "Close" in parts and symbol in parts]
    else:
        matches = [i for i, col in enumerate(raw.columns)
                   if col == "Close"] if requested == (symbol,) else []
    if len(matches) != 1:
        return empty
    values = pd.to_numeric(raw.iloc[:, matches[0]], errors="coerce")
    # Daily labels are dates, not intraday UTC timestamps; preserve their date.
    try:
        idx = pd.DatetimeIndex(pd.to_datetime(values.index, errors="coerce"))
        if idx.tz is not None:
            idx = idx.tz_localize(None)
        idx = idx.normalize()
    except (TypeError, ValueError):
        return empty
    values = pd.Series(values.to_numpy(dtype=float, na_value=np.nan),
                       index=idx, name="Close")
    valid = values.index.notna() & np.isfinite(values) & values.gt(0)
    return values.loc[valid].sort_index(kind="stable").loc[lambda s: ~s.index.duplicated(keep="last")]


@st.cache_data(ttl=300, max_entries=8, show_spinner=False)
def get_watchlist(symbols: tuple[str, ...]):
    try:
        raw = yf.download(list(symbols), period="1y", interval="1d",
                          auto_adjust=False, group_by="ticker", ignore_tz=True,
                          progress=False, threads=True, timeout=12)
        closes = {symbol: extract_close(raw, symbol, symbols) for symbol in symbols}
        return closes, datetime.now(timezone.utc), False
    except Exception:
        # The provider can be unavailable or rate-limit us. No invented quotes.
        return {s: pd.Series(dtype=float, name="Close") for s in symbols}, datetime.now(timezone.utc), True


def price_change(latest: float, base: float) -> float:
    if not np.isfinite(latest) or not np.isfinite(base) or base <= 0:
        return np.nan
    value = (latest / base - 1) * 100
    return float(value) if np.isfinite(value) else np.nan


def summarize_asset(symbol: str, series: pd.Series, now: datetime):
    """Use the last available positive price and trailing observations only."""
    today = local_day(symbol, now)
    close = series.loc[series.index <= today] if not series.empty else series
    kind = ASSETS[symbol][1]
    row = {"Symbol": display_symbol(symbol), "Asset": ASSETS[symbol][0],
           "Class": kind, "Price (USD)": np.nan, "Prev. bar %": np.nan,
           "30-day %": np.nan, "50-bar SMA": np.nan, "200-bar SMA": np.nan,
           "Trend": "Unavailable", "Bar date": "—", "Bar status": "No data"}
    if close.empty:
        return row, close, False
    last_day, last = close.index[-1], float(close.iloc[-1])
    age = (today - last_day).days
    # These are simple age flags, not a market calendar or proof of freshness.
    older = age > (1 if kind == "Crypto" else 4)
    bar_status = ("Older bar" if older else
                  "Today's bar · may be partial" if age == 0 else
                  f"{age}d old")
    row.update({"Price (USD)": last, "Bar date": last_day.date().isoformat(),
                "Bar status": bar_status})
    if len(close) >= 2:
        gap = (last_day - close.index[-2]).days
        if gap <= (2 if kind == "Crypto" else 7):
            row["Prev. bar %"] = price_change(last, float(close.iloc[-2]))
    cutoff = last_day - pd.Timedelta(days=30)
    baseline = close.loc[close.index <= cutoff]
    if not baseline.empty and (cutoff - baseline.index[-1]).days <= 7:
        row["30-day %"] = price_change(last, float(baseline.iloc[-1]))
    for window in (50, 200):
        if len(close) >= window:
            row[f"{window}-bar SMA"] = float(close.iloc[-window:].mean())
    ma50, ma200 = row["50-bar SMA"], row["200-bar SMA"]
    if not (np.isfinite(ma50) and np.isfinite(ma200)):
        row["Trend"] = "Insufficient history"
    elif last > max(ma50, ma200):
        row["Trend"] = "Above both SMAs"
    elif last < min(ma50, ma200):
        row["Trend"] = "Below both SMAs"
    else:
        row["Trend"] = "Mixed / at SMA"
    return row, close, older


def money(value: float) -> str:
    if not np.isfinite(value):
        return "—"
    decimals = 4 if abs(value) < 1 else 2
    return f"${value:,.{decimals}f}"


def pct(value: float) -> str:
    return "—" if not np.isfinite(value) else f"{value:+.2f}%"


def summary_card(col, label: str, value: str, color: str, detail: str):
    col.markdown(
        f'<div style="border:1px solid rgba(128,128,128,.23);'
        f'border-left:5px solid {color};border-radius:12px;padding:15px 16px;'
        f'background:linear-gradient(115deg,{color}12,transparent);min-height:108px">'
        f'<div style="font-size:.75rem;font-weight:750;color:{color};letter-spacing:.02em">'
        f'{escape(label.upper())}</div>'
        f'<div style="font-size:1.65rem;font-weight:750;margin:6px 0">{escape(value)}</div>'
        f'<div style="font-size:.78rem;opacity:.76">{escape(detail)}</div></div>',
        unsafe_allow_html=True,
    )


def performance_chart(rows: list[dict]):
    data = sorted((r for r in rows if r["Bar status"] != "Older bar"
                   and np.isfinite(r["30-day %"])),
                  key=lambda r: r["30-day %"])
    fig = go.Figure()
    # Compare % moves, not absolute price or "best assets" for investing.
    fig.add_trace(go.Bar(
        x=[r["30-day %"] for r in data], y=[r["Symbol"] for r in data],
        orientation="h", marker_color=[GREEN if r["30-day %"] > 0 else
                                       RED if r["30-day %"] < 0 else GRAY for r in data],
        text=[pct(r["30-day %"]) for r in data], textposition="auto",
        customdata=[r["Bar date"] for r in data],
        hovertemplate="%{y}: %{x:+.2f}%<br>Latest bar: %{customdata}<extra></extra>",
    ))
    fig.update_layout(height=max(365, len(data) * 29 + 88),
                      margin=dict(l=12, r=14, t=12, b=45),
                      xaxis=dict(title="Approx. 30-calendar-day price change (%)",
                                 zeroline=True, zerolinecolor=GRAY),
                      yaxis=dict(title=None, type="category"), showlegend=False)
    return fig, len(data)


def detail_chart(close: pd.Series, symbol: str, view: str):
    days = {"1M": 30, "3M": 90, "6M": 180, "1Y": 366}[view]
    ma50 = close.rolling(50, min_periods=50).mean()
    ma200 = close.rolling(200, min_periods=200).mean()
    cutoff = close.index[-1] - pd.Timedelta(days=days)
    shown = close.loc[close.index >= cutoff]
    fig = go.Figure()
    for values, label, color, width in (
        (shown, "Price", BLUE, 2.6),
        (ma50.reindex(shown.index), "50-bar SMA", "#e0a51c", 1.6),
        (ma200.reindex(shown.index), "200-bar SMA", PURPLE, 1.6),
    ):
        if values.notna().any():
            fig.add_trace(go.Scatter(x=values.index, y=values, name=label,
                                     mode="lines" if len(shown) > 1 else "markers",
                                     line=dict(color=color, width=width),
                                     connectgaps=False))
    fig.update_layout(height=380, margin=dict(l=5, r=10, t=10, b=25),
                      hovermode="x unified", xaxis=dict(title=None),
                      yaxis=dict(title="USD", tickprefix="$", side="right"),
                      legend=dict(orientation="h", y=1.02, x=0, yanchor="bottom"))
    return fig


def cell_color(value):
    if pd.isna(value) or value == 0:
        return ""
    color = GREEN if value > 0 else RED
    return f"color:{color};font-weight:600;background-color:{color}12"


def trend_color(value):
    color = {"Above both SMAs": GREEN, "Below both SMAs": RED,
             "Mixed / at SMA": "#b0780b"}.get(value, GRAY)
    return f"color:{color};font-weight:600"


def main():
    st.set_page_config(page_title="Market Watchlist", layout="wide")
    st.title("Multi-Asset Market Watchlist")
    st.caption("Yahoo Finance · USD · latest available daily bars, not live quotes. "
               "Today's bar can be incomplete; crypto dates are UTC and US stocks/ETFs use exchange session dates.")

    controls, refresh = st.columns([5, 1])
    with controls:
        with st.expander("Customize watchlist", expanded=False):
            selected = st.multiselect("Assets", list(ASSETS), default=list(DEFAULTS),
                                      format_func=asset_label, max_selections=MAX_SELECTIONS,
                                      key="market_watchlist_assets")
            st.caption(f"Choose up to {MAX_SELECTIONS} of {len(ASSETS)} assets. "
                       "Selection lasts for this app session.")
    with refresh:
        force = st.button("Refresh prices", key="market_watchlist_refresh", use_container_width=True)
    if not selected:
        st.info("Select at least one asset in Customize watchlist.")
        return
    symbols = tuple(sorted(set(selected)))
    # Clear only this watchlist loader's cache, not the existing dashboard caches.
    if force:
        get_watchlist.clear()
    with st.spinner("Loading daily market bars…"):
        series_by_symbol, fetched, failed = get_watchlist(symbols)
    now = datetime.now(timezone.utc)
    rows, available, older_symbols, comparisons = [], {}, [], []
    for symbol in selected:
        row, close, older = summarize_asset(symbol, series_by_symbol[symbol], now)
        rows.append(row)
        if not close.empty:
            available[symbol] = close
        if older:
            older_symbols.append(display_symbol(symbol))
        elif np.isfinite(row["Prev. bar %"]):
            comparisons.append(row["Prev. bar %"])
    missing = [r["Symbol"] for r in rows if r["Bar status"] == "No data"]
    st.caption(f"Last data request: {fetched:%Y-%m-%d %H:%M} UTC · five-minute cache. "
               "Source bar dates below are separate from the fetch time.")
    if failed or not available:
        st.warning("Yahoo Finance did not return usable prices. No prices or trends are fabricated. "
                   "Try Refresh prices later.")
        return
    if missing:
        st.warning("Data unavailable: " + ", ".join(missing))
    if older_symbols:
        st.warning("Older source bars (excluded from comparison charts/counts): " + ", ".join(older_symbols))
    cols = st.columns(4)
    summary_card(cols[0], "Assets with prices", f"{len(available)} / {len(selected)}", BLUE,
                 "Includes older source bars")
    summary_card(cols[1], "Above previous bar", str(sum(v > 0 for v in comparisons)), GREEN,
                 "Assets with comparable recent bars")
    summary_card(cols[2], "Below previous bar", str(sum(v < 0 for v in comparisons)), RED,
                 "Assets with comparable recent bars")
    summary_card(cols[3], "Older / no data", str(len(older_symbols) + len(missing)), "#b0780b",
                 "Check source bar dates")
    st.caption(f"Previous-bar comparisons available for {len(comparisons)} of {len(selected)} selected assets; "
               f"{sum(v == 0 for v in comparisons)} unchanged. Markets have different trading calendars.")

    left, right = st.columns([1, 1.35])
    with left:
        st.subheader("30-day performance")
        fig, count = performance_chart(rows)
        if count:
            st.plotly_chart(fig, use_container_width=True, key="market_watchlist_performance")
        else:
            st.info("No recent bars with sufficient 30-day history.")
        st.caption("Price change versus the last bar on or before 30 days earlier; "
                   "up to seven days of baseline tolerance. Older bars excluded.")
    with right:
        st.subheader("Asset price & trend")
        chosen = st.selectbox("Chart asset", list(available), format_func=asset_label,
                              key="market_watchlist_chart_asset")
        current = next(r for r in rows if r["Symbol"] == display_symbol(chosen))
        st.metric(f"{display_symbol(chosen)} latest daily bar", money(current["Price (USD)"]),
                  delta=pct(current["Prev. bar %"]) if np.isfinite(current["Prev. bar %"]) else None)
        st.caption(f"{current['Bar date']} · {current['Bar status']} · {current['Trend']}")
        view = st.radio("Chart range", ["1M", "3M", "6M", "1Y"], index=2, horizontal=True,
                        key="market_watchlist_chart_range")
        st.plotly_chart(detail_chart(available[chosen], chosen, view), use_container_width=True,
                        key="market_watchlist_detail")

    st.subheader("Watchlist")
    frame = pd.DataFrame(rows)
    # Numeric underlying values remain sortable. Do not substitute zero for no data.
    display = frame.drop(columns=["50-bar SMA", "200-bar SMA"])
    try:
        table = (display.style.format({"Price (USD)": money, "Prev. bar %": pct, "30-day %": pct},
                                      na_rep="—")
                 .apply(lambda s: s.map(cell_color), subset=["Prev. bar %", "30-day %"])
                 .apply(lambda s: s.map(trend_color), subset=["Trend"]))
    except ImportError:
        # A minimal pandas environment may omit its optional styling dependency.
        # Preserve the numeric data and sortable columns even without cell colors.
        table = display
    st.dataframe(table, hide_index=True, use_container_width=True,
                 height=min(720, 38 * len(display) + 40))
    with st.expander("Data & trend definitions"):
        st.caption("Price uses Yahoo's Close field without dividend auto-adjustment. Returns are price changes, "
                   "not dividend-inclusive total returns. Previous bar means the preceding available daily "
                   "observation (not necessarily yesterday). Moving averages use 50 and 200 available daily "
                   "bars on the full downloaded history. Above/below both describes price relative to the "
                   "two averages, not a measured probability, forecast or buy/sell signal.")
        st.caption("Older bar flags use calendar-day age: crypto more than 1 day; US stocks/ETFs more than "
                   "4 days. This is not an exchange calendar or independent freshness check; holidays, "
                   "source delays and incomplete bars can affect the display. No broker eligibility, "
                   "execution, positions, or database records are checked or modified.")
        st.dataframe(frame[["Symbol", "50-bar SMA", "200-bar SMA", "Bar date", "Bar status"]],
                     hide_index=True, use_container_width=True)


if __name__ == "__main__":
    main()
