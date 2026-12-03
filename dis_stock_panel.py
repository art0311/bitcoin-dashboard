"""Read-only Disney (DIS) stock analysis panel for the multi-asset Streamlit dashboard.

No brokerage calls, Supabase writes, crypto derivatives, or scheduled work.
The ML forecast is a demonstration extrapolation, not a validated prediction.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
import streamlit as st
import yfinance as yf
import plotly.graph_objects as go
from plotly.subplots import make_subplots
from sklearn.linear_model import LinearRegression
from sklearn.ensemble import RandomForestRegressor

_PERIODS = {"1d": ("1d", "5m"), "7d": ("7d", "15m"),
            "1mo": ("1mo", "1d"), "1y": ("1y", "1d"),
            "2y": ("2y", "1d"), "5y": ("5y", "1d"),
            "max": ("max", "1d")}


@st.cache_data(ttl=120, show_spinner=False)
def _get_dis(period: str) -> pd.DataFrame:
    yahoo_period, interval = _PERIODS[period]
    data = yf.download("DIS", period=yahoo_period, interval=interval,
                       auto_adjust=True, progress=False, threads=False)
    if data is None or data.empty:
        return pd.DataFrame()
    if isinstance(data.columns, pd.MultiIndex):
        data.columns = data.columns.get_level_values(0)
    need = ["Open", "High", "Low", "Close", "Volume"]
    if any(c not in data.columns for c in need):
        return pd.DataFrame()
    data = data[need].copy().apply(pd.to_numeric, errors="coerce")
    data = data.replace([np.inf, -np.inf], np.nan).dropna(subset=["High", "Low", "Close"])
    data = data[~data.index.duplicated(keep="last")].sort_index()
    return data


def _indicators(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    close = df["Close"]
    n = len(df)
    short, medium, long = max(2, min(10, n)), max(2, min(30, n)), max(2, min(100, n))
    for name, window in [("SMA_short", short), ("SMA_medium", medium), ("SMA_long", long)]:
        df[name] = close.rolling(window, min_periods=max(2, window // 2)).mean()
    mid = close.rolling(20, min_periods=5).mean()
    std = close.rolling(20, min_periods=5).std()
    df["BB_upper"], df["BB_lower"] = mid + 2 * std, mid - 2 * std
    delta = close.diff()
    gain = delta.clip(lower=0).ewm(alpha=1/14, adjust=False).mean()
    loss = (-delta.clip(upper=0)).ewm(alpha=1/14, adjust=False).mean()
    rs = gain / loss.replace(0, np.nan)
    df["RSI"] = 100 - 100 / (1 + rs)
    df.loc[(loss == 0) & (gain > 0), "RSI"] = 100
    df.loc[(loss == 0) & (gain == 0), "RSI"] = 50
    v = df["Volume"].fillna(0).clip(lower=0)
    typical = (df["High"] + df["Low"] + close) / 3
    # Reset on each exchange session for intraday VWAP; daily-range VWAP is cumulative.
    if n > 0 and (df.index[-1] - df.index[0]).total_seconds() < 10 * 86400 and len(df) > 5:
        group = pd.Index(df.index).date
        vp = (typical * v).groupby(group).cumsum()
        cv = v.groupby(group).cumsum().replace(0, np.nan)
    else:
        vp = (typical * v).cumsum()
        cv = v.cumsum().replace(0, np.nan)
    df["VWAP"] = vp / cv
    df["OBV"] = (np.sign(close.diff()).fillna(0) * v).cumsum()
    macd = close.ewm(span=12, adjust=False).mean() - close.ewm(span=26, adjust=False).mean()
    signal = macd.ewm(span=9, adjust=False).mean()
    df["MACD"], df["MACD_Signal"], df["MACD_Hist"] = macd, signal, macd - signal
    return df


def _future_index(df: pd.DataFrame, period: str, steps: int) -> pd.DatetimeIndex:
    last = pd.Timestamp(df.index[-1])
    if period in ("1d", "7d"):
        # Intraday market-session timestamps are nontrivial around holidays and DST.
        # No misleading off-hours price forecast is generated.
        return pd.DatetimeIndex([])
    return pd.bdate_range(start=last.normalize() + pd.Timedelta(days=1), periods=steps, tz=last.tz)


def render_dis_stock_dashboard(period: str, predict_steps: int,
                               show_indicators: list[str], show_panels: list[str]) -> None:
    st.title("📊 Disney (DIS) Stock Dashboard")
    st.caption("NYSE: DIS · Prices may be delayed · Regular stock-market sessions, not 24/7 crypto trading. Read-only analysis.")
    st.info("Disney analysis is separate from BTC/ETH directional tracking. No DIS Supabase predictions or automated orders are enabled.")
    data = _get_dis(period)
    if data.empty or len(data) < 2:
        st.warning("Disney price history is temporarily unavailable for this timeframe. Try 1mo or 1y.")
        return
    df = _indicators(data)
    last, previous = float(df["Close"].iloc[-1]), float(df["Close"].iloc[-2])
    pct = (last / previous - 1) * 100 if previous else 0.0
    when = pd.Timestamp(df.index[-1])
    st.caption(f"Latest available Yahoo Finance candle: {when.strftime('%Y-%m-%d %H:%M %Z')} · Displayed price is not necessarily a live quote")
    cols = st.columns(5)
    cols[0].metric("DIS price", f"${last:,.2f}", f"{pct:+.2f}% vs previous candle")
    for idx, name, label in [(1, "SMA_short", "SMA short"), (2, "SMA_medium", "SMA medium"),
                             (3, "SMA_long", "SMA long")]:
        value = df[name].iloc[-1]
        cols[idx].metric(label, f"${value:,.2f}" if np.isfinite(value) else "N/A")
    rsi = df["RSI"].iloc[-1]
    cols[4].metric("RSI", f"{rsi:.1f}" if np.isfinite(rsi) else "N/A")

    st.subheader("📈 Price & Indicators")
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=df.index, y=df["Close"], name="DIS closing price", mode="lines"))
    overlays = [("SMA Short", "SMA_short"), ("SMA Medium", "SMA_medium"),
                ("SMA Long", "SMA_long"), ("VWAP", "VWAP")]
    for option, col in overlays:
        if option in show_indicators:
            fig.add_trace(go.Scatter(x=df.index, y=df[col], name=option, mode="lines"))
    if "Bollinger Bands" in show_indicators:
        for column, title in [("BB_upper", "BB Upper"), ("BB_lower", "BB Lower")]:
            fig.add_trace(go.Scatter(x=df.index, y=df[column], name=title, mode="lines", line=dict(dash="dot")))
    if "Support/Resistance" in show_indicators:
        # Use PRIOR bars only; today's bar isn't allowed to define its own support/resistance.
        prior = df.iloc[:-1].tail(min(30, len(df) - 1))
        below = prior.loc[prior["Low"] < last, "Low"]
        above = prior.loc[prior["High"] > last, "High"]
        if len(below):
            fig.add_hline(y=float(below.max()), line_dash="dash", line_color="green",
                          annotation_text="Recent support (approx.)")
        if len(above):
            fig.add_hline(y=float(above.min()), line_dash="dash", line_color="red",
                          annotation_text="Recent resistance (approx.)")
    fig.update_layout(height=480, xaxis_title="Market time", yaxis_title="USD", hovermode="x unified")
    st.plotly_chart(fig, use_container_width=True)

    if "Volume" in show_panels:
        st.subheader("📊 Trading Volume")
        volfig = go.Figure(go.Bar(x=df.index, y=df["Volume"], name="Shares traded"))
        volfig.update_layout(height=220, yaxis_title="Shares")
        st.plotly_chart(volfig, use_container_width=True)
    if "RSI" in show_panels:
        st.subheader("RSI")
        rf = go.Figure(go.Scatter(x=df.index, y=df["RSI"], name="RSI"))
        rf.add_hline(y=70, line_dash="dot")
        rf.add_hline(y=30, line_dash="dot")
        rf.update_layout(height=240, yaxis_range=[0, 100])
        st.plotly_chart(rf, use_container_width=True)
    if "OBV" in show_panels:
        st.subheader("On-Balance Volume (OBV)")
        st.line_chart(df[["OBV"]])
    if "MACD" in show_panels:
        st.subheader("MACD")
        mf = go.Figure()
        mf.add_trace(go.Scatter(x=df.index, y=df["MACD"], name="MACD"))
        mf.add_trace(go.Scatter(x=df.index, y=df["MACD_Signal"], name="Signal"))
        mf.add_trace(go.Bar(x=df.index, y=df["MACD_Hist"], name="Histogram", opacity=0.35))
        mf.update_layout(height=250)
        st.plotly_chart(mf, use_container_width=True)

    if "AI Forecast" in show_panels:
        st.subheader("🤖 Experimental Price Extrapolation")
        st.caption("Demonstration only: the models are not validated for DIS and these are NOT confidence intervals or trading signals.")
        if period in ("1d", "7d"):
            st.info("For Disney, switch to 1mo or longer for trading-day forecasts; intraday extrapolations would incorrectly span nights and market holidays.")
        elif len(df) >= 35:
            close = df["Close"].to_numpy(dtype=float)
            t = np.arange(len(close)).reshape(-1, 1)
            steps = min(int(predict_steps), 60)
            future_t = np.arange(len(close), len(close) + steps).reshape(-1, 1)
            lr = LinearRegression().fit(t, close)
            rf = RandomForestRegressor(n_estimators=100, random_state=42, min_samples_leaf=3).fit(t, close)
            future = _future_index(df, period, steps)
            if len(future):
                forecast = pd.DataFrame({"Linear regression": lr.predict(future_t),
                                         "Random forest": rf.predict(future_t)}, index=future)
                chart = go.Figure()
                chart.add_trace(go.Scatter(x=df.index[-min(100,len(df)):],
                                           y=df["Close"].tail(100), name="Historical DIS"))
                for name in forecast:
                    chart.add_trace(go.Scatter(x=forecast.index, y=forecast[name], name=name, line=dict(dash="dash")))
                chart.update_layout(height=360, yaxis_title="USD", xaxis_title="Trading days (weekends excluded)")
                st.plotly_chart(chart, use_container_width=True)
                st.caption("U.S. exchange holidays are not excluded by this demonstration; forecasts are research-only, not production-grade.")
        else:
            st.info("Not enough completed daily candles to fit the demonstration models.")
