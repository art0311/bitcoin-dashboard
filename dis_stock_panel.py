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
from sklearn.linear_model import LinearRegression
from sklearn.ensemble import RandomForestRegressor

_PERIODS = {"1d": ("1d", "5m"), "7d": ("7d", "15m"),
            "1mo": ("1y", "1d"), "1y": ("1y", "1d"),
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
    short, medium, long = 10, 30, 100
    for name, window in [("SMA_short", short), ("SMA_medium", medium), ("SMA_long", long)]:
        df[name] = close.rolling(window, min_periods=window).mean()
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


def _visible_period(df: pd.DataFrame, period: str) -> pd.DataFrame:
    """Display chosen window after indicator warm-up candles are computed."""
    if period == "1mo":
        end = pd.Timestamp(df.index[-1])
        return df.loc[df.index >= (end - pd.DateOffset(months=1))].copy()
    return df.copy()


def _stock_regime(df: pd.DataFrame) -> tuple[str, str]:
    if len(df) < 110 or not np.isfinite(df["SMA_long"].iloc[-11]):
        return "Insufficient history", "⚪"
    price = float(df["Close"].iloc[-1])
    sma = float(df["SMA_long"].iloc[-1])
    slope = sma - float(df["SMA_long"].iloc[-11])
    macd = float(df["MACD"].iloc[-1])
    if price > sma and slope > 0 and macd > 0:
        return "Bull", "🟢"
    if price < sma and slope < 0 and macd < 0:
        return "Bear", "🔴"
    return "Range / Transition", "🟡"


def _stock_strength(df: pd.DataFrame) -> int | None:
    if len(df) < 110 or not np.isfinite(df["SMA_long"].iloc[-11]):
        return None
    price = float(df["Close"].iloc[-1])
    sma = float(df["SMA_long"].iloc[-1])
    points = [price > sma,
              sma > float(df["SMA_long"].iloc[-11]),
              float(df["MACD"].iloc[-1]) > 0,
              float(df["OBV"].iloc[-1]) > float(df["OBV"].iloc[-11]),
              float(df["RSI"].iloc[-1]) >= 50]
    return sum(20 for passed in points if passed)


def _stock_levels(df: pd.DataFrame, lookback: int = 120, pivot: int = 3):
    """Nearest prior swing support below price and resistance above price.

    Does not use the current bar to define a level. Returns None when no
    qualified pivot exists; never labels a level on the wrong side of price.
    """
    if len(df) < 2 * pivot + 2:
        return None, None
    price = float(df["Close"].iloc[-1])
    prior = df.iloc[:-1].tail(lookback)
    low = prior["Low"].to_numpy(dtype=float)
    high = prior["High"].to_numpy(dtype=float)
    supports = []
    resistances = []
    for i in range(pivot, len(prior) - pivot):
        if low[i] <= np.min(low[i-pivot:i+pivot+1]) and low[i] < price:
            supports.append(float(low[i]))
        if high[i] >= np.max(high[i-pivot:i+pivot+1]) and high[i] > price:
            resistances.append(float(high[i]))
    # Fall back to prior bars if confirmed swing pivots aren't available.
    if not supports:
        supports = [float(v) for v in low[-min(20,len(low)):] if np.isfinite(v) and v < price]
    if not resistances:
        resistances = [float(v) for v in high[-min(20,len(high)):] if np.isfinite(v) and v > price]
    return max(supports) if supports else None, min(resistances) if resistances else None


def render_dis_stock_dashboard(period: str, predict_steps: int,
                               show_indicators: list[str], show_panels: list[str]) -> None:
    st.title("📊 Disney (DIS) Stock Dashboard")
    st.caption("NYSE: DIS · Prices may be delayed · Regular stock-market sessions, not 24/7 crypto trading. Read-only analysis.")
    st.info("Disney analysis is separate from BTC/ETH directional tracking. No DIS Supabase predictions or automated orders are enabled.")
    data = _get_dis(period)
    if data.empty or len(data) < 2:
        st.warning("Disney price history is temporarily unavailable for this timeframe. Try 1mo or 1y.")
        return
    # Compute on warm-up history before cropping the selected display period.
    full = _indicators(data)
    df = _visible_period(full, period)
    last, previous = float(df["Close"].iloc[-1]), float(df["Close"].iloc[-2])
    pct = (last / previous - 1) * 100 if previous else 0.0
    when = pd.Timestamp(df.index[-1])
    st.caption(f"Latest available Yahoo Finance candle: {when.strftime('%Y-%m-%d %H:%M %Z')} · Displayed price is not necessarily a live quote")

    # Use the same nine-metric layout as the main BTC/ETH dashboard.
    support, resistance = _stock_levels(full)
    regime, regime_emoji = _stock_regime(full)
    strength = _stock_strength(full)
    sma_long = full["SMA_long"].iloc[-1]
    distance = (last / float(sma_long) - 1) * 100 if pd.notna(sma_long) and sma_long else None
    metrics = st.columns(9)
    metrics[0].metric("DIS Price", f"${last:,.2f}", f"{pct:+.2f}%")
    for idx, name, label in [(1, "SMA_short", "SMA Short"),
                              (2, "SMA_medium", "SMA Medium"),
                              (3, "SMA_long", "SMA Long")]:
        val = full[name].iloc[-1]
        metrics[idx].metric(label, f"${val:,.2f}" if pd.notna(val) and np.isfinite(val) else "N/A")
    metrics[4].metric("Market Regime", f"{regime_emoji} {regime}")
    metrics[5].metric("Dist vs SMA Long", f"{distance:+.1f}%" if distance is not None else "N/A")
    metrics[6].metric("Strength Score", f"{strength}/100" if strength is not None else "N/A")
    metrics[7].metric("Nearest Support", f"${support:,.2f}" if support is not None else "N/A",
                      f"{(support/last-1)*100:.2f}%" if support is not None else None)
    metrics[8].metric("Nearest Resistance", f"${resistance:,.2f}" if resistance is not None else "N/A",
                      f"{(resistance/last-1)*100:+.2f}%" if resistance is not None else None)
    st.caption("Support/resistance: approximate historical swing-price levels, not guaranteed turning points. Strength is a rule-based score, not a probability.")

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
            fig.add_trace(go.Scatter(x=df.index, y=df[column], name=title,
                                     mode="lines", line=dict(dash="dot")))
    if "Support/Resistance" in show_indicators:
        # Real named traces appear in the legend and can be toggled individually.
        if support is not None:
            fig.add_trace(go.Scatter(
                x=[df.index[0], df.index[-1]], y=[support, support],
                mode="lines", name=f"Support · ${support:,.2f}",
                line=dict(color="#12a86b", width=2.4, dash="dash"),
                hovertemplate="Support: $%{y:,.2f}<extra></extra>"))
            fig.add_annotation(x=df.index[-1], y=support, xanchor="right", yanchor="top",
                               text=f"<b>S: ${support:,.2f}</b>", showarrow=False,
                               font=dict(color="#12a86b", size=16), yshift=-4)
        if resistance is not None:
            fig.add_trace(go.Scatter(
                x=[df.index[0], df.index[-1]], y=[resistance, resistance],
                mode="lines", name=f"Resistance · ${resistance:,.2f}",
                line=dict(color="#ed5466", width=2.4, dash="dash"),
                hovertemplate="Resistance: $%{y:,.2f}<extra></extra>"))
            fig.add_annotation(x=df.index[-1], y=resistance, xanchor="right", yanchor="bottom",
                               text=f"<b>R: ${resistance:,.2f}</b>", showarrow=False,
                               font=dict(color="#ed5466", size=16), yshift=4)
        if support is None or resistance is None:
            st.caption("Support/resistance: no qualifying historical level on "
                       "one or both sides of the current price in this lookback.")
    fig.update_layout(height=565, xaxis_title="Market time", yaxis_title="Price (USD)",
                      hovermode="x unified", margin=dict(l=40, r=25, t=25, b=75),
                      legend=dict(orientation="h", y=-0.20, x=0, font=dict(size=12)))
    st.plotly_chart(fig, use_container_width=True)

    # Give each indicator enough vertical space to be legible, as in BTC/ETH.
    if "Volume" in show_panels:
        st.subheader("📊 Trading Volume")
        st.caption("Shares traded in each displayed candle. Intraday volume is incomplete until the session finishes.")
        volfig = go.Figure(go.Bar(x=df.index, y=df["Volume"], name="Volume",
                                  marker_color="#4b99d2"))
        volfig.update_layout(height=355, yaxis_title="Shares", xaxis_title="Market time",
                             margin=dict(l=45, r=25, t=25, b=35), showlegend=False,
                             hovermode="x unified")
        st.plotly_chart(volfig, use_container_width=True)
    if "RSI" in show_panels:
        st.subheader("📉 RSI (Relative Strength Index)")
        st.caption("Above 70: potentially overbought; below 30: potentially oversold. Neither is a stand-alone trade signal.")
        rf = go.Figure(go.Scatter(x=df.index, y=df["RSI"], name="RSI",
                                  mode="lines", line=dict(width=2.5)))
        rf.add_hline(y=70, line_dash="dash", line_color="#d66a65",
                     annotation_text="70 · overbought", annotation_position="top left")
        rf.add_hline(y=30, line_dash="dash", line_color="#3887b6",
                     annotation_text="30 · oversold", annotation_position="bottom left")
        rf.update_layout(height=355, yaxis_title="RSI", yaxis_range=[0, 100],
                         xaxis_title="Market time", margin=dict(l=45, r=25, t=25, b=35),
                         showlegend=False, hovermode="x unified")
        st.plotly_chart(rf, use_container_width=True)
    if "OBV" in show_panels:
        st.subheader("📈 OBV (On-Balance Volume)")
        st.caption("A cumulative volume indicator that can help confirm price trends or reveal divergences.")
        of = go.Figure(go.Scatter(x=df.index, y=df["OBV"], mode="lines",
                                  name="OBV", line=dict(width=2.5)))
        of.update_layout(height=355, yaxis_title="Cumulative shares", xaxis_title="Market time",
                         margin=dict(l=55, r=25, t=25, b=35), showlegend=False,
                         hovermode="x unified")
        st.plotly_chart(of, use_container_width=True)
    if "MACD" in show_panels:
        st.subheader("📉 MACD (Moving Average Convergence Divergence)")
        st.caption("The MACD line versus its signal line measures momentum; histogram bars show their difference.")
        mf = go.Figure()
        mf.add_trace(go.Scatter(x=df.index, y=df["MACD"], name="MACD", line=dict(width=2.5)))
        mf.add_trace(go.Scatter(x=df.index, y=df["MACD_Signal"], name="Signal", line=dict(width=2.2)))
        mf.add_trace(go.Bar(x=df.index, y=df["MACD_Hist"], name="Histogram", opacity=0.45))
        mf.add_hline(y=0, line_color="gray", line_width=1)
        mf.update_layout(height=385, xaxis_title="Market time", yaxis_title="MACD",
                         hovermode="x unified", margin=dict(l=45, r=25, t=25, b=45),
                         legend=dict(orientation="h", y=-0.23, x=0))
        st.plotly_chart(mf, use_container_width=True)

    if "AI Forecast" in show_panels:
        st.subheader("🤖 AI Forecast — Experimental")
        st.caption("Linear regression and random forest extrapolations. These have NOT been validated for DIS, "
                   "and the output is not a probability, price target recommendation, or trading signal.")
        if period in ("1d", "7d"):
            st.info("For Disney, switch to 1mo or longer to view trading-day forecasts. "
                    "The current intraday model is not designed to cross stock-market closures.")
        elif len(full) >= 120:
            close = full["Close"].to_numpy(dtype=float)
            t = np.arange(len(close)).reshape(-1, 1)
            steps = max(1, min(int(predict_steps), 60))
            future_t = np.arange(len(close), len(close) + steps).reshape(-1, 1)
            lr = LinearRegression().fit(t, close)
            rf = RandomForestRegressor(n_estimators=100, random_state=42,
                                       min_samples_leaf=3).fit(t, close)
            future = _future_index(full, period, steps)
            if len(future):
                lr_pred = np.asarray(lr.predict(future_t), dtype=float)
                rf_pred = np.asarray(rf.predict(future_t), dtype=float)
                reference = float(close[-1])
                lr_return = (float(lr_pred[-1]) / reference - 1) * 100
                rf_return = (float(rf_pred[-1]) / reference - 1) * 100
                # Require a directional move beyond trivial noise for a model's vote.
                neutral_band = 0.5  # A display convention, NOT a learned volatility band.
                def vote(ret):
                    return "Bullish" if ret > neutral_band else (
                        "Bearish" if ret < -neutral_band else "Neutral")
                votes = [vote(lr_return), vote(rf_return)]
                if votes[0] == votes[1]:
                    bias = votes[0]
                    agreeing = "2 of 2"
                    agreement_note = "Models agree"
                else:
                    bias = "Mixed / neutral"
                    agreeing = "0 of 2"
                    agreement_note = "Models disagree"
                # BTC/ETH-style traffic-light markers communicate direction and agreement,
                # NOT calibrated probabilities or permission to trade.
                bias_markers = {"Bullish": "🟢", "Bearish": "🔴", "Mixed / neutral": "🟡", "Neutral": "🟡"}
                bias_display = f"{bias_markers.get(bias, '⚪')} {bias}"
                agreement_display = "🟢 High (2/2)" if agreeing == "2 of 2" else "🟡 Low (0/2)"
                st.markdown("#### 🤖 AI Forecast Summary")
                overview = st.columns(4)
                overview[0].metric("Bias", bias_display)
                overview[1].metric("Heuristic confidence", "⚪ Unvalidated")
                overview[2].metric("Model agreement", agreement_display)
                overview[3].metric("Horizon", f"🗓️ {steps} trading days*")
                st.caption(f"{agreement_note}. Last-step model returns vs latest DIS candle: "
                           f"Linear regression {lr_return:+.1f}%; Random forest {rf_return:+.1f}%. "
                           "The ±0.5% neutral voting band is illustrative, not calibrated.")
                with st.expander("📌 AI Forecast Summary (how to read the signals)", expanded=True):
                    st.markdown(f"**Bias: {bias_display}** — Direction indicated by the two demo models. "
                                "Red means bearish, green bullish, yellow mixed/neutral.")
                    st.markdown("**⚪ Confidence: Unvalidated** — We have not measured forecast reliability "
                                "for Disney out of sample. This is not a probability.")
                    st.markdown(f"**Model agreement: {agreement_display}** — Agreement means both "
                                "models vote in the same direction, not that they are likely to be right.")
                if bias == "Mixed / neutral":
                    st.info("🟡 **Model interpretation:** The two demonstration models disagree. "
                            "No directional consensus; this is not a buy or sell indication.")
                else:
                    st.info(f"{bias_markers[bias]} **Model interpretation:** Both demonstration models "
                            f"project a {bias.lower()} move over the selected horizon. "
                            "Agreement alone does not establish forecasting skill.")

                forecast = pd.DataFrame({"Linear Regression": lr_pred,
                                         "Random Forest": rf_pred}, index=future)
                chart = go.Figure()
                history = df["Close"].tail(min(130, len(df)))
                chart.add_trace(go.Scatter(x=history.index, y=history, name="Historical DIS",
                                           mode="lines", line=dict(width=2.7)))
                for name in forecast:
                    chart.add_trace(go.Scatter(x=forecast.index, y=forecast[name], name=name,
                                               mode="lines", line=dict(width=2.3, dash="dash")))
                chart.add_vline(x=history.index[-1].timestamp() * 1000, line_dash="dot",
                                line_color="gray")
                chart.update_layout(height=500, yaxis_title="Price (USD)",
                                    xaxis_title="Trading days (weekends excluded)",
                                    hovermode="x unified", margin=dict(l=45, r=25, t=25, b=70),
                                    legend=dict(orientation="h", y=-0.2, x=0))
                st.plotly_chart(chart, use_container_width=True)
                with st.expander("🔍 Forecast model details & limitations"):
                    st.write("**Linear regression:** Extends a historical linear trend. "
                             "Can project unrealistic extremes over long horizons.")
                    st.write("**Random forest:** Uses the historical time index alone; "
                             "it tends to flatten outside the training range and should not be treated as a "
                             "true forward-looking market model.")
                    st.write("**Confidence:** Unvalidated. No calibrated hit rate, prediction "
                             "interval, out-of-sample score, or market-regime reliability is available.")
                    st.write("**Model agreement:** Only shows whether the two models vote for the "
                             "same direction; it is not the probability of an outcome.")
                st.caption("*U.S. exchange holidays are not excluded from the demonstration dates. "
                           "This panel does not execute orders or record DIS predictions in Supabase.")
        else:
            st.info("Not enough completed daily candles to fit the demonstration models.")
