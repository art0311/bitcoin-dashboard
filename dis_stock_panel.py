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


def _dis_overview_cards(last, pct, support, resistance, regime, strength):
    """Presentation labels use the same score bands as the BTC/ETH dashboard."""
    regime_tone = {"Bull": "green", "Bear": "red", "Range / Transition": "amber"}.get(regime, "neutral")
    if strength is None:
        strength_label, strength_tone = "Insufficient indicator data", "neutral"
    elif strength >= 80:
        strength_label, strength_tone = "Strong Bullish", "green"
    elif strength >= 60:
        strength_label, strength_tone = "Bullish", "green"
    elif strength >= 40:
        strength_label, strength_tone = "Neutral", "amber"
    elif strength >= 20:
        strength_label, strength_tone = "Bearish", "red"
    else:
        strength_label, strength_tone = "Strong Bearish", "red"

    def level(title, value, tone):
        if value is None or not np.isfinite(value):
            return title, "Not established", "No detected level", "neutral", None
        return title, f"${value:,.2f}", f"{(value/last-1)*100:+.2f}% vs price", tone, None

    return [
        ("DIS Price", f"${last:,.2f}", f"{pct:+.2f}% vs previous bar", "blue", None),
        ("Market regime", regime, "Stock-specific trend", regime_tone, None),
        ("Market strength", f"{strength}/100" if strength is not None else "Unavailable",
         strength_label, strength_tone, strength),
        level("Nearest support", support, "green"),
        level("Nearest resistance", resistance, "red"),
    ]


def _dis_source_caption(index, period):
    when = pd.Timestamp(index[-1])
    if period in ("1d", "7d"):
        interval = "5-minute" if period == "1d" else "15-minute"
        stamp = (when.tz_convert("America/New_York").strftime("%Y-%m-%d %H:%M ET")
                 if when.tzinfo is not None else when.strftime("%Y-%m-%d %H:%M") + " (source time)")
        return f"NYSE: DIS · Yahoo Finance · {period} range · {interval} bars · last bar {stamp} · may be delayed or in progress"
    return f"NYSE: DIS · Yahoo Finance · {period} range · daily bars · latest session {when:%Y-%m-%d} · may be delayed or in progress"


def _dis_demo_card(col, title, value, accent, lines):
    from html import escape
    notes = []
    for text, tone in lines:
        color = {"up": "#159c59", "down": "#dc3447"}.get(tone)
        style = f'color:{color};font-weight:650;' if color else ""
        notes.append(f'<div style="font-size:.82rem;line-height:1.35;{style}">{escape(text)}</div>')
    col.markdown(
        f'<div style="border:1px solid rgba(128,128,128,.24);border-left:5px solid {accent};'
        f'border-radius:12px;background:linear-gradient(125deg,{accent}14,transparent 90%);'
        'padding:13px 15px;min-height:124px;box-sizing:border-box;display:flex;flex-direction:column;gap:6px">'
        f'<div style="font-size:.76rem;color:{accent};font-weight:750;text-transform:uppercase">{escape(title)}</div>'
        f'<div style="font-size:clamp(1.2rem,1.7vw,1.85rem);font-weight:750;line-height:1.15;overflow-wrap:anywhere">{escape(value)}</div>'
        + "".join(notes) + "</div>", unsafe_allow_html=True)


def _render_dis_cards(cards):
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


def render_dis_stock_dashboard(period: str, predict_steps: int,
                               show_indicators: list[str], show_panels: list[str]) -> None:
    st.title("Disney Market Dashboard")
    data = _get_dis(period)
    if data.empty or len(data) < 2:
        st.warning("Disney price history is temporarily unavailable for this timeframe. Try 1mo or 1y.")
        return
    # Compute on warm-up history before cropping the selected display period.
    full = _indicators(data)
    df = _visible_period(full, period)
    if len(df) < 2:
        st.warning("Not enough Disney price bars in the selected display range. Try a longer range.")
        return
    last, previous = float(df["Close"].iloc[-1]), float(df["Close"].iloc[-2])
    if not np.isfinite(last) or last <= 0:
        st.warning("Latest Disney price is unavailable.")
        return
    pct = (last / previous - 1) * 100 if previous else 0.0
    st.caption(_dis_source_caption(df.index, period))
    support, resistance = _stock_levels(full)
    regime, _ = _stock_regime(full)
    strength = _stock_strength(full)
    sma_long = full["SMA_long"].iloc[-1]
    distance = (last / float(sma_long) - 1) * 100 if pd.notna(sma_long) and sma_long else None
    _render_dis_cards(_dis_overview_cards(last, pct, support, resistance, regime, strength))
    st.caption("Stock-specific indicators use warm-up history. Strength is a rule-based score, not a probability; support/resistance are historical levels.")

    st.subheader("📈 Price & Indicators")
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=df.index, y=df["Close"], name="DIS price", mode="lines",
                             line=dict(color="#0068c9", width=2.5), hovertemplate="$%{y:,.2f}"))
    overlays = [("SMA Short", "SMA_short", "#83c9ff"), ("SMA Medium", "SMA_medium", "#ff2b2b"),
                ("SMA Long", "SMA_long", "#ffabab"), ("VWAP", "VWAP", "#29b09d")]
    for option, col, color in overlays:
        if option in show_indicators:
            fig.add_trace(go.Scatter(x=df.index, y=df[col], name=option, mode="lines",
                                     line=dict(color=color, width=2), hovertemplate="$%{y:,.2f}"))
    if "Bollinger Bands" in show_indicators:
        for column, title, color in [("BB_upper", "BB Upper", "#83efb4"),
                                     ("BB_lower", "BB Lower", "#ff8700")]:
            fig.add_trace(go.Scatter(x=df.index, y=df[column], name=title,
                                     mode="lines", line=dict(dash="dot", color=color),
                                     hovertemplate="$%{y:,.2f}"))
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
    fig.update_xaxes(showline=False, mirror=False, showspikes=True,
                     spikemode="across", spikesnap="cursor", spikedash="dot",
                     spikethickness=1, spikecolor="#888888")
    fig.update_yaxes(showline=False, mirror=False, tickprefix="$", tickformat=",.2f")
    st.plotly_chart(fig, use_container_width=True,
                    config={"displayModeBar": True, "displaylogo": False, "scrollZoom": True})

    if "AI Forecast" in show_panels:
        st.subheader("DIS Price Forecast — Experimental")
        st.caption("Linear regression and random forest demonstrations fit on page load. "
                   "Not validated for DIS or a calibrated probability, price recommendation or trading signal.")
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
                bias_color = {"Bullish": "#159c59", "Bearish": "#dc3447",
                              "Mixed / neutral": "#bd8407", "Neutral": "#bd8407"}[bias]
                overview = st.columns(3)
                _dis_demo_card(overview[0], f"{steps} weekday forecast bias", bias, bias_color,
                               [(f"{agreement_note} ({agreeing})", ""), ("Unvalidated confidence", "")])
                for col, model, prediction, move, color in (
                    (overview[1], "Linear Regression", lr_pred[-1], lr_return, "#0d9488"),
                    (overview[2], "Random Forest", rf_pred[-1], rf_return, "#8b5cf6"),
                ):
                    _dis_demo_card(col, model, f"${float(prediction):,.2f}", color,
                                   [(f"{move:+.2f}% vs latest candle", "up" if move > 0 else "down" if move < 0 else ""),
                                    (f"Approx. target weekday: {future[-1]:%Y-%m-%d}", "")])
                st.caption("Votes use the existing ±0.5% illustrative neutral band; model agreement is not accuracy. "
                           "Weekday targets exclude weekends but not exchange holidays.")

                forecast = pd.DataFrame({"Linear Regression": lr_pred,
                                         "Random Forest": rf_pred}, index=future)
                chart = go.Figure()
                history = df["Close"].tail(min(130, len(df)))
                chart.add_trace(go.Scatter(x=history.index, y=history, name="Historical DIS",
                                           mode="lines", line=dict(color="#2563eb", width=2.7),
                                           hovertemplate="$%{y:,.2f}"))
                model_colors = {"Linear Regression": "#0d9488", "Random Forest": "#8b5cf6"}
                for name in forecast:
                    chart.add_trace(go.Scatter(x=forecast.index, y=forecast[name], name=name,
                                               mode="lines", line=dict(color=model_colors[name], width=2.7, dash="dash"),
                                               hovertemplate="$%{y:,.2f}"))
                chart.add_vline(x=history.index[-1].timestamp() * 1000, line_dash="dot",
                                line_color="gray")
                chart.update_layout(height=440, yaxis_title="Price (USD)",
                                    xaxis_title="Projected weekdays (exchange holidays not excluded)",
                                    hovermode="x unified", margin=dict(l=45, r=25, t=25, b=70),
                                    legend=dict(orientation="h", y=-0.2, x=0))
                chart.update_xaxes(showspikes=True, spikemode="across", spikesnap="cursor", spikedash="dot")
                chart.update_yaxes(tickprefix="$", tickformat=",.2f", automargin=True)
                st.plotly_chart(chart, use_container_width=True,
                                config={"displayModeBar": True, "displaylogo": False, "scrollZoom": True})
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
                st.caption("Demonstration only · no DIS forecast records or automated orders.")
        else:
            st.info("Not enough completed daily candles to fit the demonstration models.")

    st.caption("Read-only stock analysis; no DIS Supabase forecasts or automated orders.")
    st.divider()
    show_technical_details = st.checkbox(
        "Technical charts & moving averages",
        value=False,
        key="dis_show_technical_details",
        help="Show moving averages and the Volume/RSI/OBV/MACD panels selected in the sidebar.",
    )
    if show_technical_details:
        with st.expander("Moving-average details", expanded=False):
            ma_cols = st.columns(4)
            for col, label, name in zip(ma_cols[:3],
                                         ("SMA Short", "SMA Medium", "SMA Long"),
                                         ("SMA_short", "SMA_medium", "SMA_long")):
                val = full[name].iloc[-1]
                col.metric(label, f"${val:,.2f}" if pd.notna(val) and np.isfinite(val) else "N/A")
            ma_cols[3].metric("Dist vs SMA Long", f"{distance:+.1f}%" if distance is not None else "N/A")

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
