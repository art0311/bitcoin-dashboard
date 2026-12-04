"""Read-only preview of exactly the Phase 3 BTC/ETH forecasts archived by daily_forecast_job.py.

Development preview; no model fitting, no database writes, no brokerage actions.
Upload to pages/ on the Streamlit development branch only.
"""
from __future__ import annotations

from datetime import datetime, timedelta, timezone
import math

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from forecast_storage import StorageError, _request

st.set_page_config(page_title="Phase 3 — Forecast Alignment Preview", layout="wide")

MODELS = ("Ridge Regression", "Random Forest")
VERSION = "phase3-daily-v1"
HORIZONS = (1, 7, 30, 60)


@st.cache_data(ttl=120, show_spinner=False)
def load_archived(asset: str) -> list[dict]:
    # Server-side asset/version filtering avoids losing recent records when BTC & ETH
    # together exceed the generic history function's 500-row limit.
    if asset not in ("BTC", "ETH"):
        raise ValueError("Unknown asset")
    return _request("GET", st.secrets, query={
        "select": ("id,asset,model,model_version,forecast_date,horizon_days,"
                   "target_date,starting_price,predicted_price,actual_price,evaluated_at"),
        "asset": f"eq.{asset}",
        "model_version": f"eq.{VERSION}",
        "order": "forecast_date.desc,id.desc",
        "limit": "500",
    })


def selected_batch(records: list[dict]) -> tuple[str | None, list[dict]]:
    """Select latest issuance containing both models and all four forecast horizons."""
    groups: dict[str, list[dict]] = {}
    for r in records:
        if r.get("model") not in MODELS or int(r.get("horizon_days", 0)) not in HORIZONS:
            continue
        groups.setdefault(str(r["forecast_date"]), []).append(r)
    for issued in sorted(groups, reverse=True):
        # Keep one record per model/horizon, guarding against duplicated entries.
        rows = {}
        for r in groups[issued]:
            rows.setdefault((r["model"], int(r["horizon_days"])), r)
        if all((m, h) in rows for m in MODELS for h in HORIZONS):
            return issued, list(rows.values())
    return None, []


def signal_at_horizon(rows: list[dict], horizon: int) -> dict:
    by_model = {r["model"]: r for r in rows if int(r["horizon_days"]) == horizon}
    if set(by_model) != set(MODELS):
        raise ValueError("Missing a recorded Phase 3 model forecast")
    prediction_returns = {}
    for model in MODELS:
        r = by_model[model]
        start, future = float(r["starting_price"]), float(r["predicted_price"])
        if not all(math.isfinite(v) and v > 0 for v in (start, future)):
            raise ValueError("Invalid saved forecast price")
        prediction_returns[model] = (future / start - 1) * 100
    positive = sum(v > 0 for v in prediction_returns.values())
    negative = sum(v < 0 for v in prediction_returns.values())
    bias = "Bullish" if positive == 2 else ("Bearish" if negative == 2 else "Mixed")
    return {"bias": bias, "agreement": "2 of 2" if positive == 2 or negative == 2 else "Mixed (1 of 2)",
            "returns": prediction_returns, "by_model": by_model}


st.title("🤖 Phase 3 — Forecast Alignment Preview")
st.caption("Development-only, read-only view of predictions actually saved and evaluated by Phase 3. "
           "No new models are trained and no forecasts or trades are written.")
asset = st.radio("Asset", ["BTC", "ETH"], horizontal=True)

try:
    all_records = load_archived(asset)
except (StorageError, ValueError) as exc:
    st.error(f"Unable to read Phase 3 history: {exc}")
    st.stop()
except Exception:
    st.error("Unexpected forecast history error. Check Streamlit server logs (never expose API secrets).")
    st.stop()

issued, batch = selected_batch(all_records)
if not batch:
    st.warning(f"No complete Ridge + Random Forest forecast batch is available for {asset}.")
    st.stop()

issued_utc = pd.Timestamp(issued).tz_convert("UTC")
age = datetime.now(timezone.utc) - issued_utc.to_pydatetime()
st.info(f"**Source:** Supabase `forecast_predictions` · `{VERSION}` · latest complete issuance: "
        f"{issued_utc.strftime('%Y-%m-%d %H:%M UTC')}")
if age > timedelta(days=2):
    st.warning("Most recent complete prediction batch is older than 48 hours. "
               "These are historical forecasts, not fresh market prices.")

horizon = st.select_slider("Inspect evaluated forecast horizon (UTC daily candles)", options=list(HORIZONS), value=7,
                           format_func=lambda h: f"{h} days")
reading = signal_at_horizon(batch, horizon)
base = reading["by_model"][MODELS[0]]
starting = float(base["starting_price"])
icon = {"Bullish": "🟢", "Bearish": "🔴", "Mixed": "🟡"}[reading["bias"]]

with st.container(border=True):
    st.subheader("📌 AI Forecast Summary")
    a, b, c, d = st.columns(4)
    a.metric("Bias", f"{icon} {reading['bias']}")
    b.metric("Confidence", "Uncalibrated")
    c.metric("Model Agreement", reading["agreement"])
    d.metric("Horizon", f"{horizon} UTC days")
    st.caption("Bias is agreement on the sign of the two saved forecast returns; it is NOT a "
               "probability, trading signal, or verified confidence measure.")

p1, p2 = st.columns(2)
for col, name in zip((p1, p2), MODELS):
    r = reading["by_model"][name]
    col.metric(name, f"${float(r['predicted_price']):,.2f}",
               delta=f"{reading['returns'][name]:+.2f}% vs recorded starting price")

st.subheader("📈 Archived forecasts — actual Phase 3 models")
fig = go.Figure()
fig.add_trace(go.Scatter(x=[issued_utc], y=[starting], mode="markers", name="Recorded starting price",
                         marker={"size": 10, "symbol": "diamond"}))
for model in MODELS:
    pairs = sorted((int(r["horizon_days"]), r) for r in batch if r["model"] == model)
    xs = [issued_utc] + [pd.Timestamp(r["target_date"]).tz_convert("UTC") for _, r in pairs]
    ys = [starting] + [float(r["predicted_price"]) for _, r in pairs]
    fig.add_trace(go.Scatter(x=xs, y=ys, mode="lines+markers", name=model, line={"dash": "dot"}))
fig.update_layout(xaxis_title="Recorded issuance and target boundaries (UTC)",
                  yaxis_title="Forecast price (USD)", height=430,
                  legend={"orientation": "h", "y": -0.2}, margin={"t": 20, "b": 60})
st.plotly_chart(fig, use_container_width=True)
st.caption("Each model produces **four independent horizon predictions**, not a daily forecast path. "
           "Dotted lines only connect the recorded points for readability; intermediate prices "
           "were not predicted by Phase 3. Target times mark candle boundaries, not exchange trade fills.")

st.subheader("Recorded predictions and outcomes")
table = pd.DataFrame([{
    "Model": r["model"], "Horizon (days)": int(r["horizon_days"]),
    "Issue time (UTC)": r["forecast_date"], "Target boundary (UTC)": r["target_date"],
    "Start USD": float(r["starting_price"]), "Predicted USD": float(r["predicted_price"]),
    "Actual USD": float(r["actual_price"]) if r.get("actual_price") is not None else None,
    "Status": "Evaluated" if r.get("actual_price") is not None else "Pending",
} for r in sorted(batch, key=lambda r: (int(r["horizon_days"]), r["model"]))])
st.dataframe(table, use_container_width=True, hide_index=True)
with st.expander("Why this differs from the previous Linear Regression chart"):
    st.markdown("""The old dashboard extrapolated price from a time index and used a different
Random Forest configuration. Phase 3 uses **15 market features**, predicts **daily-candle
returns** at **1, 7, 30, and 60 days**, and saves each forecast before it can be evaluated.
This preview reads those same saved forecasts. It does not simply rename Linear Regression,
and it does not fit a new model from an incomplete candle. The old continuous forecast
line should be removed from the main dashboard only after this read-only view passes testing.""")
