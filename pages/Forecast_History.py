"""Read-only BTC/ETH forecast history and model performance.

Writes are exclusively performed by trusted GitHub Actions jobs. Supabase
credentials stay in Streamlit Secrets. No model training occurs on this page.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
import streamlit as st
from forecast_storage import StorageError, list_forecasts

st.set_page_config(page_title="AI Forecast History", layout="wide")
st.title("📚 AI Forecast History")
st.caption("Recorded live predictions and their subsequent outcomes. Dates use UTC; models are experimental, not validated trading signals.")

PAGE_SIZE = 500
MAX_ROWS = 20000
MODEL_ORDER = {
    "Ridge Regression": 0,
    "Random Forest": 1,
    "7-day momentum benchmark": 2,
    "No-change baseline": 3,
}
PROMPT_HOURS = 6.0  # Operational prompt/delayed boundary after the origin UTC close
SORT_OPTIONS = [
    "Newest issue date (BTC → ETH, 1d → 60d)",
    "Oldest issue date",
    "Forecast horizon (1d → 60d)",
    "Target date (soonest first)",
    "Highest prediction error (evaluated first)",
]

@st.cache_data(ttl=300, show_spinner=False)
def load_history() -> tuple[list[dict], bool]:
    records = []
    for offset in range(0, MAX_ROWS, PAGE_SIZE):
        batch = list_forecasts(st.secrets, limit=PAGE_SIZE, offset=offset)
        records.extend(batch)
        if len(batch) < PAGE_SIZE:
            return records, False
    # An entire additional page might exist. Don't claim completeness at cap.
    return records, True


def to_dataframe(records: list[dict]) -> pd.DataFrame:
    df = pd.DataFrame.from_records(records)
    for c in ("forecast_date", "target_date", "evaluated_at"):
        df[c] = pd.to_datetime(df[c], utc=True, errors="coerce")
    for c in ("starting_price", "predicted_price", "actual_price", "horizon_days"):
        df[c] = pd.to_numeric(df[c], errors="coerce")
    df["status"] = df["actual_price"].notna().map({True: "Evaluated", False: "Pending"})
    prices = df[["starting_price", "predicted_price", "actual_price"]]
    valid = (prices.gt(0) & np.isfinite(prices)).all(axis=1)
    df["valid_prices"] = valid
    df["model_version"] = df["model_version"].fillna("(missing version)").astype(str)
    df["actual_move_pct"] = (df["actual_price"] / df["starting_price"] - 1) * 100
    df["predicted_move_pct"] = (df["predicted_price"] / df["starting_price"] - 1) * 100
    df["price_error_pct"] = ((df["predicted_price"] - df["actual_price"]).abs() / df["actual_price"]) * 100
    df.loc[~valid, "price_error_pct"] = float("nan")
    df["return_error_pp"] = (df["predicted_move_pct"] - df["actual_move_pct"]).abs()
    df.loc[~valid, "return_error_pp"] = np.nan
    df["direction_correct"] = pd.NA
    directional = valid & df["model"].ne("No-change baseline")
    df.loc[directional, "direction_correct"] = (
        np.sign(df.loc[directional, "predicted_move_pct"])
        == np.sign(df.loc[directional, "actual_move_pct"])
    ).astype(bool)
    df["model_rank"] = df["model"].map(MODEL_ORDER).fillna(99).astype(int)
    df["asset_rank"] = df["asset"].map({"BTC": 0, "ETH": 1}).fillna(99).astype(int)
    df["issue_day"] = df["forecast_date"].dt.floor("D")
    # Target is the UTC END of the h-th candle after the last completed close.
    origin_close = df["target_date"] - pd.to_timedelta(df["horizon_days"], unit="D")
    df["issue_delay_hours"] = (df["forecast_date"] - origin_close).dt.total_seconds() / 3600
    df["lead_hours"] = (df["target_date"] - df["forecast_date"]).dt.total_seconds() / 3600
    # A forecast is valid only when issued after its origin candle closed and
    # strictly before the target close. This is a timing check, not a guarantee
    # the forecast used uncontaminated data or accurate market snapshots.
    coherent = (df["forecast_date"].notna() & df["target_date"].notna()
        & df["horizon_days"].isin([1, 7, 30, 60])
        & df["lead_hours"].gt(0) & df["issue_delay_hours"].ge(0)
        & df["target_date"].eq(df["target_date"].dt.floor("D")))
    df["timing_valid"] = coherent
    df["timing_prompt"] = coherent & df["issue_delay_hours"].le(PROMPT_HOURS)
    df["timing_delayed"] = coherent & df["issue_delay_hours"].gt(PROMPT_HOURS)
    df["timing"] = "Invalid"
    df.loc[df["timing_prompt"], "timing"] = "Valid-OnTime"
    df.loc[df["timing_delayed"], "timing"] = "Valid — Delayed"
    return df


def sort_forecasts(df: pd.DataFrame, choice: str) -> pd.DataFrame:
    # Using daily UTC grouping means different models issued seconds apart stay together.
    if choice == SORT_OPTIONS[1]:
        keys, asc = ["issue_day", "asset_rank", "horizon_days", "model_rank", "forecast_date"], [True, True, True, True, True]
    elif choice == SORT_OPTIONS[2]:
        keys, asc = ["horizon_days", "issue_day", "asset_rank", "model_rank"], [True, False, True, True]
    elif choice == SORT_OPTIONS[3]:
        keys, asc = ["target_date", "asset_rank", "horizon_days", "model_rank"], [True, True, True, True]
    elif choice == SORT_OPTIONS[4]:
        # NaNs (pending forecasts) are always last, not treated as zero error.
        keys, asc = ["price_error_pct", "issue_day", "asset_rank", "model_rank"], [False, False, True, True]
    else:
        keys, asc = ["issue_day", "asset_rank", "horizon_days", "model_rank", "forecast_date"], [False, True, True, True, False]
    return df.sort_values(keys, ascending=asc, na_position="last", kind="stable")


BASELINE = "No-change baseline"
BATCH_KEYS = ["asset", "model_version", "horizon_days", "forecast_date", "target_date"]
GROUP_KEYS = ["asset", "model_version", "horizon_days", "model"]


def performance_table(comparable: pd.DataFrame) -> pd.DataFrame:
    """Score valid records; skill uses only unambiguous, exactly matched pairs."""
    data = comparable.loc[comparable["valid_prices"] & comparable["timing_valid"]].copy()
    # Never multiply matches or arbitrarily choose a duplicate record.
    unique = data.loc[~data.duplicated(BATCH_KEYS + ["model"], keep=False)].copy()
    base = unique.loc[(unique["model"] == BASELINE)
                      & unique["predicted_price"].eq(unique["starting_price"]),
                      BATCH_KEYS + ["starting_price", "actual_price", "price_error_pct"]]
    base = base.rename(columns={"starting_price": "base_start", "actual_price": "base_actual",
                                "price_error_pct": "base_error"})
    pairs = unique.merge(base, on=BATCH_KEYS, how="left", validate="many_to_one")
    matched = (pairs["starting_price"].eq(pairs["base_start"])
               & pairs["actual_price"].eq(pairs["base_actual"])
               & pairs["base_error"].notna()
               & pairs["model_version"].ne("(missing version)"))
    pairs = pairs.loc[matched]
    rows = []
    for key, group in unique.groupby(GROUP_KEYS, sort=False):
        pair = pairs
        for col, val in zip(GROUP_KEYS, key):
            pair = pair.loc[pair[col].eq(val)]
        n = len(group)
        direction = group["direction_correct"].dropna()
        model_error = pair["price_error_pct"].mean()
        base_error = pair["base_error"].mean()
        skill = 100 * (1 - model_error / base_error) if base_error > 0 else np.nan
        rows.append(dict(zip(GROUP_KEYS, key)) | {
            "Evaluated forecasts": n,
            "Mean price error (%)": group["price_error_pct"].mean(),
            "Mean return error (pp)": group["return_error_pp"].mean(),
            "Matched baseline tests": len(pair),
            "Matched model error (%)": model_error,
            "Matched baseline error (%)": base_error,
            "Error vs baseline (pp)": model_error - base_error,
            "Model Skill (%)": skill,
            "Direction correct (%)": direction.astype(float).mean() * 100 if len(direction) else np.nan,
            "Sample": "🔴 Insufficient" if n < 30 else "🟡 Preliminary" if n < 60 else "🟢 Larger sample",
        })
    result = pd.DataFrame(rows)
    if not result.empty:
        result["rank"] = result["model"].map(MODEL_ORDER).fillna(99)
        result = result.sort_values(["asset", "model_version", "horizon_days", "rank"]).drop(columns="rank")
    return result


def color_skill(value):
    if pd.isna(value) or abs(value) < 1e-9:
        return ""
    return "color: #138a36; font-weight: bold" if value > 0 else "color: #d94841; font-weight: bold"


def color_error(value):
    return color_skill(-value)

try:
    records, capped = load_history()
except StorageError:
    st.error("Couldn't retrieve forecasts from Supabase. Check app configuration and retry.")
    st.stop()
except Exception:
    st.error("Forecast history temporarily unavailable. Check Streamlit app logs.")
    st.stop()

if not records:
    st.info("No saved forecasts yet. The scheduled job will add them here.")
    st.stop()

frame = to_dataframe(records)
if capped:
    st.warning(f"Showing at most {MAX_ROWS:,} recent records; counts and performance may exclude older forecasts.")

st.subheader("Choose what to inspect")
c1, c2, c3, c4, c5 = st.columns(5)
with c1:
    asset = st.selectbox("Asset", ["All", "BTC", "ETH"])
with c2:
    horizon = st.selectbox("Forecast horizon (days)", ["All", "1", "7", "30", "60"])
with c3:
    status = st.selectbox("Forecast status", ["All", "Pending", "Evaluated"])
with c4:
    timing_filter = st.selectbox("Timing classification", ["All", "Valid (all)", "Valid-OnTime", "Valid — Delayed", "Invalid"])
with c5:
    version_options = sorted(frame["model_version"].unique(), reverse=True)
    version = st.selectbox("Model version", ["All"] + version_options)
filtered = frame.copy()
if version != "All":
    filtered = filtered.loc[filtered["model_version"] == version]
if asset != "All":
    filtered = filtered.loc[filtered["asset"] == asset]
if horizon != "All":
    filtered = filtered.loc[filtered["horizon_days"] == int(horizon)]
if status != "All":
    filtered = filtered.loc[filtered["status"] == status]
if timing_filter == "Valid (all)":
    filtered = filtered.loc[filtered["timing_valid"]]
elif timing_filter != "All":
    filtered = filtered.loc[filtered["timing"] == timing_filter]

completed = filtered.loc[filtered["actual_price"].notna()].copy()
eligible = completed.loc[completed["timing_valid"] & completed["valid_prices"]].copy()
duplicate_mask = eligible.duplicated(BATCH_KEYS + ["model"], keep=False)
valid_completed = eligible.loc[~duplicate_mask].copy()
if duplicate_mask.any():
    st.warning(f"{int(duplicate_mask.sum())} ambiguous duplicate records excluded from performance; history remains unchanged.")
if (~completed["valid_prices"]).any():
    st.warning("Evaluated records with missing, non-finite or non-positive prices are excluded from performance.")
prompt_completed = valid_completed.loc[valid_completed["timing_prompt"]].copy()
delayed_completed = valid_completed.loc[valid_completed["timing_delayed"]].copy()
scored_all = valid_completed.loc[valid_completed["direction_correct"].notna()]
m1, m2, m3, m4 = st.columns(4)
m1.metric("Stored forecasts", f"{len(filtered):,}")
m2.metric("Awaiting outcomes", f"{int(filtered['actual_price'].isna().sum()):,}")
m3.metric("Evaluated", f"{len(completed):,}")
m4.metric("Correct direction (valid evaluated)", "Not available" if scored_all.empty or version == "All" and scored_all["model_version"].nunique() > 1 else f"{scored_all['direction_correct'].astype(float).mean()*100:.1f}%")
if version == "All" and scored_all["model_version"].nunique() > 1:
    st.caption("Select one model version for the headline directional accuracy; the performance table separates versions.")
invalid_count = int((~completed["timing_valid"]).sum())
delayed_count = len(delayed_completed)
if invalid_count:
    st.error(f"{invalid_count} evaluated forecast(s) have INVALID timing and are excluded from performance statistics. They remain in the history table for review.")
if delayed_count:
    st.info(f"{delayed_count} evaluated forecast(s) are Valid — Delayed. These count in the default performance statistics, but you can compare them separately from on-time forecasts.")
st.caption("All times are UTC. A valid forecast is issued after its originating completed daily candle closes and before its target close. Valid-OnTime: issued within 6 hours of the origin close; Valid — Delayed: issued more than 6 hours after origin close but before target close. Invalid: issued before origin close, at/after target close, or with inconsistent/missing timing. The six-hour cutoff is an operational label, not a claim about forecast accuracy. Related model outcomes are not independent tests.")

st.subheader("Recorded forecasts")
sort_by = st.selectbox("Sort by", SORT_OPTIONS, index=0)
if filtered.empty:
    st.info("No records match these filters.")
else:
    display = sort_forecasts(filtered, sort_by).copy()
    display["Issued (UTC)"] = display["forecast_date"].dt.strftime("%Y-%m-%d %H:%M")
    display["Target (UTC)"] = display["target_date"].dt.strftime("%Y-%m-%d")
    display["Horizon"] = display["horizon_days"].map(lambda v: f"{int(v)}d" if pd.notna(v) else "—")
    display["Lead (hours)"] = display["lead_hours"]
    display = display.rename(columns={
        "asset": "Asset", "model": "Model", "model_version": "Version",
        "starting_price": "Starting price", "predicted_price": "Predicted price",
        "actual_price": "Actual price", "price_error_pct": "Price error (%)", "return_error_pp": "Return error (pp)", "status": "Status",
    })
    display = display.rename(columns={"timing": "Timing"})
    cols = ["Issued (UTC)", "Asset", "Horizon", "Model", "Starting price", "Predicted price", "Target (UTC)", "Actual price", "Price error (%)", "Return error (pp)", "Status", "Lead (hours)", "Timing", "Version"]
    st.dataframe(display[cols], hide_index=True, use_container_width=True,
        column_config={
            "Starting price": st.column_config.NumberColumn(format="$%.2f"),
            "Predicted price": st.column_config.NumberColumn(format="$%.2f"),
            "Actual price": st.column_config.NumberColumn(format="$%.2f"),
            "Price error (%)": st.column_config.NumberColumn(format="%.2f%%"),
            "Return error (pp)": st.column_config.NumberColumn(format="%.2f"),
            "Lead (hours)": st.column_config.NumberColumn(format="%.1f"),
        })
    st.download_button("Download filtered history (CSV)",
        data=display[cols].to_csv(index=False).encode("utf-8"),
        file_name="forecast_history.csv", mime="text/csv",
        help="Optional export; automated history does not need manual downloads.")

st.subheader("Performance by model")
performance_scope = st.radio(
    "Include forecasts",
    ["All valid (on-time + delayed)", "OnTime only", "Delayed only"],
    horizontal=True,
    help="All valid includes on-time and delayed forecasts issued before their target close. Invalid timing is always excluded from performance, but remains visible in Recorded forecasts.",
)
comparable = {
    "All valid (on-time + delayed)": valid_completed,
    "OnTime only": prompt_completed,
    "Delayed only": delayed_completed,
}[performance_scope]
if comparable.empty:
    if completed.empty:
        st.info("No evaluated forecasts match the selected filters yet.")
    else:
        st.info("No evaluated forecasts match this timing category. Choose All valid to see both on-time and delayed results.")
else:
    if performance_scope == "All valid (on-time + delayed)" and delayed_count:
        st.caption(f"Includes {delayed_count} valid delayed forecast(s). Delayed does not mean incorrect, but the lead time was shorter than an on-time forecast's.")
    stats = performance_table(comparable).rename(columns={"asset": "Asset", "model_version": "Version",
        "horizon_days": "Days", "model": "Model"})
    if not stats.empty:
        columns = ["Asset", "Days", "Model", "Version", "Evaluated forecasts", "Mean price error (%)",
                   "Mean return error (pp)", "Matched baseline tests", "Matched model error (%)",
                   "Matched baseline error (%)", "Error vs baseline (pp)", "Model Skill (%)",
                   "Direction correct (%)", "Sample"]
        styled = (stats[columns].style.map(color_skill, subset=["Model Skill (%)"])
                  .map(color_error, subset=["Error vs baseline (pp)"]))
        formats = {col: st.column_config.NumberColumn(format="%.2f%%") for col in
                   ["Mean price error (%)", "Matched model error (%)", "Matched baseline error (%)", "Model Skill (%)", "Direction correct (%)"]}
        formats.update({col: st.column_config.NumberColumn(format="%.2f") for col in
                        ["Mean return error (pp)", "Error vs baseline (pp)"]})
        st.dataframe(styled, hide_index=True, use_container_width=True, column_config=formats)
        if (stats["Evaluated forecasts"] < 30).any():
            st.warning("Some model/horizon groups have fewer than 30 evaluated forecasts. Interpret results cautiously.")
        if (stats["Matched baseline tests"] < stats["Evaluated forecasts"]).any():
            st.warning("Some records lack an exact, unambiguous baseline match. They remain in absolute-error statistics but not Model Skill.")
        if (stats["Matched baseline tests"] < 30).any():
            st.caption("Model Skill based on fewer than 30 matched tests is particularly uncertain.")
        st.caption("Model Skill = 100 × (1 − matched model mean price error / matched no-change mean price error). "
                   "Positive skill is better; negative error vs baseline is better. Skill is unavailable when no matched baseline exists or its mean error is zero.")
        st.caption("Matches require the same asset, version, horizon, exact issuance timestamp, target boundary, starting price and actual price. "
                   "Absolute errors and directional accuracy use all eligible unique records, not just matched pairs. Flat movements are scored by sign, as in backtesting; no-change has no directional score.")
        st.caption("Sample labels: fewer than 30 insufficient, 30–59 preliminary, 60+ larger sample. These are descriptive thresholds, not confidence levels. "
                   "Daily forecasts with overlapping horizons and related model outcomes are not independent observations.")
    st.caption(f"Scope: {performance_scope}. Compare models for the same asset, horizon and version. No historical results establish future accuracy.")
st.divider()
st.caption("Read-only: GitHub Actions writes forecast outcomes; this page never modifies the database. Historical performance does not guarantee future accuracy.")
