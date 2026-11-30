"""Read-only multi-asset directional history: BTC, ETH, and comparison.

Deployment: pages/Directional_Signal_History.py. No writes or scheduling.
Each asset is retrieved separately to avoid a busy coin crowding another out
of Supabase's default 1000-row result limit.
"""
from __future__ import annotations

import json
from urllib.error import HTTPError, URLError
from urllib.parse import urlencode
from urllib.request import Request, urlopen

import pandas as pd
import streamlit as st

ASSETS = ("BTC", "ETH")
ROW_LIMIT_PER_ASSET = 1000
COLUMN_NAMES = (
    "id,asset,model_version,issued_at,target_at,starting_price,"
    "score_up,score_down,direction,coverage,actual_price,actual_price_at,status,inputs"
)

st.set_page_config(page_title="Directional Signal History", layout="wide")
st.title("🧭 Directional Signal History")
st.caption(
    "Archived BTC and ETH 24-hour rule-based directional readings, saved before outcomes. "
    "Scores are heuristic, not calibrated probabilities."
)


@st.cache_data(ttl=120, show_spinner=False)
def load_history(url: str, key: str, asset: str) -> list[dict]:
    if asset not in ASSETS:
        raise ValueError("Unsupported asset")
    query = urlencode({
        "select": COLUMN_NAMES,
        "asset": f"eq.{asset}",
        "order": "issued_at.desc",
        "limit": str(ROW_LIMIT_PER_ASSET),
    })
    request = Request(
        url.rstrip("/") + "/rest/v1/directional_signal_history?" + query,
        headers={
            "apikey": key,
            "Authorization": "Bearer " + key,
            "Accept": "application/json",
        },
    )
    try:
        with urlopen(request, timeout=20) as response:
            data = json.loads(response.read())
            if not isinstance(data, list):
                raise RuntimeError("Supabase returned an unexpected response")
            return data
    except HTTPError as error:
        raise RuntimeError(f"Supabase returned HTTP {error.code}. Verify table access and secrets.") from None
    except (URLError, TimeoutError):
        raise RuntimeError("Cannot reach Supabase") from None


def prepare_history(records: list[dict]) -> pd.DataFrame:
    df = pd.DataFrame(records)
    if df.empty:
        return df
    for column in ("issued_at", "target_at", "actual_price_at"):
        df[column] = pd.to_datetime(df[column], utc=True, errors="coerce")
    for column in ("score_up", "score_down", "starting_price", "actual_price", "coverage"):
        df[column] = pd.to_numeric(df[column], errors="coerce")

    # A result counts only after it has actually been evaluated.
    completed = df["status"].eq("evaluated") & df["actual_price"].notna() & df["starting_price"].notna()
    df["Actual move"] = None
    df.loc[completed & df["actual_price"].gt(df["starting_price"]), "Actual move"] = "Up"
    df.loc[completed & df["actual_price"].lt(df["starting_price"]), "Actual move"] = "Down"
    df.loc[completed & df["actual_price"].eq(df["starting_price"]), "Actual move"] = "Flat"
    df["Correct"] = None
    eligible = completed & df["direction"].isin(["Bullish lean", "Bearish lean"]) & df["Actual move"].isin(["Up", "Down"])
    correct = ((df["direction"].eq("Bullish lean") & df["Actual move"].eq("Up"))
               | (df["direction"].eq("Bearish lean") & df["Actual move"].eq("Down")))
    df.loc[eligible, "Correct"] = correct[eligible].astype(bool)
    return df.sort_values("issued_at", ascending=False).reset_index(drop=True)


def stats(df: pd.DataFrame) -> dict:
    if df.empty:
        return {"recorded": 0, "evaluated": 0, "pending": 0, "eligible": 0, "accuracy": None}
    valid = df["Correct"].dropna()
    return {
        "recorded": len(df),
        "evaluated": int(df["status"].eq("evaluated").sum()),
        "pending": int(df["status"].eq("pending").sum()),
        "eligible": len(valid),
        "accuracy": float(valid.astype(float).mean()) * 100 if len(valid) else None,
    }


def accuracy_label(value: float | None) -> str:
    return "N/A" if value is None else f"{value:.1f}%"


def recent_score(df: pd.DataFrame, limit: int, name: str) -> pd.DataFrame:
    if df.empty:
        return pd.DataFrame(columns=[name], index=pd.DatetimeIndex([], tz="UTC", name="issued_at"))
    output = df.dropna(subset=["issued_at", "score_up"]).sort_values("issued_at").tail(limit)
    return output.set_index("issued_at")[["score_up"]].rename(columns={"score_up": name})


def records_table(df: pd.DataFrame, show_asset: bool) -> pd.DataFrame:
    columns = {
        "issued_at": "Issued (UTC)",
        "score_up": "Upside score", "score_down": "Downside score",
        "direction": "Direction", "coverage": "Coverage",
        "starting_price": "Price at issue (USD)",
        "target_at": "24h target (UTC)", "actual_price": "Price at target (USD)",
        "Actual move": "Actual move", "Correct": "Correct", "status": "Status",
    }
    if show_asset:
        columns = {"asset": "Asset", **columns}
    if df.empty:
        return pd.DataFrame(columns=list(columns.values()))
    return df[list(columns)].rename(columns=columns)


try:
    db_url = str(st.secrets["SUPABASE_URL"])
    db_key = str(st.secrets["SUPABASE_KEY"])
except KeyError:
    st.error("Streamlit Secrets must contain SUPABASE_URL and SUPABASE_KEY.")
    st.stop()

view_mode = st.radio("View", ["BTC", "ETH", "Compare"], horizontal=True, index=0)
needed = ASSETS if view_mode == "Compare" else (view_mode,)
try:
    history = {asset: prepare_history(load_history(db_url, db_key, asset)) for asset in needed}
except Exception as error:
    st.error(f"History unavailable: {error}")
    st.stop()

st.caption("Recent history: up to 1,000 recordings per asset; metrics reflect loaded records, not necessarily all-time totals. Data refreshes about every 2 minutes.")

if view_mode in ASSETS:
    asset = view_mode
    df = history[asset]
    if df.empty:
        st.info(f"No {asset} directional snapshots recorded yet.")
        st.stop()
    s = stats(df)
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Recorded", s["recorded"])
    c2.metric("Evaluated", s["evaluated"])
    c3.metric("Awaiting outcomes", s["pending"])
    c4.metric("Directional accuracy", accuracy_label(s["accuracy"]))
    st.caption(f"Accuracy uses {s['eligible']} evaluated non-neutral calls. Closely spaced 24-hour predictions overlap and are correlated.")
    st.subheader(f"{asset} upside score over time")
    limit = st.selectbox("Display recent", [48, 168, 336, 720, 1000], index=1,
                         format_func=lambda n: f"Last {n} snapshots")
    st.line_chart(recent_score(df, limit, f"{asset} upside score (0–100)"))
    st.caption("50 is neutral. Higher scores mean a stronger rule-based upside lean, not percentage probability.")
    st.subheader(f"Recorded {asset} signals")
    status = st.selectbox("Status", ["All", "Pending", "Evaluated"])
    filtered = df if status == "All" else df[df["status"].eq(status.lower())]
    table = records_table(filtered, show_asset=False)
    st.dataframe(table, use_container_width=True, hide_index=True)
    st.download_button(
        f"Download {asset} signal history (CSV)",
        table.to_csv(index=False).encode("utf-8"),
        file_name=f"{asset.lower()}_directional_signal_history.csv",
        mime="text/csv",
    )
else:
    st.subheader("BTC vs ETH — directional tracking")
    summary = []
    for asset in ASSETS:
        s = stats(history[asset])
        summary.append({
            "Asset": asset,
            "Recorded (loaded)": s["recorded"],
            "Evaluated": s["evaluated"],
            "Awaiting outcomes": s["pending"],
            "Graded directional calls": s["eligible"],
            "Directional accuracy": accuracy_label(s["accuracy"]),
        })
    st.dataframe(pd.DataFrame(summary), use_container_width=True, hide_index=True)
    st.caption("Accuracy excludes neutral calls and flat-price outcomes. It is not a statistical comparison while sample sizes are small or observations overlap.")
    st.subheader("Upside scores over time")
    limit = st.selectbox("Display recent per asset", [48, 168, 336, 720, 1000], index=1,
                         format_func=lambda n: f"Last {n} snapshots per asset")
    # Long-form data: each asset has its own observation times. Do not outer-join
    # BTC and ETH onto one timestamp index: the missing cells can break sparse
    # ETH line segments when BTC has many more observations.
    chart_parts = []
    for asset in ASSETS:
        points = recent_score(history[asset], limit, asset)
        if not points.empty:
            points = points.reset_index().rename(columns={asset: "score_up"})
            points["asset"] = asset
            chart_parts.append(points)
    if not chart_parts:
        st.info("No BTC or ETH scores available for comparison yet.")
    else:
        combined = pd.concat(chart_parts, ignore_index=True).sort_values("issued_at")
        st.line_chart(combined, x="issued_at", y="score_up", color="asset")
    st.caption("Scores are plotted at each asset's actual issuance time; BTC and ETH captures are offset by five minutes.")
    st.subheader("Recorded signals — both assets")
    status = st.selectbox("Status", ["All", "Pending", "Evaluated"])
    all_records = pd.concat([history[a] for a in ASSETS], ignore_index=True)
    if not all_records.empty:
        all_records = all_records.sort_values("issued_at", ascending=False)
        if status != "All":
            all_records = all_records[all_records["status"].eq(status.lower())]
    table = records_table(all_records, show_asset=True)
    st.dataframe(table, use_container_width=True, hide_index=True)
    st.download_button(
        "Download BTC + ETH signal history (CSV)",
        table.to_csv(index=False).encode("utf-8"),
        file_name="btc_eth_directional_signal_history.csv",
        mime="text/csv",
    )

with st.expander("What this experiment measures"):
    st.markdown(
        "BTC and ETH are scored separately using price momentum, modeled liquidation "
        "concentrations, funding, long/short positioning, and ETF flows when fresh. "
        "A 24-hour outcome is evaluated against **the same asset's** price candle near its "
        "target time. Scores are heuristic, **not calibrated probabilities**. "
        "Non-neutral directional accuracy excludes flat outcomes. Overlapping "
        "predictions are not independent, and a strong result from a small sample "
        "does not establish a trading edge."
    )
