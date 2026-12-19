"""Phase 9L Step 7 — read-only, actual prospective adaptive issuance history.

Reads the append-only `macro_adaptive_forecast_issuances` ledger. This module
does not save, revise, backfill, or resolve any forecast.
"""
from __future__ import annotations

import json
from urllib.error import HTTPError, URLError
from urllib.parse import urlencode
from urllib.request import Request, urlopen

import pandas as pd
import streamlit as st

MODEL = "macro_milestone_conditional_v1"
TABLE = "macro_adaptive_forecast_issuances"
SELECT = ("id,candidate_key,model_kind,asset,cycle,stage,predecessor_stage,"
          "predecessor_candle_utc,asof_candle_utc,issued_at_utc,"
          "original_midpoint_utc,earliest_utc,middle_utc,latest_utc,"
          "historical_pairs,supersedes_id")


@st.cache_data(ttl=300, show_spinner=False)
def read_issuances(base_url: str, read_key: str):
    """Read-only GET with server-side Supabase credentials; complete ordered history."""
    if not base_url.startswith("https://") or not read_key:
        raise ValueError("Missing secure Supabase read configuration.")
    rows = []
    size = 200
    for offset in range(0, 2000, size):
        query = urlencode({
            "select": SELECT, "model_kind": f"eq.{MODEL}",
            "asset": "eq.BTC", "cycle": "eq.2026",
            "order": "issued_at_utc.asc,id.asc",
            "limit": str(size), "offset": str(offset),
        })
        url = f"{base_url.rstrip('/')}/rest/v1/{TABLE}?{query}"
        req = Request(url, headers={
            "apikey": read_key,
            "Authorization": f"Bearer {read_key}",
            "Accept": "application/json",
        }, method="GET")
        try:
            with urlopen(req, timeout=15) as resp:
                batch = json.load(resp)
        except (HTTPError, URLError, TimeoutError) as exc:
            raise RuntimeError("Adaptive ledger read failed; check SELECT grants and DEV secrets.") from exc
        if not isinstance(batch, list):
            raise ValueError("Unexpected response from adaptive ledger.")
        rows.extend(batch)
        if len(batch) < size:
            return rows
    raise ValueError("Adaptive ledger exceeds the 2,000-row display limit.")


def _day(value):
    if value is None or pd.isna(value):
        return None
    return pd.Timestamp(value).date()


def summarize_issuances(records, observed, last):
    """Display-only evaluation, using current known signals and never altering saved rows.

    A milestone on the same UTC calendar day as issuance is not automatically
    counted as a prospective hit: without intraday signal timestamps, it may
    have happened before issuance.
    """
    columns = ["Stage", "Version", "Issued at (UTC)", "Source candle",
               "Forecast window", "Midpoint", "Original midpoint",
               "Actual observed signal", "Midpoint error (days)",
               "Window hit", "Status", "Record ID", "Supersedes ID"]
    if not records:
        return pd.DataFrame(columns=columns)
    df = pd.DataFrame(records)
    needed = set(SELECT.split(","))
    if not needed.issubset(df.columns):
        raise ValueError("Saved issuance is missing required ledger fields.")
    if df["candidate_key"].duplicated().any() or df["id"].duplicated().any():
        raise ValueError("Duplicate saved candidate keys or IDs; refusing summary.")
    df["issued_at_utc"] = pd.to_datetime(df["issued_at_utc"], utc=True, errors="raise")
    df = df.sort_values(["issued_at_utc", "id"])
    if not df["stage"].isin(["Recovery buy", "Exit watch"]).all():
        raise ValueError("Unknown saved forecast stage.")
    last_day = _day(last)
    rows = []
    for stage, group in df.groupby("stage", sort=False):
        for number, (_, rec) in enumerate(group.iterrows(), start=1):
            lo, mid, hi = (_day(rec[k]) for k in
                           ("earliest_utc", "middle_utc", "latest_utc"))
            orig = _day(rec["original_midpoint_utc"])
            issued = rec["issued_at_utc"]
            source = _day(rec["asof_candle_utc"])
            if not (lo and mid and hi and lo <= mid <= hi):
                raise ValueError("Invalid saved forecast date range.")
            if source is not None and source > issued.date():
                raise ValueError("An issuance predates its source candle.")
            actual = _day(observed.get(stage))
            if actual is not None and last_day is not None and actual > last_day:
                actual = None
            # The target must be observed after the issuance date for prospective scoring.
            is_forward = actual is not None and actual > issued.date()
            if is_forward:
                status = "Observed — prospective timing scored"
                error = (mid - actual).days
                hit = "Yes" if lo <= actual <= hi else "No"
            elif actual is not None:
                status = "Target observed on/before issuance — unscored"
                error, hit = None, "Not scored"
            elif last_day is not None and last_day > hi:
                status = "Window elapsed — no confirmed signal"
                error, hit = None, "Pending outcome"
            elif last_day is not None and last_day >= lo:
                status = "Inside forecast window — signal pending"
                error, hit = None, "Pending outcome"
            else:
                status = "Forecast window ahead — signal pending"
                error, hit = None, "Pending outcome"
            rows.append({
                "Stage": stage,
                "Version": number,
                "Issued at (UTC)": issued.strftime("%Y-%m-%d %H:%M:%S UTC"),
                "Source candle": source.isoformat() if source else "N/A",
                "Forecast window": f"{lo:%b %d, %Y} – {hi:%b %d, %Y}",
                "Midpoint": mid.isoformat(),
                "Original midpoint": orig.isoformat() if orig else "N/A",
                "Actual observed signal": actual.isoformat() if actual else "Not confirmed",
                "Midpoint error (days)": error,
                "Window hit": hit,
                "Status": status,
                "Record ID": int(rec["id"]),
                "Supersedes ID": (int(rec["supersedes_id"])
                                  if pd.notna(rec["supersedes_id"]) else None),
            })
    return pd.DataFrame(rows, columns=columns)


def render_adaptive_ledger(observed, last, fresh, credentials):
    """Render only actual saved issuances, never inferred/reconstructed history."""
    st.markdown("### Saved adaptive forecasts — prospective ledger · Step 7")
    st.caption("Read-only Supabase history. Saved forecasts retain their original issued-at "
               "timestamp and window. New versions appear separately, never replacing older ones.")
    if credentials is None:
        st.info("Adaptive issuance history is not connected in this DEV app. "
                "Use the existing server-side MACRO_SUPABASE_URL (or SUPABASE_URL) "
                "and MACRO_SUPABASE_READ_KEY with SELECT access. No database write is required.")
        return
    try:
        records = read_issuances(*credentials)
        view = summarize_issuances(records, observed, last)
    except (ValueError, RuntimeError, KeyError, TypeError, OverflowError) as exc:
        st.warning(f"Adaptive issuance history unavailable: {exc}")
        return
    if view.empty:
        st.info("No prospectively issued adaptive forecasts are saved yet.")
        return
    newest = view.sort_values(["Issued at (UTC)", "Record ID"]).iloc[-1]
    cols = st.columns(3)
    cols[0].metric("Recorded forecast versions", len(view))
    cols[1].metric("Latest saved midpoint", str(newest["Midpoint"]))
    cols[2].metric("Prospectively scored outcomes",
                   int(view["Status"].eq("Observed — prospective timing scored").sum()))
    st.dataframe(view[["Stage", "Version", "Issued at (UTC)", "Forecast window",
                       "Midpoint", "Status"]], hide_index=True, use_container_width=True)
    if not fresh:
        st.caption("The latest price candle is not freshness-verified; milestone and expiry "
                   "statuses may lag. Issued forecasts remain unchanged.")
    with st.expander("Forecast version history, revisions, and timing accuracy"):
        details = view[["Record ID", "Supersedes ID", "Stage", "Version",
                        "Issued at (UTC)", "Source candle", "Original midpoint",
                        "Forecast window", "Midpoint", "Actual observed signal",
                        "Midpoint error (days)", "Window hit", "Status"]]
        st.dataframe(details, hide_index=True, use_container_width=True)
        for stage, group in view.groupby("Stage"):
            if len(group) < 2:
                continue
            previous = None
            revision_rows = []
            for _, rec in group.sort_values("Version").iterrows():
                new_mid = pd.Timestamp(rec["Midpoint"]).date()
                change = (new_mid - previous).days if previous is not None else None
                revision_rows.append({
                    "Stage": stage, "Version": rec["Version"],
                    "Issued at (UTC)": rec["Issued at (UTC)"],
                    "Midpoint": rec["Midpoint"],
                    "Change from prior (days)": change,
                    "Prior record": rec["Supersedes ID"],
                })
                previous = new_mid
            st.markdown(f"**{stage}: saved forecast revisions**")
            st.dataframe(pd.DataFrame(revision_rows), hide_index=True,
                         use_container_width=True)
        st.caption("Signed error = saved midpoint minus subsequently observed signal date. "
                   "A negative result means the forecast was early. "
                   "Outcome timing is based on completed daily-candle signals, not exact "
                   "market bottoms/tops. Historical reconstructions are excluded.")
    st.caption("Issuance does not imply that an updated model has become more accurate. "
               "The existing Step 6 job is manual; this screen performs GET requests only.")


def _self_test():
    from datetime import date
    base = {
        "id": 1, "candidate_key": "a" * 24, "model_kind": MODEL,
        "asset": "BTC", "cycle": 2026, "stage": "Recovery buy",
        "predecessor_stage": "Accumulate", "predecessor_candle_utc": "2026-11-23",
        "asof_candle_utc": "2026-12-17",
        "issued_at_utc": "2026-12-18T17:26:24+00:00",
        "original_midpoint_utc": "2027-03-02",
        "earliest_utc": "2027-01-28", "middle_utc": "2027-03-05",
        "latest_utc": "2027-03-11", "historical_pairs": 3, "supersedes_id": None,
    }
    pending = summarize_issuances([base], {"Recovery buy": None}, date(2026, 12, 17))
    assert len(pending) == 1
    assert pending.iloc[0]["Status"] == "Forecast window ahead — signal pending"
    assert pending.iloc[0]["Midpoint"] == "2027-03-05"
    assert pending.iloc[0]["Issued at (UTC)"] == "2026-12-18 17:26:24 UTC"
    observed = summarize_issuances(
        [base], {"Recovery buy": pd.Timestamp("2027-03-01")}, date(2027, 3, 2))
    assert observed.iloc[0]["Midpoint error (days)"] == 4
    assert observed.iloc[0]["Window hit"] == "Yes"
    older = summarize_issuances(
        [base], {"Recovery buy": pd.Timestamp("2026-12-18")}, date(2027, 4, 1))
    assert older.iloc[0]["Midpoint error (days)"] is None
    revised = dict(base, id=2, candidate_key="b" * 24,
                   middle_utc="2027-03-08", issued_at_utc="2026-12-21T12:00:00+00:00",
                   supersedes_id=1)
    versions = summarize_issuances([base, revised],
                                   {"Recovery buy": None}, date(2026, 12, 21))
    assert versions["Version"].tolist() == [1, 2]
    assert versions["Midpoint"].tolist() == ["2027-03-05", "2027-03-08"]
    print("Step 7 read-only adaptive ledger tests passed")


if __name__ == "__main__":
    _self_test()
