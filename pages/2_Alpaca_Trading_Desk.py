"""Phase 11 Steps 6–64 — paper trading desk with optional manual paper LIMIT orders.

GET-only by default; separately gated POST routes to the fixed PAPER origin.
No live orders, cancellations or automated submissions. Step 16 explicitly saves
verified terminal manual paper order records to a separate Supabase journal.
Step 17 exercises persistent non-executable strategy control reservations only.
Step 18 adds quote-backed non-executable preparation, with no writes.
Step 19 explicitly records confirmed non-executable review intents in Supabase.
Step 20 rehearses persistent gateway reservations and simulated dispatch; no broker write.
Step 21 tests one separately authorized supervised PAPER limit IOC order.
Step 22 captures verified, immutable terminal orders, fills and fees; no ownership assignment.
Step 25 reads bounded scheduled shadow decision history; no broker writes.
Step 26 diagnoses research source coverage; no broker or database writes.
Step 27 explores existing shadow history; no new writes or execution routes.
Step 28 matches retained entry evidence to immutable outcomes; read-only.
Step 29 summarizes verified readiness evidence without execution authority.
Step 30 replays first-saved same-target Swing cohorts with fictional costs; read-only.
Step 31 reads compact durable cohort membership and immutable outcomes.
Step 32 compares archived Swing cohorts with same-target contemporary research peers.
Step 33 charts descriptive paired history using complete same-market evidence.
Step 34 attributes mean paired excess and checks date sensitivity without execution.
Step 35 reviews explicit operational and forward-evidence collection milestones.
Step 36 diagnoses retained monitoring gaps and actual slot timing without writes.
Step 37 changes the external monitor scheduler and same-hour recovery (separate runner/workflow).
Step 38 reviews bounded post-change stabilization evidence without writes.
Step 39 diagnoses original forward issuance coverage and evaluation eligibility without writes.
Step 40 consolidates existing operational and research reads on the executive overview.
Step 41 rehearses fictional position lifecycle transitions with no network or writes.
Step 42 replays bounded immutable Swing signals and aligned endpoint marks in isolated virtual portfolios.
Step 43 explicitly saves confirmed virtual source checkpoints and reconstructs durable fictional portfolios.
Step 44 allows the separately enabled scheduled monitor to advance existing virtual anchors only.
Step 45 independently reconciles saved virtual evidence and arithmetic without writes.
Step 46 compares audited continuous virtual history to aligned passive and cash baselines.
Step 47 diagnoses durable checkpoint progression without writes or scheduler attribution.
Step 48 extends the executive overview with aligned durable virtual portfolio evidence; read-only.
Step 49 measures audited virtual endpoint capital exposure and lot concentration without writes.
Step 50 pairs audited virtual receipts and attributes closed/open trade outcomes without writes.
Step 51 explains audited saved Swing decision counts and entry-batch constraints without writes.
Step 52 matches original audited Swing signal agreements to exact saved directional price outcomes without writes.
Step 53 compares individual original model direction on the same audited Step52 asset-targets without writes.
Step 54 consolidates existing executive evidence milestones and external receipt review without new reads or writes.
Step 58 isolates current unassigned paper inventory from independently audited saved virtual lots without new reads or writes.
Step 59 rehearses independent synthetic ownership reconciliation, with no real inventory assignment, new reads or writes.
Step 60 rehearses append-once ownership checkpoint recovery and independent readback using a simulated store only.
Step 61 permits one explicitly confirmed immutable unassigned paper inventory baseline per account; no strategy ownership.
Step 62 reconciles opening-to-current unassigned quantities using exact Step61 and Step22 source identity partitions; read-only.
Step 63 rehearses account, original target, intent identity and current ownership checkpoint isolation using fixed synthetic fixtures only.
Step 64 records one explicitly confirmed fixed synthetic intent uniqueness suite per account; no actual intent or order.
Snapshots are session-local. Except for explicit virtual checkpoint writes, the Step 43 review is read-only. Keep the app private and use a separate desk passphrase.
"""
from __future__ import annotations

from datetime import date, datetime, timedelta, timezone
from decimal import Decimal, DecimalException, localcontext, ROUND_CEILING, ROUND_FLOOR
from html import escape
from zoneinfo import ZoneInfo
import hashlib
import hmac
import json
import math
import os
import re
import threading
import uuid
import time
from urllib.error import HTTPError, URLError
from urllib.parse import urlencode
from urllib.request import Request, HTTPRedirectHandler, build_opener

import pandas as pd
import plotly.graph_objects as go
import streamlit as st


PAPER_ORIGIN = "https://paper-api.alpaca.markets"
# Only these exact destinations and queries can be requested.
PATHS = {
    "account": "/v2/account",
    "clock": "/v2/clock",
    "positions": "/v2/positions",
    "open_orders": "/v2/orders?status=open&limit=500&direction=desc",
    "recent_orders": "/v2/orders?status=all&limit=100&direction=desc",
    "fills": "/v2/account/activities?activity_types=FILL&page_size=100&direction=desc",
}
# Explicit paper-preview universe; membership does not imply broker eligibility.
# Legacy crypto symbols are used ONLY for the documented asset lookup.
PREVIEW_ASSETS = {
    **{f"{c}/USD": (f"{c}USD", "crypto") for c in
       ("BTC", "ETH", "SOL", "XRP", "LINK", "ADA", "DOGE", "AVAX")},
    **{c: (c, "us_equity") for c in
       ("DIS", "AAPL", "MSFT", "NVDA", "AMZN", "GOOGL", "META", "TSLA",
        "AMD", "AVGO", "NFLX", "JPM", "COIN", "MSTR", "SPY", "QQQ",
        "IWM", "DIA", "GLD", "SLV", "TLT", "XLE", "XLK", "IBIT")},
}
ASSET_FIELDS = ("symbol", "class", "status", "tradable", "fractionable",
                "min_order_size", "min_trade_increment", "price_increment")
ACCOUNT_FIELDS = ("status", "currency", "equity", "portfolio_value", "last_equity",
                  "cash", "buying_power", "non_marginable_buying_power",
                  "account_blocked", "trading_blocked", "trade_suspended_by_user",
                  "balance_asof", "crypto_status")
POSITION_FIELDS = ("symbol", "asset_class", "side", "qty", "avg_entry_price",
                   "current_price", "market_value", "cost_basis", "unrealized_pl", "qty_available",
                   "unrealized_plpc")
ORDER_FIELDS = ("symbol", "side", "type", "time_in_force", "status", "qty",
                "notional", "filled_qty", "filled_avg_price", "limit_price",
                "stop_price", "submitted_at", "filled_at", "client_order_id")
FILL_FIELDS = ("activity_type", "symbol", "side", "qty", "price",
               "transaction_time", "type")
FIELDS = {"account": ACCOUNT_FIELDS, "positions": POSITION_FIELDS,
          "open_orders": ORDER_FIELDS, "recent_orders": ORDER_FIELDS,
          "fills": FILL_FIELDS}
LIMITS = {"open_orders": 500, "recent_orders": 100, "fills": 100}
TIMEOUT_SEC = 10
MAX_RESPONSE_BYTES = 4 * 1024 * 1024
CREDENTIALS = ("ALPACA_PAPER_API_KEY", "ALPACA_PAPER_SECRET_KEY",
               "ALPACA_DESK_ACCESS_TOKEN")
AUTH_STATE = "_alpaca_readonly_auth"
SNAPSHOT_STATE = "_alpaca_readonly_snapshot"
AUTH_SECONDS = 30 * 60
BLUE, GREEN, RED, PURPLE, AMBER, GRAY = (
    "#2164df", "#15945b", "#dc3650", "#8054d4", "#b0780b", "#788396"
)


class PaperReadError(Exception):
    """Safe, user-facing error; never includes headers or raw response bodies."""


class NoRedirect(HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        # Never send paper credentials to a different URL or follow redirects.
        return None


def _scalar(value):
    return value if isinstance(value, (str, int, float, bool)) else None


def sanitize_response(name, payload):
    if name == "clock":
        if not isinstance(payload, dict) or not isinstance(payload.get("is_open"), bool):
            raise PaperReadError("Invalid broker clock response.")
        return {k: _scalar(payload.get(k)) for k in ("timestamp", "is_open", "next_open", "next_close")}
    if name == "asset":
        if not isinstance(payload, dict) or not isinstance(payload.get("symbol"), str):
            raise PaperReadError("Invalid asset response.")
        return {k: _scalar(payload.get(k)) for k in ASSET_FIELDS}
    fields = FIELDS[name]
    if name == "account":
        if not isinstance(payload, dict) or not isinstance(payload.get("status"), str) or not payload["status"]:
            raise PaperReadError("Invalid account response.")
        return {k: _scalar(payload.get(k)) for k in fields}
    if not isinstance(payload, list) or any(not isinstance(row, dict) for row in payload):
        raise PaperReadError("Invalid list response.")
    if name in LIMITS and len(payload) > LIMITS[name]:
        raise PaperReadError("Unexpected response size.")
    for row in payload:
        if not isinstance(row.get("symbol"), str) or not row["symbol"]:
            raise PaperReadError("Response contains an invalid symbol.")
        if name == "fills" and row.get("activity_type") != "FILL":
            raise PaperReadError("Unexpected non-fill activity.")
    return [{k: _scalar(row.get(k)) for k in fields} for row in payload]


def read_paper(name: str, key: str, secret: str, *, symbol: str | None = None,
               client_id: str | None = None, history_range: str | None = None,
               page_token: str | None = None):
    if name in ("journal_identity", "journal_recent") and all(
            v is None for v in (symbol,client_id,history_range,page_token)):
        path = PATHS["account" if name=="journal_identity" else "recent_orders"]
    elif (name == "backtest_calendar" and symbol is None and client_id is None
        and history_range is None and page_token is None):
        calendar_start, _, _, calendar_exclusive_end = backtest_bounds(datetime.now(timezone.utc))
        calendar_end = calendar_exclusive_end - timedelta(days=1)
        path = "/v2/calendar?" + urlencode({"start":calendar_start.isoformat(),
                                           "end":calendar_end.isoformat(),"date_type":"TRADING"})
    elif (name == "strategy_calendar" and symbol is None and client_id is None
        and history_range is None and page_token is None):
        calendar_start, calendar_end = calendar_bounds(datetime.now(timezone.utc))
        path = "/v2/calendar?" + urlencode({"start": calendar_start.isoformat(),
                                           "end": calendar_end.isoformat(), "date_type": "TRADING"})
    elif (name == "portfolio_history" and history_range in HISTORY_RANGES
        and symbol is None and client_id is None and page_token is None):
        period, timeframe = HISTORY_RANGES[history_range]
        path = "/v2/account/portfolio/history?" + urlencode({
            "period": period, "timeframe": timeframe,
            "intraday_reporting": "continuous", "pnl_reset": "no_reset"})
    elif (name == "analytics_activities" and symbol is None and client_id is None and history_range is None
          and (page_token is None or valid_activity_token(page_token))):
        params = {"page_size": ACTIVITY_PAGE_SIZE, "direction": "desc"}
        if page_token is not None:
            params["page_token"] = page_token
        path = "/v2/account/activities?" + urlencode(params)
    elif name == "control_test_lookup" and symbol is None and valid_control_test_id(client_id) and history_range is None and page_token is None:
        path = "/v2/orders:by_client_order_id?" + urlencode({"client_order_id":client_id})
    elif name == "order_lookup" and symbol is None and valid_client_id(client_id) and history_range is None and page_token is None:
        path = "/v2/orders:by_client_order_id?client_order_id=" + client_id
    elif name == "asset" and client_id is None and symbol in PREVIEW_ASSETS and history_range is None and page_token is None:
        path = "/v2/assets/" + PREVIEW_ASSETS[symbol][0]
    elif name in PATHS and symbol is None and client_id is None and history_range is None and page_token is None:
        path = PATHS[name]
    else:
        raise PaperReadError("Request blocked: endpoint is not on the read-only allowlist.")
    # The caller cannot supply URLs, paths, queries, HTTP methods or body data.
    url = PAPER_ORIGIN + path
    try:
        request = Request(url, headers={
            "APCA-API-KEY-ID": key,
            "APCA-API-SECRET-KEY": secret,
            "Accept": "application/json",
        }, method="GET")
        opener = build_opener(NoRedirect())
        with opener.open(request, timeout=TIMEOUT_SEC) as response:
            if response.geturl() != url:
                raise PaperReadError("Unexpected redirect blocked.")
            raw = response.read(MAX_RESPONSE_BYTES + 1)
        if len(raw) > MAX_RESPONSE_BYTES:
            raise PaperReadError("Response exceeds the safe size limit.")
        payload = json.loads(raw)
        if name == "journal_identity":
            return journal_account_ref(payload)
        if name == "journal_recent":
            return sanitize_journal_recent(payload)
        if name == "strategy_calendar":
            return sanitize_strategy_calendar(payload, calendar_start, calendar_end)
        if name == "backtest_calendar":
            return sanitize_backtest_calendar(payload, calendar_start, calendar_end)
        if name in ("order_lookup","control_test_lookup"):
            return sanitize_order_record(payload, client_id)
        if name in ("portfolio_history", "analytics_activities"):
            return sanitize_analytics_response(name, payload)
        return sanitize_response(name, payload)
    except HTTPError as err:
        code = err.code
        if name in ("order_lookup","control_test_lookup") and code == 404:
            return None
        if code in (401, 403):
            raise PaperReadError(f"Paper API authentication/permission error (HTTP {code}).") from None
        if code == 429:
            raise PaperReadError("Paper API rate limit reached. Try refreshing later.") from None
        if 300 <= code < 400:
            raise PaperReadError("Paper API redirect blocked.") from None
        raise PaperReadError(f"Paper API request failed (HTTP {code}).") from None
    except (URLError, TimeoutError, OSError):
        raise PaperReadError("Paper API connection unavailable or timed out.") from None
    except (ValueError, TypeError, UnicodeError):
        raise PaperReadError("Paper API returned an invalid response.") from None


def fetch_snapshot(key, secret):
    """A failed account read stops the batch; later endpoint failures stay visible."""
    started = datetime.now(timezone.utc)
    account = read_paper("account", key, secret)
    snapshot = {"account": account, "errors": {}, "started_utc": started}
    for name in ("positions", "open_orders", "recent_orders", "fills"):
        try:
            snapshot[name] = read_paper(name, key, secret)
        except PaperReadError as err:
            snapshot[name] = None
            snapshot["errors"][name] = str(err)
    snapshot["finished_utc"] = datetime.now(timezone.utc)
    return snapshot


def get_settings():
    values = {}
    for name in CREDENTIALS:
        value = os.environ.get(name)
        if not value:
            try:
                value = st.secrets.get(name)
            except Exception:
                value = None
        values[name] = value.strip() if isinstance(value, str) else ""
    return values


def clear_desk():
    st.session_state.pop(AUTH_STATE, None)
    st.session_state.pop(SNAPSHOT_STATE, None)
    st.session_state.pop(DRAFT_STATE, None)
    st.session_state.pop(RECEIPT_STATE, None)
    st.session_state.pop(ANALYTICS_STATE, None)
    st.session_state.pop(STRATEGY_STATE, None)
    st.session_state.pop(STRATEGY_REVIEW_STATE, None)
    st.session_state.pop(BACKTEST_STATE, None)
    st.session_state.pop(ADAPTIVE_STATE, None)
    st.session_state.pop(SHADOW_LEDGER_STATE, None)
    st.session_state.pop(PORTFOLIO_RISK_STATE, None)
    st.session_state.pop(PLANNER_STATE, None)
    st.session_state.pop(JOURNAL_STATE, None)
    st.session_state.pop(CONTROL_STATE, None)
    st.session_state.pop(PREPARATION_STATE, None)
    st.session_state.pop(INTENT_STATE, None)
    st.session_state.pop(INTENT_ATTEMPT, None)
    st.session_state.pop(GATEWAY_STATE, None)
    st.session_state.pop(GATEWAY_ATTEMPT, None)
    st.session_state.pop(SUP21_STATE, None)
    st.session_state.pop(SUP21_DRAFT, None)
    st.session_state.pop(FILL_AUDIT_STATE, None)
    st.session_state.pop(OWN23_STATE, None)
    st.session_state.pop(DEC24_STATE, None)
    st.session_state.pop(DEC24_TEST_STATE, None)
    st.session_state.pop(MON25_STATE, None)
    st.session_state.pop(SOURCE26_STATE, None)
    st.session_state.pop(OUTCOME28_STATE, None)
    st.session_state.pop(READY29_STATE, None)
    st.session_state.pop(BATCH30_STATE, None)
    st.session_state.pop(ARCHIVE31_STATE, None)
    st.session_state.pop(BENCH32_STATE, None)
    st.session_state.pop(PERF33_STATE, None)
    st.session_state.pop(SCORE34_STATE, None)
    st.session_state.pop(ACCEPT35_STATE, None)
    st.session_state.pop(MON36_STATE, None)
    st.session_state.pop(STAB38_STATE, None)
    st.session_state.pop(FWD39_STATE, None)
    st.session_state.pop(EXEC40_STATE, None)
    st.session_state.pop(BASELINE61_STATE, None)
    st.session_state.pop(REGISTRY64_STATE, None)
    st.session_state.pop(LIFE41_STATE, None)
    st.session_state.pop(REPLAY42_STATE, None)
    st.session_state.pop(DURABLE43_STATE, None)
    st.session_state.pop(AUDIT45_STATE, None)
    st.session_state.pop(COMP46_STATE, None)
    st.session_state.pop(HEALTH47_STATE, None)
    st.session_state.pop(EXPOSURE49_STATE, None)
    st.session_state.pop(TRADE50_STATE, None)
    st.session_state.pop(FUNNEL51_STATE, None)
    st.session_state.pop(DIRECTION52_STATE, None)


def fingerprint(access_token):
    return hashlib.sha256(access_token.encode("utf-8")).hexdigest()


def authorized(auth, access_token, now):
    if not isinstance(auth, dict):
        return False
    issued = auth.get("issued")
    proof = auth.get("proof")
    return (isinstance(issued, (float, int)) and 0 <= now - issued < AUTH_SECONDS
            and isinstance(proof, str)
            and hmac.compare_digest(proof, fingerprint(access_token)))


def unlock_desk(access_token):
    if authorized(st.session_state.get(AUTH_STATE), access_token, time.monotonic()):
        return True
    clear_desk()
    st.info("Unlock the paper desk using the separate access passphrase configured in Streamlit Secrets.")
    with st.form("alpaca_readonly_unlock", clear_on_submit=True):
        candidate = st.text_input("Desk access passphrase", type="password")
        submit = st.form_submit_button("Unlock desk", type="primary")
    if submit:
        if hmac.compare_digest(candidate.encode("utf-8"), access_token.encode("utf-8")):
            st.session_state[AUTH_STATE] = {"proof": fingerprint(access_token),
                                            "issued": time.monotonic()}
            st.rerun()
        else:
            st.error("Access denied.")
    return False


def num(value):
    if value is None or isinstance(value, bool):
        return None
    try:
        n = float(value)
        return n if math.isfinite(n) else None
    except (ValueError, TypeError, OverflowError):
        return None


def text(value, default="—"):
    return str(value) if value is not None and value != "" else default


def money(value, currency="USD", signed=False, precision=2):
    n = num(value)
    if n is None:
        return "—"
    digits = max(precision, 4) if 0 < abs(n) < 1 else precision
    sign = "-" if n < 0 else "+" if signed and n > 0 else ""
    prefix = "$" if currency == "USD" else f"{currency} " if currency else ""
    return f"{sign}{prefix}{abs(n):,.{digits}f}"


def quantity(value):
    n = num(value)
    if n is None:
        return "—"
    return f"{n:,.8f}".rstrip("0").rstrip(".")


def percent(value):
    n = num(value)
    return f"{n:+.2f}%" if n is not None else "—"


def utc_time(value):
    try:
        ts = pd.to_datetime(value, errors="coerce", utc=True)
        return ts.strftime("%Y-%m-%d %H:%M:%S") if isinstance(ts, pd.Timestamp) and pd.notna(ts) else "—"
    except (TypeError, ValueError, OverflowError):
        return "—"


def amount_color(value):
    n = num(value)
    return GREEN if n is not None and n > 0 else RED if n is not None and n < 0 else GRAY


def card(col, label, value, tone, detail):
    col.markdown(
        f'<div style="border:1px solid rgba(128,128,128,.24);'
        f'border-left:5px solid {tone};border-radius:12px;padding:15px 16px;'
        f'background:linear-gradient(115deg,{tone}12,transparent);min-height:117px">'
        f'<div style="font-size:.75rem;font-weight:750;color:{tone}">{escape(str(label).upper())}</div>'
        f'<div style="font-size:1.55rem;font-weight:750;margin:7px 0;overflow-wrap:anywhere">{escape(str(value))}</div>'
        f'<div style="font-size:.76rem;opacity:.76">{escape(str(detail))}</div></div>',
        unsafe_allow_html=True,
    )


def account_summary(account):
    equity = num(account.get("equity"))
    if equity is None:
        equity = num(account.get("portfolio_value"))
    prior = num(account.get("last_equity"))
    delta = equity - prior if equity is not None and prior is not None else None
    delta_pct = 100 * delta / prior if delta is not None and prior > 0 else None
    return equity, delta, delta_pct


def positions_frame(positions):
    rows = []
    for p in positions:
        plpc = num(p.get("unrealized_plpc"))
        rows.append({
            "Symbol": text(p.get("symbol")), "Class": text(p.get("asset_class")),
            "Side": text(p.get("side")), "Quantity": num(p.get("qty")),
            "Avg entry": num(p.get("avg_entry_price")), "Broker price": num(p.get("current_price")),
            "Market value": num(p.get("market_value")), "Cost basis": num(p.get("cost_basis")),
            "Unrealized P/L": num(p.get("unrealized_pl")),
            "Unrealized P/L %": 100 * plpc if plpc is not None else None,
        })
    return pd.DataFrame(rows)


def orders_frame(orders):
    return pd.DataFrame([{
        "Submitted (UTC)": utc_time(o.get("submitted_at")),
        "Symbol": text(o.get("symbol")), "Side": text(o.get("side")),
        "Type": text(o.get("type")), "Status": text(o.get("status")),
        "Quantity": num(o.get("qty")), "Notional": num(o.get("notional")),
        "Filled qty": num(o.get("filled_qty")), "Avg fill price": num(o.get("filled_avg_price")),
        "Limit price": num(o.get("limit_price")), "Stop price": num(o.get("stop_price")),
        "TIF": text(o.get("time_in_force")), "Filled (UTC)": utc_time(o.get("filled_at")),
        "Client order ID": text(o.get("client_order_id")),
    } for o in orders])


def fills_frame(fills):
    return pd.DataFrame([{
        "Executed (UTC)": utc_time(f.get("transaction_time")),
        "Symbol": text(f.get("symbol")), "Side": text(f.get("side")),
        "Quantity": num(f.get("qty")), "Fill price": num(f.get("price")),
        "Fill type": text(f.get("type")),
    } for f in fills])


def show_table(frame, currency, money_columns=(), qty_columns=(), percent_columns=()):
    formats = {col: lambda v: money(v, currency) for col in money_columns}
    formats.update({col: quantity for col in qty_columns})
    formats.update({col: percent for col in percent_columns})
    try:
        table = frame.style.format(formats, na_rep="—")
        pl_columns = [col for col in ("Unrealized P/L", "Unrealized P/L %") if col in frame]
        if pl_columns:
            table = table.apply(
                lambda s: s.map(lambda v: f"color:{amount_color(v)};font-weight:600;" if num(v) is not None else ""),
                subset=pl_columns,
            )
    except ImportError:
        table = frame
    st.dataframe(table, hide_index=True, use_container_width=True)


def positions_chart(frame, currency):
    # Rank by reported unrealized P/L just for displaying the chart, not for trades.
    d = frame.dropna(subset=["Unrealized P/L"]).sort_values("Unrealized P/L")
    if d.empty:
        return None
    # Only show the largest absolute P/L values if the account has many positions.
    d = d.loc[d["Unrealized P/L"].abs().nlargest(20).index].sort_values("Unrealized P/L")
    labels = d["Symbol"] + " · " + d["Side"]
    values = d["Unrealized P/L"]
    fig = go.Figure(go.Bar(
        y=labels, x=values, orientation="h",
        marker_color=[amount_color(v) for v in values],
        text=[money(v, currency, signed=True) for v in values], textposition="auto",
        hovertemplate="%{y}<br>%{text}<extra></extra>",
    ))
    fig.update_layout(height=max(220, min(640, 30 * len(d) + 100)),
                      margin=dict(l=10, r=15, t=12, b=45), showlegend=False,
                      xaxis=dict(title=f"Unrealized P/L ({currency or 'account currency'})",
                                 zeroline=True, zerolinecolor=GRAY),
                      yaxis=dict(title=None, type="category"))
    return fig


def section_data(snapshot, name):
    data = snapshot.get(name)
    if data is None:
        st.warning(snapshot.get("errors", {}).get(name, "Not available."))
    return data


# Phase 11 Step 7: illustrative, deliberately restrictive PAPER test policy.
# These are application checks only, not broker approval or investment advice.
ORDER_DOLLAR_CAP = Decimal("1000")
ORDER_EQUITY_CAP = Decimal("0.01")
SYMBOL_EQUITY_CAP = Decimal("0.05")
GROSS_EQUITY_CAP = Decimal("0.20")
BUY_RESERVE = Decimal("0.01")
MIN_BUY_VALUE = Decimal("1")
MAX_NUMBER = Decimal("1000000000000")


def decimal_number(value):
    """Return a bounded finite Decimal, or None; no binary-float sizing math."""
    if value is None or isinstance(value, bool) or not isinstance(value, (str, int, float, Decimal)):
        return None
    raw = str(value).strip()
    if not raw or len(raw) > 64:
        return None
    try:
        d = Decimal(raw)
        if not d.is_finite() or d.copy_abs() > MAX_NUMBER or d.as_tuple().exponent < -12:
            return None
        return d
    except (DecimalException, ValueError, OverflowError):
        return None


def dec_text(value):
    if value is None:
        return "—"
    s = format(value, "f")
    return s.rstrip("0").rstrip(".") if "." in s else s


def dec_money(value):
    return "—" if value is None else f"${value:,.2f}"


def dec_limit(value):
    return "—" if value is None else "$" + dec_text(value)


def canonical_preview_symbol(value, kind):
    if not isinstance(value, str):
        return None
    if kind == "crypto":
        # Only legacy or slash USD pair symbology; do not match other quote currencies.
        v = value.upper()
        return v.replace("/", "") if (v.endswith("USD") and v.count("/") <= 1
                                        and ("/" not in v or v.endswith("/USD"))) else None
    return value.upper() if kind == "us_equity" else None


def preview_inputs(symbol, side, size_mode, price_text, size_text):
    price, size = decimal_number(price_text), decimal_number(size_text)
    if symbol not in PREVIEW_ASSETS or side not in ("buy", "sell"):
        raise ValueError("Select a supported asset and side.")
    if size_mode not in ("quantity", "budget") or (side == "sell" and size_mode != "quantity"):
        raise ValueError("Sells must specify a quantity.")
    if price is None or price <= 0 or size is None or size <= 0:
        raise ValueError("Enter a positive limit price and size (USD budget or quantity).")
    if size_mode == "budget" and size.as_tuple().exponent < -2:
        raise ValueError("The USD budget must have at most two decimal places.")
    return price, size


def read_preview_inputs(symbol, key, secret):
    """Re-read the relevant broker state for this preview; no cache fallback."""
    started = datetime.now(timezone.utc)
    account = read_paper("account", key, secret)
    positions = read_paper("positions", key, secret)
    pending = read_paper("open_orders", key, secret)
    asset = read_paper("asset", key, secret, symbol=symbol)
    return account, positions, pending, asset, started, datetime.now(timezone.utc)


def evaluate_preview(symbol, side, size_mode, price, size, account, positions, pending, asset):
    """Pure calculation: no I/O, requests, state mutation or order construction."""
    result = {"checks": [], "quantity": None, "value": None, "cash_required": None,
              "symbol_after": None, "gross_after": None, "equity": None,
              "held_qty": None, "cash_available": None, "order_cap": None}
    checks = result["checks"]

    def check(label, condition, detail):
        checks.append((label, bool(condition), detail))
        return bool(condition)

    if symbol not in PREVIEW_ASSETS or side not in ("buy", "sell") or size_mode not in ("quantity", "budget") or (side == "sell" and size_mode != "quantity"):
        check("Order inputs", False, "Unsupported asset, side or sizing mode.")
        return result
    price, size = decimal_number(price), decimal_number(size)
    if price is None or size is None or price <= 0 or size <= 0 or (size_mode == "budget" and size.as_tuple().exponent < -2):
        check("Order inputs", False, "Positive bounded price and size are required.")
        return result
    if not isinstance(account, dict) or not isinstance(asset, dict) or not isinstance(positions, list) or not isinstance(pending, list):
        check("Broker data", False, "Required broker responses are unavailable.")
        return result

    broker_symbol, kind = PREVIEW_ASSETS[symbol]
    with localcontext() as ctx:
        ctx.prec = 60
        equity = decimal_number(account.get("equity"))
        cash = decimal_number(account.get("cash"))
        cash_bp = decimal_number(account.get("non_marginable_buying_power"))
        result["equity"] = equity
        if equity is not None and equity > 0:
            result["order_cap"] = min(ORDER_DOLLAR_CAP, equity * ORDER_EQUITY_CAP)
        if cash is not None and cash_bp is not None:
            result["cash_available"] = min(cash, cash_bp)
        restrictions = ("account_blocked", "trading_blocked", "trade_suspended_by_user")
        account_ok = (account.get("status") == "ACTIVE" and account.get("currency") == "USD"
                      and all(account.get(k) is False for k in restrictions)
                      and equity is not None and equity > 0)
        check("Account active / USD / unrestricted", account_ok,
              "All required account flags must be explicitly clear and equity positive.")
        if kind == "crypto":
            crypto_status = account.get("crypto_status")
            check("Crypto account status", crypto_status == "ACTIVE",
                  "Separate crypto permission not returned; preview blocked." if crypto_status is None
                  else f"Broker reports {crypto_status}.")
        asset_ok = (asset.get("class") == kind
                    and canonical_preview_symbol(asset.get("symbol"), kind) == broker_symbol
                    and asset.get("status") == "active" and asset.get("tradable") is True)
        check("Asset active and tradable", asset_ok,
              "Broker asset symbol, class, status and tradable flag must match.")
        check("No outstanding orders", len(pending) == 0,
              f"{len(pending)} open orders returned. All previews blocked if any are open; reservations not modeled.")

        # Recognize only long spot assets with positive quantities and market marks;
        # aggregate exposure for ALL positions, including assets outside our watchlist.
        marked = Decimal(0)
        held = Decimal(0)
        available_to_sell = Decimal(0)
        held_value = Decimal(0)
        seen = set()
        position_ok = True
        for p in positions:
            if not isinstance(p, dict):
                position_ok = False
                break
            p_kind = p.get("asset_class")
            p_symbol = canonical_preview_symbol(p.get("symbol"), p_kind)
            q = decimal_number(p.get("qty"))
            value = decimal_number(p.get("market_value"))
            raw_available = p.get("qty_available")
            available = q if raw_available is None else decimal_number(raw_available)
            identity = (p_kind, p_symbol)
            if (not p_symbol or p.get("side") != "long" or q is None or q <= 0
                or value is None or value <= 0 or available is None or available < 0
                or available > q or identity in seen):
                position_ok = False
                break
            seen.add(identity)
            marked += value
            if identity == (kind, broker_symbol):
                held += q
                available_to_sell += available
                held_value += value
        check("Long-only portfolio data", position_ok,
              "No shorts, unsupported asset classes, duplicate positions or missing/invalid quantities or market values.")
        if position_ok:
            result["held_qty"] = held
        if kind == "crypto":
            increment = decimal_number(asset.get("min_trade_increment"))
            minimum = decimal_number(asset.get("min_order_size"))
            tick = decimal_number(asset.get("price_increment"))
        else:
            # Initial equity preview supports whole shares only; conservative penny/sub-penny tick rule.
            increment = minimum = Decimal(1)
            tick = Decimal("0.01") if price >= 1 else Decimal("0.0001")
        rules_ok = (increment is not None and increment > 0 and minimum is not None and minimum > 0
                    and tick is not None and tick > 0)
        check("Size and price rules available", rules_ok,
              "Whole shares for equities; crypto uses returned minimum quantity, trade increment and price increment.")
        if not rules_ok:
            return result
        check("Limit price increment", price % tick == 0,
              f"Price must be a multiple of {dec_text(tick)} USD.")
        # Budget is a cap on the order's hypothetical limit value, not fee-inclusive.
        # Round quantity DOWN to a valid increment, or validate exact entered quantity.
        qty = (size / price // increment * increment) if size_mode == "budget" else size
        qty = decimal_number(qty.normalize())
        qty_ok = qty is not None and qty >= minimum and qty % increment == 0
        check("Order quantity / minimum", qty_ok,
              f"Quantity must be at least {dec_text(minimum)} and a multiple of {dec_text(increment)}.")
        if not qty_ok:
            return result
        value = qty * price
        result["quantity"], result["value"] = qty, value

        if side == "buy":
            required = value * (1 + BUY_RESERVE)
            result["cash_required"] = required
            check("Minimum buy value", value >= MIN_BUY_VALUE, "Paper test floor: $1 in limit value.")
            cap = result["order_cap"]
            check("Per-buy cap", cap is not None and value <= cap,
                  f"Limit value cannot exceed {dec_money(cap)} (lower of $1,000 or 1% of equity).")
            cash_capacity = result["cash_available"]
            check("Cash-only capacity", cash_capacity is not None and cash_capacity >= required,
                  f"Estimated cash needed {dec_money(required)} including a 1% test buffer; "
                  f"available cash capacity {dec_money(cash_capacity)}. Margin buying power excluded.")
            if position_ok and equity is not None and equity > 0:
                result["symbol_after"] = (held_value + value) / equity * 100
                result["gross_after"] = (marked + value) / equity * 100
            # Apply both caps using pre-preview reported equity and marks, not a predicted P/L.
            check("Per-asset exposure cap", result["symbol_after"] is not None and result["symbol_after"] <= SYMBOL_EQUITY_CAP * 100,
                  "Projected gross value in this asset ≤ 5% of reported equity.")
            check("Total exposure cap", result["gross_after"] is not None and result["gross_after"] <= GROSS_EQUITY_CAP * 100,
                  "Projected gross position value across the account ≤ 20% of reported equity.")
        else:
            # No short sales. Risk-reducing sales are not constrained by the buy caps.
            sell_ok = position_ok and held > 0 and qty <= available_to_sell
            check("Sell only available holdings", sell_ok,
                  f"Requested {dec_text(qty)}; available long quantity {dec_text(available_to_sell) if position_ok else '—'}.")
            if sell_ok and equity is not None and equity > 0:
                marked_reduction = held_value * qty / held
                result["symbol_after"] = (held_value - marked_reduction) / equity * 100
                result["gross_after"] = (marked - marked_reduction) / equity * 100
        return result


def exposure_text(value):
    return "—" if value is None else f"{value:.2f}%"


# Phase 11 Step 8 — manual paper submission only, off unless explicitly armed.
EXECUTION_FLAG = "ALPACA_PAPER_MANUAL_EXECUTION"
EXECUTION_ENABLE_VALUE = "DEV_PAPER_ONLY"
DRAFT_STATE = "_alpaca_manual_draft"
RECEIPT_STATE = "_alpaca_manual_receipt"
DRAFT_SECONDS = 300
CLIENT_ID_PATTERN = re.compile(r"p11s8-[0-9]{8}-(buy|sell)\Z")


class PaperSubmitUncertain(Exception):
    """No confirmed broker record; never automatically retry a POST."""


def execution_enabled():
    value = os.environ.get(EXECUTION_FLAG)
    if value is None:
        try:
            value = st.secrets.get(EXECUTION_FLAG)
        except Exception:
            value = None
    return value == EXECUTION_ENABLE_VALUE


def valid_client_id(client_id):
    if not isinstance(client_id, str) or CLIENT_ID_PATTERN.fullmatch(client_id) is None:
        return False
    try:
        datetime.strptime(client_id.split("-")[1], "%Y%m%d")
        return True
    except ValueError:
        return False


def daily_client_id(side, now=None):
    if side not in ("buy", "sell"):
        raise ValueError("Invalid order side.")
    day = (now or datetime.now(timezone.utc)).astimezone(timezone.utc).strftime("%Y%m%d")
    return f"p11s8-{day}-{side}"


def sanitize_order_record(payload, client_id):
    if (not isinstance(payload, dict) or payload.get("client_order_id") != client_id
        or not isinstance(payload.get("symbol"), str) or not payload["symbol"]
        or not isinstance(payload.get("status"), str) or not payload["status"]):
        raise PaperReadError("Unexpected order record; broker status not confirmed.")
    return {field: _scalar(payload.get(field)) for field in ORDER_FIELDS}


def lookup_paper_order(client_id, key, secret):
    if not valid_client_id(client_id):
        raise PaperReadError("Enter a valid Step 8 client order ID.")
    return read_paper("order_lookup", key, secret, client_id=client_id)


def execution_access(credentials):
    """Server-side guard, checked before revalidation AND immediately before POST."""
    settings = get_settings()
    if not execution_enabled() or not isinstance(credentials, tuple) or len(credentials) != 2:
        return False
    key, secret = credentials
    return (bool(key and secret and settings[CREDENTIALS[2]])
            and hmac.compare_digest(key.encode(), settings[CREDENTIALS[0]].encode())
            and hmac.compare_digest(secret.encode(), settings[CREDENTIALS[1]].encode())
            and authorized(st.session_state.get(AUTH_STATE), settings[CREDENTIALS[2]], time.monotonic()))


@st.cache_resource(show_spinner=False)
def local_execution_guard():
    # One guard across sessions of this running app process. Not a distributed lock.
    return {"lock": threading.Lock(), "attempted": set(), "uncertain": set()}


def account_binding(credentials):
    # Never store credentials in a draft or ledger. Server-only hash for isolation.
    key, secret = credentials
    return hashlib.sha256((key + "\x00" + secret).encode()).hexdigest()


def build_draft(symbol, side, mode, price, size, result, credentials):
    if not result.get("checks") or not all(ok for _, ok, _ in result["checks"]):
        raise ValueError("Preview has not passed all checks.")
    qty = result.get("quantity")
    price, size = preview_inputs(symbol, side, mode, price, size)
    if decimal_number(qty) is None or qty <= 0:
        raise ValueError("No valid preview quantity.")
    return {
        "symbol": symbol, "side": side, "mode": mode,
        "price": dec_text(price), "size": dec_text(size), "quantity": dec_text(qty),
        "client_id": daily_client_id(side), "created": time.monotonic(),
        "nonce": uuid.uuid4().hex, "binding": account_binding(credentials),
    }


def current_draft(draft, symbol, side, mode, price_text, size_text, credentials):
    if not isinstance(draft, dict):
        return False
    try:
        price, size = preview_inputs(symbol, side, mode, price_text, size_text)
        return (0 <= time.monotonic() - draft["created"] <= DRAFT_SECONDS
                and draft["client_id"] == daily_client_id(side) and draft["binding"] == account_binding(credentials)
                and (draft["symbol"], draft["side"], draft["mode"], draft["price"], draft["size"])
                == (symbol, side, mode, dec_text(price), dec_text(size)))
    except (ValueError, KeyError, TypeError):
        return False


def limit_order_payload(draft):
    """Construct only supported limit orders from a frozen, validated draft."""
    symbol, side = draft.get("symbol"), draft.get("side")
    price, qty = decimal_number(draft.get("price")), decimal_number(draft.get("quantity"))
    client_id = draft.get("client_id")
    if (symbol not in PREVIEW_ASSETS or side not in ("buy", "sell")
        or not valid_client_id(client_id) or client_id != daily_client_id(side)
        or price is None or qty is None or min(price, qty) <= 0):
        raise ValueError("Invalid, expired or unsupported limit-order draft.")
    kind = PREVIEW_ASSETS[symbol][1]
    if kind == "us_equity" and qty != qty.to_integral_value():
        raise ValueError("Only whole-share equity orders are supported.")
    return {"symbol": symbol, "side": side, "type": "limit",
            "time_in_force": "day" if kind == "us_equity" else "gtc",
            "qty": dec_text(qty), "limit_price": dec_text(price),
            "client_order_id": client_id}


def clock_open(clock, now=None):
    if not isinstance(clock, dict) or clock.get("is_open") is not True:
        return False
    try:
        ts = datetime.fromisoformat(clock["timestamp"].replace("Z", "+00:00"))
        if ts.tzinfo is None:
            return False
        delta = abs(((now or datetime.now(timezone.utc)) - ts).total_seconds())
        return delta <= 60
    except (TypeError, ValueError, KeyError, AttributeError, OverflowError):
        return False


def record_matches_payload(record, payload):
    sym = payload["symbol"]
    broker_symbol, kind = PREVIEW_ASSETS[sym]
    return (record.get("client_order_id") == payload["client_order_id"]
            and canonical_preview_symbol(record.get("symbol"), kind) == broker_symbol
            and record.get("side") == payload["side"]
            and record.get("type") == "limit"
            and record.get("time_in_force") == payload["time_in_force"]
            and decimal_number(record.get("qty")) == decimal_number(payload["qty"])
            and decimal_number(record.get("limit_price")) == decimal_number(payload["limit_price"]))


def post_paper_limit(draft, credentials, guard, confirmation):
    """Only caller is submit_confirmed_order, under lock, after fresh preflight.

    No retries. A failed/ambiguous response is not proof of non-execution.
    """
    if (confirmation is not True or not execution_access(credentials)
        or not current_draft(draft, draft.get("symbol"), draft.get("side"), draft.get("mode"),
                             draft.get("price"), draft.get("size"), credentials)):
        raise PaperSubmitUncertain("Execution permission or draft no longer valid; no POST attempted.")
    payload = limit_order_payload(draft)
    client_id = payload["client_order_id"]
    # Require a reserved attempt in the shared process guard and active lock.
    if not guard["lock"].locked() or (account_binding(credentials), client_id) not in guard["attempted"]:
        raise PaperSubmitUncertain("Missing execution reservation; no POST attempted.")
    key, secret = credentials
    url = PAPER_ORIGIN + "/v2/orders"
    try:
        request = Request(url, data=json.dumps(payload, separators=(",", ":")).encode("utf-8"),
                          headers={"APCA-API-KEY-ID": key, "APCA-API-SECRET-KEY": secret,
                                   "Accept": "application/json", "Content-Type": "application/json"},
                          method="POST")
        with build_opener(NoRedirect()).open(request, timeout=TIMEOUT_SEC) as response:
            if response.geturl() != url:
                raise PaperSubmitUncertain("Unexpected response URL. Check broker status by client ID.")
            raw = response.read(MAX_RESPONSE_BYTES + 1)
        if len(raw) > MAX_RESPONSE_BYTES:
            raise PaperSubmitUncertain("Unexpected response size. Check broker status by client ID.")
        record = sanitize_order_record(json.loads(raw), client_id)
        if not record_matches_payload(record, payload):
            raise PaperSubmitUncertain("Broker record differs from the confirmed draft. Check order status.")
        return record
    except HTTPError as err:
        # Even 4xx/duplicate responses never trigger a resend. Do not expose raw response.
        raise PaperSubmitUncertain(f"POST not confirmed (HTTP {err.code}). Check the broker record; do not resend.") from None
    except PaperSubmitUncertain:
        raise
    except Exception:
        raise PaperSubmitUncertain("POST response unavailable or invalid. Check the broker record; do not resend.") from None


def submit_confirmed_order(draft, credentials, confirmation):
    """Sole manual execution entry. Re-read the broker state inside a process lock."""
    receipt = {"kind": "blocked", "client_id": draft.get("client_id"),
               "created_utc": datetime.now(timezone.utc), "message": "", "order": None}
    if confirmation is not True or not execution_access(credentials):
        receipt["message"] = "Manual execution is disabled, locked or not explicitly confirmed."
        return receipt
    if not current_draft(draft, draft.get("symbol"), draft.get("side"), draft.get("mode"),
                         draft.get("price"), draft.get("size"), credentials):
        receipt["message"] = "Preview expired or account/inputs changed. Create a new preview."
        return receipt
    try:
        payload = limit_order_payload(draft)
    except ValueError:
        receipt["message"] = "Unsupported or expired order draft."
        return receipt
    guard = local_execution_guard()
    client_id = payload["client_order_id"]
    binding = account_binding(credentials)
    if not guard["lock"].acquire(blocking=False):
        receipt["message"] = "Another paper submission is being checked. No order sent."
        return receipt
    try:
        # Check broker uniqueness before any possible POST. This slot is stable across
        # sessions and app restarts. 404 means no record was returned, not certainty.
        existing = lookup_paper_order(client_id, *credentials)
        if existing is not None:
            receipt.update(kind="existing", order=existing,
                           message="An order already uses today's client ID for this side. No new order sent.")
            return receipt
        if (binding, client_id) in guard["attempted"]:
            receipt.update(kind="uncertain", message="This slot was already attempted in this app process. "
                           "Do not resend. Check the paper broker's order history.")
            return receipt
        # Hold all later execution after an uncertain attempt on this account during
        # this app process, including a different side or a changed UTC date.
        unresolved = sorted(cid for b, cid in guard["uncertain"] if b == binding)
        if unresolved:
            receipt.update(kind="uncertain", message="A prior paper order has an unresolved outcome. "
                           "No new order sent. Check original client ID(s): " + ", ".join(unresolved))
            return receipt
        # Read all policy inputs again, and re-evaluate the exact frozen quantity.
        account, positions, pending, asset, _, _ = read_preview_inputs(draft["symbol"], *credentials)
        fresh = evaluate_preview(draft["symbol"], draft["side"], "quantity", Decimal(payload["limit_price"]),
                                 Decimal(payload["qty"]), account, positions, pending, asset)
        failed = [label for label, ok, _ in fresh["checks"] if not ok]
        if failed or not fresh["checks"] or fresh["quantity"] != decimal_number(payload["qty"]):
            receipt["message"] = "Fresh risk checks blocked submission: " + (", ".join(failed) or "quantity unavailable")
            return receipt
        if PREVIEW_ASSETS[draft["symbol"]][1] == "us_equity":
            clock = read_paper("clock", *credentials)
            if not clock_open(clock):
                receipt["message"] = "Regular US equity session is closed or broker clock unavailable. No order sent."
                return receipt
        # Recheck permission, draft age/day and duplicate immediately before reserving.
        if (not execution_access(credentials) or not current_draft(
            draft, draft["symbol"], draft["side"], draft["mode"], draft["price"], draft["size"], credentials)):
            receipt["message"] = "Access, input or preview expired during fresh checks. No order sent."
            return receipt
        existing = lookup_paper_order(client_id, *credentials)
        if existing is not None:
            receipt.update(kind="existing", order=existing,
                           message="Broker already has this client ID. No new order sent.")
            return receipt
        # Never clear an attempted slot in-process, even if the POST errors.
        guard["attempted"].add((binding, client_id))
        guard["uncertain"].add((binding, client_id))
        receipt.update(kind="uncertain", message="Submission outcome not yet confirmed. Do not resend.")
        # Record before calling the network, so a session rerun won't treat it as unsent.
        st.session_state[RECEIPT_STATE] = receipt.copy()
        try:
            record = post_paper_limit(draft, credentials, guard, confirmation)
        except PaperSubmitUncertain as err:
            receipt["message"] = str(err)
            return receipt
        guard["uncertain"].discard((binding, client_id))
        receipt.update(kind="recorded", order=record,
                       message="Broker returned an order record. Status below is broker-reported; not a fill guarantee.")
        return receipt
    except PaperReadError as err:
        receipt["message"] = "Pre-submission broker read failed; no order sent. " + str(err)
        return receipt
    except Exception:
        # If a slot is reserved, subsequent execution remains frozen as uncertain.
        if (binding, client_id) in guard["uncertain"]:
            receipt.update(kind="uncertain", message="Order response not confirmed. Do not resend; check the broker.")
        else:
            receipt["message"] = "Fresh validation could not complete. No order sent."
        return receipt
    finally:
        guard["lock"].release()


def show_receipt(receipt):
    if not isinstance(receipt, dict):
        return
    kind = receipt.get("kind")
    msg = receipt.get("message", "")
    if kind == "recorded":
        st.success(msg)
    elif kind == "existing":
        st.info(msg)
    elif kind == "uncertain":
        st.error(msg)
        st.warning("This is not a known failed trade. Do not retry or change the ID to work around it. "
                   "Open the Alpaca PAPER dashboard to reconcile the order.")
    else:
        st.warning(msg)
    st.caption("Step 8 client order ID: " + text(receipt.get("client_id")))
    record = receipt.get("order")
    if isinstance(record, dict):
        show_table(orders_frame([record]), "USD",
                   ("Notional", "Avg fill price", "Limit price", "Stop price"), ("Quantity", "Filled qty"))


def show_execution_confirmation(draft, credentials):
    st.markdown("**Confirm paper limit order**")
    try:
        details = limit_order_payload(draft)
    except ValueError:
        st.session_state.pop(DRAFT_STATE, None)
        st.warning("Order draft expired. Create a new preview.")
        return
    # Exact quantity and price, including crypto precision, repeated before submission.
    st.info(f"{details['side'].upper()} {details['qty']} {details['symbol']} · "
            f"limit ${details['limit_price']} · {details['time_in_force'].upper()} · Alpaca PAPER")
    st.caption(f"Client order ID: {details['client_order_id']} · Confirmation expires five minutes after preview. "
               "A limit order may remain open or never fill. Quotes and marketability are not verified.")
    confirm = st.checkbox("I confirm the exact simulated limit order above (PAPER only).",
                          key="alpaca_confirm_" + draft["nonce"], value=False)
    if st.button("Submit confirmed PAPER order", type="primary", disabled=not confirm,
                 key="alpaca_submit_" + draft["nonce"]):
        # Consume the draft immediately. No repeat from a stale confirmation/rerun.
        st.session_state.pop(DRAFT_STATE, None)
        st.session_state.pop(ANALYTICS_STATE, None)
        st.session_state.pop(STRATEGY_STATE, None)
        st.session_state.pop(STRATEGY_REVIEW_STATE, None)
        with st.spinner("Rechecking the broker and submitting at most one paper limit order…"):
            receipt = submit_confirmed_order(draft, credentials, confirm)
        st.session_state[RECEIPT_STATE] = receipt
        st.rerun()


def show_order_status_lookup(credentials):
    receipt = st.session_state.get(RECEIPT_STATE)
    with st.expander("Step 8 order status / recovery", expanded=isinstance(receipt, dict)):
        guard = local_execution_guard()
        # Copy under lock if available; no hold during UI or broker reads.
        if guard["lock"].acquire(blocking=False):
            try:
                unresolved = sorted(cid for b, cid in guard["uncertain"] if b == account_binding(credentials))
            finally:
                guard["lock"].release()
            if unresolved:
                st.warning("Unresolved submission(s) in this app process: " + ", ".join(unresolved))
        if isinstance(receipt, dict):
            show_receipt(receipt)
            if receipt.get("kind") in ("recorded", "existing", "uncertain"):
                st.caption("Refresh the main paper snapshot to update account balances, positions and lists.")
        client_id = st.text_input("Step 8 client order ID", key="alpaca_status_id",
                                  placeholder=daily_client_id("buy"))
        st.caption(f"Today's UTC slots: {daily_client_id('buy')} / {daily_client_id('sell')}. "
                   "Copy the exact ID from your receipt; prior-day IDs can also be queried.")
        if st.button("Check broker order status (GET only)", key="alpaca_status_lookup"):
            try:
                order = lookup_paper_order(client_id.strip(), *credentials)
            except PaperReadError as err:
                st.error(str(err))
                return
            if order is None:
                st.warning("No order record returned for this ID. This does not prove that an uncertain POST failed. "
                           "Do not resend; verify in Alpaca's PAPER order history.")
            else:
                st.success("Broker order record found.")
                show_table(orders_frame([order]), "USD",
                           ("Notional", "Avg fill price", "Limit price", "Stop price"), ("Quantity", "Filled qty"))
                # Resolve the local uncertainty only when the exact order exists at broker.
                guard = local_execution_guard()
                if guard["lock"].acquire(blocking=False):
                    try:
                        guard["uncertain"].discard((account_binding(credentials), client_id.strip()))
                    finally:
                        guard["lock"].release()
                if isinstance(receipt, dict) and receipt.get("client_id") == client_id.strip():
                    st.session_state[RECEIPT_STATE] = dict(receipt, kind="recorded", order=order,
                                                          message="Broker order record retrieved by client ID.")


def show_order_preview(credentials):
    """Read-only preview; separately confirm an unchanged, short-lived draft when armed."""
    with st.expander("Paper order preview & risk checks", expanded=False):
        st.caption("Preview only · hypothetical limit price entered by you · no quoted price, broker validation, or order submission.")
        st.caption("Fixed paper test limits: buy ≤ $1,000 and 1% of equity; per-asset exposure ≤ 5%; "
                   "total exposure ≤ 20%; cash only with a 1% illustrative buffer. "
                   "Sells limited to held quantity; no shorts or pending orders. "
                   "Whole shares for equities; broker-provided crypto increments.")
        a, b = st.columns(2)
        with a:
            symbol = st.selectbox("Asset", list(PREVIEW_ASSETS), key="alpaca_preview_asset")
            side_label = st.radio("Side", ["Buy", "Sell"], horizontal=True, key="alpaca_preview_side")
            side = side_label.lower()
        with b:
            price_text = st.text_input("Hypothetical limit price (USD)", placeholder="Enter limit price",
                                       key="alpaca_preview_price")
            if side == "buy":
                mode_label = st.radio("Size by", ["USD budget", "Quantity"], horizontal=True,
                                      key="alpaca_preview_mode")
                size_mode = "budget" if mode_label == "USD budget" else "quantity"
            else:
                size_mode = "quantity"
            size_text = st.text_input("USD budget (before buffer)" if size_mode == "budget" else "Quantity",
                                      key=f"alpaca_preview_size_{side}_{size_mode}", placeholder="Enter size")
        st.caption("Regular-session equity limit / crypto GTC limit preview. Market hours and executable quote are not checked "
                   "by the preview. Only a separate, enabled and confirmed PAPER submission can send an order.")
        armed = execution_enabled()
        draft = st.session_state.get(DRAFT_STATE)
        if not armed or not current_draft(draft, symbol, side, size_mode, price_text, size_text, credentials):
            st.session_state.pop(DRAFT_STATE, None)
            draft = None
        if not st.button("Preview & validate (no order)", type="primary", key="alpaca_preview_validate"):
            if draft is not None:
                show_execution_confirmation(draft, credentials)
            return
        st.session_state.pop(DRAFT_STATE, None)
        try:
            price, size = preview_inputs(symbol, side, size_mode, price_text, size_text)
        except ValueError as err:
            st.warning(str(err))
            return
        with st.spinner("Reading fresh paper account, holdings, open orders and asset rules…"):
            try:
                account, positions, pending, asset, started, finished = read_preview_inputs(symbol, *credentials)
                result = evaluate_preview(symbol, side, size_mode, price, size, account, positions, pending, asset)
            except PaperReadError as err:
                st.error("Preview blocked: " + str(err))
                return
            except Exception:
                st.error("Preview blocked: required data or calculation unavailable.")
                return
        ready = bool(result["checks"]) and all(ok for _, ok, _ in result["checks"])
        if ready:
            st.success("Passes the local paper test rules · PREVIEW ONLY · no order sent")
        else:
            st.error("Preview blocked by one or more test rules · no order sent")
        st.caption(f"Submitted preview inputs: {side_label} {symbol} · limit {dec_limit(price)} · "
                   f"{'USD budget' if size_mode == 'budget' else 'quantity'} {dec_text(size)} · "
                   f"broker reads {started:%Y-%m-%d %H:%M:%S}–{finished:%H:%M:%S} UTC.")
        cols = st.columns(4)
        card(cols[0], "Preview quantity", dec_text(result["quantity"]), BLUE, "Whole shares or crypto units")
        card(cols[1], "Limit order value", dec_money(result["value"]), PURPLE, "Quantity × entered limit price")
        card(cols[2], "Asset exposure", exposure_text(result["symbol_after"]), BLUE, "Estimated after hypothetical fill")
        card(cols[3], "Total exposure", exposure_text(result["gross_after"]), BLUE, "Share of current reported equity")
        check_frame = pd.DataFrame([{"Check": label, "Result": "PASS" if ok else "BLOCKED", "Details": detail}
                                    for label, ok, detail in result["checks"]])
        try:
            style = check_frame.style.apply(lambda col: col.map(
                lambda status: f"color:{GREEN if status == 'PASS' else RED};font-weight:700"), subset=["Result"])
        except ImportError:
            style = check_frame
        st.dataframe(style, hide_index=True, use_container_width=True)
        if side == "buy":
            st.caption(f"Estimated cash needed (including test buffer): {dec_money(result['cash_required'])} · "
                       f"Cash-only capacity: {dec_money(result['cash_available'])}.")
        else:
            st.caption(f"Current long quantity: {dec_text(result['held_qty'])}. Limit value does not include fees.")
        st.caption("A pass is a local arithmetic/policy result at the time of these non-atomic reads, not Alpaca order acceptance. "
                   "Exposure uses current reported equity and marks plus hypothetical buy value; "
                   "sales reduce exposure at the current mark. Prices, holdings, fees and restrictions may change. "
                   "The preview itself never sends an order.")
        if ready and armed and execution_access(credentials):
            draft = build_draft(symbol, side, size_mode, price, size, result, credentials)
            st.session_state[DRAFT_STATE] = draft
            show_execution_confirmation(draft, credentials)


# Phase 11 Step 9: independent, read-only portfolio reporting, session-local.
ANALYTICS_STATE = "_alpaca_paper_analytics"
HISTORY_RANGES = {
    "24 hours · 5 min": ("1D", "5Min"),
    "7 days · hourly": ("1W", "1H"),
    "30 days · daily": ("1M", "1D"),
    "3 months · daily": ("3M", "1D"),
}
ACTIVITY_FIELDS = ("id", "activity_type", "symbol", "side", "qty", "price",
                   "transaction_time", "type", "order_id", "date", "net_amount",
                   "status", "activity_sub_type")
ACTIVITY_PAGE_SIZE = 100
ACTIVITY_MAX_PAGES = 5
ACTIVITY_TOKEN_PATTERN = re.compile(r"[A-Za-z0-9:._-]{1,160}\Z")
# JNLC is explicitly a cash journal, not a securities transfer.
# JNL (ambiguous) and JNLS (stock journal) remain blocked for FIFO.
# https://docs.alpaca.markets/us/docs/account-activities
KNOWN_CASH_ONLY = {"CSD", "CSW", "CSR", "DIV", "DIVFEE", "INT", "FEE", "CFEE", "JNLC"}
QTY_TOLERANCE = Decimal("0.000000001")


def valid_activity_token(token):
    return isinstance(token, str) and ACTIVITY_TOKEN_PATTERN.fullmatch(token) is not None


def sanitize_analytics_response(name, payload):
    if name == "portfolio_history":
        if not isinstance(payload, dict):
            raise PaperReadError("Invalid portfolio history response.")
        fields = ("timestamp", "equity", "profit_loss", "profit_loss_pct")
        if any(not isinstance(payload.get(k), list) for k in fields):
            raise PaperReadError("Portfolio-history arrays unavailable.")
        n = len(payload["timestamp"])
        if n > 2000 or any(len(payload[k]) != n for k in fields):
            raise PaperReadError("Invalid portfolio-history lengths.")
        result = {k: [_scalar(v) for v in payload[k]] for k in fields}
        result.update({k: _scalar(payload.get(k)) for k in ("timeframe", "base_value", "base_value_asof")})
        return result
    if name == "analytics_activities":
        if not isinstance(payload, list) or len(payload) > ACTIVITY_PAGE_SIZE:
            raise PaperReadError("Invalid account activity page.")
        for row in payload:
            if (not isinstance(row, dict) or not valid_activity_token(row.get("id"))
                or not isinstance(row.get("activity_type"), str) or not row["activity_type"]):
                raise PaperReadError("Invalid account activity record.")
        return [{k: _scalar(row.get(k)) for k in ACTIVITY_FIELDS} for row in payload]
    raise PaperReadError("Unknown analytics response.")


def get_activity_history(credentials):
    """Read from newest to oldest, bounded pages. No false complete-history claims."""
    rows, seen = [], set()
    token = None
    for _ in range(ACTIVITY_MAX_PAGES):
        try:
            page = read_paper("analytics_activities", *credentials, page_token=token)
        except PaperReadError as err:
            return rows, False, str(err)
        if any(row["id"] in seen for row in page) or len({r["id"] for r in page}) != len(page):
            return rows, False, "Duplicate activity ID during pagination. Reload before interpreting totals."
        rows.extend(page)
        seen.update(row["id"] for row in page)
        if len(page) < ACTIVITY_PAGE_SIZE:
            return rows, True, None
        token = page[-1]["id"]
    return rows, False, "Activity scan capped at 500 records. Earlier activity may be missing."


def load_analytics(range_label, credentials):
    if range_label not in HISTORY_RANGES:
        raise PaperReadError("Unknown reporting range.")
    result = {"range": range_label, "binding": account_binding(credentials), "errors": {},
              "history": None, "activities": [], "complete": False, "positions": None}
    result["started"] = datetime.now(timezone.utc)
    try:
        result["history"] = read_paper("portfolio_history", *credentials, history_range=range_label)
    except PaperReadError as err:
        result["errors"]["history"] = str(err)
    rows, complete, issue = get_activity_history(credentials)
    result["activities"], result["complete"] = rows, complete
    if issue:
        result["errors"]["activities"] = issue
    try:
        result["positions"] = read_paper("positions", *credentials)
        result["positions_read"] = datetime.now(timezone.utc)
    except PaperReadError as err:
        result["errors"]["positions"] = str(err)
    result["finished"] = datetime.now(timezone.utc)
    return result


def activity_symbol(value):
    """Canonicalize only supported USD crypto pairs; retain ordinary equity symbols."""
    if not isinstance(value, str) or not value.strip():
        return None
    v = value.strip().upper()
    for name, (legacy, kind) in PREVIEW_ASSETS.items():
        if kind == "crypto" and v in (legacy, name):
            return name
    # Unknown slash pairs and unknown crypto-looking USD symbols are not guessed.
    if "/" in v or v.endswith("USD"):
        return None
    if re.fullmatch(r"[A-Z][A-Z0-9.\-]{0,15}", v):
        return v
    return None


def utc_stamp(value):
    if not isinstance(value, str) or not value or len(value) > 80:
        return None
    try:
        ts = datetime.fromisoformat(value.replace("Z", "+00:00"))
        return ts.astimezone(timezone.utc) if ts.tzinfo is not None else None
    except (ValueError, OverflowError):
        return None


def history_frame(history, now):
    """No invented balances, no forward-fill; remove leading unfunded zeros only."""
    rows = []
    if history is None:
        return pd.DataFrame(), False
    invalid = False
    for stamp, equity, pnl, pnl_pct in zip(history["timestamp"], history["equity"],
                                           history["profit_loss"], history["profit_loss_pct"]):
        if isinstance(stamp, bool) or not isinstance(stamp, int):
            invalid = True
            continue
        try:
            ts = datetime.fromtimestamp(stamp, timezone.utc)
        except (ValueError, OverflowError, OSError):
            invalid = True
            continue
        if ts.year < 2000 or ts > now:
            invalid = True
            continue
        eq, pl, pct = (num(v) for v in (equity, pnl, pnl_pct))
        # A null equity remains a gap. Nonfinite or invalid values are never zeros.
        if any(v is not None and parsed is None for v, parsed in ((equity, eq), (pnl, pl), (pnl_pct, pct))):
            invalid = True
        rows.append({"Time (UTC)": ts, "Equity": float(eq) if eq is not None else None,
                     "Broker P/L": float(pl) if pl is not None else None,
                     "Broker P/L %": float(pct * 100) if pct is not None else None})
    if not rows:
        return pd.DataFrame(), invalid
    d = pd.DataFrame(rows).sort_values("Time (UTC)")
    if d["Time (UTC)"].duplicated().any():
        return pd.DataFrame(), True
    d = d.reset_index(drop=True)
    # API can return leading zero values before funding; do not treat them as returns.
    positive = d.index[d["Equity"].gt(0)]
    if len(positive):
        first = positive[0]
        prior = d.loc[:first-1, "Equity"] if first else d.iloc[:0]["Equity"]
        if prior.fillna(0).eq(0).all():
            d = d.iloc[first:].reset_index(drop=True)
    return d, invalid


def fee_activity_rows(activities):
    """Amounts are broker-reported or converted with the activity's own price.
    Never estimate unposted fees or value them with today's price.
    """
    rows, adjustments = [], {}
    for row in activities:
        if row.get("activity_type") not in ("CFEE", "FEE"):
            continue
        kind = row["activity_type"]
        raw_qty = decimal_number(row.get("qty"))
        price = decimal_number(row.get("price"))
        cash = decimal_number(row.get("net_amount"))
        symbol = activity_symbol(row.get("symbol"))
        status = row.get("status")
        # Non-trade entries explicitly marked executed are included in totals.
        posted = isinstance(status, str) and status.lower() == "executed"
        fee = None
        method = "Unpriced / amount missing"
        if kind == "FEE" and cash is not None:
            fee, method = -cash, "USD net amount"
        elif kind == "CFEE":
            if cash is not None and cash != 0:
                fee, method = -cash, "USD net amount (not converted again)"
            elif (cash == 0 and raw_qty is not None and raw_qty != 0
                  and symbol is not None and symbol.endswith("/USD")):
                if price is not None and price > 0:
                    fee, method = -(raw_qty * price), "Asset quantity × activity price (USD equivalent)"
                if posted:
                    # Broker CFEE for a USD pair; non-dollar fee is charged in the credited coin.
                    adjustments[symbol] = adjustments.get(symbol, Decimal(0)) + raw_qty
        rows.append({"Date": text(row.get("date")), "Type": kind, "Asset": text(row.get("symbol")),
                     "Status": text(status), "Reported qty": raw_qty, "USD net amount": cash,
                     "Activity price": price, "Fee USD equivalent": fee,
                     "Method": method, "Posted": posted})
    return rows, adjustments


def fill_records(activities):
    rows, invalid = [], []
    for a in activities:
        if a.get("activity_type") != "FILL":
            continue
        symbol = activity_symbol(a.get("symbol"))
        q, p, when = decimal_number(a.get("qty")), decimal_number(a.get("price")), utc_stamp(a.get("transaction_time"))
        side, oid, typ = a.get("side"), a.get("order_id"), a.get("type")
        if (symbol is None or q is None or q <= 0 or p is None or p <= 0
            or when is None or side not in ("buy", "sell") or not isinstance(oid, str) or not oid
            or typ not in ("fill", "partial_fill")):
            invalid.append(a.get("id", "unknown"))
            continue
        rows.append({"symbol": symbol, "qty": q, "price": p, "when": when,
                     "side": side, "order_id": oid, "type": typ, "id": a["id"]})
    return sorted(rows, key=lambda x: (x["when"], x["id"])), len(invalid)


def gross_fifo(fills):
    """Execution-only FIFO, BEFORE fees and other adjustments. Group sells by order.

    Never use the cumulative quantity field as an execution quantity. A partial
    fill contributes to matched P/L but not the completed-sell win/loss count.
    """
    lots, sells, gross_qty = {}, {}, {}
    unmatched = False
    ambiguous = False
    times = {}
    for f in fills:
        key = (f["symbol"], f["when"])
        if key in times and times[key] != f["side"]:
            ambiguous = True
        times[key] = f["side"]
        symbol, qty, price = f["symbol"], f["qty"], f["price"]
        gross_qty[symbol] = gross_qty.get(symbol, Decimal(0)) + (qty if f["side"] == "buy" else -qty)
        queue = lots.setdefault(symbol, [])
        if f["side"] == "buy":
            queue.append([qty, price])
            continue
        oid = f["order_id"]
        sell = sells.setdefault(oid, {"symbol": symbol, "when": f["when"], "qty": Decimal(0),
                                     "proceeds": Decimal(0), "basis": Decimal(0),
                                     "matched": Decimal(0), "complete": False})
        if sell["symbol"] != symbol:
            ambiguous = True
        sell["when"] = max(sell["when"], f["when"])
        sell["qty"] += qty
        sell["proceeds"] += qty * price
        sell["complete"] = sell["complete"] or f["type"] == "fill"
        remaining = qty
        while remaining > 0 and queue:
            lot_qty, buy_price = queue[0]
            used = min(remaining, lot_qty)
            remaining -= used
            sell["matched"] += used
            sell["basis"] += used * buy_price
            queue[0][0] -= used
            if queue[0][0] == 0:
                queue.pop(0)
        if remaining > 0:
            unmatched = True
    results = []
    for sell in sells.values():
        sell["gross_pl"] = sell["proceeds"] - sell["basis"] if sell["matched"] == sell["qty"] else None
        results.append(sell)
    return results, gross_qty, unmatched, ambiguous


def reconcile_quantities(gross_qty, fee_qty, positions):
    if positions is None:
        return None, False
    actual = {}
    for p in positions:
        symbol = activity_symbol(p.get("symbol"))
        qty = decimal_number(p.get("qty"))
        if (symbol is None or qty is None or qty < 0 or p.get("side") != "long"
            or p.get("asset_class") not in ("crypto", "us_equity") or symbol in actual
            or (symbol.endswith("/USD") != (p.get("asset_class") == "crypto"))):
            return None, False
        actual[symbol] = qty
    rows = []
    matched = True
    for symbol in sorted(set(gross_qty) | set(fee_qty) | set(actual)):
        gross = gross_qty.get(symbol, Decimal(0))
        adj = fee_qty.get(symbol, Decimal(0))
        expected = gross + adj
        held = actual.get(symbol, Decimal(0))
        delta = held - expected
        ok = abs(delta) <= QTY_TOLERANCE
        matched = matched and ok
        rows.append({"Asset": symbol, "Gross fill qty": gross, "Posted coin fee qty": adj,
                     "Expected qty after posted fees": expected, "Broker position qty": held,
                     "Difference": delta, "Check": "Matched" if ok else "Unreconciled"})
    return rows, matched


def calculate_analytics(data):
    """No net realized claims: incomplete or nonstandard history is fail-closed."""
    with localcontext() as ctx:
        ctx.prec = 60
        fills, invalid_fills = fill_records(data["activities"])
        fees, fee_qty = fee_activity_rows(data["activities"])
        sells, gross_qty, unmatched, ambiguous = gross_fifo(fills)
        reconciliation, reconciled = reconcile_quantities(gross_qty, fee_qty, data["positions"])
        adjustments = sorted({a["activity_type"] for a in data["activities"]
                              if a["activity_type"] not in KNOWN_CASH_ONLY | {"FILL"}})
        usable = (data["complete"] and not invalid_fills and not unmatched and not ambiguous
                  and not adjustments and reconciliation is not None)
        # If equities do not reconcile, or if any crypto discrepancy is larger than
        # a small fee-sized difference, do not publish aggregate FIFO results.
        # Even fee-sized discrepancies do not prove fees; surface them explicitly.
        if reconciliation is not None:
            for row in reconciliation:
                if row["Check"] == "Matched":
                    continue
                gross_buys = sum((f["qty"] for f in fills if f["symbol"] == row["Asset"] and f["side"] == "buy"), Decimal(0))
                possible_fee_gap = (row["Asset"].endswith("/USD") and row["Difference"] < 0
                                    and gross_buys > 0 and abs(row["Difference"]) <= gross_buys * Decimal("0.01"))
                if not possible_fee_gap:
                    usable = False
        # Crypto asset fees consume units. When multiple buy prices are present,
        # execution-only FIFO might consume lots that no longer exist; still gross
        # execution matching only, never tax basis or net realized P/L.
        completed = [s for s in sells if s["complete"] and s["gross_pl"] is not None]
        total_pl = sum((s["gross_pl"] for s in sells if s["gross_pl"] is not None), Decimal(0)) if usable else None
        wins = sum(s["gross_pl"] > 0 for s in completed) if usable else None
        known_fees = [r["Fee USD equivalent"] for r in fees if r["Posted"] and r["Fee USD equivalent"] is not None]
        fee_total = sum(known_fees, Decimal(0)) if known_fees else None
        unresolved_fees = sum(not r["Posted"] or r["Fee USD equivalent"] is None for r in fees)
        by_asset = {}
        if usable:
            for s in sells:
                if s["gross_pl"] is not None:
                    by_asset[s["symbol"]] = by_asset.get(s["symbol"], Decimal(0)) + s["gross_pl"]
        return {"fills": fills, "fees": fees, "fee_total": fee_total, "unresolved_fees": unresolved_fees,
                "sells": sells, "completed": completed, "gross_pl": total_pl, "wins": wins,
                "usable": usable, "unmatched": unmatched, "invalid_fills": invalid_fills,
                "ambiguous": ambiguous, "adjustments": adjustments,
                "reconciliation": reconciliation, "reconciled": reconciled, "by_asset": by_asset}


def analytics_table(rows):
    if not rows:
        return
    # Preserve numeric precision for tiny crypto quantities, no binary float display.
    # Decimal columns are rendered as precise strings, not sortable numeric quotes.
    st.dataframe(pd.DataFrame([{k: dec_text(v) if isinstance(v, Decimal) else "—" if v is None else v
                                for k, v in row.items()} for row in rows]),
                 hide_index=True, use_container_width=True)


def fmt_analytics_money(value):
    return money(value, signed=True)


def analytics_percent(value):
    n = num(value)
    if n is None:
        return "—"
    if n == 0:
        return "0.00%"
    return f"{n:+.6f}%" if abs(n) < 0.01 else percent(n)


def render_equity(data):
    if "history" in data["errors"]:
        st.warning("Equity history unavailable: " + data["errors"]["history"])
        return
    d, invalid = history_frame(data["history"], data["finished"])
    if invalid:
        st.warning("History contains invalid or duplicate timestamps/values; invalid points were omitted or the series rejected.")
    if d.empty or not d["Equity"].notna().any():
        st.info("No usable portfolio equity history returned for this range yet.")
        return
    valid = d.dropna(subset=["Equity"])
    first, last = valid.iloc[0], valid.iloc[-1]
    change = last["Equity"] - first["Equity"]
    change_pct = 100 * change / first["Equity"] if first["Equity"] > 0 and len(valid) >= 2 else None
    cols = st.columns(3)
    card(cols[0], "Latest historical equity", money(last["Equity"]), BLUE,
         f"{last['Time (UTC)']:%Y-%m-%d %H:%M} UTC interval start")
    card(cols[1], "Equity change in range", money(change if len(valid) >= 2 else None, signed=True),
         amount_color(change), "Includes cash flows; not realized P/L")
    card(cols[2], "Raw equity change %", analytics_percent(change_pct), amount_color(change_pct),
         "Not a cash-flow-adjusted return")
    fig = go.Figure(go.Scatter(x=d["Time (UTC)"], y=d["Equity"], mode="lines+markers" if len(valid) <= 2 else "lines",
                               line=dict(color=BLUE, width=2.6), connectgaps=False,
                               fill="tozeroy" if valid["Equity"].min() == 0 else "none",
                               hovertemplate="%{x|%Y-%m-%d %H:%M} UTC<br>$%{y:,.2f}<extra></extra>"))
    fig.update_layout(height=325, margin=dict(l=5,r=10,t=10,b=40),
                      xaxis=dict(title=None), yaxis=dict(title="Paper equity (USD)", tickprefix="$", tickformat=",.2f"),
                      showlegend=False)
    st.plotly_chart(fig, use_container_width=True, key="alpaca_portfolio_equity_history")
    st.caption("Alpaca historical interval values, not the live account snapshot. Leading unfunded zero/null "
               "points before the first positive equity value may be omitted; missing values are not filled. "
               "Daily broker intervals may omit non-equity market days.")
    if pd.notna(last["Broker P/L"]):
        st.caption(f"Broker P/L at latest historical point: {money(last['Broker P/L'], signed=True)} "
                   f"({analytics_percent(last['Broker P/L %'])}); broker baseline: {money(data['history'].get('base_value'))}. "
                   "Not separately verified as a cash-flow-adjusted investment return.")


def render_trade_analytics(data):
    a = calculate_analytics(data)
    if "activities" in data["errors"]:
        st.warning("Activity scan incomplete: " + data["errors"]["activities"])
    if "positions" in data["errors"]:
        st.warning("Holdings reconciliation unavailable: " + data["errors"]["positions"])
    st.caption(f"Activity scope: {len(data['activities'])} broker records returned; "
               f"{'pagination reached the end' if data['complete'] else 'partial history'}. "
               "Trade analytics use returned account history, independently of the selected equity-chart range.")
    cols = st.columns(4)
    gross = a["gross_pl"]
    card(cols[0], "Gross FIFO sell P/L", fmt_analytics_money(gross), amount_color(gross),
         "Execution-only estimate, before fees" if a["usable"] else "Withheld: history or inventory not usable")
    card(cols[1], "Recorded account fees", fmt_analytics_money(a["fee_total"]), AMBER,
         "Known posted USD / USD-equivalent fee records" if a["fee_total"] is not None else "No priced posted fee activity returned")
    card(cols[2], "Completed sell orders", str(len(a["completed"])) if a["usable"] else "—", BLUE,
         "Aggregated fill activities, not completed round trips")
    wins = a["wins"]
    count = len(a["completed"])
    win_label = f"{100 * wins / count:.1f}%" if wins is not None and count >= 10 else "Pending"
    card(cols[3], "Gross sell win rate", win_label, PURPLE,
         f"{wins}/{count} positive · min 10 sell orders" if wins is not None and count else "Insufficient matched completed sells")
    if not a["usable"]:
        st.warning("Realized estimate withheld: incomplete or incompatible history, missing holdings, unmatched sells, "
                   "ambiguous fill order, or inventory discrepancy. Do not treat unavailable P/L as zero.")
    cash_journal_count = sum(r.get("activity_type") == "JNLC" for r in data["activities"])
    if cash_journal_count:
        st.caption(f"{cash_journal_count} cash journal record(s) excluded from gross matched trade P/L. "
                   "Cash journals may affect equity but do not create buy/sell lots.")
    if a["adjustments"]:
        st.caption("Nonstandard account activity types requiring review: " + ", ".join(a["adjustments"]))
    if a["invalid_fills"]:
        st.caption(f"Invalid/unsupported fills: {a['invalid_fills']}.")
    if a["unmatched"]:
        st.caption("One or more sells lack sufficient earlier buy fills.")
    if a["ambiguous"]:
        st.caption("Same-timestamp opposite-side fills or inconsistent sell order grouping prevent reliable FIFO matching.")
    if not a["reconciled"] and a["reconciliation"] is not None:
        st.warning("Fill quantities and posted coin fees do not fully reconcile with broker holdings. "
                   "Possible fee timing or other activity; gross sell P/L, if shown, is provisional.")
    st.caption("Fee coverage may be incomplete even if some fees are recorded. Unposted or unpriced fees are not counted as zero. "
               "Crypto fee activities may be posted after the trading day.")
    st.caption("FIFO matches sell fills to prior gross buy fills. Crypto asset fees, basis adjustments, "
               "dividends and cash flows are not allocated to lots. Do not subtract aggregate fees from gross sell P/L "
               "to infer net realized P/L; fee attribution and net realized return are not yet established.")
    if a["by_asset"]:
        labels = list(a["by_asset"])
        vals = [float(a["by_asset"][s]) for s in labels]
        fig = go.Figure(go.Bar(x=labels, y=vals, marker_color=[amount_color(v) for v in vals],
                               text=[money(v, signed=True) for v in vals], textposition="auto",
                               hovertemplate="%{x}<br>$%{y:.4f}<extra></extra>"))
        fig.update_layout(height=245, margin=dict(l=5,r=10,t=8,b=35),
                          yaxis=dict(title="Gross matched sell P/L (USD)", zeroline=True), showlegend=False)
        st.plotly_chart(fig, use_container_width=True, key="alpaca_gross_per_asset")
    completed_tab, fees_tab, reconcile_tab, fills_tab = st.tabs(
        ["Matched sell orders", "Account fees", "Quantity reconciliation", "Fill history"])
    with completed_tab:
        if a["sells"]:
            analytics_table([{"Latest fill (UTC)": s["when"], "Asset": s["symbol"], "Sell qty": s["qty"],
                              "Matched qty": s["matched"], "Gross proceeds": s["proceeds"],
                              "Gross FIFO basis": s["basis"] if a["usable"] and s["gross_pl"] is not None else None,
                              "Gross FIFO P/L": s["gross_pl"] if a["usable"] else None,
                              "Order complete": "Yes" if s["complete"] else "Not confirmed"}
                             for s in reversed(a["sells"])])
        else:
            st.info("No sell orders in usable returned fill records.")
    with fees_tab:
        if a["fees"]:
            analytics_table(a["fees"])
        else:
            st.info("No CFEE or FEE activities returned yet. This does not establish zero trading fees.")
        st.caption("USD equivalents of non-USD fees use the activity's own reported price when available. "
                   "Positive fee means charge, negative means credit. Unpriced or unexecuted records stay visible.")
    with reconcile_tab:
        if a["reconciliation"] is None:
            st.info("Reconciliation unavailable for the returned holdings.")
        elif not a["reconciliation"]:
            st.info("No holdings or fill quantities to reconcile.")
        else:
            analytics_table(a["reconciliation"])
            st.caption("Expected quantity = gross buys − gross sells + signed posted non-USD CFEE quantities. "
                       "This is a quantity check only, not a basis or cash reconciliation.")
    with fills_tab:
        if a["fills"]:
            analytics_table([{"Fill time (UTC)": f["when"], "Asset": f["symbol"], "Side": f["side"],
                              "Quantity": f["qty"], "Price": f["price"], "Gross fill value": f["qty"] * f["price"],
                              "Fill type": f["type"]} for f in reversed(a["fills"])])
        else:
            st.info("No valid fill records returned.")


def show_portfolio_analytics(credentials):
    st.subheader("Paper portfolio performance")
    a, b = st.columns([3, 1])
    with a:
        range_label = st.selectbox("Equity history range", list(HISTORY_RANGES),
                                   key="alpaca_performance_range")
    with b:
        refresh = st.button("Load / refresh analytics", key="alpaca_performance_refresh", use_container_width=True)
    data = st.session_state.get(ANALYTICS_STATE)
    if (not isinstance(data, dict) or data.get("range") != range_label
        or data.get("binding") != account_binding(credentials)):
        st.session_state.pop(ANALYTICS_STATE, None)
        data = None
    if refresh:
        st.session_state.pop(ANALYTICS_STATE, None)
        with st.spinner("Reading portfolio history, account activities and holdings…"):
            try:
                data = load_analytics(range_label, credentials)
            except Exception:
                st.warning("Could not load analytics. No previous analytics are substituted.")
                return
        st.session_state[ANALYTICS_STATE] = data
    if data is None:
        st.caption("Load equity history, fees and completed sell analysis directly from Alpaca. "
                   "Read-only; no database storage.")
        return
    st.caption(f"Analytics reads: {data['started']:%Y-%m-%d %H:%M:%S}–{data['finished']:%H:%M:%S} UTC. "
               "On-demand, non-atomic broker requests; refresh after any paper trade.")
    render_equity(data)
    st.subheader("Trade results & fee reconciliation")
    render_trade_analytics(data)


# Phase 11 Step 10: deterministic, unvalidated research signals, no execution.
STRATEGY_STATE = "_alpaca_strategy_scan"
STRATEGY_REVIEW_STATE = "_alpaca_strategy_review"
STRATEGY_FRESH_SECONDS = 600
STRATEGY_BUDGET = Decimal("500")
STRATEGY_MODEL = "Daily trend & momentum v1"
STRATEGY_ET = ZoneInfo("America/New_York")
STRATEGY_CORE = ("BTC/USD", "ETH/USD", "SOL/USD", "XRP/USD", "LINK/USD", "DIS", "AAPL",
                 "MSFT", "NVDA", "AMZN", "TSLA", "SPY", "QQQ", "GLD")
STRATEGY_SCOPES = {
    "Core watchlist (14)": STRATEGY_CORE,
    "All watchlist assets (32)": tuple(PREVIEW_ASSETS),
    "Crypto (8)": tuple(s for s, (_, k) in PREVIEW_ASSETS.items() if k == "crypto"),
    "US stocks & ETFs (24)": tuple(s for s, (_, k) in PREVIEW_ASSETS.items() if k == "us_equity"),
}
STRATEGY_FACTORS = ("Close vs SMA50", "SMA20 vs SMA50", "SMA50 vs SMA200",
                    "5-bar momentum", "20-bar momentum")


def calendar_bounds(now):
    end = now.astimezone(STRATEGY_ET).date() - timedelta(days=1)
    return end - timedelta(days=550), end


def sanitize_strategy_calendar(payload, start, end):
    if not isinstance(payload, list) or not payload or len(payload) > 551:
        raise PaperReadError("US market calendar unavailable or invalid.")
    days = []
    for row in payload:
        if not isinstance(row, dict) or not isinstance(row.get("date"), str):
            raise PaperReadError("Invalid US market calendar record.")
        try:
            day = date.fromisoformat(row["date"])
        except ValueError:
            raise PaperReadError("Invalid US market calendar date.") from None
        if not start <= day <= end or day.weekday() >= 5 or day in days:
            raise PaperReadError("Unexpected or duplicate US market session date.")
        days.append(day)
    days.sort()
    if len(days) < 200 or (end-days[-1]).days > 7:
        raise PaperReadError("Incomplete US market calendar; equity signals withheld.")
    return days


def strategy_expected_dates(symbol, now, session_days):
    if symbol not in PREVIEW_ASSETS:
        return None
    if PREVIEW_ASSETS[symbol][1] == "crypto":
        # Crypto: latest completed UTC day; never current, potentially partial bar.
        end = now.astimezone(timezone.utc).date() - timedelta(days=1)
        return pd.date_range(end=end, periods=200, freq="D")
    start, end = calendar_bounds(now)
    if not session_days or len(session_days) < 200:
        return None
    if (len(set(session_days)) != len(session_days) or
            any(not isinstance(d, date) or d < start or d > end or d.weekday() >= 5 for d in session_days)):
        return None
    days = sorted(session_days)
    if (end-days[-1]).days > 7:
        return None
    return pd.DatetimeIndex(days[-200:])


def yahoo_symbol(symbol):
    return symbol.replace("/", "-") if PREVIEW_ASSETS[symbol][1] == "crypto" else symbol


def strategy_field(raw, ticker, field, requested):
    if not isinstance(raw, pd.DataFrame) or raw.empty:
        return None
    if isinstance(raw.columns, pd.MultiIndex):
        matches = [i for i, col in enumerate(raw.columns) if field in col and ticker in col]
    else:
        matches = [i for i, col in enumerate(raw.columns) if col == field] if requested == (ticker,) else []
    if len(matches) != 1:
        return None
    v = pd.to_numeric(raw.iloc[:, matches[0]], errors="coerce")
    try:
        idx = pd.DatetimeIndex(pd.to_datetime(v.index, errors="coerce"))
        if idx.tz is not None:
            idx = idx.tz_localize(None)
        idx = idx.normalize()
    except (ValueError, TypeError, OverflowError):
        return None
    if idx.hasnans or idx.duplicated().any():
        return None
    return pd.Series(v.to_numpy(), index=idx).sort_index()


def strategy_factor_score(c):
    """Five signed factors, shared by current and historical research."""
    if len(c) != 200:
        return None
    last = float(c.iloc[-1])
    ma20, ma50, ma200 = (float(c.iloc[-n:].mean()) for n in (20, 50, 200))
    m5, m20 = (last / float(c.iloc[-n-1]) - 1 for n in (5, 20))
    vals = (last-ma50, ma20-ma50, ma50-ma200, m5, m20)
    if not all(math.isfinite(v) for v in vals):
        return None
    factors = [(label, 20 if v > 0 else -20 if v < 0 else 0) for label, v in zip(STRATEGY_FACTORS, vals)]
    total = sum(p for _, p in factors)
    signal = "BUY" if total >= 60 else "SELL" if total <= -60 else "HOLD"
    return {"score":total,"signal":signal,"factors":factors,
            "metrics":{"SMA20":ma20,"SMA50":ma50,"SMA200":ma200,"5-bar %":m5*100,"20-bar %":m20*100}}


def strategy_signal(raw, symbol, requested, now, calendar):
    expected = strategy_expected_dates(symbol, now, calendar)
    row = {"symbol": symbol, "reference": None, "bar_date": None, "expected": None,
           "score": None, "signal": "UNAVAILABLE", "reason": "Expected daily sessions unavailable.",
           "factors": [], "metrics": {}}
    if expected is None:
        return row
    row["expected"] = expected[-1].date().isoformat()
    ticker = yahoo_symbol(symbol)
    raw_close = strategy_field(raw, ticker, "Close", requested)
    adj = raw_close if PREVIEW_ASSETS[symbol][1] == "crypto" else strategy_field(raw, ticker, "Adj Close", requested)
    if raw_close is None or adj is None:
        row["reason"] = "Required ticker-specific close/adjusted close unavailable."
        return row
    eligible = raw_close.loc[raw_close.index <= expected[-1]].dropna()
    if len(eligible):
        row["bar_date"] = eligible.index[-1].date().isoformat()
    c = adj.reindex(expected)
    rc = raw_close.reindex(expected)
    # No fallback date and no forward filling; all 200 required scheduled bars must exist.
    if not all(num(x) is not None and 0 < float(x) <= float(MAX_NUMBER) for x in list(c) + list(rc)):
        row["reason"] = "Missing or invalid price in required 200 completed sessions; no signal."
        return row
    ref = float(rc.iloc[-1])
    outcome = strategy_factor_score(c)
    if outcome is None or ref <= 0:
        row["reason"] = "Nonfinite indicator; no signal."
        return row
    row.update(outcome)
    row.update(reference=ref, bar_date=row["expected"],
               reason="All 200 calendar-aligned bars present (source not independently verified).")
    return row


def run_strategy_scan(scope, credentials):
    if scope not in STRATEGY_SCOPES:
        raise ValueError("Unknown scan scope.")
    symbols = STRATEGY_SCOPES[scope]
    started = datetime.now(timezone.utc)
    calendar, calendar_issue = None, None
    if any(PREVIEW_ASSETS[s][1] == "us_equity" for s in symbols):
        try:
            calendar = read_paper("strategy_calendar", *credentials)
        except PaperReadError as err:
            calendar_issue = str(err)
    requested = tuple(yahoo_symbol(s) for s in symbols)
    try:
        # Lazy import: existing trading desk still loads if provider/package unavailable.
        import yfinance as yf
        raw = yf.download(list(requested), period="2y", interval="1d", auto_adjust=False,
                          group_by="ticker", ignore_tz=True, progress=False, threads=4, timeout=12)
    except Exception:
        raw = None
    finished = datetime.now(timezone.utc)
    rows = [strategy_signal(raw, s, requested, started, calendar) for s in symbols]
    rows.sort(key=lambda r: (r["score"] is None, -(r["score"] or 0), r["symbol"]))
    return {"scope": scope, "binding": account_binding(credentials), "started": started,
            "finished": finished, "nonce": uuid.uuid4().hex, "rows": rows, "calendar_issue": calendar_issue}


def strategy_scan_usable(scan, credentials, now):
    if not isinstance(scan, dict) or scan.get("binding") != account_binding(credentials):
        return False
    started, finished = scan.get("started"), scan.get("finished")
    if not isinstance(started, datetime) or not isinstance(finished, datetime):
        return False
    # Reject cross-day scans or expired results. No prior result reused after an error.
    return (0 <= (now-started).total_seconds() <= STRATEGY_FRESH_SECONDS
            and started <= finished <= now
            and started.date() == now.date()
            and started.astimezone(STRATEGY_ET).date() == now.astimezone(STRATEGY_ET).date())


def strategy_proposal(row, account, positions, pending, asset):
    """One independent hypothetical test, never a submission draft or live order."""
    symbol, side = row.get("symbol"), str(row.get("signal", "")).lower()
    if symbol not in PREVIEW_ASSETS or side not in ("buy", "sell") or row.get("score") is None:
        return {"blocked": "No actionable research signal."}
    ref = num(row.get("reference"))
    if ref is None or ref <= 0 or not isinstance(positions, list) or not isinstance(asset, dict):
        return {"blocked": "Required reference or broker data unavailable."}
    broker_symbol, kind = PREVIEW_ASSETS[symbol]
    matching = [p for p in positions if isinstance(p, dict) and p.get("asset_class") == kind
                and canonical_preview_symbol(p.get("symbol"), kind) == broker_symbol]
    if side == "buy" and matching:
        return {"blocked": "Existing holding; this initial scanner does not add to positions."}
    if side == "sell" and len(matching) != 1:
        return {"blocked": "No single matching long position; no short-selling proposal."}
    with localcontext() as ctx:
        ctx.prec = 60
        ref = decimal_number(f"{ref:.12f}".rstrip("0").rstrip("."))
        if ref is None or ref <= 0:
            return {"blocked": "Reference precision unsupported."}
        tick = decimal_number(asset.get("price_increment")) if kind == "crypto" else (Decimal("0.01") if ref >= 1 else Decimal("0.0001"))
        inc = decimal_number(asset.get("min_trade_increment")) if kind == "crypto" else Decimal(1)
        if tick is None or tick <= 0 or inc is None or inc <= 0:
            return {"blocked": "Broker price or quantity rules unavailable."}
        # Reference is last completed historical RAW close, not a bid or ask.
        price = (ref/tick).to_integral_value(rounding=ROUND_FLOOR if side=="buy" else ROUND_CEILING)*tick
        if price <= 0:
            return {"blocked": "Rounded hypothetical reference price is invalid."}
        if side == "buy":
            mode, size = "budget", STRATEGY_BUDGET
        else:
            p = matching[0]
            held = decimal_number(p.get("qty"))
            avail = decimal_number(p.get("qty_available"))
            if p.get("side") != "long" or held is None or avail is None or held <= 0 or not 0 < avail <= held:
                return {"blocked": "Explicit available long quantity is required for a sell proposal."}
            # Restrict the simulated test to at most $500 of reference notional.
            mode, size = "quantity", ((min(avail, STRATEGY_BUDGET/price)//inc)*inc).normalize()
            if size <= 0:
                return {"blocked": "Available quantity or test-value cap is below a tradable increment."}
        result = evaluate_preview(symbol, side, mode, price.normalize(), size, account, positions, pending, asset)
        return {"symbol": symbol, "side": side, "price": price, "result": result}


def strategy_color(signal):
    return {"BUY": GREEN, "SELL": RED, "HOLD": AMBER}.get(signal, GRAY)


def show_strategy_scanner(credentials):
    st.subheader("Strategy signal engine")
    st.caption("Daily trend & momentum v1 · experimental, unvalidated research · PAPER proposals only")
    cols = st.columns([3,1])
    with cols[0]:
        scope = st.selectbox("Scan universe", list(STRATEGY_SCOPES), key="alpaca_strategy_scope")
    with cols[1]:
        scan_clicked = st.button("Scan market", key="alpaca_strategy_scan_button", use_container_width=True)
    scan = st.session_state.get(STRATEGY_STATE)
    now = datetime.now(timezone.utc)
    if not strategy_scan_usable(scan, credentials, now) or scan.get("scope") != scope:
        st.session_state.pop(STRATEGY_STATE, None)
        st.session_state.pop(STRATEGY_REVIEW_STATE, None)
        scan = None
    if scan_clicked:
        st.session_state.pop(STRATEGY_STATE, None)
        st.session_state.pop(STRATEGY_REVIEW_STATE, None)
        with st.spinner("Checking trading sessions and downloading completed daily prices…"):
            try:
                scan = run_strategy_scan(scope, credentials)
            except Exception:
                st.warning("Market scan could not complete. No previous signals are substituted.")
                return
        if not strategy_scan_usable(scan, credentials, datetime.now(timezone.utc)):
            st.warning("Scan expired or crossed a market-day boundary. Run again.")
            return
        st.session_state[STRATEGY_STATE] = scan
    if scan is None:
        st.caption("Scan on demand. No automatic orders, background jobs or database writes.")
        return
    if scan["calendar_issue"]:
        st.warning("Equity session calendar unavailable: " + scan["calendar_issue"])
    rows = scan["rows"]
    available = [r for r in rows if r["score"] is not None]
    st.caption(f"Scan completed {scan['finished']:%Y-%m-%d %H:%M:%S} UTC · expires 10 min after start. "
               "Yahoo daily bars; current UTC crypto day and current New York equity date excluded. "
               "Equities use adjusted closes for indicators and raw closes for hypothetical prices.")
    cols = st.columns(4)
    for col, label, color in zip(cols, ("BUY","SELL","HOLD","UNAVAILABLE"), (GREEN,RED,AMBER,GRAY)):
        card(col, label + " research", str(sum(r["signal"] == label for r in rows)), color,
             "Missing or incomplete data" if label=="UNAVAILABLE" else "Rule-based direction, not a trade instruction")
    if available:
        fig = go.Figure(go.Bar(x=[r["score"] for r in available[::-1]], y=[r["symbol"] for r in available[::-1]],
                               orientation="h", marker_color=[strategy_color(r["signal"]) for r in available[::-1]],
                               text=[str(r["score"]) for r in available[::-1]], textposition="auto",
                               hovertemplate="%{y}: %{x}<extra></extra>"))
        fig.update_layout(height=max(260, 29*len(available)+80), margin=dict(l=12,r=10,t=8,b=40),
                          xaxis=dict(title="Signed heuristic score (−100 to +100)", range=[-110,110], zeroline=True),
                          yaxis=dict(type="category"), showlegend=False)
        st.plotly_chart(fig, use_container_width=True, key="alpaca_strategy_rank")
    st.caption("Scores are not probabilities or expected returns. Each of five correlated trend/momentum tests "
               "contributes +20, 0 or −20; BUY ≥60, SELL ≤−60, otherwise HOLD. No strategy backtest yet.")
    analytics_table([{"Asset": r["symbol"], "Signal": r["signal"], "Score": str(r["score"]) if r["score"] is not None else "—",
                      "Last completed close": money(r["reference"]), "Bar date": r["bar_date"],
                      "Expected date": r["expected"], "Data check": r["reason"],
                      "5-bar %": percent(r["metrics"].get("5-bar %")), "20-bar %": percent(r["metrics"].get("20-bar %"))}
                     for r in rows])
    if not available:
        return
    choices = [r["symbol"] for r in available]
    selected = st.selectbox("Inspect asset / preview hypothetical order", choices, key="alpaca_strategy_asset")
    row = next(r for r in available if r["symbol"] == selected)
    with st.expander("Signal details", expanded=False):
        analytics_table([{"Test": label, "Points": points} for label, points in row["factors"]])
        st.caption("History validation checks session labels and positive values, not independent price accuracy.")
    review = st.session_state.get(STRATEGY_REVIEW_STATE)
    if not isinstance(review, dict) or review.get("nonce") != scan["nonce"] or review.get("symbol") != selected:
        st.session_state.pop(STRATEGY_REVIEW_STATE, None)
        review = None
    if row["signal"] == "HOLD":
        st.info("HOLD research signal — no order proposal.")
        return
    st.caption("One independent paper test at a time: $500 maximum hypothetical limit value, no adding to an existing "
               "holding and no shorts. Historical close is not an executable quote. All existing paper risk limits still apply.")
    if st.button("Check hypothetical order (no submission)", key="alpaca_strategy_review_button"):
        st.session_state.pop(STRATEGY_REVIEW_STATE, None)
        with st.spinner("Reading fresh broker account, positions, orders and asset rules…"):
            try:
                account, positions, pending, asset, started, finished = read_preview_inputs(selected, *credentials)
                proposal = strategy_proposal(row, account, positions, pending, asset)
            except PaperReadError as err:
                st.warning(str(err))
                return
            except Exception:
                st.warning("Hypothetical review unavailable; no order was created.")
                return
        if not strategy_scan_usable(scan, credentials, datetime.now(timezone.utc)):
            st.warning("Market scan expired during risk review; rescan.")
            return
        review = {"nonce": scan["nonce"], "symbol": selected, "proposal": proposal,
                  "started": started, "finished": finished}
        st.session_state[STRATEGY_REVIEW_STATE] = review
    if review:
        p = review["proposal"]
        st.caption(f"Independent preview based on broker reads {review['started']:%H:%M:%S}–"
                   f"{review['finished']:%H:%M:%S} UTC. Not reserved cash or standing approval.")
        if "blocked" in p:
            st.warning(p["blocked"])
        else:
            result = p["result"]
            passed = bool(result["checks"]) and all(ok for _, ok, _ in result["checks"])
            (st.success if passed else st.warning)("Hypothetical risk checks passed — no order sent."
                                                  if passed else "Hypothetical order blocked by risk rules — no order sent.")
            c = st.columns(4)
            card(c[0], "Side / asset", p["side"].upper()+" "+selected, strategy_color(p["side"].upper()), "PAPER example")
            card(c[1], "Reference limit", dec_limit(p["price"]), BLUE, "Rounded historical close")
            card(c[2], "Quantity", dec_text(result["quantity"]), BLUE, "Illustrative size")
            card(c[3], "Limit value", dec_money(result["value"]), PURPLE, "Before fees")
            analytics_table([{"Check": label, "Result": "PASS" if ok else "BLOCKED", "Details": detail}
                             for label, ok, detail in result["checks"]])
            st.caption(f"Postulated asset exposure: {exposure_text(result['symbol_after'])}; "
                       f"total: {exposure_text(result['gross_after'])}. "
                       "No quote/market-hours check, no submission controls or manual draft created here.")


# Phase 11 Step 11 — bounded historical research only, independent of broker orders.
BACKTEST_STATE = "_alpaca_strategy_backtest"
BACKTEST_CAPITAL = 1000.0
BACKTEST_COSTS = {"crypto": (0.0025, 0.0010), "us_equity": (0.0010, 0.0005)}
BACKTEST_PERIODS = ("Final-year holdout", "Earlier two years")


def backtest_bounds(now):
    """End at last full UTC calendar month; fixed 3y research window plus warmup."""
    exclusive_end = date(now.astimezone(timezone.utc).year, now.astimezone(timezone.utc).month, 1)
    evaluation_start = date(exclusive_end.year-3, exclusive_end.month, 1)
    holdout_start = date(exclusive_end.year-1, exclusive_end.month, 1)
    download_start = evaluation_start - timedelta(days=440)
    return download_start, evaluation_start, holdout_start, exclusive_end


def sanitize_backtest_calendar(payload, start, end):
    if not isinstance(payload, list) or not payload or len(payload) > 1600:
        raise PaperReadError("Historical market calendar unavailable or invalid.")
    days = []
    for row in payload:
        if not isinstance(row, dict) or not isinstance(row.get("date"), str):
            raise PaperReadError("Invalid historical market calendar record.")
        try:
            d = date.fromisoformat(row["date"])
        except ValueError:
            raise PaperReadError("Invalid historical session date.") from None
        if not start <= d <= end or d.weekday() >= 5:
            raise PaperReadError("Unexpected historical market session date.")
        days.append(d)
    days.sort()
    # Strict bounded window and no large calendar holes; trust official session labels.
    if (len(days) != len(set(days)) or len(days) < 950 or
        (days[0]-start).days > 7 or (end-days[-1]).days > 7 or
        any((b-a).days > 7 for a,b in zip(days,days[1:]))):
        raise PaperReadError("Incomplete historical market calendar; stock/ETF backtests withheld.")
    return days


def backtest_sessions(symbol, bounds, calendar):
    download_start, eval_start, holdout_start, exclusive_end = bounds
    if PREVIEW_ASSETS[symbol][1] == "crypto":
        dates = pd.date_range(download_start, exclusive_end-timedelta(days=1), freq="D")
    else:
        if not calendar:
            return None
        if any(not isinstance(d, date) or d < download_start or d >= exclusive_end for d in calendar):
            return None
        dates = pd.DatetimeIndex(calendar)
        if dates.has_duplicates or not dates.is_monotonic_increasing:
            return None
    prior = dates[dates < pd.Timestamp(eval_start)]
    evaluation = dates[dates >= pd.Timestamp(eval_start)]
    early = evaluation[evaluation < pd.Timestamp(holdout_start)]
    late = evaluation[evaluation >= pd.Timestamp(holdout_start)]
    if len(prior) < 200 or len(early) < 400 or len(late) < 200:
        return None
    # Require only the exact 200 prior warmup sessions, not excess downloaded days.
    return prior[-200:].append(evaluation)


def backtest_price_frame(raw, symbol, requested, bounds, calendar):
    dates = backtest_sessions(symbol, bounds, calendar)
    if dates is None:
        return None, "Historical session calendar or required history unavailable."
    ticker = yahoo_symbol(symbol)
    kind = PREVIEW_ASSETS[symbol][1]
    fields = {field: strategy_field(raw, ticker, field, requested)
              for field in (("Open","Close") if kind=="crypto" else ("Open","Close","Adj Close"))}
    if any(s is None for s in fields.values()):
        return None, "Missing ticker-specific open, close or required adjusted close."
    d = pd.DataFrame({k:v.reindex(dates) for k,v in fields.items()}, index=dates)
    # Validate every required warmup/evaluation date, never gap-fill or skip failed days.
    valid = d.apply(lambda col: col.map(lambda v: num(v) is not None and 0 < float(v) <= float(MAX_NUMBER)))
    if not valid.to_numpy().all():
        bad = (~valid.all(axis=1))
        first = d.index[bad][0].date().isoformat()
        return None, f"Missing/invalid price on {first} ({int(bad.sum())} required sessions); asset excluded."
    # Same adjusted-close signal basis as Step 10. Equities' adjusted open is an
    # adjusted-series proxy, using same day's adjustment factor; not a raw executable quote.
    adjusted_close = d["Close"] if kind=="crypto" else d["Adj Close"]
    adjusted_open = d["Open"] if kind=="crypto" else d["Open"] * (adjusted_close / d["Close"])
    frame = pd.DataFrame({"Open": adjusted_open, "Close": adjusted_close},index=dates)
    if not frame.apply(lambda col: col.map(lambda v: num(v) is not None and 0 < float(v) <= float(MAX_NUMBER))).to_numpy().all():
        return None, "Invalid adjusted price; asset excluded."
    return frame, None


def backtest_scores(close):
    """The identical Step 10 five-factor score at each completed close.
    No centered windows, no future prices, no model tuning.
    """
    scores = [None] * len(close)
    for i in range(199, len(close)):
        outcome = strategy_factor_score(close.iloc[i-199:i+1])
        if outcome is None:
            raise ValueError("Unusable historical strategy factors.")
        scores[i] = outcome["score"]
    return pd.Series(scores, index=close.index, dtype=float)


def simulate_strategy_window(frame, scores, first, exclusive_end, kind):
    """Flat at each window start, then long/cash. Signal at previous close;
    simulated fill at next scheduled open with adverse slippage and fee.
    Benchmark buys first open and holds; both are marked at final close.
    """
    fee_rate, slip_rate = BACKTEST_COSTS[kind]
    mask = (frame.index >= pd.Timestamp(first)) & (frame.index < pd.Timestamp(exclusive_end))
    indices = [i for i, selected in enumerate(mask) if selected]
    if not indices or indices[0] < 200 or not scores.index.equals(frame.index):
        raise ValueError("No complete prior signal for evaluation window.")
    cash, qty, entry = BACKTEST_CAPITAL, 0.0, None
    benchmark_qty = 0.0
    fees, slippage, bench_fees, bench_slippage = 0.0, 0.0, 0.0, 0.0
    trade_rows, curves = [], []
    invested_sessions, actions = 0, 0
    peak, bench_peak = BACKTEST_CAPITAL, BACKTEST_CAPITAL
    worst, bench_worst = 0.0, 0.0
    prior_value = prior_bench = BACKTEST_CAPITAL
    regimes = {label: {"sessions":0,"strategy_factor":1.0,"benchmark_factor":1.0}
               for label in ("Above 200-SMA","At or below 200-SMA")}
    for j,i in enumerate(indices):
        stamp = frame.index[i]
        if i < 1:
            raise ValueError("No previous session.")
        previous_stamp = frame.index[i-1]
        score = num(scores.iloc[i-1])
        o, c = float(frame["Open"].iloc[i]), float(frame["Close"].iloc[i])
        if score is None or not (math.isfinite(o) and math.isfinite(c) and o>0 and c>0):
            raise ValueError("Missing historical open, close or previous score.")
        if j == 0:
            fill = o*(1+slip_rate)
            benchmark_qty = BACKTEST_CAPITAL/(fill*(1+fee_rate))
            bench_fees = benchmark_qty*fill*fee_rate
            bench_slippage = benchmark_qty*(fill-o)
        if qty == 0 and score >= 60:
            fill = o*(1+slip_rate)
            capital = cash
            qty = capital/(fill*(1+fee_rate))
            charge = qty*fill*fee_rate
            fees += charge
            slippage += qty*(fill-o)
            entry = {"entry_date": stamp, "entry_signal_date": previous_stamp, "entry_score": int(score), "capital": capital}
            cash = 0.0
            actions += 1
        elif qty > 0 and score <= -60:
            fill = o*(1-slip_rate)
            charge = qty*fill*fee_rate
            cash = qty*fill-charge
            fees += charge
            slippage += qty*(o-fill)
            trade_rows.append({
                "Entry signal": entry["entry_signal_date"], "Entry open": entry["entry_date"],
                "Entry score": entry["entry_score"], "Exit signal": previous_stamp, "Exit open": stamp,
                "Exit score": int(score), "Net P/L (USD)": cash-entry["capital"],
                "Net return %": (cash/entry["capital"]-1)*100,
            })
            qty, entry = 0.0, None
            actions += 1
        value = cash+qty*c
        bench = benchmark_qty*c
        if not (math.isfinite(value) and math.isfinite(bench) and value>0 and bench>0):
            raise ValueError("Nonfinite historical equity.")
        peak, bench_peak = max(peak,value), max(bench_peak,bench)
        worst = min(worst,(value/peak-1)*100)
        bench_worst = min(bench_worst,(bench/bench_peak-1)*100)
        invested_sessions += int(qty > 0)
        # Prior-close regime known before the current session opens. Attribute the
        # marked daily changes to disjoint, potentially non-contiguous session groups.
        preceding = frame["Close"].iloc[i-200:i]
        regime = "Above 200-SMA" if float(preceding.iloc[-1]) > float(preceding.mean()) else "At or below 200-SMA"
        group = regimes[regime]
        group["sessions"] += 1
        group["strategy_factor"] *= value/prior_value
        group["benchmark_factor"] *= bench/prior_bench
        prior_value, prior_bench = value, bench
        curves.append({"Date":stamp,"Strategy":value,"Buy and hold":bench})
    trades = len(trade_rows)
    wins = sum(t["Net return %"]>0 for t in trade_rows)
    return {"strategy_return":(curves[-1]["Strategy"]/BACKTEST_CAPITAL-1)*100,
            "benchmark_return":(curves[-1]["Buy and hold"]/BACKTEST_CAPITAL-1)*100,
            "drawdown":worst,"benchmark_drawdown":bench_worst,
            "trade_count":trades,"wins":wins,
            "win_rate":100*wins/trades if trades>=10 else None,
            "avg_trade_return":sum(t["Net return %"] for t in trade_rows)/trades if trades else None,
            "fees":fees,"slippage":slippage,"benchmark_fees":bench_fees,"benchmark_slippage":bench_slippage,
            "actions":actions,"open_position":qty>0,"exposure":100*invested_sessions/len(indices),
            "curve":curves,"trades":trade_rows,"regimes":regimes}


def run_strategy_backtest(scope, credentials):
    if scope not in STRATEGY_SCOPES:
        raise ValueError("Unknown backtest scope.")
    symbols = STRATEGY_SCOPES[scope]
    started = datetime.now(timezone.utc)
    bounds = backtest_bounds(started)
    download_start, eval_start, holdout_start, exclusive_end = bounds
    calendar, calendar_issue = None, None
    if any(PREVIEW_ASSETS[s][1]=="us_equity" for s in symbols):
        try:
            calendar = read_paper("backtest_calendar", *credentials)
        except PaperReadError as err:
            calendar_issue = str(err)
    requested = tuple(yahoo_symbol(s) for s in symbols)
    try:
        import yfinance as yf
        raw = yf.download(list(requested), start=download_start.isoformat(), end=exclusive_end.isoformat(),
                          interval="1d",auto_adjust=False,group_by="ticker",ignore_tz=True,
                          progress=False,threads=4,timeout=12)
    except Exception:
        raw = None
    rows = []
    for symbol in symbols:
        frame, reason = backtest_price_frame(raw, symbol, requested, bounds, calendar)
        row = {"symbol":symbol,"reason":reason,"periods":{}}
        if frame is not None:
            try:
                scores = backtest_scores(frame["Close"])
                kind = PREVIEW_ASSETS[symbol][1]
                # Each segment starts anew with $1,000. Prior session signal can use earlier observations.
                row["periods"] = {
                    "Earlier two years": simulate_strategy_window(frame,scores,eval_start,holdout_start,kind),
                    "Final-year holdout": simulate_strategy_window(frame,scores,holdout_start,exclusive_end,kind),
                }
            except (ValueError, ArithmeticError, TypeError):
                row["reason"]="Invalid or nonfinite historical calculation; asset excluded."
                row["periods"]={}
        rows.append(row)
    finished = datetime.now(timezone.utc)
    if backtest_bounds(finished)!=bounds:
        raise ValueError("Historical window changed during fetch.")
    return {"scope":scope,"binding":account_binding(credentials),"bounds":bounds,"rows":rows,
            "calendar_issue":calendar_issue,"finished":finished}


def backtest_display_rows(rows, period):
    output = []
    for r in rows:
        metrics = r["periods"].get(period)
        if metrics is None:
            output.append({"Asset":r["symbol"],"Strategy %":"—","Buy & hold %":"—","Excess pp":"—",
                           "Max drawdown %":"—","B&H drawdown %":"—","Closed trades":"—","Win rate":"—",
                           "Mean closed trade %":"—","Invested sessions %":"—","Est. fees + slip":"—",
                           "End holding":"—","Data check":r["reason"]})
        else:
            output.append({"Asset":r["symbol"],"Strategy %":percent(metrics["strategy_return"]),
                           "Buy & hold %":percent(metrics["benchmark_return"]),
                           "Excess pp":f"{metrics['strategy_return']-metrics['benchmark_return']:+.2f}",
                           "Max drawdown %":percent(metrics["drawdown"]), "B&H drawdown %":percent(metrics["benchmark_drawdown"]),
                           "Closed trades":str(metrics["trade_count"]),
                           "Win rate":percent(metrics["win_rate"]) if metrics["win_rate"] is not None else "Pending (<10)",
                           "Mean closed trade %":percent(metrics["avg_trade_return"]),
                           "Invested sessions %":f"{metrics['exposure']:.1f}%",
                           "Est. fees + slip":money(metrics["fees"]+metrics["slippage"]),
                           "End holding":"Long" if metrics["open_position"] else "Cash",
                           "Data check":"Required daily bars present"})
    return output


def show_strategy_backtest(credentials):
    # Keep detailed research optional, never run on page load or general refresh.
    with st.expander("Step 11 · Historical strategy backtest", expanded=False):
        st.caption("Same five-factor rules as Step 10 · historical research only · no orders or database writes")
        now = datetime.now(timezone.utc)
        bounds = backtest_bounds(now)
        _, eval_start, split, end = bounds
        st.caption(f"Earlier comparison: {eval_start} to {split-timedelta(days=1)} · "
                   f"Final-year holdout: {split} to {end-timedelta(days=1)}. 200 prior sessions for indicator warmup.")
        a,b = st.columns([3,1])
        with a:
            scope = st.selectbox("Backtest universe",list(STRATEGY_SCOPES),key="alpaca_backtest_scope")
        with b:
            clicked = st.button("Run historical backtest",key="alpaca_backtest_run",use_container_width=True)
        report = st.session_state.get(BACKTEST_STATE)
        if (not isinstance(report,dict) or report.get("binding")!=account_binding(credentials)
            or report.get("scope")!=scope or report.get("bounds")!=bounds):
            st.session_state.pop(BACKTEST_STATE,None)
            report=None
        if clicked:
            st.session_state.pop(BACKTEST_STATE,None)
            with st.spinner("Loading historical sessions, evaluating prior-close signals and next-open fills…"):
                try:
                    report = run_strategy_backtest(scope,credentials)
                except Exception:
                    st.warning("Historical backtest could not complete. No previous result reused.")
                    return
            st.session_state[BACKTEST_STATE]=report
        if report is None:
            return
        st.caption(f"Retrieved/evaluated {report['finished']:%Y-%m-%d %H:%M:%S} UTC. "
                   "Yahoo Finance historical data and Alpaca US market session calendar; source prices not independently verified.")
        if report["calendar_issue"]:
            st.warning("Equity calendar: "+report["calendar_issue"])
        period = st.selectbox("Results period",list(BACKTEST_PERIODS),key="alpaca_backtest_period")
        rows=report["rows"]
        usable=[r for r in rows if period in r["periods"]]
        if not usable:
            st.warning("No complete historical asset series for this window.")
            analytics_table([{"Asset":r["symbol"],"Data check":r["reason"]} for r in rows])
            return
        usable.sort(key=lambda r:r["periods"][period]["strategy_return"]-r["periods"][period]["benchmark_return"],reverse=True)
        data=[r["periods"][period] for r in usable]
        beat=sum(d["strategy_return"]>d["benchmark_return"] for d in data)
        strategy_median=float(pd.Series([d["strategy_return"] for d in data]).median())
        benchmark_median=float(pd.Series([d["benchmark_return"] for d in data]).median())
        cols=st.columns(4)
        card(cols[0],"Coverage",f"{len(usable)}/{len(rows)}",BLUE,"Missing-history assets excluded")
        card(cols[1],"Beat buy & hold",f"{beat}/{len(usable)}",PURPLE,"Retrospective asset count")
        card(cols[2],"Median strategy",percent(strategy_median),amount_color(strategy_median),"Independent asset sleeves")
        card(cols[3],"Median buy & hold",percent(benchmark_median),amount_color(benchmark_median),"Same starting capital and entry costs")
        names=[r["symbol"] for r in usable[::-1]]
        vals=data[::-1]
        fig=go.Figure()
        # Relative performance per asset, not an aggregate investment portfolio.
        fig.add_trace(go.Bar(y=names,x=[d["strategy_return"]-d["benchmark_return"] for d in vals],
                            orientation="h",marker_color=[amount_color(d["strategy_return"]-d["benchmark_return"]) for d in vals],
                            hovertemplate="%{y}: %{x:+.2f} pp<extra></extra>"))
        fig.update_layout(height=max(260,27*len(names)+85),margin=dict(l=12,r=12,t=15,b=40),
                          xaxis=dict(title="Strategy minus buy & hold (percentage points)",zeroline=True),
                          yaxis=dict(type="category"),showlegend=False)
        st.plotly_chart(fig,use_container_width=True,key="alpaca_backtest_excess")
        st.caption("Results are independent asset experiments, not cumulative or diversified portfolio results. "
                   "No cross-asset capital sharing, borrowing, position caps, tax, marketable-limit or order-size constraints simulated.")
        analytics_table(backtest_display_rows(usable+[r for r in rows if not r["periods"]],period))
        selected=st.selectbox("Inspect historical asset", [r["symbol"] for r in usable],key="alpaca_backtest_asset")
        d=next(r["periods"][period] for r in usable if r["symbol"]==selected)
        curve=pd.DataFrame(d["curve"])
        chart=go.Figure()
        chart.add_trace(go.Scatter(x=curve["Date"],y=curve["Strategy"],mode="lines",name="Strategy",line=dict(color=BLUE,width=2.4)))
        chart.add_trace(go.Scatter(x=curve["Date"],y=curve["Buy and hold"],mode="lines",name="Buy and hold",line=dict(color=GRAY,width=1.8)))
        chart.update_layout(height=330,margin=dict(l=5,r=10,t=20,b=40),hovermode="x unified",
                            yaxis=dict(title="Normalized research equity (USD)",tickprefix="$"),
                            legend=dict(orientation="h",y=1.02))
        st.plotly_chart(chart,use_container_width=True,key="alpaca_backtest_asset_curve")
        c=st.columns(3)
        card(c[0],"Closed trade win rate",f"{d['wins']}/{d['trade_count']}" if d["win_rate"] is None else f"{d['win_rate']:.1f}%",
             PURPLE,"Percentage withheld below 10 completed trades" if d["win_rate"] is None else "Closed net-positive trades")
        card(c[1],"Estimated commissions",money(d["fees"]),AMBER,"Model cost, not actual broker charges")
        card(c[2],"Estimated slippage",money(d["slippage"]),AMBER,"Adverse open execution assumption")
        st.markdown("**Performance attribution by prior-close trend**")
        analytics_table([{"Asset regime":name,"Sessions":group["sessions"],
                          "Strategy contribution %":percent((group["strategy_factor"]-1)*100) if group["sessions"] else "—",
                          "Buy & hold contribution %":percent((group["benchmark_factor"]-1)*100) if group["sessions"] else "—"}
                         for name,group in d["regimes"].items()])
        st.caption("Groups use the previous close versus its trailing 200-session SMA. Returns compound only the "
                   "daily equity changes attributed to each group; these are non-contiguous contributions, not standalone sub-strategies.")
        if d["trades"]:
            st.markdown("**Completed simulated trades**")
            analytics_table([{**t, "Net P/L (USD)":money(t["Net P/L (USD)"],signed=True),
                              "Net return %":percent(t["Net return %"])} for t in d["trades"][::-1]])
        else:
            st.info("No completed simulated round trips in this period; mark-to-market returns can still differ.")
        st.caption("Model assumptions: independently reset $1,000 fractional research sleeves; fixed long/cash strategy, "
                   "BUY enters from cash, SELL exits a long, HOLD retains state. Each fill is at the next scheduled "
                   "session open after a completed signal, with adverse slippage and fees per side. "
                   "Stocks/ETFs: 10 bp fees + 5 bp slippage; crypto: 25 bp fees + 10 bp slippage. "
                   "Buy & hold enters first open using identical cost assumptions. Both mark remaining holdings at final close; "
                   "no fictitious terminal sell or exit fee. Equity adjusted opens/closes are retrospective total-return proxies.")
        st.warning("Research limits: historical final-year split is not prospective validation; the rules and current asset "
                   "universe were selected after these dates. No point-in-time price snapshots, actual fills, "
                   "delisting/survivorship corrections or strategy approval. Past results do not establish future edge.")


# Phase 11 Step 12 — one fixed, unvalidated regime-aware research comparator.
# This never changes the Step 10 scanner, order drafts, or execution policy.
ADAPTIVE_STATE = "_alpaca_adaptive_research"
ADAPTIVE_MODEL = "Regime-aware candidate v2 (fixed rules)"
ADAPTIVE_REGIMES = ("Bullish", "Recovery", "Bearish", "Mixed")
ADAPTIVE_RULES = (
    ("Bullish","Close > SMA200 and SMA50 > SMA200","BUY","Enter if flat; stay invested if long."),
    ("Recovery","Not bullish; close > SMA50, SMA20 > SMA50, 20-bar momentum > 0","BUY","Enter if flat; stay invested if long."),
    ("Bearish","Not bullish/recovery; close < SMA200 and SMA50 < SMA200","SELL","Exit an existing long; stay in cash if flat."),
    ("Mixed","All remaining cases, including boundary values","HOLD","Preserve current long/cash state."),
)
ADAPTIVE_CODES = {"BUY":60, "SELL":-60, "HOLD":0}


def classify_adaptive_regime(last, metrics):
    """Classify per-asset state using only indicators known at the completed close.
    Precedence is bullish, recovery, bearish, mixed. No fitted thresholds.
    """
    last = num(last)
    if not isinstance(metrics, dict) or last is None or last <= 0:
        raise ValueError("Invalid regime inputs.")
    ma20,ma50,ma200,m20 = (num(metrics.get(k)) for k in ("SMA20","SMA50","SMA200","20-bar %"))
    if any(v is None for v in (ma20,ma50,ma200,m20)) or min(ma20,ma50,ma200)<=0:
        raise ValueError("Invalid regime indicators.")
    if last > ma200 and ma50 > ma200:
        regime,action="Bullish","BUY"
    elif last > ma50 and ma20 > ma50 and m20 > 0:
        regime,action="Recovery","BUY"
    elif last < ma200 and ma50 < ma200:
        regime,action="Bearish","SELL"
    else:
        regime,action="Mixed","HOLD"
    return {"regime":regime,"action":action,"code":ADAPTIVE_CODES[action]}


def adaptive_comparison_scores(close):
    """Use exactly the same causal 200-session factor window for both models.
    Numeric v2 codes only adapt BUY/SELL/HOLD to the v1 simulator's interface;
    codes are NOT new scores, probabilities or risk ratings.
    """
    original,adaptive,regimes=([None]*len(close) for _ in range(3))
    for i in range(199,len(close)):
        window=close.iloc[i-199:i+1]
        outcome=strategy_factor_score(window)
        if outcome is None:
            raise ValueError("Invalid historical five-factor indicators.")
        state=classify_adaptive_regime(window.iloc[-1],outcome["metrics"])
        original[i]=outcome["score"]
        adaptive[i]=state["code"]
        regimes[i]=state["regime"]
    return (pd.Series(original,index=close.index,dtype=float),
            pd.Series(adaptive,index=close.index,dtype=float),
            pd.Series(regimes,index=close.index,dtype=object))


def adaptive_regime_attribution(original,adaptive,regimes):
    """Attribute daily marked equity changes to the four prior-close states.
    Same dated paths, same benchmark; contributions are non-contiguous factors.
    """
    a,b=original["curve"],adaptive["curve"]
    if len(a)!=len(b) or not a:
        raise ValueError("Incomparable strategy paths.")
    if not regimes.index.is_monotonic_increasing or regimes.index.has_duplicates:
        raise ValueError("Invalid regime timeline.")
    stats={name:{"sessions":0,"original_factor":1.0,"adaptive_factor":1.0,"benchmark_factor":1.0}
           for name in ADAPTIVE_REGIMES}
    pv,av,bv=BACKTEST_CAPITAL,BACKTEST_CAPITAL,BACKTEST_CAPITAL
    for x,y in zip(a,b):
        if x["Date"]!=y["Date"] or not math.isclose(x["Buy and hold"],y["Buy and hold"],rel_tol=1e-12,abs_tol=1e-9):
            raise ValueError("Historical paths or benchmark differ.")
        idx=regimes.index.get_loc(x["Date"])
        if not isinstance(idx,int) or idx<1:
            # Pandas may return numpy integer; accept only a single scalar location.
            try:
                idx=int(idx)
            except (ValueError,TypeError):
                raise ValueError("Invalid prior-close regime location.") from None
            if idx<1:
                raise ValueError("No prior-close regime.")
        r=regimes.iloc[idx-1]
        if r not in stats:
            raise ValueError("Unknown or missing prior-close regime.")
        values=(x["Strategy"],y["Strategy"],x["Buy and hold"])
        if not all(math.isfinite(v) and v>0 for v in values):
            raise ValueError("Invalid strategy equity.")
        g=stats[r]
        g["sessions"]+=1
        g["original_factor"]*=values[0]/pv
        g["adaptive_factor"]*=values[1]/av
        g["benchmark_factor"]*=values[2]/bv
        pv,av,bv=values
    if any(not math.isfinite(v) or v<=0 for g in stats.values()
           for k,v in g.items() if k.endswith("_factor")):
        raise ValueError("Nonfinite regime attribution.")
    return stats


def compare_adaptive_window(frame,original_scores,adaptive_codes,regimes,first,end,kind):
    # One shared engine for both; v1 unchanged, v2 action codes drive its same execution rules.
    original=simulate_strategy_window(frame,original_scores,first,end,kind)
    adaptive=simulate_strategy_window(frame,adaptive_codes,first,end,kind)
    if not math.isclose(original["benchmark_return"],adaptive["benchmark_return"],rel_tol=1e-12,abs_tol=1e-9):
        raise ValueError("Benchmark mismatch.")
    attribution=adaptive_regime_attribution(original,adaptive,regimes)
    # Report regimes rather than synthetic action codes; no order objects or broker calls.
    adaptive_trades=[]
    for tr in adaptive["trades"]:
        entry_state=regimes.loc[tr["Entry signal"]]
        exit_state=regimes.loc[tr["Exit signal"]]
        adaptive_trades.append({
            "Entry signal":tr["Entry signal"],"Entry open":tr["Entry open"],"Entry regime":entry_state,
            "Exit signal":tr["Exit signal"],"Exit open":tr["Exit open"],"Exit regime":exit_state,
            "Net P/L (USD)":money(tr["Net P/L (USD)"],signed=True),
            "Net return":percent(tr["Net return %"]),
        })
    # Keep last completed signal at the final date informational only: no future fill.
    final_date=adaptive["curve"][-1]["Date"]
    last_regime=regimes.loc[final_date]
    code=adaptive_codes.loc[final_date]
    last_action=next((label for label,v in ADAPTIVE_CODES.items() if v==code),None)
    return {"original":original,"adaptive":adaptive,"regimes":attribution,
            "adaptive_trades":adaptive_trades,"last_date":final_date,"last_regime":last_regime,
            "last_action":last_action}


def run_adaptive_comparison(scope,credentials):
    if scope not in STRATEGY_SCOPES:
        raise ValueError("Unknown adaptive research universe.")
    symbols=STRATEGY_SCOPES[scope]
    started=datetime.now(timezone.utc)
    bounds=backtest_bounds(started)
    download_start,eval_start,split,end=bounds
    calendar,calendar_issue=None,None
    if any(PREVIEW_ASSETS[s][1]=="us_equity" for s in symbols):
        try:
            calendar=read_paper("backtest_calendar",*credentials)
        except PaperReadError as err:
            calendar_issue=str(err)
    requested=tuple(yahoo_symbol(s) for s in symbols)
    try:
        import yfinance as yf
        # One shared download; no separate snapshots for the two models.
        raw=yf.download(list(requested),start=download_start.isoformat(),end=end.isoformat(),
                        interval="1d",auto_adjust=False,group_by="ticker",ignore_tz=True,
                        progress=False,threads=4,timeout=12)
    except Exception:
        raw=None
    rows=[]
    for symbol in symbols:
        frame,reason=backtest_price_frame(raw,symbol,requested,bounds,calendar)
        row={"symbol":symbol,"reason":reason,"periods":{}}
        if frame is not None:
            try:
                original,codes,regimes=adaptive_comparison_scores(frame["Close"])
                kind=PREVIEW_ASSETS[symbol][1]
                row["periods"]={
                    "Earlier two years":compare_adaptive_window(frame,original,codes,regimes,eval_start,split,kind),
                    "Final-year holdout":compare_adaptive_window(frame,original,codes,regimes,split,end,kind),
                }
            except (ValueError,ArithmeticError,TypeError,KeyError,IndexError):
                row["reason"]="Incomplete or nonfinite paired-model calculation; both models excluded."
                row["periods"]={}
        rows.append(row)
    finished=datetime.now(timezone.utc)
    if backtest_bounds(finished)!=bounds:
        raise ValueError("Historical window changed during evaluation.")
    return {"scope":scope,"binding":account_binding(credentials),"bounds":bounds,
            "rows":rows,"finished":finished,"calendar_issue":calendar_issue}


def comparison_delta(p):
    return p["adaptive"]["strategy_return"]-p["original"]["strategy_return"]


def paired_period_summary(rows,period):
    pairs=[r["periods"][period] for r in rows if period in r["periods"]]
    if not pairs:
        return None
    v1=[p["original"]["strategy_return"] for p in pairs]
    v2=[p["adaptive"]["strategy_return"] for p in pairs]
    bh=[p["original"]["benchmark_return"] for p in pairs]
    deltas=[b-a for a,b in zip(v1,v2)]
    return {"n":len(pairs),"original_median":float(pd.Series(v1).median()),
            "adaptive_median":float(pd.Series(v2).median()),"benchmark_median":float(pd.Series(bh).median()),
            "median_paired_delta":float(pd.Series(deltas).median()),
            "adaptive_beat_original":sum(b>a+1e-9 for a,b in zip(v1,v2)),
            "adaptive_beat_benchmark":sum(b>h+1e-9 for b,h in zip(v2,bh)),
            "original_beat_benchmark":sum(a>h+1e-9 for a,h in zip(v1,bh)),
            "drawdown_improved":sum(p["adaptive"]["drawdown"]>p["original"]["drawdown"]+1e-9 for p in pairs)}


def comparative_display_rows(rows,period):
    output=[]
    for r in rows:
        p=r["periods"].get(period)
        if p is None:
            output.append({"Asset":r["symbol"],"Original v1":"—","Adaptive v2":"—","Buy & hold":"—",
                           "V2−V1 pp":"—","V2−B&H pp":"—","V1 max DD":"—","V2 max DD":"—",
                           "V1 closed":"—","V2 closed":"—","V1 model costs":"—","V2 model costs":"—",
                           "V2 invested":"—","V2 win rate":"—","Data check":r["reason"]})
            continue
        a,b=p["original"],p["adaptive"]
        output.append({"Asset":r["symbol"],"Original v1":percent(a["strategy_return"]),"Adaptive v2":percent(b["strategy_return"]),
                       "Buy & hold":percent(a["benchmark_return"]),"V2−V1 pp":f"{comparison_delta(p):+.2f}",
                       "V2−B&H pp":f"{b['strategy_return']-a['benchmark_return']:+.2f}",
                       "V1 max DD":percent(a["drawdown"]),"V2 max DD":percent(b["drawdown"]),
                       "V1 closed":str(a["trade_count"]),"V2 closed":str(b["trade_count"]),
                       "V1 model costs":money(a["fees"]+a["slippage"]),"V2 model costs":money(b["fees"]+b["slippage"]),
                       "V2 invested":f"{b['exposure']:.1f}%",
                       "V2 win rate":f"{b['win_rate']:.1f}%" if b["win_rate"] is not None else f"{b['wins']}/{b['trade_count']} (small sample)",
                       "Data check":"Shared required bars present"})
    return output


def show_adaptive_research(credentials):
    with st.expander("Step 12 · Adaptive regime strategy research",expanded=False):
        st.caption("Fixed v2 candidate vs original v1 and buy-and-hold · historical research only · no orders")
        now=datetime.now(timezone.utc)
        bounds=backtest_bounds(now)
        _,eval_start,split,end=bounds
        st.caption(f"Earlier comparison: {eval_start} to {split-timedelta(days=1)} · "
                   f"Final-year comparison: {split} to {end-timedelta(days=1)}. Same Step 11 data windows and assumptions.")
        st.markdown("| Prior-close asset regime | Rule (ordered precedence) | Research action | Long/cash behavior |\n"
                    "|---|---|---|---|\n" +
                    "\n".join(f"| {r} | {rule} | {action} | {detail} |" for r,rule,action,detail in ADAPTIVE_RULES))
        st.caption("These are asset-specific trend regimes, not macroeconomic forecasts. Mixed includes transitional "
                   "conditions, not necessarily a true sideways market. These fixed rules are not fitted to the historical outcomes.")
        a,b=st.columns([3,1])
        with a:
            scope=st.selectbox("Adaptive research universe",list(STRATEGY_SCOPES),key="alpaca_adaptive_scope")
        with b:
            clicked=st.button("Compare strategies",key="alpaca_adaptive_run",use_container_width=True)
        report=st.session_state.get(ADAPTIVE_STATE)
        if (not isinstance(report,dict) or report.get("binding")!=account_binding(credentials)
                or report.get("scope")!=scope or report.get("bounds")!=bounds):
            st.session_state.pop(ADAPTIVE_STATE,None)
            report=None
        if clicked:
            st.session_state.pop(ADAPTIVE_STATE,None)
            with st.spinner("Comparing fixed models on identical validated sessions and simulated fills…"):
                try:
                    report=run_adaptive_comparison(scope,credentials)
                except Exception:
                    st.warning("Adaptive comparison could not complete; no previous result reused.")
                    return
            st.session_state[ADAPTIVE_STATE]=report
        if report is None:
            return
        st.caption(f"Evaluated {report['finished']:%Y-%m-%d %H:%M:%S} UTC. Both models recomputed using one shared "
                   "historical download, calendar-aligned data, and the unchanged Step 11 engine.")
        if report["calendar_issue"]:
            st.warning("Equity calendar: "+report["calendar_issue"])
        rows=report["rows"]
        # No model-wise exclusions: every available row completed both models and both windows.
        usable=[r for r in rows if all(k in r["periods"] for k in BACKTEST_PERIODS)]
        if not usable:
            st.warning("No assets with complete paired-model histories.")
            analytics_table([{"Asset":r["symbol"],"Data check":r["reason"]} for r in rows])
            return
        earlier=paired_period_summary(usable,"Earlier two years")
        late=paired_period_summary(usable,"Final-year holdout")
        both=sum(all(comparison_delta(r["periods"][k])>1e-9 for k in BACKTEST_PERIODS) for r in usable)
        c=st.columns(4)
        card(c[0],"Paired coverage",f"{len(usable)}/{len(rows)}",BLUE,"Same assets/data for both models")
        card(c[1],"V2 beat V1 · earlier",f"{earlier['adaptive_beat_original']}/{earlier['n']}",PURPLE,"Historical net return")
        card(c[2],"V2 beat V1 · final year",f"{late['adaptive_beat_original']}/{late['n']}",PURPLE,"Historical net return")
        card(c[3],"V2 beat V1 · both",f"{both}/{len(usable)}",PURPLE,"Same assets in both windows")
        summary_rows=[]
        for period,summary in (("Earlier two years",earlier),("Final-year comparison",late)):
            summary_rows.append({"Period":period,"Original median":percent(summary["original_median"]),
                                 "Adaptive median":percent(summary["adaptive_median"]),
                                 "B&H median":percent(summary["benchmark_median"]),
                                 "Median paired V2−V1 pp":f"{summary['median_paired_delta']:+.2f}",
                                 "V1 beat B&H":f"{summary['original_beat_benchmark']}/{summary['n']}",
                                 "V2 beat B&H":f"{summary['adaptive_beat_benchmark']}/{summary['n']}",
                                 "V2 drawdown improved":f"{summary['drawdown_improved']}/{summary['n']}"})
        analytics_table(summary_rows)
        st.caption("Medians and win counts summarize independent, normalized asset sleeves, not a portfolio return. "
                   "Median paired excess is the median of asset-by-asset return differences, not a difference of medians.")
        period=st.selectbox("Adaptive comparison period",["Final-year comparison","Earlier two years"],key="alpaca_adaptive_period")
        internal_period="Final-year holdout" if period=="Final-year comparison" else period
        ranked=sorted(usable,key=lambda r:comparison_delta(r["periods"][internal_period]),reverse=True)
        pairs=[r["periods"][internal_period] for r in ranked[::-1]]
        names=[r["symbol"] for r in ranked[::-1]]
        deltas=[comparison_delta(p) for p in pairs]
        versus_bh=[p["adaptive"]["strategy_return"]-p["original"]["benchmark_return"] for p in pairs]
        fig=go.Figure()
        fig.add_trace(go.Bar(y=names,x=deltas,orientation="h",name="V2 − V1",
                            marker_color=[amount_color(v) for v in deltas],
                            hovertemplate="%{y}: %{x:+.2f} pp<extra>V2 − V1</extra>"))
        fig.add_trace(go.Bar(y=names,x=versus_bh,orientation="h",name="V2 − buy & hold",
                            marker_color=BLUE,opacity=0.65,
                            hovertemplate="%{y}: %{x:+.2f} pp<extra>V2 − buy & hold</extra>"))
        fig.update_layout(height=max(300,37*len(names)+90),margin=dict(l=12,r=10,t=25,b=45),barmode="group",
                          xaxis=dict(title="Net return difference (percentage points)",zeroline=True),
                          yaxis=dict(type="category"),legend=dict(orientation="h",y=1.02))
        st.plotly_chart(fig,use_container_width=True,key="alpaca_adaptive_excess")
        analytics_table(comparative_display_rows(ranked+[r for r in rows if not r["periods"]],internal_period))
        selected=st.selectbox("Inspect paired historical asset",[r["symbol"] for r in ranked],key="alpaca_adaptive_asset")
        p=next(r["periods"][internal_period] for r in ranked if r["symbol"]==selected)
        orig,adapt=p["original"],p["adaptive"]
        v1=pd.DataFrame(orig["curve"])
        v2=pd.DataFrame(adapt["curve"])
        chart=go.Figure()
        chart.add_trace(go.Scatter(x=v1["Date"],y=v1["Strategy"],mode="lines",name="Original v1",line=dict(color=BLUE,width=2.0)))
        chart.add_trace(go.Scatter(x=v2["Date"],y=v2["Strategy"],mode="lines",name="Adaptive v2",line=dict(color=PURPLE,width=2.5)))
        chart.add_trace(go.Scatter(x=v1["Date"],y=v1["Buy and hold"],mode="lines",name="Buy and hold",line=dict(color=GRAY,width=1.8)))
        chart.update_layout(height=350,margin=dict(l=5,r=10,t=25,b=40),hovermode="x unified",
                            yaxis=dict(title="Normalized research equity (USD)",tickprefix="$"),
                            legend=dict(orientation="h",y=1.02))
        st.plotly_chart(chart,use_container_width=True,key="alpaca_adaptive_curves")
        analytics_table([{"Metric":"Net return","Original":percent(orig["strategy_return"]),"Adaptive":percent(adapt["strategy_return"])},
                         {"Metric":"Maximum drawdown","Original":percent(orig["drawdown"]),"Adaptive":percent(adapt["drawdown"])},
                         {"Metric":"Completed trades","Original":str(orig["trade_count"]),"Adaptive":str(adapt["trade_count"])},
                         {"Metric":"Net positive closed trades","Original":f"{orig['wins']}/{orig['trade_count']}","Adaptive":f"{adapt['wins']}/{adapt['trade_count']}"},
                         {"Metric":"Modeled fees + slip","Original":money(orig["fees"]+orig["slippage"]),"Adaptive":money(adapt["fees"]+adapt["slippage"])},
                         {"Metric":"Invested sessions","Original":f"{orig['exposure']:.1f}%","Adaptive":f"{adapt['exposure']:.1f}%"}])
        st.markdown("**Regime performance attribution**")
        analytics_table([{"Prior-close regime":name,"Sessions":g["sessions"],
                          "V1 contribution":percent((g["original_factor"]-1)*100) if g["sessions"] else "—",
                          "V2 contribution":percent((g["adaptive_factor"]-1)*100) if g["sessions"] else "—",
                          "B&H contribution":percent((g["benchmark_factor"]-1)*100) if g["sessions"] else "—"}
                         for name,g in p["regimes"].items()])
        st.caption("Prior-close regime labels are known before the following open. Each contribution compounds marked "
                   "daily returns assigned to that regime, across potentially non-contiguous sessions; not standalone strategy returns.")
        st.caption(f"Last historical close: {p['last_date']:%Y-%m-%d} · v2 state: {p['last_regime']} · "
                   f"research action: {p['last_action']}. No simulated fill beyond evaluation period.")
        if p["adaptive_trades"]:
            st.markdown("**Adaptive completed simulated trades**")
            analytics_table(p["adaptive_trades"][::-1])
        else:
            st.info("No completed adaptive round trips in this historical window.")
        st.caption("Same as Step 11: independent $1,000 fractional long/cash sleeves reset at each period, previous-close "
                   "signal and next scheduled open fill; both models and buy-and-hold incur the same class-specific cost assumptions. "
                   "Remaining positions marked at end close, no terminal sell. No account-level capital sharing, execution "
                   "limits, actual quotes/fills, taxes or margin simulated. Historical adjusted stock series are retrospective proxies.")
        st.warning("Both historical windows have already been inspected during development. V2 is a single fixed candidate, "
                   "not a newly untouched holdout, optimized winner, proven edge, or approved signal. Forward shadow testing "
                   "on new observations is required before considering any automated paper execution.")


SHADOW_LEDGER_STATE = "_alpaca_strategy_forward_ledger"


def show_strategy_forward_ledger(credentials):
    with st.expander("Step 13 · Forward strategy shadow tracking", expanded=False):
        st.caption("Original v1 vs fixed adaptive v2 vs buy-and-hold · recorded prospective research only · no orders")
        st.caption("Core 14 assets · rolling 90-day view · immutable original signals and separate evaluations. "
                   "Daily job writes; this app reads only. Missed observations are never backdated.")
        clicked = st.button("Load / refresh forward ledger", key="alpaca_shadow_ledger_load", use_container_width=True)
        report = st.session_state.get(SHADOW_LEDGER_STATE)
        if not isinstance(report, dict) or report.get("binding") != account_binding(credentials):
            st.session_state.pop(SHADOW_LEDGER_STATE, None)
            report = None
        if clicked:
            st.session_state.pop(SHADOW_LEDGER_STATE, None)
            report = None
            try:
                import strategy_shadow_core as shadow
                def secret(name):
                    value = os.environ.get(name)
                    if not value:
                        try:
                            value = st.secrets.get(name, "")
                        except Exception:
                            value = ""
                    return value.strip() if isinstance(value, str) else ""
                ledger = shadow.Ledger(secret("SUPABASE_URL"),
                                       secret("STRATEGY_SHADOW_SUPABASE_KEY") or secret("SUPABASE_KEY"))
                with st.spinner("Reading saved forward research…"):
                    observations, evaluations = shadow.read_report(ledger)
                    performance = shadow.simulate(observations, evaluations)
                report = {"binding": account_binding(credentials), "read_at": datetime.now(timezone.utc),
                          "observations": observations, "evaluations": evaluations, "performance": performance}
                st.session_state[SHADOW_LEDGER_STATE] = report
            except Exception:
                st.error("Forward ledger could not be loaded. Confirm the Step 13 root module, SQL setup, "
                         "Supabase URL and server-only key with ledger read permission. No writes attempted.")
                return
        if report is None:
            st.info("Load the ledger after the first Step 13 workflow save. No historical signals are fabricated.")
            return
        obs, ev, results = report["observations"], report["evaluations"], report["performance"]
        evaluated = {(r["symbol"], r["target_day"]) for r in ev}
        latest = {}
        for r in sorted(obs, key=lambda r:r["target_day"]):
            latest[r["symbol"]] = r
        st.caption(f"Ledger read {report['read_at']:%Y-%m-%d %H:%M:%S} UTC · last 90 calendar days plus future target dates.")
        cols = st.columns(4)
        card(cols[0], "Assets observed", f"{len(latest)}/14", BLUE, "Paired original and adaptive signals")
        card(cols[1], "Recorded signals", str(len(obs)), BLUE, "One immutable record per asset and target")
        card(cols[2], "Evaluated intervals", str(len(ev)), GREEN, "Endpoint bar completed")
        card(cols[3], "Awaiting evaluation", str(len(obs)-len(ev)), GRAY, "Pending or missing endpoint prices")
        if not obs:
            st.info("No forward observations have been recorded in this window yet. Run the workflow in save mode.")
            return
        st.markdown("**Latest saved observation by asset**")
        analytics_table([{"Asset":r["symbol"],"Signal origin":r["origin_day"],
                          "Issued (UTC)":r["issued_at"],"Target session":r["target_day"],
                          "V1 score":r["v1_score"],"V1 action":r["v1_action"],"V2 regime":r["v2_regime"],
                          "V2 action":r["v2_action"],"Outcome":"Evaluated" if (r["symbol"],r["target_day"]) in evaluated else "Pending"}
                         for r in sorted(latest.values(),key=lambda r:r["symbol"])])
        st.caption("US equities use the next not-yet-open session after the previous completed session. If that open is missed, "
                   "no signal is saved. Crypto uses yesterday's completed UTC close, targeting tomorrow's UTC open "
                   "(one additional session of delay versus historical next-open simulation).")
        if not results:
            st.info("No evaluable interval yet. The workflow waits for the endpoint session to complete before reading its opening price.")
            return
        st.markdown("**Forward performance · latest contiguous evaluated segment per asset**")
        analytics_table([{"Asset":sym,"Start":r["start"],"End":r["end"],"Intervals":r["intervals"],
                          "Evaluated total":r["evaluated"],"Segments":r["segments"],
                          "Original v1":percent(r["returns"][0]),"Adaptive v2":percent(r["returns"][1]),
                          "Buy & hold":percent(r["returns"][2]),"V1 drawdown":percent(r["drawdown"][0]),
                          "V2 drawdown":percent(r["drawdown"][1])}
                         for sym,r in sorted(results.items())])
        choice = st.selectbox("Inspect forward asset",list(sorted(results)),key="alpaca_shadow_asset")
        p = results[choice]
        fig = go.Figure()
        for name,tone in (("Original v1",BLUE),("Adaptive v2",PURPLE),("Buy & hold",GRAY)):
            fig.add_trace(go.Scatter(x=[r["Date"] for r in p["curve"]],y=[r[name] for r in p["curve"]],
                                     mode="lines+markers",name=name,line=dict(color=tone)))
        fig.update_layout(height=330,margin=dict(l=0,r=0,t=20,b=0),yaxis_title="Normalized research equity (USD)",
                          legend=dict(orientation="h"))
        st.plotly_chart(fig,use_container_width=True,key="alpaca_shadow_curve")
        st.caption("All three paths start at $1,000 independently. Long/cash only; hold preserves state. "
                   "Model costs per side: stocks 10 bp fees + 5 bp adverse slippage; crypto 25 bp + 10 bp. "
                   "Open-to-next-open marking, no forced terminal sale. No actual broker quotes or fills. "
                   "Each gap resets the comparison; only the latest contiguous evaluated segment is plotted. "
                   "No portfolio aggregation; retrospective adjusted equity prices can be revised.")
        st.warning("Forward results are experimental and may have very few intervals. No automatic orders, "
                   "strategy promotion, or trading approval. Older pending records outside the rolling window are not auto-evaluated.")



# Phase 11 Step 14 — portfolio research / hypothetical allocation only.
# Deliberately separate from Step 7/8 risk checks and all broker write paths.
PORTFOLIO_RISK_STATE = "_alpaca_portfolio_risk_review"
PORTFOLIO_RISK_SECONDS = 300
RISK_CRYPTO_RELATED_CAP = Decimal("0.10")
RISK_EQUITY_CHANGE_BRAKE = Decimal("0.02")
RISK_RECONCILE_TOL = Decimal("0.001")
RISK_CRYPTO_PROXIES = frozenset(("IBIT", "COIN", "MSTR"))
RISK_SLEEVES = ("Macro BTC", "Swing")


def risk_crypto_related(kind, broker_symbol):
    """Conservative grouping of direct crypto and selected listed proxies."""
    return kind == "crypto" or (kind == "us_equity" and broker_symbol in RISK_CRYPTO_PROXIES)


def risk_snapshot_fresh(started, finished, now):
    if not all(isinstance(v, datetime) and v.tzinfo is not None for v in (started, finished, now)):
        return False
    return started <= finished <= now and (now-started).total_seconds() <= PORTFOLIO_RISK_SECONDS


def read_portfolio_risk_snapshot(credentials):
    """Three explicit allowlisted paper GETs; never called on initial page load."""
    started = datetime.now(timezone.utc)
    account = read_paper("account", *credentials)
    positions = read_paper("positions", *credentials)
    pending = read_paper("open_orders", *credentials)
    return {"account":account, "positions":positions, "pending":pending,
            "started":started, "finished":datetime.now(timezone.utc),
            "binding":account_binding(credentials)}


def parse_risk_plan(macro_pct, proposals):
    """Validate bounded hypothetical dollar amounts; zero disables a slot."""
    pct = decimal_number(macro_pct)
    if pct is None or pct < 0 or pct > GROSS_EQUITY_CAP*100 or pct != pct.to_integral_value():
        raise ValueError("Macro envelope must be a whole percent from 0 to 20.")
    if not isinstance(proposals, (list, tuple)) or len(proposals) > 4:
        raise ValueError("At most four hypothetical allocation slots.")
    rows = []
    for row in proposals:
        if not isinstance(row, (list,tuple)) or len(row) != 3:
            raise ValueError("Invalid proposal slot.")
        sleeve, symbol, raw = row
        if sleeve not in RISK_SLEEVES or (sleeve == "Macro BTC" and symbol != "BTC/USD") or (sleeve == "Swing" and symbol not in STRATEGY_CORE):
            raise ValueError("Macro supports BTC only; swing supports the core watchlist.")
        amount = decimal_number(raw)
        if amount is None or not 0 <= amount <= Decimal("1000000") or amount.as_tuple().exponent < -2:
            raise ValueError("Enter a nonnegative USD amount with no more than two decimal places.")
        if amount:
            rows.append((sleeve,symbol,amount))
    if sum(sleeve == "Macro BTC" for sleeve,_,_ in rows) > 1 or sum(sleeve == "Swing" for sleeve,_,_ in rows) > 3:
        raise ValueError("At most one macro and three swing allocations.")
    return pct,tuple(rows)


def portfolio_risk_review(snapshot, macro_pct, proposals, now):
    """Evaluate the entire hypothetical buy batch against one paper snapshot.

    No fills, fees, quantities, prices, strategy signals, or sleeve ownership
    are inferred. All existing inventory is unassigned; its full marked value
    reduces each requested sleeve's headroom conservatively and only counts once
    towards aggregate portfolio exposure. Sells and broker routing are out of scope.
    """
    pct, rows = parse_risk_plan(macro_pct,proposals)
    result = {"checks":[], "positions":[], "projected":[], "sleeves":[], "stress":[],
              "proposals":rows, "macro_pct":pct, "metrics":None}
    checks=result["checks"]

    def check(label, ok, detail):
        checks.append((label, bool(ok), detail))
        return bool(ok)

    if not isinstance(snapshot,dict):
        check("Snapshot available",False,"Read a paper account snapshot first.")
        return result
    if not check("Snapshot freshness",risk_snapshot_fresh(snapshot.get("started"),snapshot.get("finished"),now),
                 "All broker reads must have started no more than five minutes ago."):
        return result
    account,positions,pending = (snapshot.get(k) for k in ("account","positions","pending"))
    if not check("Required broker responses",isinstance(account,dict) and isinstance(positions,list) and isinstance(pending,list),
                 "Account, positions and open orders must all be available; missing is not empty."):
        return result
    equity,cash,bp,prior = (decimal_number(account.get(k)) for k in ("equity","cash","non_marginable_buying_power","last_equity"))
    if not check("Reported equity and cash",equity is not None and equity>0 and cash is not None and cash>=0 and bp is not None and bp>=0,
                 "Positive USD equity and nonnegative cash / non-marginable buying power required."):
        return result
    check("Account active / USD / unrestricted",
          account.get("status")=="ACTIVE" and account.get("currency")=="USD" and
          all(account.get(k) is False for k in ("account_blocked","trading_blocked","trade_suspended_by_user")),
          "All three account restriction flags must explicitly be false.")
    if not check("USD valuation",account.get("currency")=="USD","Other account currencies are not supported."):
        return result
    check("No open orders",len(pending)==0,
          f"{len(pending)} open orders returned; pending-order cash and fills are not modeled.")
    if any(PREVIEW_ASSETS[symbol][1]=="crypto" for _,symbol,_ in rows):
        check("Crypto account active",account.get("crypto_status")=="ACTIVE","Broker crypto permission must explicitly be active.")

    with localcontext() as ctx:
        ctx.prec=60
        by_asset={}
        for p in positions:
            if not isinstance(p,dict):
                break
            kind=p.get("asset_class")
            sym=canonical_preview_symbol(p.get("symbol"),kind)
            qty,value=decimal_number(p.get("qty")),decimal_number(p.get("market_value"))
            raw_available=p.get("qty_available")
            available=qty if raw_available is None else decimal_number(raw_available)
            ident=(kind,sym)
            if (kind not in ("crypto","us_equity") or not sym or not re.fullmatch(r"[A-Z0-9.\-]{1,32}",sym)
                or p.get("side")!="long" or qty is None or qty<=0 or value is None or value<=0
                or available is None or available<0 or available>qty or ident in by_asset):
                break
            by_asset[ident]=value
        if not check("Complete long-only holdings",len(by_asset)==len(positions),
                     "All positions, including non-watchlist holdings, must have valid positive marks and no shorts or duplicates."):
            return result
        gross=sum(by_asset.values(),Decimal(0))
        crypto=sum((value for (kind,sym),value in by_asset.items() if risk_crypto_related(kind,sym)),Decimal(0))
        total=sum((amount for _,_,amount in rows),Decimal(0))
        cap=min(ORDER_DOLLAR_CAP,equity*ORDER_EQUITY_CAP)
        gross_cap=equity*GROSS_EQUITY_CAP
        symbol_cap=equity*SYMBOL_EQUITY_CAP
        cluster_cap=equity*RISK_CRYPTO_RELATED_CAP
        cash_floor=equity*(1-GROSS_EQUITY_CAP)
        cash_capacity=min(cash,bp)
        cash_needed=total*(1+BUY_RESERVE)
        cash_after=cash-cash_needed
        discrepancy=cash+gross-equity
        check("Equity / holdings reconciliation",abs(discrepancy)<=max(Decimal("1"),equity*RISK_RECONCILE_TOL),
              f"Cash + marked holdings minus equity: {dec_money(discrepancy)}. Non-atomic reads tolerate the greater of $1 or 0.10% of equity.")
        delta=(equity/prior-1) if prior is not None and prior>0 else None
        check("Broker equity-change brake",delta is not None and delta>-RISK_EQUITY_CHANGE_BRAKE,
              "New-risk test blocked if equity is down at least 2% from broker last_equity, or baseline is missing. Not cash-flow-adjusted P/L or peak drawdown.")
        after=dict(by_asset)
        added={}
        by_sleeve={s:Decimal(0) for s in RISK_SLEEVES}
        seen=set()
        for sleeve,symbol,amount in rows:
            legacy,kind=PREVIEW_ASSETS[symbol]
            ident=(kind,legacy)
            check(f"{sleeve} · {symbol} · per-buy budget", MIN_BUY_VALUE<=amount<=cap,
                  f"{dec_money(amount)} proposed; range {dec_money(MIN_BUY_VALUE)}–{dec_money(cap)} before buffer.")
            check(f"{symbol} · no repeated buy slot",ident not in seen,
                  "Duplicate active symbols across both sleeves are blocked until strategy inventory attribution exists.")
            seen.add(ident)
            added[ident]=added.get(ident,Decimal(0))+amount
            after[ident]=after.get(ident,Decimal(0))+amount
            by_sleeve[sleeve]+=amount
        gross_after=gross+total
        cluster_after=sum((v for (k,s),v in after.items() if risk_crypto_related(k,s)),Decimal(0))
        check("Cash-only batch capacity",cash_needed<=cash_capacity,
              f"Combined proposed value plus 1% test buffer {dec_money(cash_needed)}; usable cash-only capacity {dec_money(cash_capacity)}.")
        check("Minimum cash reserve",cash_after>=cash_floor,
              f"Projected cash after buffer {dec_money(cash_after)}; required reserve {dec_money(cash_floor)} (80% of snapshot equity).")
        check("Aggregate marked exposure",gross_after<=gross_cap,
              f"Projected gross {dec_money(gross_after)}; fixed cap {dec_money(gross_cap)} (20% of snapshot equity).")
        max_asset=max(after.values(),default=Decimal(0))
        check("Maximum single-asset exposure",max_asset<=symbol_cap,
              f"Largest projected position {dec_money(max_asset)}; cap {dec_money(symbol_cap)} (5%). All current holdings included.")
        check("Crypto-related concentration",cluster_after<=cluster_cap,
              f"Projected {dec_money(cluster_after)}; cap {dec_money(cluster_cap)} (10%). Direct crypto + IBIT, COIN, MSTR; not ETF look-through.")
        for sleeve,weight in (("Macro BTC",pct/100),("Swing",GROSS_EQUITY_CAP-pct/100)):
            budget=equity*weight
            req=by_sleeve[sleeve]
            remaining=max(Decimal(0),budget-gross-req)
            # An inactive sleeve is not a requirement to liquidate existing,
            # unassigned inventory. Any active sleeve reserves all of it.
            if req:
                check(f"{sleeve} envelope",gross+req<=budget,
                      f"Existing unassigned inventory {dec_money(gross)} plus this sleeve's proposal {dec_money(req)} must fit {dec_money(budget)}.")
            result["sleeves"].append({"sleeve":sleeve,"cap":budget,"fraction":weight*100,
                                      "unassigned":gross,"request":req,"headroom":remaining})
        for ident,value in sorted(after.items(),key=lambda kv:(-kv[1],kv[0])):
            kind,sym=ident
            now_value=by_asset.get(ident,Decimal(0))
            symbol=next((s for s,v in PREVIEW_ASSETS.items() if v==(sym,kind)),sym)
            result["projected"].append({"symbol":symbol,"group":"Crypto-related" if risk_crypto_related(kind,sym) else "Other US equity",
                                        "current":now_value,"added":added.get(ident,Decimal(0)),
                                        "projected":value,"weight":value/equity*100,"within":value<=symbol_cap})
        result["positions"]=[r for r in result["projected"] if r["current"]>0]
        # Simultaneous illustrative mark shocks, excluding buffer which is
        # an affordability reserve rather than a booked actual fee.
        for name,cr,eq in (("Illustrative selloff",Decimal("0.20"),Decimal("0.10")),
                           ("Illustrative severe selloff",Decimal("0.40"),Decimal("0.20"))):
            current_loss=crypto*cr+(gross-crypto)*eq
            projected_loss=cluster_after*cr+(gross_after-cluster_after)*eq
            result["stress"].append({"scenario":name,"crypto_shock":-cr*100,"equity_shock":-eq*100,
                                     "current_loss":-current_loss,"projected_loss":-projected_loss,
                                     "projected_equity_loss":-projected_loss/equity*100})
        result["metrics"]={"equity":equity,"cash":cash,"gross":gross,"gross_after":gross_after,
                           "crypto":crypto,"crypto_after":cluster_after,"gross_cap":gross_cap,"symbol_cap":symbol_cap,
                           "cash_floor":cash_floor,"cash_after":cash_after,"cash_needed":cash_needed,
                           "cash_capacity":cash_capacity,"total":total,"per_buy_cap":cap,
                           "gross_headroom":max(Decimal(0),gross_cap-gross),
                           "cash_headroom":max(Decimal(0),min(cash_capacity,cash-cash_floor)/(1+BUY_RESERVE)),
                           "delta":None if delta is None else delta*100}
    return result


def show_portfolio_risk(snapshot, credentials):
    with st.expander("Step 14 · Portfolio risk & capital allocation",expanded=False):
        st.caption("PAPER research only · one shared account, macro BTC and swing envelopes · hypothetical simultaneous buy budgets. "
                   "No orders, database writes, or changes to manual execution.")
        pct=st.slider("Macro envelope (% of paper equity)",min_value=0,max_value=20,value=10,step=1,
                      key="alpaca_risk_macro_pct",help="The remainder of the fixed 20% aggregate exposure budget is assigned to swing.")
        st.caption("Illustrative test limits: total gross exposure 20%; minimum cash reserve 80%; single asset 5%; "
                   "crypto-related cluster 10%; each buy ≤ $1,000 or 1% of equity, whichever is lower; 1% affordability buffer. "
                   "New risk blocked at −2% broker equity change from last_equity, or if the baseline is unavailable.")
        macro_col,swing_col=st.columns([1,2])
        with macro_col:
            st.markdown("**Macro BTC**")
            macro_amount=st.number_input("BTC/USD hypothetical buy budget (USD)",min_value=0.,max_value=1000000.,
                                        value=0.,step=100.,format="%.2f",key="alpaca_risk_macro_amount")
        proposals=[("Macro BTC","BTC/USD",macro_amount)]
        with swing_col:
            st.markdown("**Swing · up to three candidate buys**")
            for i in range(3):
                a,b=st.columns([1,1])
                with a:
                    sym=st.selectbox(f"Asset {i+1}",list(STRATEGY_CORE),
                                     index=(1+i)%len(STRATEGY_CORE),key=f"alpaca_risk_swing_symbol_{i}")
                with b:
                    amount=st.number_input(f"USD budget {i+1}",min_value=0.,max_value=1000000.,
                                           value=0.,step=100.,format="%.2f",key=f"alpaca_risk_swing_amount_{i}")
                proposals.append(("Swing",sym,amount))
        st.caption("Zero disables a slot. Enter notional budgets only, not quantities or limit prices. No strategy signals or live quotes "
                   "are used, no position ownership is inferred, and this is not an executable trade plan.")
        clicked=st.button("Read paper snapshot & test portfolio limits",key="alpaca_risk_review",use_container_width=True)
        report=st.session_state.get(PORTFOLIO_RISK_STATE)
        try:
            parsed=parse_risk_plan(pct,proposals)
        except ValueError as err:
            if clicked: st.error(str(err))
            st.session_state.pop(PORTFOLIO_RISK_STATE,None)
            return
        if (not isinstance(report,dict) or report.get("binding")!=account_binding(credentials)
            or report.get("inputs")!=parsed or not risk_snapshot_fresh(report.get("started"),report.get("finished"),datetime.now(timezone.utc))):
            st.session_state.pop(PORTFOLIO_RISK_STATE,None)
            report=None
        # Main snapshot refresh or a manual submission receipt invalidates the older research view.
        receipt=st.session_state.get(RECEIPT_STATE)
        if report is not None:
            newest_main=snapshot.get("finished_utc")
            receipt_time=receipt.get("created_utc") if isinstance(receipt,dict) else None
            if any(isinstance(t,datetime) and t.tzinfo is not None and t>=report["started"] for t in (newest_main,receipt_time)):
                st.session_state.pop(PORTFOLIO_RISK_STATE,None)
                report=None
        if clicked:
            st.session_state.pop(PORTFOLIO_RISK_STATE,None)
            report=None
            try:
                with st.spinner("Reading account, positions and open orders; testing hypothetical limits…"):
                    current=read_portfolio_risk_snapshot(credentials)
                    reviewed=portfolio_risk_review(current,pct,proposals,datetime.now(timezone.utc))
                    report={**current,"inputs":parsed,"reviewed":reviewed}
                st.session_state[PORTFOLIO_RISK_STATE]=report
            except PaperReadError as err:
                st.error("Portfolio snapshot unavailable. "+str(err))
                return
            except Exception:
                st.error("Portfolio risk review could not complete. No orders sent.")
                return
        if report is None:
            st.info("Run the review to see current exposure and proposed risk results. Results expire after five minutes or input changes.")
            return
        r=report["reviewed"]
        st.caption(f"Paper snapshot {report['started']:%Y-%m-%d %H:%M:%S}–{report['finished']:%H:%M:%S} UTC · "
                   "separate, non-atomic account reads; not a quote or broker approval.")
        failed=[label for label,ok,_ in r["checks"] if not ok]
        if failed:
            st.error(f"Hypothetical portfolio risk checks blocked ({len(failed)}). No orders sent.")
        elif r["proposals"]:
            st.success("Hypothetical portfolio limits passed · NOT order approval · no orders sent.")
        else:
            st.info("Current snapshot satisfies the displayed policy checks. No nonzero buy budget entered.")
        m=r["metrics"]
        if m is not None:
            cols=st.columns(5)
            card(cols[0],"Paper equity",dec_money(m["equity"]),BLUE,"Reported account equity")
            card(cols[1],"Current gross",f"{m['gross']/m['equity']*100:.2f}%",BLUE,dec_money(m["gross"])+" marked")
            card(cols[2],"Projected gross",f"{m['gross_after']/m['equity']*100:.2f}%",
                 RED if m["gross_after"]>m["gross_cap"] else GREEN,"20% test cap")
            card(cols[3],"Crypto-related after",f"{m['crypto_after']/m['equity']*100:.2f}%",
                 RED if m["crypto_after"]>m["equity"]*RISK_CRYPTO_RELATED_CAP else PURPLE,"10% test cap")
            card(cols[4],"Projected cash",dec_money(m["cash_after"]),
                 RED if m["cash_after"]<m["cash_floor"] else GREEN,"After illustrative buffer")
            c1,c2,c3=st.columns(3)
            c1.metric("Aggregate exposure headroom",dec_money(m["gross_headroom"]))
            c2.metric("Cash-reserve-limited headroom",dec_money(m["cash_headroom"]))
            c3.metric("Combined proposed buys",dec_money(m["total"]))
            st.caption("Headroom values are separate upper bounds, not approved buying capacity. Individual, concentration, sleeve and other checks may reduce or block them.")
            st.markdown("**Capital envelopes**")
            analytics_table([{"Sleeve":s["sleeve"],"Cap (% equity)":f"{s['fraction']:.0f}%",
                              "Capital budget":dec_money(s["cap"]),"Existing unassigned":dec_money(s["unassigned"]),
                              "Proposed buys":dec_money(s["request"]),"Remaining envelope":dec_money(s["headroom"])} for s in r["sleeves"]])
            st.caption("Current broker holdings are unassigned. Their full marked value conservatively reduces each active sleeve's budget; "
                       "global exposure counts it only once. This is not attribution of positions or P/L to either strategy.")
            if r["projected"]:
                st.markdown("**Current versus projected exposure by asset**")
                analytics_table([{"Asset":p["symbol"],"Risk group":p["group"],"Current":dec_money(p["current"]),
                                  "Proposed":dec_money(p["added"]),"Projected":dec_money(p["projected"]),
                                  "Projected weight":f"{p['weight']:.2f}%","5% cap":"PASS" if p["within"] else "BLOCK"}
                                 for p in r["projected"]])
            else:
                st.info("No held positions or proposed buy allocations.")
            st.markdown("**Illustrative mark-to-market stress scenarios**")
            analytics_table([{"Scenario":s["scenario"],"Crypto-related shock":f"{s['crypto_shock']:.0f}%",
                              "Other equity shock":f"{s['equity_shock']:.0f}%",
                              "Current modeled P/L":dec_money(s["current_loss"]),
                              "Projected modeled P/L":dec_money(s["projected_loss"]),
                              "Projected loss / equity":f"{s['projected_equity_loss']:.2f}%"} for s in r["stress"]])
            st.caption("Simultaneous hypothetical price shocks (not forecasts, probability estimates, or worst-case limits). "
                       "Underlying marks and the snapshot equity denominator are fixed; no liquidation, margin, fees, or ETF look-through modeled.")
        st.markdown("**Portfolio policy checks**")
        analytics_table([{"Check":label,"Result":"PASS" if ok else "BLOCK","Details":detail} for label,ok,detail in r["checks"]])
        st.warning("Step 14 is a separate research sandbox. It does not change Step 8's manually confirmed paper limit orders, "
                   "authorize any automated trades, assign holdings to strategies, or make position recommendations. "
                   "Actual broker quotes, tradability, quantity increments, market hours, fees and fill behavior are not checked here.")



# Phase 11 Step 15 — research-to-portfolio planner. No broker writes.
PLANNER_STATE = "_alpaca_macro_swing_planner"
PLANNER_MODEL = "p11s15-consensus-review-r1"
PLANNER_EXPERIMENT = "p11s13-v1-v2-r1"


def planner_number(value):
    d=decimal_number(value)
    if d is None or d<0 or d>Decimal("1000000") or d.as_tuple().exponent < -2:
        raise ValueError("Enter a nonnegative hypothetical USD budget with at most two decimal places.")
    return d


def planner_inputs(macro_pct,macro_budget,swing_budget):
    pct,_=parse_risk_plan(macro_pct,[])
    return pct,planner_number(macro_budget),planner_number(swing_budget)


def read_planner_macro():
    """Use the existing macro research source and exact executive classification.

    Reuse the verified single-page resolver; do not execute the page's main()
    or call its persistence/UI functions. No source history is modified.
    """
    from macro_cycle_snapshot_job import load_dashboard_module, ROOT
    from macro_cycle_live import refresh
    from macro_executive_overview import executive_snapshot
    module=load_dashboard_module()
    frame=pd.read_csv(ROOT/"macro_cycle_data"/"daily_indicators.csv",usecols=["date","close"])
    frame["date"]=pd.to_datetime(frame["date"],errors="raise")
    frame=frame.sort_values("date")
    if (frame.empty or frame.date.isna().any() or frame.date.duplicated().any()
            or not frame.date.diff().dropna().eq(pd.Timedelta(days=1)).all()):
        raise ValueError("Macro source history is incomplete")
    if any(num(x) is None or float(x)<=0 for x in frame.close):
        raise ValueError("Invalid macro history prices")
    # Same through-now refresh as the current Macro Cycle dashboard; the
    # existing refresh removes the unfinished UTC candle and checks overlap.
    daily,error=refresh(frame.set_index("date").close,through_now=True)
    now=datetime.now(timezone.utc)
    if daily.empty or num(error) is None or not 0<=float(error)<=.02:
        raise ValueError("Verified macro price refresh unavailable")
    last=pd.Timestamp(daily.date.iloc[-1])
    if pd.isna(last) or last.tzinfo is not None or last!=last.normalize() or last.date()>=now.date():
        raise ValueError("Invalid completed macro candle")
    # Do not render or load adaptive forecast ledgers. These two existing
    # research functions use completed daily data only.
    signals=module.adaptive_signals(daily)
    fresh=last.date()==now.date()-timedelta(days=1)
    state=executive_snapshot(signals,daily,fresh)
    return {"asof":state["date"],"primary":state["primary"][0],
            "structure":state["structure"][0],"price":state["price"],
            "source_fresh":state["fresh"],"overlap_error":float(error),
            "read_at":now}


def read_planner_swing(now):
    # Narrow GET-only reuse of Step 13's existing server-side ledger client.
    import strategy_shadow_core as shadow
    if shadow.EXPERIMENT!=PLANNER_EXPERIMENT or tuple(shadow.SYMBOLS)!=STRATEGY_CORE:
        raise ValueError("Forward strategy identity mismatch")
    def secret(name):
        value=os.environ.get(name)
        if not value:
            try: value=st.secrets.get(name,"")
            except Exception: value=""
        return value.strip() if isinstance(value,str) else ""
    ledger=shadow.Ledger(secret("SUPABASE_URL"),secret("STRATEGY_SHADOW_SUPABASE_KEY") or secret("SUPABASE_KEY"))
    return ledger.read(shadow.OBS,now.date()-timedelta(days=10))


def planner_timestamp(raw):
    if not isinstance(raw,str):
        raise ValueError("Missing timestamp")
    d=datetime.fromisoformat(raw.replace("Z","+00:00"))
    if d.tzinfo is None:
        raise ValueError("Timestamp lacks timezone")
    return d.astimezone(timezone.utc)


def planner_latest_observations(rows,now):
    """Select latest immutable observations, not reconstructed history.

    One malformed record blocks the entire swing input rather than silently
    substituting an older observation for that asset.
    """
    if not isinstance(rows,list) or len(rows)>300:
        raise ValueError("Forward ledger read is incomplete or oversized")
    latest={}; seen=set()
    mapping={"Bullish":"BUY","Recovery":"BUY","Bearish":"SELL","Mixed":"HOLD"}
    for raw in rows:
        if not isinstance(raw,dict) or raw.get("experiment")!=PLANNER_EXPERIMENT or raw.get("symbol") not in STRATEGY_CORE:
            raise ValueError("Unexpected forward ledger record")
        sym=raw["symbol"]
        origin=date.fromisoformat(raw["origin_day"])
        target=date.fromisoformat(raw["target_day"])
        issued=planner_timestamp(raw["issued_at"])
        observed=planner_timestamp(raw["observed_at"])
        target_open=planner_timestamp(raw["target_open_at"])
        score=raw["v1_score"]
        action="BUY" if isinstance(score,int) and score>=60 else "SELL" if isinstance(score,int) and score<=-60 else "HOLD"
        v2=mapping.get(raw.get("v2_regime"))
        if (type(score) is not int or score not in range(-100,101,20) or raw.get("v1_action")!=action
            or v2 is None or raw.get("v2_action")!=v2 or not origin<target or
            not observed<=issued<=now or not issued<target_open or (sym,target) in seen):
            raise ValueError("Invalid immutable forward record")
        if PREVIEW_ASSETS[sym][1]=="crypto":
            if (target!=origin+timedelta(days=2) or origin!=issued.date()-timedelta(days=1)
                or target_open!=datetime.combine(target,datetime.min.time(),timezone.utc)):
                raise ValueError("Invalid crypto target timing")
        else:
            if (target_open.astimezone(STRATEGY_ET).date()!=target or origin>=issued.astimezone(STRATEGY_ET).date()
                or (target-origin).days>7 or target.weekday()>=5):
                raise ValueError("Invalid equity target timing")
        seen.add((sym,target))
        out={"symbol":sym,"origin":origin,"target":target,"issued":issued,"target_open":target_open,
             "score":score,"v1":action,"v2":v2,"regime":raw["v2_regime"]}
        if sym not in latest or target>latest[sym]["target"]:
            latest[sym]=out
    return latest


def research_metric_number(value):
    """Exact finite research metric; not an order quantity or currency amount.

    Research overlap ratios and provider float closes may have >12 decimal
    places. Keep the original finite magnitude bound without applying the
    order-sizing precision restriction. Never use for executable quantities.
    """
    if value is None or isinstance(value,bool) or not isinstance(value,(str,int,float,Decimal)):
        return None
    raw=str(value).strip()
    if not raw or len(raw)>64:return None
    try:
        d=Decimal(raw)
        return d if d.is_finite() and d.copy_abs()<=MAX_NUMBER else None
    except (DecimalException,ValueError,OverflowError):
        return None


def planner_macro_status(source, now):
    if not isinstance(source,dict):
        return {"primary":"Unavailable","asof":None,"structure":None,"fresh":False,"intent":"WAIT",
                "reason":"Verified macro source not available."}
    primary=source.get("primary")
    choices={"ACCUMULATION ZONE":("ACCUMULATION REVIEW","Research accumulation conditions; recovery not confirmed."),
             "RECOVERY SETUP":("RECOVERY REVIEW","Research recovery conditions confirmed."),
             "EXIT WATCH":("EXIT REVIEW","Research exit conditions; no sell proposal without attributed inventory."),
             "WAIT / MONITOR":("MONITOR","No confirmed primary macro entry or exit setup.")}
    try:
        asof=date.fromisoformat(source["asof"])
        price=research_metric_number(source["price"])
        overlap=research_metric_number(source["overlap_error"])
        valid=(primary in choices and price is not None and price>0 and overlap is not None and 0<=overlap<=D_TWO_PERCENT
               and source.get("source_fresh") is True and asof==now.date()-timedelta(days=1))
    except (TypeError,ValueError,KeyError):
        valid=False
        asof=None
    if not valid:
        return {"primary":primary if primary in choices else "Unavailable","asof":asof,
                "structure":source.get("structure"),"fresh":False,"intent":"WAIT",
                "reason":"Expected completed UTC candle or source validation unavailable. No macro candidate."}
    intent,why=choices[primary]
    return {"primary":primary,"asof":asof,"structure":source.get("structure"),"fresh":True,"intent":intent,"reason":why}


D_TWO_PERCENT=Decimal("0.02")


def build_research_plan(macro_source, swing_rows, snapshot, inputs, now):
    """Create a maximum four-slot notional-only scenario and reuse Step 14.

    Macro uses the existing legacy executive state; swing tests an explicitly
    unvalidated V1/V2 agreement gate. No SELL order, order price, position
    assignment, broker eligibility claim, or automatic execution is produced.
    """
    pct,macro_budget,swing_budget=inputs
    base=portfolio_risk_review(snapshot,pct,[],now)
    known=base["metrics"] is not None
    held={p["symbol"] for p in base["positions"]} if known else set()
    status=planner_macro_status(macro_source,now)
    proposals=[]
    if status["fresh"] and status["intent"] in ("ACCUMULATION REVIEW","RECOVERY REVIEW"):
        if not known:
            status["disposition"]="BLOCK · holdings unavailable"
        elif "BTC/USD" in held:
            status["disposition"]="REVIEW · existing BTC holding is unassigned"
        elif not macro_budget:
            status["disposition"]="SKIP · zero test budget"
        else:
            status["disposition"]="HYPOTHETICAL BUY CANDIDATE"
            proposals.append(("Macro BTC","BTC/USD",macro_budget))
    elif status["intent"]=="EXIT REVIEW":
        status["disposition"]="REVIEW ONLY · no sale or ownership inferred"
    else:
        status["disposition"]="NO NEW BUY CANDIDATE"

    latest={}; swing_available=False
    if swing_rows is not None:
        try:
            latest=planner_latest_observations(swing_rows,now)
            swing_available=True
        except (ValueError,TypeError,KeyError,OverflowError):
            # Ledger malformed; no candidates, never substitute partial reads.
            pass
    visible=[]; candidates=[]
    for sym in STRATEGY_CORE:
        row=latest.get(sym)
        item={"symbol":sym,"origin":None,"target_open":None,"issued":None,"v1":None,"score":None,
              "v2":None,"regime":None,"state":"UNAVAILABLE","reason":"No valid saved forward observation."}
        if row is not None:
            item.update(origin=row["origin"],target_open=row["target_open"],issued=row["issued"],
                        v1=row["v1"],score=row["score"],v2=row["v2"],regime=row["regime"])
            live_window=row["target_open"]>now+timedelta(seconds=30)
            if not live_window:
                item.update(state="TARGET PASSED",reason="Original target is open or too near; no backdated candidate.")
            elif sym=="BTC/USD":
                item.update(state="MACRO RESERVED",reason="BTC is reserved for the macro sleeve in this test.")
            elif row["v1"]==row["v2"]=="SELL":
                item.update(state="EXIT REVIEW",reason="Both models indicate SELL; no existing holding attributed to swing.")
            elif row["v1"]==row["v2"]=="BUY":
                if not known:
                    item.update(state="BLOCK",reason="Complete broker holdings unavailable.")
                elif sym in held:
                    item.update(state="REVIEW",reason="Existing position is unassigned; no automated addition.")
                elif not swing_budget:
                    item.update(state="SKIP",reason="Zero swing test budget.")
                else:
                    item.update(state="QUALIFIED FOR TEST",reason="Both research rules indicate BUY before original target.")
                    candidates.append(item)
            else:
                item.update(state="MONITOR",reason="Both BUY conditions not present; no new-risk candidate.")
        visible.append(item)
    # Fixed deterministic priority, not a ranking of predicted returns.
    candidates.sort(key=lambda r:(-r["score"],r["symbol"]))
    for i,item in enumerate(candidates):
        if i<3:
            item.update(state="HYPOTHETICAL BUY CANDIDATE",reason="Consensus gate; prioritized by V1 score, then symbol.")
            proposals.append(("Swing",item["symbol"],swing_budget))
        else:
            item.update(state="WAIT · SLOT LIMIT",reason="Three swing slots maximum; not a risk or return ranking.")

    risk=portfolio_risk_review(snapshot,pct,proposals,now)
    blocked=[label for label,ok,_ in risk["checks"] if not ok]
    return {"macro":status,"swing":visible,"swing_available":swing_available,"proposals":proposals,
            "risk":risk,"blocked":blocked,"eligible_swing":len(candidates),
            "status":"BLOCK" if blocked else "RESEARCH LIMITS PASS" if proposals else "NO BUY CANDIDATES"}


def render_planner_result(result, macro_source, report):
    a,b,c,d=st.columns(4)
    macro=result["macro"]
    card(a,"Macro research state",macro["primary"],BLUE if macro["fresh"] else GRAY,
         f"Completed UTC candle {macro['asof']}" if macro["asof"] else "Source unavailable")
    card(b,"Swing consensus candidates",str(result["eligible_swing"]),PURPLE,"At most three selected for test")
    card(c,"Proposed notional",dec_money(sum((r[2] for r in result["proposals"]),Decimal(0))),BLUE,"No executable quantities")
    card(d,"Portfolio gate",result["status"],RED if result["blocked"] else GREEN if result["proposals"] else GRAY,
         "Research only · never submits")
    st.markdown("**Macro BTC decision research**")
    st.write(macro["intent"]+" · "+macro["disposition"])
    st.caption(macro["reason"] + (f" · Market structure: {macro['structure']}" if macro["structure"] else ""))
    if macro["fresh"] and isinstance(macro_source,dict):
        st.caption(f"Verified macro completed close: {dec_money(decimal_number(macro_source['price']))} · "
                   f"Maximum historical overlap difference: {macro_source['overlap_error']:.2%}. Not a live quote.")
    if report.get("macro_error"):
        st.warning(report["macro_error"])
    st.markdown("**Swing · saved forward research observations**")
    if not result["swing_available"]:
        st.warning(report.get("swing_error") or "Forward ledger data unavailable or inconsistent; all swing candidates withheld.")
    analytics_table([{"Asset":r["symbol"],"Origin":str(r["origin"]) if r["origin"] else None,
                      "Original target open (UTC)":r["target_open"].strftime("%Y-%m-%d %H:%M:%S") if r["target_open"] else None,
                      "V1 score":r["score"],"V1":r["v1"],"V2":r["v2"],"V2 regime":r["regime"],
                      "Planner status":r["state"],"Reason":r["reason"]} for r in result["swing"]])
    st.caption("Uses the most recent recorded Step 13 observation per asset. A past target is displayed but never reused for a new candidate. "
               "This is a new, unvalidated agreement rule, not a strategy selected for superior expected returns. BTC is macro-only here.")
    st.markdown("**Combined hypothetical allocation**")
    if result["proposals"]:
        analytics_table([{"Sleeve":s,"Asset":sym,"USD test notional":dec_money(amount),"Batch risk":result["status"]}
                         for s,sym,amount in result["proposals"]])
    else:
        st.info("No hypothetical buy candidates under the current research rules. Exit and hold conditions are review-only.")
    risk=result["risk"]
    if risk["metrics"] is not None:
        m=risk["metrics"]
        w1,w2,w3=st.columns(3)
        w1.metric("Projected gross",f"{m['gross_after']/m['equity']*100:.2f}%")
        w2.metric("Projected cash after buffer",dec_money(m["cash_after"]))
        w3.metric("Projected crypto-related exposure",f"{m['crypto_after']/m['equity']*100:.2f}%")
        analytics_table([{"Sleeve":s["sleeve"],"Capital budget":dec_money(s["cap"]),"Existing unassigned":dec_money(s["unassigned"]),
                          "Proposed buys":dec_money(s["request"]),"Remaining envelope":dec_money(s["headroom"])}
                         for s in risk["sleeves"]])
    if result["blocked"]:
        st.error("Step 14 portfolio checks blocked the entire hypothetical batch: "+", ".join(result["blocked"]))
    elif result["proposals"]:
        st.success("Step 14 research limits passed. Not an order approval; no orders sent.")
    st.markdown("**Step 15 portfolio checks**")
    analytics_table([{"Check":label,"Result":"PASS" if ok else "BLOCK","Details":detail} for label,ok,detail in risk["checks"]])
    st.warning("Research planner only. No order transmission, live quote checks, position ownership, automatic repeated buys or "
               "selling, or database writes. Future strategy attribution and execution readiness require separate validation.")


def show_research_planner(main_snapshot, credentials):
    with st.expander("Step 15 · Macro & swing research planner",expanded=False):
        st.caption("Read-only integration of the existing macro executive assessment, Step 13 saved observations, and Step 14 portfolio policy.")
        pct=st.slider("Macro share (% of paper equity)",min_value=0,max_value=20,value=10,step=1,key="alpaca_planner_pct")
        a,b=st.columns(2)
        with a:
            macro_budget=st.number_input("Macro BTC candidate test budget (USD)",min_value=0.,max_value=1000000.,
                                         value=500.,step=100.,format="%.2f",key="alpaca_planner_macro")
        with b:
            swing_budget=st.number_input("Per swing candidate test budget (USD)",min_value=0.,max_value=1000000.,
                                         value=500.,step=100.,format="%.2f",key="alpaca_planner_swing")
        st.caption("Fixed research scenario: macro accumulation/recovery only if no BTC position; swing uses V1 and V2 BUY agreement and ranks qualifying "
                   "assets by V1 score then symbol. Existing holdings remain unassigned; no adds, duplicate slots or sale proposals. "
                   "Zero budget disables that sleeve. The 20% aggregate paper policy remains unchanged.")
        clicked=st.button("Read research sources & test combined plan",use_container_width=True,key="alpaca_planner_run")
        try:
            inputs=planner_inputs(pct,macro_budget,swing_budget)
        except ValueError as exc:
            st.session_state.pop(PLANNER_STATE,None)
            if clicked: st.error(str(exc))
            return
        report=st.session_state.get(PLANNER_STATE)
        now=datetime.now(timezone.utc)
        if (not isinstance(report,dict) or report.get("binding")!=account_binding(credentials) or report.get("inputs")!=inputs
            or not risk_snapshot_fresh(report.get("started"),report.get("finished"),now)):
            st.session_state.pop(PLANNER_STATE,None)
            report=None
        receipt=st.session_state.get(RECEIPT_STATE)
        if report is not None:
            moments=(main_snapshot.get("finished_utc"),receipt.get("created_utc") if isinstance(receipt,dict) else None)
            if any(isinstance(t,datetime) and t.tzinfo is not None and t>=report["started"] for t in moments):
                st.session_state.pop(PLANNER_STATE,None)
                report=None
        if clicked:
            st.session_state.pop(PLANNER_STATE,None)
            macro=rows=None
            macro_error=swing_error=None
            with st.spinner("Reading verified macro BTC context, saved swing observations and fresh paper balances…"):
                try: macro=read_planner_macro()
                except Exception: macro_error="Macro refresh or validation unavailable. No macro candidate; check the Macro Cycle page and try later."
                try: rows=read_planner_swing(datetime.now(timezone.utc))
                except Exception: swing_error="Saved forward ledger unavailable. No swing candidates; check Step 13 and try later."
                try:
                    paper=read_portfolio_risk_snapshot(credentials)
                except PaperReadError as exc:
                    st.error("Fresh paper review unavailable. "+str(exc))
                    return
                except Exception:
                    st.error("Fresh paper review unavailable. No orders sent.")
                    return
            report={"binding":account_binding(credentials),"inputs":inputs,"started":paper["started"],"finished":paper["finished"],
                    "snapshot":paper,"macro":macro,"rows":rows,"macro_error":macro_error,"swing_error":swing_error}
            st.session_state[PLANNER_STATE]=report
        if report is None:
            st.info("Run the planner to read research and test the batch. No background requests. Results expire on interaction after five minutes or input changes.")
            return
        try:
            # Re-check time-sensitive eligibility on each UI rerun.
            result=build_research_plan(report["macro"],report["rows"],report["snapshot"],inputs,datetime.now(timezone.utc))
        except Exception:
            st.session_state.pop(PLANNER_STATE,None)
            st.error("Planner data could not be validated. No hypothetical allocation approved and no orders sent.")
            return
        st.caption(f"Broker snapshot {report['started']:%Y-%m-%d %H:%M:%S}–{report['finished']:%H:%M:%S} UTC · "
                   "hypothetical notional amounts only; non-atomic GET reads.")
        render_planner_result(result,report["macro"],report)



# Phase 11 Step 16 — immutable, confirmed manual paper-order evidence.
# No broker writes; never assign net account inventory or authorize trading.
JOURNAL_STATE = "_alpaca_paper_order_journal"
JOURNAL_TABLE = "strategy_paper_order_journal"
JOURNAL_SOURCE = "p11s16-step8-filled-r1"
JOURNAL_MAX_ROWS = 500
JOURNAL_FIELDS = ("account_ref","order_id","client_order_id","owner","source","symbol","side",
                  "filled_qty","filled_avg_price","submitted_at","filled_at")
JOURNAL_REF = re.compile(r"[0-9a-f]{64}\Z")


def journal_uuid(value):
    if not isinstance(value,str):
        raise ValueError("Missing broker order/account identity")
    canonical=str(uuid.UUID(value))
    if canonical != value.lower() or canonical == str(uuid.UUID(int=0)):
        raise ValueError("Invalid broker identity")
    return canonical


def journal_account_ref(payload):
    # Stable across credential rotation; raw account ID never leaves this function.
    try:
        if not isinstance(payload,dict) or payload.get("currency")!="USD":
            raise ValueError("USD paper account required")
        stable=journal_uuid(payload.get("id"))
        return hashlib.sha256(("alpaca-paper-account-v1:"+stable).encode()).hexdigest()
    except (TypeError,ValueError,AttributeError):
        raise PaperReadError("Stable USD paper account identity unavailable.") from None


def sanitize_journal_recent(payload):
    clean=sanitize_response("recent_orders",payload)
    # Private internal-only order identity; normal account/order tables unchanged.
    for row, raw in zip(clean,payload):
        row["id"]=_scalar(raw.get("id"))
    return clean


def journal_number(value):
    d=decimal_number(value)
    if d is None or d<=0:
        raise ValueError("Invalid journal number")
    return dec_text(d)


def journal_canonical(raw, account_ref, now, *, stored=False):
    """Normalize broker evidence; reject inconsistent/foreign/invalid stored rows."""
    if not isinstance(raw,dict) or not isinstance(account_ref,str) or not JOURNAL_REF.fullmatch(account_ref):
        raise ValueError("Invalid journal account")
    r={k:raw.get(k) for k in JOURNAL_FIELDS}
    if (r["account_ref"]!=account_ref or r["owner"]!="MANUAL" or r["source"]!=JOURNAL_SOURCE
        or not valid_client_id(r["client_order_id"]) or r["side"] not in ("buy","sell")
        or r["client_order_id"].split("-")[-1]!=r["side"] or r["symbol"] not in PREVIEW_ASSETS):
        raise ValueError("Unsupported journal provenance")
    r["order_id"]=journal_uuid(r["order_id"])
    for k in ("filled_qty","filled_avg_price"):
        r[k]=journal_number(r[k])
    submitted,filled=utc_stamp(r["submitted_at"]),utc_stamp(r["filled_at"])
    if (submitted is None or filled is None or submitted.year<2000 or not submitted<=filled<=now
        or submitted.strftime("%Y%m%d")!=r["client_order_id"].split("-")[1]):
        raise ValueError("Invalid broker fill chronology")
    r.update(submitted_at=submitted.isoformat(),filled_at=filled.isoformat())
    if stored:
        captured=utc_stamp(raw.get("captured_at"))
        if captured is None or not filled<=captured<=now+timedelta(seconds=5):
            raise ValueError("Invalid server capture timestamp")
        r["captured_at"]=captured.isoformat()
    return r


def journal_evidence(order, account_ref, now):
    """Use fully filled manual limit order facts, not hypothetical previews.
    Canceled/partial/open orders are never represented as completed fills.
    """
    cid=order.get("client_order_id")
    if not valid_client_id(cid):
        return None,"Outside Step 8 manual scope"
    if order.get("status")!="filled":
        return None,"Not fully filled · excluded"
    sym=activity_symbol(order.get("symbol"))
    q,filled=decimal_number(order.get("qty")),decimal_number(order.get("filled_qty"))
    if (sym not in PREVIEW_ASSETS or q is None or q<=0 or filled!=q or order.get("type")!="limit"
        or order.get("time_in_force")!=("gtc" if PREVIEW_ASSETS[sym][1]=="crypto" else "day")):
        raise ValueError("Incompatible filled Step 8 order")
    row={"account_ref":account_ref,"order_id":order.get("id"),"client_order_id":cid,
         "owner":"MANUAL","source":JOURNAL_SOURCE,"symbol":sym,"side":order.get("side"),
         "filled_qty":order.get("filled_qty"),"filled_avg_price":order.get("filled_avg_price"),
         "submitted_at":order.get("submitted_at"),"filled_at":order.get("filled_at")}
    return journal_canonical(row,account_ref,now),"Fully filled"


def journal_unique(rows):
    return (len({r["order_id"] for r in rows})==len(rows)
            and len({r["client_order_id"] for r in rows})==len(rows))


def journal_equality(row):
    return tuple(row[k] for k in JOURNAL_FIELDS)


def journal_compare(recent,saved,ref,now):
    """Separate recorded evidence, new evidence, and exclusion reasons."""
    if not isinstance(recent,list) or len(recent)>100 or not journal_unique(saved):
        raise ValueError("Incomplete or duplicate journal inputs")
    by_id={r["order_id"]:r for r in saved}
    by_client={r["client_order_id"]:r for r in saved}
    scanned, skipped, candidates=[],[],[]
    for order in recent:
        if not isinstance(order,dict):
            raise ValueError("Malformed broker order")
        row,reason=journal_evidence(order,ref,now)
        if row is None:
            # Keep only recognizable Step 8 orders in the diagnostic table.
            if valid_client_id(order.get("client_order_id")):
                if order["client_order_id"] in by_client:
                    raise ValueError("Previously recorded terminal order no longer matches broker")
                skipped.append({"Client order ID":order["client_order_id"],"Status":text(order.get("status")),"Journal":reason})
            continue
        scanned.append(row)
        previous=by_id.get(row["order_id"])
        other=by_client.get(row["client_order_id"])
        if previous is not None or other is not None:
            if (previous is None or other is None or previous["order_id"]!=other["order_id"]
                or journal_equality(previous)!=journal_equality(row)):
                raise ValueError("Stored order evidence conflicts with broker; no import")
        else:
            candidates.append(row)
    if not journal_unique(scanned):
        raise ValueError("Repeated broker order identity")
    return sorted(candidates,key=lambda r:(r["filled_at"],r["order_id"])),skipped


def journal_secret(name):
    v=os.environ.get(name)
    if not v:
        try: v=st.secrets.get(name,"")
        except Exception: v=""
    return v.strip() if isinstance(v,str) else ""


class OrderJournal:
    """Narrow service-role client for ONE journal table. No update or delete route."""
    def __init__(self):
        # Reuse existing Supabase origin validation/key handling.
        from strategy_shadow_core import Ledger
        client=Ledger(journal_secret("SUPABASE_URL"),
                      journal_secret("STRATEGY_SHADOW_SUPABASE_KEY") or journal_secret("SUPABASE_KEY"))
        self.url=client.base+JOURNAL_TABLE
        self.headers=client.headers

    def _request(self,query,rows=None):
        # Decimal JSON parsing avoids silently rounding stored broker quantities.
        try:
            url=self.url+"?"+urlencode(query)
            headers=dict(self.headers)
            if rows is not None:
                headers["Prefer"]="resolution=ignore-duplicates,return=representation"
            data=None if rows is None else json.dumps(rows,allow_nan=False,separators=(",",":")).encode()
            req=Request(url,headers=headers,method="GET" if rows is None else "POST",data=data)
            with build_opener(NoRedirect()).open(req,timeout=15) as response:
                if response.geturl()!=url:
                    raise ValueError("Unexpected URL")
                body=response.read(MAX_RESPONSE_BYTES+1)
            if len(body)>MAX_RESPONSE_BYTES:
                raise ValueError("Response too large")
            result=json.loads(body,parse_float=Decimal)
            if not isinstance(result,list):
                raise ValueError("Unexpected response")
            return result
        except HTTPError as exc:
            raise RuntimeError(f"Journal database request failed (HTTP {exc.code}).") from None
        except Exception:
            raise RuntimeError("Journal database response unavailable or invalid.") from None

    def read(self,ref):
        if not isinstance(ref,str) or not JOURNAL_REF.fullmatch(ref):
            raise ValueError("Invalid account scope")
        rows=[];last=None
        # Keyset pagination, including a final empty query. Do not assume the
        # server page-count cap or treat a truncated view as the complete journal.
        for _ in range(JOURNAL_MAX_ROWS+1):
            q={"select":",".join(JOURNAL_FIELDS+("captured_at",)),
               "account_ref":"eq."+ref,"order":"order_id.asc","limit":100}
            if last is not None: q["order_id"]="gt."+last
            page=self._request(q)
            if not page:
                if not journal_unique(rows):
                    raise ValueError("Journal duplicate identity")
                return rows
            if len(page)>100 or len(rows)+len(page)>JOURNAL_MAX_ROWS:
                raise ValueError("Journal exceeds this version's complete-read limit (500); no writes allowed")
            for raw in page:
                r=journal_canonical(raw,ref,datetime.now(timezone.utc),stored=True)
                if last is not None and r["order_id"]<=last:
                    raise ValueError("Unstable journal pagination")
                rows.append(r);last=r["order_id"]
        raise ValueError("Incomplete journal read")

    def insert(self,ref,rows):
        if not rows or len(rows)>100:
            raise ValueError("Invalid journal write batch")
        now=datetime.now(timezone.utc)
        body=[journal_canonical(r,ref,now) for r in rows]
        if not journal_unique(body):
            raise ValueError("Repeated journal write identity")
        # Conflict ignore for exact account+order identity. Never update existing
        # evidence; client ID uniqueness also guards conflicting order identities.
        return self._request({"on_conflict":"account_ref,order_id"},body)


def journal_access(credentials):
    settings=get_settings()
    return (isinstance(credentials,tuple) and len(credentials)==2 and
        all(isinstance(v,str) and v for v in (*credentials,settings[CREDENTIALS[2]]))
        and hmac.compare_digest(credentials[0].encode(),settings[CREDENTIALS[0]].encode())
        and hmac.compare_digest(credentials[1].encode(),settings[CREDENTIALS[1]].encode())
        and authorized(st.session_state.get(AUTH_STATE),settings[CREDENTIALS[2]],time.monotonic()))


def load_order_journal(credentials,ledger=None):
    if not journal_access(credentials):
        raise ValueError("Desk access expired")
    started=datetime.now(timezone.utc)
    ledger=ledger if ledger is not None else OrderJournal()
    ref=read_paper("journal_identity",*credentials)
    saved=ledger.read(ref)
    recent=read_paper("journal_recent",*credentials)
    positions=read_paper("positions",*credentials)
    if read_paper("journal_identity",*credentials)!=ref:
        raise ValueError("Paper account identity changed; journal read blocked")
    finished=datetime.now(timezone.utc)
    if not risk_snapshot_fresh(started,finished,finished) or not journal_access(credentials):
        raise ValueError("Journal preview expired")
    candidates,skipped=journal_compare(recent,saved,ref,finished)
    return dict(binding=account_binding(credentials),account_ref=ref,started=started,finished=finished,
                saved=saved,candidates=candidates,skipped=skipped,positions=positions,recent_count=len(recent))


def save_order_journal(preview,credentials,confirmation,ledger=None):
    """Explicit, short-lived DB-only import. Re-read and verify exact approved rows.
    Concurrent identical inserts are harmless. Ambiguous writes are never retried.
    """
    if (confirmation is not True or not journal_access(credentials) or
        not isinstance(preview,dict) or preview.get("binding")!=account_binding(credentials) or
        not risk_snapshot_fresh(preview.get("started"),preview.get("finished"),datetime.now(timezone.utc))):
        raise ValueError("Journal preview expired or not confirmed. No database write attempted.")
    ledger=ledger if ledger is not None else OrderJournal()
    fresh=load_order_journal(credentials,ledger)
    if fresh["account_ref"]!=preview["account_ref"]:
        raise ValueError("Different paper account; no write attempted.")
    # Existing exact evidence may have been committed by another session.
    approved=preview["candidates"]
    if not approved:
        raise ValueError("No new evidence selected.")
    actual={r["order_id"]:r for r in fresh["saved"]+fresh["candidates"]}
    existing={r["order_id"] for r in fresh["saved"]}
    for r in approved:
        if r["order_id"] not in actual or journal_equality(r)!=journal_equality(actual[r["order_id"]]):
            raise ValueError("Broker/ledger evidence changed. Review again; no write attempted.")
    body=[r for r in approved if r["order_id"] not in existing]
    if len(fresh["saved"])+len(body)>JOURNAL_MAX_ROWS:
        raise ValueError("Journal capacity reached; no write attempted.")
    if not journal_access(credentials) or not risk_snapshot_fresh(
            preview["started"],preview["finished"],datetime.now(timezone.utc)):
        raise ValueError("Desk access or preview expired; no write attempted.")
    if body:
        try:
            ledger.insert(fresh["account_ref"],body)
        except Exception:
            raise RuntimeError("Journal write outcome not confirmed. Refresh the saved journal before taking any further action.") from None
    try:
        saved=ledger.read(fresh["account_ref"])
        stored={r["order_id"]:r for r in saved}
        if any(r["order_id"] not in stored or journal_equality(stored[r["order_id"]])!=journal_equality(r)
               for r in approved):
            raise ValueError("Missing/conflicting evidence")
        if read_paper("journal_identity",*credentials)!=fresh["account_ref"]:
            raise ValueError("Account changed")
        if not journal_access(credentials):
            raise ValueError("Access expired")
        fresh["saved"]=saved
        fresh["candidates"]=[r for r in fresh["candidates"] if r["order_id"] not in stored]
        fresh["verified"]=len(approved)
        return fresh
    except Exception:
        raise RuntimeError("Journal persistence not confirmed. Refresh before attempting another import.") from None


def journal_totals(rows):
    with localcontext() as ctx:
        ctx.prec=60
        buys=sells=Decimal(0);gross={}
        for r in rows:
            q,p=Decimal(r["filled_qty"]),Decimal(r["filled_avg_price"])
            if r["side"]=="buy": buys+=q*p
            else: sells+=q*p
            gross[r["symbol"]]=gross.get(r["symbol"],Decimal(0))+(q if r["side"]=="buy" else -q)
        return buys,sells,gross


def journal_position_comparison(rows,positions):
    if not isinstance(positions,list):
        raise ValueError("Position read unavailable")
    gross=journal_totals(rows)[2];held={}
    for p in positions:
        sym=activity_symbol(p.get("symbol"));q=decimal_number(p.get("qty"))
        if (sym is None or q is None or q<0 or p.get("side")!="long" or sym in held
            or p.get("asset_class") not in ("crypto","us_equity")
            or (p.get("asset_class")=="crypto")!=sym.endswith("/USD")):
            raise ValueError("Unsupported/ambiguous broker position")
        held[sym]=(q,decimal_number(p.get("market_value")),decimal_number(p.get("unrealized_pl")))
    result=[]
    for sym in sorted(set(gross)|set(held)):
        q,mv,pl=held.get(sym,(Decimal(0),None,None))
        recorded=gross.get(sym,Decimal(0))
        diff=q-recorded
        result.append({"Asset":sym,"Recorded manual gross qty":dec_text(recorded),
                       "Broker net qty":dec_text(q),"Difference":dec_text(diff),
                       "Current market value":money(mv),"Broker unrealized P/L":money(pl,signed=True),
                       "Position owner":"UNASSIGNED" if q>0 else "No open holding",
                       "Quantity check":"Matches (not ownership proof)" if abs(diff)<=QTY_TOLERANCE else "Review missing fills / fees / adjustments"})
    return result


def journal_display_row(r,stored):
    q,p=Decimal(r["filled_qty"]),Decimal(r["filled_avg_price"])
    return {"Client order ID":r["client_order_id"],"Owner":r["owner"].title(),"Asset":r["symbol"],
            "Side":r["side"].upper(),"Filled qty":dec_text(q),"Avg fill price":money(p),
            "Approx. gross value":money(q*p),"Filled UTC":utc_time(r["filled_at"]),
            "Captured UTC":utc_time(r.get("captured_at")) if stored else "Not saved",
            "Status":"Saved" if stored else "Eligible for import"}


def show_order_journal(main_snapshot,credentials):
    with st.expander("Step 16 · Strategy ownership & paper trade journal",expanded=False):
        st.caption("Append-only journal of fully filled Step 8 manual PAPER limit orders. Import uses broker GETs and a separately confirmed "
                   "database insert. No broker order creation, no strategy position ownership changes, no automation.")
        clicked=st.button("Load / preview paper journal",use_container_width=True,key="alpaca_journal_load")
        report=st.session_state.get(JOURNAL_STATE)
        if (not isinstance(report,dict) or report.get("binding")!=account_binding(credentials)
            or not risk_snapshot_fresh(report.get("started"),report.get("finished"),datetime.now(timezone.utc))):
            st.session_state.pop(JOURNAL_STATE,None);report=None
        receipt=st.session_state.get(RECEIPT_STATE)
        if report is not None:
            moments=(main_snapshot.get("finished_utc"),receipt.get("created_utc") if isinstance(receipt,dict) else None)
            if any(isinstance(t,datetime) and t.tzinfo is not None and t>=report["started"] for t in moments):
                st.session_state.pop(JOURNAL_STATE,None);report=None
        if clicked:
            st.session_state.pop(JOURNAL_STATE,None);report=None
            try:
                with st.spinner("Reading the account-scoped journal and recent broker orders…"):
                    report=load_order_journal(credentials)
                # Confirmation is tied to this exact preview, never reused on refresh.
                report["nonce"]=uuid.uuid4().hex
                st.session_state[JOURNAL_STATE]=report
            except Exception:
                st.error("Journal read or evidence validation unavailable. Check the Step 16 SQL migration, existing Supabase credentials and paper account. No database write attempted.")
                return
        if report is None:
            st.info("Load the journal to preview eligible historical paper orders. Nothing is saved automatically.")
            return
        if report.get("verified") is not None:
            st.success(f"{report['verified']} approved order record(s) verified in Supabase. Duplicate imports retain the original capture time.")
        saved=report["saved"];pending=report["candidates"]
        buy,sell,_=journal_totals(saved)
        c=st.columns(4)
        card(c[0],"Recorded manual orders",str(len(saved)),BLUE,"Immutable order records")
        card(c[1],"New eligible orders",str(len(pending)),PURPLE,"Not saved yet")
        card(c[2],"Macro-managed orders","0",GRAY,"No strategy execution in Step 16")
        card(c[3],"Swing-managed orders","0",GRAY,"No strategy execution in Step 16")
        st.caption(f"Paper and ledger reads {report['started']:%Y-%m-%d %H:%M:%S}–{report['finished']:%H:%M:%S} UTC · "
                   f"{report['recent_count']} recent broker orders scanned (limit 100). Not full order history. "
                   "Read scope is the same stable paper account across DEV and MAIN even after key rotation.")
        if pending:
            st.markdown("**New broker-confirmed records — preview**")
            analytics_table([journal_display_row(r,False) for r in pending])
            check=st.checkbox("I confirm saving these existing MANUAL paper order records to Supabase (no trades).",
                              key="alpaca_journal_confirm_"+report["nonce"],value=False)
            if st.button("Save verified manual records",disabled=check is not True,key="alpaca_journal_save_"+report["nonce"]):
                # Consume preview before network request. To recover from an uncertain
                # insert, explicitly reload; never automatically retry.
                st.session_state.pop(JOURNAL_STATE,None)
                try:
                    with st.spinner("Rechecking broker evidence and recording only new immutable rows…"):
                        result=save_order_journal(report,credentials,check)
                    result["nonce"]=uuid.uuid4().hex
                    st.session_state[JOURNAL_STATE]=result
                except (ValueError,RuntimeError) as exc:
                    # Only fixed, safe message; no raw network exceptions, IDs or URLs.
                    st.error("Journal save was not confirmed. Reload preview to verify what is already saved; do not assume a failed response means no rows were inserted.")
                    return
                except Exception:
                    st.error("Journal save was not confirmed. Reload preview before any further action.")
                    return
                st.rerun()
        else:
            st.info("No new eligible manual order records. Already-saved orders are not duplicated.")
        if report["skipped"]:
            st.markdown("**Excluded Step 8 orders**")
            analytics_table(report["skipped"])
        st.markdown("**Saved trade journal**")
        if saved:
            analytics_table([journal_display_row(r,True) for r in sorted(saved,key=lambda r:(r["filled_at"],r["order_id"]),reverse=True)])
        else:
            st.caption("No saved manual orders for this paper account.")
        st.markdown("**Strategy activity & capital attribution**")
        analytics_table([
            {"Strategy":"Macro BTC","Recorded orders":0,"Recorded gross buys":"$0.00","Recorded gross sells":"$0.00","Owned capital / net P/L":"Not established"},
            {"Strategy":"Swing","Recorded orders":0,"Recorded gross buys":"$0.00","Recorded gross sells":"$0.00","Owned capital / net P/L":"Not established"},
            {"Strategy":"Manual","Recorded orders":len(saved),"Recorded gross buys":money(buy),"Recorded gross sells":money(sell),"Owned capital / net P/L":"Not established"}
        ])
        st.caption("Gross order values use broker filled quantity × reported average price; rounding, fees and unrecorded orders "
                   "can affect totals. Gross buy/sell turnover is not invested capital or realized P/L. Step 9 remains the account-level P/L view.")
        st.markdown("**Broker position reconciliation — not an ownership assignment**")
        try:
            comparison=journal_position_comparison(saved,report["positions"])
            if comparison: analytics_table(comparison)
            else: st.info("No recorded order inventory or open broker positions.")
        except ValueError:
            st.warning("Broker position reconciliation unavailable; no ownership inferred.")
        st.warning("Existing holdings remain UNASSIGNED even when order quantities match. Crypto fees, outside/manual orders, "
                   "partial or canceled fills, older orders and other account activities can change net inventory. "
                   "No future strategy entries/exits, strategy P/L or automated execution are authorized by this journal.")



# Phase 11 Step 17 — durable execution-control TEST harness. There is no broker
# submission path for these IDs, no quantity/price/side, and no strategy ownership.
CONTROL_STATE="_alpaca_strategy_execution_control"
CONTROL_ID_PATTERN=re.compile(r"p11s17t-(m|s)-[0-9]{8}-[a-z0-9]{1,12}\Z")
CONTROL_MODES=("STOPPED","TEST_OPEN")
CONTROL_SWING=tuple(s for s in STRATEGY_CORE if s!="BTC/USD")
CONTROL_EVENTS={"ENABLE_TEST","STOP","RESERVE_TEST","COMPLETE_TEST","RECOVERY_UNAVAILABLE","UNEXPECTED_BROKER_RECORD"}
CONTROL_CODES=CONTROL_EVENTS|{"ALREADY_STOPPED","ALREADY_TEST_OPEN","STALE_REVISION","ACTIVE_RESERVATION",
                             "STOPPED","INVALID_SLOT","DUPLICATE_SLOT","NO_OPEN_TEST","INVALID_PROBE"}


class ControlTestBlocked(Exception):
    """Safe local test rejection (no reservation submitted)."""


def control_slot(strategy,symbol,day):
    if not isinstance(day,date) or isinstance(day,datetime):
        raise ValueError("Invalid control test day")
    if strategy=="MACRO_BTC" and symbol=="BTC/USD": kind="m"
    elif strategy=="SWING" and symbol in CONTROL_SWING: kind="s"
    else: raise ValueError("Invalid strategy/asset test slot")
    return f"p11s17t-{kind}-{day:%Y%m%d}-{symbol.replace('/','').lower()}"


def valid_control_test_id(cid):
    if not isinstance(cid,str) or CONTROL_ID_PATTERN.fullmatch(cid) is None:
        return False
    try:
        _,kind,day,token=cid.split("-")
        d=datetime.strptime(day,"%Y%m%d").date()
        candidates=("BTC/USD",) if kind=="m" else CONTROL_SWING
        return any(control_slot("MACRO_BTC" if kind=="m" else "SWING",s,d)==cid for s in candidates)
    except (ValueError,TypeError):
        return False


def control_validate_reservation(row,ref,now):
    if not isinstance(row,dict) or row.get("account_ref")!=ref or row.get("purpose")!="CONTROL_TEST_ONLY":
        raise ValueError("Invalid reservation scope or purpose")
    strategy,symbol,cid=row.get("strategy"),row.get("symbol"),row.get("client_order_id")
    day=date.fromisoformat(row["test_day"])
    created=utc_stamp(row.get("reserved_at"))
    closed=utc_stamp(row.get("closed_at"))
    status,probe=row.get("status"),row.get("last_probe")
    if (cid!=control_slot(strategy,symbol,day) or not valid_control_test_id(cid) or created is None or
        created.date()!=day or created>now+timedelta(seconds=5)):
        raise ValueError("Invalid reservation identity or chronology")
    if status=="OPEN_TEST":
        ok=closed is None and row.get("closed_at") is None and probe in (None,"UNAVAILABLE")
    elif status=="CLOSED_TEST":
        ok=closed is not None and created<=closed<=now+timedelta(seconds=5) and probe=="ABSENT"
    elif status=="QUARANTINED":
        ok=closed is None and row.get("closed_at") is None and probe=="FOUND"
    else: ok=False
    if not ok: raise ValueError("Invalid reservation lifecycle")
    # Normalize only known fields. No order payload, secrets or raw broker account ID.
    return {k:row.get(k) for k in ("account_ref","client_order_id","strategy","symbol","test_day",
                                    "purpose","status","reserved_at","closed_at","last_probe")}


def control_validate_state(raw,ref,now):
    if not isinstance(raw,dict) or raw.get("account_ref")!=ref or raw.get("mode") not in CONTROL_MODES:
        raise ValueError("Invalid control account state")
    rev=raw.get("revision");mode=raw["mode"];stamp=utc_stamp(raw.get("changed_at"))
    if (type(rev) is not int or rev<0 or (rev==0 and mode!="STOPPED") or
        (rev>0 and stamp is None) or (raw.get("changed_at") is not None and stamp is None) or
        (stamp is not None and stamp>now+timedelta(seconds=5))):
        raise ValueError("Invalid control revision")
    active,recent,events=(raw.get(k) for k in ("active","recent","events"))
    if (not isinstance(active,list) or len(active)>1 or not isinstance(recent,list) or len(recent)>50
        or not isinstance(events,list) or len(events)>50):
        raise ValueError("Invalid control history")
    active=[control_validate_reservation(r,ref,now) for r in active]
    recent=[control_validate_reservation(r,ref,now) for r in recent]
    if (len({r["client_order_id"] for r in recent})!=len(recent) or
        [r for r in recent if r["status"] in ("OPEN_TEST","QUARANTINED")]!=active or
        any(r["status"]=="QUARANTINED" for r in active) and mode!="STOPPED"):
        raise ValueError("Inconsistent active reservation")
    clean_events=[]
    for i,e in enumerate(events):
        if not isinstance(e,dict) or e.get("account_ref")!=ref or type(e.get("revision")) is not int:
            raise ValueError("Invalid control audit scope")
        when=utc_stamp(e.get("event_at"))
        action=e.get("action");cid=e.get("client_order_id")
        if (e["revision"]!=rev-i or e["revision"]<=0 or action not in CONTROL_EVENTS or
            when is None or when>now+timedelta(seconds=5) or
            (action in ("ENABLE_TEST","STOP") and cid is not None) or
            (action not in ("ENABLE_TEST","STOP") and not valid_control_test_id(cid))):
            raise ValueError("Invalid control audit chronology")
        clean_events.append({k:e.get(k) for k in ("revision","action","client_order_id","event_at")})
    if len(clean_events)!=min(50,rev):
        raise ValueError("Control audit history unavailable")
    return dict(account_ref=ref,mode=mode,revision=rev,changed_at=raw.get("changed_at"),
                active=active,recent=recent,events=clean_events)


class StrategyControlDB:
    """Two exact Supabase RPCs, no arbitrary routes/table writes."""
    def __init__(self):
        from strategy_shadow_core import Ledger
        cfg=Ledger(journal_secret("SUPABASE_URL"),
                   journal_secret("STRATEGY_SHADOW_SUPABASE_KEY") or journal_secret("SUPABASE_KEY"))
        self.base=cfg.base+"rpc/"
        self.headers=cfg.headers

    def _rpc(self,name,body):
        if name not in ("strategy_control_read","strategy_control_transition"):
            raise ValueError("Unknown control RPC")
        try:
            url=self.base+name
            data=json.dumps(body,allow_nan=False,separators=(",",":")).encode()
            req=Request(url,headers=self.headers,method="POST",data=data)
            with build_opener(NoRedirect()).open(req,timeout=15) as response:
                if response.geturl()!=url: raise ValueError("Unexpected response URL")
                raw=response.read(MAX_RESPONSE_BYTES+1)
            if len(raw)>MAX_RESPONSE_BYTES: raise ValueError("Response too large")
            result=json.loads(raw)
            if not isinstance(result,dict): raise ValueError("Invalid control RPC response")
            return result
        except HTTPError as exc:
            raise RuntimeError(f"Control database request failed (HTTP {exc.code}).") from None
        except Exception:
            raise RuntimeError("Control database response unavailable or invalid.") from None

    def read(self,ref):
        if not isinstance(ref,str) or not JOURNAL_REF.fullmatch(ref): raise ValueError("Invalid account scope")
        raw=self._rpc("strategy_control_read",{"p_account_ref":ref})
        return control_validate_state(raw,ref,datetime.now(timezone.utc))

    def transition(self,ref,action,revision,*,strategy=None,symbol=None,day=None,cid=None,probe=None):
        if (not isinstance(ref,str) or not JOURNAL_REF.fullmatch(ref) or
            action not in ("ENABLE_TEST","STOP","RESERVE_TEST","COMPLETE_TEST") or
            (action!="STOP" and (type(revision) is not int or revision<0))):
            raise ValueError("Invalid control mutation")
        if action=="RESERVE_TEST" and (cid!=control_slot(strategy,symbol,day) or not valid_control_test_id(cid)):
            raise ValueError("Invalid deterministic test slot")
        if action=="COMPLETE_TEST" and (not valid_control_test_id(cid) or probe not in ("ABSENT","FOUND","UNAVAILABLE")):
            raise ValueError("Invalid test recovery request")
        raw=self._rpc("strategy_control_transition",dict(
            p_account_ref=ref,p_action=action,p_expected_revision=revision,
            p_strategy=strategy,p_symbol=symbol,p_test_day=day.isoformat() if day else None,
            p_client_id=cid,p_broker_result=probe))
        if (raw.get("code") not in CONTROL_CODES or type(raw.get("revision")) is not int or raw["revision"]<0
            or (raw.get("client_order_id") is not None and not valid_control_test_id(raw["client_order_id"]))):
            raise RuntimeError("Control mutation response not confirmed.")
        return raw


def load_strategy_control(credentials,db=None):
    if not journal_access(credentials): raise ControlTestBlocked("Unlock the paper desk first.")
    db=db if db is not None else StrategyControlDB()
    started=datetime.now(timezone.utc)
    ref=read_paper("journal_identity",*credentials)
    state=db.read(ref)
    if (read_paper("journal_identity",*credentials)!=ref or not journal_access(credentials) or
        not risk_snapshot_fresh(started,datetime.now(timezone.utc),datetime.now(timezone.utc))):
        raise ControlTestBlocked("Account identity or access changed; reload controls.")
    return dict(binding=account_binding(credentials),account_ref=ref,started=started,
                finished=datetime.now(timezone.utc),state=state)


def control_test_baseline(snapshot,strategy,symbol,now):
    # Baseline risk and unassigned position isolation ONLY; test slots have no
    # executable size, quote, side or strategy signal. This is not order approval.
    control_slot(strategy,symbol,now.date())
    risk=portfolio_risk_review(snapshot,10,[],now)
    if not risk.get("checks") or not all(ok for _,ok,_ in risk["checks"]):
        raise ControlTestBlocked("Fresh account baseline risk checks failed. No test reservation created.")
    legacy,kind=PREVIEW_ASSETS[symbol]
    if kind=="crypto" and snapshot["account"].get("crypto_status")!="ACTIVE":
        raise ControlTestBlocked("Paper crypto permission not active. No test reservation created.")
    for p in snapshot["positions"]:
        if p.get("asset_class")==kind and canonical_preview_symbol(p.get("symbol"),kind)==legacy:
            raise ControlTestBlocked(f"{symbol} already has unassigned broker inventory. No test reservation created.")
    return risk


def control_broker_probe(credentials,cid):
    if not valid_control_test_id(cid): raise ValueError("Invalid test-only order identity")
    try:
        result=read_paper("control_test_lookup",*credentials,client_id=cid)
        return "ABSENT" if result is None else "FOUND"
    except Exception:
        return "UNAVAILABLE"


def control_mutation(credentials,action,preview=None,strategy=None,symbol=None,db=None):
    """Only TEST control RPCs + fixed Alpaca GET reads. Never an order POST."""
    if not journal_access(credentials): raise ControlTestBlocked("Desk access expired.")
    db=db if db is not None else StrategyControlDB()
    ref=read_paper("journal_identity",*credentials)
    if not isinstance(ref,str) or not JOURNAL_REF.fullmatch(ref): raise ControlTestBlocked("Paper identity unavailable.")
    now=datetime.now(timezone.utc);rev=None;kw={}
    if action!="STOP":
        if (not isinstance(preview,dict) or preview.get("binding")!=account_binding(credentials)
            or preview.get("account_ref")!=ref or not risk_snapshot_fresh(preview.get("started"),preview.get("finished"),now)):
            raise ControlTestBlocked("Control snapshot expired or belongs to another account. Reload it.")
        state=preview["state"];rev=state["revision"]
        if action=="RESERVE_TEST":
            day=now.date();cid=control_slot(strategy,symbol,day)
            kw=dict(strategy=strategy,symbol=symbol,day=day,cid=cid)
            # If previous view is STOPPED, submit to the DB gate for its explicit
            # rejection; a concurrent open changes revision, so cannot reserve.
            if state["mode"]=="TEST_OPEN":
                snapshot=read_portfolio_risk_snapshot(credentials)
                control_test_baseline(snapshot,strategy,symbol,datetime.now(timezone.utc))
                probe=control_broker_probe(credentials,cid)
                if probe!="ABSENT":
                    # Fail closed without reserving or transmitting an order.
                    if not journal_access(credentials):
                        raise ControlTestBlocked("Desk access expired; no reservation created.")
                    result=db.transition(ref,"STOP",None)
                    report=load_strategy_control(credentials,db)
                    if report["account_ref"]!=ref or report["state"]["revision"]<result["revision"]:
                        raise RuntimeError("Stop outcome not confirmed")
                    return report,{"code":"BROKER_PROBE_BLOCK","probe":probe,"revision":result["revision"]}
        elif action=="COMPLETE_TEST":
            active=state["active"]
            if len(active)!=1 or active[0]["status"]!="OPEN_TEST":
                raise ControlTestBlocked("No open recoverable test reservation. Quarantine cannot be cleared here.")
            cid=active[0]["client_order_id"]
            kw=dict(cid=cid,probe=control_broker_probe(credentials,cid))
        elif action!="ENABLE_TEST":
            raise ControlTestBlocked("Unsupported test action.")
        if read_paper("journal_identity",*credentials)!=ref:
            raise ControlTestBlocked("Paper account identity changed. No transition attempted.")
        if not risk_snapshot_fresh(preview["started"],preview["finished"],datetime.now(timezone.utc)):
            raise ControlTestBlocked("Control snapshot expired during checks. Reload it.")
    if not journal_access(credentials): raise ControlTestBlocked("Desk access expired.")
    result=db.transition(ref,action,rev,**kw)
    report=load_strategy_control(credentials,db)
    if report["account_ref"]!=ref or report["state"]["revision"]<result["revision"]:
        raise RuntimeError("Control transition not verified; reload state.")
    # At the returned revision, successful transitions must have matching durable
    # evidence. A later revision is displayed as a concurrent state change.
    actual=report["state"]
    if actual["revision"]==result["revision"]:
        code=result["code"]
        rid=result.get("client_order_id")
        if (code in ("STOP","ALREADY_STOPPED","COMPLETE_TEST","RECOVERY_UNAVAILABLE","UNEXPECTED_BROKER_RECORD")
                and actual["mode"]!="STOPPED"):
            raise RuntimeError("Stop state not verified")
        if code in ("ENABLE_TEST","ALREADY_TEST_OPEN","RESERVE_TEST") and actual["mode"]!="TEST_OPEN":
            raise RuntimeError("Test gate state not verified")
        if code in ("RESERVE_TEST","RECOVERY_UNAVAILABLE","UNEXPECTED_BROKER_RECORD","COMPLETE_TEST"):
            expected={"RESERVE_TEST":"OPEN_TEST","RECOVERY_UNAVAILABLE":"OPEN_TEST",
                      "UNEXPECTED_BROKER_RECORD":"QUARANTINED","COMPLETE_TEST":"CLOSED_TEST"}[code]
            if not any(r["client_order_id"]==rid and r["status"]==expected for r in actual["recent"]):
                raise RuntimeError("Reservation transition not verified")
    # Do not resubmit after an ambiguous RPC. Display the independently read state.
    return report,result


def control_reservation_display(r):
    return {"Client test ID":r["client_order_id"],"Strategy":"Macro BTC" if r["strategy"]=="MACRO_BTC" else "Swing",
            "Asset":r["symbol"],"Test day (UTC)":r["test_day"],"State":r["status"],
            "Created (UTC)":utc_time(r["reserved_at"]),"Closed (UTC)":utc_time(r["closed_at"]),
            "Broker probe":text(r["last_probe"]),"Purpose":"TEST ONLY · never executable"}


CONTROL_MESSAGES={
    "ENABLE_TEST":"Reservation TEST mode opened. Strategy execution remains disabled.",
    "STOP":"Persistent strategy test stop recorded. Existing test reservations are retained.",
    "ALREADY_STOPPED":"Test control was already stopped.",
    "ALREADY_TEST_OPEN":"Reservation TEST mode is already open.",
    "RESERVE_TEST":"Unique persistent TEST reservation created. No broker order sent.",
    "DUPLICATE_SLOT":"BLOCK · This exact strategy/asset/date test slot is permanently reserved in the journal. No duplicate created.",
    "ACTIVE_RESERVATION":"BLOCK · Another unresolved test reservation exists. Complete its recovery first.",
    "STOPPED":"BLOCK · Persistent emergency stop is engaged. No reservation created.",
    "STALE_REVISION":"BLOCK · Control state changed in another session. Review the freshly loaded state before trying again.",
    "INVALID_SLOT":"BLOCK · Invalid strategy, asset or UTC-date test slot.",
    "COMPLETE_TEST":"Broker GET found no record for this non-executable test ID. Test permanently closed; gate stopped.",
    "RECOVERY_UNAVAILABLE":"Broker probe unavailable. Reservation retained, test gate stopped. Reload and recheck later.",
    "UNEXPECTED_BROKER_RECORD":"Unexpected broker record for a forbidden test ID. Quarantined; test gate stopped. No automatic release.",
    "NO_OPEN_TEST":"No open recoverable test reservation.",
    "INVALID_PROBE":"Invalid recovery evidence; no closure.",
    "BROKER_PROBE_BLOCK":"Broker lookup did not confirm a missing test ID before reservation. Stop requested; no new reservation attempted."
}


def show_strategy_control(main_snapshot,credentials):
    with st.expander("Step 17 · Strategy execution control (TEST ONLY)",expanded=False):
        st.caption("Account-scoped Supabase control test · persistent stop · unique reservation IDs · recovery via broker GET only. "
                   "All reservations are CONTROL_TEST_ONLY, have no price, quantity, side or trading signal, and can never be submitted by this app.")
        load=st.button("Load / refresh execution controls",use_container_width=True,key="alpaca_control_load")
        report=st.session_state.get(CONTROL_STATE)
        if (not isinstance(report,dict) or report.get("binding")!=account_binding(credentials) or
            not risk_snapshot_fresh(report.get("started"),report.get("finished"),datetime.now(timezone.utc))):
            st.session_state.pop(CONTROL_STATE,None);report=None
        if load:
            st.session_state.pop(CONTROL_STATE,None);report=None
            try:
                with st.spinner("Reading persistent test state and paper account identity…"):
                    report=load_strategy_control(credentials)
                st.session_state[CONTROL_STATE]=report
            except Exception:
                st.error("Execution control read unavailable. Treat the test gate as blocked/unknown. Verify the Step 17 SQL migration and existing credentials.")
        # STOP does not rely on a cached revision or on healthy positions/market data.
        stop=st.button("Engage strategy emergency stop",type="primary",use_container_width=True,key="alpaca_control_stop")
        open_test=False;reserve=False;complete=False;strategy=None;symbol=None
        if report is not None:
            state=report["state"]
            open_test=st.button("Enable reservation TEST mode",disabled=state["mode"]=="TEST_OPEN" or bool(state["active"]),
                                use_container_width=True,key="alpaca_control_enable")
            a,b=st.columns(2)
            with a:
                label=st.selectbox("Test strategy",["Swing","Macro BTC"],key="alpaca_control_strategy")
                strategy="SWING" if label=="Swing" else "MACRO_BTC"
            with b:
                options=list(CONTROL_SWING) if strategy=="SWING" else ["BTC/USD"]
                symbol=st.selectbox("Test asset",options,index=options.index("DIS") if "DIS" in options else 0,
                                    key="alpaca_control_symbol_"+strategy)
            st.caption("Synthetic control fixture, regardless of current market signals. One test ID per strategy, asset and UTC day. "
                       "Existing unassigned positions and pending orders block new slots. No funds reserved or orders sent.")
            reserve=st.button("Attempt TEST reservation",use_container_width=True,key="alpaca_control_reserve")
            if state["active"] and state["active"][0]["status"]=="OPEN_TEST":
                complete=st.button("Check broker & close TEST reservation",use_container_width=True,key="alpaca_control_complete")
        actions=[name for name,clicked in (("STOP",stop),("ENABLE_TEST",open_test),("RESERVE_TEST",reserve),("COMPLETE_TEST",complete)) if clicked]
        if len(actions)==1:
            # Consume the cached preview before mutation. No automatic retries.
            st.session_state.pop(CONTROL_STATE,None)
            try:
                with st.spinner("Checking and recording the TEST control transition…"):
                    report,result=control_mutation(credentials,actions[0],report,strategy,symbol)
                report["result"]=result
                st.session_state[CONTROL_STATE]=report
            except ControlTestBlocked as exc:
                st.warning(str(exc))
                report=None
            except Exception:
                st.error("Control transition not confirmed. Reload persistent state before taking another action. No strategy orders are transmitted by Step 17.")
                report=None
        elif len(actions)>1:
            st.error("Select only one control action. Nothing changed.")
        if report is None:
            st.info("Load controls for the current paper account. Missing or unverified control state must be treated as blocked.")
            st.caption("Emergency stop affects Step 17 test reservations only. Step 8 manual paper controls are separate; no automated strategy execution exists.")
            return
        state=report["state"];result=report.get("result")
        if result:
            msg=CONTROL_MESSAGES.get(result.get("code"),"Control action outcome unrecognized; reload.")
            if result.get("code") in ("ENABLE_TEST","STOP","ALREADY_STOPPED","ALREADY_TEST_OPEN","RESERVE_TEST","COMPLETE_TEST"):
                st.success(msg)
            else: st.warning(msg)
            if isinstance(result.get("revision"),int) and state["revision"]!=result["revision"]:
                st.warning("Another session changed the control state after this action. Current independently re-read state is shown below.")
        cols=st.columns(4)
        card(cols[0],"Strategy test gate",state["mode"],GREEN if state["mode"]=="TEST_OPEN" else RED,"Persistent account control")
        card(cols[1],"Unresolved test slots",str(len(state["active"])),AMBER if state["active"] else GRAY,"One per account maximum")
        card(cols[2],"Control revision",str(state["revision"]),BLUE,"Serialized across sessions")
        card(cols[3],"Strategy execution","DISABLED",GRAY,"No broker order route")
        st.caption(f"Control snapshot {report['finished']:%Y-%m-%d %H:%M:%S} UTC · state expires after five minutes. "
                   "A STOP never cancels broker orders or liquidates positions; it retains unresolved tests.")
        if state["active"]:
            st.markdown("**Unresolved reservation — recover before opening another slot**")
            analytics_table([control_reservation_display(r) for r in state["active"]])
            if state["active"][0]["status"]=="QUARANTINED":
                st.error("Unexpected broker record detected. This test is quarantined; no automatic closure or release.")
        st.markdown("**Persistent test reservation history (latest 50)**")
        if state["recent"]: analytics_table([control_reservation_display(r) for r in state["recent"]])
        else: st.caption("No test reservations created.")
        st.markdown("**Control audit history (latest 50 successful transitions)**")
        if state["events"]:
            analytics_table([{"Revision":e["revision"],"Action":e["action"],"Client test ID":text(e["client_order_id"]),
                              "Recorded (UTC)":utc_time(e["event_at"])} for e in state["events"]])
        else: st.caption("No recorded control changes. Missing initialization means STOPPED.")
        st.warning("Only test reservations are supported. A broker 404 is not proof that an actual submission failed; closure here applies solely to "
                   "non-executable test IDs. No strategy-owned positions, real execution intents, submission/retry code, P/L attribution or "
                   "cancellation is implemented. The emergency stop does not change Step 8 manual execution.")



# Step 18 — quote-backed, non-executable research review. No broker write path.
PREPARATION_STATE = "_alpaca_strategy_preparation"
MARKET_DATA_ORIGIN = "https://data.alpaca.markets"
QUOTE_TTL = timedelta(seconds=60)
QUOTE_FUTURE = timedelta(seconds=2)
PREP_TTL = timedelta(seconds=120)
PREP_MODES = ("Synthetic quote-sizing TEST", "Step 15 research candidates")


class PreparationBlocked(ValueError):
    """Safe, user-facing preparation block."""


def normalize_market_quote(symbol, payload):
    if symbol not in STRATEGY_CORE or not isinstance(payload, dict):
        raise PaperReadError("Invalid quote response.")
    kind = PREVIEW_ASSETS[symbol][1]
    if kind == "crypto":
        quotes = payload.get("quotes")
        if not isinstance(quotes, dict) or set(quotes) != {symbol}:
            raise PaperReadError("Requested crypto quote unavailable or mismatched.")
        raw = quotes[symbol]
        feed = "Alpaca crypto US"
    else:
        if payload.get("symbol") != symbol:
            raise PaperReadError("Requested equity quote unavailable or mismatched.")
        raw = payload.get("quote")
        feed = "Alpaca IEX (single exchange)"
    if not isinstance(raw, dict):
        raise PaperReadError("Quote unavailable.")
    ts = utc_stamp(raw.get("t"))
    bid, ask, bs, az = (decimal_number(raw.get(k)) for k in ("bp", "ap", "bs", "as"))
    if ts is None or any(v is None or v <= 0 for v in (bid, ask, bs, az)) or bid > ask:
        raise PaperReadError("Invalid timestamp, two-sided prices, sizes or crossed quote.")
    return dict(symbol=symbol, feed=feed, timestamp=ts, bid=bid, ask=ask, bid_size=bs, ask_size=az)


def read_market_quote(symbol, credentials):
    """Fixed, allowlisted market-data GETs only; no alternate hosts or feeds."""
    if symbol not in STRATEGY_CORE:
        raise PaperReadError("Quote asset is outside the core universe.")
    if not journal_access(credentials):
        raise PaperReadError("Desk access expired.")
    if PREVIEW_ASSETS[symbol][1] == "crypto":
        path = "/v1beta3/crypto/us/latest/quotes?" + urlencode({"symbols":symbol})
    else:
        path = "/v2/stocks/" + symbol + "/quotes/latest?feed=iex"
    url = MARKET_DATA_ORIGIN + path
    try:
        req = Request(url, headers={"APCA-API-KEY-ID":credentials[0],
                                    "APCA-API-SECRET-KEY":credentials[1],
                                    "Accept":"application/json"}, method="GET")
        with build_opener(NoRedirect()).open(req, timeout=TIMEOUT_SEC) as response:
            if response.geturl() != url:
                raise PaperReadError("Unexpected market data response destination.")
            raw = response.read(MAX_RESPONSE_BYTES + 1)
        if len(raw) > MAX_RESPONSE_BYTES:
            raise PaperReadError("Market data response exceeds size limit.")
        return normalize_market_quote(symbol, json.loads(raw, parse_float=Decimal))
    except PaperReadError:
        raise
    except HTTPError as exc:
        raise PaperReadError(f"Market data GET failed (HTTP {exc.code}). No fallback feed used.") from None
    except Exception:
        raise PaperReadError("Market data response unavailable or invalid. No fallback feed used.") from None


def prep_current_time(timestamp, now, ttl=QUOTE_TTL):
    return isinstance(timestamp, datetime) and timestamp.tzinfo is not None and -QUOTE_FUTURE <= now-timestamp < ttl


def prep_clock_ok(clock, now):
    if not clock_open(clock, now):
        return False
    stamp, close = utc_stamp(clock.get("timestamp")), utc_stamp(clock.get("next_close"))
    return prep_current_time(stamp, now) and close is not None and close > now


def prep_checks_pass(checks):
    return bool(checks) and all(ok for _,ok,_ in checks)


def prepare_quote_batch(snapshot, pct, proposals, quotes, assets, clock, control, started, now):
    """Pure whole-batch sizing and policy check. No order payloads or reservations."""
    _, proposals = parse_risk_plan(pct, proposals)
    checks = []
    rows = []
    def check(label, ok, detail):
        checks.append((label, bool(ok), detail))
        return bool(ok)
    check("Preparation window", prep_current_time(started,now,PREP_TTL),
          "All reads must finish within 120 seconds.")
    check("Current broker snapshot", isinstance(snapshot,dict) and
          prep_current_time(snapshot.get("started"),now) and
          risk_snapshot_fresh(snapshot.get("started"),snapshot.get("finished"),now),
          "Fresh non-atomic account, position and open-order GETs; at most 60 seconds old.")
    check("Step 17 control read", isinstance(control,dict) and control.get("mode") in ("STOPPED","TEST_OPEN")
          and type(control.get("revision")) is int and control["revision"] >= 0 and control.get("active") == [],
          "Read-only review needs a verified control state and no unresolved test. Neither mode authorizes execution.")
    base = portfolio_risk_review(snapshot,pct,proposals,now)
    checks.extend(("Requested budgets · "+label,ok,detail) for label,ok,detail in base["checks"])
    final_proposals = []
    expires = [started+PREP_TTL, now+QUOTE_TTL]
    if isinstance(snapshot,dict) and isinstance(snapshot.get("started"),datetime):
        expires.append(snapshot["started"]+QUOTE_TTL)
    for sleeve,symbol,budget in proposals:
        q = quotes.get(symbol)
        asset = assets.get(symbol)
        equity = PREVIEW_ASSETS[symbol][1] == "us_equity"
        row = dict(sleeve=sleeve,symbol=symbol,budget=budget,quote=q,price=None,quantity=None,value=None,spread=None)
        rows.append(row)
        if not check(symbol+" · quote available", isinstance(q,dict) and q.get("symbol")==symbol,
                     "Exact symbol, two-sided price and positive displayed sizes required."):
            continue
        fresh = prep_current_time(q["timestamp"],now)
        check(symbol+" · quote freshness",fresh,"Quote age must be under 60 seconds; max 2 seconds future clock tolerance.")
        expires.append(q["timestamp"]+QUOTE_TTL)
        if equity:
            session = prep_clock_ok(clock,now)
            check(symbol+" · regular market session",session,"Equity preparation requires a fresh Alpaca clock, open regular session and time before close.")
            if session:
                expires.extend([utc_stamp(clock["timestamp"])+QUOTE_TTL,utc_stamp(clock["next_close"])])
        with localcontext() as ctx:
            ctx.prec=60
            spread=(q["ask"]-q["bid"])/((q["ask"]+q["bid"])/2)
            row["spread"]=spread*100
            cap=Decimal("0.005") if equity else Decimal("0.01")
            check(symbol+" · spread",spread<=cap,f"Maximum illustrative spread {cap*100}% of midpoint.")
            tick=(Decimal("0.01") if q["ask"]>=1 else Decimal("0.0001")) if equity else decimal_number(asset.get("price_increment")) if isinstance(asset,dict) else None
            if not check(symbol+" · price increment",tick is not None and tick>0,"Whole-share equity convention; broker increment for crypto."):
                continue
            price=decimal_number((q["ask"]//tick*tick).normalize())
            if not check(symbol+" · rounded ask reference",price is not None and price>0 and price>=q["bid"],
                         "Round observed ask DOWN to the valid tick; cannot exceed ask or fall below bid. Not a guaranteed executable price."):
                continue
            result=evaluate_preview(symbol,"buy","budget",price,budget,
                                    snapshot.get("account"),snapshot.get("positions"),snapshot.get("pending"),asset)
            checks.extend((symbol+" · "+label,ok,detail) for label,ok,detail in result["checks"])
            check(symbol+" · no existing holding",result["held_qty"]==0,"No adds to existing unassigned positions.")
            quantity,value = result["quantity"],result["value"]
            if not check(symbol+" · usable sizing",quantity is not None and value is not None and 0<value<=budget,
                         "Quantity rounded down to the broker size increment within the test budget."):
                continue
            row.update(price=price,quantity=quantity,value=value)
            check(symbol+" · displayed ask size",quantity<=q["ask_size"],
                  "Calculated quantity must fit observed ask size; display is not liquidity reservation.")
            final_proposals.append((sleeve,symbol,value.quantize(Decimal("0.01"),rounding=ROUND_CEILING)))
    final = None
    if proposals:
        if check("Complete sizing batch",len(final_proposals)==len(proposals),"No partial batch approval."):
            final=portfolio_risk_review(snapshot,pct,final_proposals,now)
            checks.extend(("Rounded notionals · "+label,ok,detail) for label,ok,detail in final["checks"])
    expiry=min(expires)
    check("Review still current",expiry>now,"No reuse after the earliest quote, account, clock or preparation deadline.")
    status="BLOCK" if not prep_checks_pass(checks) else "REVIEW PASS" if proposals else "WAIT · NO BUY CANDIDATES"
    return dict(status=status,checks=checks,rows=rows,expires=expiry,prepared=now,
                total=sum((r["value"] for r in rows if r["value"] is not None),Decimal(0)),risk=final)


def prep_source_plan(report, snapshot, credentials, now):
    if (not isinstance(report,dict) or report.get("binding")!=account_binding(credentials) or
        not risk_snapshot_fresh(report.get("started"),report.get("finished"),now)):
        raise PreparationBlocked("Run Step 15 first; its research source snapshot must be less than five minutes old.")
    macro=report.get("macro")
    if not isinstance(macro,dict) or not prep_current_time(macro.get("read_at"),now,timedelta(minutes=5)):
        macro=None
    plan=build_research_plan(macro,report.get("rows"),snapshot,report["inputs"],now)
    # A missing sleeve source is not interpreted as a valid flat/no-signal result.
    if (report["inputs"][1]>0 and not plan["macro"]["fresh"]) or (report["inputs"][2]>0 and not plan["swing_available"]):
        raise PreparationBlocked("Enabled research sleeve source is missing or stale. Refresh Step 15; no research drafts prepared.")
    return plan


def prep_source_evidence(plan, proposals):
    evidence={}
    for sleeve,symbol,_ in proposals:
        if sleeve=="Macro BTC":
            s=plan["macro"]
            evidence[symbol]=dict(origin=str(s["asof"]),signal=s["primary"],intent=s["intent"])
        else:
            s=next(r for r in plan["swing"] if r["symbol"]==symbol)
            evidence[symbol]=dict(origin=str(s["origin"]),target_open=s["target_open"].isoformat(),
                                  issued=s["issued"].isoformat(),v1=s["v1"],score=s["score"],v2=s["v2"],regime=s["regime"])
    return evidence


def load_preparation(credentials, mode, symbol, budget, planner_report=None):
    if not journal_access(credentials) or mode not in PREP_MODES:
        raise PreparationBlocked("Unlock the paper desk and select a valid review mode.")
    started=datetime.now(timezone.utc)
    ref=read_paper("journal_identity",*credentials)
    db=StrategyControlDB()
    before=db.read(ref)
    initial=read_portfolio_risk_snapshot(credentials)
    plan=None
    if mode==PREP_MODES[0]:
        budget=planner_number(budget)
        if symbol not in STRATEGY_CORE or not 0<budget<=Decimal("1000"):
            raise PreparationBlocked("Select a core asset and a positive test budget of at most $1,000.")
        pct=Decimal(10)
        proposals=[("Macro BTC" if symbol=="BTC/USD" else "Swing",symbol,budget)]
        evidence={symbol:dict(signal="SYNTHETIC TEST · no strategy signal",origin=started.date().isoformat())}
    else:
        plan=prep_source_plan(planner_report,initial,credentials,datetime.now(timezone.utc))
        pct=planner_report["inputs"][0]
        proposals=plan["proposals"]
        evidence=prep_source_evidence(plan,proposals)
    quotes={}; assets={}; errors=[]
    for _,sym,_ in proposals:
        try: assets[sym]=read_paper("asset",*credentials,symbol=sym)
        except PaperReadError: errors.append(sym+": broker asset metadata unavailable.")
        try: quotes[sym]=read_market_quote(sym,credentials)
        except PaperReadError as exc: errors.append(sym+": "+str(exc))
    clock=None
    if any(PREVIEW_ASSETS[s][1]=="us_equity" for _,s,_ in proposals):
        try: clock=read_paper("clock",*credentials)
        except PaperReadError: errors.append("Broker market clock unavailable.")
    snapshot=read_portfolio_risk_snapshot(credentials)
    after=db.read(ref)
    if read_paper("journal_identity",*credentials)!=ref or not journal_access(credentials):
        raise PreparationBlocked("Paper account identity or access changed. No review retained.")
    now=datetime.now(timezone.utc)
    result=prepare_quote_batch(snapshot,pct,proposals,quotes,assets,clock,after,started,now)
    def block(label,detail):
        result["checks"].append((label,False,detail))
        result["status"]="BLOCK"
    if (before["revision"],before["mode"],before["active"])!=(after["revision"],after["mode"],after["active"]):
        block("Control state stable","Control changed during preparation; repeat the full review.")
    for error in errors: block("Data availability",error)
    if plan is not None:
        updated=prep_source_plan(planner_report,snapshot,credentials,now)
        if updated["proposals"]!=proposals or prep_source_evidence(updated,updated["proposals"])!=evidence:
            block("Research source eligibility","Candidate set or original target changed during reads.")
        result["expires"]=min(result["expires"],planner_report["started"]+timedelta(minutes=5))
        if isinstance(planner_report.get("macro"),dict) and isinstance(planner_report["macro"].get("read_at"),datetime) and planner_report["inputs"][1]>0:
            result["expires"]=min(result["expires"],planner_report["macro"]["read_at"]+timedelta(minutes=5),datetime.combine(now.date()+timedelta(days=1),datetime.min.time(),timezone.utc))
        for item in evidence.values():
            if "target_open" in item:
                result["expires"]=min(result["expires"],utc_stamp(item["target_open"])-timedelta(seconds=30))
    if result["expires"]<=now: block("Source deadline","Review expired before completion.")
    result.update(binding=account_binding(credentials),mode=mode,inputs=(symbol,budget) if mode==PREP_MODES[0] else None,
                  planner_started=planner_report["started"] if plan is not None else None,started=started,
                  control_mode=after["mode"],control_revision=after["revision"],evidence=evidence)
    return result


def prep_review_id(report, row):
    evidence=report["evidence"][row["symbol"]]
    date_token=(evidence.get("target_open") or evidence["origin"])[:10].replace("-","")
    scope="t" if report["mode"]==PREP_MODES[0] else "r"
    sleeve="m" if row["sleeve"]=="Macro BTC" else "s"
    return f"p11s18{scope}-{sleeve}-{date_token}-{row['symbol'].lower().replace('/','')}"


def prep_audit(report):
    """Redacted session research record, not a broker order or authorization."""
    if report["status"]!="REVIEW PASS":
        raise PreparationBlocked("Only passing, current review records may be exported.")
    items=[]
    for row in report["rows"]:
        q=row["quote"]; symbol=row["symbol"]; evidence=report["evidence"][symbol]
        items.append(dict(review_id=prep_review_id(report,row),sleeve=row["sleeve"],asset=symbol,research=evidence,
                          quote={k:v.isoformat() if isinstance(v,datetime) else dec_text(v) if isinstance(v,Decimal) else v for k,v in q.items()},
                          test_budget=dec_text(row["budget"]),reference_price=dec_text(row["price"]),
                          calculated_units=dec_text(row["quantity"]),hypothetical_value=dec_text(row["value"])))
    record=dict(schema="p11s18-review-v1",purpose="NON_EXECUTABLE_RESEARCH_ONLY",mode=report["mode"],
                prepared_utc=report["prepared"].isoformat(),expires_utc=report["expires"].isoformat(),
                control_mode=report["control_mode"],control_revision=report["control_revision"],strategy_execution="DISABLED",
                candidates=items,checks=[dict(check=l,passed=ok,details=d) for l,ok,d in report["checks"]])
    canonical=json.dumps(record,sort_keys=True,separators=(",",":"),allow_nan=False)
    record["content_sha256"]=hashlib.sha256(canonical.encode()).hexdigest()
    return json.dumps(record,indent=2,sort_keys=True,allow_nan=False)


def show_strategy_preparation(main_snapshot,credentials):
    with st.expander("Step 18 · Quote-backed strategy order preparation (REVIEW ONLY)",expanded=False):
        st.caption("Fresh Alpaca bid/ask · calculated buy sizes · Step 7 and Step 14 risk checks. No order submission, funds reservation, database writes or automated execution. Step 17 STOP remains unchanged.")
        mode=st.radio("Preparation source",PREP_MODES,key="alpaca_preparation_mode")
        symbol=None; budget=None
        if mode==PREP_MODES[0]:
            a,b=st.columns(2)
            with a:
                symbol=st.selectbox("Synthetic test asset",STRATEGY_CORE,index=STRATEGY_CORE.index("ETH/USD"),key="alpaca_preparation_asset")
            with b:
                budget=st.number_input("Test USD budget (before buffer)",min_value=1.,max_value=1000.,value=100.,step=25.,format="%.2f",key="alpaca_preparation_budget")
            st.caption("TEST ONLY · ignores trading signals; fixed 10% Macro / 10% Swing envelopes. No additions to existing positions.")
        else:
            st.caption("Run Step 15 first. Re-evaluates its saved research sources and original future target against fresh broker state. No historical-price fallback; an equity candidate must also pass the regular-session clock.")
        clicked=st.button("Prepare quote-backed review (no orders)",use_container_width=True,key="alpaca_preparation_run")
        planner=st.session_state.get(PLANNER_STATE)
        report=st.session_state.get(PREPARATION_STATE)
        now=datetime.now(timezone.utc)
        if report is not None:
            receipt=st.session_state.get(RECEIPT_STATE)
            control=st.session_state.get(CONTROL_STATE)
            control_revision=control.get("state",{}).get("revision") if isinstance(control,dict) else None
            invalid=(report.get("binding")!=account_binding(credentials) or report.get("mode")!=mode
                     or (mode==PREP_MODES[0] and report.get("inputs")!=(symbol,planner_number(budget)))
                     or (mode==PREP_MODES[1] and (not isinstance(planner,dict) or report.get("planner_started")!=planner.get("started")))
                     or (isinstance(control_revision,int) and control_revision>report["control_revision"])
                     or any(isinstance(stamp,datetime) and stamp>=report["started"] for stamp in
                            (main_snapshot.get("finished_utc"),receipt.get("created_utc") if isinstance(receipt,dict) else None)))
            if invalid:
                st.session_state.pop(PREPARATION_STATE,None);report=None
        if clicked:
            st.session_state.pop(PREPARATION_STATE,None);report=None
            try:
                with st.spinner("Reading market quotes, fresh paper balances and persistent test controls…"):
                    report=load_preparation(credentials,mode,symbol,budget,planner)
                st.session_state[PREPARATION_STATE]=report
            except (PaperReadError,PreparationBlocked) as exc:
                # Only explicit user-safe errors from our own validators or broker GET wrapper.
                st.warning(str(exc))
            except Exception:
                st.error("Preparation data or persistent controls unavailable. Nothing was submitted or saved.")
        if report is None:
            st.info("Select a source and prepare a fresh review. The synthetic mode tests the infrastructure without trading.")
            return
        expired=datetime.now(timezone.utc)>=report["expires"]
        status="EXPIRED" if expired else report["status"]
        passed=status=="REVIEW PASS"
        a,b,c,d=st.columns(4)
        card(a,"Preparation status",status,GREEN if passed else RED if status in ("BLOCK","EXPIRED") else GRAY,"Never an order approval")
        card(b,"Reviewable drafts",str(len(report["rows"]) if passed else 0),BLUE,"All-or-nothing batch")
        card(c,"Hypothetical buy value",dec_money(report["total"]) if passed else "—",PURPLE,"Before fees")
        card(d,"Strategy execution","DISABLED",GRAY,"No route from this review")
        st.caption(f"Prepared {report['prepared']:%Y-%m-%d %H:%M:%S} UTC · review deadline {report['expires']:%H:%M:%S} UTC · "
                   f"Step 17 read-only state {report['control_mode']} / revision {report['control_revision']}. Expiry checked on interaction; no continuous monitoring.")
        if expired:
            st.warning("Review expired. Prepare again; previous calculations are not current.")
            return
        if report["rows"]:
            st.markdown("**Broker quote & calculated size**")
            analytics_table([{"Sleeve":r["sleeve"],"Asset":r["symbol"],"Feed":r["quote"]["feed"] if r["quote"] else "Unavailable",
                              "Quote UTC":r["quote"]["timestamp"].isoformat() if r["quote"] else None,
                              "Bid":dec_text(r["quote"]["bid"]) if r["quote"] else None,"Ask":dec_text(r["quote"]["ask"]) if r["quote"] else None,
                              "Spread %":f"{r['spread']:.4f}%" if r["spread"] is not None else None,
                              "Budget":dec_money(r["budget"]),"Reference price":dec_text(r["price"]) if passed else None,
                              "Calculated units":dec_text(r["quantity"]) if passed else None,
                              "Hypothetical value":dec_money(r["value"]) if passed else None}
                             for r in report["rows"]])
        if passed:
            st.success("Quote and portfolio checks passed · REVIEW ONLY · no orders sent.")
            st.markdown("**Non-executable review records**")
            analytics_table([{"Review ID":prep_review_id(report,r),"Asset":r["symbol"],
                              "Source origin":report["evidence"][r["symbol"]]["origin"],
                              "Research evidence":report["evidence"][r["symbol"]].get("signal") or "V1 / V2 BUY agreement",
                              "Original target UTC":report["evidence"][r["symbol"]].get("target_open")}
                             for r in report["rows"]])
            st.download_button("Export non-executable review JSON",data=prep_audit(report),file_name="strategy_preparation_review.json",
                               mime="application/json",key="alpaca_preparation_export")
            st.caption("Export contains source evidence, quote, calculations, policy results and a content hash. Session-local only; not a durable ledger, signature or submission authorization.")
        elif status=="BLOCK":
            st.warning("At least one check blocked the entire review. No drafts approved and no orders sent.")
            st.caption("Blocked checks: "+", ".join(label for label,ok,_ in report["checks"] if not ok))
        else:
            st.info("No qualifying Step 15 buy candidate. No quote-based trade draft created.")
        st.markdown("**Preparation checks**")
        analytics_table([{"Check":label,"Result":"PASS" if ok else "BLOCK","Details":detail} for label,ok,detail in report["checks"]])
        st.caption("US crypto and IEX quotes are feed-specific, not consolidated prices or fill guarantees. Test limits: quote under 60 seconds old; spread ≤0.5% equities / 1% crypto; size no larger than displayed ask; ask rounded down; cash-only, no existing-position additions. Step 18 never creates a broker client order ID or sends an order.")



# Step 19 — explicit, immutable Supabase capture of NON-EXECUTABLE reviews.
INTENT_STATE = "_alpaca_strategy_intent_journal"
INTENT_ATTEMPT = "_alpaca_strategy_intent_attempt"
INTENT_BATCH_RE = re.compile(r"p11s19[tr]-[0-9a-f]{64}\Z")
INTENT_CODES = {"RECORDED","ALREADY_RECORDED","DUPLICATE_SLOT","CONFLICT","CONTROL_CHANGED",
                "CONTROL_UNINITIALIZED","EXPIRED","INVALID_REVIEW","INVALID_RECHECK"}


class IntentBlocked(ValueError):
    """User-safe pre-write failure."""


def intent_number(value):
    if not isinstance(value,str) or not re.fullmatch(r"[0-9]{1,13}(?:\.[0-9]{1,24})?",value):
        raise ValueError("Invalid intent decimal")
    d=Decimal(value)
    if not d.is_finite() or d<=0:
        raise ValueError("Invalid positive intent decimal")
    return d


def intent_candidate(candidate,scope,prepared,expires):
    """Validate the journal identity and the redacted non-executable numbers."""
    if (not isinstance(candidate,dict) or set(candidate)!={"review_id","sleeve","asset","research","quote",
        "test_budget","reference_price","calculated_units","hypothetical_value"}):
        raise ValueError("Invalid candidate record")
    symbol,sleeve=candidate["asset"],candidate["sleeve"]
    if not ((sleeve=="Macro BTC" and symbol=="BTC/USD") or (sleeve=="Swing" and symbol in CONTROL_SWING)):
        raise ValueError("Invalid intent sleeve")
    evidence=candidate["research"]
    if not isinstance(evidence,dict): raise ValueError("Invalid source evidence")
    origin=date.fromisoformat(evidence["origin"])
    if scope=="TEST_ONLY":
        if (set(evidence)!={"origin","signal"} or evidence["signal"]!="SYNTHETIC TEST · no strategy signal" or origin!=prepared.date()):
            raise ValueError("Invalid synthetic source")
        day=origin
    elif sleeve=="Macro BTC":
        if (set(evidence)!={"origin","signal","intent"} or
            (evidence["signal"],evidence["intent"]) not in (("ACCUMULATION ZONE","ACCUMULATION REVIEW"),("RECOVERY SETUP","RECOVERY REVIEW")) or
            origin!=prepared.date()-timedelta(days=1) or expires>datetime.combine(prepared.date()+timedelta(days=1),datetime.min.time(),timezone.utc)):
            raise ValueError("Invalid macro source")
        day=origin
    else:
        target=utc_stamp(evidence.get("target_open")); issued=utc_stamp(evidence.get("issued"))
        if (set(evidence)!={"origin","target_open","issued","v1","score","v2","regime"} or target is None or issued is None
            or not origin<target.date() or not issued<=prepared or expires>target-timedelta(seconds=30)
            or evidence["v1"]!="BUY" or evidence["v2"]!="BUY" or evidence["score"] not in (60,80,100)
            or evidence["regime"] not in ("Bullish","Recovery")):
            raise ValueError("Invalid swing source")
        day=target.date()
    tag="t" if scope=="TEST_ONLY" else "r"
    code="m" if sleeve=="Macro BTC" else "s"
    expected=f"p11s18{tag}-{code}-{day:%Y%m%d}-{symbol.lower().replace('/','')}"
    if candidate["review_id"]!=expected:
        raise ValueError("Invalid review identity")
    q=candidate["quote"]
    if not isinstance(q,dict) or set(q)!={"symbol","feed","timestamp","bid","ask","bid_size","ask_size"}:
        raise ValueError("Invalid quote evidence")
    raw={"t":q["timestamp"],"bp":q["bid"],"ap":q["ask"],"bs":q["bid_size"],"as":q["ask_size"]}
    clean=normalize_market_quote(symbol,{"quotes":{symbol:raw}} if "/" in symbol else {"symbol":symbol,"quote":raw})
    if (q["symbol"]!=symbol or q["feed"]!=clean["feed"] or not prep_current_time(clean["timestamp"],prepared)
        or expires>clean["timestamp"]+QUOTE_TTL):
        raise ValueError("Invalid quote chronology")
    budget,price,qty,value=(intent_number(candidate[k]) for k in ("test_budget","reference_price","calculated_units","hypothetical_value"))
    with localcontext() as ctx:
        ctx.prec=60
        spread=(clean["ask"]-clean["bid"])/((clean["ask"]+clean["bid"])/2)
        if not (budget<=1000 and budget==budget.quantize(Decimal("0.01")) and 1<=value<=budget and value==price*qty
                and clean["bid"]<=price<=clean["ask"] and qty<=clean["ask_size"]
                and spread<=(Decimal("0.01") if "/" in symbol else Decimal("0.005"))
                and ("/" in symbol or qty==qty.to_integral_value())):
            raise ValueError("Invalid sizing evidence")
    return day


def intent_validate_check_dicts(checks,limit=200):
    if (not isinstance(checks,list) or not 1<=len(checks)<=limit or
        any(not isinstance(c,dict) or set(c)!={"check","passed","details"} or c["passed"] is not True
            or not isinstance(c["check"],str) or not 1<=len(c["check"])<=200
            or not isinstance(c["details"],str) or len(c["details"])>1000 for c in checks)):
        raise ValueError("Invalid passed check evidence")


def intent_validate_review(audit):
    if (not isinstance(audit,dict) or set(audit)!={"schema","purpose","mode","prepared_utc","expires_utc","control_mode",
        "control_revision","strategy_execution","candidates","checks","content_sha256"}
        or audit["schema"]!="p11s18-review-v1" or audit["purpose"]!="NON_EXECUTABLE_RESEARCH_ONLY"
        or audit["strategy_execution"]!="DISABLED" or audit["control_mode"]!="STOPPED"
        or audit["mode"] not in PREP_MODES or type(audit["control_revision"]) is not int or audit["control_revision"]<0
        or not isinstance(audit["content_sha256"],str) or not JOURNAL_REF.fullmatch(audit["content_sha256"])):
        raise ValueError("Invalid review record")
    scope="TEST_ONLY" if audit["mode"]==PREP_MODES[0] else "RESEARCH_ONLY"
    prepared,expires=utc_stamp(audit["prepared_utc"]),utc_stamp(audit["expires_utc"])
    if prepared is None or expires is None or not prepared<expires<=prepared+QUOTE_TTL:
        raise ValueError("Invalid review deadline")
    rows=audit["candidates"]
    if not isinstance(rows,list) or not 1<=len(rows)<=(1 if scope=="TEST_ONLY" else 4):
        raise ValueError("Invalid review batch size")
    for r in rows: intent_candidate(r,scope,prepared,expires)
    if (len({r["review_id"] for r in rows})!=len(rows) or len({r["asset"] for r in rows})!=len(rows)
        or sum(r["sleeve"]=="Macro BTC" for r in rows)>1 or sum(r["sleeve"]=="Swing" for r in rows)>3):
        raise ValueError("Invalid review batch identity")
    intent_validate_check_dicts(audit["checks"])
    canonical=json.dumps({k:v for k,v in audit.items() if k!="content_sha256"},sort_keys=True,separators=(",",":"),allow_nan=False)
    if hashlib.sha256(canonical.encode()).hexdigest()!=audit["content_sha256"] or len(canonical.encode())>100000:
        raise ValueError("Review content integrity check failed")
    bid=f"p11s19{'t' if scope=='TEST_ONLY' else 'r'}-{audit['content_sha256']}"
    return bid,scope,prepared,expires


def intent_review_preview(report,credentials,now):
    if (not journal_access(credentials) or not isinstance(report,dict) or report.get("binding")!=account_binding(credentials)
        or report.get("status")!="REVIEW PASS" or report.get("control_mode")!="STOPPED" or not prep_checks_pass(report.get("checks",[]))):
        raise IntentBlocked("Prepare a passing Step 18 review with Step 17 STOPPED before recording an intent.")
    try:
        audit=json.loads(prep_audit(report))
        bid,scope,prepared,expires=intent_validate_review(audit)
        if not prepared<=now<expires:
            raise IntentBlocked("Step 18 review expired. Prepare a fresh review; no database write attempted.")
        return dict(audit=audit,batch_id=bid,scope=scope,prepared=prepared,expires=expires)
    except IntentBlocked: raise
    except Exception:
        raise IntentBlocked("Step 18 review evidence could not be validated; no database write attempted.") from None


def intent_check_payload(check):
    return [dict(check=str(label),passed=ok,details=str(detail)) for label,ok,detail in check]


def intent_validate_capture_checks(payload,prepared,expires):
    if (not isinstance(payload,dict) or set(payload)!={"schema","macro_pct","snapshot_started_utc","snapshot_finished_utc","checks"}
        or payload["schema"]!="p11s19-capture-checks-v1"):
        raise ValueError("Invalid capture checks")
    pct=decimal_number(payload["macro_pct"])
    start,end=utc_stamp(payload["snapshot_started_utc"]),utc_stamp(payload["snapshot_finished_utc"])
    if pct is None or pct!=pct.to_integral_value() or not 0<=pct<=20 or start is None or end is None or not prepared<=start<=end<expires:
        raise ValueError("Invalid capture check chronology")
    intent_validate_check_dicts(payload["checks"])
    if len(json.dumps(payload,allow_nan=False).encode())>50000:
        raise ValueError("Capture evidence too large")


def intent_validate_read(raw,ref,requested=None):
    if (not isinstance(raw,dict) or raw.get("account_ref")!=ref or not JOURNAL_REF.fullmatch(ref)
        or set(raw)!={"account_ref","server_now","totals","recent","lookup"}):
        raise ValueError("Wrong journal account scope")
    now=utc_stamp(raw["server_now"])
    if now is None: raise ValueError("Journal clock unavailable")
    totals,recent=raw["totals"],raw["recent"]
    if (not isinstance(totals,dict) or set(totals)!={"test","research","unexpired","expired"}
        or any(type(v) is not int or v<0 for v in totals.values()) or totals["test"]+totals["research"]!=totals["unexpired"]+totals["expired"]
        or not isinstance(recent,list) or len(recent)!=min(50,totals["test"]+totals["research"])):
        raise ValueError("Invalid journal totals")
    seen=set()
    for r in recent:
        if not isinstance(r,dict) or set(r)!={"review_id","batch_id","scope","sleeve","symbol","slot_day","candidate",
                                               "prepared_at","recorded_at","expires_at","control_revision","status"}:
            raise ValueError("Invalid journal history")
        prepared,recorded,expires=(utc_stamp(r[k]) for k in ("prepared_at","recorded_at","expires_at"))
        if (prepared is None or recorded is None or expires is None or not prepared<=recorded<expires<=prepared+QUOTE_TTL
            or recorded>now or r["scope"] not in ("TEST_ONLY","RESEARCH_ONLY")
            or not isinstance(r["batch_id"],str) or not INTENT_BATCH_RE.fullmatch(r["batch_id"])
            or (r["batch_id"][6]=="t")!=(r["scope"]=="TEST_ONLY")
            or type(r["control_revision"]) is not int or r["control_revision"]<0):
            raise ValueError("Invalid journal chronology")
        c=r["candidate"]
        day=intent_candidate(c,r["scope"],prepared,expires)
        if (r["review_id"]!=c["review_id"] or r["review_id"] in seen
            or r["sleeve"]!=c["sleeve"] or r["symbol"]!=c["asset"] or str(day)!=r["slot_day"]
            or r["status"]!=("EXPIRED" if expires<=now else "RECORDED")):
            raise ValueError("Inconsistent journal slot")
        seen.add(r["review_id"])
    lookup=raw["lookup"]
    if lookup is not None:
        if (not isinstance(lookup,dict) or set(lookup)!={"batch_id","scope","purpose","prepared_at","recorded_at","expires_at",
                 "control_revision","review","capture_checks","status"} or lookup["batch_id"]!=requested):
            raise ValueError("Unexpected batch lookup")
        bid,scope,prepared,expires=intent_validate_review(lookup["review"])
        recorded=utc_stamp(lookup["recorded_at"])
        if (bid!=lookup["batch_id"] or scope!=lookup["scope"] or lookup["purpose"]!="NON_EXECUTABLE_RESEARCH_ONLY"
            or prepared!=utc_stamp(lookup["prepared_at"]) or expires!=utc_stamp(lookup["expires_at"])
            or recorded is None or not prepared<=recorded<expires or recorded>now
            or lookup["status"]!=("EXPIRED" if expires<=now else "RECORDED")
            or lookup["control_revision"]!=lookup["review"]["control_revision"]):
            raise ValueError("Inconsistent batch lookup")
        intent_validate_capture_checks(lookup["capture_checks"],prepared,expires)
    return raw


class StrategyIntentDB:
    """Exactly two scoped journal RPCs. No trading calls or control transitions."""
    def __init__(self):
        from strategy_shadow_core import Ledger
        cfg=Ledger(journal_secret("SUPABASE_URL"),
                   journal_secret("STRATEGY_SHADOW_SUPABASE_KEY") or journal_secret("SUPABASE_KEY"))
        self.base=cfg.base+"rpc/"
        self.headers=cfg.headers

    def _rpc(self,name,body):
        if name not in ("strategy_intent_read","strategy_intent_capture"):
            raise ValueError("Unknown intent RPC")
        try:
            url=self.base+name
            data=json.dumps(body,allow_nan=False,separators=(",",":")).encode()
            request=Request(url,headers=self.headers,method="POST",data=data)
            with build_opener(NoRedirect()).open(request,timeout=15) as response:
                if response.geturl()!=url: raise ValueError("Unexpected journal response URL")
                raw=response.read(MAX_RESPONSE_BYTES+1)
            if len(raw)>MAX_RESPONSE_BYTES: raise ValueError("Journal response too large")
            result=json.loads(raw)
            if not isinstance(result,dict): raise ValueError("Invalid journal response")
            return result
        except Exception:
            raise RuntimeError("Intent journal RPC not confirmed; no automatic retry.") from None

    def read(self,ref,batch_id=None):
        if not isinstance(ref,str) or not JOURNAL_REF.fullmatch(ref) or (batch_id is not None and
            (not isinstance(batch_id,str) or not INTENT_BATCH_RE.fullmatch(batch_id))):
            raise ValueError("Invalid journal scope")
        return intent_validate_read(self._rpc("strategy_intent_read",{"p_account_ref":ref,"p_batch_id":batch_id}),ref,batch_id)

    def capture(self,ref,audit,checks):
        if not isinstance(ref,str) or not JOURNAL_REF.fullmatch(ref):
            raise ValueError("Invalid journal scope")
        bid,_,prepared,expires=intent_validate_review(audit)
        intent_validate_capture_checks(checks,prepared,expires)
        raw=self._rpc("strategy_intent_capture",{"p_account_ref":ref,"p_review":audit,"p_capture_checks":checks})
        code=raw.get("code");returned=raw.get("batch_id")
        if (code not in INTENT_CODES or
            (code in ("RECORDED","ALREADY_RECORDED","CONFLICT") and returned!=bid) or
            (code=="DUPLICATE_SLOT" and (not isinstance(returned,str) or not INTENT_BATCH_RE.fullmatch(returned))) or
            (code not in ("RECORDED","ALREADY_RECORDED","CONFLICT","DUPLICATE_SLOT") and returned is not None)):
            raise RuntimeError("Unrecognized intent capture response; verify journal.")
        return raw


def load_intent_journal(credentials,batch_id=None,db=None):
    if not journal_access(credentials): raise IntentBlocked("Unlock the paper desk first.")
    db=db if db is not None else StrategyIntentDB()
    ref=read_paper("journal_identity",*credentials)
    data=db.read(ref,batch_id)
    if not journal_access(credentials) or read_paper("journal_identity",*credentials)!=ref:
        raise IntentBlocked("Paper account identity or desk access changed.")
    return dict(binding=account_binding(credentials),read_at=datetime.now(timezone.utc),data=data,requested=batch_id)


def capture_intent_review(report,planner,credentials,confirmed,db=None,controls=None):
    """Explicit DB-only capture after new GET risk checks and server-side control lock."""
    if confirmed is not True:
        raise IntentBlocked("Confirm the exact current review before recording.")
    approval=intent_review_preview(report,credentials,datetime.now(timezone.utc))
    audit=approval["audit"];candidate_rows=audit["candidates"];bid=approval["batch_id"]
    db=db if db is not None else StrategyIntentDB()
    controls=controls if controls is not None else StrategyControlDB()
    ref=read_paper("journal_identity",*credentials)
    state=controls.read(ref)
    if state["mode"]!="STOPPED" or state["active"] or state["revision"]!=audit["control_revision"]:
        raise IntentBlocked("Step 17 control changed or a test is unresolved. Stop and prepare a new review.")
    snapshot=read_portfolio_risk_snapshot(credentials)
    assets={c["asset"]:read_paper("asset",*credentials,symbol=c["asset"]) for c in candidate_rows}
    clock=read_paper("clock",*credentials) if any("/" not in c["asset"] for c in candidate_rows) else None
    if read_paper("journal_identity",*credentials)!=ref or not journal_access(credentials):
        raise IntentBlocked("Paper account identity or access changed; no write attempted.")
    now=datetime.now(timezone.utc)
    if not approval["prepared"]<=snapshot["started"]<=snapshot["finished"]<=now<approval["expires"]:
        raise IntentBlocked("Review expired during fresh account reads. Prepare again.")
    pct=report["risk"]["macro_pct"]
    requested=[(c["sleeve"],c["asset"],intent_number(c["test_budget"])) for c in candidate_rows]
    with localcontext() as ctx:
        ctx.prec=60
        rounded=[(c["sleeve"],c["asset"],intent_number(c["hypothetical_value"]).quantize(Decimal("0.01"),rounding=ROUND_CEILING)) for c in candidate_rows]
    checks=[]
    for title,proposals in (("Requested budgets",requested),("Rounded notionals",rounded)):
        assessed=portfolio_risk_review(snapshot,pct,proposals,now)
        checks.extend((title+" · "+label,ok,detail) for label,ok,detail in assessed["checks"])
    for c in candidate_rows:
        sym=c["asset"]
        price,qty,value=(intent_number(c[k]) for k in ("reference_price","calculated_units","hypothetical_value"))
        tested=evaluate_preview(sym,"buy","quantity",price,qty,snapshot["account"],snapshot["positions"],snapshot["pending"],assets[sym])
        checks.extend((sym+" · "+label,ok,detail) for label,ok,detail in tested["checks"])
        checks.append((sym+" · exact sizing and no holding",tested["held_qty"]==0 and tested["quantity"]==qty and tested["value"]==value,
                       "Original calculated units, value and no existing position must still pass."))
        checks.append((sym+" · recorded quote freshness",prep_current_time(utc_stamp(c["quote"]["timestamp"]),now),
                       "Original quote must remain within its review lifetime; no stale repricing."))
        if "/" not in sym:
            checks.append((sym+" · regular market session",prep_clock_ok(clock,now),"Fresh regular-session clock must remain open."))
    if approval["scope"]=="RESEARCH_ONLY":
        try:
            if planner["started"]!=report["planner_started"]: raise ValueError("Changed source")
            plan=prep_source_plan(planner,snapshot,credentials,now)
            if plan["proposals"]!=requested or prep_source_evidence(plan,requested)!={c["asset"]:c["research"] for c in candidate_rows}:
                raise ValueError("Changed candidates")
        except Exception:
            raise IntentBlocked("Step 15 source eligibility or candidate set changed. Prepare a fresh review.") from None
        checks.append(("Step 15 sources","RESEARCH_ONLY"==approval["scope"],"Original candidate set and source identities revalidated."))
    if not prep_checks_pass(checks):
        raise IntentBlocked("Capture recheck blocked: "+", ".join(l for l,ok,_ in checks if not ok)+". No write attempted.")
    payload=dict(schema="p11s19-capture-checks-v1",macro_pct=dec_text(pct),
                 snapshot_started_utc=snapshot["started"].isoformat(),snapshot_finished_utc=snapshot["finished"].isoformat(),
                 checks=intent_check_payload(checks))
    intent_validate_capture_checks(payload,approval["prepared"],approval["expires"])
    if datetime.now(timezone.utc)>=approval["expires"] or not journal_access(credentials):
        raise IntentBlocked("Approval deadline or desk access expired; no write attempted.")
    # Record recovery ID BEFORE the one write. Never automatically retry a POST.
    st.session_state[INTENT_ATTEMPT]=dict(binding=account_binding(credentials),batch_id=bid)
    try:
        result=db.capture(ref,audit,payload)
    except Exception:
        raise RuntimeError("Intent write outcome is unconfirmed. Use exact batch lookup; do not retry automatically.") from None
    code=result["code"]; lookup=result.get("batch_id")
    try:
        data=db.read(ref,lookup)
        if code in ("RECORDED","ALREADY_RECORDED"):
            if not data["lookup"] or data["lookup"]["review"]!=audit:
                raise ValueError("Stored evidence differs")
        if code=="DUPLICATE_SLOT" and not data["lookup"]:
            raise ValueError("Original slot not verified")
        if read_paper("journal_identity",*credentials)!=ref or not journal_access(credentials):
            raise ValueError("Scope changed")
        return dict(binding=account_binding(credentials),read_at=datetime.now(timezone.utc),
                    data=data,requested=lookup,result=code)
    except Exception:
        raise RuntimeError("Journal result not verified. Recover by exact batch lookup before taking further action.") from None


INTENT_MESSAGES={
    "RECORDED":"Saved and verified the complete non-executable batch in Supabase. No order sent.",
    "ALREADY_RECORDED":"This exact review was already saved. Original capture preserved; no duplicate.",
    "DUPLICATE_SLOT":"BLOCK · At least one source slot was already recorded. Entire new batch rejected; original preserved, including after expiry.",
    "CONFLICT":"BLOCK · Conflicting evidence for this batch ID. No update allowed.",
    "CONTROL_CHANGED":"BLOCK · Control revision changed, gate is not STOPPED or a test remains unresolved.",
    "CONTROL_UNINITIALIZED":"BLOCK · Initialize Step 17 test controls first; Step 19 never creates or changes control state.",
    "EXPIRED":"BLOCK · Database clock confirms the review expired. Prepare a new review.",
    "INVALID_REVIEW":"BLOCK · Database rejected review evidence.",
    "INVALID_RECHECK":"BLOCK · Database rejected capture recheck evidence."
}


def show_strategy_intent_journal(credentials):
    with st.expander("Step 19 · Persistent strategy order intent journal (NO EXECUTION)",expanded=False):
        st.caption("Append-only Supabase research journal. Record a complete passing Step 18 review with separate confirmation. "
                   "Synthetic tests and research have separate permanent slot identities. No broker order ID, execution permit, position assignment or funds reservation.")
        report=st.session_state.get(PREPARATION_STATE)
        approval=None
        if isinstance(report,dict):
            try: approval=intent_review_preview(report,credentials,datetime.now(timezone.utc))
            except IntentBlocked as exc: st.caption(str(exc))
        if approval is None:
            st.info("Prepare a fresh passing Step 18 review first, with Step 17 STOPPED. WAIT, blocked and expired reviews cannot be recorded.")
        else:
            st.markdown("**Current review available for permanent recording**")
            st.caption(f"{approval['scope']} · {len(approval['audit']['candidates'])} candidate(s) · "
                       f"record before {approval['expires']:%H:%M:%S} UTC. A prior slot can never be reused by refreshing a quote.")
            analytics_table([{"Review ID":c["review_id"],"Sleeve":c["sleeve"],"Asset":c["asset"],
                              "Reference price":c["reference_price"],"Calculated units":c["calculated_units"],
                              "Hypothetical value":dec_money(intent_number(c["hypothetical_value"]))}
                             for c in approval["audit"]["candidates"]])
            st.code(approval["batch_id"],language=None)
            confirmed=st.checkbox("I confirm recording this specific NON-EXECUTABLE review in Supabase.",
                                 key="alpaca_intent_confirm_"+approval["batch_id"])
            record=st.button("Record confirmed intent batch (no orders)",disabled=not confirmed,
                             use_container_width=True,key="alpaca_intent_record")
            if record:
                st.session_state.pop(INTENT_STATE,None)
                try:
                    with st.spinner("Checking fresh paper balances, controls and immutable review evidence…"):
                        saved=capture_intent_review(report,st.session_state.get(PLANNER_STATE),credentials,confirmed)
                    st.session_state[INTENT_STATE]=saved
                except (IntentBlocked,PaperReadError) as exc:
                    st.warning(str(exc))
                except Exception:
                    st.error("Journal capture or verification unavailable. Check exact batch ID below before trying again. No broker order was sent.")
        attempt=st.session_state.get(INTENT_ATTEMPT)
        if isinstance(attempt,dict) and attempt.get("binding")==account_binding(credentials):
            st.caption("Last attempted batch ID (for exact read-only recovery):")
            st.code(attempt["batch_id"],language=None)
        a,b=st.columns([2,1])
        with a:
            lookup=st.text_input("Optional exact batch ID to recover",value="",key="alpaca_intent_lookup").strip()
        with b:
            refresh=st.button("Load / refresh intent journal",use_container_width=True,key="alpaca_intent_load")
        if refresh:
            st.session_state.pop(INTENT_STATE,None)
            if lookup and not INTENT_BATCH_RE.fullmatch(lookup):
                st.warning("Enter the complete Step 19 batch ID or leave the field blank.")
            else:
                try:
                    with st.spinner("Reading immutable journal and server-side expiration…"):
                        st.session_state[INTENT_STATE]=load_intent_journal(credentials,lookup or None)
                except Exception:
                    st.error("Intent journal unavailable. Confirm the Step 19 SQL migration and existing Supabase credentials.")
        saved=st.session_state.get(INTENT_STATE)
        if not isinstance(saved,dict) or saved.get("binding")!=account_binding(credentials):
            st.caption("Load the account-scoped journal to see its history.")
            return
        data=saved["data"]; totals=data["totals"]
        if saved.get("result"):
            code=saved["result"];message=INTENT_MESSAGES.get(code,"Unknown result; refresh the journal.")
            if code in ("RECORDED","ALREADY_RECORDED"): st.success(message)
            else: st.warning(message)
        # Server expiration as-of read; locally age historical RECORDED rows as
        # interactions continue. Never present cached counts as current authority.
        st.caption(f"Journal read {saved['read_at']:%Y-%m-%d %H:%M:%S} UTC · server as-of {data['server_now']}. "
                   "Refresh for current counts; expiry is not an execution state.")
        a,b,c,d=st.columns(4)
        card(a,"Recorded TEST intents",str(totals["test"]),BLUE,"Never executable")
        card(b,"Recorded research intents",str(totals["research"]),PURPLE,"Never executable")
        card(c,"Expired at last read",str(totals["expired"]),GRAY,f"{totals['unexpired']} unexpired at that read")
        card(d,"Strategy execution","DISABLED",GRAY,"No order route")
        if data["recent"]:
            now=datetime.now(timezone.utc)
            analytics_table([{"Review ID":r["review_id"],"Batch ID":r["batch_id"],"Scope":r["scope"],"Sleeve":r["sleeve"],
                              "Asset":r["symbol"],"Slot day":r["slot_day"],"Reference":r["candidate"]["reference_price"],
                              "Units":r["candidate"]["calculated_units"],"Value":dec_money(intent_number(r["candidate"]["hypothetical_value"])),
                              "Recorded UTC":r["recorded_at"],"Expires UTC":r["expires_at"],
                              "Status":"EXPIRED" if r["status"]=="EXPIRED" or utc_stamp(r["expires_at"])<=now else "RECORDED"}
                             for r in data["recent"]])
        else: st.info("No saved strategy intent slots yet.")
        if saved.get("requested"):
            found=data["lookup"]
            if found:
                st.success("Exact batch located in Supabase. Original evidence is immutable.")
                if st.checkbox("Show saved source, quote and policy evidence",key="alpaca_intent_evidence_"+found["batch_id"]):
                    st.json({"review":found["review"],"capture_checks":found["capture_checks"],
                             "recorded_at":found["recorded_at"],"expires_at":found["expires_at"]})
            else: st.warning("No record found for that batch in this paper account as of the read. Do not infer an uncertain write failed solely from absence.")
        st.caption("Latest 50 slots shown. RECORDED means saved before deadline, not permission to execute. EXPIRED is derived, not a deletion; no automatic reactivation, submission, cancellation or retry.")



# Step 20 — durable execution gateway REHEARSAL. No trading POST or order payload.
GATEWAY_STATE="_alpaca_gateway_rehearsal"
GATEWAY_ATTEMPT="_alpaca_gateway_rehearsal_attempt"
GATEWAY_TEST_RE=re.compile(r"p11s20t-[ms]-[0-9]{8}-[a-z0-9]{1,12}\Z")
GATEWAY_MODES=("STOPPED","REHEARSAL_OPEN")
GATEWAY_ACTIVE=("RESERVED","SIMULATED_DISPATCH","QUARANTINED")
GATEWAY_EVENTS={"ENABLE_REHEARSAL","STOP","RESERVE","SIMULATE_DISPATCH","RECOVER_ABSENT","RECOVER_UNAVAILABLE","RECOVER_FOUND"}
GATEWAY_CODES=GATEWAY_EVENTS|{"INVALID_REQUEST","CONTROL_UNINITIALIZED","STALE_REVISION","ALREADY_STOPPED",
    "NO_RECOVERABLE_SLOT","CONTROL_CHANGED","ACTIVE_SLOT","ALREADY_OPEN","STOPPED","NOT_RESERVED",
    "EXPIRED","INVALID_PREFLIGHT","DUPLICATE_SLOT","INVALID_REVIEW","EXPIRED_OR_INVALID_SLOT","NO_JOURNAL_SLOT"}


class GatewayBlocked(ValueError):
    """User-safe non-executable rehearsal block."""


def gateway_id(sleeve,symbol,day):
    if sleeve not in ("Macro BTC","Swing") or not isinstance(day,date) or isinstance(day,datetime):
        raise ValueError("Invalid rehearsal slot")
    strategy="MACRO_BTC" if sleeve=="Macro BTC" else "SWING"
    return "p11s20t-"+control_slot(strategy,symbol,day)[8:]


def valid_gateway_test_id(value):
    if not isinstance(value,str) or not GATEWAY_TEST_RE.fullmatch(value):
        return False
    try:
        _,tag,day_token,asset=value.split("-")
        day=datetime.strptime(day_token,"%Y%m%d").date()
        sleeve="Macro BTC" if tag=="m" else "Swing"
        symbol=next(s for s in STRATEGY_CORE if s.lower().replace("/","")==asset)
        return value==gateway_id(sleeve,symbol,day)
    except (ValueError,StopIteration):
        return False


def gateway_broker_probe(credentials,test_id):
    """Only a fixed PAPER GET for a forbidden rehearsal ID, never a broker POST."""
    if not valid_gateway_test_id(test_id):
        raise ValueError("Invalid rehearsal identity")
    if not journal_access(credentials):
        return "UNAVAILABLE"
    url=PAPER_ORIGIN+"/v2/orders:by_client_order_id?"+urlencode({"client_order_id":test_id})
    try:
        req=Request(url,headers={"APCA-API-KEY-ID":credentials[0],"APCA-API-SECRET-KEY":credentials[1],
                                 "Accept":"application/json"},method="GET")
        with build_opener(NoRedirect()).open(req,timeout=TIMEOUT_SEC) as response:
            if response.geturl()!=url: return "UNAVAILABLE"
            raw=response.read(MAX_RESPONSE_BYTES+1)
        if len(raw)>MAX_RESPONSE_BYTES:return "UNAVAILABLE"
        sanitize_order_record(json.loads(raw),test_id)
        return "FOUND"
    except HTTPError as exc:
        return "ABSENT" if exc.code==404 else "UNAVAILABLE"
    except Exception:
        return "UNAVAILABLE"


def gateway_check_evidence(payload,prepared,expires):
    if (not isinstance(payload,dict) or set(payload)!={"schema","broker_probe","snapshot_started_utc","snapshot_finished_utc","checks"}
        or payload["schema"]!="p11s20-preflight-v1" or payload["broker_probe"]!="ABSENT"):
        raise ValueError("Invalid rehearsal check evidence")
    start,end=utc_stamp(payload["snapshot_started_utc"]),utc_stamp(payload["snapshot_finished_utc"])
    if start is None or end is None or not prepared<=start<=end<expires:
        raise ValueError("Invalid rehearsal check chronology")
    intent_validate_check_dicts(payload["checks"],limit=100)
    if len(json.dumps(payload,allow_nan=False).encode())>50000:raise ValueError("Rehearsal evidence too large")


GATEWAY_SUMMARY_FIELDS={"test_id","review_id","source_batch_id","sleeve","symbol","slot_day","purpose","status",
                        "reserved_at","expires_at","dispatched_at","resolved_at","last_probe"}


def gateway_summary(row,server_now,full=False):
    if not isinstance(row,dict) or set(row)!=(GATEWAY_SUMMARY_FIELDS|{"control_revision","review","reserve_checks","dispatch_checks"} if full else GATEWAY_SUMMARY_FIELDS):
        raise ValueError("Invalid gateway row")
    day=date.fromisoformat(row["slot_day"])
    tid=gateway_id(row["sleeve"],row["symbol"],day)
    if (row["test_id"]!=tid or row["review_id"]!="p11s18t-"+tid[8:] or
        not isinstance(row["source_batch_id"],str) or not INTENT_BATCH_RE.fullmatch(row["source_batch_id"])
        or not row["source_batch_id"].startswith("p11s19t-") or row["purpose"]!="GATEWAY_REHEARSAL_ONLY"):
        raise ValueError("Invalid gateway provenance")
    reserved,expires,dispatched,resolved=(utc_stamp(row[k]) for k in ("reserved_at","expires_at","dispatched_at","resolved_at"))
    if reserved is None or expires is None or not reserved<expires<=reserved+QUOTE_TTL or reserved>server_now:
        raise ValueError("Invalid gateway chronology")
    if ((row["dispatched_at"] is not None and (dispatched is None or not reserved<=dispatched<expires or dispatched>server_now)) or
        (row["resolved_at"] is not None and (resolved is None or not (dispatched or reserved)<=resolved<=server_now))):
        raise ValueError("Invalid gateway lifecycle chronology")
    status,probe=row["status"],row["last_probe"]
    valid=((status=="RESERVED" and dispatched is None and resolved is None and probe in (None,"UNAVAILABLE")) or
           (status=="SIMULATED_DISPATCH" and dispatched is not None and resolved is None and probe in (None,"UNAVAILABLE")) or
           (status=="CLOSED_NO_ORDER" and resolved is not None and probe=="ABSENT") or
           (status=="QUARANTINED" and resolved is None and probe=="FOUND"))
    if not valid:raise ValueError("Invalid gateway lifecycle")
    if full:
        bid,scope,prepared,review_expires=intent_validate_review(row["review"])
        c=row["review"]["candidates"][0]
        if (scope!="TEST_ONLY" or c["review_id"]!=row["review_id"] or c["asset"]!=row["symbol"]
            or prepared>reserved or review_expires!=expires or row["control_revision"]!=row["review"]["control_revision"]):
            raise ValueError("Invalid stored rehearsal quote")
        gateway_check_evidence(row["reserve_checks"],prepared,expires)
        if utc_stamp(row["reserve_checks"]["snapshot_finished_utc"])>reserved:
            raise ValueError("Reservation predates preflight")
        if dispatched is not None:
            gateway_check_evidence(row["dispatch_checks"],prepared,expires)
            if utc_stamp(row["dispatch_checks"]["snapshot_finished_utc"])>dispatched or utc_stamp(row["dispatch_checks"]["snapshot_started_utc"])<reserved:
                raise ValueError("Simulated dispatch predates preflight")
        elif row["dispatch_checks"] is not None:raise ValueError("Unexpected dispatch evidence")
    return row


def gateway_validate_state(raw,ref):
    if (not isinstance(raw,dict) or set(raw)!={"account_ref","mode","revision","control_revision","changed_at",
            "server_now","active","recent","events"} or raw["account_ref"]!=ref or raw["mode"] not in GATEWAY_MODES
        or type(raw["revision"]) is not int or raw["revision"]<0):
        raise ValueError("Invalid gateway account scope")
    now=utc_stamp(raw["server_now"]);changed=utc_stamp(raw["changed_at"]);rev=raw["revision"]
    if (now is None or (raw["changed_at"] is not None and (changed is None or changed>now)) or
        (rev>0 and changed is None) or (raw["mode"]=="REHEARSAL_OPEN" and
        (type(raw["control_revision"]) is not int or raw["control_revision"]<0)) or
        (raw["mode"]=="STOPPED" and raw["control_revision"] is not None)):
        raise ValueError("Invalid gateway control")
    active,recent,events=(raw[k] for k in ("active","recent","events"))
    if not all(isinstance(x,list) for x in (active,recent,events)) or len(active)>1 or len(recent)>50 or len(events)!=min(50,rev):
        raise ValueError("Incomplete gateway state")
    for r in active:gateway_summary(r,now,full=True)
    for r in recent:gateway_summary(r,now)
    if (len({r["test_id"] for r in recent})!=len(recent) or
        [r for r in recent if r["status"] in GATEWAY_ACTIVE]!=[{k:r[k] for k in GATEWAY_SUMMARY_FIELDS} for r in active] or
        any(r["status"]=="QUARANTINED" for r in active) and raw["mode"]!="STOPPED"):
        raise ValueError("Inconsistent unresolved rehearsal")
    for i,e in enumerate(events):
        if (not isinstance(e,dict) or set(e)!={"revision","action","test_id","recorded_at"} or e["revision"]!=rev-i
            or e["action"] not in GATEWAY_EVENTS or utc_stamp(e["recorded_at"]) is None or utc_stamp(e["recorded_at"])>now
            or (e["action"] in ("STOP","ENABLE_REHEARSAL") and e["test_id"] is not None)
            or (e["action"] not in ("STOP","ENABLE_REHEARSAL") and not valid_gateway_test_id(e["test_id"]))):
            raise ValueError("Invalid gateway event history")
    return raw


class StrategyGatewayDB:
    """Two fixed Supabase RPCs. Broker calls are GET-only and isolated."""
    def __init__(self):
        from strategy_shadow_core import Ledger
        cfg=Ledger(journal_secret("SUPABASE_URL"),journal_secret("STRATEGY_SHADOW_SUPABASE_KEY") or journal_secret("SUPABASE_KEY"))
        self.base=cfg.base+"rpc/";self.headers=cfg.headers

    def _rpc(self,name,body):
        if name not in ("strategy_gateway_read","strategy_gateway_transition"):raise ValueError("Unknown gateway RPC")
        try:
            url=self.base+name
            req=Request(url,headers=self.headers,method="POST",data=json.dumps(body,allow_nan=False,separators=(",",":")).encode())
            with build_opener(NoRedirect()).open(req,timeout=15) as response:
                if response.geturl()!=url:raise ValueError("Unexpected gateway response URL")
                raw=response.read(MAX_RESPONSE_BYTES+1)
            if len(raw)>MAX_RESPONSE_BYTES:raise ValueError("Gateway response too large")
            data=json.loads(raw)
            if not isinstance(data,dict):raise ValueError("Invalid gateway response")
            return data
        except Exception:
            raise RuntimeError("Gateway database result unavailable or unconfirmed. No automatic retry.") from None

    def read(self,ref):
        if not isinstance(ref,str) or not JOURNAL_REF.fullmatch(ref):raise ValueError("Invalid gateway scope")
        return gateway_validate_state(self._rpc("strategy_gateway_read",{"p_account_ref":ref}),ref)

    def transition(self,ref,action,revision=None,control_revision=None,test_id=None,review=None,checks=None,probe=None):
        if (not isinstance(ref,str) or not JOURNAL_REF.fullmatch(ref) or action not in ("ENABLE_REHEARSAL","STOP","RESERVE","SIMULATE_DISPATCH","RECOVER")
            or (action!="STOP" and (type(revision) is not int or revision<0))
            or (action in ("ENABLE_REHEARSAL","RESERVE","SIMULATE_DISPATCH") and (type(control_revision) is not int or control_revision<0))):
            raise ValueError("Invalid gateway transition")
        if action in ("RESERVE","SIMULATE_DISPATCH","RECOVER") and not valid_gateway_test_id(test_id):raise ValueError("Invalid gateway test ID")
        if action=="RESERVE":
            _,scope,prepared,expires=intent_validate_review(review)
            if scope!="TEST_ONLY" or test_id!="p11s20t-"+review["candidates"][0]["review_id"][8:]:raise ValueError("Invalid synthetic review")
            gateway_check_evidence(checks,prepared,expires)
        if action=="RECOVER" and probe not in ("ABSENT","FOUND","UNAVAILABLE"):raise ValueError("Invalid broker probe")
        raw=self._rpc("strategy_gateway_transition",dict(p_account_ref=ref,p_action=action,p_expected_revision=revision,
                   p_expected_control_revision=control_revision,p_test_id=test_id,p_review=review,p_checks=checks,p_probe=probe))
        if (raw.get("code") not in GATEWAY_CODES or
            (raw.get("code") not in ("INVALID_REQUEST","CONTROL_UNINITIALIZED") and (type(raw.get("revision")) is not int or raw["revision"]<0))
            or (raw.get("test_id") is not None and not valid_gateway_test_id(raw["test_id"]))):
            raise RuntimeError("Unrecognized gateway result; reload state.")
        return raw


def gateway_approval(report,credentials,now):
    try: approval=intent_review_preview(report,credentials,now)
    except IntentBlocked as exc: raise GatewayBlocked(str(exc)) from None
    if approval["scope"]!="TEST_ONLY":raise GatewayBlocked("Step 20 accepts synthetic TEST reviews only; research records remain non-executable.")
    c=approval["audit"]["candidates"][0]
    if date.fromisoformat(c["research"]["origin"])!=now.date():raise GatewayBlocked("Synthetic review must belong to the current UTC day.")
    approval["test_id"]="p11s20t-"+c["review_id"][8:]
    if not valid_gateway_test_id(approval["test_id"]):raise GatewayBlocked("Invalid rehearsal identity.")
    return approval


def gateway_parent_ok(parent):
    return isinstance(parent,dict) and parent.get("mode")=="STOPPED" and parent.get("active")==[] and type(parent.get("revision")) is int


def gateway_load(credentials,db=None,controls=None):
    if not journal_access(credentials):raise GatewayBlocked("Unlock the paper desk first.")
    db=db if db is not None else StrategyGatewayDB()
    controls=controls if controls is not None else StrategyControlDB()
    ref=read_paper("journal_identity",*credentials)
    state=db.read(ref);parent=controls.read(ref)
    if read_paper("journal_identity",*credentials)!=ref or not journal_access(credentials):raise GatewayBlocked("Account or access changed.")
    return dict(binding=account_binding(credentials),ref=ref,state=state,parent=parent,read_at=datetime.now(timezone.utc))


def gateway_preflight(approval,credentials,ref,controls):
    """Re-read risk, asset, clock and exact rehearsal ID. No quote fallback or repricing."""
    audit=approval["audit"];c=audit["candidates"][0];sym=c["asset"]
    parent=controls.read(ref)
    if not gateway_parent_ok(parent) or parent["revision"]!=audit["control_revision"]:
        raise GatewayBlocked("Step 17 state changed. Keep it STOPPED with zero unresolved tests.")
    snapshot=read_portfolio_risk_snapshot(credentials)
    asset=read_paper("asset",*credentials,symbol=sym)
    clock=read_paper("clock",*credentials) if "/" not in sym else None
    probe=gateway_broker_probe(credentials,approval["test_id"])
    if probe!="ABSENT":raise GatewayBlocked("Exact rehearsal ID broker GET did not confirm absence. No dispatch; recover any retained reservation.")
    if read_paper("journal_identity",*credentials)!=ref or not journal_access(credentials):
        raise GatewayBlocked("Paper account identity or desk access changed.")
    now=datetime.now(timezone.utc)
    if not approval["prepared"]<=snapshot["started"]<=snapshot["finished"]<=now<approval["expires"]:
        raise GatewayBlocked("Quote review expired during preflight. No simulated dispatch.")
    if not prep_current_time(utc_stamp(c["quote"]["timestamp"]),now):
        raise GatewayBlocked("Original broker quote exceeded its permitted age.")
    qty,price,budget,value=(intent_number(c[k]) for k in ("calculated_units","reference_price","test_budget","hypothetical_value"))
    with localcontext() as ctx:
        ctx.prec=60
        rounded=value.quantize(Decimal("0.01"),rounding=ROUND_CEILING)
    checks=[]
    for name,amount in (("Requested budget",budget),("Conservative rounded value",rounded)):
        risk=portfolio_risk_review(snapshot,10,[(c["sleeve"],sym,amount)],now)
        checks.extend((name+" · "+l,ok,d) for l,ok,d in risk["checks"])
    evaluated=evaluate_preview(sym,"buy","quantity",price,qty,snapshot["account"],snapshot["positions"],snapshot["pending"],asset)
    checks.extend((sym+" · "+l,ok,d) for l,ok,d in evaluated["checks"])
    checks.append(("Exact original sizing and no holding",evaluated["held_qty"]==0 and evaluated["quantity"]==qty and evaluated["value"]==value,
                   "Original review price and size remain valid; no existing-position additions."))
    checks.append(("Review quote freshness",True,"No historical price fallback or repricing; original quote remains within review deadline."))
    if "/" not in sym:checks.append(("Regular market clock",prep_clock_ok(clock,now),"Fresh open regular session required."))
    if not prep_checks_pass(checks):
        raise GatewayBlocked("Preflight blocked: "+", ".join(label for label,ok,_ in checks if not ok))
    payload=dict(schema="p11s20-preflight-v1",broker_probe="ABSENT",snapshot_started_utc=snapshot["started"].isoformat(),
                 snapshot_finished_utc=snapshot["finished"].isoformat(),checks=intent_check_payload(checks))
    gateway_check_evidence(payload,approval["prepared"],approval["expires"])
    return payload


def gateway_verified_result(credentials,db,controls,ref,result):
    loaded=gateway_load(credentials,db,controls)
    state=loaded["state"]
    if loaded["ref"]!=ref or ("revision" in result and state["revision"]<result["revision"]):
        raise RuntimeError("Gateway mutation not verified; reload without retrying.")
    if state["revision"]==result.get("revision"):
        code=result["code"];tid=result.get("test_id")
        expected={"RESERVE":"RESERVED","SIMULATE_DISPATCH":"SIMULATED_DISPATCH","RECOVER_ABSENT":"CLOSED_NO_ORDER","RECOVER_FOUND":"QUARANTINED"}
        if code in expected and not any(r["test_id"]==tid and r["status"]==expected[code] for r in state["recent"]):
            raise RuntimeError("Expected gateway lifecycle not verified.")
        if code=="RECOVER_UNAVAILABLE" and not any(r["test_id"]==tid and r["last_probe"]=="UNAVAILABLE" for r in state["active"]):
            raise RuntimeError("Retained recovery state not verified.")
        if code in ("STOP","ALREADY_STOPPED","RECOVER_ABSENT","RECOVER_UNAVAILABLE","RECOVER_FOUND") and state["mode"]!="STOPPED":
            raise RuntimeError("Gateway stop not verified.")
        if code in ("ENABLE_REHEARSAL","ALREADY_OPEN") and state["mode"]!="REHEARSAL_OPEN":
            raise RuntimeError("Gateway gate not verified.")
    loaded["result"]=result
    return loaded


def gateway_control_action(credentials,action,preview=None,db=None,controls=None):
    """Rehearsal gate and recovery only; Step 17 is never mutated here."""
    if not journal_access(credentials):raise GatewayBlocked("Desk access expired.")
    db=db if db is not None else StrategyGatewayDB()
    controls=controls if controls is not None else StrategyControlDB()
    ref=read_paper("journal_identity",*credentials)
    kwargs={}
    if action!="STOP":
        if (not isinstance(preview,dict) or preview.get("ref")!=ref or preview.get("binding")!=account_binding(credentials)
            or not prep_current_time(preview.get("read_at"),datetime.now(timezone.utc),timedelta(minutes=5))):
            raise GatewayBlocked("Load / refresh gateway rehearsal first.")
        state=preview["state"];kwargs["revision"]=state["revision"]
        if action=="ENABLE_REHEARSAL":
            parent=controls.read(ref)
            if not gateway_parent_ok(parent):raise GatewayBlocked("Step 17 must be STOPPED with no unresolved test.")
            kwargs["control_revision"]=parent["revision"]
        elif action=="RECOVER":
            if len(state["active"])!=1 or state["active"][0]["status"] not in ("RESERVED","SIMULATED_DISPATCH"):
                raise GatewayBlocked("No recoverable rehearsal; quarantine is never released automatically.")
            tid=state["active"][0]["test_id"]
            kwargs.update(test_id=tid,probe=gateway_broker_probe(credentials,tid))
        else:raise GatewayBlocked("Unsupported gateway action.")
    if not journal_access(credentials) or read_paper("journal_identity",*credentials)!=ref:raise GatewayBlocked("Account identity or access changed.")
    result=db.transition(ref,action,**kwargs)
    return gateway_verified_result(credentials,db,controls,ref,result)


def gateway_reserve_and_simulate(report,credentials,preview,confirmed,db=None,controls=None):
    """Two durable phases; the second phase is local/database simulation, NEVER a broker send."""
    if confirmed is not True:raise GatewayBlocked("Confirm this exact non-executable rehearsal.")
    approval=gateway_approval(report,credentials,datetime.now(timezone.utc))
    db=db if db is not None else StrategyGatewayDB()
    controls=controls if controls is not None else StrategyControlDB()
    ref=read_paper("journal_identity",*credentials)
    if (not isinstance(preview,dict) or preview.get("ref")!=ref or preview.get("binding")!=account_binding(credentials)
        or not prep_current_time(preview.get("read_at"),datetime.now(timezone.utc),timedelta(minutes=5))):
        raise GatewayBlocked("Load gateway state before reserving a rehearsal.")
    state=db.read(ref)
    if state["revision"]!=preview["state"]["revision"]:
        raise GatewayBlocked("Gateway revision changed; refresh state before proceeding.")
    if state["mode"]!="REHEARSAL_OPEN":raise GatewayBlocked("Gateway rehearsal STOP is engaged. No reservation created.")
    if state["control_revision"]!=approval["audit"]["control_revision"]:raise GatewayBlocked("Step 17 revision changed; stop and re-enable rehearsal.")
    if state["active"]:raise GatewayBlocked("An unresolved or quarantined rehearsal already exists. Recover before making new reservations.")
    checks=gateway_preflight(approval,credentials,ref,controls)
    tid=approval["test_id"]
    st.session_state[GATEWAY_ATTEMPT]=dict(binding=account_binding(credentials),test_id=tid)
    # Persist and independently verify the reservation BEFORE the simulated dispatch.
    # Ambiguous reservation results must not proceed to phase two.
    result=db.transition(ref,"RESERVE",revision=state["revision"],control_revision=state["control_revision"],
                         test_id=tid,review=approval["audit"],checks=checks)
    loaded=gateway_verified_result(credentials,db,controls,ref,result)
    if result["code"]!="RESERVE":return loaded
    actual=loaded["state"];active=actual["active"]
    if (actual["revision"]!=result["revision"] or len(active)!=1 or active[0]["test_id"]!=tid or active[0]["status"]!="RESERVED"
        or active[0]["review"]!=approval["audit"] or active[0]["reserve_checks"]!=checks):
        raise RuntimeError("Reservation evidence not verified. Reload and recover; no dispatch attempted.")
    if actual["mode"]!="REHEARSAL_OPEN" or not gateway_parent_ok(loaded["parent"]):
        loaded["detail"]="Reservation retained; control changed before simulated dispatch. Recover the exact test ID."
        return loaded
    try:
        second=gateway_preflight(approval,credentials,ref,controls)
        if utc_stamp(second["snapshot_started_utc"])<utc_stamp(active[0]["reserved_at"]):
            raise GatewayBlocked("Dispatch preflight did not occur after durable reservation.")
    except (GatewayBlocked,PaperReadError):
        loaded["detail"]="Reservation retained; second preflight blocked or expired. Recover the exact test ID; no dispatch attempted."
        return loaded
    # The database rechecks control revision, deadline and current reservation.
    # There is no broker submission transport in Step 20.
    result=db.transition(ref,"SIMULATE_DISPATCH",revision=actual["revision"],control_revision=actual["control_revision"],
                         test_id=tid,checks=second)
    return gateway_verified_result(credentials,db,controls,ref,result)


GATEWAY_MESSAGES={
    "ENABLE_REHEARSAL":"Gateway REHEARSAL opened. Step 17 remains STOPPED; no real submission route.",
    "ALREADY_OPEN":"Gateway rehearsal already open.",
    "STOP":"Gateway rehearsal stopped. Unresolved reservations are retained.",
    "ALREADY_STOPPED":"Gateway rehearsal already stopped.",
    "RESERVE":"Persistent test reservation recorded. It is not a broker order.",
    "SIMULATE_DISPATCH":"Reservation and simulated dispatch verified in Supabase. No broker order sent.",
    "RECOVER_ABSENT":"Exact Alpaca PAPER GET returned no record for the forbidden test ID. Rehearsal closed permanently; gate stopped.",
    "RECOVER_UNAVAILABLE":"Broker lookup unavailable. Rehearsal retained; gate stopped. Refresh and recover later.",
    "RECOVER_FOUND":"Unexpected broker record for a forbidden test ID. Rehearsal quarantined; no automatic release.",
    "DUPLICATE_SLOT":"BLOCK · This exact UTC-day rehearsal slot already exists. No duplicate reservation or simulated dispatch.",
    "ACTIVE_SLOT":"BLOCK · An unresolved rehearsal exists; recover it first.",
    "STOPPED":"BLOCK · Gateway rehearsal stop is engaged.",
    "CONTROL_CHANGED":"BLOCK · Step 17 state/revision changed or a control test is unresolved.",
    "STALE_REVISION":"BLOCK · Gateway revision changed. Reload state.",
    "NO_JOURNAL_SLOT":"BLOCK · Matching Step 19 TEST_ONLY journal slot not found for this asset and UTC day. Record it first.",
    "EXPIRED":"BLOCK · Review expired. Any existing reservation remains until recovered.",
    "EXPIRED_OR_INVALID_SLOT":"BLOCK · Review expired or its synthetic slot is invalid.",
    "INVALID_PREFLIGHT":"BLOCK · Preflight evidence rejected. No simulated dispatch.",
    "INVALID_REVIEW":"BLOCK · Review evidence rejected.",
    "NOT_RESERVED":"BLOCK · No current RESERVED rehearsal for this ID.",
    "NO_RECOVERABLE_SLOT":"BLOCK · No recoverable reservation.",
    "CONTROL_UNINITIALIZED":"BLOCK · Step 17 account controls are not initialized.",
    "INVALID_REQUEST":"BLOCK · Invalid rehearsal request."
}


def show_strategy_gateway(credentials):
    with st.expander("Step 20 · Paper order execution gateway (REHEARSAL ONLY)",expanded=False):
        st.caption("Persistent reservation → fresh second preflight → simulated dispatch → exact broker GET recovery. TEST_ONLY evidence only; Step 17 stays STOPPED. "
                   "Step 20 has its own rehearsal stop. There is no broker order POST, real execution permit, automatic retry or position assignment.")
        history=st.session_state.get(GATEWAY_STATE)
        if not isinstance(history,dict) or history.get("binding")!=account_binding(credentials):
            history=None;st.session_state.pop(GATEWAY_STATE,None)
        load=st.button("Load / refresh gateway rehearsal",use_container_width=True,key="alpaca_gateway_load")
        if load:
            st.session_state.pop(GATEWAY_STATE,None);history=None
            try:history=gateway_load(credentials);st.session_state[GATEWAY_STATE]=history
            except Exception:st.error("Gateway rehearsal state unavailable. Verify the Step 20 SQL migration and Supabase credentials.")
        stop=st.button("Engage gateway rehearsal stop",type="primary",use_container_width=True,key="alpaca_gateway_stop")
        state=history["state"] if history else None
        if stop:
            try:history=gateway_control_action(credentials,"STOP");st.session_state[GATEWAY_STATE]=history
            except Exception:st.session_state.pop(GATEWAY_STATE,None);history=None;st.error("Gateway stop result not verified. Reload state; do not assume the change succeeded.")
        if history is None:
            st.info("Load the current paper-account gateway state. Default gate is STOPPED; execution is always disabled.")
            return
        state=history["state"];parent=history["parent"]
        # Stop and recovery stay available on expired quotes and internet failures.
        enable=st.button("Enable gateway REHEARSAL (no orders)",use_container_width=True,
                         disabled=bool(state["active"]) or (state["mode"]=="REHEARSAL_OPEN" and state["control_revision"]==parent.get("revision")),
                         key="alpaca_gateway_enable")
        if enable:
            try:history=gateway_control_action(credentials,"ENABLE_REHEARSAL",history);st.session_state[GATEWAY_STATE]=history
            except (GatewayBlocked,PaperReadError) as exc:st.warning(str(exc))
            except Exception:st.session_state.pop(GATEWAY_STATE,None);st.error("Enable result unconfirmed. Reload before another change.");return
        state=history["state"];parent=history["parent"]
        recoverable=bool(state["active"]) and state["active"][0]["status"] in ("RESERVED","SIMULATED_DISPATCH")
        if recoverable and st.button("Check broker & close rehearsal reservation",use_container_width=True,key="alpaca_gateway_recover"):
            try:history=gateway_control_action(credentials,"RECOVER",history);st.session_state[GATEWAY_STATE]=history
            except (GatewayBlocked,PaperReadError) as exc:st.warning(str(exc))
            except Exception:st.session_state.pop(GATEWAY_STATE,None);st.error("Recovery result unconfirmed. Reload before another change.");return
        state=history["state"];parent=history["parent"]
        report=st.session_state.get(PREPARATION_STATE)
        try:approval=gateway_approval(report,credentials,datetime.now(timezone.utc))
        except GatewayBlocked:approval=None
        if approval is not None:
            c=approval["audit"]["candidates"][0]
            st.markdown("**Fresh synthetic review for gateway rehearsal**")
            analytics_table([{"Test ID":approval["test_id"],"Journal slot":c["review_id"],"Asset":c["asset"],
                              "Reference price":c["reference_price"],"Calculated units":c["calculated_units"],
                              "Hypothetical value":dec_money(intent_number(c["hypothetical_value"]))}])
            st.caption(f"Original review deadline {approval['expires']:%H:%M:%S} UTC. Existing Step 19 TEST_ONLY source slot required; its historical price is never used.")
            confirmed=st.checkbox("I confirm recording and simulating this exact NON-EXECUTABLE rehearsal.",
                                 key="alpaca_gateway_confirm_"+approval["audit"]["content_sha256"])
            if st.button("Reserve & simulate dispatch (no orders)",use_container_width=True,disabled=not confirmed,key="alpaca_gateway_run"):
                try:
                    with st.spinner("Fresh preflight, durable reservation, independent second preflight and simulated dispatch…"):
                        history=gateway_reserve_and_simulate(report,credentials,history,confirmed)
                    st.session_state[GATEWAY_STATE]=history
                except (GatewayBlocked,PaperReadError) as exc:st.warning(str(exc))
                except Exception:
                    st.session_state.pop(GATEWAY_STATE,None)
                    st.error("Rehearsal result not verified. Load gateway state and recover any retained reservation; never retry automatically. No broker POST exists.")
                    return
        else:
            st.info("Prepare a fresh Step 18 synthetic review for an asset with a Step 19 TEST_ONLY entry for today. Expired or research reviews are not accepted.")
        state=history["state"];parent=history["parent"]
        result=history.get("result")
        if result:
            code=result["code"];message=GATEWAY_MESSAGES.get(code,"Unknown outcome; refresh state.")
            if code in ("ENABLE_REHEARSAL","ALREADY_OPEN","STOP","ALREADY_STOPPED","RESERVE","SIMULATE_DISPATCH","RECOVER_ABSENT"):st.success(message)
            else:st.warning(message)
        if history.get("detail"):st.warning(history["detail"])
        gate=state["mode"]
        if gate=="REHEARSAL_OPEN" and (not gateway_parent_ok(parent) or state["control_revision"]!=parent["revision"]):gate="BLOCKED · STEP 17"
        active=state["active"]
        a,b,c,d=st.columns(4)
        card(a,"Gateway rehearsal gate",gate,GREEN if gate=="REHEARSAL_OPEN" else RED,"Separate test control only")
        card(b,"Unresolved rehearsal",str(len(active)),AMBER if active else GRAY,"One per account maximum")
        card(c,"Gateway revision",str(state["revision"]),BLUE,"Serialized database transitions")
        card(d,"Strategy execution","DISABLED",GRAY,"No broker POST")
        st.caption(f"Gateway read {history['read_at']:%Y-%m-%d %H:%M:%S} UTC · Step 17 as read {parent['mode']} / revision {parent['revision']}. "
                   "Cached display, not authorization. All mutations revalidate persistent state.")
        attempt=st.session_state.get(GATEWAY_ATTEMPT)
        if isinstance(attempt,dict) and attempt.get("binding")==account_binding(credentials):
            st.caption("Last attempted test ID (recover via gateway state, never submit): "+attempt["test_id"])
        def display(r):
            return {"Test ID":r["test_id"],"Source slot":r["review_id"],"Asset":r["symbol"],"State":r["status"],
                    "Reserved UTC":r["reserved_at"],"Deadline UTC":r["expires_at"],"Simulated UTC":r["dispatched_at"],
                    "Resolved UTC":r["resolved_at"],"Broker GET":r["last_probe"],"Purpose":r["purpose"]}
        if active:
            st.markdown("**Unresolved reservation — retained until explicit recovery**")
            analytics_table([display(r) for r in active])
            if active[0]["status"]=="QUARANTINED":st.error("Unexpected broker record; quarantine is permanent in this version.")
            elif utc_stamp(active[0]["expires_at"])<=datetime.now(timezone.utc):st.warning("Review deadline passed; no dispatch allowed. Resolve through exact broker GET, not expiry deletion.")
            if st.checkbox("Show stored reservation and preflight evidence",key="alpaca_gateway_details_"+active[0]["test_id"]):
                st.json({k:active[0][k] for k in ("source_batch_id","review","reserve_checks","dispatch_checks")})
        st.markdown("**Persistent gateway rehearsal history (latest 50)**")
        if state["recent"]:analytics_table([display(r) for r in state["recent"]])
        else:st.info("No gateway rehearsals recorded.")
        st.markdown("**Gateway event history (latest 50)**")
        if state["events"]:analytics_table([{"Revision":e["revision"],"Action":e["action"],"Test ID":e["test_id"],"Recorded UTC":e["recorded_at"]} for e in state["events"]])
        else:st.caption("No recorded gateway transitions.")
        st.caption("A 404 permits closure only because these IDs have no submission route. An actual unknown broker POST would need a separate reconciliation protocol. Neither Step 19 nor Step 20 records authorize a trade.")



# Step 21: separate supervised PAPER test. Neither Step 18, 19 nor 20 can be promoted.
SUP21_FLAG="ALPACA_PAPER_SUPERVISED_EXECUTION"
SUP21_ENABLE="DEV_PAPER_TEST_ONLY"
SUP21_STATE="_alpaca_supervised_execution"
SUP21_DRAFT="_alpaca_supervised_draft"
SUP21_ID=re.compile(r"p11s21p-[0-9]{8}-ethusd\Z")
SUP21_SYMBOL="ETH/USD"
SUP21_CAP=Decimal("10")
SUP21_TERMINAL={"filled","canceled","expired","rejected"}
SUP21_BROKER_STATES=SUP21_TERMINAL|{"new","accepted","pending_new","partially_filled","done_for_day","pending_cancel",
    "pending_replace","accepted_for_bidding","stopped","suspended","calculated","held","pending_review","replaced"}
SUP21_CODES={"ARM","STOP","CLAIM","OBSERVE_FOUND","OBSERVE_ABSENT","OBSERVE_UNAVAILABLE","OBSERVE_MISMATCH",
    "ALREADY_STOPPED","STALE_REVISION","INVALID_REQUEST","CONTROLS_MISSING","NO_UNRESOLVED",
    "PARENT_BLOCK","DUPLICATE_SLOT","UNRESOLVED","NOT_STOPPED","NOT_ARMED","INVALID_CLAIM"}


class SupervisedBlocked(ValueError):
    """Safe operator-facing block; no raw credentials or broker errors."""


def supervised_flag():
    value=os.environ.get(SUP21_FLAG)
    if value is None:
        try:value=st.secrets.get(SUP21_FLAG)
        except Exception:value=None
    return value==SUP21_ENABLE


def supervised_access(credentials):
    return supervised_flag() and not execution_enabled() and journal_access(credentials)


def supervised_id(day=None):
    return "p11s21p-"+(day or datetime.now(timezone.utc).date()).strftime("%Y%m%d")+"-ethusd"


def valid_supervised_id(cid):
    if not isinstance(cid,str) or not SUP21_ID.fullmatch(cid):return False
    try:return cid==supervised_id(datetime.strptime(cid.split("-")[1],"%Y%m%d").date())
    except ValueError:return False


def supervised_payload(payload):
    if not isinstance(payload,dict) or set(payload)!={"symbol","side","type","time_in_force","qty","limit_price","client_order_id"}:
        raise ValueError("Invalid supervised payload")
    if (payload["symbol"],payload["side"],payload["type"],payload["time_in_force"])!=(SUP21_SYMBOL,"buy","limit","ioc") or not valid_supervised_id(payload["client_order_id"]):
        raise ValueError("Unsupported supervised order")
    qty,price=(decimal_number(payload[k]) for k in ("qty","limit_price"))
    if (qty is None or price is None or min(qty,price)<=0 or not Decimal(1)<=qty*price<=SUP21_CAP
        or any(not isinstance(payload[k],str) or not re.fullmatch(r"[0-9]{1,13}(\.[0-9]{1,12})?",payload[k]) for k in ("qty","limit_price"))):
        raise ValueError("Invalid supervised test size")
    return qty,price


def supervised_quote_json(q):
    return {"timestamp":q["timestamp"].isoformat(),"feed":q["feed"],
            **{k:dec_text(q[k]) for k in ("bid","ask","bid_size","ask_size")}}


def supervised_quote_valid(q,qty,price,now):
    if not isinstance(q,dict) or set(q)!={"timestamp","feed","bid","ask","bid_size","ask_size"} or q["feed"]!="Alpaca crypto US":
        return False
    t=utc_stamp(q["timestamp"])
    b,a,bs,az=(decimal_number(q[k]) for k in ("bid","ask","bid_size","ask_size"))
    if not prep_current_time(t,now) or any(v is None or v<=0 for v in (b,a,bs,az)) or b>a:return False
    return qty<=az and (a-b)/((a+b)/2)<=Decimal("0.01") and abs(a-price)/price<=Decimal("0.005")


def supervised_order_record(raw,payload,claimed,observed):
    """Strict match and normalize. Never infer a fill from quote, approval or POST."""
    qty,price=supervised_payload(payload)
    if not isinstance(raw,dict) or not record_matches_supervised(raw,payload):
        raise ValueError("Broker record does not match the reserved order")
    broker_id=journal_uuid(raw.get("id"))
    status=raw.get("status");fq=decimal_number(raw.get("filled_qty"))
    avg=decimal_number(raw.get("filled_avg_price"));t=utc_stamp(raw.get("submitted_at"))
    if (status not in SUP21_BROKER_STATES or fq is None or not 0<=fq<=qty
        or (status=="filled" and fq!=qty) or (status=="partially_filled" and not 0<fq<qty)
        or (fq>0 and (avg is None or not 0<avg<=price)) or
        (fq==0 and raw.get("filled_avg_price") is not None and avg!=0) or
        t is None or not claimed-timedelta(seconds=2)<=t<=observed):
        raise ValueError("Unconfirmed or inconsistent broker order state")
    return dict(order_id=broker_id,client_order_id=payload["client_order_id"],symbol=SUP21_SYMBOL,
        side="buy",type="limit",time_in_force="ioc",qty=dec_text(qty),limit_price=dec_text(price),
        status=status,filled_qty=dec_text(fq),filled_avg_price=dec_text(avg) if fq else None,
        submitted_at=t.isoformat(),observed_at=observed.isoformat())


def record_matches_supervised(raw,payload):
    return (raw.get("client_order_id")==payload["client_order_id"]
        and canonical_preview_symbol(raw.get("symbol"),"crypto")=="ETHUSD"
        and raw.get("side")=="buy" and raw.get("type")=="limit" and raw.get("time_in_force")=="ioc"
        and decimal_number(raw.get("qty"))==decimal_number(payload["qty"])
        and decimal_number(raw.get("limit_price"))==decimal_number(payload["limit_price"]))


def supervised_probe(credentials,payload,claimed=None):
    """Exact paper GET; absent after a possible POST is NEVER a release signal."""
    supervised_payload(payload)
    if not journal_access(credentials):return "UNAVAILABLE",None
    cid=payload["client_order_id"]
    url=PAPER_ORIGIN+"/v2/orders:by_client_order_id?"+urlencode({"client_order_id":cid})
    try:
        req=Request(url,headers={"APCA-API-KEY-ID":credentials[0],"APCA-API-SECRET-KEY":credentials[1],
                                  "Accept":"application/json"},method="GET")
        with build_opener(NoRedirect()).open(req,timeout=TIMEOUT_SEC) as response:
            if response.geturl()!=url:return "UNAVAILABLE",None
            raw=response.read(MAX_RESPONSE_BYTES+1)
        if len(raw)>MAX_RESPONSE_BYTES:return "UNAVAILABLE",None
        data=json.loads(raw,parse_float=Decimal)
        if not record_matches_supervised(data,payload):return "MISMATCH",None
        if claimed is None:return "FOUND",None
        try:return "FOUND",supervised_order_record(data,payload,claimed,datetime.now(timezone.utc))
        except (ValueError,TypeError,KeyError):return "MISMATCH",None
    except HTTPError as exc:
        return ("ABSENT" if exc.code==404 else "UNAVAILABLE"),None
    except Exception:return "UNAVAILABLE",None


def supervised_validate_row(row,full=False):
    if not isinstance(row,dict):raise ValueError("Invalid supervised order row")
    cid=row.get("client_order_id")
    if (not valid_supervised_id(cid) or row.get("slot_day")!=datetime.strptime(cid.split("-")[1],"%Y%m%d").date().isoformat()
        or row.get("purpose")!="SUPERVISED_PAPER_TEST" or row.get("status") not in ("SUBMISSION_UNKNOWN","BROKER_OPEN","TERMINAL")
        or type(row.get("claim_revision")) is not int or row["claim_revision"]<=0):
        raise ValueError("Invalid supervised identity or state")
    p=row["draft"]["payload"] if full else row["payload"]
    supervised_payload(p)
    when,expiry=utc_stamp(row.get("claimed_at")),utc_stamp(row.get("expires_at"))
    if p["client_order_id"]!=cid or when is None or expiry is None or not when<expiry or when.date().isoformat()!=row["slot_day"]:
        raise ValueError("Invalid supervised claim")
    record=row.get("broker_record")
    if (row["status"]=="SUBMISSION_UNKNOWN")!=(record is None):raise ValueError("Missing or unexpected broker observation")
    if record is not None:
        observed=utc_stamp(record.get("observed_at"))
        if observed is None:raise ValueError("Missing observation time")
        normalized=supervised_order_record({**record,"id":record.get("order_id")},p,when,observed)
        if normalized!=record or (row["status"]=="TERMINAL")!=(record["status"] in SUP21_TERMINAL):
            raise ValueError("Invalid stored match")
    if row["status"]=="TERMINAL" and row.get("last_probe")!="FOUND":raise ValueError("Terminal observation not verified")
    if row.get("last_probe") not in (None,"FOUND","ABSENT","UNAVAILABLE","MISMATCH"):raise ValueError("Invalid probe")
    return row


def supervised_validate_state(raw,ref):
    if (not isinstance(raw,dict) or raw.get("account_ref")!=ref or not JOURNAL_REF.fullmatch(ref)
        or set(raw)!={"account_ref","mode","revision","control_revision","gateway_revision","server_now","active","recent","events"}
        or raw["mode"] not in ("STOPPED","ARMED","IN_FLIGHT") or type(raw["revision"]) is not int or raw["revision"]<0
        or utc_stamp(raw["server_now"]) is None):raise ValueError("Invalid supervised gate")
    for k in ("control_revision","gateway_revision"):
        if raw[k] is not None and (type(raw[k]) is not int or raw[k]<0):raise ValueError("Invalid parent revision")
        if raw["mode"]!="STOPPED" and raw[k] is None:raise ValueError("Missing parent binding")
    active,recent,events=raw["active"],raw["recent"],raw["events"]
    if not all(isinstance(v,list) for v in (active,recent,events)) or len(active)>1 or len(recent)>50 or len(events)!=min(50,raw["revision"]):
        raise ValueError("Invalid supervised ledger bounds")
    for r in recent:supervised_validate_row(r)
    for r in active:
        supervised_validate_row(r,True)
        match=next((x for x in recent if x["client_order_id"]==r["client_order_id"]),None)
        if r["status"]=="TERMINAL" or match is None or match["status"]!=r["status"] or match["payload"]!=r["draft"]["payload"]:
            raise ValueError("Unresolved row mismatch")
    if len({r["client_order_id"] for r in recent})!=len(recent) or (raw["mode"]=="ARMED" and active) or (raw["mode"]=="IN_FLIGHT" and not active):
        raise ValueError("Inconsistent supervised gate")
    for i,e in enumerate(events):
        if (not isinstance(e,dict) or e.get("revision")!=raw["revision"]-i or e.get("action") not in SUP21_CODES
            or utc_stamp(e.get("recorded_at")) is None or (e.get("client_order_id") is not None and not valid_supervised_id(e["client_order_id"]))):
            raise ValueError("Invalid supervised audit")
    return raw


class SupervisedDB:
    """Fixed service-role RPC allowlist. No arbitrary database request."""
    def __init__(self):
        from strategy_shadow_core import Ledger
        cfg=Ledger(journal_secret("SUPABASE_URL"),journal_secret("STRATEGY_SHADOW_SUPABASE_KEY") or journal_secret("SUPABASE_KEY"))
        self.base=cfg.base+"rpc/";self.headers=cfg.headers

    def _rpc(self,name,body):
        if name not in ("strategy_supervised_read","strategy_supervised_transition"):raise ValueError("Unknown supervised RPC")
        try:
            url=self.base+name
            req=Request(url,headers=self.headers,method="POST",data=json.dumps(body,allow_nan=False,separators=(",",":")).encode())
            with build_opener(NoRedirect()).open(req,timeout=15) as response:
                if response.geturl()!=url:raise ValueError("Unexpected database response URL")
                raw=response.read(MAX_RESPONSE_BYTES+1)
            if len(raw)>MAX_RESPONSE_BYTES:raise ValueError("Oversized database response")
            value=json.loads(raw)
            if not isinstance(value,dict):raise ValueError("Invalid database response")
            return value
        except Exception:raise RuntimeError("Supervised database result unconfirmed. Reload; never resend.") from None

    def read(self,ref):
        if not JOURNAL_REF.fullmatch(ref):raise ValueError("Invalid account")
        return supervised_validate_state(self._rpc("strategy_supervised_read",{"p_account_ref":ref}),ref)

    def transition(self,ref,action,revision=None,control_revision=None,gateway_revision=None,cid=None,draft=None,evidence=None,probe=None):
        if not JOURNAL_REF.fullmatch(ref) or action not in ("ARM","STOP","CLAIM","OBSERVE"):
            raise ValueError("Invalid supervised transition")
        if action!="STOP" and (type(revision) is not int or revision<0):raise ValueError("Invalid revision")
        if action in ("CLAIM","OBSERVE") and not valid_supervised_id(cid):raise ValueError("Invalid supervised client ID")
        if action=="CLAIM":supervised_payload(draft["payload"])
        raw=self._rpc("strategy_supervised_transition",dict(p_account_ref=ref,p_action=action,p_expected_revision=revision,
            p_control_revision=control_revision,p_gateway_revision=gateway_revision,p_client_order_id=cid,p_draft=draft,p_evidence=evidence,p_probe=probe))
        if raw.get("code") not in SUP21_CODES or (raw["code"]!="CONTROLS_MISSING" and (type(raw.get("revision")) is not int or raw["revision"]<0)):
            raise RuntimeError("Supervised transition response unconfirmed.")
        return raw


def supervised_parents(ref,controls=None,gateway=None):
    c=(controls if controls is not None else StrategyControlDB()).read(ref)
    g=(gateway if gateway is not None else StrategyGatewayDB()).read(ref)
    return c,g


def supervised_parents_ok(c,g):
    return (gateway_parent_ok(c) and isinstance(g,dict) and g.get("mode")=="STOPPED" and g.get("active")==[]
        and type(g.get("revision")) is int)


def supervised_load(credentials,db=None,controls=None,gateway=None):
    if not journal_access(credentials):raise SupervisedBlocked("Unlock the paper desk first.")
    db=db if db is not None else SupervisedDB()
    ref=read_paper("journal_identity",*credentials)
    c,g=supervised_parents(ref,controls,gateway);state=db.read(ref)
    if read_paper("journal_identity",*credentials)!=ref or not journal_access(credentials):raise SupervisedBlocked("Account/access changed.")
    return dict(ref=ref,binding=account_binding(credentials),state=state,parent=c,gateway=g,read_at=datetime.now(timezone.utc))


def supervised_result(credentials,db,ref,result,controls=None,gateway=None):
    h=supervised_load(credentials,db,controls,gateway)
    if h["ref"]!=ref or ("revision" in result and h["state"]["revision"]<result["revision"]):raise RuntimeError("Mutation not verified.")
    h["result"]=result["code"]
    return h


def supervised_arm_or_stop(credentials,action,db=None,controls=None,gateway=None):
    if not journal_access(credentials):raise SupervisedBlocked("Desk access expired.")
    if action not in ("ARM","STOP"):raise ValueError("Invalid gate action")
    db=db if db is not None else SupervisedDB()
    h=supervised_load(credentials,db,controls,gateway);ref=h["ref"]
    if action=="ARM":
        if not supervised_access(credentials):raise SupervisedBlocked("DEV supervised flag required and Step 8 manual flag must be OFF.")
        if not supervised_parents_ok(h["parent"],h["gateway"]):raise SupervisedBlocked("Keep both Steps 17 and 20 STOPPED with zero unresolved tests.")
    result=db.transition(ref,action,revision=h["state"]["revision"],control_revision=h["parent"]["revision"],gateway_revision=h["gateway"]["revision"])
    return supervised_result(credentials,db,ref,result,controls,gateway)


def supervised_read_inputs(credentials,ref):
    if not supervised_access(credentials):raise SupervisedBlocked("Supervised PAPER flag or desk access not valid.")
    snapshot=read_portfolio_risk_snapshot(credentials)
    asset=read_paper("asset",*credentials,symbol=SUP21_SYMBOL)
    quote=read_market_quote(SUP21_SYMBOL,credentials)
    if read_paper("journal_identity",*credentials)!=ref or not supervised_access(credentials):
        raise SupervisedBlocked("Account or access changed during broker reads.")
    return snapshot,asset,quote


def supervised_make_draft(credentials,budget,db=None,controls=None,gateway=None):
    """Independent Step 21 paper-test preview; Step 18/19/20 payloads not accepted."""
    b=decimal_number(budget)
    if b is None or b.as_tuple().exponent<-2 or not Decimal(1)<=b<=SUP21_CAP:
        raise SupervisedBlocked("Enter a test budget from $1 to $10.")
    if not supervised_access(credentials):raise SupervisedBlocked("Enable DEV supervised flag only; keep Step 8 manual OFF.")
    h=supervised_load(credentials,db,controls,gateway);ref=h["ref"];state=h["state"]
    if state["mode"]!="ARMED" or state["active"] or not supervised_parents_ok(h["parent"],h["gateway"]):
        raise SupervisedBlocked("Arm Step 21 with Steps 17 and 20 stopped and no unresolved work.")
    if (state["control_revision"]!=h["parent"]["revision"] or state["gateway_revision"]!=h["gateway"]["revision"]):
        raise SupervisedBlocked("Parent revision changed. STOP and re-arm.")
    started=datetime.now(timezone.utc)
    snapshot,asset,quote=supervised_read_inputs(credentials,ref)
    now=datetime.now(timezone.utc)
    review=prepare_quote_batch(snapshot,10,[("Swing",SUP21_SYMBOL,b)],{SUP21_SYMBOL:quote},{SUP21_SYMBOL:asset},None,h["parent"],started,now)
    if review["status"]!="REVIEW PASS":
        raise SupervisedBlocked("Quote or portfolio preview blocked: "+", ".join(l for l,ok,_ in review["checks"] if not ok))
    row=review["rows"][0]
    p=dict(symbol=SUP21_SYMBOL,side="buy",type="limit",time_in_force="ioc",qty=dec_text(row["quantity"]),
           limit_price=dec_text(row["price"]),client_order_id=supervised_id(now.date()))
    qty,price=supervised_payload(p);q=supervised_quote_json(quote)
    if not supervised_quote_valid(q,qty,price,now):raise SupervisedBlocked("Fresh quote outside Step 21 spread, size or price bounds.")
    if supervised_probe(credentials,p)[0]!="ABSENT":raise SupervisedBlocked("Client ID absence not confirmed. No new order.")
    now2=datetime.now(timezone.utc)
    deadline=min(review["expires"],now+timedelta(seconds=60))
    if now2>=deadline:raise SupervisedBlocked("Preview expired during broker checks; prepare again.")
    audit=dict(schema="p11s21-supervised-v1",payload=p,budget=dec_text(b),
        prepared_utc=now.isoformat(),expires_utc=deadline.isoformat(),quote=q,confirmed=False)
    return dict(binding=account_binding(credentials),ref=ref,revision=state["revision"],control_revision=state["control_revision"],
        gateway_revision=state["gateway_revision"],audit=audit,checks=review["checks"],nonce=uuid.uuid4().hex)


def supervised_draft_current(draft,credentials,now=None):
    now=now or datetime.now(timezone.utc)
    try:
        if draft["binding"]!=account_binding(credentials):return False
        d=draft["audit"];p=d["payload"];qty,price=supervised_payload(p)
        prepared,expires=utc_stamp(d["prepared_utc"]),utc_stamp(d["expires_utc"])
        return (d["schema"]=="p11s21-supervised-v1" and d["confirmed"] is False and prepared is not None and expires is not None
            and prepared<=now<expires<=prepared+QUOTE_TTL and p["client_order_id"]==supervised_id(now.date())
            and supervised_quote_valid(d["quote"],qty,price,now) and prep_checks_pass(draft["checks"]))
    except (TypeError,ValueError,KeyError,AttributeError):return False


def supervised_preflight(draft,credentials,ref):
    d=draft["audit"];p=d["payload"];qty,price=supervised_payload(p)
    budget=decimal_number(d["budget"])
    if budget is None or not 1<=qty*price<=budget<=SUP21_CAP or not supervised_draft_current(draft,credentials):
        raise SupervisedBlocked("Confirmed preview expired or is invalid.")
    snapshot,asset,quote=supervised_read_inputs(credentials,ref)
    if supervised_probe(credentials,p)[0]!="ABSENT":raise SupervisedBlocked("Exact client ID not confirmed absent. No submission.")
    now=datetime.now(timezone.utc)
    if (not supervised_draft_current(draft,credentials,now) or not prep_current_time(snapshot["started"],now)
        or not utc_stamp(d["prepared_utc"])<=snapshot["started"]<=snapshot["finished"]<=now):
        raise SupervisedBlocked("Review expired during fresh preflight. Prepare again.")
    q=supervised_quote_json(quote)
    checks=[("Fresh quote, displayed size and frozen limit",supervised_quote_valid(q,qty,price,now),
             "Spread <=1%; fresh ask within 0.5% of fixed limit; no repricing; displayed size sufficient.")]
    value=qty*price
    for name,amount in (("Budget",budget),("Rounded value",value.quantize(Decimal("0.01"),rounding=ROUND_CEILING))):
        risk=portfolio_risk_review(snapshot,10,[("Swing",SUP21_SYMBOL,amount)],now)
        checks.extend((name+" · "+l,ok,detail) for l,ok,detail in risk["checks"])
    result=evaluate_preview(SUP21_SYMBOL,"buy","quantity",price,qty,snapshot["account"],snapshot["positions"],snapshot["pending"],asset)
    checks.extend(result["checks"])
    checks.append(("No ETH holding, exact price and quantity",result.get("held_qty")==0 and result.get("quantity")==qty and result.get("value")==value,
        "No existing-position additions and no changes to the confirmed order."))
    if not prep_checks_pass(checks):raise SupervisedBlocked("Fresh preflight blocked: "+", ".join(l for l,ok,_ in checks if not ok))
    return dict(schema="p11s21-preflight-v1",snapshot_started_utc=snapshot["started"].isoformat(),
        snapshot_finished_utc=snapshot["finished"].isoformat(),quote=q,broker_probe="ABSENT",checks=intent_check_payload(checks))


def supervised_observe(credentials,db=None,controls=None,gateway=None):
    """GET-only reconciliation is available with execution flag OFF and gate STOPPED."""
    db=db if db is not None else SupervisedDB()
    h=supervised_load(credentials,db,controls,gateway);ref=h["ref"];state=h["state"]
    if len(state["active"])!=1:raise SupervisedBlocked("No unresolved supervised order to reconcile.")
    r=state["active"][0];cid=r["client_order_id"]
    probe,record=supervised_probe(credentials,r["draft"]["payload"],utc_stamp(r["claimed_at"]))
    if read_paper("journal_identity",*credentials)!=ref or not journal_access(credentials):raise SupervisedBlocked("Account/access changed.")
    result=db.transition(ref,"OBSERVE",revision=state["revision"],cid=cid,evidence=record,probe=probe)
    return supervised_result(credentials,db,ref,result,controls,gateway)


def supervised_post_once(draft,credentials,ref,claim,revision,guard,db,controls=None,gateway=None):
    """Only submit_supervised_order calls this, in the same claimed invocation.
    No recovery path can call this. A STOP after the final gate read cannot recall an in-flight request.
    """
    p=draft["audit"]["payload"];qty,price=supervised_payload(p);cid=p["client_order_id"]
    if not guard["lock"].locked() or (account_binding(credentials),cid) in guard["attempted"]:
        raise SupervisedBlocked("Process dispatch guard blocked; retain claim.")
    # Re-read all parent/account controls and the exact durable claim immediately before the one POST.
    h=supervised_load(credentials,db,controls,gateway);s=h["state"]
    if (h["ref"]!=ref or not supervised_parents_ok(h["parent"],h["gateway"]) or s["mode"]!="IN_FLIGHT"
        or s["revision"]!=revision or s["control_revision"]!=draft["control_revision"] or s["gateway_revision"]!=draft["gateway_revision"]
        or h["parent"]["revision"]!=draft["control_revision"] or h["gateway"]["revision"]!=draft["gateway_revision"]
        or s["active"]!=[claim] or claim["claim_revision"]!=revision or claim["status"]!="SUBMISSION_UNKNOWN"
        or not supervised_access(credentials) or not supervised_draft_current(draft,credentials)
        or not supervised_quote_valid(claim["fresh_checks"]["quote"],qty,price,datetime.now(timezone.utc))
        or not prep_current_time(utc_stamp(claim["fresh_checks"]["snapshot_started_utc"]),datetime.now(timezone.utc))):
        raise SupervisedBlocked("Claim retained; gate, account or quote changed before POST. Reconcile; do not resend.")
    guard["attempted"].add((account_binding(credentials),cid))
    # One fixed PAPER URL, one frozen payload, one HTTP attempt. No retry even on HTTP 4xx.
    url=PAPER_ORIGIN+"/v2/orders"
    try:
        req=Request(url,data=json.dumps(p,separators=(",",":")).encode(),headers={
            "APCA-API-KEY-ID":credentials[0],"APCA-API-SECRET-KEY":credentials[1],"Accept":"application/json",
            "Content-Type":"application/json"},method="POST")
        with build_opener(NoRedirect()).open(req,timeout=TIMEOUT_SEC) as response:
            if response.geturl()!=url:return "POST_RESPONSE_UNCONFIRMED"
            raw=response.read(MAX_RESPONSE_BYTES+1)
        if len(raw)>MAX_RESPONSE_BYTES:return "POST_RESPONSE_UNCONFIRMED"
        result=json.loads(raw,parse_float=Decimal)
        return "POST_RESPONSE_MATCH" if record_matches_supervised(result,p) else "POST_RESPONSE_UNCONFIRMED"
    except Exception:return "POST_RESPONSE_UNCONFIRMED"


def submit_supervised_order(draft,credentials,confirmed,db=None,controls=None,gateway=None):
    if confirmed is not True or not supervised_access(credentials) or not supervised_draft_current(draft,credentials):
        raise SupervisedBlocked("Explicit confirmation, current quote and DEV-only access required.")
    db=db if db is not None else SupervisedDB()
    guard=local_execution_guard()
    if not guard["lock"].acquire(blocking=False):raise SupervisedBlocked("Another local submission is being checked.")
    try:
        h=supervised_load(credentials,db,controls,gateway);ref=h["ref"];state=h["state"]
        if (ref!=draft["ref"] or state["mode"]!="ARMED" or state["active"] or state["revision"]!=draft["revision"]
            or not supervised_parents_ok(h["parent"],h["gateway"]) or h["parent"]["revision"]!=draft["control_revision"]
            or h["gateway"]["revision"]!=draft["gateway_revision"]):
            raise SupervisedBlocked("Gate or parent revision changed. No claim or POST.")
        if guard["uncertain"]:raise SupervisedBlocked("Local Step 8 uncertainty present. Keep manual execution disabled.")
        fresh=supervised_preflight(draft,credentials,ref)
        confirmed_audit={**draft["audit"],"confirmed":True}
        cid=confirmed_audit["payload"]["client_order_id"]
        # Atomic claim is the only path to dispatch. Uncertain claim response = never POST.
        result=db.transition(ref,"CLAIM",revision=state["revision"],control_revision=draft["control_revision"],
            gateway_revision=draft["gateway_revision"],cid=cid,draft=confirmed_audit,evidence=fresh)
        h=supervised_result(credentials,db,ref,result,controls,gateway)
        if result["code"]!="CLAIM":return h
        s=h["state"]
        if (s["revision"]!=result["revision"] or s["mode"]!="IN_FLIGHT" or len(s["active"])!=1):
            raise SupervisedBlocked("Claim not independently verified. Reload and reconcile.")
        claim=s["active"][0]
        if (claim["client_order_id"]!=cid or claim["draft"]!=confirmed_audit or claim["fresh_checks"]!=fresh
            or claim["status"]!="SUBMISSION_UNKNOWN" or claim["claim_revision"]!=result["revision"]):
            raise SupervisedBlocked("Claim evidence not verified. No POST. Reload and reconcile.")
        # Never replay a claimed request; consume the session draft even on failure.
        post_status=supervised_post_once(draft,credentials,ref,claim,result["revision"],guard,db,controls,gateway)
        # Always use exact broker GET for durable status, even after a matching POST response.
        # Failure leaves the durable claim unresolved; no automatic additional POST.
        try:
            observed=supervised_observe(credentials,db,controls,gateway)
            observed["post_status"]=post_status
            return observed
        except Exception:
            h["post_status"]=post_status
            h["detail"]="Broker reconciliation not confirmed. Refresh and check exact client ID; never resend."
            return h
    finally:guard["lock"].release()


SUP21_MESSAGES={
 "ARM":"One-shot supervised PAPER gate armed for five minutes. This does not send an order.",
 "STOP":"Supervised gate stopped. Unresolved orders retained; no cancellation.",
 "ALREADY_STOPPED":"Supervised gate already stopped.",
 "OBSERVE_FOUND":"Exact paper broker order matched and observed in Supabase. Read broker status and filled quantity below.",
 "OBSERVE_ABSENT":"BLOCK · exact client ID not found. A 404 after a possible POST cannot prove no order; claim remains unresolved.",
 "OBSERVE_UNAVAILABLE":"BLOCK · broker status unavailable. Claim remains unresolved; do not resend.",
 "OBSERVE_MISMATCH":"BLOCK · broker evidence mismatched. Claim remains unresolved; do not resend.",
 "DUPLICATE_SLOT":"BLOCK · this UTC day's supervised paper slot is permanently consumed.",
 "UNRESOLVED":"BLOCK · earlier supervised order is unresolved.",
 "PARENT_BLOCK":"BLOCK · Steps 17/20 must be stopped and clear; successful completed Step 20 rehearsal required.",
 "STALE_REVISION":"BLOCK · state changed. Reload without resending.",
 "NOT_ARMED":"BLOCK · gate expired or parent revision changed. STOP and re-arm if no slot was claimed.",
 "NOT_STOPPED":"BLOCK · stop the gate before arming again.",
 "INVALID_CLAIM":"BLOCK · server rejected draft, quote, checks or expiry. No claim or POST.",
 "CONTROLS_MISSING":"BLOCK · persistent Step 17/20 account controls not initialized.",
 "NO_UNRESOLVED":"No unresolved order; reload history.",
 "INVALID_REQUEST":"BLOCK · invalid request."
}


def show_supervised_execution(credentials):
    with st.expander("Step 21 · Supervised paper execution (MANUAL TEST ONLY)",expanded=False):
        st.caption("Separate manually confirmed ETH/USD BUY limit IOC test, at most $10 before fees. No strategy signal, ownership, sell, retry, cancellation or live money. Step 17 and Step 20 stay STOPPED.")
        enabled=supervised_access(credentials)
        if enabled:st.warning("DEV PAPER test route available. Step 8 manual flag must remain OFF in both apps; use one operator and no outside paper orders during this test.")
        else:st.info("Submission disabled. Read, STOP and broker reconciliation remain available. DEV-only supervised flag required; Step 8 manual execution must be OFF.")
        h=st.session_state.get(SUP21_STATE)
        if not isinstance(h,dict) or h.get("binding")!=account_binding(credentials):
            h=None;st.session_state.pop(SUP21_STATE,None)
        if st.button("Load / refresh supervised controls",use_container_width=True,key="sup21_load"):
            st.session_state.pop(SUP21_DRAFT,None)
            try:h=supervised_load(credentials);st.session_state[SUP21_STATE]=h
            except Exception:h=None;st.session_state.pop(SUP21_STATE,None);st.error("Supervised state unavailable. Verify Step 21 SQL and account access.")
        if st.button("STOP supervised paper execution",type="primary",use_container_width=True,key="sup21_stop"):
            st.session_state.pop(SUP21_DRAFT,None)
            try:h=supervised_arm_or_stop(credentials,"STOP");st.session_state[SUP21_STATE]=h
            except Exception:h=None;st.session_state.pop(SUP21_STATE,None);st.error("STOP result unconfirmed. Reload controls; no new submission.")
        if h is None:
            st.info("Load persistent controls first. No broker POST on page load.")
            return
        s=h["state"]
        if st.button("Arm ONE supervised PAPER test",use_container_width=True,key="sup21_arm",
                     disabled=not enabled or s["mode"]!="STOPPED" or bool(s["active"])):
            st.session_state.pop(SUP21_DRAFT,None)
            try:h=supervised_arm_or_stop(credentials,"ARM");st.session_state[SUP21_STATE]=h
            except (SupervisedBlocked,PaperReadError) as exc:st.warning(str(exc))
            except Exception:st.session_state.pop(SUP21_STATE,None);st.error("Arm result unconfirmed. Reload controls.");return
        s=h["state"]
        if s["active"] and st.button("Reconcile exact PAPER order (GET only)",use_container_width=True,key="sup21_reconcile"):
            st.session_state.pop(SUP21_DRAFT,None)
            try:h=supervised_observe(credentials);st.session_state[SUP21_STATE]=h
            except (SupervisedBlocked,PaperReadError) as exc:st.warning(str(exc))
            except Exception:st.session_state.pop(SUP21_STATE,None);st.error("Reconciliation unconfirmed. Reload; do not resend.");return
        s=h["state"]
        budget=st.number_input("ETH/USD test budget before fees (USD)",min_value=1.0,max_value=10.0,value=10.0,step=1.0,key="sup21_budget")
        if st.button("Prepare fresh supervised PAPER limit preview (no order yet)",use_container_width=True,key="sup21_prepare",
                     disabled=not enabled or s["mode"]!="ARMED" or bool(s["active"])):
            st.session_state.pop(SUP21_DRAFT,None)
            try:
                d=supervised_make_draft(credentials,Decimal(str(budget)))
                st.session_state[SUP21_DRAFT]=d
            except (SupervisedBlocked,PaperReadError) as exc:st.warning(str(exc))
            except Exception:st.error("Preview unavailable. No order sent.")
        d=st.session_state.get(SUP21_DRAFT)
        if (enabled and supervised_draft_current(d,credentials) and s["mode"]=="ARMED" and d["revision"]==s["revision"]
            and decimal_number(d["audit"]["budget"])==decimal_number(budget)):
            p=d["audit"]["payload"];qty,price=supervised_payload(p)
            st.success("PREVIEW PASS · only the explicitly confirmed Step 21 button can submit a paper order.")
            analytics_table([{"Client order ID":p["client_order_id"],"Symbol":p["symbol"],"Side":"BUY","Order":"LIMIT / IOC",
                "Limit price":p["limit_price"],"Quantity":p["qty"],"Maximum value":dec_money(qty*price),"Expires UTC":d["audit"]["expires_utc"]}])
            st.caption("The price is frozen. IOC can fill fully, fill partly, or cancel the rest; not a fill guarantee. Any resulting position is unassigned.")
            checked=st.checkbox("I confirm ONE actual Alpaca PAPER order for this exact price and quantity (simulated funds only).",key="sup21_confirm_"+d["nonce"])
            if st.button("Submit confirmed PAPER order ONCE",type="primary",use_container_width=True,key="sup21_submit",disabled=not checked):
                st.session_state.pop(SUP21_DRAFT,None)
                try:
                    with st.spinner("Fresh checks → durable claim → one PAPER POST → exact broker GET…"):
                        h=submit_supervised_order(d,credentials,checked)
                    st.session_state[SUP21_STATE]=h
                except (SupervisedBlocked,PaperReadError) as exc:
                    st.session_state.pop(SUP21_STATE,None);st.warning(str(exc));st.info("Reload controls; reconcile any retained claim before proceeding.");return
                except Exception:
                    st.session_state.pop(SUP21_STATE,None);st.error("Result unconfirmed. Reload and reconcile. Never resend the order.");return
        elif d is not None:
            st.session_state.pop(SUP21_DRAFT,None);st.warning("Preview expired or changed; prepare again if no claim exists.")
        s=h["state"];code=h.get("result")
        if code:
            msg=SUP21_MESSAGES.get(code,"Submission claim recorded; check exact broker outcome.")
            if code in ("ARM","STOP","ALREADY_STOPPED","OBSERVE_FOUND"):st.success(msg)
            else:st.warning(msg)
        if h.get("post_status"):st.caption("Last POST response: "+h["post_status"]+" · only matching GET evidence confirms broker state.")
        if h.get("detail"):st.warning(h["detail"])
        a,b,c,e=st.columns(4)
        card(a,"Supervised gate",s["mode"],GREEN if s["mode"]=="ARMED" else AMBER if s["mode"]=="IN_FLIGHT" else RED,"One-shot paper test")
        card(b,"Unresolved orders",str(len(s["active"])),AMBER if s["active"] else GRAY,"Retained after errors")
        card(c,"Control revision",str(s["revision"]),BLUE,"Persistent account scope")
        card(e,"Supervised route","TEST ENABLED" if enabled else "DISABLED",AMBER if enabled else GRAY,"Manual confirmation only")
        st.caption(f"Step 17: {h['parent']['mode']} · revision {h['parent']['revision']} | Step 20: {h['gateway']['mode']} · revision {h['gateway']['revision']}. Cached display; claim revalidates.")
        def display(r):
            rec=r.get("broker_record") or {};p=r.get("payload") or r["draft"]["payload"]
            return {"Client order ID":r["client_order_id"],"State":r["status"],"Limit":p["limit_price"],"Requested qty":p["qty"],
                "Broker status":rec.get("status"),"Filled qty":rec.get("filled_qty"),"Avg fill":rec.get("filled_avg_price"),
                "Last GET":r.get("last_probe"),"Claimed UTC":r["claimed_at"]}
        if s["active"]:
            st.error("Unresolved order: no additional Step 21 POST allowed. A 404 is not clearance. Inspect Alpaca PAPER and use exact GET reconciliation.")
            analytics_table([display(x) for x in s["active"]])
            if st.checkbox("Show durable claim and fresh risk evidence",key="sup21_evidence_"+s["active"][0]["client_order_id"]):
                st.json({k:s["active"][0][k] for k in ("draft","fresh_checks","broker_record")})
        st.markdown("**Supervised paper order history (latest 50)**")
        if s["recent"]:analytics_table([display(x) for x in s["recent"]])
        else:st.info("No supervised paper order claims.")
        st.markdown("**Supervised event history (latest 50)**")
        if s["events"]:analytics_table([{"Revision":x["revision"],"Action":x["action"],"Client order ID":x["client_order_id"],"UTC":x["recorded_at"]} for x in s["events"]])
        st.caption("STOP blocks new claims but cannot recall a network request already authorized/in flight. No automatic retry, cancel or liquidation. Step 8 and outside broker clients do not share this database lock. A missing order after a possible POST is deliberately not releasable in this version. Paper fills are not live-market execution evidence.")



# Step 22: terminal broker execution and fee evidence; no ownership mutation or order transport.
FILL_AUDIT_STATE="_alpaca_fill_ownership_audit"
FILL_AUDIT_MAX=500
FILL_AUDIT_SOURCE_MAX=50
FILL_ORDER_KEYS={"order_id","client_order_id","provenance","symbol","side","type","time_in_force","status","qty","filled_qty",
                 "filled_avg_price","limit_price","submitted_at","filled_at"}
FILL_EVENT_KEYS={"activity_id","order_id","symbol","side","qty","price","type","transaction_utc"}
FILL_FEE_KEYS={"activity_id","activity_type","date","symbol","status","qty","net_amount","price"}
FILL_PROVENANCE=("MANUAL_STEP8","SUPERVISED_TEST")


class FillAuditBlocked(ValueError):
    """Safe operator message; no broker order mutation."""


def fill_audit_flags_off():
    for key in ("ALPACA_PAPER_MANUAL_EXECUTION", "ALPACA_PAPER_SUPERVISED_EXECUTION"):
        value=os.environ.get(key)
        if value is None:
            try:value=st.secrets.get(key)
            except Exception:value=None
        if value!="OFF":return False
    return True


def fill_audit_num(v,positive=False,optional=False):
    if v is None and optional:return None
    d=decimal_number(v)
    if d is None or (positive and d<=0):raise ValueError("Invalid execution/fee decimal")
    out=dec_text(d)
    if abs(d)>Decimal("1000000000000") or not re.fullmatch(r"-?[0-9]{1,13}(\.[0-9]{1,12})?",out):raise ValueError("Execution/fee decimal exceeds audit bounds")
    return out


def fill_audit_order(raw,source,now):
    """Normalize actual terminal order GET; source is immutable Step 16 or 21 evidence."""
    if not isinstance(raw,dict) or not isinstance(source,dict):raise ValueError("Missing broker order")
    oid=journal_uuid(raw.get("id"));cid=raw.get("client_order_id")
    symbol=activity_symbol(raw.get("symbol"));side=raw.get("side");status=raw.get("status")
    qty,filled,limit=(decimal_number(raw.get(k)) for k in ("qty","filled_qty","limit_price"))
    average=decimal_number(raw.get("filled_avg_price"))
    submitted=utc_stamp(raw.get("submitted_at"));filled_at=utc_stamp(raw.get("filled_at"))
    if (symbol not in PREVIEW_ASSETS or side not in ("buy","sell") or status not in SUP21_TERMINAL
        or raw.get("type")!="limit" or qty is None or qty<=0 or filled is None or not 0<=filled<=qty
        or limit is None or limit<=0 or submitted is None or submitted>now or
        (raw.get("filled_at") is not None and filled_at is None)
        or (filled_at is not None and not submitted<=filled_at<=now)
        or (status=="filled" and (qty!=filled or filled_at is None))
        or (filled>0 and (average is None or average<=0))
        or (filled==0 and raw.get("filled_avg_price") is not None and average!=0)):
        raise ValueError("Terminal broker order facts invalid")
    prov=source["provenance"]
    if prov=="MANUAL_STEP8":
        j=source["record"]
        if (not valid_client_id(cid) or status!="filled" or oid!=j["order_id"] or cid!=j["client_order_id"]
            or symbol!=j["symbol"] or side!=j["side"] or filled!=decimal_number(j["filled_qty"])
            or average!=decimal_number(j["filled_avg_price"]) or submitted!=utc_stamp(j["submitted_at"])
            or filled_at!=utc_stamp(j["filled_at"]) or raw.get("time_in_force")!=("gtc" if "/" in symbol else "day")):
            raise ValueError("Step 16 source differs from exact broker order")
    elif prov=="SUPERVISED_TEST":
        j=source["record"];r=j["broker_record"]
        if j["status"]!="TERMINAL" or oid!=r["order_id"] or cid!=j["client_order_id"] or not valid_supervised_id(cid):
            raise ValueError("Step 21 source not terminal or identity mismatch")
        matched=supervised_order_record(raw,j["payload"],utc_stamp(j["claimed_at"]),now)
        # Only observed time is new; original terminal order evidence must match.
        if {k:v for k,v in matched.items() if k!="observed_at"}!={k:v for k,v in r.items() if k!="observed_at"}:
            raise ValueError("Step 21 terminal facts changed")
    else:raise ValueError("Unsupported provenance")
    return dict(order_id=oid,client_order_id=cid,provenance=prov,symbol=symbol,side=side,type="limit",
        time_in_force=raw["time_in_force"],status=status,qty=fill_audit_num(qty,True),filled_qty=fill_audit_num(filled),
        filled_avg_price=fill_audit_num(average,True) if filled else None,limit_price=fill_audit_num(limit,True),
        submitted_at=submitted.isoformat(),filled_at=filled_at.isoformat() if filled_at else None)


def fill_audit_exact_get(credentials,oid,*,monitor=False):
    """GET only; canonical UUID path, fixed paper origin, no arbitrary URL."""
    if not (monitor25_read_access(credentials) if monitor else journal_access(credentials)):raise FillAuditBlocked("Desk access expired.")
    oid=journal_uuid(oid);url=PAPER_ORIGIN+"/v2/orders/"+oid
    try:
        req=Request(url,headers={"APCA-API-KEY-ID":credentials[0],"APCA-API-SECRET-KEY":credentials[1],
            "Accept":"application/json"},method="GET")
        with build_opener(NoRedirect()).open(req,timeout=TIMEOUT_SEC) as response:
            if response.geturl()!=url:raise ValueError("Unexpected order URL")
            raw=response.read(MAX_RESPONSE_BYTES+1)
        if len(raw)>MAX_RESPONSE_BYTES:raise ValueError("Order response exceeds size bound")
        value=json.loads(raw,parse_float=Decimal)
        if not isinstance(value,dict) or journal_uuid(value.get("id"))!=oid:raise ValueError("Order identity mismatch")
        return value
    except HTTPError as exc:raise PaperReadError(f"Exact paper order GET failed (HTTP {exc.code}).") from None
    except Exception:raise PaperReadError("Exact paper order GET unavailable or inconsistent.") from None


def fill_audit_event(row,now):
    if not isinstance(row,dict) or row.get("activity_type")!="FILL" or not valid_activity_token(row.get("id")):
        raise ValueError("Invalid fill activity ID/type")
    symbol=activity_symbol(row.get("symbol"));when=utc_stamp(row.get("transaction_time"))
    if (symbol not in PREVIEW_ASSETS or row.get("side") not in ("buy","sell") or row.get("type") not in ("fill","partial_fill")
        or when is None or when>now or when.year<2000):raise ValueError("Invalid fill activity facts")
    return dict(activity_id=row["id"],order_id=journal_uuid(row.get("order_id")),symbol=symbol,side=row["side"],
        qty=fill_audit_num(row.get("qty"),positive=True),price=fill_audit_num(row.get("price"),positive=True),
        type=row["type"],transaction_utc=when.isoformat())


def fill_audit_fee(row,now):
    if not isinstance(row,dict) or row.get("activity_type") not in ("FEE","CFEE") or not valid_activity_token(row.get("id")):
        raise ValueError("Invalid fee activity")
    if not isinstance(row.get("status"),str) or row["status"].lower()!="executed":raise ValueError("Fee not confirmed posted")
    day=date.fromisoformat(row["date"])
    if not date(2000,1,1)<=day<=now.date():raise ValueError("Invalid fee posting date")
    # Unknown symbol stays unallocated; don't infer a trade/order from date or amount.
    raw=row.get("symbol")
    if raw is not None and (not isinstance(raw,str) or len(raw)>32):raise ValueError("Invalid fee symbol")
    qty,cash,price=(fill_audit_num(row.get(k),optional=True) for k in ("qty","net_amount","price"))
    if (qty is None and cash is None) or (price is not None and Decimal(price)<0):raise ValueError("Missing/invalid fee amount")
    return dict(activity_id=row["id"],activity_type=row["activity_type"],date=day.isoformat(),
        symbol=activity_symbol(raw) or raw,status="executed",qty=qty,net_amount=cash,price=price)


def fill_audit_bundle(order,events):
    """Exact quantity reconciliation. Average price may be broker-rounded; tolerance is
    at most one cent per unit and at most 0.001% of reported average. No inferred fills.
    """
    if not isinstance(order,dict) or set(order)!=FILL_ORDER_KEYS or not isinstance(events,list):raise ValueError("Invalid bundle")
    qty,filled,price=map(Decimal,(order["qty"],order["filled_qty"],order["limit_price"]))
    submitted=utc_stamp(order["submitted_at"]);terminal_fill=utc_stamp(order["filled_at"])
    if len(events)>FILL_AUDIT_MAX or len({f["activity_id"] for f in events})!=len(events):raise ValueError("Duplicate fill ID")
    with localcontext() as ctx:
        ctx.prec=60
        total=value=Decimal(0)
        for f in events:
            if set(f)!=FILL_EVENT_KEYS or f["order_id"]!=order["order_id"] or f["symbol"]!=order["symbol"] or f["side"]!=order["side"]:
                raise ValueError("Execution identity differs from order")
            q,p=Decimal(f["qty"]),Decimal(f["price"]);when=utc_stamp(f["transaction_utc"])
            if (q<=0 or p<=0 or when is None or submitted is None or when<submitted
                or (terminal_fill is not None and when>terminal_fill+timedelta(seconds=2))
                or (order["side"]=="buy" and p>price) or (order["side"]=="sell" and p<price)):
                raise ValueError("Execution timestamp or limit price conflicts")
            total+=q;value+=q*p
        if total!=filled:raise ValueError("Individual fill quantities do not equal terminal broker filled quantity")
        if total:
            avg=Decimal(order["filled_avg_price"])
            if abs(value/total-avg)>min(Decimal("0.01"),avg*Decimal("0.00001")):
                raise ValueError("Weighted fill price differs from terminal broker average")
        elif order["filled_avg_price"] is not None:raise ValueError("Zero-fill order has unexpected average")
        if not 0<=filled<=qty:raise ValueError("Invalid total fill amount")
    return dict(order=order,fills=sorted(events,key=lambda f:f["activity_id"]))


def fill_audit_validate_saved(raw,ref):
    if (not isinstance(raw,dict) or raw.get("account_ref")!=ref or not JOURNAL_REF.fullmatch(ref)
        or set(raw)!={"account_ref","server_now","orders","fills","fees"} or utc_stamp(raw["server_now"]) is None):
        raise ValueError("Invalid fill audit account response")
    if any(not isinstance(raw[k],list) or len(raw[k])>FILL_AUDIT_MAX for k in ("orders","fills","fees")):
        raise ValueError("Fill audit complete-read bound exceeded (500 per table); no capture")
    now=utc_stamp(raw["server_now"])
    orders={};groups={};fees={};captured={}
    seen=set()
    for row in raw["orders"]:
        o=row["order"];oid=journal_uuid(o["order_id"]);t=utc_stamp(row["captured_at"])
        if (set(o)!=FILL_ORDER_KEYS or oid in orders or t is None or t>now or o["provenance"] not in FILL_PROVENANCE
            or o["symbol"] not in PREVIEW_ASSETS or o["type"]!="limit" or o["side"] not in ("buy","sell")
            or o["status"] not in SUP21_TERMINAL or utc_stamp(o["submitted_at"]) is None
            or (o["provenance"]=="MANUAL_STEP8" and not valid_client_id(o["client_order_id"]))
            or (o["provenance"]=="SUPERVISED_TEST" and not valid_supervised_id(o["client_order_id"]))):
            raise ValueError("Invalid stored audit order")
        for k in ("qty","limit_price","filled_qty"):
            if fill_audit_num(o[k],positive=k!="filled_qty")!=o[k]:raise ValueError("Noncanonical order decimal")
        if o["filled_avg_price"] is not None and fill_audit_num(o["filled_avg_price"],positive=True)!=o["filled_avg_price"]:
            raise ValueError("Noncanonical average")
        orders[oid]=o;groups[oid]=[];captured[oid]=row["captured_at"]
    if len({o["client_order_id"] for o in orders.values()})!=len(orders):raise ValueError("Duplicate order client ID")
    for f in raw["fills"]:
        if set(f)!=FILL_EVENT_KEYS or f["activity_id"] in seen or f["order_id"] not in orders:raise ValueError("Invalid stored execution identity")
        normalized=fill_audit_event(dict(activity_type="FILL",id=f["activity_id"],order_id=f["order_id"],symbol=f["symbol"],
            side=f["side"],qty=f["qty"],price=f["price"],type=f["type"],transaction_time=f["transaction_utc"]),now)
        if normalized!=f:raise ValueError("Noncanonical stored execution")
        groups[f["order_id"]].append(f);seen.add(f["activity_id"])
    for row in raw["fees"]:
        f=row["fee"];t=utc_stamp(row["captured_at"])
        if set(f)!=FILL_FEE_KEYS or f["activity_id"] in seen or t is None or t>now:raise ValueError("Invalid fee identity")
        if fill_audit_fee({**f,"id":f["activity_id"]},now)!=f:raise ValueError("Noncanonical stored fee")
        fees[f["activity_id"]]=f;seen.add(f["activity_id"])
    return dict(bundles={oid:fill_audit_bundle(o,groups[oid]) for oid,o in orders.items()},fees=fees,captured=captured)


class FillAuditDB:
    def __init__(self):
        from strategy_shadow_core import Ledger
        cfg=Ledger(journal_secret("SUPABASE_URL"),journal_secret("STRATEGY_SHADOW_SUPABASE_KEY") or journal_secret("SUPABASE_KEY"))
        self.base=cfg.base+"rpc/";self.headers=cfg.headers

    def _rpc(self,name,body):
        if name not in ("strategy_fill_read","strategy_fill_capture"):raise ValueError("Unknown fill audit RPC")
        try:
            url=self.base+name
            req=Request(url,headers=self.headers,method="POST",data=json.dumps(body,allow_nan=False,separators=(",",":")).encode())
            with build_opener(NoRedirect()).open(req,timeout=15) as response:
                if response.geturl()!=url:raise ValueError("Unexpected database response URL")
                raw=response.read(MAX_RESPONSE_BYTES+1)
            if len(raw)>MAX_RESPONSE_BYTES:raise ValueError("Oversized audit response")
            value=json.loads(raw)
            if not isinstance(value,dict):raise ValueError("Invalid audit database response")
            return value
        except Exception:raise RuntimeError("Fill audit database result unavailable or unconfirmed. Reload; don't assume capture.") from None

    def read(self,ref):
        if not JOURNAL_REF.fullmatch(ref):raise ValueError("Invalid audit account")
        return fill_audit_validate_saved(self._rpc("strategy_fill_read",{"p_account_ref":ref}),ref)

    def capture(self,ref,bundles,fees,read_at):
        if not JOURNAL_REF.fullmatch(ref) or len(bundles)>FILL_AUDIT_SOURCE_MAX or len(fees)>FILL_AUDIT_MAX:raise ValueError("Invalid capture scope")
        for b in bundles:
            if fill_audit_bundle(b["order"],b["fills"])!=b:raise ValueError("Invalid confirmation evidence")
        result=self._rpc("strategy_fill_capture",dict(p_account_ref=ref,p_orders=bundles,p_fees=fees,p_read_utc=read_at.isoformat()))
        if result.get("code") not in ("RECORDED","BLOCKED_CONTROLS","EXPIRED"):raise RuntimeError("Unknown capture outcome.")
        if result["code"]=="RECORDED" and any(type(result.get(k)) is not int or result[k]<0 for k in ("new_orders","new_fills","new_fees")):
            raise RuntimeError("Unconfirmed capture counts.")
        return result


def fill_audit_sources(ref,manual=None,supervised=None):
    """Only exact positive provenance from existing journals. No prefix-only classification."""
    rows=(manual if manual is not None else OrderJournal()).read(ref)
    s=(supervised if supervised is not None else SupervisedDB()).read(ref)
    sources=[];pending=[]
    for r in rows:sources.append(dict(provenance="MANUAL_STEP8",oid=r["order_id"],record=r))
    for r in s["recent"]:
        if r["status"]=="TERMINAL":
            sources.append(dict(provenance="SUPERVISED_TEST",oid=r["broker_record"]["order_id"],record=r))
        else:pending.append(dict(client_order_id=r["client_order_id"],status=r["status"],source="SUPERVISED_TEST"))
    if len(sources)>FILL_AUDIT_SOURCE_MAX or len({x["oid"] for x in sources})!=len(sources):
        raise FillAuditBlocked("Source order count exceeds this version's 50-order exact-read bound, or duplicates exist.")
    return sources,pending,s


def fill_audit_load(credentials,db=None,manual=None,supervised=None,controls=None,gateway=None,*,monitor=False):
    access=monitor25_read_access if monitor else journal_access
    if not access(credentials):raise FillAuditBlocked("Unlock the desk first.")
    started=datetime.now(timezone.utc);ref=read_paper("journal_identity",*credentials)
    db=db if db is not None else FillAuditDB()
    saved=db.read(ref)
    sources,pending,s=fill_audit_sources(ref,manual,supervised)
    c,g=supervised_parents(ref,controls,gateway)
    orders={};issues=[];conflicts=[]
    for src in sources:
        try:
            raw=fill_audit_exact_get(credentials,src["oid"],monitor=True) if monitor else fill_audit_exact_get(credentials,src["oid"])
            order=fill_audit_order(raw,src,datetime.now(timezone.utc))
            orders[order["order_id"]]=order
        except (PaperReadError,ValueError,TypeError,KeyError) as exc:
            # An existing immutable record must never be silently replaced by changed evidence.
            issues.append({"Client order ID":src["record"]["client_order_id"],"Check":"Unavailable / mismatch","Details":str(exc) if isinstance(exc,(PaperReadError,ValueError)) else "Invalid source data"})
            if src["oid"] in saved["bundles"]:conflicts.append("Prior order could not be independently reverified.")
    activities,complete,issue=get_activity_history(credentials)
    positions=read_paper("positions",*credentials);open_orders=read_paper("open_orders",*credentials)
    if read_paper("journal_identity",*credentials)!=ref or not access(credentials):raise FillAuditBlocked("Paper account or access changed.")
    finished=datetime.now(timezone.utc)
    if not risk_snapshot_fresh(started,finished,finished):raise FillAuditBlocked("Audit reads exceeded five minutes; try again.")
    groups={};all_events={};fee_rows={};invalid_fills=0;invalid_fees=0
    for row in activities:
        if row.get("activity_type")=="FILL":
            try:
                f=fill_audit_event(row,finished)
                if f["activity_id"] in all_events:raise ValueError("Duplicate execution")
                all_events[f["activity_id"]]=f;groups.setdefault(f["order_id"],[]).append(f)
            except (ValueError,TypeError,KeyError):invalid_fills+=1
        elif row.get("activity_type") in ("FEE","CFEE"):
            try:
                f=fill_audit_fee(row,finished)
                if f["activity_id"] in fee_rows:raise ValueError("Duplicate fee")
                fee_rows[f["activity_id"]]=f
            except (ValueError,TypeError,KeyError):invalid_fees+=1
    bundles={}
    for oid,o in orders.items():
        try:bundles[oid]=fill_audit_bundle(o,groups.get(oid,[]))
        except (ValueError,TypeError,KeyError) as exc:
            issues.append({"Client order ID":o["client_order_id"],"Check":"WAIT / mismatch","Details":str(exc)})
            if oid in saved["bundles"]:conflicts.append("Prior terminal fill evidence no longer reconciles.")
    # Exact prior evidence must match any current verification; never replace stored facts.
    for oid,b in bundles.items():
        if oid in saved["bundles"] and saved["bundles"][oid]!=b:conflicts.append("Stored order/execution evidence conflict.")
    for fid,f in fee_rows.items():
        if fid in saved["fees"] and saved["fees"][fid]!=f:conflicts.append("Stored fee activity conflict.")
    for oid in saved["bundles"]:
        if oid not in bundles:conflicts.append("Previously saved terminal order outside verified source/scan or unmatched.")
    if complete and any(fid not in fee_rows for fid in saved["fees"]):conflicts.append("Previously saved fee missing or changed.")
    saved_fill_ids={f["activity_id"] for b in saved["bundles"].values() for f in b["fills"]}
    if set(all_events)&set(saved["fees"]) or set(fee_rows)&saved_fill_ids or set(all_events)&set(fee_rows):
        conflicts.append("Activity ID used in conflicting evidence type.")
    if issue:issues.append({"Client order ID":"—","Check":"Activity scan incomplete","Details":issue})
    for p in pending:issues.append({"Client order ID":p["client_order_id"],"Check":p["status"],"Details":"Open/unknown order is not terminal; reconcile Step 21 first."})
    capture_ok=(complete and not invalid_fills and not conflicts and fill_audit_flags_off() and
        supervised_parents_ok(c,g) and s["mode"]=="STOPPED" and not s["active"] and isinstance(open_orders,list) and not open_orders)
    new_orders=[b for oid,b in sorted(bundles.items()) if oid not in saved["bundles"]]
    new_fees=[f for fid,f in sorted(fee_rows.items()) if fid not in saved["fees"]]
    return dict(binding=account_binding(credentials),ref=ref,started=started,finished=finished,saved=saved,bundles=bundles,
        activities=activities,complete=complete,all_events=all_events,fee_rows=fee_rows,positions=positions,open_orders=open_orders,
        new_orders=new_orders,new_fees=new_fees,capture_ok=capture_ok,conflicts=sorted(set(conflicts)),issues=issues,
        invalid_fills=invalid_fills,invalid_fees=invalid_fees,parent=c,gateway=g,supervised=s,source_count=len(sources))


def fill_audit_confirm(preview,credentials,confirmed,db=None,manual=None,supervised=None,controls=None,gateway=None):
    if (confirmed is not True or not isinstance(preview,dict) or preview.get("binding")!=account_binding(credentials)
        or not preview.get("capture_ok") or not risk_snapshot_fresh(preview.get("started"),preview.get("finished"),datetime.now(timezone.utc))
        or not journal_access(credentials)):
        raise FillAuditBlocked("Load a fresh, eligible audit and confirm its specific new evidence.")
    db=db if db is not None else FillAuditDB()
    approved_orders=preview["new_orders"];approved_fees=preview["new_fees"]
    if not approved_orders and not approved_fees:raise FillAuditBlocked("No new evidence to capture.")
    # Re-read exact orders and complete activities, positions, pending orders, controls.
    # No approval widening if new evidence arrived meanwhile.
    fresh=fill_audit_load(credentials,db,manual,supervised,controls,gateway)
    if (fresh["ref"]!=preview["ref"] or not fresh["capture_ok"]
        or any(fresh["bundles"].get(b["order"]["order_id"])!=b for b in approved_orders)
        or any(fresh["fee_rows"].get(f["activity_id"])!=f for f in approved_fees)):
        raise FillAuditBlocked("Fresh evidence or controls changed; no insert. Load and review again.")
    if not journal_access(credentials) or not fill_audit_flags_off() or not prep_current_time(fresh["finished"],datetime.now(timezone.utc),timedelta(seconds=120)):
        raise FillAuditBlocked("Read or access expired; no insert.")
    result=db.capture(fresh["ref"],approved_orders,approved_fees,fresh["finished"])
    if result["code"]!="RECORDED":raise FillAuditBlocked("Database blocked capture: "+result["code"]+". No broker action.")
    saved=db.read(fresh["ref"])
    if (any(saved["bundles"].get(b["order"]["order_id"])!=b for b in approved_orders)
        or any(saved["fees"].get(f["activity_id"])!=f for f in approved_fees)
        or read_paper("journal_identity",*credentials)!=fresh["ref"] or not journal_access(credentials)):
        raise RuntimeError("Capture not independently verified; refresh audit.")
    fresh["saved"]=saved;fresh["verified"]=result
    fresh["new_orders"]=[b for b in fresh["new_orders"] if b["order"]["order_id"] not in saved["bundles"]]
    fresh["new_fees"]=[f for f in fresh["new_fees"] if f["activity_id"] not in saved["fees"]]
    return fresh


def fill_audit_report(data):
    """Conservative provenance diagnostics. No strategy-owned lots, no net P/L assignment.
    Gross realized FIFO by source only for a fully matched, isolated symbol.
    """
    with localcontext() as ctx:
        ctx.prec=60
        saved=data["saved"];bundles=saved["bundles"]
        # Use only freshly reverified stored order bundles for source summaries.
        verified={oid:b for oid,b in bundles.items() if data["bundles"].get(oid)==b}
        proven={f["activity_id"]:(b["order"]["provenance"],f) for b in verified.values() for f in b["fills"]}
        fills,invalid=fill_records(data["activities"])
        fee_rows,fee_qty=fee_activity_rows(data["activities"])
        sells,gross_qty,unmatched,ambiguous=gross_fifo(fills)
        rec,matched=reconcile_quantities(gross_qty,fee_qty,data["positions"])
        unknown=sorted({r["activity_type"] for r in data["activities"] if r["activity_type"] not in KNOWN_CASH_ONLY|{"FILL"}})
        source_by_symbol={};unlinked={}
        for f in fills:
            symbol=f["symbol"];hit=proven.get(f["id"])
            if hit is None or data["all_events"].get(f["id"])!=hit[1]:
                unlinked[symbol]=unlinked.get(symbol,0)+1
            else:source_by_symbol.setdefault(symbol,set()).add(hit[0])
        reconciliation={r["Asset"]:r for r in (rec or [])}
        trustworthy=(data["complete"] and not invalid and not data["invalid_fills"] and not data["invalid_fees"] and
            not unmatched and not ambiguous and not unknown and not data["conflicts"] and rec is not None
            and isinstance(data["open_orders"],list) and not data["open_orders"])
        isolated={sym:next(iter(provs)) for sym,provs in source_by_symbol.items()
            if trustworthy and len(provs)==1 and not unlinked.get(sym) and reconciliation.get(sym,{}).get("Check")=="Matched"}
        summaries=[]
        for prov,label in (("MACRO","Macro BTC"),("SWING","Swing"),("MANUAL_STEP8","Manual Step 8"),("SUPERVISED_TEST","Supervised test")):
            bs=[b for b in verified.values() if b["order"]["provenance"]==prov]
            fs=[f for b in bs for f in b["fills"]]
            buy=sum((Decimal(f["qty"])*Decimal(f["price"]) for f in fs if f["side"]=="buy"),Decimal(0))
            sell=sum((Decimal(f["qty"])*Decimal(f["price"]) for f in fs if f["side"]=="sell"),Decimal(0))
            traded={f["symbol"] for f in fs}
            reportable=bool(traded) and all(isolated.get(sym)==prov for sym in traded)
            real=[r["gross_pl"] for r in sells if r["symbol"] in traded]
            realized=sum(real,Decimal(0)) if reportable and real and all(v is not None for v in real) else None
            summaries.append({"Provenance":label,"Verified terminal orders":len(bs),"Execution fills":len(fs),
                "Gross buy value":dec_money(buy),"Gross sell value":dec_money(sell),
                "Gross realized FIFO (before fees)":dec_money(realized),"Net realized / owned unrealized":"Not established",
                "Owned qty":"Not assigned"})
        ownership=[]
        held={activity_symbol(p.get("symbol")):p for p in data["positions"]} if isinstance(data["positions"],list) else {}
        all_syms=sorted(set(held)-{None}|set(reconciliation)|set(source_by_symbol))
        for symbol in all_syms:
            row=reconciliation.get(symbol);pos=held.get(symbol,{})
            qty=decimal_number(pos.get("qty",0))
            sources=", ".join(sorted(source_by_symbol.get(symbol,set()))) or "None verified"
            ownership.append({"Asset":symbol,"Verified execution provenance":sources,"Unlinked fill count":unlinked.get(symbol,0),
                "Gross fill qty":dec_text(row["Gross fill qty"]) if row else "—",
                "Posted coin fee qty":dec_text(row["Posted coin fee qty"]) if row else "—",
                "Expected net qty":dec_text(row["Expected qty after posted fees"]) if row else "—",
                "Broker net qty":dec_text(qty),"Difference":dec_text(row["Difference"]) if row else "—",
                "Quantity check":row["Check"] if row else "Unverified",
                "Broker unrealized P/L (asset)":money(decimal_number(pos.get("unrealized_pl")),signed=True),
                "Position owner":"UNASSIGNED" if qty is not None and qty>0 else "No open holding / unassigned",
                "Strategy sell-eligible qty":"0"})
        return dict(summaries=summaries,ownership=ownership,matched=matched and trustworthy,unknown=unknown,
            unlinked=sum(unlinked.values()),verified=verified,fee_rows=fee_rows)


def show_fill_ownership(credentials):
    with st.expander("Step 22 · Paper fill ledger & ownership reconciliation (AUDIT ONLY)",expanded=False):
        st.caption("Exact terminal order GET + individual FILL activities; separately recorded posted fees. Step 16 manual and Step 21 supervised provenance only. No ownership assignment, sell authority or broker submission.")
        if not fill_audit_flags_off():
            st.warning("Read-only preview available. Disable both execution flags in DEV and PROD before confirming a capture.")
        h=st.session_state.get(FILL_AUDIT_STATE)
        if not isinstance(h,dict) or h.get("binding")!=account_binding(credentials):
            h=None;st.session_state.pop(FILL_AUDIT_STATE,None)
        if st.button("Load / preview paper fill audit",use_container_width=True,key="fill22_load"):
            st.session_state.pop(FILL_AUDIT_STATE,None);h=None
            try:
                with st.spinner("Reading exact paper orders, executions, fees, positions and journals…"):
                    h=fill_audit_load(credentials)
                st.session_state[FILL_AUDIT_STATE]=h
            except (FillAuditBlocked,PaperReadError,ValueError) as exc:st.warning(str(exc))
            except Exception:st.error("Audit unavailable. Verify the Step 22 SQL and paper/Supabase access.")
        if not h:
            st.info("Load to compare broker transactions with the existing order journals. No writes until separate confirmation.")
            return
        saved=h["saved"];report=fill_audit_report(h)
        if h.get("verified"):
            v=h["verified"];st.success(f"Capture verified in Supabase · {v['new_orders']} new terminal orders, {v['new_fills']} new executions, {v['new_fees']} new fee records. No broker order sent.")
        a,b,c,d=st.columns(4)
        card(a,"Saved terminal orders",str(len(saved["bundles"])),BLUE,"Includes zero-fill terminal orders")
        card(b,"Saved individual fills",str(sum(len(x["fills"]) for x in saved["bundles"].values())),GREEN,"Matched broker activity IDs")
        card(c,"Saved posted fees",str(len(saved["fees"])),PURPLE,"Not assigned to trades")
        card(d,"Strategy-owned capital","UNASSIGNED",GRAY,"No strategy sell authorization")
        st.caption(f"Read {h['started']:%Y-%m-%d %H:%M:%S}–{h['finished']:%H:%M:%S} UTC · exact terminal source orders {h['source_count']} (cap 50); activity coverage {'complete within 500-row bound' if h['complete'] else 'incomplete'} · Step 21 sources are its latest 50 records.")
        for msg in h["conflicts"]:st.error(msg+" Capture blocked.")
        if h["invalid_fills"] or h["invalid_fees"]:
            st.warning(f"Unverified/malformed fill activities: {h['invalid_fills']}; fee activities pending or unverified: {h['invalid_fees']}. Net attribution withheld.")
        st.markdown("**Terminal order evidence preview**")
        def order_display(b):
            o=b["order"];q=Decimal(o["filled_qty"])
            return {"Client order ID":o["client_order_id"],"Provenance":o["provenance"],"Asset":o["symbol"],"Side":o["side"],
                "Broker status":o["status"],"Requested qty":o["qty"],"Filled qty":o["filled_qty"],
                "Avg fill price":o["filled_avg_price"],"Matched activity count":len(b["fills"]),
                "Gross executed value":dec_money(sum((Decimal(f["qty"])*Decimal(f["price"]) for f in b["fills"]),Decimal(0))),
                "Audit":"Saved / reverified" if o["order_id"] in saved["bundles"] else "New evidence"}
        if h["bundles"]:analytics_table([order_display(x) for x in h["bundles"].values()])
        else:st.info("No fully reconciled terminal order evidence in current reads.")
        if h["issues"]:analytics_table(h["issues"])
        new_count=len(h["new_orders"]);new_fills=sum(len(x["fills"]) for x in h["new_orders"]);new_fees=len(h["new_fees"])
        st.markdown("**Confirm permanent evidence capture**")
        st.caption(f"New terminal orders: {new_count} · new execution activities: {new_fills} · new posted fee activities: {new_fees}. Duplicate evidence retains its original timestamp.")
        current=risk_snapshot_fresh(h["started"],h["finished"],datetime.now(timezone.utc))
        if not h["capture_ok"]:st.warning("Capture blocked: requires complete activities, no invalid fills or conflicts, no open orders, Steps 17/20/21 stopped and clear, and both execution flags OFF.")
        elif not current:st.warning("Audit snapshot expired. Load a new preview.")
        elif new_count or new_fees:
            key=hashlib.sha256(json.dumps([h["new_orders"],h["new_fees"]],sort_keys=True,separators=(",",":")).encode()).hexdigest()
            confirmed=st.checkbox("I confirm recording only these verified paper executions and fee activities in Supabase.",key="fill22_confirm_"+key)
            if st.button("Record confirmed fill & fee evidence (no orders)",use_container_width=True,key="fill22_save",disabled=not confirmed):
                try:
                    with st.spinner("Rechecking evidence and persisting immutable records…"):
                        h=fill_audit_confirm(h,credentials,confirmed)
                    st.session_state[FILL_AUDIT_STATE]=h
                except (FillAuditBlocked,PaperReadError,ValueError) as exc:
                    st.session_state.pop(FILL_AUDIT_STATE,None);st.warning(str(exc));return
                except Exception:
                    st.session_state.pop(FILL_AUDIT_STATE,None);st.error("Capture result unconfirmed. Reload audit; do not assume success.");return
                else:st.rerun()
        else:st.info("No new eligible execution or fee evidence. Existing records are not duplicated.")
        st.markdown("**Individual saved executions**")
        rows=[]
        for b in saved["bundles"].values():
            for f in b["fills"]:
                rows.append({"Fill activity ID":f["activity_id"],"Client order ID":b["order"]["client_order_id"],"Asset":f["symbol"],"Side":f["side"],
                    "Fill qty":f["qty"],"Fill price":f["price"],"Gross value":dec_money(Decimal(f["qty"])*Decimal(f["price"])),
                    "UTC":f["transaction_utc"],"Captured UTC":saved["captured"].get(f["order_id"])})
        if rows:analytics_table(sorted(rows,key=lambda r:r["UTC"],reverse=True))
        else:st.info("No saved individual fill activities. A canceled zero-fill order correctly has no execution row.")
        st.markdown("**Posted broker fee evidence (account level, unallocated)**")
        if saved["fees"]:
            fees,_=fee_activity_rows(list(saved["fees"].values()))
            analytics_table([{"Activity ID":f["activity_id"],"Date":f["date"],"Type":f["activity_type"],"Asset":f["symbol"],
                "Broker fee qty":f["qty"],"USD net amount":f["net_amount"],"Activity price":f["price"],
                "Reported USD cost":dec_money(r["Fee USD equivalent"]),"Allocation":"UNASSIGNED"} for f,r in zip(saved["fees"].values(),fees)])
        else:st.info("No saved posted fee activities. Missing fees are not assumed zero.")
        st.markdown("**Execution provenance & gross realized FIFO**")
        analytics_table(report["summaries"])
        st.caption("Gross FIFO excludes fees and is shown only for fully matched, isolated, reverified source activity with reconciled account inventory; net or strategy-level P/L is not established.")
        st.markdown("**Position reconciliation & strategy exit ownership gate**")
        if report["ownership"]:analytics_table(report["ownership"])
        else:st.info("No positions or fill quantities to compare.")
        if report["unknown"]:st.warning("Unsupported activity types prevent complete attribution: "+", ".join(report["unknown"]))
        if report["unlinked"]:st.warning(f"{report['unlinked']} broker fill activities lack freshly reverified saved order provenance. Existing holdings remain unassigned.")
        if not report["matched"]:st.warning("Full inventory reconciliation not established; fee posting, missing activity or adjustments may explain a difference.")
        st.warning("Strategy exit ownership gate: BLOCKED. A matching quantity is not proof of ownership. All strategy sell-eligible quantities remain zero. No order, allocation change, fee estimate or ownership transfer is made by Step 22.")




# Step 23: isolated deterministic ownership rehearsal, never actual capital or order authority.
OWN23_STATE="_alpaca_ownership_rehearsal"
OWN23_VERSION="OWNERSHIP_REHEARSAL_V1"
OWN23_SCOPE="SYNTHETIC_ONLY"
OWN23_FIXTURE={
    "version":OWN23_VERSION,"scope":OWN23_SCOPE,
    "starting_cash":{"MACRO_BTC":"1000","SWING":"1000"},
    "marks":{"BTC/USD":"45000","ETH/USD":"1600","DIS":"110"},
    "events":[
        {"id":"SIM-01","sleeve":"MACRO_BTC","asset":"BTC/USD","side":"buy","qty":"0.01","price":"40000","fee_coin":"0.0001","fee_usd":"0"},
        {"id":"SIM-02","sleeve":"MACRO_BTC","asset":"BTC/USD","side":"buy","qty":"0.005","price":"44000","fee_coin":"0","fee_usd":"1"},
        {"id":"SIM-03","sleeve":"SWING","asset":"ETH/USD","side":"buy","qty":"0.201","price":"1500","fee_coin":"0.001","fee_usd":"0"},
        {"id":"SIM-04","sleeve":"SWING","asset":"DIS","side":"buy","qty":"2","price":"100","fee_coin":"0","fee_usd":"0.2"},
        {"id":"SIM-05","sleeve":"SWING","asset":"BTC/USD","side":"sell","qty":"0.001","price":"45000","fee_coin":"0","fee_usd":"0"},
        {"id":"SIM-06","sleeve":"MACRO_BTC","asset":"BTC/USD","side":"sell","qty":"0.02","price":"45000","fee_coin":"0","fee_usd":"0"},
        {"id":"SIM-07","sleeve":"MACRO_BTC","asset":"BTC/USD","side":"sell","qty":"0.01","price":"45000","fee_coin":"0","fee_usd":"1"},
        {"id":"SIM-08","sleeve":"SWING","asset":"ETH/USD","side":"sell","qty":"0.1","price":"1600","fee_coin":"0","fee_usd":"0.5"},
        {"id":"SIM-09","sleeve":"SWING","asset":"DIS","side":"sell","qty":"2","price":"110","fee_coin":"0","fee_usd":"0.3"},
        {"id":"SIM-10","sleeve":"SWING","asset":"ETH/USD","side":"buy","qty":"2","price":"1600","fee_coin":"0","fee_usd":"0"},
        {"id":"SIM-01","sleeve":"MACRO_BTC","asset":"BTC/USD","side":"buy","qty":"0.01","price":"40000","fee_coin":"0.0001","fee_usd":"0"}
    ]
}
OWN23_LABEL={"MACRO_BTC":"Macro BTC","SWING":"Swing"}
OWN23_KEYS={"id","sleeve","asset","side","qty","price","fee_coin","fee_usd"}


class OwnershipBlocked(ValueError):
    """A safe Step 23 message; no broker order can originate here."""


def ownership_fixture():
    # Fresh copy: no caller can mutate the canonical fixture.
    return json.loads(json.dumps(OWN23_FIXTURE))


def ownership_replay(fixture):
    """Pure fictitious long-only FIFO accounting. No actual orders/assignments.
    Buy coin fee reduces credited inventory; full buy cost stays in net lot.
    Cash fee on buy capitalized, on sell deducted. Unallocated/unknown fee
    never enters this model. Sell coin fees are unsupported and rejected.
    """
    if not isinstance(fixture,dict) or set(fixture)!={"version","scope","starting_cash","marks","events"} or fixture["version"]!=OWN23_VERSION or fixture["scope"]!=OWN23_SCOPE:
        raise ValueError("Invalid rehearsal version/scope")
    if not isinstance(fixture["starting_cash"],dict) or set(fixture["starting_cash"])!=set(OWN23_LABEL) or not isinstance(fixture["events"],list) or len(fixture["events"])>100:
        raise ValueError("Invalid rehearsal fixture")
    with localcontext() as ctx:
        ctx.prec=60
        start={k:Decimal(fill_audit_num(v,True)) for k,v in fixture["starting_cash"].items()}
        if set(fixture["marks"])-set(PREVIEW_ASSETS):raise ValueError("Unsupported synthetic mark")
        marks={k:Decimal(fill_audit_num(v,True)) for k,v in fixture["marks"].items()}
        cash=dict(start);realized={k:Decimal(0) for k in start};lots={};seen={};decisions=[]
        for event in fixture["events"]:
            if (not isinstance(event,dict) or set(event)!=OWN23_KEYS or not isinstance(event["id"],str)
                or re.fullmatch(r"SIM-[0-9]{2,3}",event["id"]) is None):
                raise ValueError("Invalid synthetic event identity")
            eid,sleeve,asset,side=(event[k] for k in ("id","sleeve","asset","side"))
            if sleeve not in start or asset not in marks or side not in ("buy","sell"):raise ValueError("Invalid synthetic asset/sleeve/side")
            q,p,coin,usd=(Decimal(fill_audit_num(event[k],positive=k in ("qty","price"))) for k in ("qty","price","fee_coin","fee_usd"))
            if coin<0 or usd<0:raise ValueError("Negative synthetic fee")
            key=(sleeve,asset);owned=lots.get(key,[])
            total=sum((x["qty"] for x in owned),Decimal(0));gross=q*p;pl=None;basis=None
            if eid in seen:
                code="DUPLICATE" if seen[eid]==event else "CONFLICT"
            else:
                seen[eid]=dict(event)
                allowed=(sleeve=="MACRO_BTC" and asset=="BTC/USD") or (sleeve=="SWING" and asset in CONTROL_SWING)
                if not allowed:code="WRONG_SLEEVE"
                elif coin and (side!="buy" or not asset.endswith("/USD") or coin>=q):code="UNSUPPORTED_FEE"
                elif side=="buy" and gross+usd>cash[sleeve]:code="INSUFFICIENT_CASH"
                elif side=="sell" and q>total:code="INSUFFICIENT_OWNED_QTY"
                elif side=="sell" and usd>gross:code="UNSUPPORTED_FEE"
                elif side=="buy":
                    basis=gross+usd
                    lots.setdefault(key,[]).append({"id":eid,"qty":q-coin,"basis":basis})
                    cash[sleeve]-=basis;code="APPLIED_BUY"
                else:
                    rem=q;basis=Decimal(0)
                    # Allocate only within sleeve+asset. Last piece consumes exact remaining basis.
                    while rem>0:
                        lot=owned[0];take=min(rem,lot["qty"])
                        part=lot["basis"] if take==lot["qty"] else min(lot["basis"],(lot["basis"]*take/lot["qty"]).quantize(Decimal("0.000000000001")))
                        basis+=part;lot["qty"]-=take;lot["basis"]-=part;rem-=take
                        if lot["qty"]==0:owned.pop(0)
                    net=gross-usd;cash[sleeve]+=net;pl=net-basis;realized[sleeve]+=pl;code="APPLIED_SELL"
            decisions.append({"Event":eid,"Sleeve":OWN23_LABEL[sleeve],"Asset":asset,"Side":side,"Gross qty":dec_text(q),
                "Coin fee qty":dec_text(coin),"USD fee":dec_money(usd),"Price":dec_text(p),"Decision":code,
                "FIFO basis":dec_money(basis),"Net realized":dec_money(pl),
                "After owned qty":dec_text(sum((x["qty"] for x in lots.get(key,[])),Decimal(0))),
                "After sleeve cash":dec_money(cash[sleeve])})
        positions=[];sleeves=[];lot_rows=[]
        for sleeve in start:
            cost=value=Decimal(0)
            for (owner,asset),remaining in sorted(lots.items()):
                if owner!=sleeve or not remaining:continue
                qty=sum((x["qty"] for x in remaining),Decimal(0));basis=sum((x["basis"] for x in remaining),Decimal(0))
                current=qty*marks[asset];cost+=basis;value+=current
                positions.append(dict(sleeve=sleeve,asset=asset,qty=qty,basis=basis,mark=marks[asset],value=current,unrealized=current-basis))
                for lot in remaining:lot_rows.append(dict(sleeve=sleeve,asset=asset,**lot))
            if cash[sleeve]+cost != start[sleeve]+realized[sleeve]:raise ValueError("Synthetic capital conservation failed")
            sleeves.append(dict(sleeve=sleeve,starting=start[sleeve],cash=cash[sleeve],basis=cost,value=value,
                realized=realized[sleeve],unrealized=value-cost,equity=cash[sleeve]+value))
        return dict(decisions=decisions,positions=positions,sleeves=sleeves,lots=lot_rows)


def ownership_validate_db(raw,ref):
    if not JOURNAL_REF.fullmatch(ref) or not isinstance(raw,dict) or set(raw)!={"account_ref","server_now","fixture","recorded_at","counts"} or raw["account_ref"]!=ref:
        raise ValueError("Invalid ownership rehearsal response")
    server=utc_stamp(raw["server_now"])
    if server is None:raise ValueError("Invalid rehearsal server time")
    if raw["fixture"] is None:
        if raw["recorded_at"] is not None or raw["counts"] is not None:raise ValueError("Incomplete rehearsal record")
        return None
    t=utc_stamp(raw["recorded_at"]);counts=raw["counts"]
    if raw["fixture"]!=ownership_fixture() or t is None or t>server or not ownership_counts_valid(counts):
        raise ValueError("Unexpected saved synthetic rehearsal evidence")
    return dict(fixture=raw["fixture"],recorded_at=raw["recorded_at"],counts=counts)


def ownership_counts_valid(counts):
    return isinstance(counts,dict) and set(counts)=={"orders","fills","fees"} and all(type(v) is int and 0<=v<=500 for v in counts.values())


class OwnershipRehearsalDB:
    def __init__(self):
        from strategy_shadow_core import Ledger
        cfg=Ledger(journal_secret("SUPABASE_URL"),journal_secret("STRATEGY_SHADOW_SUPABASE_KEY") or journal_secret("SUPABASE_KEY"))
        self.base=cfg.base+"rpc/";self.headers=cfg.headers

    def _rpc(self,name,body):
        if name not in ("strategy_ownership_rehearsal_read","strategy_ownership_rehearsal_record"):raise ValueError("Unknown ownership rehearsal RPC")
        try:
            url=self.base+name
            req=Request(url,headers=self.headers,method="POST",data=json.dumps(body,allow_nan=False,separators=(",",":")).encode())
            with build_opener(NoRedirect()).open(req,timeout=15) as response:
                if response.geturl()!=url:raise ValueError("Unexpected database response URL")
                raw=response.read(MAX_RESPONSE_BYTES+1)
            if len(raw)>MAX_RESPONSE_BYTES:raise ValueError("Oversized ownership response")
            r=json.loads(raw)
            if not isinstance(r,dict):raise ValueError("Invalid rehearsal response")
            return r
        except Exception:raise RuntimeError("Rehearsal database result unconfirmed. Reload; no broker order sent.") from None

    def read(self,ref):
        if not JOURNAL_REF.fullmatch(ref):raise ValueError("Invalid account")
        return ownership_validate_db(self._rpc("strategy_ownership_rehearsal_read",{"p_account_ref":ref}),ref)

    def record(self,ref,counts,revisions,read_at):
        if (not JOURNAL_REF.fullmatch(ref) or not ownership_counts_valid(counts)
            or not isinstance(revisions,tuple) or len(revisions)!=3 or any(type(x) is not int or x<0 for x in revisions)):
            raise ValueError("Invalid rehearsal confirmation")
        r=self._rpc("strategy_ownership_rehearsal_record",dict(p_account_ref=ref,p_counts=counts,p_control_revision=revisions[0],
            p_gateway_revision=revisions[1],p_supervised_revision=revisions[2],p_read_utc=read_at.isoformat()))
        if set(r)!={"code"} or r["code"] not in ("RECORDED","ALREADY_RECORDED","BLOCKED_CONTROLS","STALE_EVIDENCE","EXPIRED"):
            raise RuntimeError("Unconfirmed rehearsal capture result")
        return r["code"]


def ownership_actual_summary(audit,report):
    """Real Step 22 inventory remains unassigned, never admitted to synthetic lots."""
    counts=dict(orders=len(audit["saved"]["bundles"]),fills=sum(len(b["fills"]) for b in audit["saved"]["bundles"].values()),
        fees=len(audit["saved"]["fees"]))
    exact=(audit["capture_ok"] and report["matched"] and report["unlinked"]==0 and not audit["issues"]
        and not audit["invalid_fees"] and audit["bundles"]==audit["saved"]["bundles"]
        and audit["fee_rows"]==audit["saved"]["fees"] and audit["source_count"]==counts["orders"])
    return counts,exact


def ownership_load(credentials,db=None):
    if not journal_access(credentials):raise OwnershipBlocked("Unlock the desk first.")
    started=datetime.now(timezone.utc)
    audit=fill_audit_load(credentials);report=fill_audit_report(audit);counts,exact=ownership_actual_summary(audit,report)
    account=read_paper("account",*credentials)
    db=db if db is not None else OwnershipRehearsalDB()
    saved=db.read(audit["ref"])
    if read_paper("journal_identity",*credentials)!=audit["ref"] or not journal_access(credentials):
        raise OwnershipBlocked("Paper account/access changed.")
    finished=datetime.now(timezone.utc)
    snapshot=dict(started=started,finished=finished,account=account,positions=audit["positions"],pending=audit["open_orders"])
    risk=portfolio_risk_review(snapshot,10,[],finished)
    fresh=risk_snapshot_fresh(started,finished,finished)
    revisions=tuple(audit[k].get("revision") for k in ("parent","gateway","supervised"))
    ready=bool(fresh and exact and fill_audit_flags_off() and risk["metrics"] is not None
        and all(ok for _,ok,_ in risk["checks"]) and all(type(r) is int and r>=0 for r in revisions))
    return dict(binding=account_binding(credentials),ref=audit["ref"],started=started,finished=finished,counts=counts,
        ready=ready,revisions=revisions,exact=exact,report=report,risk=risk,saved=saved,
        fixture=ownership_fixture(),replay=ownership_replay(ownership_fixture()))


def ownership_confirm(preview,credentials,confirmed,db=None):
    if (confirmed is not True or not isinstance(preview,dict) or preview.get("binding")!=account_binding(credentials)
        or preview.get("fixture")!=ownership_fixture() or not preview.get("ready") or preview.get("saved") is not None
        or not journal_access(credentials) or not risk_snapshot_fresh(preview.get("started"),preview.get("finished"),datetime.now(timezone.utc))):
        raise OwnershipBlocked("Load a fresh eligible rehearsal and explicitly confirm.")
    db=db if db is not None else OwnershipRehearsalDB()
    fresh=ownership_load(credentials,db)
    if (not fresh["ready"] or fresh["ref"]!=preview["ref"] or fresh["counts"]!=preview["counts"]
        or fresh["revisions"]!=preview["revisions"] or not fill_audit_flags_off() or not journal_access(credentials)
        or not prep_current_time(fresh["finished"],datetime.now(timezone.utc),timedelta(seconds=120))):
        raise OwnershipBlocked("Controls or audit evidence changed. Reload preview; no capture.")
    if fresh["saved"] is None:
        code=db.record(fresh["ref"],fresh["counts"],fresh["revisions"],fresh["finished"])
        if code not in ("RECORDED","ALREADY_RECORDED"):raise OwnershipBlocked("Rehearsal capture blocked: "+code+". Reload.")
    else:code="ALREADY_RECORDED"
    saved=db.read(fresh["ref"])
    if (saved is None or saved["fixture"]!=ownership_fixture() or read_paper("journal_identity",*credentials)!=fresh["ref"]
        or not journal_access(credentials)):raise RuntimeError("Rehearsal capture unconfirmed. Reload.")
    fresh["saved"]=saved;fresh["capture_code"]=code
    return fresh


def show_strategy_ownership_rehearsal(credentials):
    with st.expander("Step 23 · Strategy-owned position ledger & capital attribution (REHEARSAL ONLY)",expanded=False):
        st.caption("Actual account inventory remains unassigned. The fixed synthetic FIFO ledger is stored separately; no allocation, strategy order, broker position, or sell permission is created.")
        h=st.session_state.get(OWN23_STATE)
        if not isinstance(h,dict) or h.get("binding")!=account_binding(credentials):
            h=None;st.session_state.pop(OWN23_STATE,None)
        if st.button("Load / preview ownership rehearsal",use_container_width=True,key="own23_load"):
            h=None;st.session_state.pop(OWN23_STATE,None)
            try:
                with st.spinner("Reverifying Step 22, account and control state…"):h=ownership_load(credentials)
                st.session_state[OWN23_STATE]=h
            except (OwnershipBlocked,FillAuditBlocked,PaperReadError,ValueError) as exc:st.warning(str(exc))
            except Exception:st.error("Ownership rehearsal unavailable. Verify the Step 23 SQL and database access.")
        if not h:
            st.info("Load to compare actual unassigned broker inventory with a separate synthetic ownership example.")
            return
        saved=h["saved"];fresh=risk_snapshot_fresh(h["started"],h["finished"],datetime.now(timezone.utc))
        risk=h["risk"];metrics=risk["metrics"]
        if h.get("capture_code"):st.success("Synthetic ownership rehearsal recorded and verified in Supabase. No broker order sent." if h["capture_code"]=="RECORDED" else "Existing synthetic rehearsal located; original evidence retained.")
        a,b,c,d=st.columns(4)
        card(a,"Actual strategy-owned capital", "$0.00" if h["exact"] and fresh else "UNVERIFIED",GRAY,"No eligible strategy provenance")
        card(b,"Actual unassigned exposure",dec_money(metrics["gross"]) if metrics and fresh else "—",AMBER,"Reported marked broker positions")
        card(c,"Actual strategy sell authority","BLOCKED",RED,"Zero eligible quantity")
        card(d,"Synthetic ledger","SAVED" if saved else "PREVIEW",GREEN if saved else BLUE,"Not part of broker inventory")
        st.caption(f"Read {h['started']:%Y-%m-%d %H:%M:%S}–{h['finished']:%H:%M:%S} UTC · Step 22 saved evidence {h['counts']['orders']} orders / {h['counts']['fills']} fills / {h['counts']['fees']} fees. Snapshot expires after five minutes; no continuous monitoring.")
        if not fresh:st.warning("Actual broker snapshot expired. Refresh before relying on reconciliation.")
        if not h["exact"]:st.warning("Step 22 is not fully verified, reconciled and saved; no new rehearsal capture. Actual ownership remains unassigned.")
        st.markdown("**Actual broker inventory (not strategy owned)**")
        if h["report"]["ownership"]:analytics_table(h["report"]["ownership"])
        else:st.info("No broker position rows in current read.")
        if metrics:
            st.markdown("**Actual account capital limits — Step 14 policy, not allocations**")
            analytics_table([{"Sleeve":x["sleeve"],"Illustrative cap":dec_money(x["cap"]),"Actual assigned capital":"$0.00" if h["exact"] and fresh else "Not assigned",
                "Conservatively reserved unassigned mark":dec_money(x["unassigned"]),
                "Remaining envelope (not permission)":dec_money(x["headroom"])} for x in risk["sleeves"]])
            st.caption("Existing unassigned exposure reduces each illustrative 10% sleeve envelope. Aggregate cap remains 20%; other Step 14 limits still apply. No funds are reserved or deployed.")
        with st.expander("Actual account eligibility checks"):
            analytics_table([{"Check":k,"Result":"PASS" if ok else "BLOCK","Details":message} for k,ok,message in risk["checks"]])
        st.divider()
        st.markdown("**Synthetic ownership ledger (fixed test prices and funds)**")
        st.caption("Independent fictional $1,000 per sleeve, not funded by the broker. Buy coin fees reduce credited quantity; USD buy fees enter cost basis, USD sell fees reduce proceeds. Marks are fixed examples, not live prices.")
        replay=h["replay"]
        analytics_table([{"Sleeve":OWN23_LABEL[x["sleeve"]],"Starting cash":dec_money(x["starting"]),"Remaining cash":dec_money(x["cash"]),
            "Open cost basis":dec_money(x["basis"]),"Open marked value":dec_money(x["value"]),"Net realized (synthetic)":dec_money(x["realized"]),
            "Unrealized (synthetic)":dec_money(x["unrealized"]),"Synthetic equity":dec_money(x["equity"])} for x in replay["sleeves"]])
        st.markdown("**Synthetic remaining FIFO lots**")
        analytics_table([{"Sleeve":OWN23_LABEL[x["sleeve"]],"Asset":x["asset"],"Source event":x["id"],"Remaining qty":dec_text(x["qty"]),
            "Remaining basis":dec_money(x["basis"])} for x in replay["lots"]])
        st.markdown("**Synthetic event ledger & ownership checks**")
        analytics_table(replay["decisions"])
        n_applied=sum(x["Decision"].startswith("APPLIED_") for x in replay["decisions"])
        st.caption(f"{n_applied} fictional events applied · {len(replay['decisions'])-n_applied} attempts rejected/ignored. Blocked cross-sleeve sell, oversell, cash overrun and repeat ID have no accounting effect.")
        if saved:
            st.success("Saved / reverified immutable synthetic evidence · originally recorded "+saved["recorded_at"])
            st.caption(f"Step 22 evidence counts at original record: {saved['counts']['orders']} / {saved['counts']['fills']} / {saved['counts']['fees']}. Existing evidence cannot be duplicated or reset.")
        elif not h["ready"] or not fresh:
            st.warning("Recording blocked: both execution flags OFF, Steps 17/20/21 STOPPED and clear, no open orders, complete saved Step 22 reconciliation, fresh account checks required.")
        else:
            confirmed=st.checkbox("I confirm recording only this fictional ownership rehearsal in Supabase.",key="own23_confirm_v1")
            if st.button("Record confirmed ownership rehearsal (no orders)",use_container_width=True,key="own23_save",disabled=not confirmed):
                try:
                    with st.spinner("Rechecking sources and recording fixed synthetic evidence…"):
                        h=ownership_confirm(h,credentials,confirmed)
                    st.session_state[OWN23_STATE]=h
                except (OwnershipBlocked,FillAuditBlocked,PaperReadError,ValueError) as exc:
                    st.session_state.pop(OWN23_STATE,None);st.warning(str(exc));return
                except Exception:
                    st.session_state.pop(OWN23_STATE,None);st.error("Capture result unconfirmed. Reload rehearsal; do not assume success.");return
                else:st.rerun()
        st.warning("Actual strategy ownership and strategy exits remain disabled. Synthetic holdings, prices, cash and P/L must never be reused by order or risk controls.")



# Step 24: position-aware research decisions. No broker order or persistent write path.
DEC24_STATE="_alpaca_decision_review"
DEC24_TEST_STATE="_alpaca_decision_fixture_review"
DEC24_RULE="Step 15 consensus / ownership gate v1"
DEC24_SIGNALS={"ENTRY","EXIT","NEUTRAL","UNAVAILABLE","STALE_TARGET"}
DEC24_OWNERSHIP={"FLAT","UNASSIGNED","OWNED","MIXED","UNKNOWN"}


def strategy_decision_review(sleeve,asset,signal,ownership,context_ok,entry_risk_ok,selected=True,enabled=True,entry_sources_ok=True):
    """Pure research state machine, not execution authority.
    OWNED is admitted only in isolated fictional tests in this version.
    An entry-specific policy failure does not convert a hypothetical exit
    into a buy or execution approval. No price, units, order identity or route.
    """
    if sleeve not in ("Macro BTC","Swing") or signal not in DEC24_SIGNALS or ownership not in DEC24_OWNERSHIP:
        raise ValueError("Invalid research decision input")
    if not all(type(v) is bool for v in (context_ok,entry_risk_ok,selected,enabled,entry_sources_ok)):
        raise ValueError("Invalid research gate state")
    allowed=(sleeve=="Macro BTC" and asset=="BTC/USD") or (sleeve=="Swing" and asset in CONTROL_SWING)
    if not allowed:return "BLOCK_SCOPE","Asset is outside this strategy's existing research scope."
    if not context_ok:return "BLOCK_CONTEXT","Account, reconciliation, saved rehearsal, stop or snapshot checks incomplete."
    if ownership=="UNKNOWN":return "BLOCK_OWNERSHIP_UNKNOWN","Complete inventory is unavailable; never treat missing positions as flat."
    if ownership in ("UNASSIGNED","MIXED"):
        return "BLOCK_UNASSIGNED","Existing holding is not entirely verified as strategy-owned. No additions or exit authority."
    if signal=="UNAVAILABLE":return "WAIT_SOURCE","No fresh validated research signal."
    if signal=="STALE_TARGET":return "WAIT_TARGET","Original forward target has opened or is too near; never backdate."
    if ownership=="OWNED":
        if signal=="EXIT":return "EXIT_REVIEW","Owned-lot exit condition for review only; not an order."
        if signal=="ENTRY":return "HOLD_NO_ADD","Already owned; no repeated buy or automated addition."
        return "HOLD_REVIEW","No agreed exit signal. Review existing owned inventory; not a trade."
    if signal=="EXIT":return "WAIT_NO_POSITION","No owned position to exit; never create a short."
    if signal=="NEUTRAL":return "WAIT_NO_SIGNAL","No shared entry condition."
    if not enabled:return "WAIT_DISABLED","Zero hypothetical entry budget disables this sleeve's new-entry review."
    if not selected:return "WAIT_SLOT_LIMIT","Not selected under the existing maximum three swing-slot rule."
    if not entry_sources_ok:return "BLOCK_ENABLED_SOURCE","An enabled research sleeve source is unavailable or stale."
    if not entry_risk_ok:return "BLOCK_ENTRY_RISK","Step 14 rejected the complete hypothetical entry batch."
    return "ENTRY_REVIEW","Existing research entry and hypothetical portfolio checks passed; not an order approval."


def decision24_fixture():
    """Independent invented signals and inventory states; never derived from broker or Step 23 lots."""
    tests=[
        ("Macro accumulation while flat","Macro BTC","BTC/USD","ENTRY","FLAT",True,True,True,True,True,"ENTRY_REVIEW"),
        ("Macro recovery already owned","Macro BTC","BTC/USD","ENTRY","OWNED",True,True,True,True,True,"HOLD_NO_ADD"),
        ("Macro exit with owned inventory","Macro BTC","BTC/USD","EXIT","OWNED",True,True,True,True,True,"EXIT_REVIEW"),
        ("Macro exit with manual holding","Macro BTC","BTC/USD","EXIT","UNASSIGNED",True,True,True,True,True,"BLOCK_UNASSIGNED"),
        ("Swing BUY agreement while flat","Swing","ETH/USD","ENTRY","FLAT",True,True,True,True,True,"ENTRY_REVIEW"),
        ("Swing SELL agreement with owned position","Swing","DIS","EXIT","OWNED",True,False,True,True,True,"EXIT_REVIEW"),
        ("Swing SELL agreement while flat","Swing","ETH/USD","EXIT","FLAT",True,True,True,True,True,"WAIT_NO_POSITION"),
        ("Swing disagreement while owned","Swing","AAPL","NEUTRAL","OWNED",True,True,True,True,True,"HOLD_REVIEW"),
        ("Expired original target","Swing","ETH/USD","STALE_TARGET","FLAT",True,True,True,True,True,"WAIT_TARGET"),
        ("Missing forward source","Swing","MSFT","UNAVAILABLE","FLAT",True,True,True,True,True,"WAIT_SOURCE"),
        ("Missing verified inventory","Swing","ETH/USD","ENTRY","UNKNOWN",True,True,True,True,True,"BLOCK_OWNERSHIP_UNKNOWN"),
        ("Mixed strategy and unassigned inventory","Swing","DIS","EXIT","MIXED",True,True,True,True,True,"BLOCK_UNASSIGNED"),
        ("Another sleeve owns BTC scope","Swing","BTC/USD","EXIT","OWNED",True,True,True,True,True,"BLOCK_SCOPE"),
        ("Account/stop validation fails","Macro BTC","BTC/USD","ENTRY","FLAT",False,True,True,True,True,"BLOCK_CONTEXT"),
        ("Combined portfolio checks fail","Swing","ETH/USD","ENTRY","FLAT",True,False,True,True,True,"BLOCK_ENTRY_RISK"),
        ("Three swing candidate slots filled","Swing","NVDA","ENTRY","FLAT",True,True,False,True,True,"WAIT_SLOT_LIMIT"),
        ("Zero hypothetical entry budget","Swing","ETH/USD","ENTRY","FLAT",True,True,True,False,True,"WAIT_DISABLED"),
        ("Another enabled source invalid","Swing","ETH/USD","ENTRY","FLAT",True,True,True,True,False,"BLOCK_ENABLED_SOURCE"),
    ]
    results=[]
    for name,sleeve,sym,signal,owner,ctx,risk,selected,enabled,sources,expected in tests:
        decision,why=strategy_decision_review(sleeve,sym,signal,owner,ctx,risk,selected,enabled,sources)
        results.append({"Scenario":name,"Sleeve":sleeve,"Asset":sym,"Synthetic signal":signal,"Synthetic inventory":owner,
            "Expected":expected,"Actual":decision,"Test":"PASS" if decision==expected else "FAIL","Reason":why})
    return results


def decision24_load(credentials,*,monitor=False):
    access=monitor25_read_access if monitor else journal_access
    if not access(credentials):raise ValueError("Unlock the desk first.")
    started=datetime.now(timezone.utc)
    macro=swing=None;macro_error=swing_error=None
    try:macro=read_planner_macro()
    except Exception:macro_error="Macro research refresh unavailable; no entry or exit signal inferred."
    try:swing=read_planner_swing(datetime.now(timezone.utc))
    except Exception:swing_error="Step 13 saved observations unavailable; no substitute signal inferred."
    audit=fill_audit_load(credentials,monitor=True) if monitor else fill_audit_load(credentials)
    report=fill_audit_report(audit)
    counts,exact=ownership_actual_summary(audit,report)
    account=read_paper("account",*credentials)
    saved=OwnershipRehearsalDB().read(audit["ref"])
    if read_paper("journal_identity",*credentials)!=audit["ref"] or not access(credentials):
        raise ValueError("Paper account or access changed; reload.")
    finished=datetime.now(timezone.utc)
    return dict(binding=account_binding(credentials),ref=audit["ref"],started=started,finished=finished,
        snapshot=dict(started=started,finished=finished,account=account,positions=audit["positions"],pending=audit["open_orders"]),
        macro=macro,swing=swing,macro_error=macro_error,swing_error=swing_error,exact=exact,counts=counts,
        rehearsal_saved=saved is not None,ownership_rows=report["ownership"],
        control_mode=audit["parent"]["mode"],gateway_mode=audit["gateway"]["mode"],supervised_mode=audit["supervised"]["mode"])


def decision24_build(data,inputs,now,flags_off):
    """Re-evaluate original source target and freshness on every interaction.
    Use step 15 proposals and step 14 combined checks unchanged. All actual
    holdings remain unassigned; synthetic fixtures never enter this path.
    """
    if type(flags_off) is not bool:raise ValueError("Invalid environment flag state")
    pct,macro_budget,swing_budget=inputs
    fresh=risk_snapshot_fresh(data["started"],data["finished"],now)
    macro=data["macro"]
    if isinstance(macro,dict) and not prep_current_time(macro.get("read_at"),now,timedelta(seconds=300)):
        macro={**macro,"source_fresh":False}
    plan=build_research_plan(macro,data["swing"],data["snapshot"],inputs,now)
    risk=plan["risk"];m=plan["macro"]
    base=portfolio_risk_review(data["snapshot"],pct,[],now)
    # Base risk metrics validate complete holdings. Base risk failures such as
    # equity drawdown are handled in the entry policy, not invented exit permission.
    positions_valid=base["metrics"] is not None
    held={p["symbol"] for p in base["positions"]} if positions_valid else set()
    # Step 22 explicitly never grants ownership. Do not derive real ownership
    # from a matching position, the Step 23 test, journal prefix or signal.
    context=bool(fresh and flags_off and data["exact"] and data["rehearsal_saved"] and positions_valid
        and all(data[k]=="STOPPED" for k in ("control_mode","gateway_mode","supervised_mode")))
    sources_ok=bool((not macro_budget or m["fresh"]) and (not swing_budget or plan["swing_available"]))
    risk_ok=bool(risk["metrics"] is not None and not plan["blocked"])
    proposals={(s,a):v for s,a,v in plan["proposals"]}
    rows=[]
    def append(sleeve,asset,signal,source_label,source_asof,target,enabled,origin_state):
        owner="UNASSIGNED" if positions_valid and asset in held else "FLAT" if positions_valid else "UNKNOWN"
        selected=(sleeve,asset) in proposals
        result,why=strategy_decision_review(sleeve,asset,signal,owner,context,risk_ok,selected,enabled,sources_ok)
        rows.append({"Sleeve":sleeve,"Asset":asset,"Research evidence":source_label,"Source origin":str(source_asof) if source_asof else "—",
                     "Original target UTC":target.strftime("%Y-%m-%d %H:%M:%S") if target else "—",
                     "Signal state":signal,"Actual inventory":owner,"Decision":result,"Reason":why,
                     "Planner candidate":origin_state,
                     "Hypothetical entry budget":dec_money(proposals[(sleeve,asset)]) if result=="ENTRY_REVIEW" else "—",
                     "Actual sell-eligible qty":"0"})
    sig="UNAVAILABLE" if not m["fresh"] else "ENTRY" if m["intent"] in ("ACCUMULATION REVIEW","RECOVERY REVIEW") else "EXIT" if m["intent"]=="EXIT REVIEW" else "NEUTRAL"
    append("Macro BTC","BTC/USD",sig,m["primary"],m["asof"],None,bool(macro_budget),m["disposition"])
    for x in plan["swing"]:
        if x["symbol"]=="BTC/USD":continue # existing macro-only BTC scope
        sig="UNAVAILABLE" if x["target_open"] is None else "STALE_TARGET" if x["target_open"]<=now+timedelta(seconds=30) else "ENTRY" if x["v1"]==x["v2"]=="BUY" else "EXIT" if x["v1"]==x["v2"]=="SELL" else "NEUTRAL"
        label=f"V1 {x['v1']} / V2 {x['v2']}" if x["v1"] is not None else "No saved observation"
        append("Swing",x["symbol"],sig,label,x["origin"],x["target_open"],bool(swing_budget),x["state"])
    n=sum(r["Decision"]=="ENTRY_REVIEW" for r in rows)
    gates=[("Snapshot freshness",fresh,"All research and paper reads began within five minutes."),
           ("Step 22 exact broker evidence",data["exact"],"Complete saved and reverified order, fill, fee and inventory evidence; no unresolved tests or pending orders."),
           ("Step 23 rehearsal saved",data["rehearsal_saved"],"Valid immutable synthetic rehearsal exists. It confers no actual ownership."),
           ("Both execution flags OFF",flags_off,"Read-only workflow; no order permitted."),
           ("All three prior controls stopped",all(data[k]=="STOPPED" for k in ("control_mode","gateway_mode","supervised_mode")),"Step 17 / Step 20 / Step 21 modes from this snapshot."),
           ("Complete holdings valuation",positions_valid,"Step 14 verified account/holdings data."),
           ("Enabled research sources",sources_ok,"Fresh completed macro candle for nonzero macro budget; validated Step 13 observations for nonzero swing budget."),
           ("Combined hypothetical entry policy",risk_ok,"Step 15 proposal batch tested against every Step 14 check.")]
    return dict(rows=rows,context=context,entry_count=n,risk=risk,gates=gates,plan=plan,fresh=fresh,sources_ok=sources_ok)


def show_strategy_decision_engine(credentials):
    with st.expander("Step 24 · Strategy entry & exit decision engine (REVIEW ONLY)",expanded=False):
        st.caption("Existing Step 15 research rules + Step 14 portfolio checks + verified Step 22 inventory + Step 23 rehearsal status. No new alpha model, position assignment, order drafting, broker writes or scheduling.")
        a,b=st.columns(2)
        with a:macro_budget=st.number_input("Macro hypothetical entry budget (USD)",min_value=0.,max_value=1000000.,value=500.,step=100.,format="%.2f",key="dec24_macro")
        with b:swing_budget=st.number_input("Per Swing hypothetical entry budget (USD)",min_value=0.,max_value=1000000.,value=500.,step=100.,format="%.2f",key="dec24_swing")
        st.caption("Same fixed 10% / 10% sleeves and maximum three Swing entries; zero budget disables new-entry review. No repeat buys or exits of unassigned holdings. All candidates are review-only.")
        clicked=st.button("Load / evaluate strategy decisions",use_container_width=True,key="dec24_load")
        try:inputs=planner_inputs(10,macro_budget,swing_budget)
        except ValueError as exc:
            st.session_state.pop(DEC24_STATE,None);st.warning(str(exc));return
        h=st.session_state.get(DEC24_STATE)
        now=datetime.now(timezone.utc)
        if not isinstance(h,dict) or h.get("binding")!=account_binding(credentials) or h.get("inputs")!=inputs or not risk_snapshot_fresh(h.get("started"),h.get("finished"),now):
            h=None;st.session_state.pop(DEC24_STATE,None)
        receipt=st.session_state.get(RECEIPT_STATE)
        if h is not None and isinstance(receipt,dict):
            t=receipt.get("created_utc")
            if isinstance(t,datetime) and t.tzinfo is not None and t>=h["started"]:
                h=None;st.session_state.pop(DEC24_STATE,None)
        if clicked:
            h=None;st.session_state.pop(DEC24_STATE,None)
            try:
                with st.spinner("Rechecking research signals, actual inventory and account controls…"):h=decision24_load(credentials)
                h["inputs"]=inputs;st.session_state[DEC24_STATE]=h
            except (PaperReadError,FillAuditBlocked,ValueError) as exc:st.warning(str(exc))
            except Exception:st.error("Decision review unavailable. Check Step 13, Step 22 and Step 23; no orders sent.")
        if h is None:st.info("Load a fresh review. No broker or research reads occur automatically.")
        else:
            try:r=decision24_build(h,inputs,datetime.now(timezone.utc),fill_audit_flags_off())
            except Exception:
                st.session_state.pop(DEC24_STATE,None);st.error("Decision inputs inconsistent; reload. No orders sent.");r=None
            if r is not None:
                p,q,s,t=st.columns(4)
                card(p,"Actual review context","VERIFIED" if r["context"] else "BLOCKED",GREEN if r["context"] else RED,"Cached research review only")
                card(q,"Entry review candidates",str(r["entry_count"]),BLUE,"Hypothetical, no orders")
                card(s,"Actual sell-eligible positions","0",GRAY,"No strategy-owned inventory")
                card(t,"Strategy execution","DISABLED",RED,"No broker submission")
                st.caption(f"Read {h['started']:%Y-%m-%d %H:%M:%S}–{h['finished']:%H:%M:%S} UTC · Step 22 evidence {h['counts']['orders']} / {h['counts']['fills']} / {h['counts']['fees']}. Five-minute snapshot, checked on interaction; no continuous monitoring.")
                if h["macro_error"]:st.warning(h["macro_error"])
                if h["swing_error"]:st.warning(h["swing_error"])
                st.markdown("**Macro and Swing position-aware research decisions**")
                analytics_table(r["rows"])
                if r["entry_count"]:st.info("Research entry conditions passed for selected hypothetical candidates. A new Step 18 quote-backed review would still be necessary; this page creates no draft.")
                else:st.info("No entry review candidate under the current source, ownership and risk conditions.")
                st.markdown("**Decision gates**")
                analytics_table([{"Check":k,"Result":"PASS" if ok else "BLOCK","Details":message} for k,ok,message in r["gates"]])
                with st.expander("Combined hypothetical entry policy checks"):
                    analytics_table([{"Check":k,"Result":"PASS" if ok else "BLOCK","Details":message} for k,ok,message in r["risk"]["checks"]])
        st.divider()
        st.markdown("**Independent synthetic decision tests**")
        st.caption("Invented signals and position states only; test exit and hold behavior without using any Step 23 balances or real holdings. No requests or database changes.")
        if st.button("Run synthetic decision tests (no orders)",use_container_width=True,key="dec24_test"):
            st.session_state[DEC24_TEST_STATE]=account_binding(credentials)
        if st.session_state.get(DEC24_TEST_STATE)==account_binding(credentials):
            tests=decision24_fixture();passed=sum(x["Test"]=="PASS" for x in tests)
            if passed==len(tests):st.success(f"{passed} / {len(tests)} synthetic decision scenarios passed.")
            else:st.error(f"{passed} / {len(tests)} synthetic decision scenarios passed. No real execution allowed.")
            analytics_table(tests)
        st.warning("Research-only engine. No automatic trading, actual ownership assignment, strategy sale, price or quantity, or authorization. Hypothetical EXIT_REVIEW never means a broker sell.")



# Step 25: bounded hourly snapshots. No broker write path or order parameters.
MON25_STATE="_alpaca_shadow_monitor"
MON25_POLICY="STEP24_SHADOW_V1"
MON25_ASSETS=STRATEGY_CORE
MON25_DECISIONS={"ENTRY_REVIEW","BLOCK_CONTEXT","BLOCK_UNASSIGNED","BLOCK_OWNERSHIP_UNKNOWN",
    "WAIT_SOURCE","WAIT_TARGET","WAIT_NO_POSITION","WAIT_NO_SIGNAL","WAIT_DISABLED","WAIT_SLOT_LIMIT",
    "BLOCK_ENABLED_SOURCE","BLOCK_ENTRY_RISK"}


def monitor25_read_access(credentials):
    """Non-interactive read capability; never used by any mutation or UI authorization."""
    expected=tuple(os.environ.get(k,"").strip() for k in CREDENTIALS[:2])
    return (os.environ.get("STRATEGY_MONITOR_JOB")=="SHADOW_ONLY"
        and all(os.environ.get(k)=="OFF" for k in ("ALPACA_PAPER_MANUAL_EXECUTION","ALPACA_PAPER_SUPERVISED_EXECUTION"))
        and isinstance(credentials,tuple) and len(credentials)==2 and all(expected)
        and all(isinstance(x,str) and hmac.compare_digest(x.encode(),y.encode()) for x,y in zip(credentials,expected)))


def monitor25_payload(result=None):
    """Store decision states and original source dates, never holdings, orders, prices or credentials."""
    if result is None:
        return dict(policy=MON25_POLICY,context=False,entries=0,source_ok=False,blocked_gates=["READ_UNAVAILABLE"],
            decisions=[dict(asset=a,signal="UNAVAILABLE",inventory="UNKNOWN",decision="BLOCK_CONTEXT",origin=None,target=None) for a in MON25_ASSETS])
    rows=[]
    for r in result["rows"]:
        rows.append(dict(asset=r["Asset"],signal=r["Signal state"],inventory=r["Actual inventory"],
            decision=r["Decision"],origin=None if r["Source origin"]=="—" else r["Source origin"],
            target=None if r["Original target UTC"]=="—" else r["Original target UTC"]))
    payload=dict(policy=MON25_POLICY,context=result["context"],entries=result["entry_count"],
        source_ok=result["sources_ok"],blocked_gates=[k for k,ok,_ in result["gates"] if not ok],decisions=rows)
    return monitor25_validate(payload)


def monitor25_validate(p):
    keys={"policy","context","entries","source_ok","blocked_gates","decisions"}
    allowed_gates={"READ_UNAVAILABLE","Snapshot freshness","Step 22 exact broker evidence","Step 23 rehearsal saved",
        "Both execution flags OFF","All three prior controls stopped","Complete holdings valuation",
        "Enabled research sources","Combined hypothetical entry policy"}
    if (not isinstance(p,dict) or set(p)!=keys or p["policy"]!=MON25_POLICY
        or type(p["context"]) is not bool or type(p["source_ok"]) is not bool or type(p["entries"]) is not int
        or not 0<=p["entries"]<=4 or not isinstance(p["blocked_gates"],list)
        or any(not isinstance(g,str) or g not in allowed_gates for g in p["blocked_gates"])
        or len(p["blocked_gates"])!=len(set(p["blocked_gates"]))
        or not isinstance(p["decisions"],list) or len(p["decisions"])!=len(MON25_ASSETS)):
        raise ValueError("Invalid shadow snapshot summary")
    seen=set()
    for r in p["decisions"]:
        if not isinstance(r,dict) or set(r)!={"asset","signal","inventory","decision","origin","target"}:raise ValueError("Invalid decision evidence")
        a=r["asset"]
        if (a not in MON25_ASSETS or a in seen or r["signal"] not in DEC24_SIGNALS
            or r["inventory"] not in ("FLAT","UNASSIGNED","UNKNOWN") or r["decision"] not in MON25_DECISIONS):
            raise ValueError("Invalid actual decision")
        seen.add(a)
        for key,pattern in (("origin",r"\d{4}-\d{2}-\d{2}"),("target",r"\d{4}-\d{2}-\d{2} \d{2}:\d{2}:\d{2}")):
            v=r[key]
            if v is not None:
                if not isinstance(v,str) or not re.fullmatch(pattern,v):raise ValueError("Invalid research date")
                datetime.fromisoformat(v)
        if not p["context"] and r["decision"]!="BLOCK_CONTEXT":raise ValueError("Unverified context must block decisions")
        if r["decision"]=="ENTRY_REVIEW" and (not p["source_ok"] or r["signal"]!="ENTRY" or r["inventory"]!="FLAT"):
            raise ValueError("Invalid shadow entry review")
    if sum(r["decision"]=="ENTRY_REVIEW" for r in p["decisions"])!=p["entries"]:raise ValueError("Inconsistent entry count")
    return p


class Monitor25ReadDB:
    """Service-role RPC restricted to history reads. No page-side write method."""
    def __init__(self):
        from strategy_shadow_core import Ledger
        cfg=Ledger(journal_secret("SUPABASE_URL"),journal_secret("STRATEGY_SHADOW_SUPABASE_KEY") or journal_secret("SUPABASE_KEY"))
        self.base=cfg.base+"rpc/";self.headers=cfg.headers

    def _rpc(self,ref):
        if not isinstance(ref,str) or not JOURNAL_REF.fullmatch(ref):raise ValueError("Invalid account")
        url=self.base+"strategy_monitor_read"
        try:
            req=Request(url,headers=self.headers,method="POST",data=json.dumps({"p_account_ref":ref}).encode())
            with build_opener(NoRedirect()).open(req,timeout=15) as response:
                if response.geturl()!=url:raise ValueError("Unexpected database URL")
                raw=response.read(MAX_RESPONSE_BYTES+1)
            if len(raw)>MAX_RESPONSE_BYTES:raise ValueError("Oversized response")
            return json.loads(raw)
        except Exception:raise RuntimeError("Shadow history unavailable.") from None

    def read(self,ref):
        rows=self._rpc(ref)
        if not isinstance(rows,list) or len(rows)>48:raise ValueError("Invalid shadow history")
        last=None
        for row in rows:
            if not isinstance(row,dict) or set(row)!={"slot_utc","observed_utc","payload"}:raise ValueError("Malformed history")
            slot=planner_timestamp(row["slot_utc"]);obs=planner_timestamp(row["observed_utc"])
            if slot!=obs.replace(minute=0,second=0,microsecond=0) or (last is not None and slot>=last):raise ValueError("Invalid shadow history order")
            if obs>datetime.now(timezone.utc)+timedelta(seconds=30):raise ValueError("Future shadow evidence")
            monitor25_validate(row["payload"]);last=slot
        return rows


def show_strategy_monitor(credentials):
    with st.expander("Step 25 · Scheduled strategy monitoring & decision history (SHADOW ONLY)",expanded=False):
        st.caption("Scheduled runner reuses Step 24 decisions at fixed hypothetical $500 / $500 budgets and 10% / 10% sleeves. One snapshot per UTC hour, 14-day rolling retention. No orders, ownership or execution authority. This panel only reads history.")
        if st.button("Load / refresh shadow decision history",use_container_width=True,key="mon25_read"):
            st.session_state.pop(MON25_STATE,None)
            try:
                if not journal_access(credentials):raise ValueError("Desk access expired")
                ref=read_paper("journal_identity",*credentials)
                rows=Monitor25ReadDB().read(ref)
                if read_paper("journal_identity",*credentials)!=ref or not journal_access(credentials):raise ValueError("Account or access changed")
                st.session_state[MON25_STATE]={"binding":account_binding(credentials),"rows":rows,"read_at":datetime.now(timezone.utc)}
            except Exception:st.error("Shadow history unavailable. Verify the Step 25 SQL migration and account credentials.")
        h=st.session_state.get(MON25_STATE)
        now=datetime.now(timezone.utc)
        if not isinstance(h,dict) or h.get("binding")!=account_binding(credentials) or not prep_current_time(h.get("read_at"),now,timedelta(minutes=5)):
            st.info("Load saved history. No scheduler has been started by this page.");return
        rows=h["rows"]
        if not rows:st.info("No saved shadow snapshots yet. Run the separate scheduled job in save mode.");return
        latest=rows[0];p=latest["payload"];obs=planner_timestamp(latest["observed_utc"])
        age=(now-obs).total_seconds()/60
        a,b,c,d=st.columns(4)
        card(a,"Latest observation","STALE" if age>90 else "RECENT",AMBER if age>90 else GREEN,f"{max(age,0):.0f} minutes ago")
        card(b,"Latest review context","VERIFIED" if p["context"] else "BLOCKED",GREEN if p["context"] else RED,"Historical, not authorization")
        card(c,"Entry review candidates",str(p["entries"]),BLUE,"Hypothetical, at last observation")
        card(d,"Strategy execution","DISABLED",RED,"No broker order route")
        st.caption(f"Last saved {obs:%Y-%m-%d %H:%M:%S} UTC. History read {h['read_at']:%H:%M:%S} UTC. Missing hourly slots are not inferred or backfilled.")
        if p["blocked_gates"]:st.warning("Latest recorded blocks: "+" · ".join(p["blocked_gates"]))
        st.markdown("**Latest recorded decisions (historical)**")
        analytics_table([{"Asset":r["asset"],"Source origin":r["origin"] or "—","Original target UTC":r["target"] or "—",
            "Signal":r["signal"],"Inventory":r["inventory"],"Decision":r["decision"]} for r in p["decisions"]])
        st.markdown("**Recent hourly observations (up to 48)**")
        analytics_table([{"Slot UTC":r["slot_utc"],"Observed UTC":r["observed_utc"],"Context":"VERIFIED" if r["payload"]["context"] else "BLOCKED",
            "Step 24 source gate":"PASS" if r["payload"]["source_ok"] else "BLOCKED","Entry reviews":r["payload"]["entries"],
            "Waiting source / target":sum(x["signal"] in ("UNAVAILABLE","STALE_TARGET") for x in r["payload"]["decisions"]),
            "Blocked gates":" · ".join(r["payload"]["blocked_gates"]) or "—"} for r in rows])
        st.caption("Hourly schedule is external; gaps and old timestamps indicate missing or delayed observations. A stored review is never a trading instruction.")



# Step 26: explicit source diagnostics. No broker routes, job triggers, or writes.
SOURCE26_STATE="_alpaca_research_source_health"


def source26_report(macro,swing,now):
    """Diagnose existing research evidence; never recompute/issue a forward observation."""
    if not isinstance(now,datetime) or now.tzinfo is None:raise ValueError("UTC timestamp required")
    now=now.astimezone(timezone.utc)
    expected=now.date()-timedelta(days=1)
    source=macro if isinstance(macro,dict) else {}
    primary=source.get("primary")
    try:origin=date.fromisoformat(source["asof"])
    except (ValueError,TypeError,KeyError):origin=None
    price=research_metric_number(source.get("price"))
    overlap=research_metric_number(source.get("overlap_error"))
    checks=[
        ("Macro source returned",isinstance(macro,dict),"Completed BTC history and executive classification"),
        ("Completed daily candle",origin==expected,f"Expected {expected}; observed {origin if origin else 'unavailable'}"),
        ("Provider freshness",source.get("source_fresh") is True,"Existing completed-candle freshness flag"),
        ("Macro classification",primary in ("ACCUMULATION ZONE","RECOVERY SETUP","EXIT WATCH","WAIT / MONITOR"),
            primary if primary in ("ACCUMULATION ZONE","RECOVERY SETUP","EXIT WATCH","WAIT / MONITOR") else "Unavailable or unknown"),
        ("Valid positive research close",price is not None and price>0,"Finite positive close within existing bounds"),
        ("Historical overlap within 2%",overlap is not None and 0<=overlap<=D_TWO_PERCENT,
            f"{overlap*100:.6f}%" if overlap is not None and 0<=overlap<=1 else "Invalid or unavailable"),
        ("Recent explicit source read",prep_current_time(source.get("read_at"),now,timedelta(seconds=300)),
            "Five-minute freshness, as in Step 24")
    ]
    # Use the exact existing decision engine status with the same read freshness rule.
    review=planner_macro_status(source if checks[-1][1] else {**source,"source_fresh":False},now)
    macro_ok=review["fresh"]
    if macro_ok!=all(ok for _,ok,_ in checks):raise ValueError("Macro diagnostic mismatch")
    latest={};ledger_ok=False
    if swing is not None:
        try:
            latest=planner_latest_observations(swing,now)
            ledger_ok=True
        except (ValueError,TypeError,KeyError,OverflowError):pass
    rows=[]
    for asset in CONTROL_SWING:
        item=latest.get(asset)
        if not ledger_ok:status="LEDGER_BLOCKED"
        elif item is None:status="NO_SAVED_OBSERVATION"
        elif item["target_open"]<=now+timedelta(seconds=30):status="TARGET_PASSED"
        else:status="FUTURE_TARGET"
        rows.append({"Asset":asset,"Market":"Crypto" if "/" in asset else "US equity / ETF",
            "Source status":status,"Origin day":str(item["origin"]) if item else "—",
            "Issued UTC":item["issued"].strftime("%Y-%m-%d %H:%M:%S") if item else "—",
            "Original target UTC":item["target_open"].strftime("%Y-%m-%d %H:%M:%S") if item else "—",
            "V1 / V2":f"{item['v1']} / {item['v2']}" if item else "—"})
    active=sum(r["Source status"]=="FUTURE_TARGET" for r in rows)
    missing=sum(r["Source status"]=="NO_SAVED_OBSERVATION" for r in rows)
    expired=sum(r["Source status"]=="TARGET_PASSED" for r in rows)
    return dict(macro_ok=macro_ok,macro_status=review,macro_checks=checks,ledger_ok=ledger_ok,
        active=active,missing=missing,expired=expired,rows=rows,source_gate=macro_ok and ledger_ok,
        complete_coverage=macro_ok and ledger_ok and active==len(CONTROL_SWING))


def source26_load(credentials):
    if not journal_access(credentials):raise ValueError("Unlock the desk")
    started=datetime.now(timezone.utc)
    macro=swing=None
    try:macro=read_planner_macro()
    except Exception:pass
    try:swing=read_planner_swing(datetime.now(timezone.utc))
    except Exception:pass
    finished=datetime.now(timezone.utc)
    if not journal_access(credentials) or not risk_snapshot_fresh(started,finished,finished):
        raise ValueError("Research read exceeded freshness or access window")
    return dict(binding=account_binding(credentials),started=started,finished=finished,macro=macro,swing=swing)


def show_strategy_source_health(credentials):
    with st.expander("Step 26 · Research source readiness & coverage (DIAGNOSTICS ONLY)",expanded=False):
        st.caption("Current source evidence, separate from historical Step 25 observations. Uses existing macro and immutable Step 13 research; no broker requests, new observations, target changes, or database writes.")
        if st.button("Load / diagnose research sources",use_container_width=True,key="source26_load"):
            st.session_state.pop(SOURCE26_STATE,None)
            try:
                with st.spinner("Checking completed macro data and saved forward research…"):
                    h=source26_load(credentials)
                st.session_state[SOURCE26_STATE]=h
            except Exception:st.error("Source diagnostic unavailable or access expired. No data written.")
        h=st.session_state.get(SOURCE26_STATE)
        now=datetime.now(timezone.utc)
        if (not isinstance(h,dict) or h.get("binding")!=account_binding(credentials)
            or not journal_access(credentials) or not risk_snapshot_fresh(h.get("started"),h.get("finished"),now)):
            st.session_state.pop(SOURCE26_STATE,None)
            st.info("Load a fresh research diagnostic. No source calls on initial render.");return
        try:r=source26_report(h["macro"],h["swing"],now)
        except Exception:
            st.session_state.pop(SOURCE26_STATE,None);st.error("Source diagnostic inconsistent; reload.");return
        a,b,c,d=st.columns(4)
        card(a,"Macro BTC source","VERIFIED" if r["macro_ok"] else "BLOCKED",GREEN if r["macro_ok"] else RED,"Completed UTC candle")
        card(b,"Swing ledger","VALID" if r["ledger_ok"] else "BLOCKED",GREEN if r["ledger_ok"] else RED,"Existing Step 13 observations")
        card(c,"Swing future targets",f"{r['active']} / {len(CONTROL_SWING)}",BLUE if r["active"] else AMBER,"Valid original targets only")
        card(d,"Step 24 source gate","PASS" if r["source_gate"] else "BLOCK",GREEN if r["source_gate"] else RED,"Source checks only · no order authority")
        st.caption(f"Source read {h['started']:%Y-%m-%d %H:%M:%S}–{h['finished']:%H:%M:%S} UTC · targets rechecked on interaction · five-minute cache.")
        st.markdown("**Macro BTC validation**")
        analytics_table([{"Check":k,"Result":"PASS" if ok else "BLOCK","Evidence":v} for k,ok,v in r["macro_checks"]])
        st.markdown("**Swing research coverage**")
        if r["ledger_ok"]:
            st.caption(f"{r['active']} future targets · {r['expired']} passed / too near · {r['missing']} assets without a saved observation in the queried 10-day target window.")
        else:
            st.warning("Ledger read or immutable validation failed. No usable forward signals inferred.")
        analytics_table(r["rows"])
        if r["missing"]:st.warning("Missing observations: inspect the Step 13 forward-shadow workflow's SKIP / partial capture messages. Do not reconstruct expired targets. A valid ledger read is not proof of full asset coverage.")
        if r["expired"]:st.info("Original targets at or within 30 seconds of opening are no longer reviewable. This is normal after a session opens; a future target must be issued by the existing Step 13 rules.")
        st.caption("The source gate mirrors Step 24 with both hypothetical budgets enabled. Full asset coverage is a separate diagnostic, not a trading rule. BTC inventory protection and every other account/risk gate remain unchanged.")
        st.warning("Diagnostics only. No trade or strategy execution is authorized.")


# Step 27: retrospective evidence explorer over the existing Step 25 read RPC.
# No scheduler, new storage, signal recomputation, ownership or order transport.
HISTORY27_ZONE=ZoneInfo("America/Los_Angeles")


def history27_report(rows, read_at, hours):
    """Summarize saved observations without inventing missing snapshots.

    Window includes the UTC hour in progress; coverage denominator includes
    only completed hours at or after the earliest returned slot. Entry counts
    are historical observations, never independent trades or execution rights.
    """
    if not isinstance(read_at,datetime) or read_at.tzinfo is None or hours not in (24,48):
        raise ValueError("Invalid history window")
    if not isinstance(rows,list) or len(rows)>48:raise ValueError("Invalid history")
    current=read_at.astimezone(timezone.utc).replace(minute=0,second=0,microsecond=0)
    by_slot={};last=None
    for row in rows:
        if not isinstance(row,dict) or set(row)!={"slot_utc","observed_utc","payload"}:
            raise ValueError("Malformed history")
        slot=planner_timestamp(row["slot_utc"]);obs=planner_timestamp(row["observed_utc"])
        if (slot!=obs.replace(minute=0,second=0,microsecond=0) or slot>current
            or obs>read_at+timedelta(seconds=30) or (last is not None and slot>=last)):
            raise ValueError("Invalid observation sequence")
        monitor25_validate(row["payload"])
        by_slot[slot]=(obs,row["payload"])
        last=slot
    earliest=min(by_slot,default=None)
    timeline=[];saved=[];groups={};unknown_entries=0
    covered=complete_saved=missing=outside=entries=verified=source_pass=0
    for i in range(hours):
        slot=current-timedelta(hours=i)
        item=by_slot.get(slot)
        completed=i>0
        if completed:
            if earliest is not None and slot>=earliest:
                covered+=1
                if item:complete_saved+=1
                else:missing+=1
            else:outside+=1
        if item:
            obs,p=item
            candidates=[r for r in p["decisions"] if r["decision"]=="ENTRY_REVIEW"]
            names=", ".join(r["asset"] for r in candidates)
            saved.append({"slot":slot,"observed":obs,"payload":p,"candidates":names})
            entries+=p["entries"];verified+=int(p["context"]);source_pass+=int(p["source_ok"])
            timeline.append({"slot":slot,"observed":obs,"state":"SAVED","payload":p,"candidates":names})
            for r in candidates:
                # Swing observations are immutable by asset + original target.
                # Macro does not have a forward target; use the candle origin.
                basis="Macro candle" if r["asset"]=="BTC/USD" else "Original target UTC"
                evidence=r["origin"] if r["asset"]=="BTC/USD" else r["target"]
                if evidence is None:
                    unknown_entries+=1;continue
                key=(r["asset"],basis,evidence)
                g=groups.setdefault(key,{"Asset":r["asset"],"Evidence type":basis,"Evidence":evidence,
                    "Reviewed snapshots":0,"first":obs,"last":obs})
                g["Reviewed snapshots"]+=1
                g["first"]=min(g["first"],obs);g["last"]=max(g["last"],obs)
        else:
            state="CURRENT HOUR OPEN" if not completed else (
                "NO SAVED RECORD" if earliest is not None and slot>=earliest else "OUTSIDE RETURNED HISTORY")
            timeline.append({"slot":slot,"observed":None,"state":state,"payload":None,"candidates":None})
    distinct=sorted(groups.values(),key=lambda r:(r["last"],r["Asset"]),reverse=True)
    return dict(timeline=timeline,saved=saved,covered=covered,complete_saved=complete_saved,
        missing=missing,outside=outside,entries=entries,verified=verified,source_pass=source_pass,
        distinct=distinct,unknown_entries=unknown_entries,earliest=earliest,current=current)


def history27_display_time(value,local=False):
    if value is None:return "—"
    return value.astimezone(HISTORY27_ZONE if local else timezone.utc).strftime("%Y-%m-%d %H:%M:%S %Z")


def history27_load(credentials):
    """Exactly the existing Step 25 account-scoped read; share its session cache."""
    if not journal_access(credentials):raise ValueError("Desk access expired")
    ref=read_paper("journal_identity",*credentials)
    rows=Monitor25ReadDB().read(ref)
    if read_paper("journal_identity",*credentials)!=ref or not journal_access(credentials):
        raise ValueError("Account or access changed")
    return {"binding":account_binding(credentials),"rows":rows,"read_at":datetime.now(timezone.utc)}


def show_strategy_history_explorer(credentials):
    with st.expander("Step 27 · Shadow decision history explorer (READ ONLY)",expanded=False):
        st.caption("Inspect exact saved hourly decisions and coverage. Reuses the Step 25 read-only evidence (up to 48 saved snapshots); no model reruns, new database records, scheduler changes or orders.")
        if st.button("Load / refresh saved decision evidence",use_container_width=True,key="history27_read"):
            st.session_state.pop(MON25_STATE,None)
            try:st.session_state[MON25_STATE]=history27_load(credentials)
            except Exception:st.error("Saved evidence unavailable. Verify desk access and the Step 25 reader.")
        h=st.session_state.get(MON25_STATE);now=datetime.now(timezone.utc)
        if (not isinstance(h,dict) or h.get("binding")!=account_binding(credentials)
            or not journal_access(credentials) or not prep_current_time(h.get("read_at"),now,timedelta(minutes=5))):
            st.info("Load saved evidence here or in Step 25. No automatic requests.");return
        if not h["rows"]:
            st.info("No saved observations returned. No coverage or decisions inferred.");return
        hours=st.selectbox("UTC-hour window (includes current hour)",[24,48],key="history27_hours")
        try:r=history27_report(h["rows"],h["read_at"],hours)
        except Exception:
            st.error("Saved evidence inconsistent. Reload; no historical decisions inferred.");return
        a,b,c,d=st.columns(4)
        card(a,"Completed hours recorded",f"{r['complete_saved']} / {r['covered']}",GREEN if r["covered"] and not r["missing"] else AMBER,"Within returned history span")
        card(b,"Missing completed slots",str(r["missing"]),AMBER if r["missing"] else GRAY,"No saved record; cause unknown")
        card(c,"Hourly entry reviews",str(r["entries"]),BLUE,"Repeated historical reviews")
        card(d,"Distinct entry evidence",str(len(r["distinct"])),PURPLE,"Asset + original target or Macro candle")
        st.caption(f"Evidence read {history27_display_time(h['read_at'])} ({history27_display_time(h['read_at'],True)}). "
                   f"{r['outside']} completed hour(s) before earliest returned history excluded from coverage. The current hour is not counted as missing. "
                   "A recorded blocked observation still counts as recorded. Coverage is not scheduler uptime or strategy performance.")
        if r["unknown_entries"]:
            st.warning(f"{r['unknown_entries']} entry review(s) have no source identity in saved evidence; excluded from the distinct count.")
        if r["saved"]:
            st.caption(f"Recorded snapshots in selected window: {len(r['saved'])} · context verified: {r['verified']} · source gate PASS: {r['source_pass']}. Counts include a saved current-hour observation when present.")
            st.markdown("**Inspect exact historical observation**")
            only=st.checkbox("Only observations with entry reviews",key="history27_only_entries")
            options=[x for x in r["saved"] if not only or x["payload"]["entries"]]
            if options:
                lookup={x["slot"].isoformat():x for x in options}
                def label(key):
                    x=lookup[key]
                    return f"{history27_display_time(x['observed'],True)} · {x['payload']['entries']} entry review(s)"
                selected=st.selectbox("Saved observation (Los Angeles time)",list(lookup),format_func=label,key="history27_selected")
                x=lookup[selected];p=x["payload"]
                st.caption(f"Observed {history27_display_time(x['observed'])} · context {'VERIFIED' if p['context'] else 'BLOCKED'} · source gate {'PASS' if p['source_ok'] else 'BLOCKED'} · {p['policy']}")
                if p["blocked_gates"]:st.warning("Recorded blocks: "+" · ".join(p["blocked_gates"]))
                if x["candidates"]:st.success("Historical ENTRY_REVIEW: "+x["candidates"]+" · not actionable now.")
                else:st.info("No entry reviews in this saved observation.")
                analytics_table([{"Asset":q["asset"],"Signal":q["signal"],"Inventory":q["inventory"],"Decision":q["decision"],
                    "Source origin":q["origin"],"Original target UTC":q["target"]} for q in p["decisions"]])
            else:st.info("No entry-review snapshots in this window.")
        st.markdown("**Hourly observation coverage & recorded candidates**")
        analytics_table([{"Slot UTC":history27_display_time(x["slot"]),"Slot Los Angeles":history27_display_time(x["slot"],True),
            "Observed UTC":history27_display_time(x["observed"]),"Record":x["state"],
            "Context":("VERIFIED" if x["payload"]["context"] else "BLOCKED") if x["payload"] else None,
            "Source gate":("PASS" if x["payload"]["source_ok"] else "BLOCKED") if x["payload"] else None,
            "Entry reviews":x["payload"]["entries"] if x["payload"] else None,
            "Recorded entry assets":x["candidates"] or None} for x in r["timeline"]])
        st.markdown("**Distinct recorded entry evidence**")
        if r["distinct"]:
            analytics_table([{**{k:v for k,v in g.items() if k not in ("first","last")},
                "First seen UTC":history27_display_time(g["first"]),"Last seen UTC":history27_display_time(g["last"])} for g in r["distinct"]])
        else:st.info("No identifiable entry-review evidence in the selected window.")
        st.caption("Multiple hourly reviews of the same target or Macro candle count once in this grouped table. No consolidation into trades, returns or probabilities.")
        st.markdown("**Asset decision timeline**")
        asset=st.selectbox("Inspect asset",list(MON25_ASSETS),key="history27_asset")
        asset_rows=[]
        for x in r["timeline"]:
            q=next((q for q in x["payload"]["decisions"] if q["asset"]==asset),None) if x["payload"] else None
            asset_rows.append({"Slot UTC":history27_display_time(x["slot"]),"Observed UTC":history27_display_time(x["observed"]),
                "Record":x["state"],"Signal":q["signal"] if q else None,"Inventory":q["inventory"] if q else None,
                "Decision":q["decision"] if q else None,"Origin":q["origin"] if q else None,"Original target UTC":q["target"] if q else None})
        analytics_table(asset_rows)
        st.warning("Historical research evidence only. No saved observation can authorize a current entry, exit, ownership change or broker submission. Gaps are never backfilled.")


# Step 28: join saved ENTRY_REVIEW evidence to immutable Step 13 outcomes.
# Read-only, bounded by existing 14-day monitor retention. No simulated
# portfolio, no live quotes, strategy ownership or execution.
OUTCOME28_STATE="_alpaca_shadow_entry_outcomes"


def outcome28_validate_history(raw,now):
    if not isinstance(raw,dict) or set(raw)!={"as_of","slot_count","first_slot","last_slot","entry_count","entries"}:
        raise ValueError("Malformed entry evidence")
    asof=planner_timestamp(raw["as_of"])
    if not prep_current_time(asof,now,timedelta(minutes=5)):raise ValueError("History read timestamp invalid")
    hour=asof.replace(minute=0,second=0,microsecond=0)
    floor=hour-timedelta(hours=335)
    n=raw["slot_count"];count=raw["entry_count"];rows=raw["entries"]
    if (type(n) is not int or not 0<=n<=336 or type(count) is not int or not 0<=count<=4*n
        or not isinstance(rows,list) or len(rows)!=count):raise ValueError("Invalid bounded evidence counts")
    if n:
        first=planner_timestamp(raw["first_slot"]);last=planner_timestamp(raw["last_slot"])
        if (not floor<=first<=last<=hour or first!=first.replace(minute=0,second=0,microsecond=0)
            or last!=last.replace(minute=0,second=0,microsecond=0)
            or n>int((last-first).total_seconds()//3600)+1
            or (n==1)!=(first==last)):
            raise ValueError("Invalid history bounds")
    else:
        if raw["first_slot"] is not None or raw["last_slot"] is not None:raise ValueError("Empty history bounds")
        first=last=None
    seen=set();by_slot={};validated=[]
    for row in rows:
        if (not isinstance(row,dict) or set(row)!={"slot_utc","observed_utc","policy","context","source_ok","asset","signal","inventory","decision","origin","target"}
            or row["policy"]!=MON25_POLICY or row["context"] is not True or row["source_ok"] is not True
            or row["asset"] not in MON25_ASSETS or row["signal"]!="ENTRY" or row["inventory"]!="FLAT"
            or row["decision"]!="ENTRY_REVIEW"):
            raise ValueError("Invalid recorded entry evidence")
        slot=planner_timestamp(row["slot_utc"]);obs=planner_timestamp(row["observed_utc"]);asset=row["asset"]
        if (not first<=slot<=last or slot!=obs.replace(minute=0,second=0,microsecond=0)
            or obs>asof+timedelta(seconds=30) or (slot,asset) in seen):
            raise ValueError("Duplicate or invalid historical entry")
        seen.add((slot,asset))
        same=by_slot.setdefault(slot,{"observed":obs,"count":0,"swing":0})
        same["count"]+=1;same["swing"]+=int(asset!="BTC/USD")
        if same["observed"]!=obs or same["count"]>4 or same["swing"]>3:
            raise ValueError("Invalid entry slot")
        origin=row["origin"];target=row["target"]
        if origin is not None:
            if not isinstance(origin,str) or not re.fullmatch(r"\d{4}-\d{2}-\d{2}",origin):raise ValueError("Invalid origin")
            origin=date.fromisoformat(origin)
        if target is not None:
            if not isinstance(target,str) or not re.fullmatch(r"\d{4}-\d{2}-\d{2} \d{2}:\d{2}:\d{2}",target):raise ValueError("Invalid original target")
            target=datetime.fromisoformat(target).replace(tzinfo=timezone.utc)
        validated.append({"asset":asset,"origin":origin,"target":target,"observed":obs,"slot":slot})
    if len(by_slot)>n:raise ValueError("Entry slots exceed saved history")
    return dict(asof=asof,slots=n,first=first,last=last,entries=validated)


def outcome28_forward_rows(observations,evaluations,now):
    """Validate entire bounded source read, including endpoint chronology."""
    planner_latest_observations(observations,now)
    if not isinstance(evaluations,list) or len(evaluations)>300:raise ValueError("Invalid evaluation coverage")
    obsmap={};targets={};origins=set()
    for row in observations:
        asset=row["symbol"];origin=date.fromisoformat(row["origin_day"]);target_day=date.fromisoformat(row["target_day"])
        end_day=date.fromisoformat(row["end_day"])
        issued=planner_timestamp(row["issued_at"]);observed=planner_timestamp(row["observed_at"])
        target=planner_timestamp(row["target_open_at"]);end=planner_timestamp(row["end_open_at"])
        complete=planner_timestamp(row["end_close_at"])
        close=research_metric_number(row["origin_close"])
        if (not origin<target_day<end_day or not observed<=issued<target<end<complete or
            close is None or not Decimal("1e-12")<=close<=Decimal("1e12") or (asset,origin) in origins):
            raise ValueError("Invalid forward interval")
        if "/" in asset:
            if end_day!=target_day+timedelta(days=1) or end!=target+timedelta(days=1) or complete!=end+timedelta(days=1):
                raise ValueError("Invalid crypto endpoint")
        else:
            if (end_day.weekday()>=5 or (end_day-target_day).days>7
                or end.astimezone(STRATEGY_ET).date()!=end_day or complete.astimezone(STRATEGY_ET).date()!=end_day):
                raise ValueError("Invalid equity endpoint")
        k=(asset,target_day);origins.add((asset,origin))
        v=dict(asset=asset,origin=origin,issued=issued,target_day=target_day,target=target,end=end,complete=complete,
            score=row["v1_score"],v1=row["v1_action"],v2=row["v2_action"],regime=row["v2_regime"])
        if (asset,target) in targets:raise ValueError("Duplicate original target")
        obsmap[k]=v;targets[(asset,target)]=v
    evalmap={}
    for row in evaluations:
        if not isinstance(row,dict) or row.get("experiment")!=PLANNER_EXPERIMENT or row.get("symbol") not in STRATEGY_CORE:
            raise ValueError("Unexpected evaluation evidence")
        k=(row["symbol"],date.fromisoformat(row["target_day"]))
        stamp=planner_timestamp(row["evaluated_at"])
        start=research_metric_number(row["start_open"]);end=research_metric_number(row["end_open"])
        if (k not in obsmap or k in evalmap or not obsmap[k]["complete"]<=stamp<=now or start is None or end is None
            or not Decimal("1e-12")<=start<=Decimal("1e12") or not Decimal("1e-12")<=end<=Decimal("1e12")):
            raise ValueError("Unmatched or invalid immutable evaluation")
        evalmap[k]=dict(start=start,end=end,stamp=stamp)
    return targets,evalmap


def outcome28_report(raw,observations,evaluations,now):
    h=outcome28_validate_history(raw,now)
    targets,evalmap=outcome28_forward_rows(observations,evaluations,now)
    groups={};unidentified=0;macro_reviews=0;macro_days=set()
    for row in h["entries"]:
        if row["asset"]=="BTC/USD":
            macro_reviews+=1
            if row["origin"] is not None:macro_days.add(row["origin"])
            continue
        if row["target"] is None:
            unidentified+=1;continue
        groups.setdefault((row["asset"],row["target"]),[]).append(row)
    result=[]
    for (asset,target),reviews in sorted(groups.items(),key=lambda kv:(kv[0][1],kv[0][0]),reverse=True):
        first=min(x["observed"] for x in reviews);last=max(x["observed"] for x in reviews)
        source=targets.get((asset,target))
        item=dict(asset=asset,target=target,first=first,last=last,reviews=len(reviews),source=source,
            evaluation=None,raw_return=None,net_mark=None,direction=None)
        if source is None:
            item["status"]="NO EXACT SOURCE"
        elif (any(x["origin"]!=source["origin"] or not source["issued"]<=x["observed"]
                  or x["observed"]+timedelta(seconds=30)>=target for x in reviews)
              or source["v1"]!="BUY" or source["v2"]!="BUY"):
            item["status"]="EVIDENCE MISMATCH"
        else:
            ev=evalmap.get((asset,source["target_day"]))
            if ev is None:
                item["status"]="PENDING ENDPOINT" if now<source["complete"] else "AWAITING EVALUATION"
            else:
                ratio=ev["end"]/ev["start"]
                fee,slip=(Decimal(".0025"),Decimal(".001")) if "/" in asset else (Decimal(".001"),Decimal(".0005"))
                item.update(status="EVALUATED",evaluation=ev,raw_return=(ratio-1)*100,
                    net_mark=(ratio/((1+fee)*(1+slip))-1)*100,
                    direction="UP" if ratio>1 else "DOWN" if ratio<1 else "FLAT")
        result.append(item)
    eligible=[x for x in result if x["status"]=="EVALUATED"]
    raw_returns=sorted(x["raw_return"] for x in eligible)
    median=None
    if raw_returns:
        i=len(raw_returns)//2
        median=raw_returns[i] if len(raw_returns)%2 else (raw_returns[i-1]+raw_returns[i])/2
    return dict(history=h,rows=result,macro_reviews=macro_reviews,macro_days=len(macro_days),
        unidentified=unidentified,evaluated=len(eligible),pending=sum(x["status"] in ("PENDING ENDPOINT","AWAITING EVALUATION") for x in result),
        mismatched=sum(x["status"] in ("NO EXACT SOURCE","EVIDENCE MISMATCH") for x in result),
        up=sum(x["direction"]=="UP" for x in eligible),down=sum(x["direction"]=="DOWN" for x in eligible),
        flat=sum(x["direction"]=="FLAT" for x in eligible),median=median)


class Outcome28ReadDB:
    """One read-only RPC and existing Step 13 ledger GET methods."""
    def __init__(self):
        import strategy_shadow_core as shadow
        if shadow.EXPERIMENT!=PLANNER_EXPERIMENT or tuple(shadow.SYMBOLS)!=STRATEGY_CORE:
            raise ValueError("Forward strategy identity mismatch")
        self.shadow=shadow
        self.ledger=shadow.Ledger(journal_secret("SUPABASE_URL"),journal_secret("STRATEGY_SHADOW_SUPABASE_KEY") or journal_secret("SUPABASE_KEY"))
    def history(self,ref):
        if not isinstance(ref,str) or not JOURNAL_REF.fullmatch(ref):raise ValueError("Invalid account")
        url=self.ledger.base+"rpc/strategy_monitor_entry_evidence_read"
        try:
            req=Request(url,headers=self.ledger.headers,method="POST",data=json.dumps({"p_account_ref":ref}).encode())
            with build_opener(NoRedirect()).open(req,timeout=15) as response:
                if response.geturl()!=url:raise ValueError("Unexpected database URL")
                body=response.read(MAX_RESPONSE_BYTES+1)
            if len(body)>MAX_RESPONSE_BYTES:raise ValueError("Oversized history response")
            return json.loads(body)
        except Exception:raise RuntimeError("Entry evidence read unavailable.") from None
    def forward(self,since):
        # Evaluation read first, so concurrent append cannot orphan an evaluation.
        ev=self.ledger.read(self.shadow.EVAL,since)
        obs=self.ledger.read(self.shadow.OBS,since)
        return obs,ev


def outcome28_load(credentials):
    if not journal_access(credentials):raise ValueError("Desk access expired")
    started=datetime.now(timezone.utc)
    ref=read_paper("journal_identity",*credentials)
    db=Outcome28ReadDB()
    history=db.history(ref)
    # Prevalidate before reading forward data. Extra two calendar days cover
    # timezone conversion and the entire 14-day observed-slot window.
    outcome28_validate_history(history,datetime.now(timezone.utc))
    obs,ev=db.forward(started.date()-timedelta(days=16))
    if read_paper("journal_identity",*credentials)!=ref or not journal_access(credentials):
        raise ValueError("Account or access changed")
    finished=datetime.now(timezone.utc)
    if not risk_snapshot_fresh(started,finished,finished):raise ValueError("Read window expired")
    r=outcome28_report(history,obs,ev,finished)
    return dict(binding=account_binding(credentials),started=started,finished=finished,report=r)


def outcome28_pct(value):
    return None if value is None else f"{value:+.2f}%"


def show_strategy_entry_outcomes(credentials):
    with st.expander("Step 28 · Forward entry outcome audit (READ ONLY)",expanded=False):
        st.caption("Links distinct historical Swing ENTRY_REVIEW targets to their exact immutable Step 13 observations and evaluated open-to-next-open intervals. Uses the existing 14-day Step 25 retention; no new storage, signal issuance, broker orders, or portfolio simulation.")
        if st.button("Load / match recorded entry outcomes",use_container_width=True,key="outcome28_load"):
            st.session_state.pop(OUTCOME28_STATE,None)
            try:
                with st.spinner("Reading retained entry evidence and immutable forward evaluations…"):
                    st.session_state[OUTCOME28_STATE]=outcome28_load(credentials)
            except Exception:
                st.error("Entry outcome audit could not be verified. Check the Step 28 read RPC, Step 13 ledger and account access. No writes attempted.")
        h=st.session_state.get(OUTCOME28_STATE);now=datetime.now(timezone.utc)
        if (not isinstance(h,dict) or h.get("binding")!=account_binding(credentials) or not journal_access(credentials)
            or not risk_snapshot_fresh(h.get("started"),h.get("finished"),now)):
            st.session_state.pop(OUTCOME28_STATE,None)
            st.info("Load fresh saved evidence. No automatic requests.");return
        r=h["report"];hist=r["history"]
        a,b,c,d=st.columns(4)
        card(a,"Distinct Swing entry targets",str(len(r["rows"])),BLUE,"One asset + original target")
        card(b,"Evaluated targets",str(r["evaluated"]),GREEN if r["evaluated"] else GRAY,"Exact Step 13 match")
        card(c,"Awaiting outcome",str(r["pending"]),AMBER if r["pending"] else GRAY,"Endpoint pending or not saved")
        card(d,"Evidence issues",str(r["mismatched"]+r["unidentified"]),RED if r["mismatched"]+r["unidentified"] else GRAY,"Unmatched targets / unidentified reviews")
        st.caption(f"Read {history27_display_time(h['finished'])} · {hist['slots']} retained hourly snapshots · {len(hist['entries'])} hourly entry reviews. "
            f"History window {history27_display_time(hist['first'])} to {history27_display_time(hist['last'])}. Old records age out under the existing Step 25 retention.")
        if r["macro_reviews"]:
            st.info(f"Excluded {r['macro_reviews']} Macro entry review(s) across {r['macro_days']} identifiable candle day(s). Macro BTC has no comparable Step 13 Swing target.")
        if r["unidentified"]:st.warning(f"{r['unidentified']} Swing entry review(s) had no original target, so cannot be grouped or evaluated.")
        if not r["rows"]:
            st.info("No identifiable Swing entry target in retained history. No results inferred.");return
        if r["evaluated"]:
            x,y,z=st.columns(3)
            card(x,"Up / down / flat",f"{r['up']} / {r['down']} / {r['flat']}",BLUE,"Distinct evaluated BUY-agreement targets")
            card(y,"Median raw interval",outcome28_pct(r["median"]),GREEN if r["median"]>=0 else RED,"Not a portfolio return")
            card(z,"Evaluation sample",str(r["evaluated"]),GRAY,"Correlated, short-horizon observations")
            st.caption("Directional results are descriptive only. The sample is selected by recorded entry reviews, may overlap across assets, is not an independent win rate, and does not establish strategy profitability.")
        else:st.info("No matched evaluated outcome yet. Pending rows are not wins, losses or zero returns.")
        st.markdown("**Distinct Swing entry targets and outcomes**")
        status_options=["All","Evaluated","Pending","Evidence issues"]
        chosen=st.selectbox("Outcome filter",status_options,key="outcome28_filter")
        rows=[v for v in r["rows"] if chosen=="All" or (chosen=="Evaluated" and v["status"]=="EVALUATED") or
            (chosen=="Pending" and v["status"] in ("PENDING ENDPOINT","AWAITING EVALUATION")) or
            (chosen=="Evidence issues" and v["status"] in ("NO EXACT SOURCE","EVIDENCE MISMATCH"))]
        if rows:
            analytics_table([{"Asset":v["asset"],"Target Los Angeles":history27_display_time(v["target"],True),
                "Target UTC":history27_display_time(v["target"]),"Hourly reviews":v["reviews"],
                "First review (LA)":history27_display_time(v["first"],True),"Last review (LA)":history27_display_time(v["last"],True),
                "V1 / V2":f"{v['source']['v1']} / {v['source']['v2']}" if v["source"] else None,
                "Evaluation status":v["status"],"Endpoint completes (LA)":history27_display_time(v["source"]["complete"],True) if v["source"] else None,
                "Raw open-to-open %":outcome28_pct(v["raw_return"]),"After modeled entry costs %":outcome28_pct(v["net_mark"]),"Direction":v["direction"]} for v in rows])
            keys=[(v["asset"],v["target"]) for v in rows]
            selected=st.selectbox("Inspect exact target evidence",keys,
                format_func=lambda k:f"{k[0]} · {history27_display_time(k[1],True)}",key="outcome28_inspect")
            v=next(x for x in rows if (x["asset"],x["target"])==selected)
            src=v["source"];ev=v["evaluation"]
            if src is not None:
                analytics_table([{"Evidence":"Signal origin","Value":src["origin"].isoformat()},
                    {"Evidence":"Original signal issued (UTC)","Value":history27_display_time(src["issued"])},
                    {"Evidence":"Original target open (UTC)","Value":history27_display_time(src["target"])},
                    {"Evidence":"Next scheduled open (UTC)","Value":history27_display_time(src["end"])},
                    {"Evidence":"Endpoint bar completes (UTC)","Value":history27_display_time(src["complete"])},
                    {"Evidence":"V1 score / V2 regime","Value":f"{src['score']} / {src['regime']}"},
                    {"Evidence":"Saved evaluated UTC","Value":history27_display_time(ev["stamp"]) if ev else "—"},
                    {"Evidence":"Target research open (USD)","Value":str(ev["start"]) if ev else "—"},
                    {"Evidence":"Next research open (USD)","Value":str(ev["end"]) if ev else "—"}])
            else:st.info("No exact matching Step 13 source for this target.")
        else:st.info("No targets in this filter.")
        st.caption("An evaluated return compares the original target open to the next scheduled session open. Equity opens are provider-adjusted research proxies. The cost-adjusted mark uses Step 13 entry fee/slippage only, not a sell or realized P/L. No actual fill, price quote, quantity or account return is inferred.")
        st.warning("Historical research only. Neither an ENTRY_REVIEW nor a positive outcome grants execution, position ownership or exit authority. No missing outcome is reconstructed.")


# Step 29: one explicit, non-authorizing readiness review. Reuses established
# read-only sources and policy functions; no execution path, new tables or jobs.
READY29_STATE="_alpaca_readiness_review"


def readiness29_load(credentials):
    """Collect independent evidence in a bounded, same-account read window.

    A failed subsystem remains unavailable; it is not reported as an empty
    ledger or passed gate. Step 24 owns the account/risk/source checks.
    """
    if not journal_access(credentials):raise ValueError("Unlock the desk first")
    started=datetime.now(timezone.utc)
    ref=read_paper("journal_identity",*credentials)
    if not isinstance(ref,str) or not JOURNAL_REF.fullmatch(ref):raise ValueError("Account identity unavailable")
    decision=monitor=history=observations=evaluations=None
    monitor_at=None;issues=[]
    flags_start=fill_audit_flags_off()
    try:
        decision=decision24_load(credentials)
    except Exception:
        issues.append("Step 24 account / research review unavailable")
    if decision is not None and (decision.get("ref")!=ref or decision.get("binding")!=account_binding(credentials)):
        raise ValueError("Paper account identity changed")
    try:
        monitor=Monitor25ReadDB().read(ref)
        monitor_at=datetime.now(timezone.utc)
        history27_report(monitor,monitor_at,24)
    except Exception:
        monitor=monitor_at=None;issues.append("Step 25 / 27 monitoring history unavailable")
    try:db=Outcome28ReadDB()
    except Exception:db=None
    if db is not None:
        try:
            history=db.history(ref)
            outcome28_validate_history(history,datetime.now(timezone.utc))
        except Exception:
            history=None;issues.append("Step 28 retained entry evidence unavailable")
        try:
            observations,evaluations=db.forward(started.date()-timedelta(days=16))
            outcome28_forward_rows(observations,evaluations,datetime.now(timezone.utc))
        except Exception:
            observations=evaluations=None;issues.append("Step 13 immutable forward evidence unavailable")
    else:
        issues.extend(["Step 28 retained entry evidence unavailable","Step 13 immutable forward evidence unavailable"])
    if read_paper("journal_identity",*credentials)!=ref or not journal_access(credentials):
        raise ValueError("Account or desk access changed")
    finished=datetime.now(timezone.utc)
    if not risk_snapshot_fresh(started,finished,finished):
        raise ValueError("Review exceeded five-minute read window")
    flags_end=fill_audit_flags_off()
    return dict(binding=account_binding(credentials),ref=ref,started=started,finished=finished,
        flags_off=flags_start is True and flags_end is True,decision=decision,
        monitor=monitor,monitor_at=monitor_at,history=history,observations=observations,
        evaluations=evaluations,issues=issues)


def readiness29_forward(observations,evaluations,now):
    """Summarize actual Step 13 ledger coverage, not model performance."""
    targets,evalmap=outcome28_forward_rows(observations,evaluations,now)
    rows=[]
    for asset in STRATEGY_CORE:
        items=[v for (symbol,_),v in targets.items() if symbol==asset]
        matched=[v for v in items if (asset,v["target_day"]) in evalmap]
        pending=[v for v in items if (asset,v["target_day"]) not in evalmap]
        closed=sum(v["complete"]<=now for v in pending)
        rows.append({"Asset":asset,"Saved intervals":len(items),"Evaluated":len(matched),
            "Endpoint pending":len(pending)-closed,"Awaiting saved evaluation":closed,
            "Latest target UTC":history27_display_time(max((v["target"] for v in items),default=None))})
    return dict(rows=rows,assets=sum(x["Saved intervals"]>0 for x in rows),total=len(targets),
        evaluated=len(evalmap),pending=sum(x["Endpoint pending"] for x in rows),
        awaiting=sum(x["Awaiting saved evaluation"] for x in rows))


def readiness29_report(data,now,flags_now):
    if (not isinstance(data,dict) or type(flags_now) is not bool
        or type(data.get("flags_off")) is not bool
        or not risk_snapshot_fresh(data.get("started"),data.get("finished"),now)):
        raise ValueError("Stale or invalid readiness snapshot")
    rows=[];next_steps=[];issues=list(data["issues"])
    def add(area,name,state,detail):
        rows.append({"Area":area,"Check":name,"Status":state,"Evidence":detail})
    def check(area,name,ok,detail):
        if type(ok) is not bool:raise ValueError("Invalid check state")
        add(area,name,"VERIFIED" if ok else "BLOCKED",detail)
    flags_ok=data["flags_off"] and flags_now
    check("Safety","Execution flags explicitly OFF",flags_ok,
        "Both manual and supervised flags OFF throughout the read and at this interaction." if flags_ok
        else "At least one flag was not explicitly OFF during the review or is not OFF now.")
    if not flags_ok:next_steps.append("Keep both manual and supervised paper execution flags explicitly OFF; reload the review.")
    decision=data.get("decision");base=decision_result=source=None
    operations="UNAVAILABLE";policy="UNAVAILABLE"
    if decision is not None:
        try:
            if (decision.get("binding")!=data["binding"] or
                not risk_snapshot_fresh(decision.get("started"),decision.get("finished"),now)):
                raise ValueError("Account snapshot invalid")
            candidate=decision24_build(decision,planner_inputs(10,500,500),now,flags_ok)
            base_candidate=portfolio_risk_review(decision["snapshot"],10,[],now)
            if (not isinstance(decision["ownership_rows"],list) or
                any(x.get("Strategy sell-eligible qty")!="0" for x in decision["ownership_rows"])):
                raise ValueError("Unexpected ownership state")
            for key in ("exact","rehearsal_saved"):
                if type(decision[key]) is not bool:raise ValueError("Invalid audit check")
            if (not isinstance(decision["counts"],dict) or set(decision["counts"])!={"orders","fills","fees"} or
                any(type(x) is not int or x<0 for x in decision["counts"].values())):
                raise ValueError("Invalid audit counts")
            decision_result=candidate;base=base_candidate
        except Exception:
            issues.append("Step 24 review could not be revalidated")
        try:
            source=source26_report(decision["macro"],decision["swing"],now)
        except Exception:
            issues.append("Step 26 source diagnostic could not be revalidated")
    if decision_result is not None:
        stopped=all(decision[k]=="STOPPED" for k in ("control_mode","gateway_mode","supervised_mode"))
        base_ok=bool(base["metrics"] is not None and base["checks"] and all(ok for _,ok,_ in base["checks"]))
        policy_ok=bool(decision_result["risk"]["metrics"] is not None and decision_result["risk"]["checks"]
                       and all(ok for _,ok,_ in decision_result["risk"]["checks"]) and not decision_result["plan"]["blocked"])
        proposal_count=len(decision_result["plan"]["proposals"])
        check("Safety","Step 17 / 20 / 21 controls stopped",stopped,
            " / ".join(str(decision[k]) for k in ("control_mode","gateway_mode","supervised_mode"))+" · as read")
        check("Reconciliation","Step 22 exact saved and current evidence",decision["exact"],
            f"{decision['counts']['orders']} terminal orders / {decision['counts']['fills']} fills / {decision['counts']['fees']} fees; exact gate also checks unresolved tests and open orders.")
        check("Reconciliation","Step 23 ownership rehearsal saved",decision["rehearsal_saved"],
            "Fictional ledger only; never grants actual ownership.")
        check("Portfolio","Step 14 current account limits",base_ok,
            "All zero-new-buy policy checks." if base_ok else "One or more current account policy checks blocked or unavailable.")
        check("Portfolio","Step 24 review context",decision_result["context"],
            "Existing reconciliation, control, freshness and complete holdings conditions.")
        policy="BLOCKED" if not policy_ok else "VERIFIED" if proposal_count else "NO BATCH"
        add("Portfolio","Step 14 hypothetical candidate batch",policy,
            f"{proposal_count} proposed / {decision_result['entry_count']} entry reviews; fixed Step 25 $500 / $500 and 10% / 10% policy. No broker order.")
        add("Ownership","Actual strategy-owned sell authority","NOT IMPLEMENTED",
            "All current inventory remains unassigned; zero strategy sell-eligible quantity.")
        operations="VERIFIED" if all((flags_ok,stopped,decision["exact"],decision["rehearsal_saved"],
            base_ok,decision_result["context"])) else "BLOCKED"
        if not stopped:next_steps.append("Inspect Steps 17, 20 and 21; verify stopped controls and resolve outstanding tests.")
        if not decision["exact"]:next_steps.append("Reconcile exact saved order, fill, fee and position evidence in Step 22.")
        if not decision["rehearsal_saved"]:next_steps.append("Verify the saved synthetic ownership rehearsal in Step 23.")
        if not base_ok or not policy_ok:next_steps.append("Inspect Step 14 policy checks and Step 24 candidate-batch restrictions; do not bypass a block.")
    else:
        for area,name in (("Safety","Step 17 / 20 / 21 controls"),("Reconciliation","Step 22 exact saved evidence"),
                ("Reconciliation","Step 23 rehearsal"),("Portfolio","Step 14 current and hypothetical checks"),("Portfolio","Step 24 review context")):
            add(area,name,"UNAVAILABLE","Current same-account evidence could not be verified.")
        add("Ownership","Actual strategy-owned sell authority","NOT IMPLEMENTED","No strategy ownership or sell authorization exists in this version.")
        next_steps.append("Reload Step 24 and inspect Steps 14, 17, 20–23 if the account review remains unavailable.")
        if not flags_ok:operations="BLOCKED"
    if source is not None:
        check("Research sources","Step 26 completed Macro BTC candle",source["macro_ok"],
            source["macro_status"]["primary"])
        check("Research sources","Step 13 immutable Swing ledger",source["ledger_ok"],
            "Validated original issued records, not current quotes.")
        if source["ledger_ok"]:
            coverage="OBSERVED" if source["active"] else "WAITING"
            add("Research sources","Swing target coverage",coverage,
                f"{source['active']} / {len(CONTROL_SWING)} future, {source['expired']} passed / too near, {source['missing']} without saved observation.")
            if source["missing"]:next_steps.append("Check missing Step 13 asset observations; never backdate a missed target.")
            if not source["active"]:next_steps.append("Wait for a new original forward target; a passed target is not eligible again.")
        else:add("Research sources","Swing target coverage","UNAVAILABLE","No targets inferred from an invalid or missing ledger.")
        if not source["source_gate"]:next_steps.append("Check Step 26 source diagnostics; no replacement or stale source is assumed.")
    else:
        add("Research sources","Step 26 source checks","UNAVAILABLE","No verified current source diagnostic.")
    monitor=None;monitor_state="UNAVAILABLE";latest_age=None
    if data.get("monitor") is not None:
        try:
            monitor=history27_report(data["monitor"],data["monitor_at"],24)
            if monitor["saved"]:
                latest_age=(now-monitor["saved"][0]["observed"]).total_seconds()/60
                if latest_age>90:monitor_state="STALE"
                elif monitor["missing"]:monitor_state="GAPS"
                elif monitor["outside"] or monitor["covered"]==0:monitor_state="PARTIAL WINDOW"
                else:monitor_state="RECORDED"
            else:monitor_state="NO RECORDS"
        except Exception:
            monitor=None;issues.append("Step 27 monitoring evidence could not be revalidated")
    if monitor is not None:
        add("Monitoring","Last 24 UTC slots (current hour excluded from coverage)",monitor_state,
            f"{monitor['complete_saved']} / {monitor['covered']} covered completed hours; "
            f"{monitor['missing']} missing within span; {monitor['outside']} outside returned span; "
            + (f"latest {max(latest_age,0):.0f} min ago." if latest_age is not None else "no observation available."))
        add("Monitoring","Saved context / source checks","OBSERVED" if monitor["saved"] else "WAITING",
            (f"{monitor['verified']} context verified / {len(monitor['saved'])} saved; "
            f"{monitor['source_pass']} source gate passes / {len(monitor['saved'])} saved (includes current hour if recorded)."))
        if monitor_state in ("STALE","GAPS","NO RECORDS"):next_steps.append("Inspect Step 25/27 and external cron history for stale or missing saved slots; do not backfill.")
        elif monitor_state=="PARTIAL WINDOW":next_steps.append("Continue collecting monitoring history; earlier hours outside the returned span are not counted as failures.")
    else:
        add("Monitoring","Step 25 / 27 recorded coverage","UNAVAILABLE","No monitoring evidence inferred.")
        next_steps.append("Check Step 25/27 history read and scheduler; missing evidence is not an empty history.")
    forward=outcomes=None;outcome_state="UNAVAILABLE"
    if data.get("observations") is not None and data.get("evaluations") is not None:
        try:forward=readiness29_forward(data["observations"],data["evaluations"],now)
        except Exception:issues.append("Step 13 forward evidence could not be revalidated")
    if forward is not None:
        add("Forward research","Step 13 saved forward evidence","OBSERVED" if forward["total"] else "WAITING",
            f"{forward['assets']} / {len(STRATEGY_CORE)} assets, {forward['evaluated']} / {forward['total']} evaluated intervals; "
            f"{forward['pending']} endpoint pending; {forward['awaiting']} awaiting saved evaluation.")
        if forward["awaiting"]:next_steps.append("Check Step 13 evaluator: some completed endpoints still have no saved result.")
    else:
        add("Forward research","Step 13 saved forward evidence","UNAVAILABLE","Cannot verify forward observations and evaluations.")
        next_steps.append("Check the Step 13 immutable ledger and evaluator.")
    if forward is not None and data.get("history") is not None:
        try:outcomes=outcome28_report(data["history"],data["observations"],data["evaluations"],now)
        except Exception:issues.append("Step 28 entry outcome evidence could not be revalidated")
    diversity=None
    if outcomes is not None:
        evaluated=[v for v in outcomes["rows"] if v["status"]=="EVALUATED"]
        diversity=dict(assets=len({x["asset"] for x in evaluated}),days=len({x["source"]["target_day"] for x in evaluated}),
            net_positive=sum(x["net_mark"]>0 for x in evaluated))
        n=len(outcomes["rows"]);problems=outcomes["mismatched"]+outcomes["unidentified"]
        outcome_state="EVIDENCE ISSUES" if problems else "ACCUMULATING" if evaluated else "WAITING"
        add("Forward research","Step 28 distinct Swing entry outcomes",outcome_state,
            f"{outcomes['evaluated']} / {n} evaluated; {outcomes['pending']} pending; "
            f"{outcomes['mismatched']} unmatched targets / {outcomes['unidentified']} unidentified reviews; "
            f"{diversity['assets']} evaluated assets / {diversity['days']} target dates. Macro excluded.")
        if problems:next_steps.append("Inspect Step 28 evidence issues; do not substitute a different target or infer a return.")
        if outcomes["pending"]:next_steps.append("Let outstanding Step 28 original target intervals finish and wait for saved Step 13 evaluations.")
        if not n:next_steps.append("Collect additional distinct Swing entry evidence; no recorded target is not a loss or a win.")
    else:
        add("Forward research","Step 28 distinct Swing entry outcomes","UNAVAILABLE","No outcomes inferred.")
        next_steps.append("Reload Step 28 and verify its exact immutable evidence matches.")
    add("Research validation","Prospective strategy effectiveness","NOT ESTABLISHED",
        "No independently established promotion threshold, portfolio return, live fill evidence, or statistically validated edge. Retained intervals may overlap.")
    add("Execution","Strategy order submission","DISABLED BY DESIGN","No strategy execution or ownership route added by this scorecard.")
    next_steps.append("Continue prospective research. Review outcomes across additional distinct assets and target dates before defining a separate paper-only validation plan.")
    return dict(rows=rows,operations=operations,policy=policy,flags_ok=flags_ok,decision=decision_result,
        base=base,source=source,monitor=monitor,monitor_state=monitor_state,forward=forward,outcomes=outcomes,
        outcome_state=outcome_state,diversity=diversity,issues=list(dict.fromkeys(issues)),
        next_steps=list(dict.fromkeys(next_steps)))


def show_strategy_readiness(credentials):
    with st.expander("Step 29 · Strategy readiness scorecard (REVIEW ONLY)",expanded=False):
        st.caption("Explicit same-account review of existing Steps 13–28 evidence. No readiness score, trade approval, new signal, ownership assignment, database write or execution route.")
        if st.button("Load / refresh readiness scorecard",use_container_width=True,key="ready29_load"):
            st.session_state.pop(READY29_STATE,None)
            try:
                with st.spinner("Rechecking account, controls, research and retained evidence…"):
                    st.session_state[READY29_STATE]=readiness29_load(credentials)
            except Exception:
                st.error("Readiness review unavailable or access changed. No data written; no order attempted.")
        h=st.session_state.get(READY29_STATE);now=datetime.now(timezone.utc)
        if (not isinstance(h,dict) or h.get("binding")!=account_binding(credentials)
            or not journal_access(credentials) or not risk_snapshot_fresh(h.get("started"),h.get("finished"),now)):
            st.session_state.pop(READY29_STATE,None)
            st.info("Load a fresh review. No background requests.");return
        try:r=readiness29_report(h,now,fill_audit_flags_off())
        except Exception:
            st.session_state.pop(READY29_STATE,None);st.error("Readiness evidence inconsistent; reload. No orders sent.");return
        a,b,c,d=st.columns(4)
        card(a,"Operational context",r["operations"],GREEN if r["operations"]=="VERIFIED" else RED,
            "Account, risk, controls and reconciliation only")
        card(b,"Monitoring evidence",r["monitor_state"],GREEN if r["monitor_state"]=="RECORDED" else AMBER,
            "Latest saved shadow coverage, not uptime")
        out=r["outcomes"]
        card(c,"Evaluated Swing entries",f"{out['evaluated']} / {len(out['rows'])}" if out is not None else "UNAVAILABLE",BLUE if out and out["evaluated"] else GRAY,
            r["outcome_state"]+" · distinct original targets")
        card(d,"Strategy execution","DISABLED",RED,"No strategy order or ownership route")
        st.caption(f"Read {history27_display_time(h['started'],True)} – {history27_display_time(h['finished'],True)}. "
            "Separate non-atomic reads, five-minute cache checked on interaction; a cached STOPPED status is not a current broker or database guarantee.")
        if not r["flags_ok"]:st.error("Safety configuration blocked: both execution flags must explicitly be OFF. This panel cannot change any control.")
        if r["issues"]:st.warning("Unavailable / invalid evidence: "+" · ".join(r["issues"]))
        st.markdown("**Readiness checklist**")
        analytics_table(r["rows"])
        if out is not None:
            x,y,z=st.columns(3);v=r["diversity"]
            card(x,"Distinct evaluated assets",str(v["assets"]),BLUE,"Step 28 evaluated items only")
            card(y,"Distinct evaluated target dates",str(v["days"]),BLUE,"Original Step 13 target days")
            card(z,"Positive after entry costs",f"{v['net_positive']} / {out['evaluated']}" if out["evaluated"] else "—",GRAY,
                "Descriptive marks, not realized P/L or win rate")
            if out["evaluated"]:
                st.caption("Raw interval median "+outcome28_pct(out["median"])+". Models include entry costs only; overlapping asset/date observations are not independent trades.")
            else:st.info("No matched evaluated entry evidence yet. Pending outcomes are not zero returns.")
        if r["forward"] is not None:
            with st.expander("Step 13 forward evidence coverage by asset"):
                st.caption("Existing bounded target-day query (UTC read date minus 16 days through all recorded future targets). Not a portfolio performance summary.")
                analytics_table(r["forward"]["rows"])
        if r["base"] is not None:
            with st.expander("Step 14 current-account policy checks"):
                analytics_table([{"Check":k,"Result":"PASS" if ok else "BLOCK","Evidence":v} for k,ok,v in r["base"]["checks"]])
        st.markdown("**What remains to verify**")
        for task in r["next_steps"]:st.markdown("- "+task)
        st.warning("Research readiness is not investment or execution readiness. No amount of passing checks here enables submissions, ownership assignment or sells. Strategy effectiveness and a future paper execution validation plan remain separate.")


# Step 30: descriptive first-recorded same-target cohort replay. No
# continuous portfolio, position sizing, broker execution, persistence or jobs.
BATCH30_STATE="_alpaca_shadow_batch_outcomes"
BATCH30_BUDGET=Decimal("500")
BATCH30_MODEL="FIRST_SAVED_TARGET_COHORT_V1"


def batch30_member_mark(item):
    """Fixed fictional budget; identical Step 13 fee/slippage assumptions,
    with an additional hypothetical exit at the same next-open research mark.
    This exit is NOT a recorded strategy SELL signal or a real fill.
    """
    if item["status"]!="EVALUATED" or item["evaluation"] is None:return None
    ev=item["evaluation"]
    fee,slip=(Decimal(".0025"),Decimal(".001")) if "/" in item["asset"] else (Decimal(".001"),Decimal(".0005"))
    with localcontext() as ctx:
        ctx.prec=60
        ratio=ev["end"]/ev["start"]
        gross=BATCH30_BUDGET*ratio
        entry_mark=gross/((1+slip)*(1+fee))
        exit_cash=entry_mark*(1-slip)*(1-fee)
        return dict(gross_pl=gross-BATCH30_BUDGET,net_pl=exit_cash-BATCH30_BUDGET,
            cost_drag=gross-exit_cash,raw_pct=(ratio-1)*100,
            net_pct=(exit_cash/BATCH30_BUDGET-1)*100)


def batch30_report(raw,observations,evaluations,now):
    """Apply a fixed retrospective research definition to immutable evidence.

    One cohort per exact Swing target open. Select its earliest retained
    saved ENTRY_REVIEW slot BEFORE consulting returns, and only the assets
    sharing that target in that slot. Later-only assets are not substituted
    or added. Within-slot cross-target candidates and BTC are separate.
    Block if the potential original issuance window crosses the retention
    boundary or if the first cohort's membership/endpoint cannot be verified.
    """
    audit=outcome28_report(raw,observations,evaluations,now)
    targets,_=outcome28_forward_rows(observations,evaluations,now)
    h=audit["history"]
    floor=h["asof"].replace(minute=0,second=0,microsecond=0)-timedelta(hours=335)
    by_target={};unknown=[]
    for q in h["entries"]:
        if q["asset"]=="BTC/USD":continue
        if q["target"] is None:unknown.append(q);continue
        by_target.setdefault(q["target"],[]).append(q)
    by_key={(x["asset"],x["target"]):x for x in audit["rows"]}
    cohorts=[]
    for target,records in sorted(by_target.items(),reverse=True):
        slot=min(x["slot"] for x in records)
        first=sorted((x for x in records if x["slot"]==slot),key=lambda x:x["asset"])
        names=tuple(x["asset"] for x in first)
        if not 1<=len(names)<=3 or len(set(names))!=len(names):
            raise ValueError("Invalid first-recorded cohort")
        observed=first[0]["observed"]
        items=[by_key[(asset,target)] for asset in names]
        later=tuple(sorted({x["asset"] for x in records}-set(names)))
        source_candidates=[v for (asset,t),v in targets.items() if t==target and asset!="BTC/USD"]
        possible_start=min((x["issued"] for x in source_candidates),default=None)
        selected_sources=[x["source"] for x in items if x["source"] is not None]
        endpoints={(v["end"],v["complete"]) for v in selected_sources}
        valid_members=all(x["status"] in ("EVALUATED","PENDING ENDPOINT","AWAITING EVALUATION") for x in items)
        compatible=(len(selected_sources)==len(items) and len(endpoints)==1)
        # A missing-target review must not silently vanish from the first
        # group. If its slot could precede or be that group's first slot after
        # issuance, its target cannot be ruled out.
        unknown_possible=any(q["slot"]<=slot and (possible_start is None or q["observed"]>=possible_start)
            and q["observed"]<target for q in unknown)
        edge=possible_start is not None and possible_start<floor
        budget=BATCH30_BUDGET*len(items)
        evaluated=sum(x["status"]=="EVALUATED" for x in items)
        end,complete=next(iter(endpoints)) if compatible else (None,None)
        status="";reason=""
        if not valid_members:
            status="EVIDENCE ISSUES";reason="At least one first-slot member lacks an exact verified Step 28 match."
        elif not compatible:
            status="EVIDENCE ISSUES";reason="Selected members do not share one verified next-open and endpoint completion schedule."
        elif unknown_possible:
            status="EVIDENCE ISSUES";reason="An unidentified Swing target could affect first-slot selection or membership."
        elif edge:
            status="RETENTION BOUNDARY";reason="Potential original issuance predates the retained hour cutoff; the first saved group may have aged out."
        elif evaluated==len(items):
            status="EVALUATED";reason="Every selected member has a saved exact open-to-open evaluation."
        elif evaluated:
            status="PARTIAL EVALUATION";reason="Only some selected members have saved results; no batch return."
        elif now<complete:
            status="PENDING ENDPOINT";reason="Endpoint bar has not completed; no return inferred."
        else:
            status="AWAITING EVALUATION";reason="Endpoint completed, but a saved evaluation is still missing."
        admissible=status not in ("EVIDENCE ISSUES","RETENTION BOUNDARY")
        members=[dict(item=x,mark=batch30_member_mark(x) if admissible else None) for x in items]
        gross=net=drag=raw_pct=net_pct=end_cash=None
        if status=="EVALUATED":
            with localcontext() as ctx:
                ctx.prec=60
                gross=sum((x["mark"]["gross_pl"] for x in members),Decimal(0))
                net=sum((x["mark"]["net_pl"] for x in members),Decimal(0))
                drag=gross-net
                raw_pct=gross/budget*100
                net_pct=net/budget*100
                end_cash=budget+net
        cohorts.append(dict(target=target,slot=slot,observed=observed,members=members,names=names,
            later=later,end=end,complete=complete,status=status,reason=reason,budget=budget,evaluated=evaluated,
            reviews=len(records),selected_repeats=sum(x["reviews"]-1 for x in items),
            gross_pl=gross,net_pl=net,cost_drag=drag,raw_pct=raw_pct,net_pct=net_pct,end_cash=end_cash))
    done=[x for x in cohorts if x["status"]=="EVALUATED"]
    returns=sorted(x["net_pct"] for x in done)
    median=None
    if returns:
        i=len(returns)//2
        with localcontext() as ctx:
            ctx.prec=60
            median=returns[i] if len(returns)%2 else (returns[i-1]+returns[i])/2
    blocked=sum(x["status"] in ("EVIDENCE ISSUES","RETENTION BOUNDARY") for x in cohorts)
    return dict(cohorts=cohorts,history=h,retention_floor=floor,evaluated=len(done),
        pending=len(cohorts)-len(done)-blocked,blocked=blocked,unknown=len(unknown),
        macro_reviews=audit["macro_reviews"],selected=sum(len(x["names"]) for x in cohorts),
        later_excluded=sum(len(x["later"]) for x in cohorts),
        positive=sum(x["net_pl"]>0 for x in done),negative=sum(x["net_pl"]<0 for x in done),
        flat=sum(x["net_pl"]==0 for x in done),median=median)


def batch30_load(credentials):
    """Exact same read-only sources as Step 28; no new record or request to trade."""
    if not journal_access(credentials):raise ValueError("Desk access expired")
    started=datetime.now(timezone.utc)
    ref=read_paper("journal_identity",*credentials)
    if not isinstance(ref,str) or not JOURNAL_REF.fullmatch(ref):raise ValueError("Invalid paper identity")
    db=Outcome28ReadDB()
    history=db.history(ref)
    outcome28_validate_history(history,datetime.now(timezone.utc))
    obs,ev=db.forward(started.date()-timedelta(days=16))
    if read_paper("journal_identity",*credentials)!=ref or not journal_access(credentials):
        raise ValueError("Paper account or access changed")
    finished=datetime.now(timezone.utc)
    if not risk_snapshot_fresh(started,finished,finished):raise ValueError("Read window expired")
    report=batch30_report(history,obs,ev,finished)
    return dict(binding=account_binding(credentials),started=started,finished=finished,report=report)


def batch30_signed_money(value):
    if value is None:return None
    return ("+" if value>0 else "-" if value<0 else "")+f"${abs(value):,.2f}"


def show_strategy_batch_outcomes(credentials):
    with st.expander("Step 30 · Forward Swing cohort replay (RESEARCH ONLY)",expanded=False):
        st.caption("One same-target cohort per original open: only Swing ENTRY_REVIEW assets in the earliest retained saved slot for that target. Fixed fictional $500 per selected asset, next-open hypothetical close, no holdings, execution, database changes or new jobs.")
        if st.button("Load / evaluate recorded Swing cohorts",use_container_width=True,key="batch30_load"):
            st.session_state.pop(BATCH30_STATE,None)
            try:
                with st.spinner("Matching first-saved Swing groups to exact forward evidence…"):
                    st.session_state[BATCH30_STATE]=batch30_load(credentials)
            except Exception:
                st.error("Cohort evidence unavailable or invalid. Check Steps 13 and 28 and desk access. No writes attempted.")
        h=st.session_state.get(BATCH30_STATE);now=datetime.now(timezone.utc)
        if (not isinstance(h,dict) or h.get("binding")!=account_binding(credentials) or not journal_access(credentials)
            or not risk_snapshot_fresh(h.get("started"),h.get("finished"),now)):
            st.session_state.pop(BATCH30_STATE,None);st.info("Load fresh recorded evidence. No automatic reads.");return
        r=h["report"];hist=r["history"]
        a,b,c,d=st.columns(4)
        card(a,"Distinct target cohorts",str(len(r["cohorts"])),BLUE,"First same-target recorded slot only")
        card(b,"Fully evaluated",str(r["evaluated"]),GREEN if r["evaluated"] else GRAY,"All first-slot members matched")
        card(c,"Pending / partial",str(r["pending"]),AMBER if r["pending"] else GRAY,"No complete return inferred")
        card(d,"Evidence / retention issues",str(r["blocked"]),RED if r["blocked"] else GRAY,"Excluded from cohort results")
        st.caption(f"Read {history27_display_time(h['finished'],True)} · {hist['slots']} retained slots · {len(hist['entries'])} hourly entry reviews · "
            f"{r['selected']} first-slot member targets · {r['later_excluded']} later-only member targets excluded. "
            f"Existing retention cutoff {history27_display_time(r['retention_floor'],True)}. The first saved cohort is not proof of the first possible opportunity.")
        if r["macro_reviews"]:st.info(f"{r['macro_reviews']} Macro BTC reviews excluded: no comparable Swing target.")
        if r["unknown"]:st.warning(f"{r['unknown']} Swing reviews have an unidentified original target. They are never assigned to a cohort and may block ambiguous first-slot membership.")
        if not r["cohorts"]:
            st.info("No identifiable same-target Swing group in retained evidence. No results inferred.");return
        if r["evaluated"]:
            x,y,z=st.columns(3)
            card(x,"Positive / negative / flat",f"{r['positive']} / {r['negative']} / {r['flat']}",BLUE,"Fully evaluated cohorts; after round-trip costs")
            card(y,"Median modeled net return",outcome28_pct(r["median"]),GREEN if r["median"]>0 else RED if r["median"]<0 else GRAY,
                "On fictional allocated cohort dollars only")
            card(z,"Complete cohort sample",str(r["evaluated"]),GRAY,"Descriptive; not independent trades")
        else:st.info("No fully evaluated cohort yet. Pending or blocked cohorts never count as zero returns.")
        st.markdown("**First-saved same-target cohorts**")
        filter_value=st.selectbox("Cohort filter",["All","Evaluated","Pending / partial","Evidence / retention issues"],key="batch30_filter")
        cohort_rows=[x for x in r["cohorts"] if filter_value=="All" or
            (filter_value=="Evaluated" and x["status"]=="EVALUATED") or
            (filter_value=="Pending / partial" and x["status"] in ("PENDING ENDPOINT","AWAITING EVALUATION","PARTIAL EVALUATION")) or
            (filter_value=="Evidence / retention issues" and x["status"] in ("EVIDENCE ISSUES","RETENTION BOUNDARY"))]
        if not cohort_rows:st.info("No cohorts in this filter.")
        else:
            analytics_table([{"Original target (LA)":history27_display_time(x["target"],True),
                "First saved review (LA)":history27_display_time(x["observed"],True),"Members":", ".join(x["names"]),
                "Later-only excluded":", ".join(x["later"]) or "—","Fictional budget":dec_money(x["budget"]),
                "Evaluated members":f"{x['evaluated']} / {len(x['names'])}","Same-target hourly reviews":x["reviews"],
                "Status":x["status"],"Endpoint completes (LA)":history27_display_time(x["complete"],True),
                "Frictionless return":outcome28_pct(x["raw_pct"]),"Round-trip net return":outcome28_pct(x["net_pct"]),
                "Modeled net P/L":batch30_signed_money(x["net_pl"])} for x in cohort_rows])
            selected=st.selectbox("Inspect first-saved cohort",[(x["target"],x["slot"]) for x in cohort_rows],
                format_func=lambda k:history27_display_time(k[0],True),key="batch30_inspect")
            x=next(v for v in cohort_rows if (v["target"],v["slot"])==selected)
            st.caption(f"{x['reason']} First saved review {history27_display_time(x['observed'],True)}; "
                f"{x['selected_repeats']} subsequent reviews of selected members did not increase budget. "
                f"Next research open {history27_display_time(x['end'],True)}.")
            p,q,s,t=st.columns(4)
            card(p,"Hypothetical allocated budget",dec_money(x["budget"]),BLUE,"$500 per first-slot Swing member")
            card(q,"Frictionless P/L",batch30_signed_money(x["gross_pl"]) or "—",amount_color(x["gross_pl"]),"Same member prices, no fees/slippage")
            card(s,"Round-trip P/L",batch30_signed_money(x["net_pl"]) or "—",amount_color(x["net_pl"]),"Entry and hypothetical next-open exit costs")
            card(t,"Modeled cost drag",dec_money(x["cost_drag"]),AMBER if x["cost_drag"] is not None else GRAY,"Frictionless less modeled net proceeds")
            analytics_table([{"Asset":v["item"]["asset"],"Original target UTC":history27_display_time(v["item"]["target"]),
                "Step 28 evidence":v["item"]["status"],"Fictional budget":dec_money(BATCH30_BUDGET),
                "Start research open":v["item"]["evaluation"]["start"] if v["item"]["evaluation"] else None,
                "Next research open":v["item"]["evaluation"]["end"] if v["item"]["evaluation"] else None,
                "Saved evaluation UTC":history27_display_time(v["item"]["evaluation"]["stamp"]) if v["item"]["evaluation"] else "—",
                "Frictionless return":outcome28_pct(v["mark"]["raw_pct"]) if v["mark"] else None,
                "Round-trip net return":outcome28_pct(v["mark"]["net_pct"]) if v["mark"] else None,
                "Modeled net P/L":batch30_signed_money(v["mark"]["net_pl"]) if v["mark"] else None} for v in x["members"]])
            if x["status"]=="PARTIAL EVALUATION":st.info("Member results shown only where independently evaluated; no partial cohort total.")
            if x["status"]=="EVALUATED":st.caption(f"Modeled total proceeds after fictional next-open close: {dec_money(x['end_cash'])}. Not cash or proceeds in the paper account.")
        st.caption("Modeled per-side fees / adverse slippage: equities 0.10% / 0.05%; crypto 0.25% / 0.10%, as in Step 13. "
            "Step 30 charges both entry and forced hypothetical next-open exit; Step 28 measures the entry-cost-adjusted mark only. "
            "Provider-adjusted research opens are not executable prices; no actual quantities, fill eligibility, taxes or live price assumptions.")
        st.warning("This is a newly defined retrospective descriptive grouping over previously saved prospective signals, not a validated allocation or exit strategy. "
            "Each cohort has independent fictional starting funds; target intervals can overlap. Do not add proceeds or compound them into a portfolio equity curve. "
            "Records age out under existing retention. No trading, ownership or exit authority is granted.")


# Step 31: compact durable first-saved membership, with exact joins to the
# immutable Step 13 ledger. The UI only reads; the headless save job writes.
ARCHIVE31_STATE="_alpaca_cohort_archive"
ARCHIVE31_DAYS=(30,90,365)


def archive31_report(raw,days,now):
    """Validate the bounded same-account RPC reply and derive fictional marks.

    Market prices are not stored again in the cohort archive. All marks use
    the permanent immutable Step 13 observation/evaluation identity.
    """
    if (days not in ARCHIVE31_DAYS or not isinstance(raw,dict)
        or set(raw)!={"as_of","days","total_archived","cohorts"} or type(raw["days"]) is not int
        or raw["days"]!=days or type(raw["total_archived"]) is not int or raw["total_archived"]<0
        or not isinstance(raw["cohorts"],list) or len(raw["cohorts"])>1100
        or len(raw["cohorts"])>raw["total_archived"]):
        raise ValueError("Invalid archive scope or result")
    asof=planner_timestamp(raw["as_of"])
    if not prep_current_time(asof,now,timedelta(minutes=5)):raise ValueError("Stale archive read")
    floor=asof-timedelta(days=days);last=None;cohorts=[]
    keys={"model","target","target_day","end_open","end_close","first_slot","first_observed",
          "archived_at","symbols","later","reviews","selected_repeats","members"}
    allowed=set(CONTROL_SWING)
    for v in raw["cohorts"]:
        if not isinstance(v,dict) or set(v)!=keys or v["model"]!=BATCH30_MODEL:
            raise ValueError("Invalid archived cohort")
        target=planner_timestamp(v["target"]);end=planner_timestamp(v["end_open"])
        complete=planner_timestamp(v["end_close"]);slot=planner_timestamp(v["first_slot"])
        observed=planner_timestamp(v["first_observed"]);archived=planner_timestamp(v["archived_at"])
        day=date.fromisoformat(v["target_day"])
        if (not floor<=target<=archived<=asof or not observed+timedelta(seconds=30)<target<end<complete
            or slot!=observed.replace(minute=0,second=0,microsecond=0) or (last is not None and target>=last)):
            raise ValueError("Invalid archive chronology or ordering")
        last=target
        symbols=v["symbols"];later=v["later"];members=v["members"];reviews=v["reviews"];repeats=v["selected_repeats"]
        if (not isinstance(symbols,list) or not 1<=len(symbols)<=3 or not isinstance(later,list)
            or len(later)>len(allowed) or not isinstance(members,list) or len(members)!=len(symbols)
            or not all(isinstance(x,str) and x in allowed for x in symbols+later)
            or len(set(symbols+later))!=len(symbols)+len(later)
            or type(reviews) is not int or not 1<=reviews<=1008 or type(repeats) is not int or repeats<0
            or reviews<len(symbols)+repeats+len(later)):
            raise ValueError("Invalid archive membership or counts")
        obs=[];ev=[];seen=set()
        for member in members:
            if (not isinstance(member,dict) or set(member)!={"asset","source","evaluation"}
                or member["asset"] not in symbols or member["asset"] in seen
                or not isinstance(member["source"],dict) or member["source"].get("symbol")!=member["asset"]):
                raise ValueError("Unmatched archived source")
            seen.add(member["asset"]);obs.append(member["source"])
            e=member["evaluation"]
            if e is not None:
                if not isinstance(e,dict) or e.get("symbol")!=member["asset"]:raise ValueError("Unmatched archived outcome")
                ev.append(e)
        targets,evalmap=outcome28_forward_rows(obs,ev,asof)
        if len(targets)!=len(symbols):raise ValueError("Archive source count changed")
        items=[]
        for asset in sorted(symbols):
            src=targets.get((asset,target))
            if (src is None or src["target_day"]!=day or src["end"]!=end or src["complete"]!=complete
                or src["v1"]!="BUY" or src["v2"]!="BUY" or not src["issued"]<=observed):
                raise ValueError("Archived membership no longer matches exact immutable evidence")
            evaluation=evalmap.get((asset,day))
            status="EVALUATED" if evaluation is not None else "PENDING ENDPOINT" if asof<complete else "AWAITING EVALUATION"
            item=dict(asset=asset,source=src,evaluation=evaluation,status=status)
            items.append(dict(item=item,mark=batch30_member_mark(item)))
        n_done=sum(x["mark"] is not None for x in items)
        status=("EVALUATED" if n_done==len(items) else "PARTIAL EVALUATION" if n_done
                else "PENDING ENDPOINT" if asof<complete else "AWAITING EVALUATION")
        budget=BATCH30_BUDGET*len(items)
        gross=net=drag=net_pct=raw_pct=None
        if status=="EVALUATED":
            with localcontext() as ctx:
                ctx.prec=60
                gross=sum((x["mark"]["gross_pl"] for x in items),Decimal(0))
                net=sum((x["mark"]["net_pl"] for x in items),Decimal(0))
                drag=gross-net;raw_pct=gross/budget*100;net_pct=net/budget*100
        cohorts.append(dict(target=target,day=day,end=end,complete=complete,slot=slot,observed=observed,
            archived=archived,names=tuple(sorted(symbols)),later=tuple(sorted(later)),reviews=reviews,
            repeats=repeats,members=items,evaluated=n_done,status=status,budget=budget,
            gross_pl=gross,net_pl=net,cost_drag=drag,raw_pct=raw_pct,net_pct=net_pct))
    done=[x for x in cohorts if x["status"]=="EVALUATED"]
    returns=sorted(x["net_pct"] for x in done);median=None
    if returns:
        i=len(returns)//2
        with localcontext() as ctx:
            ctx.prec=60
            median=returns[i] if len(returns)%2 else (returns[i-1]+returns[i])/2
    return dict(asof=asof,days=days,total=raw["total_archived"],cohorts=cohorts,
        evaluated=len(done),pending=len(cohorts)-len(done),median=median,
        positive=sum(x["net_pl"]>0 for x in done),negative=sum(x["net_pl"]<0 for x in done),
        flat=sum(x["net_pl"]==0 for x in done),evaluated_assets=len({a for x in done for a in x["names"]}),
        evaluated_dates=len({x["day"] for x in done}))


class Archive31ReadDB:
    """Read-only archive RPC; no write method or broker order route."""
    def __init__(self):
        from strategy_shadow_core import Ledger
        self.ledger=Ledger(journal_secret("SUPABASE_URL"),journal_secret("STRATEGY_SHADOW_SUPABASE_KEY") or journal_secret("SUPABASE_KEY"))
    def read(self,ref,days):
        if not isinstance(ref,str) or not JOURNAL_REF.fullmatch(ref) or days not in ARCHIVE31_DAYS:
            raise ValueError("Invalid archive scope")
        url=self.ledger.base+"rpc/strategy_cohort_archive_read"
        try:
            req=Request(url,headers=self.ledger.headers,method="POST",
                data=json.dumps({"p_account_ref":ref,"p_days":days},allow_nan=False,separators=(",",":")).encode())
            with build_opener(NoRedirect()).open(req,timeout=15) as response:
                if response.geturl()!=url:raise ValueError("Unexpected response URL")
                body=response.read(MAX_RESPONSE_BYTES+1)
            if len(body)>MAX_RESPONSE_BYTES:raise ValueError("Archive reply too large")
            return json.loads(body)
        except Exception:raise RuntimeError("Archive read unavailable.") from None


def archive31_load(credentials,days):
    if not journal_access(credentials):raise ValueError("Desk access expired")
    started=datetime.now(timezone.utc)
    ref=read_paper("journal_identity",*credentials)
    if not isinstance(ref,str) or not JOURNAL_REF.fullmatch(ref):raise ValueError("Invalid paper account")
    raw=Archive31ReadDB().read(ref,days)
    if read_paper("journal_identity",*credentials)!=ref or not journal_access(credentials):
        raise ValueError("Account or access changed")
    finished=datetime.now(timezone.utc)
    if not risk_snapshot_fresh(started,finished,finished):raise ValueError("Archive read window expired")
    report=archive31_report(raw,days,finished)
    return dict(binding=account_binding(credentials),started=started,finished=finished,days=days,report=report)


def show_strategy_cohort_archive(credentials):
    with st.expander("Step 31 · Durable Swing cohort archive (READ ONLY)",expanded=False):
        st.caption("Compact append-only membership from the existing Step 25 save job after the original target has opened. Sources and outcomes join exact immutable Step 13 records; no duplicated prices, account funds, orders, or ownership. The archive is a retrospective grouping of previously saved prospective evidence, not a pre-registered live allocation.")
        days=st.selectbox("Archive target lookback (days)",list(ARCHIVE31_DAYS),index=1,key="archive31_days")
        if st.button("Load / refresh durable cohort archive",use_container_width=True,key="archive31_load"):
            st.session_state.pop(ARCHIVE31_STATE,None)
            try:
                with st.spinner("Reading archived membership and exact saved outcomes…"):
                    st.session_state[ARCHIVE31_STATE]=archive31_load(credentials,days)
            except Exception:
                st.error("Archive read unavailable or invalid. Check Step 31 SQL, Step 13 and account access. No writes attempted.")
        h=st.session_state.get(ARCHIVE31_STATE);now=datetime.now(timezone.utc)
        if (not isinstance(h,dict) or h.get("binding")!=account_binding(credentials) or h.get("days")!=days
            or not journal_access(credentials) or not risk_snapshot_fresh(h.get("started"),h.get("finished"),now)):
            st.session_state.pop(ARCHIVE31_STATE,None);st.info("Load a fresh archive view. No automatic requests.");return
        r=h["report"]
        a,b,c,d=st.columns(4)
        card(a,"Archived cohorts (all time)",str(r["total"]),BLUE,"Immutable same-target membership")
        card(b,"Cohorts in selected window",str(len(r["cohorts"])),BLUE,f"Original targets within {days} days")
        card(c,"Fully evaluated",str(r["evaluated"]),GREEN if r["evaluated"] else GRAY,"All member outcomes joined")
        card(d,"Pending / partial",str(r["pending"]),AMBER if r["pending"] else GRAY,"No partial group total")
        st.caption(f"Archive read {history27_display_time(r['asof'],True)}. Account scoped. No cohort can be archived before its original target opens; capture time is actual server time, not backdated. Saved records remain available beyond the 14-day hourly monitor history.")
        if not r["cohorts"]:
            st.info("No archived cohort in this window. The existing hourly monitor must complete a save-mode run with Step 31 archive sync installed; no missing group or return inferred.")
            return
        if r["evaluated"]:
            p,q,s=st.columns(3)
            card(p,"Positive / negative / flat",f"{r['positive']} / {r['negative']} / {r['flat']}",BLUE,"Completed fictional cohort marks")
            card(q,"Median round-trip net return",outcome28_pct(r["median"]),GREEN if r["median"]>0 else RED if r["median"]<0 else GRAY,"Only fully evaluated cohorts")
            card(s,"Evaluated assets / target dates",f"{r['evaluated_assets']} / {r['evaluated_dates']}",GRAY,"Descriptive sample coverage")
        else:st.info("No fully evaluated archived cohort yet. Pending is not a zero return.")
        st.markdown("**Archived first-saved membership and outcomes**")
        analytics_table([{"Original target (LA)":history27_display_time(x["target"],True),
            "Members":", ".join(x["names"]),"First saved review (LA)":history27_display_time(x["observed"],True),
            "Archive captured (LA)":history27_display_time(x["archived"],True),
            "Later-only excluded":", ".join(x["later"]) or "—","Fictional budget":dec_money(x["budget"]),
            "Status":x["status"],"Evaluated members":f"{x['evaluated']} / {len(x['names'])}",
            "Gross return":outcome28_pct(x["raw_pct"]),"Round-trip net return":outcome28_pct(x["net_pct"]),
            "Modeled net P/L":batch30_signed_money(x["net_pl"])} for x in r["cohorts"]])
        target=st.selectbox("Inspect archived target", [x["target"] for x in r["cohorts"]],
            format_func=lambda t:history27_display_time(t,True),key="archive31_inspect")
        x=next(v for v in r["cohorts"] if v["target"]==target)
        st.caption(f"{x['reviews']} same-target hourly reviews included {x['repeats']} subsequent reviews of first-slot members; no increase in modeled budget. Endpoint completes {history27_display_time(x['complete'],True)}.")
        p,q,s=st.columns(3)
        card(p,"Frictionless P/L",batch30_signed_money(x["gross_pl"]) or "—",amount_color(x["gross_pl"]),"Fixed $500 per member")
        card(q,"Round-trip P/L",batch30_signed_money(x["net_pl"]) or "—",amount_color(x["net_pl"]),"Step 30 hypothetical entry and exit costs")
        card(s,"Modeled cost drag",dec_money(x["cost_drag"]),AMBER if x["cost_drag"] is not None else GRAY,"No actual fills")
        analytics_table([{"Asset":v["item"]["asset"],"Evidence status":v["item"]["status"],
            "Original signal issued (UTC)":history27_display_time(v["item"]["source"]["issued"]),
            "Target open":v["item"]["evaluation"]["start"] if v["item"]["evaluation"] else None,
            "Next research open":v["item"]["evaluation"]["end"] if v["item"]["evaluation"] else None,
            "Evaluation saved (UTC)":history27_display_time(v["item"]["evaluation"]["stamp"]) if v["item"]["evaluation"] else "—",
            "Gross return":outcome28_pct(v["mark"]["raw_pct"]) if v["mark"] else None,
            "Round-trip net return":outcome28_pct(v["mark"]["net_pct"]) if v["mark"] else None,
            "Modeled net P/L":batch30_signed_money(v["mark"]["net_pl"]) if v["mark"] else None} for v in x["members"]])
        if x["status"]=="PARTIAL EVALUATION":st.info("Only independently evaluated member marks shown; no cohort total until all evaluations exist.")
        st.warning("Archived coverage is not scheduler uptime or completeness. Unverified or already-retention-truncated groups are excluded by the sync; missed capture windows cannot be reconstructed. Independent fictional cohorts may overlap; never sum or compound them into portfolio returns. No actual capital allocation, broker SELL, ownership or execution authority.")


# Phase 11 Step 32 — read-only benchmark evidence, no persistent copies.
BENCH32_STATE="_alpaca_cohort_benchmark"
BENCH32_DAYS=(30,90)


def bench32_compare(selected,rows,issues):
    """Same-dollar benchmark; all included members must have outcomes."""
    if issues:
        return dict(status="EVIDENCE ISSUE",count=len(rows),net=None,excess=None)
    if not rows:
        return dict(status="NO PEERS",count=0,net=None,excess=None)
    if selected is None or any(x["mark"] is None for x in rows):
        return dict(status="PENDING / PARTIAL",count=len(rows),net=None,excess=None)
    with localcontext() as ctx:
        ctx.prec=60
        net=sum((x["mark"]["net_pct"] for x in rows),Decimal(0))/len(rows)
        return dict(status="EVALUATED",count=len(rows),net=net,excess=selected-net)


def bench32_summary(cohorts,key):
    paired=[x for x in cohorts if x[key]["status"]=="EVALUATED"]
    values=sorted(x[key]["excess"] for x in paired)
    median=None
    if values:
        i=len(values)//2
        with localcontext() as ctx:
            ctx.prec=60
            median=values[i] if len(values)%2 else (values[i-1]+values[i])/2
    return dict(count=len(values),median=median,positive=sum(v>0 for v in values),
        negative=sum(v<0 for v in values),flat=sum(v==0 for v in values),
        dates=len({x["cohort"]["day"] for x in paired}))


def bench32_report(raw,days,now):
    """Compare immutable archive membership to contemporaneously issued sources.

    Fixed expected class universe, matched original target and endpoint.
    No look-ahead membership, price substitutions, or silent partial totals.
    The available-source baseline is not the entire market or proof of eligibility.
    """
    if days not in BENCH32_DAYS or not isinstance(raw,dict) or set(raw)!={"archive","peers"}:
        raise ValueError("Invalid benchmark response")
    archive=archive31_report(raw["archive"],days,now);asof=archive["asof"]
    if not isinstance(raw["peers"],list) or len(raw["peers"])!=len(archive["cohorts"]):
        raise ValueError("Invalid peer coverage")
    grouped={}
    for record in raw["peers"]:
        if not isinstance(record,dict) or set(record)!={"target","sources"} or not isinstance(record["sources"],list):
            raise ValueError("Invalid peer group")
        target=planner_timestamp(record["target"])
        if target in grouped:raise ValueError("Duplicate peer target")
        grouped[target]=record["sources"]
    result=[]
    for c in archive["cohorts"]:
        if c["target"] not in grouped:raise ValueError("Missing peer target")
        market="/" in c["names"][0]
        universe=tuple(sorted(a for a in CONTROL_SWING if ("/" in a)==market))
        if not set(c["names"]).issubset(universe) or not set(c["later"]).issubset(universe):
            raise ValueError("Mixed archived asset classes")
        remaining=set(universe)-set(c["names"]);obs=[];ev=[];seen=set()
        returned=grouped.pop(c["target"])
        if len(returned)>len(remaining):raise ValueError("Too many peer sources")
        for entry in returned:
            if (not isinstance(entry,dict) or set(entry)!={"asset","source","evaluation"}
                or entry["asset"] not in remaining or entry["asset"] in seen
                or not isinstance(entry["source"],dict) or entry["source"].get("symbol")!=entry["asset"]):
                raise ValueError("Unexpected or duplicate peer source")
            seen.add(entry["asset"]);obs.append(entry["source"])
            e=entry["evaluation"]
            if e is not None:
                if not isinstance(e,dict) or e.get("symbol")!=entry["asset"]:
                    raise ValueError("Unmatched peer evaluation")
                ev.append(e)
        targets,evalmap=outcome28_forward_rows(obs,ev,asof)
        if len(targets)!=len(seen) or any(a not in remaining or t!=c["target"] for a,t in targets):
            raise ValueError("Incorrect peer target identity")
        rows=[dict(asset=x["item"]["asset"],role="SELECTED",source=x["item"]["source"],
            availability="AVAILABLE",status=x["item"]["status"],mark=x["mark"]) for x in c["members"]]
        eligible=[];buy=[];issues=buy_issues=0;late=missing=0
        for asset in sorted(remaining):
            src=targets.get((asset,c["target"]))
            item=dict(asset=asset,role="UNSELECTED",source=src,availability="NO EXACT SOURCE",status="—",mark=None)
            if src is None:
                missing+=1
            else:
                consensus=src["v1"]==src["v2"]=="BUY"
                item["role"]="UNSELECTED BUY/BUY" if consensus else "UNSELECTED OTHER"
                if src["issued"]>c["observed"]:
                    item["availability"]="LATE ISSUANCE";late+=1
                elif src["target_day"]!=c["day"] or src["end"]!=c["end"] or src["complete"]!=c["complete"]:
                    item["availability"]="ENDPOINT MISMATCH";issues+=1;buy_issues+=int(consensus)
                else:
                    item["availability"]="AVAILABLE"
                    evaluation=evalmap.get((asset,c["day"]))
                    item["status"]="EVALUATED" if evaluation is not None else "PENDING ENDPOINT" if asof<c["complete"] else "AWAITING EVALUATION"
                    item["mark"]=batch30_member_mark(dict(asset=asset,status=item["status"],evaluation=evaluation))
                    eligible.append(item)
                    if consensus:buy.append(item)
            rows.append(item)
        selected=c["net_pct"]
        selected_rows=[x for x in rows if x["role"]=="SELECTED"]
        broad=bench32_compare(selected,selected_rows+eligible,issues)
        if not eligible and not issues:
            broad=dict(status="NO OTHER PEERS",count=len(selected_rows),net=None,excess=None)
        peer=bench32_compare(selected,buy,buy_issues)
        result.append(dict(cohort=c,market="Crypto" if market else "US equities / ETFs",expected=len(universe),
            available=len(selected_rows)+len(eligible),late=late,missing=missing,issues=issues,rows=rows,
            broad=broad,buy=peer))
    if grouped:raise ValueError("Unexpected peer targets")
    return dict(asof=asof,days=days,cohorts=result,evaluated=archive["evaluated"],
        broad=bench32_summary(result,"broad"),buy=bench32_summary(result,"buy"))


class Bench32ReadDB:
    """Only the fixed read RPC; no broker mutation or order route."""
    def __init__(self):
        from strategy_shadow_core import Ledger
        self.ledger=Ledger(journal_secret("SUPABASE_URL"),journal_secret("STRATEGY_SHADOW_SUPABASE_KEY") or journal_secret("SUPABASE_KEY"))
    def read(self,ref,days):
        if not isinstance(ref,str) or not JOURNAL_REF.fullmatch(ref) or days not in BENCH32_DAYS:
            raise ValueError("Invalid benchmark scope")
        url=self.ledger.base+"rpc/strategy_cohort_benchmark_read"
        try:
            req=Request(url,headers=self.ledger.headers,method="POST",
                data=json.dumps({"p_account_ref":ref,"p_days":days},allow_nan=False,separators=(",",":")).encode())
            with build_opener(NoRedirect()).open(req,timeout=15) as response:
                if response.geturl()!=url:raise ValueError("Unexpected response URL")
                body=response.read(MAX_RESPONSE_BYTES+1)
            if len(body)>MAX_RESPONSE_BYTES:raise ValueError("Benchmark reply too large")
            return json.loads(body)
        except Exception:raise RuntimeError("Benchmark read unavailable.") from None


def bench32_load(credentials,days):
    if not journal_access(credentials):raise ValueError("Desk access expired")
    started=datetime.now(timezone.utc)
    ref=read_paper("journal_identity",*credentials)
    if not isinstance(ref,str) or not JOURNAL_REF.fullmatch(ref):raise ValueError("Invalid paper account")
    raw=Bench32ReadDB().read(ref,days)
    if read_paper("journal_identity",*credentials)!=ref or not journal_access(credentials):
        raise ValueError("Account or access changed")
    finished=datetime.now(timezone.utc)
    if not risk_snapshot_fresh(started,finished,finished):raise ValueError("Benchmark read window expired")
    report=bench32_report(raw,days,finished)
    return dict(binding=account_binding(credentials),started=started,finished=finished,days=days,report=report)


def bench32_pp(value):
    return "—" if value is None else f"{value:+.2f} pp"


def show_strategy_cohort_benchmark(credentials):
    with st.expander("Step 32 · Swing cohort benchmark comparison (RESEARCH ONLY)",expanded=False):
        st.caption("Archived Step 31 selections versus same-target Step 13 sources issued by the first saved review. Equal dollar weights, identical Step 30 hypothetical round-trip costs. No new records, broker orders or strategy changes.")
        days=st.selectbox("Benchmark target lookback (days)",list(BENCH32_DAYS),index=1,key="bench32_days")
        if st.button("Load / refresh cohort benchmarks",use_container_width=True,key="bench32_load"):
            st.session_state.pop(BENCH32_STATE,None)
            try:
                with st.spinner("Reading archived cohorts and contemporaneous research evidence…"):
                    st.session_state[BENCH32_STATE]=bench32_load(credentials,days)
            except Exception:
                st.error("Benchmark read unavailable or invalid. Check Step 32 SQL, Step 31 archive and Step 13 evidence. No writes attempted.")
        h=st.session_state.get(BENCH32_STATE);now=datetime.now(timezone.utc)
        if (not isinstance(h,dict) or h.get("binding")!=account_binding(credentials) or h.get("days")!=days
            or not journal_access(credentials) or not risk_snapshot_fresh(h.get("started"),h.get("finished"),now)):
            st.session_state.pop(BENCH32_STATE,None);st.info("Load a fresh benchmark view. No automatic requests.");return
        r=h["report"];n=len(r["cohorts"])
        a,b,c,d=st.columns(4)
        card(a,"Archived Swing cohorts",str(n),BLUE,f"Original targets within {days} days")
        card(b,"Selected cohorts evaluated",f"{r['evaluated']} / {n}",GREEN if r["evaluated"] else GRAY,"All selected outcomes saved")
        card(c,"Available-universe comparisons",str(r["broad"]["count"]),GREEN if r["broad"]["count"] else GRAY,"Paired complete outcomes")
        card(d,"BUY/BUY peer comparisons",str(r["buy"]["count"]),GREEN if r["buy"]["count"] else GRAY,"Unselected agreement peers")
        st.caption(f"Read {history27_display_time(r['asof'],True)}. Equity/ETF universe: 9; crypto: 4 (BTC excluded). A baseline includes only exact, timely, same-endpoint source evidence; missing or late sources reduce coverage. The broad available-universe baseline includes selected members plus unselected available sources, irrespective of signal.")
        if not n:
            st.info("No archived cohort within this window. Step 31 supplies the frozen membership.");return
        if not (r["broad"]["count"] or r["buy"]["count"]):
            st.info("No completed paired comparison yet. Pending outcomes and absent peers are not zero returns.")
        else:
            a,b=st.columns(2)
            for col,k,label in ((a,"broad","Median excess vs available universe"),(b,"buy","Median excess vs BUY/BUY peers")):
                q=r[k];v=q["median"]
                card(col,label,bench32_pp(v),GREEN if v is not None and v>0 else RED if v is not None and v<0 else GRAY,
                    f"{q['count']} paired cohorts / {q['dates']} target dates · above / below / equal: {q['positive']} / {q['negative']} / {q['flat']}")
        st.markdown("**Same-target comparison**")
        analytics_table([{"Original target (LA)":history27_display_time(x["cohort"]["target"],True),
            "Selected":", ".join(x["cohort"]["names"]),"Market":x["market"],
            "Available / expected":f"{x['available']} / {x['expected']}",
            "Missing / late / mismatch":f"{x['missing']} / {x['late']} / {x['issues']}",
            "Selected net return":outcome28_pct(x["cohort"]["net_pct"]),
            "Available-universe net":outcome28_pct(x["broad"]["net"]),"Excess vs universe":bench32_pp(x["broad"]["excess"]),
            "Universe status":x["broad"]["status"],"BUY/BUY peers":x["buy"]["count"],
            "BUY/BUY peers net":outcome28_pct(x["buy"]["net"]),"Excess vs peers":bench32_pp(x["buy"]["excess"]),
            "Peer status":x["buy"]["status"]} for x in r["cohorts"]])
        target=st.selectbox("Inspect benchmark target",[x["cohort"]["target"] for x in r["cohorts"]],
            format_func=lambda t:history27_display_time(t,True),key="bench32_inspect")
        x=next(v for v in r["cohorts"] if v["cohort"]["target"]==target);c=x["cohort"]
        st.caption(f"First saved review {history27_display_time(c['observed'],True)} · next research open {history27_display_time(c['end'],True)} · endpoint completes {history27_display_time(c['complete'],True)}. Selected outcome: {c['status']}.")
        analytics_table([{"Asset":v["asset"],"Role":v["role"],"Source issued (LA)":history27_display_time(v["source"]["issued"],True) if v["source"] else "—",
            "V1 / V2":f"{v['source']['v1']} / {v['source']['v2']}" if v["source"] else "—",
            "Evidence":v["availability"],"Outcome":v["status"],
            "Round-trip net return":outcome28_pct(v["mark"]["net_pct"]) if v["mark"] else "—"} for v in x["rows"]])
        st.warning("These are descriptive paired research comparisons, not actual portfolio returns. Unselected BUY/BUY sources are signal peers, not verified eligible orders; the available-universe baseline is not a market index. Incomplete coverage limits interpretation. No partial group totals, no compounding across cohorts, no inference of skill or execution authorization.")


# Phase 11 Step 33 — descriptive paired performance history from Step 32.
PERF33_STATE="_alpaca_swing_performance_history"
PERF33_MARKETS=("US equities / ETFs","Crypto")
PERF33_BENCHMARKS={"Available universe":"broad","Unselected BUY/BUY peers":"buy"}


def perf33_mean(values):
    if not values:return None
    with localcontext() as ctx:
        ctx.prec=60
        return sum(values,Decimal(0))/len(values)


def perf33_median(values):
    if not values:return None
    v=sorted(values);i=len(v)//2
    return v[i] if len(v)%2 else perf33_mean(v[i-1:i+1])


def perf33_direction(value):
    # Match the two-decimal displayed excess, including negligible rounding noise.
    with localcontext() as ctx:
        ctx.prec=60
        v=value.quantize(Decimal(".01"))
    return "ABOVE" if v>0 else "BELOW" if v<0 else "EQUAL"


def perf33_report(benchmark_report,market,benchmark):
    """Strict same-market, full-source-coverage paired study, read-only.

    Reuses validated Step 32 marks without regenerating recommendations or
    substituting prices. Equal weight per target cohort, not per asset or
    per hourly review. Running arithmetic mean is descriptive, never equity.
    """
    if market not in PERF33_MARKETS or benchmark not in PERF33_BENCHMARKS:
        raise ValueError("Invalid history filter")
    key=PERF33_BENCHMARKS[benchmark]
    cohorts=sorted((x for x in benchmark_report["cohorts"] if x["market"]==market),
        key=lambda x:x["cohort"]["target"])
    rows=[];paired=[];excesses=[];seen=set()
    for x in cohorts:
        c=x["cohort"];b=x[key];target=c["target"]
        if target in seen:raise ValueError("Duplicate history target")
        seen.add(target)
        full=(x["available"]==x["expected"] and not (x["missing"] or x["late"] or x["issues"]))
        # Even a Step 32 available-source comparison is not admitted to this
        # series unless the complete fixed same-market source universe matched.
        status="EVIDENCE ISSUE" if x["issues"] else "INCOMPLETE SOURCE COVERAGE" if not full else b["status"]
        row=dict(target=target,day=c["day"],end=c["end"],complete=c["complete"],names=c["names"],
            available=x["available"],expected=x["expected"],full=full,
            missing=x["missing"],late=x["late"],issues=x["issues"],count=b["count"],status=status,
            selected_status=c["status"],selected=None,baseline=None,excess=None,running=None,direction=None)
        if status=="EVALUATED":
            s,v,e=c["net_pct"],b["net"],b["excess"]
            if (c["status"]!="EVALUATED" or b["count"]<=0 or
                any(not isinstance(k,Decimal) or not k.is_finite() for k in (s,v,e))):
                raise ValueError("Incomplete paired history")
            with localcontext() as ctx:
                ctx.prec=60
                if s-v!=e:raise ValueError("Inconsistent paired excess")
            excesses.append(e)
            row.update(selected=s,baseline=v,excess=e,running=perf33_mean(excesses),direction=perf33_direction(e))
            paired.append(row)
        rows.append(row)
    counts={k:sum(x["status"]==k for x in rows) for k in
        ("EVALUATED","PENDING / PARTIAL","NO OTHER PEERS","NO PEERS","INCOMPLETE SOURCE COVERAGE","EVIDENCE ISSUE")}
    if sum(counts.values())!=len(rows):raise ValueError("Unrecognized history status")
    directions={k:sum(x["direction"]==k for x in paired) for k in ("ABOVE","BELOW","EQUAL")}
    return dict(market=market,benchmark=benchmark,asof=benchmark_report["asof"],days=benchmark_report["days"],
        rows=rows,total=len(rows),full=sum(x["full"] for x in rows),paired=len(paired),counts=counts,
        directions=directions,dates=len({x["day"] for x in paired}),assets=len({a for x in paired for a in x["names"]}),
        selected_mean=perf33_mean([x["selected"] for x in paired]),
        baseline_mean=perf33_mean([x["baseline"] for x in paired]),mean=perf33_mean(excesses),
        median=perf33_median(excesses),low=min(excesses) if excesses else None,high=max(excesses) if excesses else None)


def perf33_charts(report):
    """Only complete paired returns appear; excluded targets remain gaps."""
    rows=report["rows"]
    labels=[history27_display_time(x["target"],True) for x in rows]
    def series(key):
        return [float(x[key]) if x[key] is not None else None for x in rows]
    returns=go.Figure()
    returns.add_trace(go.Bar(x=labels,y=series("selected"),name="Selected cohort",marker_color=BLUE,
        hovertemplate="%{x}<br>Selected: %{y:+.2f}%<extra></extra>"))
    returns.add_trace(go.Bar(x=labels,y=series("baseline"),name=report["benchmark"],marker_color=GRAY,
        hovertemplate="%{x}<br>Benchmark: %{y:+.2f}%<extra></extra>"))
    returns.update_layout(height=315,barmode="group",margin=dict(l=8,r=8,t=35,b=60),
        xaxis=dict(type="category",title="Original target (Los Angeles)",nticks=8),
        yaxis=dict(title="Modeled round-trip net return (%)",zeroline=True),
        legend=dict(orientation="h",y=1.13),hovermode="x unified")
    excess=go.Figure()
    excess.add_trace(go.Bar(x=labels,y=series("excess"),name="Excess per cohort",
        marker_color=[GREEN if x["direction"]=="ABOVE" else RED if x["direction"]=="BELOW" else GRAY for x in rows],
        hovertemplate="%{x}<br>Excess: %{y:+.2f} pp<extra></extra>"))
    excess.add_trace(go.Scatter(x=labels,y=series("running"),name="Running arithmetic mean",mode="lines+markers",
        connectgaps=False,line=dict(color=PURPLE,width=2.5),marker=dict(size=6),
        hovertemplate="%{x}<br>Mean excess: %{y:+.2f} pp<extra></extra>"))
    excess.update_layout(height=315,margin=dict(l=8,r=8,t=35,b=60),
        xaxis=dict(type="category",title="Original target (Los Angeles)",nticks=8),
        yaxis=dict(title="Selected minus benchmark (pp)",zeroline=True),
        legend=dict(orientation="h",y=1.13),hovermode="x unified")
    return returns,excess


def show_strategy_performance_history(credentials):
    with st.expander("Step 33 · Swing comparative performance history (RESEARCH ONLY)",expanded=False):
        st.caption("One equal-weight observation per archived target, compared only within its own market and on fully matched source coverage. Reuses Step 32's exact round-trip marks; no new records, strategy changes or broker orders.")
        days=st.selectbox("Performance lookback (days)",list(BENCH32_DAYS),index=1,key="perf33_days")
        if st.button("Load / refresh comparative performance",use_container_width=True,key="perf33_load"):
            st.session_state.pop(PERF33_STATE,None)
            try:
                with st.spinner("Reading existing Step 32 paired research evidence…"):
                    st.session_state[PERF33_STATE]=bench32_load(credentials,days)
            except Exception:
                st.error("Performance evidence unavailable or invalid. Check Step 32 benchmark access. No writes attempted.")
        h=st.session_state.get(PERF33_STATE);now=datetime.now(timezone.utc)
        if (not isinstance(h,dict) or h.get("binding")!=account_binding(credentials) or h.get("days")!=days
            or not journal_access(credentials) or not risk_snapshot_fresh(h.get("started"),h.get("finished"),now)):
            st.session_state.pop(PERF33_STATE,None)
            st.info("Load a fresh performance view. No automatic requests.");return
        a,b=st.columns(2)
        # Use top-level widgets within columns, matching other desk panels.
        with a:market=st.selectbox("Asset class",list(PERF33_MARKETS),key="perf33_market")
        with b:benchmark=st.selectbox("Comparison benchmark",list(PERF33_BENCHMARKS),key="perf33_benchmark")
        try:r=perf33_report(h["report"],market,benchmark)
        except (ValueError,KeyError,TypeError,DecimalException):
            st.error("Comparative performance evidence is inconsistent. Reload to verify.");return
        a,b,c,d=st.columns(4)
        card(a,"Archived targets",str(r["total"]),BLUE,market)
        card(b,"Full source coverage",f"{r['full']} / {r['total']}",GREEN if r["total"] and r["full"]==r["total"] else AMBER if r["total"] else GRAY,
            "All expected same-market sources timely and matched")
        card(c,"Completed paired comparisons",str(r["paired"]),GREEN if r["paired"] else GRAY,f"{r['dates']} target dates · {r['assets']} selected assets")
        above=r["directions"]["ABOVE"]
        card(d,"Above benchmark",f"{above} / {r['paired']}" if r["paired"] else "—",GREEN if above else GRAY,
            f"Above / below / equal: {above} / {r['directions']['BELOW']} / {r['directions']['EQUAL']}" if r["paired"] else "No paired results yet")
        st.caption(f"Read {history27_display_time(r['asof'],True)} · {days}-day original-target window · expected source set: {'9 equities/ETFs' if market==PERF33_MARKETS[0] else '4 crypto assets (BTC excluded)'}. Incomplete coverage is excluded even if a partial-universe Step 32 comparison is available. No mixing asset classes.")
        if not r["total"]:
            st.info("No archived targets for this asset class in the selected window.");return
        q=r["counts"]
        st.caption(f"Paired: {r['paired']} · pending / partial: {q['PENDING / PARTIAL']} · no comparison peers: {q['NO PEERS']+q['NO OTHER PEERS']} · incomplete sources: {q['INCOMPLETE SOURCE COVERAGE']} · evidence issues: {q['EVIDENCE ISSUE']}.")
        if r["paired"]:
            a,b,c,d=st.columns(4)
            card(a,"Mean selected net return",outcome28_pct(r["selected_mean"]),amount_color(r["selected_mean"]),"Complete paired targets only")
            card(b,"Mean benchmark net return",outcome28_pct(r["baseline_mean"]),GRAY,"Same targets and modeled costs")
            card(c,"Mean excess",bench32_pp(r["mean"]),amount_color(r["mean"]),"Arithmetic mean, not compounded")
            card(d,"Median excess",bench32_pp(r["median"]),amount_color(r["median"]),
                f"Range: {bench32_pp(r['low'])} to {bench32_pp(r['high'])}")
            st.markdown("**Selected vs benchmark · matched cohort returns**")
            returns,excess=perf33_charts(r)
            st.plotly_chart(returns,use_container_width=True,key="perf33_returns")
            st.markdown("**Relative performance · excess return per target**")
            st.plotly_chart(excess,use_container_width=True,key="perf33_excess")
            st.caption("The running line is the arithmetic mean of completed paired excesses within the displayed window, not cumulative portfolio P/L. Gaps indicate excluded or pending targets. Above / below / equal uses excess rounded to 0.01 percentage points.")
        else:
            st.info("No completed full-coverage paired comparison yet. Pending and missing comparisons are not zero returns; charts appear when matched outcomes are saved.")
        st.markdown("**Target performance history · chronological**")
        analytics_table([{"Target (LA)":history27_display_time(x["target"],True),
            "Selected":", ".join(x["names"]),"Sources":f"{x['available']} / {x['expected']}",
            "Missing / late / mismatch":f"{x['missing']} / {x['late']} / {x['issues']}",
            "Benchmark members":x["count"],"Selected outcome":x["selected_status"],"Comparison":x["status"],
            "Selected net":outcome28_pct(x["selected"]),"Benchmark net":outcome28_pct(x["baseline"]),
            "Excess":bench32_pp(x["excess"]),"Running mean excess":bench32_pp(x["running"]),
            "Endpoint completes (LA)":history27_display_time(x["complete"],True)} for x in r["rows"]])
        st.warning("Independent modeled cohorts may overlap or share assets and market conditions. Equal-weight averages and above-benchmark counts are descriptive, not investment performance, statistical validation or execution authority. No portfolio compounding, real allocation, or future signal modification.")


# Phase 11 Step 34 — selection attribution and date-sensitivity scorecard.
SCORE34_STATE="_alpaca_swing_attribution_scorecard"
SCORE34_TOL=Decimal("1e-28")


def score34_report(benchmark_report,market,benchmark):
    """Explain the same full-coverage paired excess from Step 33.

    For a selected member: (member net return - cohort benchmark net return)
    / number of selected members / number of complete paired cohorts. Sum
    over appearances to attribute the mean paired excess by asset. Nonselected
    assets earn no weight, not a hypothetical zero return. No reallocation.
    """
    history=perf33_report(benchmark_report,market,benchmark)
    targets={x["cohort"]["target"]:x for x in benchmark_report["cohorts"] if x["market"]==market}
    paired=history["paired"];by_asset={};by_day={}
    with localcontext() as ctx:
        ctx.prec=60
        for row in history["rows"]:
            source=targets[row["target"]]
            c=source["cohort"];names=row["names"];n=len(names)
            if not 1<=n<=3 or len(set(names))!=n:raise ValueError("Invalid selection attribution")
            for asset in names:
                if asset not in by_asset:
                    by_asset[asset]=dict(asset=asset,archived=0,paired=0,returns=[],excesses=[],weight=Decimal(0),contribution=Decimal(0))
                by_asset[asset]["archived"]+=1
            if row["status"]!="EVALUATED":continue
            # Step 32 already validated identities, immutable marks and timing.
            selected={v["asset"]:v for v in source["rows"] if v["role"]=="SELECTED"}
            if len(selected)!=n or set(selected)!=set(names):
                raise ValueError("Unmatched member marks")
            baseline=row["baseline"];per_target=[]
            for asset in names:
                v=selected[asset];mark=v.get("mark")
                if (v["availability"]!="AVAILABLE" or v["status"]!="EVALUATED" or not isinstance(mark,dict)
                    or not isinstance(mark.get("net_pct"),Decimal) or not mark["net_pct"].is_finite()):
                    raise ValueError("Invalid selected member outcome")
                ret=mark["net_pct"];excess=ret-baseline;term=excess/n
                a=by_asset[asset];a["paired"]+=1
                a["returns"].append(ret);a["excesses"].append(excess)
                a["weight"]+=Decimal(1)/n;a["contribution"]+=term
                per_target.append(term)
            if abs(sum(per_target,Decimal(0))-row["excess"])>SCORE34_TOL:
                raise ValueError("Attribution does not reconcile to paired excess")
            by_day.setdefault(row["day"],[]).append(row["excess"])
        assets=[]
        for asset,a in sorted(by_asset.items()):
            # Weight share is defined across the paired research sample only.
            # Missing selected outcomes do not become zero-return observations.
            assets.append(dict(asset=asset,archived=a["archived"],paired=a["paired"],
                mean_return=perf33_mean(a["returns"]),mean_excess=perf33_mean(a["excesses"]),
                weight_share=a["weight"]/paired*100 if paired else None,
                contribution=a["contribution"]/paired if a["paired"] else None))
        attributed=sum((a["contribution"] for a in assets if a["contribution"] is not None),Decimal(0)) if paired else None
        if paired and (abs(attributed-history["mean"])>SCORE34_TOL or
            abs(sum((a["weight_share"] for a in assets),Decimal(0))-100)>SCORE34_TOL):
            raise ValueError("Attribution total does not reconcile")
        # Leave every target date out once (all cohorts on that date). This
        # measures descriptive dependence on single dates, never significance.
        sensitivity=[]
        if len(by_day)>=2:
            for day,values in sorted(by_day.items()):
                remaining=[v for d,marks in by_day.items() if d!=day for v in marks]
                mean=perf33_mean(remaining)
                sensitivity.append(dict(day=day,removed=len(values),remaining=len(remaining),
                    mean=mean,change=mean-history["mean"]))
        values=[v["mean"] for v in sensitivity]
        active=[a for a in assets if a["paired"]]
        largest=max((a["weight_share"] for a in active),default=None)
        return dict(history=history,assets=assets,archived_assets=len(assets),paired_assets=len(active),
            archived_slots=sum(a["archived"] for a in assets),paired_slots=sum(a["paired"] for a in assets),
            attributed=attributed,largest_share=largest,dates=len(by_day),sensitivity=sensitivity,
            sensitivity_low=min(values) if values else None,sensitivity_high=max(values) if values else None)


def score34_contribution_chart(report):
    assets=[a for a in report["assets"] if a["contribution"] is not None]
    fig=go.Figure()
    fig.add_trace(go.Bar(y=[a["asset"] for a in assets],x=[float(a["contribution"]) for a in assets],
        orientation="h",marker_color=[GREEN if perf33_direction(a["contribution"])=="ABOVE" else
        RED if perf33_direction(a["contribution"])=="BELOW" else GRAY for a in assets],
        hovertemplate="%{y}: %{x:+.3f} pp<extra></extra>"))
    fig.update_layout(height=max(250,34*len(assets)+100),margin=dict(l=8,r=8,t=12,b=45),
        xaxis=dict(title="Contribution to mean paired excess (pp)",zeroline=True),
        yaxis=dict(type="category",autorange="reversed"),showlegend=False)
    return fig


def show_strategy_attribution_scorecard(credentials):
    with st.expander("Step 34 · Swing selection attribution & sensitivity (RESEARCH ONLY)",expanded=False):
        st.caption("Explains Step 33's mean excess by selected asset and tests how much the observed average changes when one original target date is omitted. Complete same-market paired targets only. No new data storage, signal changes, orders or execution authority.")
        days=st.selectbox("Attribution lookback (days)",list(BENCH32_DAYS),index=1,key="score34_days")
        if st.button("Load / refresh selection scorecard",use_container_width=True,key="score34_load"):
            st.session_state.pop(SCORE34_STATE,None)
            try:
                with st.spinner("Reading existing matched cohort research evidence…"):
                    st.session_state[SCORE34_STATE]=bench32_load(credentials,days)
            except Exception:
                st.error("Selection evidence unavailable or invalid. Check Step 32 benchmark access. No writes attempted.")
        h=st.session_state.get(SCORE34_STATE);now=datetime.now(timezone.utc)
        if (not isinstance(h,dict) or h.get("binding")!=account_binding(credentials) or h.get("days")!=days
            or not journal_access(credentials) or not risk_snapshot_fresh(h.get("started"),h.get("finished"),now)):
            st.session_state.pop(SCORE34_STATE,None);st.info("Load a fresh scorecard. No automatic requests.");return
        a,b=st.columns(2)
        with a:market=st.selectbox("Attribution asset class",list(PERF33_MARKETS),key="score34_market")
        with b:benchmark=st.selectbox("Attribution benchmark",list(PERF33_BENCHMARKS),key="score34_benchmark")
        try:r=score34_report(h["report"],market,benchmark)
        except (ValueError,KeyError,TypeError,DecimalException):
            st.error("Attribution could not reconcile to comparative performance evidence. Reload to verify.");return
        p=r["history"];q=p["counts"]
        a,b,c,d=st.columns(4)
        card(a,"Archived selection targets",str(p["total"]),BLUE,f"{r['archived_assets']} distinct selected assets")
        card(b,"Full source coverage",f"{p['full']} / {p['total']}",GREEN if p["total"] and p["full"]==p["total"] else AMBER if p["total"] else GRAY,
            "Complete same-market original source set")
        card(c,"Paired targets evaluated",f"{p['paired']} / {p['total']}",GREEN if p["paired"] else GRAY,
            f"{r['paired_assets']} selected assets · {r['dates']} target dates")
        card(d,"Mean paired excess",bench32_pp(p["mean"]),amount_color(p["mean"]),"Reconciles to Step 33")
        st.caption(f"Read {history27_display_time(p['asof'],True)} · {days}-day target window · {market} · {benchmark}.")
        if not p["total"]:
            st.info("No archived selections in this market and window.");return
        st.caption(f"Pending / partial: {q['PENDING / PARTIAL']} · no comparison peers: {q['NO PEERS']+q['NO OTHER PEERS']} · incomplete sources: {q['INCOMPLETE SOURCE COVERAGE']} · evidence issues: {q['EVIDENCE ISSUE']}. All excluded from attribution.")
        if p["paired"]:
            a,b,c=st.columns(3)
            card(a,"Selected appearances (paired)",str(r["paired_slots"]),BLUE,f"{r['archived_slots']} archived appearances; repeats not counted")
            card(b,"Largest asset weight share",f"{r['largest_share']:.2f}%",PURPLE,
                "Share of equal-weight paired research cohorts")
            card(c,"Reconciled attributed excess",bench32_pp(r["attributed"]),amount_color(r["attributed"]),
                "Sum of selected asset contributions")
            st.markdown("**Asset contribution to comparative performance**")
            st.plotly_chart(score34_contribution_chart(r),use_container_width=True,key="score34_contribution")
            st.caption("Each paired target has equal weight; each selected member has equal weight within its target. An asset's contribution is its member-minus-target-benchmark excess × those weights. Contributions reconcile before display rounding; they are not individual asset returns or actual P/L.")
        else:
            st.info("No completed full-coverage paired comparison yet. Archived selection frequencies are known; attribution and date sensitivity remain unavailable.")
        st.markdown("**Selected asset evidence**")
        analytics_table([{"Asset":a["asset"],"Archived targets selected":a["archived"],
            "Paired targets selected":a["paired"],
            "Paired research weight share":f"{a['weight_share']:.2f}%" if a["weight_share"] is not None else "—",
            "Mean net when paired / selected":outcome28_pct(a["mean_return"]),
            "Mean excess when paired / selected":bench32_pp(a["mean_excess"]),
            "Contribution to overall mean excess":bench32_pp(a["contribution"])} for a in r["assets"]])
        st.markdown("**Single-target-date sensitivity**")
        if not r["sensitivity"]:
            st.info("At least two distinct completed paired target dates are required to omit one date and retain another. No sensitivity range inferred.")
        else:
            a,b,c=st.columns(3)
            card(a,"Full-sample mean excess",bench32_pp(p["mean"]),amount_color(p["mean"]),f"{p['paired']} paired targets / {r['dates']} target dates")
            card(b,"Lowest leave-one-date mean",bench32_pp(r["sensitivity_low"]),amount_color(r["sensitivity_low"]),"One target date omitted")
            card(c,"Highest leave-one-date mean",bench32_pp(r["sensitivity_high"]),amount_color(r["sensitivity_high"]),"One target date omitted")
            analytics_table([{"Omitted original target date":str(x["day"]),"Excluded paired targets":x["removed"],
                "Remaining paired targets":x["remaining"],"Mean excess without date":bench32_pp(x["mean"]),
                "Change vs full sample":bench32_pp(x["change"])} for x in r["sensitivity"]])
            st.caption("The range is a descriptive leave-one-date-out sensitivity check, not a confidence interval or out-of-sample test. All paired targets on the omitted date are removed together.")
        st.warning("The sample can be small, correlated or overlap in time. Attribution is conditional on original frozen selections and matched outcomes; weight shares are research weights, not allocations. No asset ranking for future trades, strategy optimization, ownership, or actual execution.")


# Phase 11 Step 35 — explicit operational and forward-evidence acceptance review.
ACCEPT35_STATE="_alpaca_forward_acceptance_review"
ACCEPT35_DAYS=90
ACCEPT35_TARGETS=20
ACCEPT35_DATES=20
ACCEPT35_ASSETS={"US equities / ETFs":3,"Crypto":2}
ACCEPT35_HOURS=48
ACCEPT35_COMPLETED=ACCEPT35_HOURS-1
ACCEPT35_LATEST_MIN=90


def accept35_monitor(raw,read_at,now):
    """Existing 48-slot read; do not count the open hour or infer uptime."""
    h=history27_report(raw,read_at,ACCEPT35_HOURS)
    completed=[x for x in h["saved"] if x["slot"]<h["current"]]
    age=(now-h["saved"][0]["observed"]).total_seconds()/60 if h["saved"] else None
    if age is not None and age<0:raise ValueError("Future saved observation")
    context=sum(x["payload"]["context"] for x in completed)
    sources=sum(x["payload"]["source_ok"] for x in completed)
    if len(completed)!=h["complete_saved"]:raise ValueError("Inconsistent completed coverage")
    if h["missing"] or (age is not None and age>ACCEPT35_LATEST_MIN):
        coverage="BLOCKED"
    elif len(completed)!=ACCEPT35_COMPLETED or age is None:
        coverage="WAITING"
    else:coverage="VERIFIED"
    context_state="WAITING" if context<len(completed) or len(completed)<ACCEPT35_COMPLETED else "VERIFIED"
    return dict(coverage=coverage,context_state=context_state,completed=len(completed),missing=h["missing"],
        outside=h["outside"],age=age,verified=context,source_pass=sources)


def accept35_operational(ready,raw,now,flags_ok):
    """Explicit, non-authorizing policy for readiness evidence, separate from returns."""
    rows=[]
    def add(name,state,detail):
        rows.append({"Check":name,"Status":state,"Evidence":detail})
    add("Both paper execution flags explicitly OFF","VERIFIED" if flags_ok else "BLOCKED",
        "Checked at outer and available Step 29 read boundaries and this interaction; no control mutation.")
    if ready is None or raw is None:
        add("Current operational context","UNAVAILABLE","Step 29 account, reconciliation and controls could not be verified.")
        add("Current source, monitoring and forward ledger evidence","UNAVAILABLE","No source coverage or saved outcomes inferred.")
        return dict(status="BLOCKED" if not flags_ok else "UNAVAILABLE",rows=rows,monitor=None)
    ops=ready["operations"]
    if ops not in ("VERIFIED","BLOCKED","UNAVAILABLE"):raise ValueError("Invalid operational state")
    add("Step 29 current account / controls / reconciliation",ops,
        "Current Step 14, 17, 20–24 operational and safety context, never actual strategy ownership.")
    policy=ready["policy"]
    if policy not in ("VERIFIED","NO BATCH","BLOCKED","UNAVAILABLE"):raise ValueError("Invalid batch state")
    add("Step 14 candidate-batch policy","OBSERVED" if policy=="NO BATCH" else policy,
        "NO BATCH: no current candidates; no order size or new-buy eligibility proved." if policy=="NO BATCH" else
        "Existing hypothetical batch policy only; not authorization.")
    src=ready["source"]
    if src is None:
        add("Current Macro and Swing source integrity","UNAVAILABLE","Step 26 source diagnostic unavailable.")
    else:
        state="BLOCKED" if not src["source_gate"] else "WAITING" if src["missing"] else "VERIFIED"
        add("Current Macro and Swing source integrity",state,
            f"Macro {'verified' if src['macro_ok'] else 'blocked'}; Swing ledger {'valid' if src['ledger_ok'] else 'blocked'}; "
            f"{src['active']} future / {src['expired']} passed or too near / {src['missing']} missing. Passed targets are never reused.")
    monitor=None
    if raw.get("monitor") is not None and raw.get("monitor_at") is not None:
        try:monitor=accept35_monitor(raw["monitor"],raw["monitor_at"],now)
        except (ValueError,KeyError,TypeError,OverflowError):pass
    if monitor is None:
        add("Latest 47 completed hourly slots","UNAVAILABLE","Existing 48-slot history could not be validated.")
        add("Completed-slot context checks","UNAVAILABLE","No recorded context results inferred.")
    else:
        age=f"{monitor['age']:.0f} min" if monitor["age"] is not None else "unavailable"
        add("Latest 47 completed hourly slots",monitor["coverage"],
            f"{monitor['completed']} / {ACCEPT35_COMPLETED} saved; {monitor['missing']} missing inside returned span; "
            f"{monitor['outside']} outside span; latest {age} ago (maximum {ACCEPT35_LATEST_MIN} minutes).")
        add("Completed-slot context checks",monitor["context_state"],
            f"{monitor['verified']} / {monitor['completed']} recorded completed slots verified; context blocks remain fail-closed.")
        add("Completed-slot source gate observations","OBSERVED",
            f"{monitor['source_pass']} / {monitor['completed']} recorded completed slots passed the source gate. "
            "Source waits/blocks are not scheduler gaps; current source integrity is checked separately.")
    f=ready["forward"]
    if f is None:
        add("Step 13 saved forward ledger","UNAVAILABLE","Original observations and evaluations could not be verified.")
    else:
        state="WAITING" if f["assets"]!=len(STRATEGY_CORE) or f["awaiting"] else "VERIFIED"
        add("Step 13 saved forward ledger",state,
            f"{f['assets']} / {len(STRATEGY_CORE)} assets represented in the existing bounded source read; "
            f"{f['evaluated']} / {f['total']} evaluated; {f['pending']} endpoint pending; "
            f"{f['awaiting']} completed endpoints awaiting saving. Pending is not a failed return.")
    o=ready["outcomes"]
    if o is None:
        add("Step 28 retained target identity","UNAVAILABLE","Distinct original target evidence could not be verified.")
    else:
        issues=o["mismatched"]+o["unidentified"]
        add("Step 28 retained target identity","BLOCKED" if issues else "VERIFIED",
            f"{len(o['rows'])} distinct retained Swing targets; {issues} unmatched or unidentified reviews. "
            "No records is not positive strategy evidence.")
    if ready["issues"]:
        add("Read integrity","UNAVAILABLE","One or more Step 29 sources failed revalidation: "+" · ".join(ready["issues"]))
    states={x["Status"] for x in rows}
    status=next((x for x in ("BLOCKED","UNAVAILABLE","WAITING") if x in states),"VERIFIED")
    return dict(status=status,rows=rows,monitor=monitor)


def accept35_market(report,market):
    """Fixed illustrative collection milestone, not a trading or statistical threshold."""
    if market not in ACCEPT35_ASSETS:raise ValueError("Unknown market")
    if report is None:
        return dict(market=market,status="UNAVAILABLE",total=None,paired=None,dates=None,assets=None,
            full=None,pending=None,due=None,incomplete=None,issues=None,mean=None,median=None,peer=None)
    p=perf33_report(report,market,"Available universe")
    peer=perf33_report(report,market,"Unselected BUY/BUY peers")
    q=p["counts"]
    due=sum(x["status"]=="PENDING / PARTIAL" and x["complete"]<=p["asof"] for x in p["rows"])
    floor=(p["paired"]>=ACCEPT35_TARGETS and p["dates"]>=ACCEPT35_DATES and p["assets"]>=ACCEPT35_ASSETS[market])
    if q["EVIDENCE ISSUE"]:status="BLOCKED"
    elif not floor or due:status="COLLECTING"
    else:status="SAMPLE FLOOR MET"
    return dict(market=market,status=status,total=p["total"],paired=p["paired"],dates=p["dates"],assets=p["assets"],
        full=p["full"],pending=q["PENDING / PARTIAL"],due=due,incomplete=q["INCOMPLETE SOURCE COVERAGE"],
        issues=q["EVIDENCE ISSUE"],mean=p["mean"],median=p["median"],peer=peer["paired"])


def accept35_load(credentials):
    """Explicit bounded, same-account reads of existing Step 29 and Step 32 evidence."""
    if not journal_access(credentials):raise ValueError("Unlock desk first")
    started=datetime.now(timezone.utc);flags_start=fill_audit_flags_off()
    ref=read_paper("journal_identity",*credentials)
    if not isinstance(ref,str) or not JOURNAL_REF.fullmatch(ref):raise ValueError("Invalid paper identity")
    ready=benchmark=None;issues=[]
    try:ready=readiness29_load(credentials)
    except Exception:issues.append("Step 29 operational evidence unavailable")
    if ready is not None:
        if (ready.get("binding")!=account_binding(credentials) or
            (ready.get("decision") is not None and ready["decision"].get("ref")!=ref)):
            raise ValueError("Account identity changed")
    try:
        raw=Bench32ReadDB().read(ref,ACCEPT35_DAYS)
        benchmark=bench32_report(raw,ACCEPT35_DAYS,datetime.now(timezone.utc))
    except Exception:issues.append("Step 32 archived benchmark evidence unavailable")
    if read_paper("journal_identity",*credentials)!=ref or not journal_access(credentials):
        raise ValueError("Account or access changed")
    finished=datetime.now(timezone.utc);flags_end=fill_audit_flags_off()
    if not risk_snapshot_fresh(started,finished,finished):raise ValueError("Acceptance review expired")
    return dict(binding=account_binding(credentials),ref=ref,started=started,finished=finished,
        flags_off=flags_start is True and flags_end is True,ready=ready,benchmark=benchmark,issues=issues)


def accept35_report(data,now,flags_now):
    if (not isinstance(data,dict) or type(flags_now) is not bool or type(data.get("flags_off")) is not bool
        or not risk_snapshot_fresh(data.get("started"),data.get("finished"),now)):
        raise ValueError("Invalid acceptance read")
    ready=data.get("ready");b=data.get("benchmark");issues=list(data["issues"])
    flags_ok=data["flags_off"] and flags_now and (ready is None or ready.get("flags_off") is True)
    r=None
    if ready is not None:
        if ready.get("binding")!=data["binding"]:raise ValueError("Account scope changed")
        try:r=readiness29_report(ready,now,flags_ok)
        except Exception:issues.append("Step 29 evidence could not be revalidated")
    if b is not None and (b.get("days")!=ACCEPT35_DAYS or not prep_current_time(b.get("asof"),now,timedelta(minutes=5))):
        b=None;issues.append("Step 32 evidence expired or invalid")
    ops=accept35_operational(r,ready,now,flags_ok)
    markets=[]
    for market in PERF33_MARKETS:
        try:markets.append(accept35_market(b,market))
        except (ValueError,TypeError,KeyError,DecimalException):
            markets.append(accept35_market(None,market));issues.append(f"{market} paired evidence could not be revalidated")
    return dict(operations=ops,markets=markets,flags_ok=flags_ok,issues=list(dict.fromkeys(issues)),
        strategy_effectiveness="NOT ESTABLISHED",execution="DISABLED")


def show_forward_acceptance_review(credentials):
    with st.expander("Step 35 · Operational & forward-evidence acceptance (REVIEW ONLY)",expanded=False):
        st.caption("Consolidates existing Step 29 operational checks and Step 33 full-source paired evidence. Fixed initial research collection milestones are engineering review criteria only; no effectiveness threshold, ownership, order permission or trading route.")
        if st.button("Load / refresh acceptance review",use_container_width=True,key="accept35_load"):
            st.session_state.pop(ACCEPT35_STATE,None)
            try:
                with st.spinner("Reading current account, monitoring and archived forward evidence…"):
                    st.session_state[ACCEPT35_STATE]=accept35_load(credentials)
            except Exception:st.error("Acceptance review unavailable or account access changed. No writes attempted.")
        h=st.session_state.get(ACCEPT35_STATE);now=datetime.now(timezone.utc)
        if (not isinstance(h,dict) or h.get("binding")!=account_binding(credentials) or
            not journal_access(credentials) or not risk_snapshot_fresh(h.get("started"),h.get("finished"),now)):
            st.session_state.pop(ACCEPT35_STATE,None);st.info("Load a fresh acceptance review. No background requests.");return
        try:r=accept35_report(h,now,fill_audit_flags_off())
        except Exception:
            st.session_state.pop(ACCEPT35_STATE,None);st.error("Acceptance evidence inconsistent. Reload before reviewing.");return
        a,b,c,d=st.columns(4)
        ops=r["operations"]["status"]
        card(a,"Operational evidence",ops,GREEN if ops=="VERIFIED" else RED if ops=="BLOCKED" else AMBER,
            "Current operational checks and recent recorded coverage")
        for col,q in zip((b,c),r["markets"]):
            state=q["status"]
            card(col,q["market"]+" research",state,GREEN if state=="SAMPLE FLOOR MET" else RED if state=="BLOCKED" else AMBER,
                f"{q['dates']} / {ACCEPT35_DATES} distinct evaluated target dates" if q["dates"] is not None else "No validated evidence")
        card(d,"Strategy execution","DISABLED",RED,"No strategy order or ownership route")
        st.caption(f"Read {history27_display_time(h['started'],True)} – {history27_display_time(h['finished'],True)}. "
            "Separate non-atomic reads; five-minute interactive expiry. Current checks are not continuous guarantees.")
        if not r["flags_ok"]:st.error("Safety review blocked: execution flags were not explicitly OFF at all observed checks and this interaction.")
        if r["issues"]:st.warning("Unavailable / invalid evidence: "+" · ".join(r["issues"]))
        st.markdown("**Operational evidence checklist**")
        analytics_table(r["operations"]["rows"])
        st.markdown("**Forward research collection milestones · last 90 days**")
        st.caption(f"Initial sample floor per market: {ACCEPT35_TARGETS} complete full-coverage paired cohorts, "
            f"{ACCEPT35_DATES} distinct original target dates and {ACCEPT35_ASSETS[PERF33_MARKETS[0]]} equity/ETF or "
            f"{ACCEPT35_ASSETS[PERF33_MARKETS[1]]} crypto selected assets. BTC Macro and BUY/BUY peer comparisons are not pooled into this floor.")
        analytics_table([{"Market":q["market"],"Collection status":q["status"],"Archived targets":q["total"],
            "Full source coverage":f"{q['full']} / {q['total']}" if q["total"] is not None else "—",
            "Paired cohorts":f"{q['paired']} / {ACCEPT35_TARGETS}" if q["paired"] is not None else "—",
            "Distinct target dates":f"{q['dates']} / {ACCEPT35_DATES}" if q["dates"] is not None else "—",
            "Distinct evaluated selected assets":f"{q['assets']} / {ACCEPT35_ASSETS[q['market']]}" if q["assets"] is not None else "—",
            "Pending / partial":q["pending"],"Completed endpoints awaiting evaluation":q["due"],
            "Incomplete sources (excluded)":q["incomplete"],"Evidence issues":q["issues"],
            "Mean excess (descriptive)":bench32_pp(q["mean"]),"Median excess (descriptive)":bench32_pp(q["median"]),
            "Complete BUY/BUY peer comparisons (supplementary)":q["peer"]} for q in r["markets"]])
        st.info("Reaching a sample floor only means enough observations for a separate research review. It does not establish profitability, a statistically valid edge, real fill quality, actual ownership or sell authorization. Negative and positive outcomes count toward the same evidence floor.")
        st.warning("Macro BTC strategy effectiveness requires a separate long-horizon review. No amount of passing checks here authorizes entry, exit, paper automation or live execution. No data writes or new orders.")


# Phase 11 Step 36 — bounded monitoring diagnostics, not scheduler telemetry.
MON36_STATE="_alpaca_monitor_diagnostic"
MON36_HOURS=(48,168,336)
MON36_GATES={"READ_UNAVAILABLE","Snapshot freshness","Step 22 exact broker evidence","Step 23 rehearsal saved",
    "Both execution flags OFF","All three prior controls stopped","Complete holdings valuation",
    "Enabled research sources","Combined hypothetical entry policy"}


def mon36_runs(timeline,state):
    """Contiguous completed UTC slots only; open hour never enters a gap."""
    runs=[]
    for x in timeline:
        if x["completed"] and x["state"]==state:
            if runs and x["slot"]==runs[-1]["last"]+timedelta(hours=1):
                runs[-1]["last"]=x["slot"];runs[-1]["hours"]+=1
            else:runs.append(dict(first=x["slot"],last=x["slot"],hours=1))
    return runs


def mon36_report(raw,hours,now):
    """Validate the compact read and enumerate observed, missing and unknown slots."""
    keys={"as_of","hours","retention_floor","retained_count","earliest_slot","latest_observed","rows"}
    if (hours not in MON36_HOURS or not isinstance(raw,dict) or set(raw)!=keys
        or type(raw["hours"]) is not int or raw["hours"]!=hours
        or type(raw["retained_count"]) is not int or not 0<=raw["retained_count"]<=336
        or not isinstance(raw["rows"],list) or len(raw["rows"])>hours
        or len(raw["rows"])>raw["retained_count"]):
        raise ValueError("Invalid diagnostic response")
    asof=planner_timestamp(raw["as_of"])
    if not prep_current_time(asof,now,timedelta(minutes=5)):raise ValueError("Stale diagnostic read")
    current=asof.replace(minute=0,second=0,microsecond=0)
    floor=current-timedelta(hours=hours-1);retention=current-timedelta(hours=335)
    if planner_timestamp(raw["retention_floor"])!=retention:raise ValueError("Unexpected retention window")
    n=raw["retained_count"]
    earliest=planner_timestamp(raw["earliest_slot"]) if raw["earliest_slot"] is not None else None
    latest=planner_timestamp(raw["latest_observed"]) if raw["latest_observed"] is not None else None
    if not n:
        if earliest is not None or latest is not None or raw["rows"]:raise ValueError("Inconsistent empty history")
    elif (earliest is None or latest is None or earliest!=earliest.replace(minute=0,second=0,microsecond=0)
         or not retention<=earliest<=latest<=asof
         or n>int((latest.replace(minute=0,second=0,microsecond=0)-earliest).total_seconds()/3600)+1):
        raise ValueError("Invalid retained-span evidence")
    rows={};last=None
    rkeys={"slot_utc","observed_utc","policy","context","source_ok","entries","blocked_gates",
           "asset_count","entry_count","context_block_count"}
    for x in raw["rows"]:
        if (not isinstance(x,dict) or set(x)!=rkeys or x["policy"]!=MON25_POLICY
            or type(x["context"]) is not bool or type(x["source_ok"]) is not bool
            or type(x["entries"]) is not int or not 0<=x["entries"]<=4
            or type(x["asset_count"]) is not int or x["asset_count"]!=len(MON25_ASSETS)
            or type(x["entry_count"]) is not int or x["entry_count"]!=x["entries"]
            or type(x["context_block_count"]) is not int or not 0<=x["context_block_count"]<=len(MON25_ASSETS)
            or not isinstance(x["blocked_gates"],list) or not all(isinstance(g,str) and g in MON36_GATES for g in x["blocked_gates"])
            or len(set(x["blocked_gates"]))!=len(x["blocked_gates"])
            or (not x["context"] and x["context_block_count"]!=len(MON25_ASSETS))
            or (x["entries"] and not (x["context"] and x["source_ok"]))):
            raise ValueError("Invalid compact saved evidence")
        slot=planner_timestamp(x["slot_utc"]);observed=planner_timestamp(x["observed_utc"])
        if (slot!=observed.replace(minute=0,second=0,microsecond=0) or not floor<=slot<=current
            or earliest is None or slot<earliest or latest is None or observed>latest or observed>asof
            or (last is not None and slot>=last)):
            raise ValueError("Invalid saved slot chronology")
        last=slot
        rows[slot]=dict(slot=slot,observed=observed,context=x["context"],source=x["source_ok"],
            gates=tuple(x["blocked_gates"]),entries=x["entries"],
            offset=(observed-slot).total_seconds())
    if n:
        if earliest>=floor and (len(rows)!=n or min(rows,default=None)!=earliest):
            raise ValueError("Incomplete selected history response")
        if earliest<floor and (len(rows)>=n or n-len(rows)>int((min(floor,latest.replace(minute=0,second=0,microsecond=0)+timedelta(hours=1))-earliest).total_seconds()/3600)):
            raise ValueError("Invalid retained-count evidence")
        # The newest retained record must be returned if it is in this window.
        latest_slot=latest.replace(minute=0,second=0,microsecond=0)
        if latest_slot>=floor and (not rows or max(rows)!=latest_slot or rows[latest_slot]["observed"]!=latest):
            raise ValueError("Latest saved observation not returned")
        if latest_slot<floor and rows:raise ValueError("Inconsistent selected history")
    timeline=[];daily={}
    for i in range(hours):
        slot=floor+timedelta(hours=i);complete=slot<current;r=rows.get(slot)
        if r is not None:
            state="RECORDED"
            recorded="CONTEXT BLOCK" if not r["context"] else "SOURCE BLOCK" if not r["source"] else "OTHER GATE BLOCK" if r["gates"] else "CHECKS RECORDED"
        else:
            state="CURRENT HOUR OPEN" if not complete else "OUTSIDE RETAINED SPAN" if earliest is None or slot<earliest else "MISSING RECORD"
            recorded=None
        row=dict(slot=slot,completed=complete,state=state,recorded=recorded,evidence=r)
        timeline.append(row)
        if complete:
            d=daily.setdefault(slot.date(),dict(day=slot.date(),completed=0,saved=0,missing=0,outside=0,context_blocks=0,source_blocks=0,other_blocks=0))
            d["completed"]+=1
            if r:
                d["saved"]+=1;d["context_blocks"]+=int(not r["context"])
                d["source_blocks"]+=int(not r["source"]);d["other_blocks"]+=int(recorded=="OTHER GATE BLOCK")
            elif state=="MISSING RECORD":d["missing"]+=1
            else:d["outside"]+=1
    completed=[v for v in timeline if v["completed"]]
    saved=[x for x in completed if x["evidence"] is not None]
    missing=sum(x["state"]=="MISSING RECORD" for x in completed)
    outside=sum(x["state"]=="OUTSIDE RETAINED SPAN" for x in completed)
    if len(saved)+missing+outside!=hours-1:raise ValueError("Incomplete coverage accounting")
    gaps=mon36_runs(timeline,"MISSING RECORD")
    recent=[v for v in completed if v["slot"]>=current-timedelta(hours=47)]
    recent_saved=sum(v["state"]=="RECORDED" for v in recent)
    recent_missing=sum(v["state"]=="MISSING RECORD" for v in recent)
    recent_outside=sum(v["state"]=="OUTSIDE RETAINED SPAN" for v in recent)
    age=(asof-latest).total_seconds()/60 if latest is not None else None
    status="BLOCKED" if recent_missing or (age is not None and age>ACCEPT35_LATEST_MIN) else "WAITING" if recent_saved<47 or age is None else "VERIFIED"
    offsets=[v["evidence"]["offset"] for v in saved]
    return dict(asof=asof,hours=hours,floor=floor,current=current,retention=retention,earliest=earliest,latest=latest,
        retained=n,completed=len(completed),saved=len(saved),missing=missing,outside=outside,
        context_blocks=sum(not v["evidence"]["context"] for v in saved),
        source_blocks=sum(not v["evidence"]["source"] for v in saved),
        other_blocks=sum(v["recorded"]=="OTHER GATE BLOCK" for v in saved),
        coverage_state=status,recent_saved=recent_saved,recent_missing=recent_missing,recent_outside=recent_outside,
        age=age,gaps=gaps,longest=max((g["hours"] for g in gaps),default=0),
        early=sum(v<15*60 for v in offsets),late=sum(v>=53*60 for v in offsets),
        minimum_offset=min(offsets) if offsets else None,maximum_offset=max(offsets) if offsets else None,
        daily=list(daily.values()),timeline=timeline)


class Mon36ReadDB:
    """Compact fixed read RPC only. No mutation methods or schedule access."""
    def __init__(self):
        from strategy_shadow_core import Ledger
        self.ledger=Ledger(journal_secret("SUPABASE_URL"),journal_secret("STRATEGY_SHADOW_SUPABASE_KEY") or journal_secret("SUPABASE_KEY"))
    def read(self,ref,hours):
        if not isinstance(ref,str) or not JOURNAL_REF.fullmatch(ref) or hours not in MON36_HOURS:
            raise ValueError("Invalid diagnostic scope")
        url=self.ledger.base+"rpc/strategy_monitor_diagnostic_read"
        try:
            req=Request(url,headers=self.ledger.headers,method="POST",
                data=json.dumps({"p_account_ref":ref,"p_hours":hours},allow_nan=False,separators=(",",":")).encode())
            with build_opener(NoRedirect()).open(req,timeout=15) as response:
                if response.geturl()!=url:raise ValueError("Unexpected response URL")
                body=response.read(MAX_RESPONSE_BYTES+1)
            if len(body)>MAX_RESPONSE_BYTES:raise ValueError("Diagnostic reply too large")
            return json.loads(body)
        except Exception:raise RuntimeError("Monitoring diagnostic read unavailable.") from None


def mon36_load(credentials,hours):
    if not journal_access(credentials):raise ValueError("Desk access expired")
    started=datetime.now(timezone.utc)
    ref=read_paper("journal_identity",*credentials)
    if not isinstance(ref,str) or not JOURNAL_REF.fullmatch(ref):raise ValueError("Invalid paper account")
    raw=Mon36ReadDB().read(ref,hours)
    if read_paper("journal_identity",*credentials)!=ref or not journal_access(credentials):
        raise ValueError("Account or access changed")
    finished=datetime.now(timezone.utc)
    if not risk_snapshot_fresh(started,finished,finished):raise ValueError("Diagnostic read window expired")
    return dict(binding=account_binding(credentials),ref=ref,started=started,finished=finished,hours=hours,
        report=mon36_report(raw,hours,finished))


def mon36_offset(value):
    if value is None:return "—"
    seconds=int(value)
    return f"{seconds//60:02d}:{seconds%60:02d}"


def mon36_chart(r):
    fig=go.Figure()
    d=r["daily"];labels=[str(x["day"]) for x in d]
    for key,label,color in (("saved","Recorded",GREEN),("missing","Missing inside span",RED),("outside","Outside retained span",GRAY)):
        fig.add_trace(go.Bar(x=labels,y=[x[key] for x in d],name=label,marker_color=color,
            hovertemplate="%{x}: %{y} completed UTC hours<extra></extra>"))
    fig.update_layout(height=280,barmode="stack",margin=dict(l=8,r=8,t=28,b=45),
        xaxis=dict(type="category",title="UTC date"),yaxis=dict(title="Completed hourly slots",dtick=6),
        legend=dict(orientation="h",y=1.15),hovermode="x unified")
    return fig


def show_monitor_diagnostics(credentials):
    with st.expander("Step 36 · Monitoring reliability & exact gap diagnostics (READ ONLY)",expanded=False):
        st.caption("Compact account-scoped read of the existing 14-day rolling history. Distinguishes saved observations, missing slots inside their retained span, and hours before any retained evidence. No backfill, job changes, broker mutations or new stored records.")
        hours=st.selectbox("Monitoring window (UTC hourly slots, current included)",list(MON36_HOURS),
            format_func=lambda v:{48:"48 hours",168:"7 days",336:"14 days"}[v],key="mon36_hours")
        if st.button("Load / refresh monitoring diagnostics",use_container_width=True,key="mon36_load"):
            st.session_state.pop(MON36_STATE,None)
            try:
                with st.spinner("Reading bounded retained monitoring evidence…"):
                    st.session_state[MON36_STATE]=mon36_load(credentials,hours)
            except Exception:st.error("Monitoring diagnostics unavailable or invalid. Check Step 36 SQL and Step 25 history. No writes attempted.")
        h=st.session_state.get(MON36_STATE);now=datetime.now(timezone.utc)
        if (not isinstance(h,dict) or h.get("binding")!=account_binding(credentials) or h.get("hours")!=hours
            or not journal_access(credentials) or not risk_snapshot_fresh(h.get("started"),h.get("finished"),now)):
            st.session_state.pop(MON36_STATE,None);st.info("Load a fresh diagnostic view. No automatic requests.");return
        r=h["report"]
        a,b,c,d=st.columns(4)
        card(a,"Recent monitoring coverage",r["coverage_state"],GREEN if r["coverage_state"]=="VERIFIED" else RED if r["coverage_state"]=="BLOCKED" else AMBER,
            f"{r['recent_saved']} / 47 completed UTC slots · Step 35 coverage only")
        card(b,"Recorded completed slots",f"{r['saved']} / {r['completed']}",GREEN if r["saved"]==r["completed"] else BLUE,
            f"{hours}-hour selected window, current excluded")
        card(c,"Missing inside retained span",str(r["missing"]),RED if r["missing"] else GRAY,
            f"{len(r['gaps'])} contiguous gap(s) · longest {r['longest']} h")
        card(d,"Outside retained span",str(r["outside"]),AMBER if r["outside"] else GRAY,"No evidence of job start or earlier records")
        age=f"{r['age']:.0f} min" if r["age"] is not None else "unavailable"
        st.caption(f"Server read {history27_display_time(r['asof'],True)} · earliest eligible retained slot {history27_display_time(r['earliest'],True)} · "
            f"last saved observation {history27_display_time(r['latest'],True)} (age as of read: {age}) · "
            f"retention floor {history27_display_time(r['retention'],True)}. {r['retained']} rows retained within the current 14-day bound.")
        st.markdown("**Saved and missing hourly observations · UTC dates**")
        st.plotly_chart(mon36_chart(r),use_container_width=True,key="mon36_coverage_chart")
        st.caption("Boundary UTC dates may have fewer than 24 hours. Current UTC hour is excluded from all bars and gap totals. Context and source blocks remain recorded observations, not gaps.")
        a,b,c=st.columns(3)
        card(a,"Recorded context blocks",str(r["context_blocks"]),AMBER if r["context_blocks"] else GRAY,"Completed saved slots only")
        card(b,"Recorded source blocks",str(r["source_blocks"]),AMBER if r["source_blocks"] else GRAY,"May overlap context blocks")
        card(c,"Other recorded gate blocks",str(r["other_blocks"]),AMBER if r["other_blocks"] else GRAY,"Context and sources verified")
        st.markdown("**Exact missing-record runs (inside the retained span)**")
        if not r["gaps"]:
            st.info("No missing completed slots inside the retained span in this window. Hours before the first retained evidence remain unknown.")
        else:
            analytics_table([{"First missing slot (LA)":history27_display_time(g["first"],True),
                "Last missing slot (LA)":history27_display_time(g["last"],True),"Missing hours":g["hours"],
                "UTC start (inclusive)":history27_display_time(g["first"]),
                "UTC end (exclusive)":history27_display_time(g["last"]+timedelta(hours=1))} for g in reversed(r["gaps"])])
            one=st.selectbox("Inspect missing UTC interval",list(reversed(r["gaps"])),
                format_func=lambda g:f"{history27_display_time(g['first'])} · {g['hours']} hour(s)",key="mon36_gap")
            st.caption(f"Compare the workflow records around {history27_display_time(one['first']-timedelta(hours=1))} "
                f"through {history27_display_time(one['last']+timedelta(hours=2))}. Check actual run start, dry-run/save mode, "
                "observed UTC and the Shadow history receipt. A missing snapshot does not identify the cause.")
        st.markdown("**Capture timing within the actual UTC slot**")
        st.caption(f"{r['early']} completed saved observation(s) before minute 15; {r['late']} at/after minute 53; "
            f"recorded offset range {mon36_offset(r['minimum_offset'])}–{mon36_offset(r['maximum_offset'])} (mm:ss). "
            "These are bucket offsets, not measured queue delays. The original Step 25 project workflow used minute :53; "
            "verify the current MAIN schedule. A queued or long-running save can cross the hour; same-slot saves may be deduplicated. "
            "Manual runs and configuration changes can also affect timing.")
        st.markdown("**Daily diagnostic totals**")
        analytics_table([{"UTC date":str(x["day"]),"Completed hours":x["completed"],"Saved":x["saved"],
            "Missing inside span":x["missing"],"Outside span":x["outside"],
            "Context blocks (saved)":x["context_blocks"],"Source blocks (saved)":x["source_blocks"],
            "Other blocks (saved)":x["other_blocks"]} for x in reversed(r["daily"])])
        with st.expander("Inspect exact hourly slots (newest first)",expanded=False):
            filt=st.selectbox("Show hourly rows",["All slots","Missing inside span","Recorded with gate blocks","Outside retained span"],key="mon36_filter")
            vals=[]
            for x in reversed(r["timeline"]):
                e=x["evidence"]
                if filt=="Missing inside span" and x["state"]!="MISSING RECORD":continue
                if filt=="Outside retained span" and x["state"]!="OUTSIDE RETAINED SPAN":continue
                if filt=="Recorded with gate blocks" and (not e or x["recorded"]=="CHECKS RECORDED"):continue
                vals.append({"Slot UTC":history27_display_time(x["slot"]),"Slot (LA)":history27_display_time(x["slot"],True),
                    "Hour":"Completed" if x["completed"] else "Open","Record":x["state"],"Recorded check":x["recorded"],
                    "Observed UTC":history27_display_time(e["observed"]) if e else "—",
                    "Within slot (mm:ss)":mon36_offset(e["offset"]) if e else "—",
                    "Context":("VERIFIED" if e["context"] else "BLOCKED") if e else "—",
                    "Source":("PASS" if e["source"] else "BLOCKED") if e else "—",
                    "Entry reviews":e["entries"] if e else None,"Blocked gates":" / ".join(e["gates"]) if e else "—"})
            if vals:analytics_table(vals)
            else:st.info("No slots match this filter.")
        st.warning("This is evidence coverage, not GitHub Actions or cron uptime, trigger attribution, or proof of successful order execution. Missing slots are never backfilled. Check scheduler/job logs separately before changing the schedule. No orders, strategy ownership or execution authority.")


# Phase 11 Step 38 — post-Step-37 recorded-evidence stabilization.
STAB38_STATE="_alpaca_monitor_stabilization"
STAB38_START=datetime(2026,12,24,23,0,tzinfo=timezone.utc)
STAB38_REQUIRED=48
STAB38_READ_HOURS=168


def stab38_counts(rows):
    """Count complete rows only, preserving unknown evidence and gate blocks."""
    if any(not x["completed"] for x in rows):raise ValueError("Open hour in completed window")
    saved=[x["evidence"] for x in rows if x["state"]=="RECORDED"]
    missing=sum(x["state"]=="MISSING RECORD" for x in rows)
    outside=sum(x["state"]=="OUTSIDE RETAINED SPAN" for x in rows)
    if len(saved)+missing+outside!=len(rows):raise ValueError("Invalid stabilization coverage")
    return dict(elapsed=len(rows),saved=len(saved),missing=missing,outside=outside,
        context=sum(e["context"] is True for e in saved),
        source_blocks=sum(e["source"] is False for e in saved),
        other_blocks=sum(x["recorded"]=="OTHER GATE BLOCK" for x in rows),
        early=sum(e["offset"]<13*60 for e in saved),
        primary_window=sum(13*60<=e["offset"]<37*60 for e in saved),
        fallback_window=sum(e["offset"]>=37*60 for e in saved))


def stab38_load(credentials):
    """Existing Step 36 bounded read; flags checked at both observed boundaries."""
    flags_start=fill_audit_flags_off()
    h=mon36_load(credentials,STAB38_READ_HOURS)
    flags_end=fill_audit_flags_off()
    if not journal_access(credentials):raise ValueError("Desk access expired")
    return {**h,"flags_off":flags_start is True and flags_end is True}


def stab38_report(h,now,flags_now):
    """A rolling 48 *completed* post-cutover UTC-hour review.

    The boundary is a chosen review start, not provider-verified deployment time.
    Coverage never implies trigger identity, uptime, source availability, returns,
    or permission to trade. Use only the validated Step 36 timeline.
    """
    if (not isinstance(h,dict) or h.get("hours")!=STAB38_READ_HOURS
        or type(h.get("flags_off")) is not bool or type(flags_now) is not bool
        or not risk_snapshot_fresh(h.get("started"),h.get("finished"),now)):
        raise ValueError("Invalid or expired stabilization read")
    r=h["report"]
    if (r["hours"]!=STAB38_READ_HOURS or not prep_current_time(r["asof"],now,timedelta(minutes=5))
        or r["current"]!=now.astimezone(timezone.utc).replace(minute=0,second=0,microsecond=0)):
        raise ValueError("Reload after UTC hour rollover")
    hour=r["current"];floor=hour-timedelta(hours=STAB38_READ_HOURS-1);timeline=r["timeline"]
    if (r["floor"]!=floor or len(timeline)!=STAB38_READ_HOURS or
        any(x["slot"]!=floor+timedelta(hours=i) or x["completed"]!=(i<STAB38_READ_HOURS-1)
            for i,x in enumerate(timeline))):
        raise ValueError("Invalid stabilization timeline")
    # No credit for pre-change observations or the current, unfinished hour.
    elapsed=max(0,int((hour-STAB38_START).total_seconds()//3600))
    start=max(STAB38_START,hour-timedelta(hours=STAB38_REQUIRED))
    complete=[x for x in timeline if x["completed"] and x["slot"]>=STAB38_START]
    select=[x for x in complete if x["slot"]>=start]
    q=stab38_counts(select);retained=stab38_counts(complete)
    if q["elapsed"]!=min(elapsed,STAB38_REQUIRED):raise ValueError("Incomplete stabilization window")
    # Capture recency includes a real current-hour record, but not a pre-change record.
    post=[x["evidence"] for x in timeline if x["slot"]>=STAB38_START and x["state"]=="RECORDED"]
    latest=post[-1]["observed"] if post else None
    age=max(0.0,(now-latest).total_seconds()/60) if latest is not None else None
    stale=age is not None and age>ACCEPT35_LATEST_MIN
    missing_recent=q["missing"]>0
    unknown_recent=q["outside"]>0
    coverage=("BLOCKED" if missing_recent or stale else "INCOMPLETE" if unknown_recent else
              "VERIFIED" if q["saved"]==STAB38_REQUIRED and age is not None else "COLLECTING")
    context_blocks=q["saved"]-q["context"]
    context=("BLOCKED" if context_blocks else "VERIFIED" if q["context"]==STAB38_REQUIRED else "COLLECTING")
    flags=h["flags_off"] and flags_now
    status=("BLOCKED" if not flags or coverage=="BLOCKED" or context=="BLOCKED" else
            "INCOMPLETE" if coverage=="INCOMPLETE" else
            "EVIDENCE MET" if coverage=="VERIFIED" and context=="VERIFIED" else "COLLECTING")
    streak=0
    for x in reversed(complete):
        if x["state"]!="RECORDED":break
        streak+=1
    current=timeline[-1]
    first_end=STAB38_START+timedelta(hours=STAB38_REQUIRED)
    initial=None
    if floor<=STAB38_START:
        first=[x for x in complete if x["slot"]<first_end]
        initial=stab38_counts(first)
        if initial["elapsed"]!=min(elapsed,STAB38_REQUIRED):raise ValueError("Incomplete initial window")
    return dict(status=status,coverage=coverage,context=context,flags=flags,window=q,
        retained=retained,elapsed=elapsed,start=start,end=hour,asof=r["asof"],
        latest=latest,age=age,stale=stale,streak=streak,initial=initial,first_end=first_end,
        current_saved=current["slot"]>=STAB38_START and current["state"]=="RECORDED",
        exceptions=[x for x in select if x["state"]!="RECORDED" or x["recorded"]!="CHECKS RECORDED"],
        retention_unknown=max(0,elapsed-len(complete)))


def show_monitor_stabilization(credentials):
    with st.expander("Step 38 · Post-change monitoring stabilization (REVIEW ONLY)",expanded=False):
        st.caption("Engineering evidence review for the Step 37 scheduling change, based only on existing recorded hourly observations. "
            "Primary :13 / fallback :37 are intended trigger times, not measured scheduler events. No new records or trading routes.")
        if st.button("Load / refresh stabilization evidence",use_container_width=True,key="stab38_load"):
            st.session_state.pop(STAB38_STATE,None)
            try:
                with st.spinner("Reading bounded post-change monitoring evidence…"):
                    st.session_state[STAB38_STATE]=stab38_load(credentials)
            except Exception:st.error("Stabilization evidence unavailable or account access changed. No writes attempted.")
        h=st.session_state.get(STAB38_STATE);now=datetime.now(timezone.utc)
        if (not isinstance(h,dict) or h.get("binding")!=account_binding(credentials)
            or not journal_access(credentials) or not risk_snapshot_fresh(h.get("started"),h.get("finished"),now)):
            st.session_state.pop(STAB38_STATE,None);st.info("Load a fresh review. No background requests.");return
        try:r=stab38_report(h,now,fill_audit_flags_off())
        except Exception:
            st.session_state.pop(STAB38_STATE,None)
            st.error("Evidence expired or inconsistent (including an hour rollover). Reload to verify.");return
        q=r["window"];a,b,c,d=st.columns(4)
        color=lambda status:GREEN if status in ("VERIFIED","EVIDENCE MET") else RED if status=="BLOCKED" else AMBER
        card(a,"Post-change evidence",r["status"],color(r["status"]),"48 completed hours + verified context + OFF flags")
        card(b,"Recorded review hours",f"{q['saved']} / {STAB38_REQUIRED}",color(r["coverage"]),
            f"{q['elapsed']} completed hours eligible in rolling review")
        card(c,"Consecutive saved hours",str(r["streak"]),GREEN if r["streak"]>=STAB38_REQUIRED else BLUE,
            "Latest completed post-change run · bounded 7-day read")
        age=f"{r['age']:.1f} min" if r["age"] is not None else "—"
        card(d,"Latest post-change capture age",age,RED if r["stale"] else GREEN if r["age"] is not None else GRAY,
            "Recency limit 90 minutes · current-hour capture eligible for age only")
        st.caption(f"Review start: {history27_display_time(STAB38_START,True)} ({history27_display_time(STAB38_START)}). "
            "First full hour after Step 37 setup; chosen boundary, not verified scheduler start. Earlier manual tests never count. "
            f"First 48-hour window can complete at {history27_display_time(r['first_end'],True)}.")
        st.caption(f"Server read {history27_display_time(r['asof'],True)}. Current hour is excluded from completed-hour counts. "
            f"Current post-change hour saved: {'yes' if r['current_saved'] else 'not evidenced'}. "
            f"{r['elapsed']} hours elapsed since review start; older hours outside the bounded read: {r['retention_unknown']}.")
        if q["elapsed"]:
            st.markdown("**Rolling review window · latest eligible completed hours**")
            st.caption(f"{history27_display_time(r['start'],True)} to {history27_display_time(r['end'],True)} (end exclusive).")
        else:st.info("Waiting for the first full post-change hour to complete. Earlier evidence is excluded.")
        analytics_table([
            {"Check":"Recorded coverage","Status":r["coverage"],"Evidence":f"{q['saved']} / {q['elapsed']} elapsed; {q['missing']} missing inside span; {q['outside']} outside known span"},
            {"Check":"Recorded account / safety context","Status":r["context"],"Evidence":f"{q['context']} / {q['saved']} saved completed hours verified"},
            {"Check":"Paper execution flags at observed checks","Status":"VERIFIED" if r["flags"] else "BLOCKED","Evidence":"Both explicitly OFF at read boundaries and interaction" if r["flags"] else "Both flags not confirmed OFF"},
            {"Check":"Recorded research source gates","Status":"OBSERVED","Evidence":f"{q['source_blocks']} / {q['saved']} saved hours blocked; not scheduler gaps"},
            {"Check":"Other recorded gate blocks","Status":"OBSERVED","Evidence":f"{q['other_blocks']} saved hours with other gate blocks; no execution authority"},
        ])
        first=r["initial"];ret=r["retained"]
        st.markdown("**Initial versus continuing evidence**")
        analytics_table([
            {"Window":"First 48 hours after change","Completed":first["elapsed"] if first else None,
             "Saved":first["saved"] if first else None,"Missing":first["missing"] if first else None,
             "Outside known span":first["outside"] if first else None,
             "Note":"Initial window no longer fully readable" if first is None else "Fixed initial window; does not slide"},
            {"Window":"Post-change hours within 7-day read","Completed":ret["elapsed"],"Saved":ret["saved"],"Missing":ret["missing"],
             "Outside known span":ret["outside"],"Note":"Bounded history; not all-time coverage"},
        ])
        st.markdown("**Saved capture timing · rolling review**")
        a,b,c=st.columns(3)
        card(a,"Before :13",str(q["early"]),GRAY,"Could include manual runs")
        card(b,":13 to before :37",str(q["primary_window"]),BLUE,"Observed offset, not primary proof")
        card(c,":37 or later",str(q["fallback_window"]),AMBER,"Observed offset, not backup proof")
        if r["exceptions"]:
            with st.expander("Review missing, unknown or blocked hours",expanded=False):
                analytics_table([{"Slot (LA)":history27_display_time(x["slot"],True),
                    "Slot UTC":history27_display_time(x["slot"]),"Record":x["state"],
                    "Recorded check":x["recorded"] or "—",
                    "Within slot":mon36_offset(x["evidence"]["offset"]) if x["evidence"] else "—",
                    "Blocked gates":" / ".join(x["evidence"]["gates"]) if x["evidence"] else "—"} for x in reversed(r["exceptions"])])
        st.warning("Passing means 48 recent completed post-change hours recorded with verified context and fresh evidence at the observed review checks only. "
            "It does not prove primary/backup trigger attribution, scheduler uptime, strategy profitability, forward sample sufficiency, ownership or execution permission. "
            "No backfill, database writes, orders, or changes to Step 35 acceptance criteria.")



# Phase 11 Step 39 — forward ledger issuance and evaluation integrity.
FWD39_STATE="_alpaca_forward_collection_health"
FWD39_DAYS=14
FWD39_READ_DAYS=16
FWD39_REVIEW_HOURS=24


def fwd39_calendar(calendar,when):
    """Step 13's actual session dates, opens and closes; never infer weekdays."""
    if not isinstance(calendar,dict) or not 202<=len(calendar)<=565:
        raise ValueError("Calendar unavailable or incomplete")
    today=when.astimezone(STRATEGY_ET).date()
    days=sorted(calendar)
    if (any(type(d) is not date or d.weekday()>=5 or not today-timedelta(days=550)<=d<=today+timedelta(days=14) for d in days)
        or sum(d<today for d in days)<200 or sum(d>=today for d in days)<2
        or any((b-a).days>8 for a,b in zip(days,days[1:])) or (today-days[0]).days<540):
        raise ValueError("Calendar coverage unavailable")
    for d in days:
        v=calendar[d]
        if (not isinstance(v,tuple) or len(v)!=2 or not all(isinstance(x,datetime) and x.tzinfo is not None for x in v)
            or not v[0]<v[1] or any(x.astimezone(STRATEGY_ET).date()!=d for x in v)):
            raise ValueError("Invalid calendar session")
    return days


def fwd39_eligible(item):
    """Match Step 13's evaluation() guard; equity waits until next ET date."""
    complete=item["complete"]
    if "/" in item["asset"]:return complete
    next_date=complete.astimezone(STRATEGY_ET).date()+timedelta(days=1)
    return max(complete,datetime.combine(next_date,datetime.min.time(),STRATEGY_ET).astimezone(timezone.utc))


def fwd39_report(observations,evaluations,calendar,since,cutoff,finished):
    """Read-only bounded evidence. Absences are classified at read start.

    Evaluation GET precedes observation GET. Positive saved records may have
    arrived during the read; no inferred missing/due deadline can move during it.
    A market's earliest returned target is only an evidence boundary, not proof
    of scheduler deployment or eligibility of any particular source candle.
    """
    if (not risk_snapshot_fresh(cutoff,finished,finished) or since!=cutoff.date()-timedelta(days=FWD39_READ_DAYS)
        or cutoff.date()!=finished.date() or cutoff.astimezone(STRATEGY_ET).date()!=finished.astimezone(STRATEGY_ET).date()):
        raise ValueError("Invalid forward read window")
    targets,evalmap=outcome28_forward_rows(observations,evaluations,finished)
    if any(v["target_day"]<since for v in targets.values()):raise ValueError("Unbounded forward read")
    cutoff=cutoff.astimezone(timezone.utc)
    utc_day=cutoff.date();et_day=cutoff.astimezone(STRATEGY_ET).date()
    markets=(("Crypto",tuple(a for a in STRATEGY_CORE if "/" in a),utc_day),
             ("US equities / ETFs",tuple(a for a in STRATEGY_CORE if "/" not in a),et_day))
    days=None
    if calendar is not None:
        try:days=fwd39_calendar(calendar,cutoff)
        except (ValueError,TypeError,KeyError,OverflowError):calendar=None
    # Reconcile immutable equity session identities against the current calendar.
    # A revised/unavailable calendar cannot silently turn evidence into gaps.
    mismatched=set()
    if days is not None:
        indices={d:i for i,d in enumerate(days)}
        for v in targets.values():
            if "/" in v["asset"]:continue
            d=v["target_day"];i=indices.get(d)
            if (i is None or i==0 or i+1>=len(days) or days[i-1]!=v["origin"]
                or calendar[d][0]!=v["target"] or calendar[days[i+1]]!=(v["end"],v["complete"])):
                mismatched.add((v["asset"],v["target_day"]))
    totals=[];groups=[];items=[];asset_rows=[]
    for market,assets,today in markets:
        first=today-timedelta(days=FWD39_DAYS-1)
        src=[v for v in targets.values() if v["asset"] in assets]
        lookup={(v["asset"],v["target_day"]):v for v in src}
        earliest=min((v["target_day"] for v in src),default=None)
        trusted=market=="Crypto" or (days is not None and not mismatched)
        dates=[]
        if market=="Crypto":
            # Completed and next UTC open; issuance is confined to target minus one day.
            dates=[first+timedelta(days=k) for k in range(FWD39_DAYS+1)]
        elif trusted:
            ins=[d for d in days if d>=first and calendar[d][0]<=cutoff]
            next_open=next((d for d in days if calendar[d][0]>cutoff),None)
            if next_open is None:raise ValueError("No future calendar session")
            dates=ins+[next_open]
        for d in dates:
            if market=="Crypto":
                op=datetime.combine(d,datetime.min.time(),timezone.utc)
                begin=op-timedelta(days=1)
            else:
                i=indices[d]
                if i==0:raise ValueError("Prior equity session missing")
                op=calendar[d][0]
                begin=datetime.combine(days[i-1]+timedelta(days=1),datetime.min.time(),STRATEGY_ET).astimezone(timezone.utc)
            states={}
            for asset in assets:
                if (asset,d) in lookup:state="RECORDED"
                elif op<=cutoff:
                    state="NO SAVED SIGNAL" if earliest is not None and d>=earliest else "OUTSIDE KNOWN SPAN"
                elif cutoff<begin:state="NOT YET ELIGIBLE"
                else:state="ISSUANCE WINDOW OPEN"
                states[asset]=state
            counts={s:sum(v==s for v in states.values()) for s in ("RECORDED","NO SAVED SIGNAL","OUTSIDE KNOWN SPAN","NOT YET ELIGIBLE","ISSUANCE WINDOW OPEN")}
            groups.append(dict(market=market,day=d,open=op,begin=begin,states=states,counts=counts,
                opened=op<=cutoff,expected=len(assets)))
        for v in src:
            if v["target_day"]<first:continue
            k=(v["asset"],v["target_day"]);ev=evalmap.get(k);eligible=fwd39_eligible(v)
            if ev is not None:
                state="EVALUATED" if ev["stamp"]>=eligible else "EVALUATED BEFORE POLICY ELIGIBILITY"
            elif cutoff<v["complete"]:state="ENDPOINT PENDING"
            elif cutoff<eligible:state="WAIT POLICY ELIGIBILITY"
            elif cutoff-eligible>=timedelta(hours=FWD39_REVIEW_HOURS):state="OVERDUE REVIEW"
            else:state="AWAITING EVALUATION"
            items.append(dict(**v,market=market,evaluation=ev,eligible=eligible,status=state,
                calendar_mismatch=k in mismatched,wait_hours=(cutoff-eligible).total_seconds()/3600 if ev is None and cutoff>=eligible else None,
                lag_hours=(ev["stamp"]-eligible).total_seconds()/3600 if ev is not None else None))
        rows=[x for x in items if x["market"]==market]
        g=[x for x in groups if x["market"]==market and x["opened"]]
        expected=sum(x["expected"]-x["counts"]["OUTSIDE KNOWN SPAN"] for x in g) if trusted else None
        saved=sum(x["counts"]["RECORDED"] for x in g) if trusted else None
        absent=sum(x["counts"]["NO SAVED SIGNAL"] for x in g) if trusted else None
        unknown=sum(x["counts"]["OUTSIDE KNOWN SPAN"] for x in g) if trusted else None
        if trusted and expected!=saved+absent:raise ValueError("Issuance coverage mismatch")
        calendar_status="NOT REQUIRED" if market=="Crypto" else "VERIFIED" if trusted else "MISMATCH" if mismatched else "UNAVAILABLE"
        totals.append(dict(market=market,earliest=earliest,calendar=calendar_status,saved=saved,expected=expected,
            missing=absent,unknown=unknown,intervals=len(rows),evaluated=sum(x["evaluation"] is not None for x in rows),
            pending=sum(x["status"]=="ENDPOINT PENDING" for x in rows),policy_wait=sum(x["status"]=="WAIT POLICY ELIGIBILITY" for x in rows),
            awaiting=sum(x["status"]=="AWAITING EVALUATION" for x in rows),overdue=sum(x["status"]=="OVERDUE REVIEW" for x in rows),
            early=sum(x["status"]=="EVALUATED BEFORE POLICY ELIGIBILITY" for x in rows),
            mismatches=sum(a in assets for a,d in mismatched)))
        for asset in assets:
            ar=[x for x in rows if x["asset"]==asset]
            asset_rows.append(dict(asset=asset,market=market,last=max((x["target"] for x in ar),default=None),
                count=len(ar),evaluated=sum(x["evaluation"] is not None for x in ar),
                pending=sum(x["status"]=="ENDPOINT PENDING" for x in ar),
                policy_wait=sum(x["status"]=="WAIT POLICY ELIGIBILITY" for x in ar),
                awaiting=sum(x["status"]=="AWAITING EVALUATION" for x in ar),
                overdue=sum(x["status"]=="OVERDUE REVIEW" for x in ar),
                missing=sum(x["states"][asset]=="NO SAVED SIGNAL" for x in g) if trusted else None))
    if sum(q["intervals"] for q in totals)!=len(items):raise ValueError("Interval coverage mismatch")
    for q in totals:
        if q["intervals"]!=q["evaluated"]+q["pending"]+q["policy_wait"]+q["awaiting"]+q["overdue"]:
            raise ValueError("Outcome status accounting mismatch")
    if any(q["early"] or q["calendar"]=="MISMATCH" for q in totals):status="EVIDENCE ISSUE"
    elif any(q["missing"] or q["overdue"] for q in totals):status="REVIEW NEEDED"
    elif any(q["calendar"]=="UNAVAILABLE" or q["expected"]==0 for q in totals):status="INCOMPLETE"
    else:status="NO FLAGGED GAPS"
    return dict(status=status,markets=totals,groups=groups,items=items,assets=asset_rows,
        missing=sum(q["missing"] or 0 for q in totals),overdue=sum(q["overdue"] for q in totals),
        awaiting=sum(q["awaiting"] for q in totals),early=sum(q["early"] for q in totals),
        unknown=sum(q["unknown"] or 0 for q in totals),equity_available=totals[1]["calendar"]=="VERIFIED",
        count=len(items),evaluated=sum(q["evaluated"] for q in totals))


def fwd39_load(credentials,*,monitor=False):
    # Separate non-interactive READ capability; never grants interactive authorization.
    access=monitor25_read_access if monitor is True else journal_access
    if not access(credentials):raise ValueError("Desk access expired")
    started=datetime.now(timezone.utc)
    ref=read_paper("journal_identity",*credentials)
    if not isinstance(ref,str) or not JOURNAL_REF.fullmatch(ref):raise ValueError("Invalid account identity")
    db=Outcome28ReadDB()
    since=started.date()-timedelta(days=FWD39_READ_DAYS)
    obs,ev=db.forward(since)  # existing evaluation-first immutable GET reads
    try:calendar=db.shadow.calendar_get(*credentials,started)
    except Exception:calendar=None
    if read_paper("journal_identity",*credentials)!=ref or not access(credentials):
        raise ValueError("Account or access changed")
    finished=datetime.now(timezone.utc)
    r=fwd39_report(obs,ev,calendar,since,started,finished)
    return dict(binding=account_binding(credentials),ref=ref,started=started,finished=finished,report=r)


def show_forward_collection_health(credentials):
    with st.expander("Step 39 · Forward research collection health (READ ONLY)",expanded=False):
        st.caption("Step 13's immutable issuance and evaluations, actual paper market calendar, 14 target-date lookback plus next open. "
            "No market-data download, reconstruction, job triggers, backdated signals, orders or database writes.")
        if st.button("Load / refresh forward collection health",use_container_width=True,key="fwd39_load"):
            st.session_state.pop(FWD39_STATE,None)
            try:
                with st.spinner("Reading immutable forward ledger and paper market calendar…"):
                    st.session_state[FWD39_STATE]=fwd39_load(credentials)
            except Exception:st.error("Forward evidence unavailable or invalid. Check existing Step 13 ledger access; reload. No writes attempted.")
        h=st.session_state.get(FWD39_STATE);now=datetime.now(timezone.utc)
        if (not isinstance(h,dict) or h.get("binding")!=account_binding(credentials) or
            not journal_access(credentials) or not risk_snapshot_fresh(h.get("started"),h.get("finished"),now)):
            st.session_state.pop(FWD39_STATE,None);st.info("Load a fresh collection review. No background requests.");return
        r=h["report"];a,b,c,d=st.columns(4)
        card(a,"Collection diagnostics",r["status"],GREEN if r["status"]=="NO FLAGGED GAPS" else RED if r["status"]=="EVIDENCE ISSUE" else AMBER,
            "Bounded original research evidence only")
        card(b,"Opened targets without saved signal",str(r["missing"]) if r["equity_available"] else f"{r['missing']} (crypto only)",
            RED if r["missing"] else GRAY,"After first returned market evidence")
        card(c,"Eligible evaluations awaiting save",str(r["awaiting"]),AMBER if r["awaiting"] else GRAY,"Eligible, less than 24h")
        card(d,"Overdue evaluation review",str(r["overdue"]),RED if r["overdue"] else GRAY,"At least 24h since policy eligibility")
        st.caption(f"Read {history27_display_time(h['started'],True)} – {history27_display_time(h['finished'],True)}. "
            "Evaluation read precedes observation read; missing and due deadlines assessed at read start, not continuous monitoring. "
            "24h is a diagnostic review threshold, not a verified scheduler deadline. Older targets are not inspected here.")
        if not r["equity_available"]:st.warning("Equity session coverage unavailable or inconsistent with immutable evidence. No equity missing-signal counts inferred; original saved evaluation timing remains visible.")
        st.markdown("**Issuance and evaluation coverage by market**")
        analytics_table([{"Market":q["market"],"Calendar":q["calendar"],"Earliest returned target":str(q["earliest"]) if q["earliest"] else "—",
            "Opened saved / reviewable":f"{q['saved']} / {q['expected']}" if q["expected"] is not None else "—",
            "No saved signal":q["missing"],"Outside known span":q["unknown"],"Saved intervals":q["intervals"],"Evaluated":q["evaluated"],
            "Endpoint pending":q["pending"],"Wait policy eligibility":q["policy_wait"],"Awaiting":q["awaiting"],"Overdue":q["overdue"],
            "Early evaluation":q["early"],"Calendar mismatches (read)":q["mismatches"]} for q in r["markets"]])
        st.markdown("**Original target-date signal coverage**")
        st.caption("Crypto expects regular UTC target days, US equities/ETFs only returned scheduled trading sessions. "
            "Before the first returned market target, missing evidence remains unknown. An absent record after an open never retroactively becomes a signal.")
        rows=sorted(r["groups"],key=lambda x:(x["open"],x["market"]),reverse=True)
        analytics_table([{"Market":g["market"],"Target date":str(g["day"]),"Original open (LA)":history27_display_time(g["open"],True),
            "Issuance opens (LA)":history27_display_time(g["begin"],True),"Saved":f"{g['counts']['RECORDED']} / {g['expected']}",
            "No saved signal":g["counts"]["NO SAVED SIGNAL"],"Unknown":g["counts"]["OUTSIDE KNOWN SPAN"],
            "Issuance window open":g["counts"]["ISSUANCE WINDOW OPEN"],"Not yet eligible":g["counts"]["NOT YET ELIGIBLE"]} for g in rows])
        if rows:
            with st.expander("Inspect asset coverage for an exact target",expanded=False):
                g=st.selectbox("Original target",rows,format_func=lambda x:f"{x['market']} · {x['day']}",key="fwd39_target")
                analytics_table([{"Asset":a,"Issuance evidence":s} for a,s in g["states"].items()])
        st.markdown("**Evaluation follow-up**")
        st.caption("Crypto: eligible at endpoint UTC close. Equities/ETFs: after endpoint bar completion AND the next Eastern calendar date. "
            "A completed bar on the same Eastern date is not yet eligible under Step 13's writer policy.")
        rows=sorted(r["items"],key=lambda x:(x["eligible"],x["asset"]),reverse=True)
        filt=st.selectbox("Evaluation evidence",["Needs review (awaiting / overdue / mismatch)","All pending outcomes","All saved intervals"],key="fwd39_filter")
        if filt=="Needs review (awaiting / overdue / mismatch)":
            rows=[x for x in rows if x["status"] in ("AWAITING EVALUATION","OVERDUE REVIEW","EVALUATED BEFORE POLICY ELIGIBILITY") or x["calendar_mismatch"]]
        elif filt=="All pending outcomes":rows=[x for x in rows if x["evaluation"] is None]
        if not rows:st.info("No saved intervals match this filter. This does not establish strategy performance or complete history.")
        else:analytics_table([{"Asset":x["asset"],"Target":str(x["target_day"]),"Endpoint completes (LA)":history27_display_time(x["complete"],True),
            "Eligible (LA)":history27_display_time(x["eligible"],True),"Outcome":x["status"],
            "Evaluation saved (LA)":history27_display_time(x["evaluation"]["stamp"],True) if x["evaluation"] else "—",
            "Pending eligible hours":f"{x['wait_hours']:.1f}" if x["wait_hours"] is not None else "—",
            "Evaluation lag (hours)":f"{x['lag_hours']:.1f}" if x["lag_hours"] is not None else "—",
            "Calendar mismatch":"Yes" if x["calendar_mismatch"] else "—"} for x in rows])
        with st.expander("Per-asset collection totals",expanded=False):
            analytics_table([{"Asset":x["asset"],"Latest saved target (LA)":history27_display_time(x["last"],True),
                "Saved intervals":x["count"],"Evaluated":x["evaluated"],"Endpoint pending":x["pending"],"Policy wait":x["policy_wait"],
                "Awaiting":x["awaiting"],"Overdue":x["overdue"],"No saved signal":x["missing"]} for x in r["assets"]])
        st.warning("An absent or overdue record does not diagnose a specific cron failure, provider outage or market-data availability. "
            "Review Step 13 job logs and source evidence separately. No missing return is assumed zero, no target rewritten, no strategy or order authorization.")



# Phase 11 Step 40 — operator overview, no new decision or authorization policy.
EXEC40_STATE="_alpaca_executive_overview"


def exec40_load(credentials):
    """One manual refresh of existing read-only reviews, with shared virtual/source evidence."""
    if not journal_access(credentials):raise ValueError("Unlock desk first")
    started=datetime.now(timezone.utc);flags_start=fill_audit_flags_off()
    ref=read_paper("journal_identity",*credentials)
    if not isinstance(ref,str) or not JOURNAL_REF.fullmatch(ref):raise ValueError("Invalid paper identity")
    binding=account_binding(credentials);parts={};issues=[]
    for key,loader,label in (
        ("acceptance",accept35_load,"Step 35 operational and paired research review"),
        ("stabilization",stab38_load,"Step 38 post-change monitoring review"),
        ("collection",None,"Step 39 forward collection review"),
    ):
        if key=="collection":
            # Restore the virtual archives first, read Step39 once, then recheck
            # the archive headers. The executive collection card uses that SAME
            # Step39 read, not an earlier independently refreshed panel.
            try:
                v=health47_load(credentials,executive=True)
            except Exception:
                parts["virtual"]=None
                issues.append("Steps 43–47 virtual portfolio review unavailable")
                # No second source read after an uncertain scope or read failure.
                loader=lambda _:None
            else:
                if (v.get("binding")!=binding or v.get("ref")!=ref):
                    raise ValueError("Inconsistent virtual account scope")
                if (not risk_snapshot_fresh(v.get("started"),v.get("finished"),datetime.now(timezone.utc))
                    or v["started"]<started):
                    parts["virtual"]=None;issues.append("Virtual portfolio review expired or invalid")
                else:
                    parts["virtual"]={k:v[k] for k in ("binding","ref","started","finished","markets")}
                source=v.get("source")
                loader=lambda _:source
        try:h=loader(credentials)
        except Exception:
            parts[key]=None;issues.append(label+" unavailable");continue
        if h is None:
            parts[key]=None;issues.append(label+" unavailable");continue
        # Never combine evidence returned for a different account, even if the
        # credentials or outer identity check happen to match.
        if not isinstance(h,dict) or h.get("binding")!=binding or h.get("ref")!=ref:
            raise ValueError("Inconsistent account scope")
        if key=="acceptance" and h.get("ready") is not None and h["ready"].get("ref")!=ref:
            raise ValueError("Inconsistent Step 29 account scope")
        now=datetime.now(timezone.utc)
        if not risk_snapshot_fresh(h.get("started"),h.get("finished"),now) or h["started"]<started:
            parts[key]=None;issues.append(label+" expired or invalid");continue
        parts[key]=h
        if not journal_access(credentials):raise ValueError("Desk access changed")
    if read_paper("journal_identity",*credentials)!=ref or not journal_access(credentials):
        raise ValueError("Account or desk access changed")
    finished=datetime.now(timezone.utc);flags_end=fill_audit_flags_off()
    if not risk_snapshot_fresh(started,finished,finished):raise ValueError("Overview exceeded five-minute read window")
    return dict(binding=binding,ref=ref,started=started,finished=finished,
        flags_off=flags_start is True and flags_end is True,parts=parts,issues=issues)


def exec40_report(h,now,flags_now):
    """Keep each established gate intact; never infer authorization or a return."""
    if (not isinstance(h,dict) or type(flags_now) is not bool or type(h.get("flags_off")) is not bool
        or not risk_snapshot_fresh(h.get("started"),h.get("finished"),now)):
        raise ValueError("Expired or invalid executive snapshot")
    parts=h["parts"];issues=list(h["issues"])
    for p in parts.values():
        if p is not None and (p.get("binding")!=h["binding"] or p.get("ref")!=h["ref"]):
            raise ValueError("Account scope changed")
    a,s,f=(parts[k] for k in ("acceptance","stabilization","collection"))
    if a is not None and a.get("ready") is not None and a["ready"].get("ref")!=h["ref"]:
        raise ValueError("Step 29 account scope changed")
    flags_ok=h["flags_off"] and flags_now and all(p.get("flags_off") is True for p in (a,s) if p is not None)
    if a is not None and a.get("ready") is not None:
        flags_ok=flags_ok and a["ready"].get("flags_off") is True
    accept=stab=forward=None
    virtual=parts.get("virtual")
    if virtual is not None and not risk_snapshot_fresh(virtual.get("started"),virtual.get("finished"),now):
        virtual=None;issues.append("Virtual portfolio evidence needs refresh")
    if a is not None:
        try:accept=accept35_report(a,now,flags_ok)
        except Exception:issues.append("Step 35 evidence needs refresh")
    if s is not None:
        try:stab=stab38_report(s,now,flags_ok)
        except Exception:issues.append("Step 38 evidence needs refresh (including UTC hour rollover)")
    if f is not None:
        if risk_snapshot_fresh(f.get("started"),f.get("finished"),now):
            forward=f["report"]  # eligibility remains as of Step 39 read start
        else:issues.append("Step 39 evidence needs refresh")
    ops=accept["operations"] if accept is not None else None
    rows={x["Check"]:x for x in ops["rows"]} if ops is not None else {}
    account=rows.get("Step 29 current account / controls / reconciliation",{}).get("Status","UNAVAILABLE")
    if not flags_ok:account="BLOCKED"
    policy=rows.get("Step 14 candidate-batch policy",{}).get("Status","UNAVAILABLE")
    source=rows.get("Current Macro and Swing source integrity",{}).get("Status","UNAVAILABLE")
    legacy=ops["status"] if ops is not None else "UNAVAILABLE"
    if not flags_ok:legacy="BLOCKED"
    markets=accept["markets"] if accept is not None else [accept35_market(None,m) for m in PERF33_MARKETS]
    if accept is not None:issues.extend(accept["issues"])
    return dict(account=account,policy=policy,source=source,legacy=legacy,
        legacy_rows=ops["rows"] if ops is not None else [],stab=stab,forward=forward,markets=markets,
        flags_ok=flags_ok,issues=list(dict.fromkeys(issues)),execution="DISABLED",
        effectiveness="NOT ESTABLISHED",virtual=virtual["markets"] if virtual is not None else None,
        inventory58=inventory58_actual(h,now,account))


def exec40_tone(state):
    if state in ("VERIFIED","EVIDENCE MET","SAMPLE FLOOR MET","NO FLAGGED GAPS"):return GREEN
    if state in ("BLOCKED","EVIDENCE ISSUE","REVIEW NEEDED","DISABLED"):return RED
    if state in ("COLLECTING","WAITING","INCOMPLETE"):return AMBER
    return GRAY


def show_executive_overview(credentials):
    st.subheader("Executive Trading Desk")
    st.caption("Steps 40 / 48 / 54 / 58 / 59 / 60 · Paper account, research and audited virtual portfolios · no strategy order route")
    if st.button("Refresh executive overview",use_container_width=True,key="exec40_refresh"):
        st.session_state.pop(EXEC40_STATE,None)
        try:
            with st.spinner("Reading operational, monitoring, research and virtual portfolio evidence…"):
                st.session_state[EXEC40_STATE]=exec40_load(credentials)
        except Exception:st.error("Executive review unavailable or account scope changed. No writes attempted.")
    h=st.session_state.get(EXEC40_STATE);now=datetime.now(timezone.utc)
    if (not isinstance(h,dict) or h.get("binding")!=account_binding(credentials) or not journal_access(credentials)
        or not risk_snapshot_fresh(h.get("started"),h.get("finished"),now)):
        st.session_state.pop(EXEC40_STATE,None)
        st.info("Refresh for current review evidence. No automatic background reads. Strategy execution remains disabled.")
        if not fill_audit_flags_off():st.warning("Manual and supervised paper flags are not both explicitly OFF at this interaction.")
        return
    try:r=exec40_report(h,now,fill_audit_flags_off())
    except Exception:
        st.session_state.pop(EXEC40_STATE,None);st.error("Executive evidence inconsistent. Refresh before reviewing.");return
    s=r["stab"];f=r["forward"]
    ms=s["status"] if s is not None else "UNAVAILABLE"
    fs=f["status"] if f is not None else "UNAVAILABLE"
    a,b,c,d=st.columns(4)
    card(a,"Current account context",r["account"],exec40_tone(r["account"]),
        "Steps 14, 17, 20–24 · account, controls and reconciliation")
    card(b,"Post-change monitoring",ms,exec40_tone(ms),
        f"{s['window']['saved']} / {STAB38_REQUIRED} completed hours recorded" if s is not None else "Step 38 · refresh needed")
    card(c,"Forward collection",fs,exec40_tone(fs),
        f"{f['evaluated']} / {f['count']} saved intervals evaluated" if f is not None else "Step 39 · refresh needed")
    card(d,"Strategy execution",r["execution"],RED,
        "Paper test flags OFF at observed checks; no strategy ownership" if r["flags_ok"] else "Paper test flags not verified OFF")
    st.caption(f"Read {history27_display_time(h['started'],True)} – {history27_display_time(h['finished'],True)} · separate non-atomic reads · "
        "five-minute interactive expiry; not streaming or a continuous guarantee.")
    if not r["flags_ok"]:st.error("Safety evidence blocked: both paper test flags were not verified OFF at every observed check.")
    if r["issues"]:st.warning("Evidence needs refresh or review: "+" · ".join(r["issues"]))
    exec48_show_virtual(r["virtual"])
    st.markdown("**Swing forward research · last 90 days**")
    cols=st.columns(2)
    for col,q in zip(cols,r["markets"]):
        status=q["status"];market=q["market"]
        details=(f"{q['dates']} / {ACCEPT35_DATES} distinct evaluated target dates · "
            f"{q['assets']} / {ACCEPT35_ASSETS[market]} selected assets" if q["dates"] is not None else "No validated paired evidence")
        card(col,market,status,exec40_tone(status),details)
        with col:
            if q["dates"] is not None:
                st.progress(min(q["dates"]/ACCEPT35_DATES,1.0))
                st.caption(f"{q['paired']} / {ACCEPT35_TARGETS} full-coverage paired cohorts · "
                    f"{q['total']} archived · {q['pending']} pending / partial · {q['incomplete']} incomplete sources excluded")
                if q["due"]:st.warning(f"{q['due']} completed endpoint(s) awaiting matched evaluation; inspect Steps 32–35.")
                if q["issues"]:st.warning(f"{q['issues']} cohort evidence issue(s); inspect Steps 32–35.")
    st.caption("Progress bars show the existing distinct-date collection floor only; reaching it does not establish profitability, "
        "a statistically validated edge or readiness to trade. Macro BTC effectiveness is reviewed separately.")
    show_evidence_roadmap54(r)
    show_inventory_isolation58(r)
    show_inventory_boundary59()
    show_ownership_recovery60()
    st.markdown("**Operator follow-up**")
    follow=[]
    if r["account"]!="VERIFIED":follow.append("Account / reconciliation: inspect Steps 14, 17, 20–24 and 29.")
    if r["source"]!="VERIFIED":follow.append("Current source integrity: inspect Step 26.")
    if r["policy"] in ("BLOCKED","UNAVAILABLE"):follow.append("Candidate policy: inspect Steps 14 and 24. No order eligibility inferred.")
    if r["legacy"]!="VERIFIED":follow.append(f"Step 35 operational acceptance: {r['legacy']}. The existing 47-hour coverage gate remains unchanged.")
    if s is None:follow.append("Post-change monitoring: refresh or inspect Step 38.")
    elif ms=="COLLECTING":
        follow.append(f"Post-change monitoring: collecting; earliest initial 48-hour completion {history27_display_time(s['first_end'],True)}.")
    elif ms!="EVIDENCE MET":follow.append("Post-change monitoring: inspect Step 38 and external cron / workflow logs; never backfill missing hours.")
    if f is None:follow.append("Forward collection: refresh or inspect Step 39.")
    elif fs!="NO FLAGGED GAPS" or f["awaiting"]:
        follow.append("Forward collection: inspect Step 39 eligibility, coverage and original Step 13 job logs.")
    if any(q["status"]=="COLLECTING" for q in r["markets"]):follow.append("Research: continue collecting original targets and matched completed outcomes; pending is not a zero return.")
    if any(q["status"] in ("BLOCKED","UNAVAILABLE") for q in r["markets"]):follow.append("Paired research: review Steps 31–35 before interpreting comparisons.")
    follow.extend(exec48_follow(r["virtual"]))
    if follow:
        for item in follow:st.caption("• "+item)
    else:st.info("No flagged follow-up in these bounded reviews. Strategy effectiveness remains unestablished.")
    with st.expander("Review evidence details · Steps 35, 38 and 39",expanded=False):
        st.caption(f"Current source integrity: {r['source']} · candidate policy: {r['policy']} (OBSERVED can mean no batch) · "
            f"unchanged Step 35 overall operational acceptance: {r['legacy']}.")
        if s is not None:
            w=s["window"]
            age=f"{s['age']:.0f} min" if s["age"] is not None else "—"
            st.caption(f"Step 38: {w['saved']} / {w['elapsed']} elapsed completed hours saved · {w['missing']} missing inside span · "
                f"{w['outside']} outside known span · {w['context']} verified context · {w['source_blocks']} recorded source blocks · "
                f"latest post-change capture age {age}. Source blocks are not scheduler gaps.")
        if f is not None:
            missing=str(f["missing"]) if f["equity_available"] else f"{f['missing']} (crypto only)"
            st.caption(f"Step 39: {missing} opened targets without saved signals · {f['awaiting']} eligible awaiting save · "
                f"{f['overdue']} overdue · {f['early']} early evaluations · assessed {history27_display_time(h['parts']['collection']['started'],True)}.")
            if not f["equity_available"]:st.warning("Equity calendar coverage unavailable or inconsistent; no equity gaps inferred.")
        if r["legacy_rows"]:analytics_table(r["legacy_rows"])
    st.caption("Strategy effectiveness: NOT ESTABLISHED · Actual strategy-owned inventory: NOT IMPLEMENTED. "
        "Detailed evidence and existing controls remain in the sections below.")
    st.divider()


# Phase 11 Step 54 — executive evidence collection roadmap (projection only).
# No new acceptance threshold, scheduler attribution, IO, or execution decision.
def roadmap54_report(report):
    """Translate the already validated executive report into operator milestones.

    Existing Step35/38 statuses are authoritative; the observations of first
    saved interval and first virtual receipts are descriptive, not new gates.
    In particular a saved archive alone cannot prove who initiated capture.
    """
    rows=[]
    def add(area,milestone,status,evidence,next_review):
        rows.append(dict(Area=area,Milestone=milestone,Status=status,
            Evidence=evidence,**{"Next review":next_review}))
    stamp=lambda v:history27_display_time(v,True)
    ops=report["legacy"]
    old=next((x for x in report["legacy_rows"] if x["Check"]=="Latest 47 completed hourly slots"),None)
    add("Operations","Existing Step 35 operational review",ops,
        old["Evidence"] if old else "Hourly coverage unavailable." if ops=="UNAVAILABLE" else "Review existing operational checks.",
        "Step 35 details; resolve flagged checks." if ops!="VERIFIED" else "Continue recorded monitoring.")
    s=report["stab"]
    if s is None:
        add("Operations","Post-change 48-hour evidence","UNAVAILABLE","No fresh Step 38 window.","Refresh executive overview.")
    else:
        w=s["window"]
        evidence=f"{w['saved']} / {STAB38_REQUIRED} completed hours saved; {w['context']} verified context."
        remaining=max(0,STAB38_REQUIRED-w["saved"])
        if s["status"]=="EVIDENCE MET":
            action="Continue recorded monitoring; not proof of uptime."
        elif s["status"]=="COLLECTING":
            action=f"{remaining} more saved hours needed in the window; earliest initial window end {stamp(s['first_end'])}."
        else:
            action="Inspect Step 38 gaps/context and scheduler receipts; do not backfill."
        add("Operations","Post-change 48-hour evidence",s["status"],evidence,action)
    f=report["forward"]
    if f is None:
        add("Research sources","Original signal / evaluation health","UNAVAILABLE","No fresh Step 39 read.","Refresh executive overview.")
    else:
        add("Research sources","Original signal / evaluation health",f["status"],
            f"{f['evaluated']} / {f['count']} saved intervals evaluated; {f['awaiting']} eligible awaiting save; {f['overdue']} overdue.",
            "Inspect Step 39 and Step 13 writer receipts." if f["status"]!="NO FLAGGED GAPS" or f["overdue"] else
            "Await original evaluations; inspect Step 13 receipts if delayed." if f["awaiting"] else "Continue original source collection.")
    research={q["market"]:q for q in report["markets"]}
    virtual={q["market"]:q for q in (report["virtual"] or [])}
    for market in REPLAY42_ASSETS:
        q=research.get(market)
        if q is None or q["status"]=="UNAVAILABLE" or any(q.get(k) is None for k in ("paired","dates","assets")):
            add(market,"Step 35 paired research floor","UNAVAILABLE","No verified paired sample.","Refresh or inspect Steps 31–35.")
        else:
            deficits=(max(0,ACCEPT35_TARGETS-q["paired"]),max(0,ACCEPT35_DATES-q["dates"]),
                max(0,ACCEPT35_ASSETS[market]-q["assets"]))
            evidence=(f"{q['paired']} / {ACCEPT35_TARGETS} full-coverage paired cohorts; "
                f"{q['dates']} / {ACCEPT35_DATES} dates; {q['assets']} / {ACCEPT35_ASSETS[market]} selected assets.")
            if q["status"]=="BLOCKED":
                action="Review Step 35 evidence issues before interpreting results."
            elif q["status"]=="SAMPLE FLOOR MET":
                action="Continue collection and research review; not validation of an edge."
            elif any(deficits):
                action=f"Additional minimum coverage: {deficits[0]} paired cohorts, {deficits[1]} dates, {deficits[2]} selected assets."
                if q["due"]:action+=" Review due evaluations."
            else:
                action="Review due or incomplete evidence in Step 35; counts alone do not meet the review."
            add(market,"Step 35 paired research floor",q["status"],evidence,action)
        v=virtual.get(market)
        if v is None or v["count"] is None:
            add(market,"Durable checkpoint and accounting",v["status"] if v else "UNAVAILABLE",
                "No verified saved archive count.","Refresh or inspect Steps 43–47.")
            add(market,"First virtual entry / full exit","UNAVAILABLE","No reconciled aligned lifecycle evidence.","Refresh or inspect Steps 45–50.")
            continue
        count=v["count"];status=v["status"];comparison=v["comparison"];audit=v["audit"] or "UNAVAILABLE"
        detail=f"{count} saved intervals; audit {audit}; comparison {comparison}."
        if v["last"] is not None:detail+=f" Last saved endpoint {stamp(v['last'])}."
        if status in EXEC48_REVIEW or comparison in ("BLOCKED","UNAVAILABLE"):
            action="Inspect Steps 43–47; do not skip or restart a missing interval."
        elif status=="READY TO CAPTURE":
            action="Eligible prefix awaiting capture; review Step 44 job receipt."
        elif status=="AWAITING EVALUATION":
            action="Await original Step 13 evaluation; inspect Step 39 if delayed."
        elif status in EXEC48_WAITS:
            action=f"Next writer eligibility: {stamp(v['policy_eligible'])}." if v["policy_eligible"] is not None else "Await next exact source / endpoint in Step 47."
        else:
            action="Continue exact checkpoint collection; inspect Step 47."
        add(market,"Durable checkpoint and accounting",status,detail,action)
        if count==0 and comparison=="COLLECTING" and audit=="COLLECTING":
            add(market,"First virtual entry / full exit","COLLECTING","No completed saved interval; receipt counts not inferred.","Await first complete audited interval.")
        elif comparison!="ALIGNED" or audit!="RECONCILED" or v["entries"] is None or v["exits"] is None:
            add(market,"First virtual entry / full exit","UNAVAILABLE","No reconciled aligned lifecycle evidence.","Refresh or inspect Steps 45–50.")
        else:
            entries,exits=v["entries"],v["exits"]
            # These are audited fictional receipts, not manual or broker orders.
            life="ENTRY & EXIT OBSERVED" if exits else "ENTRY OBSERVED" if entries else "NO ENTRIES YET"
            action=("Continue audited collection; one round-trip is not effectiveness evidence." if exits else
                "Await a policy-driven full exit; inspect Step 50." if entries else
                "Await an original eligible BUY/BUY decision; do not change the policy to force a trade.")
            add(market,"First virtual entry / full exit",life,
                f"{entries} virtual entries / {exits} full exits across {count} saved intervals.",action)
    add("External verification","Step 44 scheduled checkpoint append","LOG REVIEW REQUIRED",
        "Archive captures do not identify the initiator.",
        "In scheduled GitHub Actions run, verify AUTO_CAPTURE_ENABLED, RECORDED with inserted > 0 and readback endpoint for each market. A no-op is not append proof.")
    return rows


def show_evidence_roadmap54(report):
    with st.expander("Step 54 · Evidence collection milestones (READ ONLY)",expanded=True):
        st.caption("Uses this executive refresh only. Existing collection goals remain unchanged; first virtual entry/exit observations are descriptive milestones, not new authorization gates.")
        analytics_table(roadmap54_report(report))
        st.info("Keep collecting immutable evidence. There is no readiness score or automatic promotion; actual strategy ownership is not implemented and strategy execution remains disabled.")
        st.caption("Separate markets; Step 35 paired cohort samples are not the Step 43 durable checkpoint counts. "
            "The dashboard cannot verify scheduler initiation from archive data. Check the actual scheduled run receipt separately; a manual workflow dispatch can verify the runner but does not prove automatic scheduling.")


# Phase 11 Step 58 — actual/virtual inventory isolation (no new reads or writes).
def inventory58_actual(h,now,account):
    """Project only complete, reconciled, same-account broker evidence."""
    unavailable=dict(status="UNAVAILABLE",positions=None,started=None,finished=None)
    if account!="VERIFIED":return unavailable
    try:
        a=h["parts"]["acceptance"];ready=a["ready"];d=ready["decision"];snapshot=d["snapshot"]
        for p in (a,ready,d):
            if (p["binding"],p["ref"])!=(h["binding"],h["ref"]) or not risk_snapshot_fresh(p["started"],p["finished"],now):
                return unavailable
        if (d["exact"] is not True or not risk_snapshot_fresh(snapshot["started"],snapshot["finished"],now)
            or not isinstance(d["ownership_rows"],list)
            or any(x.get("Strategy sell-eligible qty")!="0" for x in d["ownership_rows"])):
            return unavailable
        risk=portfolio_risk_review(snapshot,10,[],now)
        if risk["metrics"] is None or not risk["checks"] or not all(ok for _,ok,_ in risk["checks"]):
            return unavailable
        # Preserve asset class as part of identity; canonicalize only with the
        # already established broker symbol parser, not with market guesses.
        held=tuple(sorted((p["asset_class"],canonical_preview_symbol(p["symbol"],p["asset_class"]))
                          for p in snapshot["positions"]))
        if len(held)!=len(risk["positions"]) or len(held)!=len(set(held)):
            return unavailable
        return dict(status="VERIFIED",positions=held,started=snapshot["started"],finished=snapshot["finished"])
    except (ValueError,TypeError,KeyError,AttributeError,DecimalException):
        return unavailable


def inventory58_report(report):
    """Describe symbol presence on separate time axes; never net inventories."""
    actual=report.get("inventory58") or {}
    held=actual.get("positions") if actual.get("status")=="VERIFIED" else None
    markets=report.get("virtual") or []
    scope={PREVIEW_ASSETS[a][::-1] for assets in REPLAY42_ASSETS.values() for a in assets}
    rows=[];summaries=[]
    for market,assets in REPLAY42_ASSETS.items():
        matches=[q for q in markets if q.get("market")==market]
        q=matches[0] if len(matches)==1 else {}
        open_assets=q.get("virtual_open_assets")
        verified=(q.get("comparison")=="ALIGNED" and q.get("audit")=="RECONCILED"
            and type(q.get("count")) is int and q["count"]>0 and q.get("last") is not None
            and isinstance(open_assets,tuple) and len(set(open_assets))==len(open_assets)
            and all(a in assets for a in open_assets)
            and type(q.get("entries")) is int and type(q.get("exits")) is int
            and q["entries"]>=q["exits"]>=0 and q["entries"]-q["exits"]==len(open_assets))
        status=("AUDITED" if verified else q["audit"]
            if q.get("audit") in ("COLLECTING","ANCHOR REQUIRED") and q.get("count")==0 else "UNAVAILABLE")
        endpoint=q.get("last") if verified else None
        overlap=0
        for asset in assets:
            ident=PREVIEW_ASSETS[asset][::-1]
            actual_open=None if held is None else ident in held
            virtual_open=asset in open_assets if verified else None
            astate="UNAVAILABLE" if actual_open is None else "UNASSIGNED HOLDING" if actual_open else "NO OPEN HOLDING"
            vstate=status if virtual_open is None else "OPEN VIRTUAL LOT" if virtual_open else "FLAT AT SAVED ENDPOINT"
            if actual_open is None or virtual_open is None:relation="NOT COMPARABLE"
            elif actual_open and virtual_open:relation="BOTH · NOT OWNERSHIP";overlap+=1
            elif actual_open:relation="PAPER ONLY"
            elif virtual_open:relation="VIRTUAL ONLY"
            else:relation="NEITHER"
            rows.append({"Market":market,"Asset":asset,"Current paper inventory":astate,
                "Saved virtual inventory":vstate,"Symbol presence":relation})
        summaries.append(dict(market=market,status=status,endpoint=endpoint,
            actual=None if held is None else sum(PREVIEW_ASSETS[a][::-1] in held for a in assets),
            virtual=len(open_assets) if verified else None,overlap=overlap if verified and held is not None else None))
    outside=None if held is None else tuple(
        (kind,next((a for a,ident in PREVIEW_ASSETS.items() if ident==(sym,kind)),
            sym[:-3]+"/USD" if kind=="crypto" else sym))
        for kind,sym in held if (kind,sym) not in scope)
    return dict(actual=actual,summaries=summaries,rows=rows,outside=outside,
        actual_count=None if held is None else len(held),
        overlap=sum(q["overlap"] for q in summaries) if all(q["overlap"] is not None for q in summaries) else None)


def show_inventory_isolation58(report):
    with st.expander("Step 58 · Paper vs virtual inventory isolation (READ ONLY)",expanded=True):
        v=inventory58_report(report);actual=v["actual"]
        a,b,c=st.columns(3)
        card(a,"Paper account holdings",str(v["actual_count"]) if v["actual_count"] is not None else "UNAVAILABLE",
            BLUE if v["actual_count"] is not None else AMBER,"All broker-held inventory is unassigned")
        card(b,"Swing symbol overlap",str(v["overlap"]) if v["overlap"] is not None else "—",
            GRAY,"Both markets must have comparable evidence")
        card(c,"Strategy sell authority","DISABLED",RED,"No actual strategy-owned quantity or order route")
        if v["actual_count"] is not None:
            st.caption(f"Broker review read {history27_display_time(actual['started'],True)} – {history27_display_time(actual['finished'],True)}.")
        else:st.info("Current paper inventory not verified by the executive account review. No flat account inferred.")
        def number(n):return "—" if n is None else n
        analytics_table([{"Market":q["market"],"Virtual evidence":q["status"],
            "Saved virtual endpoint (LA)":history27_display_time(q["endpoint"],True),
            "Paper holdings":number(q["actual"]),"Virtual open lots":number(q["virtual"]),
            "Symbol overlap":number(q["overlap"])} for q in v["summaries"]])
        analytics_table(v["rows"])
        if v["outside"] is not None:
            outside=", ".join(f"{sym} ({'crypto' if kind=='crypto' else 'equity'})" for kind,sym in v["outside"])
            st.caption("Paper holdings outside Swing scope (including Macro BTC): "+(outside or "None in the verified account read")+". All remain unassigned.")
        st.info("A shared symbol is not shared ownership. Virtual lots are fictional; they never authorize an actual entry or exit.")
        st.caption("Uses the same executive refresh and existing Step 29 / Step 43–46 evidence. "
            "Current paper holdings and historical virtual endpoints are separate, non-atomic observations. "
            "No quantity matching, cash transfers, ownership assignment, missing-interval inference, new requests or writes.")


# Phase 11 Step 59 — independent, invented ownership boundary reconciliation.
# Not an adapter for Alpaca or the durable virtual ledger. All accepted IDs
# are explicitly fictitious and every scenario begins with zero owned units.
BOUNDARY59_VERSION="STEP59_SYNTHETIC_OWNERSHIP_BOUNDARY_V1"


def boundary59_intent(i,side,qty,asset="ETH/USD",sleeve="Swing",terminal=True,filled=None):
    return dict(id=i,side=side,max_qty=qty,filled_qty=qty if filled is None else filled,
        asset=asset,sleeve=sleeve,terminal=terminal)


def boundary59_receipt(i,side,qty,*,intent=None,source="STRATEGY",coin="0",asset="ETH/USD"):
    return dict(id=i,side=side,qty=qty,coin_fee=coin,intent=intent,source=source,asset=asset)


def boundary59_reconcile(case):
    """Replay invented receipts from an explicitly unassigned opening balance.

    Independent intent/receipt identity, cumulative quantity, order finality
    and complete external quantity checks must all agree. No ownership is
    inferred from net position changes, virtual history or broker order labels.
    This function accepts only bounded synthetic fixtures and has no IO.
    """
    if (not isinstance(case,dict) or case.get("version")!=BOUNDARY59_VERSION
        or case.get("sleeve") not in ("Macro BTC","Swing") or case.get("asset") not in PREVIEW_ASSETS
        or type(case.get("complete")) is not bool or type(case.get("pending")) is not bool
        or not isinstance(case.get("intents"),list) or len(case["intents"])>30
        or not isinstance(case.get("receipts"),list) or len(case["receipts"])>60):
        raise ValueError("Invalid synthetic boundary fixture")
    sleeve,asset=case["sleeve"],case["asset"]
    zero=Decimal(0)
    def amount(value,positive=False):
        n=Decimal(fill_audit_num(value,positive=positive))
        if n<zero:raise ValueError("Negative synthetic quantity")
        return n
    def result(reason,state="UNKNOWN",owned=None,unassigned=None,applied=None,duplicates=None):
        decision,_=strategy_decision_review(sleeve,asset,"EXIT",state,True,True)
        return dict(state=state,reason=reason,owned=owned,unassigned=unassigned,
            applied=applied,duplicates=duplicates,exit_review=decision,actual_sell_authority="DISABLED")
    scope=(sleeve=="Macro BTC" and asset=="BTC/USD") or (sleeve=="Swing" and asset in CONTROL_SWING)
    if not scope:return result("WRONG_SCOPE")
    if not case["complete"]:return result("INCOMPLETE_EVIDENCE")
    if case["pending"]:return result("OPEN_ORDER_UNRESOLVED")
    if case.get("baseline") is None or case.get("observed") is None:return result("MISSING_POSITION_EVIDENCE")
    with localcontext() as ctx:
        ctx.prec=60
        try:
            unassigned=amount(case["baseline"]);observed=amount(case["observed"])
            owned=zero;intents={};used={};seen={};dups=0;applied=0;last_intent=None;closed=set()
            for i in case["intents"]:
                if (not isinstance(i,dict) or set(i)!={"id","side","max_qty","filled_qty","asset","sleeve","terminal"}
                    or not isinstance(i["id"],str) or not re.fullmatch(r"SIM-I[0-9]{2}",i["id"])
                    or i["id"] in intents or i["side"] not in ("buy","sell")
                    or i["asset"]!=asset or i["sleeve"]!=sleeve or type(i["terminal"]) is not bool):
                    return result("INTENT_IDENTITY_INVALID")
                if not i["terminal"]:return result("INTENT_NOT_TERMINAL")
                cap=amount(i["max_qty"],True);terminal_qty=amount(i["filled_qty"])
                if terminal_qty>cap:return result("TERMINAL_QUANTITY_INVALID")
                intents[i["id"]]=(i["side"],cap,terminal_qty)
            for e in case["receipts"]:
                if (not isinstance(e,dict) or set(e)!={"id","side","qty","coin_fee","intent","source","asset"}
                    or not isinstance(e["id"],str) or not re.fullmatch(r"SIM-F[0-9]{2}",e["id"])
                    or e["asset"]!=asset or e["side"] not in ("buy","sell")
                    or e["source"] not in ("STRATEGY","MANUAL")):
                    return result("RECEIPT_IDENTITY_INVALID")
                q=amount(e["qty"],True);fee=amount(e["coin_fee"])
                if fee and (e["side"]!="buy" or "/" not in asset or fee>=q):
                    return result("UNSUPPORTED_COIN_FEE")
                if e["id"] in seen:
                    if e!=seen[e["id"]]:return result("CONFLICTING_RECEIPT_ID")
                    dups+=1;continue
                seen[e["id"]]=dict(e);side=e["side"];iid=e["intent"]
                if e["source"]=="MANUAL":
                    if iid is not None:return result("MANUAL_INTENT_CONFLICT")
                    if side=="buy":unassigned+=q-fee
                    else:
                        # A manual reduction while any attributed lot remains
                        # is not a verified lot-level allocation, even if the
                        # manual balance alone could cover that reduction.
                        if owned>zero:return result("AMBIGUOUS_MANUAL_REDUCTION")
                        if q>unassigned:return result("UNASSIGNED_UNDERFLOW")
                        unassigned-=q
                else:
                    if not isinstance(iid,str) or iid not in intents:return result("UNMATCHED_STRATEGY_RECEIPT")
                    allowed_side,cap,terminal_qty=intents[iid]
                    if side!=allowed_side:return result("INTENT_SIDE_MISMATCH")
                    prev=used.get(iid,zero)
                    if prev+q>cap:return result("INTENT_QUANTITY_EXCEEDED")
                    if prev+q>terminal_qty:return result("TERMINAL_QUANTITY_EXCEEDED")
                    if iid in closed:return result("INTERLEAVED_INTENT_RECEIPTS")
                    if last_intent is not None and last_intent!=iid:closed.add(last_intent)
                    last_intent=iid
                    if unassigned>zero:return result("UNASSIGNED_INVENTORY_CONFLICT")
                    if side=="buy":
                        # Partial executions of one terminal entry are not
                        # a second entry. Separate intent while owned is blocked.
                        if owned>zero and prev==zero:return result("REPEATED_ENTRY_INTENT")
                        owned+=q-fee
                    else:
                        if q>owned:return result("OWNED_UNDERFLOW")
                        owned-=q
                    used[iid]=prev+q
                applied+=1
            if any(used.get(iid,zero)!=terminal_qty for iid,(_,_,terminal_qty) in intents.items()):
                return result("TERMINAL_RECEIPTS_INCOMPLETE")
            if owned+unassigned!=observed:return result("BROKER_QUANTITY_MISMATCH")
            state="MIXED" if owned>zero and unassigned>zero else "OWNED" if owned>zero else "UNASSIGNED" if unassigned>zero else "FLAT"
            return result("EXACT_QUANTITY_MATCH",state,owned,unassigned,applied,dups)
        except (ValueError,TypeError,KeyError,DecimalException):
            return result("INVALID_QUANTITY_EVIDENCE")


def boundary59_cases():
    """Independent expected states, quantities and exit-review results.

    Each row is a separate invented scenario, not a chronological account.
    No real holdings, prices, user-entered values or source observations.
    """
    i=boundary59_intent;f=boundary59_receipt
    buy=i("SIM-I01","buy","2");sell=i("SIM-I02","sell","2",filled="1")
    b=f("SIM-F01","buy","2",intent="SIM-I01",coin="0.01")
    s=f("SIM-F02","sell","1",intent="SIM-I02")
    manual=f("SIM-F03","buy","0.5",source="MANUAL")
    manual_sell=f("SIM-F04","sell","0.2",source="MANUAL")
    cases=[]
    def add(name,baseline,observed,intents,receipts,expected,owned=None,unassigned=None,
            reason="EXACT_QUANTITY_MATCH",applied=None,dups=None,exit_review=None,**extra):
        # Explicit expectations are test data, never derived from the algorithm.
        exits={"FLAT":"WAIT_NO_POSITION","OWNED":"EXIT_REVIEW","UNASSIGNED":"BLOCK_UNASSIGNED",
            "MIXED":"BLOCK_UNASSIGNED","UNKNOWN":"BLOCK_OWNERSHIP_UNKNOWN"}
        case=dict(version=BOUNDARY59_VERSION,sleeve="Swing",asset="ETH/USD",baseline=baseline,
            observed=observed,intents=intents,receipts=receipts,complete=True,pending=False)
        case.update(extra)
        cases.append((name,case,dict(state=expected,owned=owned,unassigned=unassigned,reason=reason,
            applied=applied,duplicates=dups,exit_review=exit_review or exits[expected],actual_sell_authority="DISABLED")))
    add("Existing BTC stays unassigned","0.25","0.25",[],[],"UNASSIGNED","0","0.25",
        applied=0,dups=0,asset="BTC/USD",sleeve="Macro BTC")
    add("Verified empty inventory","0","0",[],[],"FLAT","0","0",applied=0,dups=0)
    add("Matched entry less coin fee","0","1.99",[buy],[b],"OWNED","1.99","0",applied=1,dups=0)
    add("Two partial fills, one terminal entry","0","1.99",[buy],
        [{**b,"qty":"0.8","coin_fee":"0.004"},f("SIM-F05","buy","1.2",intent="SIM-I01",coin="0.006")],
        "OWNED","1.99","0",applied=2,dups=0)
    add("Repeated identical receipt","0","1.99",[buy],[b,dict(b)],"OWNED","1.99","0",applied=1,dups=1)
    add("Partial owned exit","0","0.99",[buy,sell],[b,s],"OWNED","0.99","0",applied=2,dups=0)
    add("Full owned exit","0","0",[buy,{**sell,"filled_qty":"1.99"}],[b,{**s,"qty":"1.99"}],"FLAT","0","0",applied=2,dups=0)
    add("Manual buy into owned symbol","0","2.49",[buy],[b,manual],"MIXED","1.99","0.5",applied=2,dups=0)
    add("Manual reduction with owned exposure","0","2.29",[buy],[b,manual,manual_sell],"UNKNOWN",reason="AMBIGUOUS_MANUAL_REDUCTION")
    add("Manual-only reduction","0.5","0.3",[],[manual_sell],"UNASSIGNED","0","0.3",applied=1,dups=0)
    add("Attempt to sell unassigned position","2","1",[sell],[s],"UNKNOWN",reason="UNASSIGNED_INVENTORY_CONFLICT")
    add("Strategy entry into preexisting holding","0.5","2.49",[buy],[b],"UNKNOWN",reason="UNASSIGNED_INVENTORY_CONFLICT")
    add("Duplicate ID with altered receipt","0","1.99",[buy],[b,{**b,"qty":"1.5"}],"UNKNOWN",reason="CONFLICTING_RECEIPT_ID")
    add("Receipt without matched intent","0","1.99",[],[b],"UNKNOWN",reason="UNMATCHED_STRATEGY_RECEIPT")
    add("Cumulative fills exceed intent","0","2.1",[buy],[b,f("SIM-F05","buy","0.11",intent="SIM-I01")],
        "UNKNOWN",reason="INTENT_QUANTITY_EXCEEDED")
    add("Receipt side conflicts with intent","0","0",[buy],[{**b,"side":"sell","coin_fee":"0"}],"UNKNOWN",reason="INTENT_SIDE_MISMATCH")
    add("Exit exceeds owned inventory","0","0",[buy,{**sell,"filled_qty":"2"}],[b,{**s,"qty":"2"}],"UNKNOWN",reason="OWNED_UNDERFLOW")
    add("Second entry intent while owned","0","2.49",[buy,i("SIM-I03","buy","1")],
        [b,f("SIM-F06","buy","0.5",intent="SIM-I03")],"UNKNOWN",reason="REPEATED_ENTRY_INTENT")
    add("Terminal order canceled without fills","0","0",[{**buy,"filled_qty":"0"}],[],
        "FLAT","0","0",applied=0,dups=0)
    add("Terminal partial entry below requested qty","0","0.79",[{**buy,"filled_qty":"0.8"}],
        [{**b,"qty":"0.8"}],"OWNED","0.79","0",applied=1,dups=0)
    add("Missing terminal fill despite matching balance","0","0.79",[buy],[{**b,"qty":"0.8"}],
        "UNKNOWN",reason="TERMINAL_RECEIPTS_INCOMPLETE")
    add("Receipt exceeds terminal executed quantity","0","1.99",[{**buy,"filled_qty":"1"}],[b],
        "UNKNOWN",reason="TERMINAL_QUANTITY_EXCEEDED")
    add("Impossible terminal executed quantity","0","0",[{**buy,"filled_qty":"3"}],[],
        "UNKNOWN",reason="TERMINAL_QUANTITY_INVALID")
    add("Late prior intent receipt after another intent","0","0.99",[buy,sell],
        [{**b,"qty":"1","coin_fee":"0"},s,f("SIM-F07","buy","1",intent="SIM-I01",coin="0.01")],
        "UNKNOWN",reason="INTERLEAVED_INTENT_RECEIPTS")
    add("Broker quantity discrepancy","0","2",[buy],[b],"UNKNOWN",reason="BROKER_QUANTITY_MISMATCH")
    add("Missing observed position","0",None,[buy],[b],"UNKNOWN",reason="MISSING_POSITION_EVIDENCE")
    add("Incomplete execution evidence","0","1.99",[buy],[b],"UNKNOWN",reason="INCOMPLETE_EVIDENCE",complete=False)
    add("Working order unresolved","0","1.99",[buy],[b],"UNKNOWN",reason="OPEN_ORDER_UNRESOLVED",pending=True)
    add("Intent has not reached terminal state","0","1.99",[{**buy,"terminal":False}],[b],"UNKNOWN",reason="INTENT_NOT_TERMINAL")
    return cases


def boundary59_run():
    rows=[]
    for name,case,expected in boundary59_cases():
        r=boundary59_reconcile(case)
        actual={**r,"owned":None if r["owned"] is None else dec_text(r["owned"]),
            "unassigned":None if r["unassigned"] is None else dec_text(r["unassigned"])}
        rows.append(dict(name=name,case=case,actual=actual,expected=expected,passed=actual==expected))
    return rows


def show_inventory_boundary59():
    with st.expander("Step 59 · Ownership boundary reconciliation (SYNTHETIC ONLY)",expanded=True):
        st.caption("Fixed invented receipt and intent sequences, with independently specified expected outcomes. "
            "No actual account holdings, virtual lot quantities, orders or database records enter these tests.")
        try:rows=boundary59_run()
        except (ValueError,TypeError,KeyError,DecimalException):
            st.error("Synthetic reconciliation failed. No ownership or orders created.");return
        passed=sum(x["passed"] for x in rows)
        a,b,c=st.columns(3)
        card(a,"Scenario checks",f"{passed} / {len(rows)}",GREEN if passed==len(rows) else RED,
            "Expected state, quantities, reason and exit review")
        card(b,"Unknown inventory scenarios",str(sum(x["actual"]["state"]=="UNKNOWN" for x in rows)),GRAY,
            "Unresolved evidence never becomes flat")
        card(c,"Actual strategy sell authority","DISABLED",RED,"Synthetic exits are review only")
        if passed==len(rows):st.success("All invented reconciliation scenarios match their specified outcomes.")
        else:st.error("One or more synthetic reconciliation checks failed.")
        analytics_table([{"Scenario":x["name"],"Synthetic inventory":x["actual"]["state"],
            "Owned qty":x["actual"]["owned"] if x["actual"]["owned"] is not None else "—",
            "Unassigned qty":x["actual"]["unassigned"] if x["actual"]["unassigned"] is not None else "—",
            "Reconciliation":x["actual"]["reason"],"Hypothetical exit review":x["actual"]["exit_review"],
            "Test":"PASS" if x["passed"] else "FAIL"} for x in rows])
        choices=[x["name"] for x in rows]
        selected=st.selectbox("Inspect synthetic reconciliation evidence",choices,key="boundary59_case")
        x=next((x for x in rows if x["name"]==selected),rows[0]);case=x["case"];r=x["actual"]
        st.caption(f"{case['sleeve']} · {case['asset']} · fictional opening unassigned qty {case['baseline']} · "
            f"independent observed qty {case['observed'] if case['observed'] is not None else 'unavailable'} · "
            f"evidence {'complete' if case['complete'] else 'incomplete'} · open order {'yes' if case['pending'] else 'no'}")
        if case["intents"]:
            analytics_table([{"Synthetic intent":i["id"],"Side":i["side"],"Requested max qty":i["max_qty"],
                "Terminal executed qty":i["filled_qty"],"Terminal":i["terminal"]} for i in case["intents"]])
        if case["receipts"]:
            analytics_table([{"Synthetic receipt":e["id"],"Source":e["source"],"Intent":e["intent"] or "—",
                "Side":e["side"],"Gross qty":e["qty"],"Coin fee qty":e["coin_fee"]} for e in case["receipts"]])
        if r["applied"] is not None:
            st.caption(f"Exact unique receipts: {r['applied']} · repeated identical receipts ignored: {r['duplicates']}.")
        else:st.caption("Unresolved evidence: no reconciled quantity or receipt count admitted.")
        st.info("Actual strategy ownership is not implemented. Even a successful hypothetical exit review cannot authorize a broker order. "
            "No existing BTC or other paper holdings are assigned by this rehearsal.")


# Phase 11 Step 60 — simulated append-once ownership checkpoint recovery.
# An in-memory specification/rehearsal only; no persistent store, real account,
# credentials, order dispatch, time, or IO takes part.
RECOVERY60_VERSION="STEP60_SYNTHETIC_CHECKPOINT_RECOVERY_V1"
RECOVERY60_GENESIS="0"*64
RECOVERY60_LIMIT=24


class Recovery60Blocked(ValueError):
    pass


def recovery60_copy(x):
    return json.loads(json.dumps(x,sort_keys=True,allow_nan=False))


def recovery60_digest(x):
    return hashlib.sha256(json.dumps(x,sort_keys=True,separators=(",",":"),allow_nan=False).encode()).hexdigest()


def recovery60_case(case):
    """Admit complete Step59 evidence; identical receipt deliveries hash once."""
    if not isinstance(case,dict) or set(case)!={"version","sleeve","asset","baseline","observed","complete","pending","intents","receipts"}:
        raise Recovery60Blocked("EVIDENCE_BLOCKED")
    try:r=boundary59_reconcile(case)
    except (ValueError,TypeError,KeyError,DecimalException):raise Recovery60Blocked("EVIDENCE_BLOCKED") from None
    if r["state"]=="UNKNOWN" or r["reason"]!="EXACT_QUANTITY_MATCH":
        raise Recovery60Blocked("EVIDENCE_BLOCKED")
    clean=recovery60_copy(case)
    seen=set();unique=[]
    for receipt in clean["receipts"]:
        if receipt["id"] not in seen:
            seen.add(receipt["id"]);unique.append(receipt)
    clean["receipts"]=unique
    # All prior material must survive normalization and still reconcile.
    check=boundary59_reconcile(clean)
    if any(check[k]!=r[k] for k in ("state","owned","unassigned","applied","exit_review")):
        raise Recovery60Blocked("EVIDENCE_BLOCKED")
    return clean


def recovery60_extends(previous,current):
    if previous is None:
        if current["intents"] or current["receipts"]:raise Recovery60Blocked("BASELINE_REQUIRED")
        return
    if any(current[k]!=previous[k] for k in ("version","sleeve","asset","baseline")):
        raise Recovery60Blocked("SCOPE_OR_BASELINE_CHANGED")
    for k in ("intents","receipts"):
        if current[k][:len(previous[k])]!=previous[k]:raise Recovery60Blocked("EVIDENCE_PREFIX_CHANGED")
    if all(len(current[k])==len(previous[k]) for k in ("intents","receipts")):
        raise Recovery60Blocked("NO_NEW_EVIDENCE")


def recovery60_empty():
    return dict(version=RECOVERY60_VERSION,revision=0,head=RECOVERY60_GENESIS,records=[])


def recovery60_payload(proposal):
    if (not isinstance(proposal,dict) or set(proposal)!={"id","expected_revision","expected_head","case","digest"}
        or not isinstance(proposal["id"],str) or not re.fullmatch(r"SIM-C[0-9]{2}",proposal["id"])
        or type(proposal["expected_revision"]) is not int or not 0<=proposal["expected_revision"]<=RECOVERY60_LIMIT
        or not isinstance(proposal["expected_head"],str) or not re.fullmatch(r"[0-9a-f]{64}",proposal["expected_head"])):
        raise Recovery60Blocked("INVALID_PROPOSAL")
    payload={k:proposal[k] for k in ("id","expected_revision","expected_head","case")}
    if not isinstance(proposal["digest"],str) or recovery60_digest(payload)!=proposal["digest"]:
        raise Recovery60Blocked("INVALID_PROPOSAL_DIGEST")
    if recovery60_case(payload["case"])!=payload["case"]:
        raise Recovery60Blocked("NONCANONICAL_EVIDENCE")
    return payload


def recovery60_validate(store):
    """Verify every immutable link AND the separately stored simulated head."""
    if (not isinstance(store,dict) or set(store)!={"version","revision","head","records"}
        or store["version"]!=RECOVERY60_VERSION or type(store["revision"]) is not int
        or not isinstance(store["records"],list) or not 0<=store["revision"]<=RECOVERY60_LIMIT
        or store["revision"]!=len(store["records"])):
        raise Recovery60Blocked("INVALID_HISTORY")
    head=RECOVERY60_GENESIS;last=None;ids=set()
    for n,row in enumerate(store["records"]):
        payload=recovery60_payload(row)
        if payload["id"] in ids or payload["expected_revision"]!=n or payload["expected_head"]!=head:
            raise Recovery60Blocked("INVALID_HISTORY")
        recovery60_extends(last,payload["case"])
        ids.add(payload["id"]);head=row["digest"];last=payload["case"]
    if store["head"]!=head:raise Recovery60Blocked("INVALID_HISTORY")
    return store


def recovery60_proposal(store,checkpoint_id,case):
    """Create one immutable request, never regenerate it automatically."""
    # Keep malformed/unknown cases in the rehearsal request so the admission
    # stage can explicitly reject them. Canonicalize only valid evidence.
    recovery60_validate(store)
    try:clean=recovery60_case(case)
    except Recovery60Blocked:clean=recovery60_copy(case)
    p=dict(id=checkpoint_id,expected_revision=store["revision"],expected_head=store["head"],case=clean)
    return {**p,"digest":recovery60_digest(p)}


def recovery60_append(store,proposal):
    """Simulate a single atomic compare-and-append; rejected requests do not mutate."""
    try:recovery60_validate(store)
    except (Recovery60Blocked,ValueError,TypeError,KeyError,DecimalException):return "INVALID_HISTORY",store
    try:p=recovery60_payload(proposal)
    except Recovery60Blocked as exc:return str(exc),store
    except (ValueError,TypeError,KeyError,DecimalException):return "INVALID_PROPOSAL",store
    for existing in store["records"]:
        if existing["id"]==p["id"]:
            return ("ALREADY_RECORDED" if existing==proposal else "IDENTITY_CONFLICT"),store
    if any(existing["case"]==p["case"] for existing in store["records"]):
        return "EVIDENCE_ALREADY_RECORDED",store
    if p["expected_revision"]!=store["revision"] or p["expected_head"]!=store["head"]:
        return "STALE_HEAD",store
    if store["revision"]>=RECOVERY60_LIMIT:return "CAPACITY_REACHED",store
    try:recovery60_extends(store["records"][-1]["case"] if store["records"] else None,p["case"])
    except Recovery60Blocked as exc:return str(exc),store
    updated=dict(version=RECOVERY60_VERSION,revision=store["revision"]+1,head=proposal["digest"],
        records=[*recovery60_copy(store["records"]),recovery60_copy(proposal)])
    recovery60_validate(updated)
    return "RECORDED",updated


def recovery60_readback(store,proposal):
    """Require an independent, exact-identity read after simulated restart.

    A matching historical checkpoint is proof only of that fictional commit,
    not sufficient evidence to reuse its old quantity as the current head.
    """
    def result(code,revision=None,r=None):
        return dict(readback=code,read_revision=revision,state=r["state"] if r else None,
            owned=dec_text(r["owned"]) if r else None,unassigned=dec_text(r["unassigned"]) if r else None,
            exit_review=r["exit_review"] if r else None,actual_sell_authority="DISABLED")
    if store is None:return result("READBACK_UNAVAILABLE")
    try:recovery60_validate(store)
    except (Recovery60Blocked,ValueError,TypeError,KeyError,DecimalException):return result("INVALID_HISTORY")
    revision=store["revision"]
    try:p=recovery60_payload(proposal)
    except (Recovery60Blocked,ValueError,TypeError,KeyError,DecimalException):return result("INVALID_PROPOSAL",revision)
    for row in store["records"]:
        if row["id"]==p["id"]:
            if row!=proposal:return result("IDENTITY_CONFLICT",revision)
            if row["digest"]!=store["head"]:return result("CONFIRMED_HISTORICAL",revision)
            return result("CONFIRMED_HEAD",revision,boundary59_reconcile(row["case"]))
    if revision<p["expected_revision"]:return result("HISTORY_BEHIND",revision)
    return result("NOT_CONFIRMED",revision)


def recovery60_attempt(store,proposal,fault="normal",later=None):
    """Model the call, then lose its memory and independently deserialize a read.

    The ground-truth count is available only to the test harness. Unknown
    acknowledgement and read failures never cause another append attempt.
    """
    if fault not in ("normal","lost_before","lost_after","lost_after_unavailable","unavailable","advance","corrupt","truncate","restore_older"):
        raise ValueError("Invalid simulated fault")
    if fault=="lost_before":
        ack="ACK_LOST";committed=store
    else:
        ack,committed=recovery60_append(store,proposal)
        if fault in ("lost_after","lost_after_unavailable"):ack="ACK_LOST"
    new_count=len(committed["records"])-len(store["records"])
    actual_count=len(committed["records"])
    restored=recovery60_copy(committed)
    if fault in ("unavailable","lost_after_unavailable"):restored=None
    elif fault=="advance":
        code,restored=recovery60_append(restored,later)
        if code!="RECORDED":raise ValueError("Invalid simulated competing append")
        actual_count=len(restored["records"])
    elif fault=="corrupt":
        if restored["records"]:restored["records"][0]["case"]["observed"]="999"
    elif fault=="truncate":restored["records"]=restored["records"][:-1]
    elif fault=="restore_older":restored=recovery60_empty()
    return dict(ack=ack,new_records=new_count,fixture_records=actual_count,**recovery60_readback(restored,proposal))


def recovery60_cases():
    """Independent fixed scenarios; fixtures deliberately model no actual data."""
    by={n:c for n,c,_ in boundary59_cases()}
    zero=by["Verified empty inventory"];entry=by["Matched entry less coin fee"]
    partial=by["Partial owned exit"];mixed=by["Manual buy into owned symbol"]
    # Preserve the prior partial-exit terminal identity, then add a distinct
    # terminal receipt for the remaining invented quantity.
    full={**partial,"observed":"0","intents":[*partial["intents"],boundary59_intent("SIM-I03","sell","0.99")],
        "receipts":[*partial["receipts"],boundary59_receipt("SIM-F08","sell","0.99",intent="SIM-I03")]}
    empty=recovery60_empty();p0=recovery60_proposal(empty,"SIM-C00",zero)
    _,s1=recovery60_append(empty,p0)
    p1=recovery60_proposal(s1,"SIM-C01",entry);_,s2=recovery60_append(s1,p1)
    p2=recovery60_proposal(s2,"SIM-C02",partial);_,s3=recovery60_append(s2,p2)
    p3=recovery60_proposal(s3,"SIM-C03",full)
    btc=recovery60_proposal(empty,"SIM-C00",by["Existing BTC stays unassigned"])
    cases=[]
    def add(name,store,p,ack,added,total,read,rev,state=None,owned=None,unassigned=None,exit_review=None,
            fault="normal",later=None):
        expected=dict(ack=ack,new_records=added,fixture_records=total,readback=read,read_revision=rev,
            state=state,owned=owned,unassigned=unassigned,exit_review=exit_review,actual_sell_authority="DISABLED")
        cases.append((name,dict(store=store,proposal=p,fault=fault,later=later),expected))
    add("Establish verified empty baseline",empty,p0,"RECORDED",1,1,"CONFIRMED_HEAD",1,"FLAT","0","0","WAIT_NO_POSITION")
    add("Existing BTC baseline remains unassigned",empty,btc,"RECORDED",1,1,"CONFIRMED_HEAD",1,"UNASSIGNED","0","0.25","BLOCK_UNASSIGNED")
    add("Entry without baseline",empty,recovery60_proposal(empty,"SIM-C01",entry),"BASELINE_REQUIRED",0,0,"NOT_CONFIRMED",0)
    add("Entry append and exact restart readback",s1,p1,"RECORDED",1,2,"CONFIRMED_HEAD",2,"OWNED","1.99","0","EXIT_REVIEW")
    add("Lost acknowledgement after commit",s1,p1,"ACK_LOST",1,2,"CONFIRMED_HEAD",2,"OWNED","1.99","0","EXIT_REVIEW",fault="lost_after")
    add("Lost acknowledgement before commit",s1,p1,"ACK_LOST",0,1,"NOT_CONFIRMED",1,fault="lost_before")
    add("Lost acknowledgement and readback unavailable",s1,p1,"ACK_LOST",1,2,"READBACK_UNAVAILABLE",None,fault="lost_after_unavailable")
    add("Acknowledged but readback unavailable",s1,p1,"RECORDED",1,2,"READBACK_UNAVAILABLE",None,fault="unavailable")
    add("Repeat unchanged request after restart",s2,p1,"ALREADY_RECORDED",0,2,"CONFIRMED_HEAD",2,"OWNED","1.99","0","EXIT_REVIEW")
    alias=recovery60_proposal(s2,"SIM-C09",by["Repeated identical receipt"])
    add("Same receipt with another checkpoint identity",s2,alias,"EVIDENCE_ALREADY_RECORDED",0,2,"NOT_CONFIRMED",2)
    # Same checkpoint ID but valid different candidate, not merely a bad hash.
    alternative={**entry,"observed":"1.49","intents":[{**entry["intents"][0],"filled_qty":"1.5"}],
        "receipts":[{**entry["receipts"][0],"qty":"1.5"}]}
    conflict=recovery60_proposal(s1,"SIM-C01",alternative)
    add("Checkpoint identity reused with altered evidence",s2,conflict,"IDENTITY_CONFLICT",0,2,"IDENTITY_CONFLICT",2)
    stale=recovery60_proposal(s1,"SIM-C07",partial)
    add("Competing append made original revision stale",s2,stale,"STALE_HEAD",0,2,"NOT_CONFIRMED",2)
    add("Partial exit append after restarted entry",s2,p2,"RECORDED",1,3,"CONFIRMED_HEAD",3,"OWNED","0.99","0","EXIT_REVIEW")
    add("Final exit after separate partial exit",s3,p3,"RECORDED",1,4,"CONFIRMED_HEAD",4,"FLAT","0","0","WAIT_NO_POSITION")
    add("Later append before original readback",s1,p1,"RECORDED",1,3,"CONFIRMED_HISTORICAL",3,fault="advance",later=p2)
    add("Earlier checkpoint replay after later append",s3,p1,"ALREADY_RECORDED",0,3,"CONFIRMED_HISTORICAL",3)
    add("Manual buy into fictional owned inventory",s2,recovery60_proposal(s2,"SIM-C02",mixed),
        "RECORDED",1,3,"CONFIRMED_HEAD",3,"MIXED","1.99","0.5","BLOCK_UNASSIGNED")
    add("Uncertain manual reduction not appended",s2,recovery60_proposal(s2,"SIM-C02",by["Manual reduction with owned exposure"]),
        "EVIDENCE_BLOCKED",0,2,"INVALID_PROPOSAL",2)
    add("Missing terminal receipt not appended",s1,recovery60_proposal(s1,"SIM-C01",by["Missing terminal fill despite matching balance"]),
        "EVIDENCE_BLOCKED",0,1,"INVALID_PROPOSAL",1)
    add("Rewritten prior receipt rejected",s2,recovery60_proposal(s2,"SIM-C02",alternative),
        "EVIDENCE_PREFIX_CHANGED",0,2,"NOT_CONFIRMED",2)
    changed={**zero,"baseline":"0.5","observed":"0.5"}
    add("Opening balance cannot be reset",s2,recovery60_proposal(s2,"SIM-C02",changed),
        "SCOPE_OR_BASELINE_CHANGED",0,2,"NOT_CONFIRMED",2)
    add("Payload digest tampered before append",s1,{**p1,"digest":"f"*64},"INVALID_PROPOSAL_DIGEST",0,1,"INVALID_PROPOSAL",1)
    add("Readback history payload altered",s1,p1,"RECORDED",1,2,"INVALID_HISTORY",None,fault="corrupt")
    add("Readback records truncated with old header",s1,p1,"RECORDED",1,2,"INVALID_HISTORY",None,fault="truncate")
    add("Readback restored behind expected prior head",s2,p2,"RECORDED",1,3,"HISTORY_BEHIND",0,fault="restore_older")
    bad_store=recovery60_copy(s2);bad_store["head"]="e"*64
    add("Invalid prior header blocks append",bad_store,p2,"INVALID_HISTORY",0,2,"INVALID_HISTORY",None)
    return cases


def recovery60_run():
    rows=[]
    for name,fixture,expected in recovery60_cases():
        actual=recovery60_attempt(**fixture)
        rows.append(dict(name=name,fixture=fixture,expected=expected,actual=actual,passed=actual==expected))
    return rows


def show_ownership_recovery60():
    with st.expander("Step 60 · Ownership checkpoint recovery (SYNTHETIC ONLY)",expanded=True):
        st.caption("Invented append-only checkpoint history, simulated lost responses, compare-and-append revision checks and independent restart readback. "
            "No real database, broker account or order enters this rehearsal.")
        try:rows=recovery60_run()
        except (ValueError,TypeError,KeyError,DecimalException):
            st.error("Synthetic recovery invariant failed. No ownership or orders created.");return
        passed=sum(x["passed"] for x in rows)
        a,b,c=st.columns(3)
        card(a,"Recovery scenario checks",f"{passed} / {len(rows)}",GREEN if passed==len(rows) else RED,
             "Expected append, readback and quantity")
        card(b,"Current quantity withheld",str(sum(x["actual"]["state"] is None for x in rows)),GRAY,
             "No current head confirmation")
        card(c,"Actual strategy sell authority","DISABLED",RED,"No durable ownership or order permission")
        if passed==len(rows):st.success("All fictional restart, conflict and reconciliation scenarios match their specified outcomes.")
        else:st.error("One or more synthetic recovery checks failed.")
        analytics_table([{"Scenario":x["name"],"Append response":x["actual"]["ack"],
            "New checkpoints (fixture truth)":x["actual"]["new_records"],"Restart readback":x["actual"]["readback"],
            "Read revision":x["actual"]["read_revision"] if x["actual"]["read_revision"] is not None else "—",
            "Current fictional inventory":x["actual"]["state"] or "—",
            "Owned qty":x["actual"]["owned"] if x["actual"]["owned"] is not None else "—",
            "Test":"PASS" if x["passed"] else "FAIL"} for x in rows])
        names=[x["name"] for x in rows]
        chosen=st.selectbox("Inspect synthetic recovery scenario",names,key="recovery60_case")
        x=next((x for x in rows if x["name"]==chosen),rows[0]);f=x["fixture"];p=f["proposal"];r=x["actual"]
        analytics_table([{"Checkpoint":p["id"],"Expected prior revision":p["expected_revision"],
            "Simulated fault":f["fault"],"Fixture checkpoint count after scenario":r["fixture_records"],
            "Observed read revision":r["read_revision"] if r["read_revision"] is not None else "—",
            "Fictional exit review":r["exit_review"] or "WITHHELD"}])
        st.caption("Fixture truth is available only to these tests. In an actual interrupted operation, an acknowledgement or matching historical checkpoint "
            "alone cannot establish the current inventory. A missing response never causes an automatic retry.")
        st.info("This is an in-memory recovery contract, not a production database transaction, ownership ledger or order-submission path. "
            "Existing paper holdings remain unassigned; actual strategy execution is disabled.")


# Phase 11 Step 61 — permanent unassigned PAPER opening inventory, not lots.
BASELINE61_VERSION="STEP61_UNASSIGNED_BASELINE_V1"
BASELINE61_STATE="_alpaca_ownership_baseline61"
BASELINE61_CODES={"RECORDED","ALREADY_RECORDED","BLOCKED_CONTROLS","REHEARSAL_REQUIRED",
    "EXPIRED","STALE_EVIDENCE","POSITION_MISMATCH","BASELINE_CONFLICT"}


class Baseline61Blocked(ValueError):
    pass


def baseline61_positions_valid(rows):
    if not isinstance(rows,list) or len(rows)>50:raise Baseline61Blocked("Invalid baseline position bound")
    prev=None
    for row in rows:
        if not isinstance(row,dict) or set(row)!={"symbol","asset_class","qty"}:
            raise Baseline61Blocked("Invalid baseline position")
        sym,kind,q=row["symbol"],row["asset_class"],row["qty"]
        if (not isinstance(sym,str) or activity_symbol(sym)!=sym or kind not in ("crypto","us_equity")
            or (kind=="crypto")!=sym.endswith("/USD") or (prev is not None and prev>=sym)
            or not isinstance(q,str) or fill_audit_num(q,True)!=q):
            raise Baseline61Blocked("Invalid normalized position identity or quantity")
        prev=sym
    return rows


def baseline61_positions(positions):
    """Only positive observed quantities; no value, cash or ownership fields."""
    if not isinstance(positions,list) or len(positions)>50:raise Baseline61Blocked("Incomplete position list")
    rows=[]
    for p in positions:
        if not isinstance(p,dict) or p.get("side")!="long":raise Baseline61Blocked("Unverified long-only position")
        sym=activity_symbol(p.get("symbol"));kind=p.get("asset_class")
        if sym is None:raise Baseline61Blocked("Unrecognized held asset")
        rows.append(dict(symbol=sym,asset_class=kind,qty=fill_audit_num(p.get("qty"),True)))
    return baseline61_positions_valid(sorted(rows,key=lambda r:r["symbol"]))


def baseline61_manifest_valid(manifest):
    if not isinstance(manifest,dict) or set(manifest)!={"orders","fills","fees"}:
        raise Baseline61Blocked("Invalid evidence identity manifest")
    for key,max_n in (("orders",50),("fills",500),("fees",500)):
        rows=manifest[key]
        if (not isinstance(rows,list) or len(rows)>max_n or
            not all(isinstance(s,str) and (journal_uuid(s)==s if key=="orders" else valid_activity_token(s)) for s in rows)
            or rows!=sorted(set(rows))):raise Baseline61Blocked("Invalid immutable source identities")
    if set(manifest["fills"])&set(manifest["fees"]):raise Baseline61Blocked("Conflicting evidence identity")
    return manifest


def baseline61_manifest(audit):
    saved=audit["saved"];bundles=saved["bundles"];fees=saved["fees"]
    return baseline61_manifest_valid(dict(orders=sorted(bundles),
        fills=sorted(f["activity_id"] for b in bundles.values() for f in b["fills"]),fees=sorted(fees)))


def baseline61_counts(manifest):
    return {k:len(v) for k,v in manifest.items()}


def baseline61_revisions(values):
    return isinstance(values,(list,tuple)) and len(values)==3 and all(type(x) is int and 0<=x<=9223372036854775807 for x in values)


def baseline61_validate_db(raw,ref):
    if (not isinstance(ref,str) or not JOURNAL_REF.fullmatch(ref) or not isinstance(raw,dict)
        or set(raw)!={"account_ref","server_now","baseline"} or raw["account_ref"]!=ref):
        raise Baseline61Blocked("Invalid baseline account response")
    now=utc_stamp(raw["server_now"])
    if now is None:raise Baseline61Blocked("Invalid database read time")
    row=raw["baseline"]
    if row is None:return None
    if (not isinstance(row,dict) or set(row)!={"version","positions","evidence_manifest","control_revisions",
        "read_started","read_finished","recorded_at"} or row["version"]!=BASELINE61_VERSION
        or not baseline61_revisions(row["control_revisions"])):
        raise Baseline61Blocked("Unexpected baseline record structure")
    positions=baseline61_positions_valid(row["positions"]);manifest=baseline61_manifest_valid(row["evidence_manifest"])
    a,b,c=(utc_stamp(row[k]) for k in ("read_started","read_finished","recorded_at"))
    if (not all(isinstance(x,datetime) for x in (a,b,c)) or not a<=b<=c<=now
        or c-a>timedelta(minutes=5) or c-b>=timedelta(seconds=120)):
        raise Baseline61Blocked("Invalid baseline observation and capture timestamps")
    return dict(version=BASELINE61_VERSION,positions=positions,manifest=manifest,revisions=tuple(row["control_revisions"]),
        read_started=a,read_finished=b,recorded_at=c)


class OwnershipBaseline61DB:
    def __init__(self):
        from strategy_shadow_core import Ledger
        cfg=Ledger(journal_secret("SUPABASE_URL"),journal_secret("STRATEGY_SHADOW_SUPABASE_KEY") or journal_secret("SUPABASE_KEY"))
        self.base=cfg.base+"rpc/";self.headers=cfg.headers

    def _rpc(self,name,body):
        if name not in ("strategy_ownership_baseline_read","strategy_ownership_baseline_record"):
            raise ValueError("Unknown ownership baseline RPC")
        try:
            url=self.base+name
            req=Request(url,headers=self.headers,method="POST",data=json.dumps(body,allow_nan=False,separators=(",",":")).encode())
            with build_opener(NoRedirect()).open(req,timeout=15) as response:
                if response.geturl()!=url:raise ValueError("Unexpected baseline RPC response URL")
                raw=response.read(MAX_RESPONSE_BYTES+1)
            if len(raw)>MAX_RESPONSE_BYTES:raise ValueError("Oversized baseline response")
            value=json.loads(raw)
            if not isinstance(value,dict):raise ValueError("Invalid baseline RPC result")
            return value
        except Exception:raise RuntimeError("Baseline database result unavailable or unconfirmed. Refresh; no broker order sent.") from None

    def read(self,ref):
        if not isinstance(ref,str) or not JOURNAL_REF.fullmatch(ref):raise Baseline61Blocked("Invalid account scope")
        return baseline61_validate_db(self._rpc("strategy_ownership_baseline_read",{"p_account_ref":ref}),ref)

    def record(self,ref,current,started,finished):
        if not isinstance(ref,str) or not JOURNAL_REF.fullmatch(ref) or not baseline61_revisions(current["revisions"]):
            raise Baseline61Blocked("Invalid baseline capture identity")
        positions=baseline61_positions_valid(current["positions"]);manifest=baseline61_manifest_valid(current["manifest"])
        now=datetime.now(timezone.utc)
        if not risk_snapshot_fresh(started,finished,now) or now-finished>=timedelta(seconds=120):
            raise Baseline61Blocked("Baseline capture observation expired")
        c,g,s=current["revisions"]
        r=self._rpc("strategy_ownership_baseline_record",dict(p_account_ref=ref,p_positions=positions,p_manifest=manifest,
            p_control_revision=c,p_gateway_revision=g,p_supervised_revision=s,
            p_read_started=started.isoformat(),p_read_finished=finished.isoformat()))
        if set(r)!={"code"} or r["code"] not in BASELINE61_CODES:raise RuntimeError("Baseline capture response unconfirmed")
        return r["code"]


def baseline61_current(audit,account,ref,binding,started,finished,rehearsal_saved,flags_ok):
    """Project only Step22 reverified evidence; risk gates unchanged."""
    if (not isinstance(audit,dict) or audit.get("ref")!=ref or audit.get("binding")!=binding
        or not risk_snapshot_fresh(started,finished,finished)
        or not risk_snapshot_fresh(audit.get("started"),audit.get("finished"),finished)
        or audit["started"]<started):
        return None,"Account / fill-audit scope or observation freshness not verified."
    report=fill_audit_report(audit);counts,exact=ownership_actual_summary(audit,report)
    if not exact or not flags_ok:
        return None,"Exact saved Step 22 evidence or explicitly disabled execution flags not verified."
    revs=tuple(audit[k].get("revision") for k in ("parent","gateway","supervised"))
    if (not baseline61_revisions(revs) or not supervised_parents_ok(audit["parent"],audit["gateway"])
        or audit["supervised"].get("mode")!="STOPPED" or audit["supervised"].get("active")!=[]):
        return None,"Stopped and clear controls not verified."
    if not rehearsal_saved:return None,"Saved Step 23 synthetic rehearsal not verified."
    snapshot=dict(account=account,positions=audit["positions"],pending=audit["open_orders"],started=started,finished=finished)
    risk=portfolio_risk_review(snapshot,10,[],finished)
    if risk["metrics"] is None or not risk["checks"] or not all(ok for _,ok,_ in risk["checks"]):
        return None,"Current account risk and complete holdings checks not verified."
    try:
        positions=baseline61_positions(audit["positions"]);manifest=baseline61_manifest(audit)
        if counts!=baseline61_counts(manifest):raise Baseline61Blocked("Evidence count mismatch")
        # Recheck exact quantities against Step22 row identities, including the
        # existing quantity tolerance (observed quantity, not a reconstructed lot).
        owners={row["Asset"]:row for row in report["ownership"]}
        for row in positions:
            own=owners.get(row["symbol"],{})
            if (own.get("Quantity check")!="Matched" or own.get("Broker net qty")!=row["qty"]
                or own.get("Position owner")!="UNASSIGNED" or own.get("Strategy sell-eligible qty")!="0"):
                raise Baseline61Blocked("Unverified position reconciliation")
        # Client-only binding of immutable evidence contents between preview
        # and confirmation; never saved as a duplicate ledger.
        digest=hashlib.sha256(json.dumps({"bundles":audit["saved"]["bundles"],"fees":audit["saved"]["fees"]},
            sort_keys=True,separators=(",",":"),allow_nan=False).encode()).hexdigest()
    except (ValueError,TypeError,KeyError,DecimalException):
        return None,"Normalized inventory or immutable source identities invalid."
    return dict(positions=positions,manifest=manifest,revisions=revs,digest=digest),"Complete saved and current Step 22 evidence reverified."


def baseline61_load(credentials,db=None):
    """Explicit read only: independent baseline + fresh same-account Step22 audit."""
    if not journal_access(credentials):raise Baseline61Blocked("Unlock the desk first.")
    started=datetime.now(timezone.utc);binding=account_binding(credentials);flags_start=fill_audit_flags_off()
    ref=read_paper("journal_identity",*credentials)
    if not isinstance(ref,str) or not JOURNAL_REF.fullmatch(ref):raise Baseline61Blocked("Invalid account scope")
    db=db if db is not None else OwnershipBaseline61DB()
    saved=db.read(ref);current=None;reason="Current account evidence could not be reverified."
    try:
        audit=fill_audit_load(credentials)
        account=read_paper("account",*credentials)
        rehearsal_saved=OwnershipRehearsalDB().read(ref) is not None
    except Exception:
        audit=None;account=None;rehearsal_saved=False
    if read_paper("journal_identity",*credentials)!=ref or not journal_access(credentials) or account_binding(credentials)!=binding:
        raise Baseline61Blocked("Account identity or access changed")
    finished=datetime.now(timezone.utc)
    if not risk_snapshot_fresh(started,finished,finished):raise Baseline61Blocked("Baseline review expired")
    if audit is not None:
        if audit.get("ref")!=ref or audit.get("binding")!=binding:raise Baseline61Blocked("Fill-audit account scope changed")
        flags_ok=flags_start and fill_audit_flags_off()
        try:current,reason=baseline61_current(audit,account,ref,binding,started,finished,rehearsal_saved,flags_ok)
        except (ValueError,TypeError,KeyError,DecimalException):current=None
    return dict(ref=ref,binding=binding,started=started,finished=finished,saved=saved,
        current=current,reason=reason,ready=current is not None and saved is None,bridge62=bridge62_build(saved,current,audit))


def baseline61_same(saved,current):
    return saved is not None and current is not None and saved["positions"]==current["positions"] and saved["manifest"]==current["manifest"]


def baseline61_confirm(preview,credentials,confirmed,db=None):
    """One explicit capture only, then independent readback. Never auto-retry."""
    now=datetime.now(timezone.utc)
    if (confirmed is not True or not isinstance(preview,dict) or preview.get("binding")!=account_binding(credentials)
        or preview.get("ready") is not True or preview.get("saved") is not None or preview.get("current") is None
        or not journal_access(credentials) or not fill_audit_flags_off()
        or not risk_snapshot_fresh(preview.get("started"),preview.get("finished"),now)):
        raise Baseline61Blocked("Load and explicitly confirm a fresh eligible unassigned baseline.")
    db=db if db is not None else OwnershipBaseline61DB()
    fresh=baseline61_load(credentials,db)
    if (fresh["ref"]!=preview["ref"] or fresh["binding"]!=preview["binding"] or fresh["current"]!=preview["current"]
        or not journal_access(credentials) or not fill_audit_flags_off()):
        raise Baseline61Blocked("Inventory, evidence, controls or access changed. Reload; no capture.")
    now=datetime.now(timezone.utc)
    if not risk_snapshot_fresh(fresh["started"],fresh["finished"],now) or now-fresh["finished"]>=timedelta(seconds=120):
        raise Baseline61Blocked("Confirmation observations expired; no capture.")
    if fresh["saved"] is not None:
        if not baseline61_same(fresh["saved"],fresh["current"]):raise Baseline61Blocked("A different immutable baseline already exists.")
        code="ALREADY_RECORDED"
    else:
        code=db.record(fresh["ref"],fresh["current"],fresh["started"],fresh["finished"])
        if code not in ("RECORDED","ALREADY_RECORDED"):
            raise Baseline61Blocked("Database blocked baseline capture: "+code+". Reload.")
    # Re-read the exact record even if the adapter acknowledged the insert.
    saved=db.read(fresh["ref"])
    if (not baseline61_same(saved,fresh["current"]) or read_paper("journal_identity",*credentials)!=fresh["ref"]
        or not journal_access(credentials) or account_binding(credentials)!=fresh["binding"]):
        raise RuntimeError("Baseline capture not independently verified. Reload; no automatic retry.")
    if code=="RECORDED" and (saved["read_started"]!=fresh["started"] or saved["read_finished"]!=fresh["finished"]
        or saved["revisions"]!=fresh["current"]["revisions"]):
        raise RuntimeError("Baseline readback observation mismatch. Reload; no automatic retry.")
    return {**fresh,"saved":saved,"ready":False,"capture_code":code,
        "bridge62":bridge62_empty("REFRESH REQUIRED","Refresh Step 61 to reconcile newly recorded opening evidence.")}


def baseline61_compare(saved,current):
    """A historical opening observation is never a current ownership ledger."""
    if saved is None:return "NOT RECORDED"
    if current is None:return "CURRENT UNAVAILABLE"
    if baseline61_same(saved,current):return "UNCHANGED EVIDENCE"
    return "CHANGED SINCE BASELINE"


def show_ownership_baseline61(credentials):
    with st.expander("Step 61 · Immutable unassigned paper inventory baseline (NO ORDERS)",expanded=True):
        st.caption("One explicitly confirmed opening observation per paper account. Records observed quantities and exact saved Step 22 source identities only. "
            "No strategy lots, P/L, cash or actual sell authority. Does not replace or reset an existing baseline.")
        if st.button("Load / refresh baseline review",key="baseline61_load",use_container_width=True):
            st.session_state.pop(BASELINE61_STATE,None)
            try:
                with st.spinner("Reading baseline and reverifying current paper inventory and saved fills…"):
                    st.session_state[BASELINE61_STATE]=baseline61_load(credentials)
            except Exception:st.error("Baseline review unavailable. Verify Step 61 SQL and existing database / paper access. No writes attempted.")
        h=st.session_state.get(BASELINE61_STATE);now=datetime.now(timezone.utc)
        if (not isinstance(h,dict) or h.get("binding")!=account_binding(credentials) or not journal_access(credentials)
            or not risk_snapshot_fresh(h.get("started"),h.get("finished"),now)):
            st.session_state.pop(BASELINE61_STATE,None);st.info("Load the baseline review. Nothing is written on refresh.");return
        saved=h["saved"];current=h["current"] if fill_audit_flags_off() else None
        status=baseline61_compare(saved,current)
        a,b,c=st.columns(3)
        card(a,"Permanent opening baseline","RECORDED" if saved is not None else "NOT RECORDED",
            GREEN if saved is not None else AMBER,
            f"{len(saved['positions'])} unassigned opening holdings" if saved is not None else "Manual confirmation required")
        review_status=("READY TO RECORD" if current is not None and h["ready"] else "NOT VERIFIED") if saved is None else status
        card(b,"Current comparison",review_status,
            GREEN if review_status in ("UNCHANGED EVIDENCE","READY TO RECORD") else AMBER,
            "Complete reconciliation required; no automatic capture" if saved is None else "Historical opening observation vs current verified evidence")
        card(c,"Actual strategy sell authority","DISABLED",RED,"No strategy-owned quantities")
        if h.get("capture_code") in ("RECORDED","ALREADY_RECORDED"):
            st.success("Opening baseline independently read back; all recorded holdings remain unassigned.")
        if saved is not None:
            st.caption(f"Original observation {history27_display_time(saved['read_started'],True)} – "
                f"{history27_display_time(saved['read_finished'],True)} · recorded {history27_display_time(saved['recorded_at'],True)}.")
        st.caption(f"Latest read {history27_display_time(h['started'],True)} – {history27_display_time(h['finished'],True)} · five-minute expiry.")
        if current is None:st.warning("Current evidence not verified. "+(h["reason"] if fill_audit_flags_off() else "Execution flags must both be OFF."))
        # Compare by exact symbol, never net verified ownership. Missing current
        # evidence is unavailable, while a verified empty list is a true zero.
        left={p["symbol"]:p for p in saved["positions"]} if saved is not None else {}
        right={p["symbol"]:p for p in current["positions"]} if current is not None else {}
        assets=sorted(set(left)|set(right))
        if assets:
            analytics_table([{"Asset":sym,"Opening unassigned qty":left.get(sym,{}).get("qty","0") if saved is not None else "—",
                "Current unassigned qty":right.get(sym,{}).get("qty","0") if current is not None else "—",
                "Actual strategy sell authority":"DISABLED"} for sym in assets])
        elif current is not None and not right:
            st.info("No open holdings in the verified current paper inventory.")
        if saved is not None or current is not None:
            analytics_table([{"Source":label,"Opening source IDs":len(saved["manifest"][k]) if saved is not None else "—",
                "Current source IDs":len(current["manifest"][k]) if current is not None else "—"}
                for k,label in (("orders","Terminal orders"),("fills","Individual fills"),("fees","Posted fees"))])
        if status=="CHANGED SINCE BASELINE":
            st.warning("Inventory or immutable source identities differ from the original observation. Original baseline retained; no allocations inferred.")
        if saved is None and current is not None and h["ready"]:
            st.warning("This is one permanent account-scoped observation. DEV and PROD may share the same database and paper account.")
            suffix=hashlib.sha256((h["ref"]+h["finished"].isoformat()+current["digest"]).encode()).hexdigest()
            yes=st.checkbox("I confirm recording this exact opening inventory as UNASSIGNED, not strategy-owned.",key="baseline61_confirm_"+suffix)
            if st.button("Record confirmed unassigned baseline (no orders)",key="baseline61_record",use_container_width=True,disabled=not yes):
                try:
                    with st.spinner("Rechecking exact evidence, controls and permanent baseline readback…"):
                        st.session_state[BASELINE61_STATE]=baseline61_confirm(h,credentials,yes)
                except Baseline61Blocked as exc:
                    st.session_state.pop(BASELINE61_STATE,None);st.warning(str(exc));return
                except Exception:
                    st.session_state.pop(BASELINE61_STATE,None);st.error("Baseline outcome unconfirmed. Use Load / refresh to check existing record; do not assume success or retry blindly.");return
                else:st.rerun()
        st.info("The opening baseline never grants actual ownership or permission to buy or sell. "
            "All current paper holdings are unassigned in this version. There is no scheduler capture or replacement path.")
        st.caption("Non-atomic broker reads and existing Step 22 quantity reconciliation tolerance (0.000000001 units). "
            "Database transaction rechecks stopped controls and saved source identities/quantities, not external broker state.")


# Phase 11 Step 62 — read-only unassigned quantity bridge from Step61.
# Uses the same freshly reverified Step22 evidence already loaded by Step61.
# No new database table, order path, ownership attribution, or read requests.
def bridge62_empty(status,reason):
    return dict(status=status,reason=reason,counts=None,rows=[],orders=[],fills=[],fees=[],
        early_fills=None,coarse_fees=None)


def bridge62_build(saved,current,audit):
    """Partition immutable identity sets, then independently bridge quantities.

    A new identity means present now but absent in the saved baseline manifest;
    it is NOT proof of a later execution time. All inventory remains unassigned.
    """
    def blocked(reason):return bridge62_empty("BLOCKED",reason)
    if saved is None:return bridge62_empty("BASELINE REQUIRED","Record the permanent Step 61 baseline first.")
    if current is None or audit is None:
        return bridge62_empty("CURRENT UNAVAILABLE","Complete same-account Step 22 evidence is not verified.")
    try:
        old=baseline61_manifest_valid(saved["manifest"]);new=baseline61_manifest_valid(current["manifest"])
        baseline61_positions_valid(saved["positions"]);baseline61_positions_valid(current["positions"])
        if saved["version"]!=BASELINE61_VERSION:return blocked("Unexpected baseline version.")
        cutoff=saved["read_finished"];captured=saved["recorded_at"]
        if (not isinstance(cutoff,datetime) or cutoff.tzinfo is None or not isinstance(captured,datetime)
            or captured.tzinfo is None or cutoff>captured or captured>audit["finished"]):
            return blocked("Invalid baseline / current observation chronology.")
        if any(not set(old[k])<=set(new[k]) for k in old):
            return blocked("At least one original immutable order, fill or fee ID is missing. No delta inferred.")
        old_ids={k:set(v) for k,v in old.items()}
        delta={k:set(new[k])-old_ids[k] for k in old}
        # The caller has already revalidated the complete audit and current
        # risk/control context. Also bind this projection to its exact identities.
        evidence=audit["saved"];bundles=evidence["bundles"];fees=evidence["fees"]
        if (baseline61_manifest(audit)!=new or baseline61_positions(audit["positions"])!=current["positions"]
            or audit["bundles"]!=bundles or audit["fee_rows"]!=fees):
            return blocked("The reverified current inventory or source identity projection differs.")
        digest=hashlib.sha256(json.dumps({"bundles":bundles,"fees":fees},
            sort_keys=True,separators=(",",":"),allow_nan=False).encode()).hexdigest()
        if digest!=current["digest"]:return blocked("Current immutable evidence contents differ from the verified snapshot.")
        old_fills=[];new_fills=[];new_orders=[]
        for oid,b in sorted(bundles.items()):
            order=b["order"];fills=b["fills"]
            if (order["order_id"]!=oid or order["provenance"] not in ("MANUAL_STEP8","SUPERVISED_TEST")
                or fill_audit_bundle(order,fills)!=b):
                return blocked("Terminal order or execution evidence is inconsistent.")
            # Step22 saved order capture timestamps and Step61 recorded_at
            # originate from the database, not from client-side observation time.
            order_capture=utc_stamp(evidence["captured"].get(oid))
            if order_capture is None:return blocked("Terminal order capture timestamp unavailable.")
            prior=oid in old_ids["orders"]
            if (prior and order_capture>captured) or (not prior and order_capture<=captured):
                return blocked("Terminal order capture boundary conflicts with the original manifest.")
            if not prior:new_orders.append(dict(id=oid,asset=order["symbol"],side=order["side"],
                status=order["status"],filled=order["filled_qty"],source=order["provenance"],captured=order_capture))
            # An immutable terminal order must retain its entire fill bundle.
            # Splitting an original order across baseline/new fill sets is never allowed.
            for f in fills:
                if (f["activity_id"] in old_ids["fills"])!=prior or f["order_id"]!=oid:
                    return blocked("An immutable terminal order's fill identities cross the baseline boundary.")
                stamp=utc_stamp(f["transaction_utc"])
                if stamp is None or (prior and stamp>cutoff):
                    return blocked("Original execution timestamp conflicts with the saved opening observation.")
                row=dict(id=f["activity_id"],order=oid,asset=f["symbol"],side=f["side"],
                    qty=Decimal(f["qty"]),stamp=stamp,source=order["provenance"])
                (old_fills if prior else new_fills).append(row)
        if {x["id"] for x in old_fills}!=old_ids["fills"] or {x["id"] for x in new_fills}!=delta["fills"]:
            return blocked("Complete execution partitions do not match source identities.")
        old_fees=[];new_fees=[];coarse=0
        for fid,f in sorted(fees.items()):
            if f["activity_id"]!=fid or f["status"]!="executed":
                return blocked("Posted fee identity or status is inconsistent.")
            # Use exactly the existing Step22 quantity adjustment convention.
            # USD-only commissions/fees affect no position quantity.
            _,adj=fee_activity_rows([f]);day=date.fromisoformat(f["date"])
            if fid in old_ids["fees"]:
                if day>cutoff.astimezone(timezone.utc).date():
                    return blocked("Original fee date conflicts with the saved opening observation.")
                old_fees.append(adj)
            else:
                if day<=cutoff.astimezone(timezone.utc).date():coarse+=1
                new_fees.append(dict(id=fid,asset=f.get("symbol") or "—",kind=f["activity_type"],
                    date=day.isoformat(),adjustment=adj))
        if {x["id"] for x in new_fees}!=delta["fees"]:
            return blocked("Complete fee partition does not match source identities.")
        with localcontext() as ctx:
            ctx.prec=60;z=Decimal(0);tol=QTY_TOLERANCE
            def totals(fills,fee_adj):
                by={}
                for f in fills:
                    v=by.setdefault(f["asset"],dict(buy=z,sell=z,fee=z))
                    v[f["side"]]+=f["qty"]
                for d in fee_adj:
                    for asset,quantity in d.items():
                        v=by.setdefault(asset,dict(buy=z,sell=z,fee=z));v["fee"]+=quantity
                return by
            past=totals(old_fills,old_fees);recent=totals(new_fills,[f["adjustment"] for f in new_fees])
            opening={p["symbol"]:Decimal(p["qty"]) for p in saved["positions"]}
            observed={p["symbol"]:Decimal(p["qty"]) for p in current["positions"]}
            empty=dict(buy=z,sell=z,fee=z);rows=[]
            assets=sorted(set(past)|set(recent)|set(opening)|set(observed))
            for asset in assets:
                a=past.get(asset,empty);b=recent.get(asset,empty)
                start=opening.get(asset,z);end=observed.get(asset,z)
                past_net=a["buy"]-a["sell"]+a["fee"]
                change=b["buy"]-b["sell"]+b["fee"]
                expected=start+change;gap=end-expected
                # Validate original and current evidence independently with
                # Step22's existing tolerance. Bridge residual can be the
                # difference of those two bounded observation residuals.
                if abs(start-past_net)>tol or abs(end-(past_net+change))>tol or abs(gap)>2*tol:
                    return blocked("Opening or current quantity fails the immutable evidence reconciliation.")
                rows.append(dict(asset=asset,opening=start,buy=b["buy"],sell=b["sell"],fee=b["fee"],
                    net=change,expected=expected,observed=end,residual=gap,
                    opening_residual=start-past_net,current_residual=end-(past_net+change)))
        early=sum(f["stamp"]<=cutoff for f in new_fills)
        counts={k:dict(opening=len(old[k]),current=len(new[k]),new=len(delta[k])) for k in old}
        status=("TIMING REVIEW" if early else "UNCHANGED" if baseline61_same(saved,current) else "RECONCILED")
        reason=("Newly present fills include execution timestamps at or before the original observation; quantities reconcile, but later execution is not established."
            if early else "Original IDs retained and opening/current quantities reconcile to the exact saved evidence.")
        # Only the compact projection is kept in Streamlit session state.
        # The bounded full source evidence is not retained again or saved.
        return dict(status=status,reason=reason,counts=counts,rows=rows,
            orders=sorted(new_orders,key=lambda x:(x["captured"],x["id"]),reverse=True)[:60],
            fills=sorted(new_fills,key=lambda x:(x["stamp"],x["id"]),reverse=True)[:60],
            fees=sorted(new_fees,key=lambda x:(x["date"],x["id"]),reverse=True)[:60],
            early_fills=early,coarse_fees=coarse)
    except (ValueError,TypeError,KeyError,AttributeError,DecimalException):
        return blocked("Baseline / current evidence could not be independently partitioned or reconciled.")


def show_ownership_bridge62(credentials):
    with st.expander("Step 62 · Opening-to-current unassigned inventory reconciliation (READ ONLY)",expanded=True):
        st.caption("Uses the same Step 61 baseline review. Newly present immutable source IDs are reconciled to observed paper inventory; "
            "no ownership, order route, database write or scheduler action.")
        h=st.session_state.get(BASELINE61_STATE);now=datetime.now(timezone.utc)
        if (not isinstance(h,dict) or h.get("binding")!=account_binding(credentials) or not journal_access(credentials)
            or not risk_snapshot_fresh(h.get("started"),h.get("finished"),now)):
            st.info("Load / refresh the Step 61 baseline review to inspect this read-only bridge.");return
        r=h.get("bridge62") if fill_audit_flags_off() else None
        if r is None:
            st.info("Refresh Step 61 with both execution flags OFF. No quantities inferred.");return
        status=r["status"];verified=r["counts"] is not None
        a,b,c=st.columns(3)
        card(a,"Opening inventory bridge",status,GREEN if status in ("UNCHANGED","RECONCILED") else RED if status=="BLOCKED" else AMBER,
            "Exact original source IDs retained" if verified else "No reconciled delta inferred")
        card(b,"New immutable source IDs",str(sum(x["new"] for x in r["counts"].values())) if verified else "—",
            BLUE if verified else GRAY,"Orders, fills and posted fees; not distinct trades")
        card(c,"Actual strategy sell authority","DISABLED",RED,"All broker holdings remain unassigned")
        if status=="TIMING REVIEW":st.warning(r["reason"])
        elif not verified:st.info(r["reason"]);return
        st.caption(f"Original baseline recorded {history27_display_time(h['saved']['recorded_at'],True)} · "
            f"Latest independent read {history27_display_time(h['started'],True)} – {history27_display_time(h['finished'],True)}. "
            "Separate non-atomic reads; five-minute expiry.")
        analytics_table([{"Source":label,**{k.capitalize():v for k,v in r["counts"][key].items()}}
            for key,label in (("orders","Terminal orders"),("fills","Individual fills"),("fees","Posted fees"))])
        if r["rows"]:
            analytics_table([{"Asset":x["asset"],"Opening unassigned qty":x["opening"],"New buy qty":x["buy"],
                "New sell qty":x["sell"],"New signed coin fee qty":x["fee"],"Net qty change":x["net"],
                "Expected from opening":x["expected"],"Observed current qty":x["observed"],"Residual":x["residual"]}
                for x in r["rows"]])
        else:st.info("Verified empty opening and current quantity evidence.")
        if not any(x["new"] for x in r["counts"].values()):
            st.success("No new source identity since the opening baseline. Original observed inventory is retained within the existing reconciliation tolerance.")
        else:
            st.markdown("**Newly present source evidence · latest 60 per type**")
            if r["orders"]:
                analytics_table([{"Terminal order ID":x["id"],"Asset":x["asset"],"Side":x["side"],
                    "Source":x["source"],"Status":x["status"],"Filled qty":x["filled"],
                    "Audit capture (LA)":history27_display_time(x["captured"],True)} for x in r["orders"]])
            if r["fills"]:
                analytics_table([{"Fill ID":x["id"],"Terminal order ID":x["order"],"Asset":x["asset"],"Side":x["side"],
                    "Qty":x["qty"],"Execution activity (LA)":history27_display_time(x["stamp"],True),
                    "Source":x["source"]} for x in r["fills"]])
            if r["fees"]:
                analytics_table([{"Fee ID":x["id"],"Asset":x["asset"],"Activity":x["kind"],"Posted date":x["date"],
                    "Signed quantity adjustment":dec_text(sum(x["adjustment"].values(),Decimal(0)))} for x in r["fees"]])
            if r["coarse_fees"]:
                st.caption(f"{r['coarse_fees']} newly present posted fee ID(s) have dates on or before the original observation's UTC date. Date-only fee evidence cannot establish execution/capture chronology.")
        st.caption("Opening and current balances independently satisfy the existing Step 22 tolerance of 0.000000001 units. "
            "Bridge residual is the difference between those two residuals (at most 0.000000002 units); not a new risk limit. "
            "Newly present source identities are not proof of later execution, actual strategy ownership or trading permission.")


# Phase 11 Step 63 — invented intent identity / current ownership head contract.
# No adapter, real account identifier, order payload, reservation write or dispatch.
ISOLATION63_VERSION="STEP63_SYNTHETIC_INTENT_ISOLATION_V1"


def isolation63_request(account,sleeve,asset,action,target,review_id,head,intent_id):
    payload=dict(version=ISOLATION63_VERSION,account=account,sleeve=sleeve,asset=asset,
        action=action,target=target,review_id=review_id,head=head,id=intent_id)
    return {**payload,"digest":recovery60_digest(payload)}


def isolation63_request_valid(req):
    if not isinstance(req,dict) or set(req)!={"version","account","sleeve","asset","action","target","review_id","head","id","digest"}:
        return False
    if req["version"]!=ISOLATION63_VERSION or req["sleeve"] not in ("Macro BTC","Swing") or req["asset"] not in PREVIEW_ASSETS or req["action"] not in ("ENTRY","EXIT"):
        return False
    for key,pattern in (("account",r"SIM-A[0-9]{2}"),("target",r"SIM-T[0-9]{2}"),("review_id",r"SIM-R[0-9]{2}"),
                        ("id",r"SIM-O[0-9]{2}"),("head",r"[0-9a-f]{64}"),("digest",r"[0-9a-f]{64}")):
        if not isinstance(req[key],str) or not re.fullmatch(pattern,req[key]):return False
    return recovery60_digest({k:v for k,v in req.items() if k!="digest"})==req["digest"]


def isolation63_scope(sleeve,asset):
    return (sleeve=="Macro BTC" and asset=="BTC/USD") or (sleeve=="Swing" and asset in CONTROL_SWING)


def isolation63_review(fixture):
    """Pure, non-executable review of an invented request against independent fixtures.

    A successful check does not create an intent, reserve a quantity, or make
    an order. The synthetic history is a supplied complete-read assertion;
    it is not a real reservation store or evidence of broker resolution.
    """
    def result(code,decision=None,owned=None,head=None):
        return dict(result=code,decision=decision,owned=owned,head=head,
            new_intents=0,actual_authority="DISABLED")
    try:
        if not isinstance(fixture,dict) or set(fixture)!={"account","request","review","history","history_complete","checkpoint","checkpoint_account","readback"}:
            return result("INVALID_FIXTURE")
        req=fixture["request"];account=fixture["account"];v=fixture["review"]
        if not isolation63_request_valid(req):return result("INVALID_INTENT_IDENTITY")
        if not isinstance(account,str) or not re.fullmatch(r"SIM-A[0-9]{2}",account) or req["account"]!=account:
            return result("ACCOUNT_MISMATCH")
        if not isolation63_scope(req["sleeve"],req["asset"]):return result("SCOPE_MISMATCH")
        history=fixture["history"]
        if fixture["history_complete"] is not True or history is None:return result("HISTORY_UNAVAILABLE")
        if not isinstance(history,list) or len(history)>60:return result("INVALID_HISTORY")
        ids=set();targets=set();reviews=set()
        def target_key(x):return (x["sleeve"],x["asset"],x["target"])
        # Verify the complete invented account history before deduplication.
        for row in history:
            if not isinstance(row,dict) or set(row)!={"request","resolution"} or row["resolution"] not in ("UNRESOLVED","RESOLVED"):
                return result("INVALID_HISTORY")
            prior=row["request"]
            if (not isolation63_request_valid(prior) or prior["account"]!=account or not isolation63_scope(prior["sleeve"],prior["asset"])
                or prior["id"] in ids or target_key(prior) in targets or prior["review_id"] in reviews):
                return result("INVALID_HISTORY")
            ids.add(prior["id"]);targets.add(target_key(prior));reviews.add(prior["review_id"])
        for row in history:
            prior=row["request"]
            if prior["id"]==req["id"]:
                return result("ALREADY_RECORDED" if prior==req else "INTENT_ID_CONFLICT")
        if req["review_id"] in reviews:return result("REVIEW_ALREADY_USED")
        if target_key(req) in targets:return result("TARGET_ALREADY_USED")
        # Unresolved intent at this account+asset blocks even a different
        # target or opposite action; other symbols do not lend ownership.
        if any(row["resolution"]=="UNRESOLVED" and row["request"]["asset"]==req["asset"] for row in history):
            return result("UNRESOLVED_SAME_ASSET")
        if not isinstance(v,dict) or set(v)!={"account","sleeve","asset","action","target","review_id","signal","target_current",
             "context","risk","selected","enabled","sources"}:
            return result("REVIEW_UNAVAILABLE")
        if any(v[k]!=req[k] for k in ("account","sleeve","asset","action","target","review_id")) or v["signal"]!=req["action"]:
            return result("REVIEW_BINDING_MISMATCH")
        if not all(type(v[k]) is bool for k in ("target_current","context","risk","selected","enabled","sources")):
            return result("REVIEW_UNAVAILABLE")
        if not v["target_current"]:return result("STALE_TARGET")
        if fixture["checkpoint_account"]!=account:return result("CHECKPOINT_ACCOUNT_MISMATCH")
        store=fixture["checkpoint"];proof=fixture["readback"]
        if store is None or proof is None:return result("CHECKPOINT_UNAVAILABLE")
        # Never trust a client-supplied state or quantity. Re-run the full
        # Step60 history validation and exact readback against the supplied
        # checkpoint identity; historical confirmations withhold quantity.
        rb=recovery60_readback(store,proof)
        if rb["readback"]!="CONFIRMED_HEAD":return result("CHECKPOINT_"+rb["readback"])
        if req["head"]!=store["head"]:return result("STALE_OWNERSHIP_HEAD")
        owned_case=store["records"][-1]["case"]
        if owned_case["sleeve"]!=req["sleeve"] or owned_case["asset"]!=req["asset"]:
            return result("CHECKPOINT_SCOPE_MISMATCH")
        d,_=strategy_decision_review(req["sleeve"],req["asset"],req["action"],rb["state"],
            v["context"],v["risk"],v["selected"],v["enabled"],v["sources"])
        if d not in ("ENTRY_REVIEW","EXIT_REVIEW"):return result(d,d)
        return result("SYNTHETIC_"+d, d,rb["owned"],store["revision"])
    except (ValueError,TypeError,KeyError,AttributeError,DecimalException):
        return result("INVALID_FIXTURE")


def isolation63_cases():
    """Independent expected outcomes; all account IDs, targets and receipts invented."""
    cases=[]
    by={n:c for n,c,_ in boundary59_cases()}
    def chain(*names):
        store=recovery60_empty()
        for n,name in enumerate(names):
            p=recovery60_proposal(store,f"SIM-C{n:02}",by[name])
            code,store=recovery60_append(store,p)
            if code!="RECORDED":raise ValueError("Invalid synthetic fixture chain")
        return store,p
    empty,p0=chain("Verified empty inventory")
    owned,p1=chain("Verified empty inventory","Matched entry less coin fee")
    mixed,pm=chain("Verified empty inventory","Matched entry less coin fee","Manual buy into owned symbol")
    btc,pb=chain("Existing BTC stays unassigned")
    mk=isolation63_request
    def fixture(store,proof,action="ENTRY",asset="ETH/USD",sleeve="Swing",**kwargs):
        req=mk("SIM-A01",sleeve,asset,action,"SIM-T02","SIM-R02",store["head"],"SIM-O02")
        v={k:req[k] for k in ("account","sleeve","asset","action","target","review_id")}
        v.update(signal=action,target_current=True,context=True,risk=True,selected=True,enabled=True,sources=True)
        return dict(account="SIM-A01",request=req,review=v,history=[],history_complete=True,checkpoint=store,
            checkpoint_account="SIM-A01",readback=proof,**kwargs)
    def alter(f,**updates):
        req={**f["request"],**updates};req.pop("digest")
        return {**f,"request":{**req,"digest":recovery60_digest(req)}}
    def change_review(f,**updates):return {**f,"review":{**f["review"],**updates}}
    def history(f,prior,resolution="RESOLVED"):return {**f,"history":[dict(request=prior,resolution=resolution)]}
    def add(name,f,code,decision=None,owned_qty=None,revision=None):
        expected=dict(result=code,decision=decision,owned=owned_qty,head=revision,new_intents=0,actual_authority="DISABLED")
        cases.append((name,f,expected))
    entry=fixture(empty,p0);exit=fixture(owned,p1,"EXIT")
    add("Verified flat Swing entry review",entry,"SYNTHETIC_ENTRY_REVIEW","ENTRY_REVIEW","0",1)
    add("Verified fictional owned exit review",exit,"SYNTHETIC_EXIT_REVIEW","EXIT_REVIEW","1.99",2)
    add("Existing opening BTC cannot become strategy inventory",fixture(btc,pb,"EXIT","BTC/USD","Macro BTC"),"BLOCK_UNASSIGNED","BLOCK_UNASSIGNED")
    add("Existing opening BTC also blocks new entry",fixture(btc,pb,"ENTRY","BTC/USD","Macro BTC"),"BLOCK_UNASSIGNED","BLOCK_UNASSIGNED")
    add("Mixed manual and fictional owned inventory",fixture(mixed,pm,"EXIT"),"BLOCK_UNASSIGNED","BLOCK_UNASSIGNED")
    add("Flat exit cannot create a short",fixture(empty,p0,"EXIT"),"WAIT_NO_POSITION","WAIT_NO_POSITION")
    add("Owned entry cannot add another lot",fixture(owned,p1),"HOLD_NO_ADD","HOLD_NO_ADD")
    add("Other account request",alter(entry,account="SIM-A02"),"ACCOUNT_MISMATCH")
    add("Swing request for Macro BTC",alter(entry,asset="BTC/USD"),"SCOPE_MISMATCH")
    add("Macro request for Swing ETH",alter(entry,sleeve="Macro BTC"),"SCOPE_MISMATCH")
    add("Review account differs",change_review(entry,account="SIM-A02"),"REVIEW_BINDING_MISMATCH")
    add("Review target differs",change_review(entry,target="SIM-T03"),"REVIEW_BINDING_MISMATCH")
    add("Review side differs",change_review(entry,signal="EXIT"),"REVIEW_BINDING_MISMATCH")
    add("Review asset differs",change_review(entry,asset="SOL/USD"),"REVIEW_BINDING_MISMATCH")
    add("Prior original target expired",change_review(entry,target_current=False),"STALE_TARGET")
    add("Missing review evidence",{**entry,"review":None},"REVIEW_UNAVAILABLE")
    add("Incomplete intent history",{**entry,"history_complete":False},"HISTORY_UNAVAILABLE")
    add("Checkpoint read unavailable",{**exit,"checkpoint":None},"CHECKPOINT_UNAVAILABLE")
    add("Exact checkpoint readback absent",{**exit,"readback":None},"CHECKPOINT_UNAVAILABLE")
    add("Empty checkpoint history cannot establish flat",{**entry,"checkpoint":recovery60_empty()},"CHECKPOINT_NOT_CONFIRMED")
    add("Checkpoint belongs to another account",{**exit,"checkpoint_account":"SIM-A02"},"CHECKPOINT_ACCOUNT_MISMATCH")
    add("Checkpoint belongs to a different asset",{**exit,"checkpoint":btc,"readback":pb,
        "request":alter(exit,head=btc["head"])["request"]},"CHECKPOINT_SCOPE_MISMATCH")
    add("Historical ownership readback is not current",{**exit,"readback":p0},"CHECKPOINT_CONFIRMED_HISTORICAL")
    add("Prior ownership head in current request",alter(exit,head=empty["head"]),"STALE_OWNERSHIP_HEAD")
    corrupt=recovery60_copy(owned);corrupt["head"]="f"*64
    add("Corrupt immutable checkpoint chain",{**exit,"checkpoint":corrupt},"CHECKPOINT_INVALID_HISTORY")
    add("Altered request digest",{**entry,"request":{**entry["request"],"digest":"f"*64}},"INVALID_INTENT_IDENTITY")
    add("Exact request repeated after resolution",history(entry,entry["request"]),"ALREADY_RECORDED")
    add("Exact request repeated while unresolved",history(entry,entry["request"],"UNRESOLVED"),"ALREADY_RECORDED")
    prior=mk("SIM-A01","Swing","ETH/USD","EXIT","SIM-T01","SIM-R01",owned["head"],"SIM-O02")
    add("Same intent ID with altered binding",history(entry,prior),"INTENT_ID_CONFLICT")
    prior=mk("SIM-A01","Swing","ETH/USD","EXIT","SIM-T01","SIM-R02",owned["head"],"SIM-O01")
    add("Same original review under different intent",history(entry,prior),"REVIEW_ALREADY_USED")
    prior=mk("SIM-A01","Swing","ETH/USD","EXIT","SIM-T02","SIM-R01",owned["head"],"SIM-O01")
    add("Same original target under different intent",history(entry,prior),"TARGET_ALREADY_USED")
    prior=mk("SIM-A01","Swing","ETH/USD","ENTRY","SIM-T01","SIM-R01",empty["head"],"SIM-O01")
    add("Unresolved same-asset intent blocks opposite action",history(exit,prior,"UNRESOLVED"),"UNRESOLVED_SAME_ASSET")
    add("Resolved earlier target does not reuse its identity",history(entry,prior),"SYNTHETIC_ENTRY_REVIEW","ENTRY_REVIEW","0",1)
    sol_empty=recovery60_empty()
    sol_baseline={**by["Verified empty inventory"],"asset":"SOL/USD"}
    sol_proposal=recovery60_proposal(sol_empty,"SIM-C00",sol_baseline)
    code,sol_store=recovery60_append(sol_empty,sol_proposal)
    if code!="RECORDED":raise ValueError("Invalid unrelated-asset synthetic fixture")
    other=mk("SIM-A01","Swing","SOL/USD","ENTRY","SIM-T01","SIM-R01",sol_store["head"],"SIM-O01")
    add("Unrelated asset intent does not transfer ownership",history(exit,other,"UNRESOLVED"),"SYNTHETIC_EXIT_REVIEW","EXIT_REVIEW","1.99",2)
    wrong=mk("SIM-A02","Swing","ETH/USD","ENTRY","SIM-T01","SIM-R01",empty["head"],"SIM-O01")
    add("Foreign account in complete-history fixture",history(entry,wrong),"INVALID_HISTORY")
    add("Duplicate historical identities",{**entry,"history":[{"request":prior,"resolution":"RESOLVED"}]*2},"INVALID_HISTORY")
    add("Altered historical request digest",history(entry,{**prior,"digest":"f"*64}),"INVALID_HISTORY")
    add("Incomplete account context",change_review(exit,context=False),"BLOCK_CONTEXT","BLOCK_CONTEXT")
    add("Entry risk did not pass",change_review(entry,risk=False),"BLOCK_ENTRY_RISK","BLOCK_ENTRY_RISK")
    add("Source unavailable",change_review(entry,sources=False),"BLOCK_ENABLED_SOURCE","BLOCK_ENABLED_SOURCE")
    add("Entry not selected",change_review(entry,selected=False),"WAIT_SLOT_LIMIT","WAIT_SLOT_LIMIT")
    add("Entry sleeve disabled",change_review(entry,enabled=False),"WAIT_DISABLED","WAIT_DISABLED")
    return cases


def isolation63_run():
    rows=[]
    for name,fixture,expected in isolation63_cases():
        actual=isolation63_review(fixture)
        rows.append(dict(name=name,fixture=fixture,expected=expected,actual=actual,passed=actual==expected))
    return rows


def show_intent_isolation63():
    with st.expander("Step 63 · Strategy ownership and order-intent isolation (SYNTHETIC ONLY)",expanded=True):
        st.caption("Fixed fictional account, target, review and intent identities; independent Step 60 checkpoint readback. "
            "No real account, saved paper baseline, broker order, virtual lots or database records enter these tests.")
        try:rows=isolation63_run()
        except (ValueError,TypeError,KeyError,DecimalException):
            st.error("Synthetic isolation rehearsal failed. No intent or order created.");return
        passed=sum(x["passed"] for x in rows);eligible=sum(x["actual"]["result"].startswith("SYNTHETIC_") for x in rows)
        a,b,c=st.columns(3)
        card(a,"Intent isolation checks",f"{passed} / {len(rows)}",GREEN if passed==len(rows) else RED,"Independent expected results")
        card(b,"Review-only scenarios",str(eligible),BLUE,"All other scenarios withhold a new review")
        card(c,"Actual strategy execution","DISABLED",RED,"No intent creation, reservation or order route")
        if passed==len(rows):st.success("All invented intent isolation scenarios match their specified outcomes.")
        else:st.error("One or more synthetic isolation scenarios failed.")
        analytics_table([{"Scenario":x["name"],"Result":x["actual"]["result"],"Fictional owned qty":x["actual"]["owned"],
            "Confirmed head revision":x["actual"]["head"],"New intents":x["actual"]["new_intents"],
            "Test":"PASS" if x["passed"] else "FAIL"} for x in rows])
        names=[x["name"] for x in rows];chosen=st.selectbox("Inspect synthetic intent scenario",names,key="isolation63_case")
        x=next((x for x in rows if x["name"]==chosen),rows[0]);f=x["fixture"];q=f["request"]
        analytics_table([{"Fictional account":q["account"],"Sleeve":q["sleeve"],"Asset":q["asset"],"Review action":q["action"],
            "Original target":q["target"],"Review ID":q["review_id"],"Intent ID":q["id"],
            "Expected head digest":q["head"]}])
        if f["history"]:
            analytics_table([{"Prior fictional intent":h["request"]["id"],"Account":h["request"]["account"],
                "Asset":h["request"]["asset"],"Target":h["request"]["target"],"Review":h["request"]["review_id"],
                "Rehearsal resolution":h["resolution"]} for h in f["history"]])
        st.caption("Expected: "+x["expected"]["result"]+" · Actual: "+x["actual"]["result"]+
            " · Actual authority: DISABLED. Prior requests and checkpoint histories are fixed fixture data, not live reservations.")
        st.info("No production order intent, quantity reservation or dispatch is implemented by this step. "
            "An identical recorded request is not a new review; a historical checkpoint cannot establish current ownership. "
            "All actual paper inventory remains unassigned.")


# Phase 11 Step 64 — fixed durable synthetic registry performance receipt.
# Real DB constraints, invented identity rows only, no execution/admission route.
REGISTRY64_STATE="_alpaca_intent_registry64"
REGISTRY64_VERSION="STEP64_SYNTHETIC_REGISTRY_V1"
REGISTRY64_CHECKS=(
    ("initial","Insert initial resolved fixture","INSERTED"),
    ("exact_retry","Repeat exact initial identity","DUPLICATE_EXACT"),
    ("intent_collision","Alter binding under same intent ID","INTENT_ID_CONFLICT"),
    ("review_collision","Reuse review with different intent","REVIEW_ID_CONFLICT"),
    ("target_collision","Reuse same sleeve / asset / target","TARGET_CONFLICT"),
    ("separate_scope","Same target label in separate scope","INSERTED"),
    ("unresolved_asset","Second unresolved fixture for same asset","UNRESOLVED_ASSET_CONFLICT"),
    ("unresolved_retry","Repeat exact unresolved identity","DUPLICATE_EXACT"),
    ("later_target","Distinct target after resolved fixture","INSERTED"),
    ("later_retry","Repeat exact later target","DUPLICATE_EXACT"),
)


class Registry64Blocked(ValueError):
    pass


def registry64_fixtures():
    return [
        dict(intent_id="SIM-O01",review_id="SIM-R01",target_id="SIM-T01",sleeve="Swing",asset="ETH/USD",action="ENTRY",resolution="RESOLVED"),
        dict(intent_id="SIM-O02",review_id="SIM-R02",target_id="SIM-T01",sleeve="Macro BTC",asset="BTC/USD",action="EXIT",resolution="UNRESOLVED"),
        dict(intent_id="SIM-O03",review_id="SIM-R03",target_id="SIM-T03",sleeve="Swing",asset="ETH/USD",action="EXIT",resolution="UNRESOLVED"),
    ]


def registry64_expected_checks():
    return [{"check_id":i,"result":r} for i,_,r in REGISTRY64_CHECKS]


def registry64_validate(raw,ref):
    """Require exact canonical 3 rows and 10 observed results, or verified absence."""
    if (not isinstance(ref,str) or not JOURNAL_REF.fullmatch(ref) or not isinstance(raw,dict)
        or set(raw)!={"account_ref","server_now","receipt","fixtures"} or raw["account_ref"]!=ref):
        raise Registry64Blocked("Invalid registry account response")
    now=utc_stamp(raw["server_now"]);receipt=raw["receipt"];rows=raw["fixtures"]
    if now is None or not isinstance(rows,list) or len(rows)>3:
        raise Registry64Blocked("Unexpected registry receipt or row bound")
    if receipt is None:
        if rows:raise Registry64Blocked("Identity rows exist without the immutable suite receipt")
        return None
    if (not isinstance(receipt,dict) or set(receipt)!={"version","baseline_recorded_at","recorded_at","checks"}
        or receipt["version"]!=REGISTRY64_VERSION or receipt["checks"]!=registry64_expected_checks() or len(rows)!=3):
        raise Registry64Blocked("Stored test results or identity count differ from the fixed expectations")
    baseline=utc_stamp(receipt["baseline_recorded_at"]);recorded=utc_stamp(receipt["recorded_at"])
    if baseline is None or recorded is None or not baseline<=recorded<=now:raise Registry64Blocked("Invalid receipt chronology")
    normalized=[]
    for expected,row in zip(registry64_fixtures(),rows):
        if not isinstance(row,dict) or set(row)!=set(expected)|{"captured_at"} or any(row[k]!=v for k,v in expected.items()):
            raise Registry64Blocked("Stored identity bindings differ from the fixed suite")
        stamp=utc_stamp(row["captured_at"])
        if stamp is None or not baseline<=stamp<=recorded:raise Registry64Blocked("Invalid fixture capture chronology")
        normalized.append({**expected,"captured_at":stamp})
    if any(a["captured_at"]>b["captured_at"] for a,b in zip(normalized,normalized[1:])):
        raise Registry64Blocked("Unexpected identity capture order")
    return dict(version=REGISTRY64_VERSION,baseline_recorded_at=baseline,recorded_at=recorded,
        checks=registry64_expected_checks(),fixtures=normalized)


class IntentRegistry64DB:
    def __init__(self):
        from strategy_shadow_core import Ledger
        cfg=Ledger(journal_secret("SUPABASE_URL"),journal_secret("STRATEGY_SHADOW_SUPABASE_KEY") or journal_secret("SUPABASE_KEY"))
        self.base=cfg.base+"rpc/";self.headers=cfg.headers

    def _rpc(self,name,body):
        if name not in ("strategy_intent64_read","strategy_intent64_rehearse"):raise ValueError("Unknown registry RPC")
        try:
            url=self.base+name
            req=Request(url,headers=self.headers,method="POST",data=json.dumps(body,allow_nan=False,separators=(",",":")).encode())
            with build_opener(NoRedirect()).open(req,timeout=15) as response:
                if response.geturl()!=url:raise ValueError("Unexpected registry RPC URL")
                raw=response.read(MAX_RESPONSE_BYTES+1)
            if len(raw)>MAX_RESPONSE_BYTES:raise ValueError("Oversized registry response")
            value=json.loads(raw)
            if not isinstance(value,dict):raise ValueError("Invalid registry RPC result")
            return value
        except Exception:raise RuntimeError("Registry result unavailable or unconfirmed. Refresh; no broker order sent.") from None

    def read(self,ref):
        if not isinstance(ref,str) or not JOURNAL_REF.fullmatch(ref):raise Registry64Blocked("Invalid account scope")
        return registry64_validate(self._rpc("strategy_intent64_read",dict(p_account_ref=ref)),ref)

    def rehearse(self,ref,baseline,revisions,finished):
        now=datetime.now(timezone.utc)
        if (not isinstance(ref,str) or not JOURNAL_REF.fullmatch(ref) or not baseline61_revisions(revisions)
            or not isinstance(baseline,datetime) or baseline.tzinfo is None or not isinstance(finished,datetime)
            or finished.tzinfo is None or not baseline<=finished<=now or now-finished>=timedelta(seconds=120)):
            raise Registry64Blocked("Registry observation expired or invalid")
        c,g,s=revisions
        r=self._rpc("strategy_intent64_rehearse",dict(p_account_ref=ref,p_baseline_recorded_at=baseline.isoformat(),
            p_control_revision=c,p_gateway_revision=g,p_supervised_revision=s,p_read_finished=finished.isoformat()))
        if set(r)!={"code"} or r["code"] not in ("RECORDED","ALREADY_RECORDED","BLOCKED_CONTROLS","BASELINE_REQUIRED","EXPIRED","INCONSISTENT"):
            raise RuntimeError("Registry rehearsal response unconfirmed")
        return r["code"]


def registry64_load(credentials,db=None):
    """Explicit registry review; reuse Step61's exact current context validator."""
    if not journal_access(credentials):raise Registry64Blocked("Unlock the desk first")
    h=baseline61_load(credentials)
    if h["binding"]!=account_binding(credentials):raise Registry64Blocked("Account binding changed")
    db=db if db is not None else IntentRegistry64DB()
    saved=db.read(h["ref"]);observed_ref=read_paper("journal_identity",*credentials)
    finished=datetime.now(timezone.utc)
    if (observed_ref!=h["ref"] or not journal_access(credentials)
        or account_binding(credentials)!=h["binding"] or not risk_snapshot_fresh(h["started"],finished,finished)):
        raise Registry64Blocked("Registry account or review expired")
    baseline=h["saved"]["recorded_at"] if h["saved"] is not None else None
    if saved is not None and saved["baseline_recorded_at"]!=baseline:
        raise Registry64Blocked("Registry receipt does not match the permanent baseline")
    current=h["current"]
    verified=bool(baseline is not None and current is not None and h["bridge62"]["status"] in ("UNCHANGED","RECONCILED")
        and fill_audit_flags_off() and baseline61_revisions(current["revisions"]))
    # Compare a fresh confirmation to the exact preceding review (including
    # source digest, quantities, manifest and stopped-control revisions).
    # No additional real position/receipt data retained or written.
    fingerprint=recovery60_digest(current) if verified else None
    return dict(ref=h["ref"],binding=h["binding"],started=h["started"],finished=finished,
        context_finished=h["finished"],baseline=baseline,saved=saved,ready=verified and saved is None,
        fingerprint=fingerprint,revisions=current["revisions"] if verified else None)


def registry64_confirm(preview,credentials,confirmed,db=None):
    now=datetime.now(timezone.utc)
    if (confirmed is not True or not isinstance(preview,dict) or preview.get("ready") is not True
        or preview.get("saved") is not None or preview.get("binding")!=account_binding(credentials)
        or not journal_access(credentials) or not fill_audit_flags_off()
        or not risk_snapshot_fresh(preview.get("started"),preview.get("finished"),now)):
        raise Registry64Blocked("Load and explicitly confirm a fresh eligible registry review")
    db=db if db is not None else IntentRegistry64DB()
    fresh=registry64_load(credentials,db)
    if (any(fresh[k]!=preview[k] for k in ("ref","binding","baseline","fingerprint","revisions"))
        or fresh["fingerprint"] is None or not journal_access(credentials) or not fill_audit_flags_off()):
        raise Registry64Blocked("Baseline, inventory evidence, controls or access changed. Reload; no rehearsal recorded.")
    if fresh["saved"] is not None:
        # A competing session may have completed it; the independent validated
        # read already confirmed exact identity, so never re-run the suite.
        return {**fresh,"ready":False,"capture_code":"ALREADY_RECORDED"}
    if not fresh["ready"] or not risk_snapshot_fresh(fresh["started"],fresh["finished"],datetime.now(timezone.utc)):
        raise Registry64Blocked("Registry confirmation expired")
    code=db.rehearse(fresh["ref"],fresh["baseline"],fresh["revisions"],fresh["context_finished"])
    if code not in ("RECORDED","ALREADY_RECORDED"):
        raise Registry64Blocked("Database blocked synthetic rehearsal: "+code+". Reload.")
    # An insert response alone is not proof. Never auto-retry an uncertain call.
    saved=db.read(fresh["ref"])
    if (saved is None or saved["baseline_recorded_at"]!=fresh["baseline"]
        or (code=="RECORDED" and saved["recorded_at"]<fresh["context_finished"])
        or read_paper("journal_identity",*credentials)!=fresh["ref"] or not journal_access(credentials)
        or account_binding(credentials)!=fresh["binding"]):
        raise RuntimeError("Registry readback unconfirmed. Reload; do not assume success or retry blindly.")
    return {**fresh,"saved":saved,"ready":False,"capture_code":code}


def show_intent_registry64(credentials):
    with st.expander("Step 64 · Durable strategy intent registry (SYNTHETIC ONLY · NO ORDERS)",expanded=True):
        st.caption("One explicitly confirmed database constraint rehearsal per paper-account namespace. "
            "All identities, targets and resolution markers are invented; no actual strategy intent or ownership is created.")
        if st.button("Load / refresh synthetic registry",key="registry64_load",use_container_width=True):
            st.session_state.pop(REGISTRY64_STATE,None)
            try:
                with st.spinner("Reading registry and reverifying opening baseline context…"):
                    st.session_state[REGISTRY64_STATE]=registry64_load(credentials)
            except Exception:st.error("Registry review unavailable or inconsistent. Verify Step 64 SQL and existing baseline/database access. No write attempted.")
        h=st.session_state.get(REGISTRY64_STATE); now=datetime.now(timezone.utc)
        if (not isinstance(h,dict) or h.get("binding")!=account_binding(credentials) or not journal_access(credentials)
            or not risk_snapshot_fresh(h.get("started"),h.get("finished"),now)):
            st.session_state.pop(REGISTRY64_STATE,None);st.info("Load the registry review. No records are created on refresh.");return
        saved=h["saved"];ready=h["ready"] and fill_audit_flags_off()
        a,b,c=st.columns(3)
        card(a,"Durable synthetic registry","RECORDED" if saved else "READY TO REHEARSE" if ready else "NOT VERIFIED",
            GREEN if saved or ready else AMBER,"Exact immutable readback" if saved else "Explicit one-time confirmation")
        card(b,"Database uniqueness checks","10 / 10" if saved else "—",GREEN if saved else GRAY,
            "3 fictional identity rows · 1 immutable receipt" if saved else "No saved results inferred")
        card(c,"Actual strategy execution","DISABLED",RED,"No actual intents, quantity or orders")
        if h.get("capture_code") in ("RECORDED","ALREADY_RECORDED"):
            st.success("Fixed synthetic registry suite independently read back. No actual strategy order intent created.")
        st.caption(f"Latest read {history27_display_time(h['started'],True)} – {history27_display_time(h['finished'],True)} · five-minute expiry.")
        if saved is not None:
            st.caption(f"Permanent rehearsal receipt recorded {history27_display_time(saved['recorded_at'],True)}. Historical proof only.")
        analytics_table([{"Database check":name,"Expected":expected,"Saved result":saved["checks"][i]["result"] if saved else "—"}
            for i,(_,name,expected) in enumerate(REGISTRY64_CHECKS)])
        if saved is not None:
            analytics_table([{"Fictional intent ID":r["intent_id"],"Review ID":r["review_id"],"Target label":r["target_id"],
                "Sleeve":r["sleeve"],"Asset":r["asset"],"Review action":r["action"],"Fixture resolution":r["resolution"],
                "Recorded (LA)":history27_display_time(r["captured_at"],True)} for r in saved["fixtures"]])
        elif ready:
            st.warning("The suite is permanent and bounded. DEV and PROD may share the paper account and database; run it once only.")
            suffix=hashlib.sha256((h["ref"]+h["finished"].isoformat()+h["fingerprint"]).encode()).hexdigest()
            yes=st.checkbox("I confirm recording the fixed SYNTHETIC uniqueness rehearsal only.",key="registry64_confirm_"+suffix)
            if st.button("Record confirmed synthetic registry rehearsal (no orders)",key="registry64_record",use_container_width=True,disabled=not yes):
                try:
                    with st.spinner("Rechecking current context and recording fixed database checks…"):
                        st.session_state[REGISTRY64_STATE]=registry64_confirm(h,credentials,yes)
                except Registry64Blocked as exc:
                    st.session_state.pop(REGISTRY64_STATE,None);st.warning(str(exc));return
                except Exception:
                    st.session_state.pop(REGISTRY64_STATE,None);st.error("Registry outcome unconfirmed. Refresh to independently read it; do not blindly retry.");return
                else:st.rerun()
        else:st.info("A recorded Step 61 baseline, verified Step 62 bridge and stopped controls are required for the one-time rehearsal.")
        st.info("Database uniqueness applies only to these fixed invented markers, not actual broker reservations or strategy ownership. "
            "All actual holdings remain unassigned. No scheduled capture, actual intent lifecycle, order submission or sell authority.")
        st.caption("The database locks and rechecks existing stopped controls and the immutable baseline. "
            "Broker and database observations are non-atomic. The partial unique index covers unresolved fictional markers; the full Step 63 review logic remains a separate synthetic contract.")


# Phase 11 Step 41 — deterministic, synthetic-only position lifecycle.
LIFE41_STATE="_alpaca_lifecycle_rehearsal"
LIFE41_VERSION="STEP41_SYNTHETIC_LIFECYCLE_V1"
LIFE41_OWNERS={"Macro BTC":"MACRO_BTC","Swing":"SWING"}
LIFE41_MARKS={"BTC/USD":"45000","ETH/USD":"1600","DIS":"110"}
LIFE41_BUDGET=Decimal("500")


def life41_review(eid,tick,sleeve,asset,source,due,signal,*,context=True,risk=True,selected=True,enabled=True,sources=True,inventory=None):
    return dict(id=eid,tick=tick,kind="REVIEW",sleeve=sleeve,asset=asset,source=source,due=due,signal=signal,
        context=context,risk=risk,selected=selected,enabled=enabled,sources=sources,inventory=inventory)


def life41_mark(eid,tick,sleeve,asset,review,side,qty,price,*,coin="0",fee="0",context=True,risk=True,source_ok=True,inventory=None):
    # These are invented receipt inputs, not a draft, quote, order or broker fill.
    return dict(id=eid,tick=tick,kind="SYNTHETIC_MARK",sleeve=sleeve,asset=asset,review=review,side=side,
        qty=qty,price=price,fee_coin=coin,fee_usd=fee,context=context,risk=risk,source_ok=source_ok,inventory=inventory)


def life41_fixture():
    """Fixed event script plus independent expected outcome and resulting lot qty."""
    M="Macro BTC";S="Swing";B="BTC/USD";D="DIS";E="ETH/USD"
    r=life41_review;f=life41_mark
    buy=f("F03",3,M,B,"R01","buy","0.01","40000",coin="0.0001",fee="1")
    return [
        (r("R01",1,M,B,"macro-c1",3,"ENTRY"),"ENTRY_REVIEW","0"),
        (r("R02",2,M,B,"macro-c1",3,"ENTRY"),"REVIEW_ALREADY_ACTIVE","0"),
        (buy,"APPLIED_BUY","0.0099"),
        (dict(buy),"DUPLICATE_EVENT","0.0099"),
        ({**buy,"qty":"0.02"},"CONFLICT_EVENT","0.0099"),
        (r("R04",4,M,B,"macro-c2",5,"ENTRY"),"HOLD_NO_ADD","0.0099"),
        (f("F05",5,M,B,"R04","buy","0.01","40000"),"NO_ACTIVE_REVIEW","0.0099"),
        (r("R06",6,M,B,"macro-c3",7,"NEUTRAL"),"HOLD_REVIEW","0.0099"),
        (r("R07",7,M,B,"macro-c4",8,"EXIT",context=False),"BLOCK_CONTEXT","0.0099"),
        (r("R08",8,M,B,"macro-c5",9,"EXIT",inventory="MIXED"),"BLOCK_UNASSIGNED","0.0099"),
        (r("R09",9,M,B,"macro-c6",10,"EXIT",risk=False),"EXIT_REVIEW","0.0099"),
        (f("F10",10,M,B,"R09","sell","0.004","45000",fee="1",risk=False),"APPLIED_SELL_PARTIAL","0.0059"),
        (r("R11",11,M,B,"macro-c7",12,"ENTRY"),"HOLD_NO_ADD","0.0059"),
        (r("R12",12,M,B,"macro-c8",13,"EXIT"),"EXIT_REVIEW","0.0059"),
        (f("F13",13,M,B,"R12","sell","0.006","46000"),"INSUFFICIENT_OWNED_QTY","0.0059"),
        (r("R14",14,M,B,"macro-c9",15,"EXIT"),"EXIT_REVIEW","0.0059"),
        (f("F15",15,M,B,"R14","sell","0.0059","46000",fee="1"),"APPLIED_SELL_FULL","0"),
        (r("R16",16,M,B,"macro-c10",17,"EXIT"),"WAIT_NO_POSITION","0"),
        (r("R17",17,S,D,"target-19",19,"ENTRY"),"ENTRY_REVIEW","0"),
        (r("R18",18,S,D,"target-19",19,"ENTRY"),"REVIEW_ALREADY_ACTIVE","0"),
        (f("F19",19,S,D,"R17","buy","4","100",fee="1"),"APPLIED_BUY","4"),
        (f("F20",19,S,D,"R17","buy","4","100",fee="1"),"NO_ACTIVE_REVIEW","4"),
        (r("R21",20,S,D,"target-21",21,"NEUTRAL"),"HOLD_REVIEW","4"),
        (r("R22",21,S,D,"target-22",22,"EXIT"),"EXIT_REVIEW","4"),
        (f("F23",22,S,D,"R22","sell","4","90",context=False),"BLOCK_FILL_CONTEXT","4"),
        (r("R24",22,S,D,"target-24",24,"EXIT"),"EXIT_REVIEW","4"),
        (r("R25",23,S,D,"target-24",24,"UNAVAILABLE"),"WAIT_SOURCE","4"),
        (f("F26",24,S,D,"R24","sell","4","90"),"NO_ACTIVE_REVIEW","4"),
        (r("R27",25,S,D,"target-26",26,"EXIT"),"EXIT_REVIEW","4"),
        (f("F28",27,S,D,"R27","sell","4","90"),"MARK_WINDOW_MISSED","4"),
        (r("R29",28,S,D,"target-29",29,"EXIT"),"EXIT_REVIEW","4"),
        (f("F30",29,S,D,"R29","buy","4","90"),"WRONG_FILL_SIDE","4"),
        (r("R31",30,S,D,"target-31",31,"EXIT"),"EXIT_REVIEW","4"),
        (f("F32",31,S,D,"R31","sell","4","90",fee="1"),"APPLIED_SELL_FULL","0"),
        (r("R33",32,S,D,"target-33",33,"EXIT"),"WAIT_NO_POSITION","0"),
        (r("R34",33,S,E,"target-34",34,"ENTRY",risk=False),"BLOCK_ENTRY_RISK","0"),
        (r("R35",34,S,E,"target-35",35,"ENTRY",selected=False),"WAIT_SLOT_LIMIT","0"),
        (r("R36",35,S,E,"target-36",36,"ENTRY",sources=False),"BLOCK_ENABLED_SOURCE","0"),
        (r("R37",36,S,E,"target-37",37,"ENTRY",inventory="UNKNOWN"),"BLOCK_OWNERSHIP_UNKNOWN","0"),
        (r("R38",38,S,E,"target-38",38,"ENTRY"),"WAIT_TARGET","0"),
        (r("R39",39,S,B,"target-40",40,"EXIT"),"BLOCK_SCOPE","0"),
        (r("R40",40,S,E,"target-42",42,"ENTRY"),"ENTRY_REVIEW","0"),
        (f("F41",42,S,E,"R40","buy","0.4","1500"),"BLOCK_FIXTURE_BUDGET","0"),
        (r("R42",43,S,E,"target-44",44,"ENTRY"),"ENTRY_REVIEW","0"),
        (f("F43",44,S,E,"R42","buy","0.2","1500",coin="0.001",fee="0.5"),"APPLIED_BUY","0.199"),
    ]


def life41_replay(events):
    """Pure bounded replay. Existing review policy plus existing fictional FIFO.
    No real credentials, time, balances, database, order adapter, or market data.
    Reviews never apply an accounting event. Each review can match one explicitly
    supplied synthetic receipt, at its exact fixture tick, after gate rechecks.
    """
    if not isinstance(events,list) or len(events)>100:raise ValueError("Invalid synthetic event sequence")
    ledger=dict(version=OWN23_VERSION,scope=OWN23_SCOPE,
        starting_cash={"MACRO_BTC":"1000","SWING":"1000"},marks=dict(LIFE41_MARKS),events=[])
    report=ownership_replay(ledger);pending={};used=set();signatures={};seen={};rows=[];last=0
    mark_keys={"id","tick","kind","sleeve","asset","review","side","qty","price","fee_coin","fee_usd","context","risk","source_ok","inventory"}
    review_keys={"id","tick","kind","sleeve","asset","source","due","signal","context","risk","selected","enabled","sources","inventory"}

    def state(rep,key):
        owner,asset=LIFE41_OWNERS[key[0]],key[1]
        qty=next((p["qty"] for p in rep["positions"] if p["sleeve"]==owner and p["asset"]==asset),Decimal(0))
        cash=next(p["cash"] for p in rep["sleeves"] if p["sleeve"]==owner)
        return qty,cash

    for e in events:
        if (not isinstance(e,dict) or e.get("kind") not in ("REVIEW","SYNTHETIC_MARK") or
            set(e)!=(review_keys if e["kind"]=="REVIEW" else mark_keys) or
            not isinstance(e.get("id"),str) or not re.fullmatch(r"[RF][0-9]{2,3}",e["id"]) or
            type(e.get("tick")) is not int or not 1<=e["tick"]<=1000 or
            e.get("sleeve") not in LIFE41_OWNERS or e.get("asset") not in LIFE41_MARKS or
            e.get("inventory") not in (None,"MIXED","UNASSIGNED","UNKNOWN") or
            not all(type(e[k]) is bool for k in (("context","risk","selected","enabled","sources") if e["kind"]=="REVIEW" else ("context","risk","source_ok")))):
            raise ValueError("Invalid synthetic lifecycle event")
        is_review=e["kind"]=="REVIEW"
        if is_review:
            if (not e["id"].startswith("R") or not isinstance(e["source"],str) or
                not re.fullmatch(r"[a-z0-9-]{1,40}",e["source"]) or type(e["due"]) is not int or
                not 1<=e["due"]<=1000 or e["signal"] not in DEC24_SIGNALS):
                raise ValueError("Invalid synthetic review")
        else:
            if (not e["id"].startswith("F") or not isinstance(e["review"],str) or
                not re.fullmatch(r"R[0-9]{2,3}",e["review"]) or e["side"] not in ("buy","sell")):
                raise ValueError("Invalid synthetic mark identity")
            q,p,coin,usd=(Decimal(fill_audit_num(e[k],k in ("qty","price"))) for k in ("qty","price","fee_coin","fee_usd"))
            if min(coin,usd)<0:raise ValueError("Invalid synthetic fee")
            with localcontext() as ctx:
                ctx.prec=60
                all_in=q*p+usd
        key=e["sleeve"],e["asset"];qty,cash=state(report,key)
        before=report;tick=e["tick"];eid=e["id"];source="—";ref="—";basis=net="—"
        inventory=e["inventory"] or ("OWNED" if qty>0 else "FLAT")
        allowed=(key==("Macro BTC","BTC/USD") or key[0]=="Swing" and key[1] in CONTROL_SWING)
        if eid in seen:
            code="DUPLICATE_EVENT" if e==seen[eid] else "CONFLICT_EVENT"
        elif tick<last:
            seen[eid]=dict(e);code="OUT_OF_ORDER_EVENT"
        else:
            last=tick;seen[eid]=dict(e)
            if is_review:
                source=e["source"];ref=eid
                # Swing dedup uses the exact original synthetic target tick, NOT
                # the arbitrary source label. Macro uses its fictional candle ID.
                evidence=(*key,e["due"] if key[0]=="Swing" else e["source"])
                signal=e["signal"]
                effective="STALE_TARGET" if key[0]=="Swing" and tick>=e["due"] and signal!="UNAVAILABLE" else signal
                code,_=strategy_decision_review(*key,effective,inventory,e["context"],e["risk"],e["selected"],e["enabled"],e["sources"])
                if key[0]=="Macro BTC" and tick>=e["due"] and code in ("ENTRY_REVIEW","EXIT_REVIEW"):
                    code="WAIT_SIM_WINDOW"
                old=pending.get(key)
                signature=(e["due"],signal)
                conflict=False
                if signal in ("ENTRY","EXIT","NEUTRAL"):
                    if evidence in signatures and signatures[evidence]!=signature:conflict=True
                    else:signatures[evidence]=signature
                if conflict:
                    pending.pop(key,None);code="EVIDENCE_CONFLICT"
                elif code in ("ENTRY_REVIEW","EXIT_REVIEW"):
                    if evidence in used:
                        pending.pop(key,None);code="EVIDENCE_ALREADY_USED"
                    elif old is not None and old["evidence"]==evidence and old["decision"]==code:
                        code="REVIEW_ALREADY_ACTIVE"
                    else:pending[key]=dict(ref=eid,evidence=evidence,due=e["due"],source=source,decision=code)
                else:pending.pop(key,None)
            else:
                ref=e["review"];active=pending.get(key)
                if not allowed:code="BLOCK_SCOPE"
                elif active is None or active["ref"]!=ref:code="NO_ACTIVE_REVIEW"
                else:
                    source=active["source"];expected="buy" if active["decision"]=="ENTRY_REVIEW" else "sell"
                    # Early mismatched attempts cannot preempt a valid original
                    # review. At the scheduled tick (or later) consume that review.
                    if tick>=active["due"]:pending.pop(key,None)
                    if tick<active["due"]:code="MARK_NOT_DUE"
                    elif tick>active["due"]:code="MARK_WINDOW_MISSED"
                    elif e["side"]!=expected:code="WRONG_FILL_SIDE"
                    elif active["evidence"] in used:code="EVIDENCE_ALREADY_USED"
                    elif not e["context"]:code="BLOCK_FILL_CONTEXT"
                    elif not e["source_ok"]:code="BLOCK_FILL_SOURCE"
                    elif e["inventory"] is not None or (expected=="buy" and qty!=0) or (expected=="sell" and qty<=0):
                        code="BLOCK_FILL_INVENTORY"
                    elif expected=="buy" and not e["risk"]:code="BLOCK_FILL_ENTRY_RISK"
                    elif expected=="buy" and all_in>LIFE41_BUDGET:code="BLOCK_FIXTURE_BUDGET"
                    else:
                        payload={k:e[k] for k in ("asset","side","qty","price","fee_coin","fee_usd")}
                        payload.update(id=f"SIM-{len(ledger['events'])+1:03d}",sleeve=LIFE41_OWNERS[key[0]])
                        trial={**ledger,"events":[*ledger["events"],payload]}
                        candidate=ownership_replay(trial);receipt=candidate["decisions"][-1];code=receipt["Decision"]
                        if code in ("APPLIED_BUY","APPLIED_SELL"):
                            ledger=trial;report=candidate;used.add(active["evidence"])
                            basis=receipt["FIFO basis"];net=receipt["Net realized"]
                            if code=="APPLIED_SELL":code="APPLIED_SELL_FULL" if state(report,key)[0]==0 else "APPLIED_SELL_PARTIAL"
        after,after_cash=state(report,key)
        applied=code in ("APPLIED_BUY","APPLIED_SELL_FULL","APPLIED_SELL_PARTIAL")
        if not applied and (report is not before or qty!=after or cash!=after_cash):raise ValueError("Non-applied lifecycle event changed ledger")
        if applied and (is_review or after<0 or after_cash<0):raise ValueError("Invalid lifecycle accounting")
        rows.append(dict(Event=eid,Tick=tick,Sleeve=key[0],Asset=key[1],Kind=e["kind"],
            Signal=e["signal"] if is_review else e["side"].upper(),Source=source,Review=ref,
            Before=dec_text(qty),Decision=code,After=dec_text(after),
            Cash=dec_money(after_cash),Basis=basis,Realized=net,Applied=applied))
    # Step23 independently enforces cash + carrying basis == starting + realized.
    return dict(version=LIFE41_VERSION,rows=rows,ledger=report,applied=len(ledger["events"]),
        active=sum(v["due"]>=last for v in pending.values()))


def life41_run():
    script=life41_fixture()
    result=life41_replay([e for e,_,_ in script])
    if len(result["rows"])!=len(script):raise ValueError("Incomplete synthetic event trace")
    for row,(_,expected,qty) in zip(result["rows"],script):
        row.update(Expected=expected,Expected_qty=qty,Test="PASS" if row["Decision"]==expected and row["After"]==qty else "FAIL")
    result["passed"]=sum(x["Test"]=="PASS" for x in result["rows"])
    return result


def show_strategy_lifecycle_rehearsal(credentials):
    with st.expander("Step 41 · Strategy position lifecycle (SYNTHETIC ONLY)",expanded=False):
        st.caption("Deterministic invented event sequence. Step 24 review decisions plus Step 23 synthetic FIFO accounting; no market data, actual positions, broker requests, database writes or scheduler changes.")
        if not journal_access(credentials):
            st.session_state.pop(LIFE41_STATE,None);return
        binding=account_binding(credentials)
        if st.button("Run synthetic position lifecycle (no orders)",use_container_width=True,key="life41_run"):
            st.session_state.pop(LIFE41_STATE,None)
            # Store only the local run marker; recalculate the fixed sequence on interaction.
            st.session_state[LIFE41_STATE]=binding
        if st.session_state.get(LIFE41_STATE)!=binding:
            st.session_state.pop(LIFE41_STATE,None);st.info("Run the rehearsal to inspect entry, hold, partial and full exit, blocked and duplicate events.");return
        try:r=life41_run()
        except Exception:
            st.session_state.pop(LIFE41_STATE,None);st.error("Synthetic lifecycle invariant failed. No orders or writes attempted.");return
        n=len(r["rows"]);rep=r["ledger"];sleeves=rep["sleeves"]
        a,b,c,d=st.columns(4)
        card(a,"Synthetic event checks",f"{r['passed']} / {n}",GREEN if r["passed"]==n else RED,"Expected decision AND post-event quantity")
        card(b,"Applied fictional receipts",str(r["applied"]),BLUE,"Reviews and blocked events never alter cash or lots")
        card(c,"Open fictional positions",str(len(rep["positions"])),PURPLE,"Only isolated fixture inventory")
        card(d,"Strategy execution","DISABLED",RED,"No actual ownership, orders or broker fills")
        if r["passed"]==n:st.success("Synthetic event sequence matches every expected decision and owned quantity.")
        else:st.error("One or more expected transitions failed. Inspect the event trace.")
        st.caption("Two independent fictional $1,000 cash sleeves; $500 maximum all-in entry per receipt. The fixture uses logical ticks, made-up source identities, prices and fees. The supplied synthetic mark is accepted only at its exact fixture tick after a matching review and gate checks. One applied receipt per evidence identity; no automatic retry, no actual execution timing implied.")
        st.markdown("**Lifecycle event trace**")
        filt=st.selectbox("Inspect sleeve / asset",["All events","Macro BTC · BTC/USD","Swing · DIS","Swing · ETH/USD","Swing · BTC/USD (scope block)"],key="life41_filter")
        keys={"Macro BTC · BTC/USD":("Macro BTC","BTC/USD"),"Swing · DIS":("Swing","DIS"),
            "Swing · ETH/USD":("Swing","ETH/USD"),"Swing · BTC/USD (scope block)":("Swing","BTC/USD")}
        rows=r["rows"] if filt=="All events" else [x for x in r["rows"] if (x["Sleeve"],x["Asset"])==keys[filt]]
        analytics_table([{"Tick":x["Tick"],"Event":x["Event"],"Sleeve":x["Sleeve"],"Asset":x["Asset"],"Signal / mark":x["Signal"],
            "Review ref":x["Review"],"Before qty":x["Before"],"Actual decision":x["Decision"],"After qty":x["After"],
            "Expected decision":x["Expected"],"Expected qty":x["Expected_qty"],"Test":x["Test"],
            "Fictional sleeve cash":x["Cash"],"FIFO basis":x["Basis"],"Realized P/L":x["Realized"],"Source":x["Source"]} for x in rows])
        st.markdown("**Ending fictional sleeve accounting**")
        analytics_table([{"Sleeve":OWN23_LABEL[x["sleeve"]],"Starting cash":dec_money(x["starting"]),"Cash":dec_money(x["cash"]),
            "Remaining basis":dec_money(x["basis"]),"Fixture marked value":dec_money(x["value"]),"Modeled realized P/L":dec_money(x["realized"]),
            "Modeled unrealized P/L":dec_money(x["unrealized"]),"Fictional equity":dec_money(x["equity"])} for x in sleeves])
        st.markdown("**Remaining synthetic lots**")
        if rep["positions"]:
            analytics_table([{"Sleeve":OWN23_LABEL[x["sleeve"]],"Asset":x["asset"],"Owned qty":dec_text(x["qty"]),
                "FIFO basis":dec_money(x["basis"]),"Invented mark":dec_money(x["mark"]),"Marked value":dec_money(x["value"])} for x in rep["positions"]])
        else:st.info("The fixture ends flat.")
        st.warning("This is a software rehearsal, not a historical backtest, actual portfolio simulation or live strategy. Invented gate states test the review engine; they do not establish Step 14 approval. A partial fictional exit requires a fresh review and distinct source to sell the remainder. Synthetic receipts and holdings cannot enter the actual decision, account or order paths.")


# Phase 11 Step 42 — isolated, bounded retrospective replay of Step 13 evidence.
REPLAY42_STATE="_alpaca_recorded_lifecycle_replay"
REPLAY42_MODEL="SWING_CONSENSUS_CONTIGUOUS_V1"
REPLAY42_START=Decimal("1500")
REPLAY42_BUDGET=Decimal("500")
REPLAY42_ASSETS={
    "US equities / ETFs":tuple(a for a in CONTROL_SWING if "/" not in a),
    "Crypto":tuple(a for a in CONTROL_SWING if "/" in a),
}


def replay42_signal(item):
    return "ENTRY" if item["v1"]==item["v2"]=="BUY" else "EXIT" if item["v1"]==item["v2"]=="SELL" else "NEUTRAL"


def replay42_interval(group,items,assets):
    """Validate a complete same-market interval before admitting price evidence.
    Selection never considers a price or return. Entire interval must be usable;
    a missing asset cannot quietly disappear from the candidate universe.
    """
    present=[items[a] for a in assets if a in items];n=len(assets)
    evaluated=sum(x["status"]=="EVALUATED" and x["evaluation"] is not None for x in present)
    base=dict(saved=len(present),evaluated=evaluated,expected=n)
    def result(state,why):return {**base,"status":state,"reason":why}
    if len(present)!=n:return result("MISSING SIGNAL","At least one expected Swing asset has no original saved signal at this target.")
    if (any(x["target"]!=group["open"] or x["calendar_mismatch"] for x in present) or
        len({(x["end"],x["complete"]) for x in present})!=1):
        return result("EVIDENCE ISSUE","Original target, calendar or endpoint identity is inconsistent.")
    if any(x["issued"]+timedelta(seconds=30)>=x["target"] for x in present):
        return result("LATE SIGNAL","At least one original signal lacks the existing 30-second pre-target review margin.")
    if any(x["status"]=="EVALUATED BEFORE POLICY ELIGIBILITY" for x in present):
        return result("EVIDENCE ISSUE","At least one evaluation was saved before the Step 13 writer eligibility boundary.")
    if evaluated!=n:
        states={x["status"] for x in present if x["status"]!="EVALUATED"}
        if "OVERDUE REVIEW" in states:return result("OVERDUE EVALUATION","At least one original evaluation is overdue under Step 39 diagnostics.")
        if "AWAITING EVALUATION" in states:return result("AWAITING EVALUATION","At least one eligible evaluation has not been saved.")
        return result("PENDING ENDPOINT","At least one endpoint has not completed or is not yet writer-eligible.")
    return result("ELIGIBLE","Every expected asset has timely original evidence and an exact evaluated endpoint.")


def replay42_market(report,market):
    """Replay only the first uninterrupted evidence prefix in the visible window.

    This is a research proxy, not recorded account-specific Step25 decisions.
    Initial cash is reset on every bounded replay. Neither missing signals nor
    missing prices can become cash returns, forced liquidations or gap bridges.
    """
    if market not in REPLAY42_ASSETS:raise ValueError("Unknown replay market")
    assets=REPLAY42_ASSETS[market]
    items=[x for x in report["items"] if x["market"]==market and x["asset"] in assets]
    dates={}
    for x in items:
        d=dates.setdefault(x["target_day"],{})
        if x["asset"] in d:raise ValueError("Duplicate market replay evidence")
        d[x["asset"]]=x
    groups=sorted((g for g in report["groups"] if g["market"]==market and g["opened"]),key=lambda g:g["open"])
    if len({g["open"] for g in groups})!=len(groups):raise ValueError("Duplicate market target")
    earliest=min(dates,default=None)
    groups=[g for g in groups if earliest is not None and g["day"]>=earliest]
    info=next(q for q in report["markets"] if q["market"]==market)
    common=dict(market=market,expected=len(assets),starting=REPLAY42_START,earliest=earliest,
        calendar=info["calendar"],rows=[],events=[],points=[],positions=[],intervals=0,buys=0,sells=0,
        cash=None,equity=None,realized=None,unrealized=None,fees_drag=None,return_pct=None,drawdown=None,
        first=None,last=None,stop=None,reason=None)
    if market=="US equities / ETFs" and info["calendar"]!="VERIFIED":
        return {**common,"status":"UNAVAILABLE","reason":"Actual equity calendar unavailable or inconsistent; no session replay."}
    if not groups:
        return {**common,"status":"COLLECTING","reason":"No opened original Swing target in the bounded evidence window."}
    with localcontext() as ctx:
        ctx.prec=60
        cash=REPLAY42_START;positions={};realized=Decimal(0);drag=Decimal(0);peak=REPLAY42_START;dd=Decimal(0)
        points=[];rows=[];events=[];previous_end=None;previous_prices=None;stop=None;stop_state=None;stop_reason=None;buys=sells=0
        for g in groups:
            target=g["open"];by=dates.get(g["day"],{});q=replay42_interval(g,by,assets)
            row=dict(target=target,end=None,saved=q["saved"],evaluated=q["evaluated"],expected=q["expected"],
                evidence=q["status"],status=None,reason=None,buys=None,sells=None,equity=None,cash=None)
            if stop is not None:
                row.update(status="AFTER STOP",reason="Not replayed after the first unavailable or inconsistent interval.")
                rows.append(row);continue
            if q["status"]!="ELIGIBLE":
                stop=target;stop_state=q["status"];stop_reason=q["reason"]
                row.update(status="STOPPED",reason=stop_reason);rows.append(row);continue
            end=by[assets[0]]["end"];row["end"]=end
            starts={a:by[a]["evaluation"]["start"] for a in assets}
            ends={a:by[a]["evaluation"]["end"] for a in assets}
            # Exact shared boundary identity is required even for currently
            # unheld assets. Retrospective provider-adjustment revisions cannot
            # silently create a jump in portfolio value or candidate coverage.
            if previous_end is not None and (target!=previous_end or starts!=previous_prices):
                stop=target;stop_state="BOUNDARY MISMATCH"
                stop_reason="Adjacent original intervals do not share the exact same saved boundary opens; no prices spliced."
                row.update(status="STOPPED",reason=stop_reason);rows.append(row);continue
            if not points:points.append(dict(stamp=target,equity=REPLAY42_START,cash=REPLAY42_START,drawdown=Decimal(0)))
            # Establish decisions from pre-open virtual inventory, cash and
            # immutable signals only. Price maps above are checked for evidence
            # completeness, NEVER used to rank, choose or fund a candidate.
            initial_owned=set(positions);cash_before=cash
            signals={a:replay42_signal(by[a]) for a in assets}
            candidates=sorted((a for a in assets if a not in initial_owned and signals[a]=="ENTRY"),
                key=lambda a:(-by[a]["score"],a))[:3]
            selected=set(candidates)
            batch_ok=cash_before>=REPLAY42_BUDGET*len(candidates)
            decisions={a:strategy_decision_review("Swing",a,signals[a],"OWNED" if a in initial_owned else "FLAT",
                True,batch_ok,a in selected,True,True)[0] for a in assets}
            # Exits are full synthetic lot exits only. Entry batch is determined
            # from pre-open cash and cannot borrow same-target sale proceeds.
            ordering=[a for a in assets if decisions[a]=="EXIT_REVIEW"]+candidates
            ordering+= [a for a in assets if a not in ordering]
            row_buys=row_sells=0
            for a in ordering:
                decision=decisions[a];price=starts[a]
                fee,slip=(Decimal(".0025"),Decimal(".001")) if "/" in a else (Decimal(".001"),Decimal(".0005"))
                qty_before=positions[a]["qty"] if a in positions else Decimal(0)
                size=Decimal(0);net=None;cost=None;pl=None
                if decision=="EXIT_REVIEW":
                    lot=positions.pop(a);size=lot["qty"];cost=lot["basis"]
                    net=size*price*(1-slip)*(1-fee)
                    cash+=net;pl=net-cost;realized+=pl;drag+=size*price-net
                    sells+=1;row_sells+=1;applied="VIRTUAL EXIT"
                elif decision=="ENTRY_REVIEW":
                    if cash<REPLAY42_BUDGET or a in positions:raise ValueError("Virtual entry invariant failed")
                    size=REPLAY42_BUDGET/(price*(1+slip)*(1+fee));cost=REPLAY42_BUDGET
                    cash-=cost;drag+=cost-size*price
                    positions[a]=dict(asset=a,qty=size,basis=cost,entry=target)
                    buys+=1;row_buys+=1;applied="VIRTUAL ENTRY"
                else:applied="NO CHANGE"
                qty_after=positions[a]["qty"] if a in positions else Decimal(0)
                if applied=="NO CHANGE" and qty_after!=qty_before:raise ValueError("Unexpected virtual inventory change")
                events.append(dict(target=target,asset=a,issued=by[a]["issued"],score=by[a]["score"],signal=signals[a],
                    v1=by[a]["v1"],v2=by[a]["v2"],decision=decision,action=applied,
                    before=qty_before,after=qty_after,price=price if applied!="NO CHANGE" else None,
                    qty=size if applied!="NO CHANGE" else None,basis=cost,proceeds=net,realized=pl,cash=cash))
            # Cash plus cost basis reconciles to initial capital plus realized P/L.
            basis=sum((lot["basis"] for lot in positions.values()),Decimal(0))
            tolerance=Decimal("1e-35")*max(Decimal(1),cash,basis,abs(realized))
            if (cash<0 or any(v["qty"]<=0 or v["basis"]!=REPLAY42_BUDGET for v in positions.values())
                or abs(cash+basis-REPLAY42_START-realized)>tolerance or drag<0):
                raise ValueError("Virtual capital conservation failed")
            value=sum((lot["qty"]*ends[a] for a,lot in positions.items()),Decimal(0));equity=cash+value
            peak=max(peak,equity);dd=min(dd,(equity/peak-1)*100)
            points.append(dict(stamp=end,equity=equity,cash=cash,drawdown=dd))
            row.update(status="REPLAYED",reason="Complete aligned market evidence.",buys=row_buys,sells=row_sells,equity=equity,cash=cash)
            rows.append(row);previous_end=end;previous_prices=ends
        common.update(rows=rows,events=events,points=points,stop=stop,reason=stop_reason,
            intervals=len(points)-1 if points else 0,buys=buys,sells=sells)
        if stop is not None:
            common["status"]="COLLECTING" if stop_state in ("PENDING ENDPOINT","AWAITING EVALUATION") else "BLOCKED"
        else:common["status"]="REPLAYED"
        if not points:return common
        ending=[]
        for a,v in sorted(positions.items()):
            mark=previous_prices[a];value=v["qty"]*mark
            ending.append({**v,"mark":mark,"value":value,"unrealized":value-v["basis"]})
        unrealized=sum((v["unrealized"] for v in ending),Decimal(0));equity=points[-1]["equity"]
        if abs(equity-REPLAY42_START-realized-unrealized)>Decimal("1e-35")*max(Decimal(1),equity,abs(realized)):
            raise ValueError("Virtual marked P/L reconciliation failed")
        return {**common,"cash":cash,"equity":equity,"positions":ending,"realized":realized,"unrealized":unrealized,
            "fees_drag":drag,"return_pct":(equity/REPLAY42_START-1)*100,"drawdown":dd,
            "first":points[0]["stamp"],"last":points[-1]["stamp"]}


def replay42_load(credentials):
    # Reuse Step39's existing account-bound evaluation-first GETs and calendar
    # validation. No Step25 history, actual holdings, broker orders, or writes.
    h=fwd39_load(credentials)
    if (h.get("binding")!=account_binding(credentials) or not isinstance(h.get("ref"),str)
        or not JOURNAL_REF.fullmatch(h["ref"]) or not journal_access(credentials)):
        raise ValueError("Account scope or desk access changed")
    result={market:replay42_market(h["report"],market) for market in REPLAY42_ASSETS}
    if not risk_snapshot_fresh(h["started"],h["finished"],datetime.now(timezone.utc)):
        raise ValueError("Replay read window expired")
    return dict(binding=h["binding"],ref=h["ref"],started=h["started"],finished=h["finished"],markets=result)


def replay42_chart(q):
    points=q["points"]
    fig=go.Figure()
    fig.add_trace(go.Scatter(x=[x["stamp"] for x in points],y=[float(x["equity"]) for x in points],
        name="Virtual marked equity",mode="lines+markers",line=dict(color=BLUE,width=3),
        hovertemplate="%{x}<br>Equity $%{y:,.2f}<extra></extra>"))
    fig.add_trace(go.Scatter(x=[x["stamp"] for x in points],y=[float(x["cash"]) for x in points],
        name="Virtual cash",mode="lines+markers",line=dict(color=GREEN,width=2,dash="dot"),
        hovertemplate="%{x}<br>Cash $%{y:,.2f}<extra></extra>"))
    fig.update_layout(height=320,margin=dict(l=8,r=8,t=35,b=35),legend=dict(orientation="h",y=1.13),
        yaxis=dict(title="Fictional USD"),xaxis=dict(title="Original UTC open / endpoint"),hovermode="x unified")
    return fig


def show_recorded_lifecycle_replay(credentials):
    with st.expander("Step 42 · Swing recorded-evidence position replay (RESEARCH ONLY)",expanded=False):
        st.caption("Retrospective replay of original Step 13 issued signals and saved evaluated open-to-open marks. No new data downloads beyond the existing Step 39 calendar/ledger read, no broker order, actual holdings, database writes or scheduling.")
        if st.button("Load / replay recorded evidence",use_container_width=True,key="replay42_load"):
            st.session_state.pop(REPLAY42_STATE,None)
            try:
                with st.spinner("Validating original research intervals and replaying isolated virtual positions…"):
                    st.session_state[REPLAY42_STATE]=replay42_load(credentials)
            except Exception:st.error("Recorded replay unavailable or evidence inconsistent. Check Step 39; no writes attempted.")
        h=st.session_state.get(REPLAY42_STATE);now=datetime.now(timezone.utc)
        if (not isinstance(h,dict) or h.get("binding")!=account_binding(credentials) or not journal_access(credentials)
            or not risk_snapshot_fresh(h.get("started"),h.get("finished"),now)):
            st.session_state.pop(REPLAY42_STATE,None);st.info("Load a fresh replay. No background requests.");return
        st.caption(f"Evidence read {history27_display_time(h['started'],True)} – {history27_display_time(h['finished'],True)}. Bounded Step 39 14-target-date window; "
            "independent flat starts at each market's earliest returned Swing target, not a persistent virtual account. Five-minute interactive expiry.")
        cols=st.columns(2)
        for col,(market,q) in zip(cols,h["markets"].items()):
            tone=GREEN if q["status"]=="REPLAYED" else RED if q["status"]=="BLOCKED" else AMBER if q["status"]=="COLLECTING" else GRAY
            card(col,market+" replay",q["status"],tone,
                f"{q['intervals']} contiguous intervals · {q['buys']} entries / {q['sells']} exits" if q["intervals"] else "No completed contiguous replay interval")
        market=st.selectbox("Inspect virtual market",list(REPLAY42_ASSETS),key="replay42_market")
        q=h["markets"][market]
        a,b,c,d=st.columns(4)
        card(a,"Marked virtual equity",dec_money(q["equity"]),BLUE if q["equity"] is not None else GRAY,"At last replayed endpoint only")
        ret=q["return_pct"]
        card(b,"Modeled return",f"{ret:+.2f}%" if ret is not None else "—",GREEN if ret is not None and ret>0 else RED if ret is not None and ret<0 else GRAY,"Net modeled fees and adverse slippage")
        card(c,"Virtual receipts",f"{q['buys']} / {q['sells']}" if q["intervals"] else "—",PURPLE,"Entries / full exits")
        card(d,"Endpoint drawdown",f"{q['drawdown']:+.2f}%" if q["drawdown"] is not None else "—",RED if q["drawdown"] is not None and q["drawdown"]<0 else GRAY,"Initial cash and completed endpoint marks only")
        if q["stop"] is not None:
            st.warning(f"Replay stops at {history27_display_time(q['stop'],True)}: {q['reason']} Later targets are not replayed; no missing mark or return inferred.")
        elif q["reason"]:st.info(q["reason"])
        if not q["intervals"]:st.info("No virtual performance is calculated until the first complete aligned interval is available.")
        else:
            st.caption(f"Replayed {history27_display_time(q['first'],True)} to {history27_display_time(q['last'],True)}. "
                "Only these endpoint marks are represented; no extrapolation to the present.")
            if not q["buys"] and not q["sells"]:st.info("Complete interval evidence, but no virtual entries or exits under this rule. Flat cash is not evidence of strategy effectiveness.")
            st.plotly_chart(replay42_chart(q),use_container_width=True,key="replay42_curve")
            a,b,c,d=st.columns(4)
            card(a,"Ending cash",dec_money(q["cash"]),BLUE,"Fictional USD")
            card(b,"Modeled realized P/L",dec_money(q["realized"]),amount_color(q["realized"]),"Completed virtual exits")
            card(c,"Modeled unrealized P/L",dec_money(q["unrealized"]),amount_color(q["unrealized"]),"Open lots at last endpoint")
            card(d,"Modeled cost drag",dec_money(q["fees_drag"]),GRAY,"Fees and adverse slippage already included")
            st.markdown("**Open virtual lots · last replayed endpoint**")
            if q["positions"]:
                analytics_table([{"Asset":x["asset"],"Entry target (LA)":history27_display_time(x["entry"],True),"Virtual qty":x["qty"],
                    "All-in basis":dec_money(x["basis"]),"Research mark":x["mark"],"Marked value":dec_money(x["value"]),
                    "Modeled unrealized":dec_money(x["unrealized"])} for x in q["positions"]])
            else:st.info("Virtual portfolio is flat at the last replayed endpoint.")
        st.markdown("**Original target coverage and replay**")
        if q["rows"]:
            analytics_table([{"Original target (LA)":history27_display_time(x["target"],True),
                "Sources":f"{x['saved']} / {x['expected']}","Evaluated":f"{x['evaluated']} / {x['expected']}",
                "Evidence":x["evidence"],"Replay":x["status"],"Entries":x["buys"],"Exits":x["sells"],
                "Endpoint (LA)":history27_display_time(x["end"],True),"Marked equity":dec_money(x["equity"]),"Reason":x["reason"]} for x in q["rows"]])
        else:st.info("No opened replay target in the selected market.")
        if q["events"]:
            with st.expander("Inspect exact historical virtual decisions",expanded=False):
                filt=st.selectbox("Decision filter",["All decisions","Virtual entries / exits"],key="replay42_filter")
                rows=[x for x in q["events"] if filt=="All decisions" or x["action"]!="NO CHANGE"]
                if not rows:st.info("No decisions match this filter.")
                else:analytics_table([{"Target (LA)":history27_display_time(x["target"],True),"Asset":x["asset"],
                    "Issued (UTC)":history27_display_time(x["issued"]),"V1 score":x["score"],"V1 / V2":x["v1"]+" / "+x["v2"],
                    "Decision":x["decision"],"Action":x["action"],"Before qty":x["before"],"After qty":x["after"],
                    "Research open":x["price"],"All-in / released basis":dec_money(x["basis"]),"Virtual exit proceeds":dec_money(x["proceeds"]),
                    "Modeled realized":dec_money(x["realized"]),"Cash after":dec_money(x["cash"])} for x in rows])
        st.caption("Fixed retrospective policy per market: $1,500 initial virtual cash; $500 all-in per entry; no adding to held assets; up to three new candidates per original target ranked by V1 score then symbol. "
            "BUY/BUY enters if the entire selected batch is affordable from pre-open cash; SELL/SELL exits the entire virtual lot; disagreement holds. "
            "No same-target sale proceeds fund new entries. Steps 13/30 fee + adverse slippage per side: equity 10 + 5 bp; crypto 25 + 10 bp. No intrabar marks or forced terminal liquidation.")
        st.warning("This is a bounded hypothetical replay of saved research signals, NOT the actual account-specific Step 25/31 selected entry history, Step 14 risk acceptance, realized trading performance or execution authorization. "
            "BTC Macro is excluded. Markets use separate fictional capital; do not pool their returns. Prices are saved research proxies, not quotes/fills; equity-adjusted opens can differ across adjacent saved evaluations. "
            "No gap bridging, reissued targets or assumed zero outcomes. The flat starting boundary moves with the bounded evidence window; results are not continuous all-time virtual performance.")


# Phase 11 Step 43 — durable source checkpoints, reconstructed virtual positions.
DURABLE43_STATE="_alpaca_durable_virtual_replay"
DURABLE43_PAGE=20
DURABLE43_LIMIT=730


class Durable43DB:
    """Fixed service-role RPCs; no broker order adapter, payload or price writes."""
    def __init__(self):
        from strategy_shadow_core import Ledger
        self.ledger=Ledger(journal_secret("SUPABASE_URL"),journal_secret("STRATEGY_SHADOW_SUPABASE_KEY") or journal_secret("SUPABASE_KEY"))
    def _rpc(self,name,body):
        if name not in ("strategy_virtual_replay_read","strategy_virtual_replay_append"):
            raise ValueError("Unknown virtual replay RPC")
        try:
            url=self.ledger.base+"rpc/"+name
            req=Request(url,headers=self.ledger.headers,method="POST",data=json.dumps(body,allow_nan=False,separators=(",",":")).encode())
            with build_opener(NoRedirect()).open(req,timeout=15) as response:
                if response.geturl()!=url:raise ValueError("Unexpected virtual replay response URL")
                data=response.read(MAX_RESPONSE_BYTES+1)
            if len(data)>MAX_RESPONSE_BYTES:raise ValueError("Virtual replay response too large")
            raw=json.loads(data)
            if not isinstance(raw,dict):raise ValueError("Invalid virtual replay response")
            return raw
        except Exception:raise RuntimeError("Virtual replay RPC result unavailable or unconfirmed. Reload; never assume a save.") from None
    def read_page(self,ref,market,offset):
        if (not isinstance(ref,str) or not JOURNAL_REF.fullmatch(ref) or market not in REPLAY42_ASSETS
            or type(offset) is not int or not 0<=offset<=DURABLE43_LIMIT or offset%DURABLE43_PAGE):
            raise ValueError("Invalid virtual replay read scope")
        return self._rpc("strategy_virtual_replay_read",dict(p_account_ref=ref,p_market=market,p_offset=offset))
    def append(self,ref,market,anchor,count,targets):
        if (not isinstance(ref,str) or not JOURNAL_REF.fullmatch(ref) or market not in REPLAY42_ASSETS
            or not isinstance(anchor,datetime) or anchor.tzinfo is None or type(count) is not int or not 0<=count<=DURABLE43_LIMIT
            or not isinstance(targets,tuple) or len(targets)>FWD39_DAYS or count+len(targets)>DURABLE43_LIMIT
            or any(not isinstance(t,datetime) or t.tzinfo is None for t in targets)
            or tuple(sorted(set(targets)))!=targets):
            raise ValueError("Invalid virtual checkpoint proposal")
        r=self._rpc("strategy_virtual_replay_append",dict(p_account_ref=ref,p_market=market,p_anchor=anchor.isoformat(),
            p_expected_count=count,p_targets=[t.isoformat() for t in targets]))
        if (set(r)!={"code","inserted","count"} or r["code"] not in ("RECORDED","ALREADY_RECORDED","STALE_PREVIEW","ANCHOR_MISMATCH","CAPACITY_REVIEW")
            or type(r["inserted"]) is not int or type(r["count"]) is not int or not 0<=r["count"]<=DURABLE43_LIMIT
            or r["inserted"]!=(len(targets) if r["code"]=="RECORDED" else 0)
            or (r["code"]=="RECORDED" and r["count"]!=count+len(targets))):
            raise ValueError("Unconfirmed virtual checkpoint receipt")
        return r


def durable43_page(raw,ref,market,offset,now):
    fields={"account_ref","model","market","as_of","earliest","anchor","anchor_captured_at","count","offset","intervals"}
    if (not isinstance(raw,dict) or set(raw)!=fields or raw["account_ref"]!=ref or raw["model"]!=REPLAY42_MODEL
        or raw["market"]!=market or type(raw["offset"]) is not int or raw["offset"]!=offset
        or type(raw["count"]) is not int or not 0<=raw["count"]<=DURABLE43_LIMIT or offset>raw["count"]):
        raise ValueError("Unexpected virtual checkpoint scope or count")
    asof=planner_timestamp(raw["as_of"])
    if not prep_current_time(asof,now,timedelta(minutes=5)):raise ValueError("Invalid virtual checkpoint read time")
    earliest=planner_timestamp(raw["earliest"]) if raw["earliest"] is not None else None
    anchor=planner_timestamp(raw["anchor"]) if raw["anchor"] is not None else None
    saved=planner_timestamp(raw["anchor_captured_at"]) if raw["anchor_captured_at"] is not None else None
    if (earliest is not None and earliest>asof or (anchor is None)!=(saved is None)
        or anchor is None and raw["count"]!=0
        or anchor is not None and (anchor!=earliest or not anchor<=saved<=asof)):
        raise ValueError("Virtual starting anchor inconsistent")
    rows=raw["intervals"]
    if not isinstance(rows,list) or len(rows)!=min(DURABLE43_PAGE,raw["count"]-offset):
        raise ValueError("Incomplete virtual archive page")
    return dict(asof=asof,earliest=earliest,anchor=anchor,saved=saved,count=raw["count"],rows=rows)


def durable43_restore(db,ref,market):
    """Read all checkpoint IDs in bounded pages; reconstruct from exact Step13 joins.
    No reset, floating mark, partial page or newer snapshot can substitute history.
    """
    first=durable43_page(db.read_page(ref,market,0),ref,market,0,datetime.now(timezone.utc))
    pages=[first]
    for offset in range(DURABLE43_PAGE,first["count"],DURABLE43_PAGE):
        page=durable43_page(db.read_page(ref,market,offset),ref,market,offset,datetime.now(timezone.utc))
        if any(page[k]!=first[k] for k in ("earliest","anchor","saved","count")):
            raise ValueError("Virtual archive changed during paged read; reload")
        pages.append(page)
    assets=REPLAY42_ASSETS[market];items=[];groups=[];checkpoints=[];cursor=first["anchor"]
    for page in pages:
        for row in page["rows"]:
            if not isinstance(row,dict) or set(row)!={"target_day","target","end","complete","captured_at","members"}:
                raise ValueError("Malformed virtual checkpoint")
            day=date.fromisoformat(row["target_day"])
            target,end,complete,captured=(planner_timestamp(row[k]) for k in ("target","end","complete","captured_at"))
            if (target!=cursor or first["saved"] is None or not target<end<complete<=captured<=page["asof"]
                or captured<first["saved"] or (checkpoints and captured<checkpoints[-1]["captured"])):
                raise ValueError("Non-contiguous or invalid virtual archive")
            members=row["members"]
            if (not isinstance(members,list) or len(members)!=len(assets)
                or any(not isinstance(x,dict) or set(x)!={"asset","source","evaluation"} for x in members)
                or {x["asset"] for x in members}!=set(assets)):
                raise ValueError("Incomplete virtual market evidence")
            obs=[];ev=[]
            for x in members:
                if (not isinstance(x["source"],dict) or not isinstance(x["evaluation"],dict)
                    or x["source"].get("symbol")!=x["asset"] or x["evaluation"].get("symbol")!=x["asset"]):
                    raise ValueError("Unmatched virtual source evidence")
                obs.append(x["source"]);ev.append(x["evaluation"])
            src,marks=outcome28_forward_rows(obs,ev,captured)
            for a in assets:
                v=src.get((a,target));e=marks.get((a,day))
                if (v is None or e is None or v["target_day"]!=day or v["end"]!=end or v["complete"]!=complete
                    or v["issued"]+timedelta(seconds=30)>=target or e["stamp"]<fwd39_eligible(v)):
                    raise ValueError("Virtual checkpoint lacks exact timely evaluated source")
                items.append(dict(**v,market=market,evaluation=e,status="EVALUATED",calendar_mismatch=False))
            groups.append(dict(market=market,day=day,open=target,opened=True))
            checkpoints.append(dict(target=target,end=end,complete=complete,captured=captured))
            cursor=end
    if len(checkpoints)!=first["count"]:raise ValueError("Virtual archive size mismatch")
    # Prior equity sessions were admitted by Step39's verified calendar at
    # capture; restoration joins exact immutable timestamps and does not
    # substitute a current calendar for old saved evidence.
    report=dict(items=items,groups=groups,markets=[dict(market=market,calendar="VERIFIED" if market!="Crypto" else "NOT REQUIRED")])
    result=replay42_market(report,market)
    if result["intervals"]!=first["count"] or (checkpoints and result["last"]!=cursor):
        raise ValueError("Archived virtual replay or price boundary failed revalidation")
    return dict(market=market,earliest=first["earliest"],anchor=first["anchor"],anchor_saved=first["saved"],
        count=first["count"],cursor=cursor,checkpoints=checkpoints,report=report,result=result)


def durable43_prepare(archive,current):
    """Only exact next original target may extend the anchored prefix."""
    market=archive["market"];anchor=archive["anchor"] or archive["earliest"];cursor=archive["cursor"] or anchor
    q=dict(anchor=anchor,count=archive["count"],targets=(),status="WAITING",reason=None,preview=archive["result"],can_save=False)
    if anchor is None:
        return {**q,"reason":"No original opened Swing target has been saved yet."}
    if current is None:
        return {**q,"status":"UNAVAILABLE","reason":"Current Step 39 evidence unavailable. Durable history retained; no advance."}
    info=next(x for x in current["markets"] if x["market"]==market)
    if market!="Crypto" and info["calendar"]!="VERIFIED":
        return {**q,"status":"BLOCKED","reason":"Current equity calendar is not verified. No new checkpoint."}
    universe=set(REPLAY42_ASSETS[market])
    groups=sorted((g for g in current["groups"] if g["market"]==market and g["open"]>=cursor),key=lambda x:x["open"])
    if not groups or groups[0]["open"]!=cursor:
        return {**q,"status":"BLOCKED","reason":"Exact next original target is outside or absent from the bounded Step 39 window. No reset or skipped target."}
    if not groups[0]["opened"]:
        return {**q,"reason":"Exact next original target has not opened."}
    groups=[g for g in groups if g["opened"]]
    arrivals=[x for x in current["items"] if x["market"]==market and x["asset"] in universe and x["target"]>=cursor]
    if archive["count"]==0 and not any(x["target"]==anchor for x in arrivals):
        return {**q,"status":"BLOCKED","reason":"Original anchor source not present in the bounded read. No later flat restart."}
    report=dict(items=[*archive["report"]["items"],*arrivals],groups=[*archive["report"]["groups"],*groups],
        markets=archive["report"]["markets"])
    replay=replay42_market(report,market)
    n=archive["count"];old=archive["result"]
    if (replay["intervals"]<n or replay["points"][:len(old["points"])]!=old["points"]
        or replay["events"][:len(old["events"])]!=old["events"]):
        raise ValueError("Virtual preview changed archived prefix")
    targets=tuple(x["target"] for x in replay["rows"] if x["status"]=="REPLAYED" and x["target"]>=cursor)
    if len(targets)!=replay["intervals"]-n or len(targets)>FWD39_DAYS:
        raise ValueError("Inconsistent virtual append proposal")
    if n+len(targets)>DURABLE43_LIMIT:
        return {**q,"status":"BLOCKED","reason":"Durable replay capacity review required. No records removed or reset."}
    can_save=archive["anchor"] is None or bool(targets)
    reason=replay["reason"] or ("Complete source interval(s) available." if targets else "No additional complete interval.")
    return dict(anchor=anchor,count=n,targets=targets,status="READY TO SAVE" if can_save else replay["status"],
        reason=reason,preview=replay,can_save=can_save)


def durable43_load(credentials,market,db=None,*,monitor=False):
    # Only the read path is shared with the restricted scheduled job.
    access=monitor25_read_access if monitor is True else journal_access
    if market not in REPLAY42_ASSETS or not access(credentials):raise ValueError("Desk unavailable")
    started=datetime.now(timezone.utc);flags=fill_audit_flags_off()
    ref=read_paper("journal_identity",*credentials);binding=account_binding(credentials)
    if not isinstance(ref,str) or not JOURNAL_REF.fullmatch(ref):raise ValueError("Invalid paper account")
    db=db if db is not None else Durable43DB()
    archive=durable43_restore(db,ref,market)
    try:source=fwd39_load(credentials,monitor=True) if monitor is True else fwd39_load(credentials)
    except Exception:source=None
    if source is not None and (source.get("ref")!=ref or source.get("binding")!=binding):
        raise ValueError("Current source account scope changed")
    proposal=durable43_prepare(archive,source["report"] if source is not None else None)
    if read_paper("journal_identity",*credentials)!=ref or not access(credentials):raise ValueError("Desk account changed")
    finished=datetime.now(timezone.utc)
    if not risk_snapshot_fresh(started,finished,finished):raise ValueError("Virtual review expired")
    return dict(binding=binding,ref=ref,market=market,started=started,finished=finished,
        flags_off=flags is True and fill_audit_flags_off() is True,archive=archive,proposal=proposal)


def durable43_signature(h):
    p=h["proposal"]
    return h["ref"],h["market"],p["anchor"],p["count"],p["targets"]


def durable43_contains(h,proposal):
    a=h["archive"]
    return a["anchor"]==proposal["anchor"] and set(proposal["targets"])<={x["target"] for x in a["checkpoints"]}


def durable43_save(preview,credentials,confirmed,db=None):
    if (confirmed is not True or not isinstance(preview,dict) or not journal_access(credentials)
        or preview.get("binding")!=account_binding(credentials) or preview.get("flags_off") is not True
        or fill_audit_flags_off() is not True or not preview["proposal"]["can_save"]
        or not risk_snapshot_fresh(preview.get("started"),preview.get("finished"),datetime.now(timezone.utc))):
        raise ValueError("Fresh confirmed virtual checkpoint review required")
    db=db if db is not None else Durable43DB();p=preview["proposal"]
    fresh=durable43_load(credentials,preview["market"],db)
    if fresh["ref"]!=preview["ref"] or fresh["flags_off"] is not True:raise ValueError("Virtual checkpoint account or safety flags changed")
    if durable43_contains(fresh,p):
        return {**fresh,"save_code":"ALREADY_RECORDED"}
    if (durable43_signature(fresh)!=durable43_signature(preview) or not fresh["proposal"]["can_save"]
        or not journal_access(credentials) or fill_audit_flags_off() is not True):
        raise ValueError("Checkpoint proposal changed. Refresh and confirm again.")
    receipt=db.append(fresh["ref"],fresh["market"],p["anchor"],p["count"],p["targets"])
    if receipt["code"] not in ("RECORDED","ALREADY_RECORDED"):
        raise ValueError("Checkpoint append blocked: "+receipt["code"]+". Reload before another review.")
    # Never trust a success receipt alone. Read and replay the durable chain.
    verified=durable43_load(credentials,preview["market"],db)
    if (verified["ref"]!=preview["ref"] or not durable43_contains(verified,p)
        or verified["archive"]["count"]<receipt["count"]):
        raise ValueError("Virtual checkpoint receipt unconfirmed. Reload; no automatic retry.")
    return {**verified,"save_code":receipt["code"]}


def show_durable_virtual_portfolio(credentials):
    with st.expander("Step 43 · Durable Swing virtual portfolio (RESEARCH ONLY)",expanded=False):
        st.caption("Account-scoped append-only original interval identities. Saved virtual cash, lots, receipt history and returns are deterministically reconstructed from the immutable Step 13 sources using Step 42's unchanged policy. No broker orders or actual holdings.")
        st.caption("Step 44 · The separately enabled scheduled monitor can append eligible intervals for an existing manually saved anchor. Check GitHub Actions for actual run receipts; loading here does not trigger the job.")
        market=st.selectbox("Durable virtual market",list(REPLAY42_ASSETS),key="durable43_market")
        if st.button("Load durable portfolio / preview next checkpoints",use_container_width=True,key="durable43_load"):
            st.session_state.pop(DURABLE43_STATE,None)
            try:
                with st.spinner("Reconstructing saved virtual history and validating exact next source intervals…"):
                    st.session_state[DURABLE43_STATE]=durable43_load(credentials,market)
            except Exception:st.error("Durable replay unavailable or inconsistent. Check the Step 43 migration and source evidence. No write attempted.")
        h=st.session_state.get(DURABLE43_STATE);now=datetime.now(timezone.utc)
        if (not isinstance(h,dict) or h.get("binding")!=account_binding(credentials) or h.get("market")!=market
            or not journal_access(credentials) or not risk_snapshot_fresh(h.get("started"),h.get("finished"),now)):
            st.session_state.pop(DURABLE43_STATE,None);st.info("Load this market. No automatic requests, writes or resets.");return
        a=h["archive"];p=h["proposal"];r=a["result"]
        if h.get("save_code"):st.success("Checkpoint history recorded and reverified." if h["save_code"]=="RECORDED" else "Exact checkpoint history already recorded and reverified; no duplicate.")
        c1,c2,c3,c4=st.columns(4)
        card(c1,"Starting anchor","SAVED" if a["anchor"] else "NOT SAVED",GREEN if a["anchor"] else GRAY,
            history27_display_time(a["anchor"] or a["earliest"],True))
        card(c2,"Durable intervals",str(a["count"]),BLUE,"Immutable checkpoint identities")
        card(c3,"Marked virtual equity",dec_money(r["equity"]),BLUE if r["equity"] is not None else GRAY,"Saved endpoint only; not live equity")
        card(c4,"Strategy execution","DISABLED",RED,"No actual ownership or order route")
        st.caption(f"Read {history27_display_time(h['started'],True)} – {history27_display_time(h['finished'],True)}. "
            f"Maximum {DURABLE43_LIMIT} checkpoint intervals per market in this version; no deletion/rollover. Five-minute interactive expiry.")
        st.markdown("**Next checkpoint preview (not yet saved)**")
        tone=GREEN if p["can_save"] else RED if p["status"]=="BLOCKED" else AMBER
        card(st,"Checkpoint proposal",p["status"],tone,
            f"{len(p['targets'])} additional contiguous interval(s)" + (" · new fixed starting anchor" if a["anchor"] is None and p["can_save"] else ""))
        if p["reason"]:st.caption(p["reason"])
        if p["targets"]:
            st.caption(f"Proposed original targets: {history27_display_time(p['targets'][0],True)} through {history27_display_time(p['targets'][-1],True)}. "
                f"Preview equity {dec_money(p['preview']['equity'])} is not saved equity.")
        flags=h["flags_off"] and fill_audit_flags_off()
        if not flags:st.warning("Both paper execution flags must be explicitly OFF at review and confirmation before saving virtual checkpoints.")
        if p["can_save"] and flags:
            confirm=st.checkbox("Confirm saving only these fictional replay checkpoint identities",key="durable43_confirm_"+h["started"].isoformat())
            if st.button("Save confirmed virtual checkpoints",disabled=not confirm,use_container_width=True,key="durable43_save"):
                try:
                    with st.spinner("Rechecking the exact proposal, appending virtual checkpoints and verifying durable history…"):
                        st.session_state[DURABLE43_STATE]=durable43_save(h,credentials,confirm)
                except Exception:
                    st.session_state.pop(DURABLE43_STATE,None);st.error("Checkpoint save blocked or unconfirmed. Load again to verify the durable state; no automatic retry.");return
                st.rerun()
        if a["count"]:
            st.markdown("**Durable virtual account · saved endpoints**")
            st.caption(f"Original flat start {history27_display_time(a['anchor'],True)} · last saved endpoint {history27_display_time(r['last'],True)}.")
            st.plotly_chart(replay42_chart(r),use_container_width=True,key="durable43_curve")
            b1,b2,b3,b4=st.columns(4)
            card(b1,"Ending virtual cash",dec_money(r["cash"]),BLUE,"Saved endpoint")
            card(b2,"Modeled realized P/L",dec_money(r["realized"]),amount_color(r["realized"]),"Virtual exits")
            card(b3,"Modeled unrealized P/L",dec_money(r["unrealized"]),amount_color(r["unrealized"]),"Virtual open lots")
            card(b4,"Modeled cost drag",dec_money(r["fees_drag"]),GRAY,"Already reflected in virtual equity")
            st.caption(f"Modeled return {r['return_pct']:+.2f}% · endpoint drawdown {r['drawdown']:+.2f}% · {r['buys']} virtual entries / {r['sells']} full exits.")
            if r["positions"]:
                analytics_table([{"Asset":x["asset"],"Original entry (LA)":history27_display_time(x["entry"],True),
                    "Virtual qty":x["qty"],"Basis":dec_money(x["basis"]),"Last saved mark":x["mark"],"Marked value":dec_money(x["value"])} for x in r["positions"]])
            else:st.info("Durable virtual portfolio is flat at the saved endpoint.")
            st.markdown("**Durable virtual transaction history (latest 60)**")
            receipts=[x for x in r["events"] if x["action"]!="NO CHANGE"]
            if receipts:analytics_table([{"Original target (LA)":history27_display_time(x["target"],True),"Asset":x["asset"],
                "Virtual receipt":x["action"],"Research open":x["price"],"Virtual qty":x["qty"],
                "Basis":dec_money(x["basis"]),"Proceeds":dec_money(x["proceeds"]),"Modeled realized":dec_money(x["realized"]),
                "Cash after":dec_money(x["cash"])} for x in receipts[-60:][::-1]])
            else:st.info("No virtual receipts in saved intervals.")
            with st.expander("Saved interval identities (latest 60)",expanded=False):
                analytics_table([{"Original target (LA)":history27_display_time(x["target"],True),"Endpoint (LA)":history27_display_time(x["end"],True),
                    "Checkpoint captured (LA)":history27_display_time(x["captured"],True)} for x in a["checkpoints"][-60:][::-1]])
        else:st.info("No saved completed interval yet. No virtual return, positions or balance performance inferred.")
        st.warning("Virtual-only capture (manual confirmation or separately enabled scheduled monitor). One permanent manually initialized anchor per market is the earliest opened original Swing source available in Step 13; no flat restart if an interval is missing. "
            "The database stores only immutable identities, not real lots, broker prices or duplicated P/L. Equity calendar validation is required before every new checkpoint proposal; saved history is reconstructed from exact joined sources. "
            "Step 42 pricing, fixed cash/entry rules and separate market portfolios remain unchanged. Scheduled advancement is research-only; no actual strategy selection, order or ownership authority.")


# Phase 11 Step 45 — independent, read-only durable virtual accounting audit.
AUDIT45_STATE="_alpaca_durable_virtual_audit"


class Audit45ReadDB(Durable43DB):
    """The Step 45 adapter only admits the existing read RPC, never append."""
    def _rpc(self,name,body):
        if name!="strategy_virtual_replay_read":raise ValueError("Audit is read only")
        return super()._rpc(name,body)


class Audit45Mismatch(ValueError):
    def __init__(self,code,target=None):
        self.code=code;self.target=target
        super().__init__(code)


def audit45_require(condition,code,target=None):
    if not condition:raise Audit45Mismatch(code,target)


def audit45_match(actual,expected):
    """Exact discrete fields; compare finite Decimals before display rounding."""
    if isinstance(expected,Decimal):
        return (isinstance(actual,Decimal) and actual.is_finite() and expected.is_finite()
            and abs(actual-expected)<=Decimal("1e-35")*max(Decimal(1),abs(expected)))
    return type(actual) is type(expected) and actual==expected


def audit45_fields(actual,expected,code,target=None):
    audit45_require(isinstance(actual,dict) and all(k in actual and audit45_match(actual[k],v)
        for k,v in expected.items()),code,target)


def audit45_reconcile(archive):
    """Independently audit the actual Step 43 result, using its exact Step 13 joins.

    This is a second arithmetic/decision calculation, NOT replay42_market or
    strategy_decision_review calling itself. No fresh prices, actual holdings,
    account orders, future evidence or prior unsaved proposals enter the audit.
    """
    market=archive["market"];assets=REPLAY42_ASSETS[market]
    anchor=archive["anchor"];anchor_saved=archive["anchor_saved"];count=archive["count"]
    checkpoints=archive["checkpoints"];report=archive["report"];r=archive["result"]
    audit45_require(type(count) is int and 0<=count<=DURABLE43_LIMIT and len(checkpoints)==count
        and len(report["groups"])==count and len(report["items"])==count*len(assets)
        and r["market"]==market and r["intervals"]==count and r["starting"]==Decimal(1500)
        and r["expected"]==len(assets), "ARCHIVE_SHAPE")
    base=dict(market=market,anchor=anchor,anchor_saved=anchor_saved,count=count,checked=0,
        decisions=0,entries=0,exits=0,rows=[],latest_capture=None,last=None,
        cash=None,basis=None,market_value=None,equity=None,realized=None,unrealized=None,
        fee=None,slippage=None,drag=None,drawdown=None,from_start=None)
    audit45_require((anchor is None)==(anchor_saved is None) and archive["cursor"]==(checkpoints[-1]["end"] if count else anchor)
        and (anchor is None or (anchor==archive["earliest"] and anchor<=anchor_saved)), "ANCHOR_IDENTITY")
    if not count:
        audit45_require(not r["rows"] and not r["events"] and not r["points"] and not r["positions"]
            and r["buys"]==r["sells"]==0 and all(r[k] is None for k in
                ("first","last","cash","equity","realized","unrealized","fees_drag","return_pct","drawdown")),
            "EMPTY_ARCHIVE_NOT_EMPTY")
        return {**base,"status":"COLLECTING" if anchor else "ANCHOR REQUIRED",
            "reason":"No completed durable interval to audit." if anchor else "No manually initialized anchor."}

    audit45_require(anchor is not None and r["status"]=="REPLAYED" and r["stop"] is None
        and len(r["rows"])==count and len(r["points"])==count+1
        and len(r["events"])==count*len(assets),"REPLAY_COVERAGE")
    originals={}
    for x in report["items"]:
        key=(x["target"],x["asset"])
        audit45_require(x["market"]==market and x["asset"] in assets and key not in originals,
            "SOURCE_IDENTITY",x["target"])
        originals[key]=x

    with localcontext() as ctx:
        ctx.prec=60
        zero=Decimal(0);initial=Decimal(1500);budget=Decimal(500)
        fee_rate,slip_rate=(Decimal(".0025"),Decimal(".001")) if market=="Crypto" else (Decimal(".001"),Decimal(".0005"))
        cash=initial;lots={};realized=zero;fee_total=zero;slip_total=zero;peak=initial;max_dd=zero
        entries=exits=0;cursor=anchor;prev_prices=None;prev_capture=anchor_saved;rows=[]
        # Exact starting point; the empty archive never gets a fictional mark.
        audit45_fields(r["points"][0],dict(stamp=anchor,cash=initial,equity=initial,drawdown=zero),"INITIAL_POINT",anchor)
        for i,cp in enumerate(checkpoints):
            target,end,complete,captured=(cp[k] for k in ("target","end","complete","captured"))
            group=report["groups"][i]
            audit45_require(target==cursor and target<end<complete<=captured and prev_capture<=captured
                and group["market"]==market and group["open"]==target and group["opened"] is True,
                "CHECKPOINT_CHAIN",target)
            by={}
            for asset in assets:
                x=originals.get((target,asset))
                audit45_require(x is not None,"SOURCE_COVERAGE",target)
                e=x["evaluation"]
                audit45_require(x["status"]=="EVALUATED" and x["calendar_mismatch"] is False
                    and x["target_day"]==group["day"] and x["end"]==end and x["complete"]==complete
                    and x["issued"]+timedelta(seconds=30)<target and isinstance(e,dict)
                    and fwd39_eligible(x)<=e["stamp"]<=captured and complete<=e["stamp"]
                    and all(isinstance(e[k],Decimal) and e[k].is_finite() and e[k]>zero for k in ("start","end"))
                    and x["v1"] in ("BUY","HOLD","SELL") and x["v2"] in ("BUY","HOLD","SELL")
                    and type(x["score"]) is int,"TIMELY_EXACT_EVIDENCE",target)
                by[asset]=x
            starts={asset:by[asset]["evaluation"]["start"] for asset in assets}
            ends={asset:by[asset]["evaluation"]["end"] for asset in assets}
            audit45_require(prev_prices is None or starts==prev_prices,"BOUNDARY_PRICES",target)
            initial_owned=set(lots);pre_cash=cash
            agreements={asset:"ENTRY" if by[asset]["v1"]==by[asset]["v2"]=="BUY"
                else "EXIT" if by[asset]["v1"]==by[asset]["v2"]=="SELL" else "NEUTRAL" for asset in assets}
            candidates=sorted([asset for asset in assets if asset not in initial_owned and agreements[asset]=="ENTRY"],
                key=lambda asset:(-by[asset]["score"],asset))[:3]
            batch_funded=pre_cash>=budget*len(candidates)
            # Independent fixed policy, including prior cash and NO ADD/SHORT.
            decisions={}
            for asset,signal in agreements.items():
                if asset in initial_owned:
                    decision={"ENTRY":"HOLD_NO_ADD","EXIT":"EXIT_REVIEW","NEUTRAL":"HOLD_REVIEW"}[signal]
                elif signal=="EXIT":decision="WAIT_NO_POSITION"
                elif signal=="NEUTRAL":decision="WAIT_NO_SIGNAL"
                elif asset not in candidates:decision="WAIT_SLOT_LIMIT"
                elif not batch_funded:decision="BLOCK_ENTRY_RISK"
                else:decision="ENTRY_REVIEW"
                decisions[asset]=decision
            order=[asset for asset in assets if decisions[asset]=="EXIT_REVIEW"]+candidates
            order += [asset for asset in assets if asset not in order]
            in_count=out_count=0;interval_fee=interval_slip=zero;period_real=zero
            for j,asset in enumerate(order):
                x=by[asset];decision=decisions[asset];p=starts[asset];before=lots.get(asset,{}).get("qty",zero)
                qty=basis=proceeds=pnl=receipt_price=None;action="NO CHANGE"
                if decision=="ENTRY_REVIEW":
                    audit45_require(asset not in lots and cash>=budget,"ENTRY_CASH_OR_LOT",target)
                    qty=budget/(p*(1+slip_rate)*(1+fee_rate));basis=budget;receipt_price=p
                    raw_notional=qty*p;slippage=raw_notional*slip_rate
                    commission=(raw_notional+slippage)*fee_rate
                    interval_slip+=slippage;interval_fee+=commission
                    audit45_require(audit45_match(raw_notional+slippage+commission,budget),"ENTRY_COST_DECOMPOSITION",target)
                    cash-=budget;lots[asset]=dict(asset=asset,qty=qty,basis=basis,entry=target)
                    entries+=1;in_count+=1;action="VIRTUAL ENTRY"
                elif decision=="EXIT_REVIEW":
                    audit45_require(asset in lots,"EXIT_WITHOUT_LOT",target)
                    lot=lots.pop(asset);qty=lot["qty"];basis=lot["basis"];receipt_price=p
                    raw_notional=qty*p;slippage=raw_notional*slip_rate
                    commission=(raw_notional-slippage)*fee_rate
                    interval_slip+=slippage;interval_fee+=commission
                    proceeds=raw_notional*(1-slip_rate)*(1-fee_rate);pnl=proceeds-basis
                    audit45_require(audit45_match(raw_notional-slippage-commission,proceeds),"EXIT_COST_DECOMPOSITION",target)
                    cash+=proceeds;realized+=pnl;period_real+=pnl
                    exits+=1;out_count+=1;action="VIRTUAL EXIT"
                after=lots.get(asset,{}).get("qty",zero)
                event=r["events"][i*len(assets)+j]
                audit45_fields(event,dict(target=target,asset=asset,issued=x["issued"],score=x["score"],
                    signal=agreements[asset],v1=x["v1"],v2=x["v2"],decision=decision,action=action,
                    before=before,after=after,price=receipt_price,qty=qty,basis=basis,proceeds=proceeds,
                    realized=pnl,cash=cash),"DECISION_OR_RECEIPT",target)
                audit45_require(cash>=zero and all(lot["qty"]>zero and lot["basis"]==budget for lot in lots.values()),
                    "CASH_OR_POSITION_INVARIANT",target)

            fee_total+=interval_fee;slip_total+=interval_slip
            basis_total=sum((lot["basis"] for lot in lots.values()),zero)
            marked_value=sum((lot["qty"]*ends[a] for a,lot in lots.items()),zero)
            unrealized=marked_value-basis_total;equity=cash+marked_value
            audit45_require(audit45_match(cash+basis_total,initial+realized)
                and audit45_match(equity,initial+realized+unrealized)
                and equity>zero,"CAPITAL_OR_MARKED_PNL",target)
            peak=max(peak,equity);max_dd=min(max_dd,(equity/peak-1)*100)
            audit45_fields(r["rows"][i],dict(target=target,end=end,saved=len(assets),evaluated=len(assets),
                expected=len(assets),status="REPLAYED",evidence="ELIGIBLE",buys=in_count,sells=out_count,
                cash=cash,equity=equity),"INTERVAL_TOTALS",target)
            audit45_fields(r["points"][i+1],dict(stamp=end,equity=equity,cash=cash,drawdown=max_dd),"ENDPOINT_POINT",target)
            latest_eval=max(x["evaluation"]["stamp"] for x in by.values())
            rows.append(dict(target=target,end=end,captured=captured,latest_eval=latest_eval,decisions=len(assets),
                entries=in_count,exits=out_count,cash=cash,basis=basis_total,marked_value=marked_value,equity=equity,
                realized=period_real,unrealized=unrealized,fee=interval_fee,slip=interval_slip,drawdown=max_dd))
            cursor=end;prev_prices=ends;prev_capture=captured

        final_lots=sorted(lots.values(),key=lambda v:v["asset"])
        audit45_require(len(r["positions"])==len(final_lots),"FINAL_LOT_COUNT",cursor)
        for actual,lot in zip(r["positions"],final_lots):
            mark=prev_prices[lot["asset"]];value=lot["qty"]*mark
            audit45_fields(actual,{**lot,"mark":mark,"value":value,"unrealized":value-lot["basis"]},"FINAL_LOT_MARK",cursor)
        drag=fee_total+slip_total;ret=(equity/initial-1)*100
        audit45_fields(r,dict(first=anchor,last=cursor,buys=entries,sells=exits,cash=cash,equity=equity,
            realized=realized,unrealized=unrealized,fees_drag=drag,return_pct=ret,drawdown=max_dd),
            "FINAL_ACCOUNT_TOTALS",cursor)
        return {**base,"status":"RECONCILED","reason":"All captured intervals and event-level accounting match.",
            "checked":count,"decisions":count*len(assets),"entries":entries,"exits":exits,"rows":rows,
            "latest_capture":prev_capture,"last":cursor,"cash":cash,"basis":basis_total,"market_value":marked_value,
            "equity":equity,"realized":realized,"unrealized":unrealized,"fee":fee_total,"slippage":slip_total,
            "drag":drag,"drawdown":max_dd,"from_start":ret}


def audit45_load(credentials,db=None):
    """Independent bounded read; one failing market does not hide the other."""
    if not journal_access(credentials):raise ValueError("Desk access expired")
    started=datetime.now(timezone.utc);binding=account_binding(credentials)
    ref=read_paper("journal_identity",*credentials)
    if not isinstance(ref,str) or not JOURNAL_REF.fullmatch(ref):raise ValueError("Unknown paper account")
    db=db if db is not None else Audit45ReadDB();markets=[]
    for market in REPLAY42_ASSETS:
        if read_paper("journal_identity",*credentials)!=ref or not journal_access(credentials):
            raise ValueError("Audit account or access changed")
        try:
            archive=durable43_restore(db,ref,market)
        except Exception:
            markets.append(dict(market=market,status="EVIDENCE UNAVAILABLE / INVALID",reason="Step 43 history could not be fully revalidated.",count=None))
            continue
        try:
            markets.append(audit45_reconcile(archive))
        except Audit45Mismatch as exc:
            markets.append(dict(market=market,status="DISCREPANCY",reason=exc.code,count=archive["count"],target=exc.target))
        except Exception:
            markets.append(dict(market=market,status="DISCREPANCY",reason="AUDIT_STRUCTURE_OR_CALCULATION",count=archive["count"]))
    if read_paper("journal_identity",*credentials)!=ref or not journal_access(credentials) or account_binding(credentials)!=binding:
        raise ValueError("Audit account or access changed")
    finished=datetime.now(timezone.utc)
    if not risk_snapshot_fresh(started,finished,finished):raise ValueError("Audit review expired")
    return dict(binding=binding,ref=ref,started=started,finished=finished,markets=markets)


def show_virtual_accounting_audit(credentials):
    with st.expander("Step 45 · Durable virtual accounting audit (READ ONLY)",expanded=False):
        st.caption("Independent per-event accounting from exact saved Step 13 prices and signals versus the Step 43 reconstructed ledger. Separate markets; no unsaved intervals, job triggers or database writes.")
        if st.button("Load / refresh virtual accounting audit",key="audit45_load",use_container_width=True):
            st.session_state.pop(AUDIT45_STATE,None)
            try:
                with st.spinner("Revalidating durable history and independently reconciling both market ledgers…"):
                    st.session_state[AUDIT45_STATE]=audit45_load(credentials)
            except Exception:st.error("Virtual accounting audit unavailable. Refresh authorized account access and retry; no writes attempted.")
        h=st.session_state.get(AUDIT45_STATE)
        if (not isinstance(h,dict) or h.get("binding")!=account_binding(credentials) or not journal_access(credentials)
            or not risk_snapshot_fresh(h.get("started"),h.get("finished"),datetime.now(timezone.utc))):
            st.session_state.pop(AUDIT45_STATE,None);st.info("Load the saved portfolio audit. No background requests.");return
        markets=h["markets"];cols=st.columns(3)
        for i,q in enumerate(markets):
            status=q["status"];tone=GREEN if status=="RECONCILED" else AMBER if status in ("COLLECTING","ANCHOR REQUIRED") else RED
            detail=(f"{q['checked']} / {q['count']} saved intervals · {q['entries']+q['exits']} virtual receipts"
                if status=="RECONCILED" else q["reason"] if status in ("COLLECTING","ANCHOR REQUIRED") else "Audit not established")
            card(cols[i],q["market"]+" accounting",status,tone,detail)
        card(cols[2],"Strategy execution","DISABLED",RED,"Research-only; no order or ownership route")
        st.caption(f"Read {history27_display_time(h['started'],True)} – {history27_display_time(h['finished'],True)}. Separate non-atomic market reads, five-minute expiry. Audit uses endpoints only and cannot establish scheduler identity, trade execution, or strategy effectiveness.")
        analytics_table([{"Market":q["market"],"Audit status":q["status"],"Saved intervals":q.get("count"),
            "Audited decisions":q.get("decisions") if q["status"]=="RECONCILED" else None,
            "Virtual entries":q.get("entries") if q["status"]=="RECONCILED" else None,
            "Virtual exits":q.get("exits") if q["status"]=="RECONCILED" else None,
            "Last saved endpoint (LA)":history27_display_time(q.get("last"),True),
            "Last checkpoint capture (LA)":history27_display_time(q.get("latest_capture"),True),
            "Detail":q["reason"]} for q in markets])
        market=st.selectbox("Inspect audited virtual market",list(REPLAY42_ASSETS),key="audit45_market")
        q=next(x for x in markets if x["market"]==market)
        if q["status"]!="RECONCILED":
            if q["status"] in ("COLLECTING","ANCHOR REQUIRED"):
                st.info("No completed saved interval yet. No accounting or performance metrics inferred.")
            else:
                st.error("Audit blocked: "+q["reason"]+(f" · target {history27_display_time(q['target'],True)}" if q.get("target") else "")+". No partial balances presented as reconciled.")
            return
        if q["entries"]+q["exits"]==0:
            st.info("Saved flat intervals and no-change decisions reconcile. No virtual transaction receipts yet; actual entry/exit accounting has not been exercised by these saved records.")
        else:
            st.success("Saved virtual decisions, receipts, position marks, cost decomposition and account totals reconcile.")
        a,b,c,d=st.columns(4)
        card(a,"Virtual cash",dec_money(q["cash"]),BLUE,"Last audited endpoint")
        card(b,"Open lot basis",dec_money(q["basis"]),BLUE,"Fictional all-in cost")
        card(c,"Open lot marked value",dec_money(q["market_value"]),BLUE,"Saved research marks")
        card(d,"Reconciled equity",dec_money(q["equity"]),GREEN,"Cash + marked value")
        a,b,c,d=st.columns(4)
        card(a,"Realized virtual P/L",dec_money(q["realized"]),amount_color(q["realized"]),"Full hypothetical exits")
        card(b,"Unrealized virtual P/L",dec_money(q["unrealized"]),amount_color(q["unrealized"]),"Still-open lots")
        card(c,"Modeled fees",dec_money(q["fee"]),GRAY,"Entry and exit commissions")
        card(d,"Modeled slippage",dec_money(q["slippage"]),GRAY,"Entry and exit adverse marks")
        st.caption(f"Cost drag {dec_money(q['drag'])} = modeled fees + modeled slippage (already reflected in equity). "
            f"Modeled return {q['from_start']:+.2f}% · worst saved-endpoint drawdown {q['drawdown']:+.2f}%.")
        st.markdown("**Reconciled checkpoint accounting · latest 60 of all audited intervals**")
        analytics_table([{"Original target (LA)":history27_display_time(x["target"],True),
            "Research endpoint (LA)":history27_display_time(x["end"],True),
            "Last evaluation saved (LA)":history27_display_time(x["latest_eval"],True),
            "Checkpoint captured (LA)":history27_display_time(x["captured"],True),"Decisions":x["decisions"],
            "Entries":x["entries"],"Exits":x["exits"],"Cash":dec_money(x["cash"]),"Open basis":dec_money(x["basis"]),
            "Marked value":dec_money(x["marked_value"]),"Equity":dec_money(x["equity"]),
            "Interval fees":dec_money(x["fee"]),"Interval slippage":dec_money(x["slip"]),
            "Interval realized P/L":dec_money(x["realized"]),"Endpoint unrealized P/L":dec_money(x["unrealized"])}
            for x in q["rows"][-60:][::-1]])
        st.warning("Reconciliation is an arithmetic and saved-source consistency check of the Step 42 model, not evidence of actual fills, independently verified market prices, statistical edge or execution readiness. Capture time alone does not identify an automated versus manual write.")


# Phase 11 Step 46 — audited continuous virtual performance comparison.
COMP46_STATE="_alpaca_durable_virtual_comparison"


def compare46_market(archive):
    """Compare the exact durable, audited path to fixed same-market benchmarks.

    Passive takes fractional equal-dollar lots at the FIRST original saved
    target, incurs the same entry-side costs, then never rebalances or sells.
    Cash remains unchanged. No prediction or later price influences allocation.
    All three are marked at identical saved endpoints, not at current quotes.
    """
    market=archive["market"];assets=REPLAY42_ASSETS[market]
    audit=audit45_reconcile(archive)
    count=audit["count"]
    if audit["status"]!="RECONCILED":
        return dict(market=market,status=audit["status"],reason=audit["reason"],count=count,
            entries=None,exits=None,points=[],holdings=[])
    r=archive["result"];items=archive["report"]["items"];checkpoints=archive["checkpoints"]
    # Audit and comparison must consume the SAME complete reconstructed history,
    # not a previously cached audit from another time/account.
    if (count<1 or audit["checked"]!=count or len(audit["rows"])!=count
        or len(checkpoints)!=count or len(r["points"])!=count+1 or len(items)!=count*len(assets)):
        raise ValueError("Aligned comparison lacks audited saved evidence")
    by={(x["target"],x["asset"]):x for x in items}
    if len(by)!=len(items):raise ValueError("Duplicate comparison source")
    with localcontext() as ctx:
        ctx.prec=60
        initial=Decimal("1500");zero=Decimal(0);one=Decimal(1);hundred=Decimal(100)
        budget=initial/len(assets)
        fee,slip=(Decimal(".0025"),Decimal(".001")) if market=="Crypto" else (Decimal(".001"),Decimal(".0005"))
        anchor=archive["anchor"];first=checkpoints[0]["target"]
        if anchor!=first:raise ValueError("Comparison anchor mismatch")
        # Fractional equal dollar allocations over the entire fixed Swing
        # universe. A rational budget may repeat (9 equity assets); keep high
        # precision rather than cent-rounding or silently excluding a member.
        prices={a:by[(first,a)]["evaluation"]["start"] for a in assets}
        if any(not isinstance(p,Decimal) or not p.is_finite() or p<=zero for p in prices.values()):
            raise ValueError("Invalid passive start price")
        quantities={a:budget/(prices[a]*(one+slip)*(one+fee)) for a in assets}
        raw=sum((quantities[a]*prices[a] for a in assets),zero)
        passive_cost=initial-raw  # entry-only total adverse slippage + commission
        if passive_cost<zero or not audit45_match(raw*(one+slip)*(one+fee),initial):
            raise ValueError("Passive starting capital does not reconcile")
        points=[dict(stamp=anchor,strategy=initial,passive=initial,cash=initial,strategy_ret=zero,
            passive_ret=zero,gap=zero,strategy_dd=zero,passive_dd=zero)]
        strat_peak=passive_peak=initial;strat_worst=passive_worst=zero;last=anchor;last_prices=prices
        for i,cp in enumerate(checkpoints):
            target,end=cp["target"],cp["end"]
            ap=audit["rows"][i];rp=r["points"][i+1]
            if (target!=last or ap["target"]!=target or ap["end"]!=end or rp["stamp"]!=end
                or not audit45_match(ap["equity"],rp["equity"])):
                raise ValueError("Comparison endpoints not aligned")
            starts={a:by[(target,a)]["evaluation"]["start"] for a in assets}
            if starts!=last_prices:raise ValueError("Comparison price boundary mismatch")
            end_prices={a:by[(target,a)]["evaluation"]["end"] for a in assets}
            if any(not p.is_finite() or p<=zero for p in end_prices.values()):
                raise ValueError("Invalid passive endpoint price")
            passive=sum((quantities[a]*end_prices[a] for a in assets),zero)
            strategy=ap["equity"]  # independently reconciled value
            if strategy<=zero or passive<=zero:raise ValueError("Invalid comparison endpoint equity")
            strat_peak=max(strat_peak,strategy);passive_peak=max(passive_peak,passive)
            strat_worst=min(strat_worst,(strategy/strat_peak-one)*hundred)
            passive_worst=min(passive_worst,(passive/passive_peak-one)*hundred)
            # Signed percentage-point gap uses common fixed initial capital,
            # not the ratio of strategy return to a possibly zero baseline.
            sr=(strategy/initial-one)*hundred;pr=(passive/initial-one)*hundred
            points.append(dict(stamp=end,strategy=strategy,passive=passive,cash=initial,
                strategy_ret=sr,passive_ret=pr,gap=sr-pr,strategy_dd=strat_worst,passive_dd=passive_worst))
            last=end;last_prices=end_prices
        if last!=audit["last"] or not audit45_match(strat_worst,audit["drawdown"]):
            raise ValueError("Comparison end or drawdown differs from audit")
        holdings=[dict(asset=a,budget=budget,start=prices[a],mark=last_prices[a],qty=quantities[a],
            value=quantities[a]*last_prices[a]) for a in assets]
        if not audit45_match(sum((x["value"] for x in holdings),zero),points[-1]["passive"]):
            raise ValueError("Passive ending holdings do not reconcile")
        return dict(market=market,status="ALIGNED",reason="All saved intervals audited; identical mark endpoints.",
            count=count,entries=audit["entries"],exits=audit["exits"],anchor=anchor,last=last,
            latest_capture=audit["latest_capture"],points=points,holdings=holdings,passive_cost=passive_cost,
            strategy_cost=audit["drag"],strategy_open_value=audit["market_value"])


def compare46_load(credentials,db=None):
    """Market-isolated on-demand read, using the restricted Step45 RPC adapter."""
    if not journal_access(credentials):raise ValueError("Desk access expired")
    started=datetime.now(timezone.utc);binding=account_binding(credentials)
    ref=read_paper("journal_identity",*credentials)
    if not isinstance(ref,str) or not JOURNAL_REF.fullmatch(ref):raise ValueError("Unknown paper account")
    db=db if db is not None else Audit45ReadDB();markets=[]
    for market in REPLAY42_ASSETS:
        if read_paper("journal_identity",*credentials)!=ref or not journal_access(credentials):
            raise ValueError("Comparison account or access changed")
        try:archive=durable43_restore(db,ref,market)
        except Exception:
            markets.append(dict(market=market,status="BLOCKED",reason="Durable evidence unavailable or invalid.",count=None))
            continue
        try:
            markets.append(compare46_market(archive))
        except Audit45Mismatch as exc:
            markets.append(dict(market=market,status="BLOCKED",reason="Accounting audit discrepancy: "+exc.code,count=archive["count"]))
        except Exception:
            markets.append(dict(market=market,status="BLOCKED",reason="Saved alignment or calculation could not be verified.",count=archive["count"]))
    if read_paper("journal_identity",*credentials)!=ref or not journal_access(credentials) or account_binding(credentials)!=binding:
        raise ValueError("Comparison account or access changed")
    finished=datetime.now(timezone.utc)
    if not risk_snapshot_fresh(started,finished,finished):raise ValueError("Comparison review expired")
    return dict(binding=binding,ref=ref,started=started,finished=finished,markets=markets)


def compare46_chart(q):
    points=q["points"];fig=go.Figure()
    for key,label,color,dash in (("strategy","Audited virtual strategy",BLUE,"solid"),
                                  ("passive","Equal-weight passive hold",PURPLE,"solid"),
                                  ("cash","Untouched cash",GRAY,"dot")):
        fig.add_trace(go.Scatter(x=[x["stamp"] for x in points],y=[float(x[key]) for x in points],
            name=label,mode="lines+markers" if key!="cash" else "lines",
            line=dict(color=color,width=3 if key=="strategy" else 2,dash=dash),
            hovertemplate="%{x}<br>Fictional equity $%{y:,.2f}<extra></extra>"))
    fig.update_layout(height=340,margin=dict(l=8,r=8,t=35,b=35),legend=dict(orientation="h",y=1.13),
        yaxis=dict(title="Fictional USD"),xaxis=dict(title="Common original UTC open / endpoint"),hovermode="x unified")
    return fig


def show_virtual_portfolio_comparison(credentials):
    with st.expander("Step 46 · Audited virtual portfolio comparison (READ ONLY)",expanded=False):
        st.caption("Continuous Step 43 virtual history versus equal-weight passive hold and untouched cash. All comparisons require a fresh Step 45 accounting reconciliation and identical saved Step 13 endpoints.")
        if st.button("Load / refresh audited comparisons",key="comp46_load",use_container_width=True):
            st.session_state.pop(COMP46_STATE,None)
            try:
                with st.spinner("Revalidating both durable ledgers and building aligned fictional benchmarks…"):
                    st.session_state[COMP46_STATE]=compare46_load(credentials)
            except Exception:st.error("Virtual comparison unavailable. Refresh authorized access and retry; no writes attempted.")
        h=st.session_state.get(COMP46_STATE)
        if (not isinstance(h,dict) or h.get("binding")!=account_binding(credentials) or not journal_access(credentials)
            or not risk_snapshot_fresh(h.get("started"),h.get("finished"),datetime.now(timezone.utc))):
            st.session_state.pop(COMP46_STATE,None);st.info("Load aligned saved comparisons. No background requests.");return
        markets=h["markets"];cols=st.columns(3)
        for i,q in enumerate(markets):
            status=q["status"];detail=f"{q['count']} audited intervals · {q['entries']} entries / {q['exits']} exits" if status=="ALIGNED" else q["reason"]
            card(cols[i],q["market"]+" comparison",status,GREEN if status=="ALIGNED" else RED if status=="BLOCKED" else AMBER,detail)
        card(cols[2],"Strategy execution","DISABLED",RED,"Research-only; no order or ownership route")
        st.caption(f"Read {history27_display_time(h['started'],True)} – {history27_display_time(h['finished'],True)}. Separate non-atomic market reads; five-minute expiry. Markets remain separate.")
        market=st.selectbox("Inspect aligned virtual market",list(REPLAY42_ASSETS),key="comp46_market")
        q=next(x for x in markets if x["market"]==market)
        if q["status"]!="ALIGNED":
            if q["status"]=="BLOCKED":st.error(q["reason"]+" No partial performance comparison.")
            else:st.info("No completed audited interval. No strategy or benchmark return inferred.")
            return
        p=q["points"][-1]
        a,b,c,d=st.columns(4)
        card(a,"Audited strategy equity",dec_money(p["strategy"]),BLUE,f"{p['strategy_ret']:+.2f}% from anchor")
        card(b,"Passive hold equity",dec_money(p["passive"]),PURPLE,f"{p['passive_ret']:+.2f}% from anchor")
        card(c,"Untouched cash",dec_money(p["cash"]),GRAY,"0.00% · no interest modeled")
        card(d,"Strategy minus passive",f"{p['gap']:+.2f} pp",GRAY,"Cumulative difference · descriptive only")
        st.caption(f"Common original start {history27_display_time(q['anchor'],True)} · last saved endpoint {history27_display_time(q['last'],True)} · "
            f"last checkpoint capture {history27_display_time(q['latest_capture'],True)}.")
        if q["entries"]==0:
            st.info("Virtual strategy has not made an entry. Any difference versus the passive benchmark describes cash versus market exposure, not demonstrated strategy effectiveness.")
        st.plotly_chart(compare46_chart(q),use_container_width=True,key="comp46_curve")
        a,b,c=st.columns(3)
        card(a,"Strategy endpoint drawdown",f"{p['strategy_dd']:+.2f}%",GRAY,"Worst saved endpoint since anchor")
        card(b,"Passive endpoint drawdown",f"{p['passive_dd']:+.2f}%",GRAY,"Same saved endpoints")
        card(c,"Strategy minus cash",f"{p['strategy_ret']:+.2f} pp",GRAY,"Common fictional starting capital")
        st.caption(f"Modeled strategy cost drag {dec_money(q['strategy_cost'])} · passive initial entry cost {dec_money(q['passive_cost'])}. "
            "Both already reflected in their own equity; no forced terminal sale or unrealized exit cost.")
        st.markdown("**Aligned endpoint history · latest 60 of all audited intervals**")
        analytics_table([{"Endpoint (LA)":history27_display_time(x["stamp"],True),
            "Strategy equity":dec_money(x["strategy"]),"Passive equity":dec_money(x["passive"]),"Cash":dec_money(x["cash"]),
            "Strategy return (%)":f"{x['strategy_ret']:+.2f}","Passive return (%)":f"{x['passive_ret']:+.2f}",
            "Difference (pp)":f"{x['gap']:+.2f}","Strategy worst drawdown (%)":f"{x['strategy_dd']:+.2f}",
            "Passive worst drawdown (%)":f"{x['passive_dd']:+.2f}"}
            for x in q["points"][1:][-60:][::-1]])
        with st.expander("Inspect fixed passive benchmark membership",expanded=False):
            analytics_table([{"Asset":x["asset"],"Initial fictional allocation":dec_money(x["budget"]),
                "First research open":x["start"],"Fractional virtual units":x["qty"],"Last saved mark":x["mark"],
                "Ending marked value":dec_money(x["value"])} for x in q["holdings"]])
        st.warning("Each series starts with fictional $1,500 at the same original target. Passive uses fixed equal-dollar allocations over all Swing assets in that market, fractional units, entry fee/slippage only, no rebalancing, no dividends/interest modeled separately, and no liquidation at the end. Cash has no return. No BTC Macro or combined market return. Saved research prices are not broker fills; comparisons are descriptive, not investable benchmarks or statistical validation.")


# Phase 11 Step 47 — durable virtual checkpoint progression diagnostics.
HEALTH47_STATE="_alpaca_virtual_checkpoint_health"
HEALTH47_CAPTURE_REVIEW=timedelta(hours=2)


def health47_hours(delta):
    return round(delta.total_seconds()/3600,2)


def health47_archive_summary(archive):
    """Audit the saved chain before interpreting its exact next cursor."""
    market=archive["market"];audit=audit45_reconcile(archive);count=archive["count"]
    latest=audit["rows"][-1] if count else None
    # Step45 has independently checked every final lot against this replay.
    open_assets=tuple(x["asset"] for x in archive["result"]["positions"]) if audit["status"]=="RECONCILED" else None
    return dict(market=market,count=count,anchor=archive["anchor"],cursor=archive["cursor"],
        virtual_open_assets=open_assets,
        audit=audit["status"],remaining=DURABLE43_LIMIT-count,
        last_capture=latest["captured"] if latest else None,
        last_eval=latest["latest_eval"] if latest else None,
        last_lag=health47_hours(latest["captured"]-latest["latest_eval"]) if latest else None,
        ready=None,ready_since=None,ready_age=None,source_count=None,evaluated=None,
        expected=len(REPLAY42_ASSETS[market]),next_complete=None,policy_eligible=None,
        members=[],after_ready=None,after_reason=None)


def health47_market(archive,current,read_asof,summary=None):
    """Diagnose only the exact next durable cursor and its eligible prefix.

    Source states are Step39's own read-cutoff classifications. The oldest
    unsaved complete target's latest evaluation save stamp starts a *review*
    age, not a measured scheduler queue delay or proved execution deadline.
    """
    market=archive["market"];assets=REPLAY42_ASSETS[market]
    q=health47_archive_summary(archive) if summary is None else summary
    def status(code,reason,**extra):return {**q,**extra,"status":code,"reason":reason}
    if archive["anchor"] is None:
        return status("ANCHOR REQUIRED","Step 44 may advance existing manually initialized anchors only.")
    if archive["count"]>=DURABLE43_LIMIT:
        return status("CAPACITY REVIEW","The existing durable archive capacity is reached; no new checkpoints can be appended.")
    if current is None:
        return status("SOURCE UNAVAILABLE","Saved history retained; current Step 39 evidence could not be verified.")
    meta=next(x for x in current["markets"] if x["market"]==market)
    if market!="Crypto" and meta["calendar"]!="VERIFIED":
        return status("BLOCKED","Current market calendar evidence is not verified.")
    cursor=archive["cursor"]
    groups=[x for x in current["groups"] if x["market"]==market and x["open"]==cursor]
    if len(groups)!=1:
        return status("BLOCKED","Exact next original target is outside or absent from the bounded source window. No restart or gap skipping.")
    group=groups[0];opened=group["opened"]
    # Step39 Crypto contains BTC Macro plus four Swing assets. Match the
    # exact Step43 universe for ALL diagnostic and proposal coverage/timing.
    # A separate BTC evaluation is neither a missing Swing member nor a
    # contributor to the Swing checkpoint readiness timestamp.
    market_items=[x for x in current["items"] if x["market"]==market and x["asset"] in assets]
    items=[x for x in market_items if x["target"]==cursor]
    by={x["asset"]:x for x in items}
    if len(by)!=len(items) or not set(by)<=set(assets):
        raise ValueError("Duplicate or unexpected next-target evidence")
    # Report the exact asset evidence only for the cursor; do not infer any
    # missing signal where Step39 has not established an opened known target.
    members=[]
    for asset in assets:
        x=by.get(asset)
        if x is None:
            members.append(dict(asset=asset,state=group["states"][asset],issued=None,complete=None,eligible=None,stamp=None))
            continue
        e=x["evaluation"]
        state=x["status"]
        if x["issued"]+timedelta(seconds=30)>=cursor:state="LATE SIGNAL"
        elif x["calendar_mismatch"]:state="CALENDAR MISMATCH"
        members.append(dict(asset=asset,state=state,issued=x["issued"],complete=x["complete"],
            eligible=x["eligible"],stamp=e["stamp"] if e is not None else None))
    q={**q,"source_count":len(by),"evaluated":sum(x["status"]=="EVALUATED" and x["evaluation"] is not None for x in by.values()),
        "members":members}
    if len(by)==len(assets) and len({x["complete"] for x in by.values()})==1:
        q["next_complete"]=next(iter(by.values()))["complete"]
    if len(by)==len(assets) and len({x["eligible"] for x in by.values()})==1:
        q["policy_eligible"]=next(iter(by.values()))["eligible"]
    if not opened:
        return status("WAIT TARGET","Exact next original target has not opened.",ready=0)

    # Use the authoritative Step43 preview rules, including exact all-asset
    # boundary opens, calendar, whole batch, immutable prefix and capacity.
    p=durable43_prepare(archive,current);targets=p["targets"]
    if p["can_save"] and targets:
        if targets[0]!=cursor:raise ValueError("Checkpoint proposal changed exact cursor")
        stamps=[]
        for target in targets:
            rows=[x for x in market_items if x["target"]==target]
            if (len(rows)!=len(assets) or {x["asset"] for x in rows}!=set(assets)
                or any(x["status"]!="EVALUATED" or x["evaluation"] is None for x in rows)):
                raise ValueError("Proposed checkpoint lacks full evaluation evidence")
            stamp=max(x["evaluation"]["stamp"] for x in rows)
            if stamp>read_asof:raise ValueError("Proposed evaluation after source read")
            stamps.append(stamp)
        # A batch has a start-to-end contiguous ordering, but evaluation
        # arrival times can differ. Review age is the exact NEXT target only.
        ready_since=stamps[0];age=read_asof-ready_since
        stopped=next((x for x in p["preview"]["rows"] if x["status"]=="STOPPED"),None)
        return status("CAPTURE REVIEW DUE" if age>=HEALTH47_CAPTURE_REVIEW else "READY TO CAPTURE",
            "An exact contiguous prefix is eligible but was not yet in the verified durable archive. Check Step 44 workflow receipts if it persists.",
            ready=len(targets),ready_since=ready_since,ready_age=health47_hours(age),
            after_ready=stopped["target"] if stopped else None,after_reason=stopped["reason"] if stopped else None)
    if targets:raise ValueError("Unconfirmable proposal targets")
    q["ready"]=0
    if p["status"]=="BLOCKED":
        if "capacity review" in (p["reason"] or "").lower():
            return status("CAPACITY REVIEW",p["reason"])
        if any(x["state"]=="OVERDUE REVIEW" for x in members):
            # Do not hide a stronger source/price block under the overdue label.
            if len(by)==len(assets) and all(x["state"] in ("EVALUATED","AWAITING EVALUATION","OVERDUE REVIEW",
                    "ENDPOINT PENDING","WAIT POLICY ELIGIBILITY") for x in members) and "overdue" in (p["reason"] or "").lower():
                return status("EVALUATION REVIEW DUE",p["reason"])
        return status("BLOCKED",p["reason"] or "Exact contiguous replay cannot advance.")
    if p["status"]=="UNAVAILABLE":
        return status("SOURCE UNAVAILABLE",p["reason"] or "Source unavailable.")
    states={x["state"] for x in members}
    if "OVERDUE REVIEW" in states:return status("EVALUATION REVIEW DUE","At least one exact evaluation is overdue under Step39's 24-hour diagnostic threshold.")
    if "AWAITING EVALUATION" in states:return status("AWAITING EVALUATION","Completed eligible research evaluation has not been saved; not a checkpoint scheduler failure.")
    if "WAIT POLICY ELIGIBILITY" in states:return status("WAIT WRITER POLICY","The endpoint has completed but the Step13 writer eligibility boundary has not arrived.")
    if "ENDPOINT PENDING" in states:return status("WAIT ENDPOINT","At least one exact research endpoint bar is not yet complete.")
    if p["status"]=="WAITING":return status("WAIT TARGET",p["reason"] or "Next exact target not yet open.")
    return status("BLOCKED","Next target did not produce an eligible contiguous checkpoint; inspect exact source evidence.")


def health47_load(credentials,db=None,*,executive=False):
    """Restore/audit both markets, THEN read Step39 once, THEN verify heads.

    The extra first-page header read detects concurrent appends across the
    non-atomic evidence read. If it changes, suppress pending/due claims and
    request refresh; never try to capture or automatically retry a write.
    """
    if not journal_access(credentials):raise ValueError("Desk access expired")
    started=datetime.now(timezone.utc);binding=account_binding(credentials)
    ref=read_paper("journal_identity",*credentials)
    if not isinstance(ref,str) or not JOURNAL_REF.fullmatch(ref):raise ValueError("Unknown paper account")
    if db is None:
        try:db=Audit45ReadDB()
        except Exception:
            if not executive:raise
            # Missing virtual RPC setup must not prevent the separate Step39
            # source review. Each archive restore below fails closed.
            db=None
    archives={};reports={}
    for market in REPLAY42_ASSETS:
        if read_paper("journal_identity",*credentials)!=ref or not journal_access(credentials):
            raise ValueError("Checkpoint health account or access changed")
        try:archive=durable43_restore(db,ref,market)
        except Exception:
            reports[market]=dict(market=market,status="ARCHIVE UNAVAILABLE",reason="Step43 durable history could not be verified.",count=None)
            continue
        try:
            summary=health47_archive_summary(archive)
        except Exception:
            reports[market]=dict(market=market,status="AUDIT BLOCKED",reason="Step45 accounting did not reconcile saved history.",count=archive["count"])
            continue
        archives[market]=(archive,summary)
    source=None
    try:source=fwd39_load(credentials)
    except Exception:pass
    if source is not None:
        if (source["ref"]!=ref or source["binding"]!=binding or
            not risk_snapshot_fresh(source["started"],source["finished"],datetime.now(timezone.utc))):
            raise ValueError("Current checkpoint source scope or read changed")
        current=source["report"];asof=source["finished"]
    else:current=None;asof=datetime.now(timezone.utc)
    for market,(archive,summary) in archives.items():
        try:
            # No second reconstruction, just validate header/count and anchor
            # against the saved state already audited before the source read.
            head=durable43_page(db.read_page(ref,market,0),ref,market,0,datetime.now(timezone.utc))
            if (head["count"],head["anchor"],head["saved"],head["earliest"])!=(archive["count"],archive["anchor"],archive["anchor_saved"],archive["earliest"]):
                reports[market]=dict(market=market,status="REFRESH REQUIRED",reason="Archive changed during the non-atomic read; no capture age inferred.",count=None)
                continue
        except Exception:
            reports[market]=dict(market=market,status="ARCHIVE UNAVAILABLE",reason="Archive header recheck could not be verified.",count=None)
            continue
        try:reports[market]=health47_market(archive,current,asof,summary)
        except Exception:
            reports[market]={**summary,"status":"BLOCKED","reason":"Exact next-target evidence or checkpoint proposal inconsistent."}
        if executive:
            # The comparison is built from the identical revalidated saved
            # archive used by the diagnostic, never from an unsaved preview.
            # If the head changed, the early continue above omits comparison.
            try:comp=compare46_market(archive)
            except Exception:comp=dict(status="BLOCKED")
            reports[market]=exec48_market_summary(reports[market],comp)
    if read_paper("journal_identity",*credentials)!=ref or not journal_access(credentials) or account_binding(credentials)!=binding:
        raise ValueError("Checkpoint health account or access changed")
    finished=datetime.now(timezone.utc)
    if not risk_snapshot_fresh(started,finished,finished):raise ValueError("Checkpoint health review expired")
    markets=[reports[market] for market in REPLAY42_ASSETS]
    if executive:
        # Normalize failed/changed heads too, without displaying stale balances.
        markets=[q if "comparison" in q else exec48_market_summary(q,None) for q in markets]
    result=dict(binding=binding,ref=ref,started=started,finished=finished,source_asof=asof if source is not None else None,
        markets=markets)
    if executive:result["source"]=source
    return result


def show_virtual_checkpoint_health(credentials):
    with st.expander("Step 47 · Durable checkpoint collection health (READ ONLY)",expanded=False):
        st.caption("Diagnoses the next exact original target for each manually anchored virtual portfolio, after a Step45 audit of saved history. Uses Step39 source states and Step43 admission rules; no job launch, checkpoint write or broker mutation.")
        if st.button("Load / refresh checkpoint collection health",key="health47_load",use_container_width=True):
            st.session_state.pop(HEALTH47_STATE,None)
            try:
                with st.spinner("Auditing saved history and checking the exact next checkpoint evidence…"):
                    st.session_state[HEALTH47_STATE]=health47_load(credentials)
            except Exception:st.error("Checkpoint health unavailable. Refresh authorized access and retry; no writes attempted.")
        h=st.session_state.get(HEALTH47_STATE)
        if (not isinstance(h,dict) or h.get("binding")!=account_binding(credentials) or not journal_access(credentials)
            or not risk_snapshot_fresh(h.get("started"),h.get("finished"),datetime.now(timezone.utc))):
            st.session_state.pop(HEALTH47_STATE,None);st.info("Load the checkpoint health review. No background requests.");return
        markets=h["markets"];cols=st.columns(3)
        for i,q in enumerate(markets):
            status=q["status"]
            tone=BLUE if status=="READY TO CAPTURE" else RED if status in ("CAPTURE REVIEW DUE","BLOCKED","AUDIT BLOCKED",
                "ARCHIVE UNAVAILABLE","SOURCE UNAVAILABLE","CAPACITY REVIEW","EVALUATION REVIEW DUE") else AMBER
            detail=f"{q['count']} saved · {q['ready']} eligible unsaved intervals" if q.get("ready") is not None else q["reason"]
            card(cols[i],q["market"]+" collection",status,tone,detail)
        card(cols[2],"Strategy execution","DISABLED",RED,"Research-only; no strategy order route")
        stamp=lambda v:history27_display_time(v,True)
        st.caption(f"Read {stamp(h['started'])} – {stamp(h['finished'])}; source read finished {stamp(h['source_asof'])}. "
            "Separate non-atomic reads, archive header rechecked; five-minute expiry. Later changes are not observed until refresh.")
        analytics_table([{"Market":q["market"],"Saved audit":q.get("audit"),"Saved intervals":q.get("count"),
            "Next original target (LA)":stamp(q.get("cursor")),"Eligible unsaved prefix":q.get("ready"),
            "Remaining capacity":q.get("remaining"),"Collection":q["status"],"Detail":q["reason"]} for q in markets])
        market=st.selectbox("Inspect exact next checkpoint",list(REPLAY42_ASSETS),key="health47_market")
        q=next(x for x in markets if x["market"]==market)
        st.markdown("**Progression and review timing**")
        analytics_table([{"Evidence / diagnostic":"Next original target", "Value":stamp(q.get("cursor"))},
            {"Evidence / diagnostic":"Endpoint bar completes", "Value":stamp(q.get("next_complete"))},
            {"Evidence / diagnostic":"Step 13 writer eligible", "Value":stamp(q.get("policy_eligible"))},
            {"Evidence / diagnostic":"Next target all evaluations saved (only if append eligible)", "Value":stamp(q.get("ready_since"))},
            {"Evidence / diagnostic":"Eligible unsaved next-target age (hours)", "Value":q.get("ready_age")},
            {"Evidence / diagnostic":"Last saved checkpoint capture", "Value":stamp(q.get("last_capture"))},
            {"Evidence / diagnostic":"Last saved checkpoint latest evaluation", "Value":stamp(q.get("last_eval"))},
            {"Evidence / diagnostic":"Latest evaluation-to-checkpoint elapsed hours", "Value":q.get("last_lag")}])
        if q.get("members"):
            st.markdown("**Exact next-target evidence**")
            st.caption(f"{q['source_count']} / {q['expected']} original sources · {q['evaluated']} / {q['expected']} eligible saved evaluations.")
            analytics_table([{"Asset":x["asset"],"Source / evaluation state":x["state"],"Original issue (LA)":stamp(x["issued"]),
                "Endpoint completes (LA)":stamp(x["complete"]),"Writer eligible (LA)":stamp(x["eligible"]),
                "Evaluation saved (LA)":stamp(x["stamp"])} for x in q["members"]])
        if q.get("after_ready"):
            st.info(f"After the eligible contiguous prefix, replay stops at {stamp(q['after_ready'])}: {q['after_reason']}")
        if q["status"]=="CAPTURE REVIEW DUE":
            st.warning("Review Step 44 GitHub Actions receipts and the external cron history; this is not proof of a failed job.")
        elif q["status"]=="EVALUATION REVIEW DUE":
            st.warning("Review the existing Step 13 writer / Step 39 collection diagnostics before treating this as a checkpoint issue.")
        st.warning("The two-hour eligible checkpoint review threshold is an operator diagnostic, not a scheduler SLA; Step39 separately applies its 24-hour eligible-evaluation review threshold. The latest evaluation save time is not a measured queue delay or proof of when a scheduler could see it. Checkpoint identity and capture time cannot distinguish manual from automated writes. No historical observations inferred or backfilled; no execution authority.")


# Phase 11 Step 48 — compact audited virtual evidence on the executive overview.
# No account totals are combined across markets or with actual paper balances.
EXEC48_WAITS=frozenset(("WAIT TARGET","WAIT ENDPOINT","WAIT WRITER POLICY","AWAITING EVALUATION"))
EXEC48_REVIEW=frozenset(("CAPTURE REVIEW DUE","EVALUATION REVIEW DUE","BLOCKED","AUDIT BLOCKED",
    "ARCHIVE UNAVAILABLE","SOURCE UNAVAILABLE","CAPACITY REVIEW","REFRESH REQUIRED","ANCHOR REQUIRED"))


def exec48_market_summary(health,comp):
    """Project only verified saved metrics into the executive snapshot."""
    q={k:health.get(k) for k in ("market","count","status","reason","audit","ready","cursor",
        "policy_eligible","next_complete","last_capture","ready_age")}
    if health["status"]=="AUDIT BLOCKED":q["audit"]="DISCREPANCY"
    q.update(comparison="UNAVAILABLE",last=None,equity=None,strategy_ret=None,passive=None,
        passive_ret=None,gap=None,entries=None,exits=None,drawdown=None,virtual_open_assets=None)
    if comp is None:return q
    q["comparison"]=comp["status"]
    if comp["status"]!="ALIGNED":return q
    # Refuse to mix independently inconsistent identities/counts or claim
    # returns for the empty archive. The comparison itself independently audits.
    if (q["audit"]!="RECONCILED" or comp["market"]!=q["market"] or comp["count"]!=q["count"]
        or not q["count"] or comp["last"]!=q["cursor"] or comp["latest_capture"]!=q["last_capture"]
        or len(comp["points"])!=q["count"]+1 or comp["points"][-1]["stamp"]!=comp["last"]):
        return {**q,"comparison":"BLOCKED"}
    p=comp["points"][-1]
    return {**q,"last":comp["last"],"equity":p["strategy"],"strategy_ret":p["strategy_ret"],
        "passive":p["passive"],"passive_ret":p["passive_ret"],"gap":p["gap"],
        "entries":comp["entries"],"exits":comp["exits"],"drawdown":p["strategy_dd"],
        "virtual_open_assets":health.get("virtual_open_assets")}


def exec48_show_virtual(markets):
    st.markdown("**Durable Swing virtual portfolios · research only**")
    if markets is None:
        st.info("Virtual portfolio review unavailable. Refresh or inspect Steps 43–47; no values inferred.")
        return
    cols=st.columns(2)
    for col,q in zip(cols,markets):
        audit=q["audit"] or "UNAVAILABLE";comparison=q["comparison"];status=q["status"]
        flagged=status in EXEC48_REVIEW or comparison=="BLOCKED"
        aligned=comparison=="ALIGNED"
        val=money(q["equity"]) if aligned else comparison
        if aligned:
            detail=f"{percent(q['strategy_ret'])} modeled · {q['count']} saved intervals · {q['entries']} entries / {q['exits']} exits"
        else:
            n=q["count"]
            detail=f"{n if n is not None else '—'} saved intervals · audit {audit}"
        card(col,q["market"]+" · virtual equity",val,RED if flagged else BLUE if aligned else AMBER,detail)
        with col:
            st.caption(f"Accounting: {audit} · comparison: {comparison} · checkpoint: {status}")
            if aligned and q["entries"]==0:
                st.caption("No virtual entries yet; difference from passive reflects cash versus market exposure.")
    def pp(v):return f"{v:+.2f} pp" if v is not None else "—"
    def stamp(v):return history27_display_time(v,True)
    analytics_table([{"Market":q["market"],"Saved endpoint (LA)":stamp(q["last"]),
        "Passive hold":money(q["passive"]),"Passive return":percent(q["passive_ret"]),
        "Strategy − passive":pp(q["gap"]),"Strategy endpoint drawdown":percent(q["drawdown"]),
        "Checkpoint status":q["status"],"Next writer eligible (LA)":stamp(q["policy_eligible"])} for q in markets])
    st.caption("Separate fictional $1,500 starting accounts; marks at audited saved endpoints only, not live balances. "
        "Passive and untouched cash use the same anchor and endpoints (cash stays $1,500). No pooled returns or evidence of an established edge.")


def exec48_follow(markets):
    if markets is None:return ["Virtual portfolios: refresh or inspect Steps 43–47."]
    items=[]
    for q in markets:
        market=q["market"];status=q["status"]
        if q["comparison"]=="BLOCKED":
            items.append(f"{market}: audited comparison blocked; inspect Steps 45–46.")
        if status in EXEC48_REVIEW:
            items.append(f"{market} checkpoint: {status}; inspect Step 47. {q['reason'] or ''}")
        elif status=="READY TO CAPTURE":
            items.append(f"{market} checkpoint: eligible prefix awaiting capture; inspect Step 44 workflow receipts if it persists.")
        elif status=="AWAITING EVALUATION":
            items.append(f"{market} checkpoint: awaiting original evaluation; inspect Step 39 if it persists.")
        elif status in EXEC48_WAITS:
            stamp=history27_display_time(q["policy_eligible"],True)
            items.append(f"{market} checkpoint: {status}; writer eligibility {stamp}.")
    return items


# Phase 11 Step 49 — audited virtual capital exposure and concentration.
EXPOSURE49_STATE="_alpaca_virtual_exposure"


def exposure49_market(archive):
    """Only completed saved endpoints, after independent Step45 reconciliation.

    Cash/invested percentages use marked fictional equity, not original basis
    or the actual paper account. Counts/averages sample endpoints equally and
    never claim continuous time in market or intrabar risk.
    """
    a=audit45_reconcile(archive);market=archive["market"];count=a["count"]
    base=dict(market=market,status=a["status"],reason=a["reason"],count=count,rows=[],lots=[])
    if a["status"]!="RECONCILED":return base
    if not (count>0 and a["checked"]==count==len(a["rows"])):
        raise ValueError("Incomplete audited exposure history")
    r=archive["result"];zero=Decimal(0);hundred=Decimal(100)
    with localcontext() as ctx:
        ctx.prec=60
        rows=[];owned=0;entries=exits=0
        for x in a["rows"]:
            cash,invested,equity=x["cash"],x["marked_value"],x["equity"]
            if (any(not isinstance(v,Decimal) or not v.is_finite() or v<zero for v in (cash,invested,equity))
                or equity<=zero or not audit45_match(cash+invested,equity)):
                raise ValueError("Invalid audited capital allocation")
            owned+=x["entries"]-x["exits"];entries+=x["entries"];exits+=x["exits"]
            if not (0<=owned<=len(REPLAY42_ASSETS[market])) or (owned==0)!=(invested==zero):
                raise ValueError("Invalid audited open inventory count")
            cash_pct=cash/equity*hundred;invested_pct=invested/equity*hundred
            if not audit45_match(cash_pct+invested_pct,hundred):
                raise ValueError("Exposure allocation does not reconcile")
            rows.append(dict(stamp=x["end"],equity=equity,cash=cash,invested=invested,cash_pct=cash_pct,
                invested_pct=invested_pct,owned=owned,entries=x["entries"],exits=x["exits"],drawdown=x["drawdown"]))
        p=rows[-1]
        # Step45 already compares exact final lots, quantities and saved marks
        # to independently reconstructed lots; never take provisional holdings.
        if (p["stamp"]!=a["last"] or p["stamp"]!=archive["cursor"] or owned!=len(r["positions"])
            or entries!=a["entries"] or exits!=a["exits"]
            or not audit45_match(p["cash"],a["cash"]) or not audit45_match(p["invested"],a["market_value"])
            or not audit45_match(p["equity"],a["equity"])):
            raise ValueError("Exposure endpoint does not reconcile")
        lots=[]
        for lot in r["positions"]:
            value=lot["value"];entry=lot["entry"]
            if value<=zero or not archive["anchor"]<=entry<p["stamp"] or p["invested"]<=zero:
                raise ValueError("Invalid audited lot exposure")
            age=p["stamp"]-entry
            hours=Decimal(age.days*86400+age.seconds)/Decimal(3600)+Decimal(age.microseconds)/Decimal(3600000000)
            lots.append(dict(asset=lot["asset"],entry=entry,age_hours=hours,qty=lot["qty"],basis=lot["basis"],
                mark=lot["mark"],value=value,unrealized=lot["unrealized"],
                equity_pct=value/p["equity"]*hundred,invested_pct=value/p["invested"]*hundred))
        lots.sort(key=lambda x:(-x["value"],x["asset"]))
        if (not audit45_match(sum((x["value"] for x in lots),zero),p["invested"])
            or not audit45_match(sum((x["basis"] for x in lots),zero),a["basis"])
            or not audit45_match(sum((x["equity_pct"] for x in lots),zero),p["invested_pct"])
            or (lots and not audit45_match(sum((x["invested_pct"] for x in lots),zero),hundred))):
            raise ValueError("Final concentration does not reconcile")
        active=sum(x["owned"]>0 for x in rows)
        return {**base,"status":"AUDITED","reason":"Saved endpoint allocations and final lot weights reconcile.",
            "anchor":a["anchor"],"last":a["last"],"latest_capture":a["latest_capture"],"rows":rows,"lots":lots,
            "entries":entries,"exits":exits,"active":active,"flat":count-active,
            "mean_exposure":sum((x["invested_pct"] for x in rows),zero)/count,
            "peak_exposure":max(x["invested_pct"] for x in rows),"max_owned":max(x["owned"] for x in rows),
            "largest":lots[0] if lots else None,"state":"EXPOSED" if owned else "FLAT"}


def exposure49_load(credentials,db=None):
    """Read each archive only on demand; fail closed per market."""
    if not journal_access(credentials):raise ValueError("Desk access expired")
    started=datetime.now(timezone.utc);binding=account_binding(credentials)
    ref=read_paper("journal_identity",*credentials)
    if not isinstance(ref,str) or not JOURNAL_REF.fullmatch(ref):raise ValueError("Unknown paper account")
    db=db if db is not None else Audit45ReadDB();markets=[]
    for market in REPLAY42_ASSETS:
        if read_paper("journal_identity",*credentials)!=ref or not journal_access(credentials):
            raise ValueError("Exposure account or access changed")
        try:archive=durable43_restore(db,ref,market)
        except Exception:
            markets.append(dict(market=market,status="BLOCKED",reason="Durable history unavailable or invalid.",count=None))
            continue
        try:q=exposure49_market(archive)
        except Exception:
            markets.append(dict(market=market,status="BLOCKED",reason="Accounting or exposure did not reconcile.",count=archive["count"]))
            continue
        try:
            head=durable43_page(db.read_page(ref,market,0),ref,market,0,datetime.now(timezone.utc))
            if (head["count"],head["anchor"],head["saved"],head["earliest"])!=(archive["count"],archive["anchor"],archive["anchor_saved"],archive["earliest"]):
                q=dict(market=market,status="REFRESH REQUIRED",reason="Archive changed during the review; refresh.",count=None)
        except Exception:
            q=dict(market=market,status="BLOCKED",reason="Archive head could not be rechecked.",count=None)
        markets.append(q)
    if read_paper("journal_identity",*credentials)!=ref or not journal_access(credentials) or account_binding(credentials)!=binding:
        raise ValueError("Exposure account or access changed")
    finished=datetime.now(timezone.utc)
    if not risk_snapshot_fresh(started,finished,finished):raise ValueError("Exposure review expired")
    return dict(binding=binding,ref=ref,started=started,finished=finished,markets=markets)


def exposure49_allocation_chart(q):
    p=q["rows"][-1]
    labels=["Virtual cash"]+[x["asset"] for x in q["lots"]]
    values=[float(p["cash"])]+[float(x["value"]) for x in q["lots"]]
    # Use only the latest audited market value, not book cost or initial capital.
    colors=[GRAY,BLUE,PURPLE,GREEN,AMBER,"#1b9aaa","#dd7292","#6574cd","#a35226","#7c9e32"]
    fig=go.Figure(go.Pie(labels=labels,values=values,hole=.66,sort=False,
        marker=dict(colors=colors[:len(labels)]),textinfo="percent",
        hovertemplate="%{label}<br>$%{value:,.2f} · %{percent}<extra></extra>"))
    fig.update_layout(height=310,margin=dict(l=8,r=8,t=15,b=15),legend=dict(orientation="h",y=-.06),
        annotations=[dict(text=dec_money(p["equity"]),x=.5,y=.5,showarrow=False,font=dict(size=19))])
    return fig


def exposure49_history_chart(q):
    rows=q["rows"];fig=go.Figure()
    for key,label,color in (("invested_pct","Invested exposure",BLUE),("cash_pct","Cash share",GRAY)):
        fig.add_trace(go.Scatter(x=[x["stamp"] for x in rows],y=[float(x[key]) for x in rows],
            name=label,mode="markers",marker=dict(color=color,size=8),
            hovertemplate="%{x}<br>%{y:.2f}% of marked equity<extra></extra>"))
    axis=dict(title="Completed original UTC endpoints",type="date",tickformat="%b %d\n%H:%M")
    if len(rows)==1:
        at=rows[0]["stamp"]
        axis.update(range=[at-timedelta(hours=12),at+timedelta(hours=12)],tickmode="array",tickvals=[at])
    fig.update_layout(height=310,margin=dict(l=8,r=8,t=35,b=35),legend=dict(orientation="h",y=1.13),
        hovermode="x unified",yaxis=dict(title="% of fictional equity",range=[-3,103],ticksuffix="%"),
        xaxis=axis)
    return fig


def show_virtual_exposure(credentials):
    with st.expander("Step 49 · Audited virtual exposure & concentration (READ ONLY)",expanded=False):
        st.caption("Capital actually deployed by the fictional Swing rules, from reconciled saved Step 43 endpoints and final lots only.")
        if st.button("Load / refresh audited exposure",key="exposure49_load",use_container_width=True):
            st.session_state.pop(EXPOSURE49_STATE,None)
            try:
                with st.spinner("Revalidating saved virtual portfolios and calculating endpoint exposures…"):
                    st.session_state[EXPOSURE49_STATE]=exposure49_load(credentials)
            except Exception:st.error("Virtual exposure review unavailable. Refresh authorized access and retry; no writes attempted.")
        h=st.session_state.get(EXPOSURE49_STATE)
        if (not isinstance(h,dict) or h.get("binding")!=account_binding(credentials) or not journal_access(credentials)
            or not risk_snapshot_fresh(h.get("started"),h.get("finished"),datetime.now(timezone.utc))):
            st.session_state.pop(EXPOSURE49_STATE,None);st.info("Load a fresh exposure review. No background requests.");return
        markets=h["markets"];cols=st.columns(3)
        for i,q in enumerate(markets):
            audited=q["status"]=="AUDITED"
            status=q["state"] if audited else q["status"]
            detail=(f"{q['rows'][-1]['invested_pct']:.2f}% invested · {q['count']} audited endpoints"
                if audited else q["reason"])
            card(cols[i],q["market"]+" exposure",status,BLUE if audited else RED if status=="BLOCKED" else AMBER,detail)
        card(cols[2],"Strategy execution","DISABLED",RED,"Fictional inventory only; no order route")
        stamp=lambda v:history27_display_time(v,True)
        st.caption(f"Read {stamp(h['started'])} – {stamp(h['finished'])} · separate non-atomic reads, archive heads rechecked · five-minute expiry.")
        market=st.selectbox("Inspect virtual exposure",list(REPLAY42_ASSETS),key="exposure49_market")
        q=next(x for x in markets if x["market"]==market)
        if q["status"]!="AUDITED":
            if q["status"] in ("BLOCKED","REFRESH REQUIRED"):st.warning(q["reason"]+" No allocation metrics inferred.")
            else:st.info("No completed audited endpoint yet. No capital allocation or exposure metrics inferred.")
            return
        p=q["rows"][-1];largest=q["largest"]
        a,b,c,d=st.columns(4)
        card(a,"Invested exposure",f"{p['invested_pct']:.2f}%",BLUE,f"{dec_money(p['invested'])} marked virtual holdings")
        card(b,"Cash share",f"{p['cash_pct']:.2f}%",GRAY,f"{dec_money(p['cash'])} fictional cash")
        card(c,"Largest position / equity",f"{largest['equity_pct']:.2f}%" if largest else "—",PURPLE,
            largest["asset"]+" · "+dec_money(largest["value"]) if largest else "Not applicable: flat portfolio")
        card(d,"Peak endpoint exposure",f"{q['peak_exposure']:.2f}%",BLUE,f"Mean sampled exposure {q['mean_exposure']:.2f}%")
        st.caption(f"Anchor {stamp(q['anchor'])} · latest saved endpoint {stamp(q['last'])} · checkpoint captured {stamp(q['latest_capture'])}.")
        if q["entries"]==0:st.info("No virtual entries yet. Zero invested exposure is a saved flat portfolio, not demonstrated risk reduction or strategy effectiveness.")
        elif not q["lots"]:st.info("Currently flat at the saved endpoint; earlier virtual positions may have been closed.")
        left,right=st.columns(2)
        with left:
            st.markdown("**Latest marked allocation**")
            st.plotly_chart(exposure49_allocation_chart(q),use_container_width=True,key="exposure49_allocation")
        with right:
            st.markdown("**Exposure at saved endpoints**")
            st.plotly_chart(exposure49_history_chart(q),use_container_width=True,key="exposure49_history")
        a,b,c=st.columns(3)
        card(a,"Endpoints with holdings",f"{q['active']} / {q['count']}",BLUE,"Count of non-flat saved endpoints, not elapsed time")
        card(b,"Open virtual lots",str(p["owned"]),PURPLE,f"Maximum {q['max_owned']} at a saved endpoint")
        card(c,"Worst endpoint drawdown",f"{p['drawdown']:+.2f}%",GRAY,"From existing audited saved equity path")
        st.markdown("**Open-lot concentration · last saved endpoint**")
        if q["lots"]:
            analytics_table([{"Asset":x["asset"],"Original entry (LA)":stamp(x["entry"]),
                "Elapsed calendar hours":f"{x['age_hours']:.2f}","Virtual basis":dec_money(x["basis"]),
                "Marked value":dec_money(x["value"]),"Share of equity":f"{x['equity_pct']:.2f}%",
                "Share of invested capital":f"{x['invested_pct']:.2f}%","Modeled unrealized P/L":dec_money(x["unrealized"])} for x in q["lots"]])
        else:st.caption("No open fictional lots at the last saved endpoint; position concentration is not applicable.")
        with st.expander("Saved exposure history · latest 60 of all audited endpoints",expanded=False):
            analytics_table([{"Endpoint (LA)":stamp(x["stamp"]),"Marked equity":dec_money(x["equity"]),
                "Cash":dec_money(x["cash"]),"Invested value":dec_money(x["invested"]),
                "Invested share":f"{x['invested_pct']:.2f}%","Open lots":x["owned"],
                "Entries":x["entries"],"Exits":x["exits"],"Worst endpoint drawdown":f"{x['drawdown']:+.2f}%"}
                for x in q["rows"][-60:][::-1]])
        st.caption("Exposure is marked holdings divided by marked equity; cash is the remainder. Mean and peak use completed saved endpoints, with equal weight per sample; no continuous exposure, intrabar drawdown, VaR, risk acceptance or trade readiness inferred. Market portfolios are separate. No live quotes, unsaved intervals, new storage or actual broker inventory.")


# Phase 11 Step 50 — audited round-trip attribution from exact saved receipts.
TRADE50_STATE="_alpaca_virtual_trade_journal"


def trade50_hours(start,end):
    delta=end-start
    if delta<=timedelta(0):raise ValueError("Invalid holding duration")
    return (Decimal(delta.days*86400+delta.seconds)+Decimal(delta.microseconds)/Decimal(1000000))/Decimal(3600)


def trade50_market(archive):
    """Match independently audited full entry/exit receipts, never actual fills.

    Closed round-trips alone contribute to realized outcome statistics. Open
    lots retain their entry cost and exact saved mark, not an assumed exit.
    """
    a=audit45_reconcile(archive);market=archive["market"];count=a["count"]
    base=dict(market=market,status=a["status"],reason=a["reason"],count=count,closed=[],open_lots=[])
    if a["status"]!="RECONCILED":return base
    if count<1 or a["checked"]!=count:raise ValueError("Incomplete trade audit")
    r=archive["result"];assets=REPLAY42_ASSETS[market]
    with localcontext() as ctx:
        ctx.prec=60
        zero=Decimal(0);one=Decimal(1);hundred=Decimal(100)
        fee,slip=(Decimal(".0025"),Decimal(".001")) if market=="Crypto" else (Decimal(".001"),Decimal(".0005"))
        active={};closed=[];entries=0
        for e in r["events"]:
            action=e["action"]
            if action=="NO CHANGE":continue
            asset=e["asset"];target=e["target"];qty=e["qty"];price=e["price"];basis=e["basis"]
            if asset not in assets or not archive["anchor"]<=target<a["last"]:
                raise ValueError("Trade outside exact archived evidence")
            if any(not isinstance(v,Decimal) or not v.is_finite() or v<=zero for v in (qty,price,basis)):
                raise ValueError("Invalid virtual receipt amounts")
            raw=qty*price
            if action=="VIRTUAL ENTRY":
                if asset in active:raise ValueError("Duplicate open lot")
                s=raw*slip;f=(raw+s)*fee
                if not audit45_match(raw+s+f,basis):raise ValueError("Entry costs do not reconcile")
                active[asset]=dict(asset=asset,entry=target,entry_price=price,qty=qty,basis=basis,
                    raw_entry=raw,entry_fee=f,entry_slip=s)
                entries+=1
            elif action=="VIRTUAL EXIT":
                lot=active.pop(asset,None)
                if lot is None or not audit45_match(qty,lot["qty"]) or not audit45_match(basis,lot["basis"]):
                    raise ValueError("Exit does not match full original entry")
                s=raw*slip;f=(raw-s)*fee
                net=e["proceeds"]-lot["basis"];gross=raw-lot["raw_entry"]
                total_fee=lot["entry_fee"]+f;total_slip=lot["entry_slip"]+s
                if (not audit45_match(raw-s-f,e["proceeds"]) or not audit45_match(net,e["realized"])
                    or not audit45_match(gross-total_fee-total_slip,net)):
                    raise ValueError("Round-trip attribution does not reconcile")
                outcome="BREAKEVEN" if audit45_match(net,zero) else "WIN" if net>zero else "LOSS"
                closed.append({**lot,"exit":target,"exit_price":price,"proceeds":e["proceeds"],
                    "gross":gross,"fees":total_fee,"slippage":total_slip,"cost":total_fee+total_slip,
                    "net":net,"return_pct":net/lot["basis"]*hundred,
                    "hours":trade50_hours(lot["entry"],target),"outcome":outcome})
            else:raise ValueError("Unknown virtual receipt")
        open_lots=[]
        positions={x["asset"]:x for x in r["positions"]}
        if set(positions)!=set(active) or len(positions)!=len(r["positions"]):
            raise ValueError("Open trades and final inventory do not reconcile")
        for asset,lot in sorted(active.items()):
            p=positions[asset]
            if (p["entry"]!=lot["entry"] or not audit45_match(p["qty"],lot["qty"])
                or not audit45_match(p["basis"],lot["basis"])):
                raise ValueError("Open lot identity mismatch")
            gross=p["value"]-lot["raw_entry"];cost=lot["entry_fee"]+lot["entry_slip"]
            net=p["value"]-lot["basis"]
            if not audit45_match(net,p["unrealized"]) or not audit45_match(gross-cost,net):
                raise ValueError("Open mark attribution mismatch")
            open_lots.append({**lot,"mark":p["mark"],"value":p["value"],"gross":gross,
                "fees":lot["entry_fee"],"slippage":lot["entry_slip"],"cost":cost,"net":net,
                "return_pct":net/lot["basis"]*hundred,"hours":trade50_hours(lot["entry"],a["last"])})
        total_fee=sum((x["fees"] for x in closed+open_lots),zero)
        total_slip=sum((x["slippage"] for x in closed+open_lots),zero)
        realized=sum((x["net"] for x in closed),zero);unrealized=sum((x["net"] for x in open_lots),zero)
        if (entries!=a["entries"] or len(closed)!=a["exits"] or entries!=len(closed)+len(open_lots)
            or not audit45_match(realized,a["realized"]) or not audit45_match(unrealized,a["unrealized"])
            or not audit45_match(total_fee,a["fee"]) or not audit45_match(total_slip,a["slippage"])
            or not audit45_match(total_fee+total_slip,a["drag"])):
            raise ValueError("Trade journal totals do not reconcile with accounting audit")
        wins=sum(x["outcome"]=="WIN" for x in closed);losses=sum(x["outcome"]=="LOSS" for x in closed)
        n=len(closed);breakeven=n-wins-losses
        by_asset=[]
        for asset in assets:
            past=[x for x in closed if x["asset"]==asset];opened=[x for x in open_lots if x["asset"]==asset]
            if not past and not opened:continue
            by_asset.append(dict(asset=asset,closed=len(past),open=len(opened),
                wins=sum(x["outcome"]=="WIN" for x in past),
                realized=sum((x["net"] for x in past),zero),
                unrealized=sum((x["net"] for x in opened),zero),
                cost=sum((x["cost"] for x in past+opened),zero)))
        return {**base,"status":"AUDITED","reason":"Round-trips, open inventory, costs and P/L reconcile.",
            "anchor":a["anchor"],"last":a["last"],"latest_capture":a["latest_capture"],
            "entries":entries,"closed":closed,"open_lots":open_lots,"wins":wins,"losses":losses,"breakeven":breakeven,
            "win_rate":Decimal(wins)/n*hundred if n else None,"mean_net":realized/n if n else None,
            "mean_hours":sum((x["hours"] for x in closed),zero)/n if n else None,
            "realized":realized,"unrealized":unrealized,"fee":total_fee,"slippage":total_slip,
            "closed_cost":sum((x["cost"] for x in closed),zero),
            "open_cost":sum((x["cost"] for x in open_lots),zero),"by_asset":by_asset}


def trade50_load(credentials,db=None):
    """On-demand read of both saved virtual histories, with verified heads."""
    if not journal_access(credentials):raise ValueError("Desk access expired")
    started=datetime.now(timezone.utc);binding=account_binding(credentials)
    ref=read_paper("journal_identity",*credentials)
    if not isinstance(ref,str) or not JOURNAL_REF.fullmatch(ref):raise ValueError("Unknown paper account")
    db=db if db is not None else Audit45ReadDB();markets=[]
    for market in REPLAY42_ASSETS:
        if read_paper("journal_identity",*credentials)!=ref or not journal_access(credentials):
            raise ValueError("Trade journal account or access changed")
        try:archive=durable43_restore(db,ref,market)
        except Exception:
            markets.append(dict(market=market,status="BLOCKED",reason="Durable history unavailable or invalid.",count=None))
            continue
        try:q=trade50_market(archive)
        except Exception:
            markets.append(dict(market=market,status="BLOCKED",reason="Accounting or trade attribution did not reconcile.",count=archive["count"]))
            continue
        try:
            head=durable43_page(db.read_page(ref,market,0),ref,market,0,datetime.now(timezone.utc))
            if (head["count"],head["anchor"],head["saved"],head["earliest"])!=(archive["count"],archive["anchor"],archive["anchor_saved"],archive["earliest"]):
                q=dict(market=market,status="REFRESH REQUIRED",reason="Archive changed during the review; refresh.",count=None)
        except Exception:
            q=dict(market=market,status="BLOCKED",reason="Archive head could not be rechecked.",count=None)
        markets.append(q)
    if read_paper("journal_identity",*credentials)!=ref or not journal_access(credentials) or account_binding(credentials)!=binding:
        raise ValueError("Trade journal account or access changed")
    finished=datetime.now(timezone.utc)
    if not risk_snapshot_fresh(started,finished,finished):raise ValueError("Trade journal review expired")
    return dict(binding=binding,ref=ref,started=started,finished=finished,markets=markets)


def trade50_chart(q):
    n=len(q["closed"]);rows=q["closed"][-60:];fig=go.Figure()
    labels=[f"{i+1} · {x['asset']}" for i,x in enumerate(rows,n-len(rows))]
    fig.add_trace(go.Bar(x=labels,y=[float(x["net"]) for x in rows],
        marker_color=[GREEN if x["outcome"]=="WIN" else RED if x["outcome"]=="LOSS" else GRAY for x in rows],
        customdata=[history27_display_time(x["exit"],True) for x in rows],
        hovertemplate="%{x}<br>Exit (LA): %{customdata}<br>Net virtual P/L: $%{y:,.2f}<extra></extra>"))
    fig.update_layout(height=330,margin=dict(l=8,r=8,t=20,b=60),showlegend=False,
        xaxis=dict(title="Closed round-trip # · asset",type="category"),
        yaxis=dict(title="Fictional USD · net of modeled costs",zeroline=True))
    return fig


def show_virtual_trade_journal(credentials):
    with st.expander("Step 50 · Audited virtual trade journal (READ ONLY)",expanded=False):
        st.caption("Pairs exact Step 43 fictional entry and full-exit receipts after Step 45 accounting reconciliation. No actual broker trades or unsaved previews.")
        if st.button("Load / refresh virtual trade journal",key="trade50_load",use_container_width=True):
            st.session_state.pop(TRADE50_STATE,None)
            try:
                with st.spinner("Revalidating archived virtual receipt pairs and attributing costs…"):
                    st.session_state[TRADE50_STATE]=trade50_load(credentials)
            except Exception:st.error("Virtual trade journal unavailable. Refresh authorized access and retry; no writes attempted.")
        h=st.session_state.get(TRADE50_STATE)
        if (not isinstance(h,dict) or h.get("binding")!=account_binding(credentials) or not journal_access(credentials)
            or not risk_snapshot_fresh(h.get("started"),h.get("finished"),datetime.now(timezone.utc))):
            st.session_state.pop(TRADE50_STATE,None);st.info("Load a fresh trade journal. No background requests.");return
        markets=h["markets"];cols=st.columns(3)
        for i,q in enumerate(markets):
            status=q["status"];audited=status=="AUDITED"
            detail=f"{len(q['closed'])} closed round-trips · {len(q['open_lots'])} open lots" if audited else q["reason"]
            card(cols[i],q["market"]+" trade journal",status,GREEN if audited else RED if status=="BLOCKED" else AMBER,detail)
        card(cols[2],"Strategy execution","DISABLED",RED,"Fictional receipts only; no order route")
        stamp=lambda v:history27_display_time(v,True)
        st.caption(f"Read {stamp(h['started'])} – {stamp(h['finished'])} · separate non-atomic reads · archive heads rechecked · five-minute expiry.")
        market=st.selectbox("Inspect virtual trade journal",list(REPLAY42_ASSETS),key="trade50_market")
        q=next(x for x in markets if x["market"]==market)
        if q["status"]!="AUDITED":
            if q["status"] in ("BLOCKED","REFRESH REQUIRED"):st.warning(q["reason"]+" No partial trade metrics inferred.")
            else:st.info("No completed audited interval yet. Trade counts and outcome statistics not inferred.")
            return
        closed=q["closed"];open_lots=q["open_lots"];n=len(closed)
        a,b,c,d=st.columns(4)
        card(a,"Completed virtual round-trips",str(n),BLUE,f"{q['entries']} entries · {len(open_lots)} still open")
        card(b,"Net realized virtual P/L",dec_money(q["realized"]),amount_color(q["realized"]),"Completed full exits only; costs included")
        card(c,"Closed-trade win rate",f"{q['win_rate']:.2f}%" if n else "—",GRAY,
            f"{q['wins']} wins · {q['losses']} losses · {q['breakeven']} breakeven" if n else "Not applicable: no completed trades")
        card(d,"Mean net P/L per closed trade",dec_money(q["mean_net"]),GRAY,
            f"{q['mean_hours']:.1f} mean elapsed calendar hours" if n else "Not applicable: no completed trades")
        st.caption(f"Anchor {stamp(q['anchor'])} · latest saved endpoint {stamp(q['last'])} · checkpoint captured {stamp(q['latest_capture'])}.")
        a,b,c,d=st.columns(4)
        card(a,"Open modeled unrealized P/L",dec_money(q["unrealized"]),amount_color(q["unrealized"]),"Saved mark minus all-in basis")
        card(b,"Modeled commissions",dec_money(q["fee"]),GRAY,"All applied receipts")
        card(c,"Modeled adverse slippage",dec_money(q["slippage"]),GRAY,"All applied receipts")
        card(d,"Total modeled cost",dec_money(q["closed_cost"]+q["open_cost"]),GRAY,
            f"Closed {dec_money(q['closed_cost'])} · open {dec_money(q['open_cost'])}")
        if not q["entries"]:
            st.info("No virtual entries in saved history. Zero realized P/L and costs are verified flat accounting; win rate and trade quality are not established.")
        elif not n:
            st.info("Virtual entries exist, but none has closed. Open-lot marks are unrealized; closed-trade statistics remain unavailable.")
        if n:
            st.markdown("**Closed round-trip net P/L · latest 60**")
            st.plotly_chart(trade50_chart(q),use_container_width=True,key="trade50_net_chart")
            st.markdown("**Completed virtual trades · latest 60**")
            analytics_table([{"Asset":x["asset"],"Original entry (LA)":stamp(x["entry"]),"Original exit (LA)":stamp(x["exit"]),
                "Entry research price":x["entry_price"],"Exit research price":x["exit_price"],"Virtual quantity":x["qty"],
                "All-in basis":dec_money(x["basis"]),"Net proceeds":dec_money(x["proceeds"]),
                "Gross price P/L":dec_money(x["gross"]),"Fees":dec_money(x["fees"]),"Slippage":dec_money(x["slippage"]),
                "Net P/L":dec_money(x["net"]),"Net return":f"{x['return_pct']:+.2f}%",
                "Elapsed calendar hours":f"{x['hours']:.2f}","Outcome":x["outcome"]} for x in closed[-60:][::-1]])
        st.markdown("**Open virtual lots · latest saved endpoint**")
        if open_lots:
            analytics_table([{"Asset":x["asset"],"Original entry (LA)":stamp(x["entry"]),"Entry research price":x["entry_price"],
                "Saved research mark":x["mark"],"Virtual quantity":x["qty"],"All-in basis":dec_money(x["basis"]),
                "Marked value":dec_money(x["value"]),"Entry cost":dec_money(x["cost"]),
                "Unrealized P/L":dec_money(x["net"]),"Modeled mark return":f"{x['return_pct']:+.2f}%",
                "Elapsed calendar hours":f"{x['hours']:.2f}"} for x in open_lots])
        else:st.caption("No open virtual lots.")
        if q["by_asset"]:
            with st.expander("Trade attribution by asset · all saved intervals",expanded=False):
                analytics_table([{"Asset":x["asset"],"Closed trades":x["closed"],"Open lots":x["open"],"Closed wins":x["wins"],
                    "Realized net P/L":dec_money(x["realized"]),"Open unrealized P/L":dec_money(x["unrealized"]),
                    "Modeled costs":dec_money(x["cost"])} for x in q["by_asset"]])
        st.caption("Gross price P/L is unadjusted research-price movement; net includes modeled costs already reflected in virtual equity. "
            "Open marks include entry costs only; no hypothetical exit cost or terminal liquidation is applied. Win rate counts positive net closed round-trips over all closed round-trips, including breakeven in the denominator (audit precision tolerance only). "
            "Counts and averages cover all audited saved intervals; tables and chart are bounded displays. Elapsed calendar hours are not market-hours exposure. "
            "Separate markets; no actual fills, orders, taxes, return forecasts or validated trading edge.")


# Phase 11 Step 51 — audited saved Swing decision funnel and constraint attribution.
FUNNEL51_STATE="_alpaca_virtual_decision_funnel"
FUNNEL51_DECISIONS={
    "ENTRY_REVIEW":"Virtual entry",
    "HOLD_NO_ADD":"Already held · no add",
    "WAIT_SLOT_LIMIT":"Outside top three candidates",
    "BLOCK_ENTRY_RISK":"Selected batch · insufficient pre-open cash",
    "EXIT_REVIEW":"Full virtual exit",
    "WAIT_NO_POSITION":"SELL/SELL · no owned lot",
    "HOLD_REVIEW":"Neutral · retain owned lot",
    "WAIT_NO_SIGNAL":"Neutral · remain flat",
}
FUNNEL51_FIELDS=("total","buy","sell","hold","disagree","held_buy","flat_buy","selected","slots",
    "cash_block","entries","exits","unowned_sell","neutral_hold","neutral_flat")


def funnel51_counts(events):
    """Disjoint original agreement and audited decision partitions."""
    q={k:0 for k in FUNNEL51_FIELDS}
    for e in events:
        v1,v2=e["v1"],e["v2"];d=e["decision"];owned=e["before"]>0
        if v1 not in ("BUY","HOLD","SELL") or v2 not in ("BUY","HOLD","SELL"):
            raise ValueError("Unknown original signal")
        q["total"]+=1
        if v1==v2=="BUY":
            q["buy"]+=1;signal="ENTRY"
            if owned:
                if d!="HOLD_NO_ADD":raise ValueError("Owned buy decision inconsistent")
                q["held_buy"]+=1
            else:
                q["flat_buy"]+=1
                if d=="ENTRY_REVIEW":q["selected"]+=1;q["entries"]+=1
                elif d=="BLOCK_ENTRY_RISK":q["selected"]+=1;q["cash_block"]+=1
                elif d=="WAIT_SLOT_LIMIT":q["slots"]+=1
                else:raise ValueError("Flat buy decision inconsistent")
        elif v1==v2=="SELL":
            q["sell"]+=1;signal="EXIT"
            if d!=("EXIT_REVIEW" if owned else "WAIT_NO_POSITION"):raise ValueError("Sell decision inconsistent")
            q["exits" if owned else "unowned_sell"]+=1
        else:
            q["hold" if v1==v2=="HOLD" else "disagree"]+=1;signal="NEUTRAL"
            if d!=("HOLD_REVIEW" if owned else "WAIT_NO_SIGNAL"):raise ValueError("Neutral decision inconsistent")
            q["neutral_hold" if owned else "neutral_flat"]+=1
        if e["signal"]!=signal or e["action"]!=("VIRTUAL ENTRY" if d=="ENTRY_REVIEW" else "VIRTUAL EXIT" if d=="EXIT_REVIEW" else "NO CHANGE"):
            raise ValueError("Receipt or agreement inconsistent")
    if (q["total"]!=q["buy"]+q["sell"]+q["hold"]+q["disagree"]
        or q["buy"]!=q["held_buy"]+q["flat_buy"] or q["flat_buy"]!=q["slots"]+q["selected"]
        or q["selected"]!=q["entries"]+q["cash_block"] or q["sell"]!=q["exits"]+q["unowned_sell"]
        or q["hold"]+q["disagree"]!=q["neutral_hold"]+q["neutral_flat"]):
        raise ValueError("Decision counts do not reconcile")
    return q


def funnel51_market(archive):
    """Explain only historical decisions in the continuous, audited archive."""
    audit=audit45_reconcile(archive);market=archive["market"];count=audit["count"]
    base=dict(market=market,status=audit["status"],reason=audit["reason"],count=count,rows=[],assets=[])
    if audit["status"]!="RECONCILED":return base
    assets=REPLAY42_ASSETS[market];n_assets=len(assets);events=archive["result"]["events"]
    if count<=0 or audit["checked"]!=count or len(events)!=count*n_assets:
        raise ValueError("Incomplete audited decision coverage")
    rows=[];cash=Decimal(1500);budget=Decimal(500);all_events=[]
    with localcontext() as ctx:
        ctx.prec=60
        for i,ar in enumerate(audit["rows"]):
            block=events[i*n_assets:(i+1)*n_assets];target=ar["target"]
            if len(block)!=n_assets or {e["asset"] for e in block}!=set(assets) or any(e["target"]!=target for e in block):
                raise ValueError("Incomplete exact target decision batch")
            q=funnel51_counts(block)
            ranked=sorted((e for e in block if e["signal"]=="ENTRY" and e["before"]==0),
                key=lambda e:(-e["score"],e["asset"]))
            ranks={e["asset"]:i+1 for i,e in enumerate(ranked)}
            selected=ranked[:3];required=budget*len(selected);funded=cash>=required
            # Same fixed Step42/45 whole-batch policy; prior cash not proceeds
            # from exits on this target. This is attribution, not a new gate.
            if (q["selected"]!=len(selected) or q["flat_buy"]!=len(ranked)
                or q["entries"]!=ar["entries"] or q["exits"]!=ar["exits"]
                or any(e["decision"]!=("ENTRY_REVIEW" if funded else "BLOCK_ENTRY_RISK") for e in selected)
                or any(e["decision"]!="WAIT_SLOT_LIMIT" for e in ranked[3:])):
                raise ValueError("Selected-batch attribution inconsistent")
            detail=[dict(asset=e["asset"],issued=e["issued"],v1=e["v1"],v2=e["v2"],score=e["score"],
                owned=e["before"]>0,rank=ranks.get(e["asset"]),decision=e["decision"],action=e["action"]) for e in block]
            rows.append(dict(target=target,end=ar["end"],captured=ar["captured"],pre_cash=cash,
                required=required,batch_ready=funded if selected else None,counts=q,detail=detail))
            all_events.extend(block);cash=ar["cash"]
        totals=funnel51_counts(all_events)
        if (totals["total"]!=audit["decisions"] or totals["entries"]!=audit["entries"] or totals["exits"]!=audit["exits"]
            or any(totals[k]!=sum(x["counts"][k] for x in rows) for k in FUNNEL51_FIELDS)):
            raise ValueError("Full decision funnel counts do not reconcile")
        by_asset=[dict(asset=a,**funnel51_counts([e for e in all_events if e["asset"]==a])) for a in assets]
        if any(x["total"]!=count for x in by_asset) or any(totals[k]!=sum(x[k] for x in by_asset) for k in FUNNEL51_FIELDS):
            raise ValueError("Asset decision attribution mismatch")
        return {**base,"status":"AUDITED","reason":"Original agreements, batch selection, decisions and receipts reconcile.",
            "anchor":audit["anchor"],"last":audit["last"],"latest_capture":audit["latest_capture"],"rows":rows,
            "assets":by_asset,"totals":totals,"funding_blocked_targets":sum(x["batch_ready"] is False for x in rows)}


def funnel51_load(credentials,db=None):
    """On-demand, read-only saved archive review with market-isolated failures."""
    if not journal_access(credentials):raise ValueError("Desk access expired")
    started=datetime.now(timezone.utc);binding=account_binding(credentials)
    ref=read_paper("journal_identity",*credentials)
    if not isinstance(ref,str) or not JOURNAL_REF.fullmatch(ref):raise ValueError("Unknown paper account")
    db=db if db is not None else Audit45ReadDB();markets=[]
    for market in REPLAY42_ASSETS:
        if read_paper("journal_identity",*credentials)!=ref or not journal_access(credentials):
            raise ValueError("Decision funnel account or access changed")
        try:archive=durable43_restore(db,ref,market)
        except Exception:
            markets.append(dict(market=market,status="BLOCKED",reason="Durable history unavailable or invalid.",count=None))
            continue
        try:q=funnel51_market(archive)
        except Exception:
            markets.append(dict(market=market,status="BLOCKED",reason="Accounting or decision attribution did not reconcile.",count=archive["count"]))
            continue
        try:
            head=durable43_page(db.read_page(ref,market,0),ref,market,0,datetime.now(timezone.utc))
            if (head["count"],head["anchor"],head["saved"],head["earliest"])!=(archive["count"],archive["anchor"],archive["anchor_saved"],archive["earliest"]):
                q=dict(market=market,status="REFRESH REQUIRED",reason="Archive changed during the review; refresh.",count=None)
        except Exception:
            q=dict(market=market,status="BLOCKED",reason="Archive head could not be rechecked.",count=None)
        markets.append(q)
    if read_paper("journal_identity",*credentials)!=ref or not journal_access(credentials) or account_binding(credentials)!=binding:
        raise ValueError("Decision funnel account or access changed")
    finished=datetime.now(timezone.utc)
    if not risk_snapshot_fresh(started,finished,finished):raise ValueError("Decision funnel review expired")
    return dict(binding=binding,ref=ref,started=started,finished=finished,markets=markets)


def funnel51_chart(t):
    labels=["BUY/BUY agreements","Flat BUY/BUY candidates","Selected in top three","Virtual entries"]
    counts=[t[k] for k in ("buy","flat_buy","selected","entries")]
    fig=go.Figure(go.Bar(x=counts,y=labels,orientation="h",marker_color=[PURPLE,BLUE,BLUE,GREEN],
        text=counts,textposition="outside",cliponaxis=False,
        hovertemplate="%{y}: %{x} saved asset decisions<extra></extra>"))
    fig.update_layout(height=270,margin=dict(l=8,r=30,t=10,b=25),showlegend=False,
        xaxis=dict(title="Saved asset decisions",range=[0,max(1,max(counts))*1.17],rangemode="tozero",dtick=1 if max(counts)<10 else None),
        yaxis=dict(autorange="reversed"))
    return fig


def show_virtual_decision_funnel(credentials):
    with st.expander("Step 51 · Audited virtual decision funnel (READ ONLY)",expanded=False):
        st.caption("Explains original Step 43 Swing decisions from saved, independently audited intervals—not live signals, Step 25 selections or actual trade authorization.")
        if st.button("Load / refresh virtual decision funnel",key="funnel51_load",use_container_width=True):
            st.session_state.pop(FUNNEL51_STATE,None)
            try:
                with st.spinner("Revalidating saved decisions and attributing entry and exit constraints…"):
                    st.session_state[FUNNEL51_STATE]=funnel51_load(credentials)
            except Exception:st.error("Decision funnel unavailable. Refresh authorized access and retry; no writes attempted.")
        h=st.session_state.get(FUNNEL51_STATE)
        if (not isinstance(h,dict) or h.get("binding")!=account_binding(credentials) or not journal_access(credentials)
            or not risk_snapshot_fresh(h.get("started"),h.get("finished"),datetime.now(timezone.utc))):
            st.session_state.pop(FUNNEL51_STATE,None);st.info("Load a fresh decision funnel. No background requests.");return
        markets=h["markets"];cols=st.columns(3)
        for i,q in enumerate(markets):
            status=q["status"];audited=status=="AUDITED"
            detail=f"{q['totals']['total']} audited asset decisions · {q['totals']['entries']} virtual entries" if audited else q["reason"]
            card(cols[i],q["market"]+" decisions",status,GREEN if audited else RED if status=="BLOCKED" else AMBER,detail)
        card(cols[2],"Strategy execution","DISABLED",RED,"Saved virtual policy only; no order route")
        stamp=lambda v:history27_display_time(v,True)
        st.caption(f"Read {stamp(h['started'])} – {stamp(h['finished'])} · separate non-atomic reads · archive heads rechecked · five-minute expiry.")
        market=st.selectbox("Inspect virtual decisions",list(REPLAY42_ASSETS),key="funnel51_market")
        q=next(x for x in markets if x["market"]==market)
        if q["status"]!="AUDITED":
            if q["status"] in ("BLOCKED","REFRESH REQUIRED"):st.warning(q["reason"]+" No partial decision counts inferred.")
            else:st.info("No completed audited interval yet. Decision counts and constraints not inferred.")
            return
        t=q["totals"];a,b,c,d=st.columns(4)
        card(a,"Audited asset decisions",str(t["total"]),BLUE,f"{q['count']} saved intervals · {len(REPLAY42_ASSETS[market])} assets each")
        card(b,"BUY/BUY agreements",str(t["buy"]),PURPLE,"Both original models agree on BUY")
        card(c,"Virtual entries",str(t["entries"]),GREEN if t["entries"] else GRAY,"Applied fictional entry receipts")
        card(d,"Virtual exits",str(t["exits"]),BLUE if t["exits"] else GRAY,"Applied fictional full exits")
        st.caption(f"Anchor {stamp(q['anchor'])} · latest saved endpoint {stamp(q['last'])} · checkpoint captured {stamp(q['latest_capture'])}.")
        if not t["buy"]:
            st.info("No original BUY/BUY agreement in the audited saved intervals. No virtual entry was eligible under this fixed policy.")
        elif not t["entries"]:
            st.info("BUY/BUY evidence exists but no virtual entry was applied. Inspect the disjoint funnel outcomes and exact saved decisions below.")
        a,b=st.columns(2)
        with a:
            st.markdown("**Entry decision funnel · all audited intervals**")
            st.plotly_chart(funnel51_chart(t),use_container_width=True,key="funnel51_chart")
        with b:
            st.markdown("**Original signal agreements**")
            analytics_table([{"Original signal pair":"BUY / BUY","Saved decisions":t["buy"]},
                {"Original signal pair":"SELL / SELL","Saved decisions":t["sell"]},
                {"Original signal pair":"HOLD / HOLD","Saved decisions":t["hold"]},
                {"Original signal pair":"Models differ","Saved decisions":t["disagree"]}])
        st.markdown("**Where BUY/BUY decisions ended**")
        a,b,c,d=st.columns(4)
        card(a,"Already held · no add",str(t["held_buy"]),PURPLE,"Existing virtual position")
        card(b,"Outside top three",str(t["slots"]),AMBER,"Lower original score / symbol rank")
        card(c,"Selected · cash blocked",str(t["cash_block"]),AMBER if t["cash_block"] else GRAY,
            f"{q['funding_blocked_targets']} target batches blocked · pre-open cash")
        card(d,"Applied virtual entries",str(t["entries"]),GREEN if t["entries"] else GRAY,"Disjoint BUY/BUY outcomes reconcile")
        st.caption(f"SELL/SELL: {t['exits']} full exits · {t['unowned_sell']} with no owned lot. HOLD/HOLD or differing signals: "
            f"{t['neutral_hold']} retain holdings · {t['neutral_flat']} remain flat.")
        st.markdown("**Inspect exact original target · saved intervals only**")
        target=st.selectbox("Original target (LA)",[x["target"] for x in reversed(q["rows"])],
            format_func=stamp,key="funnel51_target_"+("crypto" if market=="Crypto" else "equity"))
        row=next(x for x in q["rows"] if x["target"]==target)
        a,b,c=st.columns(3)
        card(a,"Pre-open virtual cash",dec_money(row["pre_cash"]),BLUE,"Before any same-target exits or entries")
        card(b,"Selected entry batch cost",dec_money(row["required"]),GRAY,f"{row['counts']['selected']} selected · $500 all-in each")
        card(c,"Selected batch funding","NOT APPLICABLE" if row["batch_ready"] is None else "SUFFICIENT" if row["batch_ready"] else "BLOCKED",
            GRAY if row["batch_ready"] is None else BLUE if row["batch_ready"] else AMBER,
            "No flat BUY/BUY candidates" if row["batch_ready"] is None else "Historical pre-open cash rule")
        analytics_table([{"Asset":e["asset"],"Original issue (LA)":stamp(e["issued"]),"V1":e["v1"],"V2":e["v2"],
            "V1 score":e["score"],"Owned before":"YES" if e["owned"] else "NO","Flat buy rank":e["rank"],
            "Audited decision":FUNNEL51_DECISIONS[e["decision"]],"Virtual receipt":e["action"]} for e in sorted(row["detail"],key=lambda x:x["asset"])])
        with st.expander("Decision counts by asset · all audited intervals",expanded=False):
            analytics_table([{"Asset":x["asset"],"Decisions":x["total"],"BUY/BUY":x["buy"],"SELL/SELL":x["sell"],
                "HOLD/HOLD":x["hold"],"Different models":x["disagree"],"Already held":x["held_buy"],
                "Outside top three":x["slots"],"Cash blocked":x["cash_block"],"Virtual entries":x["entries"],
                "Virtual exits":x["exits"]} for x in q["assets"]])
        st.caption("One asset decision per completed saved interval; counts are not distinct assets or trading frequency. Top three candidates are ranked by original V1 score then symbol; all selected entries require $500 each from pre-open fictional cash, with no same-target exit funding or adding to existing lots. "
            "This describes the unchanged retrospective virtual policy and does not imply missed real trades, a validated edge, broker risk acceptance, or current actionable signals. No missing or unsaved intervals inferred.")


# Phase 11 Step 52 — exact saved directional agreement outcome review.
DIRECTION52_STATE="_alpaca_virtual_direction_outcomes"
DIRECTION52_GROUPS=("BUY/BUY","SELL/SELL","HOLD/HOLD","MODELS DIFFER")


def direction52_stats(rows):
    """Each row is one audited asset-target, not an independent trade."""
    zero=Decimal(0);n=len(rows)
    scored=[x for x in rows if x["agreement"] in ("BUY/BUY","SELL/SELL")]
    matches=sum(x["outcome"]=="MATCH" for x in scored)
    opposite=sum(x["outcome"]=="OPPOSITE" for x in scored)
    neutral=sum(x["outcome"]=="FLAT" for x in scored)
    up=sum(x["move"]=="UP" for x in rows);down=sum(x["move"]=="DOWN" for x in rows)
    flat=sum(x["move"]=="FLAT" for x in rows)
    if n!=up+down+flat or len(scored)!=matches+opposite+neutral:
        raise ValueError("Directional outcome partitions inconsistent")
    return dict(count=n,targets=len({x["target"] for x in rows}),
        up=up,down=down,flat=flat,scored=len(scored),matches=matches,opposite=opposite,
        scored_flat=neutral,unscored=n-len(scored),
        match_rate=Decimal(matches)/len(scored)*100 if scored else None,
        mean=sum((x["change"] for x in rows),zero)/n if n else None)


def direction52_market(archive):
    """Join the audited virtual decision identity to the exact immutable marks.

    This is a descriptive direction check, not an order return, a short-sale
    simulation, or a new strategy. HOLD/HOLD and differing models are unscored.
    """
    audit=audit45_reconcile(archive);market=archive["market"];count=audit["count"]
    base=dict(market=market,status=audit["status"],reason=audit["reason"],count=count,rows=[],groups=[],assets=[],targets=[])
    if audit["status"]!="RECONCILED":return base
    assets=REPLAY42_ASSETS[market];events=archive["result"]["events"];items=archive["report"]["items"]
    expected=count*len(assets)
    if count<=0 or audit["checked"]!=count or len(events)!=expected or len(items)!=expected:
        raise ValueError("Incomplete audited directional evidence")
    by={(x["target"],x["asset"]):x for x in items}
    if len(by)!=expected:raise ValueError("Duplicate source for direction outcome")
    seen=set();rows=[];target_rows=[];zero=Decimal(0)
    with localcontext() as ctx:
        ctx.prec=60
        for i,ar in enumerate(audit["rows"]):
            target=ar["target"];block=events[i*len(assets):(i+1)*len(assets)];detail=[]
            if {e["asset"] for e in block}!=set(assets) or any(e["target"]!=target for e in block):
                raise ValueError("Incomplete saved target outcomes")
            for e in block:
                key=(target,e["asset"]);x=by.get(key)
                if key in seen or x is None or x["market"]!=market or x["status"]!="EVALUATED" or x["end"]!=ar["end"]:
                    raise ValueError("Outcome source identity inconsistent")
                seen.add(key);ev=x["evaluation"];start,end=ev["start"],ev["end"]
                if (e["v1"]!=x["v1"] or e["v2"]!=x["v2"] or e["issued"]!=x["issued"]
                    or any(not isinstance(v,Decimal) or not v.is_finite() or v<=zero for v in (start,end))
                    or not x["issued"]<target<ar["end"]<x["complete"]<=ev["stamp"]<=ar["captured"]):
                    raise ValueError("Outcome evidence chronology or price inconsistent")
                agreement=e["v1"]+"/"+e["v2"] if e["v1"]==e["v2"] else "MODELS DIFFER"
                if agreement not in DIRECTION52_GROUPS:raise ValueError("Unknown signal agreement")
                # Compare exact saved marks, never displayed rounded percentages.
                move="UP" if end>start else "DOWN" if end<start else "FLAT"
                if agreement in ("BUY/BUY","SELL/SELL"):
                    outcome="FLAT" if move=="FLAT" else "MATCH" if (agreement=="BUY/BUY" and move=="UP") or (agreement=="SELL/SELL" and move=="DOWN") else "OPPOSITE"
                else:outcome="NOT SCORED"
                detail.append(dict(asset=e["asset"],target=target,end=ar["end"],issued=x["issued"],
                    evaluated=ev["stamp"],v1=e["v1"],v2=e["v2"],agreement=agreement,start=start,mark=end,
                    change=(end/start-1)*100,move=move,outcome=outcome,decision=e["decision"],action=e["action"]))
            rows.extend(detail)
            target_rows.append(dict(target=target,end=ar["end"],captured=ar["captured"],
                detail=detail,stats=direction52_stats(detail)))
        if seen!=set(by) or len(rows)!=expected:raise ValueError("Missing exact saved outcomes")
        totals=direction52_stats(rows)
        groups=[dict(agreement=g,**direction52_stats([x for x in rows if x["agreement"]==g])) for g in DIRECTION52_GROUPS]
        by_asset=[dict(asset=a,**direction52_stats([x for x in rows if x["asset"]==a])) for a in assets]
        if totals["targets"]!=count or any(x["count"]!=count for x in by_asset):
            raise ValueError("Outcome coverage mismatch")
        for k in ("count","up","down","flat","scored","matches","opposite","scored_flat","unscored"):
            if totals[k]!=sum(x[k] for x in groups) or totals[k]!=sum(x[k] for x in by_asset):
                raise ValueError("Outcome summaries do not reconcile")
        if sum(x["action"]=="VIRTUAL ENTRY" for x in rows)!=audit["entries"] or sum(x["action"]=="VIRTUAL EXIT" for x in rows)!=audit["exits"]:
            raise ValueError("Outcome action counts differ from accounting audit")
        return {**base,"status":"AUDITED","reason":"Original saved signal identities and endpoint marks reconcile.",
            "anchor":audit["anchor"],"last":audit["last"],"latest_capture":audit["latest_capture"],
            "rows":rows,"groups":groups,"assets":by_asset,"targets":target_rows,"totals":totals}


def direction52_load(credentials,db=None):
    """On-demand read of each reconciled virtual archive, no new sources."""
    if not journal_access(credentials):raise ValueError("Desk access expired")
    started=datetime.now(timezone.utc);binding=account_binding(credentials)
    ref=read_paper("journal_identity",*credentials)
    if not isinstance(ref,str) or not JOURNAL_REF.fullmatch(ref):raise ValueError("Unknown paper account")
    db=db if db is not None else Audit45ReadDB();markets=[]
    for market in REPLAY42_ASSETS:
        if read_paper("journal_identity",*credentials)!=ref or not journal_access(credentials):
            raise ValueError("Direction outcome account or access changed")
        try:archive=durable43_restore(db,ref,market)
        except Exception:
            markets.append(dict(market=market,status="BLOCKED",reason="Durable history unavailable or invalid.",count=None))
            continue
        try:q=direction52_market(archive)
        except Exception:
            markets.append(dict(market=market,status="BLOCKED",reason="Accounting or exact outcome attribution did not reconcile.",count=archive["count"]))
            continue
        try:
            head=durable43_page(db.read_page(ref,market,0),ref,market,0,datetime.now(timezone.utc))
            if (head["count"],head["anchor"],head["saved"],head["earliest"])!=(archive["count"],archive["anchor"],archive["anchor_saved"],archive["earliest"]):
                q=dict(market=market,status="REFRESH REQUIRED",reason="Archive changed during the review; refresh.",count=None)
        except Exception:
            q=dict(market=market,status="BLOCKED",reason="Archive head could not be rechecked.",count=None)
        markets.append(q)
    if read_paper("journal_identity",*credentials)!=ref or not journal_access(credentials) or account_binding(credentials)!=binding:
        raise ValueError("Direction outcome account or access changed")
    finished=datetime.now(timezone.utc)
    if not risk_snapshot_fresh(started,finished,finished):raise ValueError("Direction outcome review expired")
    return dict(binding=binding,ref=ref,started=started,finished=finished,markets=markets)


def direction52_chart(q):
    fig=go.Figure();groups=q["groups"]
    for key,label,color in (("up","Price rose",GREEN),("down","Price fell",RED),("flat","Unchanged",GRAY)):
        fig.add_trace(go.Bar(x=[x["agreement"] for x in groups],y=[x[key] for x in groups],
            name=label,marker_color=color,hovertemplate="%{x}<br>"+label+": %{y} saved asset-targets<extra></extra>"))
    fig.update_layout(height=320,margin=dict(l=8,r=8,t=35,b=35),barmode="stack",
        legend=dict(orientation="h",y=1.13),yaxis=dict(title="Audited asset-targets",rangemode="tozero",dtick=1 if q["totals"]["count"]<10 else None),
        xaxis=dict(title="Original V1/V2 agreement",type="category"))
    return fig


def show_direction_outcomes(credentials):
    with st.expander("Step 52 · Audited directional agreement outcomes (READ ONLY)",expanded=False):
        st.caption("Original V1/V2 agreement versus saved Step 13 open-to-next-open price movement over the exact audited Step 43 intervals. Not trade returns or current predictions.")
        if st.button("Load / refresh directional outcomes",key="direction52_load",use_container_width=True):
            st.session_state.pop(DIRECTION52_STATE,None)
            try:
                with st.spinner("Revalidating original signals and exact saved price outcomes…"):
                    st.session_state[DIRECTION52_STATE]=direction52_load(credentials)
            except Exception:st.error("Directional outcome review unavailable. Refresh authorized access and retry; no writes attempted.")
        h=st.session_state.get(DIRECTION52_STATE)
        if (not isinstance(h,dict) or h.get("binding")!=account_binding(credentials) or not journal_access(credentials)
            or not risk_snapshot_fresh(h.get("started"),h.get("finished"),datetime.now(timezone.utc))):
            st.session_state.pop(DIRECTION52_STATE,None);st.info("Load a fresh directional outcome review. No background requests.");return
        markets=h["markets"];cols=st.columns(3)
        for i,q in enumerate(markets):
            status=q["status"]
            detail=f"{q['totals']['count']} matched asset-targets · {q['count']} distinct targets" if status=="AUDITED" else q["reason"]
            card(cols[i],q["market"]+" outcomes",status,GREEN if status=="AUDITED" else RED if status=="BLOCKED" else AMBER,detail)
        card(cols[2],"Strategy execution","DISABLED",RED,"Research evidence only; no order route")
        stamp=lambda v:history27_display_time(v,True)
        pct=lambda v:f"{v:.2f}%" if v is not None else "—"
        signed=lambda v:f"{v:+.2f}%" if v is not None else "—"
        st.caption(f"Read {stamp(h['started'])} – {stamp(h['finished'])} · separate non-atomic reads · archive heads rechecked · five-minute expiry.")
        market=st.selectbox("Inspect directional outcomes",list(REPLAY42_ASSETS),key="direction52_market")
        q=next(x for x in markets if x["market"]==market)
        if q["status"]!="AUDITED":
            if q["status"] in ("BLOCKED","REFRESH REQUIRED"):st.warning(q["reason"]+" No partial outcome metrics inferred.")
            else:st.info("No completed audited interval yet. No directional performance inferred.")
            show_individual_model_comparison(q)
            return
        t=q["totals"];buy,sell=q["groups"][:2]
        a,b,c,d=st.columns(4)
        card(a,"Audited original targets",str(t["targets"]),BLUE,f"{t['count']} matched asset-targets")
        card(b,"BUY/BUY direction matches",f"{buy['matches']} / {buy['scored']}" if buy["scored"] else "—",PURPLE,
            pct(buy["match_rate"])+" rose" if buy["scored"] else "No audited BUY/BUY outcomes")
        card(c,"SELL/SELL direction matches",f"{sell['matches']} / {sell['scored']}" if sell["scored"] else "—",PURPLE,
            pct(sell["match_rate"])+" fell" if sell["scored"] else "No audited SELL/SELL outcomes")
        card(d,"Directional match rate",pct(t["match_rate"]),GRAY,
            f"{t['matches']} of {t['scored']} directional agreements · {t['scored_flat']} unchanged" if t["scored"] else "No directional agreements to score")
        st.caption(f"Anchor {stamp(q['anchor'])} · latest saved endpoint {stamp(q['last'])} · checkpoint captured {stamp(q['latest_capture'])}.")
        if t["targets"]<2:st.info("Only one distinct original target is audited. Multiple assets in this target are not multiple independent observations; no predictive conclusion follows.")
        elif not t["scored"]:st.info("No BUY/BUY or SELL/SELL agreements are present in saved intervals. Neutral and differing signals have no directional match rate.")
        st.markdown("**Observed price direction by original agreement**")
        st.plotly_chart(direction52_chart(q),use_container_width=True,key="direction52_moves")
        analytics_table([{"Agreement":x["agreement"],"Asset-targets":x["count"],"Distinct targets":x["targets"],
            "Up":x["up"],"Down":x["down"],"Flat":x["flat"],"Mean raw price change":signed(x["mean"]),
            "Matches":x["matches"] if x["scored"] else None,"Opposite":x["opposite"] if x["scored"] else None,
            "Match rate":pct(x["match_rate"])} for x in q["groups"]])
        st.markdown("**Inspect exact saved target and outcome**")
        target=st.selectbox("Original target (LA)",[x["target"] for x in reversed(q["targets"])],format_func=stamp,
            key="direction52_target_"+("crypto" if market=="Crypto" else "equity"))
        row=next(x for x in q["targets"] if x["target"]==target)
        st.caption(f"Original interval: {stamp(row['target'])} → {stamp(row['end'])} · captured {stamp(row['captured'])}.")
        analytics_table([{"Asset":e["asset"],"Original issue (LA)":stamp(e["issued"]),"V1":e["v1"],"V2":e["v2"],
            "Original research open":e["start"],"Next research open":e["mark"],"Raw price change":signed(e["change"]),
            "Observed direction":e["move"],"Agreement outcome":e["outcome"],
            "Audited decision":FUNNEL51_DECISIONS[e["decision"]],"Virtual receipt":e["action"],
            "Evaluation saved (LA)":stamp(e["evaluated"])} for e in sorted(row["detail"],key=lambda x:x["asset"])])
        with st.expander("Directional outcomes by asset · all audited intervals",expanded=False):
            analytics_table([{"Asset":x["asset"],"Asset-targets":x["count"],"Directional agreements":x["scored"],
                "Matches":x["matches"] if x["scored"] else None,"Opposite":x["opposite"] if x["scored"] else None,
                "Directional flat":x["scored_flat"] if x["scored"] else None,"Match rate":pct(x["match_rate"]),
                "Mean raw price change":signed(x["mean"])} for x in q["assets"]])
        st.caption("BUY/BUY matches a strictly higher next open; SELL/SELL matches a strictly lower next open. Unchanged price is a separate non-match included in the directional denominator. HOLD/HOLD and differing signals are not scored. "
            "Price changes are raw saved research-mark changes before costs, not actual returns, avoided losses, short trades, unrealized P/L or trading recommendations. "
            "Asset-targets may be correlated; descriptive matches are not statistical validation. Separate markets, no BTC Macro, unsaved targets, backfill, new storage or execution authority.")
        show_individual_model_comparison(q)


# Phase 11 Step 53 — paired individual model outcomes from the SAME Step52 read.
def model53_scored(action,move):
    if action not in ("BUY","SELL","HOLD") or move not in ("UP","DOWN","FLAT"):
        raise ValueError("Invalid saved signal or movement")
    if action=="HOLD":return "NOT SCORED"
    if move=="FLAT":return "FLAT"
    return "MATCH" if (action=="BUY" and move=="UP") or (action=="SELL" and move=="DOWN") else "OPPOSITE"


def model53_stats(rows,key):
    if key not in ("v1","v2"):raise ValueError("Unknown original model")
    n=len(rows);scored=[x for x in rows if x[key]!="HOLD"]
    results=[model53_scored(x[key],x["move"]) for x in rows]
    matches=results.count("MATCH");opposite=results.count("OPPOSITE");flat=results.count("FLAT")
    holds=results.count("NOT SCORED")
    buy=sum(x[key]=="BUY" for x in rows);sell=sum(x[key]=="SELL" for x in rows)
    if len(scored)!=matches+opposite+flat or n!=buy+sell+holds or len(scored)!=buy+sell:
        raise ValueError("Model outcome counts do not reconcile")
    return dict(count=n,targets=len({x["target"] for x in rows}),directional=len(scored),
        directional_targets=len({x["target"] for x in scored}),buy=buy,sell=sell,hold=holds,
        matches=matches,opposite=opposite,flat=flat,
        coverage=Decimal(len(scored))/n*100 if n else None,
        match_rate=Decimal(matches)/len(scored)*100 if scored else None)


def model53_partition(rows):
    """Separate common directional rows from each model's exclusive coverage."""
    all_v1=model53_stats(rows,"v1");all_v2=model53_stats(rows,"v2")
    paired=[];only1=[];only2=[];neither=[]
    for x in rows:
        a=x["v1"]!="HOLD";b=x["v2"]!="HOLD"
        (paired if a and b else only1 if a else only2 if b else neither).append(x)
    p1=model53_stats(paired,"v1");p2=model53_stats(paired,"v2")
    e1=model53_stats(only1,"v1");e2=model53_stats(only2,"v2")
    both_match=v1_match=v2_match=neither_match=0
    for x in paired:
        a=model53_scored(x["v1"],x["move"])=="MATCH";b=model53_scored(x["v2"],x["move"])=="MATCH"
        if a and b:both_match+=1
        elif a:v1_match+=1
        elif b:v2_match+=1
        else:neither_match+=1
    same=sum(x["v1"]==x["v2"] for x in paired);conflict=len(paired)-same
    if (len(rows)!=len(paired)+len(only1)+len(only2)+len(neither)
        or p1["matches"]!=both_match+v1_match or p2["matches"]!=both_match+v2_match
        or len(paired)!=both_match+v1_match+v2_match+neither_match
        or v1_match+v2_match>conflict):
        raise ValueError("Paired model partition inconsistent")
    for a,p,e in ((all_v1,p1,e1),(all_v2,p2,e2)):
        if any(a[k]!=p[k]+e[k] for k in ("directional","buy","sell","matches","opposite","flat")):
            raise ValueError("Individual and paired samples do not reconcile")
    return dict(count=len(rows),v1=all_v1,v2=all_v2,pair_v1=p1,pair_v2=p2,exclusive_v1=e1,exclusive_v2=e2,
        paired=len(paired),paired_targets=p1["targets"],same=same,conflict=conflict,
        neither=len(neither),both_match=both_match,v1_match=v1_match,v2_match=v2_match,neither_match=neither_match,
        gap=(Decimal(p1["matches"]-p2["matches"])/len(paired)*100 if paired else None))


def model53_report(q):
    """Pure projection of current verified Step52 evidence; no new read/write.

    Same asset-target identities, exact saved marks, and original signal labels.
    Own-sample match rates have distinct denominators; only the common
    directional subset permits a paired descriptive comparison.
    """
    if q["status"]!="AUDITED":return dict(status=q["status"],reason=q["reason"])
    market=q["market"];assets=REPLAY42_ASSETS[market];rows=q["rows"];n=q["count"]
    if type(n) is not int or n<=0 or len(rows)!=n*len(assets) or q["totals"]["count"]!=len(rows):
        raise ValueError("Incomplete audited model comparison")
    tmap={};identities=set()
    for x in rows:
        key=(x["target"],x["asset"])
        if key in identities or x["asset"] not in assets or not q["anchor"]<=x["target"]<x["end"]<=q["last"]:
            raise ValueError("Invalid exact model identity")
        identities.add(key);start=x["start"];end=x["mark"]
        if (not isinstance(start,Decimal) or not isinstance(end,Decimal) or not start.is_finite() or not end.is_finite()
            or start<=0 or end<=0 or x["move"]!=("UP" if end>start else "DOWN" if end<start else "FLAT")):
            raise ValueError("Model outcome mark inconsistent")
        agreement=x["v1"]+"/"+x["v2"] if x["v1"]==x["v2"] else "MODELS DIFFER"
        if agreement!=x["agreement"] or (x["outcome"]!=model53_scored(x["v1"],x["move"]) if agreement in ("BUY/BUY","SELL/SELL") else x["outcome"]!="NOT SCORED"):
            raise ValueError("Original agreement and model outcome inconsistent")
        model53_scored(x["v1"],x["move"]);model53_scored(x["v2"],x["move"])
        tmap.setdefault(x["target"],[]).append(x)
    if len(tmap)!=n or any({x["asset"] for x in group}!=set(assets) for group in tmap.values()):
        raise ValueError("Model comparison target coverage differs")
    # Verify each partition against Step52's own consensus totals. A common
    # sample includes agreements AND directly opposing directional calls.
    with localcontext() as ctx:
        ctx.prec=60
        full=model53_partition(rows)
        if (full["same"]!=q["totals"]["scored"] or full["both_match"]!=q["totals"]["matches"]
            or full["neither"]!=next(x["count"] for x in q["groups"] if x["agreement"]=="HOLD/HOLD")):
            raise ValueError("Consensus and individual counts do not reconcile")
        targets=[dict(target=t,**model53_partition(group)) for t,group in sorted(tmap.items())]
        for k in ("count","paired","same","conflict","neither","both_match","v1_match","v2_match","neither_match"):
            if full[k]!=sum(x[k] for x in targets):raise ValueError("Per-target model counts do not reconcile")
        return dict(status="AUDITED",market=market,count=n,summary=full,targets=targets)


def model53_chart(r):
    s=r["summary"];fig=go.Figure()
    for key,label,color in (("matches","Match",GREEN),("opposite","Opposite",RED),("flat","Unchanged",GRAY)):
        fig.add_trace(go.Bar(x=["V1","V2"],y=[s["pair_v1"][key],s["pair_v2"][key]],
            name=label,marker_color=color,hovertemplate="%{x}<br>"+label+": %{y}<extra></extra>"))
    fig.update_layout(height=270,margin=dict(l=8,r=8,t=35,b=25),barmode="stack",
        legend=dict(orientation="h",y=1.15),yaxis=dict(title="Common directional asset-targets",rangemode="tozero",
            dtick=1 if s["paired"]<10 else None),xaxis=dict(type="category"))
    return fig


def show_individual_model_comparison(q):
    with st.expander("Step 53 · Audited V1 vs V2 paired model review (READ ONLY)",expanded=False):
        st.caption("Uses the same verified Step 52 snapshot and selected market above; no separate refresh or additional requests.")
        try:r=model53_report(q)
        except Exception:st.warning("Model comparison could not be reconciled to the audited outcomes. Refresh Step 52; no partial metrics inferred.");return
        if r["status"]!="AUDITED":
            if r["status"] in ("BLOCKED","REFRESH REQUIRED"):
                st.warning("Verified outcome evidence unavailable. No individual model performance inferred.")
            else:st.info("No completed audited interval yet. No individual model performance inferred.")
            return
        s=r["summary"];v1=s["v1"];v2=s["v2"];p1=s["pair_v1"];p2=s["pair_v2"]
        pct=lambda v:f"{v:.2f}%" if v is not None else "—"
        pp=lambda v:f"{v:+.2f} pp" if v is not None else "—"
        a,b,c,d=st.columns(4)
        card(a,"V1 directional match rate",pct(v1["match_rate"]),BLUE,
            f"{v1['matches']} / {v1['directional']} directional · coverage {pct(v1['coverage'])}" if v1["directional"] else "No directional V1 calls")
        card(b,"V2 directional match rate",pct(v2["match_rate"]),PURPLE,
            f"{v2['matches']} / {v2['directional']} directional · coverage {pct(v2['coverage'])}" if v2["directional"] else "No directional V2 calls")
        card(c,"Both directional",str(s["paired"]),BLUE,
            f"{s['paired_targets']} distinct targets · {s['same']} agree · {s['conflict']} oppose")
        card(d,"Paired V1 minus V2",pp(s["gap"]),GRAY,
            "Same asset-target denominator · descriptive only" if s["paired"] else "No common directional calls")
        if r["count"]<2:
            st.info("Only one distinct original target is audited. Asset outcomes may be correlated; neither model's quality or incremental value is established.")
        elif not s["paired"]:
            st.info("The models have no common directional asset-targets in saved intervals; a paired directional comparison is unavailable.")
        st.markdown("**Individual original model coverage · own samples**")
        analytics_table([{"Model":name,"BUY":x["buy"],"SELL":x["sell"],"HOLD":x["hold"],
            "Directional calls":x["directional"],"Directional targets":x["directional_targets"],"Coverage":pct(x["coverage"]),
            "Matches":x["matches"] if x["directional"] else None,"Opposite":x["opposite"] if x["directional"] else None,
            "Unchanged":x["flat"] if x["directional"] else None,"Match rate":pct(x["match_rate"])}
            for name,x in (("V1",v1),("V2",v2))])
        st.markdown("**Direct comparison · both models directional on identical asset-targets**")
        if s["paired"]:
            left,right=st.columns(2)
            with left:st.plotly_chart(model53_chart(r),use_container_width=True,key="model53_paired")
            with right:
                analytics_table([{"Paired outcome":"Both matched","Count":s["both_match"]},
                    {"Paired outcome":"V1 only matched","Count":s["v1_match"]},
                    {"Paired outcome":"V2 only matched","Count":s["v2_match"]},
                    {"Paired outcome":"Neither matched","Count":s["neither_match"]}])
                st.caption(f"Common-sample match rates: V1 {pct(p1['match_rate'])} · V2 {pct(p2['match_rate'])}. "
                    "Same-direction agreements necessarily have identical outcomes; only opposing directional calls can distinguish paired matches.")
        else:st.caption("No common directional observations. No paired match rates or difference inferred.")
        st.markdown("**Exclusive directional calls · other model HOLD**")
        analytics_table([{"Model":"V1 only" if key=="exclusive_v1" else "V2 only",
            "Calls":x["directional"],"Distinct targets":x["directional_targets"],
            "Matches":x["matches"] if x["directional"] else None,"Opposite":x["opposite"] if x["directional"] else None,
            "Unchanged":x["flat"] if x["directional"] else None,"Match rate":pct(x["match_rate"])}
            for key in ("exclusive_v1","exclusive_v2") for x in (s[key],)])
        st.caption(f"Both models HOLD: {s['neither']} saved asset-targets, not scored. Exclusive calls are different samples, not a head-to-head comparison.")
        st.markdown("**Model outcomes by original target · latest 60**")
        analytics_table([{"Target (LA)":history27_display_time(x["target"],True),
            "V1 calls":x["v1"]["directional"],"V1 matches":x["v1"]["matches"] if x["v1"]["directional"] else None,
            "V2 calls":x["v2"]["directional"],"V2 matches":x["v2"]["matches"] if x["v2"]["directional"] else None,
            "Common directional":x["paired"],"Paired V1 − V2":pp(x["gap"]),
            "Opposing calls":x["conflict"],"V1 only calls":x["exclusive_v1"]["directional"],"V2 only calls":x["exclusive_v2"]["directional"]}
            for x in r["targets"][-60:][::-1]])
        st.caption("A BUY matches a higher saved next open; SELL matches a lower one; unchanged is a non-match, HOLD is excluded from directional rates. "
            "Each original asset-target is counted once. Coverage and distinct targets are reported with denominators; correlations, sample selection and differing coverage limit interpretation. "
            "No current signals, return estimates, automatic model selection, parameter changes, statistical significance, or execution authority.")


def show_snapshot(snapshot, credentials=None):
    account = snapshot["account"]
    currency = text(account.get("currency"), "")
    eq, delta, delta_pct = account_summary(account)
    status = text(account.get("status"))
    start = snapshot["started_utc"]
    end = snapshot["finished_utc"]
    st.success("Paper API authenticated · account read successful")
    if snapshot.get("errors"):
        st.warning("Partial snapshot: one or more lists could not be retrieved. "
                   "Unavailable sections are not treated as empty.")
    st.caption(f"Snapshot requests: {start:%Y-%m-%d %H:%M:%S}–{end:%H:%M:%S} UTC · "
               f"Account currency: {currency or 'not reported'} · "
               "On-demand broker data, not a live streaming feed.")
    cols = st.columns(5)
    card(cols[0], "Paper equity", money(eq, currency), BLUE, "Simulated account value")
    card(cols[1], "Cash", money(account.get("cash"), currency), GREEN, "Account cash")
    card(cols[2], "Buying power", money(account.get("buying_power"), currency), PURPLE, "Broker-reported; may include margin")
    card(cols[3], "Equity change", money(delta, currency, signed=True), amount_color(delta),
         f"{percent(delta_pct)} vs broker's last equity")
    flags = [("Account blocked", account.get("account_blocked")),
             ("Trading blocked", account.get("trading_blocked")),
             ("User trading suspension", account.get("trade_suspended_by_user"))]
    blocked = any(v is True for _, v in flags)
    card(cols[4], "Account status", status, RED if blocked or status != "ACTIVE" else GREEN,
         "Manual PAPER flag enabled" if execution_enabled() else "Supervised PAPER test flag set" if supervised_flag() else "Order submission disabled in this app")
    if blocked:
        st.warning("Broker restriction reported: " + ", ".join(label for label, value in flags if value is True))
    if any(v is None for _, v in flags):
        st.caption("One or more broker restriction flags were not returned.")
    st.caption("Equity change is based on the broker's last-equity field, not realized return. "
               "Cash flows or broker snapshot timing may affect it.")

    if credentials is not None:
        show_executive_overview(credentials)
        show_ownership_baseline61(credentials)
        show_ownership_bridge62(credentials)
        show_intent_isolation63()
        show_intent_registry64(credentials)
        show_strategy_scanner(credentials)
        show_strategy_backtest(credentials)
        show_adaptive_research(credentials)
        show_strategy_forward_ledger(credentials)
        show_portfolio_risk(snapshot, credentials)
        show_research_planner(snapshot, credentials)
        show_order_journal(snapshot, credentials)
        show_strategy_control(snapshot, credentials)
        show_strategy_preparation(snapshot, credentials)
        show_strategy_intent_journal(credentials)
        show_strategy_gateway(credentials)
        show_supervised_execution(credentials)
        show_fill_ownership(credentials)
        show_strategy_ownership_rehearsal(credentials)
        show_strategy_decision_engine(credentials)
        show_strategy_monitor(credentials)
        show_strategy_source_health(credentials)
        show_strategy_history_explorer(credentials)
        show_strategy_entry_outcomes(credentials)
        show_strategy_readiness(credentials)
        show_strategy_batch_outcomes(credentials)
        show_strategy_cohort_archive(credentials)
        show_strategy_cohort_benchmark(credentials)
        show_strategy_performance_history(credentials)
        show_strategy_attribution_scorecard(credentials)
        show_forward_acceptance_review(credentials)
        show_monitor_diagnostics(credentials)
        show_monitor_stabilization(credentials)
        show_forward_collection_health(credentials)
        show_strategy_lifecycle_rehearsal(credentials)
        show_recorded_lifecycle_replay(credentials)
        show_durable_virtual_portfolio(credentials)
        show_virtual_accounting_audit(credentials)
        show_virtual_portfolio_comparison(credentials)
        show_virtual_checkpoint_health(credentials)
        show_virtual_exposure(credentials)
        show_virtual_trade_journal(credentials)
        show_virtual_decision_funnel(credentials)
        show_direction_outcomes(credentials)
        show_portfolio_analytics(credentials)
        show_order_preview(credentials)
        show_order_status_lookup(credentials)

    st.subheader("Open paper positions")
    positions = section_data(snapshot, "positions")
    if positions is not None:
        if not positions:
            st.info("No open positions in the returned paper account snapshot.")
        else:
            frame = positions_frame(positions)
            pl = frame["Unrealized P/L"]
            total = pl.sum() if pl.notna().all() else None
            m1, m2 = st.columns(2)
            m1.metric("Open positions", str(len(positions)))
            m2.metric("Total unrealized P/L", money(total, currency, signed=True))
            if total is None:
                st.caption("Total unavailable because one or more position P/L values are missing.")
            fig = positions_chart(frame, currency)
            if fig is not None:
                st.plotly_chart(fig, use_container_width=True, key="alpaca_readonly_pl")
                if len(frame) > 20:
                    st.caption("Chart shows up to 20 positions with the largest absolute reported P/L; table includes all returned positions.")
            show_table(frame, currency, ("Avg entry", "Broker price", "Market value", "Cost basis", "Unrealized P/L"),
                       ("Quantity",), ("Unrealized P/L %",))

    st.subheader("Paper orders & executions")
    open_tab, recent_tab, fills_tab = st.tabs(["Open orders", "Recent orders", "Trade fills"])
    with open_tab:
        orders = section_data(snapshot, "open_orders")
        if orders is not None:
            st.caption("Open-order query · up to 500 results · newest first.")
            if len(orders) == 500:
                st.warning("Result limit reached; additional open orders may exist.")
            if not orders:
                st.info("No open orders returned.")
            else:
                show_table(orders_frame(orders), currency,
                           ("Notional", "Avg fill price", "Limit price", "Stop price"), ("Quantity", "Filled qty"))
    with recent_tab:
        orders = section_data(snapshot, "recent_orders")
        if orders is not None:
            st.caption("Most recent 100 orders across all statuses (not complete order history).")
            if not orders:
                st.info("No recent orders returned.")
            else:
                show_table(orders_frame(orders), currency,
                           ("Notional", "Avg fill price", "Limit price", "Stop price"), ("Quantity", "Filled qty"))
    with fills_tab:
        fills = section_data(snapshot, "fills")
        if fills is not None:
            st.caption("Up to 100 recent executions, including partial fills; excludes deposits, fees and other activity types.")
            if not fills:
                st.info("No trade fills returned.")
            else:
                show_table(fills_frame(fills), currency, ("Fill price",), ("Quantity",))
    with st.expander("Account & connection details"):
        st.write("Non-marginable buying power:", money(account.get("non_marginable_buying_power"), currency))
        st.write("Last-equity snapshot date (if provided):", text(account.get("balance_asof")))
        for label, flag in flags:
            st.write(label + ":", "Yes" if flag is True else "No" if flag is False else "Not reported")
        st.caption("Fixed Alpaca paper trading host only. Manual limit POST is gated by the DEV paper flag, "
                   "explicit confirmation, fresh validation and a broker client ID. "
                   "No live brokerage endpoints, cancellations or automation. Step 16 confirmed journal imports and Step 17 non-executable test controls write to Supabase.")


def main():
    st.set_page_config(page_title="Alpaca Trading Desk", layout="wide")
    st.title("Alpaca Trading Desk")
    st.caption("PAPER TRADING ONLY · " + ("MANUAL EXECUTION ENABLED" if execution_enabled() else "SUPERVISED TEST FLAG SET" if supervised_flag() else "BROKER READ-ONLY")
               + " · Simulated buying power and trades")
    settings = get_settings()
    missing = [name for name in CREDENTIALS if not settings[name]]
    if missing or len(settings[CREDENTIALS[2]]) < 24:
        clear_desk()
        st.warning("Paper desk is not configured or its access passphrase is too short.")
        if missing:
            st.write("Missing Streamlit Secrets entries: " + ", ".join(missing))
        st.caption("Configure paper credentials and a separate strong random access passphrase of at least "
                   "24 characters in the private Streamlit app's Secrets settings. "
                   "Do not put keys in GitHub source code or chat.")
        return
    if not unlock_desk(settings[CREDENTIALS[2]]):
        return
    if execution_enabled():
        st.warning("DEV manual paper execution is armed. One buy slot and one sell slot per UTC day; "
                   "limit orders only, no cancellations or automation. Use a single operator/app.")
    else:
        st.caption("Manual paper execution is disabled; previews and broker status queries are read-only.")
    refresh_col, lock_col = st.columns([4, 1])
    with refresh_col:
        refresh = st.button("Connect / refresh paper snapshot", type="primary", key="alpaca_readonly_refresh")
    with lock_col:
        if st.button("Lock desk", key="alpaca_readonly_lock", use_container_width=True):
            clear_desk()
            st.rerun()
    st.caption("Snapshot refresh is manual. Desk access expires after 30 minutes on the next app interaction.")
    if refresh:
        st.session_state.pop(ANALYTICS_STATE, None)
        st.session_state.pop(STRATEGY_STATE, None)
        st.session_state.pop(STRATEGY_REVIEW_STATE, None)
        st.session_state.pop(JOURNAL_STATE, None)
        st.session_state.pop(CONTROL_STATE, None)
        st.session_state.pop(PREPARATION_STATE, None)
        st.session_state.pop(INTENT_STATE, None)
        st.session_state.pop(GATEWAY_STATE, None)
        st.session_state.pop(SUP21_STATE, None)
        st.session_state.pop(SUP21_DRAFT, None)
        st.session_state.pop(FILL_AUDIT_STATE, None)
        st.session_state.pop(OWN23_STATE, None)
        st.session_state.pop(DEC24_STATE, None)
        st.session_state.pop(DEC24_TEST_STATE, None)
        st.session_state.pop(MON25_STATE, None)
        st.session_state.pop(SOURCE26_STATE, None)
        st.session_state.pop(OUTCOME28_STATE, None)
        st.session_state.pop(READY29_STATE, None)
        st.session_state.pop(BATCH30_STATE, None)
        st.session_state.pop(ARCHIVE31_STATE, None)
        st.session_state.pop(BENCH32_STATE, None)
        st.session_state.pop(PERF33_STATE, None)
        st.session_state.pop(SCORE34_STATE, None)
        st.session_state.pop(ACCEPT35_STATE, None)
        st.session_state.pop(MON36_STATE, None)
        st.session_state.pop(STAB38_STATE, None)
        st.session_state.pop(FWD39_STATE, None)
        st.session_state.pop(EXEC40_STATE, None)
        st.session_state.pop(BASELINE61_STATE, None)
        st.session_state.pop(REGISTRY64_STATE, None)
        st.session_state.pop(LIFE41_STATE, None)
        st.session_state.pop(REPLAY42_STATE, None)
        st.session_state.pop(DURABLE43_STATE, None)
        st.session_state.pop(AUDIT45_STATE, None)
        st.session_state.pop(COMP46_STATE, None)
        st.session_state.pop(HEALTH47_STATE, None)
        st.session_state.pop(EXPOSURE49_STATE, None)
        st.session_state.pop(TRADE50_STATE, None)
        st.session_state.pop(FUNNEL51_STATE, None)
        st.session_state.pop(DIRECTION52_STATE, None)
        # Refresh consumes a prepared draft; new preview required.
        st.session_state.pop(DRAFT_STATE, None)
        # Never leave an earlier snapshot visible as though it were the latest one.
        st.session_state.pop(SNAPSHOT_STATE, None)
        with st.spinner("Reading Alpaca paper account…"):
            try:
                snapshot = fetch_snapshot(settings[CREDENTIALS[0]], settings[CREDENTIALS[1]])
            except PaperReadError as err:
                st.error(str(err))
                st.caption("Check the paper credentials in this Streamlit app. No write requests were made.")
                return
            except Exception:
                st.error("The snapshot could not be loaded. No raw error or credentials are displayed.")
                return
        st.session_state[SNAPSHOT_STATE] = snapshot
    snapshot = st.session_state.get(SNAPSHOT_STATE)
    if snapshot is None:
        st.info("Desk unlocked. Choose Connect / refresh paper snapshot to read the simulated account.")
        return
    show_snapshot(snapshot, (settings[CREDENTIALS[0]], settings[CREDENTIALS[1]]))


if __name__ == "__main__":
    main()
