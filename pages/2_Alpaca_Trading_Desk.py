"""Phase 11 Step 6 — Alpaca paper trading desk, strictly read-only.

Only fixed HTTPS GET endpoints on the PAPER origin. No account mutations,
order submission, cancellations, broker credential logging, or database writes.
Account snapshots are session-local, not globally cached. Use a private app
and a separate strong desk passphrase to restrict access.
"""
from __future__ import annotations

from datetime import datetime, timezone
from html import escape
import hashlib
import hmac
import json
import math
import os
import time
from urllib.error import HTTPError, URLError
from urllib.request import Request, HTTPRedirectHandler, build_opener

import pandas as pd
import plotly.graph_objects as go
import streamlit as st


PAPER_ORIGIN = "https://paper-api.alpaca.markets"
# Only these exact destinations and queries can be requested.
PATHS = {
    "account": "/v2/account",
    "positions": "/v2/positions",
    "open_orders": "/v2/orders?status=open&limit=500&direction=desc",
    "recent_orders": "/v2/orders?status=all&limit=100&direction=desc",
    "fills": "/v2/account/activities?activity_types=FILL&page_size=100&direction=desc",
}
ACCOUNT_FIELDS = ("status", "currency", "equity", "portfolio_value", "last_equity",
                  "cash", "buying_power", "non_marginable_buying_power",
                  "account_blocked", "trading_blocked", "trade_suspended_by_user",
                  "balance_asof")
POSITION_FIELDS = ("symbol", "asset_class", "side", "qty", "avg_entry_price",
                   "current_price", "market_value", "cost_basis", "unrealized_pl",
                   "unrealized_plpc")
ORDER_FIELDS = ("symbol", "side", "type", "time_in_force", "status", "qty",
                "notional", "filled_qty", "filled_avg_price", "limit_price",
                "stop_price", "submitted_at", "filled_at")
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


def read_paper(name: str, key: str, secret: str):
    if name not in PATHS:
        raise PaperReadError("Request blocked: endpoint is not on the read-only allowlist.")
    # The caller cannot supply URLs, paths, queries, HTTP methods or body data.
    url = PAPER_ORIGIN + PATHS[name]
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
        return sanitize_response(name, json.loads(raw))
    except HTTPError as err:
        code = err.code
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


def show_snapshot(snapshot):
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
         "Order submission disabled in this app")
    if blocked:
        st.warning("Broker restriction reported: " + ", ".join(label for label, value in flags if value is True))
    if any(v is None for _, v in flags):
        st.caption("One or more broker restriction flags were not returned.")
    st.caption("Equity change is based on the broker's last-equity field, not realized return. "
               "Cash flows or broker snapshot timing may affect it.")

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
        st.caption("Only authenticated GET requests to the Alpaca paper trading host. "
                   "No live brokerage endpoints, order placement, cancellation, or database writes. "
                   "Account identifiers and raw API responses are not displayed.")


def main():
    st.set_page_config(page_title="Alpaca Trading Desk", layout="wide")
    st.title("Alpaca Trading Desk")
    st.caption("PAPER TRADING ONLY · READ-ONLY · Simulated buying power and trades")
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
    refresh_col, lock_col = st.columns([4, 1])
    with refresh_col:
        refresh = st.button("Connect / refresh paper snapshot", type="primary", key="alpaca_readonly_refresh")
    with lock_col:
        if st.button("Lock desk", key="alpaca_readonly_lock", use_container_width=True):
            clear_desk()
            st.rerun()
    st.caption("Snapshot refresh is manual. Desk access expires after 30 minutes on the next app interaction.")
    if refresh:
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
    show_snapshot(snapshot)


if __name__ == "__main__":
    main()
