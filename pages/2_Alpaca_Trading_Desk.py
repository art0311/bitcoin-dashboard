"""Phase 11 Steps 6–7 — Alpaca paper trading desk, strictly read-only.

Only fixed HTTPS GET endpoints on the PAPER origin. No account mutations,
order submission, cancellations, broker credential logging, or database writes.
Account snapshots are session-local, not globally cached. Use a private app
and a separate strong desk passphrase to restrict access.
"""
from __future__ import annotations

from datetime import datetime, timezone
from decimal import Decimal, DecimalException, localcontext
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


def read_paper(name: str, key: str, secret: str, *, symbol: str | None = None):
    if name == "asset" and symbol in PREVIEW_ASSETS:
        path = "/v2/assets/" + PREVIEW_ASSETS[symbol][0]
    elif name in PATHS and symbol is None:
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


def show_order_preview(credentials):
    """No write route is implemented. Results disappear on input-change rerun."""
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
        st.caption("Regular-session equity limit preview / crypto GTC limit preview; market hours and executable quote not checked. "
                   "Nothing is sent to the broker for execution.")
        if not st.button("Preview & validate (no order)", type="primary", key="alpaca_preview_validate"):
            return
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
                   "There is no execution control in this page.")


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
         "Order submission disabled in this app")
    if blocked:
        st.warning("Broker restriction reported: " + ", ".join(label for label, value in flags if value is True))
    if any(v is None for _, v in flags):
        st.caption("One or more broker restriction flags were not returned.")
    st.caption("Equity change is based on the broker's last-equity field, not realized return. "
               "Cash flows or broker snapshot timing may affect it.")

    if credentials is not None:
        show_order_preview(credentials)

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
    show_snapshot(snapshot, (settings[CREDENTIALS[0]], settings[CREDENTIALS[1]]))


if __name__ == "__main__":
    main()
