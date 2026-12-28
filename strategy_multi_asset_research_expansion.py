"""STEP197: bounded, read-only daily research universe preflight.

No strategy simulation, persistence, order API, LLM, scheduler, or promotion.
Reuse the Step168 delayed adjusted SIP and US crypto bar contracts.
"""
from datetime import date, datetime, time, timedelta, timezone
from decimal import Decimal
from hashlib import sha256
from urllib.parse import urlencode
from urllib.request import Request, build_opener, HTTPRedirectHandler
from urllib.error import HTTPError
from zoneinfo import ZoneInfo
from uuid import UUID
import argparse
import json
import os
import re
import time as monotonic_time

VERSION = "STEP197_MULTI_ASSET_EXPANSION_V1"
UTC = timezone.utc
ET = ZoneInfo("America/New_York")
GROUPS = {
    "Stocks": ("AAPL", "MSFT", "NVDA", "DIS"),
    "ETFs": ("SPY", "QQQ", "IWM", "GLD"),
    "Crypto": ("SOL/USD", "LINK/USD", "AVAX/USD", "LTC/USD"),
}
ASSETS = {a: group for group, symbols in GROUPS.items() for a in symbols}
FAMILIES = (
    ("RSI mean reversion", "Oversold recovery"),
    ("Absolute momentum", "Persistent directional return"),
    ("Volatility-conditioned exposure", "Exposure conditioned on volatility"),
    ("Signed volume flow", "Directional participation"),
    ("Directional efficiency", "Directional movement versus path noise"),
    ("Daily breakout", "Break above a preceding price range"),
)
LOOKBACK = 120
CALENDAR_DAYS = 220
LAG_MINUTES = 16
PAGE_SIZE = 200
MAX_PAGES = 2
MAX_HISTORY_GETS = len(ASSETS) * MAX_PAGES
MAX_GETS = MAX_HISTORY_GETS + 3  # calendar and two identity checks
MAX_BYTES = 2_000_000
MAX_SECONDS = 135
CACHE_SECONDS = 1800
PAPER = "https://paper-api.alpaca.markets"
DATA = "https://data.alpaca.markets"
POLICY = {
    "version": VERSION, "groups": GROUPS, "hypotheses": FAMILIES,
    "timeframe": "Daily", "lookback": LOOKBACK, "calendar_days": CALENDAR_DAYS,
    "publication_lag_minutes": LAG_MINUTES, "equity_feed": "sip",
    "equity_adjustment": "all", "crypto_feed": "us",
    "max_pages": MAX_PAGES, "page_size": PAGE_SIZE, "max_gets": MAX_GETS,
    "ready": "120 distinct exact session-start timestamps; no missing, duplicate, unexpected or invalid rows; positive OHLC and volume",
    "authority": "DATA_PREFLIGHT_ONLY",
}


def digest(obj):
    return sha256(json.dumps(obj, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()).hexdigest()


POLICY_ID = digest(POLICY)


class PreflightError(RuntimeError):
    pass


class NoRedirect(HTTPRedirectHandler):
    def redirect_request(self, *args, **kwargs):
        return None


def utc_now():
    return datetime.now(UTC)


def stamp(x):
    if not isinstance(x, datetime) or x.tzinfo is None:
        raise PreflightError("Invalid observation clock")
    return x.astimezone(UTC)


def boundaries(now):
    # Deliberately conservative: no current exchange-local date, even after close.
    safe = stamp(now) - timedelta(minutes=LAG_MINUTES)
    last_crypto = safe.date() - timedelta(days=1)
    equity_cutoff = safe.astimezone(ET).date()
    return equity_cutoff, tuple(last_crypto - timedelta(days=i) for i in range(LOOKBACK-1, -1, -1))


def midnight(day, group):
    return datetime.combine(day, time.min, tzinfo=UTC if group == "Crypto" else ET)


def calendar_dates(rows, start, end, cutoff):
    if not isinstance(rows, list) or not 0 < len(rows) <= (end-start).days+1:
        raise PreflightError("Calendar missing or malformed")
    days = []
    for row in rows:
        try:
            d = date.fromisoformat(row["date"])
            opened = datetime.strptime(row["open"], "%H:%M").time()
            closed = datetime.strptime(row["close"], "%H:%M").time()
            if (d.isoformat() != row["date"] or not start <= d <= end or d.weekday() >= 5
                or opened >= closed or (days and d <= days[-1])):
                raise ValueError()
        except (KeyError, ValueError, TypeError):
            raise PreflightError("Calendar row invalid") from None
        days.append(d)
    prev = [d for d in days if d < cutoff]
    if len(prev) < LOOKBACK or (cutoff-prev[-1]).days > 7 or not any(d >= cutoff for d in days):
        raise PreflightError("Calendar does not cover both edges")
    # Do not assume weekends are sessions or synthesize missing dates.
    return tuple(prev[-LOOKBACK:])


class Market:
    """One bounded GET-only client. No arbitrary URL or request method accepted."""
    ROUTES = {"identity": (PAPER, "/v2/account"),
              "calendar": (PAPER, "/v2/calendar"),
              "stocks": (DATA, "/v2/stocks/bars"),
              "crypto": (DATA, "/v1beta3/crypto/us/bars")}

    def __init__(self, key, secret, *, access=lambda: True, opener=None):
        if not isinstance(key, str) or not key.strip() or not isinstance(secret, str) or not secret.strip():
            raise PreflightError("Paper credentials unavailable")
        self.key, self.secret, self.access = key, secret, access
        self.opener = opener or build_opener(NoRedirect())
        self.counts = {k: 0 for k in self.ROUTES}
        self.started = monotonic_time.monotonic()

    def get(self, route, params):
        if route not in self.ROUTES:  # fixed origins and paths only
            raise PreflightError("Route blocked")
        if not self.access():
            raise PreflightError("Research access changed")
        if sum(self.counts.values()) >= MAX_GETS or (route == "calendar" and self.counts[route] >= 1) or (route == "identity" and self.counts[route] >= 2):
            raise PreflightError("Request budget exhausted")
        remaining = MAX_SECONDS - (monotonic_time.monotonic() - self.started)
        if remaining <= 0:
            raise PreflightError("Time budget exhausted")
        origin, path = self.ROUTES[route]
        url = origin + path + ("?" + urlencode(params) if params else "")
        req = Request(url, headers={"APCA-API-KEY-ID": self.key,
                       "APCA-API-SECRET-KEY": self.secret, "Accept": "application/json"}, method="GET")
        self.counts[route] += 1
        try:
            with self.opener.open(req, timeout=min(12, remaining)) as response:
                if response.geturl() != url:
                    raise PreflightError("Unexpected data redirect")
                raw = response.read(MAX_BYTES+1)
                if len(raw) > MAX_BYTES:
                    raise PreflightError("Response size bound reached")
            return json.loads(raw, parse_float=Decimal, parse_constant=lambda _: None)
        except PreflightError:
            raise
        except HTTPError as exc:
            raise PreflightError(f"{route} GET failed (HTTP {exc.code}); no alternate feed") from None
        except Exception:
            raise PreflightError(f"{route} response unavailable") from None

    def identity(self):
        p = self.get("identity", {})
        try:
            u = str(UUID(p["id"]))
            if p["currency"] != "USD" or u != p["id"].lower() or u == str(UUID(int=0)):
                raise ValueError()
            return sha256(("alpaca-paper-account-v1:"+u).encode()).hexdigest()
        except (KeyError, TypeError, ValueError, AttributeError):
            raise PreflightError("Paper identity unavailable") from None

    def calendar(self, start, end):
        return self.get("calendar", {"start": start.isoformat(), "end": end.isoformat(), "date_type": "TRADING"})

    def bars(self, asset, days, token):
        if asset not in ASSETS or len(days) != LOOKBACK or (token is not None and (not isinstance(token, str) or not 0 < len(token) <= 2048)):
            raise PreflightError("Bar request outside manifest")
        group = ASSETS[asset]
        start = midnight(days[0], group)
        end = midnight(days[-1]+timedelta(days=1), group)-timedelta(seconds=1)
        if end.astimezone(UTC) > utc_now()-timedelta(minutes=15):
            raise PreflightError("Daily history not eligible for delayed feed")
        params = {"symbols": asset, "timeframe": "1Day", "start": start.isoformat(),
                  "end": end.isoformat(), "limit": PAGE_SIZE, "sort": "asc"}
        if group != "Crypto":
            params.update(feed="sip", adjustment="all")
        if token is not None:
            params["page_token"] = token
        return self.get("crypto" if group == "Crypto" else "stocks", params)


def plan():
    return {"version": VERSION, "policy_id": POLICY_ID, "mode": "dry_run",
            "status": "READY_TO_INSPECT", "universe": GROUPS, "hypotheses": FAMILIES,
            "planned_assets": len(ASSETS), "planned_hypotheses": len(ASSETS)*len(FAMILIES),
            "timeframe": "Daily", "completed_bars_per_asset": LOOKBACK,
            "max_total_gets": MAX_GETS, "max_market_history_gets": MAX_HISTORY_GETS,
            "market_history_gets": 0, "calendar_gets": 0, "identity_gets": 0,
            "database_writes": 0, "registrations": 0, "broker_orders": 0,
            "llm_calls": 0, "execution": "DISABLED", "paper_qualified": 0}


def finite_positive(x):
    return type(x) in (int, float, Decimal) and Decimal(str(x)).is_finite() and Decimal(str(x)) > 0


def bar_valid(row):
    try:
        o, h, l, c, v = [row[k] for k in ("o", "h", "l", "c", "v")]
        return all(finite_positive(k) for k in (o,h,l,c,v)) and l <= min(o,c) <= max(o,c) <= h
    except (KeyError, TypeError, ValueError, ArithmeticError):
        return False


def bar_stamp(raw):
    if not isinstance(raw, str) or len(raw) > 48:
        raise ValueError("Invalid timestamp")
    z = datetime.fromisoformat(raw.replace("Z", "+00:00"))
    return stamp(z)


def asset_shell(asset, days=None):
    group = ASSETS[asset]
    return {"asset": asset, "class": group, "feed": "US crypto" if group == "Crypto" else "Delayed SIP · adjusted",
            "expected": LOOKBACK, "first_expected": days[0].isoformat() if days else None,
            "last_expected": days[-1].isoformat() if days else None, "valid": None, "missing": None,
            "duplicates": None, "unexpected": None, "invalid": None, "latest_valid": None,
            "page_count": 0, "state": "UNAVAILABLE", "reason": "Not inspected"}


def inspect_asset(market, asset, days):
    group = ASSETS[asset]
    r = asset_shell(asset, days)
    expected = {midnight(d, group).astimezone(UTC): d for d in days}
    seen, valid, tokens = set(), set(), set()
    duplicate = unexpected = invalid = 0
    token = None
    try:
        for _ in range(MAX_PAGES):
            r["page_count"] += 1
            p = market.bars(asset, days, token)
            if not isinstance(p, dict) or "bars" not in p or "next_page_token" not in p:
                raise PreflightError("Bar page shape differs")
            payload = p["bars"] if p["bars"] is not None else {}
            if not isinstance(payload, dict) or set(payload)-{asset}:
                raise PreflightError("Unexpected bar symbol")
            rows = payload.get(asset, [])
            if not isinstance(rows, list) or len(rows) > PAGE_SIZE:
                raise PreflightError("Bar page capacity exceeded")
            for row in rows:
                try:
                    raw = row["t"]
                    # Python datetime truncates nanoseconds: reject nonzero fractional
                    # seconds rather than accidentally matching a session start.
                    if not isinstance(raw, str) or not re.fullmatch(r"\d{4}-\d{2}-\d{2}T\d{2}:\d{2}:\d{2}(?:\.0{1,9})?(?:Z|[+-]\d{2}:\d{2})", raw):
                        raise ValueError("Noncanonical daily timestamp")
                    t = bar_stamp(raw)
                except (KeyError, TypeError, ValueError, AttributeError, PreflightError):
                    invalid += 1
                    continue
                if t not in expected:
                    unexpected += 1
                    continue
                if t in seen:
                    duplicate += 1
                    valid.discard(t)
                    continue
                seen.add(t)
                if bar_valid(row):
                    valid.add(t)
                else:
                    invalid += 1
            token = p["next_page_token"]
            if token is None:
                break
            if not isinstance(token, str) or not 0 < len(token) <= 2048 or token in tokens:
                raise PreflightError("Invalid or repeated continuation token")
            tokens.add(token)
        else:
            raise PreflightError("Pagination bound reached; completeness unknown")
    except PreflightError as ex:
        r["reason"] = str(ex)
        return r
    r.update(valid=len(valid), missing=LOOKBACK-len(seen), duplicates=duplicate,
             unexpected=unexpected, invalid=invalid,
             latest_valid=expected[max(valid)].isoformat() if valid else None)
    if len(valid) == LOOKBACK and not (duplicate or unexpected or invalid):
        r.update(state="DATA_READY", reason="All expected daily bars verified")
    else:
        r.update(state="WITHHELD", reason="Incomplete or anomalous daily data")
    return r


def inspect(market, *, now=None, clock=utc_now, access=lambda: True):
    if not access():
        raise PreflightError("Research access blocked")
    asof = stamp(now if now is not None else clock())
    first_identity = market.identity()
    cutoff, crypto_days = boundaries(asof)
    start, end = cutoff-timedelta(days=CALENDAR_DAYS), cutoff+timedelta(days=7)
    equity_days = None
    cal_reason = None
    try:
        equity_days = calendar_dates(market.calendar(start, end), start, end, cutoff)
    except PreflightError as ex:
        cal_reason = str(ex)
    rows = []
    for asset, group in ASSETS.items():
        if not access():
            raise PreflightError("Research access changed")
        days = crypto_days if group == "Crypto" else equity_days
        if days is None:
            r = asset_shell(asset)
            r["reason"] = "Exchange calendar unavailable; history withheld"
        else:
            r = inspect_asset(market, asset, days)
        rows.append(r)
    if not access() or market.identity() != first_identity or not access():
        raise PreflightError("Paper identity or access changed")
    done = stamp(clock())
    if done < asof or done-asof > timedelta(seconds=MAX_SECONDS+20):
        raise PreflightError("Inspection clock or time budget invalid")
    counts = market.counts
    ready = sum(r["state"] == "DATA_READY" for r in rows)
    report = dict(plan(), mode="inspect", status="COMPLETE" if ready == len(rows) else "REVIEW_REQUIRED",
                  as_of=asof.isoformat(), finished=done.isoformat(), assets=rows,
                  calendar="VERIFIED" if equity_days else "UNAVAILABLE", calendar_reason=cal_reason,
                  data_ready=ready, withheld=sum(r["state"]=="WITHHELD" for r in rows),
                  unavailable=sum(r["state"]=="UNAVAILABLE" for r in rows),
                  data_ready_hypotheses=ready*len(FAMILIES), market_history_gets=counts["stocks"]+counts["crypto"],
                  calendar_gets=counts["calendar"], identity_gets=counts["identity"])
    report["report_digest"] = digest(report)
    return report


def valid_report(report, now=None):
    if not isinstance(report, dict) or report.get("mode") != "inspect" or report.get("policy_id") != POLICY_ID:
        return False
    try:
        age = stamp(now if now is not None else utc_now())-bar_stamp(report["finished"])
        payload = {k:v for k,v in report.items() if k != "report_digest"}
        return timedelta(0) <= age <= timedelta(seconds=CACHE_SECONDS) and digest(payload) == report["report_digest"]
    except (KeyError, TypeError, ValueError, PreflightError):
        return False


def summary(report):
    lines = ["# Step 197 · Multi-asset research expansion", "",
             f"**{report['status']}** · {report['mode']} · Daily · Execution DISABLED",
             f"Frozen assets: {len(ASSETS)} · Planned hypotheses: {len(ASSETS)*len(FAMILIES)} (not registered) · 120 completed daily bars per asset",
             f"History GETs: {report['market_history_gets']}/{MAX_HISTORY_GETS} · Calendar GETs: {report['calendar_gets']} · Identity GETs: {report['identity_gets']}",
             "Zero database writes, broker orders, strategy registrations or LLM calls.", ""]
    if report["mode"] == "inspect":
        lines += [f"Data-ready: {report['data_ready']}/12 · Withheld: {report['withheld']} · Unavailable: {report['unavailable']} · Calendar: {report['calendar']}",
                  "", "| Class | Asset | Valid / expected | Last expected | State | Reason |",
                  "|---|---|---:|---|---|---|"]
        for r in report["assets"]:
            count = "—" if r["valid"] is None else f"{r['valid']}/{LOOKBACK}"
            lines.append(f"| {r['class']} | {r['asset']} | {count} | {r['last_expected'] or '—'} | {r['state']} | {r['reason']} |")
        lines += ["", "Receipt digest: "+report["report_digest"]]
    lines += ["", "Readiness measures provider bar completeness, not trading viability or proof of a market edge. Stocks/ETFs use delayed adjusted SIP; crypto uses US UTC daily bars. No fallback feed. Existing virtual cohorts unchanged."]
    return "\n".join(lines)+"\n"


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--mode", choices=("dry_run", "inspect"), default="dry_run")
    args = p.parse_args()
    access = lambda: all(os.environ.get(k) == "OFF" for k in ("ALPACA_PAPER_MANUAL_EXECUTION", "ALPACA_PAPER_SUPERVISED_EXECUTION"))
    if args.mode == "dry_run":
        r = plan()
    else:
        if not access():
            raise PreflightError("Both execution flags must explicitly be OFF")
        r = inspect(Market(os.environ.get("ALPACA_PAPER_API_KEY"), os.environ.get("ALPACA_PAPER_SECRET_KEY"), access=access), access=access)
    print(json.dumps(r, indent=2))
    path = os.environ.get("GITHUB_STEP_SUMMARY")
    if path:
        with open(path, "a", encoding="utf-8") as f:
            f.write(summary(r))
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except PreflightError as exc:
        raise SystemExit(str(exc)) from None
