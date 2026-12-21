"""Phase 11 Step 13: immutable, forward-only strategy research; never places orders."""
from __future__ import annotations
import argparse
from datetime import date, datetime, time, timedelta, timezone
import json
import math
import os
from urllib.parse import urlencode, urlsplit
from urllib.request import Request, HTTPRedirectHandler, build_opener
from urllib.error import HTTPError
from zoneinfo import ZoneInfo
import pandas as pd

EXPERIMENT = "p11s13-v1-v2-r1"
SYMBOLS = ("BTC/USD", "ETH/USD", "SOL/USD", "XRP/USD", "LINK/USD", "DIS", "AAPL",
           "MSFT", "NVDA", "AMZN", "TSLA", "SPY", "QQQ", "GLD")
TICKERS = tuple(s.replace("/", "-") for s in SYMBOLS)
OBS = "strategy_shadow_observations"
EVAL = "strategy_shadow_evaluations"
UTC = timezone.utc
ET = ZoneInfo("America/New_York")
LOOKBACK = 90
STRATEGY_FACTORS = ("Close vs SMA50", "SMA20 vs SMA50", "SMA50 vs SMA200",
                    "5-bar momentum", "20-bar momentum")
ADAPTIVE_CODES = {"BUY":60, "SELL":-60, "HOLD":0}


def num(value):
    if value is None or isinstance(value, bool):
        return None
    try:
        x = float(value)
        return x if math.isfinite(x) else None
    except (ValueError, TypeError, OverflowError):
        return None


def price(value):
    x = num(value)
    if x is None or not 1e-12 <= x <= 1e12:
        raise ValueError("Invalid source price")
    return x


def now_utc():
    return datetime.now(UTC)


def instant(s):
    d = datetime.fromisoformat(str(s).replace("Z", "+00:00"))
    if d.tzinfo is None:
        raise ValueError("Timestamp lacks timezone")
    return d.astimezone(UTC)


class NoRedirect(HTTPRedirectHandler):
    def redirect_request(self, *args, **kwargs):
        return None


def request_json(url, headers, method="GET", body=None):
    data = None if body is None else json.dumps(body, allow_nan=False).encode()
    req = Request(url, data=data, headers=headers, method=method)
    try:
        with build_opener(NoRedirect()).open(req, timeout=35) as response:
            payload = response.read(8_000_001)
        if len(payload) > 8_000_000:
            raise ValueError("Response too large")
        result = json.loads(payload)
        if not isinstance(result, list):
            raise ValueError("Expected list")
        return result
    except HTTPError as exc:
        raise RuntimeError(f"Service returned HTTP {exc.code}") from None
    except Exception:
        raise RuntimeError("Service unavailable or returned invalid data") from None


class Ledger:
    def __init__(self, url, key):
        parsed = urlsplit(str(url).strip())
        if (parsed.scheme != "https" or not parsed.hostname or
                parsed.username or parsed.password or parsed.query or parsed.fragment or
                parsed.path not in ("", "/") or not key):
            raise ValueError("Missing or invalid Supabase configuration")
        self.base = str(url).strip().rstrip("/") + "/rest/v1/"
        self.headers = {"apikey":str(key), "Content-Type":"application/json", "Accept":"application/json"}
        # New opaque Supabase secret keys are API keys, not bearer JWTs.
        if not str(key).startswith("sb_"):
            self.headers["Authorization"] = "Bearer " + str(key)

    def read(self, table, since):
        if table not in (OBS,EVAL):
            raise ValueError("Unknown ledger table")
        result = []
        for offset in range(0, 2500, 250):
            query = urlencode({"select":"*", "experiment":"eq."+EXPERIMENT,
                               "target_day":"gte."+since.isoformat(),
                               "order":"target_day.asc,symbol.asc", "limit":250,"offset":offset})
            page = request_json(self.base+table+"?"+query, self.headers)
            result.extend(page)
            if len(page) < 250:
                if len({rowkey(r) for r in result}) != len(result):
                    raise ValueError("Duplicate or unstable ledger read")
                return result
        raise RuntimeError("Ledger read limit reached; refusing incomplete result")

    def insert(self, table, rows):
        if table not in (OBS,EVAL):
            raise ValueError("Unknown ledger table")
        if not rows:
            return []
        query = urlencode({"on_conflict":"experiment,symbol,target_day"})
        headers = dict(self.headers, Prefer="resolution=ignore-duplicates,return=representation")
        return request_json(self.base+table+"?"+query, headers, "POST", rows)


def rowkey(r):
    if r["experiment"] != EXPERIMENT or r["symbol"] not in SYMBOLS:
        raise ValueError("Unexpected ledger experiment or asset")
    return (r["symbol"], date.fromisoformat(r["target_day"]))


def read_report(ledger, when=None):
    when = when or now_utc()
    since = when.date() - timedelta(days=LOOKBACK)
    # Query evaluations before observations: a concurrent insert cannot create an orphan.
    evaluations = ledger.read(EVAL, since)
    observations = ledger.read(OBS, since)
    observations_by_key = {rowkey(r): r for r in observations}
    for r in evaluations:
        if rowkey(r) not in observations_by_key:
            raise ValueError("Unmatched ledger evaluation; refresh")
    return observations, evaluations


def calendar_get(key, secret, when):
    if not key or not secret:
        raise ValueError("Alpaca paper calendar credentials missing")
    today = when.astimezone(ET).date()
    start, end = today-timedelta(days=550), today+timedelta(days=14)
    url = "https://paper-api.alpaca.markets/v2/calendar?" + urlencode({"start":start,"end":end})
    rows = request_json(url, {"APCA-API-KEY-ID":key,"APCA-API-SECRET-KEY":secret})
    sessions = {}
    for r in rows:
        d = date.fromisoformat(r["date"])
        if d in sessions or not start <= d <= end or d.weekday() >= 5:
            raise ValueError("Unexpected calendar")
        op = datetime.combine(d,time.fromisoformat(r["open"]),ET).astimezone(UTC)
        cl = datetime.combine(d,time.fromisoformat(r["close"]),ET).astimezone(UTC)
        if op >= cl or op.astimezone(ET).date() != d or cl.astimezone(ET).date() != d:
            raise ValueError("Invalid session times")
        sessions[d] = (op,cl)
    if len([d for d in sessions if d < today]) < 200 or len([d for d in sessions if d >= today]) < 2:
        raise ValueError("Incomplete paper market calendar")
    return dict(sorted(sessions.items()))


def download():
    import yfinance as yf
    result = yf.download(list(TICKERS),period="2y",interval="1d",auto_adjust=False,
                         group_by="ticker",ignore_tz=True,progress=False,threads=4,timeout=12)
    if not isinstance(result,pd.DataFrame) or result.empty:
        raise RuntimeError("Yahoo data unavailable")
    return result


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


def plans(symbol, when, sessions):
    """Use only completed data, and plan future open-to-open intervals."""
    if "/" in symbol:
        origin = when.date()-timedelta(days=1)
        # The immediate next open after origin is already in the past at issuance.
        target = when.date()+timedelta(days=1)
        end = target+timedelta(days=1)
        start_open = datetime.combine(target,time.min,UTC)
        end_open = datetime.combine(end,time.min,UTC)
        return pd.date_range(end=origin,periods=200),target,end,start_open,end_open,end_open+timedelta(days=1)
    if not sessions:
        raise ValueError("Calendar unavailable")
    today = when.astimezone(ET).date()
    prior = [d for d in sessions if d < today]
    if len(prior)<200 or (today-prior[-1]).days>8:
        raise ValueError("Missing required equity sessions")
    origin = prior[-1]
    future = [d for d in sessions if d>origin]
    if len(future)<2:
        raise ValueError("Missing future equity sessions")
    target,end = future[:2]
    return pd.DatetimeIndex(prior[-200:]),target,end,sessions[target][0],sessions[end][0],sessions[end][1]


def observation(raw, symbol, when, sessions):
    if when.tzinfo is None:
        raise ValueError("UTC timestamp required")
    when = when.astimezone(UTC)
    expected,target,end,op,end_op,end_cl = plans(symbol,when,sessions)
    if op <= when+timedelta(seconds=30):
        raise ValueError("Target session already open or too near; never backdate")
    ticker = symbol.replace("/","-")
    raw_c = strategy_field(raw,ticker,"Close",TICKERS)
    adj = raw_c if "/" in symbol else strategy_field(raw,ticker,"Adj Close",TICKERS)
    if raw_c is None or adj is None:
        raise ValueError("Required closes missing")
    c,rc = adj.reindex(expected),raw_c.reindex(expected)
    for x in list(c)+list(rc):
        price(x)
    v1 = strategy_factor_score(c)
    if v1 is None:
        raise ValueError("Invalid factors")
    v2 = classify_adaptive_regime(c.iloc[-1],v1["metrics"])
    return dict(experiment=EXPERIMENT,symbol=symbol,origin_day=expected[-1].date().isoformat(),
                target_day=target.isoformat(),end_day=end.isoformat(),
                target_open_at=op.isoformat(),end_open_at=end_op.isoformat(),end_close_at=end_cl.isoformat(),
                observed_at=when.isoformat(),origin_close=price(rc.iloc[-1]),
                v1_score=v1["score"],v1_action=v1["signal"],v2_regime=v2["regime"],v2_action=v2["action"])


def evaluation(raw, row, when):
    """Only evaluate real issued observations after the endpoint bar completes."""
    rowkey(row)
    if instant(row["issued_at"])>=instant(row["target_open_at"]):
        raise ValueError("Invalid issuance timing")
    if when < instant(row["end_close_at"]):
        return None
    symbol,ticker = row["symbol"],row["symbol"].replace("/","-")
    end = date.fromisoformat(row["end_day"])
    if "/" not in symbol and end >= when.astimezone(ET).date():
        return None
    field = strategy_field(raw,ticker,"Open",TICKERS)
    dates = pd.DatetimeIndex([row["target_day"],row["end_day"]])
    if field is None:
        raise ValueError("Missing opens")
    opens = field.reindex(dates)
    if "/" not in symbol:
        rc = strategy_field(raw,ticker,"Close",TICKERS)
        adj = strategy_field(raw,ticker,"Adj Close",TICKERS)
        if rc is None or adj is None:
            raise ValueError("Missing adjusted series")
        for x in list(rc.reindex(dates))+list(adj.reindex(dates)):
            price(x)
        opens = opens * (adj.reindex(dates)/rc.reindex(dates))
    return {**{k:row[k] for k in ("experiment","symbol","target_day")},
            "start_open":price(opens.iloc[0]),"end_open":price(opens.iloc[1])}


def simulate(observations,evaluations):
    """Latest contiguous evaluated segment per asset. No gap stitching."""
    evalmap = {rowkey(r):r for r in evaluations}
    result = {}
    for sym in SYMBOLS:
        rows = sorted((r for r in observations if r["symbol"]==sym),key=lambda r:r["target_day"])
        segments = []
        previous = None
        for row in rows:
            e = evalmap.get(rowkey(row))
            if e is None:
                previous = None
                continue
            if instant(row["issued_at"])>=instant(row["target_open_at"]) or instant(e["evaluated_at"])<instant(row["end_close_at"]):
                raise ValueError("Ledger chronology invalid")
            if previous is None or instant(previous["end_open_at"]) != instant(row["target_open_at"]):
                segments.append([])
            segments[-1].append((row,e))
            previous=row
        if not segments:
            continue
        segment=segments[-1]
        fee,slip=(.0025,.001) if "/" in sym else (.001,.0005)
        funds=[1000.,1000.,1000.]
        held=[False,False,False]
        peaks=funds[:]
        drawdown=[0.,0.,0.]
        transitions=[0,0,0]
        names=("Original v1","Adaptive v2","Buy & hold")
        curve=[{"Date":segment[0][0]["target_day"],**dict(zip(names,funds))}]
        for row,e in segment:
            ret=price(e["end_open"])/price(e["start_open"])
            for i,action in enumerate((row["v1_action"],row["v2_action"],"BUY")):
                if action not in ("BUY","SELL","HOLD"):
                    raise ValueError("Unexpected recorded action")
                if action=="BUY" and not held[i]:
                    funds[i]/=(1+slip)*(1+fee)
                    held[i]=True
                    transitions[i]+=1
                elif action=="SELL" and held[i]:
                    funds[i]*=(1-slip)*(1-fee)
                    held[i]=False
                    transitions[i]+=1
                if held[i]:
                    funds[i]*=ret
                peaks[i]=max(peaks[i],funds[i])
                drawdown[i]=min(drawdown[i],funds[i]/peaks[i]-1)
            curve.append({"Date":row["end_day"],**dict(zip(names,funds))})
        result[sym]=dict(start=segment[0][0]["target_day"],end=segment[-1][0]["end_day"],
                         intervals=len(segment),segments=len(segments),evaluated=sum(map(len,segments)),
                         returns=[(f/1000-1)*100 for f in funds],drawdown=[d*100 for d in drawdown],
                         transitions=transitions,held=held,curve=curve)
    return result


def run(save):
    ledger=Ledger(os.environ.get("SUPABASE_URL",""), os.environ.get("STRATEGY_SHADOW_SUPABASE_KEY") or os.environ.get("SUPABASE_KEY",""))
    started=now_utc()
    obs,ev=read_report(ledger,started)
    known={rowkey(r) for r in obs}
    checked={rowkey(r) for r in ev}
    try:
        sessions=calendar_get(os.environ.get("ALPACA_PAPER_API_KEY",""),
                              os.environ.get("ALPACA_PAPER_SECRET_KEY",""),started)
    except Exception:
        sessions=None
        print("CALENDAR UNAVAILABLE: equity observations withheld; crypto may still be captured.")
    raw=download()
    when=now_utc()
    if (started.date()!=when.date() or started.astimezone(ET).date()!=when.astimezone(ET).date()
            or when-started>timedelta(minutes=10)):
        raise RuntimeError("Clock boundary or slow retrieval; rerun capture")
    new=[]; outcomes=[]; missing=[]
    for sym in SYMBOLS:
        try:
            row=observation(raw,sym,when,sessions)
            if rowkey(row) in known:
                print(sym,"already recorded",row["target_day"])
                continue
            new.append(row)
            print(sym,row["origin_day"],"->",row["target_day"],row["v1_action"],row["v2_action"])
        except ValueError as exc:
            print(sym,"SKIP",str(exc))
            if "already open or too near" not in str(exc):
                missing.append(sym)
    for row in obs:
        if rowkey(row) in checked:
            continue
        try:
            result=evaluation(raw,row,when)
            if result is not None:
                outcomes.append(result)
        except ValueError:
            print(row["symbol"],row["target_day"],"evaluation unavailable; leave pending")
    if missing:
        print("::warning::Partial capture: required data unavailable for " + ", ".join(missing))
    print(f"Existing observations: {len(obs)}; evaluations: {len(ev)}. New eligible: {len(new)}; new evaluations: {len(outcomes)}.")
    if not save:
        print("DRY RUN: no database writes, no broker orders.")
        return
    new=[r for r in new if instant(r["target_open_at"])>now_utc()+timedelta(seconds=30)]
    # DB independently enforces actual issuance/evaluation timestamps.
    written=ledger.insert(OBS,new)
    completed=ledger.insert(EVAL,outcomes)
    print(f"SAVED new observations: {len(written)}; new evaluations: {len(completed)}. No broker orders.")
    if not new and not outcomes:
        print("No new eligible records. Review asset-level reasons above.")


def self_test():
    d=pd.date_range("2025-01-01",periods=400)
    raw=pd.DataFrame({("BTC-USD","Close"):range(1,401),("BTC-USD","Open"):range(1,401)},index=d)
    when=datetime(2025,12,1,12,tzinfo=UTC)
    row=observation(raw,"BTC/USD",when,None)
    assert row["origin_day"]=="2025-11-30" and row["target_day"]=="2025-12-02"
    assert row["v1_score"]==100 and row["v2_regime"]=="Bullish"
    row["issued_at"]=when.isoformat()
    assert evaluation(raw,row,when) is None
    later=datetime(2025,12,4,0,tzinfo=UTC)
    e=evaluation(raw,row,later)
    e["evaluated_at"]=later.isoformat()
    p=simulate([row],[e])["BTC/USD"]
    assert p["intervals"]==1 and p["returns"][0]==p["returns"][1]==p["returns"][2]
    missing=raw.drop(pd.Timestamp("2025-11-29"))
    try:
        observation(missing,"BTC/USD",when,None)
    except ValueError:
        pass
    else:
        raise AssertionError("Missing data incorrectly accepted")
    second=observation(raw,"BTC/USD",when+timedelta(days=2),None)
    second["issued_at"]=(when+timedelta(days=2)).isoformat()
    e2=evaluation(raw,second,later+timedelta(days=2))
    e2["evaluated_at"]=(later+timedelta(days=2)).isoformat()
    p=simulate([row,second],[e,e2])["BTC/USD"]
    assert p["segments"]==2 and p["intervals"]==1
    # Equity calendar: exact prior 200 sessions, future target before open only.
    dates = pd.bdate_range("2024-10-01","2025-12-10")
    sessions = {x.date():(datetime.combine(x.date(),time(9,30),ET).astimezone(UTC),
                           datetime.combine(x.date(),time(16),ET).astimezone(UTC)) for x in dates}
    equity = pd.DataFrame({("DIS","Close"):range(1,len(dates)+1),
                           ("DIS","Adj Close"):range(1,len(dates)+1),
                           ("DIS","Open"):range(1,len(dates)+1)},index=dates)
    before=datetime(2025,12,1,12,tzinfo=UTC)
    r=observation(equity,"DIS",before,sessions)
    assert r["origin_day"]=="2025-11-28" and r["target_day"]=="2025-12-01"
    try:
        observation(equity,"DIS",before+timedelta(hours=4),sessions)
    except ValueError:
        pass
    else:
        raise AssertionError("Late equity issuance incorrectly accepted")
    # No Authorization bearer for opaque keys; legacy service_role JWT supported.
    assert "Authorization" not in Ledger("https://example.test","sb_secret_test").headers
    assert "Authorization" in Ledger("https://example.test","test").headers
    print("PASS: forward timing, frozen indicator rules, evaluation gating, missing-data refusal, gap isolation, late-equity rejection")


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    mode=parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--self-test",action="store_true")
    mode.add_argument("--dry-run",action="store_true")
    mode.add_argument("--save",action="store_true")
    args=parser.parse_args()
    if args.self_test:
        self_test()
    else:
        try:
            run(args.save)
        except Exception as exc:
            # No credentials, response bodies, or provider request details in workflow logs.
            print("FAILED safely:",type(exc).__name__,"— review configuration, timing and service availability.")
            raise SystemExit(1) from None
