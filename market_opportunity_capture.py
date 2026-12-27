"""Step 169: independent scheduled, forward-only market observation capture.
Only Alpaca historical/calendar GETs and one dedicated Supabase append endpoint.
Frozen Step 168 daily features are copied verbatim; local parity tests guard drift.
No Streamlit imports, account reads, order routes, broker writes, or live endpoints.
"""
import argparse
import hashlib
import hmac
import json
import os
import re
import time
from datetime import date, datetime, timedelta, timezone
from decimal import Decimal, DecimalException, localcontext
from urllib.error import HTTPError
from urllib.parse import urlencode, urlsplit
from urllib.request import Request, build_opener, HTTPRedirectHandler
from zoneinfo import ZoneInfo

PAPER_ORIGIN = "https://paper-api.alpaca.markets"

TIMEOUT_SEC = 10

MAX_RESPONSE_BYTES = 4 * 1024 * 1024

class PaperReadError(Exception):
    """Safe, user-facing error; never includes headers or raw response bodies."""

class NoRedirect(HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        # Never send paper credentials to a different URL or follow redirects.
        return None

STRATEGY_ET = ZoneInfo("America/New_York")

MARKET_DATA_ORIGIN = "https://data.alpaca.markets"

STREAM102_STAMP=re.compile(r"(\d{4}-\d{2}-\d{2}T\d{2}:\d{2}:\d{2})(?:\.(\d{1,9}))?(Z|[+-]\d{2}:\d{2})\Z")

class Stream102Blocked(ValueError):
    pass

def stream102_timestamp_ns(value):
    """Exact RFC3339 nanosecond ordering without float or microsecond truncation."""
    if not isinstance(value,str) or len(value)>40:raise Stream102Blocked("Invalid source timestamp")
    match=STREAM102_STAMP.fullmatch(value)
    if match is None:raise Stream102Blocked("Invalid source timestamp")
    try:
        base=datetime.fromisoformat(match[1]+("+00:00" if match[3]=="Z" else match[3]))
        delta=base.astimezone(timezone.utc)-datetime(1970,1,1,tzinfo=timezone.utc)
        whole=delta.days*86400+delta.seconds
        return whole*1000000000+int((match[2] or "").ljust(9,"0"))
    except (ValueError,OverflowError):raise Stream102Blocked("Invalid source timestamp") from None

class Stream103Blocked(ValueError):
    pass

STREAM147_PRICE_UNIT=Decimal("0.0000000000001")

def stream147_price(x):
    if isinstance(x,bool) or not isinstance(x,(int,Decimal,str)):raise PaperReadError("Historical bar price invalid")
    d=Decimal(x)
    if not d.is_finite() or not Decimal("0.00000001")<=d<=Decimal("1000000000"):
        raise PaperReadError("Historical bar price outside bounded decimal range")
    # Exchange bar input typically has much less precision. This documented
    # rounding is only to enable exact fixed-point modeled bid/ask conversion.
    with localcontext() as ctx:
        ctx.prec=50
        return d.quantize(STREAM147_PRICE_UNIT)

STREAM154_PAGE_SIZE=2000

def stream154_get(url,credentials,label):
    # Private helper: called only by the two fixed read-only endpoints below.
    try:
        req=Request(url,headers={"APCA-API-KEY-ID":credentials[0],"APCA-API-SECRET-KEY":credentials[1],
                                "Accept":"application/json"},method="GET")
        with build_opener(NoRedirect()).open(req,timeout=TIMEOUT_SEC) as response:
            if response.geturl()!=url:raise PaperReadError("Unexpected historical data redirect")
            raw=response.read(MAX_RESPONSE_BYTES+1)
        if len(raw)>MAX_RESPONSE_BYTES:raise PaperReadError("Historical data size bound reached")
        return json.loads(raw,parse_float=Decimal)
    except PaperReadError:raise
    except HTTPError as exc:raise PaperReadError(f"{label} GET failed (HTTP {exc.code}); no fallback feed") from None
    except Exception:raise PaperReadError(f"{label} response unavailable or invalid") from None

def stream154_fetch_calendar(credentials,*,begin,end):
    url=PAPER_ORIGIN+"/v2/calendar?"+urlencode({"start":begin.isoformat(),
          "end":(end-timedelta(days=1)).isoformat(),"date_type":"TRADING"})
    return stream154_get(url,credentials,"Historical trading calendar")

STREAM164_GROUPS={
    "Crypto":("BTC/USD","ETH/USD","SOL/USD","DOGE/USD","XRP/USD","LINK/USD","AVAX/USD","LTC/USD","BCH/USD"),
    "ETFs":("SPY","QQQ","IWM","XLK","XLF","XLE","XLV","XLI","GLD","TLT"),
    "Stocks":("AAPL","MSFT","NVDA","AMZN","META","GOOGL","DIS"),
}

STREAM164_ASSETS=tuple(a for group in STREAM164_GROUPS.values() for a in group)

def stream166_atr(history):
    # 14 simple mean true ranges of completed bars, each using its actual prior close.
    return sum(max(b[2]-b[3],abs(b[2]-a[4]),abs(b[3]-a[4])) for a,b in zip(history[-15:-1],history[-14:]))/14

def stream166_features(h):
    if len(h)<41:return None
    c=h[-1][4];prev=h[-2];atr=stream166_atr(h);prior_atr=stream166_atr(h[:-1])
    sma12=sum(x[4] for x in h[-12:])/12
    prior12=sum(x[4] for x in h[-13:-1])/12
    sma30=sum(x[4] for x in h[-30:])/30
    prior30=sum(x[4] for x in h[-36:-6])/30
    prev10=h[-11:-1]
    def width(b):return (max(x[2] for x in b)-min(x[3] for x in b))/b[-1][4]
    baseline=sorted(width(h[-i-11:-i-1]) for i in (10,20,30))[1]
    compress=baseline>0 and width(prev10)<=baseline*Decimal(".75") and c>max(x[2] for x in prev10) and c>sma30
    prior20=h[-21:-1];mean_v=sum(x[5] for x in prior20)/20
    volume=mean_v>0 and h[-1][5]>0 and h[-1][5]>=mean_v*Decimal("1.5") and c>max(x[2] for x in prior20) and c>sma30
    oversold=prior_atr>0 and prev[4]<=prior12-2*prior_atr and c>prev[2] and c<sma12 and sma30>prior30
    return {"close":c,"atr":atr,"sma12":sma12,"prior10low":min(x[3] for x in prev10),
            "entries":{"Compression expansion":compress,"Volume breakout":volume,"Oversold rebound":oversold}}

STREAM168_VERSION="STEP168_DAILY_OPPORTUNITY_V1"

STREAM168_LOOKBACK=45

STREAM168_MAX_REQUESTS=80

STREAM168_TOTAL_SEC=90

def stream168_cutoffs(now):
    if not isinstance(now,datetime) or now.tzinfo is None:
        raise PaperReadError("Observation clock invalid")
    # Only prior dates, with a short publication/delayed-history buffer.
    return ((now-timedelta(minutes=16)).astimezone(timezone.utc).date(),
            (now-timedelta(minutes=16)).astimezone(STRATEGY_ET).date())

def stream168_calendar(payload,begin,end,cutoff):
    if not isinstance(payload,list) or not 0<len(payload)<=(end-begin).days:
        raise PaperReadError("Exchange calendar unavailable")
    sessions=[];previous=None
    for row in payload:
        try:
            d=date.fromisoformat(row["date"])
            opened=datetime.strptime(row["open"],"%H:%M").time()
            closed=datetime.strptime(row["close"],"%H:%M").time()
            if (d.isoformat()!=row["date"] or not begin<=d<end or d.weekday()>4 or
                opened>=closed or previous is not None and d<=previous):
                raise ValueError()
        except (KeyError,TypeError,ValueError):
            raise PaperReadError("Exchange calendar malformed") from None
        sessions.append((d,datetime.combine(d,opened,tzinfo=STRATEGY_ET).astimezone(timezone.utc)));previous=d
    past=[d for d,o in sessions if d<cutoff]
    if len(past)<STREAM168_LOOKBACK or (cutoff-past[-1]).days>7 or not any(d>=cutoff for d,o in sessions):
        raise PaperReadError("Exchange calendar coverage insufficient")
    return past[-STREAM168_LOOKBACK:],sessions

def stream168_fetch(asset,days,token,credentials):
    if (asset not in STREAM164_ASSETS or len(days)!=STREAM168_LOOKBACK or
        (token is not None and (not isinstance(token,str) or not 0<len(token)<=2048))):
        raise PaperReadError("Invalid opportunity history request")
    crypto=asset in STREAM164_GROUPS["Crypto"]
    tz=timezone.utc if crypto else STRATEGY_ET
    start=datetime.combine(days[0],datetime.min.time(),tzinfo=tz)
    end=datetime.combine(days[-1]+timedelta(days=1),datetime.min.time(),tzinfo=tz)-timedelta(seconds=1)
    if end.astimezone(timezone.utc)>datetime.now(timezone.utc)-timedelta(minutes=15):
        raise PaperReadError("Completed daily history not yet eligible")
    params={"symbols":asset,"timeframe":"1Day","start":start.isoformat(),"end":end.isoformat(),
            "limit":STREAM154_PAGE_SIZE,"sort":"asc"}
    if token is not None:params["page_token"]=token
    route="/v1beta3/crypto/us/bars" if crypto else "/v2/stocks/bars"
    if not crypto:params.update({"feed":"sip","adjustment":"all"})
    return stream154_get(MARKET_DATA_ORIGIN+route+"?"+urlencode(params),credentials,"Opportunity daily OHLCV")

def stream168_read(asset,days,fetch,guard,reserve):
    tz=timezone.utc if asset in STREAM164_GROUPS["Crypto"] else STRATEGY_ET
    stamps={stream102_timestamp_ns(datetime.combine(d,datetime.min.time(),tzinfo=tz).isoformat()):d for d in days}
    bars={};bad=set();seen=set();last=None;token=None;pages=raw=duplicates=invalid=0
    for _ in range(4):
        guard();reserve();page=fetch(asset,days,token);pages+=1
        if not isinstance(page,dict) or "bars" not in page or "next_page_token" not in page:
            raise PaperReadError("Opportunity history page shape differs")
        body=page["bars"] if page["bars"] is not None else {}
        if not isinstance(body,dict) or set(body)-{asset}:raise PaperReadError("Opportunity history symbol scope differs")
        rows=body.get(asset,[])
        if not isinstance(rows,list) or len(rows)>STREAM154_PAGE_SIZE:raise PaperReadError("Opportunity history page row bound")
        for b in rows:
            raw+=1
            if raw>STREAM168_LOOKBACK+STREAM154_PAGE_SIZE or not isinstance(b,dict):
                raise PaperReadError("Opportunity history row bound or shape differs")
            t=stream102_timestamp_ns(b.get("t"))
            if t not in stamps or last is not None and t<last:
                raise PaperReadError("Bar outside expected completed-date grid")
            last=t
            try:
                o,h,l,c=(stream147_price(b.get(k)) for k in ("o","h","l","c"));v=b.get("v")
                if isinstance(v,bool) or not isinstance(v,(int,str,Decimal)):raise PaperReadError("Invalid volume")
                v=Decimal(v)
                if not v.is_finite() or not 0<=v<=Decimal("1e18") or not 0<l<=min(o,c)<=max(o,c)<=h:
                    raise PaperReadError("Invalid OHLCV")
                value=(t,o,h,l,c,v)
            except (PaperReadError,DecimalException,ValueError,TypeError):
                invalid+=1;bad.add(t);bars.pop(t,None);continue
            if t in bad:continue
            if t in bars:
                if bars[t]==value:duplicates+=1
                else:bad.add(t);bars.pop(t,None)
            else:bars[t]=value
        token=page["next_page_token"]
        if token is None:break
        if not isinstance(token,str) or not 0<len(token)<=2048 or token in seen:
            raise PaperReadError("Opportunity pagination invalid or repeated")
        seen.add(token)
    guard()
    complete=token is None and len(bars)==len(stamps)
    coverage={"Expected bars":len(stamps),"Valid bars":len(bars),"Pages":pages,
              "Missing / invalid":len(stamps)-len(bars),"Zero-volume bars":sum(b[5]==0 for b in bars.values()),
              "Duplicate rows":duplicates,"Invalid rows":invalid,"Conflicted / invalid dates":len(bad),
              "Complete":complete,"Issue":None if complete else "Unfinished pagination" if token is not None else "Incomplete completed-date history"}
    return [bars[t] for t in sorted(stamps)] if complete else None,coverage

def stream168_features(h):
    if len(h)!=STREAM168_LOOKBACK:raise PaperReadError("Complete lookback required")
    f=stream166_features(h);c=f["close"];s12=f["sma12"]
    s30=sum(b[4] for b in h[-30:])/30
    prev30=sum(b[4] for b in h[-36:-6])/30
    prev12=sum(b[4] for b in h[-13:-1])/12
    hi=max(b[2] for b in h[-21:-1]);lo=f["prior10low"]
    regime="Bullish" if c>s30 and s12>s30 and s30>prev30 else "Bearish" if c<s30 and s12<s30 and s30<prev30 else "Mixed"
    atr_pct=f["atr"]/c*100
    prior_atr=stream166_atr(h[:-14])/h[-15][4]*100
    vol_state="Expanding" if prior_atr>0 and atr_pct>=prior_atr*Decimal("1.25") else "Contracting" if prior_atr>0 and atr_pct<=prior_atr*Decimal(".8") else "Stable" if prior_atr>0 else "Undetermined"
    mean_volume=sum(b[5] for b in h[-21:-1])/20
    vr=h[-1][5]/mean_volume if mean_volume>0 else None
    # Flags overlap deliberately. They are observable conditions, not trained scores.
    flags=[]
    if c>hi:flags.append("20-session breakout")
    if f["entries"]["Volume breakout"]:flags.append("Volume breakout")
    if f["entries"]["Compression expansion"]:flags.append("Compression expansion")
    if f["entries"]["Oversold rebound"]:flags.append("Oversold rebound")
    if s12>s30 and h[-2][4]<=prev12 and c>s12:flags.append("Pullback recovery")
    if c<lo:flags.append("10-session downside break")
    upside=[s for s in flags if s!="10-session downside break"]
    label=("DOWNSIDE WATCH" if c<lo else "UPSIDE WATCH" if upside and h[-1][5]>0 else
           "QUOTE / NO VOLUME" if h[-1][5]==0 else "NO NEW SETUP")
    return {"Regime":regime,"Watch":label,"Setups":", ".join(flags) or "None",
            "Close USD":c,"1-session %":(c/h[-2][4]-1)*100,
            "5-session %":(c/h[-6][4]-1)*100,"20-session %":(c/h[-21][4]-1)*100,
            "ATR14 %":atr_pct,"Volatility":vol_state,"Volume / prior 20 mean":vr,
            "Source volume":h[-1][5],"SMA12":s12,"SMA30":s30,"Prior 20 high":hi,"Prior 10 low":lo,
            "Distance to prior high %":(c/hi-1)*100}

def stream168_target(market,finished,sessions):
    # Freeze a strictly future reference open, not an open that has already
    # occurred (especially important for a 24/7 market).
    if market=="Crypto":
        d=finished.astimezone(timezone.utc).date()+timedelta(days=1)
        return d,datetime.combine(d,datetime.min.time(),tzinfo=timezone.utc)
    return next(((d,o) for d,o in sessions if o>finished),None)

def stream168_run(credentials,*,confirmed=False,now=None,fetch_calendar=None,fetch_page=None,progress=None,clock=None):
    # Test injection keeps clock-dependent calculations deterministic; the UI
    # always uses the actual UTC clock, never a user-provided as-of timestamp.
    clock=clock or (lambda:datetime.now(timezone.utc))
    started=now or clock();binding=capture_binding(credentials);t0=time.perf_counter_ns()
    requests=0;coverage=[];rows=[];issues=[];sessions=[]
    def guard():
        if not capture_access(credentials) or capture_binding(credentials)!=binding or not capture_flags_off():
            raise PaperReadError("Read-only job configuration changed")
        if (time.perf_counter_ns()-t0)/1e9>=STREAM168_TOTAL_SEC:raise PaperReadError("Opportunity scan time budget reached")
    def reserve():
        nonlocal requests
        if requests>=STREAM168_MAX_REQUESTS:raise PaperReadError("Opportunity scan request budget reached")
        requests+=1
    try:
        if not confirmed:raise PaperReadError("Explicit opportunity refresh required")
        guard();crypto_cut,equity_cut=stream168_cutoffs(started)
        cd=[crypto_cut-timedelta(days=i) for i in range(STREAM168_LOOKBACK,0,-1)]
        begin=equity_cut-timedelta(days=105);end=equity_cut+timedelta(days=15)
        ed=None
        try:
            reserve()
            payload=fetch_calendar(begin,end) if fetch_calendar else stream154_fetch_calendar(credentials,begin=begin,end=end)
            ed,sessions=stream168_calendar(payload,begin,end,equity_cut)
        except (PaperReadError,Stream102Blocked,Stream103Blocked) as exc:issues.append("Exchange calendar: "+str(exc))
        fetch=fetch_page or (lambda a,d,t:stream168_fetch(a,d,t,credentials))
        for market,assets in STREAM164_GROUPS.items():
            for asset in assets:
                days=cd if market=="Crypto" else ed
                pre=requests
                cov={"Asset":asset,"Market":market,"Expected source":days[-1].isoformat() if days else None,
                     "Complete":False,"Issue":"Exchange calendar unavailable"}
                if days:
                    try:
                        guard();h,info=stream168_read(asset,days,fetch,guard,reserve);cov.update(info)
                        if h is not None:
                            f=stream168_features(h)
                            rows.append({"Asset":asset,"Market":market,"Source date":days[-1].isoformat(),**f})
                    except (PaperReadError,Stream102Blocked,Stream103Blocked) as exc:cov["Issue"]=str(exc)
                cov["GET requests"]=requests-pre;coverage.append(cov)
                if progress:progress(len(coverage)/len(STREAM164_ASSETS),f"Reviewed {asset} completed daily history")
        guard()
        if stream168_cutoffs(clock())!=(crypto_cut,equity_cut):
            raise PaperReadError("Completed-date cutoff changed during scan; refresh")
    except (PaperReadError,Stream102Blocked,Stream103Blocked) as exc:
        issues.append(str(exc));rows=[]
    except Exception:
        issues.append("Opportunity scan unavailable or invalid");rows=[]
    finished=clock()
    if not capture_access(credentials) or capture_binding(credentials)!=binding or not capture_flags_off():
        rows=[];coverage=[];issues=["Read-only job configuration changed"]
    final=[]
    for r in rows:
        target=stream168_target(r["Market"],finished,sessions)
        if target is None:
            issues.append("Future exchange reference open unavailable");continue
        d,opened=target
        final.append({**r,"Observed UTC":finished.isoformat(),"Reference session":d.isoformat(),
                      "Future reference open UTC":opened.isoformat()})
    if not final:status="WITHHELD"
    elif len(final)==len(STREAM164_ASSETS):status="COMPLETE"
    else:status="PARTIAL"
    return {"version":STREAM168_VERSION,"binding":binding,"status":status,"issues":issues,
            "rows":final,"coverage":coverage,"requests":requests,"started":started,"finished":finished,
            "authority":"DISABLED"}

EXPERIMENT="step169-daily-opportunity-v1"
TABLE="market_opportunity_observations"
LATEST_LIMIT=400
OBS_FIELDS=("experiment","asset","market","source_date","observed_at","reference_date","reference_open_at","payload")
ROW_FIELDS=OBS_FIELDS+("issued_at",)
MARKET_BY_ASSET={a:g for g,aa in STREAM164_GROUPS.items() for a in aa}
SETUPS=("20-session breakout","Volume breakout","Compression expansion","Oversold rebound","Pullback recovery","10-session downside break")
WATCHES=("UPSIDE WATCH","DOWNSIDE WATCH","QUOTE / NO VOLUME","NO NEW SETUP")
REGIMES=("Bullish","Bearish","Mixed")
VOLS=("Expanding","Contracting","Stable","Undetermined")
# Compact, lossless decimal strings; omit per-bar history and redundant labels.
NUMERIC_FIELDS={"close":"Close USD","r1":"1-session %","r5":"5-session %","r20":"20-session %",
                "atr":"ATR14 %","volume_ratio":"Volume / prior 20 mean","volume":"Source volume",
                "sma12":"SMA12","sma30":"SMA30","high20":"Prior 20 high","low10":"Prior 10 low","distance_high":"Distance to prior high %"}
PAYLOAD_FIELDS={"regime","watch","setups","volatility",*NUMERIC_FIELDS}


def capture_credentials():
    return (os.environ.get("ALPACA_PAPER_API_KEY","").strip(),os.environ.get("ALPACA_PAPER_SECRET_KEY","").strip())


def capture_access(credentials):
    return (os.environ.get("MARKET_OPPORTUNITY_CAPTURE_JOB")=="READ_ONLY"
            and isinstance(credentials,tuple) and len(credentials)==2 and all(isinstance(x,str) and x for x in credentials)
            and all(hmac.compare_digest(a.encode(),b.encode()) for a,b in zip(credentials,capture_credentials())))


def capture_flags_off():
    return all(os.environ.get(k)=="OFF" for k in ("ALPACA_PAPER_MANUAL_EXECUTION","ALPACA_PAPER_SUPERVISED_EXECUTION"))


def capture_binding(credentials):
    return hashlib.sha256((credentials[0]+"\x00"+credentials[1]).encode()).hexdigest()


def instant(s):
    if not isinstance(s,str) or len(s)>48:raise ValueError("Invalid timestamp")
    t=datetime.fromisoformat(s.replace("Z","+00:00"))
    if t.tzinfo is None:raise ValueError("Timestamp not zoned")
    return t.astimezone(timezone.utc)


def day(s):
    if not isinstance(s,str) or len(s)!=10:raise ValueError("Invalid date")
    d=date.fromisoformat(s)
    if d.isoformat()!=s:raise ValueError("Invalid date")
    return d


def finite_decimal(value):
    if not isinstance(value,str) or not 0<len(value)<=80:raise ValueError("Numeric observation invalid")
    d=Decimal(value)
    if not d.is_finite():raise ValueError("Numeric observation invalid")
    return d


def validate_row(row,*,stored):
    if not isinstance(row,dict) or set(row)!=set(ROW_FIELDS if stored else OBS_FIELDS):
        raise ValueError("Observation shape invalid")
    market=row["market"];asset=row["asset"]
    if row["experiment"]!=EXPERIMENT or MARKET_BY_ASSET.get(asset)!=market:
        raise ValueError("Observation scope invalid")
    source=day(row["source_date"]);target=day(row["reference_date"])
    observed=instant(row["observed_at"]);reference=instant(row["reference_open_at"])
    tz=timezone.utc if market=="Crypto" else STRATEGY_ET
    cutoff=(observed-timedelta(minutes=16)).astimezone(tz).date()
    if not (source<cutoff and source<target and reference>observed and reference.astimezone(tz).date()==target):
        raise ValueError("Observation timing invalid")
    if market=="Crypto":
        if source!=cutoff-timedelta(days=1) or target!=observed.date()+timedelta(days=1) or reference!=datetime.combine(target,datetime.min.time(),tzinfo=timezone.utc):
            raise ValueError("Crypto observation clock invalid")
    elif source.weekday()>4 or target.weekday()>4 or (cutoff-source).days>7 or (target-cutoff).days>15:
        raise ValueError("Exchange observation timing invalid")
    if stored:
        issued=instant(row["issued_at"])
        if not observed<=issued<reference or (issued-observed).total_seconds()>300:
            raise ValueError("Server issuance timing invalid")
    p=row["payload"]
    if (not isinstance(p,dict) or set(p)!=PAYLOAD_FIELDS or p["regime"] not in REGIMES or p["watch"] not in WATCHES
        or p["volatility"] not in VOLS or not isinstance(p["setups"],list) or any(s not in SETUPS for s in p["setups"])
        or len(set(p["setups"]))!=len(p["setups"])):
        raise ValueError("Observation labels invalid")
    v={k:finite_decimal(p[k]) for k in NUMERIC_FIELDS if k!="volume_ratio"}
    ratio=finite_decimal(p["volume_ratio"]) if p["volume_ratio"] is not None else None
    if (any(v[k]<=0 for k in ("close","sma12","sma30","high20","low10"))
        or any(v[k]<0 for k in ("atr","volume")) or ratio is not None and ratio<0):
        raise ValueError("Observation metrics invalid")
    expected=("DOWNSIDE WATCH" if "10-session downside break" in p["setups"] else
              "UPSIDE WATCH" if p["setups"] and v["volume"]>0 else
              "QUOTE / NO VOLUME" if v["volume"]==0 else "NO NEW SETUP")
    if p["watch"]!=expected or ("Volume breakout" in p["setups"] and v["volume"]<=0):
        raise ValueError("Observation watch inconsistent")
    if len(json.dumps(p,separators=(",",":"),allow_nan=False).encode())>2200:
        raise ValueError("Observation payload oversized")
    return row


def row_key(row):
    return row["experiment"],row["asset"],row["source_date"]


def make_rows(scan):
    if scan["version"]!=STREAM168_VERSION or scan["authority"]!="DISABLED":
        raise ValueError("Unexpected scanner source")
    if scan["status"] not in ("COMPLETE","PARTIAL") or not scan["rows"]:
        return []
    out=[]
    for raw in scan["rows"]:
        p={"regime":raw["Regime"],"watch":raw["Watch"],"setups":raw["Setups"].split(", ") if raw["Setups"]!="None" else [],
           "volatility":raw["Volatility"]}
        p.update({k:str(raw[label]) if raw[label] is not None else None for k,label in NUMERIC_FIELDS.items()})
        row={"experiment":EXPERIMENT,"asset":raw["Asset"],"market":raw["Market"],"source_date":raw["Source date"],
             "observed_at":raw["Observed UTC"],"reference_date":raw["Reference session"],"reference_open_at":raw["Future reference open UTC"],"payload":p}
        if instant(row["observed_at"])!=scan["finished"]:raise ValueError("Scan receipt time differs")
        out.append(validate_row(row,stored=False))
    if len(out)>len(MARKET_BY_ASSET) or len({r["asset"] for r in out})!=len(out):raise ValueError("Repeated capture asset")
    return out


class OpportunityStore:
    """One table, strictly bounded recent GET and insert-ignore POST; no mutations of prior receipts."""
    def __init__(self,url,key):
        url=str(url).strip();key=str(key).strip();parsed=urlsplit(url)
        if (parsed.scheme!="https" or not parsed.hostname or parsed.username or parsed.password or parsed.query or parsed.fragment
            or parsed.path not in ("","/") or not key):
            raise ValueError("Missing or invalid Supabase configuration")
        self.url=url.rstrip("/")+"/rest/v1/"+TABLE
        self.headers={"apikey":key,"Content-Type":"application/json","Accept":"application/json"}
        if not key.startswith("sb_"):self.headers["Authorization"]="Bearer "+key

    def _request(self,query,rows=None):
        url=self.url+"?"+urlencode(query);headers=dict(self.headers)
        if rows is not None:headers["Prefer"]="resolution=ignore-duplicates,return=representation"
        data=None if rows is None else json.dumps(rows,separators=(",",":"),allow_nan=False).encode()
        try:
            req=Request(url,headers=headers,method="GET" if rows is None else "POST",data=data)
            with build_opener(NoRedirect()).open(req,timeout=15) as response:
                if response.geturl()!=url:raise ValueError("Unexpected URL")
                body=response.read(MAX_RESPONSE_BYTES+1)
            if len(body)>MAX_RESPONSE_BYTES:raise ValueError("Observation response too large")
            result=json.loads(body,parse_float=Decimal)
            if not isinstance(result,list):raise ValueError("Observation response invalid")
            return result
        except HTTPError as exc:
            raise RuntimeError(f"Observation database HTTP {exc.code}") from None
        except Exception:
            raise RuntimeError("Observation database unavailable or response invalid") from None

    def latest(self,limit=LATEST_LIMIT):
        if type(limit) is not int or not 1<=limit<=LATEST_LIMIT:raise ValueError("Invalid recent read limit")
        rows=self._request({"select":",".join(ROW_FIELDS),"experiment":"eq."+EXPERIMENT,
                            "order":"issued_at.desc,asset.asc,source_date.desc","limit":str(limit)})
        if len(rows)>limit:raise ValueError("Observation read limit exceeded")
        for row in rows:validate_row(row,stored=True)
        if len({row_key(r) for r in rows})!=len(rows):raise ValueError("Repeated observation identity")
        if any(instant(a["issued_at"])<instant(b["issued_at"]) for a,b in zip(rows,rows[1:])):
            raise ValueError("Observation order differs")
        return rows

    def insert(self,rows,*,now=None):
        if not rows:return []
        if len(rows)>26 or len({row_key(r) for r in rows})!=len(rows):raise ValueError("Observation insert batch invalid")
        now=now or datetime.now(timezone.utc)
        for r in rows:
            validate_row(r,stored=False)
            observed=instant(r["observed_at"]);reference=instant(r["reference_open_at"])
            if not observed<=now<reference or (now-observed).total_seconds()>240:
                raise ValueError("Capture window expired; no insert")
        saved=self._request({"on_conflict":"experiment,asset,source_date"},rows)
        expected={row_key(r):r for r in rows}
        if len(saved)>len(rows) or len({row_key(r) for r in saved})!=len(saved):raise ValueError("Insert response differs")
        for row in saved:
            validate_row(row,stored=True)
            original=expected.get(row_key(row))
            if (original is None or any(row[k]!=original[k] for k in ("market","reference_date","payload"))
                or instant(row["observed_at"])!=instant(original["observed_at"])
                or instant(row["reference_open_at"])!=instant(original["reference_open_at"])):
                raise ValueError("Inserted observation differs")
        return saved


def job(mode,*,store=None,scan=None):
    if mode not in ("dry_run","save"):raise ValueError("Unsupported capture mode")
    credentials=capture_credentials()
    if not capture_access(credentials) or not capture_flags_off():raise ValueError("Read-only job configuration required")
    store=store or OpportunityStore(os.environ.get("SUPABASE_URL",""),os.environ.get("STRATEGY_SHADOW_SUPABASE_KEY","") or os.environ.get("SUPABASE_KEY",""))
    # Verify table access even on dry-run, never write a test row.
    store.latest(1)
    scan=scan or stream168_run(credentials,confirmed=True)
    rows=make_rows(scan)
    if not rows:
        raise RuntimeError(f"No verified observations; scanner {scan['status']}, {scan['requests']} GET requests")
    if not capture_access(credentials) or not capture_flags_off():raise ValueError("Read-only job configuration changed")
    saved=store.insert(rows) if mode=="save" else []
    missing=sorted(set(MARKET_BY_ASSET)-{r["asset"] for r in rows})
    return {"status":"DRY_RUN" if mode=="dry_run" else "CAPTURED" if saved else "ALREADY_CAPTURED",
            "scanner":scan["status"],"eligible":len(rows),"expected":26,"written":len(saved),
            "duplicate_ignored":len(rows)-len(saved) if mode=="save" else 0,
            "upside":sum(r["payload"]["watch"]=="UPSIDE WATCH" for r in rows),
            "downside":sum(r["payload"]["watch"]=="DOWNSIDE WATCH" for r in rows),
            "historical_gets":scan["requests"],"missing_assets":missing,"observed_utc":scan["finished"].isoformat(),
            "crypto_sources":sorted({r["source_date"] for r in rows if r["market"]=="Crypto"}),
            "equity_sources":sorted({r["source_date"] for r in rows if r["market"]!="Crypto"}),
            "orders":0}


def main():
    parser=argparse.ArgumentParser(description="Read-only daily opportunity observation capture")
    parser.add_argument("--mode",choices=("dry_run","save"),required=True);args=parser.parse_args()
    try:report=job(args.mode);print(json.dumps(report,separators=(",",":")),flush=True)
    except Exception as exc:
        # Never emit raw response bodies, URLs, credentials or unexpected exceptions.
        print(json.dumps({"status":"FAILED","error":str(exc) if type(exc) is RuntimeError and str(exc).startswith(("Observation database ","No verified observations;")) else "Capture configuration, timing, data or database response invalid","orders":0}),flush=True)
        raise SystemExit(1) from None


if __name__=="__main__":
    main()
