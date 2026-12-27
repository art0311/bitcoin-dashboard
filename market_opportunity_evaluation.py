"""Step 170 — prospective outcome measurement from immutable Step 169 receipts.

Only reads the existing receipt table and completed daily reference bars.
No account/order endpoint, database inserts, backfill, signal refitting, or scheduler.
"""
from datetime import date, datetime, timedelta, timezone
from decimal import Decimal, DecimalException, localcontext
from collections import defaultdict
from statistics import median
import time

from urllib.parse import urlencode
from market_opportunity_capture import (
    EXPERIMENT, ROW_FIELDS, MARKET_BY_ASSET, WATCHES, SETUPS,
    OpportunityStore, instant, day, row_key, validate_row,
    stream168_cutoffs, stream102_timestamp_ns, stream147_price,
    stream154_get, stream154_fetch_calendar, PAPER_ORIGIN, MARKET_DATA_ORIGIN,
    STRATEGY_ET, STREAM154_PAGE_SIZE, PaperReadError,
)

VERSION="STEP170_FORWARD_OPPORTUNITY_V1"
HORIZONS=(1,3,5,10,20)
SOURCE_DAYS=120
EXTENDED_SOURCE_DAYS=365
PAGE_SIZE=250
MAX_ROWS=(SOURCE_DAYS+1)*len(MARKET_BY_ASSET)
MAX_EXTENDED_ROWS=(EXTENDED_SOURCE_DAYS+1)*len(MARKET_BY_ASSET)
MAX_DB_PAGES=40  # also tolerates a server-configured per-page cap below PAGE_SIZE
MAX_GETS=105
MAX_SECONDS=120
MAX_EXTENDED_SECONDS=180
COMPLETE="COMPLETE"
PENDING_OPEN="AWAITING REFERENCE OPEN"
PENDING_SESSIONS="AWAITING COMPLETED SESSIONS"
WITHHELD="WITHHELD"
# Frozen Step 164 base/stress (fee, additional slippage, half spread) per side.
COSTS={"Crypto":((Decimal(".0025"),Decimal(".001"),Decimal(".00025")),
                 (Decimal(".0025"),Decimal(".003"),Decimal(".0005"))),
       "ETFs":((Decimal(0),Decimal(".0005"),Decimal(0)),(Decimal(0),Decimal(".001"),Decimal(0))),
       "Stocks":((Decimal(0),Decimal(".0005"),Decimal(0)),(Decimal(0),Decimal(".001"),Decimal(0)))}


def read_receipts(store,asof,guard,source_days=SOURCE_DAYS):
    """Fixed issuance upper bound prevents later inserts from shifting pagination."""
    if type(source_days) is not int or source_days not in (SOURCE_DAYS,EXTENDED_SOURCE_DAYS):raise ValueError("Invalid research source window")
    since=asof.date()-timedelta(days=source_days)
    max_rows=(source_days+1)*len(MARKET_BY_ASSET)
    max_pages=max(MAX_DB_PAGES,(max_rows+99)//100+2)
    rows=[];keys=set();previous=None;pages=0
    for _ in range(max_pages):
        guard();offset=len(rows)
        q={"select":",".join(ROW_FIELDS),"experiment":"eq."+EXPERIMENT,"source_date":"gte."+since.isoformat(),
           "issued_at":"lte."+asof.isoformat(),"order":"issued_at.desc,asset.asc,source_date.desc",
           "limit":str(PAGE_SIZE),"offset":str(offset)}
        p=store._request(q);pages+=1
        if not isinstance(p,list) or len(p)>PAGE_SIZE or len(rows)+len(p)>max_rows:
            raise ValueError("Opportunity receipt read limit exceeded")
        for r in p:
            validate_row(r,stored=True)
            stamp=instant(r["issued_at"]);key=row_key(r)
            if key in keys or day(r["source_date"])<since or stamp>asof:
                raise ValueError("Opportunity receipt scope or identity differs")
            # Same timestamp: asset ascending, then source date descending.
            ordering=(-int(stamp.timestamp())*1000000-stamp.microsecond,r["asset"],-day(r["source_date"]).toordinal())
            if previous is not None and ordering<previous:raise ValueError("Opportunity receipt ordering differs")
            previous=ordering;keys.add(key);rows.append(r)
        # Read through an explicit empty page, rather than assuming a short
        # response establishes exhaustion under a server-side row cap.
        if not p:
            guard()
            return rows,pages,since
    raise ValueError("Opportunity receipt pagination incomplete")


def calendar_sessions(payload,begin,end,cutoff):
    """Validate provider session dates and opens; no weekday-only fallback."""
    if not isinstance(payload,list) or not 0<len(payload)<=(end-begin).days:
        raise ValueError("Exchange calendar unavailable")
    sessions={};previous=None
    for row in payload:
        try:
            d=day(row["date"]);o=datetime.strptime(row["open"],"%H:%M").time();c=datetime.strptime(row["close"],"%H:%M").time()
            if not begin<=d<end or d.weekday()>4 or o>=c or previous is not None and d<=previous:
                raise ValueError()
        except (KeyError,TypeError,ValueError):
            raise ValueError("Exchange calendar malformed") from None
        sessions[d]=datetime.combine(d,o,tzinfo=STRATEGY_ET).astimezone(timezone.utc)
        previous=d
    past=[d for d in sessions if d<cutoff]
    if not past or (cutoff-past[-1]).days>7:
        raise ValueError("Exchange calendar coverage insufficient")
    return sessions


def fetch_bars(asset,days,token,credentials,*,source_days=SOURCE_DAYS):
    if (type(source_days) is not int or source_days not in (SOURCE_DAYS,EXTENDED_SOURCE_DAYS) or
        asset not in MARKET_BY_ASSET or not 1<=len(days)<=source_days+2 or
        list(days)!=sorted(set(days)) or (days[-1]-days[0]).days>source_days+1 or
        token is not None and (not isinstance(token,str) or not 0<len(token)<=2048)):
        raise ValueError("Invalid outcome history request")
    crypto=MARKET_BY_ASSET[asset]=="Crypto";tz=timezone.utc if crypto else STRATEGY_ET
    start=datetime.combine(days[0],datetime.min.time(),tzinfo=tz)
    end=datetime.combine(days[-1]+timedelta(days=1),datetime.min.time(),tzinfo=tz)-timedelta(seconds=1)
    if end.astimezone(timezone.utc)>datetime.now(timezone.utc)-timedelta(minutes=15):
        raise ValueError("Completed daily history not yet eligible")
    params={"symbols":asset,"timeframe":"1Day","start":start.isoformat(),"end":end.isoformat(),
            "limit":STREAM154_PAGE_SIZE,"sort":"asc"}
    if token is not None:params["page_token"]=token
    route="/v1beta3/crypto/us/bars" if crypto else "/v2/stocks/bars"
    if not crypto:params.update({"feed":"sip","adjustment":"all"})
    return stream154_get(MARKET_DATA_ORIGIN+route+"?"+urlencode(params),credentials,"Forward opportunity daily OHLCV")


def read_bars(asset,days,fetch,guard,reserve):
    """Missing/conflicting bars withhold only the affected horizon; unclosed page chains withhold all."""
    tz=timezone.utc if MARKET_BY_ASSET[asset]=="Crypto" else STRATEGY_ET
    stamps={stream102_timestamp_ns(datetime.combine(d,datetime.min.time(),tzinfo=tz).isoformat()):d for d in days}
    bars={};bad=set();seen=set();last=None;token=None;pages=raw=duplicates=invalid=0
    for _ in range(4):
        guard();reserve();page=fetch(asset,days,token);pages+=1
        if not isinstance(page,dict) or "bars" not in page or "next_page_token" not in page:
            raise ValueError("Forward history page shape differs")
        body=page["bars"] if page["bars"] is not None else {}
        if not isinstance(body,dict) or set(body)-{asset}:raise ValueError("Forward history symbol scope differs")
        found=body.get(asset,[])
        if not isinstance(found,list) or len(found)>STREAM154_PAGE_SIZE:raise ValueError("Forward history page bound")
        for b in found:
            raw+=1
            if raw>len(stamps)+STREAM154_PAGE_SIZE or not isinstance(b,dict):raise ValueError("Forward history row bound")
            t=stream102_timestamp_ns(b.get("t"))
            if t not in stamps or last is not None and t<last:raise ValueError("Bar outside expected completed-date grid")
            last=t;d=stamps[t]
            try:
                o,h,l,c=(stream147_price(b.get(k)) for k in ("o","h","l","c"))
                v=b.get("v")
                if isinstance(v,bool) or not isinstance(v,(int,str,Decimal)):raise ValueError("Invalid volume")
                v=Decimal(v)
                if not v.is_finite() or not 0<=v<=Decimal("1e18") or not 0<l<=min(o,c)<=max(o,c)<=h:
                    raise ValueError("Invalid OHLCV")
                val=(o,h,l,c,v)
            except (PaperReadError,DecimalException,ValueError,TypeError):
                invalid+=1;bad.add(d);bars.pop(d,None);continue
            if d in bad:continue
            if d in bars:
                if bars[d]==val:duplicates+=1
                else:bad.add(d);bars.pop(d,None)
            else:bars[d]=val
        token=page["next_page_token"]
        if token is None:break
        if not isinstance(token,str) or not 0<len(token)<=2048 or token in seen:
            raise ValueError("Forward history pagination invalid or repeated")
        seen.add(token)
    guard()
    if token is not None:raise ValueError("Forward history pagination incomplete")
    return bars,{"Asset":asset,"Expected bars":len(days),"Valid bars":len(bars),"Pages":pages,
                 "Missing / invalid":len(days)-len(bars),"Zero-volume bars":sum(b[4]==0 for b in bars.values()),
                 "Duplicate rows":duplicates,"Invalid rows":invalid,"Conflicted / invalid dates":len(bad)}


def returns(opened,closed,market):
    """Independent unit-capital long reference trial, continuous notional; no simulated position ledger."""
    with localcontext() as ctx:
        ctx.prec=50
        gross=(closed/opened-1)*100
        def net(cost):
            fee,slip,half=cost
            buy=opened*(1+half)*(1+slip)*(1+fee)
            sell=closed*(1-half)*(1-slip)*(1-fee)
            return (sell/buy-1)*100
        return gross,net(COSTS[market][0]),net(COSTS[market][1])


def evaluate(credentials,*,store,asof=None,guard=None,fetch_calendar=None,fetch_page=None,progress=None,source_days=SOURCE_DAYS):
    """One explicit refresh. Fixed as-of, no reference price before its receipt, no historical signal reconstruction."""
    if type(source_days) is not int or source_days not in (SOURCE_DAYS,EXTENDED_SOURCE_DAYS):raise ValueError("Invalid research source window")
    budget=MAX_EXTENDED_SECONDS if source_days==EXTENDED_SOURCE_DAYS else MAX_SECONDS
    asof=asof or datetime.now(timezone.utc)
    if not isinstance(asof,datetime) or asof.tzinfo is None:raise ValueError("Invalid evaluation clock")
    asof=asof.astimezone(timezone.utc);t0=time.monotonic();gets=0
    external_guard=guard or (lambda:None)
    def check():
        external_guard()
        if time.monotonic()-t0>=budget:raise ValueError("Outcome refresh time budget reached")
    def reserve():
        nonlocal gets
        check()
        if gets>=MAX_GETS:raise ValueError("Outcome historical request budget reached")
        gets+=1
    receipts,db_pages,since=read_receipts(store,asof,check,source_days)
    crypto_cut,equity_cut=stream168_cutoffs(asof)
    # An empty table or a genuinely future reference does not require a historical call.
    equity_mature=[day(r["reference_date"]) for r in receipts if r["market"]!="Crypto" and day(r["reference_date"])<equity_cut]
    sessions={};calendar_issue=None
    if equity_mature:
        begin=min(equity_mature)-timedelta(days=14);end=equity_cut+timedelta(days=1)
        try:
            reserve()
            raw=fetch_calendar(begin,end) if fetch_calendar else stream154_fetch_calendar(credentials,begin=begin,end=end)
            sessions=calendar_sessions(raw,begin,end,equity_cut)
        except Exception:
            calendar_issue="Exchange calendar unavailable or invalid"
    eqdays=[d for d in sessions if d<equity_cut]
    # Plan each horizon from the recorded target, never shift to another bar.
    groups=defaultdict(list);planned=[];needs=defaultdict(set)
    for r in receipts:
        check();asset=r["asset"];market=r["market"];target=day(r["reference_date"]);reference=instant(r["reference_open_at"])
        cutoff=crypto_cut if market=="Crypto" else equity_cut
        source=r["payload"]
        record={"asset":asset,"market":market,"source_date":r["source_date"],"observed_at":r["observed_at"],
                "issued_at":r["issued_at"],"reference_date":r["reference_date"],"reference_open_at":r["reference_open_at"],
                "regime":source["regime"],"watch":source["watch"],"setups":tuple(source["setups"]),
                "volatility":source["volatility"],"results":{}}
        planned.append(record)
        if reference>asof:
            dates=[];failure=None;waiting=PENDING_OPEN
        elif target>=cutoff:
            dates=[];failure=None;waiting=PENDING_SESSIONS
        elif market=="Crypto":
            dates=[target+timedelta(days=i) for i in range(min(max(HORIZONS),(cutoff-target).days))]
            failure=None;waiting=PENDING_SESSIONS
        elif calendar_issue:
            dates=[];failure=calendar_issue;waiting=PENDING_SESSIONS
        elif target not in sessions or sessions[target]!=reference:
            dates=[];failure="Recorded reference open differs from exchange calendar";waiting=PENDING_SESSIONS
        else:
            i=eqdays.index(target);dates=eqdays[i:i+max(HORIZONS)]
            failure=None;waiting=PENDING_SESSIONS
        for h in HORIZONS:
            result={"status":WITHHELD if failure else waiting,"reason":failure,
                    "end_date":None,"gross":None,"base":None,"stress":None,"open":None,"close":None}
            record["results"][h]=result
            if not failure and len(dates)>=h:
                required=tuple(dates[:h])
                result["status"]=WITHHELD;result["reason"]="Completed reference bars not yet verified"
                result["end_date"]=required[-1].isoformat()
                groups[asset].append((record,h,required))
                needs[asset].update(required)
    coverage=[];fetch=fetch_page or (lambda a,d,t:fetch_bars(a,d,t,credentials,source_days=source_days))
    for i,asset in enumerate(sorted(needs)):
        check()
        needed=needs[asset];lo=min(needed);hi=max(needed)
        # Query the entire calendar grid spanning the needed receipts, because
        # the data provider may legitimately return dates between disjoint trials.
        days=([lo+timedelta(days=i) for i in range((hi-lo).days+1)] if MARKET_BY_ASSET[asset]=="Crypto"
              else [d for d in eqdays if lo<=d<=hi])
        failure=None
        try:
            bars,cov=read_bars(asset,days,fetch,check,reserve);cov["Issue"]=None
        except Exception:
            bars={};failure="Forward bars unavailable, invalid or pagination incomplete"
            cov={"Asset":asset,"Expected bars":len(days),"Valid bars":None,"Issue":failure}
        coverage.append(cov)
        for record,h,required in groups[asset]:
            result=record["results"][h]
            if failure:result["reason"]=failure;continue
            if any(d not in bars for d in required):
                result["reason"]="One or more required completed bars missing or invalid";continue
            first,last=bars[required[0]],bars[required[-1]]
            if first[4]<=0 or last[4]<=0:
                result["reason"]="Reference open or endpoint from zero-volume bar";continue
            gross,base,stress=returns(first[0],last[3],record["market"])
            result.update(status=COMPLETE,reason=None,gross=gross,base=base,stress=stress,open=first[0],close=last[3])
        if progress:progress((i+1)/len(needs),f"Measured {asset} reference windows")
    check()
    finished=datetime.now(timezone.utc)
    return {"version":VERSION,"asof":asof,"finished":finished,"since":since.isoformat(),"source_days":source_days,"receipts":planned,
            "db_pages":db_pages,"historical_gets":gets,"coverage":coverage,"calendar_issue":calendar_issue,
            "crypto_cutoff":crypto_cut.isoformat(),"equity_cutoff":equity_cut.isoformat(),"authority":"DISABLED"}


def average(values):
    return sum(values,Decimal(0))/len(values) if values else None


def stats(records,horizon):
    outcomes=[r["results"][horizon] for r in records]
    done=[x for x in outcomes if x["status"]==COMPLETE]
    stress=[x["stress"] for x in done]
    return {"receipts":len(records),"complete":len(done),
            "pending":sum(x["status"] in (PENDING_OPEN,PENDING_SESSIONS) for x in outcomes),
            "withheld":sum(x["status"]==WITHHELD for x in outcomes),
            "mean_gross":average([x["gross"] for x in done]),"mean_base":average([x["base"] for x in done]),
            "mean_stress":average(stress),"median_stress":median(stress) if stress else None,
            "positive_stress_pct":Decimal(100)*sum(x>0 for x in stress)/len(stress) if stress else None,
            "assets":len({r["asset"] for r in records if r["results"][horizon]["status"]==COMPLETE})}


def cohort_stats(records,horizon):
    return [(watch,stats([r for r in records if r["watch"]==watch],horizon)) for watch in WATCHES]


def matched(records,horizon,*,watch=None,setup=None):
    """Compare within the same asset AND frozen regime; equal-weight shared strata.

    Observations are not date-paired, independent or randomized. A downside group
    is measured using the same hypothetical long return; negative gap is not short P&L.
    """
    if ((watch is None)==(setup is None) or watch is not None and watch not in ("UPSIDE WATCH","DOWNSIDE WATCH")
        or setup is not None and setup not in SETUPS):
        raise ValueError("Invalid setup/control comparison")
    signal=defaultdict(list);control=defaultdict(list)
    for r in records:
        x=r["results"][horizon]
        if x["status"]!=COMPLETE:continue
        key=(r["asset"],r["regime"])
        if r["watch"]=="NO NEW SETUP":control[key].append(x)
        elif (watch is not None and r["watch"]==watch) or (setup is not None and setup in r["setups"] and r["watch"] in ("UPSIDE WATCH","DOWNSIDE WATCH")):
            signal[key].append(x)
    shared=sorted(set(signal)&set(control))
    # No claim of support for absent overlap. Each shared asset-regime stratum has equal weight.
    def means(kind,groups):
        return average([average([v[kind] for v in groups[k]]) for k in shared])
    sbase=means("base",signal);cbase=means("base",control)
    sstress=means("stress",signal);cstress=means("stress",control)
    return {"strata":len(shared),"assets":len({k[0] for k in shared}),
            "signal_count":sum(len(signal[k]) for k in shared),"control_count":sum(len(control[k]) for k in shared),
            "signal_base":sbase,"control_base":cbase,"gap_base":sbase-cbase if shared else None,
            "signal_stress":sstress,"control_stress":cstress,"gap_stress":sstress-cstress if shared else None}
