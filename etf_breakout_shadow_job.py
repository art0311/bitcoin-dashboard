"""Daily ETF breakout prospective shadow monitor, Step 158.
Headless stdlib-only extraction of the frozen Step 157 calculation path.
Only fixed paper-calendar and historical stock-bar GETs; no order API.
The dedicated snapshot client can append one compact research observation.
"""
from datetime import date, datetime, timedelta, timezone
from decimal import Decimal, DecimalException, localcontext, ROUND_FLOOR
from zoneinfo import ZoneInfo
from urllib.parse import urlencode, urlsplit
from urllib.request import Request, build_opener, HTTPRedirectHandler
from urllib.error import HTTPError
import argparse, hashlib, hmac, json, os, re, time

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

STREAM102_ASSETS=("BTC/USD","ETH/USD")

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

def stream109_stamp(ns):
    sec,nanos=divmod(ns,1_000_000_000)
    return datetime.fromtimestamp(sec,timezone.utc).strftime("%Y-%m-%dT%H:%M:%S")+f".{nanos:09d}Z"

STREAM142_CAPITAL=Decimal("1000")

STREAM142_FEE=Decimal("0.0025")

STREAM142_SLIP=Decimal("0.0010")

STREAM142_QTY_UNIT=Decimal("0.000000000001")

STREAM147_HALF_SPREAD=Decimal("0.00025") # 5 bps full assumed spread; not observed quotes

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

def stream147_decision(history,rule,long):
    """Use only completed bars. All parameters fixed before sampling."""
    if len(history)<31:return None
    close=history[-1][4]
    # Compare sums/cross-products with exact decimal rather than rounded SMAs.
    fast=sum(b[4] for b in history[-12:]);slow=sum(b[4] for b in history[-30:])
    up=fast*30>slow*12
    if rule=="Trend":
        enter=up;exit_=not up
    elif rule=="Pullback":
        prior_fast=sum(b[4] for b in history[-13:-1]);prior_close=history[-2][4]
        enter=up and prior_close*12<=prior_fast and close*12>fast
        exit_=not up or close*30<slow
    elif rule=="Breakout":
        # Exclude the signal bar from both channel extrema.
        enter=close>max(b[2] for b in history[-21:-1])
        exit_=close<min(b[3] for b in history[-11:-1])
    else:raise PaperReadError("Historical rule not in fixed research grid")
    if long and exit_:return "SHADOW_EXIT"
    if not long and enter:return "SHADOW_ENTRY"
    return None

STREAM148_CASH="Cash"

STREAM153_CAPITAL=STREAM142_CAPITAL*len(STREAM102_ASSETS)

class Stream153Ledger:
    """One actual modeled holding at a time, one cash balance, no leverage."""
    def __init__(self,name,*,assets=STREAM102_ASSETS,capital=STREAM153_CAPITAL,fee=STREAM142_FEE,slip=STREAM142_SLIP,half_spread=STREAM147_HALF_SPREAD):
        self.assets=assets;self.capital=capital;self.fee=fee;self.slip=slip;self.half_spread=half_spread
        self.name=name;self.cash=capital;self.held=None;self.qty=Decimal(0)
        self.entry_mid=self.entry_basis=self.entry_cost=Decimal(0)
        self.realized=self.closed_gross=self.closed_cost=Decimal(0)
        self.buys=self.sells=self.wins=self.losses=self.even=self.switches=self.reviews=0
        self.hours={a:0 for a in (*self.assets,STREAM148_CASH)}
        self.equity=self.peak=capital;self.drawdown=Decimal(0)

    def liquidation(self,mid):
        bid=mid*(1-self.half_spread);price=bid*(1-self.slip)
        notional=self.qty*price;fee=notional*self.fee
        return notional-fee,self.qty*(mid-price)+fee

    def set_target(self,target,opens):
        desired=None if target==STREAM148_CASH else target
        if desired not in (None,*self.assets):raise PaperReadError("Unknown rotation target")
        if desired==self.held:return
        was=self.held
        if was is not None:
            mid=opens[was];proceeds,cost=self.liquidation(mid)
            pnl=proceeds-self.entry_basis;gross=self.qty*(mid-self.entry_mid)
            if pnl!=gross-self.entry_cost-cost:raise PaperReadError("Rotation exit accounting differs")
            self.realized+=pnl;self.closed_gross+=gross;self.closed_cost+=self.entry_cost+cost
            self.cash+=proceeds;self.sells+=1
            self.wins+=int(pnl>0);self.losses+=int(pnl<0);self.even+=int(pnl==0)
            self.held=None;self.qty=self.entry_mid=self.entry_basis=self.entry_cost=Decimal(0)
        if desired is not None:
            mid=opens[desired];ask=mid*(1+self.half_spread);price=ask*(1+self.slip)
            qty=(self.cash/(price*(1+self.fee))).quantize(STREAM142_QTY_UNIT,rounding=ROUND_FLOOR)
            if qty<=0:return
            notional=qty*price;fee=notional*self.fee;basis=notional+fee
            if basis>self.cash:raise PaperReadError("Rotation cash bound exceeded")
            self.cash-=basis;self.held=desired;self.qty=qty;self.entry_mid=mid;self.entry_basis=basis
            self.entry_cost=qty*(price-mid)+fee;self.buys+=1
            self.switches+=int(was is not None)

    def mark(self,closes):
        self.hours[self.held or STREAM148_CASH]+=1
        self.equity=self.cash+(self.liquidation(closes[self.held])[0] if self.held else Decimal(0))
        self.peak=max(self.peak,self.equity)
        self.drawdown=max(self.drawdown,(self.peak-self.equity)/self.peak*100)

    def report(self,closes,expected,pending):
        unrealized=open_gross=open_cost=Decimal(0)
        if self.held:
            mid=closes[self.held];proceeds,cost=self.liquidation(mid)
            unrealized=proceeds-self.entry_basis;open_gross=self.qty*(mid-self.entry_mid)
            open_cost=self.entry_cost+cost
        net=self.realized+unrealized;gross=self.closed_gross+open_gross;costs=self.closed_cost+open_cost
        if (net!=gross-costs or net!=self.equity-self.capital or self.realized!=self.closed_gross-self.closed_cost
            or self.buys-self.sells!=int(self.held is not None) or self.wins+self.losses+self.even!=self.sells
            or sum(self.hours.values())!=expected or self.cash<0):
            raise PaperReadError("Rotation pooled ledger failed reconciliation")
        return {"Strategy":self.name,"Model buys":self.buys,"Closed trades":self.sells,"Wins":self.wins,"Losses":self.losses,
            "Win rate %":Decimal(self.wins)*100/self.sells if self.sells else None,
            "Gross reference P&L USD":gross,"Modeled costs USD":costs,"Realized net P&L USD":self.realized,
            "Unrealized net P&L USD":unrealized,"Net P&L USD":net,"Net return %":net/self.capital*100,
            "End equity USD":self.equity,"Portfolio max drawdown %":self.drawdown,"Open model positions":int(self.held is not None),
            "Signals unfilled at end":int(pending is not None),"Evaluation hours":expected,"Ledger reconciled":True,
            **{f"{a.split('/')[0]} holding hours %":Decimal(self.hours[a])*100/expected for a in self.assets},
            "Cash-only hours %":Decimal(self.hours[STREAM148_CASH])*100/expected,
            "Model asset switches":self.switches,"Allocation reviews":self.reviews}

STREAM154_ASSETS=("SPY","QQQ","IWM")

STREAM154_PERIODS=(("2025",date(2025,1,1),date(2026,1,1)),("2026 YTD",date(2026,1,1),date(2026,12,26)))

STREAM154_BEGIN=date(2024,10,1)

STREAM154_END=STREAM154_PERIODS[-1][2]

STREAM154_ACTIVE=("Daily trend","Daily breakout","Weekly rotation")

STREAM154_NAMES=STREAM154_ACTIVE+("Buy and hold","Cash")

STREAM154_COST=Decimal("0.0005")

STREAM154_STRESS=Decimal("0.0010")

STREAM154_CAPITAL=STREAM142_CAPITAL*len(STREAM154_ASSETS)

STREAM154_WARMUP=31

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

def stream154_fetch_calendar(credentials,*,begin=STREAM154_BEGIN,end=STREAM154_END):
    url=PAPER_ORIGIN+"/v2/calendar?"+urlencode({"start":begin.isoformat(),
          "end":(end-timedelta(days=1)).isoformat(),"date_type":"TRADING"})
    return stream154_get(url,credentials,"Historical trading calendar")

def stream154_midnight(day):
    return datetime.combine(day,datetime.min.time(),tzinfo=STRATEGY_ET)

def stream154_fetch_page(asset,token,credentials,*,begin=STREAM154_BEGIN,end=STREAM154_END):
    if asset not in STREAM154_ASSETS or (token is not None and (not isinstance(token,str) or not 0<len(token)<=2048)):
        raise PaperReadError("Invalid ETF history request")
    # Historical consolidated feed is explicit. End is always well outside the
    # latest-15-minute subscription restriction; do not silently substitute IEX.
    end=stream154_midnight(end)-timedelta(seconds=1)
    if end.astimezone(timezone.utc)>datetime.now(timezone.utc)-timedelta(minutes=15):
        raise PaperReadError("Fixed historical end not yet eligible for delayed SIP history")
    params={"symbols":asset,"timeframe":"1Day","start":stream154_midnight(begin).isoformat(),
            "end":end.isoformat(),"limit":STREAM154_PAGE_SIZE,"sort":"asc","feed":"sip","adjustment":"all"}
    if token is not None:params["page_token"]=token
    return stream154_get(MARKET_DATA_ORIGIN+"/v2/stocks/bars?"+urlencode(params),credentials,"Historical SIP ETF bars")

def stream154_calendar(payload,*,begin=STREAM154_BEGIN,periods=STREAM154_PERIODS,minimum_sessions=200):
    end=periods[-1][2]
    if not isinstance(payload,list) or not 0<len(payload)<=max(700,(end-begin).days):raise PaperReadError("Historical trading calendar shape differs")
    days=[];previous=None
    for row in payload:
        try:
            raw=row["date"];day=date.fromisoformat(raw)
            opened=datetime.strptime(row["open"],"%H:%M").time()
            closed=datetime.strptime(row["close"],"%H:%M").time()
            if raw!=day.isoformat() or not begin<=day<end or day.weekday()>4 or opened>=closed or (previous and day<=previous):
                raise ValueError("Invalid date")
        except (KeyError,TypeError,ValueError):
            raise PaperReadError("Invalid or unordered historical trading calendar") from None
        days.append(day);previous=day
    if any(sum(lo<=d<hi for d in days)<minimum_sessions for _,lo,hi in periods) or sum(d<periods[0][1] for d in days)<STREAM154_WARMUP:
        raise PaperReadError("Historical trading calendar coverage insufficient")
    return days

def stream154_read_asset(asset,days,fetch,guard,reserve):
    timestamps={stream102_timestamp_ns(stream154_midnight(day).isoformat()):day for day in days}
    data={};conflicts=set();seen=set();token=None;last=None;pages=raw=dupes=invalid=0
    while True:
        guard();reserve();p=fetch(asset,token);pages+=1
        if not isinstance(p,dict) or "bars" not in p or "next_page_token" not in p:
            raise PaperReadError("ETF bar page shape differs")
        payload=p["bars"] if p["bars"] is not None else {}
        if not isinstance(payload,dict) or set(payload)-{asset}:raise PaperReadError("ETF bar symbol scope differs")
        rows=payload.get(asset,[])
        if not isinstance(rows,list) or len(rows)>STREAM154_PAGE_SIZE:raise PaperReadError("ETF bar page row bound")
        for row in rows:
            raw+=1
            if raw>len(days)+STREAM154_PAGE_SIZE:raise PaperReadError("ETF bar capacity reached")
            if not isinstance(row,dict):raise PaperReadError("ETF bar row shape differs")
            t=stream102_timestamp_ns(row.get("t"))
            if t not in timestamps or (last is not None and t<last):raise PaperReadError("ETF bar not on ordered exchange trading calendar")
            last=t;d=timestamps[t]
            try:
                o,h,l,c=(stream147_price(row.get(k)) for k in ("o","h","l","c"))
                if not 0<l<=min(o,c)<=max(o,c)<=h:raise PaperReadError("Invalid ETF OHLC")
                v=(t,o,h,l,c)
            except (PaperReadError,DecimalException,ValueError,TypeError):
                invalid+=1;conflicts.add(d);data.pop(d,None);continue
            if d in conflicts:continue
            if d in data:
                if data[d]==v:dupes+=1
                else:conflicts.add(d);data.pop(d,None)
            else:data[d]=v
        token=p["next_page_token"]
        if token is None:break
        if not isinstance(token,str) or not 0<len(token)<=2048 or token in seen:raise PaperReadError("ETF continuation token invalid or repeated")
        seen.add(token)
    guard()
    return data,{"Asset":asset,"Pages":pages,"Expected calendar sessions":len(days),"Valid sessions":len(data),
        "Missing / invalid sessions":len(days)-len(data),"Duplicate rows":dupes,"Invalid rows":invalid,"Conflicted / invalid dates":len(conflicts)}

def stream154_target(history,held):
    # Same fixed 10-session momentum and SMA concept as Step 153; no fitted weights.
    eligible={}
    for a in STREAM154_ASSETS:
        closes=[r[4] for r in history[a]]
        if len(closes)<11:raise PaperReadError("ETF rotation warmup missing")
        if closes[-1]>closes[-11] and closes[-1]*10>sum(closes[-10:]):
            eligible[a]=closes[-1]/closes[-11]-1
    if not eligible:return "Cash"
    top=max(eligible.values());tied=[a for a,v in eligible.items() if v==top]
    return tied[0] if len(tied)==1 else held if held in tied else "Cash"

def stream154_evaluate(data,days,start_index,cost,guard,*,period_end=None):
    """Fixed daily decisions, next exchange-session open; identical dates/costs."""
    # Separate $1,000 sleeves for the trend, breakout and equal-weight benchmark.
    # Rotation holds at most one asset with the entire $3,000 model capital.
    models={n:[Stream153Ledger(n,assets=(a,),capital=STREAM142_CAPITAL,fee=Decimal(0),slip=cost,half_spread=Decimal(0))
                for a in STREAM154_ASSETS] for n in ("Daily trend","Daily breakout","Buy and hold")}
    rot=Stream153Ledger("Weekly rotation",assets=STREAM154_ASSETS,capital=STREAM154_CAPITAL,
                       fee=Decimal(0),slip=cost,half_spread=Decimal(0))
    models["Weekly rotation"]=[rot]
    pending={l:None for group in models.values() for l in group};history={a:[] for a in STREAM154_ASSETS}
    peaks={n:STREAM154_CAPITAL for n in models};drawdown={n:Decimal(0) for n in models}
    curve=[{"Date":days[start_index].isoformat(),"Point":"Start",**{n:float(STREAM154_CAPITAL) for n in STREAM154_NAMES}}]
    with localcontext() as ctx:
        ctx.prec=80
        for i,d in enumerate(days):
            if i%31==0:guard()
            bars={a:data[a][d] for a in STREAM154_ASSETS}
            opens={a:b[1] for a,b in bars.items()};closes={a:b[4] for a,b in bars.items()}
            if i>=start_index:
                for n,group in models.items():
                    for l in group:
                        if n=="Buy and hold" and i==start_index:l.set_target(l.assets[0],opens)
                        if pending[l] is not None:l.set_target(pending[l],opens);pending[l]=None
                        l.mark(closes)
                    value=sum(l.equity for l in group);peaks[n]=max(peaks[n],value)
                    drawdown[n]=max(drawdown[n],(peaks[n]-value)/peaks[n]*100)
                curve.append({"Date":d.isoformat(),"Point":"Close",**{n:float(sum(l.equity for l in g)) for n,g in models.items()},"Cash":float(STREAM154_CAPITAL)})
            for a in bars:
                history[a].append(bars[a]);history[a]=history[a][-STREAM154_WARMUP:]
            if i<start_index-1:continue
            for n,rule in (("Daily trend","Trend"),("Daily breakout","Breakout")):
                for l in models[n]:
                    a=l.assets[0];l.reviews+=1
                    signal=stream147_decision(history[a],rule,l.held is not None)
                    if signal=="SHADOW_ENTRY":pending[l]=a
                    elif signal=="SHADOW_EXIT":pending[l]="Cash"
            # Initial decision at prior session close; subsequently review on
            # last trading session of each week (holiday-aware via calendar).
            week_end=(i+1<len(days) and d.isocalendar()[:2]!=days[i+1].isocalendar()[:2]) or (
                i==len(days)-1 and period_end is not None and period_end>d+timedelta(days=4-d.weekday()))
            if i==start_index-1 or week_end:
                rot.reviews+=1;target=stream154_target(history,rot.held)
                if target!=(rot.held or "Cash"):pending[rot]=target
        expected=len(days)-start_index;summary=[]
        for n,group in models.items():
            per=[l.report(closes,expected,pending[l]) for l in group]
            net=sum(x["Net P&L USD"] for x in per);gross=sum(x["Gross reference P&L USD"] for x in per)
            costs=sum(x["Modeled costs USD"] for x in per);equity=sum(x["End equity USD"] for x in per)
            if net!=gross-costs or net!=equity-STREAM154_CAPITAL:raise PaperReadError("ETF portfolio ledger differs")
            closed=sum(x["Closed trades"] for x in per);wins=sum(x["Wins"] for x in per)
            # For multi-sleeve models, this is the proportion of sleeve-session
            # marks invested, not value-weighted exposure. Rotation has one sleeve.
            invested=sum(Decimal(expected-l.hours["Cash"])*100/expected for l in group)/len(group)
            summary.append({"Strategy":n,"Net return %":net/STREAM154_CAPITAL*100,"Gross return %":gross/STREAM154_CAPITAL*100,
                "Cost drag pp":costs/STREAM154_CAPITAL*100,"Net P&L USD":net,"Modeled costs USD":costs,"End equity USD":equity,
                "Portfolio drawdown %":drawdown[n],"Model buys":sum(x["Model buys"] for x in per),"Closed trades":closed,
                "Win rate %":Decimal(wins)*100/closed if closed else None,"Invested sleeve sessions %":invested,
                "Unfilled final signals":sum(x["Signals unfilled at end"] for x in per),"Ledger reconciled":True})
        summary.append({"Strategy":"Cash","Net return %":Decimal(0),"Gross return %":Decimal(0),"Cost drag pp":Decimal(0),
            "Net P&L USD":Decimal(0),"Modeled costs USD":Decimal(0),"End equity USD":STREAM154_CAPITAL,"Portfolio drawdown %":Decimal(0),
            "Model buys":0,"Closed trades":0,"Win rate %":None,"Invested sleeve sessions %":Decimal(0),"Unfilled final signals":0,"Ledger reconciled":True})
        return [next(x for x in summary if x["Strategy"]==n) for n in STREAM154_NAMES],curve

STREAM156_ALLOCATIONS=(("75% ETF / 25% cash",Decimal(".75")),("50% ETF / 50% cash",Decimal(".50")),
                       ("25% ETF / 75% cash",Decimal(".25")))

STREAM156_PASSIVE=("Buy and hold",)+tuple(n for n,_ in STREAM156_ALLOCATIONS)+("Cash",)

STREAM156_NAMES=STREAM154_ACTIVE+STREAM156_PASSIVE

def stream156_evaluate(data,days,start_index,cost,guard,*,period_end=None):
    # Frozen operational model for the three active strategies, 100% ETF
    # buy-and-hold, and cash. Add only predeclared passive initial allocations.
    summary,curve=stream154_evaluate(data,days,start_index,cost,guard,period_end=period_end)
    with localcontext() as ctx:
        ctx.prec=80
        groups={n:[Stream153Ledger(n,assets=(a,),capital=STREAM142_CAPITAL*f,fee=Decimal(0),
                slip=cost,half_spread=Decimal(0)) for a in STREAM154_ASSETS] for n,f in STREAM156_ALLOCATIONS}
        reserve={n:STREAM154_CAPITAL*(1-f) for n,f in STREAM156_ALLOCATIONS}
        peaks={n:STREAM154_CAPITAL for n in groups};drawdowns={n:Decimal(0) for n in groups}
        for n in groups:curve[0][n]=float(STREAM154_CAPITAL)
        for i,d in enumerate(days[start_index:]):
            if i%31==0:guard()
            opens={a:data[a][d][1] for a in STREAM154_ASSETS}
            closes={a:data[a][d][4] for a in STREAM154_ASSETS}
            if curve[i+1]["Date"]!=d.isoformat():raise PaperReadError("Passive equity calendar differs")
            for n,group in groups.items():
                for l in group:
                    if i==0:l.set_target(l.assets[0],opens)
                    l.mark(closes)
                total=reserve[n]+sum(l.equity for l in group)
                peaks[n]=max(peaks[n],total);drawdowns[n]=max(drawdowns[n],(peaks[n]-total)/peaks[n]*100)
                curve[i+1][n]=float(total)
        expected=len(days)-start_index
        for n,f in STREAM156_ALLOCATIONS:
            group=groups[n];per=[l.report(closes,expected,None) for l in group]
            gross=sum(x["Gross reference P&L USD"] for x in per);costs=sum(x["Modeled costs USD"] for x in per)
            net=sum(x["Net P&L USD"] for x in per);equity=reserve[n]+sum(x["End equity USD"] for x in per)
            buys=sum(x["Model buys"] for x in per)
            if net!=gross-costs or net!=equity-STREAM154_CAPITAL or buys!=len(STREAM154_ASSETS) or any(x["Closed trades"] for x in per):
                raise PaperReadError("Fixed ETF/cash passive accounting differs")
            summary.append({"Strategy":n,"Net return %":net/STREAM154_CAPITAL*100,"Gross return %":gross/STREAM154_CAPITAL*100,
                "Cost drag pp":costs/STREAM154_CAPITAL*100,"Net P&L USD":net,"Modeled costs USD":costs,"End equity USD":equity,
                "Portfolio drawdown %":drawdowns[n],"Model buys":buys,"Closed trades":0,"Win rate %":None,
                "Initial ETF allocation %":f*100,"Reserved cash USD":reserve[n],"Unfilled final signals":0,"Ledger reconciled":True})
    return [next(x for x in summary if x["Strategy"]==n) for n in STREAM156_NAMES],curve

STREAM157_VERSION="STEP157_FORWARD_BREAKOUT_V1"

STREAM157_BEGIN=date(2026,10,1)

STREAM157_START=date(2026,12,28)

STREAM157_END=date(2028,1,1)

STREAM157_MAX_REQUESTS=24

STREAM157_TOTAL_SEC=60

STREAM157_NAMES=("Daily breakout",)+STREAM156_PASSIVE

def stream157_bounds(now):
    if not isinstance(now,datetime) or now.tzinfo is None:raise PaperReadError("Forward clock invalid")
    # Only prior ET dates. Allow for the historical SIP delay boundary even
    # at ET midnight; never assume today's daily bar is complete.
    cutoff=min((now-timedelta(minutes=16)).astimezone(STRATEGY_ET).date(),STREAM157_END)
    if cutoff<=STREAM157_BEGIN:raise PaperReadError("Forward warmup calendar not yet available")
    calendar_end=min(STREAM157_END,max(cutoff+timedelta(days=14),STREAM157_START+timedelta(days=14)))
    return cutoff,calendar_end

def stream157_replay(data,days,calendar,guard,*,cutoff):
    before=[d for d in days if d<STREAM157_START][-STREAM154_WARMUP:]
    evaluation=[d for d in days if STREAM157_START<=d<cutoff]
    sample=before+evaluation
    if len(before)!=STREAM154_WARMUP:raise PaperReadError("Forward initial warmup incomplete")
    if any(d not in data[a] for a in STREAM154_ASSETS for d in sample):
        raise PaperReadError("Required completed daily bar or warmup missing; forward results withheld")
    first_index=len(before)
    ledgers={a:Stream153Ledger("Daily breakout",assets=(a,),capital=STREAM142_CAPITAL,fee=Decimal(0),
                               slip=STREAM154_COST,half_spread=Decimal(0)) for a in STREAM154_ASSETS}
    pending={a:None for a in ledgers};history={a:[] for a in ledgers}
    reviews={};fills=[];signals=[];peak=STREAM154_CAPITAL;max_dd=Decimal(0)
    with localcontext() as ctx:
        ctx.prec=80
        for i,d in enumerate(sample):
            if i%31==0:guard()
            bars={a:data[a][d] for a in STREAM154_ASSETS}
            opens={a:b[1] for a,b in bars.items()};closes={a:b[4] for a,b in bars.items()}
            if i>=first_index:
                for a,l in ledgers.items():
                    if pending[a] is not None:
                        action,source=pending[a]
                        if source>=d:raise PaperReadError("Forward signal does not precede modeled fill")
                        old_qty=l.qty;prior_cash=l.cash;prior_realized=l.realized
                        l.set_target(a if action=="SHADOW_ENTRY" else "Cash",opens)
                        qty=l.qty if action=="SHADOW_ENTRY" else old_qty
                        price=opens[a]*(1+STREAM154_COST if action=="SHADOW_ENTRY" else 1-STREAM154_COST)
                        if qty<=0 or (action=="SHADOW_ENTRY")!=(l.held==a):
                            raise PaperReadError("Forward signal and modeled fill differ")
                        fills.append({"Asset":a,"Signal session ET":source.isoformat(),"Modeled open session ET":d.isoformat(),
                            "Side":"BUY (SHADOW)" if action=="SHADOW_ENTRY" else "SELL (SHADOW)",
                            "Reference open USD":opens[a],"Modeled price USD":price,"Model quantity":qty,
                            "Modeled friction USD":qty*abs(price-opens[a]),"Cash change USD":l.cash-prior_cash,
                            "Model cash USD":l.cash,"Closed net P&L USD":l.realized-prior_realized if action=="SHADOW_EXIT" else None})
                        pending[a]=None
                    l.mark(closes)
                equity=sum(l.equity for l in ledgers.values());peak=max(peak,equity)
                max_dd=max(max_dd,(peak-equity)/peak*100)
            for a in bars:
                history[a].append(bars[a]);history[a]=history[a][-STREAM154_WARMUP:]
            if i<first_index-1:continue
            later=next((x for x in calendar if x>d and x>=STREAM157_START),None)
            for a,l in ledgers.items():
                action=stream147_decision(history[a],"Breakout",l.held is not None)
                label="ENTRY SIGNAL" if action=="SHADOW_ENTRY" else "EXIT SIGNAL" if action=="SHADOW_EXIT" else "HOLD" if l.held else "WAIT"
                reviews[a]={"Asset":a,"Completed session ET":d.isoformat(),"Reference close USD":closes[a],
                    "Prior 20-session high USD":max(b[2] for b in history[a][-21:-1]),
                    "Prior 10-session low USD":min(b[3] for b in history[a][-11:-1]),
                    "Model holding":"LONG" if l.held else "FLAT","Decision":label,
                    "Next calendar session ET":later.isoformat() if later else None,
                    "Pending modeled transaction":bool(action and later)}
                if action:
                    pending[a]=(action,d)
                    signals.append({"Asset":a,"Signal session ET":d.isoformat(),"Decision":label,
                        "Next calendar session ET":later.isoformat() if later else None})
        rows=[];expected=len(evaluation)
        for a,l in ledgers.items():
            report=l.report(closes,expected,pending[a]) if expected else {
                "Model buys":0,"Closed trades":0,"Realized net P&L USD":Decimal(0),"Unrealized net P&L USD":Decimal(0),
                "Net P&L USD":Decimal(0),"End equity USD":STREAM142_CAPITAL,"Portfolio max drawdown %":Decimal(0),
                "Modeled costs USD":Decimal(0),"Ledger reconciled":True}
            rows.append({"Asset":a,"Model cash USD":l.cash,"Model quantity":l.qty,**report})
        net=sum(r["Net P&L USD"] for r in rows);equity=sum(r["End equity USD"] for r in rows)
        if net!=equity-STREAM154_CAPITAL or len(fills)!=sum(r["Model buys"]+r["Closed trades"] for r in rows):
            raise PaperReadError("Forward signal portfolio reconciliation differs")
        if expected:
            # Use the existing fixed evaluation and passive benchmark engine
            # to independently reconcile the reconstructed breakout ledger.
            all_rows,curve=stream156_evaluate(data,sample,first_index,STREAM154_COST,guard,period_end=cutoff)
            summary=[next(r for r in all_rows if r["Strategy"]==n) for n in STREAM157_NAMES]
            active=summary[0]
            if any(active[k]!=v for k,v in (("Net P&L USD",net),("End equity USD",equity),("Portfolio drawdown %",max_dd),
                    ("Model buys",sum(r["Model buys"] for r in rows)),("Closed trades",sum(r["Closed trades"] for r in rows)),
                    ("Modeled costs USD",sum(r["Modeled costs USD"] for r in rows)),
                    ("Unfilled final signals",sum(v is not None for v in pending.values())))):
                raise PaperReadError("Forward breakout differs from frozen historical evaluator")
            # Do not retain unrelated active model paths in the shadow snapshot.
            curve=[{k:v for k,v in point.items() if k in ("Date","Point",*STREAM157_NAMES)} for point in curve]
        else:
            summary=[];curve=[]
        next_session=next((d for d in calendar if d>=STREAM157_START and d>sample[-1]),None)
        return {"sessions":expected,"last_completed":sample[-1].isoformat(),"next_session":next_session.isoformat() if next_session else None,
                "reviews":list(reviews.values()),"positions":rows,"fills":fills,"signals":signals,"summary":summary,"curve":curve,
                "net":net,"equity":equity,"drawdown":max_dd,"pending_count":sum(v is not None for v in pending.values())}

def stream157_run(credentials,*,confirmed=False,now=None,fetch_calendar=None,fetch_page=None,progress=None):
    started=datetime.now(timezone.utc);binding=account_binding(credentials);t0=time.perf_counter_ns()
    reference_now=now or started;requests=0;coverage=[];reason=None;result=None;cutoff=None
    def guard():
        if not journal_access(credentials) or account_binding(credentials)!=binding or not fill_audit_flags_off():
            raise PaperReadError("Desk access, binding or execution flags changed")
        if (time.perf_counter_ns()-t0)/1e9>=STREAM157_TOTAL_SEC:raise PaperReadError("Forward shadow time budget reached")
    def reserve():
        nonlocal requests
        if requests>=STREAM157_MAX_REQUESTS:raise PaperReadError("Forward shadow historical request budget reached")
        requests+=1
    try:
        if not confirmed:raise PaperReadError("Explicit shadow refresh required")
        guard();cutoff,calendar_end=stream157_bounds(reference_now)
        cal=fetch_calendar if fetch_calendar is not None else lambda:stream154_fetch_calendar(credentials,begin=STREAM157_BEGIN,end=calendar_end)
        reserve()
        calendar=stream154_calendar(cal(),begin=STREAM157_BEGIN,periods=(("Forward",STREAM157_START,calendar_end),),minimum_sessions=0)
        days=[d for d in calendar if d<cutoff]
        # Before first session, at least 31 genuinely completed warmup bars;
        # after inception do not advance over a missing expected trading date.
        before=[d for d in days if d<STREAM157_START]
        if len(before)<STREAM154_WARMUP or (cutoff-days[-1]).days>7:
            raise PaperReadError("Forward calendar incomplete")
        if cutoff<STREAM157_END and not any(d>=max(STREAM157_START,cutoff) for d in calendar):
            raise PaperReadError("Next exchange session not verified")
        fetch=fetch_page if fetch_page is not None else lambda a,t:stream154_fetch_page(a,t,credentials,begin=STREAM157_BEGIN,end=cutoff)
        data={}
        for i,a in enumerate(STREAM154_ASSETS):
            data[a],row=stream154_read_asset(a,days,fetch,guard,reserve);coverage.append(row)
            if progress is not None:progress((i+1)*.25,f"{a} completed daily history loaded")
        result=stream157_replay(data,days,calendar,guard,cutoff=cutoff)
        guard()
        if progress is not None:progress(1.0,"Forward breakout shadow portfolio reconciled")
    except (PaperReadError,Stream102Blocked,Stream103Blocked) as exc:reason=str(exc)
    except Exception:reason="Forward shadow research unavailable or invalid"
    if not journal_access(credentials) or account_binding(credentials)!=binding or not fill_audit_flags_off():
        reason="Desk access, binding or execution flags changed";coverage=[]
    if reason:result=None
    status="WITHHELD" if result is None else "COMPLETE" if result["sessions"] else "AWAITING FIRST SESSION"
    return {"version":STREAM157_VERSION,"binding":binding,"status":status,"reason":reason,"result":result,
        "coverage":coverage,"requests":requests,"cutoff":cutoff.isoformat() if cutoff else None,
        "started":started,"finished":datetime.now(timezone.utc),"elapsed_sec":round((time.perf_counter_ns()-t0)/1e9,3),
        "authority":"DISABLED"}

# Headless equivalents of the page's access guard. No Streamlit session or
# execution entry points are imported. Only the supplied read-only credentials
# are used; the capture workflow explicitly forces both execution flags OFF.
def journal_access(credentials):
    expected=(os.environ.get("ALPACA_PAPER_API_KEY",""),os.environ.get("ALPACA_PAPER_SECRET_KEY",""))
    return isinstance(credentials,tuple) and len(credentials)==2 and all(
        isinstance(v,str) and bool(v) and hmac.compare_digest(v,e) for v,e in zip(credentials,expected))


def account_binding(credentials):
    return hashlib.sha256(json.dumps(credentials,separators=(",",":")).encode()).hexdigest()


def fill_audit_flags_off():
    return all(os.environ.get(k)=="OFF" for k in ("ALPACA_PAPER_MANUAL_EXECUTION","ALPACA_PAPER_SUPERVISED_EXECUTION"))


EXPERIMENT="step158-etf-breakout-v1"
TABLE="etf_breakout_shadow_daily"
SNAPSHOT_COLUMNS="experiment,source_session,next_session,next_open_at,issued_at,payload"


def _json_value(v):
    if isinstance(v,Decimal):return str(v)
    if isinstance(v,(tuple,list)):return [_json_value(x) for x in v]
    if isinstance(v,dict):return {k:_json_value(x) for k,x in v.items()}
    return v


class ShadowDailyStore:
    """One dedicated table, GET and insert-only conflict-ignore POST."""
    def __init__(self,url,key):
        parsed=urlsplit(str(url).strip())
        if (parsed.scheme!="https" or not parsed.hostname or parsed.username or parsed.password or parsed.query
            or parsed.fragment or parsed.path not in ("","/") or not key):
            raise PaperReadError("Missing or invalid shadow snapshot database configuration")
        self.url=str(url).strip().rstrip("/")+"/rest/v1/"+TABLE
        self.headers={"apikey":key,"Content-Type":"application/json","Accept":"application/json"}
        if not key.startswith("sb_"):self.headers["Authorization"]="Bearer "+key

    def _request(self,query,*,row=None):
        url=self.url+"?"+urlencode(query);headers=dict(self.headers)
        if row is not None:headers["Prefer"]="resolution=ignore-duplicates,return=representation"
        body=None if row is None else json.dumps([row],allow_nan=False,separators=(",",":")).encode()
        try:
            req=Request(url,headers=headers,method="GET" if row is None else "POST",data=body)
            with build_opener(NoRedirect()).open(req,timeout=TIMEOUT_SEC) as response:
                if response.geturl()!=url:raise PaperReadError("Unexpected snapshot response destination")
                raw=response.read(MAX_RESPONSE_BYTES+1)
            if len(raw)>MAX_RESPONSE_BYTES:raise PaperReadError("Shadow snapshot response exceeds size bound")
            out=json.loads(raw)
            if not isinstance(out,list):raise PaperReadError("Shadow snapshot response shape differs")
            return out
        except PaperReadError:raise
        except HTTPError as exc:raise PaperReadError(f"Shadow snapshot database HTTP {exc.code}") from None
        except Exception:raise PaperReadError("Shadow snapshot database unavailable or invalid") from None

    def latest(self,limit=40):
        if type(limit) is not int or not 1<=limit<=40:raise PaperReadError("Snapshot read limit invalid")
        rows=self._request({"select":SNAPSHOT_COLUMNS,"experiment":"eq."+EXPERIMENT,"order":"source_session.desc","limit":limit})
        if len(rows)>limit or any(r.get("experiment")!=EXPERIMENT for r in rows):raise PaperReadError("Snapshot read scope differs")
        return rows

    def append(self,row):
        if row.get("experiment")!=EXPERIMENT or set(row)!={"experiment","source_session","next_session","next_open_at","payload"}:
            raise PaperReadError("Snapshot insert scope differs")
        if len(json.dumps(row,allow_nan=False).encode())>24576:raise PaperReadError("Snapshot size bound reached")
        rows=self._request({"on_conflict":"experiment,source_session","select":SNAPSHOT_COLUMNS},row=row)
        if len(rows)>1 or any(r.get("experiment")!=EXPERIMENT or r.get("source_session")!=row["source_session"] for r in rows):
            raise PaperReadError("Snapshot insert response scope differs")
        return rows


def make_snapshot(replay,calendar,when):
    if replay["status"] not in ("COMPLETE","AWAITING FIRST SESSION") or not replay["result"]:
        raise PaperReadError(replay["reason"] or "Forward reconstruction withheld")
    r=replay["result"];source=date.fromisoformat(r["last_completed"])
    if not r["next_session"]:return None
    target=date.fromisoformat(r["next_session"])
    matches=[x for x in calendar if x.get("date")==target.isoformat()]
    if len(matches)!=1 or source>=target or not STREAM157_START<=target<STREAM157_END:
        raise PaperReadError("Prospective target calendar scope differs")
    opened=datetime.strptime(matches[0]["open"],"%H:%M").time()
    next_open=datetime.combine(target,opened,tzinfo=STRATEGY_ET).astimezone(timezone.utc)
    if when>=next_open:return None  # never backdate an observation after its target open
    if source>=when.astimezone(STRATEGY_ET).date():raise PaperReadError("Source daily session is not a prior ET date")
    if {row["Asset"] for row in r["reviews"]}!=set(STREAM154_ASSETS) or len(r["reviews"])!=3:
        raise PaperReadError("Snapshot requires exactly three verified asset reviews")
    # No raw bars, no credentials, no full historical paths. One compact
    # observation of the latest reconstructed model, stamped by database server.
    payload={"version":STREAM157_VERSION,"status":replay["status"],"completed_sessions":r["sessions"],
        "cutoff":replay["cutoff"],"equity":r["equity"],"net":r["net"],"drawdown":r["drawdown"],
        "pending_count":r["pending_count"],"reviews":r["reviews"],"positions":[
          {k:x[k] for k in ("Asset","Model cash USD","Model quantity","Model buys","Closed trades",
                             "Net P&L USD","End equity USD","Ledger reconciled")} for x in r["positions"]],
        "performance":[{k:x[k] for k in ("Strategy","Net return %","Net P&L USD","Portfolio drawdown %",
                                        "End equity USD","Model buys","Closed trades","Ledger reconciled")} for x in r["summary"]]}
    return {"experiment":EXPERIMENT,"source_session":source.isoformat(),"next_session":target.isoformat(),
            "next_open_at":next_open.isoformat(),"payload":_json_value(payload)}


def capture_daily(credentials,*,save=False,store=None,now=None,fetch_calendar=None,fetch_page=None):
    at=now or datetime.now(timezone.utc);calendar_box=[]
    _,calendar_end=stream157_bounds(at)
    def calendar():
        payload=fetch_calendar() if fetch_calendar is not None else stream154_fetch_calendar(credentials,begin=STREAM157_BEGIN,end=calendar_end)
        calendar_box.extend(payload);return payload
    result=stream157_run(credentials,confirmed=True,now=at,fetch_calendar=calendar,fetch_page=fetch_page)
    row=make_snapshot(result,calendar_box,now or datetime.now(timezone.utc))
    if row is None:return {"status":"WINDOW_CLOSED","source":result["result"]["last_completed"],"written":0}
    out={"status":"DRY_RUN","source":row["source_session"],"next_session":row["next_session"],
         "pending":row["payload"]["pending_count"],"written":0}
    if save:
        if store is None:raise PaperReadError("Snapshot store not configured")
        if not journal_access(credentials) or not fill_audit_flags_off():raise PaperReadError("Shadow capture guard changed")
        if now is None and datetime.now(timezone.utc)>=datetime.fromisoformat(row["next_open_at"]):
            return {**out,"status":"WINDOW_CLOSED"}
        rows=store.append(row)
        out.update(status="CAPTURED" if rows else "ALREADY_CAPTURED",written=len(rows))
    return out


def main():
    parser=argparse.ArgumentParser(description="ETF breakout daily shadow snapshot (no orders)")
    mode=parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--dry-run",action="store_true");mode.add_argument("--save",action="store_true")
    args=parser.parse_args()
    credentials=(os.environ.get("ALPACA_PAPER_API_KEY",""),os.environ.get("ALPACA_PAPER_SECRET_KEY",""))
    try:
        store=ShadowDailyStore(os.environ.get("SUPABASE_URL",""),
            os.environ.get("STRATEGY_SHADOW_SUPABASE_KEY") or os.environ.get("SUPABASE_KEY","")) if args.save else None
        result=capture_daily(credentials,save=args.save,store=store)
        print(json.dumps(result,allow_nan=False),flush=True)
    except PaperReadError as exc:
        print("WITHHELD: "+str(exc),flush=True);raise SystemExit(1) from None
    except Exception:
        print("WITHHELD: shadow snapshot failed safely",flush=True);raise SystemExit(1) from None


if __name__=="__main__":main()
