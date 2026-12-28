"""Step 185 fixed, non-executable virtual portfolios. No broker adapter or scheduler.
The pure per-bar model is exercised locally; the database API in this release only
reads or creates an immutable genesis. No persisted state advancement is exposed.
"""
from __future__ import annotations

from datetime import datetime, timezone
from decimal import Decimal, localcontext, ROUND_FLOOR
import hashlib
import json
import re
from urllib.parse import urlsplit
from urllib.request import Request, HTTPRedirectHandler, build_opener

VERSION = "STEP185_VIRTUAL_ARENA_V1"
EXPERIMENT = "crypto-arena-v1"
ENGINE = "STEP175_CRYPTO_ENTRY_EXIT_V1"
GATE = "STEP183_CRYPTO_REGIME_FILTER_V1"
ASSETS = ("BTC/USD", "ETH/USD")
FRAMES = {"Daily": (86400,960), "4H": (14400,120)}
VARIANTS = {
    "baseline": ("Baseline · 20-bar cap",20,True,0,"Any watch"),
    "short": ("Shorter · 10-bar cap",10,True,0,"Any watch"),
    "long": ("Longer · 40-bar cap",40,True,0,"Any watch"),
    "time": ("Time-only · 20 bars",20,False,0,"Any watch"),
    "cooldown": ("5-bar exit cooldown",20,True,5,"Any watch"),
    "volume": ("Volume breakout only",20,True,0,"Volume breakout"),
}
POLICIES = {
    "unfiltered": ("Unfiltered",["Bearish","Bullish","Mixed"]),
    "bullish": ("Bullish only",["Bullish"]),
    "no-mixed": ("Exclude mixed",["Bearish","Bullish"]),
}
CAPITAL = Decimal("1000")
# Fixed original stress, the same 60 nominal bp/side in Step 184.
# This does NOT pretend a subsequent live spread equals the modeled spread.
FEE,SLIP,HALF = map(Decimal,("0.0025","0.003","0.0005"))
QTY_UNIT = Decimal("0.000000000001")
REF = re.compile(r"[a-f0-9]{64}\Z")
MAX_BYTES = 1024*1024

def digest(obj):
    return hashlib.sha256(json.dumps(obj,sort_keys=True,separators=(",",":"),ensure_ascii=True,allow_nan=False).encode()).hexdigest()

def specs():
    out=[]
    for asset in ASSETS:
        for frame in FRAMES:
            prefix=asset.split("/")[0].lower()+"-"+frame.lower()
            base={"asset":asset,"frame":frame,"capital_usd":str(CAPITAL),"fee":str(FEE),"slip":str(SLIP),"half_spread":str(HALF),
                "cost_case":"Original stress (fixed)","engine":ENGINE,"gate":GATE,"execution":"DISABLED"}
            for v,(name,cap,down,cool,entry) in VARIANTS.items():
                for p,(policy,regimes) in POLICIES.items():
                    out.append({**base,"lane_id":prefix+"-"+v+"-"+p,"kind":"EXPERIMENTAL","strategy":name,"policy":policy,
                        "cap_bars":cap,"downside_exit":down,"cooldown_bars":cool,"entry_type":entry,"allowed_regimes":list(regimes)})
            for v,name in (("passive","Buy and hold"),("cash","Cash")):
                out.append({**base,"lane_id":prefix+"-"+v,"kind":"BENCHMARK","strategy":name,"policy":"Not applicable",
                    "cap_bars":None,"downside_exit":False,"cooldown_bars":0,"entry_type":"Benchmark","allowed_regimes":[]})
    return sorted(out,key=lambda r:r["lane_id"])

def manifest():
    return {"version":VERSION,"experiment":EXPERIMENT,"scope":"BTC/ETH × Daily/4H",
        "forward_status":"GENESIS_ONLY","qualification":"No qualified strategies; all active lanes experimental",
        "cost_model":"Frozen original stress, 60 nominal bp per side; not actual fills",
        "lanes":specs(),"authority":"DISABLED"}
PLAN_DIGEST=digest(manifest())
SPEC_BY_ID={s["lane_id"]:s for s in specs()}

MONEY=("cash","qty","entry_mid","entry_basis","entry_cost","realized","closed_gross","closed_cost",
       "equity","peak","drawdown","gross","total_cost","net")
COUNTS=("bars","invested_bars","buys","sells","wins","losses","even","cap_exits","downside_exits","zero_volume_actions")
TIMES=("entered_at","last_exit","last_open")
def initial_state():
    return {**{k:("1000" if k in ("cash","equity","peak") else "0") for k in MONEY},
        **{k:0 for k in COUNTS},**{k:None for k in TIMES},"last_mark":None,"final_zero_volume":False}

def parse_stamp(x):
    if not isinstance(x,str):raise ValueError("Timestamp missing")
    d=datetime.fromisoformat(x.replace("Z","+00:00"))
    if d.tzinfo is None:raise ValueError("Unzoned timestamp")
    return d.astimezone(timezone.utc)

def start_timestamp(created,frame):
    step=FRAMES[frame][0]
    return (int(created.timestamp())//step+1)*step

def validate_snapshot(raw,account_ref):
    if not isinstance(account_ref,str) or not REF.fullmatch(account_ref):raise ValueError("Invalid arena account")
    if not isinstance(raw,dict) or set(raw)!={"code","registry","lanes"}:raise ValueError("Unexpected arena snapshot")
    if raw["code"]=="NOT_INITIALIZED":
        if raw["registry"] is not None or raw["lanes"]!=[]:raise ValueError("Unexpected uninitialized state")
        return raw
    if raw["code"]!="READY" or not isinstance(raw["registry"],dict) or not isinstance(raw["lanes"],list):raise ValueError("Arena read unavailable")
    r=raw["registry"]
    if set(r)!={"account_ref","version","experiment","plan_digest","created_at","start_daily","start_4h","authority"}:
        raise ValueError("Arena registry shape differs")
    if (r["account_ref"],r["version"],r["experiment"],r["plan_digest"],r["authority"])!=(account_ref,VERSION,EXPERIMENT,PLAN_DIGEST,"DISABLED"):
        raise ValueError("Arena registry identity differs")
    created=parse_stamp(r["created_at"])
    for frame,key in (("Daily","start_daily"),("4H","start_4h")):
        if parse_stamp(r[key]).timestamp()!=start_timestamp(created,frame):raise ValueError("Arena forward start differs")
    rows=raw["lanes"]
    if len(rows)!=len(SPEC_BY_ID):raise ValueError("Incomplete arena genesis")
    seen=set()
    for row in rows:
        if not isinstance(row,dict) or set(row)!={"lane_id","spec","revision","first_open","next_open","state"}:raise ValueError("Unexpected arena lane")
        lane=row["lane_id"]
        if lane in seen or lane not in SPEC_BY_ID or row["spec"]!=SPEC_BY_ID[lane]:raise ValueError("Arena lane identity differs")
        seen.add(lane)
        expected=start_timestamp(created,row["spec"]["frame"])
        if (type(row["revision"]) is not int or row["revision"]!=0 or parse_stamp(row["first_open"]).timestamp()!=expected
            or parse_stamp(row["next_open"]).timestamp()!=expected or row["state"]!=initial_state()):
            raise ValueError("Genesis is not exact; this version cannot read an advanced arena")
    return raw

class NoRedirect(HTTPRedirectHandler):
    def redirect_request(self,*args,**kwargs):return None

class ArenaStore:
    """Two fixed service-role RPCs. No account credentials, arbitrary RPC, or update path."""
    def __init__(self,url,key):
        u=urlsplit(str(url).strip())
        if u.scheme!="https" or not u.hostname or u.username or u.password or u.query or u.fragment or u.path not in ("","/") or not key:
            raise ValueError("Invalid server-only database configuration")
        self.base=str(url).strip().rstrip("/")+"/rest/v1/rpc/"
        self.headers={"apikey":str(key),"Content-Type":"application/json","Accept":"application/json"}
        if not str(key).startswith("sb_"):self.headers["Authorization"]="Bearer "+str(key)
    def _rpc(self,name,ref):
        if name not in ("strategy_virtual_arena_v1_read","strategy_virtual_arena_v1_initialize") or not isinstance(ref,str) or not REF.fullmatch(ref):
            raise ValueError("Invalid arena RPC scope")
        try:
            url=self.base+name
            req=Request(url,headers=self.headers,data=json.dumps({"p_account_ref":ref}).encode(),method="POST")
            with build_opener(NoRedirect()).open(req,timeout=15) as res:
                if res.geturl()!=url:raise ValueError("Unexpected arena response URL")
                body=res.read(MAX_BYTES+1)
            if len(body)>MAX_BYTES:raise ValueError("Arena response exceeds bound")
            data=json.loads(body)
            if not isinstance(data,dict):raise ValueError("Invalid arena response")
            return data
        except Exception:raise RuntimeError("Arena RPC unavailable or unconfirmed. Re-read before retrying.") from None
    def read(self,ref):
        return validate_snapshot(self._rpc("strategy_virtual_arena_v1_read",ref),ref)
    def initialize(self,ref):
        outcome=self._rpc("strategy_virtual_arena_v1_initialize",ref)
        if outcome not in ({"code":"CREATED","lanes":80},{"code":"ALREADY_INITIALIZED","lanes":80}):
            raise RuntimeError("Arena initialization not confirmed")
        readback=self.read(ref)
        if readback["code"]!="READY":raise RuntimeError("Arena independent readback not confirmed")
        return outcome["code"],readback

def advance_lane(spec,state,*,bar_open,expected_open,reference_open,reference_close,volume,source_close,decision_at,watch,regime,volume_breakout,asof):
    """Pure single-lane paper model, no persistence or network. Price references are
    completed bars, not fills. Timing inputs in UTC integer epoch seconds.
    The scheduler must verify actual bar grids and warmup causal features later."""
    if not isinstance(spec,dict) or spec.get("lane_id") not in SPEC_BY_ID or spec!=SPEC_BY_ID[spec["lane_id"]]:
        raise ValueError("Unknown fixed virtual lane")
    step,lag=FRAMES[spec["frame"]]
    if (any(type(i) is not int for i in (bar_open,expected_open,source_close,decision_at,asof))
        or bar_open!=expected_open or bar_open%step or source_close!=bar_open-step or decision_at!=source_close+lag
        or not source_close<decision_at<bar_open or asof<bar_open+step+lag):
        raise ValueError("Noncausal, incomplete or noncontiguous virtual bar")
    if (watch not in ("UPSIDE WATCH","DOWNSIDE WATCH","NO NEW SETUP","QUOTE / NO VOLUME") or regime not in ("Bullish","Bearish","Mixed")
        or type(volume_breakout) is not bool or not isinstance(state,dict) or set(state)!=set(initial_state())):
        raise ValueError("Invalid virtual decision or state")
    with localcontext() as ctx:
        ctx.prec=80
        o,c,v=map(lambda x:Decimal(str(x)),(reference_open,reference_close,volume))
        if not all(x.is_finite() for x in (o,c,v)) or min(o,c)<=0 or v<0:raise ValueError("Invalid price reference")
        m={k:Decimal(state[k]) for k in MONEY}
        if not all(x.is_finite() for x in m.values()):raise ValueError("Invalid lane money")
        s=dict(state)
        if any(type(s[k]) is not int or s[k]<0 for k in COUNTS):raise ValueError("Invalid lane counts")
        held=m["qty"]>0
        if (m["cash"]<0 or m["qty"]<0 or s["buys"]-s["sells"]!=int(held)
            or s["wins"]+s["losses"]+s["even"]!=s["sells"] or s["invested_bars"]>s["bars"]
            or (s["last_open"] is None)!=(s["bars"]==0)
            or (s["last_open"] is not None and bar_open!=s["last_open"]+step)
            or (s["entered_at"] is None)!= (not held)
            or m["equity"]-CAPITAL!=m["net"] or m["gross"]-m["total_cost"]!=m["net"]
            or m["realized"]!=m["closed_gross"]-m["closed_cost"]):
            raise ValueError("Lane prior state does not reconcile")
        if s["bars"]==0 and state!=initial_state():raise ValueError("Invalid initial virtual state")
        def liquid(mid):
            price=mid*(1-HALF)*(1-SLIP);notional=m["qty"]*price;fee=notional*FEE
            return notional-fee,m["qty"]*(mid-price)+fee
        want=held;exit_reason=None
        if spec["kind"]=="BENCHMARK":
            want=spec["strategy"]=="Buy and hold"
        elif held:
            if bar_open-s["entered_at"]>=spec["cap_bars"]*step:
                want=False;exit_reason="cap"
            elif spec["downside_exit"] and watch=="DOWNSIDE WATCH":
                want=False;exit_reason="downside"
        elif watch=="UPSIDE WATCH" and regime in spec["allowed_regimes"]:
            want=(s["last_exit"] is None or bar_open-s["last_exit"]>=spec["cooldown_bars"]*step) and (spec["entry_type"]=="Any watch" or volume_breakout)
        if held and not want:
            proceeds,cost=liquid(o);pnl=proceeds-m["entry_basis"];gross=m["qty"]*(o-m["entry_mid"])
            if pnl!=gross-m["entry_cost"]-cost:raise ValueError("Exit ledger differs")
            m["cash"]+=proceeds;m["realized"]+=pnl;m["closed_gross"]+=gross;m["closed_cost"]+=m["entry_cost"]+cost
            s["sells"]+=1;s["wins"]+=int(pnl>0);s["losses"]+=int(pnl<0);s["even"]+=int(pnl==0)
            for k in ("qty","entry_mid","entry_basis","entry_cost"):m[k]=Decimal(0)
            s["entered_at"]=None;s["last_exit"]=bar_open
            s["cap_exits"]+=int(exit_reason=="cap");s["downside_exits"]+=int(exit_reason=="downside")
            s["zero_volume_actions"]+=int(v==0)
        elif not held and want:
            price=o*(1+HALF)*(1+SLIP)
            qty=(m["cash"]/(price*(1+FEE))).quantize(QTY_UNIT,rounding=ROUND_FLOOR)
            if qty>0:
                notional=qty*price;fee=notional*FEE;basis=notional+fee
                if basis>m["cash"]:raise ValueError("Virtual capital bound exceeded")
                m["cash"]-=basis;m["qty"]=qty;m["entry_mid"]=o;m["entry_basis"]=basis;m["entry_cost"]=qty*(price-o)+fee
                s["buys"]+=1;s["entered_at"]=bar_open;s["zero_volume_actions"]+=int(v==0)
        held=m["qty"]>0
        open_net=open_gross=open_cost=Decimal(0)
        if held:
            proceeds,cost=liquid(c);open_net=proceeds-m["entry_basis"];open_gross=m["qty"]*(c-m["entry_mid"]);open_cost=m["entry_cost"]+cost
        else:proceeds=Decimal(0)
        m["equity"]=m["cash"]+proceeds;m["peak"]=max(m["peak"],m["equity"])
        m["drawdown"]=max(m["drawdown"],(m["peak"]-m["equity"])/m["peak"]*100)
        m["gross"]=m["closed_gross"]+open_gross;m["total_cost"]=m["closed_cost"]+open_cost;m["net"]=m["realized"]+open_net
        s["bars"]+=1;s["invested_bars"]+=int(held);s["last_open"]=bar_open;s["last_mark"]=str(c);s["final_zero_volume"]=bool(held and v==0)
        if (m["net"]!=m["gross"]-m["total_cost"] or m["net"]!=m["equity"]-CAPITAL
            or m["cash"]<0 or s["buys"]-s["sells"]!=int(held)):
            raise ValueError("Virtual ledger failed exact reconciliation")
        return {**s,**{k:str(x) for k,x in m.items()}}
