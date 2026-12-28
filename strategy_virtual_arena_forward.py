"""Step 186 scheduled virtual-only arena processor. Python stdlib + Step185 core.
No Alpaca order adapter, execution flag, actual inventory or live-account endpoint.
The historical signal formula is frozen; every processed target is labeled a
completed-bar model, NOT a real execution or separately pre-issued signal.
"""
from __future__ import annotations
import argparse
from datetime import datetime, timezone
from decimal import Decimal, localcontext, ROUND_HALF_EVEN
import hashlib
import json
import os
import re
import time
import uuid
from urllib.parse import urlencode, urlsplit
from urllib.request import Request,build_opener
from strategy_virtual_arena_core import (
    ASSETS, FRAMES, SPEC_BY_ID, PLAN_DIGEST, REF, NoRedirect, ArenaStore,
    CAPITAL, MONEY, COUNTS, TIMES, initial_state, parse_stamp, validate_snapshot, advance_lane, digest
)
VERSION="STEP186_VIRTUAL_FORWARD_V1"
ZERO_HEAD="0"*64
MAX_SCOPE_BARS=12
MAX_REVISION=10000
MAX_MARKET_GETS=48
MAX_SCOPE_PAGES=12
TIME_BUDGET=150
RECENT_LIMIT=24
LOOKBACK=45
WARMUP=46
PAPER_ORIGIN="https://paper-api.alpaca.markets"
MARKET_ORIGIN="https://data.alpaca.markets"
FRAME_API={"4H":"4Hour","Daily":"1Day"}
HEX=re.compile(r"[a-f0-9]{64}\Z")
STAMP=re.compile(r"\d{4}-\d{2}-\d{2}T\d{2}:\d{2}:\d{2}(?:\.0{1,9})?(?:Z|\+00:00)\Z")
DEC=re.compile(r"-?(?:[0-9]+(?:\.[0-9]*)?|\.[0-9]+)(?:[eE][+-]?[0-9]{1,3})?\Z")
WATCHES=("UPSIDE WATCH","DOWNSIDE WATCH","NO NEW SETUP","QUOTE / NO VOLUME")
REGIMES=("Bullish","Bearish","Mixed")
SCOPES=tuple((a,f) for a in ASSETS for f in FRAMES)

def stamp(t):return datetime.fromtimestamp(t,timezone.utc).isoformat().replace("+00:00","Z")
def epoch(s):return int(parse_stamp(s).timestamp())
def money(x):
    if not isinstance(x,str) or len(x)>160 or not DEC.fullmatch(x):raise ValueError("Invalid virtual decimal")
    v=Decimal(x)
    if not v.is_finite() or abs(v)>Decimal("1e18"):raise ValueError("Virtual decimal outside safety bound")
    return v

def validate_state(spec,s,revision,first_open):
    """Validate exact compact ledger independently before/after each advance."""
    if not isinstance(s,dict) or set(s)!=set(initial_state()):raise ValueError("Virtual state shape differs")
    if revision==0:
        if s!=initial_state():raise ValueError("Non-flat genesis")
        return s
    if not 0<revision<=MAX_REVISION:raise ValueError("Virtual revision capacity")
    step=FRAMES[spec["frame"]][0];last=first_open+(revision-1)*step
    with localcontext() as ctx:
        ctx.prec=80
        m={k:money(s[k]) for k in MONEY}
        if any(type(s[k]) is not int or not 0<=s[k]<=revision for k in COUNTS):raise ValueError("Virtual counts differ")
        held=m["qty"]>0
        if (s["bars"]!=revision or s["last_open"]!=last or type(s["last_open"]) is not int
            or not 0<=s["invested_bars"]<=revision or s["buys"]-s["sells"]!=int(held)
            or s["wins"]+s["losses"]+s["even"]!=s["sells"] or s["buys"]+s["sells"]>revision
            or s["zero_volume_actions"]>s["buys"]+s["sells"] or type(s["final_zero_volume"]) is not bool
            or (s["entered_at"] is None)!= (not held) or (s["last_exit"] is None)!=(s["sells"]==0)
            or m["cash"]<0 or m["qty"]<0 or m["equity"]<0 or m["peak"]<max(CAPITAL,m["equity"]) or not 0<=m["drawdown"]<=100
            or m["entry_basis"]<0 or m["entry_cost"]<0 or m["closed_cost"]<0 or m["total_cost"]<0
            or m["net"]!=m["equity"]-CAPITAL or m["gross"]-m["total_cost"]!=m["net"]
            or m["realized"]!=m["closed_gross"]-m["closed_cost"]):
            raise ValueError("Virtual portfolio reconciliation differs")
        for k in ("entered_at","last_exit"):
            if s[k] is not None and (type(s[k]) is not int or not first_open<=s[k]<=last or s[k]%step):raise ValueError("Virtual timestamp invalid")
        if held and s["last_exit"] is not None and s["entered_at"]<=s["last_exit"]:raise ValueError("Virtual entry after exit differs")
        close=money(s["last_mark"])
        if close<=0:raise ValueError("Invalid close mark")
        if held:
            from strategy_virtual_arena_core import HALF,SLIP,FEE
            if m["entry_mid"]<=0 or m["entry_basis"]<=0:raise ValueError("Invalid open lot")
            price=close*(1-HALF)*(1-SLIP);notional=m["qty"]*price;fee=notional*FEE
            proceeds=notional-fee;exit_cost=m["qty"]*(close-price)+fee
            if (m["cash"]+proceeds!=m["equity"] or m["closed_gross"]+m["qty"]*(close-m["entry_mid"])!=m["gross"]
                or m["closed_cost"]+m["entry_cost"]+exit_cost!=m["total_cost"]):raise ValueError("Virtual mark differs")
        elif any(m[k]!=0 for k in ("qty","entry_mid","entry_basis","entry_cost")) or m["cash"]!=m["equity"] or m["closed_cost"]!=m["total_cost"] or m["closed_gross"]!=m["gross"] or s["final_zero_volume"]:
            raise ValueError("Flat virtual lane differs")
        if spec["kind"]=="EXPERIMENTAL" and s["cap_exits"]+s["downside_exits"]!=s["sells"]:raise ValueError("Virtual exit attribution differs")
        if spec["strategy"]=="Cash" and (m["cash"]!=CAPITAL or m["equity"]!=CAPITAL or s["buys"] or s["sells"] or m["net"] or s["invested_bars"]):
            raise ValueError("Cash benchmark changed")
        if spec["strategy"]=="Buy and hold" and (s["buys"]>1 or s["sells"]):raise ValueError("Passive benchmark changed")
    return s

def initial_group(snapshot,asset,frame):
    rows=[r for r in snapshot["lanes"] if (r["spec"]["asset"],r["spec"]["frame"])==(asset,frame)]
    if len(rows)!=20:raise ValueError("Incomplete virtual roster")
    first=epoch(rows[0]["first_open"])
    return {"asset":asset,"frame":frame,"first_open":first,"revision":0,"next_open":first,"head":ZERO_HEAD,
        "states":{r["lane_id"]:r["state"] for r in rows},"updated_at":None}

def validate_forward(raw,ref):
    if not isinstance(raw,dict) or set(raw)!={"genesis","progress","recent"}:raise ValueError("Invalid forward snapshot")
    g=validate_snapshot(raw["genesis"],ref)
    if not isinstance(raw["progress"],list) or not isinstance(raw["recent"],list) or len(raw["progress"])>4 or len(raw["recent"])>4*RECENT_LIMIT:
        raise ValueError("Virtual snapshot scope differs")
    if g["code"]=="NOT_INITIALIZED":
        if raw["progress"] or raw["recent"]:raise ValueError("Unexpected arena history")
        return raw
    groups={k:initial_group(g,*k) for k in SCOPES};seen=set();history={k:[] for k in SCOPES}
    for p in raw["progress"]:
        if not isinstance(p,dict) or set(p)!={"asset","frame","first_open","revision","next_open","head","states","updated_at"}:raise ValueError("Virtual checkpoint shape differs")
        k=(p["asset"],p["frame"])
        if k not in groups or k in seen:raise ValueError("Unexpected virtual group")
        seen.add(k);old=groups[k];rev=p["revision"];step=FRAMES[k[1]][0]
        if (type(rev) is not int or not 1<=rev<=MAX_REVISION or type(p["first_open"]) is not int or type(p["next_open"]) is not int
            or p["first_open"]!=old["first_open"] or p["next_open"]!=p["first_open"]+rev*step or not isinstance(p["head"],str) or not HEX.fullmatch(p["head"])
            or not isinstance(p["states"],dict) or set(p["states"])!=set(old["states"])):
            raise ValueError("Virtual cursor differs")
        parse_stamp(p["updated_at"])
        for lane,s in p["states"].items():validate_state(SPEC_BY_ID[lane],s,rev,p["first_open"])
        groups[k]=p
    for row in raw["recent"]:
        if not isinstance(row,dict) or set(row)!={"asset","frame","revision","bar_open","receipt_id","payload","committed_at"}:raise ValueError("Virtual receipt shape differs")
        k=(row["asset"],row["frame"])
        if k not in groups:raise ValueError("Invalid virtual receipt group")
        p=row["payload"];rev=row["revision"];group=groups[k];step,lag=FRAMES[k[1]]
        if not isinstance(p,dict) or set(p)!={"version","asset","frame","revision","bar_open","source_close","decision_at","reference_open","reference_close","volume","watch","regime","volume_breakout","input_digest","previous_head","state_digest","marks"}:
            raise ValueError("Virtual receipt payload differs")
        if (type(rev) is not int or not 1<=rev<=group["revision"] or row["bar_open"]!=group["first_open"]+(rev-1)*step
            or (p["version"],p["asset"],p["frame"],p["revision"],p["bar_open"])!=(VERSION,*k,rev,row["bar_open"])
            or p["source_close"]!=row["bar_open"]-step or p["decision_at"]!=p["source_close"]+lag
            or row["receipt_id"]!=digest(p) or epoch(row["committed_at"])<row["bar_open"]+step+lag
            or p["watch"] not in WATCHES or p["regime"] not in REGIMES or type(p["volume_breakout"]) is not bool
            or not all(isinstance(p[x],str) and HEX.fullmatch(p[x]) for x in ("input_digest","previous_head","state_digest"))
            or min(money(p["reference_open"]),money(p["reference_close"]))<=0 or money(p["volume"])<0):
            raise ValueError("Virtual receipt evidence differs")
        marks=p["marks"]
        if not isinstance(marks,dict) or set(marks)!=set(group["states"]):raise ValueError("Virtual mark roster differs")
        for mark in marks.values():
            if not isinstance(mark,list) or len(mark)!=2 or money(mark[0])<0 or type(mark[1]) is not int or mark[1] not in (-1,0,1):raise ValueError("Virtual mark differs")
        history[k].append(row)
    for k,group in groups.items():
        rows=sorted(history[k],key=lambda r:r["revision"]);rev=group["revision"]
        if len(rows)!=min(rev,RECENT_LIMIT) or [r["revision"] for r in rows]!=list(range(rev-len(rows)+1,rev+1)):
            raise ValueError("Incomplete recent virtual receipt chain")
        if rows:
            if rows[0]["revision"]==1 and rows[0]["payload"]["previous_head"]!=ZERO_HEAD:raise ValueError("Virtual genesis head differs")
            if any(b["payload"]["previous_head"]!=a["receipt_id"] for a,b in zip(rows,rows[1:])):raise ValueError("Virtual chain link differs")
            last=rows[-1]
            if last["receipt_id"]!=group["head"] or last["payload"]["state_digest"]!=digest(group["states"]):
                raise ValueError("Virtual latest checkpoint digest differs")
            with localcontext() as ctx:
                ctx.prec=80
                if any(money(last["payload"]["marks"][lane][0])!=money(s["equity"]).quantize(Decimal(".0001"),rounding=ROUND_HALF_EVEN)
                    for lane,s in group["states"].items()):raise ValueError("Virtual latest displayed mark differs")
    return raw

def groups_from(raw):
    g=raw["genesis"]
    out={k:initial_group(g,*k) for k in SCOPES}
    out.update({(p["asset"],p["frame"]):p for p in raw["progress"]})
    return out

class ForwardStore(ArenaStore):
    """Forward RPCs only; inherited genesis initialization is never called."""
    def _forward(self,name,args):
        if name not in ("strategy_virtual_arena_forward_read","strategy_virtual_arena_forward_commit") or not REF.fullmatch(args.get("p_account_ref","")):
            raise ValueError("Invalid virtual forward RPC")
        url=self.base+name
        try:
            body=json.dumps(args,separators=(",",":"),allow_nan=False).encode()
            if len(body)>512*1024:raise ValueError("Virtual request too large")
            req=Request(url,headers=self.headers,method="POST",data=body)
            with build_opener(NoRedirect()).open(req,timeout=15) as response:
                if response.geturl()!=url:raise ValueError("Unexpected forward response URL")
                data=response.read(2*1024*1024+1)
            if len(data)>2*1024*1024:raise ValueError("Virtual snapshot too large")
            obj=json.loads(data)
            if not isinstance(obj,dict):raise ValueError("Invalid virtual response")
            return obj
        except Exception:raise RuntimeError("Virtual forward RPC unavailable or unconfirmed; reread next run.") from None
    def read(self,ref):return validate_forward(self._forward("strategy_virtual_arena_forward_read",{"p_account_ref":ref}),ref)
    def initialize(self,ref):raise ValueError("Initialize only through Step185")
    def commit(self,ref,group,payload,states):
        rid=digest(payload)
        r=self._forward("strategy_virtual_arena_forward_commit",{"p_account_ref":ref,"p_asset":group["asset"],"p_frame":group["frame"],
            "p_expected_revision":group["revision"],"p_expected_head":group["head"],"p_bar_open":payload["bar_open"],
            "p_receipt_id":rid,"p_payload":payload,"p_states":states})
        if set(r)!={"code","revision","receipt_id"} or r["code"] not in ("RECORDED","ALREADY_RECORDED","STALE","CONFLICT") or type(r["revision"]) is not int:
            raise RuntimeError("Unconfirmed virtual commit response")
        if r["code"] in ("RECORDED","ALREADY_RECORDED") and (r["revision"]!=payload["revision"] or r["receipt_id"]!=rid):raise RuntimeError("Virtual receipt identity differs")
        return r

class Market:
    """Fixed paper account GET and Alpaca public crypto historical bars GET."""
    def __init__(self,key,secret):
        if not key or not secret:raise ValueError("Missing paper credentials")
        self.headers={"APCA-API-KEY-ID":key,"APCA-API-SECRET-KEY":secret,"Accept":"application/json"}
    def _get(self,url):
        try:
            req=Request(url,headers=self.headers,method="GET")
            with build_opener(NoRedirect()).open(req,timeout=12) as resp:
                if resp.geturl()!=url:raise ValueError("Unexpected market redirect")
                raw=resp.read(4*1024*1024+1)
            if len(raw)>4*1024*1024:raise ValueError("Market response too large")
            return json.loads(raw,parse_float=Decimal)
        except Exception:raise RuntimeError("Read-only market request unavailable") from None
    def account_ref(self):
        r=self._get(PAPER_ORIGIN+"/v2/account")
        try:
            if r["currency"]!="USD" or not isinstance(r["id"],str):raise ValueError()
            u=str(uuid.UUID(r["id"]))
            if u!=r["id"].lower() or u==str(uuid.UUID(int=0)):raise ValueError()
        except Exception:raise ValueError("Stable USD paper identity unavailable") from None
        return hashlib.sha256(("alpaca-paper-account-v1:"+u).encode()).hexdigest()
    def fetch(self,asset,frame,lo,hi,token):
        step=FRAMES[frame][0]
        if asset not in ASSETS or not 0<lo<hi or lo%step or hi%step or (hi-lo)//step>WARMUP+MAX_SCOPE_BARS or (token is not None and (not isinstance(token,str) or not 0<len(token)<=2048)):
            raise ValueError("Market scope outside forward plan")
        q={"symbols":asset,"timeframe":FRAME_API[frame],"start":stamp(lo),"end":stamp(hi-1),"limit":2000,"sort":"asc"}
        if token is not None:q["page_token"]=token
        return self._get(MARKET_ORIGIN+"/v1beta3/crypto/us/bars?"+urlencode(q))

def parse_bar(r,lo,hi,step):
    if not isinstance(r,dict) or not isinstance(r.get("t"),str) or not STAMP.fullmatch(r["t"]):raise ValueError("Invalid market timestamp")
    t=epoch(r["t"])
    if not lo<=t<hi or t%step:raise ValueError("Bar outside UTC grid")
    vals=[]
    for k in ("o","h","l","c","v"):
        v=r.get(k)
        if isinstance(v,bool) or not isinstance(v,(str,int,Decimal)):raise ValueError("Invalid bar decimal")
        v=money(str(v));vals.append(v)
    o,h,l,c,v=vals
    if not 0<l<=min(o,c)<=max(o,c)<=h or v<0:raise ValueError("Invalid OHLCV")
    return (t,o,h,l,c,v)

def read_bars(market,asset,frame,lo,hi,reserve):
    step=FRAMES[frame][0];token=None;seen=set();data={};conflict=set();last=None;raw_count=0
    for _ in range(MAX_SCOPE_PAGES):
        reserve();page=market.fetch(asset,frame,lo,hi,token)
        if not isinstance(page,dict) or "bars" not in page or "next_page_token" not in page:raise ValueError("History page missing")
        bars=page["bars"] if page["bars"] is not None else {}
        if not isinstance(bars,dict) or set(bars)-{asset} or not isinstance(bars.get(asset,[]),list) or len(bars.get(asset,[]))>2000:raise ValueError("History scope differs")
        for row in bars.get(asset,[]):
            raw_count+=1
            if raw_count>(hi-lo)//step+2000:raise ValueError("History response row bound")
            b=parse_bar(row,lo,hi,step);t=b[0]
            if last is not None and t<last:raise ValueError("Unordered market grid")
            last=t
            if t in data and data[t]!=b:conflict.add(t)
            data[t]=b
        token=page["next_page_token"]
        if token is None:break
        if not isinstance(token,str) or not 0<len(token)<=2048 or token in seen:raise ValueError("Invalid market pagination")
        seen.add(token)
    if token is not None:raise ValueError("History pagination incomplete")
    if conflict:raise ValueError("Conflicting duplicate market bars")
    return data

def atr(h):return sum(max(b[2]-b[3],abs(b[2]-a[4]),abs(b[3]-a[4])) for a,b in zip(h[-15:-1],h[-14:]))/14
def frozen_features(h):
    """Exact watched features from Step 166/168/173, using only 45 completed warmup bars."""
    if len(h)!=LOOKBACK:raise ValueError("Incomplete feature history")
    with localcontext() as ctx:
        ctx.prec=28
        c=h[-1][4];prev=h[-2];prior_atr=atr(h[:-1]);s12=sum(x[4] for x in h[-12:])/12;p12=sum(x[4] for x in h[-13:-1])/12
        s30=sum(x[4] for x in h[-30:])/30;p30=sum(x[4] for x in h[-36:-6])/30;prev10=h[-11:-1]
        def width(b):return (max(x[2] for x in b)-min(x[3] for x in b))/b[-1][4]
        baseline=sorted(width(h[-i-11:-i-1]) for i in (10,20,30))[1]
        compress=baseline>0 and width(prev10)<=baseline*Decimal(".75") and c>max(x[2] for x in prev10) and c>s30
        prior20=h[-21:-1];mean_v=sum(x[5] for x in prior20)/20
        volume=mean_v>0 and h[-1][5]>0 and h[-1][5]>=mean_v*Decimal("1.5") and c>max(x[2] for x in prior20) and c>s30
        oversold=prior_atr>0 and prev[4]<=p12-2*prior_atr and c>prev[2] and c<s12 and s30>p30
        pullback=s12>s30 and h[-2][4]<=p12 and c>s12
        hi=max(b[2] for b in prior20);lo=min(b[3] for b in prev10)
        regime="Bullish" if c>s30 and s12>s30 and s30>p30 else "Bearish" if c<s30 and s12<s30 and s30<p30 else "Mixed"
        watch="DOWNSIDE WATCH" if c<lo else "UPSIDE WATCH" if (c>hi or volume or compress or oversold or pullback) and h[-1][5]>0 else "QUOTE / NO VOLUME" if h[-1][5]==0 else "NO NEW SETUP"
        return watch,regime,volume

def prepare(group,data,asof):
    asset,frame=group["asset"],group["frame"];step,lag=FRAMES[frame];t=group["next_open"];rev=group["revision"]
    if rev>=MAX_REVISION or asof<t+step+lag:raise ValueError("No eligible virtual bar")
    exact=[data[u] for u in range(t-WARMUP*step,t+step,step)] # includes the latest pre-open bar, not used for signal
    watch,regime,vol=frozen_features(exact[:LOOKBACK]);b=exact[-1];o,c,v=b[1],b[4],b[5]
    states={};marks={}
    for lane,s in group["states"].items():
        spec=SPEC_BY_ID[lane];validate_state(spec,s,rev,group["first_open"])
        z=advance_lane(spec,s,bar_open=t,expected_open=t,reference_open=o,reference_close=c,volume=v,
            source_close=t-step,decision_at=t-step+lag,watch=watch,regime=regime,volume_breakout=vol,asof=asof)
        validate_state(spec,z,rev+1,group["first_open"]);states[lane]=z
        with localcontext() as ctx:
            ctx.prec=80;marks[lane]=[str(money(z["equity"]).quantize(Decimal(".0001"),rounding=ROUND_HALF_EVEN)),(z["buys"]-s["buys"])-(z["sells"]-s["sells"])]
    p={"version":VERSION,"asset":asset,"frame":frame,"revision":rev+1,"bar_open":t,"source_close":t-step,"decision_at":t-step+lag,
        "reference_open":str(o),"reference_close":str(c),"volume":str(v),"watch":watch,"regime":regime,"volume_breakout":vol,
        "input_digest":digest([[v if isinstance(v,int) else str(v) for v in row] for row in exact]),
        "previous_head":group["head"],"state_digest":digest(states),"marks":marks}
    next_group={**group,"revision":rev+1,"next_open":t+step,"head":digest(p),"states":states}
    return p,states,next_group

def run(store,market,*,mode,now=None,monotonic=time.monotonic):
    if mode not in ("dry_run","save"):raise ValueError("Invalid worker mode")
    asof=int((now or datetime.now(timezone.utc)).timestamp());t0=monotonic()
    ref=market.account_ref();raw=store.read(ref)
    if market.account_ref()!=ref:raise ValueError("Paper account changed")
    if raw["genesis"]["code"]!="READY":raise ValueError("Initialize Step185 first")
    groups=groups_from(raw);gets=0;report=[];recorded=[]
    def reserve():
        nonlocal gets
        if monotonic()-t0>=TIME_BUDGET or gets>=MAX_MARKET_GETS:raise RuntimeError("Bounded market budget reached")
        gets+=1
    for k in SCOPES:
        group=groups[k];step,lag=FRAMES[k[1]];count=min(MAX_SCOPE_BARS,max(0,(asof-lag-group["next_open"])//step),MAX_REVISION-group["revision"])
        n=0;reason="Awaiting completed bar" if count==0 else "Processed"
        if count:
            try:
                lo=group["next_open"]-WARMUP*step;hi=group["next_open"]+count*step
                data=read_bars(market,*k,lo,hi,reserve)
                for _ in range(count):
                    if monotonic()-t0>=TIME_BUDGET:raise RuntimeError("Bounded processing budget reached")
                    p,states,next_group=prepare(group,data,asof)
                    if mode=="save":
                        out=store.commit(ref,group,p,states)
                        if out["code"] not in ("RECORDED","ALREADY_RECORDED"):raise RuntimeError("Cursor changed; reread next run")
                        recorded.append((k,p["revision"],digest(p)))
                    n+=1;group=next_group
            except KeyError:reason="Incomplete exact history; no skipped bar"
            except Exception as exc:reason="Scope withheld or commit unconfirmed; reread next run"
        report.append({"asset":k[0],"frame":k[1],"processed":n,"next_open":stamp(group["next_open"]),"reason":reason,"planned":count})
    if mode=="save" and recorded:
        check=store.read(ref);found={(r["asset"],r["frame"],r["revision"],r["receipt_id"]) for r in check["recent"]}
        if not all((*k,rev,rid) in found for k,rev,rid in recorded):raise RuntimeError("Independent virtual receipt readback unconfirmed")
    if market.account_ref()!=ref:raise ValueError("Paper account changed")
    return {"mode":mode,"market_gets":gets,"independently_verified_receipts":len(recorded),"scope_results":report,"execution":"DISABLED",
        "incomplete":any(x["processed"]!=x["planned"] for x in report)}

def main():
    p=argparse.ArgumentParser(description="Bounded virtual-only strategy arena processor");p.add_argument("--mode",choices=("dry_run","save"),required=True);args=p.parse_args()
    if args.mode=="save" and os.environ.get("STRATEGY_VIRTUAL_ARENA_CAPTURE")!="1":raise SystemExit("Virtual capture disabled; no write.")
    if any(os.environ.get(k)!="OFF" for k in ("ALPACA_PAPER_MANUAL_EXECUTION","ALPACA_PAPER_SUPERVISED_EXECUTION")):raise SystemExit("Legacy execution flags must be OFF.")
    try:
        db=ForwardStore(os.environ.get("SUPABASE_URL",""),os.environ.get("STRATEGY_SHADOW_SUPABASE_KEY") or os.environ.get("SUPABASE_KEY",""))
        market=Market(os.environ.get("ALPACA_PAPER_API_KEY",""),os.environ.get("ALPACA_PAPER_SECRET_KEY",""))
        result=run(db,market,mode=args.mode)
        print(json.dumps(result,indent=2,allow_nan=False))
        return int(result["incomplete"])
    except Exception:
        print("Virtual arena run unavailable or unconfirmed. No real orders possible; inspect read-only status before retry.")
        return 1

if __name__=="__main__":raise SystemExit(main())
