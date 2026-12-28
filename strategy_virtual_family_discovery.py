"""Step190 frozen multi-family historical research, no broker execution.
One persistent research batch. New decision rules use the frozen Step185
ledger, not the Step166 composite watch. Longer historical context is not
independent prospective validation. Python standard library only.
"""
from __future__ import annotations
import argparse
from collections import Counter
from datetime import datetime, timezone, timedelta
from decimal import Decimal, localcontext
import json
import os
import secrets
import time
from urllib.parse import urlencode
from urllib.request import Request, build_opener
import strategy_virtual_arena_core as a
import strategy_virtual_arena_forward as f
import strategy_virtual_arena_challengers as h

D=Decimal
VERSION="STEP190_FAMILY_DISCOVERY_V1"
MAX_GETS=96
TIME_BUDGET=180
LEASE_SECONDS=600
MAX_RECEIPT_BYTES=256*1024
CAPTURE_FLAG="STRATEGY_VIRTUAL_RESEARCH_CAPTURE"
DAYS={"Daily":120,"4H":42}
DISCOVERY=(2024,2026)
COMPARISON=(2023,2025)
MIN_CLOSED=5
MAX_DD=D("25")
FAMILIES={
    "RSI_REVERSAL":{"name":"RSI mean reversion","idea":"Enter when simple RSI14 crosses up through 30; exit at RSI >=55.","hypothesis":"Oversold recovery, not composite upside watch."},
    "ABS_MOMENTUM":{"name":"Absolute momentum","idea":"Enter if close / close 20 bars ago - 1 >3%; exit at <=0%.","hypothesis":"Persistent directional return, not moving-average watch."},
    "VOLATILITY_BUDGET":{"name":"Volatility-conditioned exposure","idea":"Enter if 20-bar return >0 and mean absolute 5-bar returns <= 75% of mean absolute previous 20-bar returns; exit if return <=0 or short volatility > 125% of prior volatility.","hypothesis":"Control volatility exposure without a breakout requirement."},
    "SIGNED_VOLUME_FLOW":{"name":"Signed volume flow","idea":"Enter when 20-bar signed volume / total volume >0.20 with positive 20-bar return; exit when flow <=0 or return <=0.","hypothesis":"Volume accumulation rather than high-volume price breakout."},
    "EFFICIENCY_TREND":{"name":"Directional efficiency","idea":"Enter if 20-bar close change is positive and net change / sum of absolute close changes >=0.35; exit if change <=0 or efficiency <0.20.","hypothesis":"Reward directional paths, avoid noisy back-and-forth movement."},
    "RELATIVE_ROTATION":{"name":"BTC / ETH relative strength","idea":"Enter when own 20-bar return >0 and exceeds the other asset's by >2 percentage points; exit if own return <=0 or relative advantage <=0.","hypothesis":"Cross-asset information, independent capital per lane; no pooled rotation portfolio."},
}
POLICY={
    "version":VERSION,"arena_plan_digest":a.PLAN_DIGEST,"families":FAMILIES,
    "scope":[list(k) for k in f.SCOPES],"window_end":"May 31 00:00 UTC (exclusive), fixed 2023–2026",
    "window_days":DAYS,"discovery_years":list(DISCOVERY),"comparison_years":list(COMPARISON),
    "warmup":f.WARMUP,"decision":"45 known closed bars, last closes one full bar before target open; no target or immediately previous bar input",
    "shell":"Exact Step185 long-unfiltered ledger, 40-bar cap, all-in long/flat, USD1000 each window, original stress 60 nominal bp/side",
    "screen":"Full 16 windows; each of four in scope: entry, clean volume, positive gross/net, strict beat cash/buy-and-hold/original baseline; >=5 closed trades in each two-window cohort, <=25% drawdown, distinct full action path vs original lanes and earlier new family in declared order",
    "minimum_closed_each_cohort":MIN_CLOSED,"max_drawdown_pct":str(MAX_DD),
    "history_get_limit":MAX_GETS,"time_budget_seconds":TIME_BUDGET,"max_batches":1,"lease_seconds":LEASE_SECONDS,
    "no_llm_calls":True,"historical_not_prospective":True,"authority":"DISABLED",
}
POLICY_ID=a.digest(POLICY)

def windows():
    rows=[]
    for cohort,years in (("discovery",DISCOVERY),("comparison",COMPARISON)):
        for frame in a.FRAMES:
            step,_=a.FRAMES[frame]
            for year in years:
                hi=int(datetime(year,5,31,tzinfo=timezone.utc).timestamp());start=hi-DAYS[frame]*86400
                for asset in a.ASSETS:
                    rows.append({"asset":asset,"frame":frame,"year":year,"cohort":cohort,"lo":start-f.WARMUP*step,"start":start,"hi":hi})
    return rows

def roster():
    out=[]
    for asset,frame in f.SCOPES:
        for family in FAMILIES:
            c={"asset":asset,"frame":frame,"family":family,"policy_id":POLICY_ID}
            out.append({**c,"candidate_id":a.digest(c)})
    return out
WINDOWS=windows()
ROSTER=roster()
PLAN={"policy_id":POLICY_ID,"windows":WINDOWS,"candidates":ROSTER}
PLAN_ID=a.digest(PLAN)
ALLOW={(w["asset"],w["frame"],w["lo"],w["hi"]) for w in WINDOWS}

class DiscoveryMarket(h.HistoryMarket):
    def fetch(self,asset,frame,lo,hi,token):
        if (asset,frame,lo,hi) not in ALLOW or (token is not None and (not isinstance(token,str) or not 0<len(token)<=2048)):
            raise ValueError("History outside frozen Step190 windows")
        q={"symbols":asset,"timeframe":f.FRAME_API[frame],"start":f.stamp(lo),"end":f.stamp(hi-1),"limit":2000,"sort":"asc"}
        if token is not None:q["page_token"]=token
        return self._get(f.MARKET_ORIGIN+"/v1beta3/crypto/us/bars?"+urlencode(q))

def _rsi(cs):
    changes=[b-x for x,b in zip(cs[-15:-1],cs[-14:])]
    gains=sum(max(D(0),x) for x in changes);losses=sum(max(D(0),-x) for x in changes)
    return D(50) if gains==losses==0 else D(100)*gains/(gains+losses)

def features(history,other):
    """Return (entry,exit) for each fixed family from identical lagged tapes."""
    if len(history)!=f.LOOKBACK or len(other)!=f.LOOKBACK or [b[0] for b in history]!=[b[0] for b in other]:
        raise ValueError("Incomplete paired causal history")
    with localcontext() as ctx:
        ctx.prec=40
        cs=[b[4] for b in history];os_=[b[4] for b in other]
        ret=cs[-1]/cs[-21]-1;peer=os_[-1]/os_[-21]-1;advantage=ret-peer
        rsi=_rsi(cs);prior_rsi=_rsi(cs[:-1])
        abs_ret=[abs(y/x-1) for x,y in zip(cs[-26:-1],cs[-25:])]
        short=sum(abs_ret[-5:])/5;old=sum(abs_ret[:-5])/20
        flow_pairs=list(zip(history[-21:-1],history[-20:]))
        total=sum(b[5] for _,b in flow_pairs)
        flow=(sum(b[5]*(1 if b[4]>x[4] else -1 if b[4]<x[4] else 0) for x,b in flow_pairs)/total) if total else D(0)
        net=cs[-1]-cs[-21];path=sum(abs(y-x) for x,y in zip(cs[-21:-1],cs[-20:]));er=net/path if path else D(0)
        signals={
            "RSI_REVERSAL":(prior_rsi<=30<rsi,rsi>=55),
            "ABS_MOMENTUM":(ret>D(".03"),ret<=0),
            "VOLATILITY_BUDGET":(ret>0 and old>0 and short<=old*D(".75"),ret<=0 or old==0 or short>old*D("1.25")),
            "SIGNED_VOLUME_FLOW":(flow>D(".20") and ret>0,flow<=0 or ret<=0),
            "EFFICIENCY_TREND":(er>=D(".35") and net>0,net<=0 or er<D(".20")),
            "RELATIVE_ROTATION":(ret>0 and advantage>D(".02"),ret<=0 or advantage<=0),
        }
        return {k:(bool(en and not ex and history[-1][5]>0),bool(ex)) for k,(en,ex) in signals.items()}

def decision_tape(w,data,other,guard):
    step,_=a.FRAMES[w["frame"]];grid=list(range(w["lo"],w["hi"],step))
    if sorted(data)!=grid or sorted(other)!=grid:raise ValueError("Missing exact paired market grid")
    result=[]
    for i,t in enumerate(range(w["start"],w["hi"],step)):
        if i%32==0:guard()
        ts=range(t-f.WARMUP*step,t-step,step)
        result.append((t,features([data[j] for j in ts],[other[j] for j in ts])))
    return result

def replay(w,data,tape,family,guard):
    if family not in FAMILIES:raise ValueError("Unknown family")
    shell=a.SPEC_BY_ID[h.prefix(w["asset"],w["frame"])+"-long-unfiltered"]
    step,lag=a.FRAMES[w["frame"]];state=a.initial_state();actions=[]
    if len(tape)!=(w["hi"]-w["start"])//step:raise ValueError("Decision grid differs")
    for i,(t,signals) in enumerate(tape):
        if i%32==0:guard()
        if t!=w["start"]+i*step:raise ValueError("Decision timestamp differs")
        en,ex=signals[family];held=f.money(state["qty"])>0
        watch="DOWNSIDE WATCH" if held and ex else "UPSIDE WATCH" if not held and en else "NO NEW SETUP"
        before=state;bar=data[t]
        state=a.advance_lane(shell,state,bar_open=t,expected_open=t,reference_open=bar[1],reference_close=bar[4],
            volume=bar[5],source_close=t-step,decision_at=t-step+lag,watch=watch,regime="Mixed",volume_breakout=False,asof=w["hi"]+lag)
        actions.append((state["buys"]-before["buys"])-(state["sells"]-before["sells"]))
    f.validate_state(shell,state,len(tape),w["start"])
    return {"net":state["net"],"gross":state["gross"],"cost":state["total_cost"],"drawdown":state["drawdown"],
        "buys":state["buys"],"closed":state["sells"],"wins":state["wins"],
        "dirty":bool(state["zero_volume_actions"] or state["final_zero_volume"]),"action_digest":a.digest(actions)}

def _digest_data(data):
    return a.digest([[v if isinstance(v,int) else str(v) for v in data[t]] for t in sorted(data)])

def _window(w,data,peer,guard):
    tape=decision_tape(w,data,peer,guard)
    old=h.decisions(w,data,guard);prefix=h.prefix(w["asset"],w["frame"])
    originals={lane:h.replay(w,data,old,lane,None,guard) for lane in h.scope_ids(w["asset"],w["frame"])}
    controls={k:originals[prefix+"-"+k] for k in ("baseline-unfiltered","passive","cash")}
    trials={c["candidate_id"]:replay(w,data,tape,c["family"],guard) for c in ROSTER if (c["asset"],c["frame"])==(w["asset"],w["frame"])}
    guard()
    return {"history_digest":_digest_data(data),"peer_history_digest":_digest_data(peer),"controls":controls,
        "original_paths":{lane:r["action_digest"] for lane,r in originals.items()},"trials":trials}

def _hex(x):return isinstance(x,str) and bool(f.HEX.fullmatch(x))
def _scope(c,w):return (c["asset"],c["frame"])==(w["asset"],w["frame"])
def _pct(x):return h.shown(h.pct(f.money(x)))

def summarize(rows):
    complete=all(w["complete"] for w in rows)
    out=[]
    for c in ROSTER:
        matched=[w for w in rows if w["complete"] and _scope(c,w)]
        result={**c,"verified_windows":len(matched),"status":"WITHHELD_INCOMPLETE","failed_checks":["WITHHELD_INCOMPLETE"],
                "mean_net_pct":None,"mean_vs_passive_pp":None,"mean_vs_baseline_pp":None,"worst_drawdown_pct":None,
                "closed_trades":None,"benchmark_wins":None,"baseline_wins":None,"equivalent_to":None}
        if len(matched)!=4:
            out.append(result);continue
        cid=c["candidate_id"];tr=[w["trials"][cid] for w in matched]
        controls=[w["controls"] for w in matched]
        sig=[x["action_digest"] for x in tr]
        equiv=next((lane for lane in sorted(matched[0]["original_paths"]) if all(w["original_paths"][lane]==x for w,x in zip(matched,sig))),None)
        if equiv is None:
            equiv=next((z["candidate_id"] for z in out if _scope(c,z) and all(w["trials"][z["candidate_id"]]["action_digest"]==x for w,x in zip(matched,sig))),None)
        with localcontext() as ctx:
            ctx.prec=80
            pn=[f.money(x["net"]) for x in tr];pas=[f.money(x["passive"]["net"]) for x in controls];base=[f.money(x["baseline-unfiltered"]["net"]) for x in controls]
            dd=max(f.money(x["drawdown"]) for x in tr)
            closed={co:sum(x["closed"] for w,x in zip(matched,tr) if w["cohort"]==co) for co in ("discovery","comparison")}
            bw=sum(x>y and x>0 for x,y in zip(pn,pas));basew=sum(x>y for x,y in zip(pn,base))
            checks=[("EQUIVALENT_PATH",equiv is not None),("NO_ENTRY",any(x["buys"]==0 for x in tr)),
                    ("DATA_QUALITY",any(x["dirty"] for x in tr) or any(z["dirty"] for w in controls for z in w.values())),
                    ("NONPOSITIVE_GROSS",any(f.money(x["gross"])<=0 for x in tr)),("NONPOSITIVE_NET",any(x<=0 for x in pn)),
                    ("LOW_ACTIVITY",min(closed.values())<MIN_CLOSED),("BASELINE_NOT_BEATEN",basew!=4),
                    ("BENCHMARK_LAG",bw!=4),("DRAWDOWN",dd>MAX_DD)]
            failed=[code for code,bad in checks if bad]
            result.update(status=(failed[0] if failed else "HISTORICAL_SCREEN_MET") if complete else "WITHHELD_INCOMPLETE",
                failed_checks=failed if complete else ["WITHHELD_INCOMPLETE",*failed],
                mean_net_pct=h.shown(h.pct(sum(pn)/4)),mean_vs_passive_pp=h.shown(h.pct(sum(x-y for x,y in zip(pn,pas))/4)),
                mean_vs_baseline_pp=h.shown(h.pct(sum(x-y for x,y in zip(pn,base))/4)),worst_drawdown_pct=h.shown(dd),
                closed_trades=closed,benchmark_wins=bw,baseline_wins=basew,equivalent_to=equiv)
        out.append(result)
    return out

def research(market,run_id,*,clock=None,monotonic=time.monotonic):
    clock=clock or (lambda:datetime.now(timezone.utc))
    if not _hex(run_id):raise ValueError("Invalid research reservation")
    start=clock();t0=monotonic();gets=0
    def guard():
        if monotonic()-t0>=TIME_BUDGET:raise RuntimeError("Research time budget reached")
    def reserve():
        nonlocal gets
        guard()
        if gets>=MAX_GETS:raise RuntimeError("Research GET budget reached")
        gets+=1
    rows=[]
    # Entire manifest is fixed before any market call. Both assets must match
    # the exact grid; no partial pair is scored.
    for i in range(0,len(WINDOWS),2):
        pair=WINDOWS[i:i+2];bars=[];pair_rows=[]
        for w in pair:
            before=gets;data=None
            try:
                step,lag=a.FRAMES[w["frame"]]
                if clock().timestamp()<w["hi"]+lag:raise ValueError("Window not yet complete")
                data=f.read_bars(market,w["asset"],w["frame"],w["lo"],w["hi"],reserve)
                if sorted(data)!=list(range(w["lo"],w["hi"],step)):raise ValueError("Incomplete exact grid")
            except Exception:data=None
            bars.append(data)
            pair_rows.append({**w,"complete":False,"bar_gets":gets-before,"issue":"Paired history/replay withheld","history_digest":None,"peer_history_digest":None,"controls":{},"original_paths":{},"trials":{}})
        if all(x is not None for x in bars):
            try:
                paired=[_window(w,bars[j],bars[1-j],guard) for j,w in enumerate(pair)]
                for row,record in zip(pair_rows,paired):row.update(complete=True,issue=None,**record)
            except Exception:pass
        rows.extend(pair_rows)
    results=summarize(rows);verified=sum(w["complete"] for w in rows)
    status="COMPLETE" if verified==16 else "PARTIAL" if verified else "WITHHELD"
    screen=sum(c["status"]=="HISTORICAL_SCREEN_MET" for c in results)
    r={"version":VERSION,"policy_id":POLICY_ID,"plan_id":PLAN_ID,"run_id":run_id,"started_at":start.isoformat(),
       "finished_at":clock().isoformat(),"status":status,"verified_windows":verified,"planned_windows":16,
       "generated":len(ROSTER),"bar_gets":gets,"coverage":rows,"candidates":results,"historical_screen_met":screen,
       "paper_qualified":0,"portfolio_registrations":0,"execution":"DISABLED","llm_calls":0,
       "next_action":"REVIEW_HISTORICAL_SCREEN_ONLY" if screen else "CLOSE_BATCH_NO_SCREEN_PASS" if status=="COMPLETE" else "REVIEW_INCOMPLETE_COVERAGE"}
    return {"report":r,"report_digest":a.digest(r)}

def _metric(z,n):
    if not isinstance(z,dict) or set(z)!={"net","gross","cost","drawdown","buys","closed","wins","dirty","action_digest"}:
        raise ValueError("Metric fields differ")
    with localcontext() as ctx:
        ctx.prec=80
        net,gross,cost,dd=(f.money(z[k]) for k in ("net","gross","cost","drawdown"))
        if (gross-cost!=net or net< -a.CAPITAL or cost<0 or not 0<=dd<=100 or
            any(type(z[k]) is not int or not 0<=z[k]<=n for k in ("buys","closed","wins")) or
            z["buys"]-z["closed"] not in (0,1) or z["buys"]+z["closed"]>n or z["wins"]>z["closed"] or
            type(z["dirty"]) is not bool or not _hex(z["action_digest"])):
            raise ValueError("Metric reconciliation differs")

def validate_receipt(obj):
    if not isinstance(obj,dict) or set(obj)!={"report","report_digest"} or not isinstance(obj["report"],dict):raise ValueError("Receipt envelope differs")
    r=obj["report"]
    fields={"version","policy_id","plan_id","run_id","started_at","finished_at","status","verified_windows","planned_windows","generated","bar_gets","coverage","candidates","historical_screen_met","paper_qualified","portfolio_registrations","execution","llm_calls","next_action"}
    if set(r)!=fields or obj["report_digest"]!=a.digest(r) or (r["version"],r["policy_id"],r["plan_id"])!=(VERSION,POLICY_ID,PLAN_ID) or not _hex(r["run_id"]):
        raise ValueError("Receipt identity differs")
    if a.parse_stamp(r["finished_at"])<a.parse_stamp(r["started_at"]):raise ValueError("Receipt clock differs")
    if (r["planned_windows"],r["generated"],r["paper_qualified"],r["portfolio_registrations"],r["execution"],r["llm_calls"])!=(16,24,0,0,"DISABLED",0):
        raise ValueError("Receipt authority differs")
    if not isinstance(r["coverage"],list) or len(r["coverage"])!=16:raise ValueError("Coverage roster differs")
    total=0;verified=0
    for w,row in zip(WINDOWS,r["coverage"]):
        if not isinstance(row,dict) or set(row)!=set(w)|{"complete","bar_gets","issue","history_digest","peer_history_digest","controls","original_paths","trials"} or any(row[k]!=v for k,v in w.items()):
            raise ValueError("Coverage identity differs")
        if type(row["complete"]) is not bool or type(row["bar_gets"]) is not int or not 0<=row["bar_gets"]<=f.MAX_SCOPE_PAGES:raise ValueError("Coverage bounds differ")
        total+=row["bar_gets"]
        if not row["complete"]:
            if row["issue"]!="Paired history/replay withheld" or any(row[k] is not None for k in ("history_digest","peer_history_digest")) or any(row[k]!={} for k in ("controls","original_paths","trials")):raise ValueError("Withheld window includes evidence")
            continue
        verified+=1
        if row["issue"] is not None or not _hex(row["history_digest"]) or not _hex(row["peer_history_digest"]):raise ValueError("Verified window digest differs")
        if set(row["controls"])!={"baseline-unfiltered","passive","cash"} or set(row["original_paths"])!=set(h.scope_ids(w["asset"],w["frame"])) or not all(_hex(v) for v in row["original_paths"].values()) or set(row["trials"])!={c["candidate_id"] for c in ROSTER if _scope(c,w)}:
            raise ValueError("Window trial/control roster differs")
        n=(w["hi"]-w["start"])//a.FRAMES[w["frame"]][0]
        for z in [*row["controls"].values(),*row["trials"].values()]:_metric(z,n)
        for k,z in row["controls"].items():
            if row["original_paths"][h.prefix(w["asset"],w["frame"])+"-"+k]!=z["action_digest"]:raise ValueError("Control action identity differs")
        cash=row["controls"]["cash"]
        if any(f.money(cash[k]) for k in ("net","gross","cost","drawdown")) or any(cash[k] for k in ("buys","closed","wins","dirty")):raise ValueError("Cash benchmark differs")
    for x,y in zip(r["coverage"][::2],r["coverage"][1::2]):
        if x["complete"]!=y["complete"] or x["history_digest"]!=y["peer_history_digest"] or y["history_digest"]!=x["peer_history_digest"]:raise ValueError("Paired history identity differs")
    status="COMPLETE" if verified==16 else "PARTIAL" if verified else "WITHHELD"
    results=summarize(r["coverage"]);screen=sum(z["status"]=="HISTORICAL_SCREEN_MET" for z in results)
    action="REVIEW_HISTORICAL_SCREEN_ONLY" if screen else "CLOSE_BATCH_NO_SCREEN_PASS" if status=="COMPLETE" else "REVIEW_INCOMPLETE_COVERAGE"
    if not 0<=total<=MAX_GETS or (r["status"],r["verified_windows"],r["bar_gets"],r["candidates"],r["historical_screen_met"],r["next_action"])!=(status,verified,total,results,screen,action):
        raise ValueError("Receipt results differ")
    return r

def _pairs(items):
    out={}
    for k,v in items:
        if k in out:raise ValueError("Duplicate JSON field")
        out[k]=v
    return out

def read_receipt(text):
    if not isinstance(text,str) or not 0<len(text.encode())<=MAX_RECEIPT_BYTES:raise ValueError("Receipt size differs")
    obj=json.loads(text,object_pairs_hook=_pairs,parse_constant=lambda x:(_ for _ in ()).throw(ValueError("Nonfinite JSON")))
    return obj,validate_receipt(obj)

def canonical(obj):
    validate_receipt(obj)
    txt=json.dumps(obj,sort_keys=True,separators=(",",":"),ensure_ascii=True,allow_nan=False)
    read_receipt(txt);return txt

ROW_FIELDS={"run_id","status","claimed_at","finished_at","receipt_text","receipt_digest","reason"}
def validate_memory(raw,ref):
    if not _hex(ref) or not isinstance(raw,dict) or set(raw)!={"registered","policy_id","plan_id","server_at","row"}:
        raise ValueError("Discovery memory identity differs")
    if (raw["policy_id"],raw["plan_id"])!=(POLICY_ID,PLAN_ID) or type(raw["registered"]) is not bool:raise ValueError("Discovery policy differs")
    server=a.parse_stamp(raw["server_at"]);row=raw["row"]
    if row is None:return raw
    if not raw["registered"] or not isinstance(row,dict) or set(row)!=ROW_FIELDS or not _hex(row["run_id"]):raise ValueError("Discovery reservation differs")
    claimed=a.parse_stamp(row["claimed_at"])
    if claimed>server:raise ValueError("Discovery claim clock differs")
    status=row["status"]
    if status=="RESERVED":
        if any(row[k] is not None for k in ("finished_at","receipt_text","receipt_digest","reason")):raise ValueError("Reservation contains result")
    else:
        done=a.parse_stamp(row["finished_at"])
        if not claimed<=done<=min(server,claimed+timedelta(seconds=LEASE_SECONDS)):raise ValueError("Discovery finish clock differs")
        if status=="FAILED":
            if row["reason"]!="RESEARCH_FAILED_OR_UNVERIFIED" or row["receipt_text"] is not None or row["receipt_digest"] is not None:raise ValueError("Failure record differs")
        elif status in ("COMPLETE","PARTIAL","WITHHELD"):
            obj,r=read_receipt(row["receipt_text"])
            if (r["run_id"],r["status"],r["next_action"],obj["report_digest"])!=(row["run_id"],status,row["reason"],row["receipt_digest"]):
                raise ValueError("Discovery receipt/reservation differs")
        else:raise ValueError("Unknown discovery status")
    return raw

class DiscoveryStore(a.ArenaStore):
    """Only discovery RPCs; no arena, broker or arbitrary RPC access."""
    NAMES=("strategy_virtual_family_discovery_read","strategy_virtual_family_discovery_claim","strategy_virtual_family_discovery_finish")
    def _rpc(self,*args,**kwargs):raise ValueError("Genesis RPC forbidden")
    def initialize(self,*args,**kwargs):raise ValueError("Discovery cannot register portfolios")
    def _memory(self,name,args):
        if name not in self.NAMES or not _hex(args.get("p_account_ref")):raise ValueError("Discovery RPC forbidden")
        try:
            body=json.dumps(args,separators=(",",":"),ensure_ascii=True,allow_nan=False).encode()
            if len(body)>512*1024:raise ValueError("Discovery request too large")
            url=self.base+name
            req=Request(url,data=body,headers=self.headers,method="POST")
            with build_opener(a.NoRedirect()).open(req,timeout=15) as res:
                if res.geturl()!=url:raise ValueError("Discovery redirect refused")
                data=res.read(1024*1024+1)
            if len(data)>1024*1024:raise ValueError("Discovery response exceeds bound")
            obj=json.loads(data)
            if not isinstance(obj,dict):raise ValueError("Discovery response differs")
            return obj
        except Exception:raise RuntimeError("Discovery memory unavailable or unconfirmed; reread before retrying.") from None
    def read(self,ref):return validate_memory(self._memory(self.NAMES[0],{"p_account_ref":ref}),ref)
    def claim(self,ref,run_id):
        if not _hex(run_id):raise ValueError("Invalid discovery reservation")
        r=self._memory(self.NAMES[1],{"p_account_ref":ref,"p_run_id":run_id,"p_plan_id":PLAN_ID})
        if r not in ({"code":"CLAIMED"},{"code":"ALREADY_RESERVED"},{"code":"NOT_REGISTERED"}):raise RuntimeError("Claim unavailable")
        if r["code"]=="CLAIMED":
            row=self.read(ref)["row"]
            if row is None or (row["run_id"],row["status"])!=(run_id,"RESERVED"):raise RuntimeError("Claim readback differs")
        return r["code"]
    def finish(self,ref,run_id,receipt=None):
        if not _hex(run_id):raise ValueError("Invalid discovery reservation")
        if receipt is None:status,txt,reason="FAILED",None,"RESEARCH_FAILED_OR_UNVERIFIED"
        else:
            r=validate_receipt(receipt)
            if r["run_id"]!=run_id:raise ValueError("Result reservation differs")
            status,txt,reason=r["status"],canonical(receipt),r["next_action"]
        result=self._memory(self.NAMES[2],{"p_account_ref":ref,"p_run_id":run_id,"p_status":status,"p_receipt_text":txt,"p_reason":reason})
        if result not in ({"code":"FINISHED"},{"code":"ALREADY_FINISHED"}):raise RuntimeError("Finish unconfirmed; reread memory")
        raw=self.read(ref);row=raw["row"]
        if row is None or (row["run_id"],row["status"],row["receipt_text"],row["reason"])!=(run_id,status,txt,reason):raise RuntimeError("Independent result readback differs")
        return raw

def preview(raw):
    row=raw["row"];status="READY" if raw["registered"] else "ARENA_NOT_REGISTERED"
    out={"version":VERSION,"policy_id":POLICY_ID,"plan_id":PLAN_ID,"as_of":raw["server_at"],"status":status,
         "planned_candidates":len(ROSTER),"families":len(FAMILIES),"planned_windows":len(WINDOWS),
         "batches_reserved":int(row is not None),"max_batches":1,"history_gets":0,"research_database_writes":0,
         "llm_calls":0,"execution":"DISABLED","paper_qualified":0,"result":None}
    if row:
        status=row["status"]
        if status=="RESERVED" and a.parse_stamp(raw["server_at"])>=a.parse_stamp(row["claimed_at"])+timedelta(seconds=LEASE_SECONDS):status="RESERVATION_EXPIRED"
        out["status"]=status
        if row["receipt_text"]:
            obj,r=read_receipt(row["receipt_text"])
            out["result"]={k:r[k] for k in ("verified_windows","generated","historical_screen_met","next_action")} | {"report_digest":obj["report_digest"],"receipt_history_gets":r["bar_gets"]}
    return out

def run(store,market,*,mode,clock=None,monotonic=time.monotonic,run_id=None):
    if mode not in ("dry_run","save"):raise ValueError("Invalid mode")
    ref=market.account_ref();raw=validate_memory(store.read(ref),ref)
    if market.account_ref()!=ref:raise ValueError("Paper identity changed")
    out={**preview(raw),"mode":mode}
    if out["status"]!="READY" or mode=="dry_run":return out
    run_id=run_id or secrets.token_hex(32)
    status=store.claim(ref,run_id)
    if status!="CLAIMED":
        return {**preview(validate_memory(store.read(ref),ref)),"mode":mode,"claim_response":status}
    out.update(research_database_writes=1)
    class CountedMarket:
        def __init__(self,source):self.source=source;self.gets=0
        def fetch(self,*args):self.gets+=1;return self.source.fetch(*args)
    counted=CountedMarket(market)
    try:
        receipt=research(counted,run_id,clock=clock,monotonic=monotonic)
        r=validate_receipt(receipt);canonical(receipt)
        if r["bar_gets"]!=counted.gets:raise ValueError("Market GET accounting differs")
    except Exception:
        receipt=None
    if market.account_ref()!=ref:raise RuntimeError("Research identity changed; reservation left unconfirmed")
    # No fallback write after an uncertain finish. The durable claim prevents replay.
    raw=store.finish(ref,run_id,receipt)
    return {**preview(raw),"mode":mode,"research_database_writes":2,"history_gets":counted.gets}

def main():
    parser=argparse.ArgumentParser(description="One bounded, frozen family-discovery batch")
    parser.add_argument("--mode",choices=("dry_run","save"),required=True)
    args=parser.parse_args()
    if args.mode=="save" and os.environ.get(CAPTURE_FLAG)!="1":
        print("Research capture disabled; no writes.");return 1
    if any(os.environ.get(k)!="OFF" for k in ("ALPACA_PAPER_MANUAL_EXECUTION","ALPACA_PAPER_SUPERVISED_EXECUTION")):
        print("Legacy execution flags must be OFF.");return 1
    try:
        store=DiscoveryStore(os.environ.get("SUPABASE_URL",""),os.environ.get("STRATEGY_SHADOW_SUPABASE_KEY") or os.environ.get("SUPABASE_KEY",""))
        market=DiscoveryMarket(os.environ.get("ALPACA_PAPER_API_KEY",""),os.environ.get("ALPACA_PAPER_SECRET_KEY",""))
        out=run(store,market,mode=args.mode)
        print(json.dumps(out,indent=2,allow_nan=False))
        return int(out["status"] in ("FAILED","PARTIAL","WITHHELD","RESERVATION_EXPIRED","ARENA_NOT_REGISTERED"))
    except Exception:
        print("Discovery unavailable or unconfirmed. Read memory before retry; no broker orders possible.")
        return 1

if __name__=="__main__":raise SystemExit(main())
