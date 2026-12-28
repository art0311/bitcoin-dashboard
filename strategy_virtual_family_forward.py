"""Step191: separate prospective family arena using completed-bar virtual references.
No order adapter, no portfolio mutation outside this arena, no LLM.
Frozen 180-day horizon; two paired asset groups, contiguous durable checkpoints.
"""
from __future__ import annotations
import argparse
from datetime import datetime, timezone
from decimal import Decimal as D, localcontext, ROUND_HALF_EVEN
import json
import os
import time
from urllib.parse import urlsplit
from urllib.request import Request, build_opener
import strategy_virtual_arena_core as a
import strategy_virtual_arena_forward as f
import strategy_virtual_family_discovery as d

VERSION="STEP191_FAMILY_FORWARD_V1"
CAPTURE_FLAG="STRATEGY_VIRTUAL_FAMILY_CAPTURE"
DURATION_DAYS=180
REVIEW_DAYS=90
MIN_CLOSED=5
MAX_DD=D("25")
MAX_REV={frame:DURATION_DAYS*86400//step for frame,(step,_) in a.FRAMES.items()}
MAX_GETS=48
MAX_PER_FRAME=12
TIME_BUDGET=180
RECENT_LIMIT=24
CONTROL_KEYS=("baseline-unfiltered","passive","cash")
ZERO_HEAD="0"*64

def specs():
    out={}
    for c in d.ROSTER:
        prefix=c["asset"].split("/")[0].lower()+"-"+c["frame"].lower()
        lane=prefix+"-family-"+c["family"].lower()
        out[lane]={"lane_id":lane,"asset":c["asset"],"frame":c["frame"],"kind":"EXPERIMENTAL",
            "family":c["family"],"name":d.FAMILIES[c["family"]]["name"],"candidate_id":c["candidate_id"],"shell":prefix+"-long-unfiltered"}
    for asset,frame in f.SCOPES:
        prefix=asset.split("/")[0].lower()+"-"+frame.lower()
        for k,name in zip(CONTROL_KEYS,("Original baseline","Buy and hold","Cash")):
            lane=prefix+"-control-"+k
            out[lane]={"lane_id":lane,"asset":asset,"frame":frame,"kind":"CONTROL","family":None,"name":name,"candidate_id":None,"shell":prefix+"-"+k}
    return dict(sorted(out.items()))

SPECS=specs()
PLAN={"version":VERSION,"source_policy_id":d.POLICY_ID,"source_plan_id":d.PLAN_ID,"arena_plan_digest":a.PLAN_DIGEST,
    "lanes":list(SPECS.values()),"duration_days":DURATION_DAYS,"review_days":REVIEW_DAYS,"min_closed":MIN_CLOSED,
    "max_drawdown_pct":str(MAX_DD),"max_revision":MAX_REV,"warmup":f.WARMUP,"start":"first UTC bar open strictly after database registration",
    "timing":"completed-bar modeled references; features exclude target and immediately prior bar; no preissued signal or actual fill",
    "model":"exact Step190 family features + Step185 original stress ledger and 40-bar cap; separate baseline/passive/cash per asset/timeframe",
    "screen":"after 90 days and >=5 closed trades; current or complete matched group; positive gross/net, strict beat baseline/passive/cash, drawdown <=25%, clean modeled action volume including controls; descriptive only",
    "receipt_limit":sum(MAX_REV.values()),"authority":"DISABLED","historically_qualified":False}
PLAN_ID=a.digest(PLAN)

def _hex(x):return isinstance(x,str) and bool(f.HEX.fullmatch(x))
def _roster(frame):return {lane:s for lane,s in SPECS.items() if s["frame"]==frame}
def shell(lane):return a.SPEC_BY_ID[SPECS[lane]["shell"]]
def _first(reg,frame):return reg["first_daily" if frame=="Daily" else "first_4h"]
def _group(reg,frame):
    first=_first(reg,frame)
    return {"frame":frame,"first_open":first,"revision":0,"next_open":first,"head":ZERO_HEAD,
        "states":{lane:a.initial_state() for lane in _roster(frame)},"updated_at":None}
def groups(raw):
    reg=raw["registry"]
    if reg is None:return {}
    out={frame:_group(reg,frame) for frame in a.FRAMES}
    out.update({p["frame"]:p for p in raw["progress"]})
    return out
def _mark(state):
    with localcontext() as ctx:
        ctx.prec=80
        return str(f.money(state["equity"]).quantize(D(".0001"),rounding=ROUND_HALF_EVEN))

def validate_snapshot(raw,ref):
    if not _hex(ref) or not isinstance(raw,dict) or set(raw)!={"source_ready","source_digest","registry","progress","recent","curve","server_at"}:
        raise ValueError("Family snapshot identity differs")
    server=a.parse_stamp(raw["server_at"])
    if type(raw["source_ready"]) is not bool or (raw["source_ready"] and not _hex(raw["source_digest"])) or (not raw["source_ready"] and raw["source_digest"] is not None):
        raise ValueError("Family source identity differs")
    if not isinstance(raw["progress"],list) or not isinstance(raw["recent"],list) or not isinstance(raw["curve"],list) or len(raw["progress"])>2 or len(raw["recent"])>2*RECENT_LIMIT or len(raw["curve"])>2*DURATION_DAYS+1:
        raise ValueError("Family snapshot bounds differ")
    reg=raw["registry"]
    if reg is None:
        if raw["progress"] or raw["recent"] or raw["curve"]:raise ValueError("Progress without registry")
        return raw
    if (not isinstance(reg,dict) or set(reg)!={"account_ref","version","plan_id","source_digest","historical_screen_met","created_at","first_daily","first_4h","authority"}
        or (reg["account_ref"],reg["version"],reg["plan_id"],reg["source_digest"],reg["authority"])!=(ref,VERSION,PLAN_ID,raw["source_digest"],"DISABLED")
        or type(reg["historical_screen_met"]) is not int or reg["historical_screen_met"]!=0):
        raise ValueError("Family registry differs; only historically unqualified source supported")
    created=a.parse_stamp(reg["created_at"])
    if created>server:raise ValueError("Registry clock differs")
    for frame in a.FRAMES:
        if type(_first(reg,frame)) is not int or _first(reg,frame)!=a.start_timestamp(created,frame):
            raise ValueError("Prospective boundary differs")
    seen=set()
    for p in raw["progress"]:
        if not isinstance(p,dict) or set(p)!={"frame","first_open","revision","next_open","head","states","updated_at"}:raise ValueError("Checkpoint shape differs")
        frame=p["frame"]
        if frame not in a.FRAMES or frame in seen:raise ValueError("Checkpoint frame differs")
        seen.add(frame);step,lag=a.FRAMES[frame];rev=p["revision"];first=_first(reg,frame)
        if type(rev) is not int or not 1<=rev<=MAX_REV[frame] or p["first_open"]!=first or p["next_open"]!=first+rev*step or not _hex(p["head"]):
            raise ValueError("Checkpoint cursor differs")
        updated=a.parse_stamp(p["updated_at"])
        if not created<=updated<=server or updated.timestamp()<p["next_open"]+lag:
            raise ValueError("Checkpoint chronology differs")
        if not isinstance(p["states"],dict) or set(p["states"])!=set(_roster(frame)):raise ValueError("Missing family lane")
        for lane,s in p["states"].items():f.validate_state(shell(lane),s,rev,first)
    gs=groups(raw);recent={frame:[] for frame in a.FRAMES}
    for row in raw["recent"]:
        if not isinstance(row,dict) or set(row)!={"frame","revision","bar_open","receipt_id","payload","committed_at"}:raise ValueError("Receipt shape differs")
        frame=row["frame"]
        if frame not in gs:raise ValueError("Receipt frame differs")
        g=gs[frame];step,lag=a.FRAMES[frame];rev=row["revision"];t=row["bar_open"];p=row["payload"]
        if (type(rev) is not int or not 1<=rev<=g["revision"] or t!=g["first_open"]+(rev-1)*step
            or not _hex(row["receipt_id"]) or row["receipt_id"]!=a.digest(p)
            or not isinstance(p,dict) or set(p)!={"version","plan_id","frame","revision","bar_open","source_close","decision_at","references","input_digests","signals","previous_head","state_digest","marks"}
            or (p["version"],p["plan_id"],p["frame"],p["revision"],p["bar_open"],p["source_close"],p["decision_at"])!=(VERSION,PLAN_ID,frame,rev,t,t-step,t-step+lag)
            or not _hex(p["previous_head"]) or not _hex(p["state_digest"]) or a.parse_stamp(row["committed_at"])>server
            or a.parse_stamp(row["committed_at"]).timestamp()<t+step+lag):
            raise ValueError("Receipt chronology or identity differs")
        if set(p["references"])!=set(a.ASSETS) or set(p["input_digests"])!=set(a.ASSETS) or set(p["signals"])!=set(a.ASSETS) or not all(_hex(x) for x in p["input_digests"].values()):
            raise ValueError("Paired receipt roster differs")
        for asset in a.ASSETS:
            refs=p["references"][asset]
            if not isinstance(refs,list) or len(refs)!=3 or min(f.money(refs[0]),f.money(refs[1]))<=0 or f.money(refs[2])<0:raise ValueError("Reference prices differ")
            signals=p["signals"][asset]
            if not isinstance(signals,dict) or set(signals)!=set(d.FAMILIES) or any(not isinstance(z,list) or len(z)!=2 or any(type(x) is not bool for x in z) or all(z) for z in signals.values()):
                raise ValueError("Signal evidence differs")
        if set(p["marks"])!=set(_roster(frame)):raise ValueError("Receipt marks differ")
        for mark in p["marks"].values():
            if not isinstance(mark,list) or len(mark)!=2 or f.money(mark[0])<0 or type(mark[1]) is not int or mark[1] not in (-1,0,1):raise ValueError("Mark differs")
        recent[frame].append(row)
    for frame,g in gs.items():
        rev=g["revision"];rs=sorted(recent[frame],key=lambda x:x["revision"])
        if [x["revision"] for x in rs]!=list(range(rev-min(rev,RECENT_LIMIT)+1,rev+1)):raise ValueError("Missing recent receipt chain")
        if rs:
            if rs[0]["revision"]==1 and rs[0]["payload"]["previous_head"]!=ZERO_HEAD:raise ValueError("Genesis chain differs")
            if any(z["payload"]["previous_head"]!=x["receipt_id"] for x,z in zip(rs,rs[1:])):raise ValueError("Receipt link differs")
            last=rs[-1]
            if last["receipt_id"]!=g["head"] or last["payload"]["state_digest"]!=a.digest(g["states"]):raise ValueError("Checkpoint digest differs")
            if any(last["payload"]["marks"][lane][0]!=_mark(s) for lane,s in g["states"].items()):raise ValueError("Checkpoint marks differ")
    # Display-only, daily-close sampled marks from the same SQL snapshot.
    # Verify exact schedule, shape and any overlap with the audited recent chain.
    curves={frame:[] for frame in a.FRAMES}
    for point in raw["curve"]:
        if not isinstance(point,dict) or set(point)!={"frame","revision","bar_open","marks"} or point["frame"] not in gs:
            raise ValueError("Curve point shape differs")
        frame=point["frame"];g=gs[frame];rev=point["revision"];step,_=a.FRAMES[frame]
        if type(rev) is not int or not 1<=rev<=g["revision"] or point["bar_open"]!=g["first_open"]+(rev-1)*step or set(point["marks"])!=set(_roster(frame)):
            raise ValueError("Curve point identity differs")
        for mark in point["marks"].values():
            if not isinstance(mark,list) or len(mark)!=2 or f.money(mark[0])<0 or type(mark[1]) is not int or mark[1] not in (-1,0,1):
                raise ValueError("Curve mark differs")
        overlap=next((x for x in recent[frame] if x["revision"]==rev),None)
        if overlap and overlap["payload"]["marks"]!=point["marks"]:raise ValueError("Curve / receipt mark mismatch")
        curves[frame].append(rev)
    for frame,g in gs.items():
        rev=g["revision"];stride=86400//a.FRAMES[frame][0]
        expected=list(range(stride,rev+1,stride))
        if rev and (not expected or expected[-1]!=rev):expected.append(rev)
        if sorted(curves[frame])!=expected:raise ValueError("Sampled curve coverage differs")
    return raw

def prepare(group,paired,asof):
    """Atomic paired step, exact Step190 features and Step185 ledger."""
    frame=group["frame"];t=group["next_open"];rev=group["revision"];step,lag=a.FRAMES[frame]
    if rev>=MAX_REV[frame] or asof<t+step+lag:raise ValueError("No eligible paired bar")
    exact={asset:[paired[asset][u] for u in range(t-f.WARMUP*step,t+step,step)] for asset in a.ASSETS}
    if any([b[0] for b in rows]!=list(range(t-f.WARMUP*step,t+step,step)) for rows in exact.values()):
        raise ValueError("Pair grid differs")
    known={asset:rows[:f.LOOKBACK] for asset,rows in exact.items()}
    sig={asset:d.features(known[asset],known[a.ASSETS[1-i]]) for i,asset in enumerate(a.ASSETS)}
    original={asset:f.frozen_features(known[asset]) for asset in a.ASSETS}
    refs={asset:[str(rows[-1][j]) for j in (1,4,5)] for asset,rows in exact.items()}
    hashes={asset:a.digest([[v if isinstance(v,int) else str(v) for v in bar] for bar in rows]) for asset,rows in exact.items()}
    states={};marks={}
    for lane,spec in _roster(frame).items():
        before=group["states"][lane];sh=shell(lane);f.validate_state(sh,before,rev,group["first_open"])
        asset=spec["asset"];watch,regime,vb=original[asset]
        if spec["kind"]=="EXPERIMENTAL":
            en,ex=sig[asset][spec["family"]];held=f.money(before["qty"])>0
            watch="DOWNSIDE WATCH" if held and ex else "UPSIDE WATCH" if not held and en else "NO NEW SETUP"
            regime="Mixed";vb=False
        z=a.advance_lane(sh,before,bar_open=t,expected_open=t,reference_open=refs[asset][0],reference_close=refs[asset][1],
            volume=refs[asset][2],source_close=t-step,decision_at=t-step+lag,watch=watch,regime=regime,volume_breakout=vb,asof=asof)
        f.validate_state(sh,z,rev+1,group["first_open"])
        states[lane]=z;marks[lane]=[_mark(z),(z["buys"]-before["buys"])-(z["sells"]-before["sells"])]
    payload={"version":VERSION,"plan_id":PLAN_ID,"frame":frame,"revision":rev+1,"bar_open":t,"source_close":t-step,
        "decision_at":t-step+lag,"references":refs,"input_digests":hashes,"signals":{k:{x:list(y) for x,y in v.items()} for k,v in sig.items()},
        "previous_head":group["head"],"state_digest":a.digest(states),"marks":marks}
    return payload,states,{**group,"revision":rev+1,"next_open":t+step,"head":a.digest(payload),"states":states}

class FamilyStore(a.ArenaStore):
    NAMES=("strategy_virtual_family_forward_read","strategy_virtual_family_forward_initialize","strategy_virtual_family_forward_commit")
    def _rpc(self,*args,**kwargs):raise ValueError("Original arena RPC forbidden")
    def _family(self,name,args):
        if name not in self.NAMES or not _hex(args.get("p_account_ref")):raise ValueError("Family RPC forbidden")
        try:
            body=json.dumps(args,separators=(",",":"),allow_nan=False).encode()
            if len(body)>512*1024:raise ValueError("Family request too large")
            url=self.base+name;req=Request(url,data=body,headers=self.headers,method="POST")
            with build_opener(a.NoRedirect()).open(req,timeout=15) as response:
                if response.geturl()!=url:raise ValueError("Family redirect refused")
                data=response.read(2*1024*1024+1)
            if len(data)>2*1024*1024:raise ValueError("Family snapshot too large")
            obj=json.loads(data)
            if not isinstance(obj,dict):raise ValueError("Family response shape differs")
            return obj
        except Exception:raise RuntimeError("Family RPC unavailable or unconfirmed; reread before retry.") from None
    def read(self,ref):return validate_snapshot(self._family(self.NAMES[0],{"p_account_ref":ref}),ref)
    def initialize(self,ref,source_digest):
        if not _hex(source_digest):raise ValueError("Invalid discovery digest")
        r=self._family(self.NAMES[1],{"p_account_ref":ref,"p_plan_id":PLAN_ID,"p_source_digest":source_digest})
        if r not in ({"code":"CREATED"},{"code":"ALREADY_INITIALIZED"}):raise RuntimeError("Family registration not confirmed")
        raw=self.read(ref)
        if not raw["registry"] or raw["registry"]["source_digest"]!=source_digest:raise RuntimeError("Registration readback differs")
        return r["code"],raw
    def commit(self,ref,group,payload,states):
        rid=a.digest(payload)
        out=self._family(self.NAMES[2],{"p_account_ref":ref,"p_frame":group["frame"],"p_expected_revision":group["revision"],
            "p_expected_head":group["head"],"p_bar_open":payload["bar_open"],"p_receipt_id":rid,"p_payload":payload,"p_states":states})
        if set(out)!={"code","revision","receipt_id"} or out["code"] not in ("RECORDED","ALREADY_RECORDED","STALE","CONFLICT") or type(out["revision"]) is not int:
            raise RuntimeError("Unconfirmed family commit")
        if out["code"] in ("RECORDED","ALREADY_RECORDED") and (out["revision"],out["receipt_id"])!=(payload["revision"],rid):
            raise RuntimeError("Commit identity differs")
        return out

class FamilyMarket(f.Market):
    def _get(self,url):
        u=urlsplit(url)
        if url!=f.PAPER_ORIGIN+"/v2/account" and not (u.scheme=="https" and u.netloc=="data.alpaca.markets" and u.path=="/v1beta3/crypto/us/bars" and not u.fragment):
            raise ValueError("Family market endpoint forbidden")
        return super()._get(url)

def due(g,asof):
    frame=g["frame"];step,lag=a.FRAMES[frame]
    return min(MAX_REV[frame]-g["revision"],max(0,(asof-lag-g["next_open"])//step))

def evaluate(raw):
    """Descriptive forward screen. No strategy receives trading qualification."""
    gs=groups(raw);asof=int(a.parse_stamp(raw["server_at"]).timestamp());summaries=[];scopes=[]
    for frame,g in gs.items():
        step,_=a.FRAMES[frame];rev=g["revision"];pending=due(g,asof);days=rev*step/86400
        status="TRIAL_COMPLETE" if rev==MAX_REV[frame] else "GENESIS" if rev==0 and pending==0 else "DATA_PENDING" if pending else "CURRENT"
        scopes.append({"frame":frame,"revision":rev,"max_revision":MAX_REV[frame],"completed_days":days,"due":pending,"status":status,
            "first_open":g["first_open"],"next_open":g["next_open"],"updated_at":g["updated_at"],"head":g["head"]})
        for asset in a.ASSETS:
            lanes={lane:s for lane,s in _roster(frame).items() if s["asset"]==asset}
            pref=asset.split("/")[0].lower()+"-"+frame.lower()+"-control-"
            controls={k:g["states"][pref+k] for k in CONTROL_KEYS}
            base=f.money(controls["baseline-unfiltered"]["net"]);passive=f.money(controls["passive"]["net"])
            ctl_dirty=any(z["zero_volume_actions"] or z["final_zero_volume"] for z in controls.values())
            for lane,spec in lanes.items():
                s=g["states"][lane];net=f.money(s["net"]);gross=f.money(s["gross"]);dd=f.money(s["drawdown"])
                dirty=bool(s["zero_volume_actions"] or s["final_zero_volume"])
                failed=[k for k,no in (("duration",days<REVIEW_DAYS),("trades",s["sells"]<MIN_CLOSED),("gross",gross<=0),
                    ("net",net<=0),("baseline",net<=base),("passive",net<=passive),("drawdown",dd>MAX_DD),
                    ("volume",dirty or ctl_dirty),("fresh",pending>0)) if no]
                if spec["kind"]=="CONTROL":disp="CONTROL"
                elif rev==0:disp="AWAITING_FIRST_BAR"
                elif pending:disp="DATA_PENDING"
                elif days<REVIEW_DAYS:disp="EARLY_EVIDENCE"
                elif s["sells"]<MIN_CLOSED:disp="REVIEW_INSUFFICIENT_TRADES" if rev==MAX_REV[frame] else "INSUFFICIENT_TRADES"
                else:disp="SCREEN_MET" if not failed else "SCREEN_NOT_MET"
                def pct(x):
                    with localcontext() as ctx:ctx.prec=80;return float(round(x*100/a.CAPITAL,6))
                summaries.append({**spec,"status":disp,"failed_checks":failed if spec["kind"]=="EXPERIMENTAL" else [],
                    "equity":float(round(f.money(s["equity"]),4)),"net_pct":pct(net) if rev else None,
                    "gross_pct":pct(gross) if rev else None,"vs_baseline_pp":pct(net-base) if rev else None,
                    "vs_passive_pp":pct(net-passive) if rev else None,"drawdown_pct":float(round(dd,6)) if rev else None,
                    "closed_trades":s["sells"],"invested_pct":round(100*s["invested_bars"]/rev,2) if rev else None,
                    "qty":s["qty"],"buy_actions":s["buys"],"volume_flag":dirty,"risk_flag":bool(dirty or dd>MAX_DD)})
    active=[s for s in summaries if s["kind"]=="EXPERIMENTAL"]
    return {"scopes":scopes,"lanes":summaries,"screen_met":sum(s["status"]=="SCREEN_MET" for s in active),
        "evidence_ready":sum(s["status"] in ("SCREEN_MET","SCREEN_NOT_MET") for s in active),
        "paper_qualified":0,"execution":"DISABLED","risk_flagged":sum(s["risk_flag"] for s in active)}

def run(store,discovery_store,market,*,mode,allow_initialize=False,monotonic=time.monotonic):
    if mode not in ("dry_run","save") or type(allow_initialize) is not bool:raise ValueError("Invalid worker mode")
    start=monotonic();ref=market.account_ref();raw=store.read(ref)
    if market.account_ref()!=ref:raise ValueError("Paper identity changed")
    out={"version":VERSION,"plan_id":PLAN_ID,"mode":mode,"execution":"DISABLED","paper_qualified":0,
        "market_gets":0,"independently_verified_receipts":0,"registration_writes":0,"scope_results":[],"incomplete":False}
    if raw["registry"] is None:
        out["status"]="READY_TO_INITIALIZE" if raw["source_ready"] else "DISCOVERY_SOURCE_UNAVAILABLE"
        if mode=="save" and allow_initialize and raw["source_ready"]:
            prev=discovery_store.read(ref);row=prev["row"]
            if row is None or row["status"]!="COMPLETE":raise ValueError("Step190 complete receipt required")
            obj,r=d.read_receipt(row["receipt_text"])
            if obj["report_digest"]!=raw["source_digest"] or r["historical_screen_met"]!=0 or r["verified_windows"]!=16:
                raise ValueError("Source receipt differs")
            if market.account_ref()!=ref:raise ValueError("Paper identity changed")
            code,raw=store.initialize(ref,obj["report_digest"])
            if market.account_ref()!=ref:raise ValueError("Paper identity changed")
            out.update(status="INITIALIZED",registration_writes=int(code=="CREATED"),first_daily=f.stamp(raw["registry"]["first_daily"]),
                first_4h=f.stamp(raw["registry"]["first_4h"]),registered_lanes=36)
        return out
    asof=int(a.parse_stamp(raw["server_at"]).timestamp());gs=groups(raw);gets=0;recorded=[]
    def guard():
        if monotonic()-start>=TIME_BUDGET:raise RuntimeError("Family run budget reached")
    def reserve():
        nonlocal gets
        guard()
        if gets>=MAX_GETS:raise RuntimeError("Family GET budget reached")
        gets+=1
    for frame,g in gs.items():
        step,_=a.FRAMES[frame];count=min(MAX_PER_FRAME,due(g,asof));n=0
        reason="TRIAL_COMPLETE" if g["revision"]==MAX_REV[frame] else "AWAITING_COMPLETED_BAR" if count==0 else "PROCESSED"
        if count:
            try:
                lo=g["next_open"]-f.WARMUP*step;hi=g["next_open"]+count*step
                paired={asset:f.read_bars(market,asset,frame,lo,hi,reserve) for asset in a.ASSETS}
                if mode=="save" and market.account_ref()!=ref:raise RuntimeError("Paper identity changed")
                for _ in range(count):
                    guard();payload,states,next_group=prepare(g,paired,asof)
                    if mode=="save":
                        guard();r=store.commit(ref,g,payload,states)
                        if r["code"] not in ("RECORDED","ALREADY_RECORDED"):raise RuntimeError("Cursor changed")
                        recorded.append((frame,payload["revision"],a.digest(payload)))
                    n+=1;g=next_group
            except KeyError:reason="PAIR_HISTORY_INCOMPLETE_NO_SKIPPED_BAR"
            except Exception:reason="PAIR_WITHHELD_OR_COMMIT_UNCONFIRMED"
        out["scope_results"].append({"frame":frame,"processed":n,"planned":count,"revision":g["revision"],"max_revision":MAX_REV[frame],"next_open":f.stamp(g["next_open"]),"reason":reason})
    out.update(status="PROCESSED",market_gets=gets,incomplete=any(x["processed"]!=x["planned"] for x in out["scope_results"]))
    if mode=="save" and recorded:
        raw=store.read(ref);found={(r["frame"],r["revision"],r["receipt_id"]) for r in raw["recent"]}
        if not all(x in found for x in recorded):raise RuntimeError("Independent receipt readback differs")
    if market.account_ref()!=ref:raise ValueError("Paper identity changed")
    out["independently_verified_receipts"]=len(recorded)
    # Report persisted evidence, not unsaved dry-run calculations.
    ev=evaluate(raw);out.update(evidence_ready=ev["evidence_ready"],research_screen_met=ev["screen_met"],
        risk_flagged=ev["risk_flagged"],trial_complete=all(q["status"]=="TRIAL_COMPLETE" for q in ev["scopes"]))
    return out

def main():
    p=argparse.ArgumentParser(description="Bounded paired prospective family arena")
    p.add_argument("--mode",choices=("dry_run","save"),required=True)
    p.add_argument("--initialize",action="store_true",help="Explicit manual save may register the frozen cohort")
    args=p.parse_args()
    if args.mode=="save" and os.environ.get(CAPTURE_FLAG)!="1":print("Family capture disabled; no write.");return 1
    if args.initialize and args.mode!="save":print("Initialization requires explicit save.");return 1
    if any(os.environ.get(k)!="OFF" for k in ("ALPACA_PAPER_MANUAL_EXECUTION","ALPACA_PAPER_SUPERVISED_EXECUTION")):
        print("Legacy execution flags must be OFF.");return 1
    try:
        url=os.environ.get("SUPABASE_URL","");key=os.environ.get("STRATEGY_SHADOW_SUPABASE_KEY") or os.environ.get("SUPABASE_KEY","")
        store=FamilyStore(url,key);disc=d.DiscoveryStore(url,key)
        market=FamilyMarket(os.environ.get("ALPACA_PAPER_API_KEY",""),os.environ.get("ALPACA_PAPER_SECRET_KEY",""))
        out=run(store,disc,market,mode=args.mode,allow_initialize=args.initialize)
        print(json.dumps(out,indent=2,allow_nan=False))
        return int(out["incomplete"] or out["status"]=="DISCOVERY_SOURCE_UNAVAILABLE")
    except Exception:
        print("Family run unavailable or unconfirmed; re-read persisted state before retrying. No broker orders possible.");return 1

if __name__=="__main__":raise SystemExit(main())
