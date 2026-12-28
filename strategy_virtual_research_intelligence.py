"""Step 192: explicit read-only consolidation of Steps 186–191.

Only four fixed existing read RPCs. No order, historical-data, registration,
commit, reservation, seed, optimizer, or notification endpoint. Each source is
validated independently; a failed read is UNKNOWN, not zero. Results remain
cohort-local and research-screen-only. No additional persisted state.
"""
from __future__ import annotations

from datetime import datetime, timezone, timedelta
from collections import Counter
from urllib.parse import urlsplit
from urllib.request import Request, build_opener
import json

import strategy_virtual_arena_core as a
import strategy_virtual_arena_forward as f
import strategy_virtual_arena_evaluation as e
import strategy_virtual_arena_orchestration as o
import strategy_virtual_family_discovery as d
import strategy_virtual_family_forward as v

VERSION = "STEP192_RESEARCH_INTELLIGENCE_V1"
CACHE_SECONDS = 1800
SCHEDULE_GRACE_SECONDS = 3600
CLOCK_TOLERANCE = 120
SOURCES = {
    "arena": ("strategy_virtual_arena_forward_read", 2*1024*1024),
    "memory": ("strategy_virtual_research_memory_read", 2*1024*1024),
    "discovery": ("strategy_virtual_family_discovery_read", 1024*1024),
    "family": ("strategy_virtual_family_forward_read", 2*1024*1024),
}
LABEL = {"arena":"Original arena · 186/187", "memory":"Challenger memory · 188/189",
         "discovery":"Family discovery · 190", "family":"Prospective families · 191"}
COHORTS = {"arena": (72,8), "family": (24,12)}
VALIDATORS = {"arena":f.validate_forward,"memory":o.validate_memory,
              "discovery":d.validate_memory,"family":v.validate_snapshot}
STATUS = {
    "AWAITING_FIRST_BAR":"Awaiting first bar", "DATA_PENDING":"Data pending",
    "EARLY_EVIDENCE":"Early evidence", "INSUFFICIENT_TRADES":"Insufficient trades",
    "REVIEW_INSUFFICIENT_TRADES":"180-day review: insufficient trades",
    "REVIEW_INSUFFICIENT_EVIDENCE":"180-day review: insufficient evidence",
    "SCREEN_NOT_MET":"Screen not met", "SCREEN_MET":"Research screen met",
    "BENCHMARK":"Benchmark", "CONTROL":"Control",
}
EVIDENCE_READY = ("SCREEN_NOT_MET","SCREEN_MET")

def utc(x):
    if not isinstance(x,datetime) or x.tzinfo is None:
        raise ValueError("Zoned monitor clock required")
    return x.astimezone(timezone.utc)

def now_utc():
    return datetime.now(timezone.utc)

def _pairs(pairs):
    out={}
    for k,val in pairs:
        if k in out:raise ValueError("Duplicate JSON field")
        out[k]=val
    return out

def _constant(value):
    raise ValueError("Nonfinite JSON")

class ResearchReader:
    """Narrow transport; POST is the PostgREST calling convention for read RPCs."""
    def __init__(self,url,key):
        u=urlsplit(str(url).strip())
        if u.scheme!="https" or not u.hostname or u.username or u.password or u.query or u.fragment or u.path not in ("","/") or not key:
            raise ValueError("Invalid server-only database configuration")
        self._base=str(url).strip().rstrip("/")+"/rest/v1/rpc/"
        self._headers={"apikey":str(key),"Content-Type":"application/json","Accept":"application/json"}
        if not str(key).startswith("sb_"):self._headers["Authorization"]="Bearer "+str(key)

    def read(self, source, ref):
        if source not in SOURCES or not isinstance(ref,str) or not a.REF.fullmatch(ref):
            raise ValueError("Research read scope forbidden")
        name,limit=SOURCES[source]
        url=self._base+name
        req=Request(url,headers=self._headers,method="POST",
                    data=json.dumps({"p_account_ref":ref},separators=(",",":")).encode())
        try:
            with build_opener(a.NoRedirect()).open(req,timeout=15) as res:
                if res.geturl()!=url:raise ValueError("Research read redirect refused")
                body=res.read(limit+1)
            if len(body)>limit:raise ValueError("Research response exceeds bound")
            raw=json.loads(body,object_pairs_hook=_pairs,parse_constant=_constant)
            return raw
        except Exception:raise RuntimeError("Research source unavailable") from None

def collect(reader,ref,*,clock=now_utc,access=lambda:True):
    """One bounded snapshot read per source, with per-source failure isolation."""
    if not isinstance(ref,str) or not a.REF.fullmatch(ref) or not access():
        raise ValueError("Research access blocked")
    started=utc(clock()); sources={}
    for source in SOURCES:
        if not access():raise ValueError("Research access changed")
        begin=utc(clock())
        try:
            raw=reader.read(source,ref)
            end=utc(clock())
            VALIDATORS[source](raw,ref)
            if "server_at" in raw:
                server=a.parse_stamp(raw["server_at"])
                if not begin-timedelta(seconds=CLOCK_TOLERANCE)<=server<=end+timedelta(seconds=CLOCK_TOLERANCE):
                    raise ValueError("Research source clock outside read interval")
            sources[source]={"raw":raw,"read_at":end.isoformat(),"state":"VERIFIED"}
        except Exception:
            sources[source]={"raw":None,"read_at":utc(clock()).isoformat(),"state":"UNAVAILABLE"}
    finished=utc(clock())
    if not access() or finished<started:raise ValueError("Research access or clock changed")
    return {"version":VERSION,"ref":ref,"started":started.isoformat(),"finished":finished.isoformat(),"sources":sources}

def _health(cohort,asset,frame,revision,first,updated,head,asof,max_revision=None):
    step,lag=a.FRAMES[frame];nxt=first+revision*step
    complete=max_revision is not None and revision==max_revision
    due=0 if complete else max(0,(asof-lag-nxt)//step)
    if max_revision is not None:due=min(due,max_revision-revision)
    eligible=None if complete else nxt+step+lag
    expected=None if complete else nxt+step+(23 if cohort=="arena" else 37)*60
    state=("TRIAL_COMPLETE" if complete else
           ("DELAYED" if asof>=expected+SCHEDULE_GRACE_SECONDS else "WAITING_FOR_CAPTURE") if due else
           "CURRENT" if revision else "AWAITING_FIRST_BAR")
    return {"cohort":cohort,"asset":asset,"frame":frame,"revision":revision,
        "max_revision":max_revision,"completed_days":revision*step/86400,"due":due,"health":state,
        "first_open":f.stamp(first),"latest_close":f.stamp(nxt) if revision else None,
        "next_eligible":f.stamp(eligible) if eligible is not None else None,
        "nominal_capture":f.stamp(expected) if expected is not None else None,
        "last_commit":updated,"head":head}

def _cohort(cohort,registered,health=None,lanes=None):
    n,c=COHORTS[cohort]
    health=health or [];lanes=lanes or []
    active=[x for x in lanes if x["kind"]=="EXPERIMENTAL"]
    if registered and (len(active)!=n or len(lanes)!=n+c or len({x["lane_id"] for x in lanes})!=n+c):
        raise ValueError("Research cohort roster differs")
    return {"registered":n+c if registered else 0,"experimental":n,"controls":c,
            "state":"REGISTERED" if registered else "NOT_INITIALIZED",
            "health":health,"lanes":lanes,"status_counts":dict(Counter(x["status"] for x in active)),
            "evidence_ready":sum(x["status"] in EVIDENCE_READY for x in active),
            "screen_met":sum(x["status"]=="SCREEN_MET" for x in active),
            "risk_flagged":sum(x["risk_flag"] for x in active),
            "observed_scopes":sum(q["revision"]>0 for q in health),
            "current_or_complete":sum(q["health"] in ("CURRENT","TRIAL_COMPLETE") for q in health)}

def _original(raw,ref,now):
    if raw["genesis"]["code"]!="READY":return _cohort("arena",False),None
    ev=e.evaluate(raw,ref,now=now)
    health=[];lanes=[]
    for q in ev["scopes"]:
        asset,frame=q["asset"],q["frame"]
        health.append(_health("arena",asset,frame,q["revision"],f.epoch(q["first_open"]),q["last_commit"],q["head"],int(now.timestamp())))
        for x in q["active"]+q["benchmarks"]:
            lanes.append({"lane_id":x["lane_id"],"asset":asset,"frame":frame,
                "kind":x["kind"],"strategy":x["strategy"],"policy":x["policy"],
                "status":x["status"],"net_pct":x["net_pct"],"vs_passive_pp":x["excess_passive_pp"],
                "vs_cash_pp":x["excess_cash_pp"],"vs_baseline_pp":None,
                "drawdown_pct":x["drawdown_pct"],"closed_trades":x["closed_trades"],
                "invested_pct":x["invested_pct"],"risk_flag":bool(x["risk_flags"]),
                "risk_reasons":x["risk_flags"],"failed_checks":x["failed_checks"]})
    return _cohort("arena",True,health,lanes),ev

def _family(raw,now):
    if raw["registry"] is None:return _cohort("family",False)
    result=v.evaluate(raw)
    health=[_health("family","BTC + ETH",q["frame"],q["revision"],
        q["first_open"],q["updated_at"],q["head"],int(now.timestamp()),q["max_revision"])
        for q in result["scopes"]]
    scopes={q["frame"]:q for q in health}
    lanes=[]
    for x in result["lanes"]:
        # The DB snapshot was validated as of its own clock. Recompute only
        # whether a later completed bar is due at display time; never alter
        # the source's ledger, dates, or published status.
        q=scopes[x["frame"]];status=x["status"];failed=list(x["failed_checks"])
        if x["kind"]=="EXPERIMENTAL" and q["due"]:
            status="DATA_PENDING"
            if "fresh" not in failed:failed.append("fresh")
        reasons=[k for k,b in (("drawdown",x["drawdown_pct"] is not None and x["drawdown_pct"]>float(v.MAX_DD)),
                               ("volume",x["volume_flag"])) if b]
        # Use the engine's exact risk flag even when rounded DD is at threshold.
        if x["risk_flag"] and not reasons:reasons=["drawdown"]
        lanes.append({"lane_id":x["lane_id"],"asset":x["asset"],"frame":x["frame"],
            "kind":x["kind"],"strategy":x["name"],"policy":"Frozen family",
            "status":status,"net_pct":x["net_pct"],"vs_passive_pp":x["vs_passive_pp"],
            "vs_cash_pp":x["net_pct"],"vs_baseline_pp":x["vs_baseline_pp"],
            "drawdown_pct":x["drawdown_pct"],"closed_trades":x["closed_trades"],
            "invested_pct":x["invested_pct"],"risk_flag":x["risk_flag"],
            "risk_reasons":reasons,"failed_checks":failed})
    return _cohort("family",True,health,lanes)

def _memory(raw,forward,now):
    rows=[];used=0;attempts=0;complete=0;passes=0
    for row in raw["rows"]:
        slot=row["slot"];status=row["status"]
        used+=int(slot>0);attempts+=len(row["candidate_ids"])
        result=None
        if row["receipt_text"]:_,result=o.receipt_from_text(row["receipt_text"])
        if status=="COMPLETE":
            complete+=len(row["candidate_ids"])
            passes+=result["research_screen_met"]
        display_status=status
        if status=="RESERVED" and now>=a.parse_stamp(row["claimed_at"])+timedelta(seconds=o.LEASE_SECONDS):
            display_status="RESERVATION_EXPIRED"
        rows.append({"round":"Original Step 188" if slot==0 else f"Additional {slot}",
            "status":display_status,"reserved":len(row["candidate_ids"]),
            "verified_windows":result["verified_windows"] if result else None,
            "screen_met":result["research_screen_met"] if status=="COMPLETE" else None,
            "finished":row["finished_at"],"digest":row["receipt_digest"]})
    if not raw["registered"]:status="ARENA_NOT_REGISTERED"
    elif not rows:status="NEED_SEED"
    elif forward is None:status="FORWARD_EVIDENCE_UNAVAILABLE"
    else:status=o.preview(raw,forward)["status"]
    return {"status":status,"rows":rows,"claims_used":used,"max_rounds":o.MAX_ROUNDS,
            "reserved_configs":attempts,"complete_configs":complete,"historical_passes":passes,
            "seed_verified":bool(rows),"as_of":raw["server_at"]}

def _discovery(raw):
    p=d.preview(raw);result=p["result"];row=raw["row"]
    return {"status":p["status"],"families":p["families"],"planned":p["planned_candidates"],
        "verified_windows":result["verified_windows"] if result else None,"planned_windows":p["planned_windows"],
        "generated":result["generated"] if result else None,
        "historical_passes":result["historical_screen_met"] if result and p["status"]=="COMPLETE" else None,
        "digest":result["report_digest"] if result else None,
        "finished":row["finished_at"] if row else None,
        "as_of":raw["server_at"]}

def report(snapshot,ref,*,now=None):
    """Validate cached source snapshots, summarize without contacting any service."""
    now=utc(now or now_utc())
    if (not isinstance(snapshot,dict) or snapshot.get("version")!=VERSION or
        not isinstance(ref,str) or not a.REF.fullmatch(ref) or snapshot.get("ref")!=ref or
        set(snapshot.get("sources",{}))!=set(SOURCES)):
        raise ValueError("Research snapshot identity differs")
    start=a.parse_stamp(snapshot["started"]);end=a.parse_stamp(snapshot["finished"])
    if not start<=end<=now or (now-end).total_seconds()>CACHE_SECONDS or (end-start).total_seconds()>180:
        raise ValueError("Research snapshot expired or clock differs")
    sources={};raws={}
    for name in SOURCES:
        item=snapshot["sources"][name]
        try:
            read_at=a.parse_stamp(item["read_at"])
            if not start<=read_at<=end or item["state"]!="VERIFIED":raise ValueError("Source not verified")
            raw=VALIDATORS[name](item["raw"],ref)
            if "server_at" in raw and a.parse_stamp(raw["server_at"])>now+timedelta(seconds=CLOCK_TOLERANCE):
                raise ValueError("Source clock leads monitor")
            sources[name]={"state":"VERIFIED","read_at":item["read_at"]}
            raws[name]=raw
        except Exception:
            sources[name]={"state":"UNAVAILABLE","read_at":None}
    # The Step191 registry's source digest must match the independently read
    # immutable Step190 receipt whenever both sources are available.
    link="NOT_REGISTERED"
    if "family" in raws and raws["family"]["registry"] is not None:
        if "discovery" not in raws:link="SOURCE_READ_UNAVAILABLE"
        else:
            dr=raws["discovery"]["row"];reg=raws["family"]["registry"]
            if dr is None or dr["status"]!="COMPLETE" or dr["receipt_digest"]!=reg["source_digest"]:
                link="SOURCE_MISMATCH";raws.pop("family")
                sources["family"]["state"]="SOURCE_MISMATCH"
            else:link="VERIFIED"
    elif "family" not in raws:link="UNAVAILABLE"
    output={};forward=None
    for name in ("arena","family","memory","discovery"):
        if name not in raws:output[name]=None;continue
        try:
            if name=="arena":output[name],forward=_original(raws[name],ref,now)
            elif name=="family":output[name]=_family(raws[name],now)
            elif name=="memory":output[name]=_memory(raws[name],forward,now)
            else:output[name]=_discovery(raws[name])
        except Exception:
            output[name]=None;sources[name]["state"]="UNAVAILABLE"
    if output["family"] is None and link!="SOURCE_MISMATCH":link="UNAVAILABLE"
    # Never substitute zero for an unavailable source.
    cohorts=[output[name] for name in COHORTS]
    totals={k:(sum(c[k] for c in cohorts) if all(c is not None for c in cohorts) else None)
            for k in ("registered","evidence_ready","screen_met","risk_flagged")}
    return {"version":VERSION,"read_started":snapshot["started"],"read_finished":snapshot["finished"],
        "as_of":now.isoformat(),"sources":sources,"source_link":link,"cohorts":{n:output[n] for n in COHORTS},
        "memory":output["memory"],"discovery":output["discovery"],"totals":totals,
        "execution":"DISABLED","paper_qualified":0,"database_writes":0,"market_history_gets":0}
