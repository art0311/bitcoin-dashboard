"""Step263: exact, local capture exception briefing and inspection navigation.

Uses only the existing Step262 session. Every scope is accounted for once; a
revision regression is an inspection reason, not a cause or repair diagnosis.
A failed intervening attempt is a separate verification-gap note. No source
refresh, scheduler query, AI call, recovery, review write, order, or authority.
"""
from __future__ import annotations
from copy import deepcopy
import strategy_virtual_agent_capture_monitor as monitor

daily,risk,runtime,selection=monitor.daily,monitor.risk,monitor.runtime,monitor.selection
VERSION="STEP263_CAPTURE_EXCEPTION_BRIEFING_V1"
VIEW="Capture exception briefing"
PINNED_MONITOR="4cf3da11d967e691874eff55496f29ac09aa1a861c5b3daaad4fb4750fcc801c"
MAX_RECORDS=monitor.MAX_ATTEMPTS
# Reasons can overlap; the first reason gives one navigation destination per
# scope. No asset, return, lane score, severity probability, or strategy choice.
REASONS={
    "QUALITY_HOLD":("Inspect persisted quality hold","Research operations","Inspect existing recorded input-quality evidence; no reset or recovery."),
    "REVISION_DECREASE":("Inspect recorded revision decrease","Research evidence provenance","Compare recorded source revisions. No inference about cause or recovery."),
    "TIMING_UNVERIFIED":("Inspect unverified timing","Research capture backlog","Inspect existing calendar/timestamp evidence. Unknown is not zero."),
    "OVERDUE":("Inspect overdue capture","Research capture backlog","Inspect the recorded deadline and pending interval; no retry or repair."),
    "SOURCE_EXCEPTION":("Inspect recorded capture status","Research operations","Inspect the existing capture-health status without attributing scheduler failure."),
}
ADVISORIES={
    "INSPECT":("INSPECT CAPTURE EVIDENCE","Review the listed scope inspection reasons. Acknowledgment does not resolve them."),
    "GAP":("REVIEW VERIFICATION GAP","Review the failed or interrupted observation interval in Step262. The latest verified read is only a snapshot."),
    "WAIT":("WAIT FOR CAPTURE","No scope inspection or verification-gap action is indicated. Await registered evidence where pending; respect completed grids and existing research boundaries."),
}
DESTINATIONS={"gap":"Capture exception monitor","wait":"Research evidence progress"}
def _policy():
    return risk.digest(dict(version=VERSION,monitor=PINNED_MONITOR,reasons=list(REASONS.items()),advisories=ADVISORIES,
        destinations=DESTINATIONS,cap=MAX_RECORDS,authority="LOCAL_BRIEF_ACK_AND_NAVIGATION_ONLY",execution="DISABLED"))
POLICY_ID=_policy()
def contract(profile):
    try:return _policy()==POLICY_ID and monitor.POLICY_ID==PINNED_MONITOR and monitor.contract(profile) and MAX_RECORDS==10
    except Exception:return False
def _seal(s):return monitor._seal(s)
def _stamp(x):return monitor._stamp(x)
def _at(clock):return monitor._at(clock)
def _tag(source,binding,profile):
    return risk.digest(dict(purpose=VERSION,session=source["session_id"],binding=binding,profile=risk.digest(profile)))
def _brief_id(source,attempt):
    return risk.digest(dict(purpose=VERSION,policy=POLICY_ID,session=source["session_id"],profile=source["profile_id"],
        prefix=source["entries"][:attempt]))
def _queue(summary,previous,baseline):
    """Construct one item per scope, preserving all independently known reasons."""
    rows=summary["rows"];keys={daily._key(r) for r in rows}
    if (len(rows)!=17 or len(keys)!=17 or sum(r["lanes"] for r in rows)!=162 or keys!=set(daily._roster())):
        raise ValueError("Scope coverage")
    p={daily._key(r):r for r in previous["rows"]} if previous is not None else {}
    b={daily._key(r):r for r in baseline["rows"]} if baseline is not None else {}
    if (previous is None)!=(baseline is None) or previous is not None and (len(previous["rows"])!=17 or len(baseline["rows"])!=17 or set(p)!=keys or set(b)!=keys):
        raise ValueError("Comparison coverage")
    queue=[];waiting=[];other=[]
    for r in rows:
        key=daily._key(r);reason=set()
        if r["held"] or r["health"]=="QUALITY_HOLD":reason.add("QUALITY_HOLD")
        # Keep independent uncertainty and overdue facts even when a hold takes
        # primary precedence. Known overdue can coexist with quality holds.
        if r["calendar"]!="VERIFIED GRID" or r["due"] is None or r["overdue"] is None or r["health"]=="CALENDAR_UNVERIFIED":
            reason.add("TIMING_UNVERIFIED")
        if r["overdue"] is not None and r["overdue"]>0:reason.add("OVERDUE")
        if r["health"]=="DELAYED" and not (r["overdue"] is not None and r["overdue"]>0):reason.add("SOURCE_EXCEPTION")
        prev=p.get(key);base=b.get(key)
        for x in (prev,base):
            if x is not None and (x["revision"]!=r["revision"] or x["lanes"]!=r["lanes"] or x["after"]!=r["category"]):
                raise ValueError("Comparison identity differs")
        prev_delta=prev["revision_delta"] if prev is not None else None
        base_delta=base["revision_delta"] if base is not None else None
        if any(x is not None and x<0 for x in (prev_delta,base_delta)):reason.add("REVISION_DECREASE")
        ordered=[k for k in REASONS if k in reason]
        item={k:r[k] for k in ("cohort","asset","frame","lanes","revision","category","calendar","health","held","due","overdue","within_grace",
            "uncaptured_deadline_utc","next_future_utc","capture_route_lanes")}
        item.update(reasons=ordered,prior_revision_delta=prev_delta,baseline_revision_delta=base_delta,
            previous_change=prev["state"] if prev else "NOT COMPARED",primary=ordered[0] if ordered else None)
        if ordered:queue.append(item)
        elif r["category"] in ("DUE_GRACE","AWAITING_FIRST"):waiting.append(item)
        else:other.append(item)
    queue.sort(key=lambda r:(list(REASONS).index(r["primary"]),daily._key(r)))
    waiting.sort(key=lambda r:(r["uncaptured_deadline_utc"] or "9999",daily._key(r)))
    other.sort(key=daily._key)
    if sum(len(q) for q in (queue,waiting,other))!=17 or sum(r["lanes"] for q in (queue,waiting,other) for r in q)!=162:raise ValueError("Partition")
    return dict(queue=queue,waiting=waiting,other=other,inspection_scopes=len(queue),inspection_lanes=sum(r["lanes"] for r in queue),
        waiting_scopes=len(waiting),waiting_lanes=sum(r["lanes"] for r in waiting),other_scopes=len(other),other_lanes=sum(r["lanes"] for r in other),
        revision_decrease_scopes=sum("REVISION_DECREASE" in r["reasons"] for r in queue),
        reasons=[dict(reason=k,primary_scopes=sum(r["primary"]==k for r in queue),flagged_scopes=sum(k in r["reasons"] for r in queue)) for k in REASONS])
def _prefix(source,attempt):
    if type(attempt) is not int or not 1<=attempt<=len(source["entries"]):raise ValueError("Attempt")
    e=source["entries"][attempt-1]
    if e["status"]!="VERIFIED":raise ValueError("Unverified attempt")
    verified=[r for r in source["entries"][:attempt] if r["status"]=="VERIFIED"]
    prior=verified[-2] if len(verified)>1 else None
    p=monitor._changes(prior,e) if prior else None
    b=monitor._changes(verified[0],e) if prior else None
    gap=attempt-prior["attempt"]-1 if prior else attempt-1
    snap=e["snapshot"];summary=monitor._summary(snap);queue=_queue(summary,p,b)
    advisory="INSPECT" if queue["inspection_scopes"] else "GAP" if gap else "WAIT"
    change="BASELINE ESTABLISHED" if p is None else "CAPTURE EVIDENCE CHANGED" if p["changed_scopes"] else "CAPTURE EVIDENCE UNCHANGED"
    return dict(brief_id=_brief_id(source,attempt),attempt=attempt,baseline_attempt=verified[0]["attempt"],previous_attempt=prior["attempt"] if prior else None,
        observed_utc=snap["as_of_utc"],display_until_utc=min(_stamp(snap["expires_utc"]),_stamp(source["expires_utc"])).isoformat(),
        failed_gap=gap,total_failed=attempt-len(verified),change=change,advisory=advisory,
        changed_scopes=p["changed_scopes"] if p else None,baseline_changed_scopes=b["changed_scopes"] if b else None,
        absent_inspections=p["absent_inspections"] if p else None,revision_advances=p["revision_advances"] if p else None,
        summary={k:v for k,v in summary.items() if k not in ("rows","categories")},**queue,execution="DISABLED")
def _source(source,binding,profile,clock,access,source_tests_ok,tests_ok):
    if source_tests_ok is not True or tests_ok is not True or not contract(profile) or not runtime._allowed(access):raise ValueError("Tests or access")
    now=_at(clock)
    if source is None:return now,None
    monitor._bound(source,binding,profile,lambda:now,access,True)
    v=monitor.inspect(source,binding,profile,clock=lambda:now,access=access,tests_ok=True)
    if v["state"] in ("WITHHELD","TESTS REQUIRED","NOT INITIALIZED"):raise ValueError("Monitor unavailable")
    return now,v
def session_tag(source,binding,profile,*,clock=selection.z.now_utc,access=lambda:False,source_tests_ok=False,tests_ok=False):
    try:
        _,v=_source(source,binding,profile,clock,access,source_tests_ok,tests_ok)
        return _tag(source,binding,profile) if v is not None else None
    except Exception:return None
def _new(source,binding,profile):
    return _seal(dict(version=VERSION,policy_id=POLICY_ID,session_tag=_tag(source,binding,profile),profile_id=risk.digest(profile),
        records=[],execution="DISABLED"))
def _ledger_valid(ledger,source,binding,profile,now):
    if (type(ledger) is not dict or set(ledger)!={"version","policy_id","session_tag","profile_id","records","execution","digest"}
        or ledger["version"]!=VERSION or ledger["policy_id"]!=POLICY_ID or ledger["session_tag"]!=_tag(source,binding,profile)
        or ledger["profile_id"]!=risk.digest(profile) or ledger["execution"]!="DISABLED" or _seal(ledger)!=ledger
        or type(ledger["records"]) is not list or len(ledger["records"])>MAX_RECORDS):raise ValueError("Register identity")
    seen=0;last=_stamp(source["created_utc"])
    for r in ledger["records"]:
        if (type(r) is not dict or set(r)!={"attempt","brief_id","acknowledged_utc","advisory","effect"}
            or type(r["attempt"]) is not int or not seen<r["attempt"]<=len(source["entries"]) or r["effect"]!="LOCAL_BRIEF_ACK_ONLY"):
            raise ValueError("Record identity")
        p=_prefix(source,r["attempt"]);t=_stamp(r["acknowledged_utc"])
        if (p["brief_id"]!=r["brief_id"] or p["advisory"]!=r["advisory"] or not last<=t<=now
            or not _stamp(source["entries"][r["attempt"]-1]["finished_utc"])<=t<_stamp(p["display_until_utc"])):
            raise ValueError("Record time or exact briefing")
        if source["stopped_utc"] is not None and t>_stamp(source["stopped_utc"]):raise ValueError("After monitor stop")
        if r["attempt"]<len(source["entries"]) and t>_stamp(source["entries"][r["attempt"]]["started_utc"]):raise ValueError("After newer attempt")
        seen=r["attempt"];last=t
    return ledger
def _empty(state="WITHHELD",monitor_state="WITHHELD"):
    return dict(state=state,monitor_state=monitor_state,attempts=0,verified=0,brief=None,history=[],records=[],register="NOT INITIALIZED",
        acknowledged=False,can_ack=False,can_navigate=False,identity=None,execution="DISABLED")
def inspect(source,ledger,binding,profile,*,clock=selection.z.now_utc,access=lambda:False,source_tests_ok=False,tests_ok=False):
    out=_empty()
    if not runtime._allowed(access) or not contract(profile):return out
    if tests_ok is not True:return _empty("TESTS REQUIRED")
    if source_tests_ok is not True:return _empty("MONITOR TESTS REQUIRED")
    try:
        now,v=_source(source,binding,profile,clock,access,source_tests_ok,tests_ok)
        if source is None:return _empty("NO MONITOR","NOT INITIALIZED")
        records=[];register="NOT INITIALIZED"
        if ledger is not None:
            try:records=deepcopy(_ledger_valid(ledger,source,binding,profile,now)["records"]);register="READY"
            except Exception:register="WITHHELD"
        history=[]
        for e in v["history"]:
            p=_prefix(source,e["attempt"]) if e["status"]=="VERIFIED" else None
            record=next((r for r in records if r["attempt"]==e["attempt"]),None)
            history.append(dict(attempt=e["attempt"],observed_utc=e["observed_utc"],finished_utc=e["finished_utc"],status=e["status"],reason=e["reason"],
                advisory=p["advisory"] if p else None,inspection_scopes=p["inspection_scopes"] if p else None,failed_gap=p["failed_gap"] if p else None,
                acknowledged_utc=record["acknowledged_utc"] if record else None))
        state=v["latest"];brief=None;identity=None;ack=False;can_ack=False;nav=False
        if state=="VERIFIED":
            p=_prefix(source,v["attempts"])
            # Reconcile exact recorded Step262 view, including comparisons.
            entry=source["entries"][-1];snap=entry["snapshot"]
            oks=[e for e in source["entries"] if e["status"]=="VERIFIED"]
            cmp=monitor._changes(oks[-2],entry) if len(oks)>1 else None
            base=monitor._changes(oks[0],entry) if len(oks)>1 else None
            if (v["summary"]!=monitor._summary(snap) or v["comparison"]!=cmp or v["baseline_comparison"]!=base
                or v["observed_utc"]!=p["observed_utc"] or v["display_until_utc"]!=p["display_until_utc"] or not v["identity"]):
                raise ValueError("Monitor comparison differs")
            brief=p;ack=any(r["brief_id"]==p["brief_id"] for r in records)
            can_ack=register!="WITHHELD" and not ack and len(records)<MAX_RECORDS
            nav=register=="READY" and ack
            identity=risk.digest(dict(policy=POLICY_ID,monitor=v["identity"],brief=p["brief_id"],register=ledger["digest"] if register=="READY" else None))
        if not runtime._allowed(access):return out
        return dict(out,state=state,monitor_state=v["state"],attempts=v["attempts"],verified=v["verified"],brief=brief,history=history,records=records,
            register=register,acknowledged=ack,can_ack=can_ack,can_navigate=nav,identity=identity)
    except Exception:return out
def acknowledge(source,ledger,binding,profile,expected_id,consent,*,clock=selection.z.now_utc,access=lambda:False,source_tests_ok=False,tests_ok=False):
    """Exactly one explicit acknowledgment per verified monitor observation."""
    try:
        if consent is not True:raise ValueError("Explicit acknowledgement")
        v=inspect(source,ledger,binding,profile,clock=clock,access=access,source_tests_ok=source_tests_ok,tests_ok=tests_ok)
        if v["state"]!="VERIFIED" or not v["can_ack"] or expected_id!=v["identity"]:raise ValueError("Stale briefing")
        p=v["brief"];now=_at(clock)
        if now>=_stamp(p["display_until_utc"]) or not runtime._allowed(access):raise ValueError("Expired")
        nxt=deepcopy(ledger) if ledger is not None else _new(source,binding,profile)
        nxt["records"].append(dict(attempt=p["attempt"],brief_id=p["brief_id"],acknowledged_utc=now.isoformat(),advisory=p["advisory"],effect="LOCAL_BRIEF_ACK_ONLY"))
        nxt=_ledger_valid(_seal(nxt),source,binding,profile,now)
        if not runtime._allowed(access):raise ValueError("Access changed")
        return dict(register=nxt,recorded=True)
    except Exception:return dict(register=ledger,recorded=False)
def navigation(source,ledger,binding,profile,expected_id,target,*,clock=selection.z.now_utc,access=lambda:False,source_tests_ok=False,tests_ok=False):
    """Local navigation only; no scope, review, approval or repair passed onward."""
    v=inspect(source,ledger,binding,profile,clock=clock,access=access,source_tests_ok=source_tests_ok,tests_ok=tests_ok)
    if not v["can_navigate"] or v["identity"]!=expected_id or not runtime._allowed(access):return None
    p=v["brief"]
    if target=="gap":return DESTINATIONS["gap"] if p["failed_gap"] else None
    if target=="wait":return DESTINATIONS["wait"] if p["advisory"]=="WAIT" else None
    if type(target) is tuple and len(target)==3:
        q=next((r for r in p["queue"] if daily._key(r)==target),None)
        if q:return REASONS[q["primary"]][1]
    return None


def _fixture_wait(s,binding,profile):
    """Synthetic local test projection only; never called by an operational control."""
    from datetime import timedelta
    out=deepcopy(s);snap=out["entries"][-1]["snapshot"];at=_stamp(snap["as_of_utc"])
    for i,q in enumerate(snap["scopes"]):
        pending=i<3
        q.update(health="WAITING_FOR_CAPTURE" if pending else "CURRENT",calendar="VERIFIED GRID",due=int(pending),overdue=0,held=False,
            finite_grid_complete=False,next_uncaptured_utc=(at-timedelta(minutes=1) if pending else at+timedelta(hours=4)).isoformat(),
            next_future_utc=(at+timedelta(hours=4)).isoformat(),uncaptured_deadline_utc=(at+timedelta(hours=1) if pending else at+timedelta(hours=5)).isoformat(),
            route_counts={k:q["lanes"] if k=="WAIT" else 0 for k in q["route_counts"]},human_reviews=0)
    snap["coverage"].update(current_eligible=0,historical_eligible=0)
    snap["review_worklist"]=0
    for r in snap["routes"]:
        active=r["route"]=="WAIT"
        r.update(lanes=162 if active else 0,scopes=17 if active else 0,cohorts={k:sum(q["lanes"] for q in snap["scopes"] if q["cohort"]==k) if active else 0 for k in r["cohorts"]})
    out["entries"][-1]["snapshot"]=_seal(snap)
    return monitor._validate(_seal(out),binding,profile)


def self_test(profile):
    from datetime import timedelta
    checks=[]
    def check(label,fn):
        try:ok=fn() is True
        except Exception:ok=False
        checks.append(dict(label=label,status="PASS" if ok else "FAIL"))
    def rejects(fn):
        try:fn()
        except Exception:return True
        return False
    g,at=daily.release.cp.readiness.integrated._load("genesis")
    fresh=daily.release.cp.planner._fresh_fixture;b="capture-brief-fixture";reads=[]
    def t(n):return at+timedelta(seconds=n)
    def mkw(n):return dict(clock=lambda:t(n),access=lambda:True,tests_ok=True)
    def kw(n=0,**ex):return dict(dict(clock=lambda:t(n),access=lambda:True,source_tests_ok=True,tests_ok=True),**ex)
    def read(n):
        reads.append(n);return fresh(g,at,t(n))
    def capture(s,n,fetch=None):
        r=monitor.reserve(s,b,profile,**mkw(n))
        return monitor.complete(r["session"],r["ticket"],b,profile,fetch=fetch or (lambda:read(n)),**mkw(n))
    def v(s,r=None,n=0,bind=b,**ex):return inspect(s,r,bind,profile,**kw(n,**ex))
    def ack(s,r=None,n=0,consent=True,identity=None,**ex):
        return acknowledge(s,r,b,profile,identity or v(s,r,n)["identity"],consent,**kw(n,**ex))
    def nav(s,r,target,n=0,identity=None,**ex):
        return navigation(s,r,b,profile,identity or v(s,r,n)["identity"],target,**kw(n,**ex))
    start=monitor.new(b,profile,**mkw(0));first=capture(start,0);second=capture(first,1)
    first_view=v(first);p=first_view["brief"];q=p["queue"][0];key=daily._key(q)
    n=len(reads);before=deepcopy((first,second,start,g))
    check("Pinned Step262 contract",lambda:contract(profile))
    check("No monitor no advice or scope counts",lambda:v(None)["state"]=="NO MONITOR" and v(None)["brief"] is None)
    check("Monitor tests required",lambda:v(first,source_tests_ok=False)["state"]=="MONITOR TESTS REQUIRED")
    check("Briefing tests required",lambda:v(first,tests_ok=False)["state"]=="TESTS REQUIRED")
    check("Started but no capture has no briefing",lambda:v(start)["state"]=="NOT OBSERVED" and v(start)["brief"] is None)
    check("Real verified genesis scope and lane partition",lambda:first_view["state"]=="VERIFIED" and p["inspection_scopes"]+p["waiting_scopes"]+p["other_scopes"]==17 and p["inspection_lanes"]+p["waiting_lanes"]+p["other_lanes"]==162)
    check("Baseline not a comparison",lambda:p["change"]=="BASELINE ESTABLISHED" and p["changed_scopes"] is None)
    check("Scope inspection worklist preserves actual monitor counts",lambda:p["inspection_scopes"]==p["summary"]["inspection_scopes"] and p["inspection_lanes"]==p["summary"]["inspection_lanes"])
    check("Unknown calendar remains unknown not zero",lambda:all(x["overdue"] is None for x in p["queue"] if x["calendar"]!="VERIFIED GRID"))
    check("Existing source flags and deadlines retained",lambda:all(x["calendar"]==next(z["calendar"] for z in first["entries"][0]["snapshot"]["scopes"] if daily._key(x)==daily._key(z)) for x in p["queue"]))
    check("No new inspection scope chosen automatically",lambda:first_view["can_ack"] and not first_view["can_navigate"] and nav(first,None,key) is None)
    check("Explicit acknowledgment required",lambda:not ack(first,consent=False)["recorded"])
    check("Stale briefing identity cannot acknowledge",lambda:not ack(first,identity="stale")["recorded"])
    record=ack(first);ledger=record["register"];a=v(first,ledger)
    check("Local acknowledgment recorded once",lambda:record["recorded"] and a["acknowledged"] and len(a["records"])==1 and not a["can_ack"])
    check("Duplicate acknowledgment blocked",lambda:not ack(first,ledger)["recorded"] and a["records"][0]["effect"]=="LOCAL_BRIEF_ACK_ONLY")
    check("Exact acknowledged inspection navigation only",lambda:nav(first,ledger,key)==REASONS[q["primary"]][1] and nav(first,ledger,("invalid","scope","Daily")) is None)
    check("Cannot navigate through wait on inspection advisory",lambda:nav(first,ledger,"wait") is None and nav(first,ledger,"gap") is None)
    check("Identity changes after acknowledgment invalidating old click",lambda:nav(first,ledger,key,identity=first_view["identity"]) is None)
    check("New observation needs fresh acknowledgment and cannot use prior token",lambda:v(second,ledger,1)["state"]=="VERIFIED" and not v(second,ledger,1)["acknowledged"] and nav(second,ledger,key,1,identity=a["identity"]) is None)
    check("Second verified comparison reflects unchanged capture fields",lambda:v(second,None,1)["brief"]["changed_scopes"]==0 and v(second,None,1)["brief"]["change"]=="CAPTURE EVIDENCE UNCHANGED")
    check("Inspect never reads or mutates prior capture or records",lambda:(first,second,start,g)==before and len(reads)==n)
    # Synthetic all-known normal waiting branch; every snapshot validated by existing Step262.
    wait=_fixture_wait(first,b,profile);w=v(wait);wr=ack(wait);wl=wr["register"]
    check("Normal grace not escalated",lambda:w["brief"]["advisory"]=="WAIT" and w["brief"]["inspection_scopes"]==0 and w["brief"]["waiting_scopes"]==3)
    check("All 162 lanes still accounted for in wait branch",lambda:w["brief"]["waiting_lanes"]+w["brief"]["other_lanes"]==162)
    check("Wait acknowledgment and navigation only",lambda:wr["recorded"] and nav(wait,wl,"wait")==DESTINATIONS["wait"] and nav(wait,wl,key) is None)
    check("Acknowledgment does not change source window",lambda:v(wait,wl,1)["brief"]["display_until_utc"]==w["brief"]["display_until_utc"])
    check("Expired observation withholds advice but retains historical acknowledgment",lambda:v(wait,wl,181)["state"]=="HISTORICAL" and v(wait,wl,181)["brief"] is None and v(wait,wl,181)["history"][0]["acknowledged_utc"] is not None and nav(wait,wl,"wait",181) is None)
    check("Expired acknowledgment rejected",lambda:not ack(wait,n=181)["recorded"])
    failed=capture(wait,1,lambda:(_ for _ in ()).throw(ValueError("fixture failure")))
    check("Failed latest capture no previous green advice",lambda:v(failed,wl,1)["state"]=="WITHHELD" and v(failed,wl,1)["brief"] is None and not v(failed,wl,1)["can_ack"])
    recovered=_fixture_wait(capture(failed,2),b,profile);rv=v(recovered,wl,2);rr=ack(recovered,wl,2);rl=rr["register"]
    check("Gap distinct from current scope exceptions",lambda:rv["brief"]["advisory"]=="GAP" and rv["brief"]["failed_gap"]==1 and rv["brief"]["inspection_scopes"]==0)
    check("Gap navigation requires current acknowledgment",lambda:nav(recovered,wl,"gap",2) is None and rr["recorded"] and nav(recovered,rl,"gap",2)==monitor.VIEW and nav(recovered,rl,"wait",2) is None)
    # Explicitly simulate a lower revision and simultaneous quality/overdue
    # flags: the production code never manufactures these source values.
    def patch(s,n,changes):
        nxt=_fixture_wait(capture(s,n),b,profile);snap=nxt["entries"][-1]["snapshot"]
        q=snap["scopes"][0];q.update(changes)
        nxt["entries"][-1]["snapshot"]=_seal(snap)
        return monitor._validate(_seal(nxt),b,profile)
    # Raise baseline revision in test-only projection to make decrease possible.
    raised=deepcopy(wait);snap=raised["entries"][-1]["snapshot"];snap["scopes"][0]["revision"]=5;raised["entries"][-1]["snapshot"]=_seal(snap);raised=monitor._validate(_seal(raised),b,profile)
    lower=patch(raised,1,dict(revision=4));lp=v(lower,None,1)["brief"];lr=lp["queue"][0]
    check("Revision decrease triggers scope inspection even with healthy capture status",lambda:lp["advisory"]=="INSPECT" and lp["revision_decrease_scopes"]==1 and lr["primary"]=="REVISION_DECREASE" and lr["prior_revision_delta"]==-1)
    again=patch(lower,2,dict(revision=4));ap=v(again,None,2)["brief"]
    check("Decrease versus original baseline remains visible after unchanged revision",lambda:ap["queue"][0]["prior_revision_delta"]==0 and ap["queue"][0]["baseline_revision_delta"]==-1 and ap["revision_decrease_scopes"]==1)
    held=patch(raised,1,dict(revision=4,health="QUALITY_HOLD",held=True,due=1,overdue=1,
        uncaptured_deadline_utc=(t(1)-timedelta(seconds=1)).isoformat()))
    hp=v(held,None,1)["brief"];h=hp["queue"][0]
    check("Simultaneous hold, revision decrease and overdue appear once",lambda:hp["inspection_scopes"]==1 and h["reasons"]==["QUALITY_HOLD","REVISION_DECREASE","OVERDUE"] and h["primary"]=="QUALITY_HOLD")
    check("Flag counts may overlap, primary counts do not",lambda:sum(x["primary_scopes"] for x in hp["reasons"])==1 and sum(x["flagged_scopes"] for x in hp["reasons"])==3)
    check("Known overdue remains visible under hold",lambda:h["overdue"]==1 and hp["summary"]["known_overdue"]==1)
    check("Wrong account or access revocation withholds",lambda:v(first,bind="foreign")["state"]=="WITHHELD" and v(first,access=lambda:False)["brief"] is None)
    check("Tampered session rejected",lambda:v(dict(first,digest="bad"))["state"]=="WITHHELD")
    bad=deepcopy(ledger);bad["records"][0]["effect"]="APPROVED";bad=_seal(bad)
    check("Resealed invalid acknowledgment withheld without action",lambda:v(first,bad)["register"]=="WITHHELD" and not v(first,bad)["can_ack"] and not v(first,bad)["can_navigate"])
    bad=deepcopy(ledger);bad["records"][0]["acknowledged_utc"]=t(2).isoformat();bad=_seal(bad)
    check("Acknowledgment after newer observation rejected",lambda:v(second,bad,2)["register"]=="WITHHELD")
    check("Wrong session register cannot transfer",lambda:v(raised,wl)["register"]=="WITHHELD" and session_tag(first,b,profile,**kw())!=session_tag(monitor.new(b,profile,**mkw(0)),b,profile,**kw()))
    stopped=monitor.stop(first,b,profile,**mkw(1))
    check("Stopped monitor leaves historical register only",lambda:v(stopped,ledger,1)["state"]=="HISTORICAL" and not v(stopped,ledger,1)["can_navigate"])
    check("No raw account or execution authority in briefing",lambda:g["ref"] not in str(a) and b not in str(a) and a["execution"]=="DISABLED")
    cg,ct=daily.release.cp.readiness.integrated._load("current")
    opts=dict(clock=lambda:ct,access=lambda:True,tests_ok=True)
    r=monitor.reserve(monitor.new(b,profile,**opts),b,profile,**opts)
    current=monitor.complete(r["session"],r["ticket"],b,profile,fetch=lambda:cg,**opts)
    view=inspect(current,None,b,profile,source_tests_ok=True,**opts)
    check("Independent recorded current fixture verifies full scope partition",lambda:view["state"]=="VERIFIED" and view["brief"]["inspection_scopes"]+view["brief"]["waiting_scopes"]+view["brief"]["other_scopes"]==17)
    return checks

SELF_TEST_COUNT=43
