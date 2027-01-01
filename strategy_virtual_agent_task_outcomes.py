"""Step249: close the supervised research loop without acquiring authority.

Consumes only a validated Step248 accepted receipt from the currently bound
desk session. Local outcomes describe wait acknowledgment or a human's own
attestation, not source verification or an investment decision. One separately
reserved, read-only follow-up per recorded receipt may compare fresh diagnostic
identity; it never claims a task is resolved or updates the original plan.
"""
from __future__ import annotations
from copy import deepcopy
from datetime import timedelta
import strategy_virtual_agent_task_planner as planner

router,wb,runtime,risk,selection,readiness,rr=(planner.router,planner.wb,planner.runtime,planner.risk,planner.selection,planner.readiness,planner.rr)
VERSION="STEP249_RESEARCH_TASK_OUTCOMES_V1"
PINNED_PLANNER="6890357a0a2cbfd1b0599abf5d0a40d2d269e678de990114c4d0da68a568f84b"
CAP=20
OUTCOMES={
    "WAIT_RECORDED":"Verified wait acknowledgment recorded",
    "DEFERRED":"Operator deferred inspection",
    "INSPECTED_FOLLOW_UP":"Operator reports inspection; follow-up needed",
    "INSPECTED_NO_FOLLOW_UP":"Operator reports inspection; no further inspection requested"
}
IDENTITY_KEYS=("coverage","registry_count","route_partition_digest","next_route","evidence_digest")
def _policy():
    return risk.digest(dict(version=VERSION,planner=PINNED_PLANNER,cap=CAP,outcomes=OUTCOMES,
        comparison=list(IDENTITY_KEYS),read_seconds=runtime.CONFIG["cycle_seconds"],
        retention="bound desk session only",authority="LOCAL_OUTCOME_ATTESTATION_AND_READ_ONLY_COMPARISON",
        execution="DISABLED"))
POLICY_ID=_policy()
def contract(profile):
    try:return _policy()==POLICY_ID and planner.POLICY_ID==PINNED_PLANNER and planner.contract(profile)
    except Exception:return False
def _seal(s):return wb._seal(s)
def _stamp(s):return wb._stamp(s)
def _at(clock):return wb._at(clock)
def _hex(x):return wb.replay._hex(x)
def _int(x,lo,hi):return type(x) is int and lo<=x<=hi
def _identity(p):
    return dict(coverage=deepcopy(p["coverage"]),registry_count=p["registry_count"],
                route_partition_digest=risk.digest(p["routes"]),next_route=p["next_route"],evidence_digest=p["evidence_digest"])
def _identity_valid(i):
    return (type(i) is dict and set(i)==set(IDENTITY_KEYS) and runtime._research_valid(i["coverage"])
            and _int(i["registry_count"],0,wb.replay.CAP-1) and i["next_route"] in router.ROUTES
            and _hex(i["route_partition_digest"]) and _hex(i["evidence_digest"]))
def _session_tag(rt):
    return risk.digest(dict(session=rt["session_id"],account=rt["account_tag"],profile=rt["profile_id"]))
def _candidate(s,profile,clock,access):
    """Historical accepted receipt can be logged only during its original
    30-minute active planning session; expiry never renews navigation authority."""
    if not contract(profile) or not runtime._allowed(access) or s is None:raise ValueError("Access or source unavailable")
    planner._validate(s)
    st=planner.inspect(s,profile,clock=clock,access=access)
    if st["state"] not in (*runtime.ACTIVE,"LIMIT_REACHED") or s["decision"] not in ("APPROVED","OPENED"):
        raise ValueError("No accepted active-session receipt")
    d=s["draft"];r=s["receipt"];p=s["router"]["plan"];rt=s["router"]["workbench"]["runtime"]
    now=_at(clock);approved=_stamp(r["approved_utc"]);expires=_stamp(r["expires_utc"])
    if not approved<=now<_stamp(rt["expires_utc"]):raise ValueError("Receipt chronology")
    event="WAIT_ACKNOWLEDGED" if d["kind"]=="WAIT" else "HANDOFF_VERIFIED"
    tail=s["audit"][-(3 if s["decision"]=="OPENED" else 2):]
    expected=[("PLAN_PREPARED",r["prepared_cycle"]), (event,r["verified_cycle"])]
    if s["decision"]=="OPENED":expected.append(("HANDOFF_OPENED",r["verified_cycle"]))
    if [(x["outcome"],x["cycle"]) for x in tail]!=expected or any(x["route"]!=d["route"] for x in tail):
        raise ValueError("Receipt audit sequence differs")
    if tail[0]["reason"]!="OK" or tail[1]["reason"]!="OK" or not _stamp(tail[0]["at"])<=approved<=_stamp(tail[1]["at"])<=now:
        raise ValueError("Receipt audit chronology differs")
    opened=tail[2]["at"] if len(tail)==3 else None
    if opened is not None and (tail[2]["reason"]!="OPENED" or not _stamp(tail[1]["at"])<=_stamp(opened)<expires or _stamp(opened)>now):
        raise ValueError("Navigation audit differs")
    c=_seal(dict(receipt_digest=r["digest"],draft_digest=d["digest"],verified_route_digest=p["digest"],
                 session_tag=_session_tag(rt),source_session_expires_utc=rt["expires_utc"],approved_utc=r["approved_utc"],
                 original_expires_utc=r["expires_utc"],opened_utc=opened,prepared_cycle=r["prepared_cycle"],
                 verified_cycle=r["verified_cycle"],kind=d["kind"],route=d["route"],lanes=d["lanes"],scopes=d["scopes"],
                 identity=_identity(p),execution="DISABLED"))
    _candidate_valid(c)
    return c
def _candidate_valid(c):
    if (type(c) is not dict or set(c)!={"receipt_digest","draft_digest","verified_route_digest","session_tag","source_session_expires_utc",
        "approved_utc","original_expires_utc","opened_utc","prepared_cycle","verified_cycle","kind","route","lanes","scopes","identity","execution","digest"}
        or _seal(c)!=c or not all(_hex(c[k]) for k in ("receipt_digest","draft_digest","verified_route_digest","session_tag"))
        or not _identity_valid(c["identity"]) or c["identity"]["next_route"]!=c["route"] or c["route"] not in router.ROUTES
        or c["kind"]!=("WAIT" if c["route"]=="WAIT" else "INSPECT") or c["execution"]!="DISABLED"
        or not _int(c["prepared_cycle"],1,runtime.CONFIG["max_cycles"]-1) or c["verified_cycle"]!=c["prepared_cycle"]+1
        or not _int(c["verified_cycle"],2,runtime.CONFIG["max_cycles"]) or not _int(c["lanes"],1,162)
        or not _int(c["scopes"],1,min(c["lanes"],17))
        or not _stamp(c["approved_utc"])<_stamp(c["original_expires_utc"])<=_stamp(c["source_session_expires_utc"])
        or (c["opened_utc"] is not None and not _stamp(c["approved_utc"])<=_stamp(c["opened_utc"])<_stamp(c["original_expires_utc"]))):
        raise ValueError("Outcome source differs")
    return c
def _options(c):
    if c["kind"]=="WAIT":return ("WAIT_RECORDED",)
    if c["opened_utc"] is None:return ("DEFERRED",)
    return ("INSPECTED_FOLLOW_UP","INSPECTED_NO_FOLLOW_UP","DEFERRED")
def _same_source(a,b):
    # Optional opening of the approved view after logging a wait/defer does
    # not replace the receipt or its immutable comparison baseline.
    return {k:v for k,v in a.items() if k not in ("opened_utc","digest")}=={k:v for k,v in b.items() if k not in ("opened_utc","digest")}
def _changes(before,after):
    if not _identity_valid(before) or not _identity_valid(after):raise ValueError("Invalid diagnostic identity")
    return [k for k in IDENTITY_KEYS if before[k]!=after[k]]
def _validate(s):
    if (type(s) is not dict or set(s)!={"version","policy_id","profile_id","rows","digest"} or s["version"]!=VERSION
        or s["policy_id"]!=POLICY_ID or not _hex(s["profile_id"]) or _seal(s)!=s or type(s["rows"]) is not list or len(s["rows"])>CAP):
        raise ValueError("Outcome register differs")
    seen=set();previous=None
    for e in s["rows"]:
        if type(e) is not dict or set(e)!={"source","outcome","recorded_utc","window","followup"}:raise ValueError("Outcome row differs")
        c=_candidate_valid(e["source"]);at=_stamp(e["recorded_utc"])
        if c["receipt_digest"] in seen or e["outcome"] not in _options(c) or not _stamp(c["approved_utc"])<=at<_stamp(c["source_session_expires_utc"]) or (previous and at<previous):
            raise ValueError("Outcomes duplicate or chronology differs")
        if c["opened_utc"] and _stamp(c["opened_utc"])>at:raise ValueError("Outcome predates opening")
        if e["window"]!=("WITHIN_ORIGINAL_WINDOW" if at<_stamp(c["original_expires_utc"]) else "HISTORICAL_ONLY"):raise ValueError("Window differs")
        seen.add(c["receipt_digest"]);previous=at
        f=e["followup"]
        if f is None:continue
        if (type(f) is not dict or set(f)!={"state","ticket","started_utc","finished_utc","reason","identity","changed"}
            or not _hex(f["ticket"]) or f["ticket"]!=risk.digest(dict(receipt=c["receipt_digest"],started=f["started_utc"],policy=POLICY_ID))
            or not at<=_stamp(f["started_utc"])<_stamp(c["source_session_expires_utc"])):raise ValueError("Follow-up identity differs")
        if f["state"]=="RESERVED":
            if f["reason"]!="PENDING" or any(f[k] is not None for k in ("finished_utc","identity","changed")):raise ValueError("Reservation differs")
        elif f["state"]=="WITHHELD":
            if f["reason"]!="UNVERIFIED" or f["identity"] is not None or f["changed"] is not None or not _stamp(f["started_utc"])<=_stamp(f["finished_utc"]):raise ValueError("Withheld read differs")
        elif f["state"] in ("UNCHANGED","CHANGED"):
            if (f["reason"]!="VERIFIED" or not _stamp(f["started_utc"])<=_stamp(f["finished_utc"])<_stamp(c["source_session_expires_utc"])
                or _stamp(f["finished_utc"])-_stamp(f["started_utc"])>timedelta(seconds=runtime.CONFIG["cycle_seconds"])
                or f["changed"]!=_changes(c["identity"],f["identity"]) or (f["state"]=="CHANGED")!=bool(f["changed"])):
                raise ValueError("Comparison differs")
        else:raise ValueError("Unknown follow-up state")
    return s

def new(profile,*,access=lambda:False):
    if not contract(profile) or not runtime._allowed(access):return None
    return _seal(dict(version=VERSION,policy_id=POLICY_ID,profile_id=risk.digest(profile),rows=[]))

def inspect(s,source,profile,*,clock=selection.z.now_utc,access=lambda:False):
    out=dict(valid=False,candidate=None,options=[],record_allowed=False,followup_allowed=False,rows=[],entry=None,
             source_status="UNAVAILABLE",execution="DISABLED")
    if s is None or not runtime._allowed(access):return out
    try:
        _validate(s)
        if not contract(profile) or s["profile_id"]!=risk.digest(profile):return out
        now=_at(clock)
        if s["rows"] and now<_stamp(s["rows"][-1]["recorded_utc"]):return out
        out.update(valid=True,rows=deepcopy(s["rows"]))
        c=_candidate(source,profile,clock,access)
        out.update(candidate=c,options=list(_options(c)),source_status="OPENED" if c["opened_utc"] else "ACCEPTED")
        e=next((x for x in s["rows"] if x["source"]["receipt_digest"]==c["receipt_digest"]),None)
        out.update(entry=deepcopy(e),record_allowed=e is None and len(s["rows"])<CAP,
                   followup_allowed=bool(e and e["followup"] is None and _same_source(e["source"],c)))
    except Exception:pass
    return out

def record(s,source,profile,candidate_digest,outcome,consent,*,clock=selection.z.now_utc,access=lambda:False):
    st=inspect(s,source,profile,clock=clock,access=access)
    if consent is not True or not st["record_allowed"] or st["candidate"]["digest"]!=candidate_digest or outcome not in st["options"]:
        return dict(state=s,recorded=False)
    c=st["candidate"];at=_at(clock)
    if not runtime._allowed(access) or not _stamp(c["approved_utc"])<=at<_stamp(c["source_session_expires_utc"]):return dict(state=s,recorded=False)
    ns=deepcopy(s)
    ns["rows"].append(dict(source=c,outcome=outcome,recorded_utc=at.isoformat(),
        window="WITHIN_ORIGINAL_WINDOW" if at<_stamp(c["original_expires_utc"]) else "HISTORICAL_ONLY",followup=None))
    ns=_seal(ns);_validate(ns);return dict(state=ns,recorded=True)

def reserve(s,source,profile,receipt_digest,*,clock=selection.z.now_utc,access=lambda:False):
    st=inspect(s,source,profile,clock=clock,access=access)
    if not st["followup_allowed"] or st["candidate"]["receipt_digest"]!=receipt_digest:return dict(state=s,ticket=None)
    at=_at(clock);c=st["candidate"]
    if not runtime._allowed(access) or not _stamp(st["entry"]["recorded_utc"])<=at<_stamp(c["source_session_expires_utc"]):return dict(state=s,ticket=None)
    ns=deepcopy(s);e=next(x for x in ns["rows"] if x["source"]["receipt_digest"]==receipt_digest)
    ticket=risk.digest(dict(receipt=receipt_digest,started=at.isoformat(),policy=POLICY_ID))
    e["followup"]=dict(state="RESERVED",ticket=ticket,started_utc=at.isoformat(),finished_utc=None,reason="PENDING",identity=None,changed=None)
    ns=_seal(ns);_validate(ns);return dict(state=ns,ticket=ticket)

def complete(s,source,profile,ticket,*,fetch,registry_factory,clock=selection.z.now_utc,access=lambda:False):
    """Complete a locally reserved read once. UI stores reservation before
    the call; an interrupted reservation stays consumed, never auto-retried."""
    try:_validate(s)
    except Exception:return s
    ns=deepcopy(s)
    matches=[e for e in ns["rows"] if e["followup"] and e["followup"]["state"]=="RESERVED" and e["followup"]["ticket"]==ticket]
    if len(matches)!=1:return s
    e=matches[0];f=e["followup"];c=e["source"];started=_stamp(f["started_utc"])
    result=None;changed=None;state="WITHHELD";reason="UNVERIFIED"
    def boundary():
        now=_at(clock)
        if (not runtime._allowed(access) or not contract(profile) or s["profile_id"]!=risk.digest(profile)
            or not started<=now<_stamp(c["source_session_expires_utc"]) or now-started>timedelta(seconds=runtime.CONFIG["cycle_seconds"])):
            raise ValueError("Follow-up boundary differs")
        return now
    def identity(saved,ref,now,count):
        m=rr.report(saved,ref,now=now);coverage=wb.aggregate._check_catalog(selection._catalog(m))
        if m["batch_state"]!="VERIFIED" or not read_start<=_stamp(m["source_read_started_utc"])<=_stamp(saved["finished"])<=now:
            raise ValueError("Fresh verified source unavailable")
        routes=router._partition(m["lanes"],coverage)
        data=_identity(dict(coverage=coverage,registry_count=count,routes=routes,next_route=next(r["route"] for r in routes if r["lanes"]),evidence_digest=risk.digest(m["lanes"])))
        if not _identity_valid(data) or now>=_stamp(m["expires_utc"]):raise ValueError("Evidence expired")
        return data,_stamp(m["expires_utc"])
    try:
        current=_candidate(source,profile,clock,access)
        if not _same_source(c,current):raise ValueError("Exact linked receipt changed")
        rt=source["router"]["workbench"]["runtime"]
        read_start=boundary();saved=fetch()
        now=boundary();ref=saved["ref"]
        if runtime._tag(ref,rt["session_id"])!=rt["account_tag"]:raise ValueError("Account identity changed")
        before,before_expiry=identity(saved,ref,now,c["identity"]["registry_count"])
        boundary();reg=wb.replay.read_registry(registry_factory(),ref,None,clock=clock,access=access)
        now=boundary()
        if reg["registered"] is not True or not _int(reg["count"],0,wb.replay.CAP-1) or now>=_stamp(reg["server_at"])+timedelta(seconds=readiness.TTL_SECONDS):
            raise ValueError("Registry unavailable")
        after,after_expiry=identity(saved,ref,now,reg["count"])
        if any(before[k]!=after[k] for k in IDENTITY_KEYS if k!="registry_count"):raise ValueError("Evidence changed during read")
        finished=boundary()
        if finished>=min(before_expiry,after_expiry,_stamp(reg["server_at"])+timedelta(seconds=readiness.TTL_SECONDS)):
            raise ValueError("Source or registry expired")
        changed=_changes(c["identity"],after);result=after;state="CHANGED" if changed else "UNCHANGED";reason="VERIFIED"
    except Exception:
        try:finished=max(started,_at(clock))
        except Exception:finished=started
    f.update(state=state,finished_utc=finished.isoformat(),reason=reason,identity=result,changed=changed)
    ns=_seal(ns);_validate(ns);return ns

def self_test(profile):
    """Existing real verified fixtures; synthetic WAIT projection only for pure local classification."""
    checks=[]
    def check(label,fn):
        try:ok=fn() is True
        except Exception:ok=False
        checks.append(dict(label=label,status="PASS" if ok else "FAIL"))
    g,at=readiness.integrated._load("genesis");later=at+timedelta(seconds=1);fresh=planner._fresh_fixture(g,at,later)
    future=later+timedelta(seconds=1);future_source=planner._fresh_fixture(g,at,future)
    allow=lambda:True
    def args(source=g,t=at,count=0,registered=True,**kw):
        reads=[];db=wb._FixtureRegistry(source["ref"],t,count=count,registered=registered)
        def fetch():reads.append(1);return source
        a=dict(fetch=fetch,registry_factory=lambda:db,clock=lambda:t,access=allow);a.update(kw)
        return a,reads,db
    a,_,_=args();initial=planner.initialize(profile,**a)["state"];pending=planner.prepare(initial,profile,**a)["state"]
    a,_,_=args(fresh,later);approved=planner.review(pending,profile,pending["draft"]["digest"],True,**a)["state"]
    opened=planner.open_handoff(approved,profile,approved["receipt"]["digest"],clock=lambda:later,access=allow)["state"]
    empty=new(profile,access=allow)
    def stat(state=empty,source=opened,t=later,**kw):
        a=dict(clock=lambda:t,access=allow);a.update(kw);return inspect(state,source,profile,**a)
    c=stat()["candidate"];receipt=c["receipt_digest"]
    def log(state=empty,source=opened,t=later,outcome="INSPECTED_FOLLOW_UP",consent=True,digest=None,**kw):
        a=dict(clock=lambda:t,access=allow);a.update(kw)
        return record(state,source,profile,c["digest"] if digest is None else digest,outcome,consent,**a)
    logged=log()["state"];e=logged["rows"][0]
    reserved=reserve(logged,opened,profile,receipt,clock=lambda:future,access=allow)
    ticket=reserved["ticket"];reservation=reserved["state"]
    def finish(state=reservation,source=opened,saved=future_source,t=future,count=0,registered=True,key=ticket,**kw):
        a,reads,db=args(saved,t,count=count,registered=registered,**kw)
        return complete(state,source,profile,key,**a),reads,db
    same,sr,sd=finish();different,dr,dd=finish(count=1)
    invalid=deepcopy(future_source);invalid["ref"]="f"*64
    denied,br,bd=finish(saved=invalid);unregistered,ur,ud=finish(registered=False)
    stale,_,_=finish(saved=g)
    historical=log(t=_stamp(c["original_expires_utc"]))["state"]
    # WAIT classification has no inspection choices even after optional navigation.
    wait=_seal(dict(c,kind="WAIT",route="WAIT",identity=dict(c["identity"],next_route="WAIT"),lanes=162,scopes=17))
    check("Pinned Step248 and earlier research contracts",lambda:contract(profile))
    check("Empty register is session-local, no research data",lambda:empty["rows"]==[] and stat(empty,None)["valid"])
    check("No access means no register or visible rows",lambda:new(profile,access=lambda:False) is None and stat(logged,access=lambda:False)["rows"]==[])
    check("Prepared but unapproved plan cannot be logged",lambda:stat(empty,pending)["candidate"] is None and not stat(empty,pending)["record_allowed"])
    check("Exact approved receipt loaded without any source read",lambda:stat(empty,approved)["source_status"]=="ACCEPTED" and stat()["source_status"]=="OPENED")
    check("Approved but unopened inspection supports defer only",lambda:stat(empty,approved)["options"]==["DEFERRED"])
    check("Opened inspection supports attested outcomes, not verified result",lambda:stat()["options"]==["INSPECTED_FOLLOW_UP","INSPECTED_NO_FOLLOW_UP","DEFERRED"])
    check("WAIT admits acknowledgment only",lambda:_candidate_valid(wait)==wait and _options(wait)==("WAIT_RECORDED",))
    check("Human consent must equal explicit boolean true",lambda:all(not log(consent=x)["recorded"] for x in (False,None,1,"yes")))
    check("Exact candidate digest required",lambda:not log(digest="f"*64)["recorded"])
    check("Unopened view cannot claim human inspection",lambda:not log(source=approved,digest=stat(empty,approved)["candidate"]["digest"])["recorded"])
    check("Actual opened inspection can be locally attested",lambda:e["outcome"]=="INSPECTED_FOLLOW_UP" and e["window"]=="WITHIN_ORIGINAL_WINDOW" and e["followup"] is None)
    check("One local outcome per exact receipt",lambda:not log(state=logged)["recorded"] and not stat(logged)["record_allowed"])
    check("Expired receipt retains historical-only attestation in original session",lambda:historical["rows"][0]["window"]=="HISTORICAL_ONLY")
    check("Expired planning session cannot ingest a receipt",lambda:stat(empty,opened,t=_stamp(c["source_session_expires_utc"]))["candidate"] is None)
    check("Stopped planning session cannot ingest a receipt",lambda:stat(empty,planner.stop(opened,clock=lambda:later))["candidate"] is None)
    check("Changed navigation audit rejected even with recomputed checksum",lambda:stat(empty,planner._seal(dict(opened,audit=opened["audit"][:-1])))["candidate"] is None)
    check("Missing source preserves local historical log but disables follow-up",lambda:len(stat(logged,None)["rows"])==1 and not stat(logged,None)["followup_allowed"])
    check("Reserve only exact recorded linked receipt",lambda:ticket is not None and reserve(logged,pending,profile,receipt,clock=lambda:future,access=allow)["ticket"] is None)
    check("Reserved read is one-use; interrupted attempt cannot be reserved again",lambda:reservation["rows"][0]["followup"]["state"]=="RESERVED" and reserve(reservation,opened,profile,receipt,clock=lambda:future,access=allow)["ticket"] is None)
    check("Incorrect receipt cannot reserve a read",lambda:reserve(logged,opened,profile,"f"*64,clock=lambda:future,access=allow)["ticket"] is None)
    check("Invalid ticket does not cause external read",lambda:finish(key="f"*64)[1]==[])
    check("Matching fresh source and registry yields unchanged",lambda:same["rows"][0]["followup"]["state"]=="UNCHANGED" and sr==[1] and sd.reads==1)
    check("Different registry count yields changed without claiming task closure",lambda:different["rows"][0]["followup"]["state"]=="CHANGED" and different["rows"][0]["followup"]["changed"]==["registry_count"] and dr==[1] and dd.reads==1)
    check("Same totals with changed lane diagnostic digest is detected",lambda:_changes(c["identity"],dict(c["identity"],evidence_digest="f"*64))==["evidence_digest"])
    check("Changed route partition identified independently of total coverage",lambda:_changes(c["identity"],dict(c["identity"],route_partition_digest="f"*64))==["route_partition_digest"])
    check("Account mismatch blocks before registry read",lambda:denied["rows"][0]["followup"]["state"]=="WITHHELD" and br==[1] and bd.reads==0)
    check("Unregistered replay registry withholds observation",lambda:unregistered["rows"][0]["followup"]["state"]=="WITHHELD" and ur==[1] and ud.reads==1)
    check("Old read timestamp withholds observation",lambda:stale["rows"][0]["followup"]["state"]=="WITHHELD")
    check("Missing or changed planning receipt withholds before source read",lambda:finish(source=pending)[0]["rows"][0]["followup"]["state"]=="WITHHELD" and finish(source=pending)[1]==[])
    check("Access loss withholds before source read",lambda:finish(access=lambda:False)[1]==[] and finish(access=lambda:False)[0]["rows"][0]["followup"]["state"]=="WITHHELD")
    check("Completed follow-up cannot be retried",lambda:finish(state=same)[1]==[] and not stat(same)["followup_allowed"])
    check("Follow-up does not consume Step248 navigation or mutate planner",lambda:opened["receipt"]["digest"]==receipt and opened["decision"]=="OPENED" and len(opened["router"]["workbench"]["runtime"]["history"])==2)
    check("Follow-up never persists account, raw lane ID, economics or model request",lambda:g["ref"] not in str(same) and "btc-4h-baseline-bullish" not in str(same) and "net_pct" not in str(same) and opened["router"]["workbench"]["attempts"]==[])
    check("Tampered local outcome withheld even if outer digest recomputed",lambda:not stat(_seal(dict(logged,rows=[dict(e,outcome="LIVE_ORDER")])))["valid"])
    check("Tampered comparison cannot masquerade as unchanged",lambda:not stat(_seal(dict(different,rows=[dict(different["rows"][0],followup=dict(different["rows"][0]["followup"],state="UNCHANGED"))])))["valid"])
    check("Session cap rejects duplicate outcomes and excessive register",lambda:not stat(_seal(dict(logged,rows=[e]*(CAP+1))))["valid"])
    return checks

SELF_TEST_COUNT=37
