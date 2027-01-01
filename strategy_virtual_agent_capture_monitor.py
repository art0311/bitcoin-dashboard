"""Step262 — read-only scope-level capture exception monitor.

One manual Step261 verification per reservation; independent local session.
Compare registered scope identities, revisions and observed counts, not scheduler
runs or strategy performance. No repair, retiming, review, model, or broker I/O.
"""
from __future__ import annotations
from copy import deepcopy
from datetime import timedelta
from secrets import token_hex
import strategy_virtual_agent_daily_operations as daily

risk,runtime,selection,br=daily.risk,daily.runtime,daily.selection,daily.br
VERSION="STEP262_CAPTURE_EXCEPTION_MONITOR_V1"
VIEW="Capture exception monitor"
PINNED_DAILY="629204d7fc68a35c1383d7de1bb3611880e204b38813f7e114393bf9c7760a8a"
MAX_ATTEMPTS=10
SESSION_SECONDS=1800
# First applicable operational category. Preserve underlying calendar and health
# separately; overlapping flags must never multiply scope or lane counts.
CATEGORIES={
    "QUALITY_HOLD":("Inspect persisted quality hold","Research operations","Inspect recorded input-quality evidence. Do not reset, skip or retry."),
    "TIMING_UNVERIFIED":("Inspect unverified timing","Research capture backlog","Calendar, timestamp or due count unavailable. No assumed deadline or overdue zero."),
    "OVERDUE":("Inspect overdue capture","Research capture backlog","Inspect the recorded pending interval; not a scheduler failure diagnosis."),
    "SOURCE_EXCEPTION":("Inspect recorded capture status","Research operations","Recorded health requires inspection; do not infer a deadline breach."),
    "DUE_GRACE":("Due inside grace","Research capture backlog","Await registered deadline or new capture evidence. No recovery action required by this observation."),
    "GRID_COMPLETE":("Registered grid complete","Research evidence progress","No next registered capture slot. Research review and qualification remain separate."),
    "AWAITING_FIRST":("Awaiting first registered observation","Research evidence progress","Await the recorded eligibility time; no capture dispatch."),
    "CURRENT":("Current","Research evidence progress","No due observations in this recorded snapshot.")
}
INSPECT=frozenset(("QUALITY_HOLD","TIMING_UNVERIFIED","OVERDUE","SOURCE_EXCEPTION"))
def _policy():
    return risk.digest(dict(version=VERSION,dependency=PINNED_DAILY,session_seconds=SESSION_SECONDS,max_attempts=MAX_ATTEMPTS,
        categories=list(CATEGORIES.items()),inspect=sorted(INSPECT),authority="EXPLICIT_READ_ONLY_SCOPE_COMPARISON",execution="DISABLED"))
POLICY_ID=_policy()
def contract(profile):
    try:return _policy()==POLICY_ID and daily.POLICY_ID==PINNED_DAILY and daily.contract(profile)
    except Exception:return False
def _seal(s):return br._seal(s)
def _stamp(v):return daily._stamp(v)
def _at(clock):return br._at(clock)
def _hex(v):return type(v) is str and len(v)==64 and all(c in "0123456789abcdef" for c in v)
def _tag(binding,nonce):
    if type(binding) is not str or not binding or len(binding)>1024:raise ValueError("Account binding")
    return risk.digest(dict(purpose=VERSION,binding=binding,session=nonce))
def _source_tag(ref,nonce):
    if type(ref) is not str or not ref or len(ref)>4096:raise ValueError("Source identity")
    return risk.digest(dict(purpose=VERSION,source=ref,session=nonce))
def _category(q):
    if q["held"] or q["health"]=="QUALITY_HOLD":return "QUALITY_HOLD"
    if q["calendar"]!="VERIFIED GRID" or q["due"] is None or q["overdue"] is None or q["health"]=="CALENDAR_UNVERIFIED":
        return "TIMING_UNVERIFIED"
    if q["overdue"]>0:return "OVERDUE"
    if q["health"]=="DELAYED":return "SOURCE_EXCEPTION"
    if q["due"]>0:return "DUE_GRACE"
    if q["finite_grid_complete"]:return "GRID_COMPLETE"
    if q["health"]=="AWAITING_FIRST_BAR":return "AWAITING_FIRST"
    return "CURRENT"
def _summary(snap):
    rows=[]
    for q in snap["scopes"]:
        k=_category(q);row={a:q[a] for a in ("cohort","asset","frame","lanes","health","calendar","revision","due","overdue","held",
            "next_uncaptured_utc","uncaptured_deadline_utc","next_future_utc")}
        row["category"]=k;row["capture_route_lanes"]=q["route_counts"]["CAPTURE"]
        row["within_grace"]=q["due"]-q["overdue"] if q["due"] is not None and q["overdue"] is not None else None
        rows.append(row)
    rows.sort(key=lambda r:(list(CATEGORIES).index(r["category"]),daily._key(r)))
    cat=[dict(category=k,scopes=sum(r["category"]==k for r in rows),lanes=sum(r["lanes"] for r in rows if r["category"]==k)) for k in CATEGORIES]
    deadlines=[_stamp(r["uncaptured_deadline_utc"]) for r in rows if r["due"] is not None and r["due"]>0 and r["overdue"]==0 and r["uncaptured_deadline_utc"]]
    # A known overdue count is only a lower bound over unverified calendars.
    return dict(rows=rows,categories=cat,scopes=len(rows),lanes=sum(r["lanes"] for r in rows),
        inspection_scopes=sum(r["category"] in INSPECT for r in rows),inspection_lanes=sum(r["lanes"] for r in rows if r["category"] in INSPECT),
        grace_scopes=sum(r["within_grace"] is not None and r["within_grace"]>0 for r in rows),
        overdue_scopes=sum(r["overdue"] is not None and r["overdue"]>0 for r in rows),
        known_overdue=sum(r["overdue"] or 0 for r in rows),unknown_overdue_scopes=sum(r["overdue"] is None for r in rows),
        known_due=sum(r["due"] or 0 for r in rows),unknown_due_scopes=sum(r["due"] is None for r in rows),
        held_scopes=sum(r["held"] or r["health"]=="QUALITY_HOLD" for r in rows),
        capture_route_lanes=sum(r["capture_route_lanes"] for r in rows),
        earliest_grace_deadline=min(deadlines).isoformat() if deadlines else None)
def _changes(a,b):
    before={daily._key(r):r for r in _summary(a["snapshot"])["rows"]}
    after={daily._key(r):r for r in _summary(b["snapshot"])["rows"]}
    if set(before)!=set(after):raise ValueError("Scope roster changed")
    rows=[]
    for key in sorted(before):
        x,y=before[key],after[key]
        if x["lanes"]!=y["lanes"]:raise ValueError("Scope lane count changed")
        def delta(k):return y[k]-x[k] if x[k] is not None and y[k] is not None else None
        if y["revision"]<x["revision"]:state="REVISION DECREASED"
        elif y["category"] in INSPECT and x["category"] not in INSPECT:state="NEW INSPECTION CATEGORY"
        elif y["category"] not in INSPECT and x["category"] in INSPECT:state="INSPECTION CATEGORY ABSENT"
        elif y["category"]!=x["category"]:state="CATEGORY CHANGED"
        elif any(x[k]!=y[k] for k in ("revision","due","overdue","held","health","calendar","next_uncaptured_utc","uncaptured_deadline_utc","next_future_utc","capture_route_lanes")):state="EVIDENCE CHANGED"
        else:state="UNCHANGED"
        rows.append(dict(cohort=key[0],asset=key[1],frame=key[2],lanes=x["lanes"],before=x["category"],after=y["category"],
            prior_revision=x["revision"],revision=y["revision"],revision_delta=delta("revision"),
            prior_due=x["due"],due=y["due"],due_delta=delta("due"),prior_overdue=x["overdue"],overdue=y["overdue"],
            overdue_delta=delta("overdue"),state=state))
    return dict(from_attempt=a["attempt"],to_attempt=b["attempt"],gap=b["attempt"]-a["attempt"]-1,rows=rows,
        changed_scopes=sum(r["state"]!="UNCHANGED" for r in rows),revision_decreases=sum(r["revision_delta"]<0 for r in rows),
        revision_advances=sum(r["revision_delta"]>0 for r in rows),new_inspections=sum(r["after"] in INSPECT and r["before"] not in INSPECT for r in rows),
        absent_inspections=sum(r["after"] not in INSPECT and r["before"] in INSPECT for r in rows))
def _validate(s,binding,profile):
    if (type(s) is not dict or set(s)!={"version","policy_id","session_id","account_tag","profile_id","source_tag","created_utc","expires_utc","stopped_utc","entries","execution","digest"}
        or s["version"]!=VERSION or s["policy_id"]!=POLICY_ID or s["execution"]!="DISABLED" or _seal(s)!=s
        or not _hex(s["session_id"]) or s["account_tag"]!=_tag(binding,s["session_id"]) or s["profile_id"]!=risk.digest(profile)
        or s["source_tag"] is not None and not _hex(s["source_tag"])):raise ValueError("Session identity")
    start,expiry=_stamp(s["created_utc"]),_stamp(s["expires_utc"])
    if expiry!=start+timedelta(seconds=SESSION_SECONDS):raise ValueError("Session window")
    if type(s["entries"]) is not list or len(s["entries"])>MAX_ATTEMPTS:raise ValueError("Attempt cap")
    last=start;verified=0;seen=set()
    for i,e in enumerate(s["entries"],1):
        if (type(e) is not dict or set(e)!={"attempt","status","reason","started_utc","finished_utc","reservation","snapshot","source_tag"}
            or type(e["attempt"]) is not int or e["attempt"]!=i or not _hex(e["reservation"]) or e["reservation"] in seen):
            raise ValueError("Attempt identity")
        seen.add(e["reservation"]);t=_stamp(e["started_utc"])
        if not last<=t<expiry:raise ValueError("Attempt sequence")
        if e["status"]=="RESERVED":
            if i!=len(s["entries"]) or e["reason"]!="RESERVED" or any(e[k] is not None for k in ("finished_utc","snapshot","source_tag")):raise ValueError("Reservation")
            last=t;continue
        f=_stamp(e["finished_utc"]);snap=e["snapshot"]
        if f<t:raise ValueError("Completion time")
        last=f
        if e["status"]=="VERIFIED":
            if e["reason"]!="OK" or s["source_tag"] is None or e["source_tag"]!=s["source_tag"]:raise ValueError("Source identity")
            daily._validate(snap,binding,profile)
            if not t<=_stamp(snap["started_utc"])<=_stamp(snap["finished_utc"])<=f<min(expiry,_stamp(snap["expires_utc"])):raise ValueError("Snapshot window")
            verified+=1
        elif e["status"]=="WITHHELD":
            if e["reason"] not in ("VERIFICATION_WITHHELD","IDENTITY_CHANGED","EXPIRED","INTERRUPTED") or snap is not None or e["source_tag"] is not None:raise ValueError("Withheld entry")
        else:raise ValueError("Attempt status")
    if bool(verified)!=(s["source_tag"] is not None):raise ValueError("Verified source binding")
    if s["stopped_utc"] is not None:
        if _stamp(s["stopped_utc"])<last or s["entries"] and s["entries"][-1]["status"]=="RESERVED":raise ValueError("Stop chronology")
    return s
def _bound(s,binding,profile,clock,access,tests_ok):
    if tests_ok is not True or not contract(profile) or not runtime._allowed(access):raise ValueError("Access or tests")
    _validate(s,binding,profile);now=_at(clock)
    e=s["entries"][-1] if s["entries"] else None
    floor=_stamp(s["stopped_utc"] or (e["finished_utc"] or e["started_utc"] if e else s["created_utc"]))
    if now<floor:raise ValueError("Clock regression")
    return now
def _state(s,now):
    if s["stopped_utc"] is not None:return "STOPPED"
    if now>=_stamp(s["expires_utc"]):return "EXPIRED"
    if s["entries"] and s["entries"][-1]["status"]=="RESERVED":return "INTERRUPTED"
    if len(s["entries"])>=MAX_ATTEMPTS:return "LIMIT REACHED"
    return "ACTIVE"
def new(binding,profile,*,clock=selection.z.now_utc,access=lambda:False,tests_ok=False):
    try:
        if tests_ok is not True or not contract(profile) or not runtime._allowed(access):return None
        now=_at(clock);nonce=token_hex(32)
        s=_seal(dict(version=VERSION,policy_id=POLICY_ID,session_id=nonce,account_tag=_tag(binding,nonce),profile_id=risk.digest(profile),
            source_tag=None,created_utc=now.isoformat(),expires_utc=(now+timedelta(seconds=SESSION_SECONDS)).isoformat(),stopped_utc=None,entries=[],execution="DISABLED"))
        return _validate(s,binding,profile) if runtime._allowed(access) else None
    except Exception:return None
def reserve(s,binding,profile,*,clock=selection.z.now_utc,access=lambda:False,tests_ok=False):
    try:
        now=_bound(s,binding,profile,clock,access,tests_ok)
        if _state(s,now)!="ACTIVE":raise ValueError("Session not active")
        ticket=dict(session_id=s["session_id"],attempt=len(s["entries"])+1,started_utc=now.isoformat(),nonce=token_hex(32))
        nxt=deepcopy(s);nxt["entries"].append(dict(attempt=ticket["attempt"],status="RESERVED",reason="RESERVED",
            started_utc=ticket["started_utc"],finished_utc=None,reservation=risk.digest(ticket),snapshot=None,source_tag=None))
        return dict(session=_validate(_seal(nxt),binding,profile),ticket=ticket)
    except Exception:return dict(session=s,ticket=None)
def complete(s,ticket,binding,profile,*,fetch,clock=selection.z.now_utc,access=lambda:False,tests_ok=False):
    now=_bound(s,binding,profile,clock,access,tests_ok);e=s["entries"][-1]
    if (e["status"]!="RESERVED" or s["stopped_utc"] is not None or type(ticket) is not dict
        or set(ticket)!={"session_id","attempt","started_utc","nonce"} or ticket["session_id"]!=s["session_id"]
        or ticket["attempt"]!=e["attempt"] or ticket["started_utc"]!=e["started_utc"] or not _hex(ticket["nonce"])
        or risk.digest(ticket)!=e["reservation"]):raise ValueError("Reservation identity")
    start,expiry=_stamp(e["started_utc"]),_stamp(s["expires_utc"]);tag=None;mismatch=False;called=False
    def guard():
        try:return runtime._allowed(access) and contract(profile) and start<=_at(clock)<expiry
        except Exception:return False
    def read():
        nonlocal tag,mismatch,called
        if called or not guard():raise ValueError("Read unavailable")
        called=True;saved=fetch()
        if not guard():raise ValueError("Access changed")
        tag=_source_tag(saved["ref"],s["session_id"])
        if s["source_tag"] is not None and s["source_tag"]!=tag:
            mismatch=True;raise ValueError("Source identity changed")
        return saved
    snap=None;reason="VERIFICATION_WITHHELD"
    if now<expiry:
        snap=daily.refresh(binding,profile,fetch=read,clock=clock,access=guard,tests_ok=tests_ok)
    finished=_at(clock)
    if not runtime._allowed(access):return None
    if finished<start:raise ValueError("Clock regression")
    if mismatch:reason="IDENTITY_CHANGED";snap=None
    elif finished>=expiry:reason="EXPIRED";snap=None
    elif snap is not None and tag is not None and start<=_stamp(snap["started_utc"])<=_stamp(snap["finished_utc"])<=finished<_stamp(snap["expires_utc"]):
        reason="OK"
    else:snap=None
    nxt=deepcopy(s)
    if snap is not None:nxt["source_tag"]=tag
    nxt["entries"][-1].update(status="VERIFIED" if snap is not None else "WITHHELD",reason=reason,
        finished_utc=finished.isoformat(),snapshot=snap,source_tag=tag if snap is not None else None)
    return _validate(_seal(nxt),binding,profile)
def stop(s,binding,profile,*,clock=selection.z.now_utc,access=lambda:False,tests_ok=False):
    try:
        now=_bound(s,binding,profile,clock,access,tests_ok)
        if _state(s,now) not in ("ACTIVE","INTERRUPTED"):return s
        nxt=deepcopy(s);nxt["stopped_utc"]=now.isoformat()
        if nxt["entries"] and nxt["entries"][-1]["status"]=="RESERVED":
            nxt["entries"][-1].update(status="WITHHELD",reason="INTERRUPTED",finished_utc=now.isoformat())
        return _validate(_seal(nxt),binding,profile)
    except Exception:return s
def inspect(s,binding,profile,*,clock=selection.z.now_utc,access=lambda:False,tests_ok=False):
    out=dict(state="WITHHELD",latest="NOT OBSERVED",can_start=False,can_capture=False,can_stop=False,attempts=0,verified=0,
        expires_utc=None,observed_utc=None,display_until_utc=None,summary=None,comparison=None,baseline_comparison=None,history=[],identity=None,execution="DISABLED")
    if not runtime._allowed(access) or not contract(profile):return out
    if tests_ok is not True:return dict(out,state="TESTS REQUIRED")
    if s is None:return dict(out,state="NOT INITIALIZED",can_start=True)
    try:
        now=_bound(s,binding,profile,clock,access,tests_ok);state=_state(s,now);entries=s["entries"];ok=[e for e in entries if e["status"]=="VERIFIED"]
        last=entries[-1] if entries else None
        latest="NOT OBSERVED";summary=compare=baseline=identity=observed=display=None
        if last:
            if last["status"]=="RESERVED":latest="INTERRUPTED"
            elif last["status"]=="WITHHELD":latest="WITHHELD"
            else:
                snap=last["snapshot"];observed=snap["as_of_utc"];display=min(_stamp(snap["expires_utc"]),_stamp(s["expires_utc"])).isoformat()
                fresh=daily.inspect(snap,binding,profile,clock=clock,access=access,tests_ok=tests_ok)["state"]=="VERIFIED"
                latest="VERIFIED" if fresh and state in ("ACTIVE","LIMIT REACHED") else "HISTORICAL"
                if latest=="VERIFIED":
                    summary=_summary(snap)
                    if len(ok)>1:compare=_changes(ok[-2],last);baseline=_changes(ok[0],last)
                    identity=risk.digest(dict(session=s["digest"],attempt=last["attempt"],snapshot=snap["digest"]))
        hist=[]
        for e in entries:
            d=dict(attempt=e["attempt"],finished_utc=e["finished_utc"],status=e["status"],reason=e["reason"],observed_utc=None,inspection_scopes=None,known_overdue=None,unknown_overdue_scopes=None)
            if e["snapshot"] is not None:
                q=_summary(e["snapshot"]);d.update(observed_utc=e["snapshot"]["as_of_utc"],inspection_scopes=q["inspection_scopes"],
                    known_overdue=q["known_overdue"],unknown_overdue_scopes=q["unknown_overdue_scopes"])
            hist.append(d)
        if not runtime._allowed(access):return out
        return dict(out,state=state,latest=latest,can_start=state in ("STOPPED","EXPIRED","LIMIT REACHED"),can_capture=state=="ACTIVE",
            can_stop=state in ("ACTIVE","INTERRUPTED"),attempts=len(entries),verified=len(ok),expires_utc=s["expires_utc"],
            observed_utc=observed,display_until_utc=display,summary=summary,comparison=compare,baseline_comparison=baseline,history=hist,identity=identity)
    except Exception:return out
def navigation(s,binding,profile,identity,scope,**kwargs):
    v=inspect(s,binding,profile,**kwargs)
    if v["latest"]!="VERIFIED" or not identity or v["identity"]!=identity:return None
    row=next((q for q in v["summary"]["rows"] if daily._key(q)==scope),None)
    if row is None or not runtime._allowed(kwargs.get("access",lambda:False)):return None
    return CATEGORIES[row["category"]][1]


def self_test(profile):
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
    fresh=daily.release.cp.planner._fresh_fixture
    b="capture-fixture";reads=[];source_copy=deepcopy(g)
    def kw(t=at,**extra):return dict(dict(clock=lambda:t,access=lambda:True,tests_ok=True),**extra)
    def read(t=at):
        reads.append(1);return fresh(g,at,t)
    def capture(s,t=at,fetch=None):
        r=reserve(s,b,profile,**kw(t))
        return complete(r["session"],r["ticket"],b,profile,fetch=fetch or (lambda:read(t)),**kw(t))
    def v(s,t=at,bind=b,**extra):return inspect(s,bind,profile,**kw(t,**extra))
    start=new(b,profile,**kw());a=capture(start);t2=at+timedelta(seconds=1);c=capture(a,t2)
    n=len(reads);base=v(a);two=v(c,t2);snap=a["entries"][0]["snapshot"];before=deepcopy((a,c,snap))
    q=next(x for x in snap["scopes"] if x["calendar"]=="VERIFIED GRID")
    def row(**over):return dict(q,**over)
    def synthetic(q1,q2):
        x=deepcopy(snap);y=deepcopy(snap);i=next(i for i,r in enumerate(x["scopes"]) if daily._key(r)==daily._key(q))
        x["scopes"][i]=q1;y["scopes"][i]=q2
        return next(r for r in _changes(dict(attempt=1,snapshot=x),dict(attempt=2,snapshot=y))["rows"] if daily._key(r)==daily._key(q))
    check("Pinned daily briefing contract",lambda:contract(profile))
    check("Initialization and two explicit reads only",lambda:n==2 and start["entries"]==[])
    check("Full verified scope and lane partition",lambda:base["latest"]=="VERIFIED" and base["summary"]["scopes"]==17 and base["summary"]["lanes"]==162 and sum(r["scopes"] for r in base["summary"]["categories"])==17 and sum(r["lanes"] for r in base["summary"]["categories"])==162)
    check("Known overdue totals count scopes once",lambda:base["summary"]["known_overdue"]==sum(x["overdue"] or 0 for x in snap["scopes"]))
    check("Unknown overdue distinctly counted",lambda:base["summary"]["unknown_overdue_scopes"]==sum(x["overdue"] is None for x in snap["scopes"])>0)
    check("Capture route lane counts preserved separately",lambda:base["summary"]["capture_route_lanes"]==next(x["lanes"] for x in snap["routes"] if x["route"]=="CAPTURE"))
    check("Quality hold takes priority while preserving counts",lambda:_category(row(held=True,health="QUALITY_HOLD",due=2,overdue=1))=="QUALITY_HOLD")
    check("Unknown timing never classified as clear",lambda:_category(row(calendar="CALENDAR UNAVAILABLE",due=0,overdue=None,held=False,health="AWAITING_FIRST_BAR"))=="TIMING_UNVERIFIED")
    check("Unverified timestamp withheld from grace status",lambda:_category(row(calendar="TIMESTAMP UNVERIFIED",due=1,overdue=None,held=False,health="WAITING_FOR_CAPTURE"))=="TIMING_UNVERIFIED")
    check("Positive overdue separated from due in grace",lambda:_category(row(held=False,health="DELAYED",due=2,overdue=1))=="OVERDUE")
    check("Delayed source status not inferred as a deadline breach",lambda:_category(row(held=False,health="DELAYED",due=1,overdue=0))=="SOURCE_EXCEPTION")
    check("Normal grace is not an exception",lambda:_category(row(held=False,health="WAITING_FOR_CAPTURE",due=1,overdue=0))=="DUE_GRACE" and "DUE_GRACE" not in INSPECT)
    check("Finite complete grid is not qualification",lambda:_category(row(held=False,health="TRIAL_COMPLETE",due=0,overdue=0,finite_grid_complete=True))=="GRID_COMPLETE")
    check("First observation awaiting eligibility distinguished",lambda:_category(row(held=False,health="AWAITING_FIRST_BAR",due=0,overdue=0,finite_grid_complete=False))=="AWAITING_FIRST")
    check("First capture establishes baseline only",lambda:base["comparison"] is None and base["baseline_comparison"] is None)
    check("Second capture compares all seventeen exact scopes",lambda:two["latest"]=="VERIFIED" and len(two["comparison"]["rows"])==17 and two["comparison"]["from_attempt"]==1 and two["baseline_comparison"]==two["comparison"])
    check("Revision advance and due decrease separate",lambda:(lambda r:r["revision_delta"]==1 and r["due_delta"]==-1)(synthetic(row(revision=1,due=1,overdue=0),row(revision=2,due=0,overdue=0))))
    check("New overdue exception identified",lambda:synthetic(row(calendar="VERIFIED GRID",held=False,health="WAITING_FOR_CAPTURE",due=1,overdue=0),row(calendar="VERIFIED GRID",held=False,health="DELAYED",due=1,overdue=1))["state"]=="NEW INSPECTION CATEGORY")
    check("Absent exception is not labeled repair",lambda:synthetic(row(calendar="VERIFIED GRID",held=False,health="DELAYED",due=1,overdue=1),row(calendar="VERIFIED GRID",held=False,health="CURRENT",due=0,overdue=0,finite_grid_complete=False))["state"]=="INSPECTION CATEGORY ABSENT")
    check("Revision decrease explicitly distinguished",lambda:synthetic(row(revision=2),row(revision=1))["state"]=="REVISION DECREASED")
    check("Unknown count delta remains unknown",lambda:synthetic(row(calendar="CALENDAR UNAVAILABLE",due=None,overdue=None),row(due=0,overdue=0))["due_delta"] is None and synthetic(row(overdue=None),row(overdue=0))["overdue_delta"] is None)
    check("No read or state mutation during inspection",lambda:(a,c,snap)==before and len(reads)==n and g==source_copy)
    check("Exact scope and current snapshot required for navigation",lambda:navigation(c,b,profile,two["identity"],daily._key(two["summary"]["rows"][0]),**kw(t2)) in {x[1] for x in CATEGORIES.values()} and navigation(c,b,profile,"old",daily._key(q),**kw(t2)) is None and navigation(c,b,profile,two["identity"],("unknown","asset","Daily"),**kw(t2)) is None)
    check("Original display expiry not renewed",lambda:v(c,t2+timedelta(seconds=1))["display_until_utc"]==two["display_until_utc"])
    expired=v(c,_stamp(two["display_until_utc"]))
    check("Expired observation retains only history, no current comparison",lambda:expired["latest"]=="HISTORICAL" and expired["summary"] is None and expired["comparison"] is None and len(expired["history"])==2)
    check("Expired navigation withheld",lambda:navigation(c,b,profile,two["identity"],daily._key(q),**kw(_stamp(two["display_until_utc"]))) is None)
    check("Wrong binding withheld",lambda:v(c,t2,bind="foreign")["state"]=="WITHHELD")
    check("Access revoked withholds display",lambda:v(c,t2,access=lambda:False)["summary"] is None)
    check("Offline tests required before start, read, display",lambda:new(b,profile,**kw(tests_ok=False)) is None and reserve(c,b,profile,**kw(t2,tests_ok=False))["ticket"] is None and v(c,t2,tests_ok=False)["state"]=="TESTS REQUIRED")
    check("Clock regression withheld",lambda:v(c,at)["state"]=="WITHHELD")
    check("Tampered session rejected",lambda:v(dict(c,digest="wrong"),t2)["state"]=="WITHHELD")
    malformed=deepcopy(c);malformed["entries"][0]["snapshot"]["scopes"][0]["lanes"]=1
    check("Resealed session with tampered daily projection rejected",lambda:v(_seal(malformed),t2)["state"]=="WITHHELD")
    fails=[];t3=t2+timedelta(seconds=1)
    def fail():fails.append(1);raise ValueError("fixture unavailable")
    f=capture(c,t3,fail)
    check("Failed attempt counts and is not retried",lambda:len(fails)==1 and v(f,t3)["attempts"]==3 and v(f,t3)["latest"]=="WITHHELD" and v(f,t3)["summary"] is None)
    t4=t3+timedelta(seconds=1);d=capture(f,t4)
    check("Comparison spans only explicitly labeled intervening failed attempt",lambda:v(d,t4)["comparison"]["from_attempt"]==2 and v(d,t4)["comparison"]["gap"]==1 and v(d,t4)["baseline_comparison"]["from_attempt"]==1)
    r=reserve(d,b,profile,**kw(t4))
    check("Reservation consumed before read and cannot reserve again",lambda:v(r["session"],t4)["state"]=="INTERRUPTED" and reserve(r["session"],b,profile,**kw(t4))["ticket"] is None)
    check("Wrong reservation never calls source",lambda:rejects(lambda:complete(r["session"],dict(r["ticket"],nonce="bad"),b,profile,fetch=fail,**kw(t4))) and len(fails)==1)
    stopped=stop(r["session"],b,profile,**kw(t4))
    check("Stop interrupted session retains consumed slot",lambda:v(stopped,t4)["state"]=="STOPPED" and v(stopped,t4)["history"][-1]["reason"]=="INTERRUPTED")
    check("Fixed session deadline no renewal",lambda:v(d,t4)["expires_utc"]==start["expires_utc"] and v(d,_stamp(start["expires_utc"]))["state"]=="EXPIRED")
    t5=t4+timedelta(seconds=1)
    foreign=capture(d,t5,lambda:dict(fresh(g,at,t5),ref="different-fixture-reference"))
    check("Different source account rejected before projection",lambda:v(foreign,t5)["latest"]=="WITHHELD" and v(foreign,t5)["history"][-1]["reason"]=="IDENTITY_CHANGED")
    cap=d
    for i in range(MAX_ATTEMPTS-len(cap["entries"])):
        cap=capture(cap,t5,fail)
    check("Ten reserved attempts limit",lambda:v(cap,t5)["state"]=="LIMIT REACHED" and v(cap,t5)["attempts"]==MAX_ATTEMPTS and reserve(cap,b,profile,**kw(t5))["ticket"] is None)
    check("No account identifier in display and execution disabled",lambda:g["ref"] not in str(two) and b not in str(two) and two["execution"]=="DISABLED")
    cg,ct=daily.release.cp.readiness.integrated._load("current")
    live_fixture=capture(new(b,profile,**kw(ct)),ct,lambda:cg)
    check("Recorded current fixture verifies all scopes independently",lambda:v(live_fixture,ct)["latest"]=="VERIFIED" and v(live_fixture,ct)["summary"]["scopes"]==17)
    # Reserve near end; a reservation completed after expiry must make zero reads.
    end=_stamp(start["expires_utc"]);pending=reserve(start,b,profile,**kw(end-timedelta(seconds=1)))
    prior=len(fails)
    timedout=complete(pending["session"],pending["ticket"],b,profile,fetch=fail,**kw(end))
    check("Expired reserved attempt never reads",lambda:len(fails)==prior and v(timedout,end)["history"][-1]["reason"]=="EXPIRED")
    revoked=[True];revoked_reads=[]
    def revoke():revoked_reads.append(1);revoked[0]=False;return g
    pending=reserve(start,b,profile,**kw())
    blocked=complete(pending["session"],pending["ticket"],b,profile,fetch=revoke,**kw(access=lambda:revoked[0]))
    check("Mid-read access revocation returns no usable snapshot",lambda:blocked is None and len(revoked_reads)==1)
    check("Mixed due and overdue are not double-counted as primary categories",lambda:(lambda z:z["known_overdue"]==sum(r["overdue"] or 0 for r in z["rows"]) and sum(r["scopes"] for r in z["categories"])==17)(base["summary"]))
    return checks

SELF_TEST_COUNT=45
