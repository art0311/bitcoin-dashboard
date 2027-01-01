"""Step251: bounded, explicit research evidence-change monitor.

A local observation history, not a scheduler or source of permissions. Each
capture reuses Step250's complete read-only verification. Failed or interrupted
attempts consume a slot and never substitute the last good snapshot for a fresh
one. Comparisons are against the preceding verified observation and the first
verified baseline, not performance, recommendations, or trade signals.
"""
from __future__ import annotations
from copy import deepcopy
from datetime import timedelta
from secrets import token_hex
import strategy_virtual_agent_control_center as center

outcomes,router,wb,runtime,risk,selection,readiness,rr=(center.outcomes,center.router,center.wb,center.runtime,center.risk,center.selection,center.readiness,center.rr)
VERSION="STEP251_RESEARCH_EVIDENCE_CHANGE_MONITOR_V1"
PINNED_CENTER="7a30a6cf52896c640b87d488140eefb2ca48a2a99d8dccf335bfdf281be65e86"
MAX_ATTEMPTS=10
SESSION_SECONDS=1800
VIEW="Research agent evidence monitor"
FIELDS={"coverage":"Research coverage / reviewed references","registry_count":"Fictional replay registry count",
        "route_partition_digest":"Operational route partition","next_route":"First operational task",
        "evidence_digest":"Exact lane diagnostic identity"}
def _policy():
    return risk.digest(dict(version=VERSION,center=PINNED_CENTER,ttl=SESSION_SECONDS,cap=MAX_ATTEMPTS,
        comparison=list(FIELDS),authority="EXPLICIT_READ_ONLY_LOCAL_COMPARISON",execution="DISABLED"))
POLICY_ID=_policy()
def contract(profile):
    try:return _policy()==POLICY_ID and center.POLICY_ID==PINNED_CENTER and center.contract(profile)
    except Exception:return False
def _seal(s):return center._seal(s)
def _stamp(x):return center._stamp(x)
def _at(clock):return center._at(clock)
def _hex(x):return center._hex(x)
def _binding(b,nonce):
    if type(b) is not str or not b or len(b)>1024:raise ValueError("Account binding unavailable")
    return risk.digest(dict(purpose=VERSION,binding=b,session=nonce))
def _validate(s):
    if (type(s) is not dict or set(s)!={"version","policy_id","profile_id","session_id","account_tag","source_tag","created_utc","expires_utc","stopped_utc","entries","execution","digest"}
        or s["version"]!=VERSION or s["policy_id"]!=POLICY_ID or s["execution"]!="DISABLED" or _seal(s)!=s
        or any(not _hex(s[k]) for k in ("profile_id","session_id","account_tag"))):raise ValueError("Monitor identity differs")
    started,expires=_stamp(s["created_utc"]),_stamp(s["expires_utc"])
    if expires!=started+timedelta(seconds=SESSION_SECONDS):raise ValueError("Session window differs")
    if s["source_tag"] is not None and not _hex(s["source_tag"]):raise ValueError("Source account tag differs")
    last=started;verified=0
    if type(s["entries"]) is not list or len(s["entries"])>MAX_ATTEMPTS:raise ValueError("Attempt limit differs")
    for i,e in enumerate(s["entries"],1):
        if (type(e) is not dict or set(e)!={"attempt","started_utc","finished_utc","status","reason","reservation_digest","source_tag","snapshot"}
            or type(e["attempt"]) is not int or e["attempt"]!=i or not _hex(e["reservation_digest"])):raise ValueError("Attempt identity differs")
        t=_stamp(e["started_utc"])
        if not last<=t<expires:raise ValueError("Attempt chronology differs")
        if e["status"]=="RESERVED":
            if i!=len(s["entries"]) or e["finished_utc"] is not None or e["snapshot"] is not None or e["source_tag"] is not None or e["reason"]!="RESERVED":
                raise ValueError("Reservation differs")
            last=t;continue
        f=_stamp(e["finished_utc"])
        if not t<=f:raise ValueError("Completion chronology differs")
        last=f
        snap=e["snapshot"]
        if e["status"]=="VERIFIED":
            if e["reason"]!="OK" or snap is None:raise ValueError("Verified capture missing")
            if s["source_tag"] is None or e["source_tag"]!=s["source_tag"]:raise ValueError("Verified source account differs")
            verified+=1;center._validate(snap)
            if (snap["state"]!="VERIFIED" or snap["profile_id"]!=s["profile_id"] or not t<=_stamp(snap["started_utc"])<=_stamp(snap["finished_utc"])<=f<min(expires,_stamp(snap["expires_utc"]))):raise ValueError("Verified capture chronology differs")
        elif e["status"]=="WITHHELD":
            if e["reason"] not in ("VERIFICATION_WITHHELD","EXPIRED","INTERRUPTED","IDENTITY_CHANGED") or snap is not None or e["source_tag"] is not None:raise ValueError("Withheld attempt must not contain evidence")
        else:raise ValueError("Unknown attempt status")
    if bool(verified)!=(s["source_tag"] is not None):raise ValueError("Source account binding differs")
    if s["stopped_utc"] is not None and _stamp(s["stopped_utc"])<last:raise ValueError("Stop chronology differs")
    return s

def _bound(s,binding,profile,clock,access):
    if not runtime._allowed(access) or not contract(profile):raise ValueError("Access or contract differs")
    _validate(s)
    if s["account_tag"]!=_binding(binding,s["session_id"]) or s["profile_id"]!=risk.digest(profile):raise ValueError("Account or profile differs")
    now=_at(clock)
    latest=s["entries"][-1] if s["entries"] else None
    floor=_stamp(latest["finished_utc"] or latest["started_utc"]) if latest else _stamp(s["created_utc"])
    if s["stopped_utc"] is not None:floor=max(floor,_stamp(s["stopped_utc"]))
    if now<floor:raise ValueError("Clock precedes last event")
    return now

def new(binding,profile,*,clock=selection.z.now_utc,access=lambda:False):
    """Local initialization only. Neither source read nor provider call."""
    if not contract(profile) or not runtime._allowed(access):return None
    now=_at(clock);nonce=token_hex(32)
    try:tag=_binding(binding,nonce)
    except Exception:return None
    s=_seal(dict(version=VERSION,policy_id=POLICY_ID,profile_id=risk.digest(profile),session_id=nonce,account_tag=tag,source_tag=None,
        created_utc=now.isoformat(),expires_utc=(now+timedelta(seconds=SESSION_SECONDS)).isoformat(),
        stopped_utc=None,entries=[],execution="DISABLED"))
    _validate(s);return s

def _status(s,now):
    if s["stopped_utc"] is not None:return "STOPPED"
    if now>=_stamp(s["expires_utc"]):return "EXPIRED"
    if s["entries"] and s["entries"][-1]["status"]=="RESERVED":return "INTERRUPTED"
    if len(s["entries"])>=MAX_ATTEMPTS:return "LIMIT REACHED"
    return "ACTIVE"

def _compare(a,b):
    """Both captures have passed validation. Deltas are net counts, not lane transitions."""
    x,y=a["snapshot"],b["snapshot"];i,j=outcomes._identity(x),outcomes._identity(y)
    changed=outcomes._changes(i,j)
    routes=[dict(route=r["route"],before=r["lanes"],after=q["lanes"],delta=q["lanes"]-r["lanes"],
        before_scopes=r["scopes"],after_scopes=q["scopes"],scope_delta=q["scopes"]-r["scopes"],
        cohorts={k:q["cohorts"][k]-r["cohorts"][k] for k in rr.NAMES}) for r,q in zip(x["routes"],y["routes"])]
    return dict(from_attempt=a["attempt"],to_attempt=b["attempt"],gap=b["attempt"]-a["attempt"]-1,
        state="CHANGED" if changed else "UNCHANGED",fields=changed,
        coverage_delta={k:y["coverage"][k]-x["coverage"][k] for k in x["coverage"]},
        registry_delta=y["registry_count"]-x["registry_count"],before_route=x["next_route"],after_route=y["next_route"],
        route_deltas=routes)

def inspect(s,binding,profile,*,clock=selection.z.now_utc,access=lambda:False):
    """Display-only validated summaries; never returns binding tags or reservation tickets."""
    out=dict(valid=False,state="WITHHELD",can_start=False,can_capture=False,can_stop=False,attempts=0,verified=0,
        expires_utc=None,latest=None,baseline=None,previous=None,comparison=None,baseline_comparison=None,history=[],latest_state="NOT OBSERVED",execution="DISABLED")
    if not runtime._allowed(access) or not contract(profile):return out
    if s is None:return dict(out,valid=True,state="NOT INITIALIZED",can_start=True)
    try:
        now=_bound(s,binding,profile,clock,access);state=_status(s,now);entries=s["entries"]
        verified=[e for e in entries if e["status"]=="VERIFIED"]
        def safe(e):
            if e is None:return None
            return {k:deepcopy(e[k]) for k in ("attempt","started_utc","finished_utc","status","reason","snapshot")}
        last=entries[-1] if entries else None
        first=verified[0] if verified else None
        # A failed latest attempt never inherits a previous green state.
        latest_state="NOT OBSERVED"
        compare=baseline_compare=None
        if last:
            if last["status"]=="RESERVED":latest_state="INTERRUPTED"
            elif last["status"]=="WITHHELD":latest_state="WITHHELD"
            else:
                fresh=center.inspect_overview(last["snapshot"],profile,clock=clock,access=access)["state"]=="VERIFIED"
                latest_state="VERIFIED" if fresh and state in ("ACTIVE","LIMIT REACHED") else "HISTORICAL"
                if len(verified)>1:
                    compare=_compare(verified[-2],last);baseline_compare=_compare(first,last)
        return dict(out,valid=True,state=state,can_start=state in ("STOPPED","EXPIRED","LIMIT REACHED"),
            can_capture=state=="ACTIVE",can_stop=state in ("ACTIVE","INTERRUPTED"),attempts=len(entries),verified=len(verified),
            expires_utc=s["expires_utc"],latest=safe(last),baseline=safe(first),previous=safe(verified[-2]) if len(verified)>1 else None,
            comparison=compare,baseline_comparison=baseline_compare,history=[safe(e) for e in entries],latest_state=latest_state)
    except Exception:return out

def reserve(s,binding,profile,*,clock=selection.z.now_utc,access=lambda:False):
    """Reserve one manual attempt before I/O; caller persists state before complete.
    The transient ticket is not persisted or returned by inspect().
    """
    try:
        now=_bound(s,binding,profile,clock,access)
        if _status(s,now)!="ACTIVE":raise ValueError("Monitor unavailable")
        ticket=dict(session_id=s["session_id"],attempt=len(s["entries"])+1,started_utc=now.isoformat(),nonce=token_hex(32))
        nxt=deepcopy(s);nxt["entries"].append(dict(attempt=ticket["attempt"],started_utc=ticket["started_utc"],finished_utc=None,
            status="RESERVED",reason="RESERVED",reservation_digest=risk.digest(ticket),source_tag=None,snapshot=None))
        nxt=_seal(nxt);_validate(nxt);return dict(state=nxt,ticket=ticket)
    except Exception:return dict(state=s,ticket=None)

def complete(s,ticket,binding,profile,*,fetch,registry_factory,clock=selection.z.now_utc,access=lambda:False):
    """One explicit Step250 verification. Never resume a ticket in a later rerun."""
    now=_bound(s,binding,profile,clock,access)
    if not s["entries"]:raise ValueError("No reserved attempt")
    e=s["entries"][-1]
    if (e["status"]!="RESERVED" or s["stopped_utc"] is not None or type(ticket) is not dict or set(ticket)!={"session_id","attempt","started_utc","nonce"}
        or ticket["session_id"]!=s["session_id"] or ticket["attempt"]!=e["attempt"] or ticket["started_utc"]!=e["started_utc"]
        or not _hex(ticket["nonce"]) or risk.digest(ticket)!=e["reservation_digest"]):raise ValueError("Reservation differs")
    expiry=_stamp(s["expires_utc"]);started=_stamp(e["started_utc"])
    def guard():
        try:return runtime._allowed(access) and started<=_at(clock)<expiry and contract(profile)
        except Exception:return False
    snapshot=None;reason="VERIFICATION_WITHHELD";tag=None;mismatch=False
    def bound_fetch():
        nonlocal tag,mismatch
        if tag is not None or not guard():raise ValueError("Repeated or unauthorized source read")
        saved=fetch()
        if not guard():raise ValueError("Source access changed")
        tag=runtime._tag(saved["ref"],s["session_id"])
        if s["source_tag"] is not None and tag!=s["source_tag"]:
            mismatch=True;raise ValueError("Research source account changed")
        return saved
    if now>=expiry:reason="EXPIRED"
    elif guard():
        try:
            result=center.refresh(profile,fetch=bound_fetch,registry_factory=registry_factory,clock=clock,access=guard)
            if result is not None:
                center._validate(result)
                if result["state"]=="VERIFIED" and result["profile_id"]==s["profile_id"] and started<=_stamp(result["started_utc"]) and tag is not None and not mismatch and guard():
                    snapshot=result;reason="OK"
        except Exception:snapshot=None;reason="VERIFICATION_WITHHELD"
    if mismatch:reason="IDENTITY_CHANGED";snapshot=None
    finished=_at(clock)
    if not runtime._allowed(access):return None
    if finished<started:raise ValueError("Clock changed")
    if finished>=expiry:reason="EXPIRED";snapshot=None
    if snapshot and not _stamp(snapshot["finished_utc"])<=finished<_stamp(snapshot["expires_utc"]):
        reason="VERIFICATION_WITHHELD";snapshot=None
    nxt=deepcopy(s)
    if snapshot:nxt["source_tag"]=tag
    nxt["entries"][-1].update(finished_utc=finished.isoformat(),snapshot=snapshot,source_tag=tag if snapshot else None,
        status="VERIFIED" if snapshot else "WITHHELD",reason=reason)
    nxt=_seal(nxt);_validate(nxt);return nxt

def stop(s,binding,profile,*,clock=selection.z.now_utc,access=lambda:False):
    try:
        now=_bound(s,binding,profile,clock,access)
        if _status(s,now) not in ("ACTIVE","INTERRUPTED"):return s
        nxt=deepcopy(s)
        if nxt["entries"] and nxt["entries"][-1]["status"]=="RESERVED":
            nxt["entries"][-1].update(finished_utc=now.isoformat(),status="WITHHELD",reason="INTERRUPTED")
        nxt["stopped_utc"]=now.isoformat();nxt=_seal(nxt);_validate(nxt);return nxt
    except Exception:return s


def self_test(profile):
    """Existing source fixtures, fake read-only registry, no provider or broker requests."""
    checks=[]
    def check(label,fn):
        try:ok=fn() is True
        except Exception:ok=False
        checks.append(dict(label=label,status="PASS" if ok else "FAIL"))
    def rejects(fn):
        try:fn();return False
        except Exception:return True
    g,at=readiness.integrated._load("genesis");cur,ct=readiness.integrated._load("current")
    allow=lambda:True;b="fixture-account-binding"
    def time(n):return at+timedelta(seconds=n)
    def kwargs(t):return dict(clock=lambda:t,access=allow)
    def state(t=at):return new(b,profile,**kwargs(t))
    def view(s,t=at,**kw):
        a=kwargs(t);a.update(kw);return inspect(s,b,profile,**a)
    def capture(s,t=at,count=0,registered=True,source=None,**kw):
        source=center.planner._fresh_fixture(g,at,t) if source is None else source
        reads=[];db=wb._FixtureRegistry(source["ref"],t,count=count,registered=registered)
        def fetch():reads.append(1);return source
        r=reserve(s,b,profile,**kwargs(t))
        a=dict(fetch=fetch,registry_factory=lambda:db,**kwargs(t));a.update(kw)
        if r["ticket"] is None:return s,reads,db
        return complete(r["state"],r["ticket"],b,profile,**a),reads,db
    empty=state();first,fr,fd=capture(empty);same,sr,sd=capture(first,time(1))
    changed,cr,cd=capture(same,time(2),count=1)
    failed,wr,wd=capture(changed,time(3),registered=False);recovered,rrd,rdb=capture(failed,time(4),count=1)
    stale,_,_=capture(first,time(1),source=g)
    other=deepcopy(center.planner._fresh_fixture(g,at,time(1)));other["ref"]="f"*64
    mismatch,mr,md=capture(first,time(1),source=other)
    interrupted=reserve(first,b,profile,**kwargs(time(1)));saved=interrupted["state"]
    stopped=stop(saved,b,profile,**kwargs(time(2)))
    current,_,_=capture(state(ct),ct,source=cur)
    def no_read():raise AssertionError("Unexpected read")
    expired=complete(saved,interrupted["ticket"],b,profile,fetch=no_read,registry_factory=no_read,**kwargs(time(SESSION_SECONDS)))
    # Synthetic sealed projections of actual verified fixture, solely to test
    # same-count/different diagnostic identity and net route cohort arithmetic.
    base=deepcopy(first["entries"][0]);a=deepcopy(base["snapshot"])
    diag=_seal(dict(a,evidence_digest="a"*64));e_diag=dict(base,attempt=2,snapshot=diag)
    wait_routes=[dict(row,lanes=162,scopes=17,cohorts={k:len(rr.handoff.rob.roster(k)) for k in rr.NAMES}) if row["route"]=="WAIT"
        else dict(row,lanes=0,scopes=0,cohorts={k:0 for k in rr.NAMES}) for row in a["routes"]]
    wait_snap=_seal(dict(a,routes=wait_routes,next_route="WAIT"))
    center._validate(wait_snap);e_wait=dict(base,attempt=2,snapshot=wait_snap)
    wcmp=_compare(base,e_wait)
    # Simulate repeated successfully verified captures with fresh times for cap
    # validation; each row is independently schema-checked, not a network test.
    ten=deepcopy(empty);ten["source_tag"]=first["source_tag"]
    for i in range(MAX_ATTEMPTS):
        now=time(i);snap=_seal(dict(a,started_utc=now.isoformat(),finished_utc=now.isoformat(),expires_utc=(now+timedelta(seconds=60)).isoformat()))
        ten["entries"].append(dict(base,attempt=i+1,started_utc=now.isoformat(),finished_utc=now.isoformat(),
            snapshot=snap,reservation_digest=risk.digest(dict(i=i))))
    ten=_seal(ten)
    check("Pinned Step250 and all upstream contracts",lambda:contract(profile))
    check("Local initialization does not imply current evidence",lambda:view(empty)["state"]=="ACTIVE" and view(empty)["latest_state"]=="NOT OBSERVED")
    check("Initial session bounded to fixed 30 minutes",lambda:_stamp(empty["expires_utc"])-_stamp(empty["created_utc"])==timedelta(seconds=1800))
    check("Not initialized can only start locally",lambda:view(None)["can_start"] and not view(None)["can_capture"])
    check("No access no initialization",lambda:new(b,profile,clock=lambda:at,access=lambda:False) is None)
    check("Empty binding withheld",lambda:new("",profile,**kwargs(at)) is None)
    check("Explicit first observation reads once and establishes baseline",lambda:view(first)["verified"]==1 and view(first)["comparison"] is None and fr==[1] and fd.reads==1)
    check("Verified complete engineering and catalog",lambda:view(first)["latest"]["snapshot"]["coverage"]["verified_lanes"]==162 and all(c["status"]=="PASS" for c in view(first)["latest"]["snapshot"]["checks"]))
    check("Same complete identity yields unchanged, not renewed authority",lambda:view(same,time(1))["comparison"]["state"]=="UNCHANGED" and view(same,time(1))["execution"]=="DISABLED" and sr==[1] and sd.reads==1)
    check("Different registry count independently detected",lambda:view(changed,time(2))["comparison"]["fields"]==["registry_count"] and view(changed,time(2))["comparison"]["registry_delta"]==1 and cr==[1] and cd.reads==1)
    check("Original baseline comparison survives subsequent captures",lambda:view(changed,time(2))["baseline_comparison"]["from_attempt"]==1 and view(changed,time(2))["baseline_comparison"]["to_attempt"]==3)
    check("Unregistered registry consumes attempt and never displays current success",lambda:view(failed,time(3))["attempts"]==4 and view(failed,time(3))["verified"]==3 and view(failed,time(3))["latest_state"]=="WITHHELD" and view(failed,time(3))["comparison"] is None and wr==[1] and wd.reads==1)
    check("Failed attempt contains no snapshot",lambda:failed["entries"][-1]["snapshot"] is None)
    check("Recovery compares to preceding verified attempt and exposes gap",lambda:view(recovered,time(4))["comparison"]["gap"]==1 and view(recovered,time(4))["comparison"]["from_attempt"]==3 and view(recovered,time(4))["comparison"]["state"]=="UNCHANGED" and rrd==[1] and rdb.reads==1)
    check("Failed attempt did not replace original baseline",lambda:view(recovered,time(4))["baseline_comparison"]["from_attempt"]==1 and view(recovered,time(4))["baseline_comparison"]["state"]=="CHANGED")
    check("Stale source timestamp withheld",lambda:view(stale,time(1))["latest_state"]=="WITHHELD")
    check("Different source account blocked before registry read",lambda:mismatch["entries"][-1]["reason"]=="IDENTITY_CHANGED" and mr==[1] and md.reads==0)
    check("Different desk binding withholds entire history",lambda:not inspect(first,"other",profile,**kwargs(at))["valid"] and inspect(first,"other",profile,**kwargs(at))["history"]==[])
    check("Changed risk profile withholds history",lambda:not inspect(first,b,dict(profile,gross_equity_cap="0.21"),**kwargs(at))["valid"])
    check("Access loss prevents reservation and hides history",lambda:reserve(first,b,profile,clock=lambda:at,access=lambda:False)["ticket"] is None and view(first,access=lambda:False)["history"]==[])
    check("Invalid clock before latest event withheld",lambda:view(same,at)["state"]=="WITHHELD")
    check("Reservation consumes one slot before I/O",lambda:view(saved,time(1))["attempts"]==2 and view(saved,time(1))["state"]=="INTERRUPTED" and view(saved,time(1))["latest_state"]=="INTERRUPTED")
    check("Interrupted attempt cannot reserve another or be automatically resumed",lambda:reserve(saved,b,profile,**kwargs(time(1)))["ticket"] is None and not view(saved,time(1))["can_capture"])
    check("Wrong transient ticket rejected before source read",lambda:rejects(lambda:complete(saved,dict(interrupted["ticket"],nonce="a"*64),b,profile,fetch=no_read,registry_factory=no_read,**kwargs(time(1)))))
    check("Completion of an already completed attempt rejected",lambda:rejects(lambda:complete(same,interrupted["ticket"],b,profile,fetch=no_read,registry_factory=no_read,**kwargs(time(1)))))
    check("Expiry before read consumes attempt without I/O",lambda:expired["entries"][-1]["reason"]=="EXPIRED" and view(expired,time(SESSION_SECONDS))["state"]=="EXPIRED")
    check("Stop converts unfinished reservation to withheld local entry",lambda:view(stopped,time(2))["state"]=="STOPPED" and stopped["entries"][-1]["reason"]=="INTERRUPTED")
    check("Stopped monitor cannot capture",lambda:reserve(stopped,b,profile,**kwargs(time(2)))["ticket"] is None and view(stopped,time(2))["can_start"])
    check("Expiry at exact snapshot deadline marks historical",lambda:view(first,_stamp(a["expires_utc"]))["latest_state"]=="HISTORICAL")
    check("Expired monitor cannot extend original session",lambda:view(first,time(SESSION_SECONDS))["state"]=="EXPIRED" and not view(first,time(SESSION_SECONDS))["can_capture"])
    check("Ten-attempt cap includes all reserved attempts",lambda:view(ten,time(9))["state"]=="LIMIT REACHED" and reserve(ten,b,profile,**kwargs(time(9)))["ticket"] is None)
    check("Over-cap state rejected even with recomputed checksum",lambda:not view(_seal(dict(ten,entries=ten["entries"]+[ten["entries"][-1]])),time(9))["valid"])
    check("Tampered event discarded",lambda:not view(dict(first,entries=[]))["valid"])
    check("Resealed malformed snapshot withheld",lambda:not view(_seal(dict(first,entries=[dict(base,snapshot=_seal(dict(a,registry_count=256)))])))["valid"])
    check("Verified source account tag cannot differ within session",lambda:not view(_seal(dict(first,source_tag="a"*64)))["valid"])
    check("Exact diagnostic digest detects changes even with unchanged counts",lambda:_compare(base,e_diag)["fields"]==["evidence_digest"] and not any(_compare(base,e_diag)["coverage_delta"].values()))
    check("Synthetic all-WAIT partition detects net route change with zero coverage delta",lambda:wcmp["fields"]==["route_partition_digest","next_route"] and sum(r["delta"] for r in wcmp["route_deltas"])==0 and wcmp["after_route"]=="WAIT")
    check("Cohort delta totals reconcile to each net route change",lambda:all(sum(r["cohorts"].values())==r["delta"] for r in wcmp["route_deltas"]))
    check("Reviewed current fixture stays research only",lambda:view(current,ct)["latest"]["snapshot"]["coverage"]["current_eligible"]==1 and view(current,ct)["execution"]=="DISABLED")
    check("Display summaries never expose binding, source account, ticket, or raw lane",lambda:all(k not in str(view(recovered,time(4))) for k in (b,g["ref"],"account_tag","source_tag","reservation_digest","nonce","btc-4h-baseline-bullish")))
    check("Inspect never modifies state or adds reads",lambda:view(first)==view(deepcopy(first)) and first["entries"]==[base] and fr==[1] and fd.reads==1)
    check("New session does not import or renew previous baseline",lambda:view(state(time(2)),time(2))["baseline"] is None and state(time(2))["session_id"]!=first["session_id"])
    return checks

SELF_TEST_COUNT=42
