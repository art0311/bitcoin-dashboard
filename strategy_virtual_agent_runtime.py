"""Step241: the first manually driven research-agent runtime.

Session-local, deterministic observation only. A fresh Step240 engineering
verification initializes the runtime; each operator-triggered cycle reads
existing account-bound research/reviews and read-only registry status,
rebuilds intake, and returns idle or human-review-required. A failed cycle
halts. No model client, strategy selection, market fetch, broker order,
fictional receipt, persistence, scheduling, or execution authority.
"""
from __future__ import annotations
from copy import deepcopy
from datetime import timedelta
import secrets
import strategy_virtual_agent_final_readiness as readiness

risk=readiness.risk
replay=readiness.replay
selection=readiness.selection
validation=readiness.validation
VERSION="STEP241_RESEARCH_AGENT_RUNTIME_V1"
READINESS_POLICY="edb79a941ce5a7b806b03c6de920a2c9fd43865fdd8f1aea7d5225c60587c7a6"
CONFIG=dict(name="Research Agent v1",mode="RESEARCH_ONLY",engine="DETERMINISTIC",
            invocation="MANUAL_ONE_CYCLE",model_provider="NOT_CONFIGURED",transport="NONE",
            execution="DISABLED",submission_allowed=False,max_cycles=10,session_seconds=1800,
            cycle_seconds=120,readiness_policy=READINESS_POLICY)
POLICY_ID=risk.digest(dict(version=VERSION,config=CONFIG,authority="READ_ONLY_RESEARCH_AGENT"))
ACTIVE=("INITIALIZED","IDLE_NO_ELIGIBLE","REVIEW_REQUIRED")
TERMINAL=("STOPPED","HALTED")
OUTCOMES=("IDLE_NO_ELIGIBLE","REVIEW_REQUIRED","HALTED")
REASONS={
 "INITIALIZED":"Initialized; explicitly run one read-only observation cycle.",
 "IDLE_NO_ELIGIBLE":"No eligible current reviewed checkpoint. No action; wait for new evidence.",
 "REVIEW_REQUIRED":"Current reviewed research references exist. Human research selection remains required; no action selected.",
 "ACCESS":"Desk authorization or execution flags changed.",
 "POLICY":"Pinned contract or risk profile changed.",
 "CLOCK":"Session or cycle time bound exceeded.",
 "SOURCE":"Fresh research or review intake could not be verified.",
 "IDENTITY":"Research account identity changed.",
 "REGISTRY":"Registry unavailable, unregistered or at its existing capacity bound.",
 "SOURCE_CHANGED":"Research catalog changed or expired during the cycle.",
 "STOPPED":"Operator stopped this session.",
 "EXPIRED":"Session reached its fixed 30-minute lifetime; initialize a new session.",
 "LIMIT_REACHED":"Session reached its ten-cycle limit; initialize a new session.",
 "INVALID":"Session missing or integrity check failed; initialize a new session.",
}
RUNTIME_KEYS={"version","policy_id","session_id","account_tag","profile_id","created_utc","expires_utc","history","terminal","runtime_digest"}
EVENT_KEYS={"sequence","started_utc","finished_utc","outcome","reason","research","registry_count"}
RESEARCH_KEYS={"verified_sources","verified_scopes","verified_lanes","current_eligible","historical_eligible"}

def _at(clock):return readiness._clock(clock)
def _allowed(access):return readiness._allowed(access)
def _contract(profile):
    return (readiness.POLICY_ID==READINESS_POLICY and readiness._same_contracts()==len(readiness.EXPECTED)
            and risk.matches_profile(profile) and CONFIG==dict(name="Research Agent v1",mode="RESEARCH_ONLY",engine="DETERMINISTIC",
                invocation="MANUAL_ONE_CYCLE",model_provider="NOT_CONFIGURED",transport="NONE",execution="DISABLED",
                submission_allowed=False,max_cycles=10,session_seconds=1800,cycle_seconds=120,readiness_policy=READINESS_POLICY)
            and risk.digest(dict(version=VERSION,config=CONFIG,authority="READ_ONLY_RESEARCH_AGENT"))==POLICY_ID)
def _tag(ref,sid):
    if not replay._hex(ref):raise ValueError("Research identity missing")
    return risk.digest(dict(purpose=VERSION,session_id=sid,account_ref=ref))
def _seal(state):
    state=deepcopy(state)
    state.pop("runtime_digest",None);state["runtime_digest"]=risk.digest(state)
    return state
def _stamp(value):return replay._stamp(value)
def _int(n,low,high):return type(n) is int and low<=n<=high
def _research(c):
    return dict(verified_sources=c["source_count"],verified_scopes=c["scope_count"],verified_lanes=c["lane_count"],
                current_eligible=c["current_eligible"],historical_eligible=c["historical_eligible"])
def _research_valid(r):
    return (isinstance(r,dict) and set(r)==RESEARCH_KEYS and r["verified_sources"]==5 and r["verified_scopes"]==17
            and r["verified_lanes"]==162 and _int(r["current_eligible"],0,162) and _int(r["historical_eligible"],0,162)
            and r["current_eligible"]+r["historical_eligible"]<=162)
def _validate(state):
    if (not isinstance(state,dict) or set(state)!=RUNTIME_KEYS or state["version"]!=VERSION or state["policy_id"]!=POLICY_ID
        or not isinstance(state["session_id"],str) or len(state["session_id"])!=32
        or any(x not in "0123456789abcdef" for x in state["session_id"]) or not replay._hex(state["account_tag"])
        or not replay._hex(state["profile_id"]) or state["terminal"] not in (None,*TERMINAL)
        or not isinstance(state["history"],list) or len(state["history"])>CONFIG["max_cycles"]):
        raise ValueError("Runtime identity differs")
    if risk.digest({k:v for k,v in state.items() if k!="runtime_digest"})!=state["runtime_digest"]:
        raise ValueError("Runtime checksum differs")
    created=_stamp(state["created_utc"]);expires=_stamp(state["expires_utc"])
    if expires-created!=timedelta(seconds=CONFIG["session_seconds"]):raise ValueError("Runtime expiry differs")
    previous=created;halted=False
    for j,e in enumerate(state["history"],1):
        if (not isinstance(e,dict) or set(e)!=EVENT_KEYS or not _int(e["sequence"],j,j)
            or e["outcome"] not in OUTCOMES or halted or e["reason"] not in REASONS):
            raise ValueError("Cycle log differs")
        start=_stamp(e["started_utc"]);finish=_stamp(e["finished_utc"])
        if not previous<=start<=finish or not start<expires:raise ValueError("Cycle chronology differs")
        if e["outcome"]=="HALTED":
            if e["reason"] not in ("ACCESS","POLICY","CLOCK","SOURCE","IDENTITY","REGISTRY","SOURCE_CHANGED") or e["research"] is not None or e["registry_count"] is not None:
                raise ValueError("Halted evidence differs")
            halted=True
        else:
            if (finish>=expires or finish-start>timedelta(seconds=CONFIG["cycle_seconds"])
                or e["reason"]!=e["outcome"] or not _research_valid(e["research"])
                or not _int(e["registry_count"],0,replay.CAP-1)
                or (e["outcome"]=="IDLE_NO_ELIGIBLE")!=(e["research"]["current_eligible"]==0)):
                raise ValueError("Observation outcome differs")
        previous=finish
    if halted!=(state["terminal"]=="HALTED"):raise ValueError("Terminal history differs")
    return state

def inspect(state,profile,*,clock=selection.z.now_utc,access=lambda:False):
    """No I/O; verify the local snapshot without renewing its bounds."""
    out=dict(state="UNINITIALIZED",can_run=False,cycles=0,remaining=CONFIG["max_cycles"],last=None,expires_utc=None,
             execution="DISABLED",submission_allowed=False,actual_registry_writes=0,paper_submissions=0,live_submissions=0,llm_calls=0)
    if state is None:return out
    try:
        if not _allowed(access):raise ValueError("Access blocked")
        _validate(state)
        now=_at(clock)
        if state["profile_id"]!=risk.digest(profile) or not _contract(profile):
            out.update(state="RESTART_REQUIRED",reason="POLICY");return out
        history=state["history"];last=history[-1] if history else None
        out.update(cycles=len(history),remaining=CONFIG["max_cycles"]-len(history),last=deepcopy(last),expires_utc=state["expires_utc"])
        if state["terminal"]:
            out.update(state=state["terminal"],reason=last["reason"] if state["terminal"]=="HALTED" else "STOPPED")
        elif now<_stamp(state["created_utc"]) or (last and now<_stamp(last["finished_utc"])):
            out.update(state="RESTART_REQUIRED",reason="CLOCK")
        elif now>=_stamp(state["expires_utc"]):out.update(state="EXPIRED",reason="EXPIRED")
        elif len(history)>=CONFIG["max_cycles"]:out.update(state="LIMIT_REACHED",reason="LIMIT_REACHED")
        else:
            status=last["outcome"] if last else "INITIALIZED"
            out.update(state=status,reason=status,can_run=True)
        return out
    except Exception:
        out.update(state="RESTART_REQUIRED",reason="INVALID");return out

def initialize(profile,*,fetch,registry_factory,clock=selection.z.now_utc,access=lambda:False):
    """Create no runtime unless this explicit initialization succeeds.
    Do not reuse a Step240 session report; run the checklist independently.
    Only the derived session-bound account tag and sanitized setup counts
    survive. The shared research cache and staged state are not used here.
    """
    setup=dict(verified=False,passed=0,total=len(readiness.CHECKS),research=None,registry_count=None,finished_utc=None,
               detail="Initialization withheld",checks=[])
    if not _allowed(access) or not _contract(profile):return dict(runtime=None,setup=setup)
    ref=None;fetched=0
    def collect():
        nonlocal ref,fetched
        if fetched or not _allowed(access):raise ValueError("Read boundary")
        fetched+=1;saved=fetch();ref=saved["ref"]
        if not replay._hex(ref):raise ValueError("Research identity unavailable")
        return saved
    try:
        p=readiness.run(profile,fetch=collect,registry_factory=registry_factory,clock=clock,access=access)
        setup.update(passed=p["passed"],total=p["total"],finished_utc=p["finished_utc"],
                     checks=[dict(label=x["label"],status=x["status"],detail=x["detail"]) for x in p["checks"]])
        if not _allowed(access):return dict(runtime=None,setup=dict(setup,research=None,registry_count=None))
        if (p["verified"] is not True or p["policy_id"]!=READINESS_POLICY or p["state"]!=readiness.READY
            or p["passed"]!=p["total"] or p["total"]!=len(readiness.CHECKS) or fetched!=1 or not replay._hex(ref)):
            return dict(runtime=None,setup=setup)
        now=_at(clock)
        if not _stamp(p["finished_utc"])<=now<_stamp(p["expires_utc"]):return dict(runtime=None,setup=setup)
        summary=_research(p["research"])
        if not _research_valid(summary) or p["registry"]["registered"] is not True or not _int(p["registry"]["count"],0,replay.CAP-1):
            return dict(runtime=None,setup=setup)
        sid=secrets.token_hex(16)
        state=_seal(dict(version=VERSION,policy_id=POLICY_ID,session_id=sid,account_tag=_tag(ref,sid),profile_id=risk.digest(profile),
                    created_utc=now.isoformat(),expires_utc=(now+timedelta(seconds=CONFIG["session_seconds"])).isoformat(),history=[],terminal=None))
        _validate(state)
        if not _allowed(access) or not _contract(profile):return dict(runtime=None,setup=setup)
        setup.update(verified=True,research=summary,registry_count=p["registry"]["count"],detail="Fresh engineering verification passed")
        return dict(runtime=state,setup=setup)
    except Exception:return dict(runtime=None,setup=setup)

def run_cycle(state,profile,*,fetch,registry_factory,clock=selection.z.now_utc,access=lambda:False):
    """One explicit observation, no retries. A failed run terminally halts."""
    if not inspect(state,profile,clock=clock,access=access)["can_run"]:raise ValueError("Agent session not runnable")
    state=deepcopy(state);started=_at(clock);expires=_stamp(state["expires_utc"])
    reason="POLICY";research=None;count=None;outcome="HALTED"
    def boundary():
        nonlocal reason
        reason="ACCESS"
        if not _allowed(access):raise ValueError("Read access changed")
        reason="POLICY"
        if not _contract(profile) or risk.digest(profile)!=state["profile_id"]:raise ValueError("Policy changed")
        reason="CLOCK";now=_at(clock)
        if not started<=now<expires or now-started>timedelta(seconds=CONFIG["cycle_seconds"]):
            raise ValueError("Cycle expired")
        return now
    try:
        boundary()
        reason="POLICY";p=validation.policy_check(profile)
        if (p["verified"] is not True or p["tests_passed"]!=27 or p["tested_controls"]!=19):
            raise ValueError("Risk policy verification failed")
        read_start=boundary();reason="SOURCE";saved=fetch()
        now=boundary();reason="IDENTITY";ref=saved["ref"]
        if _tag(ref,state["session_id"])!=state["account_tag"]:raise ValueError("Research identity changed")
        reason="SOURCE";c=selection.catalog(saved,ref,now=now)
        if (not readiness._intake(c) or not read_start<=_stamp(c["source_read_started_utc"])<=_stamp(saved["finished"])<=now):
            raise ValueError("Fresh verified intake unavailable")
        summary=readiness._summary(c)
        boundary();reason="REGISTRY"
        reg=replay.read_registry(registry_factory(),ref,None,clock=clock,access=access)
        if reg["registered"] is not True or not _int(reg["count"],0,replay.CAP-1):raise ValueError("Registry withheld")
        now=boundary();reason="SOURCE_CHANGED"
        new=selection.catalog(saved,ref,now=now)
        if not readiness._intake(new) or readiness._summary(new)!=summary:raise ValueError("Research changed")
        finished=boundary()
        if finished>=_stamp(summary["source_expires_utc"]) or finished>=_stamp(reg["server_at"])+timedelta(seconds=readiness.TTL_SECONDS):
            reason="SOURCE_CHANGED";raise ValueError("Source validity ended")
        research=_research(summary);count=reg["count"]
        if not _research_valid(research):raise ValueError("Coverage differs")
        outcome="IDLE_NO_ELIGIBLE" if research["current_eligible"]==0 else "REVIEW_REQUIRED"
        reason=outcome
    except Exception:
        research=None;count=None
        if not _allowed(access):reason="ACCESS"
        try:finished=max(started,_at(clock))
        except Exception:finished=started;reason="CLOCK"
    event=dict(sequence=len(state["history"])+1,started_utc=started.isoformat(),finished_utc=finished.isoformat(),
               outcome=outcome,reason=reason,research=research,registry_count=count)
    state["history"].append(event)
    if outcome=="HALTED":state["terminal"]="HALTED"
    result=_seal(state);_validate(result)
    return result

def stop(state):
    """Session-local stop; no external action or durable release."""
    _validate(state)
    state=deepcopy(state)
    if state["terminal"] is None:state["terminal"]="STOPPED"
    return _seal(state)
