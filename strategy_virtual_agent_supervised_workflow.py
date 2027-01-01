"""Step258: one supervised operator workflow over the shared Step254/256 state.

No separate checkpoint session or reconciliation register. Explicit start,
capture, acknowledge, reconcile, stop and navigation reuse existing contracts.
Only capture reserves and performs one read-only verification. No automatic
progression, polling, AI request, strategy selection, plan acceptance, research
review write, registry write or order.
"""
from __future__ import annotations
from copy import deepcopy
from datetime import timedelta
import strategy_virtual_agent_decision_summary as ds

rc,cp,br,monitor,risk,selection,runtime,co=ds.rc,ds.cp,ds.br,ds.monitor,ds.risk,ds.selection,ds.runtime,ds.co
VIEW="Supervised research workflow"
VERSION="STEP258_SUPERVISED_RESEARCH_WORKFLOW_V1"
PINNED_SUMMARY="fd680ad68ce46d4b43e9be805c63f909763e7cc7b591651ea91650e0a9c31f85"
PINNED_CHECKPOINT="dd58004e43add5d5b347628e56141996457759e8bdd09f55598e7eb0c7987908"
PINNED_RECONCILIATION="b51e498671811fb35f5de23c5f10467229e4d37f0a9e45c2f3dc924a9823a70e"
ACTIONS=("START","CAPTURE","ACKNOWLEDGE","RECONCILE","STOP","NAVIGATE")
STAGES={
    "WITHHELD":("WORKFLOW WITHHELD","Check shared source tests, state and access. No new authority."),
    "TESTS":("OFFLINE TESTS REQUIRED","Run the offline workflow and shared prerequisite tests first."),
    "START":("SESSION NOT ACTIVE","Explicitly initialize or start a new shared Step254 session."),
    "CAPTURE":("CAPTURE CHECKPOINT","Explicitly request one read-only verified observation."),
    "ACKNOWLEDGE":("ACKNOWLEDGMENT REQUIRED","Inspect and acknowledge this exact checkpoint."),
    "RECONCILE":("RECONCILIATION REQUIRED","Review the exact local findings or recorded matching AI result."),
    "REVIEW_BLOCKED":("RECONCILIATION WITHHELD","Check the Step255 ledger, Step256 register and original limits. No review is inferred."),
    "INTERRUPTED":("CAPTURE INTERRUPTED","The reserved attempt was consumed. Stop the session explicitly before starting another."),
    "READY":("DECISION READY","Existing Step257 summary is ready for navigation only. No automatic follow-through."),
}
def _policy():
    return risk.digest(dict(version=VERSION,summary=PINNED_SUMMARY,checkpoint=PINNED_CHECKPOINT,reconciliation=PINNED_RECONCILIATION,
        actions=ACTIONS,stages=STAGES,shared_limits=(monitor.MAX_ATTEMPTS,monitor.SESSION_SECONDS,rc.MAX_RECORDS),
        authority="EXPLICIT_SHARED_LOCAL_CONTROLS_AND_ONE_READ_ONLY_CAPTURE",execution="DISABLED"))
POLICY_ID=_policy()
def contract(profile):
    try:return (_policy()==POLICY_ID and ds.POLICY_ID==PINNED_SUMMARY and cp.POLICY_ID==PINNED_CHECKPOINT
                and rc.POLICY_ID==PINNED_RECONCILIATION and ds.contract(profile))
    except Exception:return False
def _empty():
    return dict(valid=False,stage="WITHHELD",actions=[],action_id=None,session_state="WITHHELD",attempts=0,verified=0,
        expires_utc=None,brief=None,acknowledged=False,review="UNAVAILABLE",review_mode=None,review_count=None,ai_state="UNAVAILABLE",
        findings=None,matched=None,decision=None,destination=None,plan_state="NOT COMPARED",plan_comparison="NOT COMPARED",
        outcome_state="NOT COMPARED",followup_comparison="NOT COMPARED",history=[],execution="DISABLED")

def inspect(source,register,ai_ledger,plan,outcome_ledger,binding,profile,*,clock=selection.z.now_utc,access=lambda:False,
            tests_ok=False,source_available=True,reconciliation_available=True,ai_available=True,planner_available=True,outcomes_available=True):
    out=_empty()
    try:
        if not contract(profile) or not runtime._allowed(access):return out
        now=br._at(clock);args=dict(clock=lambda:now,access=access)
        if tests_ok is not True:return dict(out,stage="TESTS")
        if source_available is not True:return out
        c=cp.inspect(source,binding,profile,**args,plan=plan,planner_available=planner_available)
        if not c["valid"]:return out
        actions=["STOP"] if c["can_stop"] else []
        # A broken reconciliation must not prevent explicitly stopping a valid
        # checkpoint session. No other action uses unverified shared state.
        v=rc.inspect(register,source,ai_ledger,binding,profile,**args,planner=plan,
                     source_available=source_available,ai_available=ai_available,planner_available=planner_available)
        summary=ds.inspect(register,source,ai_ledger,plan,outcome_ledger,binding,profile,**args,
            source_available=source_available,reconciliation_available=reconciliation_available,
            ai_available=ai_available,planner_available=planner_available,outcomes_available=outcomes_available)
        b=c["brief"]
        result=dict(out,valid=True,session_state=c["state"],attempts=c["attempts"],verified=c["verified"],
            expires_utc=c["expires_utc"],history=deepcopy(c["history"]))
        stage="WITHHELD"
        if c["state"]=="INTERRUPTED":stage="INTERRUPTED"
        elif reconciliation_available is True and v["valid"] and summary["valid"]:
            result.update(brief=deepcopy(b),acknowledged=c["acknowledged"],review=summary["review"],review_mode=v["mode"],
                review_count=len(v["records"]),ai_state=v["ai_state"],findings=deepcopy(v["findings"]),matched=deepcopy(v["matched"]),
                plan_state=summary["plan_state"],plan_comparison=summary["plan_comparison"],outcome_state=summary["outcome_state"],
                followup_comparison=summary["followup_comparison"])
            if b is None:
                if c["can_start"]:stage="START";actions.append("START")
                elif c["can_capture"]:stage="CAPTURE";actions.append("CAPTURE")
            elif not c["acknowledged"]:
                stage="ACKNOWLEDGE"
                if c["can_ack"]:actions.append("ACKNOWLEDGE")
            elif not v["reviewed"]:
                if v["can_record"]:stage="RECONCILE";actions.append("RECONCILE")
                else:stage="REVIEW_BLOCKED"
            else:
                stage="READY"
                result.update(decision=summary["decision"],destination=summary["destination"])
                if summary["destination"] is not None:actions.append("NAVIGATE")
                if c["can_capture"]:actions.append("CAPTURE")
                if c["can_start"]:actions.append("START")
        result.update(stage=stage,actions=actions)
        def token(x):return x.get("digest") if isinstance(x,dict) else None
        result["action_id"]=risk.digest(dict(policy=POLICY_ID,binding=binding,profile=risk.digest(profile),
            source=token(source),register=token(register),ai=token(ai_ledger),plan=token(plan),outcomes=token(outcome_ledger),
            reconciliation=v["review_id"],summary=summary["decision_id"],state=result))
        return result if runtime._allowed(access) else out
    except Exception:return out

def local_action(source,register,ai_ledger,plan,outcome_ledger,binding,profile,expected,action,consent,**kwargs):
    """Explicit local changes only, returned to caller; never fetch or send."""
    unchanged=dict(source=source,register=register,changed=False)
    if consent is not True or action not in ("START","ACKNOWLEDGE","RECONCILE","STOP"):return unchanged
    v=inspect(source,register,ai_ledger,plan,outcome_ledger,binding,profile,**kwargs)
    if not v["valid"] or expected is None or v["action_id"]!=expected or action not in v["actions"]:return unchanged
    clock=kwargs.get("clock",selection.z.now_utc);access=kwargs.get("access",lambda:False)
    if not runtime._allowed(access):return unchanged
    args=dict(clock=clock,access=access)
    try:
        if action=="START":
            nxt=cp.start(source,source["digest"] if source else None,binding,profile,**args)
            return dict(source=nxt,register=register,changed=nxt!=source)
        if action=="STOP":
            nxt=cp.stop(source,source["digest"],binding,profile,**args)
            return dict(source=nxt,register=register,changed=nxt!=source)
        if action=="ACKNOWLEDGE":
            nxt=cp.acknowledge(source,source["digest"],v["brief"]["brief_id"],True,binding,profile,**args)
            return dict(source=nxt,register=register,changed=nxt!=source)
        extra=dict(planner=plan,planner_available=kwargs.get("planner_available",True),
            source_available=kwargs.get("source_available",True),ai_available=kwargs.get("ai_available",True))
        r=rc.inspect(register,source,ai_ledger,binding,profile,**args,**extra)
        # Recheck the complete displayed workflow just before recording.
        if inspect(source,register,ai_ledger,plan,outcome_ledger,binding,profile,**kwargs)["action_id"]!=expected:return unchanged
        n=rc.record(register,source,ai_ledger,binding,profile,r["review_id"],v["review_mode"],True,**args,**extra)
        return dict(source=source,register=n,changed=n!=register)
    except Exception:return unchanged

def reserve_capture(source,register,ai_ledger,plan,outcome_ledger,binding,profile,expected,consent,**kwargs):
    out=dict(state=source,ticket=None)
    if consent is not True:return out
    v=inspect(source,register,ai_ledger,plan,outcome_ledger,binding,profile,**kwargs)
    if not v["valid"] or expected is None or v["action_id"]!=expected or "CAPTURE" not in v["actions"]:return out
    return cp.reserve(source,source["digest"],binding,profile,clock=kwargs.get("clock",selection.z.now_utc),
                      access=kwargs.get("access",lambda:False))

def complete_capture(source,ticket,binding,profile,*,fetch,registry_factory,clock=selection.z.now_utc,access=lambda:False):
    """Only a caller-persisted reservation may complete; never reissue a ticket."""
    if not contract(profile) or not runtime._allowed(access):return source
    try:
        n=cp.complete(source,ticket,binding,profile,fetch=fetch,registry_factory=registry_factory,clock=clock,access=access)
        return n if n is not None else source
    except Exception:return source

def navigation(source,register,ai_ledger,plan,outcome_ledger,binding,profile,expected,**kwargs):
    v=inspect(source,register,ai_ledger,plan,outcome_ledger,binding,profile,**kwargs)
    if not v["valid"] or expected is None or v["action_id"]!=expected or "NAVIGATE" not in v["actions"]:return None
    return v["destination"] if runtime._allowed(kwargs.get("access",lambda:False)) else None

def self_test(profile):
    checks=[]
    def check(label,fn):
        try:ok=fn() is True
        except Exception:ok=False
        checks.append(dict(label=label,status="PASS" if ok else "FAIL"))
    g,at=cp.readiness.integrated._load("genesis");binding="workflow-fixture";allow=lambda:True
    reads=[];regs=[]
    def kw(n=0,**extra):return dict(dict(clock=lambda:at+timedelta(seconds=n),access=allow,tests_ok=True),**extra)
    def args(n=0):
        t=at+timedelta(seconds=n)
        def fetch():reads.append(1);return cp.planner._fresh_fixture(g,at,t)
        def registry():
            d=cp.wb._FixtureRegistry(g["ref"],t);regs.append(d);return d
        return dict(fetch=fetch,registry_factory=registry,clock=lambda:t,access=allow)
    r0=rc.new(binding,profile,access=allow)
    def inp(s=None,r=r0,l=None,p=None,o=None):return (s,r,l,p,o,binding,profile)
    def view(s=None,r=r0,n=0,l=None,p=None,o=None,**extra):return inspect(*inp(s,r,l,p,o),**kw(n,**extra))
    def act(s=None,r=r0,action="START",n=0,l=None,p=None,o=None,expected=None,consent=True,**extra):
        now=kw(n,**extra);v=inspect(*inp(s,r,l,p,o),**now)
        return local_action(*inp(s,r,l,p,o),v["action_id"] if expected is None else expected,action,consent,**now)
    def reserve(s,r=r0,n=0,l=None,expected=None,consent=True,**extra):
        v=view(s,r,n,l,**extra)
        return reserve_capture(*inp(s,r,l),v["action_id"] if expected is None else expected,consent,**kw(n,**extra))
    def capture(s,r=r0,n=0):
        z=reserve(s,r,n);assert z["ticket"]
        return complete_capture(z["state"],z["ticket"],binding,profile,**args(n))
    def nav(s,r=r0,n=0,l=None,expected=None,**extra):
        v=view(s,r,n,l,**extra)
        return navigation(*inp(s,r,l),v["action_id"] if expected is None else expected,**kw(n,**extra))
    start=act()["source"];res=reserve(start);reserved=res["state"];first=complete_capture(reserved,res["ticket"],binding,profile,**args())
    acknowledged=act(first,action="ACKNOWLEDGE")["source"]
    reviewed=act(acknowledged,action="RECONCILE")["register"]
    second=capture(acknowledged,reviewed,1);ack2=act(second,reviewed,"ACKNOWLEDGE",1)["source"]
    reviewed2=act(ack2,reviewed,"RECONCILE",1)["register"]
    stopped=act(ack2,reviewed2,"STOP",1)["source"]
    recovered=act(stopped,reviewed2,"START",1)["source"]
    # One failed read and explicit recovery, separate from the original session.
    failing=reserve(recovered,reviewed2,1)
    def fail():reads.append(1);raise ValueError("fixture read withheld")
    failed=complete_capture(failing["state"],failing["ticket"],binding,profile,**dict(args(1),fetch=fail))
    # Synthetic WAIT only for a verified all-wait fixture.
    snap=first["monitor"]["entries"][0]["snapshot"];wm=deepcopy(first["monitor"])
    routes=[dict(q,lanes=162,scopes=17,cohorts={k:len(br.rr.handoff.rob.roster(k)) for k in br.rr.NAMES}) if q["route"]=="WAIT"
            else dict(q,lanes=0,scopes=0,cohorts={k:0 for k in br.rr.NAMES}) for q in snap["routes"]]
    wm["entries"][0]["snapshot"]=br._seal(dict(snap,routes=routes,next_route="WAIT"));wm=br._seal(wm);monitor._validate(wm)
    wait=act(cp._seal(wm,first["ledger"]),action="ACKNOWLEDGE")["source"]
    wait_r=act(wait,action="RECONCILE")["register"]
    ai=rc.ai;key="sk-fixture-only";p=ai.prepare(acknowledged,binding,profile,clock=lambda:at,access=allow)
    a0=ai.new(binding,profile,access=allow);ar=ai.reserve(a0,p,acknowledged,binding,profile,key,"1","1",True,clock=lambda:at,access=allow)
    al=ai.run(ar["state"],ar["ticket"],lambda:acknowledged,binding,profile,key,"1","1",transport=lambda *_:ai.fixture(p["data"]),clock=lambda:at,access=allow)
    ai_review=act(acknowledged,reviewed,"RECONCILE",l=al)["register"]
    old=deepcopy((start,reserved,first,acknowledged,reviewed,reviewed2,al));read_count=len(reads)
    check("Pinned shared checkpoint, reconciliation and summary contracts",lambda:contract(profile))
    check("Offline tests required before any control",lambda:view(tests_ok=False)["stage"]=="TESTS" and not act(tests_ok=False)["changed"])
    check("Shared source wrapper unavailable withholds workflow",lambda:not view(source_available=False)["valid"])
    check("Missing or invalid shared register blocks initialization",lambda:view(r=None)["stage"]=="WITHHELD" and not act(r=None)["changed"])
    check("No session prompts one local initialization",lambda:view()["stage"]=="START" and view()["actions"]==["START"])
    check("Start requires explicit Boolean consent",lambda:not act(consent=False)["changed"] and not act(consent=1)["changed"])
    check("Start creates only existing shared Step254 session",lambda:view(start)["stage"]=="CAPTURE" and view(start)["attempts"]==0)
    check("Cannot start another active session",lambda:not act(start)["changed"])
    check("Cannot capture before initialization",lambda:reserve_capture(*inp(),view()["action_id"],True,**kw())["ticket"] is None)
    check("Capture reservation counts before source read",lambda:view(reserved)["attempts"]==1 and view(reserved)["stage"]=="INTERRUPTED")
    check("Duplicate reserved attempt blocked",lambda:reserve(reserved)["ticket"] is None)
    check("Reservation requires explicit Boolean consent",lambda:reserve(start,consent=False)["ticket"] is None and reserve(start,consent=1)["ticket"] is None)
    check("Stale capture token blocked",lambda:reserve(start,expected="bad")["ticket"] is None)
    check("One completed capture requires acknowledgment",lambda:view(first)["stage"]=="ACKNOWLEDGE" and view(first)["verified"]==1)
    check("Unacknowledged checkpoint blocks new capture and review",lambda:reserve(first)["ticket"] is None and not act(first,action="RECONCILE")["changed"])
    check("Acknowledgment requires exact token and Boolean consent",lambda:not act(first,action="ACKNOWLEDGE",expected="bad")["changed"] and not act(first,action="ACKNOWLEDGE",consent=1)["changed"])
    check("Acknowledgment leaves observation identity and register unchanged",lambda:acknowledged["monitor"]==first["monitor"] and view(acknowledged)["stage"]=="RECONCILE")
    check("Acknowledged but unreviewed checkpoint cannot be replaced in workflow",lambda:reserve(acknowledged)["ticket"] is None)
    check("No decision navigation before review",lambda:nav(acknowledged) is None)
    check("Local-only reconciliation uses existing register",lambda:reviewed["records"][0]["mode"]=="LOCAL ONLY REVIEWED" and view(acknowledged,reviewed)["stage"]=="READY")
    check("Matching recorded AI must be separately reconciled",lambda:view(acknowledged,reviewed,l=al)["stage"]=="RECONCILE" and view(acknowledged,ai_review,l=al)["review"]=="AI MATCH REVIEWED")
    check("Duplicate review blocked",lambda:not act(acknowledged,reviewed,"RECONCILE")["changed"])
    check("Invalid or unavailable AI cannot become local review",lambda:view(acknowledged,ai_available=False)["stage"]=="REVIEW_BLOCKED")
    check("Review button reflects exact current shared state",lambda:not act(acknowledged,reviewed,"RECONCILE",l=al,expected=view(acknowledged,reviewed)["action_id"])["changed"])
    check("Reviewed genesis routes through existing summary to planner",lambda:nav(acknowledged,reviewed)==ds.PLANNER)
    check("Reviewed WAIT routes only to evidence progress",lambda:view(wait,wait_r)["decision"]=="WAIT" and nav(wait,wait_r)==ds.PROGRESS)
    check("Capture next explicit read invalidates earlier review",lambda:view(second,reviewed,1)["stage"]=="ACKNOWLEDGE" and view(ack2,reviewed,1)["stage"]=="RECONCILE")
    check("Repeated manual cycle shares original attempts and ledger limits",lambda:view(ack2,reviewed2,1)["attempts"]==2 and view(ack2,reviewed2,1)["review_count"]==2)
    check("Old navigation cannot follow new observation",lambda:nav(ack2,reviewed2,1,expected=view(acknowledged,reviewed)["action_id"]) is None)
    check("Original window expiry invalidates acknowledged review and navigation",lambda:view(acknowledged,reviewed,181)["stage"]=="CAPTURE" and nav(acknowledged,reviewed,181) is None)
    check("Stop preserves shared reconciliation register",lambda:view(stopped,reviewed2,1)["stage"]=="START" and view(stopped,reviewed2,1)["review_count"]==2)
    check("New shared session clears checkpoint history but not reconciliation records",lambda:view(recovered,reviewed2,1)["attempts"]==0 and view(recovered,reviewed2,1)["review_count"]==2)
    check("Interrupted attempt can only stop",lambda:view(reserved)["actions"]==["STOP"] and not act(reserved)["changed"])
    check("Invalid reconciliation still permits explicit stopping",lambda:view(acknowledged,dict(r0,digest="bad"))["actions"]==["STOP"] and act(acknowledged,dict(r0,digest="bad"),"STOP")["changed"])
    check("Failed capture consumes attempt and leaves no reviewed current summary",lambda:view(failed,reviewed2,1)["stage"]=="CAPTURE" and view(failed,reviewed2,1)["attempts"]==1 and view(failed,reviewed2,1)["brief"] is None)
    check("Reused completed ticket cannot read again",lambda:complete_capture(first,res["ticket"],binding,profile,**args())==first)
    check("Access loss suppresses controls and evidence",lambda:not view(acknowledged,reviewed,access=lambda:False)["valid"] and nav(acknowledged,reviewed,access=lambda:False) is None)
    check("Desk binding mismatch fails closed",lambda:not inspect(acknowledged,reviewed,None,None,None,"other",profile,**kw())["valid"])
    check("Step254 and Step256 source states never mutated in place",lambda:(start,reserved,first,acknowledged,reviewed,reviewed2,al)==old)
    check("No reads from inspection, acknowledgment, review, stop or navigation",lambda:len(reads)==read_count==3 and len(regs)==2 and all(x.reads==1 for x in regs))
    check("All workflow stages retain execution disabled",lambda:all(view(s,r,n)["execution"]=="DISABLED" for s,r,n in ((None,r0,0),(first,r0,0),(acknowledged,reviewed,0),(failed,reviewed2,1))))
    return checks
SELF_TEST_COUNT=41
