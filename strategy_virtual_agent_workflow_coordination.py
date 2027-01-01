"""Step253: local, deterministic coordination of Step251/252/248.

No source refresh, provider invocation, scheduling, selection, review write,
receipt creation, external action, or permission transfer. An advisory is
navigation only, bound to the exact current local observations and permissions.
"""
from __future__ import annotations
from copy import deepcopy
from datetime import timedelta
import strategy_virtual_agent_change_briefing as br

monitor,planner,outcomes,router,runtime,risk,selection,readiness,wb=(br.monitor,br.center.planner,br.center.outcomes,br.router,br.runtime,br.risk,br.selection,br.readiness,br.wb)
VIEW="Research agent workflow coordination"
VERSION="STEP253_WORKFLOW_COORDINATION_V1"
PINNED_BRIEFING="94375bb6d54ca7918bd3ef515d47eb1771c1eaf5139d4b6a22a5d8dae0e39bd0"
PINNED_PLANNER="6890357a0a2cbfd1b0599abf5d0a40d2d269e678de990114c4d0da68a568f84b"
DESTINATIONS={"monitor":monitor.VIEW,"briefing":br.VIEW,"planner":"Research agent task planning & handoff","center":"AI research agent control center","progress":router.ROUTES["WAIT"][1]}
ADVISORIES={
 "REVERIFY":("REVERIFY OBSERVATION","monitor","Capture a fresh verified observation in Step251. No current evidence or task inferred."),
 "REVIEW_BRIEFING":("REVIEW CHANGE BRIEFING","briefing","Inspect and locally acknowledge the exact latest briefing in Step252. This is a workflow cue, not a research gate."),
 "WAIT":("WAIT FOR EVIDENCE","progress","Continue the frozen evidence collection. No new inspection task or planner action is required by the observed queue."),
 "INSPECT_CHANGE":("INSPECT RECORDED CHANGE","briefing","Review the recorded change or verification gap. The current queue requires no new inspection work item."),
 "OPEN_PLANNER":("PREPARE SUPERVISED PLAN","planner","Open Step248 and use its independent observation and plan controls. No plan is prepared here."),
 "PLAN_REVERIFY":("REVERIFY PLANNER","planner","Existing plan is unavailable, historical, different or cannot be reviewed. Inspect Step248 and independently revalidate or prepare a fresh plan."),
 "REVIEW_PLAN":("REVIEW MATCHING PLAN","planner","A current pending plan matches the observed evidence. Review it manually in Step248; its own revalidation is still required."),
 "INSPECT_HANDOFF":("INSPECT EXISTING HANDOFF","planner","A recorded matching handoff exists. Check its own status and original limits in Step248. Nothing is opened or accepted here."),
}
def _policy():
    return risk.digest(dict(version=VERSION,briefing=PINNED_BRIEFING,planner=PINNED_PLANNER,
        destinations=DESTINATIONS,advisories=ADVISORIES,comparison=list(outcomes.IDENTITY_KEYS),
        authority="LOCAL_NAVIGATION_ONLY",execution="DISABLED"))
POLICY_ID=_policy()
def contract(profile):
    try:return _policy()==POLICY_ID and br.POLICY_ID==PINNED_BRIEFING and planner.POLICY_ID==PINNED_PLANNER and br.contract(profile) and outcomes.contract(profile)
    except Exception:return False

def _empty():
    return dict(valid=False,monitor_state="WITHHELD",brief=None,acknowledged=False,briefing_state="NOT AVAILABLE",
        planner_state="NOT COMPARED",comparison="NOT COMPARED",fields=[],plan=None,advisory=None,advisory_id=None,
        destination=None,execution="DISABLED")

def _plan(s,profile,now,access,available):
    """Only a validated, unexpired independent plan is eligible for comparison."""
    if available is not True:return "WITHHELD",None
    p=planner.inspect(s,profile,clock=lambda:now,access=access)
    state=p["state"];d=p["draft"];receipt=p["receipt"];decision=p["decision"]
    if state=="RESTART_REQUIRED":return "WITHHELD",None
    if state=="UNINITIALIZED":return "NOT INITIALIZED",None
    if state not in (*runtime.ACTIVE,"LIMIT_REACHED"):return "HISTORICAL",None
    if not d:return ("WITHHELD" if decision=="WITHHELD" else "NOT PREPARED"),None
    if decision not in ("PENDING","APPROVED","OPENED"):return "HISTORICAL",None
    source=d["source"];end=min(br._stamp(source["expires_utc"]),br._stamp(p["expires_utc"]))
    if receipt is not None:
        end=min(end,br._stamp(receipt["expires_utc"]))
        if br._stamp(receipt["approved_utc"])>now:return "WITHHELD",None
    if not br._stamp(source["observed_utc"])<=now<end:return "HISTORICAL",None
    label={"PENDING":"PENDING","APPROVED":"VERIFIED","OPENED":"OPENED"}[decision]
    return label,dict(source=source,observed_utc=source["observed_utc"],expires_utc=end.isoformat(),
        route=source["next_route"],decision=label,can_review=p["can_review"],can_open=p["can_open"])

def inspect(source,ledger,plan,binding,profile,*,clock=selection.z.now_utc,access=lambda:False,
            briefing_tests_ok=False,planner_available=True):
    """Pure local advisory; no execution, no new approval, no state mutation."""
    try:
        if not contract(profile) or not runtime._allowed(access):return _empty()
        now=br._at(clock);args=dict(clock=lambda:now,access=access)
        b=br.inspect(source,ledger,binding,profile,**args)
        result=_empty();result.update(valid=True,monitor_state=b["state"])
        plan_token=None
        if not b["valid"] or b["state"]!="VERIFIED" or not b["brief"]:
            advisory="REVERIFY"
        else:
            brief=b["brief"];result["brief"]=deepcopy(brief)
            result["acknowledged"]=bool(briefing_tests_ok is True and b["ledger_state"]=="READY" and b["acknowledged"])
            result["briefing_state"]="ACKNOWLEDGED" if result["acknowledged"] else "AWAITING ACKNOWLEDGMENT" if briefing_tests_ok is True and b["ledger_state"]!="WITHHELD" else "WITHHELD"
            ps,p=_plan(plan,profile,now,access,planner_available)
            result["planner_state"]=ps
            if p is not None:
                latest=source["entries"][-1]["snapshot"]
                before=outcomes._identity(p["source"]);after=outcomes._identity(latest)
                fields=[k for k in outcomes.IDENTITY_KEYS if before[k]!=after[k]]
                result["comparison"]="DIFFERENT SNAPSHOT" if fields else "MATCHED"
                result["fields"]=fields
                result["plan"]={k:v for k,v in p.items() if k!="source"}
                plan_token=plan["digest"]
            if not result["acknowledged"]:advisory="REVIEW_BRIEFING"
            elif brief["next_route"]=="WAIT":
                advisory="INSPECT_CHANGE" if brief["failed_gap"] or brief["classification"] not in ("BASELINE","UNCHANGED") else "WAIT"
            elif ps in ("NOT INITIALIZED","NOT PREPARED"):advisory="OPEN_PLANNER"
            elif result["comparison"]!="MATCHED":advisory="PLAN_REVERIFY"
            elif ps=="PENDING":advisory="REVIEW_PLAN" if p["can_review"] else "PLAN_REVERIFY"
            elif ps in ("VERIFIED","OPENED"):advisory="INSPECT_HANDOFF"
            else:advisory="PLAN_REVERIFY"
        if not runtime._allowed(access):return _empty()
        result.update(advisory=advisory,destination=ADVISORIES[advisory][1])
        # Bind navigation to the exact latest local context, not just counts.
        result["advisory_id"]=risk.digest(dict(policy=POLICY_ID,binding=binding,profile=risk.digest(profile),
            monitor=source.get("digest") if b["valid"] and isinstance(source,dict) else None,
            ledger=ledger.get("digest") if b["ledger_state"]=="READY" and isinstance(ledger,dict) else None,
            plan=plan_token,advisory=result))
        return result
    except Exception:return _empty()

def navigation(expected_id,source,ledger,plan,binding,profile,*,clock=selection.z.now_utc,access=lambda:False,
               briefing_tests_ok=False,planner_available=True):
    """Recompute the advisory at click time; only the pinned navigation target."""
    if type(expected_id) is not str:return None
    r=inspect(source,ledger,plan,binding,profile,clock=clock,access=access,
              briefing_tests_ok=briefing_tests_ok,planner_available=planner_available)
    if not r["valid"] or r["advisory_id"]!=expected_id or not runtime._allowed(access):return None
    return DESTINATIONS.get(r["destination"])

def self_test(profile):
    checks=[]
    def check(label,fn):
        try:ok=fn() is True
        except Exception:ok=False
        checks.append(dict(label=label,status="PASS" if ok else "FAIL"))
    g,at=readiness.integrated._load("genesis");b="coordination-fixture";allow=lambda:True
    def t(n):return at+timedelta(seconds=n)
    def kw(n=0):return dict(clock=lambda:t(n),access=allow)
    db=wb._FixtureRegistry(g["ref"],at)
    def args(n=0):
        return dict(fetch=lambda:planner._fresh_fixture(g,at,t(n)),registry_factory=lambda:wb._FixtureRegistry(g["ref"],t(n)),**kw(n))
    empty=monitor.new(b,profile,**kw());r=monitor.reserve(empty,b,profile,**kw())
    first=monitor.complete(r["state"],r["ticket"],b,profile,fetch=lambda:g,registry_factory=lambda:db,**kw())
    snap=first["entries"][0]["snapshot"]
    base=planner.initialize(profile,**args())["state"]
    pending=planner.prepare(base,profile,**args())["state"]
    accepted=planner.review(pending,profile,pending["draft"]["digest"],True,**args(1))["state"]
    opened=planner.open_handoff(accepted,profile,accepted["receipt"]["digest"],**kw(1))["state"]
    def append(s,n,patch=None,failed=False):
        nxt=deepcopy(s);i=len(nxt["entries"])+1;time=t(n)
        p=None if failed else br._seal(dict(snap,started_utc=time.isoformat(),finished_utc=time.isoformat(),
            expires_utc=(time+timedelta(seconds=60)).isoformat(),**(patch or {})))
        nxt["entries"].append(dict(attempt=i,started_utc=time.isoformat(),finished_utc=time.isoformat(),
            status="WITHHELD" if failed else "VERIFIED",reason="VERIFICATION_WITHHELD" if failed else "OK",
            reservation_digest=risk.digest(dict(i=i)),source_tag=None if failed else nxt["source_tag"],snapshot=p))
        nxt=br._seal(nxt);monitor._validate(nxt);return nxt
    wait_routes=[dict(q,lanes=162,scopes=17,cohorts={k:len(br.rr.handoff.rob.roster(k)) for k in br.rr.NAMES}) if q["route"]=="WAIT"
                 else dict(q,lanes=0,scopes=0,cohorts={k:0 for k in br.rr.NAMES}) for q in snap["routes"]]
    wp=dict(routes=wait_routes,next_route="WAIT")
    same=append(first,1);changed=append(first,1,{"evidence_digest":"a"*64})
    wait=append(first,1,wp);wait_same=append(wait,2,wp);wait_changed=append(wait_same,3,dict(wp,registry_count=1))
    failed=append(first,1,failed=True);recovered=append(failed,2,wp)
    interrupted=monitor.reserve(first,b,profile,**kw(1))["state"]
    stopped=monitor.stop(first,b,profile,**kw(1))
    def ack(s,n=0):
        l=br.new_ledger(s,b,profile,**kw(n));v=br.inspect(s,l,b,profile,**kw(n))
        return br.acknowledge(s,l,b,profile,v["brief"]["brief_id"],True,**kw(n))["state"]
    l1=ack(first);ls=ack(same,1);lc=ack(changed,1);lw=ack(wait,1);lws=ack(wait_same,2);lwc=ack(wait_changed,3);lr=ack(recovered,2)
    def view(s=first,l=l1,p=None,n=0,**extra):
        a=dict(briefing_tests_ok=True,**kw(n));a.update(extra);return inspect(s,l,p,b,profile,**a)
    def nav(v,s=first,l=l1,p=None,n=0,**extra):
        a=dict(briefing_tests_ok=True,**kw(n));a.update(extra);return navigation(v["advisory_id"],s,l,p,b,profile,**a)
    before=deepcopy((first,l1,pending))
    check("Pinned briefing and planner contracts",lambda:contract(profile))
    check("Missing monitor requires reverification",lambda:view(None,None)["advisory"]=="REVERIFY")
    check("Unobserved monitor requires reverification",lambda:view(empty,None)["advisory"]=="REVERIFY")
    check("Failed latest withholds prior evidence",lambda:view(failed,l1,n=1)["brief"] is None and view(failed,l1,n=1)["advisory"]=="REVERIFY")
    check("Interrupted capture cannot infer current route",lambda:view(interrupted,l1,n=1)["advisory"]=="REVERIFY")
    check("Stopped monitor is historical",lambda:view(stopped,l1,n=1)["monitor_state"]=="HISTORICAL")
    check("Original monitor deadline enforced",lambda:view(first,l1,n=181)["advisory"]=="REVERIFY")
    check("Tampered monitor withheld",lambda:view(dict(first,entries=[]),l1)["advisory"]=="REVERIFY")
    check("Wrong monitor binding withheld",lambda:inspect(first,l1,None,"other",profile,**kw())["advisory"]=="REVERIFY")
    check("No access withholds all context",lambda:not view(access=lambda:False)["valid"] and view(access=lambda:False)["brief"] is None)
    check("No ledger requires briefing review",lambda:view(l=None)["advisory"]=="REVIEW_BRIEFING")
    check("Failed briefing tests cannot inherit acknowledgment",lambda:view(briefing_tests_ok=False)["advisory"]=="REVIEW_BRIEFING")
    check("Tampered acknowledgment ledger not accepted",lambda:view(l=dict(l1,records=[]))["briefing_state"]=="WITHHELD")
    check("New unchanged observation needs its own acknowledgment",lambda:view(same,l1,n=1)["advisory"]=="REVIEW_BRIEFING")
    check("Acknowledged non-wait opens planner only",lambda:view()["advisory"]=="OPEN_PLANNER")
    check("Fresh baseline and unchanged exact identity",lambda:view(same,ls,pending,1)["comparison"]=="MATCHED")
    check("Initialized planner with no plan is preparation cue",lambda:view(p=base)["advisory"]=="OPEN_PLANNER")
    check("Pending matching plan is review cue",lambda:view(p=pending)["advisory"]=="REVIEW_PLAN")
    check("Verified matching plan is inspection cue",lambda:view(p=accepted,n=1)["advisory"]=="INSPECT_HANDOFF" and view(p=accepted,n=1)["planner_state"]=="VERIFIED")
    check("Opened plan is inspection only",lambda:view(p=opened,n=1)["advisory"]=="INSPECT_HANDOFF" and view(p=opened,n=1)["planner_state"]=="OPENED")
    check("Same counts but different diagnostic digest mismatch",lambda:view(changed,lc,pending,1)["fields"]==["evidence_digest"] and view(changed,lc,pending,1)["advisory"]=="PLAN_REVERIFY")
    check("Planner wrapper unavailable is not a new blank plan",lambda:view(p=pending,planner_available=False)["advisory"]=="PLAN_REVERIFY")
    check("Invalid planner cannot be compared",lambda:view(p=dict(pending,digest="wrong"))["comparison"]=="NOT COMPARED")
    check("Expired opened handoff cannot be current",lambda:_plan(opened,profile,t(181),allow,True)[0]=="HISTORICAL")
    check("Expired pending plan cannot be current",lambda:_plan(pending,profile,t(181),allow,True)[0]=="HISTORICAL")
    check("WAIT after recorded route change remains inspection cue",lambda:view(wait,lw,n=1)["advisory"]=="INSPECT_CHANGE")
    check("WAIT with baseline difference persists as change cue",lambda:view(wait_same,lws,n=2)["advisory"]=="INSPECT_CHANGE")
    check("WAIT with changed registry remains inspection cue",lambda:view(wait_changed,lwc,n=3)["advisory"]=="INSPECT_CHANGE")
    check("Recovered observation retains verification gap",lambda:view(recovered,lr,n=2)["brief"]["failed_gap"]==1 and view(recovered,lr,n=2)["advisory"]=="INSPECT_CHANGE")
    # All-WAIT baseline and identical follow-up: explicitly synthetic fixture
    # projection, not a fresh source or production observation.
    wait_first=append(br._seal(dict(first,entries=[])),0,wp)
    wait_second=append(wait_first,1,wp);w1=ack(wait_first);w2=ack(wait_second,1)
    check("WAIT baseline needs no plan",lambda:view(wait_first,w1)["advisory"]=="WAIT")
    check("WAIT unchanged needs no plan",lambda:view(wait_second,w2,n=1)["advisory"]=="WAIT")
    check("WAIT projection retains full catalog and idle",lambda:view(wait_second,w2,n=1)["brief"]["route_lanes"]==162 and view(wait_second,w2,n=1)["brief"]["agent_state"]=="IDLE")
    check("WAIT does not create new plan even when old planner exists",lambda:view(wait_second,w2,pending,1)["advisory"]=="WAIT")
    check("Navigation exact advisory only",lambda:nav(view(p=pending),p=pending)=="Research agent task planning & handoff")
    check("WAIT navigation is existing progress page only",lambda:nav(view(wait_second,w2,n=1),wait_second,w2,n=1)==router.ROUTES["WAIT"][1])
    check("Stale advisory after newer observation denied",lambda:nav(view(),same,ls,n=1) is None)
    check("Stale advisory after changed planner denied",lambda:nav(view(p=pending),p=accepted,n=1) is None)
    check("Stale advisory after expiry denied",lambda:nav(view(),n=181) is None)
    check("Navigation denied when access lost",lambda:nav(view(),access=lambda:False) is None)
    check("No input mutation",lambda:(first,l1,pending)==before)
    check("All tested advisories preserve execution disabled",lambda:all(v["execution"]=="DISABLED" for v in (view(),view(None,None),view(p=opened,n=1),view(wait_second,w2,n=1))))
    check("No new source read from local inspection",lambda:db.reads==1)
    return checks

SELF_TEST_COUNT=42
