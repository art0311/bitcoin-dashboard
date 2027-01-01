"""Step257: read-only research decision summary and independent outcome linkage.

Only local Step254–256/248–249 evidence is inspected. This page never creates a
checkpoint, review, plan, receipt, task outcome or follow-up. The suggested
destination is deterministic navigation, not a model or investment decision.
"""
from __future__ import annotations
from copy import deepcopy
from datetime import timedelta
import strategy_virtual_agent_checkpoint_reconciliation as rc

cp,br,monitor,risk,selection,runtime,co=rc.cp,rc.br,rc.monitor,rc.risk,rc.selection,rc.runtime,rc.co
planner,outcomes=cp.planner,monitor.outcomes
VIEW="Research agent decision summary"
VERSION="STEP257_RESEARCH_DECISION_SUMMARY_V1"
PINNED_RECONCILIATION="b51e498671811fb35f5de23c5f10467229e4d37f0a9e45c2f3dc924a9823a70e"
PINNED_OUTCOMES="fe2023b0097b9865ff071aaa2d00fcd584915462252bada893acab4b05b1cec1"
PLANNER=co.DESTINATIONS["planner"];OUTCOMES="Research agent task outcomes";PROGRESS=co.DESTINATIONS["progress"]
DECISIONS={
    "WITHHELD":("CONTEXT WITHHELD",None,"Inspect the source views and verify their local tests and access. No workflow conclusion."),
    "CAPTURE":("CAPTURE CHECKPOINT",cp.VIEW,"Use Step254 to capture a fresh verified checkpoint manually. No new observation here."),
    "ACK":("ACKNOWLEDGE CHECKPOINT",cp.VIEW,"Review and acknowledge the exact latest Step254 observation."),
    "RECONCILE":("REVIEW RECONCILIATION",rc.VIEW,"Review the exact checkpoint in Step256. AI is optional; no accepted result is inferred."),
    "WAIT":("WAIT FOR EVIDENCE",PROGRESS,"No new inspection or plan is required by the recorded queue. Existing frozen collection continues."),
    "CHANGE":("INSPECT RECORDED CHANGE",cp.VIEW,"Review recorded change or verification gap. No new inspection work item is established."),
    "PREPARE":("PREPARE SUPERVISED PLAN",PLANNER,"Use the independent Step248 controls to prepare and revalidate a plan."),
    "REVALIDATE":("REVALIDATE PLANNER",PLANNER,"The recorded plan is unavailable, historical or different. No prior handoff is reused."),
    "REVIEW_PLAN":("REVIEW MATCHING PLAN",PLANNER,"Review the independent Step248 plan; its own explicit read-only revalidation remains required."),
    "OPEN_HANDOFF":("INSPECT VERIFIED HANDOFF",PLANNER,"Inspect the matching Step248 receipt and its original limits. No handoff is opened here."),
    "CHECK_OUTCOME":("INSPECT OUTCOME REGISTER",OUTCOMES,"The Step249 register or linked receipt is unavailable or inconsistent. Inspect there."),
    "RECORD_OUTCOME":("RECORD LOCAL OUTCOME",OUTCOMES,"Use Step249 to document a manual outcome for the exact linked receipt, if appropriate."),
    "OUTCOME_RECORDED":("LOCAL OUTCOME RECORDED",OUTCOMES,"An exact linked local attestation exists. Optional follow-up remains separate. No task resolution inferred."),
    "FOLLOWUP_RECORDED":("FOLLOW-UP RECORDED",OUTCOMES,"An exact linked follow-up is recorded. Inspect its historical comparison; no issue resolution or approval inferred."),
    "FOLLOWUP_UNVERIFIED":("FOLLOW-UP UNVERIFIED",OUTCOMES,"A withheld or interrupted attempt is not verified evidence; no automatic retry."),
}
def _policy():
    return risk.digest(dict(version=VERSION,reconciliation=PINNED_RECONCILIATION,outcomes=PINNED_OUTCOMES,
        decisions=DECISIONS,identity=list(outcomes.IDENTITY_KEYS),authority="LOCAL_SUMMARY_AND_NAVIGATION_ONLY",execution="DISABLED"))
POLICY_ID=_policy()
def contract(profile):
    try:return (_policy()==POLICY_ID and rc.POLICY_ID==PINNED_RECONCILIATION and outcomes.POLICY_ID==PINNED_OUTCOMES
                and rc.contract(profile) and outcomes.contract(profile))
    except Exception:return False
def _empty():
    return dict(valid=False,checkpoint_state="WITHHELD",brief=None,acknowledged=False,review="UNAVAILABLE",
        ai_state="UNAVAILABLE",plan_state="NOT COMPARED",plan_comparison="NOT COMPARED",plan_fields=[],plan=None,
        outcome_state="NOT COMPARED",outcome_count=None,outcome=None,followup=None,followup_comparison="NOT COMPARED",
        followup_fields=[],decision="WITHHELD",decision_id=None,destination=None,execution="DISABLED")
def _outcomes(ledger,plan,a,snapshot,profile,now,access,available):
    result=dict(outcome_state="NOT COMPARED",outcome_count=None,outcome=None,followup=None,
        followup_comparison="NOT COMPARED",followup_fields=[])
    if available is not True:return dict(result,outcome_state="UNAVAILABLE")
    if ledger is None:
        # No initialized Step249 register. Distinct from a malformed register.
        return dict(result,outcome_state="NOT RECORDED" if a["comparison"]=="MATCHED" and a["planner_state"] in ("VERIFIED","OPENED") else "NOT COMPARED",outcome_count=0)
    try:
        v=outcomes.inspect(ledger,plan,profile,clock=lambda:now,access=access)
        if not v["valid"]:return dict(result,outcome_state="UNAVAILABLE")
        # The source contract validates row shapes; additionally reject future
        # follow-up timestamps rather than showing them as recorded evidence.
        for e in v["rows"]:
            f=e["followup"]
            if f and (br._stamp(f["started_utc"])>now or f["finished_utc"] and br._stamp(f["finished_utc"])>now):
                return dict(result,outcome_state="UNAVAILABLE")
        result["outcome_count"]=len(v["rows"])
        if a["comparison"]!="MATCHED" or a["planner_state"] not in ("VERIFIED","OPENED"):
            return dict(result,outcome_state="HISTORICAL ONLY" if v["rows"] else "NOT COMPARED")
        c=v["candidate"]
        if c is None or c["identity"]!=outcomes._identity(snapshot) or now>=br._stamp(c["original_expires_utc"]):
            return dict(result,outcome_state="UNAVAILABLE")
        e=v["entry"]
        if e is None:return dict(result,outcome_state="NOT RECORDED")
        if not outcomes._same_source(e["source"],c) or e["window"]!="WITHIN_ORIGINAL_WINDOW":
            return dict(result,outcome_state="UNAVAILABLE")
        f=e["followup"]
        result.update(outcome_state="LINKED",outcome=dict(label=outcomes.OUTCOMES[e["outcome"]],recorded_utc=e["recorded_utc"],
            approved_utc=c["approved_utc"],expires_utc=c["original_expires_utc"],window=e["window"],attestation="LOCAL ONLY"))
        if f is not None:
            result["followup"]=dict(state="INTERRUPTED" if f["state"]=="RESERVED" else f["state"],
                started_utc=f["started_utc"],finished_utc=f["finished_utc"],changed=deepcopy(f["changed"]))
            if f["state"] in ("UNCHANGED","CHANGED"):
                fields=outcomes._changes(f["identity"],outcomes._identity(snapshot))
                result.update(followup_comparison="DIFFERENT EVIDENCE" if fields else "MATCHED EVIDENCE",followup_fields=fields)
        return result
    except Exception:return dict(result,outcome_state="UNAVAILABLE")
def inspect(register,source,ai_ledger,plan,outcome_ledger,binding,profile,*,clock=selection.z.now_utc,access=lambda:False,
            source_available=True,ai_available=True,reconciliation_available=True,planner_available=True,outcomes_available=True):
    out=_empty()
    try:
        if not contract(profile) or not runtime._allowed(access):return out
        now=br._at(clock);args=dict(clock=lambda:now,access=access)
        # Missing Step256 is not a reviewed checkpoint. An ephemeral empty
        # register allows a read-only summary, without creating source state.
        fresh=register is None and reconciliation_available is True
        if fresh:register=rc.new(binding,profile,access=access)
        if reconciliation_available is not True:return out
        v=rc.inspect(register,source,ai_ledger,binding,profile,**args,planner=plan,
            planner_available=planner_available,source_available=source_available,ai_available=ai_available)
        if not v["valid"]:return out
        b=v["brief"];a=v["advisory"];review=v["mode"] if v["reviewed"] and not fresh else "NOT REVIEWED"
        if v["ai_state"]=="UNAVAILABLE":review="UNAVAILABLE"
        result=dict(out,valid=True,checkpoint_state=v["checkpoint_state"],brief=deepcopy(b),acknowledged=v["acknowledged"],
            review=review,ai_state=v["ai_state"])
        decision="CAPTURE"
        if b:
            result.update(plan_state=a["planner_state"],plan_comparison=a["comparison"],plan_fields=deepcopy(a["fields"]),plan=deepcopy(a["plan"]))
            if not v["acknowledged"]:decision="ACK"
            elif not v["reviewed"] or fresh:decision="RECONCILE"
            else:
                snap=source["monitor"]["entries"][-1]["snapshot"]
                result.update(_outcomes(outcome_ledger,plan,a,snap,profile,now,access,outcomes_available))
                if a["advisory"]=="WAIT":decision="WAIT"
                elif a["advisory"]=="INSPECT_CHANGE":decision="CHANGE"
                elif a["advisory"]=="OPEN_PLANNER":decision="PREPARE"
                elif a["advisory"]=="PLAN_REVERIFY":decision="REVALIDATE"
                elif a["advisory"]=="REVIEW_PLAN":decision="REVIEW_PLAN"
                elif a["advisory"]=="INSPECT_HANDOFF":
                    if result["outcome_state"]=="UNAVAILABLE":decision="CHECK_OUTCOME"
                    elif result["outcome_state"]=="LINKED":
                        f=result["followup"]
                        decision="OUTCOME_RECORDED" if f is None else "FOLLOWUP_RECORDED" if f["state"] in ("UNCHANGED","CHANGED") else "FOLLOWUP_UNVERIFIED"
                    elif a["planner_state"]=="OPENED":decision="RECORD_OUTCOME"
                    else:decision="OPEN_HANDOFF"
                else:return out
        else:
            # A historical register must not be treated as the current outcome.
            if outcome_ledger is not None and outcomes_available is True:
                o=outcomes.inspect(outcome_ledger,None,profile,**args)
                if o["valid"]:result.update(outcome_count=len(o["rows"]),outcome_state="HISTORICAL ONLY" if o["rows"] else "NOT COMPARED")
        result.update(decision=decision,destination=DECISIONS[decision][1])
        # Bind the click to exact local source identities, review, outcome
        # and decision; even an unchanged newer observation invalidates it.
        def token(x):return x.get("digest") if isinstance(x,dict) else None
        # A missing register remains deterministic across render and click.
        result["decision_id"]=risk.digest(dict(policy=POLICY_ID,binding=binding,profile=risk.digest(profile),
            checkpoint=token(source),review=token(register),ai=token(ai_ledger),plan=token(plan),
            outcomes=token(outcome_ledger),summary=result))
        return result if runtime._allowed(access) else out
    except Exception:return out
def navigation(register,source,ai_ledger,plan,outcome_ledger,binding,profile,expected_id,**kwargs):
    v=inspect(register,source,ai_ledger,plan,outcome_ledger,binding,profile,**kwargs)
    if not v["valid"] or expected_id is None or v["decision_id"]!=expected_id:return None
    if not runtime._allowed(kwargs.get("access",lambda:False)):return None
    return v["destination"]

def self_test(profile):
    checks=[]
    def check(label,fn):
        try:ok=fn() is True
        except Exception:ok=False
        checks.append(dict(label=label,status="PASS" if ok else "FAIL"))
    g,at=cp.readiness.integrated._load("genesis");binding="decision-fixture";allow=lambda:True
    reads=[];registries=[]
    def kw(n=0):return dict(clock=lambda:at+timedelta(seconds=n),access=allow)
    def source_args(n=0,count=0):
        t=at+timedelta(seconds=n)
        def fetch():reads.append(1);return planner._fresh_fixture(g,at,t)
        def registry():
            db=cp.wb._FixtureRegistry(g["ref"],t,count=count);registries.append(db);return db
        return dict(kw(n),fetch=fetch,registry_factory=registry)
    def capture(s,n):
        r=cp.reserve(s,s["digest"],binding,profile,**kw(n))
        return cp.complete(r["state"],r["ticket"],binding,profile,**source_args(n))
    def acknowledge(s,n):
        v=cp.inspect(s,binding,profile,**kw(n));return cp.acknowledge(s,s["digest"],v["brief"]["brief_id"],True,binding,profile,**kw(n))
    initial=cp.start(None,None,binding,profile,**kw());first=capture(initial,0);s=acknowledge(first,0)
    second=acknowledge(capture(s,1),1)
    # Verified WAIT fixture: projection uses exactly the frozen catalog
    # partition, never modifies a real checkpoint or eligibility record.
    snap=s["monitor"]["entries"][0]["snapshot"]
    wait_routes=[dict(q,lanes=162,scopes=17,cohorts={k:len(br.rr.handoff.rob.roster(k)) for k in br.rr.NAMES}) if q["route"]=="WAIT"
                 else dict(q,lanes=0,scopes=0,cohorts={k:0 for k in br.rr.NAMES}) for q in snap["routes"]]
    wm=deepcopy(first["monitor"]);wm["entries"][0]["snapshot"]=br._seal(dict(snap,routes=wait_routes,next_route="WAIT"));wm=br._seal(wm);monitor._validate(wm)
    wait=acknowledge(cp._seal(wm,first["ledger"]),0)
    wchange=deepcopy(wait["monitor"]);q=br._seal(dict(wchange["entries"][0]["snapshot"],evidence_digest="b"*64))
    wchange["entries"].append(dict(attempt=2,started_utc=(at+timedelta(seconds=1)).isoformat(),finished_utc=(at+timedelta(seconds=1)).isoformat(),
        status="VERIFIED",reason="OK",reservation_digest=risk.digest(dict(fixture=2)),source_tag=wchange["source_tag"],snapshot=br._seal(dict(q,
        started_utc=(at+timedelta(seconds=1)).isoformat(),finished_utc=(at+timedelta(seconds=1)).isoformat()))))
    wchange=br._seal(wchange);monitor._validate(wchange)
    changed=acknowledge(cp._seal(wchange,wait["ledger"]),1)
    p0=planner.initialize(profile,**source_args())["state"]
    pending=planner.prepare(p0,profile,**source_args())["state"]
    approved=planner.review(pending,profile,pending["draft"]["digest"],True,**source_args(1))["state"]
    opened=planner.open_handoff(approved,profile,approved["receipt"]["digest"],**kw(1))["state"]
    empty=outcomes.new(profile,access=allow)
    cand=outcomes.inspect(empty,opened,profile,**kw(1))["candidate"]
    logged=outcomes.record(empty,opened,profile,cand["digest"],"INSPECTED_FOLLOW_UP",True,**kw(1))["state"]
    deferred=outcomes.record(empty,approved,profile,outcomes.inspect(empty,approved,profile,**kw(1))["candidate"]["digest"],"DEFERRED",True,**kw(1))["state"]
    reservation=outcomes.reserve(logged,opened,profile,cand["receipt_digest"],**kw(2))
    follow=outcomes.complete(reservation["state"],opened,profile,reservation["ticket"],**source_args(2))
    diff=outcomes.complete(reservation["state"],opened,profile,reservation["ticket"],**source_args(2,count=1))
    def fail():raise ValueError("fixture failure")
    denied=outcomes.complete(reservation["state"],opened,profile,reservation["ticket"],**dict(source_args(2),fetch=fail))
    r0=rc.new(binding,profile,access=allow)
    def recorded(source=s,plan=None,l=None,n=0,**extra):
        a=dict(kw(n),planner=plan,**extra)
        v=rc.inspect(r0,source,l,binding,profile,**a)
        return rc.record(r0,source,l,binding,profile,v["review_id"],v["mode"],True,**a)
    def view(source=s,plan=None,ledger=None,n=0,register=None,review=True,l=None,**extra):
        if register is None and review:register=recorded(source,plan,l,n,planner_available=extra.get("planner_available",True))
        return inspect(register,source,l,plan,ledger,binding,profile,**dict(kw(n),**extra))
    # Validate an exact prior AI result without contacting a provider.
    key="sk-fixture-only";p=rc.ai.prepare(s,binding,profile,**kw());empty_ai=rc.ai.new(binding,profile,access=allow)
    reserve_ai=rc.ai.reserve(empty_ai,p,s,binding,profile,key,"1","1",True,**kw())
    matched=rc.ai.run(reserve_ai["state"],reserve_ai["ticket"],lambda:s,binding,profile,key,"1","1",
        transport=lambda *_:rc.ai.fixture(p["data"]),**kw())
    rr=recorded();rw=recorded(wait);rp=recorded(s,pending);ro=recorded(second,opened,n=1)
    original=deepcopy((s,opened,logged,rr,matched));read_count=len(reads)
    check("Pinned reconciliation and outcome contracts",lambda:contract(profile))
    check("Missing checkpoint requests explicit capture",lambda:view(None,review=False)["decision"]=="CAPTURE")
    check("Unacknowledged observation requests acknowledgment",lambda:view(first,review=False)["decision"]=="ACK")
    check("Missing Step256 register cannot inherit a review",lambda:view(review=False)["decision"]=="RECONCILE")
    check("Invalid review register fails closed",lambda:not view(register=dict(rr,digest="bad"))["valid"])
    check("Unavailable checkpoint wrapper fails closed",lambda:not view(register=rr,source_available=False)["valid"])
    check("Unavailable reconciliation wrapper fails closed",lambda:not view(reconciliation_available=False)["valid"])
    check("AI unavailable cannot transfer review",lambda:view(register=rr,ai_available=False)["decision"]=="RECONCILE")
    check("No AI ledger is valid local-only review",lambda:view(register=rr)["review"]=="LOCAL ONLY REVIEWED" and view(register=rr)["ai_state"]=="NOT TESTED")
    check("Exact AI review remains descriptive only",lambda:view(l=matched)["review"]=="AI MATCH REVIEWED" and view(l=matched)["execution"]=="DISABLED")
    check("New observation does not inherit earlier review",lambda:view(second,n=1,register=rr)["decision"]=="RECONCILE")
    check("Older AI attempt is historical on new checkpoint",lambda:view(second,n=1,l=matched)["ai_state"]=="HISTORICAL ONLY")
    check("WAIT is a verified no-new-plan advisory",lambda:view(wait,register=rw)["decision"]=="WAIT" and view(wait,register=rw)["destination"]==PROGRESS)
    check("WAIT remains independent of unavailable outcome register",lambda:view(wait,register=rw,outcomes_available=False)["decision"]=="WAIT")
    check("Change within waiting queue calls for recorded change inspection",lambda:view(changed,n=1)["decision"]=="CHANGE")
    check("No independent planner routes to prepare",lambda:view(register=rr)["decision"]=="PREPARE")
    check("Matching pending plan requires its own review",lambda:view(plan=pending,register=rp)["decision"]=="REVIEW_PLAN")
    check("Different route partition cannot use matching plan",lambda:view(wait,pending)["plan_comparison"]=="DIFFERENT SNAPSHOT" and view(wait,pending)["decision"]=="WAIT")
    check("Unavailable planner requires independent revalidation",lambda:view(planner_available=False)["decision"]=="REVALIDATE")
    check("Matching unexpired approved receipt directs planner only",lambda:view(second,approved,n=1)["decision"]=="OPEN_HANDOFF")
    check("Matching opened handoff with no outcome routes to Step249",lambda:view(second,opened,n=1,register=ro)["decision"]=="RECORD_OUTCOME")
    check("Existing exact deferred attestation does not demand handoff",lambda:view(second,approved,deferred,1)["decision"]=="OUTCOME_RECORDED")
    check("Exact linked outcome is a local-only attestation",lambda:view(second,opened,logged,1,ro)["decision"]=="OUTCOME_RECORDED" and view(second,opened,logged,1,ro)["outcome"]["attestation"]=="LOCAL ONLY")
    check("Missing uninitialized outcome register distinct from invalid register",lambda:view(second,opened,n=1)["outcome_state"]=="NOT RECORDED" and view(second,opened,dict(logged,digest="bad"),1)["decision"]=="CHECK_OUTCOME")
    check("Interrupted follow-up is not verified",lambda:view(second,opened,reservation["state"],2)["decision"]=="FOLLOWUP_UNVERIFIED")
    check("Withheld follow-up is not verified",lambda:view(second,opened,denied,2)["decision"]=="FOLLOWUP_UNVERIFIED")
    check("Verified follow-up compared independently to checkpoint evidence",lambda:view(second,opened,follow,2)["decision"]=="FOLLOWUP_RECORDED" and view(second,opened,follow,2)["followup_comparison"]=="MATCHED EVIDENCE")
    check("Changed registry count in follow-up is separate evidence comparison",lambda:view(second,opened,diff,2)["followup_comparison"]=="DIFFERENT EVIDENCE" and view(second,opened,diff,2)["followup_fields"]==["registry_count"])
    check("Future follow-up withheld",lambda:view(second,opened,follow,1)["outcome_state"]=="UNAVAILABLE")
    check("Past outcome without original plan is historical only",lambda:view(second,None,logged,1)["outcome_state"]=="HISTORICAL ONLY" and view(second,None,logged,1)["outcome"] is None)
    check("Expired observation cannot link historical outcome",lambda:view(second,opened,logged,182)["decision"]=="CAPTURE" and view(second,opened,logged,182)["outcome_state"]=="HISTORICAL ONLY")
    check("Access loss withholds all evidence",lambda:not view(register=rr,access=lambda:False)["valid"] and view(register=rr,access=lambda:False)["brief"] is None)
    check("Wrong binding withheld",lambda:not inspect(rr,s,None,None,None,"other",profile,**kw())["valid"])
    check("Exact decision token allows navigation only",lambda:navigation(rr,s,None,None,None,binding,profile,view(register=rr)["decision_id"],**kw())==PLANNER)
    check("Invalid token prevents navigation",lambda:navigation(rr,s,None,None,None,binding,profile,"bad",**kw()) is None)
    check("New observation invalidates old click",lambda:navigation(rr,second,None,None,None,binding,profile,view(register=rr)["decision_id"],**kw(1)) is None)
    check("New outcome invalidates previous click",lambda:navigation(ro,second,None,opened,logged,binding,profile,view(second,opened,n=1,register=ro)["decision_id"],**kw(1)) is None)
    check("Access loss blocks exact navigation",lambda:navigation(rr,s,None,None,None,binding,profile,view(register=rr)["decision_id"],**dict(kw(),access=lambda:False)) is None)
    check("Inspection leaves all original source inputs unchanged",lambda:(s,opened,logged,rr,matched)==original)
    check("No additional source reads or registry accesses during summaries",lambda:len(reads)==read_count and all(d.reads==1 for d in registries))
    check("Execution disabled for every decision",lambda:all(view(**x)["execution"]=="DISABLED" for x in ({},{'source':wait},{'source':second,'plan':opened,'ledger':logged,'n':1},{'source':None})))
    return checks

SELF_TEST_COUNT=41
