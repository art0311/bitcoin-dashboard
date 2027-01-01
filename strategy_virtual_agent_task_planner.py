"""Step248: bounded deterministic research planning and supervised navigation.

The source is a fresh Step247 operational route. A second explicit observation
must verify exactly the same diagnostic manifest and registry count before an
operator-approved handoff can be opened. Nothing is submitted to an AI or
broker, no research is selected and no review or receipt is persisted.
"""
from __future__ import annotations
from copy import deepcopy
import strategy_virtual_agent_task_router as router

wb,runtime,risk,selection,readiness=router.wb,router.runtime,router.risk,router.selection,router.readiness
rr=router.rr
VERSION="STEP248_SUPERVISED_RESEARCH_TASK_PLANNER_V1"
PINNED_ROUTER="cd25494821faa12d2cea8986d6df28947ba8172de3de58b533e3110f74ba8527"
# These plans are fixed operator instructions, not generated investment advice
# or new eligibility gates. The target is derived solely from Step247.
PLANS={
    "CAPTURE":("Inspect existing capture status and affected scopes.",
               "Check due bars, calendar availability and persisted quality holds in the existing view.",
               "Identify the recorded capture/quality condition; no recovery or reset is triggered."),
    "RISK":("Inspect the existing recorded model risk evidence.",
            "Review the recorded flag and checkpoint-level risk diagnostics.",
            "Understand the existing flag; no risk override, reset or order."),
    "CONTEXT":("Inspect missing or unavailable comparable evidence.",
               "Check current observation and frozen-gate diagnostic availability.",
               "Identify the evidence gap without treating unknown as a failed screen."),
    "DOCUMENT":("Inspect the existing human research review worklist.",
                "Check whether an existing checkpoint is still eligible for manual review.",
                "Any review must be independently documented through its existing manual controls."),
    "SCREEN":("Inspect existing unmet frozen gates.",
              "Identify the exact observed gate outcomes and unobserved prerequisites.",
              "No gate is modified, waived, shortened or passed by this handoff."),
    "CURRENT":("Inspect current reviewed research references.",
               "Revalidate the selected reference in the existing research selection view; selection remains manual.",
               "Research interpretation only; no trade qualification, recommendation or intent."),
    "HISTORICAL":("Inspect completed-trial reviewed research references.",
                  "Distinguish historical completed-trial evidence from a current checkpoint.",
                  "Historical research only; no live strategy selection or trading authority."),
    "RESPECT":("Inspect existing recorded review boundaries.",
               "Respect closed, deferred and exhausted review states.",
               "No reopened reviews, new slot or override."),
    "WAIT":("Wait for registered evidence or the existing observation horizon.",
            "No work item is required while these lanes are accumulating.",
            "Optional read-only inspection of evidence progress; no scheduler, model request or trade intent.")
}
def _policy():
    return risk.digest(dict(version=VERSION,router=PINNED_ROUTER,plans=list(PLANS.items()),
        destinations={k:v[1] for k,v in router.ROUTES.items()},horizon="original Step247 expiry, never renewed",
        revalidation="second explicit read; identical diagnostic digest, route partition, coverage, registry count; same account and session",
        authority="MANUAL_NAVIGATION_ONLY",execution="DISABLED"))
POLICY_ID=_policy()
def contract(profile):
    try:return _policy()==POLICY_ID and router.POLICY_ID==PINNED_ROUTER and router.contract(profile) and set(PLANS)==set(router.ROUTES)
    except Exception:return False

def _seal(s):return wb._seal(s)
def _stamp(s):return wb._stamp(s)
def _at(clock):return wb._at(clock)
def _route_identity(p):
    return {k:p[k] for k in ("coverage","registry_count","routes","next_route","evidence_digest")}
def _draft(p):
    k=p["next_route"];q=next(x for x in p["routes"] if x["route"]==k)
    return _seal(dict(source=deepcopy(p),route=k,task=router.ROUTES[k][0],destination=router.ROUTES[k][1],
        kind="WAIT" if k=="WAIT" else "INSPECT",lanes=q["lanes"],scopes=q["scopes"],cohorts=deepcopy(q["cohorts"]),
        objective=PLANS[k][0],procedure=PLANS[k][1],completion=PLANS[k][2],
        workbench="Optional separate, manually consented Step246 diagnostics only; no preview or task transferred.",
        execution="DISABLED"))
def _identity_matches(before,after):
    return _route_identity(before)==_route_identity(after)
def _receipt(d,p,now):
    # Do not extend the original preview even if the second read is fresh.
    return _seal(dict(draft_digest=d["digest"],verified_route_digest=p["digest"],prepared_cycle=d["source"]["cycle"],
        verified_cycle=p["cycle"],destination=d["destination"],kind=d["kind"],approved_utc=now.isoformat(),
        expires_utc=min(_stamp(d["source"]["expires_utc"]),_stamp(p["expires_utc"])).isoformat(),
        execution="DISABLED"))
EVENTS={"PLAN_PREPARED","PLAN_WITHHELD","HANDOFF_VERIFIED","WAIT_ACKNOWLEDGED","REVALIDATION_WITHHELD","PLAN_DECLINED","HANDOFF_OPENED","SESSION_STOPPED"}
REASONS={"OK","NO_PLAN","OBSERVATION_WITHHELD","ROUTING_WITHHELD","SESSION_UNAVAILABLE","EVIDENCE_CHANGED","EXPIRED","DECLINED","OPENED","STOPPED"}
def _event(s,outcome,reason,clock,route=None):
    rt=s["router"]["workbench"]["runtime"]
    s["audit"].append(dict(cycle=len(rt["history"]),at=_at(clock).isoformat(),outcome=outcome,reason=reason,route=route))
    return _seal(s)
def _validate(s):
    if (type(s) is not dict or set(s)!={"version","policy_id","router","draft","receipt","decision","audit","digest"}
        or s["version"]!=VERSION or s["policy_id"]!=POLICY_ID or _seal(s)!=s):raise ValueError("Planner identity differs")
    rs=router._validate(s["router"]);rt=rs["workbench"]["runtime"];p=rs["plan"]
    history=rt["history"];d=s["draft"];receipt=s["receipt"];decision=s["decision"]
    if type(s["audit"]) is not list or len(s["audit"])>3*runtime.CONFIG["max_cycles"]+1:raise ValueError("Audit bound")
    cycle=0
    for e in s["audit"]:
        if (type(e) is not dict or set(e)!={"cycle","at","outcome","reason","route"}
            or type(e["cycle"]) is not int or not cycle<=e["cycle"]<=len(history)
            or e["outcome"] not in EVENTS or e["reason"] not in REASONS or e["route"] not in (None,*PLANS)
            or _stamp(e["at"])<_stamp(rt["created_utc"])):raise ValueError("Audit event differs")
        cycle=e["cycle"]
    if d is None:
        if receipt is not None or decision not in (None,"WITHHELD","DECLINED","STOPPED"):raise ValueError("Missing draft")
        return s
    if (type(d) is not dict or _draft(d["source"])!=d or p is None or rt["terminal"] is not None
        or not 1<=d["source"]["cycle"]<=len(history)):raise ValueError("Prepared task differs")
    # Reconstruct the exact preceding router state from its actual observation
    # history. This binds even the original plan to the verified session.
    original=deepcopy(rs);prior_rt=deepcopy(rt)
    prior_rt["history"]=history[:d["source"]["cycle"]]
    prior_rt=runtime._seal(prior_rt)
    original["workbench"]=wb._seal(dict(original["workbench"],runtime=prior_rt))
    original["plan"]=d["source"];original=router._seal(original)
    router._validate(original)
    if decision=="PENDING":
        if receipt is not None or p!=d["source"]:raise ValueError("Pending plan differs")
    elif decision in ("APPROVED","OPENED"):
        if (receipt is None or p["cycle"]!=d["source"]["cycle"]+1 or not _identity_matches(d["source"],p)
            or receipt!=_receipt(d,p,_stamp(receipt["approved_utc"]))
            or not _stamp(p["observed_utc"])<=_stamp(receipt["approved_utc"])<_stamp(receipt["expires_utc"])):
            raise ValueError("Verified handoff differs")
    else:raise ValueError("Decision differs")
    return s

def inspect(s,profile,*,clock=selection.z.now_utc,access=lambda:False):
    empty=dict(state="UNINITIALIZED",can_prepare=False,can_review=False,can_decline=False,can_open=False,can_stop=False,
               cycles=0,remaining_cycles=runtime.CONFIG["max_cycles"],expires_utc=None,draft=None,receipt=None,decision=None,
               audit=[],last=None,execution="DISABLED")
    if s is None:return empty
    try:
        _validate(s)
        if not contract(profile) or not runtime._allowed(access):raise ValueError("Access or contract changed")
        st=router.inspect(s["router"],profile,clock=clock,access=access)
        if st["state"]=="RESTART_REQUIRED":raise ValueError("Session changed")
        d=s["draft"];rec=s["receipt"];now=_at(clock)
        active=st["state"] in (*runtime.ACTIVE,"LIMIT_REACHED")
        live=bool(d and active and _stamp(d["source"]["observed_utc"])<=now<_stamp(d["source"]["expires_utc"]))
        pending=live and s["decision"]=="PENDING"
        accepted=bool(live and rec and s["decision"]=="APPROVED" and _stamp(rec["approved_utc"])<=now<_stamp(rec["expires_utc"]) and st["route_ready"])
        decision=s["decision"]
        if d and decision in ("PENDING","APPROVED") and not live:decision="EXPIRED"
        return dict(empty,**{k:st[k] for k in ("state","cycles","remaining_cycles","expires_utc","last","can_stop")},
                    can_prepare=st["can_prepare"],can_review=bool(pending and st["can_prepare"] and st["route_ready"]),
                    can_decline=bool(pending),can_open=accepted,draft=deepcopy(d),receipt=deepcopy(rec),decision=decision,
                    audit=deepcopy(s["audit"]))
    except Exception:return dict(empty,state="RESTART_REQUIRED")

def initialize(profile,*,fetch,registry_factory,clock=selection.z.now_utc,access=lambda:False):
    if not contract(profile) or not runtime._allowed(access):return dict(state=None,setup=None)
    out=router.initialize(profile,fetch=fetch,registry_factory=registry_factory,clock=clock,access=access)
    if out["state"] is None:return out
    s=_seal(dict(version=VERSION,policy_id=POLICY_ID,router=out["state"],draft=None,receipt=None,decision=None,audit=[]))
    _validate(s);return dict(state=s,setup=out["setup"])

def prepare(s,profile,*,fetch,registry_factory,clock=selection.z.now_utc,access=lambda:False):
    if not inspect(s,profile,clock=clock,access=access)["can_prepare"]:return dict(state=s,reason="SESSION_UNAVAILABLE")
    out=router.observe(s["router"],profile,fetch=fetch,registry_factory=registry_factory,clock=clock,access=access)
    ns=deepcopy(s);ns.update(router=out["state"],draft=None,receipt=None,decision="WITHHELD")
    if out["reason"]=="ROUTED" and router.inspect(out["state"],profile,clock=clock,access=access)["route_ready"]:
        ns.update(draft=_draft(out["state"]["plan"]),decision="PENDING")
        ns=_event(ns,"PLAN_PREPARED","OK",clock,ns["draft"]["route"]);reason="OK"
    else:
        reason=out["reason"] if out["reason"] in REASONS else "ROUTING_WITHHELD"
        ns=_event(ns,"PLAN_WITHHELD",reason,clock)
    _validate(ns);return dict(state=ns,reason=reason)

def review(s,profile,draft_digest,consent,*,fetch,registry_factory,clock=selection.z.now_utc,access=lambda:False):
    """One consumed, explicitly approved read. Never calls the provider or writes."""
    status=inspect(s,profile,clock=clock,access=access)
    if consent is not True or not status["can_review"] or status["draft"]["digest"]!=draft_digest:
        return dict(state=s,reason="NO_PLAN")
    d=s["draft"];ns=deepcopy(s)
    out=router.observe(s["router"],profile,fetch=fetch,registry_factory=registry_factory,clock=clock,access=access)
    ns.update(router=out["state"],draft=None,receipt=None,decision="WITHHELD")
    p=out["state"]["plan"];now=_at(clock)
    reason="OBSERVATION_WITHHELD"
    if out["reason"]=="ROUTED" and p:
        if now>=_stamp(d["source"]["expires_utc"]) or not router.inspect(out["state"],profile,clock=clock,access=access)["route_ready"]:
            reason="EXPIRED"
        elif not _identity_matches(d["source"],p):
            reason="EVIDENCE_CHANGED"
        elif runtime._allowed(access) and contract(profile):
            receipt=_receipt(d,p,now);ns.update(draft=deepcopy(d),receipt=receipt,decision="APPROVED")
            ns=_event(ns,"WAIT_ACKNOWLEDGED" if d["kind"]=="WAIT" else "HANDOFF_VERIFIED","OK",clock,d["route"])
            _validate(ns);return dict(state=ns,reason="OK")
    elif out["reason"] in REASONS:reason=out["reason"]
    ns=_event(ns,"REVALIDATION_WITHHELD",reason,clock,d["route"]);_validate(ns)
    return dict(state=ns,reason=reason)

def decline(s,profile,draft_digest,*,clock=selection.z.now_utc,access=lambda:False):
    st=inspect(s,profile,clock=clock,access=access)
    if not st["can_decline"] or st["draft"]["digest"]!=draft_digest:return s
    ns=deepcopy(s);route=ns["draft"]["route"];ns.update(draft=None,receipt=None,decision="DECLINED")
    ns=_event(ns,"PLAN_DECLINED","DECLINED",clock,route);_validate(ns);return ns

def open_handoff(s,profile,receipt_digest,*,clock=selection.z.now_utc,access=lambda:False):
    """Consume a verified handoff only for navigation to the pinned view.
    The destination receives no data, preview, selection or authority.
    """
    st=inspect(s,profile,clock=clock,access=access)
    if not st["can_open"] or st["receipt"]["digest"]!=receipt_digest:return dict(state=s,destination=None)
    ns=deepcopy(s);ns["decision"]="OPENED"
    ns=_event(ns,"HANDOFF_OPENED","OPENED",clock,ns["draft"]["route"]);_validate(ns)
    return dict(state=ns,destination=ns["receipt"]["destination"])

def stop(s,*,clock=selection.z.now_utc):
    _validate(s);ns=deepcopy(s);ns.update(router=router.stop(s["router"],clock=clock),draft=None,receipt=None,decision="STOPPED")
    ns=_event(ns,"SESSION_STOPPED","STOPPED",clock);_validate(ns);return ns

def _fresh_fixture(source,previous,now):
    """Only for local tests: refresh read timestamps, not committed content."""
    out=deepcopy(source)
    def visit(x):
        if isinstance(x,dict):
            for k,v in x.items():
                if k in ("finished","started","read_at","server_at") and v==previous.isoformat():
                    x[k]=now.isoformat()
                else:visit(v)
        elif isinstance(x,list):
            for v in x:visit(v)
    visit(out);return out

def self_test(profile):
    from datetime import timedelta
    checks=[]
    def check(label,fn):
        try:ok=fn() is True
        except Exception:ok=False
        checks.append(dict(label=label,status="PASS" if ok else "FAIL"))
    g,at=readiness.integrated._load("genesis");later=at+timedelta(seconds=1);fresh=_fresh_fixture(g,at,later)
    allow=lambda:True
    def args(source=g,t=at,count=0,registered=True,**kw):
        reads=[];db=wb._FixtureRegistry(source["ref"],t,count=count,registered=registered)
        def fetch():reads.append(1);return source
        a=dict(fetch=fetch,registry_factory=lambda:db,clock=lambda:t,access=allow);a.update(kw)
        return a,reads,db
    def stat(s,t=at,**kw):
        a=dict(clock=lambda:t,access=allow);a.update(kw);return inspect(s,profile,**a)
    a,ir,idb=args();i=initialize(profile,**a);base=i["state"]
    a,pr,pdb=args();result=prepare(base,profile,**a);pending=result["state"];d=pending["draft"]
    def approve(s=pending,source=fresh,t=later,consent=True,digest=None,count=0,registered=True,**kw):
        a,reads,db=args(source,t,count=count,registered=registered,**kw)
        out=review(s,profile,d["digest"] if digest is None else digest,consent,**a)
        return out["state"],out["reason"],reads,db
    accepted,why,ar,adb=approve();receipt=accepted["receipt"]
    opened=open_handoff(accepted,profile,receipt["digest"],clock=lambda:later,access=allow)
    declined=decline(pending,profile,d["digest"],clock=lambda:at,access=allow)
    changed,cwhy,cr,cdb=approve(count=1)
    wrong_source=deepcopy(fresh);wrong_source["ref"]="f"*64
    wrong,wwhy,_,_=approve(source=wrong_source)
    stale,swhy,_,_=approve(source=g)
    blocked,bwhy,_,_=approve(registered=False)
    # Genuine verified capture fixture for the integration path. The WAIT
    # branch is also checked with a synthetic aggregate route projection;
    # it never enters the live collection or approval path.
    wait=deepcopy(d["source"])
    for q in wait["routes"]:
        if q["route"]=="WAIT":q.update(lanes=162,scopes=17,cohorts={k:len(rr.handoff.rob.roster(k)) for k in rr.NAMES})
        else:q.update(lanes=0,scopes=0,cohorts={k:0 for k in rr.NAMES})
    wait["next_route"]="WAIT";wait=_seal(wait);wd=_draft(wait)
    check("Step247 pinned router and exact destination contract",lambda:contract(profile) and set(PLANS)==set(router.ROUTES))
    check("No work or read before initialization",lambda:stat(None)["state"]=="UNINITIALIZED" and not stat(None)["can_review"])
    check("Full engineering verification with one source and registry read",lambda:i["setup"]["passed"]==10 and ir==[1] and idb.reads==1)
    check("Initialization does not authorize approval or navigation",lambda:stat(base)["draft"] is None and not stat(base)["can_open"])
    check("Prepare uses one verified observation only",lambda:result["reason"]=="OK" and pr==[1] and pdb.reads==1 and stat(pending)["cycles"]==1)
    check("Exact selected route target, cohort counts and source bound",lambda:d["route"]=="CAPTURE" and d["destination"]=="Research capture backlog" and d["lanes"]==36 and sum(d["cohorts"].values())==36)
    check("Prepared plan is not a verified handoff",lambda:stat(pending)["can_review"] and not stat(pending)["can_open"] and pending["receipt"] is None)
    check("Decline consumes the local draft without reading",lambda:declined["draft"] is None and stat(declined)["decision"]=="DECLINED" and pr==[1])
    check("Explicit boolean approval required",lambda:all(approve(consent=x)[2]==[] for x in (False,None,"yes",1)))
    check("Exact draft digest required",lambda:approve(digest="f"*64)[2]==[])
    check("Repeated source refreshed independently; exact lane digest matches",lambda:why=="OK" and ar==[1] and adb.reads==1 and stat(accepted,later)["cycles"]==2)
    check("Approved route only after both observations",lambda:receipt["prepared_cycle"]==1 and receipt["verified_cycle"]==2 and stat(accepted,later)["can_open"])
    check("Approval never renews the original expiry",lambda:receipt["expires_utc"]==d["source"]["expires_utc"] and _stamp(receipt["approved_utc"])==later)
    check("Navigation consumes only an exact verified receipt",lambda:opened["destination"]=="Research capture backlog" and stat(opened["state"],later)["decision"]=="OPENED" and not stat(opened["state"],later)["can_open"])
    check("Repeated navigation is refused",lambda:open_handoff(opened["state"],profile,receipt["digest"],clock=lambda:later,access=allow)["destination"] is None)
    check("Incorrect receipt cannot navigate",lambda:open_handoff(accepted,profile,"f"*64,clock=lambda:later,access=allow)["destination"] is None)
    check("Approval cannot be replayed after consumption",lambda:approve(s=accepted)[2]==[] and approve(s=opened["state"])[2]==[])
    check("Declined plan cannot be approved",lambda:approve(s=declined)[2]==[])
    check("Original expiry blocks approval without any read",lambda:approve(t=_stamp(d["source"]["expires_utc"]))[2]==[])
    check("Expired accepted receipt cannot navigate",lambda:open_handoff(accepted,profile,receipt["digest"],clock=lambda:_stamp(receipt["expires_utc"]),access=allow)["destination"] is None)
    check("Registry count change clears the exact handoff",lambda:cwhy=="EVIDENCE_CHANGED" and changed["draft"] is None and changed["receipt"] is None and cr==[1] and cdb.reads==1)
    check("Same counts but different lane diagnostics are not equivalent",lambda:not _identity_matches(d["source"],dict(d["source"],evidence_digest="f"*64)))
    check("Changed route partition is not equivalent",lambda:not _identity_matches(d["source"],dict(d["source"],routes=[])))
    check("Account mismatch fails closed",lambda:wwhy!="OK" and wrong["receipt"] is None and stat(wrong,later)["state"]=="HALTED")
    check("Old source read cannot verify a handoff",lambda:swhy!="OK" and stale["receipt"] is None)
    check("Unregistered registry fails closed",lambda:bwhy!="OK" and blocked["receipt"] is None)
    check("Access loss hides the draft and prevents fresh review",lambda:stat(pending,access=lambda:False)["draft"] is None and approve(access=lambda:False)[2]==[])
    check("Access loss prevents navigation",lambda:open_handoff(accepted,profile,receipt["digest"],clock=lambda:later,access=lambda:False)["destination"] is None)
    check("Stop removes both the draft and handoff",lambda:stat(stop(accepted,clock=lambda:later),later)["state"]=="STOPPED" and not stat(stop(accepted,clock=lambda:later),later)["receipt"])
    check("All waiting lanes produce a wait plan, not an action",lambda:wd["kind"]=="WAIT" and wd["lanes"]==162 and wd["destination"]=="Research evidence progress" and "No work item" in wd["procedure"])
    check("Every route has a fixed objective, procedure and boundary",lambda:all(len(x)==3 and all(type(v) is str and v for v in x) for x in PLANS.values()))
    check("No lane, account ID, API key, AI preview or broker data stored",lambda:g["ref"] not in str(accepted) and "btc-4h-baseline-bullish" not in str(accepted) and accepted["router"]["workbench"]["attempts"]==[] and accepted["router"]["workbench"]["preview"] is None)
    check("Tampered draft rejected even if outer digest recomputed",lambda:stat(_seal(dict(pending,draft=_seal(dict(d,destination="Full trading desk / diagnostics")))))["state"]=="RESTART_REQUIRED")
    check("Tampered receipt rejected even if resealed",lambda:stat(_seal(dict(accepted,receipt=_seal(dict(receipt,destination="Full trading desk / diagnostics")))),later)["state"]=="RESTART_REQUIRED")
    check("Revalidated source mismatch rejected even if plan resealed",lambda:stat(_seal(dict(accepted,draft=_draft(_seal(dict(d["source"],evidence_digest="f"*64))))),later)["state"]=="RESTART_REQUIRED")
    check("Audit distinguishes preparation, approval and local navigation",lambda:[e["outcome"] for e in opened["state"]["audit"]]==["PLAN_PREPARED","HANDOFF_VERIFIED","HANDOFF_OPENED"])
    check("No external read upon inspection or navigation",lambda:ar==[1] and adb.reads==1 and stat(accepted,later)["can_open"] and pr==[1])
    return checks

SELF_TEST_COUNT=37
