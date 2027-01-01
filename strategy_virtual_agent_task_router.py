"""Step247: deterministic operational research task routing, not strategy selection.

A separate bounded Step246 observation-only session; every route is derived from
the same freshly verified Step233 manifest, never an AI call. No lane is selected,
no review or replay receipt is written and no broker or order interface is used.
The result is an expiring advisory snapshot, not a permission or an execution gate.
"""
from __future__ import annotations
from collections import Counter, defaultdict
from copy import deepcopy
from datetime import timedelta
import strategy_virtual_agent_workbench as wb

runtime, risk, selection, readiness = wb.runtime, wb.risk, wb.selection, wb.readiness
rr = wb.lane.rr
VERSION = "STEP247_OPERATIONAL_RESEARCH_ROUTER_V1"
PINNED_WORKBENCH = "0acc2334e1fff0ee642df2eae2c0c28006efaaeecbc5d058f96261d22f1f5ee2"
TTL = 180
# Fixed priority for operator navigation only. No asset, lane, return or score
# enters priority. Each lane contributes exactly once, never once per gate.
ROUTES = {
    "CAPTURE": ("Inspect capture and input quality", "Research capture backlog",
                "Inspect existing capture/calendar/quality diagnostics; no retry, reset or recovery triggered."),
    "RISK": ("Inspect recorded model risk", "Strategy risk & drawdown",
             "Inspect recorded flags at the existing verified checkpoint; no automatic reset."),
    "CONTEXT": ("Inspect unavailable comparison context", "Research gate diagnostics",
                "Check why comparable evidence is unavailable; missing evidence is not a failed strategy."),
    "DOCUMENT": ("Inspect human research review worklist", "Research review worklist",
                 "Inspect existing review-ready checkpoints; any review remains manual under Step205."),
    "SCREEN": ("Inspect unmet frozen screens", "Research gate diagnostics",
               "Inspect existing gate outcomes; do not modify or shorten the frozen screen."),
    "CURRENT": ("Inspect current reviewed research", "Agent research selection",
                "References for further research only; manually choose a reference if desired."),
    "HISTORICAL": ("Inspect completed-trial reviewed research", "Agent research selection",
                   "Historical completed-trial research only; no live strategy selection."),
    "RESPECT": ("Honor existing review boundaries", "Strategy lifecycle & review management",
                "Honor closed/deferred reviews or exhausted slots; do not reopen or add reviews."),
    "WAIT": ("Continue frozen evidence collection", "Research evidence progress",
             "No new action required for these lanes; await registered observations or horizon.")
}
CONTEXT_ROUTES = {
    "AWAITING_FIRST":"WAIT", "CAPTURE_PENDING":"WAIT", "CAPTURE_DELAYED":"CAPTURE",
    "CALENDAR_UNKNOWN":"CAPTURE", "QUALITY_WITHHELD":"CAPTURE", "UNMEASURED":"CONTEXT"
}
STATE_ROUTES = {
    "MODEL_RISK_REVIEW":"RISK", "REVIEW_REQUIRED":"DOCUMENT", "SCREEN_NOT_MET":"SCREEN",
    "INTAKE_CURRENT":"CURRENT", "INTAKE_FINAL":"HISTORICAL", "REVIEW_LIMIT":"RESPECT",
    "REVIEW_DEFERRED":"RESPECT", "REVIEW_CLOSED":"RESPECT", "ACCUMULATING":"WAIT",
    "FINAL_HORIZON_PENDING":"WAIT"
}
BLOCKED = {"BATCH_WITHHELD","SOURCE_UNAVAILABLE"}
TASK = dict(mode="observe",cohort="",lanes=[])
def _policy():
    return risk.digest(dict(version=VERSION,workbench=PINNED_WORKBENCH,
        intake=rr.POLICY_ID,routes=list(ROUTES.items()),context=CONTEXT_ROUTES,states=STATE_ROUTES,
        ttl=TTL,task=TASK,authority="OPERATOR_NAVIGATION_ONLY",execution="DISABLED"))
POLICY_ID = _policy()

def contract(profile):
    try:
        return (_policy()==POLICY_ID and wb.POLICY_ID==PINNED_WORKBENCH and wb.contract(profile)
                and set(STATE_ROUTES)|{"CONTEXT_WITHHELD","BATCH_WITHHELD"}==set(rr.STATES)
                and set(CONTEXT_ROUTES)|BLOCKED|set(rr.handoff.CONTEXT)==set(rr.handoff.STATES))
    except Exception:return False

def _route(x):
    if x["verified"] is not True or x["execution"]!="DISABLED" or x["paper_qualified"] is not False or x["live_qualified"] is not False:
        raise ValueError("Lane verification or authority differs")
    state,availability=x["state"],x["availability"]
    if state=="BATCH_WITHHELD" or availability in BLOCKED:raise ValueError("Batch withheld")
    if state=="CONTEXT_WITHHELD":
        if x["context_available"] is not False or x["research_intake_eligible"] is not False:
            raise ValueError("Unavailable context differs")
        return CONTEXT_ROUTES[availability]
    if availability not in rr.handoff.CONTEXT or x["context_available"] is not True:
        raise ValueError("Comparable context differs")
    if (state=="INTAKE_CURRENT" and availability!="CURRENT_CONTEXT") or (state=="INTAKE_FINAL" and availability!="FINAL_TRIAL_CONTEXT"):
        raise ValueError("Reviewed reference horizon differs")
    if x["research_intake_eligible"] is not (state in rr.INTAKE):raise ValueError("Intake differs")
    return STATE_ROUTES[state]

def _partition(rows,coverage):
    seen=set();scopes=set();group=defaultdict(set);counts=Counter();cohorts=defaultdict(Counter)
    scope_values={}
    for x in rows:
        ident=(x["cohort"],x["lane_id"])
        if ident in seen or x["cohort"] not in rr.NAMES:raise ValueError("Duplicate or unknown lane")
        seen.add(ident)
        scope=(x["cohort"],x["scope_asset"],x["frame"]);scopes.add(scope)
        values=(x["revision"],x["due"],x["capture"])
        if scope in scope_values and scope_values[scope]!=values:raise ValueError("Shared capture scope differs")
        scope_values[scope]=values
        route=_route(x);group[route].add(scope);counts[route]+=1;cohorts[route][x["cohort"]]+=1
    expected={(k,lane) for k in rr.NAMES for lane in rr.handoff.rob.roster(k)}
    if seen!=expected or len(seen)!=coverage["verified_lanes"] or len(scopes)!=coverage["verified_scopes"]:
        raise ValueError("Frozen catalog coverage differs")
    if counts["CURRENT"]!=coverage["current_eligible"] or counts["HISTORICAL"]!=coverage["historical_eligible"]:
        raise ValueError("Observation intake counts differ")
    return [dict(route=k,lanes=counts[k],scopes=len(group[k]),cohorts={c:cohorts[k][c] for c in rr.NAMES}) for k in ROUTES]

def _seal(s):return wb._seal(s)
def _validate(s):
    if type(s) is not dict or set(s)!={"version","policy_id","workbench","plan","digest"} or s["version"]!=VERSION or s["policy_id"]!=POLICY_ID or _seal(s)!=s:
        raise ValueError("Router identity differs")
    w=wb._validate(s["workbench"]);rt=w["runtime"]
    if w["attempts"] or w["preview"] is not None:raise ValueError("Router must be observation only")
    p=s["plan"]
    if p is not None:
        if (type(p) is not dict or set(p)!={"cycle","runtime_digest","coverage","observed_utc","expires_utc","registry_count","routes","next_route","evidence_digest","digest"}
            or _seal(p)!=p or not rt["history"] or p["cycle"]!=len(rt["history"]) or p["runtime_digest"]!=rt["runtime_digest"]
            or rt["terminal"] is not None or not wb.replay._hex(p["evidence_digest"])):raise ValueError("Plan identity differs")
        obs=rt["history"][-1]
        if (obs["outcome"] not in ("IDLE_NO_ELIGIBLE","REVIEW_REQUIRED") or obs["research"]!=p["coverage"] or obs["registry_count"]!=p["registry_count"] or
            p["observed_utc"]!=obs["finished_utc"] or not wb._stamp(p["observed_utc"])<wb._stamp(p["expires_utc"])<=min(wb._stamp(rt["expires_utc"]),wb._stamp(p["observed_utc"])+timedelta(seconds=TTL))):
            raise ValueError("Plan observation differs")
        if type(p["routes"]) is not list or [r["route"] for r in p["routes"]]!=list(ROUTES):raise ValueError("Route order differs")
        total=0;cohort_totals=Counter()
        for r in p["routes"]:
            if (set(r)!={"route","lanes","scopes","cohorts"} or type(r["lanes"]) is not int or type(r["scopes"]) is not int
                or not 0<=r["lanes"]<=162 or not 0<=r["scopes"]<=min(r["lanes"],17) or (r["lanes"]==0)!=(r["scopes"]==0)
                or set(r["cohorts"])!=set(rr.NAMES) or any(type(n) is not int or n<0 for n in r["cohorts"].values())
                or sum(r["cohorts"].values())!=r["lanes"]):raise ValueError("Route totals differ")
            total+=r["lanes"];cohort_totals.update(r["cohorts"])
        if (total!=162 or dict(cohort_totals)!={k:len(rr.handoff.rob.roster(k)) for k in rr.NAMES} or
            p["next_route"]!=next(r["route"] for r in p["routes"] if r["lanes"]) or
            next(r["lanes"] for r in p["routes"] if r["route"]=="CURRENT")!=p["coverage"]["current_eligible"] or
            next(r["lanes"] for r in p["routes"] if r["route"]=="HISTORICAL")!=p["coverage"]["historical_eligible"]):
            raise ValueError("Plan partition differs")
    return s

def inspect(s,profile,*,clock=selection.z.now_utc,access=lambda:False):
    empty=dict(state="UNINITIALIZED",can_prepare=False,can_stop=False,cycles=0,remaining_cycles=runtime.CONFIG["max_cycles"],
               expires_utc=None,last=None,route_ready=False,plan=None,execution="DISABLED")
    if s is None:return empty
    try:
        _validate(s)
        if not contract(profile) or not runtime._allowed(access):raise ValueError("Access or policy changed")
        st=wb.inspect(s["workbench"],profile,clock=clock,access=access)
        if st["state"]=="RESTART_REQUIRED":raise ValueError("Session changed")
        p=s["plan"]
        ready=bool(p and st["state"] in (*runtime.ACTIVE,"LIMIT_REACHED") and wb._stamp(p["observed_utc"])<=wb._at(clock)<wb._stamp(p["expires_utc"]))
        return dict(empty,**{k:st[k] for k in ("state","can_prepare","can_stop","cycles","remaining_cycles","expires_utc","last")},
                    route_ready=ready,plan=deepcopy(p))
    except Exception:return dict(empty,state="RESTART_REQUIRED")

def initialize(profile,*,fetch,registry_factory,clock=selection.z.now_utc,access=lambda:False):
    if not contract(profile) or not runtime._allowed(access):return dict(state=None,setup=None)
    out=wb.initialize(profile,fetch=fetch,registry_factory=registry_factory,clock=clock,access=access)
    if out["state"] is None:return out
    s=_seal(dict(version=VERSION,policy_id=POLICY_ID,workbench=out["state"],plan=None));_validate(s)
    return dict(state=s,setup=out["setup"])

def observe(s,profile,*,fetch,registry_factory,clock=selection.z.now_utc,access=lambda:False):
    if not inspect(s,profile,clock=clock,access=access)["can_prepare"]:
        return dict(state=s,reason="SESSION_UNAVAILABLE")
    held=[]
    def once():
        if held:raise ValueError("Repeated source read")
        saved=fetch();held.append(saved);return saved
    out=wb.prepare_cycle(s["workbench"],profile,deepcopy(TASK),fetch=once,registry_factory=registry_factory,clock=clock,access=access)
    w=out["state"];p=None;reason="OBSERVATION_WITHHELD"
    if out["reason"]=="OBSERVED" and len(held)==1:
        try:
            rt=w["runtime"];obs=rt["history"][-1];saved=held[0];ref=saved["ref"];now=wb._at(clock)
            if (not runtime._allowed(access) or not contract(profile) or runtime._tag(ref,rt["session_id"])!=rt["account_tag"]
                or not wb._stamp(obs["finished_utc"])<=now<wb._stamp(rt["expires_utc"])):
                raise ValueError("Observation boundary differs")
            m=rr.report(saved,ref,now=now);c=selection._catalog(m);coverage=wb.aggregate._check_catalog(c)
            if (coverage!=obs["research"] or m["batch_state"]!="VERIFIED" or not wb._stamp(obs["started_utc"])<=wb._stamp(m["source_read_started_utc"])<=wb._stamp(saved["finished"])<=wb._stamp(obs["finished_utc"])):
                raise ValueError("Exact observation source differs")
            routes=_partition(m["lanes"],coverage)
            expires=min(wb._stamp(m["expires_utc"]),wb._stamp(rt["expires_utc"]),wb._stamp(obs["finished_utc"])+timedelta(seconds=TTL))
            if not runtime._allowed(access) or not now<=wb._at(clock)<expires:raise ValueError("Source expired")
            p=_seal(dict(cycle=len(rt["history"]),runtime_digest=rt["runtime_digest"],coverage=coverage,observed_utc=obs["finished_utc"],
                         expires_utc=expires.isoformat(),registry_count=obs["registry_count"],routes=routes,
                         next_route=next(r["route"] for r in routes if r["lanes"]),evidence_digest=risk.digest(m["lanes"])))
            reason="ROUTED"
        except Exception:p=None;reason="ROUTING_WITHHELD"
    state=_seal(dict(version=VERSION,policy_id=POLICY_ID,workbench=w,plan=p));_validate(state)
    return dict(state=state,reason=reason)

def stop(s,*,clock=selection.z.now_utc):
    _validate(s)
    out=_seal(dict(version=VERSION,policy_id=POLICY_ID,workbench=wb.stop(s["workbench"],clock=clock),plan=None))
    _validate(out);return out

def self_test(profile):
    """Local verified fixtures only; no model transport or external data."""
    checks=[]
    def check(label,fn):
        try:ok=fn() is True
        except Exception:ok=False
        checks.append(dict(label=label,status="PASS" if ok else "FAIL"))
    def rejects(fn):
        try:fn()
        except Exception:return True
        return False
    g,at=readiness.integrated._load("genesis");cur,ct=readiness.integrated._load("current")
    allow=lambda:True
    def args(s=g,t=at,**kw):
        reads=[];db=wb._FixtureRegistry(s["ref"],t)
        def fetch():reads.append(1);return s
        a=dict(fetch=fetch,registry_factory=lambda:db,clock=lambda:t,access=allow);a.update(kw)
        return a,reads,db
    a,reads,db=args()
    init=initialize(profile,**a);base=init["state"]
    at_current,_,_=args(cur,ct);current=initialize(profile,**at_current)["state"]
    def run(s=base,source=g,t=at,**kw):
        a,reads,db=args(source,t,**kw);out=observe(s,profile,**a)
        return out["state"],out["reason"],reads,db
    st,why,rc,rd=run();cs,cwhy,_,_=run(current,cur,ct)
    gm=rr.report(g,g["ref"],now=at);cm=rr.report(cur,cur["ref"],now=ct)
    rows=gm["lanes"];cov=wb.aggregate._check_catalog(selection._catalog(gm))
    def counts(s):return {r["route"]:r["lanes"] for r in s["plan"]["routes"]}
    def stat(s=st,t=at,**kw):
        a=dict(clock=lambda:t,access=allow);a.update(kw);return inspect(s,profile,**a)
    check("Pinned workbench and intake contracts",lambda:contract(profile))
    check("No initialized session on page entry",lambda:stat(None)["state"]=="UNINITIALIZED" and not stat(None)["can_prepare"])
    check("Fresh 10/10 initialization; one source and registry read",lambda:base is not None and init["setup"]["passed"]==10 and reads==[1] and db.reads==1)
    check("Initialization has no plan, attempt or AI preview",lambda:base["plan"] is None and base["workbench"]["attempts"]==[] and base["workbench"]["preview"] is None)
    check("Access required for initialization",lambda:initialize(profile,**dict(a,access=lambda:False))["state"] is None)
    check("Observation-only cycle uses one authorized source and registry read",lambda:why=="ROUTED" and rc==[1] and rd.reads==1 and st["workbench"]["attempts"]==[] and st["workbench"]["preview"] is None)
    check("All 162 frozen lanes partition exactly once",lambda:sum(counts(st).values())==162 and st["plan"]["coverage"]==cov)
    check("Genesis delayed capture and awaiting first partition",lambda:counts(st)["CAPTURE"]==36 and counts(st)["WAIT"]==126 and st["plan"]["next_route"]=="CAPTURE")
    check("Shared scopes counted once within route",lambda:sum(r["scopes"] for r in st["plan"]["routes"])==17 and next(r["scopes"] for r in st["plan"]["routes"] if r["route"]=="CAPTURE")==2)
    check("Current reviewed reference never outranks operational capture",lambda:cwhy=="ROUTED" and counts(cs)["CURRENT"]==1 and counts(cs)["DOCUMENT"]==14 and cs["plan"]["next_route"]=="CAPTURE")
    check("Current manifest exact intake matches runtime",lambda:cs["plan"]["coverage"]["current_eligible"]==1 and cs["plan"]["coverage"]==wb.aggregate._check_catalog(selection._catalog(cm)))
    check("No individual lane, raw account identity or market economics persisted",lambda:g["ref"] not in str(st) and rows[0]["lane_id"] not in str(st) and "net_pct" not in str(st))
    check("Plan freshness and start time",lambda:stat()["route_ready"] and not stat(t=at-timedelta(seconds=1))["route_ready"])
    check("Plan expires within three minutes",lambda:not stat(t=wb._stamp(st["plan"]["expires_utc"]))["route_ready"])
    check("Session expiry prevents new cycle",lambda:not stat(t=wb._stamp(st["workbench"]["runtime"]["expires_utc"]))["can_prepare"])
    check("Access loss hides route",lambda:stat(access=lambda:False)["plan"] is None and not stat(access=lambda:False)["can_prepare"])
    check("Stopped session drops advisory and cannot observe",lambda:stat(stop(st))["state"]=="STOPPED" and stat(stop(st))["plan"] is None and not stat(stop(st))["can_prepare"])
    check("Incomplete row set rejected",lambda:rejects(lambda:_partition(rows[:-1],cov)))
    check("Duplicate lane rejected",lambda:rejects(lambda:_partition(rows+[rows[0]],cov)))
    check("Different shared scope revision rejected",lambda:rejects(lambda:_partition([dict(rows[0],revision=999999)]+rows[1:],cov)))
    check("Changed observation coverage rejected",lambda:rejects(lambda:_partition(rows,dict(cov,current_eligible=1))))
    check("Unverified lane rejected",lambda:rejects(lambda:_partition([dict(rows[0],verified=False)]+rows[1:],cov)))
    check("Any execution authority rejected",lambda:rejects(lambda:_route(dict(rows[0],paper_qualified=True))))
    check("Unverified source or batch withheld",lambda:all(rejects(lambda:_route(dict(rows[0],availability=x))) for x in BLOCKED))
    check("Awaiting first and inside grace are waits",lambda:all(_route(dict(rows[0],state="CONTEXT_WITHHELD",availability=x))=="WAIT" for x in ("AWAITING_FIRST","CAPTURE_PENDING")))
    check("Delayed, unknown calendar and quality routes require inspection",lambda:all(_route(dict(rows[0],state="CONTEXT_WITHHELD",availability=x))=="CAPTURE" for x in ("CAPTURE_DELAYED","CALENDAR_UNKNOWN","QUALITY_WITHHELD")))
    check("Unmeasured comparison is not treated as failed screen",lambda:_route(dict(rows[0],state="CONTEXT_WITHHELD",availability="UNMEASURED"))=="CONTEXT")
    check("All existing comparable intake states covered",lambda:all(_route(dict(rows[0],state=k,availability="FINAL_TRIAL_CONTEXT" if k=="INTAKE_FINAL" else "CURRENT_CONTEXT",context_available=True,research_intake_eligible=k in rr.INTAKE))==v for k,v in STATE_ROUTES.items()))
    check("Current and final-trial horizons cannot be interchanged",lambda:rejects(lambda:_route(dict(rows[0],state="INTAKE_CURRENT",availability="FINAL_TRIAL_CONTEXT",context_available=True,research_intake_eligible=True))))
    check("Changed advisory digest withheld",lambda:stat(dict(st,plan=dict(st["plan"],next_route="WAIT")))["state"]=="RESTART_REQUIRED")
    check("Resealed wrong route rejected by partition integrity",lambda:stat(_seal(dict(st,plan=_seal(dict(st["plan"],next_route="WAIT")))))["state"]=="RESTART_REQUIRED")
    bad=deepcopy(g);bad["ref"]="f"*64
    halted,hwhy,_,_=run(st,bad)
    check("Account mismatch clears route and halts",lambda:hwhy!="ROUTED" and halted["plan"] is None and stat(halted)["state"]=="HALTED")
    old,owhy,_,_=run(st,g,at+timedelta(seconds=1))
    check("Old source capture cannot be rerouted as fresh",lambda:owhy!="ROUTED" and old["plan"] is None)
    badreg=wb._FixtureRegistry(g["ref"],at,registered=False)
    withheld,wwhy,_,_=run(st,registry_factory=lambda:badreg)
    check("Registry failure clears route",lambda:wwhy!="ROUTED" and withheld["plan"] is None)
    check("No read on inspect",lambda:stat()["route_ready"] and rc==[1] and rd.reads==1)
    return checks

SELF_TEST_COUNT=35
