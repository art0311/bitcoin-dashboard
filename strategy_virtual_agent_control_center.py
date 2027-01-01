"""Step250: unified, read-only AI research agent control center.

One explicit fresh overview uses Step240 readiness and the same underlying
Step233 manifest and Step247 operational partition. Other pages are inspected
only through their already-bound local session snapshots. Nothing is renewed,
combined into a global permission, or dispatched to an AI or broker.
"""
from __future__ import annotations
from collections import Counter
from copy import deepcopy
from datetime import timedelta
import strategy_virtual_agent_task_outcomes as outcomes

planner,router,wb,runtime,risk,selection,readiness,rr=(outcomes.planner,outcomes.router,outcomes.wb,outcomes.runtime,outcomes.risk,outcomes.selection,outcomes.readiness,outcomes.rr)
adapter=wb.adapter
VERSION="STEP250_UNIFIED_RESEARCH_AGENT_CONTROL_CENTER_V1"
PINNED_OUTCOMES="fe2023b0097b9865ff071aaa2d00fcd584915462252bada893acab4b05b1cec1"
TTL=180
VIEWS={
    "readiness":("240","Final agent readiness"),
    "runtime":("241","Research agent runtime"),
    "model":("242","AI model interface"),
    "aggregate":("243","AI research context"),
    "lane":("244","AI strategy context"),
    "pair":("245","AI research comparison"),
    "workbench":("246","AI research agent workbench"),
    "router":("247","Research agent task routing"),
    "planner":("248","Research agent task planning & handoff"),
    "outcomes":("249","Research agent task outcomes")
}
SESSION_NAMES={"runtime":"Research runtime","workbench":"AI workbench","router":"Operational routing",
               "planner":"Supervised task planning","outcomes":"Research outcomes"}
def _policy():
    return risk.digest(dict(version=VERSION,outcomes=PINNED_OUTCOMES,views=VIEWS,ttl=TTL,
        routes=list(router.ROUTES),authority="READ_ONLY_CONTROL_CENTER_AND_NAVIGATION_ONLY",
        execution="DISABLED"))
POLICY_ID=_policy()
def contract(profile):
    try:return _policy()==POLICY_ID and outcomes.POLICY_ID==PINNED_OUTCOMES and outcomes.contract(profile)
    except Exception:return False
def _seal(s):return wb._seal(s)
def _stamp(s):return wb._stamp(s)
def _at(clock):return wb._at(clock)
def _int(x,lo,hi):return type(x) is int and lo<=x<=hi
def _hex(x):return wb.replay._hex(x)
def _validate(s):
    if (type(s) is not dict or set(s)!={"version","policy_id","profile_id","state","reason","started_utc","finished_utc",
        "expires_utc","checks","coverage","registry_count","routes","next_route","evidence_digest","execution","digest"}
        or s["version"]!=VERSION or s["policy_id"]!=POLICY_ID or not _hex(s["profile_id"]) or _seal(s)!=s
        or s["execution"]!="DISABLED" or s["state"] not in ("VERIFIED","WITHHELD")
        or s["reason"] not in ("OK","VERIFICATION_WITHHELD","SOURCE_WITHHELD")):raise ValueError("Overview identity differs")
    started,finished,expires=(_stamp(s[k]) for k in ("started_utc","finished_utc","expires_utc"))
    if not started<=finished<=expires<=finished+timedelta(seconds=TTL):raise ValueError("Overview chronology differs")
    if (type(s["checks"]) is not list or len(s["checks"])!=len(readiness.CHECKS)
        or [(x["check"],x["label"]) for x in s["checks"]]!=[(k,label) for k,label,_,_ in readiness.CHECKS]
        or any(set(x)!={"check","label","status"} or x["status"] not in ("PASS","WITHHELD","NOT RUN") for x in s["checks"])):
        raise ValueError("Engineering checks differ")
    if s["state"]=="WITHHELD":
        if s["reason"]=="OK" or any(s[k] is not None for k in ("coverage","registry_count","routes","next_route","evidence_digest")):
            raise ValueError("Withheld overview has research data")
        return s
    if (s["reason"]!="OK" or not finished<expires or any(x["status"]!="PASS" for x in s["checks"])
        or finished-started>timedelta(seconds=readiness.TTL_SECONDS) or not outcomes._identity_valid(outcomes._identity(s))):
        raise ValueError("Verified overview differs")
    routes=s["routes"]
    if type(routes) is not list or [r["route"] for r in routes]!=list(router.ROUTES):raise ValueError("Route order differs")
    count=0;cohorts=Counter()
    for r in routes:
        if (set(r)!={"route","lanes","scopes","cohorts"} or not _int(r["lanes"],0,162) or not _int(r["scopes"],0,min(r["lanes"],17))
            or (r["lanes"]==0)!=(r["scopes"]==0) or set(r["cohorts"])!=set(rr.NAMES)
            or any(not _int(v,0,162) for v in r["cohorts"].values()) or sum(r["cohorts"].values())!=r["lanes"]):raise ValueError("Route row differs")
        count+=r["lanes"];cohorts.update(r["cohorts"])
    if (count!=162 or dict(cohorts)!={k:len(rr.handoff.rob.roster(k)) for k in rr.NAMES}
        or s["next_route"]!=next(r["route"] for r in routes if r["lanes"])
        or next(r["lanes"] for r in routes if r["route"]=="CURRENT")!=s["coverage"]["current_eligible"]
        or next(r["lanes"] for r in routes if r["route"]=="HISTORICAL")!=s["coverage"]["historical_eligible"]):raise ValueError("Overview partition differs")
    return s

def refresh(profile,*,fetch,registry_factory,clock=selection.z.now_utc,access=lambda:False):
    """One explicit engineering/source/registry read; no other session touched."""
    if not contract(profile) or not runtime._allowed(access):return None
    started=_at(clock);held=[];registries=[]
    checks=[dict(check=k,label=label,status="NOT RUN") for k,label,_,_ in readiness.CHECKS]
    def once():
        if held or not runtime._allowed(access):raise ValueError("Repeated or unauthorized source")
        saved=fetch();held.append(saved);return saved
    def registry_once():
        if registries or not runtime._allowed(access):raise ValueError("Repeated or unauthorized registry")
        reg=registry_factory();registries.append(1);return reg
    reason="VERIFICATION_WITHHELD";data=None
    try:
        p=readiness.run(profile,fetch=once,registry_factory=registry_once,clock=clock,access=access)
        if p["policy_id"]!=readiness.POLICY_ID or p["profile_id"]!=risk.digest(profile):raise ValueError("Readiness policy differs")
        checks=[{k:x[k] for k in ("check","label","status")} for x in p["checks"]]
        if p["verified"] is True and p["state"]==readiness.READY and len(held)==len(registries)==1:
            reason="SOURCE_WITHHELD";saved=held[0]
            if not readiness.current(p,saved,profile,clock=clock,access=access):raise ValueError("Readiness source differs")
            now=_at(clock);m=rr.report(saved,saved["ref"],now=now);c=selection._catalog(m);coverage=wb.aggregate._check_catalog(c)
            if readiness._summary(c)!=p["research"] or m["batch_state"]!="VERIFIED" or not started<=_stamp(m["source_read_started_utc"])<=_stamp(saved["finished"])<=now:
                raise ValueError("Source differs from readiness verification")
            routes=router._partition(m["lanes"],coverage)
            finished=_at(clock);expires=min(_stamp(p["expires_utc"]),_stamp(m["expires_utc"]),finished+timedelta(seconds=TTL))
            if not runtime._allowed(access) or not contract(profile) or not now<=finished<expires or finished-started>timedelta(seconds=readiness.TTL_SECONDS):
                raise ValueError("Display window unavailable")
            data=dict(state="VERIFIED",reason="OK",coverage=coverage,registry_count=p["registry"]["count"],routes=routes,
                      next_route=next(r["route"] for r in routes if r["lanes"]),evidence_digest=risk.digest(m["lanes"]),
                      finished_utc=finished.isoformat(),expires_utc=expires.isoformat())
    except Exception:data=None
    if not runtime._allowed(access) or not contract(profile):return None
    if data is None:
        finished=max(started,_at(clock))
        data=dict(state="WITHHELD",reason=reason,coverage=None,registry_count=None,routes=None,next_route=None,evidence_digest=None,
                  finished_utc=finished.isoformat(),expires_utc=finished.isoformat())
    s=_seal(dict(version=VERSION,policy_id=POLICY_ID,profile_id=risk.digest(profile),started_utc=started.isoformat(),
                 checks=checks,execution="DISABLED",**data))
    _validate(s);return s

def inspect_overview(s,profile,*,clock=selection.z.now_utc,access=lambda:False):
    if not contract(profile) or not runtime._allowed(access):return dict(state="WITHHELD",snapshot=None)
    if s is None:return dict(state="NOT_RUN",snapshot=None)
    try:
        _validate(s);now=_at(clock)
        if s["profile_id"]!=risk.digest(profile) or now<_stamp(s["finished_utc"]):raise ValueError("Overview binding or clock differs")
        state="WITHHELD" if s["state"]=="WITHHELD" else "VERIFIED" if now<_stamp(s["expires_utc"]) else "HISTORICAL"
        return dict(state=state,snapshot=deepcopy(s))
    except Exception:return dict(state="WITHHELD",snapshot=None)

def settings(key,master,probe,route_flags):
    """Return strictly boolean current configuration only; never an API key or hash."""
    return dict(key_configured=adapter.key_present(key),workbench_enabled=master=="1",probe_enabled=probe=="1",
                routes={k:route_flags.get(k)=="1" for k in wb.ROUTES})
def _settings_valid(cfg):
    return (type(cfg) is dict and set(cfg)=={"key_configured","workbench_enabled","probe_enabled","routes"} and
        all(type(cfg[k]) is bool for k in ("key_configured","workbench_enabled","probe_enabled")) and
        type(cfg["routes"]) is dict and set(cfg["routes"])==set(wb.ROUTES) and all(type(v) is bool for v in cfg["routes"].values()))
def _bound(ui,binding,policy=None):
    return (type(ui) is dict and ui.get("binding")==binding and (policy is None or ui.get("policy")==policy)
            and not ui.get("interrupted",False))
def _tests(ui,count):
    checks=ui.get("checks") or []
    if not isinstance(checks,list) or any(type(c) is not dict or c.get("status") not in ("PASS","FAIL") for c in checks):return "WITHHELD"
    if not checks:return "NOT RUN"
    n=sum(c["status"]=="PASS" for c in checks)
    return f"{n}/{count}" if len(checks)==count else "WITHHELD"
def _compare(overview,identity):
    if overview["state"]!="VERIFIED" or identity is None:return "NOT COMPARED"
    try:
        return "MATCHED" if not outcomes._changes(outcomes._identity(overview["snapshot"]),identity) else "DIFFERENT SNAPSHOT"
    except Exception:return "NOT COMPARED"
def _label(s):
    return {"UNINITIALIZED":"NOT INITIALIZED","INITIALIZED":"INITIALIZED","IDLE_NO_ELIGIBLE":"IDLE","REVIEW_REQUIRED":"REVIEW REQUIRED",
            "LIMIT_REACHED":"CYCLE LIMIT","HALTED":"HALTED","STOPPED":"STOPPED","EXPIRED":"EXPIRED","RESTART_REQUIRED":"WITHHELD"}.get(s,"WITHHELD")
def _panel(k,status="NOT INITIALIZED",detail="No local session inspected",observed=None,expiry=None,tests="NOT RUN",comparison="NOT COMPARED"):
    return dict(key=k,step=VIEWS[k][0],name=SESSION_NAMES[k],view=VIEWS[k][1],status=status,detail=detail,observed_utc=observed,
                expires_utc=expiry,tests=tests,comparison=comparison)
def _session(k,ui,binding,profile,clock,access,overview,planner_ui=None):
    """Summarize only one independent session. A bad state cannot leak into another."""
    if ui is None:return _panel(k)
    mod={"runtime":runtime,"workbench":wb,"router":router,"planner":planner,"outcomes":outcomes}[k]
    if not _bound(ui,binding,None if k=="runtime" else mod.POLICY_ID):return _panel(k,"WITHHELD","Local account, policy or interrupted state differs")
    try:
        tests="N/A" if k=="runtime" else _tests(ui,mod.SELF_TEST_COUNT)
        if k=="outcomes":
            source=planner_ui.get("session") if _bound(planner_ui,binding,planner.POLICY_ID) and _tests(planner_ui,planner.SELF_TEST_COUNT)==f"{planner.SELF_TEST_COUNT}/{planner.SELF_TEST_COUNT}" else None
            if ui.get("ledger") is None:return _panel(k,"NOT INITIALIZED","No local outcome register",tests=tests)
            st=outcomes.inspect(ui["ledger"],source,profile,clock=clock,access=access)
            if not st["valid"]:return _panel(k,"WITHHELD","Outcome register integrity or profile differs",tests=tests)
            rows=st["rows"]
            if not rows:return _panel(k,"EMPTY","No recorded local outcomes · linked receipt "+st["source_status"].lower(),tests=tests)
            e=rows[-1];f=e["followup"];c=e["source"]
            identity=f["identity"] if f and f["state"] in ("UNCHANGED","CHANGED") else c["identity"]
            observed=f["finished_utc"] if f and f["finished_utc"] else e["recorded_utc"]
            return _panel(k,"RECORDED",f"{len(rows)}/{outcomes.CAP} local outcomes · latest: {outcomes.OUTCOMES[e['outcome']]} · follow-up: {f['state'] if f else 'NOT OBSERVED'}",
                observed,None,tests,_compare(overview,identity))
        raw=ui.get({"runtime":"runtime","workbench":"workbench","router":"session","planner":"session"}[k])
        s=mod.inspect(raw,profile,clock=clock,access=access)
        if s["state"]=="RESTART_REQUIRED":return _panel(k,"WITHHELD","Local session integrity, profile or clock differs",tests=tests)
        detail=f"{s['cycles']}/{runtime.CONFIG['max_cycles']} observation cycles"
        obs=s["last"]["finished_utc"] if s["last"] else None
        label=_label(s["state"]);comparison="NOT COMPARED";expiry=s["expires_utc"]
        if k=="workbench":
            detail+=f" · {s['attempts']}/{wb.MAX_ATTEMPTS} reserved AI attempts · {s['passed']} validated"
            if raw and raw["attempts"]:
                last=raw["attempts"][-1]
                tokens=sum(e["usage"]["total_tokens"] for e in raw["attempts"] if e["usage"])
                detail+=f" · last attempt {last['status']} · {tokens} accepted response tokens (not billing)"
        elif k=="router" and s["plan"]:
            p=s["plan"];label="ROUTED" if s["route_ready"] else "HISTORICAL ROUTE"
            detail+=f" · {router.ROUTES[p['next_route']][0]}"
            comparison=_compare(overview,outcomes._identity(p));obs=p["observed_utc"];expiry=p["expires_utc"]
        elif k=="planner" and s["draft"]:
            d=s["draft"];label={"PENDING":"AWAITING REVIEW","APPROVED":"WAIT ACKNOWLEDGED" if d["kind"]=="WAIT" else "HANDOFF VERIFIED",
                "OPENED":"VIEW OPENED","EXPIRED":"HISTORICAL PLAN"}.get(s["decision"],label)
            if s["decision"]=="OPENED" and (_at(clock)>=_stamp(d["source"]["expires_utc"]) or s["state"]=="EXPIRED"):label="HISTORICAL PLAN"
            detail+=f" · {d['task']}"
            comparison=_compare(overview,outcomes._identity(d["source"]));obs=d["source"]["observed_utc"];expiry=d["source"]["expires_utc"]
        elif k=="planner" and s["decision"] in ("DECLINED","WITHHELD"):
            label=s["decision"]
        return _panel(k,label,detail,obs,expiry,tests,comparison)
    except Exception:return _panel(k,"WITHHELD","Local session could not be interpreted safely")
def _probe(ui,binding,profile,cfg,clock):
    out=dict(status="NOT TESTED",observed_utc=None,attempts=None,tokens=None)
    if ui is None:return out
    if not _bound(ui,binding):return dict(out,status="WITHHELD")
    try:
        scope=(adapter.POLICY_ID,risk.digest(profile),cfg["key_configured"],cfg["probe_enabled"])
        if ui["scope"]!=scope:return dict(out,status="CONFIGURATION CHANGED")
        if not _int(ui["attempts"],0,adapter.MAX_ATTEMPTS):raise ValueError("Attempt count differs")
        out["attempts"]=ui["attempts"]
        r=ui.get("result");finished=ui.get("finished")
        if r is None:return out
        if not ui["attempts"] or not finished or _stamp(finished.isoformat())>_at(clock) or type(r) is not dict or set(r)!={"status","reason","attempted","usage","execution","submission_allowed"} or r["execution"]!="DISABLED" or r["submission_allowed"] is not False or type(r["attempted"]) is not bool:
            raise ValueError("Probe result differs")
        if r["status"]=="PASSED" and r["reason"]=="OK" and r["attempted"] is True:
            t=wb._usage(r["usage"]);out.update(status="HISTORICAL PASS",tokens=t["total_tokens"],observed_utc=finished.isoformat())
        elif r["status"]=="WITHHELD" and r["reason"] in adapter.REASONS and r["reason"]!="OK" and r["usage"] is None:
            out.update(status="HISTORICAL WITHHELD",observed_utc=finished.isoformat())
        else:raise ValueError("Probe identity differs")
        return out
    except Exception:return dict(status="WITHHELD",observed_utc=None,attempts=None,tokens=None)

def consolidate(snapshot,local,binding,profile,cfg,*,clock=selection.z.now_utc,access=lambda:False):
    """No network, refresh, model, selection or state mutation. No key/preview returned."""
    blocked=dict(valid=False,overview=dict(state="WITHHELD",snapshot=None),panels=[],model=None,execution="DISABLED")
    if not contract(profile) or not runtime._allowed(access) or not _settings_valid(cfg) or type(local) is not dict:return blocked
    overview=inspect_overview(snapshot,profile,clock=clock,access=access)
    panels=[_session(k,local.get(k),binding,profile,clock,access,overview,local.get("planner")) for k in SESSION_NAMES]
    probe=_probe(local.get("model"),binding,profile,cfg,clock)
    model=dict(key_configured=cfg["key_configured"],probe_enabled=cfg["probe_enabled"],workbench_enabled=cfg["workbench_enabled"],probe=probe,
        routes=[dict(key=k,label=wb.MODES[k],route_enabled=cfg["routes"][k],
                     workbench_configured=cfg["routes"][k] and cfg["workbench_enabled"] and cfg["key_configured"],view=VIEWS[k][1]) for k in wb.ROUTES])
    if not runtime._allowed(access):return blocked
    return dict(valid=True,overview=overview,panels=panels,model=model,execution="DISABLED")

def navigation(key,*,access=lambda:False):
    """Navigation only; never target a trade/execution view."""
    if type(key) is not str or not runtime._allowed(access):return None
    if key in VIEWS:return VIEWS[key][1]
    if key in router.ROUTES:return router.ROUTES[key][1]
    return None

def self_test(profile):
    """Real existing research fixtures and local session states; no external I/O."""
    checks=[]
    def check(label,fn):
        try:ok=fn() is True
        except Exception:ok=False
        checks.append(dict(label=label,status="PASS" if ok else "FAIL"))
    g,at=readiness.integrated._load("genesis");cur,ct=readiness.integrated._load("current")
    later=at+timedelta(seconds=1);fresh=planner._fresh_fixture(g,at,later);allow=lambda:True
    def args(source=g,t=at,count=0,registered=True,**kw):
        reads=[];db=wb._FixtureRegistry(source["ref"],t,count=count,registered=registered)
        def fetch():reads.append(1);return source
        a=dict(fetch=fetch,registry_factory=lambda:db,clock=lambda:t,access=allow);a.update(kw)
        return a,reads,db
    def run(source=g,t=at,**kw):
        a,reads,db=args(source,t,**kw)
        return refresh(profile,**a),reads,db
    snap,reads,db=run();other,_,_=run(count=1);unreg,ur,ud=run(registered=False);stale,_,_=run(t=later)
    current,_,_=run(cur,ct)
    a,_,_=args();initial=planner.initialize(profile,**a)["state"];pending=planner.prepare(initial,profile,**a)["state"]
    a,_,_=args(fresh,later);approved=planner.review(pending,profile,pending["draft"]["digest"],True,**a)["state"]
    opened=planner.open_handoff(approved,profile,approved["receipt"]["digest"],clock=lambda:later,access=allow)["state"]
    empty=outcomes.new(profile,access=allow)
    c=outcomes.inspect(empty,opened,profile,clock=lambda:later,access=allow)["candidate"]
    logged=outcomes.record(empty,opened,profile,c["digest"],"INSPECTED_FOLLOW_UP",True,clock=lambda:later,access=allow)["state"]
    key="sk-fake-test-only";cfg=settings(key,"1","1",{"aggregate":"1","lane":"1","pair":"0"})
    disabled=settings("","0","0",{})
    def ui(mod,**kw):return dict(binding="bound",policy=mod.POLICY_ID,checks=[dict(status="PASS")]*mod.SELF_TEST_COUNT,interrupted=False,**kw)
    task=dict(mode="aggregate",cohort="",lanes=[])
    a,_,_=args();pw=wb.prepare_cycle(initial["router"]["workbench"],profile,task,key,"1","1",**a)["state"]
    reserved=wb.reserve(pw,profile,task,key,"1","1",True,clock=lambda:at,access=allow)
    local=dict(runtime=dict(binding="bound",runtime=pending["router"]["workbench"]["runtime"]),
        workbench=ui(wb,workbench=reserved["state"]),router=ui(router,session=pending["router"]),
        planner=ui(planner,session=opened),outcomes=ui(outcomes,ledger=logged),
        model=dict(binding="bound",scope=(adapter.POLICY_ID,risk.digest(profile),True,True),attempts=1,
            result=dict(status="PASSED",reason="OK",attempted=True,usage=dict(input_tokens=100,output_tokens=24,total_tokens=124),execution="DISABLED",submission_allowed=False),finished=at,interrupted=False))
    a,_,_=args()
    validated=wb.complete(reserved["state"],reserved["ticket"],profile,task,key,"1","1",**a,
        transport=lambda secret,body:wb.aggregate.fixture(wb._input(task,reserved["ticket"]["preview"]["inner"])))
    # Synthetic all-WAIT projection checks chart/summary classification only;
    # this is not evidence that a deployed catalog has this partition.
    wait_routes=[dict(row,lanes=162,scopes=17,cohorts={k:len(rr.handoff.rob.roster(k)) for k in rr.NAMES}) if row["route"]=="WAIT"
        else dict(row,lanes=0,scopes=0,cohorts={k:0 for k in rr.NAMES}) for row in snap["routes"]]
    wait_snapshot=_seal(dict(snap,routes=wait_routes,next_route="WAIT"))
    before=deepcopy(local)
    def view(s=snap,loc=local,t=later,config=cfg,**kw):
        a=dict(clock=lambda:t,access=allow);a.update(kw);return consolidate(s,loc,"bound",profile,config,**a)
    def panel(k,**kw):return next(p for p in view(**kw)["panels"] if p["key"]==k)
    def changed(k,**kw):return dict(local,**{k:dict(local[k],**kw)})
    def status(s=snap,t=at,**kw):
        a=dict(clock=lambda:t,access=allow);a.update(kw);return inspect_overview(s,profile,**a)["state"]
    check("Pinned Step249 and all existing upstream contracts",lambda:contract(profile))
    check("Explicit overview uses one source and registry read",lambda:status()=="VERIFIED" and reads==[1] and db.reads==1)
    check("Engineering checks all pass",lambda:len(snap["checks"])==10 and all(x["status"]=="PASS" for x in snap["checks"]))
    check("Exact complete catalog, not a strategy qualification",lambda:snap["coverage"]==dict(verified_sources=5,verified_scopes=17,verified_lanes=162,current_eligible=0,historical_eligible=0))
    check("Every lane uniquely partitioned by existing routing policy",lambda:sum(r["lanes"] for r in snap["routes"])==162 and snap["next_route"]=="CAPTURE")
    check("Registry count verified below existing cap",lambda:snap["registry_count"]==0 and other["registry_count"]==1)
    check("Current reviewed reference remains research-only",lambda:current["coverage"]["current_eligible"]==1 and current["execution"]=="DISABLED")
    check("Unregistered registry withholds all overview evidence",lambda:unreg["state"]=="WITHHELD" and unreg["coverage"] is None and ur==[1] and ud.reads==1)
    check("Stale source read withheld",lambda:stale["state"]=="WITHHELD")
    check("No access: no read or overview",lambda:run(access=lambda:False)[0] is None and run(access=lambda:False)[1]==[])
    check("Empty page is not a verified snapshot",lambda:status(None)=="NOT_RUN")
    check("Expired snapshot is historical without renewal",lambda:status(t=_stamp(snap["expires_utc"]))=="HISTORICAL")
    check("Reverse clock withholds snapshot",lambda:status(t=at-timedelta(seconds=1))=="WITHHELD")
    check("Tampered snapshot withheld",lambda:status(dict(snap,registry_count=1))=="WITHHELD")
    check("Resealed inconsistent partition withheld",lambda:status(_seal(dict(snap,next_route="WAIT")))=="WITHHELD")
    check("Resealed nonpassing engineering result withheld",lambda:status(_seal(dict(snap,checks=[dict(snap["checks"][0],status="WITHHELD"),*snap["checks"][1:]])))=="WITHHELD")
    check("Configuration exposes only booleans, not credential or hash",lambda:_settings_valid(cfg) and key not in str(cfg) and not disabled["key_configured"])
    check("Exact flag values required",lambda:settings(key,1,True,{"aggregate":True})==settings(key,"0","0",{}))
    check("Initial control center has no implicit sessions",lambda:all(p["status"]=="NOT INITIALIZED" for p in view(None,{})["panels"]))
    check("Independent runtime remains idle",lambda:panel("runtime")["status"]=="IDLE" and panel("runtime")["comparison"]=="NOT COMPARED")
    check("Workbench reserved attempt stays reserved, not a pass",lambda:"1/3 reserved AI attempts" in panel("workbench")["detail"] and "last attempt RESERVED" in panel("workbench")["detail"])
    check("Exact route identity matches fresh overview",lambda:panel("router")["status"]=="ROUTED" and panel("router")["comparison"]=="MATCHED")
    check("Same totals differing registry count is not a match",lambda:panel("router",s=other)["comparison"]=="DIFFERENT SNAPSHOT")
    check("Opened planner is independent, no renewed approval",lambda:panel("planner")["status"]=="VIEW OPENED" and panel("planner")["comparison"]=="MATCHED")
    check("Recorded outcome shown as local only",lambda:panel("outcomes")["status"]=="RECORDED" and panel("outcomes")["comparison"]=="MATCHED")
    check("Historical overview cannot claim a current comparison",lambda:panel("router",t=_stamp(snap["expires_utc"]))["comparison"]=="NOT COMPARED")
    check("Expired source route becomes historical",lambda:panel("router",t=_stamp(pending["draft"]["source"]["expires_utc"]))["status"]=="HISTORICAL ROUTE")
    check("Wrong account is withheld independently",lambda:panel("router",loc=changed("router",binding="different"))["status"]=="WITHHELD" and panel("planner",loc=changed("router",binding="different"))["status"]=="VIEW OPENED")
    check("Interrupted local state withheld",lambda:panel("workbench",loc=changed("workbench",interrupted=True))["status"]=="WITHHELD")
    check("Tampered local runtime withheld",lambda:panel("runtime",loc=changed("runtime",runtime=dict(local["runtime"]["runtime"],terminal="FORGED")))["status"]=="WITHHELD")
    check("Historical synthetic pass verified by response shape",lambda:view()["model"]["probe"]["status"]=="HISTORICAL PASS" and view()["model"]["probe"]["tokens"]==124)
    check("Changed probe config cannot inherit green connection",lambda:view(config=disabled)["model"]["probe"]["status"]=="CONFIGURATION CHANGED")
    check("Bad probe token arithmetic withheld",lambda:view(loc=changed("model",result=dict(local["model"]["result"],usage=dict(input_tokens=100,output_tokens=24,total_tokens=125))))["model"]["probe"]["status"]=="WITHHELD")
    check("Workbench enable status independent per route",lambda:[r["workbench_configured"] for r in view()["model"]["routes"]]==[True,True,False])
    check("Master disabled blocks configured workbench even with route flags",lambda:not any(r["workbench_configured"] for r in view(config=settings(key,"0","1",{"aggregate":"1"}))["model"]["routes"]))
    check("Inspection never mutates source sessions or reads network",lambda:local==before and reads==[1] and db.reads==1)
    check("Access loss suppresses every local and historical section",lambda:not view(access=lambda:False)["valid"] and view(access=lambda:False)["panels"]==[])
    check("Navigation allowlist contains existing research destinations only",lambda:navigation("workbench",access=allow)==VIEWS["workbench"][1] and navigation("WAIT",access=allow)==router.ROUTES["WAIT"][1])
    check("Unknown or unauthorized navigation rejected",lambda:all(navigation(k,access=allow) is None for k in ("orders","ETF operations",[],None)) and navigation("workbench",access=lambda:False) is None)
    check("No key, raw account, model prompt, lane identifier or submission permission exposed",lambda:all(x not in str(view()) for x in (key,g["ref"],"btc-4h-baseline-bullish","preview","submission_allowed")) and view()["execution"]=="DISABLED")
    check("Validated fixture workbench displays accepted tokens, never a billing total",lambda:"1 validated" in panel("workbench",loc=changed("workbench",workbench=validated))["detail"] and "last attempt PASSED" in panel("workbench",loc=changed("workbench",workbench=validated))["detail"] and "accepted response tokens (not billing)" in panel("workbench",loc=changed("workbench",workbench=validated))["detail"])
    check("Synthetic all-WAIT partition supports a no-work-item overview",lambda:status(wait_snapshot)=="VERIFIED" and wait_snapshot["next_route"]=="WAIT" and wait_snapshot["routes"][-1]["lanes"]==162)
    return checks

SELF_TEST_COUNT=42
