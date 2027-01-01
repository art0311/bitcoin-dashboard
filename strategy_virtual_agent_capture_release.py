"""Step266: isolated offline acceptance of capture research operations.
Reads only existing local Step261–265 state. Never opens a monitor session,
refreshes a source, consumes attempts, acknowledges, repairs, schedules,
writes a review, invokes AI, or submits an order.
"""
from copy import deepcopy
import strategy_virtual_agent_supervised_capture as wf

daily,mon,cb,fu,risk,runtime,selection=wf.daily,wf.mon,wf.cb,wf.fu,wf.risk,wf.runtime,wf.selection
VERSION="STEP266_CAPTURE_OPERATIONS_RELEASE_V1"
VIEW="Capture operations release readiness"
DEPENDENCIES=(
    ("261","Daily research operations",daily,"629204d7fc68a35c1383d7de1bb3611880e204b38813f7e114393bf9c7760a8a",35),
    ("262","Capture exception monitor",mon,"4cf3da11d967e691874eff55496f29ac09aa1a861c5b3daaad4fb4750fcc801c",45),
    ("263","Capture exception briefing",cb,"9cdfe0214f659da988c4cc57cacaea596e2c1ad72bc874844967335dfff21462",43),
    ("264","Capture follow-up reconciliation",fu,"362e29ab55885dfab00b8d7a1176375753f77af6f60905de7d64381844f5f815",40),
    ("265","Supervised capture workflow",wf,"288398fe0bb9f9c7aad9c30671d429167dd82adb7441b5ebf81e19995eb745f5",43),
)
SELF_TEST_COUNT=38
FIELDS=("lanes","health","calendar","revision","due","overdue","held","next_uncaptured_utc",
    "uncaptured_deadline_utc","next_future_utc","category","capture_route_lanes","within_grace")
_seal,_stamp,_at=fu._seal,fu._stamp,fu._at
def _policy():
    return risk.digest(dict(version=VERSION,manifest=[(s,n,p,c) for s,n,_,p,c in DEPENDENCIES],own=SELF_TEST_COUNT,
        scopes=17,lanes=162,limits=(10,1800,10,9),comparison_fields=FIELDS,
        authority="ISOLATED_FIXTURE_ACCEPTANCE_AND_LOCAL_INSPECTION_ONLY",execution="DISABLED"))
POLICY_ID=_policy()
def contract(profile):
    try:return (_policy()==POLICY_ID and (mon.MAX_ATTEMPTS,mon.SESSION_SECONDS,cb.MAX_RECORDS,fu.MAX_RECORDS)==(10,1800,10,9)
        and len(daily._roster())==17 and sum(daily._roster().values())==162
        and all(m.POLICY_ID==p and m.SELF_TEST_COUNT==c and m.contract(profile) for _,_,m,p,c in DEPENDENCIES))
    except Exception:return False
def manifest():return [(s,n,c) for s,n,_,_,c in DEPENDENCIES]+[("266","Capture release acceptance",SELF_TEST_COUNT)]
def _tag(binding,profile):
    if type(binding) is not str or not binding or len(binding)>1024:raise ValueError("Binding")
    return risk.digest(dict(policy=POLICY_ID,binding=binding,profile=risk.digest(profile)))
def _row(step,name,count,checks):
    if (type(checks) is not list or len(checks)!=count or any(type(q) is not dict or set(q)!={"label","status"}
        or type(q["label"]) is not str or not q["label"] or q["status"] not in ("PASS","FAIL") for q in checks)
        or len({q["label"] for q in checks})!=count):
        return dict(step=step,name=name,expected=count,passed=0,state="WITHHELD")
    n=sum(q["status"]=="PASS" for q in checks)
    return dict(step=step,name=name,expected=count,passed=n,state="PASSED" if n==count else "FAILED")
def _report(binding,profile,start,end,rows):
    return _seal(dict(version=VERSION,policy_id=POLICY_ID,binding_tag=_tag(binding,profile),started_utc=start.isoformat(),
        finished_utc=end.isoformat(),rows=deepcopy(rows),execution="DISABLED"))
def run(binding,profile,*,clock=selection.z.now_utc,access=lambda:False):
    if not contract(profile) or not runtime._allowed(access):return None
    try:
        start=_at(clock);rows=[]
        for step,name,mod,_,count in DEPENDENCIES:
            if not runtime._allowed(access) or not contract(profile):return None
            try:checks=mod.self_test(profile)
            except Exception:checks=None
            rows.append(_row(step,name,count,checks))
        if not runtime._allowed(access) or not contract(profile):return None
        try:checks=self_test(profile)
        except Exception:checks=None
        rows.append(_row("266","Capture release acceptance",SELF_TEST_COUNT,checks))
        end=_at(clock)
        if end<start or not runtime._allowed(access) or not contract(profile):return None
        return _report(binding,profile,start,end,rows)
    except Exception:return None
def report_status(report,binding,profile,*,clock=selection.z.now_utc,access=lambda:False):
    empty=dict(state="NOT RUN",rows=[],passed=0,expected=sum(c for _,_,c in manifest()),finished_utc=None)
    if not runtime._allowed(access) or not contract(profile):return dict(empty,state="WITHHELD")
    if report is None:return empty
    try:
        if (type(report) is not dict or set(report)!={"version","policy_id","binding_tag","started_utc","finished_utc","rows","execution","digest"}
            or report["version"]!=VERSION or report["policy_id"]!=POLICY_ID or report["binding_tag"]!=_tag(binding,profile)
            or report["execution"]!="DISABLED" or _seal(report)!=report or not _stamp(report["started_utc"])<=_stamp(report["finished_utc"])<=_at(clock)):
            raise ValueError("Report")
        rows=report["rows"];mf=manifest()
        if type(rows) is not list or len(rows)!=len(mf):raise ValueError("Manifest")
        for r,(s,n,c) in zip(rows,mf):
            if (type(r) is not dict or set(r)!={"step","name","expected","passed","state"} or (r["step"],r["name"],r["expected"])!=(s,n,c)
                or type(r["expected"]) is not int or type(r["passed"]) is not int or not 0<=r["passed"]<=c
                or r["state"] not in ("PASSED","FAILED","WITHHELD") or (r["state"]=="PASSED")!=(r["passed"]==c)
                or r["state"]=="WITHHELD" and r["passed"]!=0):raise ValueError("Suite row")
        status="PASSED" if all(r["state"]=="PASSED" for r in rows) else "WITHHELD" if any(r["state"]=="WITHHELD" for r in rows) else "FAILED"
        return dict(empty,state=status,rows=deepcopy(rows),passed=sum(r["passed"] for r in rows),finished_utc=report["finished_utc"]) if runtime._allowed(access) else dict(empty,state="WITHHELD")
    except Exception:return dict(empty,state="WITHHELD")
def _wrapper(u,b,mod,field):
    # Original operational flags are checked independently of the release
    # report. No test result here initializes or repairs existing wrappers.
    if u is None:return "NOT INITIALIZED",None
    try:
        if type(u) is not dict or u["binding"]!=b or u["policy"]!=mod.POLICY_ID or field is not None and field not in u:
            raise ValueError("Wrapper")
        checks=u["checks"]
        if checks==[]:return "TESTS REQUIRED",None
        result=_row("", "",mod.SELF_TEST_COUNT,checks)
        if result["state"]!="PASSED":return "TESTS NOT PASSED",None
        if mod is daily and (type(u.get("failed")) is not bool or u["failed"]):return "WITHHELD",None
        return "AVAILABLE",u[field] if field is not None else None
    except Exception:return "WITHHELD",None
def _empty():
    return dict(daily_state="NOT INITIALIZED",daily_summary=None,daily_utc=None,daily_until=None,
        monitor_state="NOT INITIALIZED",monitor_latest="NOT OBSERVED",monitor_summary=None,monitor_utc=None,monitor_until=None,
        session_until=None,attempts=None,verified=None,briefing="NOT COMPARED",advisory=None,inspection_scopes=None,
        ack_count=None,followup="NOT COMPARED",link_count=None,link=None,comparison=None,
        workflow="NOT CURRENT",workflow_tests="NOT INITIALIZED",cross_state="NOT COMPARED",cross=None)
def _cross(d,s):
    # Compare the same monitor-defined scope fields, never infer observation
    # identity, continuity or causality from matching values.
    a={daily._key(q):q for q in mon._summary(d)["rows"]};b={daily._key(q):q for q in mon._summary(s)["rows"]}
    roster=daily._roster()
    if set(a)!=set(b) or set(a)!=set(roster):raise ValueError("Scope roster")
    rows=[]
    for key in sorted(a):
        x,y=a[key],b[key]
        if x["lanes"]!=y["lanes"] or x["lanes"]!=roster[key]:raise ValueError("Lane coverage")
        diff=[k for k in FIELDS if x[k]!=y[k]]
        rows.append(dict(cohort=key[0],asset=key[1],frame=key[2],lanes=x["lanes"],daily_revision=x["revision"],monitor_revision=y["revision"],
            daily_due=x["due"],monitor_due=y["due"],daily_overdue=x["overdue"],monitor_overdue=y["overdue"],
            daily_category=x["category"],monitor_category=y["category"],different_fields=diff))
    return dict(scopes=len(rows),lanes=sum(q["lanes"] for q in rows),different_scopes=sum(bool(q["different_fields"]) for q in rows),rows=rows,
        daily_utc=d["as_of_utc"],monitor_utc=s["as_of_utc"])
def inspect(report,daily_ui,monitor_ui,brief_ui,followup_ui,workflow_ui,binding,profile,*,clock=selection.z.now_utc,access=lambda:False):
    e=report_status(report,binding,profile,clock=clock,access=access)
    out=dict(engineering=e,contract="WITHHELD",local=_empty(),execution="DISABLED",authority="NONE")
    if not runtime._allowed(access) or not contract(profile):return dict(out,engineering=dict(e,state="WITHHELD",rows=[],passed=0,finished_utc=None))
    out["contract"]="MATCHED";v=_empty()
    try:
        now=_at(clock);kw=dict(clock=lambda:now,access=access,tests_ok=True)
        ds,d=_wrapper(daily_ui,binding,daily,"snapshot")
        ms,s=_wrapper(monitor_ui,binding,mon,"session")
        bs,a=_wrapper(brief_ui,binding,cb,"register")
        fs,r=_wrapper(followup_ui,binding,fu,"register")
        ws,_=_wrapper(workflow_ui,binding,wf,None)
        v.update(daily_state=ds,monitor_state=ms,briefing=bs,followup=fs,workflow_tests=ws)
        if ds=="AVAILABLE":
            q=daily.inspect(d,binding,profile,**kw);v.update(daily_state=q["state"],daily_utc=q["observed_utc"])
            if q["state"]=="VERIFIED":
                v.update(daily_summary=deepcopy(q["summary"]),daily_until=d["expires_utc"])
        if ms=="AVAILABLE":
            m=mon.inspect(s,binding,profile,**kw)
            v.update(monitor_state=m["state"],monitor_latest=m["latest"],monitor_utc=m["observed_utc"],monitor_until=m["display_until_utc"],
                session_until=m["expires_utc"],attempts=m["attempts"] if m["state"]!="WITHHELD" else None,verified=m["verified"] if m["state"]!="WITHHELD" else None)
            if m["latest"]=="VERIFIED":
                v["monitor_summary"]={k:deepcopy(val) for k,val in m["summary"].items() if k not in ("rows","categories")}
                if v["daily_state"]=="VERIFIED":
                    cross=_cross(d,s["entries"][-1]["snapshot"])
                    v.update(cross=cross,cross_state="RECORDED FIELDS DIFFER" if cross["different_scopes"] else "RECORDED FIELDS MATCH")
            # Records must still belong to this validated session. Do not
            # clear, reseal, normalize, or repair another page's state.
            if m["state"]!="WITHHELD" and bs=="AVAILABLE":
                if a is not None and (s is None or brief_ui.get("source_tag")!=cb._tag(s,binding,profile)):
                    v["briefing"]="WITHHELD";bs="WITHHELD"
                else:
                    bv=cb.inspect(s,a,binding,profile,source_tests_ok=True,**kw)
                    if bv["register"]=="WITHHELD" or bv["attempts"]!=m["attempts"]:
                        v["briefing"]="WITHHELD";bs="WITHHELD"
                    else:
                        v.update(briefing=bv["state"],ack_count=len(bv["records"]))
                        if bv["brief"] is not None:
                            v.update(briefing="ACKNOWLEDGED" if bv["acknowledged"] else "ACKNOWLEDGMENT REQUIRED",
                                advisory=cb.ADVISORIES[bv["brief"]["advisory"]][0],inspection_scopes=bv["brief"]["inspection_scopes"])
            elif bs=="AVAILABLE":v["briefing"]="WITHHELD"
            if m["state"]!="WITHHELD" and bs=="AVAILABLE" and fs=="AVAILABLE":
                if r is not None and (s is None or followup_ui.get("source_tag")!=fu._tag(s,binding,profile)):
                    v["followup"]="WITHHELD";fs="WITHHELD"
                else:
                    fv=fu.inspect(s,a,r,binding,profile,source_tests_ok=True,brief_tests_ok=True,**kw)
                    if fv["state"]=="WITHHELD" or fv["attempts"]!=m["attempts"]:
                        v["followup"]="WITHHELD";fs="WITHHELD"
                    else:
                        cmp=fv["comparison"]
                        v.update(followup=fv["result"],link_count=len(fv["records"]),link=deepcopy(fv["latest_link"]),
                            comparison={k:deepcopy(val) for k,val in cmp.items() if k not in ("rows","summary","prior_summary")} if cmp is not None else None)
            elif fs=="AVAILABLE":v["followup"]="NOT COMPARED"
            if bs=="AVAILABLE" and fs=="AVAILABLE" and ws=="AVAILABLE" and m["state"]!="WITHHELD":
                w=wf.inspect(s,a,r,binding,profile,monitor_ok=True,brief_ok=True,followup_ok=True,**kw)
                v["workflow"]=wf.STAGES[w["stage"]]
            elif ws=="AVAILABLE":v["workflow"]="WITHHELD"
        else:
            if bs=="AVAILABLE":v["briefing"]="WITHHELD" if a is not None else "NOT COMPARED"
            if fs=="AVAILABLE":v["followup"]="WITHHELD" if r is not None else "NOT COMPARED"
        if not runtime._allowed(access):return dict(out,contract="WITHHELD",engineering=dict(e,state="WITHHELD",rows=[],passed=0,finished_utc=None))
        return dict(out,local=v)
    except Exception:return dict(out,local=dict(_empty(),daily_state="WITHHELD",monitor_state="WITHHELD",workflow="WITHHELD"))

def self_test(profile):
    from datetime import timedelta
    checks=[]
    def check(label,fn):
        try:ok=fn() is True
        except Exception:ok=False
        checks.append(dict(label=label,status="PASS" if ok else "FAIL"))
    g,at=daily.release.cp.readiness.integrated._load("genesis")
    fresh=daily.release.cp.planner._fresh_fixture;b="capture-release-fixture";reads=[]
    def t(n):return at+timedelta(seconds=n)
    def kw(n=0,**extra):return dict(dict(clock=lambda:t(n),access=lambda:True),**extra)
    def mk(n):return dict(kw(n),tests_ok=True)
    def read(n):reads.append(n);return fresh(g,at,t(n))
    def checks_for(mod):return [dict(label="Fixture "+str(i),status="PASS") for i in range(mod.SELF_TEST_COUNT)]
    def ui(mod,**values):return dict(binding=b,policy=mod.POLICY_ID,checks=checks_for(mod),**values)
    def capture(s,n,fetch=None):
        r=mon.reserve(s,b,profile,**mk(n));return mon.complete(r["session"],r["ticket"],b,profile,fetch=fetch or (lambda:read(n)),**mk(n))
    def ack(s,n,previous=None):
        opts=dict(mk(n),source_tests_ok=True);v=cb.inspect(s,previous,b,profile,**opts)
        return cb.acknowledge(s,previous,b,profile,v["identity"],True,**opts)["register"]
    def wrap(s,a=None,r=None):
        return (ui(mon,session=s),ui(cb,register=a,source_tag=cb._tag(s,b,profile)),ui(fu,register=r,source_tag=fu._tag(s,b,profile)),ui(wf))
    def v(report=None,d=None,m=None,a=None,r=None,w=None,n=0,bind=b,**extra):
        return inspect(report,d,m,a,r,w,bind,profile,**kw(n,**extra))
    rows=[dict(step=s,name=n,expected=c,passed=c,state="PASSED") for s,n,c in manifest()]
    report=_report(b,profile,t(0),t(0),rows)
    check("Pinned workflow and shared limits",lambda:contract(profile))
    check("Manifest covers five previous suites and one acceptance suite",lambda:len(manifest())==6 and sum(c for _,_,c in manifest())==206+SELF_TEST_COUNT)
    check("No report or session is not an acceptance pass",lambda:v()["engineering"]["state"]=="NOT RUN" and v()["local"]["monitor_state"]=="NOT INITIALIZED")
    check("Valid fixture acceptance independent of operational state",lambda:v(report)["engineering"]["state"]=="PASSED" and v(report)["local"]["monitor_state"]=="NOT INITIALIZED")
    check("Wrong account acceptance withheld",lambda:v(report,bind="foreign")["engineering"]["state"]=="WITHHELD")
    check("Locked desk withholds report and context",lambda:v(report,access=lambda:False)["contract"]=="WITHHELD" and v(report,access=lambda:False)["engineering"]["state"]=="WITHHELD")
    check("Unsealed report rejected",lambda:v(dict(report,digest="bad"))["engineering"]["state"]=="WITHHELD")
    bad=deepcopy(report);bad["rows"][0]["passed"]=0;bad=_seal(bad)
    check("Resealed false pass rejected",lambda:v(bad)["engineering"]["state"]=="WITHHELD")
    bad=deepcopy(report);bad["rows"].reverse();bad=_seal(bad)
    check("Manifest order and suite identity required",lambda:v(bad)["engineering"]["state"]=="WITHHELD")
    check("Future report rejected",lambda:v(_report(b,profile,t(1),t(1),rows))["engineering"]["state"]=="WITHHELD")
    bad=deepcopy(rows);bad[0].update(passed=34,state="FAILED")
    check("One fixture failure prevents acceptance",lambda:v(_report(b,profile,t(0),t(0),bad))["engineering"]["state"]=="FAILED")
    bad=deepcopy(rows);bad[1].update(passed=0,state="WITHHELD")
    check("Unavailable suite cannot pass",lambda:v(_report(b,profile,t(0),t(0),bad))["engineering"]["state"]=="WITHHELD")
    check("Malformed fixture result rejected",lambda:_row("x","x",2,[dict(label="same",status="PASS")]*2)["state"]=="WITHHELD")
    check("Valid report grants no execution or authority",lambda:v(report)["execution"]=="DISABLED" and v(report)["authority"]=="NONE")
    # Real local fixtures, explicitly captured here only inside offline tests.
    snap=daily.refresh(b,profile,fetch=lambda:read(0),**mk(0));du=ui(daily,snapshot=snap,failed=False)
    first=capture(mon.new(b,profile,**mk(0)),0);mu,au,ru,wu=wrap(first)
    before=deepcopy((du,mu,au,ru,wu,report));n=len(reads)
    z=v(report,du,mu,au,ru,wu)["local"]
    check("Existing daily briefing independently verified",lambda:z["daily_state"]=="VERIFIED" and z["daily_summary"]["verified_grids"]<=17)
    check("Existing monitor reveals exact roster and shared usage",lambda:z["monitor_latest"]=="VERIFIED" and z["monitor_summary"]["scopes"]==17 and z["monitor_summary"]["lanes"]==162 and z["attempts"]==1)
    check("Unacknowledged capture reported exactly",lambda:z["briefing"]=="ACKNOWLEDGMENT REQUIRED" and z["workflow"]=="ACKNOWLEDGMENT REQUIRED" and z["ack_count"]==0)
    check("Matching independent recorded scope fields",lambda:z["cross_state"]=="RECORDED FIELDS MATCH" and z["cross"]["scopes"]==17 and z["cross"]["lanes"]==162 and z["cross"]["different_scopes"]==0)
    check("Known and unknown counts not conflated",lambda:all(q["daily_overdue"] is None and q["monitor_overdue"] is None for q in z["cross"]["rows"] if q["daily_overdue"] is None))
    check("No read or mutation on overview",lambda:len(reads)==n and (du,mu,au,ru,wu,report)==before)
    check("Operational tests remain required despite acceptance",lambda:v(report,du,dict(mu,checks=[]),au,ru,wu)["local"]["monitor_state"]=="TESTS REQUIRED")
    check("Invalid operational test suite not treated as passing",lambda:v(report,du,dict(mu,checks=[dict(label="x",status="PASS")]*mon.SELF_TEST_COUNT),au,ru,wu)["local"]["monitor_state"]=="TESTS NOT PASSED")
    check("Foreign monitor wrapper withheld independently of daily view",lambda:v(report,du,dict(mu,binding="other"),au,ru,wu)["local"]["monitor_state"]=="WITHHELD" and v(report,du,dict(mu,binding="other"))["local"]["daily_state"]=="VERIFIED")
    check("Failed daily refresh not reused",lambda:v(report,dict(du,failed=True),mu,au,ru,wu)["local"]["daily_state"]=="WITHHELD" and v(report,dict(du,failed=True),mu)["local"]["cross_state"]=="NOT COMPARED")
    check("Monitor independent of absent daily snapshot",lambda:v(report,None,mu,au,ru,wu)["local"]["monitor_summary"]["lanes"]==162 and v(report,None,mu)["local"]["cross_state"]=="NOT COMPARED")
    a=ack(first,0);mu,au,ru,wu=wrap(first,a)
    z=v(report,du,mu,au,ru,wu)["local"]
    check("Acknowledged briefing and workflow readiness descriptive only",lambda:z["briefing"]=="ACKNOWLEDGED" and z["workflow"]=="FOLLOW-UP READY" and "actions" not in z and "identity" not in z)
    opts=dict(mk(1),source_tests_ok=True,brief_tests_ok=True);f=fu.inspect(first,a,None,b,profile,**opts)
    rr=fu.reserve(first,a,None,b,profile,f["identity"],**opts)
    second=fu.complete(rr["session"],a,rr["register"],rr["ticket"],b,profile,fetch=lambda:read(1),**opts)
    mu,au,ru,wu=wrap(second,a,rr["register"])
    z=v(report,du,mu,au,ru,wu,1)["local"]
    check("Exact linked followup comparison and shared count",lambda:z["followup"]=="VERIFIED" and z["link_count"]==1 and z["comparison"]["target"]==2 and z["attempts"]==2)
    check("New observation needs its own acknowledgment",lambda:z["briefing"]=="ACKNOWLEDGMENT REQUIRED" and z["ack_count"]==1)
    check("No raw snapshots or source/account identity returned",lambda:g["ref"] not in str(z) and b not in str(z) and "brief_id" not in str(z) and "digest" not in str(z))
    ex=v(report,du,mu,au,ru,wu,183)["local"]
    check("Expired daily and monitor suppress current comparison",lambda:ex["daily_state"]=="EXPIRED" and ex["monitor_latest"]=="HISTORICAL" and ex["monitor_summary"] is None and ex["daily_summary"] is None and ex["cross"] is None)
    check("Historical link remains explicitly historical",lambda:ex["followup"]=="HISTORICAL" and ex["comparison"]["target"]==2)
    check("Bad link wrapper blocks current workflow not scope coverage",lambda:v(report,du,mu,au,dict(ru,source_tag="invalid"),wu,1)["local"]["followup"]=="WITHHELD" and v(report,du,mu,au,dict(ru,source_tag="invalid"),wu,1)["local"]["monitor_summary"]["scopes"]==17)
    check("Bad acknowledgment does not expose followup comparison",lambda:v(report,du,mu,dict(au,source_tag="bad"),ru,wu,1)["local"]["comparison"] is None)
    # Valid changed scope fixture is explicitly synthetic; never used by UI.
    changed=cb._fixture_wait(first,b,profile);cm,ca,cr,cw=wrap(changed)
    diff=v(report,du,cm,ca,cr,cw)["local"]
    check("Different snapshots reported descriptively, not as release failure",lambda:diff["cross_state"]=="RECORDED FIELDS DIFFER" and diff["cross"]["different_scopes"]>0 and v(report,du,cm,ca,cr,cw)["engineering"]["state"]=="PASSED")
    fail=capture(second,2,lambda:(_ for _ in ()).throw(ValueError("fixture failed")));fm,fa,fr,fw=wrap(fail,a,rr["register"])
    check("Failed latest read does not substitute last verified scope counts",lambda:v(report,du,fm,fa,fr,fw,2)["local"]["monitor_latest"]=="WITHHELD" and v(report,du,fm,fa,fr,fw,2)["local"]["monitor_summary"] is None)
    check("Independent engineering acceptance remains passed after failed capture",lambda:v(report,du,fm,fa,fr,fw,2)["engineering"]["state"]=="PASSED")
    check("No acknowledgment is inferred on stopped session",lambda:v(report,du,*wrap(mon.stop(second,b,profile,**mk(2)),a,rr["register"]),n=2)["local"]["monitor_latest"]=="HISTORICAL")
    check("Missing Step265 test record does not erase verified source",lambda:v(report,du,mu,au,ru,None,1)["local"]["workflow"]=="NOT CURRENT" and v(report,du,mu,au,ru,None,1)["local"]["monitor_summary"]["scopes"]==17)
    return checks
