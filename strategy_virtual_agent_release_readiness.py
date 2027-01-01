"""Step260: isolated offline acceptance of the supervised research workflow.

Only fixture test suites and inspection of existing local state. This module
never creates a source observation, session, AI preview/attempt, review, plan,
outcome, broker order, data write or scheduled task. Passing engineering tests
does not qualify a strategy or confer research/trading authority.
"""
from __future__ import annotations
from copy import deepcopy
from datetime import timedelta
import strategy_virtual_agent_ai_supervised_workflow as ax

wf,ai,cp,rc,ds,risk,br,monitor,selection,runtime=(ax.wf,ax.ai,ax.cp,ax.rc,ax.wf.ds,ax.risk,ax.br,ax.monitor,ax.selection,ax.runtime)
VERSION="STEP260_RESEARCH_AGENT_RELEASE_READINESS_V1"
VIEW="Research agent release readiness"
# Explicit release manifest; do not derive the expected identities from imports.
DEPENDENCIES=(
    ("254","Supervised checkpoint",cp,"dd58004e43add5d5b347628e56141996457759e8bdd09f55598e7eb0c7987908",43),
    ("255","AI checkpoint interpretation",ai,"e24d9f6e5043175aaebaf365f374560dcf127029bf7d361a2b127db3dab18b65",43),
    ("256","Checkpoint reconciliation",rc,"b51e498671811fb35f5de23c5f10467229e4d37f0a9e45c2f3dc924a9823a70e",40),
    ("257","Research decision summary",ds,"fd680ad68ce46d4b43e9be805c63f909763e7cc7b591651ea91650e0a9c31f85",41),
    ("258","Supervised workflow",wf,"afab67156aaaa29e4ee57d47fb261b09bcc51a9ef29e5a9ea9fbc70e294d9df5",41),
    ("259","AI-assisted workflow",ax,"9c26ee930d81991c65a45d640a8565cd559c9dfe7e9f9a583ac3cf40f948495d",40),
)
SELF_TEST_COUNT=36
def _policy():
    return risk.digest(dict(version=VERSION,manifest=[(s,n,p,c) for s,n,_,p,c in DEPENDENCIES],
        own_count=SELF_TEST_COUNT,authority="OFFLINE_ACCEPTANCE_AND_EXISTING_LOCAL_INSPECTION_ONLY",
        capture_attempts=10,session_seconds=1800,ai_attempts=3,reconciliation_records=20,execution="DISABLED"))
POLICY_ID=_policy()
def contract(profile):
    try:
        return (_policy()==POLICY_ID and (monitor.MAX_ATTEMPTS,monitor.SESSION_SECONDS,ai.MAX_ATTEMPTS,rc.MAX_RECORDS)==(10,1800,3,20)
            and all(m.POLICY_ID==p and m.SELF_TEST_COUNT==c and m.contract(profile) for _,_,m,p,c in DEPENDENCIES))
    except Exception:return False

def manifest():
    return [(s,n,c) for s,n,_,_,c in DEPENDENCIES]+[("260","Release acceptance",SELF_TEST_COUNT)]
def _tag(binding,profile):
    if type(binding) is not str or not binding or len(binding)>1024:raise ValueError("Binding")
    return risk.digest(dict(purpose=VERSION,binding=binding,profile=risk.digest(profile)))
def _row(step,name,count,checks):
    # Fail closed on malformed or incomplete results. No free-form exception text.
    if (type(checks) is not list or len(checks)!=count or any(type(c) is not dict or
        set(c)!={"label","status"} or type(c["label"]) is not str or not c["label"] or c["status"] not in ("PASS","FAIL") for c in checks)
        or len({c["label"] for c in checks})!=count):
        return dict(step=step,name=name,expected=count,passed=0,state="WITHHELD")
    n=sum(c["status"]=="PASS" for c in checks)
    return dict(step=step,name=name,expected=count,passed=n,state="PASSED" if n==count else "FAILED")
def _report(binding,profile,started,finished,rows):
    return br._seal(dict(version=VERSION,policy_id=POLICY_ID,binding_tag=_tag(binding,profile),
        started_utc=started.isoformat(),finished_utc=finished.isoformat(),rows=deepcopy(rows),execution="DISABLED"))
def run(binding,profile,*,clock=selection.z.now_utc,access=lambda:False):
    """Explicit fixture-only release test run; no shared page state is accepted or written."""
    if not contract(profile) or not runtime._allowed(access):return None
    try:
        started=br._at(clock);rows=[]
        for step,name,mod,_,count in DEPENDENCIES:
            if not runtime._allowed(access) or not contract(profile):return None
            try:checks=mod.self_test(profile)
            except Exception:checks=None
            rows.append(_row(step,name,count,checks))
        if not runtime._allowed(access) or not contract(profile):return None
        try:checks=self_test(profile)
        except Exception:checks=None
        rows.append(_row("260","Release acceptance",SELF_TEST_COUNT,checks))
        finished=br._at(clock)
        if finished<started or not runtime._allowed(access) or not contract(profile):return None
        return _report(binding,profile,started,finished,rows)
    except Exception:return None
def report_status(report,binding,profile,*,clock=selection.z.now_utc,access=lambda:False):
    empty=dict(state="NOT RUN",rows=[],passed=0,expected=sum(c for _,_,c in manifest()),finished_utc=None)
    if not runtime._allowed(access) or not contract(profile):return dict(empty,state="WITHHELD")
    if report is None:return empty
    try:
        if (type(report) is not dict or set(report)!={"version","policy_id","binding_tag","started_utc","finished_utc","rows","execution","digest"}
            or report["version"]!=VERSION or report["policy_id"]!=POLICY_ID or report["binding_tag"]!=_tag(binding,profile)
            or report["execution"]!="DISABLED" or br._seal(report)!=report
            or not br._stamp(report["started_utc"])<=br._stamp(report["finished_utc"])<=br._at(clock)):raise ValueError("Report")
        rows=report["rows"];mf=manifest()
        if type(rows) is not list or len(rows)!=len(mf):raise ValueError("Suite manifest")
        for r,(s,n,c) in zip(rows,mf):
            if (type(r) is not dict or set(r)!={"step","name","expected","passed","state"}
                or (r["step"],r["name"],r["expected"])!=(s,n,c) or type(r["expected"]) is not int
                or type(r["passed"]) is not int or not 0<=r["passed"]<=c
                or r["state"] not in ("PASSED","FAILED","WITHHELD")
                or (r["state"]=="PASSED")!=(r["passed"]==c) or r["state"]=="WITHHELD" and r["passed"]!=0):
                raise ValueError("Suite result")
        state="PASSED" if all(r["state"]=="PASSED" for r in rows) else "WITHHELD" if any(r["state"]=="WITHHELD" for r in rows) else "FAILED"
        return dict(empty,state=state,rows=deepcopy(rows),passed=sum(r["passed"] for r in rows),finished_utc=report["finished_utc"]) if runtime._allowed(access) else dict(empty,state="WITHHELD")
    except Exception:return dict(empty,state="WITHHELD")

def _wrapper(ui,binding,mod,field):
    # Require the original page's bound local test record. Running this release
    # suite independently never seeds an operational wrapper or its tests.
    if ui is None:return "NOT INITIALIZED",None
    try:
        checks=ui["checks"]
        if (type(ui) is not dict or ui["binding"]!=binding or ui["policy"]!=mod.POLICY_ID
            or ui.get("interrupted",False) or type(checks) is not list or len(checks)!=mod.SELF_TEST_COUNT
            or any(type(c) is not dict or c.get("status")!="PASS" for c in checks) or field not in ui):
            raise ValueError("Wrapper")
        value=ui[field]
        if value is None:
            if field!="session":raise ValueError("Missing ledger")
            return "NOT INITIALIZED",None
        return "AVAILABLE",value
    except Exception:return "WITHHELD",None
def _local_empty():
    return dict(state="NOT INITIALIZED",checkpoint="NOT INITIALIZED",observed_utc=None,expires_utc=None,
        coverage=None,agent_state=None,route=None,classification=None,gap=None,capture_attempts=None,verified=None,
        ai_state="NOT TESTED",ai_attempts=None,last_ai=None,reconciliation="NOT COMPARED",review_count=None,
        workflow="NOT CURRENT",decision=None,execution="DISABLED",authority="NONE")
def inspect(report,source_ui,ai_ui,reconciliation_ui,plan_ui,outcome_ui,binding,profile,*,clock=selection.z.now_utc,access=lambda:False):
    """Recompute original local windows, never renew or produce a task/action token."""
    z=dict(engineering=report_status(report,binding,profile,clock=clock,access=access),local=_local_empty(),contract="WITHHELD",execution="DISABLED",authority="NONE")
    if not contract(profile) or not runtime._allowed(access):
        return dict(z,engineering=dict(z["engineering"],state="WITHHELD",rows=[],passed=0,finished_utc=None))
    z["contract"]="MATCHED";v=_local_empty()
    try:
        now=br._at(clock);kw=dict(clock=lambda:now,access=access)
        sc,s=_wrapper(source_ui,binding,cp,"session");ac,l=_wrapper(ai_ui,binding,ai,"ledger")
        rr,r=_wrapper(reconciliation_ui,binding,rc,"register")
        ps,p=_wrapper(plan_ui,binding,ds.planner,"session");os,o=_wrapper(outcome_ui,binding,ds.outcomes,"ledger")
        # AI history is separate from exact-current comparison.
        if ac=="AVAILABLE":
            a=ai.inspect(l,None,s,binding,profile,**kw)
            if not a["valid"]:ac="WITHHELD"
            else:
                v["ai_attempts"]=a["attempts"]
                if a["last"]:
                    last=a["last"]
                    v["last_ai"]=dict(status=last["status"],observation=last["observation"],observed_utc=last["observed_utc"],
                        accepted_tokens=last["usage"]["total_tokens"] if last["usage"] else None)
                    v["ai_state"]="HISTORICAL ONLY"
        if ac=="WITHHELD":v["ai_state"]="UNAVAILABLE"
        if sc=="WITHHELD":v.update(state="WITHHELD",checkpoint="WITHHELD",workflow="WITHHELD")
        elif sc=="AVAILABLE":
            c=cp.inspect(s,binding,profile,**kw,plan=p,planner_available=ps!="WITHHELD")
            if not c["valid"]:v.update(state="WITHHELD",checkpoint="WITHHELD",workflow="WITHHELD")
            else:
                v.update(state=c["state"],checkpoint="NO CURRENT CHECKPOINT",capture_attempts=c["attempts"],verified=c["verified"])
                b=c["brief"]
                if b:
                    v.update(checkpoint="ACKNOWLEDGED" if c["acknowledged"] else "VERIFIED",observed_utc=b["observed_utc"],
                        expires_utc=b["display_expires_utc"],coverage=deepcopy(b["coverage"]),agent_state=b["agent_state"],
                        route=b["next_route"],classification=b["classification"],gap=b["failed_gap"])
        # Reconciliation can be validated only against its original bound source.
        if rr=="WITHHELD":v["reconciliation"]="WITHHELD";v["workflow"]="WITHHELD"
        elif rr=="AVAILABLE" and v["checkpoint"]!="WITHHELD":
            q=rc.inspect(r,s,l,binding,profile,**kw,planner=p,planner_available=ps!="WITHHELD",ai_available=ac!="WITHHELD")
            if not q["valid"]:v["reconciliation"]="WITHHELD";v["workflow"]="WITHHELD"
            else:
                v["review_count"]=len(q["records"]);v["ai_state"]=q["ai_state"]
                if v["checkpoint"]=="ACKNOWLEDGED":
                    v["reconciliation"]=q["mode"] if q["reviewed"] else "WITHHELD" if q["ai_state"]=="UNAVAILABLE" else "REVIEW REQUIRED"
                if sc=="AVAILABLE" and v["checkpoint"] in ("ACKNOWLEDGED","VERIFIED"):
                    u=wf.inspect(s,r,l,p,o,binding,profile,**kw,tests_ok=True,
                        ai_available=ac!="WITHHELD",planner_available=ps!="WITHHELD",outcomes_available=os!="WITHHELD")
                    if not u["valid"]:v["workflow"]="WITHHELD"
                    else:
                        v["workflow"]=wf.STAGES[u["stage"]][0]
                        if u["stage"]=="READY" and u["decision"] in ds.DECISIONS:
                            v["decision"]=ds.DECISIONS[u["decision"]][0]
        elif rr=="NOT INITIALIZED" and v["checkpoint"] in ("ACKNOWLEDGED","VERIFIED"):
            v["reconciliation"]="NOT INITIALIZED"
        if not runtime._allowed(access):return dict(z,contract="WITHHELD",local=_local_empty(),engineering=dict(z["engineering"],state="WITHHELD",rows=[],passed=0,finished_utc=None))
        return dict(z,local=v)
    except Exception:return dict(z,local=dict(_local_empty(),state="WITHHELD",checkpoint="WITHHELD",workflow="WITHHELD"))

def self_test(profile):
    checks=[]
    def check(label,fn):
        try:ok=fn() is True
        except Exception:ok=False
        checks.append(dict(label=label,status="PASS" if ok else "FAIL"))
    g,at=cp.readiness.integrated._load("genesis");b="release-fixture";allow=lambda:True
    def kw(n=0):return dict(clock=lambda:at+timedelta(seconds=n),access=allow)
    def wrap(mod,field,value):
        return dict(binding=b,policy=mod.POLICY_ID,checks=[dict(status="PASS") for _ in range(mod.SELF_TEST_COUNT)],**{field:value})
    rows=[dict(step=s,name=n,expected=c,passed=c,state="PASSED") for s,n,c in manifest()]
    rep=_report(b,profile,at,at,rows)
    reads=[];regs=[];calls=[]
    started=cp.start(None,None,b,profile,**kw());ticket=cp.reserve(started,started["digest"],b,profile,**kw())
    def fetch():reads.append(1);return g
    def registry():
        db=cp.wb._FixtureRegistry(g["ref"],at);regs.append(db);return db
    first=cp.complete(ticket["state"],ticket["ticket"],b,profile,fetch=fetch,registry_factory=registry,**kw())
    v=cp.inspect(first,b,profile,**kw());s=cp.acknowledge(first,first["digest"],v["brief"]["brief_id"],True,b,profile,**kw())
    r0=rc.new(b,profile,access=allow);q=rc.inspect(r0,s,None,b,profile,**kw())
    local=rc.record(r0,s,None,b,profile,q["review_id"],q["mode"],True,**kw())
    l0=ai.new(b,profile,access=allow);p=ai.prepare(s,b,profile,**kw())
    z=ai.reserve(l0,p,s,b,profile,"sk-release-fixture","1","1",True,**kw())
    def transport(key,body):
        calls.append(1);return ai.fixture(p["data"])
    l=ai.run(z["state"],z["ticket"],lambda:s,b,profile,"sk-release-fixture","1","1",transport=transport,**kw())
    q=rc.inspect(local,s,l,b,profile,**kw());matched=rc.record(local,s,l,b,profile,q["review_id"],q["mode"],True,**kw())
    src=wrap(cp,"session",s);a=wrap(ai,"ledger",l);r=wrap(rc,"register",matched)
    def view(report=rep,source=src,ai_state=a,rec=r,plan=None,out=None,n=0,binding=b,**extra):
        return inspect(report,source,ai_state,rec,plan,out,binding,profile,**dict(kw(n),**extra))
    def localv(**extra):return view(**extra)["local"]
    before=deepcopy((rep,src,a,r))
    def changed_rows(i,status,passed):
        rs=deepcopy(rows);rs[i].update(state=status,passed=passed);return _report(b,profile,at,at,rs)
    check("Pinned six dependency policies and shared limits",lambda:contract(profile))
    check("Exact seven-suite manifest and 284 tests",lambda:len(manifest())==7 and sum(c for _,_,c in manifest())==284)
    check("All fixture suites accepted only as engineering",lambda:view()["engineering"]["state"]=="PASSED" and view()["authority"]=="NONE")
    check("Missing release report not run",lambda:view(report=None)["engineering"]["state"]=="NOT RUN")
    check("Tampered release digest withheld",lambda:view(report=dict(rep,digest="bad"))["engineering"]["state"]=="WITHHELD")
    check("Wrong release account withheld",lambda:view(binding="different")["engineering"]["state"]=="WITHHELD")
    check("Future release report withheld",lambda:view(n=-1)["engineering"]["state"]=="WITHHELD")
    check("One failing suite prevents acceptance",lambda:view(report=changed_rows(0,"FAILED",42))["engineering"]["state"]=="FAILED")
    check("Incomplete suite withheld",lambda:view(report=changed_rows(1,"WITHHELD",0))["engineering"]["state"]=="WITHHELD")
    check("Inconsistent suite count withheld even if resealed",lambda:view(report=changed_rows(1,"PASSED",42))["engineering"]["state"]=="WITHHELD")
    check("Malformed checks cannot pass",lambda:_row("x","x",1,[{"label":"a","status":"PASS","extra":1}])["state"]=="WITHHELD")
    check("Duplicate tests cannot pass",lambda:_row("x","x",2,[dict(label="x",status="PASS")]*2)["state"]=="WITHHELD")
    check("Failed checks counted without false acceptance",lambda:_row("x","x",2,[dict(label="x",status="PASS"),dict(label="y",status="FAIL")])["passed"]==1)
    check("Access denied withholds both contexts",lambda:view(access=lambda:False)["contract"]=="WITHHELD" and view(access=lambda:False)["local"]["coverage"] is None)
    check("Uninitialized workflow stays uninitialized",lambda:localv(source=None,ai_state=None,rec=None)["state"]=="NOT INITIALIZED")
    check("Passing engineering not evidence of coverage",lambda:localv(source=None,ai_state=None,rec=None)["coverage"] is None)
    check("Started session is not verified evidence",lambda:localv(source=wrap(cp,"session",started),ai_state=None,rec=None)["checkpoint"]=="NO CURRENT CHECKPOINT")
    check("Reserved source is not verified evidence",lambda:localv(source=wrap(cp,"session",ticket["state"]),ai_state=None,rec=None)["coverage"] is None)
    check("Unacknowledged checkpoint stays verified only",lambda:localv(source=wrap(cp,"session",first),ai_state=None,rec=wrap(rc,"register",r0))["checkpoint"]=="VERIFIED")
    check("Acknowledged checkpoint without register not reviewed",lambda:localv(rec=None)["reconciliation"]=="NOT INITIALIZED")
    check("Verified full coverage is not qualification",lambda:localv()["coverage"]["verified_lanes"]==162 and localv()["authority"]=="NONE")
    check("Exact AI and reconciliation match",lambda:localv()["ai_state"]=="MATCHED" and localv()["reconciliation"]=="AI MATCH REVIEWED")
    check("Local review possible without AI result",lambda:localv(ai_state=None,rec=wrap(rc,"register",local))["reconciliation"]=="LOCAL ONLY REVIEWED")
    check("Changed AI ledger requires new reconciliation",lambda:localv(rec=wrap(rc,"register",local))["reconciliation"]=="REVIEW REQUIRED")
    check("Reserved AI is interrupted not matched",lambda:localv(ai_state=wrap(ai,"ledger",z["state"]),rec=wrap(rc,"register",r0))["ai_state"]=="INTERRUPTED")
    check("AI attempt count is shared",lambda:localv()["ai_attempts"]==1 and localv()["last_ai"]["status"]=="PASSED")
    check("Original observation window retained",lambda:localv()["expires_utc"]==v["brief"]["display_expires_utc"])
    check("Expired observation never treated as current",lambda:localv(n=181)["coverage"] is None and localv(n=181)["decision"] is None)
    check("Expired AI result is historical only",lambda:localv(n=181)["ai_state"]=="HISTORICAL ONLY")
    check("Invalid checkpoint identity withheld",lambda:localv(source=wrap(cp,"session",dict(s,digest="bad")))["checkpoint"]=="WITHHELD")
    check("Invalid AI identity withheld",lambda:localv(ai_state=wrap(ai,"ledger",dict(l,digest="bad")))["ai_state"]=="UNAVAILABLE")
    check("Invalid register withheld",lambda:localv(rec=wrap(rc,"register",dict(matched,digest="bad")))["reconciliation"]=="WITHHELD")
    check("Existing wrapper tests not seeded by acceptance",lambda:localv(source=dict(src,checks=[]))["coverage"] is None)
    check("Historical release report not renewed",lambda:view(n=181)["engineering"]["finished_utc"]==rep["finished_utc"])
    check("No state mutation or extra source/provider reads",lambda:(rep,src,a,r)==before and len(reads)==len(regs)==len(calls)==1)
    check("No execution or authority in any returned state",lambda:all(view(n=n)["execution"]==view(n=n)["local"]["execution"]=="DISABLED" and view(n=n)["local"]["authority"]=="NONE" for n in (0,181)))
    return checks
