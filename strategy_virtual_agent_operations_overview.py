"""Step267: unified read-only research operations overview.
Inspect two independently validated release reports and three existing local
observations. No source refresh, session start, test seeding, acknowledgments,
research writes, scheduler, AI, strategy selection, or broker submission.
"""
from copy import deepcopy
from itertools import combinations
import strategy_virtual_agent_capture_release as capture

research=capture.daily.release
risk,runtime,selection=capture.risk,capture.runtime,capture.selection
VERSION="STEP267_RESEARCH_OPERATIONS_OVERVIEW_V1"
VIEW="Unified research operations"
SELF_TEST_COUNT=40
PINS=((research,"f1aa622d93a88e5a1b58b0b9eb4be67d796553056d8153de80953e731eb5d769",284),
      (capture,"0a5d7660f2156611d76526936ad949678ea08608f0752e7f83f392bd837f44ff",244))
FIELDS=("verified_sources","verified_scopes","verified_lanes","current_eligible","historical_eligible")
LABELS=("Research sources","Shared capture scopes","Research lanes","Current reviewed references","Historical reviewed references")
DESTINATIONS=("Daily research operations","Supervised capture workflow","AI-assisted supervised workflow",
              "Research agent release readiness","Capture operations release readiness","AI research agent control center",
              "Research evidence progress","Research capture backlog","Automation health")
def _policy():
    return risk.digest(dict(version=VERSION,pins=[(p,n) for _,p,n in PINS],fields=FIELDS,
        destinations=DESTINATIONS,own=SELF_TEST_COUNT,execution="DISABLED",authority="LOCAL_INSPECTION_NAVIGATION_ONLY"))
POLICY_ID=_policy()
def contract(profile):
    try:return (_policy()==POLICY_ID and research.risk is risk and
        all(mod.POLICY_ID==pin and sum(c for _,_,c in mod.manifest())==total and mod.contract(profile) for mod,pin,total in PINS))
    except Exception:return False
def _report(ui,binding,mod):
    if ui is None:return None
    if type(ui) is not dict or ui.get("binding")!=binding or ui.get("policy")!=mod.POLICY_ID:return {}
    r=ui.get("report")
    return r if type(r) is dict else {}
def _engineering(a,b):
    rows=[]
    for step,name,e in (("260","Supervised research workflow",a),("266","Capture operations workflow",b)):
        rows.append(dict(step=step,name=name,state=e["state"],passed=e["passed"] if e["rows"] else None,
            expected=e["expected"],finished_utc=e["finished_utc"]))
    states=[r["state"] for r in rows]
    status=("WITHHELD" if "WITHHELD" in states else "FAILED" if "FAILED" in states else
        "PASSED" if states==["PASSED","PASSED"] else "NOT RUN" if states==["NOT RUN","NOT RUN"] else "PARTIAL")
    return dict(state=status,rows=rows,passed=sum(r["passed"] for r in rows) if all(r["passed"] is not None for r in rows) else None,
        expected=sum(r["expected"] for r in rows))
def _coverage(value):
    if type(value) is not dict or set(value)!=set(FIELDS) or any(type(value[k]) is not int or value[k]<0 for k in FIELDS):
        raise ValueError("Coverage")
    if tuple(value[k] for k in FIELDS[:3])!=(5,17,162) or value[FIELDS[3]]+value[FIELDS[4]]>162:
        raise ValueError("Coverage bounds")
    return {k:value[k] for k in FIELDS}
def _observation(name,state,observed=None,until=None,coverage=None):
    if coverage is None:return dict(name=name,state=state,observed_utc=None,expires_utc=None,coverage=None)
    if capture._stamp(observed)>=capture._stamp(until):raise ValueError("Window")
    return dict(name=name,state=state,observed_utc=observed,expires_utc=until,coverage=_coverage(coverage))
def _comparisons(observations):
    result=[]
    for a,b in combinations(observations,2):
        x,y=a["coverage"],b["coverage"]
        if x is None or y is None:
            result.append(dict(left=a["name"],right=b["name"],state="NOT COMPARED",different=None,fields=[]));continue
        fields=[dict(field=label,left=x[k],right=y[k],state="MATCHED" if x[k]==y[k] else "DIFFERENT") for k,label in zip(FIELDS,LABELS)]
        n=sum(f["state"]=="DIFFERENT" for f in fields)
        result.append(dict(left=a["name"],right=b["name"],state="RECORDED COUNTS DIFFER" if n else "RECORDED COUNTS MATCH",different=n,fields=fields))
    return result
def _action(state,description,dest):
    if dest not in DESTINATIONS:raise ValueError("Destination")
    return dict(state=state,description=description,destination=dest)

def capture_advisory(v):
    # Current verified monitor takes precedence for scope triage, but never
    # hides an independent daily observation or an unverified calendar.
    q=v["monitor_summary"];d=v["daily_summary"]
    if v["monitor_state"]=="WITHHELD" or v["monitor_latest"] in ("WITHHELD","FAILED","INTERRUPTED","RESERVED"):
        return _action("CHECK MONITOR","Latest monitor state is unavailable or unsuccessful. Inspect existing workflow state; no retry is authorized.","Supervised capture workflow")
    if q is not None:
        if v["advisory"]=="REVIEW VERIFICATION GAP":
            return _action("REVIEW VERIFICATION GAP","Inspect the recorded failed observation interval.","Supervised capture workflow")
        if q["inspection_scopes"] or v["inspection_scopes"] or q["unknown_overdue_scopes"] or q["unknown_due_scopes"]:
            return _action("INSPECT CAPTURE EVIDENCE","The recorded monitor reports inspection reasons or unknown counts. Inspect the existing scope briefing.","Supervised capture workflow")
        if v["briefing"]!="ACKNOWLEDGED":
            return _action("REVIEW CAPTURE BRIEFING","Review or acknowledge the exact recorded briefing in the existing workflow if available.","Supervised capture workflow")
        if q["grace_scopes"]:
            return _action("WAIT FOR CAPTURE","Recorded due observations are inside grace; no capture dispatch or repair is indicated.","Supervised capture workflow")
        return _action("NO RECORDED CAPTURE EXCEPTION","No inspection scope is indicated in the recorded acknowledged monitor briefing.","Supervised capture workflow")
    if d is not None:
        if any(d[k] for k in ("calendar_unavailable","overdue_observations","unknown_due_scopes","held_scopes")):
            return _action("INSPECT DAILY CAPTURE EVIDENCE","The independent daily briefing contains recorded capture or calendar concerns. A monitor comparison is unavailable.","Daily research operations")
        if d["due_scopes"]:
            return _action("DAILY CAPTURE PENDING","Daily briefing shows recorded due scopes; no current monitor comparison.","Daily research operations")
        return _action("DAILY BRIEFING ONLY","No current verified monitor observation; inspect the existing daily briefing.","Daily research operations")
    return _action("NO CURRENT CAPTURE OBSERVATION","Open the existing capture workflow if a fresh manual observation is needed.","Supervised capture workflow")
def research_advisory(v):
    if v["checkpoint"]=="WITHHELD" or v["workflow"] in ("WORKFLOW WITHHELD","WITHHELD","RECONCILIATION WITHHELD"):
        return _action("CHECK RESEARCH WORKFLOW","Existing checkpoint or reconciliation state is withheld. Inspect locally.","AI-assisted supervised workflow")
    if v["coverage"] is None:
        return _action("NO CURRENT RESEARCH CHECKPOINT","Open the existing workflow if a fresh manually verified checkpoint is needed.","AI-assisted supervised workflow")
    if v["checkpoint"]!="ACKNOWLEDGED":
        return _action("REVIEW CHECKPOINT","Review the exact current checkpoint using its existing controls.","AI-assisted supervised workflow")
    if v["decision"] is not None:
        return _action(v["decision"],"Existing deterministic workflow decision, not an AI trade recommendation.","AI-assisted supervised workflow")
    return _action("REVIEW RECONCILIATION","Inspect the exact local checkpoint reconciliation; optional AI is not required.","AI-assisted supervised workflow")
def _empty():
    return dict(contract="WITHHELD",engineering=dict(state="WITHHELD",rows=[],passed=None,expected=528),
        capture=None,research=None,observations=[],comparisons=[],scope_comparison="NOT COMPARED",different_scopes=None,
        advisories=[],execution="DISABLED",authority="NONE")
def inspect(release_ui,capture_release_ui,research_uis,capture_uis,binding,profile,*,clock=selection.z.now_utc,access=lambda:False):
    """Return descriptive projections only. Read no source outside supplied state."""
    out=_empty()
    if not contract(profile) or not runtime._allowed(access):return out
    try:
        if type(binding) is not str or not binding or len(binding)>1024 or len(research_uis)!=5 or len(capture_uis)!=5:raise ValueError("Context")
        now=capture._at(clock);kw=dict(clock=lambda:now,access=access)
        r=research.inspect(_report(release_ui,binding,research),*research_uis,binding,profile,**kw)
        c=capture.inspect(_report(capture_release_ui,binding,capture),*capture_uis,binding,profile,**kw)
        if r["contract"]!="MATCHED" or c["contract"]!="MATCHED":return out
        a,b=r["local"],c["local"]
        # Read original coverage only after the source inspector verified its
        # bound wrapper and original display window. Never treat old snapshots
        # or matching aggregate counts as exact observation identity.
        d=capture_uis[0]["snapshot"] if b["daily_summary"] is not None else None
        s=capture_uis[1]["session"]["entries"][-1]["snapshot"] if b["monitor_summary"] is not None else None
        obs=[_observation("Step254 checkpoint",a["checkpoint"],a["observed_utc"],a["expires_utc"],a["coverage"]),
             _observation("Step261 daily briefing",b["daily_state"],b["daily_utc"],b["daily_until"],d["coverage"] if d else None),
             _observation("Step262 capture monitor",b["monitor_latest"],b["monitor_utc"],b["monitor_until"],s["coverage"] if s else None)]
        # Keep only public descriptive values; no wrapper, digests, lane
        # identities, local receipts or AI request body leave this function.
        av={k:deepcopy(a[k]) for k in ("state","checkpoint","agent_state","route","classification","gap","capture_attempts","verified",
            "ai_state","ai_attempts","reconciliation","review_count","workflow","decision")}
        bv={k:deepcopy(b[k]) for k in ("daily_state","daily_summary","monitor_state","monitor_latest","monitor_summary","attempts","verified",
            "briefing","advisory","inspection_scopes","ack_count","followup","link_count","workflow")}
        result=dict(out,contract="MATCHED",engineering=_engineering(r["engineering"],c["engineering"]),research=av,capture=bv,
            observations=obs,comparisons=_comparisons(obs),scope_comparison=b["cross_state"],
            different_scopes=b["cross"]["different_scopes"] if b["cross"] else None,
            advisories=[capture_advisory(b),research_advisory(a)])
        return result if runtime._allowed(access) and contract(profile) else out
    except Exception:return out

def self_test(profile):
    from datetime import timedelta
    checks=[]
    def check(label,fn):
        try:ok=fn() is True
        except Exception:ok=False
        checks.append(dict(label=label,status="PASS" if ok else "FAIL"))
    r=research;c=capture;cp=r.cp;mon=c.mon;daily=c.daily
    g,at=cp.readiness.integrated._load("genesis");b="operations-overview-fixture";reads=[]
    def t(n):return at+timedelta(seconds=n)
    def kw(n=0):return dict(clock=lambda:t(n),access=lambda:True)
    def wrap(mod,**values):return dict(binding=b,policy=mod.POLICY_ID,checks=[dict(label="Fixture "+str(i),status="PASS") for i in range(mod.SELF_TEST_COUNT)],**values)
    def release(mod,rows=None):
        rows=rows if rows is not None else [dict(step=s,name=name,expected=n,passed=n,state="PASSED") for s,name,n in mod.manifest()]
        return dict(binding=b,policy=mod.POLICY_ID,report=mod._report(b,profile,at,at,rows))
    rr,cr=release(r),release(c);empty=(None,)*5
    def fake_read():reads.append(1);return cp.planner._fresh_fixture(g,at,at)
    d=daily.refresh(b,profile,fetch=fake_read,tests_ok=True,**kw())
    s=mon.new(b,profile,tests_ok=True,**kw());x=mon.reserve(s,b,profile,tests_ok=True,**kw())
    s=mon.complete(x["session"],x["ticket"],b,profile,fetch=fake_read,tests_ok=True,**kw())
    cs=(wrap(daily,snapshot=d,failed=False),wrap(mon,session=s),wrap(c.cb,register=None,source_tag=c.cb._tag(s,b,profile)),
        wrap(c.fu,register=None,source_tag=c.fu._tag(s,b,profile)),wrap(c.wf))
    start=cp.start(None,None,b,profile,**kw());x=cp.reserve(start,start["digest"],b,profile,**kw())
    def fetch():reads.append(1);return g
    first=cp.complete(x["state"],x["ticket"],b,profile,fetch=fetch,registry_factory=lambda:cp.wb._FixtureRegistry(g["ref"],at),**kw())
    v=cp.inspect(first,b,profile,**kw());ack=cp.acknowledge(first,first["digest"],v["brief"]["brief_id"],True,b,profile,**kw())
    rs=(wrap(cp,session=ack),None,None,None,None)
    def view(a=rr,z=cr,ru=rs,cu=cs,n=0,bind=b,**extra):
        return inspect(a,z,ru,cu,bind,profile,**dict(kw(n),**extra))
    before=deepcopy((rr,cr,rs,cs));count=len(reads)
    check("Pinned independent release policies and manifests",lambda:contract(profile))
    check("Combined fixture count is historical engineering only",lambda:view()["engineering"]["passed"]==528 and view()["authority"]=="NONE")
    check("Both absent is not run",lambda:view(None,None)["engineering"]["state"]=="NOT RUN")
    check("One absent is partial, no combined number",lambda:view(None)["engineering"]["state"]=="PARTIAL" and view(None)["engineering"]["passed"] is None)
    check("Other absent is partial",lambda:view(z=None)["engineering"]["state"]=="PARTIAL")
    check("Bad release wrapper withheld separately",lambda:view(dict(rr,binding="foreign"))["engineering"]["rows"][0]["state"]=="WITHHELD")
    check("Bad capture report withheld",lambda:view(z=dict(cr,report={} ))["engineering"]["rows"][1]["state"]=="WITHHELD")
    rows=deepcopy(rr["report"]["rows"]);rows[0].update(state="FAILED",passed=0)
    check("Recorded failed suite never passes",lambda:view(release(r,rows))["engineering"]["state"]=="FAILED")
    rows=deepcopy(cr["report"]["rows"]);rows[0].update(state="WITHHELD",passed=0)
    check("Unavailable suite withheld",lambda:view(z=release(c,rows))["engineering"]["state"]=="WITHHELD")
    check("Locked access omits all projections",lambda:view(access=lambda:False)==_empty())
    check("Malformed account binding withheld",lambda:view(bind="")==_empty())
    check("No operational context does not invalidate release engineering",lambda:view(ru=empty,cu=empty)["engineering"]["state"]=="PASSED")
    check("No operational context produces no false comparisons",lambda:all(q["state"]=="NOT COMPARED" for q in view(ru=empty,cu=empty)["comparisons"]))
    check("Three independently verified projections",lambda:all(o["coverage"] is not None for o in view()["observations"]))
    check("Five exact aggregate fields only",lambda:all(len(q["fields"])==5 for q in view()["comparisons"]))
    check("Identical recorded aggregate coverage",lambda:all(q["state"]=="RECORDED COUNTS MATCH" for q in view()["comparisons"]))
    check("Daily monitor scope comparison inherited",lambda:view()["scope_comparison"]=="RECORDED FIELDS MATCH")
    check("Missing checkpoint does not suppress capture comparisons",lambda:view(ru=empty)["comparisons"][2]["state"]=="RECORDED COUNTS MATCH")
    check("Missing daily source does not suppress checkpoint-monitor counts",lambda:view(cu=(None,*cs[1:]))["comparisons"][1]["state"]=="RECORDED COUNTS MATCH")
    check("Missing monitor does not suppress checkpoint-daily counts",lambda:view(cu=(cs[0],None,None,None,None))["comparisons"][0]["state"]=="RECORDED COUNTS MATCH")
    check("Expired snapshots not compared",lambda:all(q["state"]=="NOT COMPARED" for q in view(n=181)["comparisons"]))
    check("Engineering acceptance survives operational expiry",lambda:view(n=181)["engineering"]["state"]=="PASSED")
    check("Foreign monitor not projected",lambda:view(cu=(cs[0],dict(cs[1],binding="other"),*cs[2:]))["observations"][2]["coverage"] is None)
    check("Foreign checkpoint not projected",lambda:view(ru=(dict(rs[0],binding="other"),*rs[1:]))["observations"][0]["coverage"] is None)
    check("Failed daily refresh not projected",lambda:view(cu=(dict(cs[0],failed=True),*cs[1:]))["observations"][1]["coverage"] is None)
    check("Tampered monitor snapshot not projected",lambda:view(cu=(cs[0],dict(cs[1],session=dict(s,digest="bad")),*cs[2:]))["observations"][2]["coverage"] is None)
    check("Capture fixture exceptions surfaced",lambda:view()["advisories"][0]["state"]=="INSPECT CAPTURE EVIDENCE")
    check("Daily-only exceptions surfaced",lambda:view(cu=(cs[0],None,None,None,None))["advisories"][0]["state"]=="INSPECT DAILY CAPTURE EVIDENCE")
    check("Acknowledged checkpoint without reconciliation remains review guidance",lambda:view()["advisories"][1]["state"]=="REVIEW RECONCILIATION")
    check("Unacknowledged checkpoint remains review guidance",lambda:view(ru=(wrap(cp,session=first),None,None,None,None))["advisories"][1]["state"]=="REVIEW CHECKPOINT")
    check("No source snapshot requires explicit navigation",lambda:view(ru=empty,cu=empty)["advisories"][0]["state"]=="NO CURRENT CAPTURE OBSERVATION")
    check("Separate advisories restricted to existing destinations",lambda:all(q["destination"] in DESTINATIONS for q in view()["advisories"]))
    cov=_coverage(d["coverage"]);other=dict(cov,current_eligible=1)
    o1=_observation("A","VERIFIED",at.isoformat(),t(180).isoformat(),cov)
    o2=_observation("B","VERIFIED",at.isoformat(),t(180).isoformat(),other)
    check("Different aggregate counts remain descriptive",lambda:_comparisons([o1,o2])[0]["state"]=="RECORDED COUNTS DIFFER" and _comparisons([o1,o2])[0]["different"]==1)
    check("Unknown is not a numeric zero",lambda:_comparisons([o1,_observation("B","WITHHELD")])[0]["different"] is None)
    check("No shared observation IDs or digests displayed",lambda:not any(k in str(view()) for k in ("binding_tag","brief_id","identity","digest","request_body")))
    check("Capture guidance distinguishes grace from exception",lambda:capture_advisory(dict(c._empty(),monitor_summary=dict(s["entries"][-1]["snapshot"] and mon.inspect(s,b,profile,tests_ok=True,**kw())["summary"],inspection_scopes=0,unknown_overdue_scopes=0,unknown_due_scopes=0,grace_scopes=3),briefing="ACKNOWLEDGED"))["state"]=="WAIT FOR CAPTURE")
    check("Withheld monitor overrides optimistic daily summary",lambda:capture_advisory(dict(c._empty(),monitor_state="WITHHELD",daily_summary=daily.inspect(d,b,profile,tests_ok=True,**kw())["summary"]))["state"]=="CHECK MONITOR")
    check("Research workflow decision remains deterministic",lambda:research_advisory(dict(r._local_empty(),checkpoint="ACKNOWLEDGED",coverage=cov,decision="WAIT FOR EVIDENCE"))["state"]=="WAIT FOR EVIDENCE")
    check("Inspection never changes any source wrappers or reports",lambda:(rr,cr,rs,cs)==before)
    check("Inspection makes no source reads and grants no execution",lambda:len(reads)==count and view()["execution"]=="DISABLED" and view()["authority"]=="NONE")
    return checks
