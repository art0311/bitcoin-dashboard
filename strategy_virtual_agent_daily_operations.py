"""Step261 daily research operations briefing.

One explicit fresh Step205 account-bound read; derive the existing Step223
backlog, Step229 progress and Step233/247 task partition from that same read.
Registered grid eligibility is not a scheduler ETA, forecast, or qualification.
No provider/model request, source write, review, scheduler, or order. Store only
the bounded descriptive local projection, never raw inputs or account IDs.
"""
from __future__ import annotations
from copy import deepcopy
from collections import Counter
from datetime import timedelta
import strategy_virtual_agent_release_readiness as release
import strategy_virtual_research_capture_backlog as backlog
import strategy_virtual_research_progress as progress

router=release.wf.co.router
rr=router.rr
risk,selection,br,runtime=release.risk,release.selection,release.br,release.runtime
aggregate=router.wb.aggregate
VERSION="STEP261_DAILY_RESEARCH_OPERATIONS_V1"
VIEW="Daily research operations"
PINNED_RELEASE="f1aa622d93a88e5a1b58b0b9eb4be67d796553056d8153de80953e731eb5d769"
PINNED_ROUTER="cd25494821faa12d2cea8986d6df28947ba8172de3de58b533e3110f74ba8527"
PINNED_INTAKE="09c8e313ddccfe09375cbd090b880352202beb89909c9287ad4e500f549b68a7"
TTL=180
MAX_SECONDS=180
HEALTH=tuple(progress.work.SCOPE_HEALTH)
CALENDAR=("VERIFIED GRID","CALENDAR UNAVAILABLE","TIMESTAMP UNVERIFIED")
def _policy():
    return risk.digest(dict(version=VERSION,release=PINNED_RELEASE,router=PINNED_ROUTER,intake=PINNED_INTAKE,
        backlog="STEP223_CAPTURE_BACKLOG_V1",progress="STEP229_RESEARCH_PROGRESS_V1",ttl=TTL,calendar=CALENDAR,
        authority="ONE_EXPLICIT_READ_ONLY_DAILY_BRIEFING",execution="DISABLED"))
POLICY_ID=_policy()
def contract(profile):
    try:return (_policy()==POLICY_ID and release.POLICY_ID==PINNED_RELEASE and router.POLICY_ID==PINNED_ROUTER and rr.POLICY_ID==PINNED_INTAKE
        and backlog.VERSION=="STEP223_CAPTURE_BACKLOG_V1" and progress.VERSION=="STEP229_RESEARCH_PROGRESS_V1"
        and progress.ev.POLICY_ID==backlog.ev.POLICY_ID==rr.ev.POLICY_ID and release.contract(profile) and router.contract(profile))
    except Exception:return False
def _tag(binding,profile):
    if type(binding) is not str or not binding or len(binding)>1024:raise ValueError("Binding")
    return risk.digest(dict(purpose=VERSION,binding=binding,profile=risk.digest(profile)))
def _key(x):return x["cohort"],x["asset"],x["frame"]
def _lane_key(x):return x["cohort"],x["scope_asset"],x["frame"]
def _roster():
    c=Counter()
    for co in rr.NAMES:
        for spec in rr.handoff.rob.roster(co).values():c[(co,"BTC + ETH" if co=="family" else spec[0],spec[1])]+=1
    return dict(c)
def _stamp(x):return br._stamp(x)
def _iso(t):return t.isoformat() if t is not None else None
def _int(x,lo=0,hi=10**9):return type(x) is int and lo<=x<=hi
def _optional_count(x):return x is None or _int(x)
def _project_grid(q,grid,asof):
    """Derive exact next registered slots using the already-validated Step223 grid."""
    empty=dict(calendar="CALENDAR UNAVAILABLE",next_uncaptured_utc=None,next_future_utc=None,uncaptured_deadline_utc=None,overdue=None,finite_grid_complete=False)
    if q["state"] in ("CLOCK_UNVERIFIED","TIMESTAMP_REGRESSION"):
        return dict(empty,calendar="TIMESTAMP UNVERIFIED")
    if grid is None:
        if q["state"]!="CALENDAR_UNAVAILABLE":raise ValueError("Calendar state differs")
        return empty
    if q["state"] not in ("TIMELINE","AWAITING_ELIGIBILITY"):raise ValueError("Calendar state differs")
    n=q["revision"];count=grid.count("eligible",asof)
    if count-n!=q["due"] or q["due"]<0:raise ValueError("Registered due count differs")
    overdue=max(0,grid.count("deadline",asof)-n)
    if overdue!=q["current_overdue"] or not 0<=overdue<=q["due"]:raise ValueError("Registered overdue count differs")
    def try_at(kind,rev):
        return None if grid.cap is not None and rev>grid.cap else grid.at(kind,rev)
    next_un=try_at("eligible",n+1);next_future=try_at("eligible",count+1);deadline=try_at("deadline",n+1)
    if (next_un is not None and ((next_un<=asof)!=(q["due"]>0)) or next_future is not None and next_future<=asof
        or deadline is not None and (next_un is None or deadline<=next_un) or next_un is None and q["due"]):
        raise ValueError("Registered calendar order")
    return dict(calendar="VERIFIED GRID",next_uncaptured_utc=_iso(next_un),next_future_utc=_iso(next_future),
        uncaptured_deadline_utc=_iso(deadline),overdue=overdue,finite_grid_complete=grid.cap is not None and n==grid.cap)

def _projection(saved,profile,now):
    ref=saved["ref"];m=rr.report(saved,ref,now=now)
    c=selection._catalog(m);coverage=aggregate._check_catalog(c)
    routes=router._partition(m["lanes"],coverage)
    p=progress.report(saved,ref,now=now);b=backlog.report(saved["snapshot"],ref,now=now)
    if (p["version"]!=progress.VERSION or b["version"]!=backlog.VERSION or m["batch_state"]!="VERIFIED"
        or p["evidence_id"]!=m["evidence_id"] or b["evidence_id"]!=m["evidence_id"]
        or _stamp(p["as_of"])!=_stamp(b["as_of"]) or _stamp(p["as_of"])!=_stamp(m["as_of_utc"])
        or any(x["execution"]!="DISABLED" or any(x[k]!=0 for k in ("paper_qualified","broker_orders","database_writes","llm_calls","market_history_gets")) for x in (p,b,m))
        or any((x["verified_sources"],x["verified_scopes"],x["known_lanes"])!=(5,17,162) for x in (p,b))):
        raise ValueError("Source reports differ")
    asof=_stamp(m["as_of_utc"]);snapshot=saved["snapshot"]
    scope_map={_key(q):q for q in p["scopes"]}
    backlog_map={_key(q):q for v in b["cohorts"].values() for q in v["scopes"]}
    expected=_roster()
    if len(scope_map)!=len(p["scopes"]) or len(backlog_map)!=sum(len(v["scopes"]) for v in b["cohorts"].values()) or set(scope_map)!=set(backlog_map) or set(scope_map)!=set(expected):raise ValueError("Scope coverage")
    lanes={}
    for x in m["lanes"]:lanes.setdefault(_lane_key(x),[]).append(x)
    if set(lanes)!=set(expected):raise ValueError("Lane scope coverage")
    reg,exp_groups=backlog.p.validate_snapshot(snapshot["expansion"]["raw"],ref)
    if reg is None:raise ValueError("Expansion register")
    groups={"arena":backlog.f.groups_from(snapshot["legacy"]["sources"]["arena"]["raw"]),
        "family":backlog.v.groups(snapshot["legacy"]["sources"]["family"]["raw"]),"expansion":exp_groups}
    rows=[]
    for key in sorted(expected):
        co,asset,frame=key;q=scope_map[key];h=backlog_map[key];members=lanes[key]
        if (not q["verified"] or q["affected_lanes"]!=h["experimental_lanes"] or q["affected_lanes"]!=len(members) or len(members)!=expected[key]
            or any(q[k]!=h[k] for k in ("revision","due","health","last_commit")) or bool(h["hold"])!=q["hold"]
            or any(x["checkpoint_identity"]!=h["checkpoint_identity"] or x["revision"]!=q["revision"] or x["due"]!=q["due"] or x["capture"]!=q["health"] for x in members)):
            raise ValueError("Exact shared scope linkage differs")
        group=groups[co][(asset,frame) if co=="arena" else frame if co=="family" else asset]
        cal=_project_grid(h,backlog._grid(h,group,reg if co=="expansion" else None),asof)
        rows.append(dict(cohort=co,asset=asset,frame=frame,lanes=len(members),health=q["health"],revision=q["revision"],due=q["due"],held=q["hold"],
            duration_remaining=q["duration"]["remaining"],duration_eligible_utc=q["minimum_duration_eligible_utc"],
            horizon_remaining=q["horizon"]["remaining"] if q["horizon"] else None,horizon_eligible_utc=q["horizon_eligible_utc"],
            human_reviews=q["summary"]["reviews_pending"],route_counts={k:sum(router._route(x)==k for x in members) for k in router.ROUTES},**cal))
    return dict(as_of_utc=_iso(asof),source_started_utc=m["source_read_started_utc"],source_finished_utc=saved["finished"],source_expires_utc=m["expires_utc"],
        coverage=coverage,routes=routes,scopes=rows,review_worklist=m["human_reviews_to_document"])

def _validate(s,binding,profile):
    if (type(s) is not dict or set(s)!={"version","policy_id","binding_tag","started_utc","finished_utc","expires_utc","execution","digest",
        "as_of_utc","source_started_utc","source_finished_utc","source_expires_utc","coverage","routes","scopes","review_worklist"}
        or s["version"]!=VERSION or s["policy_id"]!=POLICY_ID or s["binding_tag"]!=_tag(binding,profile)
        or s["execution"]!="DISABLED" or br._seal(s)!=s):raise ValueError("Briefing identity")
    start,src,fin,obs,end,exp,s_exp=(_stamp(s[k]) for k in ("started_utc","source_started_utc","source_finished_utc","as_of_utc","finished_utc","expires_utc","source_expires_utc"))
    if not start<=src<=fin<=obs<=end<exp<=min(s_exp,end+timedelta(seconds=TTL)) or end-start>timedelta(seconds=MAX_SECONDS):raise ValueError("Briefing time")
    cov=s["coverage"];aggregate._counts(cov)
    if (cov["verified_sources"],cov["verified_scopes"],cov["verified_lanes"])!=(5,17,162):raise ValueError("Coverage")
    rows=s["scopes"];roster=_roster()
    if type(rows) is not list or [_key(x) for x in rows]!=sorted(roster):raise ValueError("Scope roster")
    fields={"cohort","asset","frame","lanes","health","revision","due","held","duration_remaining","duration_eligible_utc",
        "horizon_remaining","horizon_eligible_utc","human_reviews","route_counts","calendar","next_uncaptured_utc","next_future_utc",
        "uncaptured_deadline_utc","overdue","finite_grid_complete"}
    for q in rows:
        if (set(q)!=fields or q["lanes"]!=roster[_key(q)] or type(q["lanes"]) is not int or q["health"] not in HEALTH or q["health"]=="UNAVAILABLE"
            or not _int(q["revision"]) or not _optional_count(q["due"]) or type(q["held"]) is not bool or not _int(q["duration_remaining"])
            or not _optional_count(q["horizon_remaining"]) or not _int(q["human_reviews"],0,q["lanes"])
            or type(q["route_counts"]) is not dict or set(q["route_counts"])!=set(router.ROUTES)
            or any(not _int(v,0,q["lanes"]) for v in q["route_counts"].values()) or sum(q["route_counts"].values())!=q["lanes"]
            or q["calendar"] not in CALENDAR or type(q["finite_grid_complete"]) is not bool):raise ValueError("Scope shape")
        for k in ("duration_eligible_utc","horizon_eligible_utc"):
            if q[k] is not None:_stamp(q[k])
        if q["calendar"]!="VERIFIED GRID":
            if q["finite_grid_complete"] or any(q[k] is not None for k in ("next_uncaptured_utc","next_future_utc","uncaptured_deadline_utc","overdue")):raise ValueError("Unavailable calendar has dates")
        else:
            if not _int(q["due"]) or not _int(q["overdue"],0,q["due"]):raise ValueError("Overdue")
            u,f,d=(_stamp(q[k]) if q[k] else None for k in ("next_uncaptured_utc","next_future_utc","uncaptured_deadline_utc"))
            if ((u is None)!=(d is None) or u is None and not q["finite_grid_complete"] or u is not None and (not u<d or (u<=obs)!=(q["due"]>0))
                or f is not None and (f<=obs or u is None or f<u) or q["finite_grid_complete"] and (q["due"] or u or f)):
                raise ValueError("Grid dates")
    rs=s["routes"]
    if type(rs) is not list or [r["route"] for r in rs]!=list(router.ROUTES):raise ValueError("Route order")
    for r in rs:
        k=r["route"]
        expect=dict(route=k,lanes=sum(q["route_counts"][k] for q in rows),scopes=sum(q["route_counts"][k]>0 for q in rows),
            cohorts={co:sum(q["route_counts"][k] for q in rows if q["cohort"]==co) for co in rr.NAMES})
        if r!=expect:raise ValueError("Scope/route partition")
    if (sum(q["human_reviews"] for q in rows)!=s["review_worklist"] or not _int(s["review_worklist"],0,162)
        or rs[list(router.ROUTES).index("CURRENT")]["lanes"]!=cov["current_eligible"] or rs[list(router.ROUTES).index("HISTORICAL")]["lanes"]!=cov["historical_eligible"]):
        raise ValueError("Reviewed counts")
    return s

def refresh(binding,profile,*,fetch,clock=selection.z.now_utc,access=lambda:False,tests_ok=False):
    """At most one explicit caller-provided Step205 read. No retry or new source."""
    if tests_ok is not True or not contract(profile) or not runtime._allowed(access):return None
    try:
        tag=_tag(binding,profile);started=br._at(clock);saved=fetch()
        if not runtime._allowed(access):return None
        now=br._at(clock);p=_projection(saved,profile,now);finished=br._at(clock)
        expires=min(_stamp(p["source_expires_utc"]),finished+timedelta(seconds=TTL))
        result=br._seal(dict(version=VERSION,policy_id=POLICY_ID,binding_tag=tag,started_utc=_iso(started),finished_utc=_iso(finished),
            expires_utc=_iso(expires),execution="DISABLED",**p))
        _validate(result,binding,profile)
        return result if runtime._allowed(access) and contract(profile) else None
    except Exception:return None

def inspect(s,binding,profile,*,clock=selection.z.now_utc,access=lambda:False,tests_ok=False):
    out=dict(state="WITHHELD",snapshot=None,observed_utc=None,next_route=None,destination=None,summary=None,execution="DISABLED")
    if tests_ok is not True:return dict(out,state="TESTS REQUIRED")
    if not contract(profile) or not runtime._allowed(access):return out
    if s is None:return dict(out,state="NOT PREPARED")
    try:
        _validate(s,binding,profile);now=br._at(clock)
        if now<_stamp(s["finished_utc"]):return out
        if not runtime._allowed(access):return out
        if now>=_stamp(s["expires_utc"]):return dict(out,state="EXPIRED",observed_utc=s["as_of_utc"])
        rows=s["scopes"];next_route=next(r["route"] for r in s["routes"] if r["lanes"])
        future=[_stamp(q["next_future_utc"]) for q in rows if q["next_future_utc"]]
        known=[q for q in rows if q["calendar"]=="VERIFIED GRID"]
        summary=dict(verified_grids=len(known),calendar_unavailable=len(rows)-len(known),
            due_scopes=sum(q["due"] is not None and q["due"]>0 for q in rows),unknown_due_scopes=sum(q["due"] is None for q in rows),
            overdue_scopes=sum(q["overdue"] is not None and q["overdue"]>0 for q in rows),
            overdue_observations=sum(q["overdue"] or 0 for q in known),held_scopes=sum(q["held"] for q in rows),
            earliest_known_future_utc=_iso(min(future)) if future else None,review_worklist=s["review_worklist"])
        return dict(out,state="VERIFIED",snapshot=deepcopy(s),observed_utc=s["as_of_utc"],next_route=next_route,
            destination=router.ROUTES[next_route][1],summary=summary) if runtime._allowed(access) else out
    except Exception:return out

def navigation(s,binding,profile,expected,**kwargs):
    v=inspect(s,binding,profile,**kwargs)
    return v["destination"] if v["state"]=="VERIFIED" and expected==s["digest"] and runtime._allowed(kwargs.get("access",lambda:False)) else None

def self_test(profile):
    checks=[]
    def check(label,fn):
        try:ok=fn() is True
        except Exception:ok=False
        checks.append(dict(label=label,status="PASS" if ok else "FAIL"))
    g,at=release.cp.readiness.integrated._load("genesis")
    cg,ct=release.cp.readiness.integrated._load("current")
    b="daily-fixture";reads=[]
    def kw(t=at,**extra):return dict(dict(clock=lambda:t,access=lambda:True,tests_ok=True),**extra)
    def read(source=g):reads.append(1);return source
    s=refresh(b,profile,fetch=read,**kw());current=refresh(b,profile,fetch=lambda:read(cg),**kw(ct))
    def view(x=s,t=at,bind=b,**extra):return inspect(x,bind,profile,**kw(t,**extra))
    def bad(change):
        x=deepcopy(s);change(x);return br._seal(x)
    good=view()
    before=deepcopy((s,current,g,cg));nreads=len(reads)
    check("Pinned release, intake and router contracts",lambda:contract(profile))
    check("Exactly one read per explicit fresh briefing",lambda:nreads==2)
    check("Genesis batch and current batch verified",lambda:good["state"]=="VERIFIED" and view(current,ct)["state"]=="VERIFIED")
    check("Full scope roster once only",lambda:len(s["scopes"])==17 and sum(q["lanes"] for q in s["scopes"])==162)
    check("No fictional registry dependency or API key in projection",lambda:"registry_count" not in s and g["ref"] not in str(s))
    check("Route partition all 162 lanes",lambda:sum(r["lanes"] for r in s["routes"])==162)
    check("Overdue totals count scopes once, not per lane",lambda:good["summary"]["overdue_observations"]==sum(q["overdue"] or 0 for q in s["scopes"]))
    check("Unknown calendar never becomes zero overdue",lambda:all(q["overdue"] is None for q in s["scopes"] if q["calendar"]!="VERIFIED GRID"))
    check("Known future eligibility strictly after source observation",lambda:all(_stamp(q["next_future_utc"])>at for q in s["scopes"] if q["next_future_utc"]))
    check("Known uncaptured eligibility respects due count",lambda:all((_stamp(q["next_uncaptured_utc"])<=at)==(q["due"]>0) for q in s["scopes"] if q["next_uncaptured_utc"]))
    check("Upcoming time is minimum of known slots",lambda:_stamp(good["summary"]["earliest_known_future_utc"])==min(_stamp(q["next_future_utc"]) for q in s["scopes"] if q["next_future_utc"]))
    check("Frozen duration and horizon shown separately",lambda:all(q["duration_remaining"]>=0 and (q["horizon_remaining"] is None)==(q["cohort"]=="arena") for q in s["scopes"]))
    check("Existing route precedence preserved",lambda:good["next_route"]==next(r["route"] for r in s["routes"] if r["lanes"]))
    check("Human review worklist exact aggregate",lambda:good["summary"]["review_worklist"]==sum(q["human_reviews"] for q in s["scopes"]))
    check("Read and display expiry never renewed",lambda:view(t=at+timedelta(seconds=1))["snapshot"]["expires_utc"]==s["expires_utc"])
    check("Expired summary and navigation withheld",lambda:view(t=_stamp(s["expires_utc"]))["snapshot"] is None and navigation(s,b,profile,s["digest"],**kw(_stamp(s["expires_utc"]))) is None)
    check("Wrong account withheld",lambda:view(bind="foreign")["state"]=="WITHHELD")
    check("Future snapshot withheld",lambda:view(t=at-timedelta(seconds=1))["state"]=="WITHHELD")
    check("Without tests no read",lambda:refresh(b,profile,fetch=read,**kw(tests_ok=False)) is None and len(reads)==nreads)
    check("Without access no read",lambda:refresh(b,profile,fetch=read,**kw(access=lambda:False)) is None and len(reads)==nreads)
    check("Without tests no display",lambda:view(tests_ok=False)["state"]=="TESTS REQUIRED")
    check("Without access no display",lambda:view(access=lambda:False)["snapshot"] is None)
    check("Empty briefing not prepared",lambda:view(None)["state"]=="NOT PREPARED")
    check("Altered digest rejected",lambda:view(dict(s,digest="bad"))["state"]=="WITHHELD")
    check("Resealed duplicate scope rejected",lambda:view(bad(lambda x:x["scopes"].append(x["scopes"][0])))["state"]=="WITHHELD")
    check("Resealed wrong lane count rejected",lambda:view(bad(lambda x:x["scopes"][0].update(lanes=1)))["state"]=="WITHHELD")
    check("Resealed incorrect route rejected",lambda:view(bad(lambda x:x["routes"][0].update(lanes=0)))["state"]=="WITHHELD")
    check("Resealed invalid overdue rejected",lambda:view(bad(lambda x:x["scopes"][0].update(overdue=999)))["state"]=="WITHHELD")
    check("Resealed date in unknown calendar rejected",lambda:view(bad(lambda x:x["scopes"][0].update(calendar="CALENDAR UNAVAILABLE",next_future_utc=at.isoformat())))["state"]=="WITHHELD")
    check("No execution authority even with complete coverage",lambda:good["execution"]=="DISABLED" and s["execution"]=="DISABLED")
    check("Navigation requires exact briefing digest",lambda:navigation(s,b,profile,"old",**kw()) is None and navigation(s,b,profile,s["digest"],**kw())==good["destination"])
    check("Historical read cannot be refreshed as new",lambda:refresh(b,profile,fetch=lambda:g,**kw(at+timedelta(seconds=1))) is None)
    failures=[]
    def failure():failures.append(1);raise ValueError("Fixture failure")
    check("Failed fetch withheld and not retried",lambda:refresh(b,profile,fetch=failure,**kw()) is None and len(failures)==1)
    check("Invalid source withheld",lambda:refresh(b,profile,fetch=lambda:{},**kw()) is None)
    check("No source or briefing mutation",lambda:(s,current,g,cg)==before and len(reads)==nreads)
    return checks

SELF_TEST_COUNT=35
