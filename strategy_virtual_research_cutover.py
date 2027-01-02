"""Step269: read-only, session-local cutover verification.

Consumes the existing Step209/268 sanitized cache and Step206 checkpoint report.
No provider reads, dispatches, credential handling, storage, or execution.
Operator supplies a conservative UTC time by which all external jobs were enabled.
The latest marked dispatch is not provider-origin proof or a history of every slot.
"""
from datetime import datetime, timedelta, timezone
import re

import strategy_virtual_research_automation_health as health

VERSION = "STEP269_RESEARCH_CUTOVER_V1"
PINNED_HEALTH = "STEP209_AUTOMATION_HEALTH_STEP268_V2"
SELF_TEST_COUNT = 56
UTC = timezone.utc
DAY = timedelta(hours=24)
HB_GRACE = timedelta(minutes=120)
EXPECTED = {
    "arena": (23, (0,4,8,12,16,20)), "family": (37,(0,4,8,12,16,20)),
    "memory": (43,(9,)), "expansion": (43,(6,)),
    "watchdog": (52,(1,5,9,13,17,21)), "recovery": (12,(2,6,10,14,18,22)),
    "evidence": (25,(11,)), "audit": (17,(13,)),
}
CHECKS = ("watchdog","recovery","audit")
PASS = "POST_CUTOVER_SUCCESS"
HB_PASS = "POST_CUTOVER_HEARTBEAT_UP"
WAIT = {"FIRST_SLOT_PENDING","FIRST_SLOT_IN_GRACE","RUN_PENDING"}
HB_WAIT = {"FIRST_HEARTBEAT_PENDING","FIRST_HEARTBEAT_IN_GRACE"}

def contract():
    return (health.VERSION == PINNED_HEALTH
            and {k:(v[2],v[3]) for k,v in health.WORKERS.items()} == EXPECTED
            and set(health.CHECKS) == set(CHECKS)
            and health.GRACE == timedelta(minutes=90)
            and health.ACTIVE_LIMIT == timedelta(minutes=60))

def parse_cutover(value):
    if not isinstance(value,str) or not re.fullmatch(r"\d{4}-\d{2}-\d{2} \d{2}:\d{2}",value):
        raise ValueError("Use YYYY-MM-DD HH:MM in UTC")
    return datetime.strptime(value,"%Y-%m-%d %H:%M").replace(tzinfo=UTC)

def ts(value):
    return health.audit.utc(value)

def stamp(value):
    return health.audit.stamp(value)

def first_slot(name, cutover):
    minute,hours=EXPECTED[name]
    midnight=cutover.replace(hour=0,minute=0,second=0,microsecond=0)
    # Strictly after an operator-confirmed boundary; don't assign a coincident slot.
    return min(t for d in (0,1) for h in hours
               for t in (midnight+timedelta(days=d,hours=h,minutes=minute),)
               if t>cutover)

def last_mature(name, now, grace):
    minute,hours=EXPECTED[name]
    midnight=now.replace(hour=0,minute=0,second=0,microsecond=0)
    return max(t for d in (-2,-1,0) for h in hours
               for t in (midnight+timedelta(days=d,hours=h,minutes=minute),)
               if t+grace<=now)

def workflow(name, row, cutover):
    observed=ts(row["observed_utc"])
    first=first_slot(name,cutover)
    lower=max(first,last_mature(name,observed,health.GRACE))
    run=row["run"]
    created=ts(run["created_at"]) if run else None
    eligible=created is not None and first<=created<=observed
    if row["metadata"] not in ("VERIFIED","NO_SCHEDULED_RUN") or (
            (row["metadata"]=="VERIFIED") != (run is not None)):
        state="METADATA_UNAVAILABLE"
    elif row["workflow_state"]!="active":
        state="WORKFLOW_NOT_ACTIVE"
    elif observed<cutover:
        state="PRE_CUTOVER_READ"
    elif created is not None and created>observed:
        state="RUN_CLOCK_UNVERIFIED"
    elif eligible and run.get("run_attempt")!=1:
        state="RUN_ATTEMPT_UNVERIFIED"
    elif eligible and run["status"]=="completed" and run["conclusion"] in health.audit.BAD_CONCLUSIONS:
        state="LAST_RUN_NOT_SUCCESS"
    elif eligible and run["status"] in health.audit.PENDING and run["conclusion"] is None:
        state="RUN_PENDING" if observed-created<health.ACTIVE_LIMIT else "RUN_STALLED"
    elif eligible and (run["status"]!="completed" or run["conclusion"]!="success"):
        state="RUN_STATUS_UNVERIFIED"
    elif eligible and created>=lower:
        state=PASS
    elif observed<first:
        state="FIRST_SLOT_PENDING"
    elif observed<first+health.GRACE:
        state="FIRST_SLOT_IN_GRACE"
    elif not eligible:
        state="NO_POST_CUTOVER_RUN_OBSERVED"
    else:
        state="POST_CUTOVER_RUN_STALE"
    return {"worker":name,"label":row["label"],"state":state,
            "first_slot":stamp(first),"first_grace_end":stamp(first+health.GRACE),
            "latest_required_slot":stamp(lower),"observed":stamp(observed),
            "run":run,"next_slot":row["next_nominal_utc"],"cron_utc":row["cron_utc"]}

def heartbeat(name,row,cutover,observed):
    first=first_slot(name,cutover)
    lower=max(first,last_mature(name,observed,HB_GRACE))
    ping=ts(row["last_ping"]) if row["last_ping"] else None
    eligible=ping is not None and first<=ping<=observed
    if row["metadata"]!="VERIFIED" or row["schedule_matches"] is not True:
        state="HEARTBEAT_CONFIG_UNVERIFIED"
    elif row["external_status"]=="PAUSED":
        state="HEARTBEAT_PAUSED"
    elif observed<cutover:
        state="PRE_CUTOVER_READ"
    elif ping is not None and ping>observed:
        state="HEARTBEAT_CLOCK_UNVERIFIED"
    elif eligible and row["health"]=="UP" and ping>=lower:
        state=HB_PASS
    elif eligible and row["health"]=="DOWN":
        state="POST_CUTOVER_HEARTBEAT_DOWN"
    elif observed<first:
        state="FIRST_HEARTBEAT_PENDING"
    elif observed<first+HB_GRACE and not eligible:
        state="FIRST_HEARTBEAT_IN_GRACE"
    elif eligible and row["health"] in ("GRACE","REFRESH_FOR_CURRENT_STATUS"):
        state="HEARTBEAT_REFRESH_REQUIRED"
    elif not eligible:
        state="NO_POST_CUTOVER_HEARTBEAT_OBSERVED"
    else:
        state="HEARTBEAT_NOT_CURRENT"
    return {"worker":name,"label":row["label"],"state":state,
            "first_slot":stamp(first),"first_grace_end":stamp(first+HB_GRACE),
            "provider_status":row["external_status"],"health":row["health"],
            "last_ping":row["last_ping"],"observed":stamp(observed)}

def capture_state(r,cutover,now):
    if not isinstance(r,dict):return "CHECKPOINT_NOT_VERIFIED"
    try:
        finished=ts(r["read_finished"])
        if finished>now or now-finished>timedelta(seconds=health.TTL_SECONDS):
            return "CHECKPOINT_NOT_VERIFIED"
        if finished<cutover:return "CHECKPOINT_PRE_CUTOVER"
        counts=(r["verified_scopes"],r["verified_sources"],r["totals"]["registered"],
                r["lifecycle"]["verified_registers"],r["unknown_due_scopes"],
                r["delayed_scopes"],r["held_scopes"],r["unavailable_scopes"])
        if any(type(x) is not int or x<0 for x in counts) or r["execution"]!="DISABLED":
            return "CHECKPOINT_NOT_VERIFIED"
        if r["status"]=="ACTION_REQUIRED" or counts[5] or counts[6]:
            return "CHECKPOINT_ACTION_REQUIRED"
        if counts!=(17,5,204,2,0,0,0,0) or r["status"]!="HEALTHY":
            return "CHECKPOINT_REVIEW_REQUIRED"
        return "CHECKPOINT_VERIFIED"
    except (KeyError,TypeError,ValueError,OverflowError):
        return "CHECKPOINT_NOT_VERIFIED"

def inspect(snapshot,checkpoint,cutover,*,now=None):
    """No fresh source read. Schedule assessments use original observation clocks."""
    if not contract():raise ValueError("Step268 dependency contract differs")
    now=ts(now or health.now_utc())
    if not isinstance(cutover,datetime) or cutover.tzinfo is None or cutover.utcoffset()!=timedelta(0):
        raise ValueError("UTC cutover required")
    if cutover>now:raise ValueError("Cutover is in the future")
    if not health.fresh(snapshot,now):raise ValueError("Refresh Automation health")
    report=health.report(snapshot,now)
    if report["schedule_source"]!="CRON_JOB":
        raise ValueError("External scheduler selection not verified")
    started=ts(snapshot["started_utc"]);finished=ts(snapshot["finished_utc"])
    hc_time=ts(report["healthchecks_read_by_utc"])
    if not started<=hc_time<=finished:raise ValueError("Heartbeat read clock differs")
    gh={r["worker"]:r for r in report["github"]}
    hc={r["worker"]:r for r in report["healthchecks"]}
    if set(gh)!=set(EXPECTED) or set(hc)!=set(CHECKS):
        raise ValueError("Roster differs")
    if any(not started<=ts(r["observed_utc"])<=finished for r in gh.values()):
        raise ValueError("Workflow read clock differs")
    if started<cutover:raise ValueError("Refresh after cutover")
    rows=[workflow(k,gh[k],cutover) for k in EXPECTED]
    checks=[heartbeat(k,hc[k],cutover,hc_time) for k in CHECKS]
    captures=capture_state(checkpoint,cutover,now)
    successful=sum(r["state"]==PASS for r in rows)
    waiting=sum(r["state"] in WAIT for r in rows)
    attention=len(rows)-successful-waiting
    hb_up=sum(r["state"]==HB_PASS for r in checks)
    hb_waiting=sum(r["state"] in HB_WAIT for r in checks)
    hb_attention=len(checks)-hb_up-hb_waiting
    day_elapsed=started>=cutover+DAY
    if attention or hb_attention or captures in ("CHECKPOINT_ACTION_REQUIRED","CHECKPOINT_REVIEW_REQUIRED"):
        result="INSPECTION_REQUIRED"
    elif captures!="CHECKPOINT_VERIFIED":
        result="CHECKPOINT_VERIFICATION_REQUIRED"
    elif successful!=8 or hb_up!=3:
        result="AWAITING_SCHEDULED_EVIDENCE"
    elif not day_elapsed:
        result="FIRST_DAY_EVIDENCE_OBSERVED"
    else:
        result="OBSERVED_CHECKS_PASSED"
    return {"version":VERSION,"state":result,"cutover":stamp(cutover),
            "observed":stamp(finished),"day_end":stamp(cutover+DAY),"day_elapsed":day_elapsed,
            "workflows":rows,"heartbeats":checks,"success":successful,"waiting":waiting,
            "attention":attention,"heartbeat_up":hb_up,"heartbeat_waiting":hb_waiting,
            "heartbeat_attention":hb_attention,"checkpoint_state":captures,
            "external_history":"NOT_INSPECTED","execution":"DISABLED"}

def _fixture(cutover,now,*,successes=(),heartbeats=()):
    """Synthetic Step268 sanitized cache only; no external access."""
    s={"version":health.VERSION,"schedule_source":"CRON_JOB",
       "started_utc":stamp(now),"finished_utc":stamp(now),
       "healthchecks_read_by_utc":stamp(now),"github":{},"healthchecks":{}}
    for i,k in enumerate(EXPECTED,1):
        t=health.slots(k,now)[0]
        run={"id":100+i,"run_number":i,"run_attempt":1,"status":"completed","conclusion":"success",
             "created_at":stamp(t),"updated_at":stamp(t)} if k in successes else None
        s["github"][k]={"observed_utc":stamp(now),"record":{"metadata":"VERIFIED" if run else "NO_SCHEDULED_RUN",
            "workflow":{"id":i,"state":"active","created_at":stamp(cutover-DAY)},"run":run}}
    for k in CHECKS:
        up=k in heartbeats
        s["healthchecks"][k]={"metadata":"VERIFIED","schedule_matches":True,
            "external_status":"UP" if up else "DOWN","last_ping":stamp(health.slots(k,now)[0] if up else cutover-DAY),
            "next_ping":stamp(health.slots(k,now)[2]) if up else None,"n_pings":7}
    r={"read_finished":stamp(now),"verified_scopes":17,"verified_sources":5,"totals":{"registered":204},
       "lifecycle":{"verified_registers":2},"unknown_due_scopes":0,"delayed_scopes":0,"held_scopes":0,
       "unavailable_scopes":0,"status":"HEALTHY","execution":"DISABLED"}
    return s,r

def self_test():
    from copy import deepcopy
    out=[]
    def check(name,fn):
        try:passed=bool(fn())
        except Exception:passed=False
        out.append({"name":name,"passed":passed})
    def rejects(fn):
        try:fn()
        except (ValueError,TypeError,KeyError):return True
        return False
    c=parse_cutover("2027-01-01 23:30")
    early=c+timedelta(minutes=5)
    mid=parse_cutover("2027-01-02 03:52")
    later=c+timedelta(days=1,minutes=1)
    four=("arena","family","watchdog","recovery")
    s,r=_fixture(c,mid,successes=four,heartbeats=("watchdog","recovery"))
    a,b=_fixture(c,later,successes=EXPECTED,heartbeats=CHECKS)
    def ins(s=s,r=r,now=mid):return inspect(s,r,c,now=now)
    def changed(path,value,src=s):
        obj=deepcopy(src);x=obj
        for k in path[:-1]:x=x[k]
        x[path[-1]]=value
        return obj
    def runval(k,field,value):return changed(("github",k,"record","run",field),value)
    def get(q,k):return next(x["state"] for x in q["workflows"] if x["worker"]==k)
    def gethb(q,k):return next(x["state"] for x in q["heartbeats"] if x["worker"]==k)
    check("Pinned eight-worker and three-heartbeat contract",contract)
    check("UTC cutover parse",lambda:c.hour==23 and c.minute==30)
    for label,bad in [("blank",""),("date only","2027-01-01"),("invalid day","2027-02-30 00:00"),("ambiguous timezone","2027-01-01 23:30 PST")]:
        check("Reject "+label,lambda bad=bad:rejects(lambda:parse_cutover(bad)))
    check("Exact slot excluded at cutover",lambda:first_slot("arena",parse_cutover("2027-01-02 00:23"))==parse_cutover("2027-01-02 04:23"))
    check("Next UTC day slot",lambda:first_slot("arena",c)==parse_cutover("2027-01-02 00:23"))
    check("Daily slot",lambda:first_slot("audit",c)==parse_cutover("2027-01-02 13:17"))
    check("Before first run all pending",lambda:inspect(*_fixture(c,early),c,now=early)["waiting"]==8)
    check("Mid-cutover four successes",lambda:ins()["success"]==4)
    check("Mid-cutover four awaiting",lambda:ins()["waiting"]==4 and ins()["attention"]==0)
    check("Two post-cutover heartbeats",lambda:ins()["heartbeat_up"]==2)
    check("Prior audit down pending, not repaired",lambda:gethb(ins(),"audit")=="FIRST_HEARTBEAT_PENDING")
    check("Awaiting full evidence",lambda:ins()["state"]=="AWAITING_SCHEDULED_EVIDENCE")
    check("No external provider origin claimed",lambda:ins()["external_history"]=="NOT_INSPECTED")
    check("All eight successful after full day",lambda:ins(a,b,later)["success"]==8)
    check("Three current heartbeats after full day",lambda:ins(a,b,later)["heartbeat_up"]==3)
    check("Observed checks pass, not execution",lambda:ins(a,b,later)["state"]=="OBSERVED_CHECKS_PASSED" and ins(a,b,later)["execution"]=="DISABLED")
    preday=c+timedelta(hours=20)
    check("First day gate",lambda:inspect(*_fixture(c,preday,successes=EXPECTED,heartbeats=CHECKS),c,now=preday)["state"]=="FIRST_DAY_EVIDENCE_OBSERVED")
    check("Future cutover rejected",lambda:rejects(lambda:inspect(s,r,mid+DAY,now=mid)))
    check("Expired cache rejected",lambda:rejects(lambda:ins(s,r,mid+timedelta(seconds=1801))))
    check("Native selection rejected",lambda:rejects(lambda:ins(changed(("schedule_source",),"NATIVE"))))
    check("Unavailable selection rejected",lambda:rejects(lambda:ins(changed(("schedule_source",),"UNAVAILABLE"))))
    check("Observation before cutover rejected",lambda:rejects(lambda:inspect(s,r,mid+timedelta(seconds=1),now=mid+timedelta(seconds=1))))
    check("Mismatched roster rejected",lambda:rejects(lambda:ins(changed(("github",),{}))))
    check("Heartbeat observed clock rejected",lambda:rejects(lambda:ins(changed(("healthchecks_read_by_utc",),stamp(mid+DAY)))))
    check("Workflow observed clock rejected",lambda:rejects(lambda:ins(changed(("github","arena","observed_utc"),stamp(mid+DAY)))))
    check("Unavailable metadata never pending",lambda:get(ins(changed(("github","audit","record","metadata"),"RUN_UNAVAILABLE")),"audit")=="METADATA_UNAVAILABLE")
    check("Disabled workflow never pending",lambda:get(ins(changed(("github","audit","record","workflow","state"),"disabled_manually")),"audit")=="WORKFLOW_NOT_ACTIVE")
    check("Postcutover failed run",lambda:get(ins(runval("arena","conclusion","failure")),"arena")=="LAST_RUN_NOT_SUCCESS")
    check("First attempt required",lambda:get(ins(runval("arena","run_attempt",2)),"arena")=="RUN_ATTEMPT_UNVERIFIED")
    check("Future created run rejected",lambda:get(ins(runval("arena","created_at",stamp(mid+timedelta(seconds=1)))),"arena")=="RUN_CLOCK_UNVERIFIED")
    check("Unexpected terminal status withheld",lambda:get(ins(runval("arena","conclusion","other")),"arena")=="RUN_STATUS_UNVERIFIED")
    def pending(age):
        q=deepcopy(s);q["github"]["recovery"]["record"]["run"].update(status="queued",conclusion=None,created_at=stamp(mid-timedelta(minutes=age)))
        return get(ins(q),"recovery")
    check("Recent pending",lambda:pending(5)=="RUN_PENDING")
    check("Pending time limit",lambda:pending(60)=="RUN_STALLED")
    check("Pre-first dispatch not counted",lambda:get(ins(runval("arena","created_at",stamp(c))),"arena")=="NO_POST_CUTOVER_RUN_OBSERVED")
    before=first_slot("arena",c)+timedelta(minutes=89)
    at=first_slot("arena",c)+health.GRACE
    check("First slot grace",lambda:get(ins(*_fixture(c,before),now=before),"arena")=="FIRST_SLOT_IN_GRACE")
    check("Grace exact boundary",lambda:get(ins(*_fixture(c,at),now=at),"arena")=="NO_POST_CUTOVER_RUN_OBSERVED")
    check("Missing run after due",lambda:get(ins(*_fixture(c,mid)),"arena")=="NO_POST_CUTOVER_RUN_OBSERVED")
    stale=changed(("github","arena","record","run","created_at"),stamp(first_slot("arena",c)),a)
    check("Later stale success not enough",lambda:get(ins(stale,b,later),"arena")=="POST_CUTOVER_RUN_STALE")
    check("Heartbeat config mismatch never pending",lambda:gethb(ins(changed(("healthchecks","audit","metadata"),"CONFIG_MISMATCH")),"audit")=="HEARTBEAT_CONFIG_UNVERIFIED")
    check("Heartbeat paused never pending",lambda:gethb(ins(changed(("healthchecks","audit","external_status"),"PAUSED")),"audit")=="HEARTBEAT_PAUSED")
    check("Postcutover heartbeat down",lambda:gethb(ins(changed(("healthchecks","watchdog","external_status"),"DOWN")),"watchdog")=="POST_CUTOVER_HEARTBEAT_DOWN")
    check("Precutover heartbeat up not counted",lambda:gethb(ins(changed(("healthchecks","watchdog","last_ping"),stamp(c-DAY))),"watchdog")=="NO_POST_CUTOVER_HEARTBEAT_OBSERVED")
    check("Heartbeat grace pending",lambda:gethb(ins(*_fixture(c,first_slot("watchdog",c)+timedelta(minutes=119)),now=first_slot("watchdog",c)+timedelta(minutes=119)),"watchdog")=="FIRST_HEARTBEAT_IN_GRACE")
    hb_at=first_slot("watchdog",c)+HB_GRACE
    check("Heartbeat grace exact boundary",lambda:gethb(ins(*_fixture(c,hb_at),now=hb_at),"watchdog")=="NO_POST_CUTOVER_HEARTBEAT_OBSERVED")
    check("Missing checkpoint not green",lambda:ins(s,None)["state"]=="CHECKPOINT_VERIFICATION_REQUIRED")
    check("Overdue checkpoint blocks",lambda:ins(s,{**r,"delayed_scopes":1})["state"]=="INSPECTION_REQUIRED")
    check("Quality hold blocks",lambda:ins(s,{**r,"held_scopes":1})["state"]=="INSPECTION_REQUIRED")
    check("Unknown due blocks",lambda:ins(s,{**r,"unknown_due_scopes":1})["state"]=="INSPECTION_REQUIRED")
    check("Incomplete scope verification blocks",lambda:ins(s,{**r,"verified_scopes":16})["state"]=="INSPECTION_REQUIRED")
    check("Unavailable review register blocks",lambda:ins(s,{**r,"lifecycle":{"verified_registers":1}})["state"]=="INSPECTION_REQUIRED")
    check("Pre-cutover checkpoint not accepted",lambda:ins(s,{**r,"read_finished":stamp(c-timedelta(minutes=1))})["checkpoint_state"]!="CHECKPOINT_VERIFIED")
    check("Expired checkpoint not accepted",lambda:ins(s,{**r,"read_finished":stamp(mid-timedelta(minutes=31))})["checkpoint_state"]=="CHECKPOINT_NOT_VERIFIED")
    check("Fixture not mutated",lambda:ins()==ins(deepcopy(s),deepcopy(r)))
    return out
