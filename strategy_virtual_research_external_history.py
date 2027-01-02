"""Step270: operator-recorded cron-job.org dispatch sample reconciliation.

No external API requests, credentials, dispatches, provider writes, persisted
storage or order authority. One replaceable, session-local sample per existing
workflow. A timing match between an operator transcription and a marked run
is not independently authenticated provider origin or complete slot coverage.
"""
from datetime import datetime, timedelta, timezone
from zoneinfo import ZoneInfo
import re

import strategy_virtual_research_cutover as cut

VERSION = "STEP270_EXTERNAL_HISTORY_V1"
PINNED_CUTOVER = "STEP269_RESEARCH_CUTOVER_V1"
SELF_TEST_COUNT = 57
PACIFIC = "America/Los_Angeles"
UTC = timezone.utc
MAX_RECORDS = 8
MAX_LAG = timedelta(minutes=5)
MAX_SKEW = timedelta(minutes=2)
CONFIG = ("NOT_CHECKED","MATCHES","DIFFERS")
FIELDS = {"version","worker","cutover","provider_start","http_status","config",
          "run_id","run_number","run_attempt","run_created","run_observed",
          "recorded_at","nominal_slot","state","reasons","lag_seconds"}

def contract():
    return cut.VERSION==PINNED_CUTOVER and cut.contract() and len(cut.EXPECTED)==MAX_RECORDS

def ts(value):return cut.ts(value)
def stamp(value):return cut.stamp(value)

def parse_provider_time(value,zone):
    """Exact seconds; reject ambiguous/nonexistent Pacific wall clock times."""
    if type(value) is not str or not re.fullmatch(r"\d{4}-\d{2}-\d{2} \d{2}:\d{2}:\d{2}",value):
        raise ValueError("Use YYYY-MM-DD HH:MM:SS")
    wall=datetime.strptime(value,"%Y-%m-%d %H:%M:%S")
    if zone=="UTC":return wall.replace(tzinfo=UTC)
    if zone!=PACIFIC:raise ValueError("Unsupported history timezone")
    tz=ZoneInfo(PACIFIC)
    candidates={v.astimezone(UTC) for fold in (0,1) for v in (wall.replace(tzinfo=tz,fold=fold),)
                if v.astimezone(UTC).astimezone(tz).replace(tzinfo=None)==wall}
    if len(candidates)!=1:raise ValueError("Ambiguous or nonexistent Pacific time; use UTC")
    return candidates.pop()

def parse_code(value):
    if type(value) is not str or not re.fullmatch(r"[1-5][0-9]{2}",value):
        raise ValueError("Enter the exact three-digit HTTP response status")
    return int(value)

def _assess(worker,boundary,provider_start,code,config,created):
    nominal=cut.health.slots(worker,created)[0]
    provider_nominal=cut.health.slots(worker,provider_start)[0]
    lag=created-provider_start
    reasons=[]
    if config!="MATCHES":reasons.append("CONFIG_NOT_CONFIRMED" if config=="NOT_CHECKED" else "CONFIG_DIFFERS")
    if not 200<=code<300:reasons.append("HTTP_NOT_2XX")
    if nominal<=boundary or provider_start<=boundary:reasons.append("BEFORE_FIRST_POST_CUTOVER_SLOT")
    if provider_nominal!=nominal:reasons.append("NOMINAL_SLOT_DIFFERS")
    if created-nominal>cut.health.GRACE or provider_start-provider_nominal>cut.health.GRACE:
        reasons.append("OUTSIDE_DISPATCH_GRACE")
    if not -MAX_SKEW<=lag<=MAX_LAG:reasons.append("DISPATCH_TIMING_DIFFERS")
    return stamp(nominal),"SAMPLE_MATCH" if not reasons else "INSPECT_SAMPLE",reasons,int(lag.total_seconds())

def context(snapshot,checkpoint,boundary,*,now=None):
    if not contract():raise ValueError("Step269 dependency contract differs")
    return cut.inspect(snapshot,checkpoint,boundary,now=now)

def _rows(report):
    if type(report) is not dict or report.get("version")!=PINNED_CUTOVER or report.get("execution")!="DISABLED":
        raise ValueError("Step269 context unavailable")
    rows={r["worker"]:r for r in report["workflows"]}
    if set(rows)!=set(cut.EXPECTED) or len(report["workflows"])!=MAX_RECORDS:raise ValueError("Roster differs")
    return rows

def _eligible(row):
    run=row["run"]
    return (row["state"]==cut.PASS and type(run) is dict and run.get("run_attempt")==1
            and run.get("status")=="completed" and run.get("conclusion")=="success")

def new_record(report,worker,timestamp,zone,http,config,*,now):
    """Record an explicit operator transcription against the current exact run."""
    now=ts(now);rows=_rows(report)
    if worker not in rows or not _eligible(rows[worker]):raise ValueError("A current completed marked first attempt is required")
    boundary=ts(report["cutover"]);observed=ts(report["observed"])
    if not boundary<=observed<=now or now-observed>timedelta(seconds=cut.health.TTL_SECONDS):
        raise ValueError("Refresh the original automation metadata")
    row=rows[worker];run=row["run"];created=ts(run["created_at"]);read=ts(row["observed"])
    if not boundary<created<=read<=observed:raise ValueError("Run clocks differ")
    provider=parse_provider_time(timestamp,zone);code=parse_code(http)
    if provider>now:raise ValueError("Provider start is in the future")
    if config not in CONFIG:raise ValueError("Configuration observation required")
    nominal,state,reasons,lag=_assess(worker,boundary,provider,code,config,created)
    rec={"version":VERSION,"worker":worker,"cutover":stamp(boundary),
         "provider_start":stamp(provider),"http_status":code,"config":config,
         "run_id":run["id"],"run_number":run["run_number"],"run_attempt":1,
         "run_created":stamp(created),"run_observed":stamp(read),"recorded_at":stamp(now),
         "nominal_slot":nominal,"state":state,"reasons":reasons,"lag_seconds":lag}
    if not valid(rec,boundary,now):raise ValueError("Record identity differs")
    return rec

def valid(rec,boundary,now):
    try:
        if type(rec) is not dict or set(rec)!=FIELDS or rec["version"]!=VERSION:return False
        if rec["worker"] not in cut.EXPECTED or rec["cutover"]!=stamp(boundary):return False
        if any(type(rec[k]) is not int or not 0<rec[k]<10**18 for k in ("run_id","run_number","run_attempt")) or rec["run_attempt"]!=1:return False
        if type(rec["http_status"]) is not int or not 100<=rec["http_status"]<=599 or rec["config"] not in CONFIG:return False
        created,read,recorded,provider=(ts(rec[k]) for k in ("run_created","run_observed","recorded_at","provider_start"))
        if not boundary<created<=read<=recorded<=now or provider>recorded:return False
        if recorded-read>timedelta(seconds=cut.health.TTL_SECONDS):return False
        nominal,state,reasons,lag=_assess(rec["worker"],boundary,provider,rec["http_status"],rec["config"],created)
        return (rec["nominal_slot"]==nominal and rec["state"]==state and rec["reasons"]==reasons
                and type(rec["lag_seconds"]) is int and rec["lag_seconds"]==lag)
    except (KeyError,TypeError,ValueError,OverflowError):return False

def validate_register(records,boundary,now):
    if type(records) is not dict or len(records)>MAX_RECORDS or not set(records)<=set(cut.EXPECTED):
        raise ValueError("Local sample register differs")
    if any(not valid(rec,boundary,now) or k!=rec["worker"] for k,rec in records.items()):
        raise ValueError("Local sample register withheld")
    return records

def upsert(records,rec,boundary,now):
    validate_register(records,boundary,now)
    if not valid(rec,boundary,now):raise ValueError("Sample rejected")
    # All local changes explicit; no mutation of prior objects.
    return {**records,rec["worker"]:rec}

def remove(records,worker,boundary,now):
    validate_register(records,boundary,now)
    if worker not in cut.EXPECTED:raise ValueError("Unknown workflow")
    return {k:v for k,v in records.items() if k!=worker}

def _relation(row,rec):
    run=row["run"]
    if run is None:return "LATEST_RUN_UNAVAILABLE"
    current,previous=ts(run["created_at"]),ts(rec["run_created"])
    if run["id"]==rec["run_id"]:
        if (run["run_number"]==rec["run_number"] and run["run_attempt"]==rec["run_attempt"]
            and current==previous and run["status"]=="completed" and run["conclusion"]=="success"):
            return "SAME_MARKED_ATTEMPT"
        return "RECORDED_RUN_DIFFERS"
    if current>previous and run["run_number"]>rec["run_number"]:return "HISTORICAL_SAMPLE"
    return "RECORDED_RUN_DIFFERS"

def summarize(report,records,*,now):
    now=ts(now);rows=_rows(report);boundary=ts(report["cutover"])
    validate_register(records,boundary,now)
    out=[]
    for k,row in rows.items():
        rec=records.get(k)
        relation="NOT_RECORDED" if rec is None else _relation(row,rec)
        if rec is None:state="READY_TO_REVIEW" if _eligible(row) else "AWAITING_ELIGIBLE_RUN"
        elif rec["state"]!="SAMPLE_MATCH" or relation=="RECORDED_RUN_DIFFERS":state="INSPECT_SAMPLE"
        elif relation=="LATEST_RUN_UNAVAILABLE":state="CURRENT_ATTEMPT_UNAVAILABLE"
        else:state="SAMPLE_MATCH"
        out.append({"worker":k,"label":row["label"],"state":state,"relation":relation,
                    "cutover_state":row["state"],"run":row["run"],"record":rec})
    matched=sum(x["state"]=="SAMPLE_MATCH" for x in out)
    attention=sum(x["state"] in ("INSPECT_SAMPLE","CURRENT_ATTEMPT_UNAVAILABLE") for x in out)
    waiting=MAX_RECORDS-matched-attention
    if attention or report["attention"] or report["heartbeat_attention"] or report["state"]=="INSPECTION_REQUIRED":
        state="INSPECTION_REQUIRED"
    elif report["checkpoint_state"]!="CHECKPOINT_VERIFIED":
        state="CHECKPOINT_VERIFICATION_REQUIRED"
    elif matched!=MAX_RECORDS:
        state="SAMPLE_REVIEW_INCOMPLETE"
    elif report["state"]!="OBSERVED_CHECKS_PASSED":
        state="AWAITING_CUTOVER_CHECKS"
    else:
        state="SAMPLED_MIGRATION_CHECKS_COMPLETE"
    return {"version":VERSION,"state":state,"matched":matched,"attention":attention,"waiting":waiting,
            "current_success":report["success"],"heartbeat_up":report["heartbeat_up"],
            "day_elapsed":report["day_elapsed"],"checkpoint_state":report["checkpoint_state"],
            "rows":out,"external_origin":"NOT_INDEPENDENTLY_VERIFIED","full_slot_history":"NOT_VERIFIED",
            "execution":"DISABLED"}

def self_test():
    from copy import deepcopy
    out=[]
    def check(name,fn):
        try:passed=bool(fn())
        except Exception:passed=False
        out.append({"name":name,"passed":passed})
    def rejects(fn):
        try:fn()
        except (ValueError,TypeError,KeyError,OverflowError):return True
        return False
    b=cut.parse_cutover("2027-01-01 23:30")
    n=cut.parse_cutover("2027-01-02 03:52")
    full=b+timedelta(days=1,minutes=1)
    four=("arena","family","watchdog","recovery")
    s,p=cut._fixture(b,n,successes=four,heartbeats=("watchdog","recovery"))
    r=context(s,p,b,now=n)
    sf,pf=cut._fixture(b,full,successes=cut.EXPECTED,heartbeats=cut.CHECKS)
    rf=context(sf,pf,b,now=full)
    def add(k="arena",report=r,now=n,**kw):
        row=next(x for x in report["workflows"] if x["worker"]==k)
        created=ts(row["run"]["created_at"]) if row["run"] else now
        return new_record(report,k,kw.pop("timestamp",created.strftime("%Y-%m-%d %H:%M:%S")),
                          kw.pop("zone","UTC"),kw.pop("http","204"),kw.pop("config","MATCHES"),now=now)
    rec=add()
    def summary(records={},report=r,now=n):return summarize(report,records,now=now)
    def alter(d,**kw):return {**d,**kw}
    def row(d,k):return next(x for x in d["rows"] if x["worker"]==k)
    check("Pinned Step269 and eight workers",contract)
    check("Pacific January conversion",lambda:parse_provider_time("2027-01-01 16:23:00",PACIFIC)==parse_provider_time("2027-01-02 00:23:00","UTC"))
    check("Pacific summer conversion",lambda:parse_provider_time("2027-07-01 16:23:00",PACIFIC)==parse_provider_time("2027-07-01 23:23:00","UTC"))
    check("DST ambiguous rejected",lambda:rejects(lambda:parse_provider_time("2027-11-07 01:30:00",PACIFIC)))
    check("DST nonexistent rejected",lambda:rejects(lambda:parse_provider_time("2027-03-14 02:30:00",PACIFIC)))
    for val in ("","2027-01-01 16:23","2027-02-30 16:23:00","2027-01-01T16:23:00"):
        check("Invalid timestamp "+repr(val),lambda val=val:rejects(lambda:parse_provider_time(val,"UTC")))
    check("Unknown timezone rejected",lambda:rejects(lambda:parse_provider_time("2027-01-01 16:23:00","other")))
    for val in ("","200 OK","99","600","0204"):
        check("Invalid HTTP "+repr(val),lambda val=val:rejects(lambda:parse_code(val)))
    check("First sampled dispatch matches",lambda:rec["state"]=="SAMPLE_MATCH" and rec["http_status"]==204)
    check("Other 2xx valid",lambda:add(http="200")["state"]=="SAMPLE_MATCH")
    check("Provider error recorded",lambda:add(http="401")["state"]=="INSPECT_SAMPLE")
    check("Config difference recorded",lambda:add(config="DIFFERS")["state"]=="INSPECT_SAMPLE")
    check("Unchecked config recorded",lambda:add(config="NOT_CHECKED")["state"]=="INSPECT_SAMPLE")
    check("Invalid config rejected",lambda:rejects(lambda:add(config="yes")))
    check("Pending job cannot record",lambda:rejects(lambda:add("audit")))
    check("Future provider timestamp rejected",lambda:rejects(lambda:add(timestamp="2027-01-02 03:53:00")))
    check("Different nominal opportunity detected",lambda:"NOMINAL_SLOT_DIFFERS" in add(timestamp="2027-01-01 20:23:00")["reasons"])
    check("Precutover sample detected",lambda:"BEFORE_FIRST_POST_CUTOVER_SLOT" in add(timestamp="2027-01-01 20:23:00")["reasons"])
    check("Negative lag within skew",lambda:add(timestamp="2027-01-02 00:25:00")["state"]=="SAMPLE_MATCH")
    check("Negative lag beyond skew",lambda:"DISPATCH_TIMING_DIFFERS" in add(timestamp="2027-01-02 00:25:01")["reasons"])
    # create run timestamp 5 minutes after scheduled slot; exact boundary passes.
    def shifted(minutes,seconds=0):
        q=deepcopy(r);row=next(x for x in q["workflows"] if x["worker"]=="arena")
        row["run"]["created_at"]=stamp(ts(row["run"]["created_at"])+timedelta(minutes=minutes,seconds=seconds))
        return q
    check("Positive lag exactly five minutes",lambda:add(report=shifted(5),timestamp="2027-01-02 00:23:00")["state"]=="SAMPLE_MATCH")
    check("Positive lag beyond five minutes",lambda:"DISPATCH_TIMING_DIFFERS" in add(report=shifted(5,1),timestamp="2027-01-02 00:23:00")["reasons"])
    check("Outside grace detected",lambda:"OUTSIDE_DISPATCH_GRACE" in add(report=shifted(91),timestamp="2027-01-02 01:54:00")["reasons"])
    check("Expired record creation rejected",lambda:rejects(lambda:add(now=n+timedelta(minutes=31))))
    check("Valid record",lambda:valid(rec,b,n))
    check("Wrong cutover rejected",lambda:not valid(rec,b+timedelta(minutes=1),n))
    check("Changed outcome rejected",lambda:not valid(alter(rec,state="INSPECT_SAMPLE"),b,n))
    check("Changed run attempt rejected",lambda:not valid(alter(rec,run_attempt=2),b,n))
    check("Boolean HTTP rejected",lambda:not valid(alter(rec,http_status=True),b,n))
    check("Extra field rejected",lambda:not valid(alter(rec,secret="unexpected"),b,n))
    check("Wrong workflow key rejected",lambda:rejects(lambda:validate_register({"family":rec},b,n)))
    check("Insert doesn't mutate old register",lambda:(lambda x:upsert(x,rec,b,n)=={"arena":rec} and x=={})({}))
    check("Replace only selected record",lambda:upsert({"arena":rec,"family":add("family")},add(http="500"),b,n)["family"]==add("family"))
    check("Remove explicit sample",lambda:remove({"arena":rec},"arena",b,n)=={})
    check("Blank summary awaiting review",lambda:summary()["state"]=="SAMPLE_REVIEW_INCOMPLETE" and summary()["matched"]==0)
    check("Ready vs awaiting workflow rows",lambda:row(summary(),"arena")["state"]=="READY_TO_REVIEW" and row(summary(),"audit")["state"]=="AWAITING_ELIGIBLE_RUN")
    check("Current exact match",lambda:row(summary({"arena":rec}),"arena")["relation"]=="SAME_MARKED_ATTEMPT")
    check("Mismatched sample requires inspection",lambda:summary({"arena":add(http="500")})["state"]=="INSPECTION_REQUIRED")
    def newer():
        q=deepcopy(rf);row=next(x for x in q["workflows"] if x["worker"]=="arena")
        row["run"].update(id=999,run_number=999)
        return q
    check("Historical match retained as sample",lambda:row(summary({"arena":rec},newer(),full),"arena")["relation"]=="HISTORICAL_SAMPLE")
    def changed_run():
        q=deepcopy(r);next(x for x in q["workflows"] if x["worker"]=="arena")["run"]["run_attempt"]=2;return q
    check("Same run rerun cannot preserve match",lambda:row(summary({"arena":rec},changed_run()),"arena")["state"]=="INSPECT_SAMPLE")
    def missing():
        q=deepcopy(r);next(x for x in q["workflows"] if x["worker"]=="arena")["run"]=None;return q
    check("Missing current run withheld",lambda:row(summary({"arena":rec},missing()),"arena")["state"]=="CURRENT_ATTEMPT_UNAVAILABLE")
    allrec={k:add(k,rf,full) for k in cut.EXPECTED}
    check("Eight samples with full-day checks",lambda:summary(allrec,rf,full)["state"]=="SAMPLED_MIGRATION_CHECKS_COMPLETE")
    check("Eight samples before 24-hour gate",lambda:summary(allrec,alter(rf,state="FIRST_DAY_EVIDENCE_OBSERVED",day_elapsed=False),full)["state"]=="AWAITING_CUTOVER_CHECKS")
    check("Checkpoint action overrides samples",lambda:summary(allrec,alter(rf,state="INSPECTION_REQUIRED",checkpoint_state="CHECKPOINT_ACTION_REQUIRED"),full)["state"]=="INSPECTION_REQUIRED")
    check("Heartbeat failure overrides samples",lambda:summary(allrec,alter(rf,heartbeat_attention=1),full)["state"]=="INSPECTION_REQUIRED")
    check("Checkpoint unknown overrides samples",lambda:summary(allrec,alter(rf,checkpoint_state="CHECKPOINT_NOT_VERIFIED"),full)["state"]=="CHECKPOINT_VERIFICATION_REQUIRED")
    check("Full slot history never verified",lambda:summary(allrec,rf,full)["full_slot_history"]=="NOT_VERIFIED")
    check("Provider origin never independently verified",lambda:summary(allrec,rf,full)["external_origin"]=="NOT_INDEPENDENTLY_VERIFIED")
    check("Execution always disabled",lambda:summary(allrec,rf,full)["execution"]=="DISABLED")
    check("Actual Step269 fixture contract",lambda:len(cut.self_test())==cut.SELF_TEST_COUNT and all(x["passed"] for x in cut.self_test()))
    return out
