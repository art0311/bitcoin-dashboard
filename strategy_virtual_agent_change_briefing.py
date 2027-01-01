"""Step252: deterministic, change-aware research briefing and local acknowledgment.

Uses only the already captured, verified Step251 monitor session. No fresh
source read, provider invocation, strategy ranking, review write, scheduling,
registry claim, paper/live execution, or delegation. Every current briefing is
bound to the exact monitor history through its latest verified attempt and
expires with that capture's original window. A local acknowledgment means only
that the operator saw that briefing; it is not evidence resolution or approval.
"""
from __future__ import annotations
from copy import deepcopy
from datetime import timedelta
import strategy_virtual_agent_evidence_monitor as monitor

center,router,wb,runtime,risk,selection,readiness,rr=(monitor.center,monitor.router,monitor.wb,monitor.runtime,monitor.risk,monitor.selection,monitor.readiness,monitor.rr)
VERSION="STEP252_CHANGE_AWARE_RESEARCH_BRIEFING_V1"
PINNED_MONITOR="48b0039b27f9d202335735f985c16b2f66d102abca88e4fca2e4c192382e401a"
VIEW="Research agent change briefing"
CLASSIFICATIONS={
    "BASELINE":"BASELINE ESTABLISHED",
    "UNCHANGED":"EVIDENCE UNCHANGED",
    "CHANGED":"EVIDENCE CHANGED",
    "PERSISTING":"BASELINE DIFFERENCE PERSISTS",
    "RETURNED":"RETURNED TO BASELINE",
}
# Fixed navigation destinations; strictly read-only navigation, no task handoff.
DESTINATIONS={"monitor":monitor.VIEW,"center":"AI research agent control center","router":"Research agent task routing"}
def _policy():
    return risk.digest(dict(version=VERSION,monitor=PINNED_MONITOR,classes=CLASSIFICATIONS,destinations=DESTINATIONS,
        cap=monitor.MAX_ATTEMPTS,authority="LOCAL_BRIEFING_ACK_ONLY",execution="DISABLED"))
POLICY_ID=_policy()
def contract(profile):
    try:return _policy()==POLICY_ID and monitor.POLICY_ID==PINNED_MONITOR and monitor.contract(profile)
    except Exception:return False
def _stamp(x):return monitor._stamp(x)
def _at(clock):return monitor._at(clock)
def _seal(s):return monitor._seal(s)
def _tag(source,binding,profile):
    return risk.digest(dict(purpose=VERSION,session_id=source["session_id"],binding=binding,profile_id=risk.digest(profile)))

def _brief_id(source,attempt):
    # The prefix includes failures and reservations, not just aggregate counts.
    # No raw account, session identifier, or reservation ticket is returned.
    return risk.digest(dict(purpose=VERSION,monitor_policy=PINNED_MONITOR,session=source["session_id"],
        profile=source["profile_id"],prefix=source["entries"][:attempt]))

def _classification(previous,baseline):
    if previous is None and baseline is None:return "BASELINE"
    if previous is None or baseline is None:raise ValueError("Incomplete comparison")
    p,b=previous["state"],baseline["state"]
    if p=="UNCHANGED" and b=="UNCHANGED":return "UNCHANGED"
    if p=="UNCHANGED" and b=="CHANGED":return "PERSISTING"
    if p=="CHANGED" and b=="UNCHANGED":return "RETURNED"
    if p=="CHANGED" and b=="CHANGED":return "CHANGED"
    raise ValueError("Unexpected comparison state")

def _prefix(source,attempt):
    """Reconstruct a briefing from the validated original prefix. No fresh read."""
    if type(attempt) is not int or not 1<=attempt<=len(source["entries"]):raise ValueError("Attempt differs")
    latest=source["entries"][attempt-1]
    if latest["status"]!="VERIFIED":raise ValueError("No verified snapshot")
    verified=[e for e in source["entries"][:attempt] if e["status"]=="VERIFIED"]
    first=verified[0];previous=verified[-2] if len(verified)>1 else None
    comp=monitor._compare(previous,latest) if previous else None
    base=monitor._compare(first,latest) if previous else None
    classification=_classification(comp,base);snap=latest["snapshot"]
    # Compare exact diagnostic and route identities even if counts match.
    prior_gap=comp["gap"] if comp else latest["attempt"]-1
    skipped=sum(e["status"]!="VERIFIED" for e in source["entries"][:attempt])
    route=next(q for q in snap["routes"] if q["route"]==snap["next_route"])
    return dict(brief_id=_brief_id(source,attempt),attempt=attempt,observed_utc=snap["finished_utc"],
        display_expires_utc=min(_stamp(snap["expires_utc"]),_stamp(source["expires_utc"])).isoformat(),
        baseline_attempt=first["attempt"],previous_attempt=previous["attempt"] if previous else None,
        classification=classification,comparison=comp,baseline_comparison=base,
        failed_gap=prior_gap,total_failed=skipped,coverage=deepcopy(snap["coverage"]),registry_count=snap["registry_count"],
        next_route=snap["next_route"],route_lanes=route["lanes"],route_scopes=route["scopes"],
        agent_state="IDLE" if snap["coverage"]["current_eligible"]==0 else "REVIEW REQUIRED",
        checks_passed=sum(c["status"]=="PASS" for c in snap["checks"]),execution="DISABLED")

def _empty(state="WITHHELD",monitor_state="WITHHELD"):
    return dict(valid=False,state=state,monitor_state=monitor_state,attempts=0,verified=0,
        brief=None,history=[],acknowledged=False,can_ack=False,receipts=[],ledger_state="NOT INITIALIZED",
        execution="DISABLED")

def _source(source,binding,profile,clock,access):
    if not contract(profile) or not runtime._allowed(access):raise ValueError("Access or policy")
    if source is None:return None,monitor.inspect(None,binding,profile,clock=clock,access=access)
    now=monitor._bound(source,binding,profile,clock,access)
    status=monitor.inspect(source,binding,profile,clock=clock,access=access)
    if not status["valid"]:raise ValueError("Invalid monitor")
    return now,status

def new_ledger(source,binding,profile,*,clock=selection.z.now_utc,access=lambda:False):
    """Local initialization only. Never starts or refreshes the monitor."""
    try:
        _,status=_source(source,binding,profile,clock,access)
        if source is None or not status["valid"]:return None
        return _seal(dict(version=VERSION,policy_id=POLICY_ID,source_session_tag=_tag(source,binding,profile),
            profile_id=risk.digest(profile),records=[],execution="DISABLED"))
    except Exception:return None

def _ledger_valid(ledger,source,binding,profile,now):
    if (type(ledger) is not dict or set(ledger)!={"version","policy_id","source_session_tag","profile_id","records","execution","digest"}
        or ledger["version"]!=VERSION or ledger["policy_id"]!=POLICY_ID or ledger["source_session_tag"]!=_tag(source,binding,profile)
        or ledger["profile_id"]!=risk.digest(profile) or ledger["execution"]!="DISABLED" or _seal(ledger)!=ledger
        or type(ledger["records"]) is not list or len(ledger["records"])>monitor.MAX_ATTEMPTS):raise ValueError("Ledger identity")
    seen=0;last=_stamp(source["created_utc"])
    for r in ledger["records"]:
        if (type(r) is not dict or set(r)!={"attempt","brief_id","acknowledged_utc","classification","effect"}
            or type(r["attempt"]) is not int or not seen<r["attempt"]<=len(source["entries"]) or r["effect"]!="LOCAL_VIEW_ACK_ONLY"):
            raise ValueError("Acknowledgment identity")
        p=_prefix(source,r["attempt"]);at=_stamp(r["acknowledged_utc"])
        if (r["brief_id"]!=p["brief_id"] or r["classification"]!=p["classification"] or not last<=at<=now
            or not _stamp(source["entries"][r["attempt"]-1]["finished_utc"])<=at<_stamp(p["display_expires_utc"])):
            raise ValueError("Acknowledgment time or briefing differs")
        if source["stopped_utc"] is not None and at>_stamp(source["stopped_utc"]):raise ValueError("After stop")
        if r["attempt"]<len(source["entries"]) and at>_stamp(source["entries"][r["attempt"]]["started_utc"]):
            raise ValueError("After newer attempt")
        seen=r["attempt"];last=at
    return ledger

def inspect(source,ledger,binding,profile,*,clock=selection.z.now_utc,access=lambda:False):
    """Read-only local summary. Historical counts never substitute for a failed latest observation."""
    try:
        now,status=_source(source,binding,profile,clock,access)
        if source is None:return dict(_empty("NO MONITOR","NOT INITIALIZED"),valid=True)
        ledger_state="NOT INITIALIZED";records=[]
        if ledger is not None:
            try:_ledger_valid(ledger,source,binding,profile,now);records=deepcopy(ledger["records"]);ledger_state="READY"
            except Exception:ledger_state="WITHHELD"
        # History describes only recorded verified attempts, not fresh permission.
        history=[]
        for e in status["history"]:
            p=_prefix(source,e["attempt"]) if e["status"]=="VERIFIED" else None
            history.append(dict(attempt=e["attempt"],observed_utc=e["finished_utc"] or e["started_utc"],
                status="INTERRUPTED" if e["status"]=="RESERVED" else e["status"],reason=e["reason"],
                classification=p["classification"] if p else None,
                acknowledged=any(r["attempt"]==e["attempt"] for r in records)))
        latest=status["latest"];state=status["latest_state"]
        brief=_prefix(source,latest["attempt"]) if latest and latest["status"]=="VERIFIED" else None
        acknowledged=bool(brief and any(r["brief_id"]==brief["brief_id"] for r in records))
        result=dict(valid=True,state=state,monitor_state=status["state"],attempts=status["attempts"],verified=status["verified"],
            brief=brief,history=history,acknowledged=acknowledged,
            can_ack=bool(state=="VERIFIED" and brief and not acknowledged and ledger_state=="READY" and len(records)<monitor.MAX_ATTEMPTS),
            receipts=records,ledger_state=ledger_state,execution="DISABLED")
        if not runtime._allowed(access):return _empty()
        return result
    except Exception:return _empty()

def acknowledge(source,ledger,binding,profile,expected_id,consent,*,clock=selection.z.now_utc,access=lambda:False):
    """Exact current local briefing only. No human research review or approval is written."""
    try:
        if consent is not True:raise ValueError("Explicit acknowledgment required")
        result=inspect(source,ledger,binding,profile,clock=clock,access=access)
        if not result["valid"] or not result["can_ack"] or result["brief"]["brief_id"]!=expected_id:
            raise ValueError("Briefing changed, expired or already acknowledged")
        p=result["brief"];now=_at(clock)
        if not runtime._allowed(access) or now>=_stamp(p["display_expires_utc"]):raise ValueError("Briefing expired")
        nxt=deepcopy(ledger);nxt["records"].append(dict(attempt=p["attempt"],brief_id=p["brief_id"],
            acknowledged_utc=now.isoformat(),classification=p["classification"],effect="LOCAL_VIEW_ACK_ONLY"))
        nxt=_seal(nxt);_ledger_valid(nxt,source,binding,profile,now)
        return dict(state=nxt,recorded=True)
    except Exception:return dict(state=ledger,recorded=False)

def navigation(key,*,access=lambda:False):
    if type(key) is not str or not runtime._allowed(access):return None
    if key in DESTINATIONS:return DESTINATIONS[key]
    if key in router.ROUTES:return router.ROUTES[key][1]
    return None

def same_session(ledger,source,binding,profile):
    """Check identity for display lifecycle only; never validate an acknowledgment."""
    try:return ledger["source_session_tag"]==_tag(source,binding,profile)
    except Exception:return False


def self_test(profile):
    """One real source fixture plus explicit local synthetic history projections.
    No network, AI, database write, trade or new review. Verify the exact monitor
    contract, briefing classifications, affected fields and receipt boundaries.
    """
    checks=[]
    def check(label,fn):
        try:ok=fn() is True
        except Exception:ok=False
        checks.append(dict(label=label,status="PASS" if ok else "FAIL"))
    g,at=readiness.integrated._load("genesis");b="briefing-fixture-binding";allow=lambda:True
    def time(n):return at+timedelta(seconds=n)
    def kw(t):return dict(clock=lambda:t,access=allow)
    db=wb._FixtureRegistry(g["ref"],at);reads=[]
    def fetch():reads.append(1);return g
    empty=monitor.new(b,profile,**kw(at));r=monitor.reserve(empty,b,profile,**kw(at))
    first=monitor.complete(r["state"],r["ticket"],b,profile,fetch=fetch,registry_factory=lambda:db,**kw(at))
    snap=first["entries"][0]["snapshot"]
    # Projections for pure local briefing tests only, never presented as
    # production evidence. Validate through the unchanged Step251 schema.
    def append(s,t,patch=None,reason=None):
        nxt=deepcopy(s);i=len(nxt["entries"])+1
        if reason:
            item=dict(attempt=i,started_utc=t.isoformat(),finished_utc=t.isoformat(),status="WITHHELD",
                reason=reason,reservation_digest=risk.digest(dict(fixture=i)),source_tag=None,snapshot=None)
        else:
            p=_seal(dict(snap,started_utc=t.isoformat(),finished_utc=t.isoformat(),
                expires_utc=(t+timedelta(seconds=60)).isoformat(),**(patch or {})))
            item=dict(attempt=i,started_utc=t.isoformat(),finished_utc=t.isoformat(),status="VERIFIED",reason="OK",
                reservation_digest=risk.digest(dict(fixture=i)),source_tag=nxt["source_tag"],snapshot=p)
        nxt["entries"].append(item);nxt=_seal(nxt);monitor._validate(nxt);return nxt
    same=append(first,time(1))
    changed=append(same,time(2),{"registry_count":1})
    persisting=append(changed,time(3),{"registry_count":1})
    returned=append(persisting,time(4))
    failed=append(changed,time(3),reason="VERIFICATION_WITHHELD")
    recovered=append(failed,time(4),{"registry_count":1})
    interrupted=monitor.reserve(first,b,profile,**kw(time(1)))["state"]
    stopped=monitor.stop(same,b,profile,**kw(time(2)))
    diag=append(first,time(1),{"evidence_digest":"a"*64})
    wait_routes=[dict(row,lanes=162,scopes=17,cohorts={k:len(rr.handoff.rob.roster(k)) for k in rr.NAMES}) if row["route"]=="WAIT"
        else dict(row,lanes=0,scopes=0,cohorts={k:0 for k in rr.NAMES}) for row in snap["routes"]]
    wait=append(first,time(1),{"routes":wait_routes,"next_route":"WAIT"})
    # First verified capture after a failed attempt.
    leadfail=append(empty,time(0),reason="VERIFICATION_WITHHELD");leadfail=deepcopy(leadfail)
    leadfail["source_tag"]=first["source_tag"];leadfail=_seal(leadfail)
    afterfail=append(leadfail,time(1))
    def view(s,t=at,ledger=None,**extra):
        args=kw(t);args.update(extra);return inspect(s,ledger,b,profile,**args)
    def new(s,t=at):return new_ledger(s,b,profile,**kw(t))
    def cls(s,t):return view(s,t)["brief"]["classification"]
    def ack(s,l,t,expected=None,consent=True,**extra):
        args=kw(t);args.update(extra)
        p=view(s,t)["brief"];return acknowledge(s,l,b,profile,expected if expected is not None else p["brief_id"],consent,**args)
    first_before=deepcopy(first);l0=new(first);a1=ack(first,l0,at);l1=a1["state"]
    a2=ack(same,l1,time(1));l2=a2["state"]
    other=monitor.new(b,profile,**kw(time(1)))
    check("Pinned Step251 and all prior contracts",lambda:contract(profile))
    check("No monitor does not start a session",lambda:view(None)["state"]=="NO MONITOR" and view(None)["brief"] is None)
    check("Uninitialized monitor has no briefing",lambda:view(empty)["state"]=="NOT OBSERVED" and view(empty)["brief"] is None)
    check("Verified first capture produces baseline classification",lambda:cls(first,at)=="BASELINE" and view(first)["brief"]["baseline_attempt"]==1)
    check("Verified complete catalog and readiness carried from snapshot",lambda:view(first)["brief"]["coverage"]["verified_lanes"]==162 and view(first)["brief"]["checks_passed"]==10)
    check("Identical exact evidence yields unchanged",lambda:cls(same,time(1))=="UNCHANGED")
    check("Changed registry independently identified",lambda:cls(changed,time(2))=="CHANGED" and view(changed,time(2))["brief"]["comparison"]["fields"]==["registry_count"])
    check("No new change does not erase outstanding baseline difference",lambda:cls(persisting,time(3))=="PERSISTING" and view(persisting,time(3))["brief"]["baseline_comparison"]["registry_delta"]==1)
    check("Return to baseline does not imply resolution or trade permission",lambda:cls(returned,time(4))=="RETURNED" and view(returned,time(4))["execution"]=="DISABLED")
    check("Withheld latest attempt suppresses prior green snapshot",lambda:view(failed,time(3))["state"]=="WITHHELD" and view(failed,time(3))["brief"] is None)
    check("Recovery identifies intervening failed gap",lambda:view(recovered,time(4))["brief"]["failed_gap"]==1 and cls(recovered,time(4))=="PERSISTING")
    check("Interrupted attempt cannot be briefed as current",lambda:view(interrupted,time(1))["state"]=="INTERRUPTED" and view(interrupted,time(1))["brief"] is None)
    check("Historical snapshot retains recorded classification only",lambda:view(same,time(61))["state"]=="HISTORICAL" and cls(same,time(61))=="UNCHANGED" and not view(same,time(61))["can_ack"])
    check("Stopped session retains historical interpretation only",lambda:view(stopped,time(2))["state"]=="HISTORICAL")
    check("Exact diagnostic change found despite equal counts",lambda:view(diag,time(1))["brief"]["comparison"]["fields"]==["evidence_digest"] and cls(diag,time(1))=="CHANGED")
    check("Operational partition change separately identified",lambda:view(wait,time(1))["brief"]["comparison"]["fields"]==["route_partition_digest","next_route"] and view(wait,time(1))["brief"]["route_lanes"]==162)
    check("All-WAIT route is observed idle, no research reference",lambda:view(wait,time(1))["brief"]["next_route"]=="WAIT" and view(wait,time(1))["brief"]["agent_state"]=="IDLE")
    check("Failed first attempt is explicit in later baseline",lambda:view(afterfail,time(1))["brief"]["baseline_attempt"]==2 and view(afterfail,time(1))["brief"]["failed_gap"]==1 and cls(afterfail,time(1))=="BASELINE")
    check("History includes failed attempt, never fabricated result",lambda:view(recovered,time(4))["history"][3]["classification"] is None and view(recovered,time(4))["history"][3]["status"]=="WITHHELD")
    check("No access withholds all evidence and acknowledgment history",lambda:not view(first,ledger=l1,access=lambda:False)["valid"] and view(first,ledger=l1,access=lambda:False)["receipts"]==[])
    check("Wrong binding withholds entire briefing",lambda:not inspect(first,l1,"different",profile,**kw(at))["valid"])
    check("Wrong profile withholds entire briefing",lambda:not inspect(first,l1,b,dict(profile,gross_equity_cap="0.21"),**kw(at))["valid"])
    check("Clock reversal withholds later capture",lambda:not view(same,at)["valid"])
    check("Tampered monitor state rejected",lambda:not view(dict(first,entries=[]))["valid"])
    check("Local acknowledgment only after ledger initialization",lambda:not view(first)["can_ack"] and view(first,ledger=l0)["can_ack"])
    check("First acknowledgment recorded exactly and does not mutate source",lambda:a1["recorded"] and view(first,ledger=l1)["acknowledged"] and l0["records"]==[])
    check("Duplicate acknowledgment blocked",lambda:not ack(first,l1,at)["recorded"])
    check("Wrong briefing ID blocks acknowledgment",lambda:not ack(same,l1,time(1),expected=view(first)["brief"]["brief_id"])["recorded"])
    check("Consent must be explicit Boolean true",lambda:all(not ack(same,l1,time(1),consent=x)["recorded"] for x in (False,None,1,"yes")))
    check("Earlier receipt survives newer verified observation",lambda:a2["recorded"] and len(view(same,time(1),l2)["receipts"])==2 and view(same,time(1),l2)["acknowledged"])
    check("Later unchanged observation requires separate acknowledgment",lambda:view(same,time(1),l1)["can_ack"] and not view(same,time(1),l1)["acknowledged"])
    check("Expiry at exact deadline blocks acknowledgment",lambda:not ack(same,l1,time(61))["recorded"])
    check("Stopped session cannot acknowledge",lambda:not ack(stopped,l1,time(2))["recorded"])
    check("Failed latest attempt cannot inherit acknowledgment authority",lambda:not view(failed,time(3),l1)["can_ack"] and not view(failed,time(3),l1)["acknowledged"])
    check("Different monitor session cannot inherit ledger",lambda:not same_session(l1,other,b,profile) and view(other,time(1),l1)["ledger_state"]=="WITHHELD")
    check("Corrupt ledger does not claim prior acknowledgment",lambda:view(first,ledger=dict(l1,records=[]))["ledger_state"]=="WITHHELD" and not view(first,ledger=dict(l1,records=[]))["acknowledged"])
    check("Resealed fabricated receipt rejected",lambda:view(first,ledger=_seal(dict(l1,records=[dict(l1["records"][0],classification="RETURNED")])) )["ledger_state"]=="WITHHELD")
    check("Resealed receipt at expiry rejected",lambda:view(first,_stamp(snap["expires_utc"]),_seal(dict(l1,records=[dict(l1["records"][0],acknowledged_utc=snap["expires_utc"])])))["ledger_state"]=="WITHHELD")
    check("Acknowledgment cannot verify historical earlier attempt after a later capture",lambda:view(same,time(2),_seal(dict(l1,records=[dict(l1["records"][0],acknowledged_utc=time(2).isoformat())])))["ledger_state"]=="WITHHELD")
    check("Read-only review navigation whitelisted",lambda:navigation("monitor",access=allow)==monitor.VIEW and navigation("WAIT",access=allow)==router.ROUTES["WAIT"][1] and navigation("orders",access=allow) is None)
    check("Navigation without access and malformed keys denied",lambda:navigation("monitor") is None and navigation([],access=allow) is None)
    check("No raw account, source tag, session tag or ticket in briefing",lambda:all(x not in str(view(returned,time(4),l2)) for x in (b,g["ref"],"account_tag","source_tag","source_session_tag","reservation_digest","session_id","nonce")))
    check("Briefing and acknowledgment never perform additional I/O",lambda:reads==[1] and db.reads==1 and first==first_before)
    check("Every briefing is bound to exact attempt prefix",lambda:view(first)["brief"]["brief_id"]!=view(same,time(1))["brief"]["brief_id"] and view(changed,time(2))["brief"]["brief_id"]!=view(diag,time(1))["brief"]["brief_id"])
    return checks

SELF_TEST_COUNT=44
