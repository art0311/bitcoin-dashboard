"""Step237: non-executable, source-bound fictional rehearsal intent.

No order request, transport, broker client, model, persistent reservation or
execution authority. Revalidate Step236 from the authorized current cache on
every public use; never consume an exported document as authority. A stable
intent ID provides correlation, not durable replay or concurrency protection.
"""
from __future__ import annotations

from datetime import timedelta
import strategy_virtual_agent_risk_validation as validation

risk=validation.risk
selection=validation.selection
VERSION="STEP237_AGENT_EXECUTION_SAFEGUARDS_V1"
AUTHORITY="FICTIONAL_REHEARSAL_INTENT_ONLY"
PURPOSE="FICTIONAL_REHEARSAL"
TTL_SECONDS=300
MAX_ENVELOPE_BYTES=16384
ZERO=validation.ZERO+("paper_submissions","live_submissions","dispatches")
STATES={
    "GUARDS_WITHHELD":"Execution safeguard contract failed verification",
    "UPSTREAM_WITHHELD":"Research selection or policy is not ready",
    "NO_PREVIEW":"No validated Step236 preview in this session",
    "PREVIEW_INVALID":"Step236 preview no longer matches the authorized source",
    "RISK_BLOCKED":"Step236 blocked the entire hypothetical batch",
    "READY_IDLE":"Explicit no-action preview verified; an idle rehearsal receipt may be prepared",
    "READY_REHEARSAL":"Fictional risk preview verified; rehearsal intent only",
}
POLICY={
    "version":VERSION,"authority":AUTHORITY,"purpose":PURPOSE,"execution":"DISABLED","transport":"NONE",
    "validation_policy_id":validation.POLICY_ID,"selection_policy_id":selection.POLICY_ID,"risk_policy_id":risk.POLICY_ID,
    "lifetime_seconds":TTL_SECONDS,"expiry":"Earlier of original research expiry or explicit preparation time plus 300 seconds; exclusive",
    "intent_id":"Stable digest of safeguard policy and exact verified Step236 preview, independent of preparation time",
    "preparation":"Explicit human request for fictional rehearsal or no-action receipt; never automatic or a broker request",
    "blocked":"Reject blocked risk, unverified or stale preview, historical only, source mismatch, altered or expired envelope",
    "revalidation":"Rebuild exact preview from authorized source, fixed fixture and policy; require separate session preparation timestamp and exact bytes",
    "submission_allowed":False,"order_payload":"ABSENT","persistent_replay_protection":"NOT_ESTABLISHED",
    "live_account_evidence":"NOT_READ","peak_equity_history":"NOT_ESTABLISHED","persistent_stop_state":"NOT_ESTABLISHED",
    "zero_counters":list(ZERO),
}
POLICY_ID=risk.digest(POLICY)

def _bounded(obj):
    b=risk.canonical(obj)
    if len(b)>MAX_ENVELOPE_BYTES:raise ValueError("Rehearsal envelope exceeds bounds")
    return b

def _base():
    return dict(version=VERSION,policy_id=POLICY_ID,authority=AUTHORITY,purpose=PURPOSE,
                execution="DISABLED",transport="NONE",submission_allowed=False,**{k:0 for k in ZERO})

def _clock(now):
    return selection.i.utc(selection.z.now_utc() if now is None else now)

def _ack(purpose,confirmed):
    if purpose!=PURPOSE or confirmed is not True:
        raise ValueError("Explicit fictional rehearsal confirmation required")

def _window(issued,source_expiry,now):
    issued=risk._stamp(issued)
    source_expiry=risk._stamp(source_expiry)
    expires=min(source_expiry,issued+timedelta(seconds=TTL_SECONDS))
    if not issued<=now<expires:raise ValueError("Rehearsal intent is future-dated or expired")
    return expires.isoformat()

def _safe(p):
    return (isinstance(p,dict) and p.get("execution")=="DISABLED" and
            all(type(p.get(k)) is int and p[k]==0 for k in validation.ZERO))

def _decision(p):
    """Private final gate, only after independent Step236 reconstruction."""
    if (not _safe(p) or p.get("version")!=validation.VERSION or p.get("authority")!=validation.AUTHORITY or
        p.get("policy_id")!=validation.POLICY_ID or p.get("risk_policy_id")!=risk.POLICY_ID or
        p.get("selection_policy_id")!=selection.POLICY_ID or p.get("purpose")!=validation.CP or
        p.get("live_account_evidence")!="NOT_READ" or p.get("peak_equity_history")!="NOT_ESTABLISHED" or
        p.get("persistent_stop_state")!="NOT_ESTABLISHED" or risk.digest(POLICY)!=POLICY_ID):
        raise ValueError("Upstream authority or safeguard policy differs")
    n=p.get("proposed_count");refs=p.get("proposed_references");e=p.get("risk_outcome")
    req=p.get("request")
    if (type(n) is not int or not isinstance(refs,list) or n!=len(refs) or not isinstance(req,dict) or
        req.get("selection_digest")!=p.get("selection_digest")):
        raise ValueError("Preview count or request binding differs")
    if p.get("state")=="IDLE":
        if n!=0 or e is not None or p.get("fixture") is not None or req.get("intent")!="NO_ACTION" or req.get("proposals")!=[]:
            raise ValueError("Idle preview contradicts its request")
        return "READY_IDLE"
    if p.get("state")=="FICTIONAL_RISK_BLOCKED":return "RISK_BLOCKED"
    if (p.get("state")!="FICTIONAL_RISK_WITHIN_LIMITS" or req.get("intent")!="FICTIONAL_BUY_BATCH" or
        not 1<=n<=risk.LIMITS["max_slots"] or not isinstance(e,dict) or
        e.get("state")!="SIMULATION_WITHIN_LIMITS" or e.get("execution")!="DISABLED" or
        e.get("policy_id")!=risk.POLICY_ID or e.get("authority")!=risk.AUTHORITY or e.get("source")!=risk.SOURCE or
        e.get("requested_slots")!=n or e.get("passed_checks")!=len(risk.CHECKS) or
        e.get("blocked_checks")!=0 or e.get("unknown_checks")!=0 or
        set(e.get("checks",{}))!=set(risk.CHECKS) or any(x.get("state")!="PASS" for x in e["checks"].values())):
        raise ValueError("Risk outcome does not establish a whole-batch fictional pass")
    return "READY_REHEARSAL"

def _intent_id(p):
    return risk.digest({"safeguard_policy_id":POLICY_ID,"preview_digest":p["preview_digest"]})

def _exact(expected,actual):
    if not isinstance(actual,dict) or _bounded(expected)!=_bounded(actual):
        raise ValueError("Rehearsal envelope differs from verified session")

def _envelope(p,issued,now):
    state=_decision(p)
    if state not in ("READY_IDLE","READY_REHEARSAL"):raise ValueError("Blocked batch cannot be staged")
    if risk._stamp(issued)<risk._stamp(p["selection_created_utc"]):raise ValueError("Preparation precedes selection")
    expires=_window(issued,p["expires_utc"],now)
    envelope=dict(**_base(),intent_id=_intent_id(p),disposition="IDLE" if state=="READY_IDLE" else "REHEARSAL_ONLY",
                  preview_digest=p["preview_digest"],validation_policy_id=validation.POLICY_ID,
                  selection_policy_id=selection.POLICY_ID,risk_policy_id=risk.POLICY_ID,
                  selection_digest=p["selection_digest"],catalog_id=p["catalog_id"],source_evidence_id=p["source_evidence_id"],
                  source_read_started_utc=p["source_read_started_utc"],source_expires_utc=p["expires_utc"],
                  prepared_utc=issued,expires_utc=expires,fictional_slot_count=p["proposed_count"],
                  reference_ids=[x["subject_id"] for x in p["proposed_references"]],
                  fictional_fixture_id=None if p["fixture"] is None else p["fixture"]["id"],
                  risk_outcome_digest=None if p["risk_outcome"] is None else risk.digest(p["risk_outcome"]),
                  order_payload="ABSENT",persistent_replay_protection="NOT_ESTABLISHED",
                  live_account_evidence="NOT_READ",peak_equity_history="NOT_ESTABLISHED",persistent_stop_state="NOT_ESTABLISHED")
    envelope["envelope_digest"]=risk.digest(envelope)
    _bounded(envelope)
    return envelope

def guard_report():
    """Fixed isolated boundary regressions; not source, account or rehearsal evidence."""
    t=risk._stamp("2026-01-01T00:00:00+00:00")
    stamp=t.isoformat();long=(t+timedelta(minutes=30)).isoformat();short=(t+timedelta(seconds=20)).isoformat()
    idle=dict(version=validation.VERSION,authority=validation.AUTHORITY,policy_id=validation.POLICY_ID,
              risk_policy_id=risk.POLICY_ID,selection_policy_id=selection.POLICY_ID,purpose=validation.CP,
              execution="DISABLED",live_account_evidence="NOT_READ",peak_equity_history="NOT_ESTABLISHED",
              persistent_stop_state="NOT_ESTABLISHED",**{k:0 for k in validation.ZERO},
              state="IDLE",proposed_count=0,proposed_references=[],risk_outcome=None,fixture=None,
              selection_digest="a"*64,request={"intent":"NO_ACTION","selection_digest":"a"*64,"proposals":[]})
    cases=[
        ("Explicit rehearsal confirmation",lambda:_ack(PURPOSE,True),None,False),
        ("Unconfirmed preparation",lambda:_ack(PURPOSE,False),None,True),
        ("Wrong preparation purpose",lambda:_ack("PAPER_EXECUTION",True),None,True),
        ("Non-boolean confirmation",lambda:_ack(PURPOSE,1),None,True),
        ("Five-minute lifetime",lambda:_window(stamp,long,t),(t+timedelta(seconds=300)).isoformat(),False),
        ("Source expiry is earlier",lambda:_window(stamp,short,t),short,False),
        ("Future preparation rejected",lambda:_window(stamp,long,t-timedelta(seconds=1)),None,True),
        ("Rehearsal expiry boundary",lambda:_window(stamp,long,t+timedelta(seconds=300)),None,True),
        ("Source expiry boundary",lambda:_window(stamp,short,t+timedelta(seconds=20)),None,True),
        ("Explicit idle remains idle",lambda:_decision(idle),"READY_IDLE",False),
        ("Execution enabled rejected",lambda:_decision(dict(idle,execution="ENABLED")),None,True),
        ("Nonzero broker count rejected",lambda:_decision(dict(idle,broker_orders=1)),None,True),
        ("Boolean zero rejected",lambda:_decision(dict(idle,broker_orders=False)),None,True),
        ("Historical-only rejected",lambda:_decision(dict(idle,purpose=validation.FP)),None,True),
        ("Contradictory idle rejected",lambda:_decision(dict(idle,proposed_count=1)),None,True),
        ("Blocked preview not stageable",lambda:_decision(dict(idle,state="FICTIONAL_RISK_BLOCKED")),"RISK_BLOCKED",False),
        ("Missing whole-batch pass rejected",lambda:_decision(dict(idle,state="FICTIONAL_RISK_WITHIN_LIMITS")),None,True),
        ("Same envelope bytes accepted",lambda:_exact({"submission_allowed":False},{"submission_allowed":False}),None,False),
        ("Changed permission rejected",lambda:_exact({"submission_allowed":False},{"submission_allowed":True}),None,True),
        ("Additional payload rejected",lambda:_exact({"submission_allowed":False},{"submission_allowed":False,"order":{}}),None,True),
        ("Numeric false substitution rejected",lambda:_exact({"submission_allowed":False},{"submission_allowed":0}),None,True),
    ]
    rows=[]
    for title,fn,expected,raises in cases:
        try:
            actual=fn();ok=not raises and actual==expected
        except ValueError:ok=raises
        except Exception:ok=False
        rows.append({"test":title,"verified":ok})
    passed=sum(x["verified"] is True for x in rows)
    return dict(passed=passed,total=len(rows),verified=passed==len(rows) and risk.digest(POLICY)==POLICY_ID,tests=rows)

def inspect(saved,ref,plan,preview,*,profile,now=None):
    checks=guard_report()
    out=dict(**_base(),state="GUARDS_WITHHELD",guard_tests=checks,upstream_state=None,catalog=None,selected_count=0,
             risk_state=None,preview_digest=None,fictional_slot_count=None,source_expires_utc=None)
    if not checks["verified"]:return out
    at=_clock(now)
    view=validation.inspect(saved,ref,plan,profile=profile,now=at)
    out.update(upstream_state=view["state"],catalog=view["catalog"],selected_count=view["selected_count"],state="UPSTREAM_WITHHELD")
    if view["state"]!="READY_FOR_FICTIONAL_INPUT":return out
    if preview is None:out["state"]="NO_PREVIEW";return out
    try:
        p=validation.revalidate_preview(preview,saved,ref,plan,profile=profile,now=at)
        state=_decision(p)
        if at>=risk._stamp(p["expires_utc"]):raise ValueError("Source expired")
        out.update(state=state,risk_state=p["state"],preview_digest=p["preview_digest"],
                   fictional_slot_count=p["proposed_count"],source_expires_utc=p["expires_utc"])
    except Exception:out["state"]="PREVIEW_INVALID"
    return out

def prepare_envelope(saved,ref,plan,preview,*,profile,purpose,confirmed,now=None):
    """Explicit creation of a non-executable artifact from the current session."""
    _ack(purpose,confirmed)
    at=_clock(now)
    if not guard_report()["verified"]:raise ValueError("Safeguard contract withheld")
    p=validation.revalidate_preview(preview,saved,ref,plan,profile=profile,now=at)
    return _envelope(p,at.isoformat(),at)

def revalidate_envelope(envelope,saved,ref,plan,preview,*,profile,expected_prepared_utc,now=None):
    """Require the original separate session preparation clock; no new lifetime.

    Both envelope and preview are non-authoritative. This is not a signature,
    a distributed lock, a replay ledger, or real-time source collection.
    """
    if not guard_report()["verified"]:raise ValueError("Safeguard contract withheld")
    if not isinstance(envelope,dict):raise ValueError("Expected rehearsal envelope")
    _bounded(envelope)
    if not validation._hex(envelope.get("envelope_digest")) or risk.digest({k:v for k,v in envelope.items() if k!="envelope_digest"})!=envelope["envelope_digest"]:
        raise ValueError("Rehearsal envelope checksum differs")
    at=_clock(now)
    # Fail on a changed session timestamp or expired artifact before costly replay.
    if envelope.get("prepared_utc")!=expected_prepared_utc:raise ValueError("Preparation session differs")
    if _window(expected_prepared_utc,envelope["source_expires_utc"],at)!=envelope.get("expires_utc"):
        raise ValueError("Rehearsal expiry differs")
    p=validation.revalidate_preview(preview,saved,ref,plan,profile=profile,now=at)
    rebuilt=_envelope(p,expected_prepared_utc,at)
    _exact(rebuilt,envelope)
    return rebuilt
