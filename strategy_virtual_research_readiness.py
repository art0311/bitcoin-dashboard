"""Step231: research readiness handoff, not a trading-eligibility decision.

Combines validated existing Step228 worklist and Step230 review history from
ONE account-bound Step205 cache with independently cached Step209 telemetry.
All checklist states are descriptive navigation; no new evidence gates,
scores, rankings, automatic repair, qualification, writes or orders.
"""
from __future__ import annotations

from collections import Counter
import strategy_virtual_research_review_worklist as work
import strategy_virtual_research_review_history as history
import strategy_virtual_research_automation_health as auto

ev,z,i,a=work.ev,work.z,work.i,work.a
VERSION="STEP231_RESEARCH_READINESS_V1"
NAMES=ev.NAMES
STATES={
    "ATTENTION":("Needs attention","#bd384b"),
    "UNKNOWN":("Verification needed","#8b6491"),
    "PENDING":("Pending / inside grace","#d97706"),
    "CLEAR":("Verified / clear","#0f9476"),
}
GH_ATTENTION=frozenset(("WORKFLOW_NOT_ACTIVE","LAST_RUN_NOT_SUCCESS","RUN_STALLED","NO_SCHEDULED_RUN_OBSERVED","SCHEDULED_RUN_STALE"))
GH_PENDING=frozenset(("RUN_PENDING","FIRST_SLOT_PENDING"))
HC_ATTENTION=frozenset(("DOWN","PAUSED","CONFIG_MISMATCH","DUPLICATE_CHECK","CHECK_NOT_FOUND","IDENTITY_UNVERIFIED","READ_ONLY_KEY_REQUIRED"))
HC_PENDING=frozenset(("GRACE","NEW"))
SCOPE_ACTION=frozenset(("DELAYED","QUALITY_HOLD"))
SCOPE_UNKNOWN=frozenset(("CALENDAR_UNVERIFIED","UNAVAILABLE"))


def _state(*,attention=0,unknown=0,pending=0):
    return "ATTENTION" if attention else "UNKNOWN" if unknown else "PENDING" if pending else "CLEAR"


def _item(code,label,state,detail,inspect):
    if state not in STATES:raise ValueError("Checklist status differs")
    return dict(code=code,label=label,state=state,detail=detail,inspect=inspect)


def _provider_rows(snapshot,now):
    """Missing, invalid or expired telemetry is not a healthy zero."""
    blank=dict(state="NOT_READ" if snapshot is None else "UNAVAILABLE_OR_EXPIRED",read_finished=None,healthchecks_read_by_utc=None,
               github=[],heartbeats=[],github_metadata_verified=None,github_recent_success=None,
               heartbeat_verified=None,heartbeat_up=None)
    if snapshot is None:return blank
    try:
        t=auto.report(snapshot,now=now)
        if (t["version"]!=auto.VERSION or t["execution"]!="DISABLED" or
            {x["worker"] for x in t["github"]}!=set(auto.WORKERS) or len(t["github"])!=len(auto.WORKERS) or
            {x["worker"] for x in t["healthchecks"]}!=set(auto.CHECKS) or len(t["healthchecks"])!=len(auto.CHECKS)):
            raise ValueError("Automation roster differs")
        def row(x,kind):
            health=x["health"]
            if kind=="github":
                verified=x["metadata"] in ("VERIFIED","NO_SCHEDULED_RUN")
                state=_state(attention=health in GH_ATTENTION,unknown=health not in GH_ATTENTION|GH_PENDING|{"RECENT_SCHEDULED_SUCCESS"} or not verified,
                             pending=health in GH_PENDING)
                timestamp=x["observed_utc"];latest=(x["run"] or {}).get("created_at");following=x["next_nominal_utc"]
            else:
                verified=x["metadata"]=="VERIFIED"
                state=_state(attention=health in HC_ATTENTION,unknown=health not in HC_ATTENTION|HC_PENDING|{"UP"} or not verified,
                             pending=health in HC_PENDING)
                timestamp=t["healthchecks_read_by_utc"];latest=x["last_ping"];following=x["next_ping"]
            return dict(worker=x["worker"],label=x["label"],health=health,metadata=x["metadata"],
                        metadata_verified=verified,state=state,observed_at=timestamp,latest=latest,next_expected=following)
        gh=[row(x,"github") for x in t["github"]];hc=[row(x,"heartbeat") for x in t["healthchecks"]]
        if (sum(x["metadata_verified"] for x in gh)!=t["github_metadata_verified"] or
            sum(x["metadata_verified"] for x in hc)!=t["heartbeat_verified"] or
            sum(x["state"]=="CLEAR" for x in gh)!=t["github_recent_success"] or
            sum(x["state"]=="CLEAR" for x in hc)!=t["heartbeat_up"]):
            raise ValueError("Automation coverage differs")
        return dict(state="OBSERVED",github=gh,heartbeats=hc,**{k:t[k] for k in (
            "read_finished","healthchecks_read_by_utc","github_metadata_verified","github_recent_success","heartbeat_verified","heartbeat_up")})
    except Exception:
        return blank


def _provider_item(t,kind,planned):
    gh=kind=="github";label="MAIN scheduled workflow recency" if gh else "Independent heartbeat monitoring"
    rows=t["github" if gh else "heartbeats"]
    if not rows:
        return _item(kind,label,"UNKNOWN",f"0/{planned} status observations in this view; telemetry not read, unavailable or expired.","Step 209")
    counts=Counter(x["state"] for x in rows)
    state=_state(attention=counts["ATTENTION"],unknown=counts["UNKNOWN"],pending=counts["PENDING"])
    verified=t["github_metadata_verified" if gh else "heartbeat_verified"]
    successes=t["github_recent_success" if gh else "heartbeat_up"]
    return _item(kind,label,state,f"{verified}/{planned} metadata verified; {successes}/{planned} {'recent scheduled successes' if gh else 'monitors reporting up'}; "
                 f"{counts['ATTENTION']} attention, {counts['PENDING']} pending, {counts['UNKNOWN']} unknown.","Step 209 / 207" if gh else "Step 209 / 208")


def _cohort(rows,scopes):
    """Use exact gate results, never rounded economics or interpolated progress."""
    known=[x for x in rows if x["verified"]];total=len(rows);complete=len(known)==total
    ready=[x for x in known if x["review_ready"]]
    qknown=all(q["verified"] for q in scopes)
    has_queue=all(x["review_to_document"] is not None for x in rows)
    duration=sum(x["gates"]["duration"]=="PASS" for x in known)
    trades=sum(x["gates"]["trades"]=="PASS" for x in known)
    horizon_scopes=[q for q in scopes if q["cohort"]!="arena"]
    # Fixed final horizon is per shared scope, never multiplied by lanes.
    horizon_known=[q for q in horizon_scopes if q["verified"]]
    hdone=0
    for q in horizon_known:
        members=[x for x in known if (x["scope_asset"],x["frame"])==(q["asset"],q["frame"])]
        rem={x["horizon_bars_remaining"] for x in members}
        if len(rem)!=1 or None in rem or type(next(iter(rem))) is not int or next(iter(rem))<0:
            raise ValueError("Fixed horizon requirement differs")
        hdone+=next(iter(rem))==0
    return dict(planned=total,verified=len(known),complete=complete,
                scope_count=len(scopes),verified_scopes=sum(q["verified"] for q in scopes),
                observed=sum(x["revision"]>0 for x in known),duration_met=duration,trades_met=trades,
                both_accumulation_met=sum(x["gates"]["duration"]==x["gates"]["trades"]=="PASS" for x in known),
                evidence_ready=sum(x["evidence_ready"] for x in known),screen_met=sum(x["screen_met"] for x in known),
                interim=sum(x["stage"]=="INTERIM_SCREEN_MET" for x in known),review_ready=len(ready),
                current_review_recorded=sum(x["lifecycle_state"]=="RECORDED_CURRENT" for x in ready),
                reviews_to_document=sum(x["review_to_document"] is True for x in rows) if has_queue else None,
                review_limit_reached=sum(x["lifecycle_state"]=="REVIEW_LIMIT_REACHED" for x in ready),
                risk_flagged=sum(x["risk_flag"] for x in known),
                fixed_horizon_scopes=len(horizon_scopes),fixed_horizon_verified=len(horizon_known),fixed_horizon_complete=hdone,
                scope_states={k:sum(q["health"]==k for q in scopes) for k in work.SCOPE_HEALTH},
                scope_coverage_complete=qknown)


def report(saved,ref,*,now=None,automation_snapshot=None):
    now=i.utc(now or z.now_utc())
    w=work.report(saved,ref,now=now)
    h=history.report(saved,ref,now=now)
    # Exact common snapshot, policy, account-bound results.  Automation is
    # independently observed and explicitly NOT joined to checkpoint identity.
    if (w["version"]!=work.VERSION or h["version"]!=history.VERSION or
        w["policy_id"]!=ev.POLICY_ID or h["policy_id"]!=w["lifecycle_policy_id"] or
        w["evidence_id"]!=h["current_evidence_id"] or w["as_of"]!=h["as_of"] or
        w["read_finished"]!=h["read_finished"] or w["known_lanes"]!=h["known_lanes"] or
        w["verified_sources"]!=h["sources_verified"] or w["ledger_states"]!=h["ledger_states"] or
        w["actionable_reviews"]!=h["actionable_reviews"] or w["evidence_review_ready"]!=h["evidence_review_ready"] or
        any(r["execution"]!="DISABLED" or any(r[k]!=0 for k in (
            "paper_qualified","broker_orders","database_writes","market_history_gets","llm_calls")) for r in (w,h))):
        raise ValueError("Research readiness identity differs")
    if w["planned_lanes"]!=162 or w["planned_scopes"]!=17 or w["planned_sources"]!=5 or len(w["lanes"])!=162 or len(w["scopes"])!=17:
        raise ValueError("Research plan coverage differs")
    key=lambda x:(x["cohort"],x["lane_id"])
    lookup={key(x):x for x in h["lanes"]}
    if set(lookup)!={key(x) for x in w["lanes"]} or len(lookup)!=162:
        raise ValueError("Research review roster differs")
    for x in w["lanes"]:
        y=lookup[key(x)]
        if (x["verified"]!=y["checkpoint_verified"] or x["review_to_document"]!=y["review_to_document"] or
            (x["verified"] and (x["revision"]!=y["current_revision"] or x["review_ready"]!=y["current_review_ready"] or
                                x["lifecycle_state"]!=y["current_lifecycle_state"]))):
            raise ValueError("Research review linkage differs")
    scopes=[dict(q,state=_state(attention=q["health"] in SCOPE_ACTION,unknown=q["health"] in SCOPE_UNKNOWN,
                               pending=q["health"]=="WAITING_FOR_CAPTURE")) for q in w["scopes"]]
    cohorts={k:_cohort([x for x in w["lanes"] if x["cohort"]==k],[q for q in scopes if q["cohort"]==k]) for k in NAMES}
    complete=w["known_lanes"]==w["planned_lanes"]
    totals={k:sum(c[k] for c in cohorts.values()) for k in ("observed","duration_met","trades_met","both_accumulation_met","evidence_ready","screen_met",
        "interim","review_ready","current_review_recorded","review_limit_reached","risk_flagged","fixed_horizon_scopes","fixed_horizon_verified","fixed_horizon_complete")}
    if (sum(c["verified"] for c in cohorts.values())!=w["known_lanes"] or sum(c["verified_scopes"] for c in cohorts.values())!=w["verified_scopes"] or
        (w["evidence_review_ready"] is not None and totals["review_ready"]!=w["evidence_review_ready"])):
        raise ValueError("Research readiness totals differ")
    review_rows=[]
    for x in w["lanes"]:
        if not x["verified"] or not x["review_ready"]:continue
        y=lookup[key(x)]
        review_rows.append(dict(**{k:x[k] for k in ("cohort","lane_id","asset","frame","strategy","policy","revision","stage","lifecycle_state","review_to_document","risk_flag","checkpoint_identity")},
                                latest_decision=y["latest_decision"],latest_reviewed_revision=y["latest_reviewed_revision"],
                                latest_link=y["latest_link"],stored_records=y["stored_records"],slots_remaining=y["slots_remaining"]))
    if w["actionable_reviews"] is not None and sum(x["review_to_document"] is True for x in review_rows)!=w["actionable_reviews"]:
        raise ValueError("Research review worklist count differs")
    sc=Counter(q["health"] for q in scopes);ss=Counter(q["state"] for q in scopes)
    t=_provider_rows(automation_snapshot,now)
    checks=[
        _item("sources","Research source verification",_state(unknown=w["verified_sources"]!=5 or w["source_link"]!="VERIFIED"),
              f"{w['verified_sources']}/5 sources verified; family registration linkage: {w['source_link']}.","Step 221 / 209"),
        _item("coverage","Frozen research registration",_state(unknown=not complete or w["verified_scopes"]!=17),
              f"{w['known_lanes']}/162 experimental lanes and {w['verified_scopes']}/17 capture scopes verified.","Step 204 / 226"),
        _item("capture","Persisted capture timeliness and quality",_state(attention=ss["ATTENTION"],unknown=ss["UNKNOWN"],pending=ss["PENDING"]),
              f"{sc['DELAYED']} delayed · {sc['QUALITY_HOLD']} held · {sc['CALENDAR_UNVERIFIED']} calendar unknown · "
              f"{sc['UNAVAILABLE']} unavailable · {sc['WAITING_FOR_CAPTURE']} due inside grace; {sc['AWAITING_FIRST_BAR']} awaiting first bar.","Step 206 / 203 / 209"),
        _provider_item(t,"github",len(auto.WORKERS)),
        _provider_item(t,"heartbeats",len(auto.CHECKS)),
        _item("registers","Existing review registers",_state(unknown=h["verified_registers"]!=2),
              f"{h['verified_registers']}/2 registers verified; stored records: {h['stored_records'] if h['stored_records'] is not None else 'unknown total'}.","Step 205 / 230"),
        _item("linkage","Stored review linkage",_state(attention=any(c["links"]["MISMATCH"] for c in h["cohorts"].values() if c["links"]["MISMATCH"] is not None),
               unknown=h["verified_registers"]!=2 or h["withheld_records"]>0),
              f"{h['linked_records']} current / retained links; {h['outside_exposed_chain']} older than retained chain; {h['withheld_records']} withheld among retrieved records.","Step 230 / 205"),
        _item("queue","Authoritative human review worklist verification",_state(unknown=w["actionable_reviews"] is None),
              "Existing Step205 queue withheld; do not infer zero reviews." if w["actionable_reviews"] is None else
              f"{w['actionable_reviews']} current checkpoint(s) to document manually; not paper qualification.","Step 205 / 228")
    ]
    return dict(version=VERSION,policy_id=w["policy_id"],lifecycle_policy_id=w["lifecycle_policy_id"],evidence_id=w["evidence_id"],
                as_of=w["as_of"],read_finished=w["read_finished"],evidence_read_finished=w["evidence_read_finished"],
                sources=w["sources"],source_link=w["source_link"],verified_sources=w["verified_sources"],planned_sources=5,
                verified_scopes=w["verified_scopes"],planned_scopes=17,verified_lanes=w["known_lanes"],planned_lanes=162,
                verified_registers=h["verified_registers"],ledger_states=h["ledger_states"],stored_records=h["stored_records"],
                remaining_review_slots=h["slots_remaining"],evidence_review_ready=w["evidence_review_ready"],actionable_reviews=w["actionable_reviews"],
                lane_coverage_complete=complete,totals=totals,cohorts=cohorts,scopes=scopes,review_rows=review_rows,
                checklist=checks,checklist_counts={k:sum(x["state"]==k for x in checks) for k in STATES},automation=t,
                execution="DISABLED",paper_qualified=0,broker_orders=0,database_writes=0,market_history_gets=0,llm_calls=0,
                authority="RESEARCH_READINESS_OBSERVATION_ONLY")
