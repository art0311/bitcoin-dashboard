"""Step225: read-only operational research briefing on one Step204 snapshot.

Reuse the existing cohort gate, provenance, timing, backlog and deadline
validators. Keep independently cached Step209 automation metadata separate.
No new sources, scores, gates, writes, repairs, review records or orders.
"""
from __future__ import annotations

from collections import Counter
from datetime import timedelta
import strategy_virtual_research_capture_reliability as rel
import strategy_virtual_research_automation_health as auto

back,lat,pr,ev,z,i,a,f,v,p=rel.back,rel.lat,rel.pr,rel.pr.ev,rel.z,rel.i,rel.a,rel.f,rel.v,rel.p
VERSION="STEP225_RESEARCH_BRIEFING_V1"
NAMES=ev.NAMES
CAPTURE_STATES={
    "CURRENT":("Current","#0f9476"),
    "TRIAL_COMPLETE":("Trial complete","#167d8d"),
    "AWAITING_FIRST_BAR":("Awaiting first bar","#94a3b8"),
    "WAITING_FOR_CAPTURE":("Pending inside grace","#d97706"),
    "DELAYED":("Delayed","#c2414a"),
    "CALENDAR_UNVERIFIED":("Calendar unverified","#8b6491"),
    "QUALITY_HOLD":("Persisted quality hold","#a61b29"),
    "UNAVAILABLE":("Unavailable / not registered","#64748b"),
}
LEVELS=("ACTION","CHECK","INFO")
RECENT=10


def _finding(level,code,scope,detail,inspect):
    if level not in LEVELS:raise ValueError("Unknown briefing severity")
    return dict(level=level,code=code,scope=scope,detail=detail,inspect=inspect)


def _scope(cohort,q,lanes,raw,reg,group,cutoff,read_at,asof):
    details=pr._expansion(raw,reg,q,group) if cohort=="expansion" else pr._legacy(raw,cohort,q,group)
    prov=pr._scope(cohort,q,details)
    timing=lat._scope(prov,group.get("obs_days") if cohort=="expansion" else None)
    grid=back._grid(timing,group,reg)
    backlog=back._timeline(timing,grid,asof)
    reliability=rel._scope(timing,grid,cutoff,read_at,asof)
    if (not lanes or len(lanes)!=prov["experimental_lanes"] or any(x["checkpoint_identity"]!=q["checkpoint_identity"] or
         x["due"]!=q["due"] or x["paper_qualified"] is not False for x in lanes)):
        raise ValueError("Briefing lane linkage differs")
    health=q["health"]
    if health not in CAPTURE_STATES or health=="UNAVAILABLE":
        raise ValueError("Unexpected verified capture state")
    n=q["revision"];s=timing["summary"];b=backlog["metrics"];w=reliability["windows"][str(RECENT)]
    counts=dict(observed=sum(x["observed_units"]>0 for x in lanes),
                duration_met=sum(x["gates"]["duration"]=="PASS" for x in lanes),
                trades_met=sum(x["gates"]["trades"]=="PASS" for x in lanes),
                evidence_ready=sum(x["evidence_ready"] for x in lanes),
                screen_met=sum(x["screen_met"] for x in lanes),
                interim_met=sum(x["stage"]=="INTERIM_SCREEN_MET" for x in lanes),
                review_ready=sum(x["review_ready"] for x in lanes),
                risk_flagged=sum(x["risk_flag"] for x in lanes),
                capture_pending=sum(x["due"] is not None and x["due"]>0 for x in lanes),
                unknown_due=sum(x["due"] is None for x in lanes),
                held=sum(bool(x["quality_hold"]) for x in lanes))
    name=NAMES[cohort]+" · "+q["asset"]+" · "+q["frame"]
    issues=[]
    def add(level,code,detail,inspect):issues.append(_finding(level,code,name,detail,inspect))
    if q["quality_hold"]:
        add("ACTION","QUALITY_HOLD","Persisted input-quality hold; do not reset, skip bars or dispatch repair.","Step 206 / 203")
    elif health=="DELAYED":
        add("ACTION","CAPTURE_DELAYED",f"{q['due']} due; existing capture grace elapsed.","Step 209 / 203")
    elif q["due"] is None:
        add("CHECK","DUE_UNKNOWN","Calendar / due count unknown; no missed observations inferred.","Step 206 / 221")
    elif health=="WAITING_FOR_CAPTURE":
        add("INFO","CAPTURE_PENDING",f"{q['due']} due inside existing grace.","Step 209")
    if reliability["state"] in ("CLOCK_UNVERIFIED","TIMESTAMP_REGRESSION") or backlog["state"] in ("CLOCK_UNVERIFIED","TIMESTAMP_REGRESSION"):
        add("CHECK","TIMESTAMP_UNVERIFIED","Stored timestamps cannot support a complete chronology.","Step 221 / 222")
    elif reliability["state"]=="AVAILABLE" and w["recent"]["known_late"]:
        add("INFO","RECENT_NOT_TIMELY",f"{w['recent']['known_late']} of {w['recent']['count']} recent matured deadlines known not timely; includes uncommitted observations.","Step 224")
    if counts["risk_flagged"]:
        add("CHECK","RECORDED_RISK_FLAGS",f"{counts['risk_flagged']} experimental lane(s) have existing model risk flags; not a live broker finding.","Step 213 / 220")
    if counts["review_ready"]:
        add("INFO","RESEARCH_REVIEW_READY",f"{counts['review_ready']} lane(s) meet Step204 human research review criteria. Register status not checked here.","Step 205 / 216")
    # Bounded receipt history is expected, not a finding of missing capture.
    return dict(cohort=cohort,asset=q["asset"],frame=q["frame"],checkpoint_identity=q["checkpoint_identity"],
                health=health,due=q["due"],revision=n,hold=bool(q["quality_hold"]),
                last_commit=q["last_commit"],source_read_at=pr._stamp(read_at),
                observation_unit=q["observation_unit"],duration_bars_required=q["duration_bars_required"],
                duration_bars_remaining=q["duration_bars_remaining"],minimum_duration_eligible_utc=q["minimum_duration_eligible_utc"],
                horizon_bars_remaining=q["horizon_bars_remaining"],horizon_eligible_utc=q["horizon_eligible_utc"],
                experimental_lanes=len(lanes),control_lanes=prov["control_lanes"],counts=counts,
                provenance_basis=prov["basis"],provenance_counts=prov["counts"],timed_records=s["timed"],
                latest_commit_delay_min=s["metrics"]["latest"] if s["metrics"] else None,
                backlog_state=backlog["state"],current_overdue=backlog["current_overdue"],
                historical_peak_overdue=b["peak_overdue"] if b else None,observed_clearances=b["clearances"] if b else None,
                backlog_window_start=backlog["window_start"],backlog_window_end=backlog["window_end"],
                reliability_state=reliability["state"],deadline_cutoff=pr._stamp(cutoff),matured_deadlines=reliability["matured"],
                recent=w["recent"],prior=w["prior"],change_pp=w["change_pp"],issues=issues)


def _telemetry(snapshot,now):
    if snapshot is None:return None
    try:
        r=auto.report(snapshot,now=now)
        if r["version"]!=auto.VERSION or r["execution"]!="DISABLED":return None
        # Only already sanitized metadata. No raw response, secrets, check ids,
        # provider URLs, or action affordances are copied to the briefing.
        return {**{k:r[k] for k in ("read_finished","healthchecks_read_by_utc","github_recent_success",
                 "github_metadata_verified","heartbeat_up","heartbeat_verified")},
                "github":[{k:x[k] for k in ("label","health","metadata","observed_utc","next_nominal_utc")} for x in r["github"]],
                "heartbeats":[{k:x[k] for k in ("label","health","metadata","last_ping","next_ping")} for x in r["healthchecks"]]}
    except Exception:return None


def report(snapshot,ref,*,now=None,automation_snapshot=None):
    now=i.utc(now or z.now_utc())
    e=ev.report(snapshot,ref,now=now)
    if (e["version"]!=ev.VERSION or e["policy_id"]!=ev.POLICY_ID or e["execution"]!="DISABLED" or any(e[k]!=0 for k in
            ("paper_qualified","broker_orders","database_writes","market_history_gets","llm_calls"))):
        raise ValueError("Briefing authority differs")
    if set(e["cohorts"])!=set(pr.NAMES) or set(e["sources"])!=set(pr.SOURCE_NAMES):raise ValueError("Source roster differs")
    asof=a.parse_stamp(e["as_of"]);cutoff=a.parse_stamp(snapshot["started"])-timedelta(seconds=i.CLOCK_TOLERANCE)
    if cutoff>asof:raise ValueError("Briefing clock differs")
    cohorts={};issues=[]
    for k,s in e["sources"].items():
        if s["state"]!="VERIFIED":
            issues.append(_finding("ACTION","SOURCE_UNAVAILABLE",pr.SOURCE_NAMES[k],"Existing research source unavailable; unknown is not zero.","Step 209 / 221"))
    if e["source_link"]!="VERIFIED":
        issues.append(_finding("CHECK","FAMILY_LINK_UNVERIFIED",NAMES["family"],"Existing discovery-to-family source linkage not verified.","Step 221"))
    for k,c in e["cohorts"].items():
        expected=set(pr.SCOPES[k])
        out=dict(state=c["state"],planned=c["planned"],verified=0,planned_scopes=len(expected),scopes=[],
                 counts=None,capture_states={key:0 for key in CAPTURE_STATES})
        cohorts[k]=out
        if c["state"]!="VERIFIED":
            if c["scopes"] or c["lanes"] or c["counts"] is not None:raise ValueError("Unverified cohort has apparent evidence")
            out["capture_states"]["UNAVAILABLE"]=len(expected)
            issues.append(_finding("CHECK","COHORT_UNVERIFIED",NAMES[k],"Capture and lane evidence not verified / registered for this cohort.","Step 204 / 209"))
            continue
        if {(q["asset"],q["frame"]) for q in c["scopes"]}!=expected or len(c["scopes"])!=len(expected):
            raise ValueError("Scope roster differs")
        read_at=a.parse_stamp(e["sources"][k]["read_at"])
        if read_at<a.parse_stamp(snapshot["started"]):raise ValueError("Source read order differs")
        reg=None
        if k=="expansion":
            raw=snapshot["expansion"]["raw"];reg,groups=p.validate_snapshot(raw,ref)
            if reg is None:raise ValueError("Expansion registry unavailable")
        else:
            raw=snapshot["legacy"]["sources"][k]["raw"];groups=f.groups_from(raw) if k=="arena" else v.groups(raw)
        assigned=[]
        for q in sorted(c["scopes"],key=lambda q:(q["asset"],q["frame"])):
            group=groups[q["asset"]] if k=="expansion" else groups[(q["asset"],q["frame"])] if k=="arena" else groups[q["frame"]]
            lanes=[x for x in c["lanes"] if x["frame"]==q["frame"] and (k=="family" or x["asset"]==q["asset"])]
            assigned.extend(x["lane_id"] for x in lanes)
            row=_scope(k,q,lanes,raw,reg,group,cutoff,read_at,asof)
            out["scopes"].append(row);issues.extend(row["issues"]);out["capture_states"][row["health"]]+=1
        if len(assigned)!=c["planned"] or len(set(assigned))!=len(assigned) or set(assigned)!={x["lane_id"] for x in c["lanes"]}:
            raise ValueError("Experimental roster differs")
        counts={key:sum(q["counts"][key] for q in out["scopes"]) for key in ev.COMMON}
        if any(counts[key]!=c["counts"][key] for key in ev.COMMON):raise ValueError("Existing gate totals differ")
        out.update(verified=len(assigned),counts=counts)
    scopes=[q for c in cohorts.values() for q in c["scopes"]]
    if sum(c["verified"] for c in cohorts.values())!=e["known_lanes"]:raise ValueError("Global lane coverage differs")
    states={key:sum(c["capture_states"][key] for c in cohorts.values()) for key in CAPTURE_STATES}
    planned_scopes=sum(len(s) for s in pr.SCOPES.values())
    if sum(states.values())!=planned_scopes or len(scopes)+states["UNAVAILABLE"]!=planned_scopes:
        raise ValueError("Global scope coverage differs")
    if e["known_lanes"]==e["planned_lanes"] and any(e["totals"][key]!=sum(q["counts"][key] for q in scopes) for key in ev.COMMON):
        raise ValueError("Global existing gate totals differ")
    totals=dict(verified_scopes=len(scopes),planned_scopes=planned_scopes,capture_states=states,
        due_scopes=sum(q["due"] is not None and q["due"]>0 for q in scopes),
        unknown_due_scopes=sum(q["due"] is None for q in scopes),held_scopes=sum(q["hold"] for q in scopes),
        lanes_in_due_scopes=sum(q["experimental_lanes"] for q in scopes if q["due"] is not None and q["due"]>0),
        overdue_known_scopes=sum(q["current_overdue"] is not None for q in scopes),
        overdue_observations_known=sum(q["current_overdue"] or 0 for q in scopes),
        observed_scopes=sum(q["revision"]>0 for q in scopes),
        full_chain_scopes=sum(q["provenance_basis"] in ("FULL_RECEIPTS","FULL_TAPE") for q in scopes),
        bounded_receipt_scopes=sum(q["provenance_basis"]=="BOUNDED_RECEIPTS" for q in scopes),
        timing_scopes=sum(q["timed_records"]>0 for q in scopes),
        recent_known_late_scopes=sum(q["recent"]["known_late"]>0 for q in scopes),
        recent_full_known_scopes=sum(q["recent"]["full"] and q["recent"]["exact_pct"] is not None for q in scopes),
        known_trend_scopes=sum(q["change_pp"] is not None for q in scopes))
    # Separate operational findings from research accumulation and execution.
    order={k:j for j,k in enumerate(LEVELS)}
    issues.sort(key=lambda x:(order[x["level"]],x["scope"],x["code"]))
    return {**{k:e[k] for k in ("policy_id","evidence_id","as_of","read_finished","status","source_link","verified_sources","planned_sources",
                "known_lanes","planned_lanes","totals","sources","execution","paper_qualified","broker_orders","database_writes","market_history_gets","llm_calls","authority")},
            "version":VERSION,"deadline_cutoff":pr._stamp(cutoff),"recent_window":RECENT,"cohorts":cohorts,
            "summary":totals,"findings":issues,"finding_counts":{k:sum(x["level"]==k for x in issues) for k in LEVELS},
            "automation":_telemetry(automation_snapshot,now)}
