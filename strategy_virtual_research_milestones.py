"""Step226: read-only registered observation calendar and milestone runway.

Reuse Step204 exact criteria and Step223 verified observation grids, including
frozen exchange sessions. Future nominal capture slots are calendar expectations,
not scheduled-run predictions or recovery dispatches. Duration eligibility is
not evidence readiness, a performance forecast, or execution qualification.
"""
from __future__ import annotations

from collections import Counter
from datetime import timedelta
import strategy_virtual_research_capture_backlog as back

lat,pr,ev,z,i,a,f,v,p=back.lat,back.pr,back.ev,back.z,back.i,back.a,back.f,back.v,back.p
VERSION="STEP226_RESEARCH_MILESTONES_V1"
NAMES=ev.NAMES
HORIZONS=(7,14,30)
MAX_DAYS=max(HORIZONS)
MILESTONE_STATES={
    "COMMITTED":"Committed requirement met",
    "ELIGIBLE_PENDING":"Calendar eligible · commits still required",
    "FUTURE_ELIGIBILITY":"Future calendar eligibility",
    "CALENDAR_UNAVAILABLE":"Calendar unavailable",
}
NEXT_STATES={
    "AWAITING_ELIGIBILITY":"Awaiting completed observation eligibility",
    "BEFORE_NOMINAL":"Eligible · before nominal capture",
    "IN_GRACE":"Eligible · capture grace open",
    "OVERDUE":"Eligible · capture grace elapsed",
    "TRIAL_COMPLETE":"Registered trial complete",
    "CALENDAR_UNAVAILABLE":"Calendar unavailable",
}


def _stamp(t):return pr._stamp(t) if t is not None else None


def _slot(grid,rev,grace):
    if rev<1 or (grid.cap is not None and rev>grid.cap):return None
    eligible=grid.at("eligible",rev);deadline=grid.at("deadline",rev);nominal=deadline-grace
    if not eligible<=nominal<deadline:raise ValueError("Nominal capture contract differs")
    return dict(revision=rev,eligible_at=_stamp(eligible),nominal_at=_stamp(nominal),deadline_at=_stamp(deadline))


def _milestone(q,grid,kind,required,recorded_date,remaining,asof):
    if type(required) is not int or required<1 or remaining!=max(0,required-q["revision"]):
        raise ValueError("Existing milestone requirement differs")
    dt=grid.at("eligible",required) if grid is not None else None
    recorded=a.parse_stamp(recorded_date) if recorded_date else None
    if dt!=recorded:raise ValueError("Registered milestone calendar differs")
    completed=min(required,q["revision"])
    state=("COMMITTED" if completed==required else "CALENDAR_UNAVAILABLE" if dt is None else
           "ELIGIBLE_PENDING" if dt<=asof else "FUTURE_ELIGIBILITY")
    return dict(kind=kind,required=required,committed=completed,remaining=remaining,
                completion_pct=round(100*completed/required,4),eligible_at=_stamp(dt),state=state,
                calendar_days_until=round((dt-asof).total_seconds()/86400,6) if dt is not None and dt>asof else None)


def _calendar(q,grid,cohort,asof):
    n=q["revision"];grace=lat.GRACE[cohort]
    if type(n) is not int or n<0:raise ValueError("Capture cursor differs")
    duration=_milestone(q,grid,"DURATION",q["duration_bars_required"],q["minimum_duration_eligible_utc"],q["duration_bars_remaining"],asof)
    horizon=None
    if q["horizon_bars"] is not None:
        horizon=_milestone(q,grid,"FINAL_HORIZON",q["horizon_bars"],q["horizon_eligible_utc"],q["horizon_bars_remaining"],asof)
        if q["horizon_complete"]!=(horizon["state"]=="COMMITTED"):raise ValueError("Registered final horizon differs")
    elif any(q[k] is not None for k in ("horizon_eligible_utc","horizon_bars_remaining")) or q["horizon_complete"]:
        raise ValueError("Unexpected final horizon")
    summary=dict(calendar_known=grid is not None,next_state="CALENDAR_UNAVAILABLE",oldest_uncommitted=None,
                 next_future_eligibility=None,next_future_nominal=None,pending=None,overdue=None,
                 future_slots=[],duration=duration,horizon=horizon)
    if grid is None:
        if n!=0:raise ValueError("Observed scope has no registered calendar")
        return summary
    if grid.cap!=q["horizon_bars"] or (grid.cap is not None and n>grid.cap):
        raise ValueError("Calendar horizon differs")
    eligible_count=grid.count("eligible",asof)
    if eligible_count<n or q["due"]!=eligible_count-n:raise ValueError("Calendar differs from verified due cursor")
    overdue=max(0,grid.count("deadline",asof)-n)
    if overdue>q["due"]:raise ValueError("Overdue count exceeds due")
    summary.update(pending=q["due"],overdue=overdue)
    if grid.cap is not None and n==grid.cap:
        summary["next_state"]="TRIAL_COMPLETE";return summary
    first=_slot(grid,n+1,grace)
    eligible=a.parse_stamp(first["eligible_at"]);nominal=a.parse_stamp(first["nominal_at"]);deadline=a.parse_stamp(first["deadline_at"])
    state=("AWAITING_ELIGIBILITY" if asof<eligible else "BEFORE_NOMINAL" if asof<nominal else
           "IN_GRACE" if asof<deadline else "OVERDUE")
    summary.update(next_state=state,oldest_uncommitted=first)
    # Strictly future eligibility / nominal times, excluding already committed
    # observations even when a valid early commit precedes its nominal time.
    next_eligible=max(n+1,eligible_count+1)
    next_nominal=max(n+1,grid.count("deadline",asof+grace)+1)
    summary["next_future_eligibility"]=_slot(grid,next_eligible,grace)
    summary["next_future_nominal"]=_slot(grid,next_nominal,grace)
    end=asof+timedelta(days=MAX_DAYS)
    last=grid.count("deadline",end+grace)
    if last-next_nominal+1>MAX_DAYS*6+1:raise ValueError("Calendar planning window exceeds bounds")
    events=[]
    for rev in range(next_nominal,last+1):
        event=_slot(grid,rev,grace)
        if event is None or not asof<a.parse_stamp(event["nominal_at"])<=end:
            raise ValueError("Unexpected future nominal slot")
        events.append(event)
    summary["future_slots"]=events
    return summary


def report(snapshot,ref,*,now=None):
    e=ev.report(snapshot,ref,now=now)
    if (e["version"]!=ev.VERSION or e["policy_id"]!=ev.POLICY_ID or e["execution"]!="DISABLED" or any(e[k]!=0 for k in
            ("paper_qualified","broker_orders","database_writes","market_history_gets","llm_calls"))):
        raise ValueError("Milestone authority differs")
    if set(e["cohorts"])!=set(pr.SCOPES):raise ValueError("Research cohort roster differs")
    asof=a.parse_stamp(e["as_of"])
    cohorts={}
    for cohort,c in e["cohorts"].items():
        expected=set(pr.SCOPES[cohort])
        out=dict(state=c["state"],planned=c["planned"],verified=0,planned_scopes=len(expected),counts=None,scopes=[])
        cohorts[cohort]=out
        if c["state"]!="VERIFIED":
            if c["scopes"] or c["lanes"] or c["counts"] is not None:raise ValueError("Unverified cohort has apparent evidence")
            continue
        if {(q["asset"],q["frame"]) for q in c["scopes"]}!=expected or len(c["scopes"])!=len(expected):
            raise ValueError("Research scope roster differs")
        reg=None
        if cohort=="expansion":
            raw=snapshot["expansion"]["raw"];reg,groups=p.validate_snapshot(raw,ref)
            if reg is None:raise ValueError("Expansion registry unavailable")
        else:
            raw=snapshot["legacy"]["sources"][cohort]["raw"];groups=f.groups_from(raw) if cohort=="arena" else v.groups(raw)
        assigned=[]
        for q in sorted(c["scopes"],key=lambda q:(q["asset"],q["frame"])):
            group=groups[q["asset"]] if cohort=="expansion" else groups[(q["asset"],q["frame"])] if cohort=="arena" else groups[q["frame"]]
            source={**q,"cohort":cohort};grid=back._grid(source,group,reg)
            lanes=[x for x in c["lanes"] if x["frame"]==q["frame"] and (cohort=="family" or x["asset"]==q["asset"])]
            if len(lanes)!=pr.SCOPE_COUNTS[cohort][0] or any(x["checkpoint_identity"]!=q["checkpoint_identity"] or x["paper_qualified"] is not False for x in lanes):
                raise ValueError("Research scope lane linkage differs")
            assigned.extend(x["lane_id"] for x in lanes)
            cal=_calendar(source,grid,cohort,asof)
            counts=dict(duration_met=sum(x["gates"]["duration"]=="PASS" for x in lanes),
                        trades_met=sum(x["gates"]["trades"]=="PASS" for x in lanes),
                        evidence_ready=sum(x["evidence_ready"] for x in lanes),screen_met=sum(x["screen_met"] for x in lanes),
                        review_ready=sum(x["review_ready"] for x in lanes),risk_flagged=sum(x["risk_flag"] for x in lanes))
            if counts["duration_met"]!=(len(lanes) if cal["duration"]["state"]=="COMMITTED" else 0):
                raise ValueError("Existing duration gate differs")
            # Expose only already recorded trade counts and review outcomes;
            # do not extrapolate a time at which sufficient trades may occur.
            trades=[{k:x[k] for k in ("lane_id","asset","frame","strategy","policy","closed_trades","trades_remaining","stage","evidence_ready","review_ready","risk_flag")} for x in lanes]
            out["scopes"].append({**{k:q[k] for k in ("asset","frame","revision","due","health","observation_unit","last_commit","checkpoint_identity")},
                "cohort":cohort,"hold":bool(q["quality_hold"]),"experimental_lanes":len(lanes),"control_lanes":pr.SCOPE_COUNTS[cohort][1],
                "counts":counts,"trades":trades,**cal})
        if len(assigned)!=c["planned"] or len(set(assigned))!=len(assigned) or set(assigned)!={x["lane_id"] for x in c["lanes"]}:
            raise ValueError("Research experimental roster differs")
        counts={k:sum(q["counts"][k] for q in out["scopes"]) for k in ("duration_met","trades_met","evidence_ready","screen_met","review_ready","risk_flagged")}
        if any(counts[k]!=c["counts"][k] for k in counts):raise ValueError("Research evidence totals differ")
        out.update(verified=len(assigned),counts=counts)
    scopes=[q for c in cohorts.values() for q in c["scopes"]]
    if sum(c["verified"] for c in cohorts.values())!=e["known_lanes"]:raise ValueError("Global research lane coverage differs")
    plan=sum(len(x) for x in pr.SCOPES.values())
    events=sorted(({**x,"cohort":q["cohort"],"asset":q["asset"],"frame":q["frame"],"hold":q["hold"]} for q in scopes for x in q["future_slots"]),
                  key=lambda x:(x["nominal_at"],x["cohort"],x["asset"],x["frame"],x["revision"]))
    if len({(x["cohort"],x["asset"],x["frame"],x["revision"]) for x in events})!=len(events):
        raise ValueError("Duplicate nominal observation slots")
    state=Counter(q["duration"]["state"] for q in scopes)
    horizon=Counter(q["horizon"]["state"] for q in scopes if q["horizon"] is not None)
    return {**{k:e[k] for k in ("policy_id","evidence_id","as_of","read_finished","status","source_link","verified_sources","planned_sources",
                "known_lanes","planned_lanes","totals","sources","execution","paper_qualified","broker_orders","database_writes","market_history_gets","llm_calls","authority")},
            "version":VERSION,"cohorts":cohorts,"future_slots":events,"window_end":_stamp(asof+timedelta(days=MAX_DAYS)),
            "summary":dict(verified_scopes=len(scopes),planned_scopes=plan,calendar_known=sum(q["calendar_known"] for q in scopes),
                calendar_unavailable=sum(not q["calendar_known"] for q in scopes),
                due_scopes=sum(q["due"] is not None and q["due"]>0 for q in scopes),held_scopes=sum(q["hold"] for q in scopes),
                due_unknown_scopes=sum(q["due"] is None for q in scopes),
                next_state_counts={k:sum(q["next_state"]==k for q in scopes) for k in NEXT_STATES},
                duration_states={k:state[k] for k in MILESTONE_STATES},horizon_states={k:horizon[k] for k in MILESTONE_STATES},
                next_future_nominal=min((x["nominal_at"] for q in scopes for x in [q["next_future_nominal"]] if x),default=None))}
