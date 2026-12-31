"""Step229: descriptive, joint evidence-accumulation progress.

Uses the Step228 account-bound worklist, i.e. exact Step204 gate outcomes and
Step205 register linkage from one validated cache. Existing frozen observation,
trade and final-horizon requirements stay separate. No linear combined score,
strategy ranking, projected trade rate, eligibility changes, I/O or writes.
"""
from __future__ import annotations

from collections import Counter
import strategy_virtual_research_review_worklist as work

ev,z,i,a=work.ev,work.z,work.i,work.a
VERSION="STEP229_RESEARCH_PROGRESS_V1"
NAMES=ev.NAMES
JOINT={
    "NEITHER":("Neither accumulation gate met","#94a3b8"),
    "DURATION_ONLY":("Duration only","#2563eb"),
    "TRADES_ONLY":("Closed trades only","#d97706"),
    "BOTH_MET":("Both accumulation gates met","#0f9476"),
    "UNVERIFIED":("Unavailable / uninitialized","#64748b"),
}
BRIDGE={
    "EVIDENCE_NOT_READY":("Other evidence prerequisite pending","#d97706"),
    "SCREEN_NOT_MET":("Existing screen not met","#c2414a"),
    "INTERIM":("Interim screen met; final horizon pending","#167d8d"),
    "REVIEW_READY":("Human research review ready","#0f9476"),
}
HORIZON={"NOT_APPLICABLE":"No fixed final horizon","PENDING":"Final horizon pending",
         "COMPLETE":"Final horizon complete","UNVERIFIED":"Final horizon unverified"}
ACCUMULATION=("duration","trades","horizon")


def _requirements(cohort,frame):
    if cohort=="expansion":
        if frame!="Daily":raise ValueError("Expansion timeframe differs")
        n=ev.p.HORIZON
        trades=ev.POLICY["expansion_min_closed"]
        horizon=n
    elif cohort in ev.legacy.MIN_DAYS:
        step,_=a.FRAMES[frame]
        seconds=ev.legacy.MIN_DAYS[cohort]*86400
        if seconds%step:raise ValueError("Duration grid differs")
        n=seconds//step
        trades=ev.legacy.MIN_TRADES[cohort]
        horizon=ev.i.v.MAX_REV[frame] if cohort=="family" else None
    else:raise ValueError("Research cohort differs")
    if any(type(k) is not int or k<=0 for k in (n,trades)) or (horizon is not None and (type(horizon) is not int or horizon<n)):
        raise ValueError("Existing requirements differ")
    return n,trades,horizon


def _progress(actual,required,remaining):
    if (type(actual) is not int or actual<0 or type(required) is not int or required<=0 or
        type(remaining) is not int or remaining!=max(0,required-actual)):
        raise ValueError("Recorded requirement progress differs")
    return dict(required=required,actual=actual,credited=min(actual,required),
                remaining=remaining,pct=round(100*min(actual,required)/required,4),met=remaining==0)


def _unknown(required):
    return dict(required=required,actual=None,credited=None,remaining=None,pct=None,met=None)


def _lane(x,q):
    cohort=x["cohort"];duration,trades,horizon=_requirements(cohort,x["frame"])
    if x["verified"]!=q["verified"] or (x["cohort"],x["scope_asset"],x["frame"])!=(q["cohort"],q["asset"],q["frame"]):
        raise ValueError("Scope evidence differs")
    base={k:x[k] for k in ("cohort","lane_id","asset","frame","strategy","policy","scope_asset","verified","category","capture","review_to_document")}
    if not x["verified"]:
        return dict(**base,joint="UNVERIFIED",bridge=None,duration=_unknown(duration),trades=_unknown(trades),
                    horizon=_unknown(horizon) if horizon is not None else None,
                    horizon_state="UNVERIFIED" if horizon is not None else "NOT_APPLICABLE",
                    stage=None,evidence_ready=None,screen_met=None,review_ready=None,
                    lifecycle_state=None,risk_flag=None,record_count=None,record_limit=None,
                    minimum_duration_eligible_utc=None,horizon_eligible_utc=None,registered_state=x["cohort_state"])
    if x["capture"]!=q["health"] or x["revision"]!=q["revision"] or x["due"]!=q["due"] or x["hold"]!=q["hold"]:
        raise ValueError("Capture scope linkage differs")
    if horizon is not None and x["revision"]>horizon:raise ValueError("Revision exceeds frozen trial horizon")
    d=_progress(x["revision"],duration,x["duration_bars_remaining"])
    t=_progress(x["closed_trades"],trades,x["trades_remaining"])
    h=_progress(x["revision"],horizon,x["horizon_bars_remaining"]) if horizon is not None else None
    if h is None and (x["horizon_bars_remaining"] is not None or x["horizon_eligible_utc"] is not None):
        raise ValueError("Open-ended trial has final horizon metadata")
    # Exact Step204 gates, not rounded completion percentages.
    for name,entry in (("duration",d),("trades",t)):
        if x["gates"][name]!=("PASS" if entry["met"] else "NOT_MET"):
            raise ValueError("Exact accumulation gate differs")
    joint="BOTH_MET" if d["met"] and t["met"] else "DURATION_ONLY" if d["met"] else "TRADES_ONLY" if t["met"] else "NEITHER"
    both=joint=="BOTH_MET"
    if (x["evidence_ready"] and not both or x["screen_met"] and not x["evidence_ready"] or
        x["review_ready"] and (not x["screen_met"] or h is not None and not h["met"]) or
        x["review_to_document"] is True and not x["review_ready"]):
        raise ValueError("Existing readiness differs")
    if x["stage"]=="INTERIM_SCREEN_MET" and not (cohort=="family" and h is not None and not h["met"] and x["screen_met"] and not x["review_ready"]):
        raise ValueError("Existing interim horizon differs")
    if x["screen_met"] and not x["review_ready"] and x["stage"]!="INTERIM_SCREEN_MET":
        raise ValueError("Unexpected screen / final readiness state")
    bridge=(("REVIEW_READY" if x["review_ready"] else "INTERIM" if x["screen_met"]
             else "SCREEN_NOT_MET" if x["evidence_ready"] else "EVIDENCE_NOT_READY") if both else None)
    return dict(**base,joint=joint,bridge=bridge,duration=d,trades=t,horizon=h,
                horizon_state="NOT_APPLICABLE" if h is None else "COMPLETE" if h["met"] else "PENDING",
                **{k:x[k] for k in ("stage","evidence_ready","screen_met","review_ready","lifecycle_state","risk_flag","record_count","record_limit",
                                    "minimum_duration_eligible_utc","horizon_eligible_utc","checkpoint_identity","gates","due","hold","observed_units","observation_unit")},
                registered_state="VERIFIED")


def _summary(rows,queue_known):
    known=[x for x in rows if x["verified"]]
    states=Counter(x["joint"] for x in rows)
    bridge=Counter(x["bridge"] for x in known if x["bridge"] is not None)
    horizon=Counter(x["horizon_state"] for x in rows)
    if sum(states.values())!=len(rows) or sum(bridge.values())!=states["BOTH_MET"] or sum(horizon.values())!=len(rows):
        raise ValueError("Progress partition differs")
    # Totals above are counts of lanes, not unique market observations/trades.
    return dict(planned=len(rows),verified=len(known),joint={k:states[k] for k in JOINT},
                both_bridge={k:bridge[k] for k in BRIDGE},horizon={k:horizon[k] for k in HORIZON},
                duration_met=sum(x["duration"]["met"] for x in known),
                trades_met=sum(x["trades"]["met"] for x in known),
                evidence_ready=sum(x["evidence_ready"] for x in known),
                screen_met=sum(x["screen_met"] for x in known),
                review_ready=sum(x["review_ready"] for x in known),
                reviews_pending=sum(x["review_to_document"] is True for x in known) if queue_known else None,
                review_recorded=sum(x["lifecycle_state"]=="RECORDED_CURRENT" for x in known),
                risk_flagged=sum(x["risk_flag"] for x in known),
                trades_remaining_distribution={str(k):sum(x["trades"]["remaining"]==k for x in known)
                    for k in range(max((x["trades"]["required"] for x in rows),default=0)+1)})


def report(saved,ref,*,now=None):
    r=work.report(saved,ref,now=now)
    if (r["version"]!=work.VERSION or r["policy_id"]!=ev.POLICY_ID or r["lifecycle_policy_id"]!=work.life.POLICY_ID or
        r["execution"]!="DISABLED" or any(r[k]!=0 for k in ("paper_qualified","broker_orders","database_writes","market_history_gets","llm_calls"))):
        raise ValueError("Progress research authority differs")
    queue_known=r["actionable_reviews"] is not None
    scopekey=lambda q:(q["cohort"],q["asset"],q["frame"])
    lanekey=lambda x:(x["cohort"],x["scope_asset"],x["frame"])
    lookup={scopekey(q):q for q in r["scopes"]}
    if len(lookup)!=r["planned_scopes"] or len(lookup)!=17:raise ValueError("Capture scope roster differs")
    lanes=[_lane(x,lookup[lanekey(x)]) for x in r["lanes"]]
    if len(lanes)!=r["planned_lanes"] or len({(x["cohort"],x["lane_id"]) for x in lanes})!=len(lanes):
        raise ValueError("Experimental roster differs")
    scopes=[]
    for key,q in lookup.items():
        members=[x for x in lanes if lanekey(x)==key]
        if len(members)!=q["affected_lanes"] or not members:raise ValueError("Shared scope partition differs")
        first=members[0]
        if any(x["duration"]!=first["duration"] or x["horizon"]!=first["horizon"] or
               x["minimum_duration_eligible_utc"]!=first["minimum_duration_eligible_utc"] or
               x["horizon_eligible_utc"]!=first["horizon_eligible_utc"] for x in members):
            raise ValueError("Shared scope milestones differ")
        scopes.append({**q,"duration":first["duration"],"horizon":first["horizon"],"horizon_state":first["horizon_state"],
                       "minimum_duration_eligible_utc":first["minimum_duration_eligible_utc"],"horizon_eligible_utc":first["horizon_eligible_utc"],
                       "summary":_summary(members,queue_known)})
    summary=_summary(lanes,queue_known)
    if (summary["verified"]!=r["known_lanes"] or summary["reviews_pending"]!=r["actionable_reviews"] or
        (r["evidence_review_ready"] is not None and summary["review_ready"]!=r["evidence_review_ready"]) or
        sum(q["summary"]["planned"] for q in scopes)!=r["planned_lanes"] or
        sum(q["verified"] for q in scopes)!=r["verified_scopes"]):
        raise ValueError("Existing research totals differ")
    cohorts={}
    for k,c in r["cohorts"].items():
        stats=_summary([x for x in lanes if x["cohort"]==k],queue_known)
        if (stats["verified"],stats["planned"])!=(c["verified"],c["planned"]):raise ValueError("Cohort coverage differs")
        cohorts[k]={"state":c["state"],**stats}
    def _scope_count(field,state):
        return sum(q[field] is not None and q[field]["met"] is state for q in scopes)
    scope_totals=dict(duration_met=_scope_count("duration",True),duration_pending=_scope_count("duration",False),
                      duration_unknown=_scope_count("duration",None),horizon_met=_scope_count("horizon",True),
                      horizon_pending=_scope_count("horizon",False),horizon_unknown=_scope_count("horizon",None),
                      horizon_not_applicable=sum(q["horizon"] is None for q in scopes))
    if (sum(scope_totals[k] for k in ("duration_met","duration_pending","duration_unknown"))!=len(scopes) or
        sum(v for k,v in scope_totals.items() if k.startswith("horizon_"))!=len(scopes)):
        raise ValueError("Scope requirement partition differs")
    return {**{k:r[k] for k in ("policy_id","lifecycle_policy_id","evidence_id","as_of","evidence_read_finished","read_finished","status",
                             "known_lanes","planned_lanes","verified_scopes","planned_scopes","verified_sources","planned_sources","sources",
                             "review_ledger","ledger_states","actionable_reviews","evidence_review_ready","execution","paper_qualified",
                             "broker_orders","database_writes","market_history_gets","llm_calls")},
            "version":VERSION,"summary":summary,"scope_totals":scope_totals,"cohorts":cohorts,"scopes":scopes,"lanes":lanes}
