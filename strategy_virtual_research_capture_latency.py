"""Step222: diagnostic timing of already committed research observations.

Reuse the existing Step221 / Step204 account-bound snapshot. For each exposed
receipt or input checkpoint, compare its stored commit timestamp with the
existing Step192 / Step201 nominal capture schedule and 60-minute capture grace.
No scheduler causality, run identity, trigger reliability or trade timing inferred.
No new data collection, thresholds for strategy qualification, recovery or writes.
"""
from __future__ import annotations

from collections import Counter
from datetime import timedelta
from math import ceil
from statistics import median
import strategy_virtual_research_provenance as pr

ev,z,i,a,f,v,p=pr.ev,pr.z,pr.i,pr.a,pr.f,pr.v,pr.p
VERSION="STEP222_CAPTURE_LATENCY_V1"
NAMES=pr.NAMES
WINDOWS={
    "BEFORE_NOMINAL":("Before nominal","#7aafd0"),
    "WITHIN_GRACE":("Nominal to grace","#0f9476"),
    "AT_OR_AFTER_DEADLINE":("At / after grace deadline","#c2414a"),
}
GRACE={"arena":timedelta(seconds=i.SCHEDULE_GRACE_SECONDS),
       "family":timedelta(seconds=i.SCHEDULE_GRACE_SECONDS),"expansion":z.GRACE}
# This is an operational display of the existing capture-health contract, not
# the separate workflow creation grace (90m) or heartbeat grace (120m).
LEGACY_MINUTE={"arena":23,"family":37}


def _minutes(delta):
    return round(delta.total_seconds()/60,6)


def _schedule(q,rec,grid):
    """Use the existing monitor's actual grid, not receipt sampling frequency."""
    cohort=q["cohort"];frame=q["frame"];rev=rec["revision"]
    eligible=a.parse_stamp(rec["eligible_at"])
    if cohort=="expansion":
        if grid is None or len(grid)!=p.HORIZON or rev>len(grid) or grid[rev-1].isoformat()!=rec["observation"]:
            raise ValueError("Expansion observation calendar differs")
        day=grid[rev-1]
        if eligible!=z._eligible(q["asset"],day):
            raise ValueError("Expansion eligibility differs")
        nominal=z._nominal(day)
        nxt=z._eligible(q["asset"],grid[rev]) if rev<len(grid) else None
    else:
        step,lag=a.FRAMES[frame]
        close=a.parse_stamp(rec["observation"])
        first=a.parse_stamp(q["first_open"])
        if close!=first+timedelta(seconds=step*rev) or eligible!=close+timedelta(seconds=lag):
            raise ValueError("Legacy observation calendar differs")
        nominal=close+timedelta(minutes=LEGACY_MINUTE[cohort])
        nxt=(None if cohort=="family" and rev==v.MAX_REV[frame] else eligible+timedelta(seconds=step))
    deadline=nominal+GRACE[cohort]
    if not eligible<=nominal<deadline or (nxt is not None and nxt<=eligible):
        raise ValueError("Capture timing contract differs")
    return eligible,nominal,deadline,nxt


def _row(q,rec,grid=None):
    if rec["kind"] not in ("RECEIPT","TAPE") or rec["committed_at"] is None:
        raise ValueError("No stored commit timestamp")
    eligible,nominal,deadline,nxt=_schedule(q,rec,grid)
    committed=a.parse_stamp(rec["committed_at"])
    if committed<eligible or _minutes(committed-eligible)!=rec["minutes_after_eligibility"]:
        raise ValueError("Stored commit latency differs")
    # Compare exact timezone-aware timestamps before any display rounding.
    window=("BEFORE_NOMINAL" if committed<nominal else "WITHIN_GRACE" if committed<deadline
            else "AT_OR_AFTER_DEADLINE")
    return {**{k:rec[k] for k in ("revision","observation","kind","committed_at","eligible_at","head")},
            "nominal_at":pr._stamp(nominal),"deadline_at":pr._stamp(deadline),
            "next_eligible_at":pr._stamp(nxt) if nxt else None,
            "minutes_after_eligibility":_minutes(committed-eligible),
            "minutes_from_nominal":_minutes(committed-nominal),
            "minutes_from_deadline":_minutes(committed-deadline),
            "window":window,"later_observation_eligible":committed>=nxt if nxt is not None else None}


def _summary(rows):
    n=len(rows);counts=Counter(r["window"] for r in rows)
    if set(counts)-set(WINDOWS):raise ValueError("Unexpected commit window")
    lags=sorted(r["minutes_after_eligibility"] for r in rows)
    offsets=sorted(r["minutes_from_nominal"] for r in rows)
    next_known=[r for r in rows if r["later_observation_eligible"] is not None]
    # Nearest-rank descriptive p90, no inference about future reliability.
    metrics=None if not n else {
        "minimum":lags[0],"median":round(median(lags),6),"p90":lags[ceil(.9*n)-1],"maximum":lags[-1],
        "latest":rows[-1]["minutes_after_eligibility"],"nominal_median":round(median(offsets),6),
        "latest_from_nominal":rows[-1]["minutes_from_nominal"],
    }
    return {"timed":n,"windows":{k:counts[k] for k in WINDOWS},
            "at_or_after_deadline_pct":round(100*counts["AT_OR_AFTER_DEADLINE"]/n,4) if n else None,
            "later_eligible":sum(r["later_observation_eligible"] is True for r in next_known),
            "next_testable":len(next_known),"metrics":metrics}


def _scope(q,grid):
    chain=[r for r in q["records"] if r["kind"] in ("RECEIPT","TAPE")]
    if len(chain)!=q["chain_count"] or len(chain)+q["sample_count"]+q["counts"]["NOT_EXPOSED"]!=q["revision"]:
        raise ValueError("Capture timing coverage differs")
    rows=[_row(q,r,grid) for r in chain];summary=_summary(rows)
    if q["timing"] is not None:
        for k in ("minimum","median","maximum","latest"):
            if summary["metrics"][k]!=q["timing"][k]:raise ValueError("Capture timing reconciliation differs")
    elif summary["metrics"] is not None:raise ValueError("Unexpected timed history")
    return {**{k:q[k] for k in ("cohort","asset","frame","revision","health","due","basis","chain_first_revision",
                     "chain_last_revision","sample_count","last_commit","checkpoint_identity","hold","experimental_lanes",
                     "control_lanes")},
            "not_exposed":q["counts"]["NOT_EXPOSED"],"not_timed":q["revision"]-len(rows),
            "grace_minutes":int(GRACE[q["cohort"]].total_seconds()/60),"summary":summary,"records":rows}


def report(snapshot,ref,*,now=None):
    source=pr.report(snapshot,ref,now=now)
    if source["version"]!=pr.VERSION or source["execution"]!="DISABLED" or any(source[k]!=0 for k in
            ("paper_qualified","broker_orders","database_writes","market_history_gets","llm_calls")):
        raise ValueError("Capture timing authority differs")
    grids={}
    if source["cohorts"]["expansion"]["state"]=="VERIFIED":
        reg,groups=p.validate_snapshot(snapshot["expansion"]["raw"],ref)
        if reg is None:raise ValueError("Expansion registry unavailable")
        grids={asset:g.get("obs_days") for asset,g in groups.items()}
    cohorts={}
    for name,c in source["cohorts"].items():
        rows=[_scope(q,grids.get(q["asset"])) for q in c["scopes"]]
        cohorts[name]={"state":c["state"],"planned_scopes":c["planned_scopes"],"verified_lanes":c["verified_lanes"],"scopes":rows}
    scopes=[q for c in cohorts.values() for q in c["scopes"]]
    timed=[q for q in scopes if q["summary"]["timed"]]
    counts={k:sum(q["summary"]["windows"][k] for q in timed) for k in WINDOWS}
    total_timed=sum(q["summary"]["timed"] for q in timed)
    if (len(scopes)!=source["verified_scopes"] or len(timed)!=source["observed_scopes"] or
        sum(counts.values())!=total_timed or total_timed!=source["coverage"]["RECEIPT"]+source["coverage"]["TAPE"] or
        sum(q["revision"] for q in scopes)!=source["known_committed_observations"]):
        raise ValueError("Aggregate timing coverage differs")
    r={k:source[k] for k in ("policy_id","evidence_id","as_of","read_finished","read_started","status","source_link",
        "verified_sources","planned_sources","known_lanes","planned_lanes","controls_verified","verified_scopes","planned_scopes",
        "sources","execution","paper_qualified","broker_orders","database_writes","market_history_gets","llm_calls","authority")}
    r.update(version=VERSION,cohorts=cohorts,summary={
        "timed_scopes":len(timed),"known_committed":source["known_committed_observations"],"timed_records":total_timed,
        "not_timed":source["known_committed_observations"]-total_timed,"windows":counts,
        "scopes_with_late_commits":sum(q["summary"]["windows"]["AT_OR_AFTER_DEADLINE"]>0 for q in timed),
        "later_eligible":sum(q["summary"]["later_eligible"] for q in timed),
        "next_testable":sum(q["summary"]["next_testable"] for q in timed),
        "due_scopes":sum(q["due"] is not None and q["due"]>0 for q in scopes),
        "unknown_due_scopes":sum(q["due"] is None for q in scopes),
        "delayed_scopes":sum(q["health"]=="DELAYED" for q in scopes),
        "held_scopes":sum(bool(q["hold"]) for q in scopes),
    })
    return r
