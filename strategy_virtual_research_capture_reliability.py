"""Step224: deadline-window capture reliability evidence.

A fixed conservative cutoff at the start of the verified read minus the existing
clock tolerance avoids treating deadlines that passed during/after the read as
missed. Count matured registered observations, not only successful commits.
A stored commit at the deadline is late (Step222's existing convention).
Older committed revisions without timestamps stay unknown. No schedule changes,
workflow attribution, reliability forecasts, new gates or execution authority.
"""
from __future__ import annotations

from collections import Counter
from datetime import timedelta
from statistics import median
import strategy_virtual_research_capture_backlog as back

lat,pr,z,i,a,f,v,p=back.lat,back.pr,back.z,back.i,back.a,back.f,back.v,back.p
VERSION="STEP224_CAPTURE_RELIABILITY_V1"
NAMES=back.NAMES
WINDOWS=(5,10,20)
MAX_RECORDS=60
OUTCOMES={
    "BEFORE_DEADLINE":("Committed before deadline","#0f9476"),
    "LATE_COMMITTED":("Committed at / after deadline","#d97706"),
    "UNCOMMITTED":("Uncommitted in retrieved snapshot","#c2414a"),
    "UNKNOWN_TIMING":("Committed, timestamp unavailable","#94a3b8"),
}
STATES={
    "AVAILABLE":"Matured deadline evidence",
    "NO_MATURED":"No matured deadline",
    "CALENDAR_UNAVAILABLE":"Calendar unavailable",
    "CLOCK_UNVERIFIED":"Stored commit clock unverified",
    "TIMESTAMP_REGRESSION":"Stored timestamp order unverified",
}


def _stats(rows,required):
    n=len(rows);counts=Counter(x["outcome"] for x in rows)
    if set(counts)-set(OUTCOMES):raise ValueError("Unknown capture deadline outcome")
    good=counts["BEFORE_DEADLINE"];unknown=counts["UNKNOWN_TIMING"]
    late=counts["LATE_COMMITTED"]+counts["UNCOMMITTED"]
    if good+unknown+late!=n:raise ValueError("Deadline window partition differs")
    certain=n-unknown
    timings=[x["minutes_after_eligibility"] for x in rows if x["minutes_after_eligibility"] is not None]
    return dict(required=required,count=n,full=n==required,known=certain,counts={k:counts[k] for k in OUTCOMES},
                known_late=late,lower_pct=round(100*good/n,4) if n else None,
                upper_pct=round(100*(good+unknown)/n,4) if n else None,
                exact_pct=round(100*good/n,4) if n and not unknown else None,
                timed=len(timings),median_commit_min=round(median(timings),6) if timings else None,
                first_revision=rows[0]["revision"] if n else None,last_revision=rows[-1]["revision"] if n else None,
                first_deadline=rows[0]["deadline_at"] if n else None,last_deadline=rows[-1]["deadline_at"] if n else None)


def _windows(rows):
    out={}
    for size in WINDOWS:
        recent=_stats(rows[-size:],size)
        prior=_stats(rows[max(0,len(rows)-2*size):max(0,len(rows)-size)],size)
        change=None
        if recent["full"] and prior["full"] and recent["exact_pct"] is not None and prior["exact_pct"] is not None:
            # Fixed, nonoverlapping windows of identical count within one scope.
            change=round(100*(recent["counts"]["BEFORE_DEADLINE"]-prior["counts"]["BEFORE_DEADLINE"])/size,4)
        rolling=[]
        for end in range(size,len(rows)+1):
            s=_stats(rows[end-size:end],size)
            rolling.append(dict(end_revision=s["last_revision"],end_deadline=s["last_deadline"],
                                lower_pct=s["lower_pct"],upper_pct=s["upper_pct"],exact_pct=s["exact_pct"],
                                known=s["known"],known_late=s["known_late"],median_commit_min=s["median_commit_min"]))
        out[str(size)]=dict(recent=recent,prior=prior,change_pp=change,rolling=rolling)
    return out


def _scope(q,grid,cutoff,read_at,display):
    n=q["revision"];records=q["records"]
    base={k:q[k] for k in ("cohort","asset","frame","revision","health","due","basis","checkpoint_identity","hold","not_timed")}
    base.update(source_read_at=pr._stamp(read_at),deadline_cutoff=pr._stamp(cutoff),
                state="CALENDAR_UNAVAILABLE",matured=None,older_not_displayed=None,rows=[],
                windows=_windows([]),retained_timing=q["summary"]["timed"])
    if grid is None:return base
    if [x["revision"] for x in records]!=list(range(n-len(records)+1,n+1)) or len(records)!=q["summary"]["timed"]:
        raise ValueError("Capture timing revisions differ")
    if n and not records:raise ValueError("Committed cursor without timed records")
    commits=[a.parse_stamp(x["committed_at"]) for x in records]
    if any(t>display or t>read_at+timedelta(seconds=i.CLOCK_TOLERANCE) for t in commits):
        base["state"]="CLOCK_UNVERIFIED";return base
    if any(x>y for x,y in zip(commits,commits[1:])):
        base["state"]="TIMESTAMP_REGRESSION";return base
    for rec,commit in zip(records,commits):
        rev=rec["revision"]
        if (a.parse_stamp(rec["eligible_at"])!=grid.at("eligible",rev) or
            a.parse_stamp(rec["deadline_at"])!=grid.at("deadline",rev) or
            commit<grid.at("eligible",rev)):
            raise ValueError("Deadline calendar differs from stored timing")
    matured=grid.count("deadline",cutoff)
    by={x["revision"]:x for x in records}
    rows=[]
    for rev in range(max(1,matured-MAX_RECORDS+1),matured+1):
        el=grid.at("eligible",rev);deadline=grid.at("deadline",rev);rec=by.get(rev)
        if rev>n:
            outcome="UNCOMMITTED"
        elif rec is None:
            outcome="UNKNOWN_TIMING"
        else:
            outcome="BEFORE_DEADLINE" if a.parse_stamp(rec["committed_at"])<deadline else "LATE_COMMITTED"
            if (outcome=="LATE_COMMITTED")!=(rec["window"]=="AT_OR_AFTER_DEADLINE"):
                raise ValueError("Deadline classification differs from Step222")
        rows.append(dict(revision=rev,eligible_at=pr._stamp(el),deadline_at=pr._stamp(deadline),
                         outcome=outcome,committed_at=rec["committed_at"] if rec else None,
                         minutes_after_eligibility=rec["minutes_after_eligibility"] if rec else None,
                         minutes_from_deadline=rec["minutes_from_deadline"] if rec else None,
                         provenance=rec["kind"] if rec else None))
    if len(rows)!=min(matured,MAX_RECORDS):
        raise ValueError("Deadline roster differs")
    base.update(state="AVAILABLE" if matured else "NO_MATURED",matured=matured,
                older_not_displayed=max(0,matured-MAX_RECORDS),rows=rows,windows=_windows(rows))
    return base


def report(snapshot,ref,*,now=None):
    source=lat.report(snapshot,ref,now=now)
    if source["version"]!=lat.VERSION or source["execution"]!="DISABLED" or any(source[k]!=0 for k in
        ("paper_qualified","broker_orders","database_writes","market_history_gets","llm_calls")):
        raise ValueError("Capture deadline authority differs")
    display=a.parse_stamp(source["as_of"])
    started=a.parse_stamp(source["read_started"])
    cutoff=started-timedelta(seconds=i.CLOCK_TOLERANCE)
    if cutoff>display:raise ValueError("Read clock differs")
    cohorts={}
    for name,c in source["cohorts"].items():
        scopes=[]
        if c["state"]=="VERIFIED":
            read_at=a.parse_stamp(source["sources"][name]["read_at"])
            if read_at<started:raise ValueError("Source read order differs")
            reg=None
            if name=="expansion":
                reg,groups=p.validate_snapshot(snapshot["expansion"]["raw"],ref)
                if reg is None:raise ValueError("Expansion registry unavailable")
            else:
                raw=snapshot["legacy"]["sources"][name]["raw"]
                groups=f.groups_from(raw) if name=="arena" else v.groups(raw)
            for q in c["scopes"]:
                g=groups[(q["asset"],q["frame"])] if name=="arena" else groups[q["frame"]] if name=="family" else groups[q["asset"]]
                scopes.append(_scope(q,back._grid(q,g,reg),cutoff,read_at,display))
        cohorts[name]={"state":c["state"],"planned_scopes":c["planned_scopes"],"verified_lanes":c["verified_lanes"],"scopes":scopes}
    scopes=[q for c in cohorts.values() for q in c["scopes"]]
    states=Counter(q["state"] for q in scopes)
    if len(scopes)!=source["verified_scopes"] or sum(q["retained_timing"] for q in scopes)!=source["summary"]["timed_records"]:
        raise ValueError("Capture deadline coverage differs")
    r={k:source[k] for k in ("policy_id","evidence_id","as_of","read_finished","read_started","status","source_link",
        "verified_sources","planned_sources","known_lanes","planned_lanes","controls_verified","verified_scopes","planned_scopes",
        "sources","execution","paper_qualified","broker_orders","database_writes","market_history_gets","llm_calls","authority")}
    r.update(version=VERSION,deadline_cutoff=pr._stamp(cutoff),clock_guard_seconds=i.CLOCK_TOLERANCE,
             max_records_per_scope=MAX_RECORDS,cohorts=cohorts,summary=dict(
        state_counts={k:states[k] for k in STATES},
        scopes_with_matured=states["AVAILABLE"],
        scopes_with_known_calendar=states["AVAILABLE"]+states["NO_MATURED"],
        due_scopes=source["summary"]["due_scopes"],unknown_due_scopes=source["summary"]["unknown_due_scopes"],
        delayed_scopes=source["summary"]["delayed_scopes"],held_scopes=source["summary"]["held_scopes"],
        window_coverage={str(w):dict(full_recent=sum(q["windows"][str(w)]["recent"]["full"] for q in scopes),
                             exact_comparison=sum(q["windows"][str(w)]["change_pp"] is not None for q in scopes),
                             recent_uncommitted=sum(q["windows"][str(w)]["recent"]["counts"]["UNCOMMITTED"]>0 for q in scopes),
                             recent_unknown=sum(q["windows"][str(w)]["recent"]["counts"]["UNKNOWN_TIMING"]>0 for q in scopes))
                         for w in WINDOWS}))
    return r
