"""Step223: retrospective capture backlog and clearance evidence.

Reconstruct post-event pending and overdue observation counts using only the
validated Step222 commit chain and registered calendars. Bounded receipt histories
begin at the first exposed commit (after all simultaneous exposed commits).
Older unexposed timestamps are not imputed. Cap display history at 180 days;
calculate counts using the complete registered grid. This is not a workflow-run
audit, scheduler causality attribution, recovery action, or new strategy gate.
"""
from __future__ import annotations

from bisect import bisect_left,bisect_right
from collections import Counter
from datetime import timedelta
import strategy_virtual_research_capture_latency as lat

pr,ev,z,i,a,f,v,p=lat.pr,lat.ev,lat.z,lat.i,lat.a,lat.f,lat.v,lat.p
VERSION="STEP223_CAPTURE_BACKLOG_V1"
NAMES=lat.NAMES
DISPLAY_DAYS=180
STATES={
    "TIMELINE":("Reconstructable window","#167d8d"),
    "AWAITING_ELIGIBILITY":("Awaiting first eligibility","#94a3b8"),
    "CALENDAR_UNAVAILABLE":("Calendar unavailable","#d6a65f"),
    "TIMESTAMP_REGRESSION":("Timestamp order unverified","#c2414a"),
    "CLOCK_UNVERIFIED":("Stored commit beyond display cutoff","#c2414a"),
}


class Grid:
    """A monotonic registered grid; retain no external schedule data."""
    def __init__(self,first=None,step=None,cap=None,eligibles=None,deadlines=None,grace=None):
        self.step=step
        self.cap=cap
        if first is not None:
            if step is None or step<=timedelta(0) or grace is None or grace<timedelta(0):
                raise ValueError("Legacy capture grid differs")
            self.first={"eligible":first,"deadline":first+grace}
            self.values=None
        else:
            self.first=None
            self.values={"eligible":tuple(eligibles),"deadline":tuple(deadlines)}
            if (not self.values["eligible"] or len(self.values["eligible"])!=len(self.values["deadline"]) or
                any(x>=y for arr in self.values.values() for x,y in zip(arr,arr[1:])) or
                any(x>=y for x,y in zip(self.values["eligible"],self.values["deadline"]))):
                raise ValueError("Stored observation calendar differs")
            self.cap=len(self.values["eligible"])
    def at(self,kind,rev):
        if type(rev) is not int or rev<1 or (self.cap is not None and rev>self.cap):
            raise ValueError("Observation outside registered grid")
        return self.first[kind]+(rev-1)*self.step if self.first is not None else self.values[kind][rev-1]
    def count(self,kind,t):
        if self.first is not None:
            n=max(0,1+(t-self.first[kind])//self.step)
            return min(n,self.cap) if self.cap is not None else n
        return bisect_right(self.values[kind],t)
    def between(self,kind,start,end):
        lo=self.count(kind,start)+1;hi=self.count(kind,end)
        if hi-lo>DISPLAY_DAYS*7+10:raise ValueError("Backlog window exceeds bounds")
        return [self.at(kind,r) for r in range(lo,hi+1)]


def _grid(q,group,reg=None):
    cohort=q["cohort"];frame=q["frame"]
    if cohort=="expansion":
        obs=group.get("obs_days")
        if obs is None and p.x.ASSETS[q["asset"]]=="Crypto":
            _,obs=p.expected_grid(q["asset"],p.r.parse_time(reg["not_before"]))
        if obs is None:return None
        if len(obs)!=p.HORIZON:raise ValueError("Expansion grid length differs")
        return Grid(eligibles=[z._eligible(q["asset"],d) for d in obs],
                    deadlines=[z._nominal(d)+lat.GRACE[cohort] for d in obs])
    step,lag=a.FRAMES[frame]
    first=a.parse_stamp(f.stamp(group["first_open"]))+timedelta(seconds=step+lag)
    return Grid(first=first,step=timedelta(seconds=step),cap=v.MAX_REV[frame] if cohort=="family" else None,
                grace=timedelta(minutes=lat.LEGACY_MINUTE[cohort],seconds=-lag)+lat.GRACE[cohort])


def _episode_metrics(points):
    """Observed positive-overdue intervals only; simultaneous events are grouped."""
    episodes=[];active=None;prev=None;seconds_pending=seconds_overdue=0.;previous_time=None
    for j,row in enumerate(points):
        t=a.parse_stamp(row["at"])
        if prev is not None:
            elapsed=(t-previous_time).total_seconds()
            if elapsed<=0:raise ValueError("Backlog timeline not strictly ordered")
            if prev["pending"]>0:seconds_pending+=elapsed
            if prev["overdue"]>0:seconds_overdue+=elapsed
        if row["overdue"]>0 and active is None:
            active={"start":row["at"],"left_censored":j==0,"peak_overdue":row["overdue"]}
        if active is not None:
            active["peak_overdue"]=max(active["peak_overdue"],row["overdue"])
            if row["overdue"]==0:
                if not row["commits"]:raise ValueError("Overdue scope cleared without a committed observation")
                active.update(end=row["at"],right_censored=False,
                    observed_minutes=lat._minutes(t-a.parse_stamp(active["start"])))
                episodes.append(active);active=None
        prev=row;previous_time=t
    if active is not None:
        active.update(end=points[-1]["at"],right_censored=True,
            observed_minutes=lat._minutes(previous_time-a.parse_stamp(active["start"])))
        episodes.append(active)
    n=len(points)
    return {"peak_pending":max((r["pending"] for r in points),default=None),
            "peak_overdue":max((r["overdue"] for r in points),default=None),
            "pending_minutes":round(seconds_pending/60,6) if n else None,
            "overdue_minutes":round(seconds_overdue/60,6) if n else None,
            "observed_minutes":lat._minutes(a.parse_stamp(points[-1]["at"])-a.parse_stamp(points[0]["at"])) if n else None,
            "clearances":sum(not ep["right_censored"] for ep in episodes),
            "complete_episodes":sum(not ep["left_censored"] and not ep["right_censored"] for ep in episodes),
            "open_episode":bool(active),"episodes":episodes}


def _timeline(q,grid,asof):
    n=q["revision"];records=q["records"];due=q["due"]
    out=dict(state="CALENDAR_UNAVAILABLE",current_due=due,current_overdue=None,window_start=None,
             window_end=None,start_basis=None,display_cap_days=DISPLAY_DAYS,points=[],metrics=None,commit_groups=[])
    if grid is None:return out
    if due is None:raise ValueError("Known capture calendar but due status unverified")
    if any(a.parse_stamp(x["committed_at"])>asof for x in records):
        out["state"]="CLOCK_UNVERIFIED";return out
    current=grid.count("eligible",asof)-n
    if current!=due or current<0:raise ValueError("Backlog differs from authoritative due count")
    out["current_overdue"]=max(0,grid.count("deadline",asof)-n)
    if not 0<=out["current_overdue"]<=due:raise ValueError("Overdue exceeds due observations")
    revs=[x["revision"] for x in records]
    if revs!=list(range(n-len(records)+1,n+1)) or len(records)!=q["summary"]["timed"]:
        raise ValueError("Exposed commit records are not contiguous")
    if n and not records:raise ValueError("Missing exposed commit chain")
    commits=[a.parse_stamp(x["committed_at"]) for x in records]
    for x,t in zip(records,commits):
        rev=x["revision"]
        if (grid.at("eligible",rev)!=a.parse_stamp(x["eligible_at"]) or
            grid.at("deadline",rev)!=a.parse_stamp(x["deadline_at"]) or
            not grid.at("eligible",rev)<=t<=asof):
            raise ValueError("Commit timing differs from registered grid")
    if any(x>y for x,y in zip(commits,commits[1:])):
        out["state"]="TIMESTAMP_REGRESSION";return out
    prior=n-len(records)
    if prior:
        anchor=commits[0];basis="FIRST_EXPOSED_COMMIT"
    else:
        anchor=grid.at("eligible",1);basis="FIRST_ELIGIBILITY"
    if anchor>asof:
        if n or due:raise ValueError("Unexpected captures before eligibility")
        out["state"]="AWAITING_ELIGIBILITY";return out
    start=max(anchor,asof-timedelta(days=DISPLAY_DAYS));capped=start>anchor
    start_basis="DISPLAY_WINDOW_CAP" if capped else basis
    # All eligibility, deadline, and commit events after the supported anchor.
    events={start,asof}
    for kind in ("eligible","deadline"):events.update(grid.between(kind,start,asof))
    events.update(t for t in commits if t>=start)
    points=[];groups=[]
    for t in sorted(events):
        right=bisect_right(commits,t);left=bisect_left(commits,t)
        cursor=prior+right;batch=right-left
        eligible=grid.count("eligible",t);deadline=grid.count("deadline",t)
        pending=eligible-cursor;overdue=max(0,deadline-cursor)
        if not 0<=overdue<=pending:raise ValueError("Impossible reconstructed backlog")
        # The first exposed commit group may share the timestamp of omitted
        # earlier commits. Its *post*-event cursor is known, pre-event isn't.
        known_before=not (prior and t==commits[0])
        stamp=pr._stamp(t)
        points.append(dict(at=stamp,pending=pending,overdue=overdue,eligible_cursor=eligible,
                           deadline_cursor=deadline,committed_cursor=cursor,commits=batch))
        if batch:
            before=eligible-(prior+left) if known_before else None
            old=max(0,deadline-(prior+left)) if known_before else None
            groups.append(dict(at=stamp,first_revision=records[left]["revision"],last_revision=records[right-1]["revision"],
                exposed_commits=batch,pending_before=before,pending_after=pending,overdue_before=old,overdue_after=overdue,
                before_known=known_before))
    if points[-1]["pending"]!=due or points[-1]["overdue"]!=out["current_overdue"] or points[-1]["committed_cursor"]!=n:
        raise ValueError("Timeline does not reconcile to current capture cursor")
    out.update(state="TIMELINE",window_start=pr._stamp(start),window_end=pr._stamp(asof),start_basis=start_basis,
               points=points,metrics=_episode_metrics(points),commit_groups=groups)
    return out


def report(snapshot,ref,*,now=None):
    source=lat.report(snapshot,ref,now=now)
    if source["version"]!=lat.VERSION or source["execution"]!="DISABLED" or any(source[k]!=0 for k in
        ("paper_qualified","broker_orders","database_writes","market_history_gets","llm_calls")):
        raise ValueError("Capture backlog authority differs")
    asof=a.parse_stamp(source["as_of"])
    cohorts={}
    for name,c in source["cohorts"].items():
        scopes=[]
        if c["state"]=="VERIFIED":
            reg=None
            if name=="expansion":
                reg,groups=p.validate_snapshot(snapshot["expansion"]["raw"],ref)
                if reg is None:raise ValueError("Expansion registry unavailable")
            else:
                raw=snapshot["legacy"]["sources"][name]["raw"]
                groups=f.groups_from(raw) if name=="arena" else v.groups(raw)
            for q in c["scopes"]:
                g=groups[(q["asset"],q["frame"])] if name=="arena" else groups[q["frame"]] if name=="family" else groups[q["asset"]]
                grid=_grid(q,g,reg);timeline=_timeline(q,grid,asof)
                scopes.append({**{k:q[k] for k in ("cohort","asset","frame","revision","health","due","basis","last_commit",
                    "checkpoint_identity","hold","experimental_lanes","control_lanes","not_timed")},
                    "timed_records":q["summary"]["timed"],**timeline})
        cohorts[name]={"state":c["state"],"planned_scopes":c["planned_scopes"],"verified_lanes":c["verified_lanes"],"scopes":scopes}
    scopes=[q for c in cohorts.values() for q in c["scopes"]]
    available=[q for q in scopes if q["state"]=="TIMELINE"]
    states=Counter(q["state"] for q in scopes)
    if len(scopes)!=source["verified_scopes"] or sum(q["timed_records"] for q in scopes)!=source["summary"]["timed_records"]:
        raise ValueError("Backlog scope coverage differs")
    r={k:source[k] for k in ("policy_id","evidence_id","as_of","read_finished","read_started","status","source_link",
        "verified_sources","planned_sources","known_lanes","planned_lanes","controls_verified","verified_scopes","planned_scopes",
        "sources","execution","paper_qualified","broker_orders","database_writes","market_history_gets","llm_calls","authority")}
    r.update(version=VERSION,cohorts=cohorts,summary={
        "timeline_scopes":len(available),"state_counts":{s:states[s] for s in STATES},
        "due_scopes":source["summary"]["due_scopes"],"unknown_due_scopes":source["summary"]["unknown_due_scopes"],
        "delayed_scopes":source["summary"]["delayed_scopes"],"held_scopes":source["summary"]["held_scopes"],
        "current_overdue_known_scopes":sum(q["current_overdue"] is not None for q in scopes),
        "current_overdue_scopes":sum(q["current_overdue"] is not None and q["current_overdue"]>0 for q in scopes),
        "current_overdue_observations_known":sum(q["current_overdue"] or 0 for q in scopes),
        "scopes_with_clearances":sum(q["metrics"]["clearances"]>0 for q in available),
        "observed_clearances":sum(q["metrics"]["clearances"] for q in available),
        "fully_observed_episodes":sum(q["metrics"]["complete_episodes"] for q in available),
        "open_observed_episodes":sum(q["metrics"]["open_episode"] for q in available)})
    return r
