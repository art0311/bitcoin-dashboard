"""Step 271: read-only finite observation workload and lane trade shortfalls.

Consumes the already validated Step229 projection, never re-reads storage.
Scope observations are shared by their registered lanes. Duration and fixed
horizon use the same committed revision; the latter is not additive.
No estimate of future trade frequency, time to qualification, or execution.
"""
from __future__ import annotations
from collections import Counter
import strategy_virtual_research_progress as progress

VERSION = "STEP271_RESEARCH_COLLECTION_PLAN_V1"
FRAMES = ("4H", "Daily")
# Step229's actual frame names are used below; no unit conversion or rate.
BOUNDARIES = {
    "DURATION_PENDING": "Minimum duration pending",
    "HORIZON_ONLY": "Additional fixed horizon pending",
    "FIXED_COMPLETE": "Fixed observation horizon complete",
    "OPEN_MINIMUM_MET": "Open-ended minimum duration met",
    "UNVERIFIED": "Unverified scope",
}
TRADE_GROUPS = {
    "MET": "Trade minimum met",
    "FIXED_COMPLETE_SHORT": "Fixed horizon ended below trade minimum",
    "FIXED_PENDING_SHORT": "Trade minimum pending · fixed horizon open",
    "OPEN_SHORT": "Trade minimum pending · open-ended",
    "UNVERIFIED": "Unverified lane",
}

def _requirement(p, required, revision, verified):
    if not isinstance(p, dict) or type(p.get("required")) is not int or p["required"] != required:
        raise ValueError("Frozen requirement differs")
    if verified:
        if type(revision) is not int or revision < 0:
            raise ValueError("Committed revision differs")
        left = max(0, required - revision)
        if (type(p.get("actual")) is not int or p["actual"] != revision or
            type(p.get("remaining")) is not int or p["remaining"] != left or
            p.get("met") is not (left == 0)):
            raise ValueError("Committed requirement differs")
        return left
    if any(p.get(k) is not None for k in ("actual", "credited", "remaining", "pct", "met")):
        raise ValueError("Unverified requirement carries progress")
    return None

def _boundary(duration_left, horizon_left, fixed, verified):
    if not verified:
        return "UNVERIFIED", None, None
    if type(duration_left) is not int or duration_left < 0:
        raise ValueError("Duration remainder differs")
    if fixed:
        if type(horizon_left) is not int or horizon_left < duration_left:
            raise ValueError("Horizon remainder differs")
        extra = horizon_left - duration_left
    else:
        if horizon_left is not None:
            raise ValueError("Open-ended scope has a horizon")
        extra = 0
    # Additional only: the same next observation credits both requirements.
    state = ("DURATION_PENDING" if duration_left else "HORIZON_ONLY" if extra else
             "FIXED_COMPLETE" if fixed else "OPEN_MINIMUM_MET")
    return state, extra, duration_left + extra

def _trade_group(verified, left, fixed, horizon_left):
    if not verified:
        if left is not None:
            raise ValueError("Unverified lane carries trade progress")
        return "UNVERIFIED"
    if type(left) is not int or left < 0:
        raise ValueError("Trade remainder differs")
    if left == 0:
        return "MET"
    if not fixed:
        return "OPEN_SHORT"
    return "FIXED_COMPLETE_SHORT" if horizon_left == 0 else "FIXED_PENDING_SHORT"

def _scope(q, members):
    cohort, frame = q["cohort"], q["frame"]
    duration, trades, horizon = progress._requirements(cohort, frame)
    verified = q["verified"]
    if type(verified) is not bool or q["health"] not in progress.work.SCOPE_HEALTH:
        raise ValueError("Scope verification differs")
    if (not members or len(members) != q["affected_lanes"] or
        any(x["verified"] is not verified or x["duration"] != q["duration"] or
            x["horizon"] != q["horizon"] or x["capture"] != q["health"] for x in members)):
        raise ValueError("Shared scope linkage differs")
    revision = q["revision"]
    if not verified and revision is not None:
        raise ValueError("Unverified scope carries revision")
    d = _requirement(q["duration"], duration, revision, verified)
    if horizon is None:
        if q["horizon"] is not None:
            raise ValueError("Open-ended horizon differs")
        h = None
    else:
        if verified and revision > horizon:
            raise ValueError("Revision exceeds fixed horizon")
        h = _requirement(q["horizon"], horizon, revision, verified)
    boundary, extra, total = _boundary(d, h, horizon is not None, verified)
    groups = Counter()
    histogram = Counter()
    for x in members:
        t = x["trades"]
        left = _requirement(t, trades, t["actual"], verified)
        group = _trade_group(verified, left, horizon is not None, h)
        groups[group] += 1
        if verified:
            histogram[left] += 1
    expected = q["summary"]["trades_remaining_distribution"]
    if histogram != Counter({int(k): n for k, n in expected.items() if n}):
        raise ValueError("Trade deficit distribution differs")
    if (groups["MET"] != q["summary"]["trades_met"] or
        sum(groups.values()) != len(members)):
        raise ValueError("Trade partition differs")
    return dict(cohort=cohort, asset=q["asset"], frame=frame, verified=verified,
                health=q["health"], operational_attention=q["operational_attention"],
                revision=revision, due=q["due"], hold=q["hold"], lanes=len(members),
                boundary=boundary, duration_remaining=d, horizon_remaining=h,
                additional_horizon=extra, finite_boundary_remaining=total,
                fixed=horizon is not None,
                duration_eligible_utc=q["minimum_duration_eligible_utc"],
                horizon_eligible_utc=q["horizon_eligible_utc"],
                trade_groups={k:groups[k] for k in TRADE_GROUPS},
                trade_deficit_distribution={str(k):histogram[k] for k in range(trades+1)}
                    if verified else None)

def _aggregate(rows):
    known = [q for q in rows if q["verified"]]
    unknown = len(rows)-len(known)
    def subtotal(field):
        return sum(q[field] for q in known) if known else None
    return dict(scopes=len(rows), verified_scopes=len(known), unverified_scopes=unknown,
                lanes=sum(q["lanes"] for q in rows), verified_lanes=sum(q["lanes"] for q in known),
                known_duration_remaining=subtotal("duration_remaining"),
                known_additional_horizon=subtotal("additional_horizon"),
                known_finite_boundary_remaining=subtotal("finite_boundary_remaining"),
                total_finite_boundary_remaining=subtotal("finite_boundary_remaining") if not unknown else None,
                trade_groups={k:sum(q["trade_groups"][k] for q in rows) for k in TRADE_GROUPS},
                operational_attention_scopes=sum(q["operational_attention"] for q in rows))

def derive(r):
    """Project the Step229 result from this same read; never accept an external sample."""
    if (r["version"] != progress.VERSION or r["policy_id"] != progress.ev.POLICY_ID or
        r["lifecycle_policy_id"] != progress.work.life.POLICY_ID or r["execution"] != "DISABLED" or
        any(r[k] != 0 for k in ("paper_qualified","broker_orders","database_writes","market_history_gets","llm_calls"))):
        raise ValueError("Research authority differs")
    scopes = r["scopes"]
    lanes = r["lanes"]
    indexes = {(q["cohort"],q["asset"],q["frame"]): q for q in scopes}
    if (len(indexes) != len(scopes) or len(scopes) != r["planned_scopes"] or len(scopes) != 17 or
        len(lanes) != r["planned_lanes"] or len(lanes) != 162 or
        len({(x["cohort"],x["lane_id"]) for x in lanes}) != len(lanes)):
        raise ValueError("Registered roster differs")
    members = {k:[] for k in indexes}
    for x in lanes:
        members[(x["cohort"],x["scope_asset"],x["frame"])].append(x)
    rows = [_scope(q,members[k]) for k,q in indexes.items()]
    frames = {f:_aggregate([q for q in rows if q["frame"]==f])
              for f in dict.fromkeys(q["frame"] for q in rows)}
    total = _aggregate(rows)
    if (total["verified_scopes"] != r["verified_scopes"] or total["verified_lanes"] != r["known_lanes"] or
        total["trade_groups"]["MET"] != r["summary"]["trades_met"] or
        total["trade_groups"]["UNVERIFIED"] != 162-r["known_lanes"] or
        sum(v["scopes"] for v in frames.values()) != 17):
        raise ValueError("Collection plan totals differ")
    # No cross-timeframe combined observation count; retain only coverage and lane counts.
    for k in ("known_duration_remaining","known_additional_horizon",
              "known_finite_boundary_remaining","total_finite_boundary_remaining"):
        total.pop(k)
    return dict(version=VERSION,evidence_id=r["evidence_id"],evidence_read_finished=r["evidence_read_finished"],
                read_finished=r["read_finished"],as_of=r["as_of"],execution="DISABLED",
                paper_qualified=0,broker_orders=0,database_writes=0,market_history_gets=0,llm_calls=0,
                totals=total,frames=frames,scopes=rows)

def offline_tests():
    """Isolated arithmetic/boundary checks; does not inspect live evidence."""
    checks=[]
    def check(label, predicate):
        try: ok=bool(predicate())
        except Exception: ok=False
        checks.append({"test":label,"passed":ok})
    def rejects(fn):
        try: fn()
        except (ValueError,KeyError,TypeError):return True
        return False
    for d,h,f,v,expected in [
        (90,180,True,True,("DURATION_PENDING",90,180)),
        (30,120,True,True,("DURATION_PENDING",90,120)),
        (0,90,True,True,("HORIZON_ONLY",90,90)),
        (0,1,True,True,("HORIZON_ONLY",1,1)),
        (0,0,True,True,("FIXED_COMPLETE",0,0)),
        (10,None,False,True,("DURATION_PENDING",0,10)),
        (0,None,False,True,("OPEN_MINIMUM_MET",0,0)),
        (None,None,True,False,("UNVERIFIED",None,None)),
        (None,None,False,False,("UNVERIFIED",None,None)),
        (5,5,True,True,("DURATION_PENDING",0,5)),
    ]:
        check(f"Boundary {d}/{h}/{f}/{v}",lambda:_boundary(d,h,f,v)==expected)
    for d,h,f in [(1,0,True),(0,-1,True),(2,None,True),(0,0,False),(-1,None,False),(True,None,False)]:
        check(f"Reject boundary {d}/{h}/{f}",lambda:rejects(lambda:_boundary(d,h,f,True)))
    for v,t,f,h,e in [(True,0,True,0,"MET"),(True,0,True,2,"MET"),
                       (True,0,False,None,"MET"),(True,1,True,0,"FIXED_COMPLETE_SHORT"),
                       (True,5,True,1,"FIXED_PENDING_SHORT"),(True,5,False,None,"OPEN_SHORT"),
                       (False,None,True,None,"UNVERIFIED"),(False,None,False,None,"UNVERIFIED")]:
        check(f"Trade group {v}/{t}/{f}/{h}",lambda:_trade_group(v,t,f,h)==e)
    for v,t,f,h in [(True,-1,True,0),(True,None,False,None),(False,0,False,None),(True,True,False,None)]:
        check(f"Reject trade {v}/{t}/{f}/{h}",lambda:rejects(lambda:_trade_group(v,t,f,h)))
    for n in (0,1,89,90,91,180):
        p=progress._progress(n,90,max(0,90-n))
        check(f"Committed revision {n}",lambda:_requirement(p,90,n,True)==max(0,90-n))
    p=progress._unknown(90)
    check("Unknown remains null",lambda:_requirement(p,90,None,False) is None)
    check("Reject unknown zero",lambda:rejects(lambda:_requirement({**p,"remaining":0},90,None,False)))
    p=progress._progress(10,90,80)
    for k,v in (("remaining",79),("actual",9),("required",91),("met",True)):
        check(f"Reject changed {k}",lambda:rejects(lambda:_requirement({**p,k:v},90,10,True)))
    def row(v,d,e,t):
        return dict(verified=v,lanes=12,duration_remaining=d,additional_horizon=e,
                    finite_boundary_remaining=t,operational_attention=not v,
                    trade_groups={k:(12 if k==("OPEN_SHORT" if v else "UNVERIFIED") else 0) for k in TRADE_GROUPS})
    a=row(True,10,20,30);b=row(True,2,0,2);c=row(False,None,None,None)
    check("Shared scope counted once",lambda:_aggregate([a])["known_finite_boundary_remaining"]==30)
    check("Same-frame subtotal",lambda:_aggregate([a,b])["total_finite_boundary_remaining"]==32)
    check("Partial known subtotal only",lambda:_aggregate([a,c])["known_finite_boundary_remaining"]==30 and _aggregate([a,c])["total_finite_boundary_remaining"] is None)
    check("All unavailable not zero",lambda:_aggregate([c])["known_finite_boundary_remaining"] is None)
    check("Unknown lane counts",lambda:_aggregate([a,c])["trade_groups"]["UNVERIFIED"]==12)
    return dict(checks=checks,passed=sum(x["passed"] for x in checks),total=len(checks))
