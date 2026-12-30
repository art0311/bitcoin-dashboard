"""Step211: read-only forward mark trajectories and benchmark persistence.

Consumes the same account-bound, time-bounded five-source snapshot as Step204.
The original arena retains its latest 24 receipts; family trials expose those
receipts plus older display-only sampled marks; expansion replays the verified
stored tape (stress model). No missing historical marks are reconstructed.
Historical comparisons use retained display precision, NOT Step204 exact gates.
"""
from __future__ import annotations

from collections import Counter
from decimal import Decimal as D, localcontext
import json
import math

import strategy_virtual_research_robustness as rob

ev = rob.ev
z = rob.z
a = rob.a
f = ev.i.f
v = ev.i.v
p = ev.p

VERSION = "STEP211_FORWARD_BENCHMARK_TRAJECTORY_V1"
NAMES = rob.NAMES
POINT_TYPES = {
    "RETAINED_RECEIPT": "Retained receipt chain",
    "SAMPLED_DISPLAY": "Older sampled display mark",
    "REPLAYED_INPUT": "Replayed committed input",
}
FULL = ("RETAINED_RECEIPT", "REPLAYED_INPUT")
BENCHMARK_NAMES = {"strategy": "Selected strategy", "cash": "Cash",
                   "passive": "Buy and hold", "baseline": "Original baseline"}
CLASS_NAMES = {"BOTH": "Above both", "CASH_ONLY": "Above cash only",
               "PASSIVE_ONLY": "Above buy & hold only", "NEITHER": "Above neither"}


def choices(cohort, asset, frame):
    """Immutable selection only, no performance sort or availability assumption."""
    rows = [{"lane_id": lane_id, "strategy": key[2], "policy": key[3]}
            for lane_id, key in rob.roster(cohort).items() if key[:2] == (asset, frame)]
    if not rows:
        raise ValueError("Unregistered research scope")
    return sorted(rows, key=lambda x: (x["strategy"], x["policy"]))


def _ids(cohort, asset, frame, lane_id):
    eligible = {x["lane_id"] for x in choices(cohort, asset, frame)}
    if lane_id not in eligible:
        raise ValueError("Lane does not belong to selected scope")
    if cohort == "arena":
        ids = {role: next(s["lane_id"] for s in a.SPEC_BY_ID.values()
                          if (s["asset"],s["frame"],s["kind"],s["strategy"]) ==
                             (asset,frame,"BENCHMARK",name))
               for role,name in (("cash","Cash"),("passive","Buy and hold"))}
    elif cohort == "family":
        ids = {role: next(s["lane_id"] for s in v.SPECS.values()
                          if (s["asset"],s["frame"],s["kind"],s["name"]) ==
                             (asset,frame,"CONTROL",name))
               for role,name in (("cash","Cash"),("passive","Buy and hold"),
                                 ("baseline","Original baseline"))}
    else:
        ids = {role: next(s["family"] for s in p.r.SPECS
                          if s["asset"] == asset and s["kind"] == "CONTROL" and s["family"] == family)
               for role,family in (("cash","CASH"),("passive","BUY_HOLD"))}
        lane_id = next(s["family"] for s in p.r.SPECS if s["lane_id"] == lane_id)
    return {"strategy": lane_id, **ids}


def _point(revision, label, kind, marks):
    if type(revision) is not int or revision < 1 or kind not in POINT_TYPES:
        raise ValueError("Invalid observation identity")
    if set(marks) not in ({"strategy","cash","passive"},{"strategy","cash","passive","baseline"}):
        raise ValueError("Matched mark roster differs")
    if any(not isinstance(x,D) or not x.is_finite() or x < 0 for x in marks.values()):
        raise ValueError("Invalid modeled mark")
    with localcontext() as ctx:
        ctx.prec=80
        if marks["cash"] != D("1000"):
            raise ValueError("Frozen cash mark differs")
        net = {k: (value-D("1000"))/10 for k,value in marks.items()}
        excess = {k: (marks["strategy"]-value)/10 for k,value in marks.items() if k!="strategy"}
        # Display-precision sign only. Ties do not exceed, including rounded ties.
        state = {(True,True):"BOTH",(True,False):"CASH_ONLY",
                 (False,True):"PASSIVE_ONLY",(False,False):"NEITHER"}[
                     excess["cash"]>0,excess["passive"]>0]
        result = {"revision":revision,"observation":label,"provenance":kind,
                  "net_pct":{k:float(n) for k,n in net.items()},
                  "excess_pp":{k:float(n) for k,n in excess.items()},
                  "display_comparison":state}
        if any(not math.isfinite(n) for n in (*result["net_pct"].values(),*result["excess_pp"].values())):
            raise ValueError("Invalid display metric")
        return result


def _legacy_points(snapshot, cohort, asset, frame, ids, q):
    raw=snapshot["legacy"]["sources"][cohort]["raw"]
    step=a.FRAMES[frame][0]
    if cohort=="arena":
        group=f.groups_from(raw)[asset,frame]
        rows=[x for x in raw["recent"] if (x["asset"],x["frame"])==(asset,frame)]
    else:
        group=v.groups(raw)[frame]
        rows=[x for x in raw["recent"] if x["frame"]==frame]
    n=q["revision"]
    if n!=group["revision"] or q["first_open"]!=f.stamp(group["first_open"]):
        raise ValueError("Trajectory checkpoint differs")
    by={x["revision"]:x for x in rows}
    if sorted(by)!=list(range(n-min(n,f.RECENT_LIMIT)+1,n+1)) or len(by)!=len(rows):
        raise ValueError("Retained mark coverage differs")
    points={}
    if cohort=="family":
        # These earlier sampled values were shape/grid checked by Step191 and
        # overlap with the recent chain where available. Not individual replay.
        for x in raw["curve"]:
            if x["frame"]!=frame or x["revision"] in by:
                continue
            rev=x["revision"]
            points[rev]=_point(rev,f.stamp(x["bar_open"]+step),"SAMPLED_DISPLAY",
                               {k:f.money(x["marks"][i][0]) for k,i in ids.items()})
    for rev,x in by.items():
        points[rev]=_point(rev,f.stamp(x["bar_open"]+step),"RETAINED_RECEIPT",
                           {k:f.money(x["payload"]["marks"][i][0]) for k,i in ids.items()})
    return [points[k] for k in sorted(points)]


def _exp_points(snapshot, ref, asset, ids, q):
    reg,groups=p.validate_snapshot(snapshot["expansion"]["raw"],ref)
    if reg is None:
        raise ValueError("Expansion registry missing")
    g=groups[asset];n=q["revision"]
    if len(g["bars"])!=n:
        raise ValueError("Expansion checkpoint differs")
    if not n:
        return []
    tape=[p.decode_bar(t,json.loads(t)[0]) for t in g["seed"]["warmup"]+g["bars"]]
    values=p.replay(asset,tape)
    paths={x["family"]:x["paths"]["stress"] for x in values}
    days=[x[0] for x in tape[p.WARMUP:]]
    if any([d for d,_ in paths[i]]!=days for i in ids.values()):
        raise ValueError("Expansion path grid mismatch")
    return [_point(j+1,day,"REPLAYED_INPUT",{k:D(str(paths[i][j][1])) for k,i in ids.items()})
            for j,day in enumerate(days)]


def _latest_reconcile(points,lane,q,cohort):
    """Cross-check rounded endpoint against the existing exact-engine display.
    A tiny tolerance only accommodates documented mark/display rounding; it is
    never used to determine a benchmark sign or eligibility.
    """
    n=q["revision"]
    if not n:
        if points:
            raise ValueError("Unexpected genesis marks")
        return
    if not points or points[-1]["revision"]!=n or any(
            b["revision"]<=a["revision"] for a,b in zip(points,points[1:])):
        raise ValueError("Trajectory endpoint/order differs")
    last=points[-1]
    if last["observation"]!=(q["last_observation"] if cohort=="expansion" else q["latest_close"]):
        raise ValueError("Trajectory endpoint date differs")
    expected={"net":lane["net_pct"],"cash":lane["vs_cash_pp"],"passive":lane["vs_passive_pp"]}
    if cohort=="family":
        expected["baseline"]=lane["vs_baseline_pp"]
    actual={"net":last["net_pct"]["strategy"],**last["excess_pp"]}
    tol=D("0.00002") if cohort!="expansion" else D("0.000002")
    if set(actual)!=set(expected) or any(expected[k] is None or
            abs(D(str(actual[k]))-D(str(expected[k])))>tol for k in expected):
        raise ValueError("Trajectory endpoint differs from existing evaluator")


def _persistence(points, quality_withheld):
    # Do NOT pool old shape-checked sample points with the verified recent
    # receipt chain or full committed-tape replay. No time weighting or
    # extrapolation, no streak reconstruction across absent marks.
    retained=[x for x in points if x["provenance"] in FULL]
    samples=[x for x in points if x["provenance"]=="SAMPLED_DISPLAY"]
    counts=Counter(x["display_comparison"] for x in retained)
    return {"recent_or_replayed":len(retained),"older_sampled":len(samples),
            "counts":None if quality_withheld or not retained else {k:counts[k] for k in CLASS_NAMES}}


def report(snapshot,ref,cohort,asset,frame,lane_id,*,now=None):
    ids=_ids(cohort,asset,frame,lane_id)
    evidence=ev.report(snapshot,ref,now=now)
    if (evidence["version"]!=ev.VERSION or evidence["policy_id"]!=ev.POLICY_ID
            or evidence["execution"]!="DISABLED" or evidence["paper_qualified"]!=0):
        raise ValueError("Evidence authority differs")
    c=evidence["cohorts"][cohort]
    result={"version":VERSION,"cohort":cohort,"asset":asset,"frame":frame,
            "lane_id":lane_id,"state":c["state"],"source_status":evidence["status"],
            "known_lanes":evidence["known_lanes"],"planned_lanes":evidence["planned_lanes"],
            "verified_sources":evidence["verified_sources"],"planned_sources":evidence["planned_sources"],
            "source_link":evidence["source_link"],"read_finished":evidence["read_finished"],
            "as_of":evidence["as_of"],"evidence_id":evidence["evidence_id"],
            "policy_id":evidence["policy_id"],"scope":None,"latest":None,
            "points":[],"persistence":None,"execution":"DISABLED","paper_qualified":0,
            "database_writes":0,"market_history_gets":0,"broker_orders":0,
            "authority":"DESCRIPTIVE_RESEARCH_ONLY"}
    if c["state"]!="VERIFIED":
        return result
    lane=next(x for x in c["lanes"] if x["lane_id"]==lane_id)
    scope_asset="BTC + ETH" if cohort=="family" else asset
    q=next(x for x in c["scopes"] if (x["asset"],x["frame"])==(scope_asset,frame))
    if (lane["asset"],lane["frame"])!=(asset,frame) or lane["checkpoint_identity"]!=q["checkpoint_identity"]:
        raise ValueError("Matched trajectory scope differs")
    points=_exp_points(snapshot,ref,asset,ids,q) if cohort=="expansion" else _legacy_points(snapshot,cohort,asset,frame,ids,q)
    _latest_reconcile(points,lane,q,cohort)
    quality=bool(q["quality_hold"]) or (q["revision"]>0 and lane["gates"]["quality" if cohort=="expansion" else "volume"]!="PASS")
    # This is the existing Step210 current comparison availability result,
    # not a qualification or a current reading inferred from historical marks.
    matched=rob._lane(cohort,lane,q)
    persistence=_persistence(points,quality)
    if quality:
        for point in points:
            point["display_comparison"]=None
    result.update(scope={k:q[k] for k in ("revision","health","due","observed_units","observation_unit",
                  "latest_close","last_observation","last_commit","quality_hold","checkpoint_identity")},
        latest={k:lane[k] for k in ("strategy","policy","stage","gates","evidence_ready","screen_met",
                "review_ready","closed_trades","risk_flag","risk_reasons","metrics_basis",
                "net_pct","vs_cash_pp","vs_passive_pp","vs_baseline_pp","drawdown_pct")},
        points=points,persistence=persistence,quality_withheld=quality,
        current_comparison=matched["comparison"])
    return result
