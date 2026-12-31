"""Step219: descriptive forward mark-change consistency and rolling windows.

Consume the same Step218 verified matched observation changes. Classify exact
stored display-precision dollar changes, not trade outcomes or probabilities.
Use only complete consecutive 5/10/20-change windows, no interpolation,
resampling, annualization, new gates, optimization, storage or execution.
"""
from __future__ import annotations

from decimal import Decimal as D, localcontext
import math
import strategy_virtual_research_conditions as co

ex,ce,tr,ev,z,a,f,v,p,rob=co.ex,co.ce,co.tr,co.ev,co.z,co.a,co.f,co.v,co.p,co.rob
VERSION="STEP219_FORWARD_CONSISTENCY_V1"
NAMES=tr.NAMES
COVERAGE=co.COVERAGE
choices=tr.choices
ROLE_NAMES=co.ROLE_NAMES
WINDOWS=(5,10,20)
SIGNS=("Positive","Negative","Unchanged")
COMPARISONS=("Above both","Above cash only","Above buy & hold only","Above neither")


def _num(x):
    if x is None:return None
    y=float(round(x,6))
    if not math.isfinite(y):raise ValueError("Invalid consistency metric")
    return y


def _sign(x):
    return "Positive" if x>0 else "Negative" if x<0 else "Unchanged"


def _comparison(m):
    return {(True,True):COMPARISONS[0],(True,False):COMPARISONS[1],
            (False,True):COMPARISONS[2],(False,False):COMPARISONS[3]}[
                m["strategy"]>m["cash"],m["strategy"]>m["passive"]]


def _series(values,*,include_runs=True):
    if not values:
        return {"observations":0,"Positive":0,"Negative":0,"Unchanged":0,
                "positive_pct":None,"negative_pct":None,"unchanged_pct":None,
                "total_usd":None,"mean_usd":None,"min_usd":None,"max_usd":None,
                "longest_positive":None,"longest_negative":None,"longest_unchanged":None,
                "last_run_sign":None,"last_run_length":None}
    counts={k:0 for k in SIGNS};runs={k:0 for k in SIGNS};last=None;length=0
    for x in values:
        sign=_sign(x);counts[sign]+=1
        length=length+1 if sign==last else 1
        last=sign;runs[sign]=max(runs[sign],length)
    n=len(values);total=sum(values,D(0))
    return {"observations":n,**counts,"positive_pct":_num(D(100)*counts["Positive"]/n),
            "negative_pct":_num(D(100)*counts["Negative"]/n),
            "unchanged_pct":_num(D(100)*counts["Unchanged"]/n),
            "total_usd":_num(total),"mean_usd":_num(total/n),"min_usd":_num(min(values)),
            "max_usd":_num(max(values)),"longest_positive":runs["Positive"] if include_runs else None,
            "longest_negative":runs["Negative"] if include_runs else None,"longest_unchanged":runs["Unchanged"] if include_runs else None,
            "last_run_sign":last if include_runs else None,"last_run_length":length if include_runs else None}


def _counts(changes):
    out={k:0 for k in COMPARISONS}
    for m in changes:out[_comparison(m)]+=1
    n=len(changes)
    return {"observations":n,"counts":out,"above_both_pct":_num(D(100)*out[COMPARISONS[0]]/n) if n else None,
            "ties_cash":sum(m["strategy"]==m["cash"] for m in changes),
            "ties_passive":sum(m["strategy"]==m["passive"] for m in changes)}


def _prepare(rows,roles,n):
    """Require exact contiguous grid; only unavailable first delta may be absent."""
    if set(roles) not in ({"strategy","cash","passive"},{"strategy","cash","passive","baseline"}) or len(roles)!=len(set(roles)):
        raise ValueError("Consistency role roster differs")
    if (not rows or type(n) is not int or n<len(rows) or
            [x["revision"] for x in rows]!=list(range(n-len(rows)+1,n+1)) or
            any(type(x["revision"]) is not int for x in rows)):
        raise ValueError("Consistency change grid differs")
    seen=set();out=[]
    for j,x in enumerate(rows):
        stamp=x["observation"]
        if not isinstance(stamp,str) or stamp in seen:raise ValueError("Consistency observation identity differs")
        seen.add(stamp)
        if x["delta"] is None:
            if j or x["revision"]==1:raise ValueError("Unexpected missing equity change")
            continue
        if j==0 and x["revision"]!=1:raise ValueError("Unverified earlier mark change")
        if (set(x["delta"])!=set(roles) or set(x["held"])!=set(roles) or
                set(x["actions"])!=set(roles) or any(type(t) is not bool for t in x["held"].values()) or
                any(type(t) is not int or t not in (-1,0,1) for t in x["actions"].values())):
            raise ValueError("Consistency observation roster differs")
        m={}
        for k in roles:
            value=x["delta"][k]
            if type(value) not in (int,float):raise ValueError("Invalid equity change")
            d=D(str(value))
            if not d.is_finite() or d!=d.quantize(D(".000001")):raise ValueError("Invalid display precision")
            m[k]=d
        if m["cash"]!=0 or x["held"]["cash"] or x["actions"]["cash"]!=0:
            raise ValueError("Frozen cash control differs")
        out.append({"revision":x["revision"],"observation":stamp,"held":x["held"]["strategy"],
                    "action":x["actions"]["strategy"],"changes":m})
    return out


def _rolling(rows,roles,w):
    if w not in WINDOWS or type(w) is not int:raise ValueError("Unsupported fixed change window")
    # Every window contains exactly w adjacent end-mark changes. The beginning
    # mark is one revision before its first change (zero means initial capital).
    if any(y["revision"]!=x["revision"]+1 for x,y in zip(rows,rows[1:])):
        raise ValueError("Noncontiguous rolling change grid")
    m=len(rows);out=[];changes=[];s={k:D(0) for k in roles}
    for j,x in enumerate(rows):
        for k in roles:
            s[k]+=x["changes"][k]
            if j>=w:s[k]-=rows[j-w]["changes"][k]
        if j+1<w:continue
        first=rows[j-w+1];change=dict(s);changes.append(change)
        out.append({"first_revision":first["revision"],"start_mark_revision":first["revision"]-1,
                    "last_revision":x["revision"],"first_observation":first["observation"],"last_observation":x["observation"],
                    "changes_usd":{k:_num(y) for k,y in change.items()},
                    "excess_usd":{k:_num(change["strategy"]-change[k]) for k in roles if k!="strategy"},
                    "comparison":_comparison(change)})
    if len(out)!=max(0,m-w+1):raise ValueError("Rolling window coverage differs")
    return {"window":w,"count":len(out),"latest":out[-1] if out else None,"points":out,
            "comparison":_counts(changes),
            "stats":{k:_series([c[k] for c in changes],include_runs=False) for k in roles}}


def report(snapshot,ref,cohort,asset,frame,lane_id,*,now=None):
    source=co.report(snapshot,ref,cohort,asset,frame,lane_id,now=now)
    if (source["version"]!=co.VERSION or source["execution"]!="DISABLED" or
            any(source[k]!=0 for k in ("paper_qualified","broker_orders","database_writes","market_history_gets"))):
        raise ValueError("Consistency research authority differs")
    keys=("cohort","asset","frame","lane_id","state","source_status","known_lanes","planned_lanes","verified_sources",
          "planned_sources","read_finished","as_of","evidence_id","policy_id","summary","scope","latest","coverage",
          "execution","paper_qualified","broker_orders","database_writes","market_history_gets","authority","basis",
          "covered","delta_covered","roles","exposure_state","quality_withheld")
    r={k:source[k] for k in keys}
    r.update(version=VERSION,change_points=[],stats={},comparison=None,rolling=[],flat_changes=None,held_changes=None)
    if not source["covered"]:return r
    if source["state"]!="VERIFIED" or source["basis"] not in ("CURRENT","ARCHIVAL"):
        raise ValueError("Consistency evidence basis differs")
    with localcontext() as ctx:
        ctx.prec=80
        roles=r["roles"];rows=_prepare(source["observations"],roles,r["scope"]["revision"])
        if len(rows)!=r["delta_covered"] or len(source["observations"])!=r["covered"]:
            raise ValueError("Consistency change counts differ")
        changes=[x["changes"] for x in rows]
        r["stats"]={k:_series([x[k] for x in changes]) for k in roles}
        r["comparison"]=_counts(changes)
        # Ending position state, not attribution to held return or transaction.
        r["flat_changes"]=_series([x["changes"]["strategy"] for x in rows if not x["held"]],include_runs=False)
        r["held_changes"]=_series([x["changes"]["strategy"] for x in rows if x["held"]],include_runs=False)
        r["rolling"]=[_rolling(rows,roles,w) for w in WINDOWS]
        r["change_points"]=[{"revision":x["revision"],"observation":x["observation"],"held":x["held"],"action":x["action"],
               "changes_usd":{k:_num(n) for k,n in x["changes"].items()},
               "excess_usd":{k:_num(x["changes"]["strategy"]-x["changes"][k]) for k in roles if k!="strategy"},
               "comparison":_comparison(x["changes"])} for x in rows]
    return r
