"""Step218: descriptive realized market-condition evidence.

Use Step215's verified selected strategy and matched controls. Classify actual
stored observation open/close (not a trading signal); separately use the
original arena's recorded decision-time regime, never infer missing regimes.
Dollar changes are adjacent completed display marks, including modeled costs
and gaps, and are not standalone subperiod returns or trade attribution.
No new data, gates, persistence, rankings, or trading authority.
"""
from __future__ import annotations

from decimal import Decimal as D, localcontext
import json
import math

import strategy_virtual_research_exposure as ex

ce,tr,ev,z,a,f,v,p,rob=ex.ce,ex.tr,ex.ev,ex.z,ex.a,ex.f,ex.v,ex.p,ex.rob
VERSION="STEP218_MARKET_CONDITION_EVIDENCE_V1"
NAMES=tr.NAMES
COVERAGE=ex.COVERAGE
choices=tr.choices
DIRECTIONS=("Rising bar","Falling bar","Unchanged bar")
REGIMES=("Bullish","Bearish","Mixed")
ROLE_NAMES=tr.BENCHMARK_NAMES
COLORS={"Rising bar":"#0f9476","Falling bar":"#c2414a","Unchanged bar":"#94a3b8",
        "Bullish":"#0f9476","Bearish":"#c2414a","Mixed":"#94a3b8"}


def _num(x):
    if x is None:return None
    y=float(round(x,6))
    if not math.isfinite(y):raise ValueError("Invalid condition metric")
    return y


def _legacy(snapshot,cohort,asset,frame,ids,q):
    raw=snapshot["legacy"]["sources"][cohort]["raw"]
    group=f.groups_from(raw)[asset,frame] if cohort=="arena" else v.groups(raw)[frame]
    n=q["revision"];step=a.FRAMES[frame][0]
    if group["revision"]!=n or q["latest_close"]!=f.stamp(group["first_open"]+n*step):
        raise ValueError("Condition checkpoint differs")
    rows=sorted((x for x in raw["recent"] if x["frame"]==frame and
                 (cohort=="family" or x["asset"]==asset)),key=lambda x:x["revision"])
    if [x["revision"] for x in rows]!=list(range(n-min(n,f.RECENT_LIMIT)+1,n+1)):
        raise ValueError("Condition receipt coverage differs")
    points=[]
    for row in rows:
        b=row["payload"]
        o,c,vol=(b["reference_open"],b["reference_close"],b["volume"]) if cohort=="arena" else b["references"][asset]
        points.append({"revision":row["revision"],"observation":f.stamp(row["bar_open"]+step),
                       "o":f.money(o),"c":f.money(c),"volume":f.money(vol),
                       "regime":b["regime"] if cohort=="arena" else None,
                       "marks":{k:f.money(b["marks"][i][0]) for k,i in ids.items()},
                       "actions":{k:b["marks"][i][1] for k,i in ids.items()}})
    return points


def _expansion(snapshot,ref,asset,ids,q):
    reg,groups=p.validate_snapshot(snapshot["expansion"]["raw"],ref)
    g=groups[asset];n=q["revision"]
    if reg is None or len(g["bars"])!=n:raise ValueError("Condition tape differs")
    tape=[p.decode_bar(s,json.loads(s)[0]) for s in g["seed"]["warmup"]+g["bars"]]
    if not n or tape[-1][0]!=q["last_observation"]:raise ValueError("Condition tape endpoint differs")
    vals=p.replay(asset,tape)
    by={x["family"]:x["paths"]["stress"] for x in vals}
    bars=tape[p.WARMUP:];days=[b[0] for b in bars]
    if len(by)!=len(vals) or any([day for day,_ in by[k]]!=days for k in ids.values()):
        raise ValueError("Condition stress mark grid differs")
    return [{"revision":j+1,"observation":b[0],"o":b[1],"c":b[4],"volume":b[5],"regime":None,
             "marks":{role:D(str(by[k][j][1])) for role,k in ids.items()},"actions":None}
             for j,b in enumerate(bars)]


def _align(raw,path,roles,cohort,n,metrics):
    """Match only the verified contiguous action/mark grid; omit unavailable delta."""
    if not raw or len(raw)!=len(path) or raw[-1]["revision"]!=n:
        raise ValueError("Condition action/mark coverage differs")
    if [x["revision"] for x in raw]!=list(range(n-len(raw)+1,n+1)):
        raise ValueError("Condition observation grid differs")
    rows=[];seen=set()
    with localcontext() as ctx:
        ctx.prec=80
        prev={k:a.CAPITAL for k in roles} if raw[0]["revision"]==1 else None
        for b,act in zip(raw,path):
            if ((b["revision"],b["observation"])!=(act["revision"],act["observation"]) or
                 b["observation"] in seen or set(b["marks"])!=set(roles) or
                 set(act["held"])!=set(roles) or set(act["actions"])!=set(roles)):
                raise ValueError("Condition matched observation differs")
            seen.add(b["observation"])
            if any(type(x) is not bool for x in act["held"].values()) or any(type(x) is not int or x not in (-1,0,1) for x in act["actions"].values()):
                raise ValueError("Invalid condition position/action")
            if b["actions"] is not None and b["actions"]!=act["actions"]:
                raise ValueError("Condition receipt action differs")
            o,c,vol=b["o"],b["c"],b["volume"];marks=b["marks"]
            if (not all(isinstance(x,D) and x.is_finite() for x in (o,c,vol,*marks.values())) or
                 min(o,c)<=0 or vol<0 or min(marks.values())<0 or marks["cash"]!=a.CAPITAL or
                 act["held"]["cash"] or act["actions"]["cash"]!=0):
                raise ValueError("Invalid condition reference or benchmark")
            regime=b["regime"]
            if (cohort=="arena" and regime not in REGIMES) or (cohort!="arena" and regime is not None):
                raise ValueError("Condition regime provenance differs")
            direction=DIRECTIONS[0] if c>o else DIRECTIONS[1] if c<o else DIRECTIONS[2]
            delta=None if prev is None else {k:marks[k]-prev[k] for k in roles}
            rows.append({"revision":b["revision"],"observation":b["observation"],"direction":direction,
                         "bar_change_pct":_num(100*(c-o)/o),"recorded_regime":regime,"zero_volume":vol==0,
                         "held":dict(act["held"]),"actions":dict(act["actions"]),"delta":delta})
            prev=marks
        tol=D(".000101") if cohort!="expansion" else D(".000002")
        if any(abs(prev[k]-D(str(metrics[k]["equity_usd"])))>tol or path[-1]["held"][k]!=metrics[k]["held"] for k in roles):
            raise ValueError("Condition mark endpoint differs from Step215")
        # Verify that all available changes telescope, with no imputed first
        # previous mark in a bounded window.
        start={k:a.CAPITAL for k in roles} if raw[0]["revision"]==1 else raw[0]["marks"]
        for k in roles:
            if sum(x["delta"][k] for x in rows if x["delta"] is not None)!=prev[k]-start[k]:
                raise ValueError("Condition changes do not reconcile")
    return rows


def _groups(rows,field,labels,roles):
    groups=[]
    for name in labels:
        sub=[x for x in rows if x[field]==name];n=len(sub)
        changes=[x["delta"] for x in sub if x["delta"] is not None]
        m=len(changes);stats={}
        for k in roles:
            invested=sum(x["held"][k] for x in sub)
            values=[x[k] for x in changes]
            total=sum(values,D(0)) if m else None
            stats[k]={"invested":invested,"flat":n-invested,"invested_pct":_num(D(100)*invested/n) if n else None,
                      "entries":sum(x["actions"][k]==1 for x in sub),"exits":sum(x["actions"][k]==-1 for x in sub),
                      "positive_changes":sum(y>0 for y in values),"negative_changes":sum(y<0 for y in values),
                      "unchanged_changes":sum(y==0 for y in values),"mark_change_usd":_num(total)}
        groups.append({"condition":name,"observations":n,"delta_observations":m,"zero_volume":sum(x["zero_volume"] for x in sub),
                       "roles":stats,"excess_vs_passive_usd":_num(sum((x["strategy"]-x["passive"] for x in changes),D(0))) if m else None})
    if sum(x["observations"] for x in groups)!=len(rows):raise ValueError("Condition distribution differs")
    return groups


def report(snapshot,ref,cohort,asset,frame,lane_id,*,now=None):
    source=ex.report(snapshot,ref,cohort,asset,frame,lane_id,now=now)
    if source["version"]!=ex.VERSION or source["execution"]!="DISABLED" or source["paper_qualified"]!=0:
        raise ValueError("Condition research authority differs")
    keys=("cohort","asset","frame","lane_id","state","source_status","known_lanes","planned_lanes","verified_sources",
          "planned_sources","read_finished","as_of","evidence_id","policy_id","summary","scope","latest","coverage",
          "execution","paper_qualified","broker_orders","database_writes","market_history_gets","authority")
    r={k:source[k] for k in keys}
    r.update(version=VERSION,basis="UNAVAILABLE",covered=0,delta_covered=0,roles=[],directions=[],regimes=[],observations=[],
             exposure_state=source.get("exposure_state"),quality_withheld=source.get("quality_withheld"))
    if source["state"]!="VERIFIED" or not source["metrics"] or not source["path"]:return r
    q=source["scope"];n=q["revision"];ids=tr._ids(cohort,asset,frame,lane_id);roles=list(ids)
    if source["exposure_state"] not in ("CURRENT","CAPTURE"):raise ValueError("Unexpected condition availability")
    raw=_expansion(snapshot,ref,asset,ids,q) if cohort=="expansion" else _legacy(snapshot,cohort,asset,frame,ids,q)
    rows=_align(raw,source["path"],roles,cohort,n,source["metrics"])
    directions=_groups(rows,"direction",DIRECTIONS,roles)
    regimes=_groups(rows,"recorded_regime",REGIMES,roles) if cohort=="arena" else []
    r.update(basis="CURRENT" if source["exposure_state"]=="CURRENT" else "ARCHIVAL",covered=len(rows),
             delta_covered=sum(x["delta"] is not None for x in rows),roles=roles,directions=directions,regimes=regimes,
             observations=[{**x,"delta":None if x["delta"] is None else {k:_num(y) for k,y in x["delta"].items()}} for x in rows])
    return r
