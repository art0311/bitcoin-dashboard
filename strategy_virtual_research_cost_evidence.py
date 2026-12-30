"""Step214: forward modeled cost evidence, read-only over verified checkpoints.

Legacy uses the frozen cumulative price-attribution ledger (not a zero-cost
counterfactual). Expansion compares the two existing base/stress replays
on the identical committed observations and action sequences. No new model,
gate, broker access, storage, scheduler, or execution authority.
"""
from __future__ import annotations

from collections import Counter
from decimal import Decimal as D, localcontext
import json
import math

import strategy_virtual_research_trajectory as tr

ev,z,a,f,v,p,rob=tr.ev,tr.z,tr.a,tr.f,tr.v,tr.p,tr.rob
VERSION="STEP214_MODELED_COST_EVIDENCE_V1"
NAMES=tr.NAMES
choices=tr.choices
STATES={
    "CURRENT":("Current, quality-eligible","#087f62"),
    "QUALITY":("Quality withheld","#8b4c76"),
    "CAPTURE":("Capture due / calendar unknown","#b45309"),
    "AWAITING":("Awaiting first observation","#94a3b8"),
    "UNKNOWN":("Unverified / unavailable","#475569"),
}


def _number(x):
    if x is None:return None
    n=float(round(x,6))
    if not math.isfinite(n):raise ValueError("Invalid cost metric")
    return n


def _scope(c,cohort,x):
    return next(q for q in c["scopes"] if (q["asset"],q["frame"])==
                ("BTC + ETH" if cohort=="family" else x["asset"],x["frame"]))


def _row(cohort,x,q):
    matched=rob._lane(cohort,x,q)
    n=q["revision"];key="quality" if cohort=="expansion" else "volume"
    quality=bool(q["quality_hold"]) or (n>0 and x["gates"][key]!="PASS")
    if quality:state="QUALITY"
    elif q["due"] is None or q["due"] or x["gates"]["fresh"]!="PASS":state="CAPTURE"
    elif not n:state="AWAITING"
    elif matched["compared"]:state="CURRENT"
    else:state="UNKNOWN"
    return {k:x[k] for k in ("lane_id","asset","frame","strategy","policy","closed_trades","stage",
                             "risk_flag","risk_reasons","evidence_ready","review_ready","checkpoint_identity")} | {
        "state":state,"revision":n,"due":q["due"],"capture":q["health"],"quality_gate":x["gates"][key],
        "quality_withheld":quality,"metrics":None}


def _overview(e):
    summary=[];rows={}
    for cohort,c in e["cohorts"].items():
        expected=rob.roster(cohort);lanes=[]
        if c["state"]=="VERIFIED":
            if len(c["lanes"])!=len(expected) or {x["lane_id"] for x in c["lanes"]}!=set(expected):
                raise ValueError("Cost roster differs")
            for x in c["lanes"]:
                if (x["asset"],x["frame"],x["strategy"],x["policy"])!=expected[x["lane_id"]]:
                    raise ValueError("Frozen cost configuration differs")
                lanes.append(_row(cohort,x,_scope(c,cohort,x)))
        counts=Counter(x["state"] for x in lanes)
        counts["UNKNOWN"]+=len(expected)-len(lanes)
        summary.append({"cohort":cohort,"planned":len(expected),"verified":len(lanes),"source_state":c["state"],
                        "model":"EXISTING_BASE_STRESS" if cohort=="expansion" else "FIXED_STRESS_ATTRIBUTION",
                        **{k:counts[k] for k in STATES}})
        rows[cohort]=sorted(lanes,key=lambda x:(x["asset"],x["frame"],x["strategy"],x["policy"]))
    return summary,rows


def _legacy_metrics(s):
    """Exact amounts on the actual modeled quantity, including open exit friction."""
    with localcontext() as ctx:
        ctx.prec=80
        m={k:f.money(s[k]) for k in ("gross","total_cost","net","closed_gross","closed_cost","realized","equity","qty","entry_cost")}
        cg,cc,cn=m["closed_gross"],m["closed_cost"],m["realized"]
        g,c,n=m["gross"],m["total_cost"],m["net"]
        og,oc,on=g-cg,c-cc,n-cn
        held=m["qty"]>0
        if (g-c!=n or cg-cc!=cn or og-oc!=on or n!=m["equity"]-a.CAPITAL or
                min(c,cc,oc)<0 or oc<m["entry_cost"] or (not held and any((og,oc,on)))):
            raise ValueError("Modeled cost attribution differs")
        return {"gross_usd":g,"cost_usd":c,"net_usd":n,"gross_pct":g*100/a.CAPITAL,
                "cost_pp":c*100/a.CAPITAL,"net_pct":n*100/a.CAPITAL,
                "closed_gross_usd":cg,"closed_cost_usd":cc,"closed_net_usd":cn,
                "open_gross_usd":og,"open_cost_usd":oc,"open_net_usd":on,
                "open_entry_cost_usd":m["entry_cost"],"open_exit_cost_usd":oc-m["entry_cost"],
                "entries":s["buys"],"closed":s["sells"],"held":held,
                "positive_gross_nonpositive_net":g>0 and n<=0}


def _legacy(snapshot,cohort,asset,frame,q,ids):
    raw=snapshot["legacy"]["sources"][cohort]["raw"]
    g=f.groups_from(raw)[asset,frame] if cohort=="arena" else v.groups(raw)[frame]
    n=q["revision"]
    if g["revision"]!=n or q["first_open"]!=f.stamp(g["first_open"]):
        raise ValueError("Cost checkpoint identity differs")
    if not n:return {}
    result={}
    for key,lane in ids.items():
        spec=a.SPEC_BY_ID[lane] if cohort=="arena" else v.shell(lane)
        s=f.validate_state(spec,g["states"][lane],n,g["first_open"])
        result[key]=_legacy_metrics(s)
    return result


def _scenario_metrics(values,n):
    """Compare stored-display precision outputs of the existing paired replays."""
    result={}
    for key,x in values.items():
        b,s=(x["metrics"][k] for k in ("base","stress"))
        for k in ("closed_trades","entries","invested_pct","open"):
            if b[k]!=s[k]:raise ValueError("Paired cost scenarios differ in activity")
        for k in ("base","stress"):
            if len(x["paths"][k])!=n:raise ValueError("Paired cost path length differs")
        if ([d for d,_ in x["paths"]["base"]]!=[d for d,_ in x["paths"]["stress"]] or
                any(x["paths"][k][-1][1]!=x["metrics"][k]["equity"] for k in ("base","stress"))):
            raise ValueError("Paired cost checkpoints differ")
        base,stress=D(str(b["net_pct"])),D(str(s["net_pct"]))
        if not base.is_finite() or not stress.is_finite() or base<stress:
            raise ValueError("Paired cost return relationship differs")
        result[key]={"base_net_pct":base,"stress_net_pct":stress,"scenario_gap_pp":base-stress,
                     "base_equity_usd":D(str(b["equity"])),"stress_equity_usd":D(str(s["equity"])),
                     "entries":b["entries"],"closed":b["closed_trades"],"held":b["open"]}
    return result


def _expansion(snapshot,ref,asset,q):
    reg,groups=p.validate_snapshot(snapshot["expansion"]["raw"],ref)
    g=groups[asset];n=q["revision"]
    if reg is None or len(g["bars"])!=n:raise ValueError("Expansion cost checkpoint differs")
    if not n:return {}
    tape=[p.decode_bar(t,json.loads(t)[0]) for t in g["seed"]["warmup"]+g["bars"]]
    if tape[-1][0]!=q["last_observation"]:raise ValueError("Expansion cost date differs")
    vals=p.replay(asset,tape)
    values={x["family"]:x for x in vals}
    if len(values)!=len(vals) or set(values)!={s["family"] for s in p.r.SPECS if s["asset"]==asset}:
        raise ValueError("Expansion cost roster differs")
    return _scenario_metrics(values,n)


def _display(m):
    return {k:_number(val) if isinstance(val,D) else val for k,val in m.items()}


def report(snapshot,ref,cohort,asset,frame,lane_id,*,now=None):
    matched_ids=tr._ids(cohort,asset,frame,lane_id)
    e=ev.report(snapshot,ref,now=now)
    if (e["version"]!=ev.VERSION or e["policy_id"]!=ev.POLICY_ID or
            e["execution"]!="DISABLED" or e["paper_qualified"]!=0):
        raise ValueError("Research authority differs")
    summary,rows=_overview(e);c=e["cohorts"][cohort];exp=cohort=="expansion"
    scope_rows=[x for x in rows[cohort] if (x["asset"],x["frame"])==(asset,frame)]
    rates=({"base_bps_per_side":float(D(p.h.COST_BPS[p.x.ASSETS[asset]][0])),
            "stress_bps_per_side":float(D(p.h.COST_BPS[p.x.ASSETS[asset]][1]))} if exp else
           {"fee_bps":float(a.FEE*10000),"slippage_bps":float(a.SLIP*10000),
            "half_spread_bps":float(a.HALF*10000),"nominal_bps_per_side":float((a.FEE+a.SLIP+a.HALF)*10000)})
    r={"version":VERSION,"cohort":cohort,"asset":asset,"frame":frame,"lane_id":lane_id,
       "state":c["state"],"source_status":e["status"],"known_lanes":e["known_lanes"],
       "planned_lanes":e["planned_lanes"],"verified_sources":e["verified_sources"],"planned_sources":e["planned_sources"],
       "read_finished":e["read_finished"],"as_of":e["as_of"],"evidence_id":e["evidence_id"],"policy_id":e["policy_id"],
       "summary":summary,"scope_rows":scope_rows,"scope":None,"latest":None,"metrics":{},"rates":rates,
       "basis":"EXISTING_BASE_STRESS" if exp else "FIXED_STRESS_ATTRIBUTION",
       "execution":"DISABLED","paper_qualified":0,"market_history_gets":0,"database_writes":0,
       "broker_orders":0,"authority":"DESCRIPTIVE_RESEARCH_ONLY"}
    if c["state"]!="VERIFIED":return r
    x=next(x for x in c["lanes"] if x["lane_id"]==lane_id)
    q=_scope(c,cohort,x);selected=next(x for x in scope_rows if x["lane_id"]==lane_id)
    n=q["revision"]
    lookup={x["lane_id"]:x for x in c["lanes"] if (x["asset"],x["frame"])==(asset,frame)}
    lane_ids={k:(tr._ids(cohort,asset,frame,k)["strategy"] if exp else k) for k in lookup}
    # Verify and replay only the selected scope. Do not expose quantitative metrics
    # for quality-ineligible lanes; pending selected metrics are explicit archives.
    if exp:
        all_metrics=_expansion(snapshot,ref,asset,q)
    else:
        requested={k:k for k in lookup}
        requested.update({k:k for k in matched_ids.values()})
        all_metrics=_legacy(snapshot,cohort,asset,frame,q,requested)
    if n:
        with localcontext() as ctx:
            ctx.prec=80
            for row in scope_rows:
                xrow=lookup[row["lane_id"]];m=all_metrics[lane_ids[row["lane_id"]]]
                net=m["stress_net_pct" if exp else "net_pct"]
                if abs(net-D(str(xrow["net_pct"])))>D(".000002") or m["closed"]!=xrow["closed_trades"]:
                    raise ValueError("Cost checkpoint differs from Step204")
                if row["state"]=="CURRENT":row["metrics"]=_display(m)
        metrics={role:all_metrics[key] for role,key in matched_ids.items()}
        cash=metrics["cash"]
        if ((exp and any(cash[k] for k in ("base_net_pct","stress_net_pct","scenario_gap_pp","entries","closed","held"))) or
            (not exp and any(cash[k] for k in ("net_usd","gross_usd","cost_usd","entries","closed","held")))):
            raise ValueError("Matched cash control differs")
        if exp:
            for role,m in metrics.items():
                for scenario in ("base","stress"):
                    m[scenario+"_vs_cash_pp"]=m[scenario+"_net_pct"]-cash[scenario+"_net_pct"]
                    m[scenario+"_vs_passive_pp"]=m[scenario+"_net_pct"]-metrics["passive"][scenario+"_net_pct"]
        else:
            for role,m in metrics.items():
                with localcontext() as ctx:
                    ctx.prec=80
                    m["vs_cash_pp"]=m["net_pct"]-cash["net_pct"]
                    m["vs_passive_pp"]=m["net_pct"]-metrics["passive"]["net_pct"]
        if not selected["quality_withheld"] and selected["state"]!="UNKNOWN":
            r["metrics"]={role:_display(m) for role,m in metrics.items()}
    r.update(scope={k:q[k] for k in ("revision","health","due","observed_units","observation_unit","latest_close",
                                     "last_observation","last_commit","quality_hold","checkpoint_identity")},
             latest={k:x[k] for k in ("strategy","policy","stage","gates","evidence_ready","screen_met","review_ready",
                                     "closed_trades","risk_flag","risk_reasons","metrics_basis")},
             cost_state=selected["state"],quality_withheld=selected["quality_withheld"])
    return r
