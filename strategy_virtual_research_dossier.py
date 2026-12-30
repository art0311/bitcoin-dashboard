"""Step216: a single checkpoint-linked descriptive strategy research dossier.

Uses one Step204 report over the existing shared five-source snapshot, then
verified compact legacy states or the existing paired Step200 replay for the
selected scope. Exact authoritative gates and readiness are preserved. No new
qualification, score, ranking, lifecycle record, broker access, or persistence.
"""
from __future__ import annotations

from decimal import Decimal as D, localcontext
import json

import strategy_virtual_research_exposure as ex

ce,tr,ev,z,a,f,v,p,rob=ex.ce,ex.tr,ex.ev,ex.z,ex.a,ex.f,ex.v,ex.p,ex.rob
VERSION="STEP216_RESEARCH_DOSSIER_V1"
NAMES=tr.NAMES
STATES=ce.STATES
choices=tr.choices

# Display grouping only; never changes existing gate definitions or outcomes.
CATEGORY={"duration":"Evidence accumulation","trades":"Evidence accumulation",
          "fresh":"Capture / data quality","quality":"Capture / data quality","volume":"Capture / data quality",
          "gross":"Modeled outcome","net":"Modeled outcome","cash":"Modeled outcome",
          "passive":"Modeled outcome","baseline":"Modeled outcome","drawdown":"Modeled outcome"}


def _legacy_metrics(snapshot,cohort,asset,frame,q,ids):
    raw=snapshot["legacy"]["sources"][cohort]["raw"]
    group=f.groups_from(raw)[asset,frame] if cohort=="arena" else v.groups(raw)[frame]
    n=q["revision"];step=a.FRAMES[frame][0]
    if group["revision"]!=n or q["first_open"]!=f.stamp(group["first_open"]):
        raise ValueError("Dossier checkpoint linkage differs")
    if not n:return {}
    if q["latest_close"]!=f.stamp(group["first_open"]+n*step):
        raise ValueError("Dossier checkpoint endpoint differs")
    out={}
    for role,lane in ids.items():
        spec=a.SPEC_BY_ID[lane] if cohort=="arena" else v.shell(lane)
        s=f.validate_state(spec,group["states"][lane],n,group["first_open"])
        costs=ce._legacy_metrics(s)
        held=f.money(s["qty"])>0
        age=(s["last_open"]-s["entered_at"])//step+1 if held else 0
        state=ex._stats(n,s["buys"],s["sells"],s["invested_bars"],age,held,
                        f.money(s["cash"]),f.money(s["equity"]))
        if state["net_pct"]!=costs["net_pct"] or state["closed"]!=costs["closed"] or state["held"]!=costs["held"]:
            raise ValueError("Cost and exposure checkpoints disagree")
        out[role]={**{k:state[k] for k in ("net_pct","equity_usd","invested_pct","flat_pct","invested_observations",
                                          "entries","closed","held","open_age","avg_completed_hold_observations")},
                   "max_drawdown_pct":f.money(s["drawdown"]),
                   **{k:costs[k] for k in ("gross_usd","cost_usd","net_usd","cost_pp")},
                   "base_net_pct":None,"scenario_gap_pp":None,
                   "cost_basis":"FIXED_STRESS_ATTRIBUTION"}
    return out


def _expansion_metrics(snapshot,ref,asset,q,ids):
    reg,groups=p.validate_snapshot(snapshot["expansion"]["raw"],ref)
    group=groups[asset];n=q["revision"]
    if reg is None or len(group["bars"])!=n:raise ValueError("Dossier expansion checkpoint differs")
    if not n:return {}
    tape=[p.decode_bar(t,json.loads(t)[0]) for t in group["seed"]["warmup"]+group["bars"]]
    if tape[-1][0]!=q["last_observation"]:raise ValueError("Dossier expansion endpoint differs")
    vals=p.replay(asset,tape)
    values={x["family"]:x for x in vals}
    if len(values)!=len(vals) or set(values)!={s["family"] for s in p.r.SPECS if s["asset"]==asset}:
        raise ValueError("Dossier expansion roster differs")
    costs=ce._scenario_metrics(values,n)
    out={}
    for role,key in ids.items():
        m=costs[key];s=values[key]["metrics"]["stress"]
        # There are at most 180 observations; the six-decimal invested share
        # uniquely identifies the integer count. Check the round-trip.
        with localcontext() as ctx:
            ctx.prec=50
            raw_pct=D(str(s["invested_pct"]))
            invested=int((raw_pct*D(n)/100).to_integral_value())
            pct=D(invested)*100/n
            if not 0<=invested<=n or p.h.number(pct)!=s["invested_pct"]:
                raise ValueError("Expansion invested observation count differs")
            if (type(m["entries"]) is not int or type(m["closed"]) is not int or type(m["held"]) is not bool or
                    m["entries"]-m["closed"]!=int(m["held"]) or m["entries"]+m["closed"]>n or
                    invested<m["entries"] or n-invested<m["closed"]):
                raise ValueError("Expansion activity counters differ")
            out[role]={"net_pct":m["stress_net_pct"],"equity_usd":m["stress_equity_usd"],
                       "invested_pct":pct,"flat_pct":100-pct,"invested_observations":invested,
                       "entries":m["entries"],"closed":m["closed"],"held":m["held"],
                       # Exact holding duration is in Step215's full tape
                       # position replay, not derived from aggregate counts here.
                       "open_age":None,"avg_completed_hold_observations":None,
                       "max_drawdown_pct":D(str(s["drawdown_pct"])),
                       "gross_usd":None,"cost_usd":None,"net_usd":None,"cost_pp":None,
                       "base_net_pct":m["base_net_pct"],"scenario_gap_pp":m["scenario_gap_pp"],
                       "cost_basis":"EXISTING_BASE_STRESS"}
    return out


def _match_metrics(m,x):
    """Check the consolidated evidence against existing Step204 display fields."""
    with localcontext() as ctx:
        ctx.prec=80
        s=m["strategy"];cash=m["cash"]
        if cash["net_pct"] or cash["equity_usd"]!=a.CAPITAL or cash["max_drawdown_pct"] or cash["entries"] or cash["closed"] or cash["held"] or cash["invested_observations"]:
            raise ValueError("Dossier matched cash benchmark differs")
        pairs=[(s["net_pct"],x["net_pct"]),(s["max_drawdown_pct"],x["drawdown_pct"]),
               (s["net_pct"]-cash["net_pct"],x["vs_cash_pp"]),
               (s["net_pct"]-m["passive"]["net_pct"],x["vs_passive_pp"])]
        if "baseline" in m:pairs.append((s["net_pct"]-m["baseline"]["net_pct"],x["vs_baseline_pp"]))
        if s["closed"]!=x["closed_trades"] or any(b is None or abs(a-D(str(b)))>D(".000002") for a,b in pairs):
            raise ValueError("Dossier measurements differ from Step204")
        for role,d in m.items():
            # All benchmark deltas are percentage points; no pooled returns.
            d["vs_cash_pp"]=d["net_pct"]-cash["net_pct"]
            d["vs_passive_pp"]=d["net_pct"]-m["passive"]["net_pct"]
            d["vs_baseline_pp"]=d["net_pct"]-m["baseline"]["net_pct"] if "baseline" in m else None
    return {role:ce._display(d) for role,d in m.items()}


def _overview(e):
    coverage,rows=ce._overview(e)
    for row in coverage:
        cohort=row["cohort"];c=e["cohorts"][cohort];counts=c["counts"] or {}
        row.update({k:counts.get(k) for k in ("observed","duration_met","trades_met","evidence_ready","screen_met",
                                               "interim_met","review_ready","risk_flagged")})
    return coverage,rows


def report(snapshot,ref,cohort,asset,frame,lane_id,*,now=None):
    ids=tr._ids(cohort,asset,frame,lane_id)
    e=ev.report(snapshot,ref,now=now)
    if (e["version"]!=ev.VERSION or e["policy_id"]!=ev.POLICY_ID or e["execution"]!="DISABLED" or e["paper_qualified"]!=0):
        raise ValueError("Research authority differs")
    summary,rows=_overview(e)
    c=e["cohorts"][cohort]
    result={"version":VERSION,"cohort":cohort,"asset":asset,"frame":frame,"lane_id":lane_id,
        "state":c["state"],"source_status":e["status"],"known_lanes":e["known_lanes"],
        "planned_lanes":e["planned_lanes"],"verified_sources":e["verified_sources"],"planned_sources":e["planned_sources"],
        "read_finished":e["read_finished"],"as_of":e["as_of"],"evidence_id":e["evidence_id"],"policy_id":e["policy_id"],
        "summary":summary,"sources":{k:val["state"] for k,val in e["sources"].items()},
        "totals":e["totals"],"scope":None,"selected":None,"metrics":{},"gates":[],"progress":None,
        "execution":"DISABLED","paper_qualified":0,"broker_orders":0,"database_writes":0,"market_history_gets":0,
        "llm_calls":0,"authority":"HUMAN_RESEARCH_REVIEW_ONLY"}
    if c["state"]!="VERIFIED":return result
    x=next(x for x in c["lanes"] if x["lane_id"]==lane_id);q=ce._scope(c,cohort,x)
    row=next(x for x in rows[cohort] if x["lane_id"]==lane_id)
    n=q["revision"];exp=cohort=="expansion"
    required_trades=5 if exp else ev.legacy.MIN_TRADES[cohort]
    if x["trades_remaining"]!=max(0,required_trades-x["closed_trades"]):
        raise ValueError("Dossier trade requirement differs")
    required=q["duration_bars_required"];remaining=q["duration_bars_remaining"]
    if remaining!=max(0,required-n):raise ValueError("Dossier duration requirement differs")
    basis=("QUALITY_WITHHELD" if row["quality_withheld"] else "UNOBSERVED" if not n else
           "CURRENT" if row["state"]=="CURRENT" else "ARCHIVAL" if row["state"]=="CAPTURE" else "UNAVAILABLE")
    gates=[]
    for k,g in x["gates"].items():
        # Outcomes are exact recorded gates; the basis explains whether an
        # economic outcome is current, archival, quality-withheld or no data.
        gates.append({"gate":k,"criterion":ev.GATES[cohort][k],"category":CATEGORY[k],"outcome":g,
                      "basis":basis if CATEGORY[k]=="Modeled outcome" else "EXISTING_STEP204"})
    result.update(scope={k:q[k] for k in ("revision","health","due","observed_units","observation_unit","duration_units_required",
             "latest_close","last_observation","last_commit","quality_hold","checkpoint_identity",
             "duration_bars_required","duration_bars_remaining","minimum_duration_eligible_utc",
             "horizon_bars","horizon_bars_remaining","horizon_eligible_utc","horizon_complete")},
        selected={k:x[k] for k in ("strategy","policy","stage","screen_status","evidence_ready","screen_met","review_ready",
                  "closed_trades","trades_remaining","risk_flag","risk_reasons","metrics_basis","gates")} |
                 {"evidence_state":row["state"],"metrics_state":basis,"quality_withheld":row["quality_withheld"]},
        progress={"duration_completed":n,"duration_required":required,"duration_remaining":remaining,
                  "closed_trades":x["closed_trades"],"trades_required":required_trades,"trades_remaining":x["trades_remaining"],
                  "horizon_completed":n if q["horizon_bars"] is not None else None,"horizon_required":q["horizon_bars"],
                  "horizon_remaining":q["horizon_bars_remaining"]},
        gates=gates)
    if basis in ("CURRENT","ARCHIVAL"):
        m=_expansion_metrics(snapshot,ref,asset,q,ids) if exp else _legacy_metrics(snapshot,cohort,asset,frame,q,ids)
        if not m:raise ValueError("Observed dossier lacks metrics")
        result["metrics"]=_match_metrics(m,x)
    return result
