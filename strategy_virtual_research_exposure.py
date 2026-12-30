"""Step215: research-only observed exposure and modeled capital utilization.

Lifetime activity comes from validated compact legacy checkpoints or the full
committed expansion tape. Legacy position history is reconstructed backwards
only from the contiguous retained action chain and verified endpoint. Older
sampled marks are not exposure observations. Expansion reuses frozen actions
and stress costs; verifies each replayed mark against Step200. No new gates,
data fetch, storage, broker calls, or execution authority.
"""
from __future__ import annotations
from decimal import Decimal as D, localcontext
import json

import strategy_virtual_research_cost_evidence as ce

tr,ev,z,a,f,v,p,rob=ce.tr,ce.ev,ce.z,ce.a,ce.f,ce.v,ce.p,ce.rob
NAMES=tr.NAMES
STATES=ce.STATES
choices=tr.choices
VERSION="STEP215_OBSERVED_EXPOSURE_V1"
COVERAGE={"GENESIS":"No committed observations","FULL_RECEIPTS":"Complete retained action chain",
          "WINDOW_RECEIPTS":"Retained action window only","FULL_TAPE":"Complete committed input replay"}


def _stats(n,entries,closed,invested,age,held,cash,equity):
    """Activity counts use completed marks, not elapsed hours or dollar exposure."""
    if (any(type(x) is not int or x<0 for x in (n,entries,closed,invested,age)) or
            type(held) is not bool or entries-closed!=int(held) or entries+closed>n or
            invested>n or bool(age)!=held or age>invested or invested-age<closed or
            (not closed and invested!=age) or n-invested<closed or
            any(not isinstance(x,D) or not x.is_finite() or x<0 for x in (cash,equity)) or
            cash>equity or (not held and cash!=equity)):
        raise ValueError("Modeled exposure counters differ")
    if not n:
        if equity!=a.CAPITAL or cash!=a.CAPITAL:raise ValueError("Nonflat genesis")
        return None
    with localcontext() as ctx:
        ctx.prec=80
        position=equity-cash
        return {"observations":n,"invested_observations":invested,"flat_observations":n-invested,
                "invested_pct":D(invested)*100/n,"flat_pct":D(n-invested)*100/n,
                "entries":entries,"closed":closed,"held":held,"open_age":age if held else None,
                "completed_hold_observations":invested-age,
                "avg_completed_hold_observations":D(invested-age)/closed if closed else None,
                "actions_per_100_obs":D(entries+closed)*100/n,
                "cash_usd":cash,"position_liquidation_usd":position,"equity_usd":equity,
                "position_equity_pct":position*100/equity if equity else None,
                "cash_equity_pct":cash*100/equity if equity else None,
                "net_pct":(equity-a.CAPITAL)*100/a.CAPITAL}


def _legacy_path(rows,lane,m,n):
    """Endpoint-anchored exposure marks; never infer unretained positions."""
    held=int(m["held"]);path=[]
    for row in reversed(rows):
        action=row["payload"]["marks"][lane][1]
        if type(action) is not int or action not in (-1,0,1):
            raise ValueError("Invalid retained action")
        previous=held-action
        if previous not in (0,1):raise ValueError("Retained exposure transition differs")
        path.append({"revision":row["revision"],"held":bool(held),"action":action})
        held=previous
    path.reverse()
    buys=sum(x["action"]==1 for x in path);sells=sum(x["action"]==-1 for x in path)
    invested=sum(x["held"] for x in path)
    pb,ps,pi=m["entries"]-buys,m["closed"]-sells,m["invested_observations"]-invested
    prefix=n-len(path)
    if (min(pb,ps,pi)<0 or pb+ps>prefix or pi>prefix or pb-ps!=held or
            pi<ps+held or prefix-pi<ps):
        raise ValueError("Retained exposure counters differ from lifetime checkpoint")
    if not prefix and (held or pb or ps or pi):
        raise ValueError("Genesis exposure path differs")
    if m["held"]:
        age=m["open_age"];known=min(age,len(path))
        if not all(x["held"] for x in path[-known:]):
            raise ValueError("Retained open holding length differs")
        if age<=len(path) and path[-age]["action"]!=1:
            raise ValueError("Retained open entry differs")
        if age>len(path) and any(x["action"] for x in path):
            raise ValueError("Open lot predates retained window")
    return path


def _legacy(snapshot,cohort,asset,frame,q,lane_ids,matched):
    raw=snapshot["legacy"]["sources"][cohort]["raw"]
    if cohort=="arena":
        g=f.groups_from(raw)[asset,frame]
        rows=[x for x in raw["recent"] if (x["asset"],x["frame"])==(asset,frame)]
    else:
        g=v.groups(raw)[frame]
        rows=[x for x in raw["recent"] if x["frame"]==frame]
    n=q["revision"];step=a.FRAMES[frame][0]
    if g["revision"]!=n or q["first_open"]!=f.stamp(g["first_open"]):raise ValueError("Exposure checkpoint differs")
    rows.sort(key=lambda r:r["revision"])
    if [x["revision"] for x in rows]!=list(range(n-min(n,f.RECENT_LIMIT)+1,n+1)):
        raise ValueError("Retained exposure coverage differs")
    if not n:return {},[],"GENESIS"
    if f.stamp(rows[-1]["bar_open"]+step)!=q["latest_close"]:raise ValueError("Exposure endpoint differs")
    metrics={};paths={}
    for lane in lane_ids:
        spec=a.SPEC_BY_ID[lane] if cohort=="arena" else v.shell(lane)
        s=f.validate_state(spec,g["states"][lane],n,g["first_open"])
        held=f.money(s["qty"])>0
        age=(s["last_open"]-s["entered_at"])//step+1 if held else 0
        m=_stats(n,s["buys"],s["sells"],s["invested_bars"],age,held,f.money(s["cash"]),f.money(s["equity"]))
        metrics[lane]=m
        paths[lane]=_legacy_path(rows,lane,m,n)
    path=[{"revision":row["revision"],"observation":f.stamp(row["bar_open"]+step),
           "held":{role:paths[lane][j]["held"] for role,lane in matched.items()},
           "actions":{role:paths[lane][j]["action"] for role,lane in matched.items()}}
          for j,row in enumerate(rows)]
    return metrics,path,"FULL_RECEIPTS" if n==len(rows) else "WINDOW_RECEIPTS"


def _exp_replay(asset,tape):
    """Replay the frozen shared action grid at the existing stress rate."""
    n=len(tape)-p.WARMUP
    if not 1<=n<=p.HORIZON:raise ValueError("Invalid expansion exposure tape length")
    expected={x["family"]:x for x in p.replay(asset,tape)}
    keys={s["family"] for s in p.r.SPECS if s["asset"]==asset}
    if set(expected)!=keys:raise ValueError("Expansion exposure roster differs")
    with localcontext() as ctx:
        ctx.prec=50
        capital=D(p.r.CAPITAL);rate=D(p.h.COST_BPS[p.x.ASSETS[asset]][1])/10000
        if capital!=a.CAPITAL:raise ValueError("Initial modeled capital differs")
        states={k:{"cash":capital,"qty":D(0),"entries":0,"closed":0,"invested":0,"age":0,"peak":capital,"dd":D(0)} for k in keys}
        path=[]
        for j in range(p.WARMUP,len(tape)):
            b=tape[j];revision=j-p.WARMUP+1;sig=p.h.signals(tape[:j-1])
            held_map={};actions={}
            for key,s in states.items():
                held=bool(s["qty"]);action=0
                buy=(not held and sig[key][0]) if key in sig else key=="BUY_HOLD" and revision==1
                sell=held and key in sig and sig[key][1]
                if sell:
                    s["cash"]=s["qty"]*b[1]*(1-rate);s["qty"]=D(0);s["closed"]+=1;action=-1
                elif buy:
                    if held or s["cash"]<=0:raise ValueError("Invalid modeled entry")
                    s["qty"]=s["cash"]/(b[1]*(1+rate));s["cash"]=D(0);s["entries"]+=1;action=1
                held=bool(s["qty"]);s["invested"]+=int(held);s["age"]=s["age"]+1 if held else 0
                mark=s["cash"]+s["qty"]*b[4]*(1-rate)
                if not mark.is_finite() or mark<=0:raise ValueError("Invalid expansion mark")
                s["mark"]=mark;s["peak"]=max(s["peak"],mark);s["dd"]=max(s["dd"],(s["peak"]-mark)/s["peak"])
                if expected[key]["paths"]["stress"][revision-1]!=(b[0],p.h.number(mark)):
                    raise ValueError("Exposure replay mark differs from Step200")
                held_map[key]=held;actions[key]=action
            path.append({"revision":revision,"observation":b[0],"held":held_map,"actions":actions})
        metrics={}
        for key,s in states.items():
            reference=expected[key]["metrics"]
            stress={"equity":p.h.number(s["mark"]),"net_pct":p.h.number((s["mark"]/capital-1)*100),
                 "drawdown_pct":p.h.number(s["dd"]*100),"closed_trades":s["closed"],"entries":s["entries"],
                 "invested_pct":p.h.number(D(s["invested"])*100/n),"open":bool(s["qty"])}
            if reference["stress"]!=stress or len(expected[key]["paths"]["stress"])!=n:
                raise ValueError("Exposure replay differs from Step200 stress checkpoint")
            for k in ("closed_trades","entries","invested_pct","open"):
                if reference["base"][k]!=stress[k]:raise ValueError("Frozen paired activity differs")
            metrics[key]=_stats(n,s["entries"],s["closed"],s["invested"],s["age"],bool(s["qty"]),s["cash"],s["mark"])
        return metrics,path


def _expansion(snapshot,ref,asset,q,matched):
    reg,groups=p.validate_snapshot(snapshot["expansion"]["raw"],ref)
    g=groups[asset];n=q["revision"]
    if reg is None or len(g["bars"])!=n:raise ValueError("Expansion exposure checkpoint differs")
    if not n:return {},[],"GENESIS"
    tape=[p.decode_bar(t,json.loads(t)[0]) for t in g["seed"]["warmup"]+g["bars"]]
    if tape[-1][0]!=q["last_observation"]:raise ValueError("Expansion exposure endpoint differs")
    metrics,all_path=_exp_replay(asset,tape)
    path=[{"revision":x["revision"],"observation":x["observation"],
           "held":{role:x["held"][k] for role,k in matched.items()},
           "actions":{role:x["actions"][k] for role,k in matched.items()}} for x in all_path]
    return metrics,path,"FULL_TAPE"


def report(snapshot,ref,cohort,asset,frame,lane_id,*,now=None):
    matched=tr._ids(cohort,asset,frame,lane_id)
    e=ev.report(snapshot,ref,now=now)
    if (e["version"]!=ev.VERSION or e["policy_id"]!=ev.POLICY_ID or
            e["execution"]!="DISABLED" or e["paper_qualified"]!=0):
        raise ValueError("Research authority differs")
    summary,rows=ce._overview(e)
    c=e["cohorts"][cohort];exp=cohort=="expansion"
    scope_rows=[x for x in rows[cohort] if (x["asset"],x["frame"])==(asset,frame)]
    r={"version":VERSION,"cohort":cohort,"asset":asset,"frame":frame,"lane_id":lane_id,
       "state":c["state"],"source_status":e["status"],"known_lanes":e["known_lanes"],
       "planned_lanes":e["planned_lanes"],"verified_sources":e["verified_sources"],"planned_sources":e["planned_sources"],
       "read_finished":e["read_finished"],"as_of":e["as_of"],"evidence_id":e["evidence_id"],"policy_id":e["policy_id"],
       "summary":summary,"scope_rows":scope_rows,"scope":None,"latest":None,"metrics":{},"path":[],
       "coverage":None,"covered":0,"execution":"DISABLED","paper_qualified":0,"market_history_gets":0,
       "database_writes":0,"broker_orders":0,"authority":"DESCRIPTIVE_RESEARCH_ONLY"}
    if c["state"]!="VERIFIED":return r
    lookup={x["lane_id"]:x for x in c["lanes"] if (x["asset"],x["frame"])==(asset,frame)}
    selected=next(x for x in scope_rows if x["lane_id"]==lane_id)
    x=lookup[lane_id];q=ce._scope(c,cohort,x);n=q["revision"]
    keys={k:(tr._ids(cohort,asset,frame,k)["strategy"] if exp else k) for k in lookup}
    if exp:all_metrics,path,coverage=_expansion(snapshot,ref,asset,q,matched)
    else:all_metrics,path,coverage=_legacy(snapshot,cohort,asset,frame,q,set(keys.values())|set(matched.values()),matched)
    if n:
        for row in scope_rows:
            m=all_metrics[keys[row["lane_id"]]];xr=lookup[row["lane_id"]]
            if m["closed"]!=xr["closed_trades"] or abs(m["net_pct"]-D(str(xr["net_pct"])))>D(".000002"):
                raise ValueError("Exposure checkpoint differs from Step204")
            if row["state"]=="CURRENT":row["metrics"]=ce._display(m)
        metrics={role:all_metrics[k] for role,k in matched.items()}
        cash=metrics["cash"]
        if cash["held"] or cash["invested_observations"] or cash["entries"] or cash["closed"] or cash["equity_usd"]!=a.CAPITAL:
            raise ValueError("Cash exposure benchmark differs")
        if not selected["quality_withheld"] and selected["state"]!="UNKNOWN":
            r["metrics"]={role:ce._display(m) for role,m in metrics.items()}
            r["path"]=path
    r.update(scope={k:q[k] for k in ("revision","health","due","observed_units","observation_unit","latest_close",
                                     "last_observation","last_commit","quality_hold","checkpoint_identity")},
             latest={k:x[k] for k in ("strategy","policy","stage","gates","evidence_ready","screen_met","review_ready",
                                     "closed_trades","risk_flag","risk_reasons","metrics_basis")},
             exposure_state=selected["state"],quality_withheld=selected["quality_withheld"],
             coverage=coverage,covered=len(path))
    return r
