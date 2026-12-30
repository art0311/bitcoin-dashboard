"""Step213: descriptive completed-mark risk and drawdown evidence.

Use existing Step204 exact drawdown/quality gates, never a new screen.
The legacy lifetime peak and maximum drawdown come from verified compact
checkpoints. Rounded receipt paths are full only if contiguous from genesis;
otherwise the path uses a separate retained-window peak. Family samples are
not used for risk paths. Expansion uses exact replay of the full committed
tape with existing stress costs and reconciles to Step200 and Step204.
No I/O, broker access, storage, or execution authority.
"""
from __future__ import annotations

from collections import Counter
from decimal import Decimal as D, localcontext, ROUND_HALF_EVEN
import json
import math

import strategy_virtual_research_trajectory as tr

ev,z,a,f,v,p,rob=tr.ev,tr.z,tr.a,tr.f,tr.v,tr.p,tr.rob
VERSION="STEP213_COMPLETED_MARK_RISK_V1"
NAMES=tr.NAMES
choices=tr.choices
LIMITS={"arena":D(ev.i.e.MAX_DRAWDOWN),"family":D(v.MAX_DD),"expansion":D("25")}
STATES={
    "WITHIN":("Within existing drawdown limit","#087f62"),
    "EXCEEDED":("Existing drawdown limit exceeded","#be123c"),
    "QUALITY":("Quality withheld","#7e2250"),
    "CAPTURE":("Capture due / calendar unknown","#b45309"),
    "AWAITING":("Awaiting first observation","#94a3b8"),
    "UNKNOWN":("Unverified / not initialized","#475569"),
}
COVERAGE={"GENESIS":"No committed observations","FULL_RECEIPTS":"Complete retained receipt path",
          "WINDOW_RECEIPTS":"Retained-window path only","FULL_TAPE":"Complete committed input replay"}


def _number(x):
    if x is None:return None
    n=float(round(x,6))
    if not math.isfinite(n):raise ValueError("Invalid risk metric")
    return n


def _scope(c,cohort,x):
    return next(q for q in c["scopes"] if (q["asset"],q["frame"])==
                ("BTC + ETH" if cohort=="family" else x["asset"],x["frame"]))


def _row(cohort,x,q):
    matched=rob._lane(cohort,x,q)
    n=q["revision"];gate=x["gates"]["drawdown"]
    quality=bool(q["quality_hold"]) or (n>0 and x["gates"]["quality" if cohort=="expansion" else "volume"]!="PASS")
    if not n and gate!="UNOBSERVED":
        raise ValueError("Unexpected genesis drawdown decision")
    if n and gate not in ("PASS","NOT_MET"):
        raise ValueError("Observed drawdown gate missing")
    if quality:
        state="QUALITY"
    elif q["due"] is None or q["due"] or x["gates"]["fresh"]!="PASS":
        state="CAPTURE"
    elif not n:
        state="AWAITING"
    elif not matched["compared"]:
        state="UNKNOWN"
    else:
        state="WITHIN" if gate=="PASS" else "EXCEEDED"
    current=state in ("WITHIN","EXCEEDED")
    return {k:x[k] for k in ("lane_id","asset","frame","strategy","policy","risk_flag","risk_reasons",
                             "closed_trades","stage","evidence_ready","review_ready","checkpoint_identity")} | {
        "state":state,"revision":n,"due":q["due"],"capture":q["health"],
        "quality_withheld":quality,"drawdown_gate":gate,"limit_pct":float(LIMITS[cohort]),
        "max_drawdown_pct":x["drawdown_pct"] if current else None,
        "net_pct":x["net_pct"] if current else None,
        "quality_gate":x["gates"]["quality" if cohort=="expansion" else "volume"],
    }


def _overview(e):
    summaries=[];rows={}
    for cohort,c in e["cohorts"].items():
        expected=rob.roster(cohort)
        planned=len(expected)
        lanes=[]
        if c["state"]=="VERIFIED":
            if len(c["lanes"])!=planned or {x["lane_id"] for x in c["lanes"]}!=set(expected):
                raise ValueError("Risk roster differs")
            for x in c["lanes"]:
                if (x["asset"],x["frame"],x["strategy"],x["policy"])!=expected[x["lane_id"]]:
                    raise ValueError("Frozen configuration differs")
                lanes.append(_row(cohort,x,_scope(c,cohort,x)))
        counts=Counter(x["state"] for x in lanes)
        counts["UNKNOWN"]+=planned-len(lanes)
        summaries.append({"cohort":cohort,"planned":planned,"verified":len(lanes),"source_state":c["state"],
                          "limit_pct":float(LIMITS[cohort]),**{k:counts[k] for k in STATES},
                          # These are existing checkpoint findings, including
                          # archival and quality-withheld lanes, not current health.
                          "recorded_breaches":sum(x["drawdown_gate"]=="NOT_MET" for x in lanes) if lanes else None,
                          "recorded_model_flags":sum(x["risk_flag"] for x in lanes) if lanes else None})
        rows[cohort]=sorted(lanes,key=lambda x:(x["asset"],x["frame"],x["strategy"],x["policy"]))
    return summaries,rows


def _riskmark(mark,peak,worst,*,precision=80):
    """Exact checkpoint drawdowns, positive loss percentage convention."""
    if any(not isinstance(x,D) or not x.is_finite() for x in (mark,peak,worst)):
        raise ValueError("Invalid risk mark")
    if mark<0 or peak<max(a.CAPITAL,mark) or not D(0)<=worst<=100:
        raise ValueError("Invalid lifetime risk state")
    with localcontext() as ctx:
        ctx.prec=precision
        current=(peak-mark)/peak*100
        if current>worst:
            raise ValueError("Current exceeds lifetime drawdown")
        return {"equity_usd":mark,"peak_usd":peak,"current_drawdown_pct":current,
                "max_drawdown_pct":worst,"net_pct":(mark-a.CAPITAL)*100/a.CAPITAL}


def _path(points,roles,*,full,precision=80):
    """Display mark drawdown using only known contiguous observations.

    Full series includes initial fictional capital as initial running peak, but
    never emits a synthetic observation. Bounded paths start at their first
    retained mark; zero initial peak gives undefined drawdown until positive.
    """
    peak={k:a.CAPITAL if full else None for k in roles}
    worst={k:None for k in roles}
    last={k:None for k in roles}
    out=[]
    with localcontext() as ctx:
        ctx.prec=precision
        for idx,(revision,observation,marks) in enumerate(points):
            if set(marks)!=set(roles) or (idx and revision!=points[idx-1][0]+1):
                raise ValueError("Noncontiguous risk path")
            if not idx and full and revision!=1:
                raise ValueError("Full path must start at genesis")
            if any(not isinstance(x,D) or not x.is_finite() or x<0 for x in marks.values()):
                raise ValueError("Invalid path mark")
            for k,mark in marks.items():
                peak[k]=mark if peak[k] is None else max(peak[k],mark)
                dd=(peak[k]-mark)/peak[k]*100 if peak[k]>0 else None
                last[k]=dd
                if dd is not None:worst[k]=dd if worst[k] is None else max(worst[k],dd)
            out.append({"revision":revision,"observation":observation,
                        "drawdown_pct":{k:_number(last[k]) for k in roles}})
    return out,last,worst


def _legacy(snapshot,cohort,asset,frame,ids,q):
    raw=snapshot["legacy"]["sources"][cohort]["raw"]
    if cohort=="arena":
        g=f.groups_from(raw)[asset,frame]
        receipts=[x for x in raw["recent"] if (x["asset"],x["frame"])==(asset,frame)]
    else:
        g=v.groups(raw)[frame]
        receipts=[x for x in raw["recent"] if x["frame"]==frame]
    n=q["revision"];step=a.FRAMES[frame][0]
    if g["revision"]!=n or q["first_open"]!=f.stamp(g["first_open"]):
        raise ValueError("Risk checkpoint differs")
    receipts.sort(key=lambda x:x["revision"])
    if [x["revision"] for x in receipts]!=list(range(n-min(n,f.RECENT_LIMIT)+1,n+1)):
        raise ValueError("Risk receipt coverage differs")
    if not n:return {},[],"GENESIS",0
    metrics={}
    for role,lane in ids.items():
        spec=a.SPEC_BY_ID[lane] if cohort=="arena" else v.shell(lane)
        s=f.validate_state(spec,g["states"][lane],n,g["first_open"])
        metrics[role]=_riskmark(*(f.money(s[k]) for k in ("equity","peak","drawdown")))
    points=[(x["revision"],f.stamp(x["bar_open"]+step),
             {role:f.money(x["payload"]["marks"][lane][0]) for role,lane in ids.items()})
             for x in receipts]
    if points[-1][1]!=q["latest_close"]:
        raise ValueError("Risk path endpoint differs")
    with localcontext() as ctx:
        ctx.prec=80
        for role,m in metrics.items():
            if points[-1][2][role]!=m["equity_usd"].quantize(D(".0001"),rounding=ROUND_HALF_EVEN):
                raise ValueError("Risk mark does not match checkpoint")
    full=len(points)==n
    path,last,worst=_path(points,tuple(ids),full=full)
    if full:
        # Receipt marks are rounded to four decimal dollars. Initial peak >=
        # $1000 bounds the difference in drawdown to about 0.00001 pp.
        for role,m in metrics.items():
            if (abs(last[role]-m["current_drawdown_pct"])>D(".000015") or
                    abs(worst[role]-m["max_drawdown_pct"])>D(".000015")):
                raise ValueError("Full receipt risk path does not match lifetime checkpoint")
    return metrics,path,"FULL_RECEIPTS" if full else "WINDOW_RECEIPTS",len(points)


def _exp_exact(asset,tape,ids):
    """Selected roles exact Step200 stress replay with mark-by-mark parity."""
    n=len(tape)-p.WARMUP
    if not 1<=n<=p.HORIZON or len(set(ids.values()))!=len(ids):
        raise ValueError("Expansion replay scope differs")
    values={x["family"]:x for x in p.replay(asset,tape)}
    if not set(ids.values())<=set(values):raise ValueError("Expansion replay roster differs")
    with localcontext() as ctx:
        ctx.prec=50
        capital=D(p.r.CAPITAL)
        rate=D(p.h.COST_BPS[p.x.ASSETS[asset]][1])/10000
        if capital!=a.CAPITAL:raise ValueError("Modeled starting balance differs")
        tracks={role:dict(cash=capital,qty=D(0),peak=capital,dd=D(0),entries=0,closed=0,invested=0)
                for role in ids}
        points=[]
        for j in range(p.WARMUP,len(tape)):
            b=tape[j];sig=p.h.signals(tape[:j-1]);revision=j-p.WARMUP+1
            marks={}
            for role,key in ids.items():
                t=tracks[role];held=bool(t["qty"])
                buy=(not held and sig[key][0]) if key in sig else key=="BUY_HOLD" and revision==1
                sell=held and key in sig and sig[key][1]
                if sell:
                    t["cash"]=t["qty"]*b[1]*(1-rate);t["qty"]=D(0);t["closed"]+=1
                elif buy:
                    t["qty"]=t["cash"]/(b[1]*(1+rate));t["cash"]=D(0);t["entries"]+=1
                t["invested"]+=int(bool(t["qty"]))
                mark=t["cash"]+t["qty"]*b[4]*(1-rate)
                if not mark.is_finite() or mark<=0:raise ValueError("Invalid stress mark")
                t["mark"]=mark;t["peak"]=max(t["peak"],mark)
                t["dd"]=max(t["dd"],(t["peak"]-mark)/t["peak"])
                if values[key]["paths"]["stress"][revision-1]!=(b[0],p.h.number(mark)):
                    raise ValueError("Stress risk path differs from Step200 mark")
                marks[role]=mark
            points.append((revision,b[0],marks))
        metrics={}
        for role,key in ids.items():
            t=tracks[role]
            expected={"equity":p.h.number(t["mark"]),"net_pct":p.h.number((t["mark"]/capital-1)*100),
                      "drawdown_pct":p.h.number(t["dd"]*100),"closed_trades":t["closed"],"entries":t["entries"],
                      "invested_pct":p.h.number(D(t["invested"])*100/n),"open":bool(t["qty"])}
            if values[key]["metrics"]["stress"]!=expected or len(values[key]["paths"]["stress"])!=n:
                raise ValueError("Stress lifetime risk differs from Step200")
            metrics[role]=_riskmark(t["mark"],t["peak"],t["dd"]*100,precision=50)
        path,last,worst=_path(points,tuple(ids),full=True,precision=50)
        if any(last[k]!=m["current_drawdown_pct"] or worst[k]!=m["max_drawdown_pct"] for k,m in metrics.items()):
            raise ValueError("Full stress path does not match lifetime drawdown")
    return metrics,path


def _expansion(snapshot,ref,asset,ids,q):
    reg,groups=p.validate_snapshot(snapshot["expansion"]["raw"],ref)
    g=groups[asset];n=q["revision"]
    if reg is None or len(g["bars"])!=n:
        raise ValueError("Expansion risk checkpoint differs")
    if not n:return {},[],"GENESIS",0
    tape=[p.decode_bar(t,json.loads(t)[0]) for t in g["seed"]["warmup"]+g["bars"]]
    if tape[-1][0]!=q["last_observation"]:raise ValueError("Expansion risk endpoint date differs")
    metrics,path=_exp_exact(asset,tape,ids)
    return metrics,path,"FULL_TAPE",n


def report(snapshot,ref,cohort,asset,frame,lane_id,*,now=None):
    ids=tr._ids(cohort,asset,frame,lane_id)
    e=ev.report(snapshot,ref,now=now)
    if (e["version"]!=ev.VERSION or e["policy_id"]!=ev.POLICY_ID or
            e["execution"]!="DISABLED" or e["paper_qualified"]!=0):
        raise ValueError("Research authority differs")
    summary,rows=_overview(e)
    c=e["cohorts"][cohort]
    r={"version":VERSION,"cohort":cohort,"asset":asset,"frame":frame,"lane_id":lane_id,
       "state":c["state"],"source_status":e["status"],"known_lanes":e["known_lanes"],
       "planned_lanes":e["planned_lanes"],"verified_sources":e["verified_sources"],
       "planned_sources":e["planned_sources"],"read_finished":e["read_finished"],"as_of":e["as_of"],
       "evidence_id":e["evidence_id"],"policy_id":e["policy_id"],"summary":summary,
       "scope_rows":[x for x in rows[cohort] if (x["asset"],x["frame"])==(asset,frame)],
       "scope":None,"latest":None,"metrics":{},"path":[],"coverage":None,"covered":0,
       "execution":"DISABLED","paper_qualified":0,"market_history_gets":0,"database_writes":0,
       "broker_orders":0,"authority":"DESCRIPTIVE_RESEARCH_ONLY"}
    if c["state"]!="VERIFIED":return r
    x=next(x for x in c["lanes"] if x["lane_id"]==lane_id)
    q=_scope(c,cohort,x)
    selected=_row(cohort,x,q)
    metrics,path,coverage,covered=(_expansion(snapshot,ref,asset,ids,q) if cohort=="expansion"
                                else _legacy(snapshot,cohort,asset,frame,ids,q))
    n=q["revision"];limit=LIMITS[cohort]
    margin=None
    if n:
        m=metrics["strategy"]
        if (abs(D(str(x["drawdown_pct"]))-m["max_drawdown_pct"])>D(".000002") or
                abs(D(str(x["net_pct"]))-m["net_pct"])>D(".000002") or
                (x["gates"]["drawdown"]=="PASS")!=(m["max_drawdown_pct"]<=limit)):
            raise ValueError("Risk checkpoint differs from exact Step204 gate or display")
        with localcontext() as ctx:
            ctx.prec=80
            margin=limit-m["max_drawdown_pct"]
    # Withhold all quantitative risk paths/metrics for a quality failure;
    # show only the existing recorded gate and model-risk findings.
    quality=selected["quality_withheld"]
    r.update(scope={k:q[k] for k in ("revision","health","due","observed_units","observation_unit",
                  "latest_close","last_observation","last_commit","quality_hold","checkpoint_identity")},
        latest={k:x[k] for k in ("strategy","policy","stage","gates","evidence_ready","screen_met","review_ready",
                "closed_trades","risk_flag","risk_reasons","metrics_basis")},
        risk_state=selected["state"],quality_withheld=quality,
        limit_pct=float(limit),margin_pp=None if quality else _number(margin),
        metrics={} if quality else {role:{k:_number(val) for k,val in m.items()} for role,m in metrics.items()},
        path=[] if quality else path,coverage=coverage,covered=covered)
    return r
