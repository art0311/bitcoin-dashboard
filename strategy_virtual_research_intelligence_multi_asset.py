"""Step 201: consolidate the three immutable virtual-research cohorts.

Read only: original four Step192 RPCs plus one Step200 ledger read.
No new data collection, writing, workflow dispatch, strategy modification,
orders, or approval. Step192/193/195/196 contracts are left unchanged.
"""
from __future__ import annotations
from collections import Counter
from datetime import datetime, timedelta, timezone, time
from decimal import Decimal as D, localcontext
from urllib.request import Request, build_opener
import json
import strategy_virtual_research_intelligence as i
import strategy_multi_asset_prospective_forward as p

VERSION="STEP201_UNIFIED_MULTI_ASSET_INTELLIGENCE_V1"
CACHE_SECONDS=i.CACHE_SECONDS
CLOCK_TOLERANCE=i.CLOCK_TOLERANCE
COHORTS={**i.COHORTS,"expansion":(66,22)}
NAMES={"arena":"Original virtual arena","family":"Prospective family trials","expansion":"Multi-asset expansion"}
LABEL={**i.LABEL,"expansion":"Multi-asset prospective ledger · 199/200"}
SOURCES={**i.SOURCES,"expansion":("strategy_multi_asset_forward_read",4_000_000)}
STATUS={**i.STATUS,"QUALITY_HOLD":"Quality hold","CALENDAR_UNVERIFIED":"Calendar / first capture unknown"}
TOTAL_PORTFOLIOS=sum(sum(v) for v in COHORTS.values())
TOTAL_EXPERIMENTAL=sum(v[0] for v in COHORTS.values())
TOTAL_SCOPES=6+len(p.r.ASSETS)
a=i.a
now_utc=i.now_utc
NOMINAL=time(6,43)
GRACE=timedelta(hours=1)
UTC=timezone.utc


class ResearchReader(i.ResearchReader):
    """Only five fixed read RPCs; no capture/commit endpoints."""
    def read(self,source,ref):
        if source in i.SOURCES:return super().read(source,ref)
        if source!="expansion" or not isinstance(ref,str) or not a.REF.fullmatch(ref):
            raise ValueError("Research read scope forbidden")
        name,limit=SOURCES[source]
        url=self._base+name
        req=Request(url,headers=self._headers,method="POST",
                    data=json.dumps({"p_account_ref":ref},separators=(",",":")).encode())
        try:
            with build_opener(a.NoRedirect()).open(req,timeout=20) as res:
                if res.geturl()!=url:raise ValueError("Research redirect blocked")
                body=res.read(limit+1)
            if len(body)>limit:raise ValueError("Research response exceeds bound")
            return json.loads(body,object_pairs_hook=i._pairs,parse_constant=i._constant)
        except Exception:raise RuntimeError("Multi-asset source unavailable") from None


def collect(reader,ref,*,clock=now_utc,access=lambda:True):
    if not access() or not isinstance(ref,str) or not a.REF.fullmatch(ref):
        raise ValueError("Research access blocked")
    started=i.utc(clock())
    legacy=i.collect(reader,ref,clock=clock,access=access)
    if not access():raise ValueError("Research access changed")
    begin=i.utc(clock())
    try:
        raw=reader.read("expansion",ref)
        end=i.utc(clock())
        p.validate_snapshot(raw,ref)
        server=p.r.parse_time(raw["server_at"])
        if not begin-timedelta(seconds=CLOCK_TOLERANCE)<=server<=end+timedelta(seconds=CLOCK_TOLERANCE):
            raise ValueError("Expansion source clock differs")
        new={"raw":raw,"read_at":end.isoformat(),"state":"VERIFIED"}
    except Exception:
        new={"raw":None,"read_at":i.utc(clock()).isoformat(),"state":"UNAVAILABLE"}
    finished=i.utc(clock())
    if not access() or not started<=begin<=finished or (finished-started).total_seconds()>180:
        raise ValueError("Research access or bounded read clock changed")
    return {"version":VERSION,"ref":ref,"started":started.isoformat(),"finished":finished.isoformat(),
            "legacy":legacy,"expansion":new}


def _nominal(day):
    return datetime.combine(day+timedelta(days=1),NOMINAL,tzinfo=UTC)


def _eligible(asset,day):
    return p.x.midnight(day+timedelta(days=1),p.x.ASSETS[asset]).astimezone(UTC)+timedelta(minutes=p.x.LAG_MINUTES)


def _iso(v):return v.isoformat() if v else None


def expansion_health(reg,g,now):
    """Use only verified session labels; before a seed, equity due may be unknown.
    Crypto's continuous UTC date grid is already fixed by the registered boundary.
    """
    n=len(g["bars"]);asset=g["asset"];cls=p.x.ASSETS[asset]
    obs=g.get("obs_days")
    bound=p.r.parse_time(reg["not_before"])
    earliest=bound.date()
    if obs is None and cls=="Crypto":
        _,obs=p.expected_grid(asset,bound)
    last=json.loads(g["bars"][-1])[0] if n else None
    due=None;eligible=None;nominal=None
    if n==p.HORIZON:
        due=0;state="TRIAL_COMPLETE"
    elif obs is not None:
        nxt=obs[n]
        eligible=_eligible(asset,nxt);nominal=_nominal(nxt)
        due=max(0,p.due_count(asset,obs,now)-n)
        state=("DELAYED" if now>=nominal+GRACE else "WAITING_FOR_CAPTURE") if due else ("CURRENT" if n else "AWAITING_FIRST_BAR")
    elif now<_eligible(asset,earliest):
        state="AWAITING_FIRST_BAR";due=0
    else:
        # Without a frozen provider calendar do not guess trading sessions.
        state="CALENDAR_UNVERIFIED"
    if g["hold"]:state="QUALITY_HOLD"
    return {"cohort":"expansion","asset":asset,"asset_class":cls,"frame":"Daily","revision":n,
            "max_revision":p.HORIZON,"completed_days":None,"unit":"UTC days" if cls=="Crypto" else "Exchange sessions",
            "due":due,"health":state,"first_open":_iso(p.x.midnight(obs[0],cls).astimezone(UTC)) if obs else None,
            "latest_close":_iso(p.x.midnight(p.day(last)+timedelta(days=1),cls)) if last and cls=="Crypto" else None,
            "last_observation":last,"next_eligible":_iso(eligible),"nominal_capture":_iso(nominal),
            "last_commit":g["last_commit"],"head":g["head"],"quality_hold":g["hold"]["code"] if g["hold"] else None}


def exact_stress(asset,bars,values):
    """Exact Decimal stress gates, not decisions made from rounded display metrics.
    Reuse the frozen Step198 signal function and compare to Step200 display replay.
    """
    n=len(bars)-p.WARMUP
    if not 1<=n<=p.HORIZON:raise ValueError("Replay length differs")
    with localcontext() as ctx:
        ctx.prec=50
        capital=D(p.r.CAPITAL)
        rate=D(p.h.COST_BPS[p.x.ASSETS[asset]][1])/10000
        keys=p.h.FAMILY_KEYS+p.h.CONTROLS
        tracks={k:dict(cash=capital,qty=D(0),peak=capital,dd=D(0),entries=0,closed=0,invested=0) for k in keys}
        for j in range(p.WARMUP,len(bars)):
            sig=p.h.signals(bars[:j-1])
            for k,t in tracks.items():
                held=bool(t["qty"])
                buy=(not held and sig[k][0]) if k in sig else k=="BUY_HOLD" and j==p.WARMUP
                sell=held and k in sig and sig[k][1]
                if sell:
                    t["cash"]=t["qty"]*bars[j][1]*(1-rate);t["qty"]=D(0);t["closed"]+=1
                elif buy:
                    t["qty"]=t["cash"]/(bars[j][1]*(1+rate));t["cash"]=D(0);t["entries"]+=1
                t["invested"]+=bool(t["qty"])
                mark=t["cash"]+t["qty"]*bars[j][4]*(1-rate)
                if not mark.is_finite() or mark<=0:raise ValueError("Invalid stress mark")
                t["mark"]=mark;t["peak"]=max(t["peak"],mark);t["dd"]=max(t["dd"],(t["peak"]-mark)/t["peak"])
        by={v["family"]:v["metrics"]["stress"] for v in values}
        if set(by)!=set(keys):raise ValueError("Stress replay roster differs")
        for k,t in tracks.items():
            expected={"equity":p.h.number(t["mark"]),"net_pct":p.h.number((t["mark"]/capital-1)*100),
                      "drawdown_pct":p.h.number(t["dd"]*100),"closed_trades":t["closed"],"entries":t["entries"],
                      "invested_pct":p.h.number(D(t["invested"])*100/n),"open":bool(t["qty"])}
            if by[k]!=expected:raise ValueError("Step200 stress replay differs")
        return {k:{"mark":t["mark"],"dd":t["dd"],"closed":t["closed"]} for k,t in tracks.items()}


def gates(n,health,exact,key):
    failed=[];unknown=[];risk=[]
    if n!=p.HORIZON:failed.append("180 observations")
    if health["quality_hold"]:failed.append("quality hold");risk.append(health["quality_hold"])
    if health["due"] is None:unknown.append("calendar")
    elif health["due"]:failed.append("freshness")
    if exact is None:
        failed.append("5 closed trades")
        unknown.extend(("positive stress net","above cash","above buy & hold","stress drawdown"))
    else:
        t=exact[key]
        if t["closed"]<5:failed.append("5 closed trades")
        if t["mark"]<=D(p.r.CAPITAL):failed.append("positive stress net")
        if t["mark"]<=exact["CASH"]["mark"]:failed.append("above cash")
        if t["mark"]<=exact["BUY_HOLD"]["mark"]:failed.append("above buy & hold")
        if t["dd"]>D(".25"):failed.append("stress drawdown");risk.append("stress drawdown")
    ready=(n==p.HORIZON and health["health"]=="TRIAL_COMPLETE" and health["due"]==0 and
           not health["quality_hold"] and exact is not None and exact[key]["closed"]>=5)
    if health["quality_hold"]:status="QUALITY_HOLD"
    elif health["health"]=="CALENDAR_UNVERIFIED":status="CALENDAR_UNVERIFIED"
    elif health["due"]:status="DATA_PENDING"
    elif not n:status="AWAITING_FIRST_BAR"
    elif n<p.HORIZON:status="EARLY_EVIDENCE"
    elif not ready:status="REVIEW_INSUFFICIENT_TRADES"
    else:status="SCREEN_NOT_MET" if failed or unknown else "SCREEN_MET"
    return status,failed,unknown,risk,ready


def _expansion(raw,ref,now):
    reg,groups=p.validate_snapshot(raw,ref)
    if reg is None:
        return {"registered":0,"experimental":66,"controls":22,"state":"NOT_INITIALIZED","health":[],"lanes":[],
                "status_counts":{},"evidence_ready":0,"screen_met":0,"risk_flagged":0,"observed_scopes":0,
                "current_or_complete":0,"observations":0,"source_evaluation_digest":None}
    health=[];lanes=[]
    for asset,g in groups.items():
        q=expansion_health(reg,g,now);health.append(q);n=q["revision"]
        exact=None;by={}
        if n:
            tape=[p.decode_bar(t,json.loads(t)[0]) for t in g["seed"]["warmup"]+g["bars"]]
            values=p.replay(asset,tape)
            exact=exact_stress(asset,tape,values)
            by={v["family"]:v for v in values}
        for s in p.r.SPECS:
            if s["asset"]!=asset:continue
            key=s["family"];kind=s["kind"];isexp=kind=="EXPERIMENTAL"
            if isexp:
                status,failed,unknown,risk,ready=gates(n,q,exact,key)
            else:status,failed,unknown,risk,ready="CONTROL",[],[],[],False
            scenarios={}
            if n:
                for scenario in ("base","stress"):
                    m=by[key]["metrics"][scenario]
                    scenarios[scenario]={"net_pct":m["net_pct"],"drawdown_pct":m["drawdown_pct"],
                        "closed_trades":m["closed_trades"],"invested_pct":m["invested_pct"],
                        "vs_passive_pp":round(m["net_pct"]-by["BUY_HOLD"]["metrics"][scenario]["net_pct"],6),
                        "vs_cash_pp":round(m["net_pct"]-by["CASH"]["metrics"][scenario]["net_pct"],6)}
            else:
                scenarios={k:{"net_pct":None,"drawdown_pct":None,"closed_trades":0,"invested_pct":None,
                                  "vs_passive_pp":None,"vs_cash_pp":None} for k in ("base","stress")}
            lanes.append({"lane_id":s["lane_id"],"asset":asset,"frame":"Daily","kind":kind,"strategy":s["name"],
                          "policy":"Frozen family","status":status,**scenarios["stress"],"vs_baseline_pp":None,
                          "risk_flag":bool(risk),"risk_reasons":risk,"failed_checks":failed,"unknown_checks":unknown,
                          "evidence_ready":ready,"scenarios":scenarios})
    active=[z for z in lanes if z["kind"]=="EXPERIMENTAL"]
    if len(health)!=11 or len(lanes)!=88 or len(active)!=66 or len(set(z["lane_id"] for z in lanes))!=88:
        raise ValueError("Expansion roster differs")
    return {"registered":88,"experimental":66,"controls":22,"state":"REGISTERED","health":health,"lanes":lanes,
            "status_counts":dict(Counter(z["status"] for z in active)),
            "evidence_ready":sum(z["evidence_ready"] for z in active),
            "screen_met":sum(z["status"]=="SCREEN_MET" for z in active),"risk_flagged":sum(z["risk_flag"] for z in active),
            "observed_scopes":sum(q["revision"]>0 for q in health),
            "current_or_complete":sum(q["health"] in ("CURRENT","TRIAL_COMPLETE") for q in health),
            "observations":sum(q["revision"] for q in health),"source_evaluation_digest":reg["source_evaluation_digest"]}


def report(snapshot,ref,*,now=None):
    now=i.utc(now or now_utc())
    if not isinstance(snapshot,dict) or set(snapshot)!={"version","ref","started","finished","legacy","expansion"} or snapshot["version"]!=VERSION or snapshot["ref"]!=ref or not isinstance(ref,str) or not a.REF.fullmatch(ref):
        raise ValueError("Unified research snapshot identity differs")
    start=a.parse_stamp(snapshot["started"]);end=a.parse_stamp(snapshot["finished"])
    if not start<=end<=now or (now-start).total_seconds()>CACHE_SECONDS or (end-start).total_seconds()>180:
        raise ValueError("Unified research snapshot expired or clock differs")
    # Legacy engine verifies all four independent sources and retains its exact policy.
    legacy=i.report(snapshot["legacy"],ref,now=now)
    if not start<=a.parse_stamp(legacy["read_started"])<=a.parse_stamp(legacy["read_finished"])<=end:
        raise ValueError("Legacy snapshot timing differs")
    new=snapshot["expansion"];cohort=None;source={"state":"UNAVAILABLE","read_at":None}
    try:
        read_at=a.parse_stamp(new["read_at"])
        if not a.parse_stamp(legacy["read_finished"])<=read_at<=end or new["state"]!="VERIFIED":
            raise ValueError("Expansion read unavailable")
        raw=new["raw"]
        server=p.r.parse_time(raw["server_at"])
        if not start-timedelta(seconds=CLOCK_TOLERANCE)<=server<=read_at+timedelta(seconds=CLOCK_TOLERANCE):
            raise ValueError("Expansion clock differs")
        cohort=_expansion(raw,ref,now)
        source={"state":"VERIFIED","read_at":new["read_at"]}
    except Exception:pass
    cohorts={**legacy["cohorts"],"expansion":cohort}
    totals={k:(sum(c[k] for c in cohorts.values()) if all(c is not None for c in cohorts.values()) else None)
            for k in ("registered","evidence_ready","screen_met","risk_flagged")}
    return {**legacy,"version":VERSION,"read_started":snapshot["started"],"read_finished":snapshot["finished"],
            "sources":{**legacy["sources"],"expansion":source},"cohorts":cohorts,"totals":totals,
            "execution":"DISABLED","paper_qualified":0,"database_writes":0,"market_history_gets":0}
