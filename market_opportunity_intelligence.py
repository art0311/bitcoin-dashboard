"""Step 171 — descriptive prospective opportunity intelligence.

Consumes Step 170 read-only outcomes; no I/O, order routes, storage, signal
generation, model fitting or parameter optimization. Fixed practical evidence
criteria are research review only, not statistical validation or trade readiness.
"""
from collections import defaultdict
from datetime import date,timedelta
from decimal import Decimal
from statistics import median
from market_opportunity_capture import MARKET_BY_ASSET, REGIMES, WATCHES, SETUPS, instant, day
from market_opportunity_evaluation import (
    VERSION as OUTCOME_VERSION,HORIZONS,COMPLETE,PENDING_OPEN,PENDING_SESSIONS,WITHHELD,MAX_ROWS,SOURCE_DAYS,EXTENDED_SOURCE_DAYS,
    average,
)

VERSION="STEP171_INTELLIGENCE_V1"
MARKETS=("Crypto","ETFs","Stocks")
CANDIDATES=("UPSIDE WATCH",)+tuple(s for s in SETUPS if s!="10-session downside break")
RISK_CONDITION="DOWNSIDE WATCH"
MIN_SIGNAL_DATES=8
MIN_MATCHED_DATES=6
MIN_MATCHED_ASSETS=2
MIN_MATCH_PCT=Decimal(50)
MIN_MATCH_SPAN_DAYS=30
MAX_CONTROL_LOOKBACK_DAYS=45
REVIEW="RESEARCH REVIEW"
NO_PASS="NO PASS"
INSUFFICIENT="INSUFFICIENT EVIDENCE"
AWAITING="AWAITING OUTCOMES"
NO_OBSERVATIONS="NO OBSERVATIONS"
RISK_ONLY="RISK OBSERVATION ONLY"


def prepare(snapshot):
    """Preserve the earliest issued receipt for each asset/reference date.

    A later receipt targeting the same session cannot replace a first receipt,
    even if the first outcome was withheld or had a different recorded condition.
    """
    if (not isinstance(snapshot,dict) or snapshot.get("version")!=OUTCOME_VERSION or
        snapshot.get("authority")!="DISABLED" or not isinstance(snapshot.get("receipts"),list) or
        snapshot.get("source_days",SOURCE_DAYS) not in (SOURCE_DAYS,EXTENDED_SOURCE_DAYS) or
        len(snapshot["receipts"])>(snapshot.get("source_days",SOURCE_DAYS)+1)*len(MARKET_BY_ASSET)):
        raise ValueError("Unexpected forward outcome source")
    asof=snapshot["asof"]
    if asof.tzinfo is None:raise ValueError("Unzoned evaluation clock")
    unique={};receipt_keys=set()
    for r in snapshot["receipts"]:
        asset=r["asset"];market=r["market"];start=day(r["reference_date"]);source=day(r["source_date"])
        ref=instant(r["reference_open_at"]);issued=instant(r["issued_at"]);observed=instant(r["observed_at"])
        if (MARKET_BY_ASSET.get(asset)!=market or r["regime"] not in REGIMES or r["watch"] not in WATCHES or
            not isinstance(r["setups"],(tuple,list)) or any(s not in SETUPS for s in r["setups"]) or
            len(set(r["setups"]))!=len(r["setups"]) or not source<start or not observed<=issued<ref or issued>asof or
            set(r["results"])!=set(HORIZONS)):
            raise ValueError("Forward observation differs")
        receipt_key=(asset,source)
        if receipt_key in receipt_keys:raise ValueError("Repeated receipt")
        receipt_keys.add(receipt_key)
        ends={}
        for h in HORIZONS:
            x=r["results"][h];status=x["status"]
            if status==COMPLETE:
                if any(not isinstance(x.get(k),Decimal) or not x[k].is_finite() for k in ("gross","base","stress","open","close")):
                    raise ValueError("Unverified outcome")
                endpoint=day(x["end_date"])
                cutoff=day(snapshot["crypto_cutoff"] if market=="Crypto" else snapshot["equity_cutoff"])
                if (endpoint>=cutoff or endpoint<start+timedelta(days=h-1) or h==1 and endpoint!=start or
                    market=="Crypto" and endpoint!=start+timedelta(days=h-1) or x["open"]<=0 or x["close"]<=0 or
                    not x["stress"]<=x["base"]<=x["gross"]):
                    raise ValueError("Outcome endpoint or cost differs")
                ends[h]=endpoint
            elif status not in (PENDING_OPEN,PENDING_SESSIONS,WITHHELD) or any(x.get(k) is not None for k in ("gross","base","stress","open","close")):
                raise ValueError("Unfinished outcome contains return")
        record={**r,"_start":start,"_issued":issued,"_source":source,"_ends":ends}
        key=(asset,start);old=unique.get(key)
        if old is None or (issued,source)<(old["_issued"],old["_source"]):unique[key]=record
    records=sorted(unique.values(),key=lambda r:(r["_start"],r["asset"],r["_issued"]))
    return records,len(snapshot["receipts"])-len(records)


def count_states(records,h):
    states=[r["results"][h]["status"] for r in records]
    return {"receipts":len(records),"complete":states.count(COMPLETE),
            "pending":sum(s in (PENDING_OPEN,PENDING_SESSIONS) for s in states),"withheld":states.count(WITHHELD)}


def description(records,h):
    out=count_states(records,h)
    done=[r for r in records if r["results"][h]["status"]==COMPLETE]
    values=[r["results"][h]["stress"] for r in done]
    out.update(assets=len({r["asset"] for r in done}),dates=len({r["_start"] for r in done}),
               gross=average([r["results"][h]["gross"] for r in done]),
               base=average([r["results"][h]["base"] for r in done]),stress=average(values),
               median_stress=median(values) if values else None,
               positive_pct=Decimal(100)*sum(v>0 for v in values)/len(values) if values else None)
    return out


def qualifies(r,condition):
    if condition==RISK_CONDITION:return r["watch"]==RISK_CONDITION
    if condition=="UPSIDE WATCH":return r["watch"]==condition
    return r["watch"]=="UPSIDE WATCH" and condition in r["setups"]


def nonoverlap(receipts,h,*,common=False):
    """Greedy earliest complete same-market date cohorts; never count overlapping signal windows.

    Every candidate receipt on the reference date must have verified outcomes
    for the relevant horizon(s). Cohort weights are equal by asset, then date.
    Missing and pending days are reported, not treated as zero or replaced.
    """
    by=defaultdict(list)
    for r in receipts:by[r["_start"]].append(r)
    accepted=[];incomplete=overlap=0;last_end=None
    for d,rs in sorted(by.items()):
        if any(any(k not in r["_ends"] for k in (HORIZONS if common else (h,))) for r in rs):
            incomplete+=1;continue
        end=max(r["_ends"][h] for r in rs)
        if last_end is not None and d<=last_end:
            overlap+=1;continue
        if len({r["asset"] for r in rs})!=len(rs):raise ValueError("Duplicate reference asset")
        accepted.append({"date":d,"end":end,"records":sorted(rs,key=lambda r:r["asset"])})
        last_end=end
    return accepted,incomplete,overlap


def earlier_controls(cohorts,controls,h):
    """One-to-one same-asset/regime controls, completed before the signal date.

    Nearest strictly prior endpoint wins, then most recent reference date, then
    earliest issued receipt. No use of return when choosing. Controls are not
    necessarily independent of other signal/control windows; no inferential test.
    """
    lookup=defaultdict(list)
    for r in controls:
        if r["watch"]=="NO NEW SETUP" and h in r["_ends"]:
            lookup[(r["asset"],r["regime"])].append(r)
    # Sorting by end & start descending chooses nearest completed earlier control.
    for v in lookup.values():
        v.sort(key=lambda r:(-r["_ends"][h].toordinal(),-r["_start"].toordinal(),r["_issued"]))
    used=set();blocks=[];pairs=[]
    for cohort in cohorts:
        date0=cohort["date"];group=[]
        for signal in cohort["records"]:
            choices=lookup[(signal["asset"],signal["regime"])]
            control=next((r for r in choices if (r["asset"],r["_start"]) not in used
                          and r["_ends"][h]<date0 and 0<(date0-r["_start"]).days<=MAX_CONTROL_LOOKBACK_DAYS),None)
            if control is None:continue
            used.add((control["asset"],control["_start"]))
            a,b=signal["results"][h],control["results"][h]
            pair={"asset":signal["asset"],"regime":signal["regime"],"signal_date":date0.isoformat(),
                  "signal_end":signal["_ends"][h].isoformat(),"control_date":control["_start"].isoformat(),
                  "control_end":control["_ends"][h].isoformat(),"signal_base":a["base"],"control_base":b["base"],
                  "gap_base":a["base"]-b["base"],"signal_stress":a["stress"],"control_stress":b["stress"],
                  "gap_stress":a["stress"]-b["stress"]}
            group.append(pair);pairs.append(pair)
        if group:
            blocks.append({"date":date0,"pairs":len(group),
                           **{k:average([p[k] for p in group]) for k in ("signal_base","control_base","gap_base","signal_stress","control_stress","gap_stress")}})
    return blocks,pairs


def cohort_mean(cohorts,h,metric):
    return average([average([r["results"][h][metric] for r in c["records"]]) for c in cohorts])


def analyze_condition(records,market,condition,h):
    selected=[r for r in records if qualifies(r,condition)]
    raw=count_states(selected,h)
    cohorts,incomplete,overlap=nonoverlap(selected,h)
    controls=[r for r in records if r["watch"]=="NO NEW SETUP"]
    matched,pairs=earlier_controls(cohorts,controls,h)
    n=sum(len(c["records"]) for c in cohorts);m=len(pairs)
    share=Decimal(100)*m/n if n else None
    span=(matched[-1]["date"]-matched[0]["date"]).days if matched else 0
    assets=len({p["asset"] for p in pairs})
    first=matched[:len(matched)//2];later=matched[len(matched)//2:]
    head={k:average([b[k] for b in first]) for k in ("signal_stress","gap_stress","gap_base")}
    tail={k:average([b[k] for b in later]) for k in head}
    enough=(len(cohorts)>=MIN_SIGNAL_DATES and len(matched)>=MIN_MATCHED_DATES and assets>=MIN_MATCHED_ASSETS
            and share is not None and share>=MIN_MATCH_PCT and span>=MIN_MATCH_SPAN_DAYS)
    pos_net=sum(b["signal_stress"]>0 for b in matched)
    pos_gap=sum(b["gap_stress"]>0 for b in matched)
    reasons=[]
    if len(cohorts)<MIN_SIGNAL_DATES:reasons.append(f"{MIN_SIGNAL_DATES} signal dates required")
    if len(matched)<MIN_MATCHED_DATES:reasons.append(f"{MIN_MATCHED_DATES} matched dates required")
    if assets<MIN_MATCHED_ASSETS:reasons.append(f"{MIN_MATCHED_ASSETS} matched assets required")
    if share is None or share<MIN_MATCH_PCT:reasons.append("At least 50% matched signal trials required")
    if span<MIN_MATCH_SPAN_DAYS:reasons.append("At least 30 calendar days of matched signal-date span required")
    if condition==RISK_CONDITION:status=RISK_ONLY
    elif not raw["receipts"]:status=NO_OBSERVATIONS
    elif not raw["complete"] and raw["pending"]:status=AWAITING
    elif not enough:status=INSUFFICIENT
    else:
        consistent=all(v is not None and v>0 for v in (*head.values(),*tail.values()))
        if not consistent:reasons.append("Both chronological halves must have positive stress signal mean and base/stress control differences")
        majority=pos_net*2>len(matched) and pos_gap*2>len(matched)
        if not majority:reasons.append("Strict majority of matched date cohorts need positive stress signal return and control difference")
        status=REVIEW if consistent and majority else NO_PASS
    return {"market":market,"condition":condition,"horizon":h,**raw,
            "signal_dates":len(cohorts),"incomplete_dates":incomplete,"overlap_dates":overlap,
            "selected_signal_trials":n,"signal_base":cohort_mean(cohorts,h,"base"),"signal_stress":cohort_mean(cohorts,h,"stress"),
            "matched_dates":len(matched),"matched_trials":m,"matched_assets":assets,"matched_pct":share,"span_days":span,
            "matched_signal_base":average([b["signal_base"] for b in matched]),
            "matched_signal_stress":average([b["signal_stress"] for b in matched]),
            "matched_control_stress":average([b["control_stress"] for b in matched]),
            "matched_gap_base":average([b["gap_base"] for b in matched]),"matched_gap_stress":average([b["gap_stress"] for b in matched]),
            "earlier_count":len(first),"later_count":len(later),"earlier_signal_stress":head["signal_stress"],
            "later_signal_stress":tail["signal_stress"],"earlier_gap_stress":head["gap_stress"],"later_gap_stress":tail["gap_stress"],
            "positive_net_dates":pos_net,"positive_gap_dates":pos_gap,"enough":enough,"status":status,
            "reason":("; ".join(reasons) if reasons else "Fixed practical criteria met; research only"),
            "pairs":pairs}


def common_horizons(records,market):
    """Compare 1/3/5/10/20 using exactly the same fully matured 20-session cohorts."""
    out=[]
    for pop in ("UPSIDE WATCH","NO NEW SETUP"):
        selected=[r for r in records if r["watch"]==pop]
        cohorts,incomplete,overlap=nonoverlap(selected,max(HORIZONS),common=True)
        n=sum(len(c["records"]) for c in cohorts)
        for h in HORIZONS:
            out.append({"market":market,"population":pop,"horizon":h,"dates":len(cohorts),"trials":n,
                        "base":cohort_mean(cohorts,h,"base"),"stress":cohort_mean(cohorts,h,"stress"),
                        "incomplete_dates":incomplete,"overlap_dates":overlap})
    return out


def build(snapshot):
    records,duplicates=prepare(snapshot)
    candidates=[];risk=[];regimes=[];assets=[];common=[];coverage=[]
    for market in MARKETS:
        selected=[r for r in records if r["market"]==market]
        common.extend(common_horizons(selected,market))
        for h in HORIZONS:
            coverage.append({"market":market,"horizon":h,**count_states(selected,h)})
            for condition in CANDIDATES:
                candidates.append(analyze_condition(selected,market,condition,h))
            risk.append(analyze_condition(selected,market,RISK_CONDITION,h))
            for regime in REGIMES:
                rs=[r for r in selected if r["regime"]==regime]
                upside=description([r for r in rs if r["watch"]=="UPSIDE WATCH"],h)
                ctrl=description([r for r in rs if r["watch"]=="NO NEW SETUP"],h)
                regimes.append({"market":market,"horizon":h,"regime":regime,**description(rs,h),
                                "upside_n":upside["complete"],"upside_stress":upside["stress"],"control_n":ctrl["complete"],"control_stress":ctrl["stress"]})
            # Include every fixed universe asset, even when no receipt exists.
            for asset in sorted(a for a,g in MARKET_BY_ASSET.items() if g==market):
                rs=[r for r in selected if r["asset"]==asset]
                upside=description([r for r in rs if r["watch"]=="UPSIDE WATCH"],h)
                ctrl=description([r for r in rs if r["watch"]=="NO NEW SETUP"],h)
                assets.append({"market":market,"horizon":h,"asset":asset,**description(rs,h),
                               "upside_n":upside["complete"],"upside_stress":upside["stress"],"control_n":ctrl["complete"],"control_stress":ctrl["stress"]})
    return {"version":VERSION,"authority":"DISABLED","asof":snapshot["asof"],"source_finished":snapshot["finished"],
            "since":snapshot["since"],"source_days":snapshot.get("source_days",SOURCE_DAYS),"raw_receipts":len(snapshot["receipts"]),"unique_receipts":len(records),
            "repeated_references":duplicates,"candidates":candidates,"risk":risk,"regimes":regimes,"assets":assets,
            "common":common,"coverage":coverage,"db_pages":snapshot["db_pages"],"historical_gets":snapshot["historical_gets"]}
