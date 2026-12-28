"""Step198: fixed-window, read-only multi-asset historical replay.

Uses the Step197 GET-only market client and exact coverage gate. No database,
order endpoint, automatic tuning, registration, qualification or promotion.
"""
from datetime import datetime, date, timedelta, timezone
from decimal import Decimal as D, localcontext
import argparse
import json
import math
import os
import time
import strategy_multi_asset_research_expansion as x

VERSION = "STEP198_MULTI_ASSET_HISTORICAL_PILOT_V1"
ANCHOR = datetime(2026, 12, 28, 22, 41, tzinfo=timezone.utc)
EQUITY_FIRST = date(2026, 7, 8)
EQUITY_LAST = date(2026, 12, 24)
CRYPTO_FIRST = date(2026, 8, 30)
CRYPTO_LAST = date(2026, 12, 27)
WARMUP = 40
EVALUATION = x.LOOKBACK-WARMUP
CAPITAL = D("1000")
MAX_SECONDS = 155
CACHE_SECONDS = 1800
# Six fixed hypotheses; first five use the exact Step190 family signal thresholds.
FAMILIES = (
    ("RSI_REVERSAL", "RSI mean reversion", "Simple RSI14 crosses up through 30", "RSI14 ≥55"),
    ("ABS_MOMENTUM", "Absolute momentum", "20-bar return >3%", "20-bar return ≤0%"),
    ("VOLATILITY_BUDGET", "Volatility-conditioned exposure", "20-bar return >0, prior 20-return mean absolute change >0, latest 5-return mean ≤75% of prior 20", "Return ≤0, prior volatility zero, or latest 5-return mean >125% of prior 20"),
    ("SIGNED_VOLUME_FLOW", "Signed volume flow", "20-bar signed volume / total volume >0.20 and 20-bar return >0", "Flow ≤0 or 20-bar return ≤0"),
    ("EFFICIENCY_TREND", "Directional efficiency", "Positive 20-bar net change and efficiency ≥0.35", "Net change ≤0 or efficiency <0.20"),
    ("DAILY_BREAKOUT", "Daily breakout", "Close > preceding 20-bar maximum high", "Close < preceding 10-bar minimum low"),
)
FAMILY_KEYS = tuple(a[0] for a in FAMILIES)
LABELS = {a[0]:a[1] for a in FAMILIES}
LABELS.update({"BUY_HOLD":"Buy and hold","CASH":"Cash"})
CONTROLS = ("BUY_HOLD","CASH")
# Same nominal per-side combined rates used for Step164 base/stress (commission,
# slippage and half-spread modeled as one proportional execution haircut).
COST_BPS = {"Stocks": ("5","10"), "ETFs": ("5","10"), "Crypto": ("37.5","60")}
POLICY = {
    "version":VERSION, "step197_policy":x.POLICY_ID, "universe":x.GROUPS,
    "anchor":ANCHOR.isoformat(), "equity_window":[EQUITY_FIRST.isoformat(),EQUITY_LAST.isoformat()],
    "crypto_window":[CRYPTO_FIRST.isoformat(),CRYPTO_LAST.isoformat()],
    "lookback":120,"warmup":WARMUP,"evaluation":EVALUATION,"timeframe":"Daily",
    "families":FAMILIES,"controls":CONTROLS,"cost_bps_per_side":COST_BPS,
    "capital_usd":str(CAPITAL),
    "decision":"At bar i open use data only through bar i-2; one entire bar lag. Exit overrides entry. Flat start, no stop, cap, leverage, short or same-open reentry.",
    "model":"Fractional all-in long/flat, gross/no costs and two independent cost scenarios on identical actions. Entry debit price*(1+rate); exit credit price*(1-rate). End-of-bar liquidation marks include hypothetical exit friction. No forced final trade. Closed trade count excludes marks. Max drawdown from initial capital and end-of-bar marks only.",
    "calendar":"Step197 provider-calendar gate and frozen first/last dates. Session duration differs across asset classes.",
    "screen":"DESCRIPTIVE_ONLY: no historical research gate, evidence-ready or paper-qualified state",
    "numeric_bounds":"OHLC 1e-12..1e12 and volume 1e-12..1e18; arithmetic fail closed",
    "get_limit":x.MAX_GETS,"time_budget":MAX_SECONDS,"authority":"DISABLED",
}
POLICY_ID = x.digest(POLICY)
ROSTER = tuple({"asset":asset,"family":key,"id":x.digest({"policy":POLICY_ID,"asset":asset,"family":key})}
               for asset in x.ASSETS for key in FAMILY_KEYS)
PLAN_ID = x.digest({"policy":POLICY_ID,"roster":ROSTER})
Error = x.PreflightError


def plan():
    return {"version":VERSION,"policy_id":POLICY_ID,"plan_id":PLAN_ID,
            "mode":"dry_run","status":"READY_TO_EVALUATE","planned_assets":len(x.ASSETS),
            "planned_hypotheses":len(ROSTER),"planned_controls":len(x.ASSETS)*len(CONTROLS),
            "window_equity":POLICY["equity_window"],"window_crypto":POLICY["crypto_window"],
            "warmup_bars":WARMUP,"evaluation_bars":EVALUATION,"cost_bps_per_side":COST_BPS,
            "families":FAMILIES,"max_gets":x.MAX_GETS,"market_history_gets":0,"calendar_gets":0,
            "identity_gets":0,"evaluated_hypotheses":0,"evaluated_controls":0,
            "database_writes":0,"registrations":0,"broker_orders":0,"llm_calls":0,
            "paper_qualified":0,"execution":"DISABLED"}


class Capture:
    """Capture at most the Step197 page budget in memory, never fetch twice."""
    def __init__(self,market,asset):
        self.market,self.asset=market,asset
        self.rows=[]
        self.pages=0
    def bars(self,asset,days,token):
        if self.asset!=asset or self.pages>=x.MAX_PAGES:
            raise Error("Capture outside frozen asset scope")
        self.pages+=1
        p=self.market.bars(asset,days,token)
        # Inspect_asset remains the sole coverage gate. Capture only bounded data.
        if isinstance(p,dict) and isinstance(p.get("bars"),dict):
            rows=p["bars"].get(asset)
            if isinstance(rows,list) and len(rows)<=x.PAGE_SIZE:
                self.rows.extend(rows)
        return p


def normalize(rows,asset,days):
    """After the Step197 gate, independently bind exact ordered bars and safe numbers."""
    expected={x.midnight(d,x.ASSETS[asset]).astimezone(timezone.utc):d for d in days}
    result={}
    try:
        if len(rows)!=x.LOOKBACK or len(expected)!=x.LOOKBACK:
            raise ValueError()
        for r in rows:
            ts=x.bar_stamp(r["t"])
            if ts not in expected or ts in result or not x.bar_valid(r):
                raise ValueError()
            nums=tuple(D(str(r[k])) for k in ("o","h","l","c","v"))
            if not all(D("1e-12")<=n<=D("1e12") for n in nums[:4]) or not D("1e-12")<=nums[4]<=D("1e18"):
                raise ValueError()
            result[ts]=(expected[ts].isoformat(),*nums)
        bars=tuple(result[k] for k in sorted(result))
        if tuple(b[0] for b in bars)!=tuple(d.isoformat() for d in days):
            raise ValueError()
        return bars
    except (KeyError, TypeError, ValueError, ArithmeticError):
        raise Error("Validated data not suitable for bounded numerical replay") from None


def tape_digest(bars):
    return x.digest([[b[0],*(format(n,"f") for n in b[1:])] for b in bars])


def rsi(cs):
    changes=[b-a for a,b in zip(cs[-15:-1],cs[-14:])]
    gains=sum((max(D(0),v) for v in changes),D(0))
    losses=sum((max(D(0),-v) for v in changes),D(0))
    return D(50) if gains==losses==0 else D(100)*gains/(gains+losses)


def signals(history):
    if len(history)<26:
        raise Error("Insufficient lagged warmup")
    cs=[b[4] for b in history]
    ret=cs[-1]/cs[-21]-1
    now_rsi,prior_rsi=rsi(cs),rsi(cs[:-1])
    absolute=[abs(y/z-1) for z,y in zip(cs[-26:-1],cs[-25:])]
    short=sum(absolute[-5:])/5
    old=sum(absolute[:-5])/20
    pairs=list(zip(history[-21:-1],history[-20:]))
    vol=sum(b[5] for _,b in pairs)
    flow=sum(b[5]*(1 if b[4]>a[4] else -1 if b[4]<a[4] else 0) for a,b in pairs)/vol
    net=cs[-1]-cs[-21]
    path=sum(abs(y-z) for z,y in zip(cs[-21:-1],cs[-20:]))
    er=net/path if path else D(0)
    raw={
        "RSI_REVERSAL":(prior_rsi<=30<now_rsi,now_rsi>=55),
        "ABS_MOMENTUM":(ret>D(".03"),ret<=0),
        "VOLATILITY_BUDGET":(ret>0 and old>0 and short<=old*D(".75"),ret<=0 or old==0 or short>old*D("1.25")),
        "SIGNED_VOLUME_FLOW":(flow>D(".20") and ret>0,flow<=0 or ret<=0),
        "EFFICIENCY_TREND":(net>0 and er>=D(".35"),net<=0 or er<D(".20")),
        "DAILY_BREAKOUT":(cs[-1]>max(b[2] for b in history[-21:-1]),cs[-1]<min(b[3] for b in history[-11:-1])),
    }
    return {k:(bool(en and not ex),bool(ex)) for k,(en,ex) in raw.items()}


def actions(bars):
    if len(bars)!=x.LOOKBACK:
        raise Error("Fixed 120-bar tape required")
    # Slice excludes execution bar i AND immediately prior bar i-1.
    decision=[signals(bars[:i-1]) for i in range(WARMUP,len(bars))]
    recorded={}
    for key in FAMILY_KEYS:
        held=False;seq=[]
        for sig in decision:
            entry,exit_=sig[key]
            action="HOLD"
            if held and exit_:
                held=False;action="SELL"
            elif not held and entry:
                held=True;action="BUY"
            seq.append(action)
        recorded[key]=tuple(seq)
    recorded["BUY_HOLD"]=("BUY",)+("HOLD",)*(EVALUATION-1)
    recorded["CASH"]=("HOLD",)*EVALUATION
    return recorded


def number(v):
    f=float(v)
    if not math.isfinite(f):
        raise Error("Numerical replay exceeds finite reporting range")
    return round(f,6)


def simulate(bars,seq,rate,*,detail=False):
    if len(bars)!=EVALUATION or len(seq)!=EVALUATION or not D(0)<=rate<D(1):
        raise Error("Replay scope differs")
    cash,qty,peak,dd=CAPITAL,D(0),CAPITAL,D(0)
    entries=closed=invested=0
    path=[]
    gross_cost=D(0)
    for bar,action in zip(bars,seq):
        op,cl=bar[1],bar[4]
        if action=="BUY":
            if qty or cash<=0:raise Error("Invalid modeled buy")
            qty=cash/(op*(1+rate))
            gross_cost+=qty*op*rate
            cash=D(0);entries+=1
        elif action=="SELL":
            if not qty:raise Error("Invalid modeled sell")
            gross_cost+=qty*op*rate
            cash=qty*op*(1-rate);qty=D(0);closed+=1
        elif action!="HOLD":raise Error("Unknown action")
        invested+=bool(qty)
        mark=cash+qty*cl*(1-rate)
        if not mark.is_finite() or mark<=0:raise Error("Invalid modeled equity")
        peak=max(peak,mark)
        dd=max(dd,(peak-mark)/peak)
        if detail:path.append((bar[0],number(mark)))
    return {"end_equity":number(mark),"return_pct":number((mark/CAPITAL-1)*100),
            "drawdown_pct":number(dd*100),"entries":entries,"closed_trades":closed,
            "invested_pct":number(D(invested)*100/EVALUATION),"open_position":bool(qty),
            "realized_friction_usd":number(gross_cost)}, path


def evaluate(asset,bars):
    with localcontext() as ctx:
        ctx.prec=50
        seqs=actions(bars)
        bps=tuple(D(t)/10000 for t in COST_BPS[x.ASSETS[asset]])
        modeled={}
        for key,seq in seqs.items():
            gross,_=simulate(bars[WARMUP:],seq,D(0))
            base,base_path=simulate(bars[WARMUP:],seq,bps[0],detail=True)
            stress,stress_path=simulate(bars[WARMUP:],seq,bps[1],detail=True)
            modeled[key]={"family":key,"name":LABELS[key],"type":"CONTROL" if key in CONTROLS else "EXPERIMENTAL",
                          "gross_pct":gross["return_pct"],"base":base,"stress":stress,
                          "base_path":base_path,"stress_path":stress_path,
                          "action_digest":x.digest(seq)}
        # Compare only matched same-asset evaluation window, scenario and valuation.
        for key,row in modeled.items():
            row["base_vs_hold_pp"]=round(row["base"]["return_pct"]-modeled["BUY_HOLD"]["base"]["return_pct"],6)
            row["stress_vs_hold_pp"]=round(row["stress"]["return_pct"]-modeled["BUY_HOLD"]["stress"]["return_pct"],6)
        return list(modeled.values())


def run(market,*,clock=x.utc_now,access=lambda:True):
    begin=x.stamp(clock());timer=time.monotonic()
    def guard():
        if not access():raise Error("Research access changed")
        if time.monotonic()-timer>MAX_SECONDS:raise Error("Pilot time budget elapsed")
    guard()
    if begin<ANCHOR:raise Error("Frozen window not yet eligible")
    identity=market.identity()
    cutoff,crypto=x.boundaries(ANCHOR)
    if (crypto[0],crypto[-1])!=(CRYPTO_FIRST,CRYPTO_LAST):raise Error("Crypto frozen window differs")
    lo,hi=cutoff-timedelta(days=x.CALENDAR_DAYS),cutoff+timedelta(days=7)
    equity=None;calendar_reason=None
    try:
        equity=x.calendar_dates(market.calendar(lo,hi),lo,hi,cutoff)
        if (equity[0],equity[-1])!=(EQUITY_FIRST,EQUITY_LAST):
            equity=None;raise Error("Exchange calendar differs from frozen first/last dates")
    except Error as exc:calendar_reason=str(exc)
    # Read each manifest asset once through the same Step197 validation gate.
    scopes=[]
    for asset,group in x.ASSETS.items():
        guard()
        days=crypto if group=="Crypto" else equity
        if days is None:
            r=x.asset_shell(asset);r["reason"]="Frozen exchange calendar not verified"
            scopes.append({"asset":asset,"class":group,"coverage":r,"state":"UNAVAILABLE","data_digest":None,"results":[]})
            continue
        cap=Capture(market,asset)
        coverage=x.inspect_asset(cap,asset,days)
        scope={"asset":asset,"class":group,"coverage":coverage,"state":coverage["state"],
               "data_digest":None,"results":[],"evaluation_first":None,"evaluation_last":None}
        if coverage["state"]=="DATA_READY":
            try:
                bars=normalize(cap.rows,asset,days)
                scope["data_digest"]=tape_digest(bars)
                scope["results"]=evaluate(asset,bars)
                scope.update(state="EVALUATED",evaluation_first=bars[WARMUP][0],evaluation_last=bars[-1][0])
            except (Error,ArithmeticError,ValueError,OverflowError):
                scope.update(state="REPLAY_WITHHELD",reason="Validated bars could not produce bounded replay",results=[])
        scopes.append(scope)
    guard()
    if market.identity()!=identity:raise Error("Paper identity changed")
    guard()
    done=x.stamp(clock())
    if done<begin or done-begin>timedelta(seconds=MAX_SECONDS+20):raise Error("Invalid pilot clock or time budget")
    counts=market.counts
    evaluated=sum(s["state"]=="EVALUATED" for s in scopes)
    scope_digest=evaluation_digest(scopes)
    report=dict(plan(),mode="evaluate",status="COMPLETE" if evaluated==len(scopes) else "REVIEW_REQUIRED",
                inspected_assets=len(scopes),evaluated_assets=evaluated,
                withheld_assets=sum(s["state"] in ("WITHHELD","REPLAY_WITHHELD") for s in scopes),
                unavailable_assets=sum(s["state"]=="UNAVAILABLE" for s in scopes),
                evaluated_hypotheses=evaluated*len(FAMILIES),evaluated_controls=evaluated*len(CONTROLS),
                market_history_gets=counts["stocks"]+counts["crypto"],calendar_gets=counts["calendar"],identity_gets=counts["identity"],
                calendar="VERIFIED" if equity else "UNAVAILABLE",calendar_reason=calendar_reason,
                started=begin.isoformat(),finished=done.isoformat(),scopes=scopes,evaluation_digest=scope_digest)
    if report["market_history_gets"]>x.MAX_HISTORY_GETS or report["calendar_gets"]!=1 or report["identity_gets"]!=2:
        raise Error("Unexpected provider request count")
    report["report_digest"]=x.digest(report)
    return report


def evaluation_digest(scopes):
    return x.digest([{**s,"coverage":{k:v for k,v in s["coverage"].items() if k!="page_count"}} for s in scopes])


def valid_report(r,now=None):
    if not isinstance(r,dict) or r.get("mode")!="evaluate" or r.get("policy_id")!=POLICY_ID or r.get("plan_id")!=PLAN_ID:return False
    try:
        age=x.stamp(now if now is not None else x.utc_now())-x.bar_stamp(r["finished"])
        return (timedelta(0)<=age<=timedelta(seconds=CACHE_SECONDS) and
                evaluation_digest(r["scopes"])==r["evaluation_digest"] and
                x.digest({k:v for k,v in r.items() if k!="report_digest"})==r["report_digest"])
    except (TypeError,ValueError,KeyError,Error):return False


def summary(r):
    lines=["# Step 198 · Multi-asset historical research pilot","",
           f"**{r['status']}** · {r['mode']} · Execution DISABLED",
           f"Frozen 12 assets / 72 hypotheses / 24 matched controls · 40 warmup + 80 evaluation bars per asset",
           f"Equity/ETF: {EQUITY_FIRST} to {EQUITY_LAST}; crypto: {CRYPTO_FIRST} to {CRYPTO_LAST}",
           f"History GETs: {r['market_history_gets']}/{x.MAX_HISTORY_GETS} · Calendar GETs: {r['calendar_gets']} · Identity GETs: {r['identity_gets']}",
           "Zero database writes, registrations, broker orders or LLM calls. No strategy qualification.",""]
    if r["mode"]=="evaluate":
        lines += [f"Evaluated assets: {r['evaluated_assets']}/12 · Hypotheses: {r['evaluated_hypotheses']}/72 · Controls: {r['evaluated_controls']}/24 · Withheld: {r['withheld_assets']} · Unavailable: {r['unavailable_assets']}",
                  "", "| Asset | Coverage | Pilot state | Hypotheses | Evaluation range |","|---|---|---|---:|---|"]
        for s in r["scopes"]:
            c=s["coverage"]
            n="—" if c["valid"] is None else f"{c['valid']}/120"
            period=f"{s['evaluation_first']} to {s['evaluation_last']}" if s["results"] else "—"
            lines.append(f"| {s['asset']} | {n} | {s['state']} | {len(FAMILIES) if s['results'] else 0} | {period} |")
        lines += ["","## Matched scope results","",
                  "| Asset | Family | Gross % | Base net % | Stress net % | Stress vs hold pp | Stress drawdown % | Closed trades |",
                  "|---|---|---:|---:|---:|---:|---:|---:|"]
        for s in r["scopes"]:
            for row in s["results"]:
                a,b=row["base"],row["stress"]
                lines.append(f"| {s['asset']} | {row['name']} | {row['gross_pct']:.3f} | {a['return_pct']:.3f} | {b['return_pct']:.3f} | {row['stress_vs_hold_pp']:.3f} | {b['drawdown_pct']:.3f} | {b['closed_trades']} |")
        lines += ["", "Evaluation digest: "+r["evaluation_digest"],"Receipt digest: "+r["report_digest"]]
    lines += ["","Descriptive reused-history pilot only. No rankings across unmatched assets, no independent validation, no profitability or qualification claim. Fractional independent long/flat USD1,000 models; illustrative proportional costs, adjusted equity history and daily marks, not executable prices or intraday risk."]
    return "\n".join(lines)+"\n"


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--mode",choices=("dry_run","evaluate"),default="dry_run")
    p.add_argument("--output",help="Optional local JSON receipt path")
    args=p.parse_args()
    access=lambda:all(os.environ.get(k)=="OFF" for k in ("ALPACA_PAPER_MANUAL_EXECUTION","ALPACA_PAPER_SUPERVISED_EXECUTION"))
    if args.mode=="dry_run":r=plan()
    else:
        if not access():raise Error("Both execution flags must explicitly be OFF")
        r=run(x.Market(os.environ.get("ALPACA_PAPER_API_KEY"),os.environ.get("ALPACA_PAPER_SECRET_KEY"),access=access),access=access)
    if args.output:
        raw=json.dumps(r,indent=2,allow_nan=False).encode("utf-8")
        if len(raw)>4_000_000:raise Error("Receipt exceeds local artifact bound")
        with open(args.output,"wb") as f:f.write(raw)
    # Keep the CLI job log compact, with full scalar metrics but no path arrays.
    print(json.dumps({**r,"scopes":[{**s,"results":[{k:v for k,v in row.items() if not k.endswith("_path")} for row in s["results"]]} for s in r["scopes"]]} if "scopes" in r else r,indent=2))
    path=os.environ.get("GITHUB_STEP_SUMMARY")
    if path:
        with open(path,"a",encoding="utf-8") as f:f.write(summary(r))
    return 0


if __name__=="__main__":
    try:raise SystemExit(main())
    except Error as exc:raise SystemExit(str(exc)) from None
