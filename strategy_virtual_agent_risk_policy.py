"""Step235: versioned, deterministic fictional risk-control policy.

Reuses Step7/14 PAPER TEST limits; never treats a modeled research return
or a Step234 selection as authority. No account access, price lookup, AI,
order construction, persistence or execution. All snapshots are explicitly
fictional. Live/paper execution integration is deliberately absent.
"""
from __future__ import annotations

from datetime import datetime, timedelta, timezone
from decimal import Decimal, DecimalException, localcontext
import hashlib
import json
import re
from copy import deepcopy

D=Decimal
VERSION="STEP235_AGENT_RISK_POLICY_V1"
AUTHORITY="FICTIONAL_RISK_POLICY_ONLY"
SOURCE="FICTIONAL_TEST_ONLY"
MAX_NUMBER=D("1000000000000")
MAX_ROWS=500
MAX_BYTES=1000000
# Exact values copied from the existing Step7/14 paper TEST policy. They are
# compatibility constraints, not an investment recommendation or live sizing.
LIMITS={
    "order_dollar_cap":"1000","order_equity_cap":"0.01",
    "symbol_equity_cap":"0.05","gross_equity_cap":"0.20",
    "buy_reserve":"0.01","min_buy_value":"1",
    "crypto_related_cap":"0.10","equity_change_brake":"0.02",
    "reconcile_tolerance":"0.001","reconcile_min_usd":"1",
    "snapshot_seconds":300,"max_slots":4,"macro_slots":1,"swing_slots":3,
    "crypto_proxies":["COIN","IBIT","MSTR"],
    "core_assets":["AAPL","AMZN","BTC/USD","DIS","ETH/USD","GLD","LINK/USD","MSFT","NVDA","QQQ","SOL/USD","SPY","TSLA","XRP/USD"],
    "sleeves":["Macro BTC","Swing"],
}
LIMIT_LABELS={
    "order_dollar_cap":("Per-buy dollar ceiling","$1,000"),
    "order_equity_cap":("Per-buy equity ceiling","1% of equity (lower of both ceilings)"),
    "symbol_equity_cap":("Single-asset marked exposure","5% of equity"),
    "gross_equity_cap":("Gross long exposure / minimum cash reserve","20% maximum / 80% minimum cash after buffer"),
    "buy_reserve":("Cash affordability buffer","1% of proposed buy value"),
    "min_buy_value":("Minimum hypothetical buy","$1"),
    "crypto_related_cap":("Crypto-related concentration","10% of equity"),
    "equity_change_brake":("Broker last-equity comparison brake","Block at −2% or worse; not peak drawdown"),
    "reconcile_tolerance":("Cash + marked holdings reconciliation","Greater of $1 or 0.10% of equity"),
    "snapshot_seconds":("Maximum source age from read start","300 seconds"),
    "max_slots":("Simultaneous hypothetical allocations","Four: one Macro BTC, three Swing"),
}
CHECKS={
    "policy":"Existing policy identity matches",
    "snapshot":"Fictional snapshot schema and source",
    "freshness":"Snapshot freshness and clock ordering",
    "account":"Positive USD equity and nonnegative cash-only balances",
    "restrictions":"Account active / USD / explicit unrestricted flags",
    "open_orders":"Explicit zero open orders",
    "holdings":"Complete positive long-only inventory, no duplicates",
    "reconcile":"Cash + marked holdings reconciles to equity",
    "equity_brake":"Prior-equity baseline and equity-change brake",
    "request":"Explicit bounded long-only hypothetical buy batch",
    "crypto_permission":"Crypto permission where proposed",
    "per_buy":"Every buy inside lower dollar/equity ceiling",
    "unique_assets":"No repeated buy asset across sleeves",
    "capacity":"Buffered batch within cash-only capacity",
    "reserve":"Minimum post-reservation cash",
    "gross":"Aggregate marked exposure",
    "single_asset":"All projected assets within concentration limit",
    "cluster":"Direct crypto and listed proxy concentration",
    "sleeves":"Active sleeve envelopes incl. existing unassigned holdings",
}
POLICY={"version":VERSION,"authority":AUTHORITY,"execution":"DISABLED",
        "applicable_to":"FICTIONAL_LONG_ONLY_BUY_BATCHES","limits":LIMITS,"checks":CHECKS,
        "cash_floor":"1 - gross equity cap","sleeve_rule":"Existing unassigned holdings consume each active sleeve conservatively; gross counted once",
        "crypto_group":"Direct crypto, IBIT, COIN and MSTR; not fund look-through",
        "brake_basis":"Prior-equity comparison only, not cash-flow-adjusted daily P&L or peak drawdown",
        "unknown":"Fail closed; no implicit zero on missing data; no resizing, partial acceptance, selling or forced liquidation",
        "risk_pass":"Within fictional policy only; no current market or execution authority",
        "not_implemented":["actual account evidence","quotes and asset tradability","position ownership","peak-equity history",
                           "persisted stop state","order submission and reconciliation"]}
def canonical(obj):
    b=json.dumps(obj,sort_keys=True,separators=(",",":"),ensure_ascii=True,allow_nan=False).encode()
    if len(b)>MAX_BYTES:raise ValueError("Fictional risk payload exceeds bounds")
    return b

def digest(obj):return hashlib.sha256(canonical(obj)).hexdigest()

POLICY_ID=digest(POLICY)

def source_profile(*,order_dollar_cap,order_equity_cap,symbol_equity_cap,gross_equity_cap,buy_reserve,min_buy_value,
                   crypto_related_cap,equity_change_brake,reconcile_tolerance,snapshot_seconds,crypto_proxies,core_assets,sleeves):
    """Capture existing app constants without calling any trading path."""
    v=locals().copy()
    for k in ("order_dollar_cap","order_equity_cap","symbol_equity_cap","gross_equity_cap","buy_reserve","min_buy_value",
              "crypto_related_cap","equity_change_brake","reconcile_tolerance"):
        v[k]=str(v[k])
    v.update(reconcile_min_usd="1",max_slots=4,macro_slots=1,swing_slots=3,
             crypto_proxies=sorted(crypto_proxies),core_assets=sorted(core_assets),sleeves=list(sleeves))
    return v

def matches_profile(profile):
    try:return canonical(profile)==canonical(LIMITS) and digest(POLICY)==POLICY_ID
    except (TypeError,ValueError):return False

def _num(v,places=12):
    if not isinstance(v,str) or len(v)>32 or re.fullmatch(r"[+-]?(?:0|[1-9][0-9]*)(?:\.[0-9]+)?",v) is None:
        return None
    try:
        d=D(v)
        if not d.is_finite() or abs(d)>MAX_NUMBER or d.as_tuple().exponent < -places:return None
        return d
    except (DecimalException,ValueError):return None

def _stamp(s):
    if not isinstance(s,str) or len(s)>40:raise ValueError("Invalid simulation timestamp")
    t=datetime.fromisoformat(s)
    if t.tzinfo is None or t.utcoffset()!=timedelta(0):raise ValueError("UTC timestamps required")
    return t.astimezone(timezone.utc)

def _sym(symbol,kind):
    if not isinstance(symbol,str) or not re.fullmatch(r"[A-Z0-9.\-/]{1,32}",symbol):return None
    if kind=="crypto":
        if re.fullmatch(r"[A-Z0-9]{1,25}(?:/)?USD",symbol) is None:return None
        return symbol.replace("/","")
    if kind=="us_equity" and "/" not in symbol:return symbol
    return None

def _cluster(ident):
    kind,symbol=ident
    return kind=="crypto" or (kind=="us_equity" and symbol in LIMITS["crypto_proxies"])

def _fields(obj,keys):return isinstance(obj,dict) and set(obj)==set(keys)
def _dec(x):return format(x,"f") if x is not None else None

def evaluate(snapshot,request,*,as_of_utc,profile):
    """Evaluate a fictional snapshot and explicit hypothetical buy request.

    Inputs are strict JSON objects using decimal strings, not broker data.
    All checks are three-valued. Any blocked or unevaluated required check
    prevents a within-limits result. Empty requests never grant permission.
    """
    checks={k:{"state":"UNKNOWN","detail":"Prerequisite unavailable"} for k in CHECKS}
    def check(k,ok,detail):checks[k]={"state":"PASS" if ok else "BLOCK","detail":detail};return bool(ok)
    def done(metrics=None,positions=None,n=None):
        blocked=sum(x["state"]=="BLOCK" for x in checks.values())
        unknown=sum(x["state"]=="UNKNOWN" for x in checks.values())
        state="SIMULATION_BLOCKED" if blocked or unknown else "SIMULATION_IDLE" if n==0 else "SIMULATION_WITHIN_LIMITS"
        return {"version":VERSION,"policy_id":POLICY_ID,"source":SOURCE,"authority":AUTHORITY,
                "execution":"DISABLED","state":state,"checks":deepcopy(checks),"metrics":metrics,
                "projected_positions":positions or [],"requested_slots":n,
                "passed_checks":len(checks)-blocked-unknown,"blocked_checks":blocked,"unknown_checks":unknown,
                "paper_qualified":0,"live_qualified":0,"broker_orders":0,"broker_reads":0,"database_writes":0,"llm_calls":0}
    if not check("policy",matches_profile(profile),"Step7/14 constant profile must exactly match the frozen test policy"):
        return done()
    try:
        canonical(snapshot);canonical(request)
    except (ValueError,TypeError,RecursionError):
        check("snapshot",False,"Malformed or oversized fictional inputs");return done()
    if not check("snapshot",_fields(snapshot,("source","started_utc","finished_utc","account","positions","open_order_count")) and snapshot.get("source")==SOURCE,
                 "Only explicitly fictional, normalized snapshots accepted"):
        return done()
    try:
        start,finish,now=map(_stamp,(snapshot["started_utc"],snapshot["finished_utc"],as_of_utc))
        fresh=start<=finish<=now and now-start<=timedelta(seconds=LIMITS["snapshot_seconds"])
    except (ValueError,TypeError,OverflowError):fresh=False
    if not check("freshness",fresh,"Ordered UTC read timestamps; source start at most 300 seconds old"):return done()
    account=snapshot["account"]
    account_fields=("equity","cash","non_marginable_buying_power","last_equity","status","currency","account_blocked",
                    "trading_blocked","trade_suspended_by_user","crypto_status")
    if not _fields(account,account_fields):
        check("account",False,"All normalized account fields required");return done()
    equity,cash,bp,prior=(_num(account[k]) for k in ("equity","cash","non_marginable_buying_power","last_equity"))
    if not check("account",equity is not None and equity>0 and cash is not None and cash>=0 and bp is not None and bp>=0,
                 "Positive equity and nonnegative cash / non-marginable buying power required"):return done()
    check("restrictions",account["status"]=="ACTIVE" and account["currency"]=="USD" and
          all(account[k] is False for k in ("account_blocked","trading_blocked","trade_suspended_by_user")),
          "USD, active, each restriction explicitly false")
    pending=snapshot["open_order_count"]
    check("open_orders",type(pending) is int and pending==0,"Pending or unknown orders block a new-risk simulation")
    pos=snapshot["positions"]
    by_asset={}
    if not isinstance(pos,list) or len(pos)>MAX_ROWS:
        check("holdings",False,"Inventory missing or exceeds fixture bounds");return done()
    for row in pos:
        if not _fields(row,("asset_class","symbol","side","qty","qty_available","market_value")):break
        kind=row["asset_class"];symbol=_sym(row["symbol"],kind)
        qty,avail,value=(_num(row[k]) for k in ("qty","qty_available","market_value"))
        if (symbol is None or row["side"]!="long" or qty is None or qty<=0 or avail is None or not 0<=avail<=qty or value is None or value<=0 or (kind,symbol) in by_asset):break
        by_asset[kind,symbol]=value
    if not check("holdings",len(by_asset)==len(pos),"Every position, including off-watchlist holdings, has a unique positive long mark"):return done()
    if not _fields(request,("macro_pct","buys")):
        check("request",False,"Exact fictional allocation schema required");return done()
    pct=request["macro_pct"];buys=request["buys"]
    if type(pct) is not int or not 0<=pct<=20 or not isinstance(buys,list) or len(buys)>LIMITS["max_slots"]:
        check("request",False,"Illustrative macro envelope 0–20 whole percent, at most four slots");return done()
    rows=[]
    for r in buys:
        if not _fields(r,("sleeve","symbol","budget_usd")):break
        sleeve,symbol=r["sleeve"],r["symbol"]
        budget=_num(r["budget_usd"],2)
        if (sleeve not in LIMITS["sleeves"] or not isinstance(symbol,str) or
            (sleeve=="Macro BTC" and symbol!="BTC/USD") or (sleeve=="Swing" and symbol not in LIMITS["core_assets"]) or
            budget is None or budget<=0 or budget>D("1000000")):break
        kind="crypto" if "/" in symbol else "us_equity"
        rows.append((sleeve,(kind,_sym(symbol,kind)),budget))
    if not check("request",len(rows)==len(buys) and sum(r[0]=="Macro BTC" for r in rows)<=LIMITS["macro_slots"] and
                 sum(r[0]=="Swing" for r in rows)<=LIMITS["swing_slots"],"Only explicit positive buy budgets; one macro BTC and three core swing slots"):
        return done()
    L=lambda k:D(LIMITS[k])
    with localcontext() as ctx:
        ctx.prec=60
        gross=sum(by_asset.values(),D(0))
        total=sum((v for _,_,v in rows),D(0))
        discrepancy=cash+gross-equity
        check("reconcile",abs(discrepancy)<=max(L("reconcile_min_usd"),equity*L("reconcile_tolerance")),
              "Absolute discrepancy within greater of $1 or 0.10% equity")
        # Compare without division to make the exact -2% edge deterministic.
        delta=(equity/prior-1) if prior is not None and prior>0 else None
        check("equity_brake",delta is not None and equity>prior*(1-L("equity_change_brake")),
              "Blocked if equity is at least 2% below prior equity, or prior baseline missing")
        cap=min(L("order_dollar_cap"),equity*L("order_equity_cap"))
        check("crypto_permission",not any(ident[0]=="crypto" for _,ident,_ in rows) or account["crypto_status"]=="ACTIVE",
              "Explicit crypto status required for a proposed crypto buy")
        check("per_buy",all(L("min_buy_value")<=v<=cap for _,_,v in rows),"Every slot meets both ceilings and minimum")
        check("unique_assets",len({ident for _,ident,_ in rows})==len(rows),"No repeated proposed asset, even across sleeves")
        after=dict(by_asset);added={};sleeves={s:D(0) for s in LIMITS["sleeves"]}
        for sleeve,ident,value in rows:
            after[ident]=after.get(ident,D(0))+value
            added[ident]=added.get(ident,D(0))+value;sleeves[sleeve]+=value
        cash_needed=total*(1+L("buy_reserve"))
        cash_after=cash-cash_needed
        gross_after=gross+total
        cluster=sum((v for ident,v in by_asset.items() if _cluster(ident)),D(0))
        cluster_after=sum((v for ident,v in after.items() if _cluster(ident)),D(0))
        floor=equity*(1-L("gross_equity_cap"));gross_cap=equity*L("gross_equity_cap")
        symbol_cap=equity*L("symbol_equity_cap");cluster_cap=equity*L("crypto_related_cap")
        check("capacity",cash_needed<=min(cash,bp),"Entire batch including buffer fits usable cash-only capacity")
        check("reserve",cash_after>=floor,"Cash after buffer stays at or above 80% of equity")
        check("gross",gross_after<=gross_cap,"Entire projected gross long book at or below 20% of equity")
        check("single_asset",max(after.values(),default=D(0))<=symbol_cap,"All existing and proposed assets at or below 5%")
        check("cluster",cluster_after<=cluster_cap,"Direct crypto + selected proxies at or below 10%")
        budgets={"Macro BTC":equity*D(pct)/100,"Swing":equity*(L("gross_equity_cap")-D(pct)/100)}
        check("sleeves",all(not sleeves[s] or gross+sleeves[s]<=budgets[s] for s in sleeves),
              "Unassigned existing gross consumes each active sleeve envelope without double counting total gross")
        vals=dict(equity=equity,cash=cash,cash_after=cash_after,cash_needed=cash_needed,cash_capacity=min(cash,bp),
                  cash_floor=floor,gross=gross,gross_after=gross_after,gross_cap=gross_cap,symbol_cap=symbol_cap,crypto=cluster,
                  crypto_after=cluster_after,cluster_cap=cluster_cap,per_buy_cap=cap,total=total,delta_pct=delta*100 if delta is not None else None,
                  reconciliation_difference=discrepancy,macro_budget=budgets["Macro BTC"],swing_budget=budgets["Swing"])
        projections=[{"asset_class":ident[0],"symbol":ident[1],"current":_dec(by_asset.get(ident,D(0))),
                      "added":_dec(added.get(ident,D(0))),"projected":_dec(v),"limit":_dec(symbol_cap),
                      "crypto_related":_cluster(ident)} for ident,v in sorted(after.items())]
        return done({k:_dec(v) for k,v in vals.items()},projections,len(rows))

# Fixed reproducible fixtures, not today's prices, positions or account.
FIXTURE_NOW="2026-01-01T12:00:00+00:00"
def _holding(symbol,value,kind="us_equity",**kw):
    return dict(symbol=symbol,asset_class=kind,side="long",qty="1",qty_available="1",market_value=str(value),**kw)

def _snapshot(positions=(),**account_updates):
    cash=D("100000")-sum((D(x["market_value"]) for x in positions),D(0))
    account=dict(equity="100000",cash=str(cash),non_marginable_buying_power=str(cash),last_equity="100000",
                 status="ACTIVE",currency="USD",account_blocked=False,trading_blocked=False,trade_suspended_by_user=False,crypto_status="ACTIVE")
    account.update(account_updates)
    return dict(source=SOURCE,started_utc="2026-01-01T11:59:59+00:00",finished_utc=FIXTURE_NOW,
                account=account,positions=deepcopy(list(positions)),open_order_count=0)

def _request(*rows,macro=10):
    return dict(macro_pct=macro,buys=[dict(sleeve=s,symbol=x,budget_usd=str(v)) for s,x,v in rows])

def scenarios():
    """Independent fresh fixtures each call; never accept imported results."""
    macro=("Macro BTC","BTC/USD","500")
    swing=("Swing","DIS","500")
    duo=_request(macro,swing)
    examples=[]
    def add(k,title,s,r,state="SIMULATION_BLOCKED",blocks=(),note=""):
        examples.append(dict(id=k,title=title,snapshot=deepcopy(s),request=deepcopy(r),expected=state,expected_blocks=list(blocks),note=note))
    add("BASE","Within-limits test batch",_snapshot(),duo,"SIMULATION_WITHIN_LIMITS",note="Fictional $100,000 equity, two $500 proposals.")
    add("IDLE","Empty research activity",_snapshot(),_request(),"SIMULATION_IDLE",note="No proposed buys; no default selection or trade.")
    add("ORDER_DOLLAR","Per-buy ceiling exceeded",_snapshot(),_request(("Swing","DIS","1000.01")),blocks=("per_buy",))
    add("ORDER_BOUNDARY","Exact order cap",_snapshot(),_request(("Swing","DIS","1000")),"SIMULATION_WITHIN_LIMITS")
    add("EQUITY_CAP","Smaller equity-scaled ceiling",_snapshot(equity="50000",cash="50000",non_marginable_buying_power="50000",last_equity="50000"),
        _request(("Swing","DIS","500.01")),blocks=("per_buy",))
    add("DUPLICATE","Repeated asset across sleeves",_snapshot(),_request(macro,("Swing","BTC/USD","500")),blocks=("unique_assets",))
    add("SINGLE","Existing asset + proposed concentration",_snapshot([_holding("DIS",4800)]),_request(swing),blocks=("single_asset",))
    add("CRYPTO_CLUSTER","Crypto and listed proxy concentration",_snapshot([_holding("BTCUSD",4000,"crypto"),_holding("IBIT",4000),_holding("MSTR",1900)]),
        _request(("Swing","ETH/USD","500")),blocks=("cluster",))
    add("GROSS_RESERVE","Full long book / cash floor",_snapshot([_holding(f"ZZ{i}",5000) for i in range(4)]),
        _request(("Swing","DIS","1")),blocks=("gross","reserve"))
    add("CAPACITY","Insufficient non-marginable buying power",_snapshot(non_marginable_buying_power="999"),duo,blocks=("capacity",))
    add("BUFFER","Cash-only capacity fails after buffer",_snapshot(non_marginable_buying_power="1005"),duo,blocks=("capacity",))
    add("SLEEVE","Unassigned holdings consume active sleeve",_snapshot([_holding("AAPL",4000)]),_request(macro,macro=4),blocks=("sleeves",))
    # 98,000/100,000 is the exact decrement boundary, with cash reconciliation.
    add("BRAKE","Equity change exactly −2%",_snapshot(equity="98000",cash="98000",non_marginable_buying_power="98000"),duo,blocks=("equity_brake",))
    add("BASELINE","Prior equity unavailable",_snapshot(last_equity=None),duo,blocks=("equity_brake",))
    add("RECONCILE","Unreconciled cash and holdings",_snapshot(cash="99899"),duo,blocks=("reconcile",))
    add("RESTRICTED","Trading restriction set",_snapshot(trading_blocked=True),duo,blocks=("restrictions",))
    add("CRYPTO_PERMISSION","Crypto permission unavailable",_snapshot(crypto_status=None),duo,blocks=("crypto_permission",))
    s=_snapshot();s["open_order_count"]=1
    add("OPEN_ORDERS","Existing open order",s,duo,blocks=("open_orders",))
    s=_snapshot();s["open_order_count"]=None
    add("UNKNOWN_ORDERS","Unknown open-order count",s,duo,blocks=("open_orders",))
    s=_snapshot();s["started_utc"]="2026-01-01T11:54:59+00:00"
    add("STALE","Read started 301 seconds earlier",s,duo,blocks=("freshness",))
    s=_snapshot([_holding("AAPL",1000)]);s["positions"][0]["side"]="short"
    add("SHORT","Short inventory not supported",s,duo,blocks=("holdings",))
    s=_snapshot([_holding("BTCUSD",100,"crypto"),_holding("BTC/USD",100,"crypto")])
    add("HOLDING_DUPLICATE","Duplicate normalized holdings",s,duo,blocks=("holdings",))
    s=_snapshot();s["positions"]=None
    add("MISSING_HOLDINGS","Holdings not returned",s,duo,blocks=("holdings",))
    s=_snapshot();s["account"]["equity"]=None
    add("MISSING_EQUITY","Equity unknown",s,duo,blocks=("account",))
    add("INVALID_REQUEST","Unsupported proposed asset",_snapshot(),_request(("Swing","IBIT","500")),blocks=("request",))
    s=_snapshot();s["source"]="UNVERIFIED"
    add("SOURCE","Wrong snapshot source",s,duo,blocks=("snapshot",))
    return examples

def report(profile):
    """Re-run fixed fictional fixtures; never store or trust a prior result."""
    verified=matches_profile(profile)
    rows=[]
    if verified:
        for f in scenarios():
            r=evaluate(f["snapshot"],f["request"],as_of_utc=FIXTURE_NOW,profile=profile)
            blockers=[k for k,x in r["checks"].items() if x["state"]=="BLOCK"]
            ok=r["state"]==f["expected"] and set(f["expected_blocks"])<=set(blockers)
            if f["expected"]!="SIMULATION_BLOCKED":ok=ok and r["passed_checks"]==len(CHECKS)
            rows.append({"id":f["id"],"title":f["title"],"note":f["note"],"expected":f["expected"],
                         "expected_blocks":f["expected_blocks"],"verified":ok,"result":r})
        # Exercise fail-closed policy mismatch without changing real policy.
        wrong=deepcopy(profile);wrong["gross_equity_cap"]="0.21"
        f=scenarios()[0];r=evaluate(f["snapshot"],f["request"],as_of_utc=FIXTURE_NOW,profile=wrong)
        rows.append(dict(id="POLICY_DRIFT",title="Policy identity mismatch",note="Deliberately altered fictional profile.",expected="SIMULATION_BLOCKED",
                         expected_blocks=["policy"],verified=r["state"]=="SIMULATION_BLOCKED" and r["checks"]["policy"]["state"]=="BLOCK",result=r))
    total=len(scenarios())+1
    return dict(version=VERSION,policy_id=POLICY_ID,policy=deepcopy(POLICY),profile_verified=verified,
                scenario_count=total,tests_passed=sum(x["verified"] for x in rows),
                tests_blocked=sum(x["result"]["state"]=="SIMULATION_BLOCKED" for x in rows),
                cases=rows,check_coverage={k:{"pass":sum(x["result"]["checks"][k]["state"]=="PASS" for x in rows),
                                              "block":sum(x["result"]["checks"][k]["state"]=="BLOCK" for x in rows),
                                              "unknown":sum(x["result"]["checks"][k]["state"]=="UNKNOWN" for x in rows)} for k in CHECKS},
                authority=AUTHORITY,execution="DISABLED",paper_qualified=0,live_qualified=0,broker_orders=0,broker_reads=0,database_writes=0,llm_calls=0)
