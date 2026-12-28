"""Step199: immutable, explicitly registered expansion cohort. No capture/orders.

The Step198 evaluation digest is supplied by the operator from the verified
workflow summary. Re-evaluate the same bounded, frozen window and match that
digest before any single registry insert. No performance-based selection.
"""
from datetime import datetime, timedelta, timezone
from urllib.parse import urlsplit
from urllib.request import Request, build_opener
import argparse
import json
import os
import re
import strategy_multi_asset_historical_pilot as h

x=h.x
VERSION="STEP199_MULTI_ASSET_PROSPECTIVE_REGISTRY_V1"
Error=x.PreflightError
HEX=re.compile(r"[a-f0-9]{64}")
EXCLUDED="AVAX/USD"
ASSETS=tuple(a for a in x.ASSETS if a!=EXCLUDED)
HORIZON=180
CAPITAL="1000"
CACHE_SECONDS=1800
# The Step198 screenshot/verified workflow reported all 11 other assets evaluated.
# All six families per enrolled asset are retained, regardless of returns.
POLICY={
    "version":VERSION,"source_policy_id":h.POLICY_ID,"source_plan_id":h.PLAN_ID,
    "source_gate":"Explicit operator Step198 evaluation digest; identical fresh fixed-window replay; exactly the 11 evaluated assets and withheld AVAX. No performance-based screening.",
    "assets":ASSETS,"excluded":{EXCLUDED:"Data quality withheld in completed Step198 pilot; no late addition"},
    "timeframe":"Daily","families":h.FAMILIES,"controls":h.CONTROLS,
    "capital_usd":CAPITAL,"cost_bps_per_side":h.COST_BPS,"horizon_bars":HORIZON,
    "genesis":"Independent flat USD1000 accounts; no inherited history or performance; no observed bars or completed trades.",
    "start":"UTC midnight two UTC dates after server registration; first full eligible provider Daily session label/open at or after boundary. All prior bars warmup only.",
    "signal":"Exactly Step198 signals on observations through i-2; 40 prior observations warmup including lag; flat or all-in long; no forced exits, no leverage or shorts.",
    "cost_model":"Exactly Step198 base/stress parallel proportional costs, cash zero yield, completed-close liquidation marks with hypothetical exit friction.",
    "data_rule":"Completed daily sessions, delayed adjusted SIP for stocks/ETFs, US UTC crypto. Exact ordered coverage, positive finite OHLCV, no duplicates/gaps, conservative publication buffer; future worker must retain observed input overlap and fail closed on revisions/corporate-action discontinuities, no synthetic repair or rewriting.",
    "review_rule":"Only after 180 completed observations per scope: positive stress net strictly above matched cash and passive, >=5 closed modeled trades, stress completed-mark drawdown <=25%, complete contiguous verified observations and no unresolved quality flags. Descriptive research review only; no paper qualification or promotion.",
    "authority":"DISABLED","registration_limit":1,"capture":"NOT_IMPLEMENTED_IN_STEP199",
}
POLICY_ID=x.digest(POLICY)
SPECS=tuple({"lane_id":x.digest({"policy":POLICY_ID,"asset":a,"family":k}),"asset":a,
             "class":x.ASSETS[a],"family":k,"name":h.LABELS[k],
             "kind":"CONTROL" if k in h.CONTROLS else "EXPERIMENTAL",
             "frame":"Daily","initial_equity_usd":CAPITAL}
            for a in ASSETS for k in h.FAMILY_KEYS+h.CONTROLS)
PLAN_ID=x.digest({"policy":POLICY_ID,"lanes":SPECS})
EXPERIMENTAL=sum(s["kind"]=="EXPERIMENTAL" for s in SPECS)
CONTROLS=len(SPECS)-EXPERIMENTAL


def hex_ok(v):
    return isinstance(v,str) and HEX.fullmatch(v) is not None


def parse_time(v):
    try:return x.bar_stamp(v)
    except (TypeError,ValueError,Error):raise Error("Invalid registry timestamp") from None


def boundary(registered):
    t=x.stamp(registered)
    return datetime.combine(t.date()+timedelta(days=2),datetime.min.time(),tzinfo=timezone.utc)


def validate_tapes(v):
    if not isinstance(v,dict) or set(v)!=set(ASSETS) or not all(hex_ok(d) for d in v.values()):
        raise Error("Source tape digest roster differs")
    return v


def validate_registry(v,ref):
    fields={"account_ref","version","policy_id","plan_id","source_plan_id","source_evaluation_digest",
            "source_report_digest","source_tapes","registered_at","not_before","authority"}
    if not isinstance(v,dict) or set(v)!=fields or v.get("account_ref")!=ref:
        raise Error("Registry schema or account differs")
    if (v["version"]!=VERSION or v["policy_id"]!=POLICY_ID or v["plan_id"]!=PLAN_ID
        or v["source_plan_id"]!=h.PLAN_ID or v["authority"]!="DISABLED"
        or not hex_ok(v["source_evaluation_digest"]) or not hex_ok(v["source_report_digest"])):
        raise Error("Registry policy/source differs")
    validate_tapes(v["source_tapes"])
    if parse_time(v["not_before"])!=boundary(parse_time(v["registered_at"])):
        raise Error("Registry start boundary differs")
    return v


def validate_snapshot(v,ref):
    if not hex_ok(ref) or not isinstance(v,dict) or set(v)!={"base_ready","plan_id","server_at","registry"}:
        raise Error("Registry read shape differs")
    if type(v["base_ready"]) is not bool or v["plan_id"]!=PLAN_ID:
        raise Error("Registry read policy differs")
    now=parse_time(v["server_at"])
    if v["registry"] is not None:
        validate_registry(v["registry"],ref)
        if not v["base_ready"] or parse_time(v["registry"]["registered_at"])>now:
            raise Error("Registry prerequisites or chronology invalid")
    return v


def pairs(rows):
    d={}
    for k,v in rows:
        if k in d:raise ValueError("Duplicate JSON key")
        d[k]=v
    return d


class RegistryStore:
    READ="strategy_multi_asset_prospective_read"
    REGISTER="strategy_multi_asset_prospective_register"
    def __init__(self,url,key,*,opener=None):
        try:u=urlsplit(str(url).strip())
        except ValueError:raise Error("Invalid server-only Supabase configuration") from None
        if (u.scheme!="https" or not u.hostname or u.username or u.password or u.query or u.fragment
            or u.path not in ("","/") or not isinstance(key,str) or not key.strip()):
            raise Error("Invalid server-only Supabase configuration")
        self.base=str(url).strip().rstrip("/")+"/rest/v1/rpc/"
        self.headers={"apikey":key,"Content-Type":"application/json","Accept":"application/json"}
        if not key.startswith("sb_"):self.headers["Authorization"]="Bearer "+key
        self.opener=opener or build_opener(x.NoRedirect())
    def call(self,name,args):
        fields={"p_account_ref"} if name==self.READ else {
            "p_account_ref","p_plan_id","p_source_plan_id","p_evaluation_digest","p_report_digest","p_source_tapes"}
        if name not in (self.READ,self.REGISTER) or set(args)!=fields or not hex_ok(args["p_account_ref"]):
            raise Error("Forbidden registry RPC")
        try:
            body=json.dumps(args,separators=(",",":"),allow_nan=False).encode()
            if len(body)>4096:raise ValueError()
            url=self.base+name
            req=Request(url,data=body,headers=self.headers,method="POST")
            with self.opener.open(req,timeout=15) as response:
                if response.geturl()!=url:raise ValueError()
                raw=response.read(32769)
            if len(raw)>32768:raise ValueError()
            out=json.loads(raw,object_pairs_hook=pairs,parse_constant=lambda _: (_ for _ in ()).throw(ValueError()))
            if not isinstance(out,dict):raise ValueError()
            return out
        except Exception:
            raise Error("Registry RPC unavailable or unconfirmed. Read persisted state before any retry.") from None
    def read(self,ref):
        return validate_snapshot(self.call(self.READ,{"p_account_ref":ref}),ref)
    def register(self,ref,source):
        validate_tapes(source["tapes"])
        if not hex_ok(source["evaluation_digest"]) or not hex_ok(source["report_digest"]):
            raise Error("Invalid source proof")
        return self.call(self.REGISTER,{"p_account_ref":ref,"p_plan_id":PLAN_ID,"p_source_plan_id":h.PLAN_ID,
            "p_evaluation_digest":source["evaluation_digest"],"p_report_digest":source["report_digest"],"p_source_tapes":source["tapes"]})


def checked_read(store,ref,clock):
    start=x.stamp(clock())
    v=validate_snapshot(store.read(ref),ref)
    end=x.stamp(clock())
    if end<start or not start-timedelta(seconds=120)<=parse_time(v["server_at"])<=end+timedelta(seconds=120):
        raise Error("Registry server clock differs")
    return v


def source_proof(report,expected,clock):
    if not hex_ok(expected) or not h.valid_report(report,now=clock()):
        raise Error("Fresh Step198 receipt verification failed")
    if report["evaluation_digest"]!=expected:
        return None
    if (report["execution"]!="DISABLED" or report["paper_qualified"]!=0 or
        report["registrations"]!=0 or report["database_writes"]!=0 or report["broker_orders"]!=0
        or report["evaluated_assets"]!=len(ASSETS) or report["evaluated_hypotheses"]!=EXPERIMENTAL
        or report["evaluated_controls"]!=CONTROLS or report["withheld_assets"]!=1 or report["unavailable_assets"]!=0):
        raise Error("Source cohort differs from the frozen eligibility roster")
    scopes=report["scopes"]
    if [s["asset"] for s in scopes]!=list(x.ASSETS):
        raise Error("Source scope roster differs")
    tapes={}
    for scope in scopes:
        asset=scope["asset"]
        if asset==EXCLUDED:
            if scope["state"]!="WITHHELD" or scope["results"] or scope["coverage"]["valid"]!=119 or scope["coverage"]["invalid"]!=1:
                raise Error("AVAX source withholding differs")
        else:
            if (scope["state"]!="EVALUATED" or scope["coverage"]["state"]!="DATA_READY"
                or scope["coverage"]["valid"]!=120 or [z["family"] for z in scope["results"]]!=list(h.FAMILY_KEYS+h.CONTROLS)):
                raise Error("Source evaluation incomplete")
            tapes[asset]=scope["data_digest"]
    return {"evaluation_digest":report["evaluation_digest"],"report_digest":report["report_digest"],"tapes":validate_tapes(tapes)}


class IdentityChecks:
    """Two independent paper-account GETs; source replay cannot exhaust this clock."""
    def __init__(self,key,secret,access):
        self.key,self.secret,self.access=key,secret,access
        self.calls=0
    def identity(self):
        if self.calls>=2 or not self.access():raise Error("Identity verification budget or access blocked")
        self.calls+=1
        return x.Market(self.key,self.secret,access=self.access).identity()


class BoundMarket:
    def __init__(self,market,ref,access):
        self.market,self.ref,self.access=market,ref,access
    @property
    def counts(self):return self.market.counts
    def identity(self):
        if not self.access() or self.market.identity()!=self.ref:raise Error("Paper account or research access changed")
        return self.ref
    def calendar(self,start,end):
        if not self.access():raise Error("Research access changed")
        return self.market.calendar(start,end)
    def bars(self,asset,days,token):
        if not self.access():raise Error("Research access changed")
        return self.market.bars(asset,days,token)


def public_report(snapshot,mode,*,status=None):
    reg=snapshot["registry"]
    return {"version":VERSION,"policy_id":POLICY_ID,"plan_id":PLAN_ID,"mode":mode,
            "status":status or ("REGISTERED_AWAITING_CAPTURE" if reg else "READY_TO_REGISTER" if snapshot["base_ready"] else "PREREQUISITE_UNAVAILABLE"),
            "base_ready":snapshot["base_ready"],"server_at":snapshot["server_at"],"planned_assets":len(ASSETS),
            "planned_experimental":EXPERIMENTAL,"planned_controls":CONTROLS,"planned_lanes":len(SPECS),
            "registered_lanes":len(SPECS) if reg else 0,"registered_experimental":EXPERIMENTAL if reg else 0,
            "registered_controls":CONTROLS if reg else 0,"excluded_asset":EXCLUDED,"horizon_bars":HORIZON,
            "registered_at":reg["registered_at"] if reg else None,"not_before":reg["not_before"] if reg else None,
            "source_evaluation_digest":reg["source_evaluation_digest"] if reg else None,
            "source_report_digest":reg["source_report_digest"] if reg else None,
            "observed_checkpoints":0,"capture":"NOT_IMPLEMENTED_IN_STEP199","market_history_gets":0,"calendar_gets":0,
            "identity_gets":0,"database_reads":0,"registration_attempts":0,"registration_writes":0,
            "paper_qualified":0,"broker_orders":0,"llm_calls":0,"execution":"DISABLED"}


def run(store,identity,*,mode="dry_run",pilot_market=None,expected=None,clock=x.utc_now,access=lambda:True):
    if mode not in ("dry_run","save","read") or not access():
        raise Error("Invalid mode or research access blocked")
    if mode=="save" and not hex_ok(expected):
        raise Error("Save requires exact Step198 evaluation digest from verified workflow summary")
    ref=identity.identity()
    if not hex_ok(ref):raise Error("Paper identity unavailable")
    reg=checked_read(store,ref,clock)
    reads=1;attempts=writes=0;history=calendar=pilot_identity=0;observed=None
    status=None
    if mode=="save" and reg["base_ready"]:
        existing=reg["registry"]
        if existing:
            if existing["source_evaluation_digest"]!=expected:status="REGISTERED_SOURCE_CONFLICT"
            else:status="ALREADY_REGISTERED"
        else:
            if pilot_market is None:raise Error("Fresh source replay required")
            market=pilot_market() if callable(pilot_market) else pilot_market
            pilot=h.run(BoundMarket(market,ref,access),clock=clock,access=access)
            history=pilot["market_history_gets"];calendar=pilot["calendar_gets"];pilot_identity=pilot["identity_gets"]
            observed=pilot["evaluation_digest"]
            proof=source_proof(pilot,expected,clock)
            if proof is None:
                status="SOURCE_DIGEST_MISMATCH"
            else:
                if not access():raise Error("Research access changed")
                attempts=1
                result=store.register(ref,proof)
                code=result.get("code") if isinstance(result,dict) else None
                if code not in ("REGISTERED","ALREADY_REGISTERED","CONFLICT","PREREQUISITE_UNAVAILABLE"):
                    raise Error("Registration response unconfirmed; read persisted state before retry")
                # Independently verify persisted identity and source proof; never trust success alone.
                reg=checked_read(store,ref,clock);reads+=1
                if code in ("REGISTERED","ALREADY_REGISTERED"):
                    saved=reg["registry"]
                    if (not saved or saved["source_evaluation_digest"]!=proof["evaluation_digest"] or
                        saved["source_tapes"]!=proof["tapes"] or
                        (code=="REGISTERED" and saved["source_report_digest"]!=proof["report_digest"])):
                        raise Error("Registration receipt unconfirmed; read persisted state before retry")
                    status="REGISTERED_AWAITING_CAPTURE" if code=="REGISTERED" else "ALREADY_REGISTERED"
                    writes=int(code=="REGISTERED")
                else:status=code
    if not access() or identity.identity()!=ref or not access():
        raise Error("Paper identity/access changed; read persisted state")
    out=public_report(reg,mode,status=status)
    out.update(database_reads=reads,registration_attempts=attempts,registration_writes=writes,market_history_gets=history,
               calendar_gets=calendar,identity_gets=2+pilot_identity,observed_evaluation_digest=observed)
    return {"ref":ref,"snapshot":reg,"report":out}


def valid_cache(saved,now=None):
    try:
        ref=saved["ref"];snap=validate_snapshot(saved["snapshot"],ref)
        age=x.stamp(now if now is not None else x.utc_now())-parse_time(snap["server_at"])
        return timedelta(0)<=age<=timedelta(seconds=CACHE_SECONDS)
    except (KeyError,TypeError,ValueError,Error):return False


def summary(r):
    lines=["# Step 199 · Multi-asset prospective cohort registration","",
           f"**{r['status']}** · {r['mode']} · Actual execution DISABLED",
           f"Frozen {r['planned_assets']} assets · {EXPERIMENTAL} hypotheses · {CONTROLS} controls · {len(SPECS)} independent virtual lanes",
           f"Registered: {r['registered_lanes']}/{len(SPECS)} · Observed checkpoints: 0 · Capture: NOT IMPLEMENTED IN STEP199",
           f"Database reads: {r['database_reads']} · Registration attempts: {r['registration_attempts']} · Verified registration writes: {r['registration_writes']}",
           f"History GETs: {r['market_history_gets']} · Calendar GETs: {r['calendar_gets']} · Identity GETs: {r['identity_gets']}",
           "Zero broker orders, paper qualification or LLM calls. Prior 116 portfolios unchanged.",""]
    if r["registered_at"]:
        lines += [f"Registered UTC: {r['registered_at']}",f"Prospective not-before UTC: {r['not_before']}",
                  "Source evaluation digest: "+r["source_evaluation_digest"],"Source receipt digest: "+r["source_report_digest"],""]
    if r["status"]=="SOURCE_DIGEST_MISMATCH":
        lines += ["Source digest did not match operator-approved Step198 evaluation; no registry insert.",
                  "Observed evaluation digest: "+str(r["observed_evaluation_digest"]),""]
    lines += [f"AVAX/USD withheld from this fixed cohort. {HORIZON} completed daily observations per enrolled asset (exchange sessions for stocks/ETFs; calendar days for crypto). All balances start flat USD1,000 with no historical performance inherited. No scheduled forward capture yet."]
    return "\n".join(lines)+"\n"


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--mode",choices=("dry_run","save"),required=True)
    p.add_argument("--source-evaluation-digest",default="")
    args=p.parse_args()
    access=lambda:all(os.environ.get(k)=="OFF" for k in ("ALPACA_PAPER_MANUAL_EXECUTION","ALPACA_PAPER_SUPERVISED_EXECUTION"))
    if not access():raise Error("Both legacy execution flags must explicitly be OFF")
    if args.mode=="save" and not hex_ok(args.source_evaluation_digest):raise Error("Save requires exact Step198 evaluation digest")
    key=os.environ.get("ALPACA_PAPER_API_KEY");secret=os.environ.get("ALPACA_PAPER_SECRET_KEY")
    store=RegistryStore(os.environ.get("SUPABASE_URL",""),os.environ.get("STRATEGY_SHADOW_SUPABASE_KEY") or os.environ.get("SUPABASE_KEY"))
    identity=IdentityChecks(key,secret,access)
    # Construct a separate bounded client lazily: registry reads must not consume the source replay budget.
    market=(lambda:x.Market(key,secret,access=access)) if args.mode=="save" else None
    out=run(store,identity,mode=args.mode,pilot_market=market,expected=args.source_evaluation_digest,access=access)["report"]
    print(json.dumps(out,indent=2))
    path=os.environ.get("GITHUB_STEP_SUMMARY")
    if path:
        with open(path,"a",encoding="utf-8") as f:f.write(summary(out))
    return int(out["status"] not in ("READY_TO_REGISTER","REGISTERED_AWAITING_CAPTURE","ALREADY_REGISTERED"))


if __name__=="__main__":
    try:raise SystemExit(main())
    except Error as exc:raise SystemExit(str(exc)) from None
