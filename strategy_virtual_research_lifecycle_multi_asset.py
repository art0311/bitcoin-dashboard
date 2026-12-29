"""Step205: three-cohort, research-only lifecycle review.

Keep Step196 journal and its policy intact. Expansion final reviews use
a separate bounded append-only register, independently replayed server-side.
No scheduled writes, portfolio mutation, orders, qualification or promotion.
"""
from __future__ import annotations
from collections import Counter
from datetime import timedelta
from decimal import Decimal
from urllib.request import Request, build_opener
from urllib.parse import urlsplit
import json

import strategy_virtual_research_lifecycle as old
import strategy_virtual_research_evidence_multi_asset as z

i, a, f, p, u = z.i, z.i.a, z.i.f, z.p, z.z
VERSION = "STEP205_UNIFIED_RESEARCH_LIFECYCLE_V1"
AUTHORITY = old.AUTHORITY
DECISIONS, REASONS = old.DECISIONS, old.REASONS
STATES = dict(old.STATES)
MAX_RECORDS = 72*3+24+66
MAX_PER_LANE = {"arena":3, "family":1, "expansion":1}
MAX_BYTES = 2_000_000
POLICY = {"version":VERSION, "legacy_policy":old.POLICY_ID, "evidence_policy":z.POLICY_ID,
          "registry_plan":p.r.PLAN_ID,"forward_plan":p.PLAN_ID,"authority":AUTHORITY,
          "record_limits":MAX_PER_LANE,"expansion_horizon":180,"cost_basis":"stress",
          "precision":"Decimal50 ROUND_HALF_EVEN; independently replayed from immutable inputs"}
POLICY_ID = a.digest(POLICY)
SPECS = {s["lane_id"]:s for s in p.r.SPECS if s["kind"]=="EXPERIMENTAL"}
FIELDS = {"cohort","lane_id","asset","frame","slot","revision","not_before","source_evaluation_digest",
          "seed_digest","first_day","last_day","head","evidence_id","policy_id","decision","reason","metrics","recorded_at","authority"}
METRICS = {"mark","cash_mark","passive_mark","drawdown_fraction","closed_trades"}


def spec_for(cohort,lane):
    if cohort!="expansion":return old.spec_for(cohort,lane)
    if not isinstance(lane,str) or lane not in SPECS:raise ValueError("Unknown expansion experimental lane")
    return SPECS[lane]


def exact_decimal(v):
    if not isinstance(v,str) or not 1<=len(v)<=800:raise ValueError("Invalid audit decimal")
    d=Decimal(v)
    if not d.is_finite() or d.adjusted()>310 or d.adjusted()<-400:raise ValueError("Unbounded audit decimal")
    return d


def _metrics(m):
    if not isinstance(m,dict) or set(m)!=METRICS or type(m["closed_trades"]) is not int or not 5<=m["closed_trades"]<=90:
        raise ValueError("Invalid recorded metrics")
    mark,cash,passive,dd=(exact_decimal(m[k]) for k in ("mark","cash_mark","passive_mark","drawdown_fraction"))
    if not (cash==Decimal(p.r.CAPITAL) and passive>0 and mark>max(cash,passive) and 0<=dd<=Decimal(".25")):
        raise ValueError("Review metrics do not meet the frozen screen")
    return mark,cash,passive,dd,m["closed_trades"]


def _expansion_ledger(raw,ref):
    if not isinstance(ref,str) or not a.REF.fullmatch(ref) or not isinstance(raw,dict) or set(raw)!={"registered","policy_id","server_at","rows"}:
        raise ValueError("Invalid expansion review ledger")
    if type(raw["registered"]) is not bool or raw["policy_id"]!=POLICY_ID or not isinstance(raw["rows"],list) or len(raw["rows"])>66:
        raise ValueError("Expansion review ledger bounds differ")
    if raw["rows"] and not raw["registered"]:raise ValueError("Unregistered expansion review records")
    server=a.parse_stamp(raw["server_at"]);seen=set()
    for row in raw["rows"]:
        if not isinstance(row,dict) or set(row)!=FIELDS or row["cohort"]!="expansion":raise ValueError("Expansion review row differs")
        s=spec_for("expansion",row["lane_id"])
        if row["lane_id"] in seen or (row["asset"],row["frame"])!=(s["asset"],"Daily"):
            raise ValueError("Duplicate or mismatched expansion review")
        seen.add(row["lane_id"])
        if type(row["slot"]) is not int or row["slot"]!=1 or type(row["revision"]) is not int or row["revision"]!=180:
            raise ValueError("Expansion review must be at the single final checkpoint")
        if (any(not isinstance(row[k],str) or not a.REF.fullmatch(row[k]) for k in ("source_evaluation_digest","seed_digest","head","evidence_id"))
                or row["policy_id"]!=POLICY_ID or row["authority"]!=AUTHORITY
                or row["decision"] not in DECISIONS or row["reason"] not in REASONS):
            raise ValueError("Expansion review policy differs")
        boundary=p.r.parse_time(row["not_before"]);first=p.day(row["first_day"]);last=p.day(row["last_day"])
        recorded=a.parse_stamp(row["recorded_at"])
        crypto=p.x.ASSETS[row["asset"]]=="Crypto"
        if (first<boundary.date() or last<first or (crypto and (first!=boundary.date() or last!=first+timedelta(days=179)))
                or (not crypto and (first.weekday()>=5 or last.weekday()>=5 or first>boundary.date()+timedelta(days=7)
                                    or not first+timedelta(days=179)<=last<=boundary.date()+timedelta(days=320)))
                or not u._eligible(row["asset"],last)<=recorded<=server):
            raise ValueError("Expansion review chronology differs")
        _metrics(row["metrics"])
    return raw


class ReviewStore:
    READ="strategy_virtual_research_lifecycle_unified_read"
    RECORD="strategy_multi_asset_research_lifecycle_record"

    def __init__(self,url,key):
        self._legacy=old.ReviewStore(url,key)
        self._base=self._legacy._base
        self._headers=self._legacy._headers

    def _call(self,name,args):
        fields=({"p_account_ref"} if name==self.READ else
                {"p_account_ref","p_lane_id","p_revision","p_head","p_seed_digest","p_source_evaluation_digest","p_not_before",
                 "p_evidence_id","p_decision","p_reason"})
        if name not in (self.READ,self.RECORD) or set(args)!=fields or not isinstance(args["p_account_ref"],str) or not a.REF.fullmatch(args["p_account_ref"]):
            raise ValueError("Forbidden review RPC")
        try:
            url=self._base+name
            body=json.dumps(args,separators=(",",":"),allow_nan=False).encode()
            if len(body)>2048:raise ValueError("Review request exceeds bound")
            req=Request(url,data=body,headers=self._headers,method="POST")
            with build_opener(a.NoRedirect()).open(req,timeout=25) as res:
                if res.geturl()!=url:raise ValueError("Review redirect refused")
                data=res.read(MAX_BYTES+1)
            if len(data)>MAX_BYTES:raise ValueError("Review response exceeds bound")
            raw=json.loads(data,object_pairs_hook=i._pairs,parse_constant=i._constant)
            if not isinstance(raw,dict):raise ValueError("Review response differs")
            return raw
        except Exception:raise RuntimeError("Review RPC unavailable or unconfirmed. Refresh before any retry.") from None

    def read(self,ref):
        return self._call(self.READ,{"p_account_ref":ref})

    def record(self,ref,candidate,decision,reason,evidence_id):
        spec_for(candidate["cohort"],candidate["lane_id"])
        if decision not in DECISIONS or reason not in REASONS or not isinstance(evidence_id,str) or not a.REF.fullmatch(evidence_id):
            raise ValueError("Invalid research review decision")
        if candidate["cohort"]!="expansion":
            return self._legacy.record(ref,candidate,decision,reason,evidence_id)
        args={"p_account_ref":ref,"p_decision":decision,"p_reason":reason,"p_evidence_id":evidence_id,
              **{"p_"+k:candidate[k] for k in ("lane_id","revision","head","seed_digest","source_evaluation_digest","not_before")}}
        result=self._call(self.RECORD,args)
        if result.get("code") in ("RECORDED","ALREADY_RECORDED"):
            if result!={"code":result["code"],"slot":1}:raise RuntimeError("Review commit response unconfirmed")
        elif result not in ({"code":"STALE"},{"code":"NOT_REVIEW_READY"},{"code":"LIMIT_REACHED"},{"code":"CONFLICT"}):
            raise RuntimeError("Review commit response unconfirmed")
        return result


def _read(store,ref,clock):
    start=i.utc(clock());raw=store.read(ref);end=i.utc(clock())
    if not isinstance(raw,dict) or set(raw)!={"legacy","expansion"} or end<start:
        raise ValueError("Review ledger read shape differs")
    tol=timedelta(seconds=i.CLOCK_TOLERANCE)
    result={}
    for k,validate in (("legacy",old.validate_ledger),("expansion",_expansion_ledger)):
        try:
            data=validate(raw[k],ref)
            if not start-tol<=a.parse_stamp(data["server_at"])<=end+tol:raise ValueError("Review read clock differs")
            result[k]=data
        except Exception:result[k]=None
    return result


def collect(reader,store,identity,*,clock=u.now_utc,access=lambda:True):
    if not access():raise ValueError("Research access blocked")
    ref=identity.account_ref()
    if not isinstance(ref,str) or not a.REF.fullmatch(ref):raise ValueError("Paper identity unavailable")
    snapshot=u.collect(reader,ref,clock=clock,access=access)
    if not access():raise ValueError("Research access changed")
    try:ledger=_read(store,ref,clock)
    except Exception:ledger={"legacy":None,"expansion":None}
    if identity.account_ref()!=ref or not access():raise ValueError("Research access changed")
    return {"version":VERSION,"ref":ref,"snapshot":snapshot,"ledger":ledger,"finished":i.utc(clock()).isoformat()}


def _link(row,reg,g,exact):
    # Expansion retains its complete immutable tape; every final record can
    # be independently checked, not just a short receipt window.
    if reg is None or g is None:return "MISMATCH"
    if p.r.parse_time(row["not_before"])!=p.r.parse_time(reg["not_before"]) or row["source_evaluation_digest"]!=reg["source_evaluation_digest"]:
        return "MISMATCH"
    if len(g["bars"])<180:return "SNAPSHOT_BEHIND"
    if g["hold"] or row["seed_digest"]!=g["seed_digest"] or row["head"]!=g["head"] or row["first_day"]!=g["obs_days"][0].isoformat() or row["last_day"]!=g["obs_days"][-1].isoformat():
        return "MISMATCH"
    key=SPECS[row["lane_id"]]["family"]
    t=exact[key]
    expected=(t["mark"],exact["CASH"]["mark"],exact["BUY_HOLD"]["mark"],t["dd"],t["closed"])
    return "CURRENT" if expected==_metrics(row["metrics"]) else "MISMATCH"


def report(saved,ref,*,now=None):
    now=i.utc(now or u.now_utc())
    if not isinstance(saved,dict) or set(saved)!={"version","ref","snapshot","ledger","finished"} or saved["version"]!=VERSION or saved["ref"]!=ref or not isinstance(ref,str) or not a.REF.fullmatch(ref):
        raise ValueError("Lifecycle snapshot identity differs")
    finished=a.parse_stamp(saved["finished"])
    if not 0<=(now-finished).total_seconds()<=i.CACHE_SECONDS:raise ValueError("Lifecycle snapshot expired")
    snap=saved["snapshot"]
    evidence=z.report(snap,ref,now=now)
    tol=timedelta(seconds=i.CLOCK_TOLERANCE);begin=a.parse_stamp(snap["started"])
    ledgers={}
    for k,validate in (("legacy",old.validate_ledger),("expansion",_expansion_ledger)):
        try:
            raw=validate(saved["ledger"][k],ref)
            if not begin-tol<=a.parse_stamp(raw["server_at"])<=finished+tol:raise ValueError("Review read timing differs")
            ledgers[k]=raw
        except Exception:ledgers[k]=None
    legacy=old.report({"version":old.VERSION,"ref":ref,"snapshot":snap["legacy"],"ledger":ledgers["legacy"],"finished":saved["finished"]},ref,now=now)
    lanes=[{**x,"observed_units":x["observed_days"],"observation_unit":"Calendar days",
            "metrics_basis":"Frozen cohort model","max_per_lane":MAX_PER_LANE[x["cohort"]],
            "record_evidence_id":legacy["evidence_id"]} for x in legacy["lanes"]]
    history=list(legacy["history"])
    ledger=ledgers["expansion"]
    by_lane={x["lane_id"]:x for x in ledger["rows"]} if ledger else {}
    provenance={}
    c=evidence["cohorts"]["expansion"]
    if c["state"]=="VERIFIED":
        reg,groups=p.validate_snapshot(snap["expansion"]["raw"],ref)
        exact_by_asset={}
        scopes={x["asset"]:x for x in c["scopes"]}
        for x in c["lanes"]:
            asset=x["asset"];g=groups[asset];q=scopes[asset];rev=len(g["bars"])
            hist=by_lane.get(x["lane_id"])
            link=None
            if hist:
                if rev==180 and asset not in exact_by_asset:
                    tape=[p.decode_bar(t,json.loads(t)[0]) for t in g["seed"]["warmup"]+g["bars"]]
                    exact_by_asset[asset]=u.exact_stress(asset,tape,p.replay(asset,tape))
                link=_link(hist,reg,g,exact_by_asset.get(asset))
                provenance[x["lane_id"]]=link
            if ledger is None or not ledger["registered"] or link=="MISMATCH":state="PROVENANCE_WITHHELD"
            elif link=="SNAPSHOT_BEHIND":state="SNAPSHOT_BEHIND_REVIEW"
            elif not x["review_ready"]:state="HISTORICAL_REVIEW_ONLY" if hist else "NOT_YET_ELIGIBLE"
            elif hist:state="RECORDED_CURRENT"
            else:state="REVIEW_PENDING"
            if q["revision"]!=rev or x["checkpoint_identity"]!=q["checkpoint_identity"]:raise ValueError("Expansion scope differs")
            lanes.append({**{k:x[k] for k in ("cohort","lane_id","asset","frame","strategy","policy","stage","observed_days","observed_units",
                           "observation_unit","metrics_basis","closed_trades","review_ready","screen_met","risk_flag","net_pct","vs_passive_pp",
                           "drawdown_pct","checkpoint_identity")},
                          "revision":rev,"head":g["head"],"seed_digest":g["seed_digest"],"source_evaluation_digest":reg["source_evaluation_digest"],
                          "not_before":p.r.parse_time(reg["not_before"]).isoformat(),"state":state,"record_count":int(hist is not None) if ledger else None,
                          "max_per_lane":1,"latest_decision":hist["decision"] if hist else None,"latest_recorded_at":hist["recorded_at"] if hist else None,
                          "latest_revision":hist["revision"] if hist else None,"latest_link":link,"record_evidence_id":evidence["evidence_id"]})
    if ledger:
        history.extend({**row,"link":provenance.get(row["lane_id"],"COHORT_UNAVAILABLE")} for row in ledger["rows"])
    known=len(lanes)
    states={"legacy":legacy["review_ledger"],"expansion":"UNAVAILABLE" if ledger is None else "VERIFIED" if ledger["registered"] else "NOT_INITIALIZED"}
    registry_state="VERIFIED" if all(s=="VERIFIED" for s in states.values()) else "UNAVAILABLE" if "UNAVAILABLE" in states.values() else "NOT_INITIALIZED"
    complete=(known==162 and registry_state=="VERIFIED" and evidence["verified_sources"]==5 and legacy["actionable_reviews"] is not None
               and not any(x["state"] in ("PROVENANCE_WITHHELD","SNAPSHOT_BEHIND_REVIEW") for x in lanes))
    pending=[x for x in lanes if x["state"] in ("REVIEW_PENDING","NEW_CHECKPOINT_REVIEW_AVAILABLE")]
    # Safety: no actionable form or queue when any source or review register is withheld.
    queue=pending if complete else []
    return {"version":VERSION,"as_of":now.isoformat(),"read_finished":saved["finished"],"evidence_id":evidence["evidence_id"],"policy_id":POLICY_ID,
            "source_status":evidence["status"],"sources_verified":evidence["verified_sources"],"review_ledger":registry_state,"ledger_states":states,
            "known_lanes":known,"planned_lanes":162,"evidence_review_ready":evidence["totals"]["review_ready"],
            "actionable_reviews":len(queue) if complete else None,"documented_lanes":len({(x["cohort"],x["lane_id"]) for x in history}) if all(ledgers.values()) else None,
            "saved_records":len(history) if all(ledgers.values()) else None,"max_records":MAX_RECORDS,"max_per_lane":MAX_PER_LANE,
            "counts":dict(Counter(x["state"] for x in lanes)),"lanes":lanes,"queue":queue,"history":history,
            "authority":AUTHORITY,"execution":"DISABLED","paper_qualified":0,"broker_orders":0}


def record_review(reader,store,identity,*,expected_ref,expected_checkpoint,cohort,lane_id,decision,reason,confirmed,clock=u.now_utc,access=lambda:True):
    if confirmed is not True or not access() or decision not in DECISIONS or reason not in REASONS:raise ValueError("Explicit research review confirmation required")
    spec_for(cohort,lane_id)
    if not isinstance(expected_ref,str) or not a.REF.fullmatch(expected_ref) or identity.account_ref()!=expected_ref:raise ValueError("Paper identity changed")
    fresh=collect(reader,store,identity,clock=clock,access=access);ref=fresh["ref"]
    if ref!=expected_ref:raise ValueError("Paper identity changed")
    r=report(fresh,ref,now=clock())
    candidate=next((x for x in r["queue"] if (x["cohort"],x["lane_id"])==(cohort,lane_id)),None)
    if r["actionable_reviews"] is None or candidate is None or candidate["checkpoint_identity"]!=expected_checkpoint:
        return {"code":"REFRESH_REQUIRED","saved":fresh}
    if identity.account_ref()!=ref or not access():raise ValueError("Research access changed")
    evidence_id=candidate["record_evidence_id"]
    response=store.record(ref,candidate,decision,reason,evidence_id)
    if response["code"] not in ("RECORDED","ALREADY_RECORDED"):return {"code":response["code"],"saved":None}
    if type(response.get("slot")) is not int or not 1<=response["slot"]<=MAX_PER_LANE[cohort]:raise RuntimeError("Review acknowledgement unconfirmed")
    ledger=_read(store,ref,clock);rows=ledger["expansion" if cohort=="expansion" else "legacy"]
    row=next((y for y in rows["rows"] if (y["cohort"],y["lane_id"],y["slot"])==(cohort,lane_id,response["slot"])),None) if rows else None
    keys=("revision","head","seed_digest","source_evaluation_digest") if cohort=="expansion" else ("first_open","revision","head")
    if (row is None or any(row[k]!=candidate[k] for k in keys)
            or (cohort=="expansion" and p.r.parse_time(row["not_before"])!=p.r.parse_time(candidate["not_before"]))
            or (row["decision"],row["reason"],row["evidence_id"])!=(decision,reason,evidence_id)):
        raise RuntimeError("Independent review readback unconfirmed")
    if identity.account_ref()!=ref or not access():raise RuntimeError("Research access changed; refresh")
    fresh.update(ledger=ledger,finished=i.utc(clock()).isoformat())
    checked=report(fresh,ref,now=clock())
    if not any(x["cohort"]==cohort and x["lane_id"]==lane_id and x["slot"]==response["slot"] and x["link"]=="CURRENT" for x in checked["history"]):
        raise RuntimeError("Stored review does not match verified checkpoint; refresh")
    return {"code":response["code"],"saved":fresh}
