"""Step189: durable bounded autonomous research controller.

No model API/token use. No orders, strategy registration, or writes to the
existing arena. One narrow research-memory RPC family is the only write path.
Candidate IDs are reserved before any historical replay, with DB-side quotas.
"""
from __future__ import annotations
import argparse
from datetime import datetime, timezone, timedelta
import json
import os
import secrets
import time
from urllib.request import Request, build_opener

import strategy_virtual_arena_core as a
import strategy_virtual_arena_forward as f
import strategy_virtual_arena_evaluation as e
import strategy_virtual_arena_challengers as h

VERSION = "STEP189_RESEARCH_MEMORY_V1"
MAX_ROUNDS = 3
LEASE_SECONDS = 600
MAX_RECEIPT_BYTES = 196608
MAX_RESPONSE_BYTES = 2 * 1024 * 1024
CAPTURE_FLAG = "STRATEGY_VIRTUAL_RESEARCH_CAPTURE"
POLICY = {
    "version": VERSION, "challenger_policy_id": h.POLICY_ID,
    "max_additional_claims": MAX_ROUNDS, "max_per_utc_day": 1,
    "lease_seconds": LEASE_SECONDS, "max_candidates_per_claim": h.MAX_CANDIDATES,
    "max_receipt_bytes": MAX_RECEIPT_BYTES, "history_get_limit": h.MAX_GETS,
    "history_replay_seconds": h.TIME_BUDGET, "max_llm_calls": 0,
    "selection": "fixed diagnosis/rule/parent/policy order; exclude every previously reserved candidate ID; one rule per family and distinct rule per scope",
    "history": "exact 16 seed history digests; no revised history or independent-validation claim",
    "authority": "DISABLED",
}
CONTROLLER_ID = a.digest(POLICY)
ROW_FIELDS = {"slot","kind","status","run_id","candidate_ids","basis_id","claimed_at","claim_day",
              "finished_at","receipt_text","receipt_digest","reason"}
FAIL_REASONS = {"RESEARCH_FAILED_OR_UNVERIFIED","PLAN_CHANGED_OR_DISCOVERY_WITHHELD"}
FINAL_REASON = {"COMPLETE":"ROUND_COMPLETE","PARTIAL":"WINDOWS_WITHHELD"}


def _hex(x):
    return isinstance(x,str) and bool(f.HEX.fullmatch(x))


def _strict_pairs(pairs):
    out={}
    for k,v in pairs:
        if k in out:
            raise ValueError("Duplicate JSON key")
        out[k]=v
    return out


def receipt_from_text(value):
    if not isinstance(value,str) or not 0<len(value.encode("utf-8"))<=MAX_RECEIPT_BYTES:
        raise ValueError("Research receipt outside size limit")
    obj=json.loads(value,object_pairs_hook=_strict_pairs,parse_constant=lambda x: (_ for _ in ()).throw(ValueError("Nonfinite JSON")))
    r=h.validate_receipt(obj)
    return obj,r


def canonical_receipt(obj):
    h.validate_receipt(obj)
    value=json.dumps(obj,sort_keys=True,separators=(",",":"),ensure_ascii=True,allow_nan=False)
    receipt_from_text(value)
    return value


def validate_seed(obj):
    r=h.validate_receipt(obj)
    if (r["status"]!="COMPLETE" or r["verified_windows"]!=16
        or set(r["plan"])!={"policy_id","forward_evidence_id","discovery_digests","candidates"}
        or r["paper_qualified"]!=0 or r["execution"]!="DISABLED"):
        raise ValueError("Import the original completed Step188 receipt")
    canonical_receipt(obj)
    return r


def _ids(rows):
    return [c["candidate_id"] for c in rows]


def _history(r):
    if r["status"]!="COMPLETE":
        raise ValueError("Complete historical seed required")
    return {(w["asset"],w["frame"],w["year"]):w["history_digest"] for w in r["coverage"]}


def _candidate_ids(ids,allow_empty=False):
    return (isinstance(ids,list) and (allow_empty or bool(ids)) and len(ids)<=h.MAX_CANDIDATES
            and all(_hex(v) for v in ids) and len(set(ids))==len(ids))


def validate_memory(raw,ref):
    if not _hex(ref) or not isinstance(raw,dict) or set(raw)!={"registered","controller_id","server_at","rows"}:
        raise ValueError("Memory snapshot shape differs")
    if raw["controller_id"]!=CONTROLLER_ID or type(raw["registered"]) is not bool or not isinstance(raw["rows"],list) or len(raw["rows"])>MAX_ROUNDS+1:
        raise ValueError("Memory controller identity differs")
    server=a.parse_stamp(raw["server_at"])
    if not raw["registered"] and raw["rows"]:
        raise ValueError("Memory without arena")
    seen=set();runs=set();days=set();seed=None
    for i,row in enumerate(raw["rows"]):
        if not isinstance(row,dict) or set(row)!=ROW_FIELDS or type(row["slot"]) is not int or row["slot"]!=i or not _hex(row["run_id"]) or row["run_id"] in runs:
            raise ValueError("Memory row identity differs")
        runs.add(row["run_id"])
        slot=row["slot"];status=row["status"]
        if not _hex(row["basis_id"]) or not _candidate_ids(row["candidate_ids"],allow_empty=slot==0):
            raise ValueError("Memory reservation shape differs")
        if seen.intersection(row["candidate_ids"]):
            raise ValueError("Previously reserved candidate repeated")
        seen.update(row["candidate_ids"])
        claimed=a.parse_stamp(row["claimed_at"])
        if claimed>server or row["claim_day"]!=claimed.date().isoformat():
            raise ValueError("Memory clock differs")
        if slot==0:
            if row["kind"]!="SEED" or status!="COMPLETE" or row["reason"]!="IMPORTED_STEP188":
                raise ValueError("Original seed required")
        else:
            if row["kind"]!="CONTROLLER" or status not in ("RESERVED","COMPLETE","PARTIAL","FAILED") or row["claim_day"] in days:
                raise ValueError("Controller quota differs")
            days.add(row["claim_day"])
        if status=="RESERVED":
            if any(row[k] is not None for k in ("finished_at","receipt_text","receipt_digest","reason")):
                raise ValueError("Invalid unfinished reservation")
            continue
        finished=a.parse_stamp(row["finished_at"])
        if not claimed<=finished<=server or (slot and finished>claimed+timedelta(seconds=LEASE_SECONDS)):
            raise ValueError("Invalid research finish time")
        if status=="FAILED":
            if row["receipt_text"] is not None or row["receipt_digest"] is not None or row["reason"] not in FAIL_REASONS:
                raise ValueError("Invalid failed reservation")
            continue
        obj,r=receipt_from_text(row["receipt_text"])
        if row["receipt_digest"]!=obj["report_digest"] or row["candidate_ids"]!=_ids(r["plan"]["candidates"]):
            raise ValueError("Receipt/reservation identity differs")
        if slot==0:
            seed=validate_seed(obj)
            if row["run_id"]!=obj["report_digest"] or row["basis_id"]!=r["plan"]["forward_evidence_id"]:
                raise ValueError("Seed identity differs")
        else:
            if (r["plan"].get("controller_id")!=CONTROLLER_ID or r["plan"].get("reservation_id")!=row["run_id"]
                or r["plan"].get("reservation_basis")!=row["basis_id"] or seed is None
                or row["reason"]!=FINAL_REASON[status] or (r["status"]=="COMPLETE")!=(status=="COMPLETE")):
                raise ValueError("Controller receipt scope differs")
            expected=_history(seed)
            if any(w["complete"] and w["history_digest"]!=expected[(w["asset"],w["frame"],w["year"])] for w in r["coverage"]):
                raise ValueError("Controller receipt uses changed historical evidence")
    return raw


class MemoryStore(a.ArenaStore):
    """Exactly four account-scoped research-memory RPCs, never an order endpoint."""
    NAMES=("strategy_virtual_research_memory_read","strategy_virtual_research_memory_seed",
           "strategy_virtual_research_memory_claim","strategy_virtual_research_memory_finish")
    def _rpc(self,*args,**kwargs):
        raise ValueError("Genesis RPC forbidden for research memory")
    def initialize(self,*args,**kwargs):
        raise ValueError("Research memory cannot initialize an arena")
    def _memory(self,name,args):
        if name not in self.NAMES or not _hex(args.get("p_account_ref")):
            raise ValueError("Invalid memory RPC")
        try:
            body=json.dumps(args,separators=(",",":"),ensure_ascii=True,allow_nan=False).encode()
            if len(body)>512*1024:raise ValueError("Memory request too large")
            url=self.base+name
            req=Request(url,headers=self.headers,method="POST",data=body)
            with build_opener(a.NoRedirect()).open(req,timeout=15) as res:
                if res.geturl()!=url:raise ValueError("Memory redirect refused")
                data=res.read(MAX_RESPONSE_BYTES+1)
            if len(data)>MAX_RESPONSE_BYTES:raise ValueError("Memory response too large")
            obj=json.loads(data)
            if not isinstance(obj,dict):raise ValueError("Memory response shape differs")
            return obj
        except Exception:
            raise RuntimeError("Research memory RPC unavailable or unconfirmed; reread before retry") from None

    def read(self,ref):
        return validate_memory(self._memory(self.NAMES[0],{"p_account_ref":ref}),ref)

    def seed(self,ref,receipt):
        validate_seed(receipt)
        text=canonical_receipt(receipt)
        r=self._memory(self.NAMES[1],{"p_account_ref":ref,"p_receipt_text":text})
        if r not in ({"code":"SEEDED"},{"code":"ALREADY_SEEDED"}):
            raise RuntimeError("Seed rejected or conflicting")
        raw=self.read(ref)
        if not raw["rows"] or raw["rows"][0]["receipt_text"]!=text:
            raise RuntimeError("Independent seed readback differs")
        return r["code"],raw

    def claim(self,ref,run_id,candidate_ids,basis):
        if not _hex(run_id) or not _hex(basis) or not _candidate_ids(candidate_ids):
            raise ValueError("Reservation bound differs")
        r=self._memory(self.NAMES[2],{"p_account_ref":ref,"p_run_id":run_id,
            "p_candidate_ids":candidate_ids,"p_basis_id":basis})
        if set(r)!={"code","slot"} or r["code"] not in ("CLAIMED","BUSY","DAILY_LIMIT","BUDGET_EXHAUSTED","NO_SEED","DUPLICATE","ALREADY_CLAIMED"):
            raise RuntimeError("Reservation response unconfirmed")
        if r["code"]=="CLAIMED":
            raw=self.read(ref)
            if (type(r["slot"]) is not int or not 1<=r["slot"]<=MAX_ROUNDS
                or not any(row["slot"]==r["slot"] and row["run_id"]==run_id and row["candidate_ids"]==candidate_ids
                           and row["basis_id"]==basis and row["status"]=="RESERVED" for row in raw["rows"])):
                raise RuntimeError("Independent claim readback differs")
        return r

    def finish(self,ref,run_id,status,receipt=None,reason=None):
        if status not in ("COMPLETE","PARTIAL","FAILED") or not _hex(run_id):
            raise ValueError("Invalid reservation finish")
        if status=="FAILED":
            if receipt is not None or reason not in FAIL_REASONS:raise ValueError("Invalid failure reason")
            text=None
        else:
            text=canonical_receipt(receipt)
            if reason!=FINAL_REASON[status]:raise ValueError("Invalid completed reason")
        out=self._memory(self.NAMES[3],{"p_account_ref":ref,"p_run_id":run_id,
            "p_status":status,"p_receipt_text":text,"p_reason":reason})
        if out not in ({"code":"FINISHED"},{"code":"ALREADY_FINISHED"}):
            raise RuntimeError("Finish unavailable; reread memory")
        raw=self.read(ref)
        if not any(row["run_id"]==run_id and row["status"]==status and row["receipt_text"]==text
                   and row["reason"]==reason for row in raw["rows"]):
            raise RuntimeError("Independent finish readback differs")
        return raw


def _seed(memory):
    if not memory["rows"]:return None
    return receipt_from_text(memory["rows"][0]["receipt_text"])[1]


def _diagnoses(seed,forward):
    """Use stored discovery diagnoses; mature/current forward evidence can
    supersede them, but early/stale observations cannot."""
    fw={z["lane_id"]:z for q in forward["scopes"] for z in q["active"]}
    rows=[]
    for d in seed["diagnostics"]:
        row=dict(d)
        hist=d["historical_diagnosis"]
        obs=h._forward_diagnosis(fw[d["lane_id"]])
        if hist in ("INCOMPLETE_DISCOVERY","DATA_QUALITY") or obs is None:
            chosen,origin=hist,"HISTORICAL_DISCOVERY"
        else:
            chosen,origin=obs,"MATURE_FORWARD_EVIDENCE"
        row.update(forward_status=fw[d["lane_id"]]["status"],diagnosis=chosen,diagnosis_source=origin)
        rows.append(row)
    return rows


def select_candidates(diagnostics,tried):
    """No scores from the previously examined comparison cohort are inputs."""
    lookup={d["lane_id"]:d for d in diagnostics}
    candidates=[]
    for asset,frame in f.SCOPES:
        base=h.prefix(asset,frame);used=set()
        for family in h.PARENT_SLOTS:
            picked=None
            for policy in h.POLICY_ORDER:
                lane=f"{base}-{family}-{policy}";d=lookup[lane]
                for rule in h.DIAG_RULES[d["diagnosis"]]:
                    config={"parent_id":lane,"asset":asset,"frame":frame,"rule":rule,"policy_id":h.POLICY_ID}
                    cid=a.digest(config)
                    if rule in used or cid in tried:continue
                    picked={**config,"candidate_id":cid,"diagnosis":d["diagnosis"],"diagnosis_source":d["diagnosis_source"]}
                    break
                if picked is not None:break
            if picked:
                used.add(picked["rule"]);candidates.append(picked)
    if not _candidate_ids(_ids(candidates),allow_empty=True):
        raise ValueError("Candidate bound differs")
    return candidates


def preview(memory,forward):
    server=a.parse_stamp(memory["server_at"])
    rows=memory["rows"];claims=[r for r in rows if r["slot"]>0]
    tried={c for r in rows for c in r["candidate_ids"]}
    out={"version":VERSION,"controller_id":CONTROLLER_ID,"as_of":memory["server_at"],
         "forward_evidence_id":forward["evidence_id"],"status":"NEED_SEED","claims_used":len(claims),
         "claims_remaining":MAX_ROUNDS-len(claims),"reserved_candidate_ids":len(tried),
         "tested_complete_candidates":sum(len(r["candidate_ids"]) for r in rows if r["status"]=="COMPLETE"),
         "max_llm_calls":0,"historical_gets":0,"execution":"DISABLED","paper_qualified":0,"candidates":[],"basis_id":None}
    if not memory["registered"]:out["status"]="ARENA_NOT_REGISTERED";return out
    seed=_seed(memory)
    if seed is None:return out
    if any(r["status"]=="RESERVED" and server<a.parse_stamp(r["claimed_at"])+timedelta(seconds=LEASE_SECONDS) for r in claims):
        out["status"]="BUSY";return out
    if len(claims)>=MAX_ROUNDS:out["status"]="BUDGET_EXHAUSTED";return out
    if any(r["claim_day"]==server.date().isoformat() for r in claims):
        out["status"]="DAILY_LIMIT";return out
    # New proposals only; prior reserved IDs include interrupted/failed claims.
    candidates=select_candidates(_diagnoses(seed,forward),tried)
    if not candidates:
        out["status"]="NO_UNTRIED_HYPOTHESIS";return out
    basis={"controller_id":CONTROLLER_ID,"seed_digest":rows[0]["receipt_digest"],"forward_evidence_id":forward["evidence_id"],
           "attempted_ids":sorted(tried),"candidate_ids":_ids(candidates)}
    out.update(status="READY",candidates=candidates,basis_id=a.digest(basis))
    return out


def run(memory_store,forward_store,market,*,mode,clock=None,monotonic=time.monotonic,run_id=None):
    if mode not in ("dry_run","save"):raise ValueError("Research mode differs")
    clock=clock or (lambda:datetime.now(timezone.utc))
    ref=market.account_ref()
    mem=validate_memory(memory_store.read(ref),ref)
    forward=e.evaluate(forward_store.read(ref),ref,now=clock())
    if market.account_ref()!=ref:raise ValueError("Paper identity changed")
    p=preview(mem,forward)
    out={**p,"mode":mode,"research_database_writes":0,"result":None}
    if p["status"]!="READY" or mode=="dry_run":return out
    run_id=run_id or secrets.token_hex(32)
    ids=_ids(p["candidates"])
    claim=memory_store.claim(ref,run_id,ids,p["basis_id"])
    if claim["code"]!="CLAIMED":
        out["status"]=claim["code"];return out
    out.update(research_database_writes=1,reservation_slot=claim["slot"])
    seed=_seed(mem);expected=_history(seed)
    tried={c for row in mem["rows"] for c in row["candidate_ids"]}
    prior=[]
    for row in mem["rows"]:
        if row["status"]=="COMPLETE":
            _,old=receipt_from_text(row["receipt_text"]);prior.extend(old["candidates"])
    why="RESEARCH_FAILED_OR_UNVERIFIED"
    def planner(discovery,fresh):
        nonlocal why
        if len(discovery)!=8:
            why="PLAN_CHANGED_OR_DISCOVERY_WITHHELD";raise ValueError("Frozen discovery incomplete")
        original,diag=h.freeze_plan(discovery,fresh)
        picked=select_candidates(diag,tried)
        if _ids(picked)!=ids:
            why="PLAN_CHANGED_OR_DISCOVERY_WITHHELD";raise ValueError("Reservation no longer matches diagnosis")
        return {**original,"candidates":picked,"controller_id":CONTROLLER_ID,"reservation_id":run_id,
                "reservation_basis":p["basis_id"]},diag
    class CountedMarket:
        def __init__(self,source):self.source=source;self.gets=0
        def account_ref(self):return self.source.account_ref()
        def fetch(self,*args):self.gets+=1;return self.source.fetch(*args)
    counted=CountedMarket(market)
    try:
        # h.run performs a second stable account read and enforces the historical
        # hashes before replays. Its default Step188 behavior remains unchanged.
        receipt=h.run(forward_store,counted,clock=clock,monotonic=monotonic,planner=planner,
                      expected_history=expected,prior_candidates=prior)
        r=h.validate_receipt(receipt)
        if (_ids(r["plan"]["candidates"])!=ids or r["plan"].get("reservation_id")!=run_id
            or r["plan"].get("reservation_basis")!=p["basis_id"] or market.account_ref()!=ref):
            raise ValueError("Reservation result differs")
        status="COMPLETE" if r["status"]=="COMPLETE" else "PARTIAL"
    except Exception:
        if market.account_ref()!=ref:raise RuntimeError("Research identity changed; reservation left unconfirmed")
        final=memory_store.finish(ref,run_id,"FAILED",reason=why)
        out.update(status="FAILED",research_database_writes=2,historical_gets=counted.gets,result={"reason":why},
                   claims_used=len(final["rows"])-1,claims_remaining=MAX_ROUNDS-(len(final["rows"])-1))
        return out
    # No failure fallback after an uncertain finish: leave it for independent read.
    final=memory_store.finish(ref,run_id,status,receipt=receipt,reason=FINAL_REASON[status])
    out.update(status=status,research_database_writes=2,historical_gets=r["bar_gets"],
               claims_used=len(final["rows"])-1,claims_remaining=MAX_ROUNDS-(len(final["rows"])-1),
               result={"report_digest":receipt["report_digest"],"verified_windows":r["verified_windows"],
                       "research_screen_met":r["research_screen_met"],"generated":len(r["candidates"]),
                       "experiment_key":r["experiment_key"],"next_action":r["next_action"]})
    return out


def make_stores():
    url=os.environ.get("SUPABASE_URL","")
    key=os.environ.get("STRATEGY_SHADOW_SUPABASE_KEY") or os.environ.get("SUPABASE_KEY","")
    return MemoryStore(url,key),e.EvaluationStore(url,key)


def main():
    parser=argparse.ArgumentParser(description="Bounded autonomous research memory controller")
    parser.add_argument("--mode",choices=("dry_run","save"),required=True)
    args=parser.parse_args()
    if args.mode=="save" and os.environ.get(CAPTURE_FLAG)!="1":
        print("Research controller capture disabled; no write.");return 1
    if any(os.environ.get(k)!="OFF" for k in ("ALPACA_PAPER_MANUAL_EXECUTION","ALPACA_PAPER_SUPERVISED_EXECUTION")):
        print("Legacy execution flags must be OFF.");return 1
    try:
        memory,forward=make_stores()
        market=h.HistoryMarket(os.environ.get("ALPACA_PAPER_API_KEY",""),os.environ.get("ALPACA_PAPER_SECRET_KEY",""))
        out=run(memory,forward,market,mode=args.mode)
        print(json.dumps(out,indent=2,allow_nan=False))
        return int(out["status"] in ("FAILED","PARTIAL","ARENA_NOT_REGISTERED"))
    except Exception:
        print("Research controller unavailable or unconfirmed. Read memory before retry; no broker orders possible.")
        return 1

if __name__=="__main__":raise SystemExit(main())
