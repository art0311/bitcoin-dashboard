"""Step 25 shadow monitor + Step 31 compact cohort archive sync. No broker submission."""
from __future__ import annotations
import argparse
import importlib.util
from datetime import datetime, timezone
import json
import os
from pathlib import Path

ROOT=Path(__file__).resolve().parent

def load_desk():
    path=ROOT/"pages"/"2_Alpaca_Trading_Desk.py"
    spec=importlib.util.spec_from_file_location("step25_desk_readonly",path)
    if spec is None or spec.loader is None:raise ValueError("Desk source unavailable")
    desk=importlib.util.module_from_spec(spec)
    spec.loader.exec_module(desk)
    return desk

def record(desk,ref,observed,payload):
    """Only this separate job writes shadow observations. No other write RPC."""
    from strategy_shadow_core import Ledger
    from urllib.request import Request,build_opener
    cfg=Ledger(desk.journal_secret("SUPABASE_URL"),desk.journal_secret("STRATEGY_SHADOW_SUPABASE_KEY") or desk.journal_secret("SUPABASE_KEY"))
    url=cfg.base+"rpc/strategy_monitor_record"
    body={"p_account_ref":ref,"p_observed_utc":observed.isoformat(),"p_payload":desk.monitor25_validate(payload)}
    req=Request(url,headers=cfg.headers,method="POST",data=json.dumps(body,allow_nan=False,separators=(",",":")).encode())
    try:
        with build_opener(desk.NoRedirect()).open(req,timeout=15) as response:
            if response.geturl()!=url:raise ValueError("Unexpected response URL")
            raw=response.read(4097)
        if len(raw)>4096:raise ValueError("Oversized record receipt")
        r=json.loads(raw)
        if set(r)!={"code","slot_utc"} or r["code"] not in ("RECORDED","ALREADY_RECORDED"):
            raise ValueError("Unconfirmed record")
        if desk.planner_timestamp(r["slot_utc"])!=observed.replace(minute=0,second=0,microsecond=0):
            raise ValueError("Mismatched observation slot")
        return r["code"]
    except Exception:raise RuntimeError("Shadow record not confirmed; use history read to recover. No retry performed.") from None


def archive_cohorts(desk,ref):
    """Only the server-derived archive sync; no caller-supplied values or broker mutation."""
    from strategy_shadow_core import Ledger
    from urllib.request import Request,build_opener
    if not isinstance(ref,str) or not desk.JOURNAL_REF.fullmatch(ref):
        raise ValueError("Invalid account scope")
    cfg=Ledger(desk.journal_secret("SUPABASE_URL"),desk.journal_secret("STRATEGY_SHADOW_SUPABASE_KEY") or desk.journal_secret("SUPABASE_KEY"))
    url=cfg.base+"rpc/strategy_cohort_archive_sync"
    req=Request(url,headers=cfg.headers,method="POST",
        data=json.dumps({"p_account_ref":ref},allow_nan=False,separators=(",",":")).encode())
    try:
        with build_opener(desk.NoRedirect()).open(req,timeout=30) as response:
            if response.geturl()!=url:raise ValueError("Unexpected archive URL")
            raw=response.read(4097)
        if len(raw)>4096:raise ValueError("Oversized archive receipt")
        r=json.loads(raw)
        if (not isinstance(r,dict) or set(r)!={"code","considered","inserted"} or r["code"]!="SYNCED"
            or type(r["considered"]) is not int or type(r["inserted"]) is not int
            or not 0<=r["inserted"]<=r["considered"]<=1008):
            raise ValueError("Archive sync unconfirmed")
        return r
    except Exception:raise RuntimeError("Archive sync not confirmed; retry only through the next normal save run.") from None


def run(desk,mode,recorder=record,archiver=None):
    if mode not in ("dry_run","save"):raise ValueError("Invalid monitor mode")
    creds=tuple(os.environ.get(k,"").strip() for k in desk.CREDENTIALS[:2])
    if not desk.monitor25_read_access(creds):
        raise ValueError("Missing paper configuration or shadow-only job flags")
    ref=desk.read_paper("journal_identity",*creds)
    if not desk.JOURNAL_REF.fullmatch(ref):raise ValueError("Unknown paper account scope")
    # If reads fail, persist only a blocked observation for a reverified account.
    # No source fallback, no invented FLAT positions and no stale review reuse.
    failed=False
    try:
        h=desk.decision24_load(creds,monitor=True)
    except Exception:
        h=None;failed=True
    if h is not None and h["ref"]!=ref:raise ValueError("Paper account scope changed")
    if desk.read_paper("journal_identity",*creds)!=ref or not desk.monitor25_read_access(creds):
        raise ValueError("Paper account or job access changed")
    observed=datetime.now(timezone.utc)
    if h is None:
        payload=desk.monitor25_payload()
    else:
        try:
            inputs=desk.planner_inputs(10,500,500)
            result=desk.decision24_build(h,inputs,observed,desk.fill_audit_flags_off())
            payload=desk.monitor25_payload(result)
        except Exception:
            payload=desk.monitor25_payload();failed=True
    payload=desk.monitor25_validate(payload)
    print(json.dumps({"mode":mode,"observed_utc":observed.isoformat(),"policy":payload["policy"],
        "context":payload["context"],"entries":payload["entries"],"source_ok":payload["source_ok"],
        "blocked_gates":payload["blocked_gates"],"asset_count":len(payload["decisions"]),
        "waiting_source_or_target":sum(x["signal"] in ("UNAVAILABLE","STALE_TARGET") for x in payload["decisions"])},indent=2))
    if mode=="save":
        status=recorder(desk,ref,observed,payload)
        print("Shadow history:",status)
        if archiver is not None:
            try:
                if desk.read_paper("journal_identity",*creds)!=ref or not desk.monitor25_read_access(creds):
                    raise ValueError("Paper account or archive job access changed")
                receipt=archiver(desk,ref)
                print("Cohort archive:",json.dumps(receipt,sort_keys=True))
            except Exception:
                # Step 25 capture is already committed. Missing archive migration
                # or ambiguous receipt must not roll back/recreate that snapshot.
                print("Cohort archive sync unconfirmed; Step 25 shadow history was confirmed. Check Step 31 SQL and rerun the normal save job; no automatic retry.")
                failed=True
    else:
        print("DRY RUN: no database record written.")
    print("No broker orders submitted; no strategy ownership or execution authority.")
    return 1 if failed else 0

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--mode",choices=("dry_run","save"),default="dry_run")
    args=p.parse_args()
    try:return run(load_desk(),args.mode,archiver=archive_cohorts)
    except Exception:
        print("Shadow job failed safely. Check paper credentials, source code and database setup; no broker orders submitted.")
        return 1

if __name__=="__main__":
    raise SystemExit(main())
