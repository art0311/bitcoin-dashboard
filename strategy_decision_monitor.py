"""Step 44: same-hour shadow capture, cohort archive and optional virtual checkpoint advancement. No broker submission."""
from __future__ import annotations
import argparse
import importlib.util
from datetime import datetime, timedelta, timezone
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
    """Write only the deduplicated Step 25 shadow observation via this RPC."""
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


VIRTUAL44_SWITCH="STRATEGY_VIRTUAL_REPLAY_CAPTURE"


def virtual44_sync(desk,ref,creds,*,write,db=None):
    """Advance only existing manually anchored fictional ledgers.

    The job has a restricted read identity, never a dashboard authorization.
    Each market is independent; an uncertain append is never retried in this
    invocation. The existing Step 43 SQL performs the atomic count/target guard.
    Return an alertable status separately from the already confirmed monitor.
    """
    if type(write) is not bool:raise ValueError("Invalid virtual checkpoint mode")
    if write and os.environ.get(VIRTUAL44_SWITCH)!="1":
        print("Virtual checkpoints: DISABLED (explicit repository opt-in not set).")
        return 0
    print("Virtual checkpoint mode:", "AUTO_CAPTURE_ENABLED" if write else "PREVIEW_ONLY (read only)")

    def guard(require_enabled=False):
        if (not desk.monitor25_read_access(creds) or desk.fill_audit_flags_off() is not True
            or not isinstance(ref,str) or not desk.JOURNAL_REF.fullmatch(ref)
            or (require_enabled and os.environ.get(VIRTUAL44_SWITCH)!="1")
            or desk.read_paper("journal_identity",*creds)!=ref
            or not desk.monitor25_read_access(creds) or desk.fill_audit_flags_off() is not True
            or (require_enabled and os.environ.get(VIRTUAL44_SWITCH)!="1")):
            raise ValueError("Virtual job access or account changed")

    def fresh(market):
        guard(write)
        h=desk.durable43_load(creds,market,db,monitor=True)
        if (h["ref"]!=ref or h["binding"]!=desk.account_binding(creds) or h["market"]!=market
            or h["flags_off"] is not True
            or not desk.risk_snapshot_fresh(h["started"],h["finished"],datetime.now(timezone.utc))):
            raise ValueError("Invalid or expired virtual review")
        return h

    def emit(market,code,**details):
        print("Virtual checkpoints:",json.dumps(dict(market=market,code=code,**details),sort_keys=True))

    failed=False
    for market in desk.REPLAY42_ASSETS:
        try:
            guard(write)
            if db is None:db=desk.Durable43DB()
            h=fresh(market);a=h["archive"];p=h["proposal"]
            count=a["count"];n=len(p["targets"])
            if a["anchor"] is None:
                emit(market,"MANUAL_ANCHOR_REQUIRED",saved_intervals=count,proposed_intervals=n)
                failed=True
                continue
            if p["status"] in ("BLOCKED","UNAVAILABLE"):
                emit(market,"BLOCKED",saved_intervals=count,reason=p["reason"])
                failed=True
                continue
            if not p["can_save"]:
                emit(market,"COLLECTING" if p["status"] in ("COLLECTING","WAITING") else "UP_TO_DATE",
                    saved_intervals=count,proposed_intervals=0)
                continue
            if not n or p["anchor"]!=a["anchor"] or p["count"]!=count:
                raise ValueError("Invalid anchored proposal")
            if not write:
                emit(market,"PREVIEW_ONLY",saved_intervals=count,proposed_intervals=n,
                    first_target_utc=p["targets"][0].isoformat(),last_target_utc=p["targets"][-1].isoformat())
                continue
            # Re-read source and history before any write; never auto-expand an
            # earlier proposal if new evidence arrives or another save wins.
            check=fresh(market)
            if desk.durable43_contains(check,p):
                emit(market,"ALREADY_RECORDED",saved_intervals=check["archive"]["count"],inserted=0)
                continue
            if (desk.durable43_signature(h)!=desk.durable43_signature(check)
                or not check["proposal"]["can_save"] or check["archive"]["anchor"]!=a["anchor"]):
                emit(market,"CHANGED_PREVIEW",saved_intervals=check["archive"]["count"])
                failed=True
                continue
            guard(True)
            if not desk.risk_snapshot_fresh(check["started"],check["finished"],datetime.now(timezone.utc)):
                raise ValueError("Virtual write review expired")
            receipt=db.append(ref,market,p["anchor"],count,p["targets"])
            if receipt["code"] not in ("RECORDED","ALREADY_RECORDED"):
                emit(market,"APPEND_BLOCKED",saved_intervals=count,receipt=receipt["code"])
                failed=True
                continue
            # Confirm the append from a fresh exact archive read/replay; do not
            # treat transport success or a JSON receipt alone as saved evidence.
            guard(True)
            verified=desk.durable43_restore(db,ref,market)
            guard(True)
            if (not desk.durable43_contains({"archive":verified},p)
                or verified["count"]<receipt["count"]
                or verified["checkpoints"][:count]!=a["checkpoints"]
                or verified["anchor_saved"]!=a["anchor_saved"]):
                raise ValueError("Unconfirmed virtual append readback")
            emit(market,receipt["code"],saved_intervals=verified["count"],inserted=receipt["inserted"],
                last_saved_endpoint_utc=verified["cursor"].isoformat())
        except Exception:
            emit(market,"UNCONFIRMED",detail="Check Step 43 source/archive and job access; no in-process retry.")
            failed=True
    return 1 if failed else 0


def virtual44_after(desk,ref,creds,mode,virtual_sync):
    if virtual_sync is None:return 0
    try:
        return virtual_sync(desk,ref,creds,write=mode!="dry_run")
    except Exception:
        print("Virtual checkpoint collection unconfirmed; existing shadow history retained. No automatic retry.")
        return 1


def run(desk,mode,recorder=record,archiver=None,*,expected_ref=None,virtual_sync=None):
    if mode not in ("dry_run","save"):raise ValueError("Invalid monitor mode")
    creds=tuple(os.environ.get(k,"").strip() for k in desk.CREDENTIALS[:2])
    if not desk.monitor25_read_access(creds):
        raise ValueError("Missing paper configuration or shadow-only job flags")
    ref=desk.read_paper("journal_identity",*creds)
    if not isinstance(ref,str) or not desk.JOURNAL_REF.fullmatch(ref):raise ValueError("Unknown paper account scope")
    if expected_ref is not None and ref!=expected_ref:raise ValueError("Paper account scope changed before capture")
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
    # Separate research result: an already committed shadow record is never
    # rolled back or recreated on checkpoint failure.
    virtual_result=virtual44_after(desk,ref,creds,mode,virtual_sync)
    print("No broker orders submitted; no strategy ownership or execution authority.")
    return 1 if failed or virtual_result else 0

def ensure_current(desk,recorder=record,archiver=None,*,reader=None,virtual_sync=None):
    """Check the exact actual UTC hour, never the nominal scheduled hour.

    The first saved observation wins, even when blocked. A separate invocation
    can recover an unconfirmed capture; never retry an ambiguous write in-process.
    Step 25's account/hour uniqueness remains the authoritative race guard.
    """
    creds=tuple(os.environ.get(k,"").strip() for k in desk.CREDENTIALS[:2])
    if not desk.monitor25_read_access(creds):
        raise ValueError("Missing paper configuration or shadow-only job flags")
    ref=desk.read_paper("journal_identity",*creds)
    if not isinstance(ref,str) or not desk.JOURNAL_REF.fullmatch(ref):
        raise ValueError("Unknown paper account scope")

    report=None
    try:
        raw=(reader if reader is not None else desk.Mon36ReadDB()).read(ref,48)
        report=desk.mon36_report(raw,48,datetime.now(timezone.utc))
    except Exception:
        # Never assume absence or success from an unavailable/malformed read.
        # The original atomic insert can safely attempt a fresh current capture.
        print("Current-slot preflight unconfirmed; using normal deduplicated save.")

    if desk.read_paper("journal_identity",*creds)!=ref or not desk.monitor25_read_access(creds):
        raise ValueError("Paper account or job access changed")
    checked=datetime.now(timezone.utc)
    current=checked.replace(minute=0,second=0,microsecond=0)
    if (report is not None and report["current"]==current
        and desk.prep_current_time(report["asof"],checked,timedelta(minutes=5))
        and report["timeline"][-1]["slot"]==current
        and report["timeline"][-1]["state"]=="RECORDED"):
        print(json.dumps({"mode":"ensure_current","slot_utc":current.isoformat(),
            "checked_utc":checked.isoformat(),"capture":"SKIPPED_ALREADY_RECORDED",
            "saved_observed_utc":report["timeline"][-1]["evidence"]["observed"].isoformat(),
            "saved_state":report["timeline"][-1]["recorded"]},indent=2))
        print("Shadow history: ALREADY_RECORDED (verified read; no new evaluation or record write).")
        if archiver is not None:
            try:
                if desk.read_paper("journal_identity",*creds)!=ref or not desk.monitor25_read_access(creds):
                    raise ValueError("Paper account or archive job access changed")
                receipt=archiver(desk,ref)
                print("Cohort archive:",json.dumps(receipt,sort_keys=True))
            except Exception:
                print("Cohort archive sync unconfirmed; existing shadow history retained. No automatic retry.")
                print("No broker orders submitted; no strategy ownership or execution authority.")
                # Independent virtual evidence can still be checked after the
                # confirmed shadow receipt; preserve the original nonzero exit.
                virtual44_after(desk,ref,creds,"save",virtual_sync)
                return 1
        virtual_result=virtual44_after(desk,ref,creds,"save",virtual_sync)
        print("No broker orders submitted; no strategy ownership or execution authority.")
        return virtual_result

    print(json.dumps({"mode":"ensure_current","checked_utc":checked.isoformat(),
        "slot_utc":current.isoformat(),"capture":"ATTEMPT_FRESH_CURRENT"},indent=2))
    # Recheck identity inside the original save; its observation time comes from
    # the actual evaluation, including when the hour changes during job startup.
    return run(desk,"save",recorder,archiver,expected_ref=ref,virtual_sync=virtual_sync)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--mode",choices=("dry_run","save","ensure_current"),default="dry_run")
    args=p.parse_args()
    try:
        desk=load_desk()
        if args.mode=="ensure_current":return ensure_current(desk,archiver=archive_cohorts,virtual_sync=virtual44_sync)
        return run(desk,args.mode,archiver=archive_cohorts,virtual_sync=virtual44_sync)
    except Exception:
        print("Shadow job failed safely. Check paper credentials, source code and database setup; no broker orders submitted.")
        return 1

if __name__=="__main__":
    raise SystemExit(main())
