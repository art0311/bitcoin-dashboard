"""Steps 44 / 55 / 57: same-hour shadow capture, cohort archive, optional virtual checkpoints and run receipts. No broker submission."""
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


def virtual44_sync(desk,ref,creds,*,write,db=None,report=None):
    """Advance only existing manually anchored fictional ledgers.

    The job has a restricted read identity, never a dashboard authorization.
    Each market is independent; an uncertain append is never retried in this
    invocation. The existing Step 43 SQL performs the atomic count/target guard.
    Return an alertable status separately from the already confirmed monitor.
    """
    if type(write) is not bool:raise ValueError("Invalid virtual checkpoint mode")
    if write and os.environ.get(VIRTUAL44_SWITCH)!="1":
        print("Virtual checkpoints: DISABLED (explicit repository opt-in not set).")
        capture55_observe(report,"mode_seen","DISABLED")
        return 0
    print("Virtual checkpoint mode:", "AUTO_CAPTURE_ENABLED" if write else "PREVIEW_ONLY (read only)")
    capture55_observe(report,"mode_seen","AUTO_CAPTURE_ENABLED" if write else "PREVIEW_ONLY")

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
        capture55_observe(report,"market_seen",market,code,details)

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
                last_saved_endpoint_utc=verified["cursor"].isoformat(),
                previous_saved_intervals=count,proposed_intervals=n,
                first_target_utc=p["targets"][0].isoformat(),last_target_utc=p["targets"][-1].isoformat())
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


def run(desk,mode,recorder=record,archiver=None,*,expected_ref=None,virtual_sync=None,monitor_receipt=None):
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
    capture57_observe(monitor_receipt,"evaluation_seen",observed,payload,mode)
    print(json.dumps({"mode":mode,"observed_utc":observed.isoformat(),"policy":payload["policy"],
        "context":payload["context"],"entries":payload["entries"],"source_ok":payload["source_ok"],
        "blocked_gates":payload["blocked_gates"],"asset_count":len(payload["decisions"]),
        "waiting_source_or_target":sum(x["signal"] in ("UNAVAILABLE","STALE_TARGET") for x in payload["decisions"])},indent=2))
    if mode=="save":
        capture57_observe(monitor_receipt,"shadow_started")
        status=recorder(desk,ref,observed,payload)
        capture57_observe(monitor_receipt,"shadow_seen",status)
        print("Shadow history:",status)
        if archiver is not None:
            try:
                if desk.read_paper("journal_identity",*creds)!=ref or not desk.monitor25_read_access(creds):
                    raise ValueError("Paper account or archive job access changed")
                capture57_observe(monitor_receipt,"archive_started")
                receipt=archiver(desk,ref)
                capture57_observe(monitor_receipt,"archive_seen",receipt)
                print("Cohort archive:",json.dumps(receipt,sort_keys=True))
            except Exception:
                capture57_observe(monitor_receipt,"archive_error")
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

def ensure_current(desk,recorder=record,archiver=None,*,reader=None,virtual_sync=None,monitor_receipt=None):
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
        capture57_observe(monitor_receipt,"preflight_seen",checked,current,"USE EXISTING",True)
        capture57_observe(monitor_receipt,"existing_seen",current,report["timeline"][-1]["evidence"]["observed"],report["timeline"][-1]["recorded"],checked)
        print(json.dumps({"mode":"ensure_current","slot_utc":current.isoformat(),
            "checked_utc":checked.isoformat(),"capture":"SKIPPED_ALREADY_RECORDED",
            "saved_observed_utc":report["timeline"][-1]["evidence"]["observed"].isoformat(),
            "saved_state":report["timeline"][-1]["recorded"]},indent=2))
        print("Shadow history: ALREADY_RECORDED (verified read; no new evaluation or record write).")
        if archiver is not None:
            try:
                if desk.read_paper("journal_identity",*creds)!=ref or not desk.monitor25_read_access(creds):
                    raise ValueError("Paper account or archive job access changed")
                capture57_observe(monitor_receipt,"archive_started")
                receipt=archiver(desk,ref)
                capture57_observe(monitor_receipt,"archive_seen",receipt)
                print("Cohort archive:",json.dumps(receipt,sort_keys=True))
            except Exception:
                capture57_observe(monitor_receipt,"archive_error")
                print("Cohort archive sync unconfirmed; existing shadow history retained. No automatic retry.")
                print("No broker orders submitted; no strategy ownership or execution authority.")
                # Independent virtual evidence can still be checked after the
                # confirmed shadow receipt; preserve the original nonzero exit.
                virtual44_after(desk,ref,creds,"save",virtual_sync)
                return 1
        virtual_result=virtual44_after(desk,ref,creds,"save",virtual_sync)
        print("No broker orders submitted; no strategy ownership or execution authority.")
        return virtual_result

    capture57_observe(monitor_receipt,"preflight_seen",checked,current,"EVALUATE ACTUAL HOUR",report is not None)
    print(json.dumps({"mode":"ensure_current","checked_utc":checked.isoformat(),
        "slot_utc":current.isoformat(),"capture":"ATTEMPT_FRESH_CURRENT"},indent=2))
    # Recheck identity inside the original save; its observation time comes from
    # the actual evaluation, including when the hour changes during job startup.
    return run(desk,"save",recorder,archiver,expected_ref=ref,virtual_sync=virtual_sync,monitor_receipt=monitor_receipt)


# Step 55: bounded, non-authorizing GitHub job summary. No database or API IO.
# The receipt consumes outcomes already emitted by the existing collector.
CAPTURE55_MARKETS=("US equities / ETFs","Crypto")


def capture55_count(value):
    return value if type(value) is int and 0<=value<=730 else None


def capture55_stamp(value):
    if not isinstance(value,str) or len(value)>40:return None
    try:
        stamp=datetime.fromisoformat(value)
        if stamp.tzinfo is None or stamp.utcoffset()!=timedelta(0):return None
        return stamp.astimezone(timezone.utc).isoformat(timespec="seconds")
    except (ValueError,TypeError,OverflowError):return None


class Capture55Receipt:
    """One in-memory receipt per invocation, never evidence of broker activity.

    Trigger metadata is GitHub-provided context, not derived from timestamps.
    workflow_dispatch does not distinguish external cron from manual dispatch.
    A rerun retains the original event, so attempt one is required for native
    scheduled first-attempt attribution. No external service is queried.
    """
    def __init__(self,mode,env=None):
        e=os.environ if env is None else env
        self.started=datetime.now(timezone.utc)
        self.mode=mode if mode in ("dry_run","save","ensure_current") else "UNKNOWN"
        self.github=e.get("GITHUB_ACTIONS")=="true"
        self.event=e.get("GITHUB_EVENT_NAME") if self.github and e.get("GITHUB_EVENT_NAME") in ("schedule","workflow_dispatch") else "UNKNOWN"
        def digits(v):
            return v if isinstance(v,str) and v.isascii() and v.isdigit() and 0<len(v)<=24 and not v.startswith("0") else None
        self.run_id=digits(e.get("GITHUB_RUN_ID")) if self.github else None
        self.attempt=digits(e.get("GITHUB_RUN_ATTEMPT")) if self.github else None
        self.summary_path=e.get("GITHUB_STEP_SUMMARY") if self.github else None
        self.capture_mode="NOT REACHED"
        self.markets={}
        self.invalid=False

    def mode_seen(self,mode):
        if self.capture_mode!="NOT REACHED" or mode not in ("DISABLED","PREVIEW_ONLY","AUTO_CAPTURE_ENABLED"):
            self.invalid=True;return
        # A dry run cannot represent an enabled writer; unknown is not success.
        if (self.mode=="dry_run" and mode!="PREVIEW_ONLY") or (self.mode!="dry_run" and mode=="PREVIEW_ONLY"):
            self.invalid=True;return
        self.capture_mode=mode

    def market_seen(self,market,code,details):
        if market not in CAPTURE55_MARKETS or market in self.markets:
            self.invalid=True;return
        row=dict(state="UNCONFIRMED",code="UNKNOWN",before=None,proposed=None,inserted=None,
            saved=None,first=None,last=None,endpoint=None)
        self.markets[market]=row
        before=capture55_count(details.get("previous_saved_intervals"))
        proposed=capture55_count(details.get("proposed_intervals"))
        inserted=capture55_count(details.get("inserted"))
        saved=capture55_count(details.get("saved_intervals"))
        first=capture55_stamp(details.get("first_target_utc"))
        last=capture55_stamp(details.get("last_target_utc"))
        endpoint=capture55_stamp(details.get("last_saved_endpoint_utc"))
        # Only the existing confirmed append/readback branch may supply this
        # combination. Verify the bounded counts and exact proposed range for
        # the summary; a later concurrent valid append can enlarge readback.
        if code=="RECORDED":
            if (self.capture_mode=="AUTO_CAPTURE_ENABLED" and self.mode!="dry_run"
                and before is not None and proposed is not None and proposed>0
                and inserted==proposed and saved is not None and before+inserted<=saved
                and first is not None and last is not None and endpoint is not None
                and first<=last<endpoint):
                row.update(state="APPEND CONFIRMED",code=code,before=before,proposed=proposed,
                    inserted=inserted,saved=saved,first=first,last=last,endpoint=endpoint)
            else:self.invalid=True
            return
        # No-op is a separate observation. An uncertain response/readback is
        # never displayed as zero new intervals: its write outcome is unknown.
        if code in ("COLLECTING","UP_TO_DATE") and self.capture_mode in ("PREVIEW_ONLY","AUTO_CAPTURE_ENABLED") and saved is not None and proposed==0:
            row.update(state="COLLECTING" if code=="COLLECTING" else "UP TO DATE",
                code=code,before=saved,proposed=0,inserted=0,saved=saved)
        elif code=="PREVIEW_ONLY" and self.capture_mode=="PREVIEW_ONLY" and saved is not None and proposed is not None and proposed>0 and first is not None and last is not None and first<=last:
            row.update(state="PREVIEW ONLY",code=code,before=saved,proposed=proposed,inserted=0,saved=saved,first=first,last=last)
        elif code=="ALREADY_RECORDED" and self.capture_mode=="AUTO_CAPTURE_ENABLED" and saved is not None and inserted==0:
            row.update(state="ALREADY RECORDED",code=code,before=before,proposed=proposed,inserted=0,saved=saved,endpoint=endpoint)
        elif code in ("MANUAL_ANCHOR_REQUIRED","BLOCKED","CHANGED_PREVIEW","APPEND_BLOCKED","UNCONFIRMED"):
            # On failures report only known preflight counts or leave unknown.
            # Don't expose free-form reasons, errors, account IDs or secrets.
            row.update(state="REVIEW REQUIRED",code=code,before=saved if code!="UNCONFIRMED" else None,
                proposed=proposed if code!="UNCONFIRMED" else None)
        else:self.invalid=True

    def trigger_label(self):
        if not self.github or self.run_id is None or self.attempt is None:return "Origin unverified"
        if self.attempt!="1":return "Rerun; not a new scheduled-trigger observation"
        if self.event=="schedule" and self.mode=="ensure_current":return "Native GitHub schedule (first attempt)"
        if self.event=="workflow_dispatch":return "Dispatch; manual vs external cron unverified"
        return "Origin unverified"

    def markdown(self,result):
        end=datetime.now(timezone.utc).isoformat(timespec="seconds")
        def val(v):return "—" if v is None else str(v)
        lines=["","## Step 55 · Virtual checkpoint capture receipt","",
            f"- Run ID: **{val(self.run_id)}** · attempt **{val(self.attempt)}** · event **{self.event}**",
            f"- Trigger evidence: **{self.trigger_label()}**",
            f"- Runner mode: **{self.mode}** · checkpoint mode: **{self.capture_mode}**",
            f"- Runner process result: **{'COMPLETED' if result==0 else 'REVIEW REQUIRED'}** (exit {0 if result==0 else 'nonzero'})",
            f"- Actual runner UTC: {self.started.isoformat(timespec='seconds')} to {end}","",
            "| Market | Capture result | Saved before | Proposed | New intervals | Saved at readback / observed |",
            "| --- | --- | ---: | ---: | ---: | ---: |"]
        for market in CAPTURE55_MARKETS:
            q=self.markets.get(market)
            if q is None:
                state="DISABLED" if self.capture_mode=="DISABLED" else "NOT REACHED / NO RECEIPT"
                lines.append(f"| {market} | {state} | — | — | — | — |")
            elif self.invalid:
                lines.append(f"| {market} | RECEIPT UNCONFIRMED | — | — | — | — |")
            else:
                state=q["state"] if q["code"] in ("RECORDED","COLLECTING","UP_TO_DATE","PREVIEW_ONLY","ALREADY_RECORDED") else f"{q['state']} ({q['code']})"
                lines.append(f"| {market} | {state} | {val(q['before'])} | {val(q['proposed'])} | {val(q['inserted'])} | {val(q['saved'])} |")
        lines.extend(["","### Exact capture evidence",""])
        confirmed=[]
        if not self.invalid:
            for market in CAPTURE55_MARKETS:
                q=self.markets.get(market)
                if q is None:continue
                if q["state"]=="APPEND CONFIRMED":
                    confirmed.append(market)
                    lines.append(f"- **{market}:** {q['inserted']} newly inserted original target(s), {q['first']} → {q['last']} (UTC, inclusive target range); verified saved endpoint {q['endpoint']}.")
                elif q["state"]=="PREVIEW ONLY":
                    lines.append(f"- **{market}:** proposed targets {q['first']} → {q['last']} (UTC); no append attempted.")
        if not confirmed:
            lines.append("- **No new checkpoint append confirmed in this invocation.**")
        elif self.trigger_label()=="Native GitHub schedule (first attempt)":
            lines.append("- Confirmed append on a native GitHub scheduled first attempt: "+", ".join(confirmed)+".")
        else:
            lines.append("- Confirmed append is runner evidence; this receipt does not establish an automatic external-cron trigger.")
        if self.invalid:lines.append("- Receipt fields inconsistent; review original job logs. No new append proof inferred.")
        if self.event=="workflow_dispatch":
            lines.append("- To corroborate cron-job.org initiation, compare its successful dispatch receipt and timing with this GitHub run. A manual dispatch uses the same event.")
        lines.extend(["","A green job, dry run, existing checkpoint, or no-op is not proof of a newly inserted checkpoint. "
            "The summary reports only this invocation; it is not an independent Step 45 accounting audit or persistent scheduler history. "
            "A missing summary may mean the Python step was never reached or summary publication failed. "
            "Research only; no strategy ownership or order authority.",""])
        return "\n".join(lines)

    def publish(self,result):
        if not self.summary_path:return
        # The existing GitHub runner owns this per-step summary file. A
        # summary failure must not retry a capture or change its exit status.
        with Path(self.summary_path).open("a",encoding="utf-8") as f:
            f.write(self.markdown(result))


def capture55_observe(report,method,*args):
    """Best-effort telemetry cannot alter the actual job/capture behavior."""
    if report is None:return
    try:getattr(report,method)(*args)
    except Exception:
        report.invalid=True
        print("Step 55 receipt observation incomplete; existing job logic unchanged.")


# Step 57: one invocation's existing Step25 and Step31 evidence. These
# fields do not participate in capture decisions, account scope, or retries.
def monitor57_utc(value):
    if value.tzinfo is None or value.utcoffset()!=timedelta(0):
        raise ValueError("Timestamp is not UTC")
    return value.isoformat(timespec="seconds")


def monitor57_payload_state(payload):
    if (type(payload["context"]) is not bool or type(payload["source_ok"]) is not bool
        or not isinstance(payload["blocked_gates"],list)
        or type(payload["entries"]) is not int or not 0<=payload["entries"]<=4):
        raise ValueError("Unexpected validated payload")
    state=("CONTEXT BLOCK" if not payload["context"] else "SOURCE BLOCK" if not payload["source_ok"] else
        "OTHER GATE BLOCK" if payload["blocked_gates"] else "CHECKS RECORDED")
    if payload["entries"] and not (payload["context"] and payload["source_ok"]):
        raise ValueError("Inconsistent candidate count")
    return state,payload["entries"]


class Capture57Receipt(Capture55Receipt):
    """Extend the existing virtual receipt with independently scoped stages.

    A successful insert RPC acknowledges a new hourly record; it is NOT a
    fresh independent read of the record. A duplicate RPC acknowledges no
    insert; the attempted payload must never be presented as saved evidence.
    A validated current-slot read is separate and can identify the saved state.
    """
    def __init__(self,mode,env=None):
        super().__init__(mode,env)
        self.monitor_invalid=False
        self.archive_invalid=False
        self.preflight=None
        self.preflight_at=None
        self.preflight_slot=None
        self.preflight_read=None
        self.slot=None
        self.observed=None
        self.observation_kind=None
        self.shadow_state="NOT REACHED"
        self.shadow_outcome=None
        self.hypothetical_entries=None
        self.new_shadow=None
        self.archive_state="NOT REACHED"
        self.considered=None
        self.inserted=None

    def preflight_seen(self,checked,current,decision,read_returned):
        if (self.mode!="ensure_current" or self.preflight is not None
            or type(read_returned) is not bool or decision not in ("USE EXISTING","EVALUATE ACTUAL HOUR")
            or current!=checked.replace(minute=0,second=0,microsecond=0)
            or (decision=="USE EXISTING" and not read_returned)):
            raise ValueError("Invalid current-slot preflight evidence")
        self.preflight_at=monitor57_utc(checked);self.preflight_slot=monitor57_utc(current)
        self.preflight=decision
        self.preflight_read="READ RETURNED" if read_returned else "READ UNCONFIRMED"

    def existing_seen(self,current,observed,recorded,checked):
        if (self.mode!="ensure_current" or self.preflight!="USE EXISTING"
            or self.shadow_state!="NOT REACHED" or current!=observed.replace(minute=0,second=0,microsecond=0)
            or observed>checked or monitor57_utc(current)!=self.preflight_slot
            or recorded not in ("CHECKS RECORDED","CONTEXT BLOCK","SOURCE BLOCK","OTHER GATE BLOCK")):
            raise ValueError("Invalid saved hour observation")
        self.slot=monitor57_utc(current);self.observed=monitor57_utc(observed)
        self.observation_kind="Verified existing saved observation"
        self.shadow_state="EXISTING SLOT VERIFIED"
        self.shadow_outcome=recorded;self.new_shadow=0

    def evaluation_seen(self,observed,payload,mode):
        if (self.shadow_state!="NOT REACHED" or mode not in ("dry_run","save")
            or mode!=("dry_run" if self.mode=="dry_run" else "save")
            or (self.mode=="ensure_current" and self.preflight!="EVALUATE ACTUAL HOUR")):
            raise ValueError("Unexpected monitor evaluation")
        state,entries=monitor57_payload_state(payload)
        self.slot=monitor57_utc(observed.replace(minute=0,second=0,microsecond=0))
        self.observed=monitor57_utc(observed)
        self.observation_kind="Current evaluation (not a saved read)"
        self.shadow_outcome=state;self.hypothetical_entries=entries
        self.shadow_state="PREVIEW ONLY" if mode=="dry_run" else "EVALUATED · INSERT NOT REACHED"
        self.new_shadow=0 if mode=="dry_run" else None

    def shadow_started(self):
        if self.shadow_state!="EVALUATED · INSERT NOT REACHED":raise ValueError("Unexpected shadow insert")
        self.shadow_state="INSERT ATTEMPTED · UNCONFIRMED"

    def shadow_seen(self,status):
        if self.shadow_state!="INSERT ATTEMPTED · UNCONFIRMED":raise ValueError("Unexpected shadow acknowledgement")
        if status=="RECORDED":
            self.shadow_state="NEW RECORD ACKNOWLEDGED";self.new_shadow=1
            self.observation_kind="Acknowledged new observation (not independent readback)"
        elif status=="ALREADY_RECORDED":
            self.shadow_state="DUPLICATE ACKNOWLEDGED";self.new_shadow=0
            self.observation_kind="Attempted evaluation; existing observation not read"
            # This evaluation's values may differ from the immutable winner.
            self.shadow_outcome=None;self.hypothetical_entries=None
        else:raise ValueError("Unconfirmed shadow insert")

    def archive_started(self):
        # The actual runner calls this only after confirmed shadow capture
        # or verified preflight. Do not depend on unrelated telemetry state.
        if self.mode=="dry_run" or self.archive_state!="NOT REACHED":
            raise ValueError("Unexpected cohort archive stage")
        self.archive_state="SYNC ATTEMPTED · UNCONFIRMED"

    def archive_seen(self,receipt):
        if (self.archive_state!="SYNC ATTEMPTED · UNCONFIRMED"
            or not isinstance(receipt,dict) or set(receipt)!={"code","considered","inserted"} or receipt["code"]!="SYNCED"
            or type(receipt["considered"]) is not int or type(receipt["inserted"]) is not int
            or not 0<=receipt["inserted"]<=receipt["considered"]<=1008):
            raise ValueError("Invalid cohort archive receipt")
        self.considered=receipt["considered"];self.inserted=receipt["inserted"]
        self.archive_state="SYNC ACKNOWLEDGED" if self.inserted else "NO NEW COHORTS ACKNOWLEDGED"

    def archive_error(self):
        if self.archive_state=="NOT REACHED":self.archive_state="NOT ATTEMPTED · REVIEW REQUIRED"
        elif self.archive_state=="SYNC ATTEMPTED · UNCONFIRMED":pass
        else:raise ValueError("Inconsistent archive error")

    def monitor_markdown(self):
        def val(v):return "—" if v is None else str(v)
        shadow="RECEIPT UNCONFIRMED" if self.monitor_invalid else self.shadow_state
        archive=("RECEIPT UNCONFIRMED" if self.archive_invalid else "SKIPPED DRY RUN" if self.mode=="dry_run" else self.archive_state)
        lines=["","## Step 57 · Hourly shadow and cohort archive receipt","",
            "| Stage | Result | New records in this invocation |",
            "| --- | --- | ---: |",
            f"| Step 25 hourly shadow | {shadow} | {val(None if self.monitor_invalid else self.new_shadow)} |",
            f"| Step 31 cohort archive | {archive} | {val(None if self.archive_invalid else 0 if self.mode=='dry_run' else self.inserted)} |",
            ""]
        if self.monitor_invalid:
            lines.append("- **Hourly receipt inconsistent; inspect original logs.** No hourly evidence inferred.")
        else:
            if self.preflight is not None:
                lines.append(f"- Current-hour preflight: **{self.preflight}** ({self.preflight_read}) · checked {self.preflight_at} · slot {self.preflight_slot}.")
            if self.slot is not None:
                lines.append(f"- Actual UTC observation slot: **{self.slot}** · observed {self.observed} · {self.observation_kind}.")
            if self.preflight_slot is not None and self.slot is not None and self.preflight_slot!=self.slot:
                lines.append("- Hour rolled between preflight and evaluation; only the actual observation slot is reported as the capture slot.")
            if self.shadow_outcome is not None:
                prefix=("Saved checks" if self.shadow_state=="EXISTING SLOT VERIFIED" else
                    "Acknowledged checks" if self.shadow_state=="NEW RECORD ACKNOWLEDGED" else "Evaluated checks (not confirmed saved)")
                state=("NO FLAGGED GATES" if self.shadow_outcome=="CHECKS RECORDED" and self.shadow_state not in
                    ("EXISTING SLOT VERIFIED","NEW RECORD ACKNOWLEDGED") else self.shadow_outcome)
                lines.append(f"- {prefix}: **{state}**.")
                if self.hypothetical_entries is not None:
                    lines.append(f"- Hypothetical entry candidates in that evaluation: {self.hypothetical_entries}; no broker orders.")
            if self.shadow_state=="DUPLICATE ACKNOWLEDGED":
                lines.append("- Existing slot won the insert race or was already recorded; saved observation and saved checks were not independently read.")
        if self.archive_invalid:
            lines.append("- **Cohort receipt inconsistent; inspect original logs.** No archive count inferred.")
        elif self.considered is not None:
            lines.append(f"- Cohort archive RPC: {self.considered} considered, {self.inserted} newly acknowledged.")
        elif archive=="SYNC ATTEMPTED · UNCONFIRMED":
            lines.append("- Archive response unconfirmed; new cohort count unknown. Do not infer zero or retry in the same run.")
        lines.extend(["","The existing hourly slot is not overwritten. An acknowledged insert is not a fresh independent ledger read. "
            "The saved context/source review may be blocked even when capture succeeds. The three stages (hourly shadow, cohort archive, virtual checkpoint) are separate; "
            "a failure in one does not erase earlier confirmed evidence. This receipt describes only this invocation. "
            "Use Step 38 for retained monitoring coverage and Step 55 above for virtual checkpoint readback. No scheduler-origin inference from timestamps, strategy ownership, or order authority.",""])
        return "\n".join(lines)

    def markdown(self,result):
        return super().markdown(result)+self.monitor_markdown()


def capture57_observe(receipt,method,*args):
    if receipt is None:return
    try:getattr(receipt,method)(*args)
    except Exception:
        # Do not invalidate valid Step55 evidence or change any job outcome.
        if method.startswith("archive_"):receipt.archive_invalid=True
        else:receipt.monitor_invalid=True
        print("Step 57 receipt observation incomplete; existing job logic unchanged.")


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--mode",choices=("dry_run","save","ensure_current"),default="dry_run")
    args=p.parse_args()
    report=Capture57Receipt(args.mode)
    def collector(desk,ref,creds,*,write):
        return virtual44_sync(desk,ref,creds,write=write,report=report)
    result=1
    try:
        desk=load_desk()
        if args.mode=="ensure_current":
            result=ensure_current(desk,archiver=archive_cohorts,virtual_sync=collector,monitor_receipt=report)
        else:
            result=run(desk,args.mode,archiver=archive_cohorts,virtual_sync=collector,monitor_receipt=report)
        return result
    except Exception:
        print("Shadow job failed safely. Check paper credentials, source code and database setup; no broker orders submitted.")
        return 1
    finally:
        try:report.publish(result)
        except Exception:
            print("Step 55 job summary unavailable; use original run logs. No additional capture attempted.")

if __name__=="__main__":
    raise SystemExit(main())
