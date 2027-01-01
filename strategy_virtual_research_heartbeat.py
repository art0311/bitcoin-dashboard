"""Step 208 · Optional external research automation heartbeat.

Only the three fixed terminal workflow signals (or explicit one-time setup
pings) leave GitHub, via UUID-only Healthchecks.io URLs. Never send research
records, account identities, orders, logs, response payloads, or credentials.
Scheduled jobs alone send ongoing signals. Manual setup is blocked once
heartbeat delivery is enabled. No dispatch, recovery, DB or broker capability.
"""
from __future__ import annotations

import argparse
import json
import os
import re
from urllib.request import Request, HTTPRedirectHandler, build_opener

import strategy_virtual_research_schedule_source as ss

VERSION = "STEP208_RESEARCH_HEARTBEAT_V1"
ENABLE_FLAG = "STRATEGY_VIRTUAL_HEARTBEAT_ENABLED"
WORKERS = {
    "watchdog": ("Step 206 · Research watchdog", "STRATEGY_VIRTUAL_WATCHDOG_HEARTBEAT_URL",
                 "STRATEGY_VIRTUAL_WATCHDOG_ENABLED", "52 1,5,9,13,17,21 * * *"),
    "recovery": ("Step 203 · Research recovery", "STRATEGY_VIRTUAL_RECOVERY_HEARTBEAT_URL",
                 "STRATEGY_VIRTUAL_RECOVERY_ENABLED", "12 2,6,10,14,18,22 * * *"),
    "audit": ("Step 207 · Schedule audit", "STRATEGY_VIRTUAL_SCHEDULE_AUDIT_HEARTBEAT_URL",
              "STRATEGY_VIRTUAL_SCHEDULE_AUDIT_ENABLED", "17 13 * * *"),
}
URL_RE = re.compile(r"https://hc-ping\.com/[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}\Z")
RESPONSE_LIMIT = 128
TIMEOUT_SECONDS = 8
JOBS_RESPONSE_LIMIT = 1_000_000
RECOVERY_NAMES = {
    "recovery (arena, virtual-arena-forward-step186)",
    "recovery (family, virtual-arena-family-forward-step191)",
    "recovery (expansion, multi-asset-prospective-forward-step200)",
}


class NoRedirect(HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        return None


def valid_url(value):
    return isinstance(value,str) and bool(URL_RE.fullmatch(value))


def flag(value):
    return "ENABLED" if value=="1" else "DISABLED" if value=="0" else "UNSET" if value in ("",None) else "INVALID"


def deliver(url, result):
    """Exactly one bounded GET. No redirect, query, body, logs, or retry."""
    if not valid_url(url) or result not in ("success","failure","cancelled"):
        raise ValueError("Heartbeat request not permitted")
    target = url if result=="success" else url+"/fail"
    try:
        request=Request(target,headers={"User-Agent":"research-heartbeat"},method="GET")
        with build_opener(NoRedirect()).open(request,timeout=TIMEOUT_SECONDS) as response:
            if response.geturl()!=target or response.status!=200:
                return False
            body=response.read(RESPONSE_LIMIT+1)
        return len(body)<=RESPONSE_LIMIT and body.strip()==b"OK"
    except Exception:
        # Never expose a URL, response body, or private error/traceback.
        return False


def verify_recovery_jobs(payload, run_id):
    """A success acknowledgment requires all three terminal matrix results."""
    if not isinstance(payload,dict) or not isinstance(payload.get("jobs"),list):
        return None
    jobs=payload["jobs"]
    if type(payload.get("total_count")) is not int or payload["total_count"]!=len(jobs) or len(jobs)>10:
        return None
    seen={}
    for job in jobs:
        if not isinstance(job,dict) or not isinstance(job.get("name"),str):
            return None
        name=job["name"]
        if name not in RECOVERY_NAMES:
            # One downstream runner may itself be visible in the listing.
            if name!="heartbeat":
                return None
            continue
        if name in seen or job.get("run_id")!=run_id or job.get("run_attempt")!=1:
            return None
        if job.get("status")!="completed" or job.get("conclusion") not in (
            "success","failure","cancelled","skipped","timed_out","action_required","neutral","stale","startup_failure"):
            return None
        seen[name]=job["conclusion"]
    if set(seen)!=RECOVERY_NAMES:
        return None
    return "success" if all(v=="success" for v in seen.values()) else "failure"


def recovery_result(repo, run_id, attempt, token):
    """One bounded read-only GET; refuse to signal success on ambiguous evidence."""
    if (not isinstance(repo,str) or not re.fullmatch(r"[A-Za-z0-9_.-]+/[A-Za-z0-9_.-]+",repo)
        or any(x in (".","..") for x in repo.split("/"))
        or not isinstance(run_id,str) or not re.fullmatch(r"[1-9][0-9]{0,19}",run_id)
        or attempt!="1" or not token or not isinstance(token,str)):
        return None
    target=f"https://api.github.com/repos/{repo}/actions/runs/{run_id}/attempts/1/jobs?per_page=10"
    try:
        request=Request(target,headers={"Authorization":"Bearer "+token,
                        "Accept":"application/vnd.github+json","X-GitHub-Api-Version":"2022-11-28",
                        "User-Agent":"research-heartbeat"},method="GET")
        with build_opener(NoRedirect()).open(request,timeout=TIMEOUT_SECONDS) as response:
            if response.geturl()!=target or response.status!=200:
                return None
            data=response.read(JOBS_RESPONSE_LIMIT+1)
        if len(data)>JOBS_RESPONSE_LIMIT:
            return None
        return verify_recovery_jobs(json.loads(data),int(run_id))
    except Exception:
        return None


def setup_config(urls, flags, enabled):
    if set(urls)!=set(WORKERS) or set(flags)!=set(WORKERS):
        raise ValueError("Heartbeat configuration roster differs")
    duplicate={v for v in urls.values() if valid_url(v) and list(urls.values()).count(v)>1}
    rows=[]
    for name in WORKERS:
        value=urls[name]
        state="MISSING" if not value else "INVALID" if not valid_url(value) else "DUPLICATE" if value in duplicate else "CONFIGURED"
        rows.append(dict(worker=name,label=WORKERS[name][0],secret=WORKERS[name][1],
                         cron_utc=WORKERS[name][3],url_state=state,worker_flag=flag(flags[name]),
                         signal="NOT_SENT"))
    ok=all(x["url_state"]=="CONFIGURED" and x["worker_flag"]=="ENABLED" for x in rows) and flag(enabled)!="INVALID"
    return rows,ok


def setup(mode, urls, flags, enabled, *, event, ref, sender=deliver):
    if mode not in ("dry_run","arm") or ref!="refs/heads/main" or event!="workflow_dispatch":
        raise ValueError("Manual setup on main required")
    rows,ok=setup_config(urls,flags,enabled)
    attempts=0
    if not ok:
        state="CONFIGURATION_REQUIRED"
    elif mode=="dry_run":
        state="READY_TO_ARM" if flag(enabled) in ("UNSET","DISABLED") else "CONFIGURED_ALREADY_ENABLED"
    elif flag(enabled) not in ("UNSET","DISABLED"):
        state="ARM_BLOCKED_WHILE_ENABLED"
    else:
        # Explicit setup only. All URLs must pass before sending any ping.
        # This initial success is NOT a scheduled-run receipt.
        for q in rows:
            attempts+=1
            try:
                accepted=sender(urls[q["worker"]],"success") is True
            except Exception:
                accepted=False
            q["signal"]="BOOTSTRAP_ACKNOWLEDGED" if accepted else "DELIVERY_UNCONFIRMED"
        state="ARMED" if all(q["signal"]=="BOOTSTRAP_ACKNOWLEDGED" for q in rows) else "BOOTSTRAP_PARTIAL_OR_UNCONFIRMED"
    return {"version":VERSION,"mode":mode,"status":state,"heartbeat_flag":flag(enabled),
            "configured_checks":sum(x["url_state"]=="CONFIGURED" for x in rows),"planned_checks":len(WORKERS),
            "pings_attempted":attempts,"pings_acknowledged":sum(x["signal"]=="BOOTSTRAP_ACKNOWLEDGED" for x in rows),
            "rows":rows,"execution":"DISABLED"}


def scheduled(name, url, enabled, worker_enabled, result, *, event, ref, attempt, sender=deliver, matrix_verifier=None, trigger_mode=None, selected=None):
    if name not in WORKERS:
        raise ValueError("Unknown heartbeat worker")
    r={"version":VERSION,"mode":"scheduled","worker":name,"label":WORKERS[name][0],
       "heartbeat_flag":flag(enabled),"worker_flag":flag(worker_enabled),"pings_attempted":0,
       "pings_acknowledged":0,"signal":"NOT_SENT"}
    if not ss.permitted(event,trigger_mode,selected,ref):
        return {**r,"status":"SCHEDULE_ONLY_BLOCKED"}
    if attempt!="1":
        return {**r,"status":"FIRST_ATTEMPT_ONLY_BLOCKED"}
    if enabled!="1" or worker_enabled!="1":
        return {**r,"status":"DISABLED_OR_UNVERIFIED"}
    if not valid_url(url):
        return {**r,"status":"CONFIGURATION_REQUIRED"}
    if result not in ("success","failure","cancelled"):
        return {**r,"status":"TERMINAL_RESULT_UNVERIFIED"}
    if name=="recovery" and result=="success":
        try:
            result=matrix_verifier() if matrix_verifier else None
        except Exception:
            result=None
        if result not in ("success","failure"):
            return {**r,"status":"MATRIX_RESULT_UNVERIFIED"}
    try:
        ok=sender(url,result) is True
    except Exception:
        ok=False
    return {**r,"status":"SIGNAL_ACKNOWLEDGED" if ok else "DELIVERY_UNCONFIRMED",
            "pings_attempted":1,"pings_acknowledged":int(ok),
            "signal":"SUCCESS" if result=="success" else "FAILURE"}


def summary(r):
    lines=["## Step 208 · External research automation heartbeat","",
           f"**{r['status']}** · {r['mode']}",""]
    if r["mode"]=="scheduled":
        lines += [f"Workflow: **{r['label']}** · Terminal signal: **{r['signal']}**",
                  f"Heartbeat delivery: {r['pings_acknowledged']}/{r['pings_attempted']} acknowledged.",
                  "", "Terminal success/failure reflects the worker job status (all three recovery jobs must be independently verified for success), not proof of capture completeness. "
                  "A failure may be a deliberate operational ACTION result. Cancellation or an unstarted runner may produce no signal; the external monitor can alert after its grace."]
    else:
        lines += [f"Distinct configured checks: **{r['configured_checks']}/{r['planned_checks']}** · Scheduled heartbeat flag: **{r['heartbeat_flag']}**",
                  f"Setup heartbeat acknowledgements: **{r['pings_acknowledged']}/{r['pings_attempted']}**",
                  "", "| Check | Cron UTC | URL configuration | Worker flag | Setup signal |",
                  "| --- | --- | --- | --- | --- |"]
        for x in r["rows"]:
            lines.append(f"| {x['label']} | `{x['cron_utc']}` | {x['url_state']} | {x['worker_flag']} | {x['signal']} |")
        lines += ["", "Dry run checks syntax and distinctness only; it does not contact Healthchecks.io.",
                  "Arm sends explicit setup success pings only with the global flag unset or 0. "
                  "These bootstrap signals do not verify normal scheduler execution. After all are acknowledged, enable scheduled delivery and verify actual scheduled runs.",
                  "Configure each external check's own exact UTC cron and grace (suggested 120 minutes) and an email notification integration separately. "
                  "An accepted ping is not evidence that schedule or notification settings were configured correctly."]
    lines += ["", "No market data, account details, logs, broker calls, database reads or writes, dispatches or research actions. Recovery success requires one read-only GitHub job metadata check; that data is not sent externally. "
              "Actual strategy execution authority remains disabled. Heartbeat transport is best effort and does not override the original research workflow result.",
              "The external service can observe missing completion signals even during a GitHub outage. It cannot distinguish a missed trigger from a failed notification delivery without checking GitHub, "
              "and a later ping can hide an earlier missed slot. No independent recovery or uptime guarantee.", ""]
    return "\n".join(lines)


def exit_code(r):
    if r["mode"]=="scheduled":
        return int(r["status"]!="SIGNAL_ACKNOWLEDGED")
    return int(r["status"] not in ("READY_TO_ARM","CONFIGURED_ALREADY_ENABLED","ARMED"))


def main():
    p=argparse.ArgumentParser(description="External research heartbeat, no execution or research authority")
    p.add_argument("--mode",choices=("dry_run","arm","scheduled"),required=True)
    p.add_argument("--worker",choices=tuple(WORKERS))
    args=p.parse_args()
    path=os.environ.get("GITHUB_STEP_SUMMARY")
    try:
        event=os.environ.get("GITHUB_EVENT_NAME")
        ref=os.environ.get("GITHUB_REF")
        enabled=os.environ.get(ENABLE_FLAG)
        if args.mode=="scheduled":
            if not args.worker:
                raise ValueError("Worker required")
            r=scheduled(args.worker,os.environ.get("HEARTBEAT_URL",""),enabled,
                        os.environ.get("HEARTBEAT_WORKER_ENABLED",""),
                        os.environ.get("HEARTBEAT_TERMINAL_RESULT",""),event=event,ref=ref,
                        attempt=os.environ.get("GITHUB_RUN_ATTEMPT"),
                        trigger_mode=os.environ.get("HEARTBEAT_TRIGGER_MODE"),selected=os.environ.get(ss.SOURCE_VAR),
                        matrix_verifier=lambda: recovery_result(os.environ.get("GITHUB_REPOSITORY"),
                            os.environ.get("GITHUB_RUN_ID"),os.environ.get("GITHUB_RUN_ATTEMPT"),
                            os.environ.get("HEARTBEAT_GITHUB_TOKEN")))
        else:
            if args.worker:
                raise ValueError("Setup mode cannot target an individual check")
            r=setup(args.mode,{k:os.environ.get(v[1],"") for k,v in WORKERS.items()},
                    {k:os.environ.get(v[2],"") for k,v in WORKERS.items()},
                    enabled,event=event,ref=ref)
        print(json.dumps(r,indent=2,allow_nan=False))
        if path:
            with open(path,"a",encoding="utf-8") as f:f.write(summary(r))
        if exit_code(r):
            print("::warning::External heartbeat not confirmed. Inspect Step208 summary. No research mutation attempted.")
        return exit_code(r)
    except Exception:
        # No raw exceptions: secret URL may be present in a network error.
        print("::warning::External heartbeat configuration or context unavailable. No secret details disclosed.")
        if path:
            try:
                with open(path,"a",encoding="utf-8") as f:
                    f.write("## Step 208 · Heartbeat unavailable\n\nConfiguration, context or report verification failed. No research mutation attempted.\n")
            except OSError:
                pass
        return 1


if __name__=="__main__":
    raise SystemExit(main())
