"""Step 207 · Research automation schedule audit (GitHub metadata only).

Independent workflow, not independent infrastructure. The latest main/schedule
run creation time is a recency signal, NOT a nominal trigger receipt or market
checkpoint. No dispatch, rerun, broker, Supabase, strategy or research mutation.
All requests are bounded, read-only GETs to seven fixed workflows in this repo.
"""
from __future__ import annotations

import argparse
from datetime import datetime, timedelta, timezone
import json
import os
from pathlib import Path
import re
from urllib.parse import urlencode
from urllib.request import Request, HTTPRedirectHandler, build_opener

import strategy_virtual_research_schedule_source as ss

VERSION = "STEP207_RESEARCH_SCHEDULE_AUDIT_V1"
UTC = timezone.utc
GRACE = timedelta(minutes=90)
ACTIVE_LIMIT = timedelta(minutes=60)
CLOCK_TOLERANCE = timedelta(minutes=2)
ENABLE_FLAG = "STRATEGY_VIRTUAL_SCHEDULE_AUDIT_ENABLED"
MAX_BYTES = 1_048_576
REPO = re.compile(r"[A-Za-z0-9_.-]{1,100}/[A-Za-z0-9_.-]{1,100}\Z")
WORD = re.compile(r"[a-z_]{1,40}\Z")
FOUR_HOURS = (0, 4, 8, 12, 16, 20)
# Exact current main-branch schedule contracts. Changing a worker's cron
# requires an explicit matching audit update; never infer an altered schedule.
WORKERS = {
    "arena": ("Step 186 · Original arena", "virtual-arena-forward.yml", "STRATEGY_VIRTUAL_ARENA_CAPTURE", 23, FOUR_HOURS),
    "family": ("Step 191 · Prospective families", "virtual-arena-family-forward.yml", "STRATEGY_VIRTUAL_FAMILY_CAPTURE", 37, FOUR_HOURS),
    "memory": ("Step 189 · Research controller", "virtual-arena-research-controller.yml", "STRATEGY_VIRTUAL_RESEARCH_CAPTURE", 43, (9,)),
    "expansion": ("Step 200 · Multi-asset forward", "multi-asset-prospective-forward.yml", "STRATEGY_VIRTUAL_MULTI_ASSET_CAPTURE", 43, (6,)),
    "watchdog": ("Step 206 · Research watchdog", "virtual-arena-research-watchdog.yml", "STRATEGY_VIRTUAL_WATCHDOG_ENABLED", 52, (1, 5, 9, 13, 17, 21)),
    "recovery": ("Step 203 · Research recovery", "virtual-arena-research-recovery.yml", "STRATEGY_VIRTUAL_RECOVERY_ENABLED", 12, (2, 6, 10, 14, 18, 22)),
    "evidence": ("Step 204 · Research evidence", "virtual-arena-research-evidence.yml", "STRATEGY_VIRTUAL_EVIDENCE_ENABLED", 25, (11,)),
}
PENDING = {"queued", "in_progress", "requested", "waiting", "pending"}
BAD_CONCLUSIONS = {"failure", "cancelled", "timed_out", "action_required",
                   "startup_failure", "stale", "skipped", "neutral"}
KNOWN_WORKFLOW_STATES = {"active", "disabled_manually", "disabled_inactivity",
                         "disabled_fork", "deleted"}


def utc(value):
    if isinstance(value, str):
        # GitHub reports timezone-aware UTC ISO timestamps.
        if len(value) > 40:
            raise ValueError("Timestamp length differs")
        value = datetime.fromisoformat(value.replace("Z", "+00:00"))
    if not isinstance(value, datetime) or value.tzinfo is None or value.utcoffset() is None:
        raise ValueError("Timezone-aware timestamp required")
    return value.astimezone(UTC)


def stamp(value):
    return utc(value).isoformat().replace("+00:00", "Z") if value is not None else None


def pairs(items):
    obj = {}
    for k, v in items:
        if k in obj:
            raise ValueError("Duplicate response key")
        obj[k] = v
    return obj


def reject_constant(value):
    raise ValueError("Nonfinite response number")


def positive(n):
    return type(n) is int and 1 <= n < 10**18


def cron_for(name):
    _, _, _, minute, hours = WORKERS[name]
    return f"{minute} {','.join(map(str, hours))} * * *"


def cron_check(root, name):
    """Conservative check of the existing, simple checked-out YAML form.

    This is not a general YAML parser. Unexpected syntax is withheld rather
    than guessed. It verifies the actual single cron entry inside top-level on.
    """
    path = Path(root) / ".github" / "workflows" / WORKERS[name][1]
    try:
        if path.stat().st_size > 131072:
            return "CONFIG_UNVERIFIED"
        lines = path.read_text(encoding="utf-8").splitlines()
    except (OSError, UnicodeError):
        return "CONFIG_UNVERIFIED"
    starts = [i for i, s in enumerate(lines) if re.fullmatch(r"on:[ \t]*(?:#.*)?", s)]
    if len(starts) != 1:
        return "CONFIG_UNVERIFIED"
    start = starts[0]
    end = next((i for i in range(start+1, len(lines))
                if lines[i].strip() and not lines[i].startswith((" ", "\t", "#"))), len(lines))
    block = lines[start+1:end]
    schedules = [i for i,s in enumerate(block) if re.fullmatch(r"  schedule:[ \t]*(?:#.*)?", s)]
    if len(schedules) != 1:
        return "CONFIG_MISMATCH"
    s = schedules[0]
    entries = []
    for line in block[s+1:]:
        if not line.strip() or line.lstrip().startswith("#"):
            continue
        if not line.startswith("    "):
            break
        match = re.fullmatch(r"    - cron: ['\"]([^'\"]+)['\"][ \t]*(?:#.*)?", line)
        if not match:
            return "CONFIG_UNVERIFIED"
        entries.append(match.group(1))
    return "VERIFIED" if entries == [cron_for(name)] else "CONFIG_MISMATCH"


def schedule_slots(name, now):
    now = utc(now)
    _, _, _, minute, hours = WORKERS[name]
    midnight = now.replace(hour=0, minute=0, second=0, microsecond=0)
    candidates = [midnight + timedelta(days=d, hours=h, minutes=minute)
                  for d in (-2, -1, 0, 1) for h in hours]
    latest = max(x for x in candidates if x <= now)
    matured = max(x for x in candidates if x + GRACE <= now)
    following = min(x for x in candidates if x > now)
    return latest, matured, following


class NoRedirect(HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        return None


def clean_workflow(raw, name, now):
    if not isinstance(raw, dict) or not positive(raw.get("id")):
        raise ValueError("Workflow identity unavailable")
    if raw.get("path") != ".github/workflows/" + WORKERS[name][1]:
        raise ValueError("Workflow path differs")
    state = raw.get("state")
    if not isinstance(state, str) or not WORD.fullmatch(state):
        raise ValueError("Workflow state differs")
    created = utc(raw["created_at"])
    updated = utc(raw["updated_at"])
    if created > updated or updated > now + CLOCK_TOLERANCE:
        raise ValueError("Workflow clock differs")
    return {"id":raw["id"], "state":state if state in KNOWN_WORKFLOW_STATES else "other",
            "created_at":stamp(created), "updated_at":stamp(updated)}


def clean_run(raw, workflow, now, *, event="schedule"):
    if not isinstance(raw,dict) or type(raw.get("total_count")) is not int or raw["total_count"] < 0:
        raise ValueError("Run envelope differs")
    runs = raw.get("workflow_runs")
    if not isinstance(runs, list) or len(runs) > 1 or bool(runs) != bool(raw["total_count"]):
        raise ValueError("Run envelope incomplete")
    if not runs:
        return {"state":"NO_SCHEDULED_RUN", "run":None}
    r = runs[0]
    if (not isinstance(r,dict) or r.get("event") != event or r.get("head_branch") != "main"
            or not positive(r.get("workflow_id")) or r["workflow_id"] != workflow["id"]
            or any(not positive(r.get(k)) for k in ("id", "run_number", "run_attempt"))):
        raise ValueError("Run identity differs")
    status, conclusion = r.get("status"), r.get("conclusion")
    if not isinstance(status,str) or not WORD.fullmatch(status):
        raise ValueError("Run status differs")
    if conclusion is not None and (not isinstance(conclusion,str) or not WORD.fullmatch(conclusion)):
        raise ValueError("Run conclusion differs")
    created, updated = utc(r["created_at"]), utc(r["updated_at"])
    if not utc(workflow["created_at"]) <= created <= updated <= now + CLOCK_TOLERANCE:
        raise ValueError("Run clock differs")
    return {"state":"VERIFIED", "run":{
        "id":r["id"], "run_number":r["run_number"], "run_attempt":r["run_attempt"],
        "status":status if status in PENDING | {"completed"} else "other",
        "conclusion":conclusion if conclusion in BAD_CONCLUSIONS | {"success"} or conclusion is None else "other",
        "created_at":stamp(created), "updated_at":stamp(updated)}}


class GitHubReader:
    def __init__(self, repo, token, *, clock=lambda:datetime.now(UTC), selected=None):
        self.source = ss.source(os.environ.get(ss.SOURCE_VAR) if selected is None else selected)
        if not isinstance(repo,str) or not REPO.fullmatch(repo) or any(p in (".","..") for p in repo.split("/")):
            raise ValueError("Repository identity unavailable")
        if not isinstance(token,str) or not token or len(token)>4096 or any(c.isspace() for c in token):
            raise ValueError("GitHub read token unavailable")
        self.__base = "https://api.github.com/repos/" + repo + "/actions/workflows/"
        self.__headers = {"Authorization":"Bearer "+token, "Accept":"application/vnd.github+json",
                          "User-Agent":"virtual-research-schedule-audit"}
        self.clock = clock
        self.get_attempts = 0

    def _get(self, name, runs=False):
        if name not in WORKERS or type(runs) is not bool:
            raise ValueError("Workflow outside fixed read scope")
        url = self.__base + WORKERS[name][1]
        if runs:
            url += "/runs?" + urlencode(ss.query(self.source))
        self.get_attempts += 1
        req = Request(url, headers=self.__headers, method="GET")
        with build_opener(NoRedirect()).open(req,timeout=12) as response:
            if response.geturl()!=url:
                raise ValueError("Unexpected redirect")
            body = response.read(MAX_BYTES+1)
        if len(body)>MAX_BYTES:
            raise ValueError("GitHub response exceeds bound")
        return json.loads(body,object_pairs_hook=pairs,parse_constant=reject_constant)

    def read(self, name):
        # Both reads bounded; do not retry or fetch another endpoint on failure.
        try:
            meta = clean_workflow(self._get(name), name, utc(self.clock()))
        except Exception:
            return {"workflow":None, "state":"WORKFLOW_METADATA_UNAVAILABLE", "run":None}
        try:
            raw = ss.select(self._get(name, True), name, self.source, meta["id"])
            result = clean_run(raw, meta, utc(self.clock()), event=ss.query(self.source)["event"])
        except Exception:
            result = {"state":"RUN_METADATA_UNAVAILABLE","run":None}
        return {"workflow":meta, **result}


def flag_state(value):
    return "ENABLED" if value=="1" else "DISABLED" if value=="0" else "UNSET_OR_INVALID"


def examine(name, config, record, flag, now):
    now = utc(now)
    latest, matured, following = schedule_slots(name, now)
    meta = record.get("workflow")
    run = record.get("run")
    flags = flag_state(flag)
    findings = []

    def add(level, code, detail):
        findings.append(dict(level=level, worker=name, code=code, guidance=detail))

    if config != "VERIFIED":
        add("ACTION", config, "Checked-out main workflow cron differs or cannot be verified. Review the schedule contract; no missed-run inference.")
    if flags == "DISABLED":
        add("REVIEW", "WORKER_FLAG_DISABLED", "Repository worker flag is explicitly 0. Confirm the pause is intentional.")
    elif flags != "ENABLED":
        add("REVIEW", "WORKER_FLAG_UNVERIFIED", "Repository worker flag is not exactly 1 or 0. Verify configuration.")
    if meta is None:
        add("ACTION", "WORKFLOW_METADATA_UNAVAILABLE", "Could not verify GitHub workflow identity/state. No schedule conclusion.")
    elif meta["state"] != "active":
        add("ACTION" if flags=="ENABLED" else "REVIEW", "WORKFLOW_NOT_ACTIVE",
            "GitHub workflow is not confirmed active; inspect Actions settings.")
    if record["state"] == "RUN_METADATA_UNAVAILABLE":
        add("ACTION", "RUN_METADATA_UNAVAILABLE", "Scheduled-run metadata unavailable. This is not proof of a missed run or a successful run.")
    valid = (config == "VERIFIED" and flags=="ENABLED" and meta is not None
             and meta["state"]=="active" and record["state"] in ("VERIFIED","NO_SCHEDULED_RUN"))
    if valid:
        # Do not apply a nominal schedule predating GitHub workflow creation.
        workflow_created = utc(meta["created_at"])
        if run is None and workflow_created > matured:
            add("INFO", "FIRST_MATURED_SLOT_PENDING", "The last grace-expired nominal slot predates workflow creation. Wait for a post-creation slot and its grace.")
        elif run is not None and utc(run["created_at"]) >= matured:
            # Creation timestamps establish recency only, not one-to-one slot coverage.
            if run["status"] == "completed" and run["conclusion"] == "success":
                pass
            elif run["status"] == "completed" and run["conclusion"] in BAD_CONCLUSIONS:
                add("ACTION", "SCHEDULED_RUN_NOT_SUCCESS", "Latest recent scheduled run completed without success. Inspect its job summary; no automatic repair.")
            elif run["status"] in PENDING and run["conclusion"] is None:
                if now-utc(run["created_at"]) >= ACTIVE_LIMIT:
                    add("ACTION","SCHEDULED_RUN_STALLED","Latest scheduled run has remained nonterminal for at least 60 minutes since creation. Inspect queue or jobs.")
                else:
                    add("INFO","SCHEDULED_RUN_PENDING","Latest scheduled run is not yet terminal. Check after the active-run grace.")
            else:
                add("REVIEW","RUN_STATUS_UNVERIFIED","Latest scheduled run has an unfamiliar or inconsistent status/conclusion; no success assumed.")
        elif workflow_created > matured:
            add("INFO", "FIRST_MATURED_SLOT_PENDING", "No grace-expired nominal slot after workflow creation yet.")
        elif run is None:
            add("ACTION","NO_SCHEDULED_RUN_OBSERVED","No main-branch scheduled run returned after a grace-expired nominal opportunity. Inspect scheduler, activation history and API visibility; manual captures do not satisfy scheduling.")
        else:
            add("ACTION","SCHEDULED_RUN_STALE","Latest scheduled run creation predates the last grace-expired nominal slot. Inspect scheduler and current flags; this is a recency gap, not proof of a specific skipped trigger.")
    if config!="VERIFIED" or meta is None or record["state"]=="RUN_METADATA_UNAVAILABLE":
        health = "UNVERIFIED"
    elif flags!="ENABLED":
        health = "FLAG_NOT_ENABLED"
    elif meta["state"]!="active":
        health = "WORKFLOW_NOT_ACTIVE"
    elif any(x["level"]=="ACTION" for x in findings):
        health = "ACTION_REQUIRED"
    elif findings:
        health = "PENDING_OR_REVIEW"
    else:
        health = "RECENT_SCHEDULED_SUCCESS"
    return {
        "worker":name, "label":WORKERS[name][0], "workflow_file":WORKERS[name][1],
        "cron_utc":cron_for(name), "config":config, "flag":flags,
        "workflow_state":meta["state"] if meta else None,
        "workflow_created_utc":meta["created_at"] if meta else None,
        "telemetry":record["state"], "health":health,
        "latest_nominal_utc":stamp(latest) if config=="VERIFIED" else None,
        "last_grace_expired_nominal_utc":stamp(matured) if config=="VERIFIED" else None,
        "next_nominal_utc":stamp(following) if config=="VERIFIED" else None,
        "run":run, "findings":findings,
    }


def audit(reader, flags, root, *, mode, clock=lambda:datetime.now(UTC), schedule_enabled=None):
    if mode not in ("dry_run","audit") or set(flags)!=set(WORKERS):
        raise ValueError("Audit mode or roster differs")
    started=utc(clock())
    selected=ss.source(getattr(reader,'source',ss.NATIVE))
    rows=[]
    for name in WORKERS:
        config=cron_check(root,name)
        if selected==ss.EXTERNAL and config=='VERIFIED':
            try:
                if not ss.external_contract((Path(root)/'.github'/'workflows'/WORKERS[name][1]).read_text(),name,WORKERS[name][2]):config='CONFIG_MISMATCH'
            except Exception:config='CONFIG_UNVERIFIED'
        try:
            record=reader.read(name)
        except Exception:
            record={"workflow":None,"state":"WORKFLOW_METADATA_UNAVAILABLE","run":None}
        rows.append(examine(name,config,record,flags[name],utc(clock())))
    findings=[x for q in rows for x in q["findings"]]
    counts={k:sum(x["level"]==k for x in findings) for k in ("ACTION","REVIEW","INFO")}
    state="ACTION_REQUIRED" if counts["ACTION"] else "REVIEW" if counts["REVIEW"] else "PENDING" if counts["INFO"] else "RECENT_SCHEDULED_RUNS_VERIFIED"
    return {"version":VERSION,"schedule_source":selected,"mode":mode,"status":state,"started_utc":stamp(started),
            "finished_utc":stamp(clock()),"grace_minutes":90,"active_run_limit_minutes":60,
            "own_schedule_flag":flag_state(schedule_enabled),
            "planned_workflows":len(WORKERS),"config_verified":sum(q["config"]=="VERIFIED" for q in rows),
            "metadata_verified":sum(q["workflow_state"] is not None and q["telemetry"] in ("VERIFIED","NO_SCHEDULED_RUN") for q in rows),
            "recent_success":sum(q["health"]=="RECENT_SCHEDULED_SUCCESS" for q in rows),
            "github_get_attempts":reader.get_attempts,"max_github_gets":2*len(WORKERS),
            "database_reads":0,"database_writes":0,"workflow_dispatches":0,"market_history_gets":0,
            "broker_orders":0,"registrations":0,"llm_calls":0,"execution":"DISABLED",
            "workers":rows,"findings":findings,"counts":counts}


def summary(r):
    def cell(v):
        return "—" if v is None else str(v).replace("|","/").replace("\n"," ").replace("\r"," ")
    def row(*xs):
        return "| "+" | ".join(map(cell,xs))+" |"
    def table(headers, rows):
        return [row(*headers),row(*(["---"]*len(headers))),*rows]
    lines=["## Step 207 · Research automation schedule audit","",
           f"**{r['status']}** · {r['mode']} · {r['finished_utc']}","",
           f"Schedule contracts: **{r['config_verified']}/7** · GitHub metadata verified: **{r['metadata_verified']}/7** · Recent scheduled successes: **{r['recent_success']}/7**",
           f"Findings: **{r['counts']['ACTION']} ACTION / {r['counts']['REVIEW']} REVIEW / {r['counts']['INFO']} INFO** · Scheduler grace: 90 minutes · Active-run limit: 60 minutes",
           f"GitHub GET attempts: {r['github_get_attempts']}/{r['max_github_gets']} · Step207 scheduled audit flag: {r['own_schedule_flag']}",
           f"Selected research schedule source: **{r.get('schedule_source','NATIVE')}**. Marked external dispatch metadata is not independent proof of cron-job.org origin or its configured calendar.",
           "No Supabase reads or writes, market data, broker calls, registrations, repairs, dispatches or LLM calls. Actual execution authority: **DISABLED**.","",
           "### Scheduler findings",""]
    if r["findings"]:
        lines+=table(("Severity","Workflow","Finding","Operator guidance"),
                     (row(x["level"],WORKERS[x["worker"]][0],x["code"],x["guidance"]) for x in r["findings"]))
    else:
        lines.append("All seven latest scheduled runs are recent successful metadata observations. No schedule-slot completeness or capture proof inferred.")
    lines+=["","### Nominal schedule and latest observed run",""]
    lines+=table(("Workflow","Cron UTC","Flag","GitHub state","Schedule contract","Run telemetry","Health","Latest nominal UTC","Last grace-expired slot UTC","Latest scheduled creation UTC","Run # / attempt","Run status","Conclusion","Next nominal UTC"),
                 (row(q["label"],q["cron_utc"],q["flag"],q["workflow_state"],q["config"],q["telemetry"],q["health"],
                      q["latest_nominal_utc"],q["last_grace_expired_nominal_utc"],v.get("created_at"),
                      f"{v['run_number']} / {v['run_attempt']}" if v else None,v.get("status"),v.get("conclusion"),q["next_nominal_utc"])
                  for q in r["workers"] for v in [q["run"] or {}]))
    lines+=["","### Interpretation and operating boundaries","",
           "- Latest run creation timestamps are a recency heuristic. They cannot identify the exact nominal cron occurrence, establish completeness, or prove a persisted market checkpoint. Manual or recovery captures do not count as scheduled triggers.",
           "- Workflow creation time bounds the first grace-expired opportunity; it is not activation, redeployment or flag-change history. A recent enablement can explain a finding. A successful later run can hide an earlier missed trigger.",
           "- Missing metadata is unknown, not success or proof of a missed run. An enabled but inactive workflow is actionable. Verify settings and run summaries; Step 203 remains the only existing bounded recovery path for late capture.",
           "- Step 206 verifies persisted checkpoints separately. This audit is another GitHub Actions job, not an independent scheduler or an uptime guarantee. A missed Step207 invocation cannot report itself.",
           "- Dry run reports findings without failing for them; audit exits nonzero on ACTION only. REVIEW/INFO are advisory. No automatic rerun or dispatch.",""]
    return "\n".join(lines)


def exit_code(r):
    return int(r["mode"]=="audit" and r["status"]=="ACTION_REQUIRED")


def main():
    p=argparse.ArgumentParser(description="Read-only research schedule audit")
    p.add_argument("--mode",choices=("dry_run","audit"),required=True)
    args=p.parse_args()
    path=os.environ.get("GITHUB_STEP_SUMMARY")
    try:
        if os.environ.get("GITHUB_REF")!="refs/heads/main":
            raise ValueError("Main branch required")
        reader=GitHubReader(os.environ.get("GITHUB_REPOSITORY",""),os.environ.get("SCHEDULE_AUDIT_GITHUB_TOKEN",""))
        flags={k:os.environ.get(v[2],"") for k,v in WORKERS.items()}
        r=audit(reader,flags,Path.cwd(),mode=args.mode,schedule_enabled=os.environ.get(ENABLE_FLAG))
        print(json.dumps(r,indent=2,allow_nan=False))
        if path:
            with open(path,"a",encoding="utf-8") as f:f.write(summary(r))
        for finding in r["findings"]:
            if finding["level"] in ("ACTION","REVIEW"):
                print("::warning::"+finding["code"]+" · "+finding["worker"])
        if exit_code(r):
            print("::error::Scheduler audit requires attention. No recovery or dispatch attempted.")
        return exit_code(r)
    except Exception:
        print("::error::Schedule audit unavailable; verify main branch, checkout and GitHub read configuration.")
        if path:
            try:
                with open(path,"a",encoding="utf-8") as f:
                    f.write("## Step 207 · Schedule audit unavailable\n\nConfiguration or report verification failed. No mutation attempted.\n")
            except OSError:
                pass
        return 1


if __name__=="__main__":
    raise SystemExit(main())
