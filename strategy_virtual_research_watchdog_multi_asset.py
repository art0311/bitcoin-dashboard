"""Step 202: extend the read-only watchdog across all three research cohorts.

Step193's original classifications are preserved; Step201 supplies validated
checkpoint health and exact research gates for the expansion cohort. GitHub
latest scheduled-run telemetry is advisory, never a checkpoint receipt.
No capture, repair, dispatch, writes, history requests, orders, or qualification.
"""
from __future__ import annotations

import argparse
import json
import os
from urllib.request import Request, build_opener
from urllib.parse import urlencode

import strategy_virtual_research_watchdog as w
import strategy_virtual_research_intelligence_multi_asset as z
from strategy_virtual_arena_evaluation import PaperIdentity

import strategy_virtual_research_schedule_source as ss

VERSION = "STEP202_UNIFIED_RESEARCH_WATCHDOG_V1"
ENABLE_FLAG = w.ENABLE_FLAG
WORKFLOWS = {**w.WORKFLOWS, "expansion": "multi-asset-prospective-forward.yml"}
CAPTURE_FLAGS = {**w.CAPTURE_FLAGS, "expansion": "STRATEGY_VIRTUAL_MULTI_ASSET_CAPTURE"}
LABEL = {**w.LABEL, "expansion": "Step 200 · Multi-asset prospective forward"}


class GitHubRunReader(w.GitHubRunReader):
    """Four fixed GET-only workflow reads; selected trigger only."""
    def __init__(self,repo,token,*,selected=None):
        super().__init__(repo,token)
        self.source=ss.source(os.environ.get(ss.SOURCE_VAR) if selected is None else selected)
    def read(self,name):
        if name not in WORKFLOWS:raise ValueError("Workflow outside watchdog scope")
        if self.source==ss.NATIVE and name in w.WORKFLOWS:return super().read(name)
        url=self._base+WORKFLOWS[name]+"/runs?"+urlencode(ss.query(self.source))
        try:
            req=Request(url,headers=self._headers,method="GET")
            with build_opener(z.a.NoRedirect()).open(req,timeout=12) as response:
                if response.geturl()!=url:raise ValueError("Unexpected GitHub redirect")
                body=response.read(w.GH_MAX_BYTES+1)
            if len(body)>w.GH_MAX_BYTES:raise ValueError("Run response exceeds bound")
            raw=ss.select(json.loads(body,object_pairs_hook=z.i._pairs,parse_constant=z.i._constant),name,self.source)
            if self.source==ss.EXTERNAL:
                # Adapt a previously validated marked dispatch to the legacy recency parser.
                raw={**raw,"workflow_runs":[{**q,"event":"schedule"} for q in raw["workflow_runs"]]}
            return w._clean_run(raw)
        except Exception:return w._unknown()


def assess(r, telemetry, flags, *, mode):
    """Classify a validated Step201 report; preserve Step193 behavior verbatim."""
    if (mode not in ("dry_run", "monitor") or r.get("version") != z.VERSION
            or r.get("execution") != "DISABLED" or r.get("paper_qualified") != 0
            or set(r["cohorts"]) != set(z.COHORTS)
            or set(r["sources"]) != set(z.SOURCES)
            or set(telemetry) != set(WORKFLOWS) or set(flags) != set(CAPTURE_FLAGS)):
        raise ValueError("Unified watchdog report identity or roster differs")

    # Project the unchanged legacy data from Step201 back into Step193's contract.
    legacy_cohorts = {k: r["cohorts"][k] for k in z.i.COHORTS}
    legacy_totals = {k: (sum(c[k] for c in legacy_cohorts.values())
                         if all(c is not None for c in legacy_cohorts.values()) else None)
                     for k in r["totals"]}
    legacy = {**r, "version": z.i.VERSION, "cohorts": legacy_cohorts,
              "sources": {k: r["sources"][k] for k in z.i.SOURCES}, "totals": legacy_totals}
    base = w.assess(legacy, {k: telemetry[k] for k in w.WORKFLOWS},
                    {k: flags[k] for k in w.CAPTURE_FLAGS}, mode=mode)
    issues = list(base["issues"])
    scopes = [{**q, "unit": "Calendar days", "last_observation": None,
               "quality_hold": None, "asset_class": "Crypto"} for q in base["scopes"]]
    workers = list(base["workers"])

    def issue(level, code, scope, detail):
        issues.append(dict(level=level, code=code, scope=scope, detail=detail))

    source = r["sources"]["expansion"]
    c = r["cohorts"]["expansion"]
    active = None
    if source["state"] != "VERIFIED" or c is None:
        issue("ACTION", "SOURCE_UNAVAILABLE", "expansion",
              "Verify the Step 200 ledger in unified intelligence (Step 201). No checkpoint or result assumed.")
    else:
        active = bool(c["registered"]) and any(
            q["health"] not in ("TRIAL_COMPLETE", "QUALITY_HOLD") for q in c["health"])
        if not c["registered"]:
            issue("ACTION", "COHORT_NOT_REGISTERED", "expansion",
                  "Verify the existing Step 199 registration. Watchdog never initializes a cohort.")
        if active and w._flag(flags["expansion"]) != "ENABLED":
            issue("ACTION", "CAPTURE_NOT_ENABLED", "expansion",
                  "Existing multi-asset capture variable is not 1; review any intentional pause.")
        for q in c["health"]:
            row = {k: q[k] for k in ("cohort", "asset", "asset_class", "frame",
                                    "revision", "max_revision", "completed_days", "unit",
                                    "due", "health", "latest_close", "last_observation",
                                    "next_eligible", "nominal_capture", "last_commit", "quality_hold")}
            scopes.append(row)
            scope = "expansion · " + q["asset"] + " " + q["frame"]
            if q["health"] == "QUALITY_HOLD":
                issue("ACTION", "QUALITY_HOLD", scope,
                      "Persisted data-quality hold: " + q["quality_hold"] +
                      ". Requires separate reviewed research handling; do not reset, skip, or rewrite bars.")
            elif q["health"] == "DELAYED":
                issue("ACTION", "CAPTURE_DELAYED", scope,
                      f"{q['due']} completed observation(s) due beyond the 60-minute grace period. Inspect Step 200; do not skip bars.")
            elif q["health"] == "WAITING_FOR_CAPTURE":
                issue("INFO", "CAPTURE_PENDING", scope,
                      f"{q['due']} due observation(s) inside the schedule/grace window.")
            elif q["health"] == "CALENDAR_UNVERIFIED":
                issue("REVIEW", "CALENDAR_UNVERIFIED", scope,
                      "No verified equity/ETF calendar persisted yet. Due count unknown, not zero. Review first capture after its nominal schedule/grace.")
        if c["risk_flagged"]:
            issue("REVIEW", "MODEL_RISK_FLAGS", "expansion",
                  f"{c['risk_flagged']} experimental lane(s) have stress drawdown or data-quality flags. Inspect Step 201; no promotion or retirement.")

    run = telemetry["expansion"]
    workers.append(dict(name="expansion", active=active, capture_flag=w._flag(flags["expansion"]),
                        latest_scheduled=run))
    if run["state"] == "UNAVAILABLE":
        issue("REVIEW", "WORKFLOW_TELEMETRY_UNAVAILABLE", "expansion",
              "GitHub scheduled-run metadata unavailable; persisted checkpoint health assessed independently.")
    elif active and run["state"] == "NO_SCHEDULED_RUN":
        issue("REVIEW", "NO_SCHEDULED_RUN_FOUND", "expansion",
              "No main-branch scheduled run returned. Before the first schedule this can be expected; manual captures may be valid.")
    elif active and run["conclusion"] in w.BAD_CONCLUSIONS:
        issue("REVIEW", "LATEST_SCHEDULED_RUN_NOT_SUCCESS", "expansion",
              "Latest scheduled run ended without success. Check Actions; persisted checkpoints determine freshness.")

    counts = {level: sum(x["level"] == level for x in issues) for level in ("ACTION", "REVIEW", "INFO")}
    status = "ACTION_REQUIRED" if counts["ACTION"] else "REVIEW" if counts["REVIEW"] else "HEALTHY"
    known = sum(q["due"] is not None for q in scopes)
    return {**base, "version": VERSION, "status": status,
            "registered_portfolios": r["totals"]["registered"],
            "evidence_ready": r["totals"]["evidence_ready"],
            "research_screen_met": r["totals"]["screen_met"],
            "risk_flagged": r["totals"]["risk_flagged"],
            "verified_sources": sum(s["state"] == "VERIFIED" for s in r["sources"].values()),
            "planned_sources": len(z.SOURCES), "sources": {k: s["state"] for k, s in r["sources"].items()},
            "planned_portfolios": z.TOTAL_PORTFOLIOS, "planned_experimental": z.TOTAL_EXPERIMENTAL,
            "due_scopes": sum(q["due"] is not None and q["due"] > 0 for q in scopes),
            "delayed_scopes": sum(q["health"] == "DELAYED" for q in scopes),
            "known_due_scopes": known, "unknown_due_scopes": len(scopes) - known,
            "held_scopes": sum(q["health"] == "QUALITY_HOLD" for q in scopes),
            "unavailable_scopes": z.TOTAL_SCOPES - len(scopes),
            "verified_scopes": len(scopes), "planned_scopes": z.TOTAL_SCOPES,
            "cohorts": {k: None if c is None else {m: c[m] for m in
                        ("registered", "experimental", "controls", "observed_scopes",
                         "evidence_ready", "screen_met", "risk_flagged")}
                        for k, c in r["cohorts"].items()},
            "scopes": scopes, "workers": workers, "issues": issues, "issue_counts": counts}


def run(reader, identity, github, flags, *, mode, clock=z.now_utc):
    if mode not in ("dry_run", "monitor"):
        raise ValueError("Watchdog mode differs")
    ref = identity.account_ref()
    if not isinstance(ref, str) or not z.a.REF.fullmatch(ref):
        raise ValueError("Paper identity unavailable")
    telemetry = {}
    for name in WORKFLOWS:
        try:
            telemetry[name] = github.read(name)
        except Exception:
            telemetry[name] = w._unknown()
    snap = z.collect(reader, ref, clock=clock)
    if identity.account_ref() != ref:
        raise ValueError("Paper account changed")
    return {**assess(z.report(snap, ref, now=clock()), telemetry, flags, mode=mode),"schedule_source":getattr(github,"source",ss.NATIVE)}


def summary(r):
    def cell(x):
        return "—" if x is None else str(x).replace("|", "/").replace("\n", " ").replace("\r", " ")
    def row(*xs):
        return "| " + " | ".join(map(cell, xs)) + " |"
    def table(headers, rows):
        return [row(*headers), row(*(["---"] * len(headers))), *rows]
    lines = ["## Step 202 · Unified automated research watchdog", "",
             f"**{r['status']}** · {r['mode']} · {r['as_of']}", "",
             f"Registered virtual portfolios: **{cell(r['registered_portfolios'])}/{r['planned_portfolios']}** · Verified sources: **{r['verified_sources']}/{r['planned_sources']}**",
             f"Evidence-ready: **{cell(r['evidence_ready'])}/{r['planned_experimental']}** · Research screen met: **{cell(r['research_screen_met'])}/{r['planned_experimental']}** · Model risk flags: **{cell(r['risk_flagged'])}/{r['planned_experimental']}**",
             f"Verified scopes: **{r['verified_scopes']}/{r['planned_scopes']}** · Due scopes: **{r['due_scopes']}/{r['known_due_scopes']} known** · Delayed: **{r['delayed_scopes']}** · Held: **{r['held_scopes']}** · Due unknown: **{r['unknown_due_scopes']}** · Scopes unavailable/unregistered: **{r['unavailable_scopes']}**",
             f"Selected research scheduler: **{r.get('schedule_source','NATIVE')}**. Dispatch markers indicate requested mode, not independent provider origin.",
             "Actual strategy execution: **DISABLED** · Zero paper qualification, database writes, market-history GETs, dispatches, broker orders or LLM calls.",
             "", "### Findings", ""]
    if r["issues"]:
        lines += table(("Severity", "Scope", "Finding", "Operator guidance"),
                       (row(x["level"], x["scope"], x["code"], x["detail"]) for x in r["issues"]))
    else:
        lines.append("No actionable or review findings in this snapshot.")
    lines += ["", "### Research cohorts", ""]
    lines += table(("Cohort", "Registered", "Experiments", "Controls", "Observed scopes", "Evidence-ready", "Screen met"),
                   (row(z.NAMES[k], *([None] * 6 if c is None else
                        [c[m] for m in ("registered", "experimental", "controls", "observed_scopes", "evidence_ready", "screen_met")]))
                    for k, c in r["cohorts"].items()))
    lines += ["", "### Source verification", ""]
    lines += table(("Source", "State"), (row(z.LABEL[k], v) for k, v in r["sources"].items()))
    lines += ["", "### Verified market checkpoints", ""]
    lines += table(("Cohort", "Scope", "Health", "Committed", "Due", "Last observation date", "Latest close UTC", "Next nominal UTC", "Last commit UTC", "Hold reason"),
                   (row(q["cohort"], q["asset"]+" "+q["frame"], q["health"],
                        q["revision"], q["due"], q["last_observation"], q["latest_close"],
                        q["nominal_capture"], q["last_commit"], q["quality_hold"]) for q in r["scopes"]))
    lines += ["", "Unknown due counts are not zero. Exchange-session dates are not inferred close timestamps; an equity/ETF calendar is required for verified due counts.",
              "", "### Latest scheduled GitHub run (main only)", ""]
    lines += table(("Worker", "Capture flag", "Metadata", "Run #", "Attempt", "Status", "Conclusion", "Created UTC"),
                   (row(LABEL[k["name"]], k["capture_flag"], s["state"], s["run_number"], s["run_attempt"],
                        s["status"], s["conclusion"], s["created_at"])
                    for k in r["workers"] for s in [k["latest_scheduled"]]))
    lines += ["", "### Research memory", ""]
    m = r["research_controller"]
    lines.append("Step 189: unavailable." if m is None else
                 f"Step 189: {m['status']} · {m['claims_used']}/{m['max_rounds']} additional slots used · {m['complete_configs']} completed configurations.")
    d = r["historical_discovery"]
    lines.append("Step 190: unavailable." if d is None else
                 f"Step 190: {d['status']} · {cell(d['verified_windows'])}/16 verified windows · {cell(d['historical_passes'])}/24 historical screen met.")
    lines += ["", "A successful worker run is not proof of a persisted checkpoint. No capture, repair or dispatch occurs here. Recovery is a separate workflow; inspect Step 203 for bounded recovery results.",
              "Dry run reports findings without failing for them; monitor mode exits nonzero on ACTION findings. REVIEW and INFO are advisory. A missed watchdog schedule cannot report itself.", ""]
    return "\n".join(lines)


exit_code = w.exit_code

def main():
    p=argparse.ArgumentParser(description="Read-only unified multi-asset research watchdog")
    p.add_argument("--mode",choices=("dry_run","monitor"),required=True);args=p.parse_args()
    if args.mode=="monitor" and os.environ.get(ENABLE_FLAG)!="1":
        print("Watchdog monitoring is not enabled.");return 1
    if any(os.environ.get(k)!="OFF" for k in ("ALPACA_PAPER_MANUAL_EXECUTION","ALPACA_PAPER_SUPERVISED_EXECUTION")):
        print("Legacy execution flags must be OFF.");return 1
    try:
        reader=z.ResearchReader(os.environ.get("SUPABASE_URL",""),os.environ.get("STRATEGY_SHADOW_SUPABASE_KEY") or os.environ.get("SUPABASE_KEY",""))
        identity=PaperIdentity(os.environ.get("ALPACA_PAPER_API_KEY",""),os.environ.get("ALPACA_PAPER_SECRET_KEY",""))
        github=GitHubRunReader(os.environ.get("GITHUB_REPOSITORY",""),os.environ.get("WATCHDOG_GITHUB_TOKEN",""))
        flags={name:os.environ.get(key,"") for name,key in CAPTURE_FLAGS.items()}
        result=run(reader,identity,github,flags,mode=args.mode)
        print(json.dumps(result,indent=2,allow_nan=False))
        path=os.environ.get("GITHUB_STEP_SUMMARY")
        if path:
            with open(path,"a",encoding="utf-8") as out:out.write(summary(result))
        for x in result["issues"]:
            if x["level"] in ("ACTION","REVIEW"):
                print("::warning::"+x["code"]+" · "+x["scope"])
        if exit_code(result):print("::error::Research watchdog requires attention. Inspect the job summary; no automatic repair.")
        return exit_code(result)
    except Exception:
        print("::error::Research watchdog could not verify its configuration, identity or snapshot. No writes or orders attempted.")
        path=os.environ.get("GITHUB_STEP_SUMMARY")
        if path:
            try:
                with open(path,"a",encoding="utf-8") as out:out.write("## Step 202 · Research watchdog unavailable\n\nConfiguration, source identity or snapshot verification failed. No writes, repair or orders attempted.\n")
            except OSError:pass
        return 1

if __name__=="__main__":raise SystemExit(main())
