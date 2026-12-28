"""Step 193: automated research health watchdog. Read only, no repair/dispatch.

The durable checkpoint is the source of data freshness; GitHub's latest scheduled
run is diagnostic context, never proof of a committed bar. Independent 4-source
reads use Step192 validators. No strategy rule changes, historical bars, writes,
AI calls, broker orders, or new database objects. JSON and GitHub job summary only.
"""
from __future__ import annotations

import argparse
from datetime import timedelta
import json
import os
import re
from urllib.request import Request, build_opener
from urllib.parse import urlencode

import strategy_virtual_research_intelligence as i
from strategy_virtual_arena_evaluation import PaperIdentity

VERSION="STEP193_RESEARCH_WATCHDOG_V1"
ENABLE_FLAG="STRATEGY_VIRTUAL_WATCHDOG_ENABLED"
WORKFLOWS={
    "arena":"virtual-arena-forward.yml",
    "family":"virtual-arena-family-forward.yml",
    "memory":"virtual-arena-research-controller.yml",
}
CAPTURE_FLAGS={
    "arena":"STRATEGY_VIRTUAL_ARENA_CAPTURE",
    "family":"STRATEGY_VIRTUAL_FAMILY_CAPTURE",
    "memory":"STRATEGY_VIRTUAL_RESEARCH_CAPTURE",
}
LABEL={"arena":"Step 186 · Original arena","family":"Step 191 · Family arena","memory":"Step 189 · Research controller"}
BAD_CONCLUSIONS={"failure","cancelled","timed_out","action_required","startup_failure","stale","skipped"}
GH_MAX_BYTES=1024*1024
REPO=re.compile(r"[A-Za-z0-9_.-]{1,100}/[A-Za-z0-9_.-]{1,100}\Z")
WORD=re.compile(r"[a-z_]{1,32}\Z")
# GitHub's status and conclusion fields are displayed, not used as authority
# to set the checkpoint cursor or qualify a strategy.
RUN_STATUSES={"queued","in_progress","completed","requested","waiting","pending","action_required",
              "cancelled","failure","neutral","skipped","stale","success","timed_out"}
CONCLUSIONS={"success","failure","neutral","cancelled","timed_out","action_required","skipped","stale","startup_failure"}

def _unknown():
    return {"state":"UNAVAILABLE","run_id":None,"run_number":None,"run_attempt":None,
            "status":None,"conclusion":None,"created_at":None,"updated_at":None}

def _clean_run(raw):
    if not isinstance(raw,dict) or type(raw.get("total_count")) is not int or raw["total_count"]<0:
        raise ValueError("Run envelope differs")
    runs=raw.get("workflow_runs")
    if not isinstance(runs,list) or len(runs)>1:raise ValueError("Run list differs")
    if not runs:
        if raw["total_count"]!=0:raise ValueError("Run list incomplete")
        return {**_unknown(),"state":"NO_SCHEDULED_RUN"}
    if not raw["total_count"]:raise ValueError("Run count differs")
    r=runs[0]
    if (not isinstance(r,dict) or r.get("event")!="schedule" or r.get("head_branch")!="main"
        or type(r.get("id")) is not int or not 1<=r["id"]<10**18
        or type(r.get("run_number")) is not int or r["run_number"]<1
        or type(r.get("run_attempt")) is not int or r["run_attempt"]<1):
        raise ValueError("Scheduled workflow run identity differs")
    status=r.get("status");conclusion=r.get("conclusion")
    if not isinstance(status,str) or not WORD.fullmatch(status):raise ValueError("Run status differs")
    if conclusion is not None and (not isinstance(conclusion,str) or not WORD.fullmatch(conclusion)):
        raise ValueError("Run conclusion differs")
    created=i.a.parse_stamp(r["created_at"]);updated=i.a.parse_stamp(r["updated_at"])
    if updated<created:raise ValueError("Run time differs")
    return {"state":"VERIFIED","run_id":r["id"],"run_number":r["run_number"],"run_attempt":r["run_attempt"],
            "status":status if status in RUN_STATUSES else "other",
            "conclusion":conclusion if conclusion in CONCLUSIONS or conclusion is None else "other",
            "created_at":created.isoformat(),"updated_at":updated.isoformat()}

class GitHubRunReader:
    """Exactly three GET-only latest-scheduled-run queries on the current repo."""
    def __init__(self,repo,token):
        if not isinstance(repo,str) or not REPO.fullmatch(repo) or any(x in (".","..") for x in repo.split("/")) or not token:
            raise ValueError("GitHub read configuration unavailable")
        self._base="https://api.github.com/repos/"+repo+"/actions/workflows/"
        self._headers={"Authorization":"Bearer "+str(token),"Accept":"application/vnd.github+json",
                       "User-Agent":"virtual-research-watchdog"}

    def read(self,name):
        if name not in WORKFLOWS:raise ValueError("Workflow outside watchdog scope")
        url=self._base+WORKFLOWS[name]+"/runs?"+urlencode({"branch":"main","event":"schedule","per_page":1})
        try:
            req=Request(url,headers=self._headers,method="GET")
            with build_opener(i.a.NoRedirect()).open(req,timeout=12) as response:
                if response.geturl()!=url:raise ValueError("Unexpected GitHub redirect")
                body=response.read(GH_MAX_BYTES+1)
            if len(body)>GH_MAX_BYTES:raise ValueError("Run response exceeds bound")
            return _clean_run(json.loads(body,object_pairs_hook=i._pairs,parse_constant=i._constant))
        except Exception:
            return _unknown()

def _flag(value):
    return "ENABLED" if value=="1" else "DISABLED" if value=="0" else "UNSET_OR_INVALID"

def assess(r,telemetry,flags,*,mode):
    """Pure classification of a Step192 report. No mutation or network access."""
    if mode not in ("dry_run","monitor") or r.get("version")!=i.VERSION or r.get("execution")!="DISABLED" or r.get("paper_qualified")!=0:
        raise ValueError("Watchdog report identity differs")
    if set(telemetry)!=set(WORKFLOWS) or set(flags)!=set(CAPTURE_FLAGS):
        raise ValueError("Watchdog source roster differs")
    now=i.a.parse_stamp(r["as_of"]);issues=[];scopes=[];workers=[]
    def issue(level,code,scope,detail):
        issues.append({"level":level,"code":code,"scope":scope,"detail":detail})
    for name,source in r["sources"].items():
        if source["state"]!="VERIFIED":
            issue("ACTION","SOURCE_UNAVAILABLE" if source["state"]!="SOURCE_MISMATCH" else "SOURCE_MISMATCH",
                  name,"Refresh Step 192 and inspect its source verification; no result assumed.")
    if r["source_link"]!="VERIFIED":
        # Missing discovery is already a source alert; keep the linkage explicit.
        issue("ACTION","FAMILY_SOURCE_LINK_UNVERIFIED","family","Step 190 to Step 191 source linkage is not independently verified.")
    for name in ("arena","family"):
        c=r["cohorts"][name]
        active=None if c is None else bool(c["registered"]) and (name=="arena" or any(q["health"]!="TRIAL_COMPLETE" for q in c["health"]))
        if c is not None and not c["registered"]:
            issue("ACTION","COHORT_NOT_REGISTERED",name,"Verify the existing one-time registry. Watchdog never initializes it.")
        if active and _flag(flags[name])!="ENABLED":
            issue("ACTION","CAPTURE_NOT_ENABLED",name,"Existing capture variable is not 1; review the intentional pause or configuration.")
        if c is not None:
            for q in c["health"]:
                scope=q["asset"]+" "+q["frame"]
                scopes.append({k:q[k] for k in ("cohort","asset","frame","revision","max_revision","completed_days","due","health","latest_close","next_eligible","nominal_capture","last_commit")})
                if q["health"]=="DELAYED":
                    issue("ACTION","CAPTURE_DELAYED",name+" · "+scope,
                          f"{q['due']} completed bar(s) due beyond the 60-minute grace period. Inspect the existing worker; do not skip bars.")
                elif q["health"]=="WAITING_FOR_CAPTURE":
                    issue("INFO","CAPTURE_PENDING",name+" · "+scope,f"{q['due']} due bar(s) still inside the schedule/grace window.")
            if c["risk_flagged"]:
                issue("REVIEW","MODEL_RISK_FLAGS",name,f"{c['risk_flagged']} experimental strategy lane(s) have drawdown or volume-quality flags; inspect Step 192. No strategy promotion or retirement.")
        workers.append({"name":name,"active":active})
    mem=r["memory"]
    active=None
    if mem is not None:
        st=mem["status"]
        active=st not in ("BUDGET_EXHAUSTED","NO_UNTRIED_HYPOTHESIS") and mem["claims_used"]<mem["max_rounds"]
        if st in ("NEED_SEED","ARENA_NOT_REGISTERED","FORWARD_EVIDENCE_UNAVAILABLE"):
            issue("ACTION","RESEARCH_PREREQUISITE","memory","Existing bounded research controller lacks verified prerequisite evidence.")
        if active and _flag(flags["memory"])!="ENABLED":
            issue("ACTION","RESEARCH_CAPTURE_NOT_ENABLED","memory","Controller has remaining rounds but capture variable is not 1.")
        # A historically failed/partial/expired reservation is immutable and
        # consumes its slot; report for review, don't repeatedly fail the watchdog
        # solely because that historical outcome remains in memory.
        for row in mem["rows"]:
            if row["status"] in ("FAILED","PARTIAL","RESERVATION_EXPIRED"):
                issue("REVIEW","RESEARCH_ROUND_REVIEW","memory",f"{row['round']}: {row['status']}. Slot remains consumed; inspect receipt/workflow; no retry.")
        nominal=now.replace(hour=9,minute=43,second=0,microsecond=0)
        if st=="READY" and now>=nominal+timedelta(hours=1):
            issue("REVIEW","CONTROLLER_READY_AFTER_NOMINAL","memory","Unreserved hypotheses remain after today's nominal 09:43 UTC run and grace. Review latest schedule; readiness may have changed since that run.")
    workers.append({"name":"memory","active":active})
    dis=r["discovery"]
    if dis is not None and dis["status"]!="COMPLETE":
        issue("ACTION","DISCOVERY_NOT_COMPLETE","discovery","Step 190's fixed historical batch is not complete; review the existing result. No further batch or automatic retry.")
    # Latest *scheduled* run only. A green Actions result is not proof of
    # evidence advancement, and old failed runs do not invalidate good data.
    for wk in workers:
        name=wk["name"];run=telemetry[name];wk.update(capture_flag=_flag(flags[name]),latest_scheduled=run)
        if run["state"]=="UNAVAILABLE":
            issue("REVIEW","WORKFLOW_TELEMETRY_UNAVAILABLE",name,"GitHub scheduled-run metadata unavailable; checkpoint freshness remains independently assessed.")
        elif wk["active"] and run["state"]=="NO_SCHEDULED_RUN":
            issue("REVIEW","NO_SCHEDULED_RUN_FOUND",name,"No main-branch scheduled run returned. Manual captures may still be valid.")
        elif wk["active"] and run["conclusion"] in BAD_CONCLUSIONS:
            issue("REVIEW","LATEST_SCHEDULED_RUN_NOT_SUCCESS",name,"Latest scheduled run ended without success. Check Actions; persisted checkpoints determine data freshness.")
    counts={level:sum(x["level"]==level for x in issues) for level in ("ACTION","REVIEW","INFO")}
    status="ACTION_REQUIRED" if counts["ACTION"] else "REVIEW" if counts["REVIEW"] else "HEALTHY"
    return {"version":VERSION,"mode":mode,"status":status,"as_of":r["as_of"],
        "registered_portfolios":r["totals"]["registered"],"evidence_ready":r["totals"]["evidence_ready"],
        "research_screen_met":r["totals"]["screen_met"],"risk_flagged":r["totals"]["risk_flagged"],
        "verified_sources":sum(s["state"]=="VERIFIED" for s in r["sources"].values()),"planned_sources":4,
        "sources":{k:z["state"] for k,z in r["sources"].items()},"family_source_link":r["source_link"],
        "due_scopes":sum(x["due"]>0 for x in scopes),"delayed_scopes":sum(x["health"]=="DELAYED" for x in scopes),
        "verified_scopes":len(scopes),"planned_scopes":6,"scopes":scopes,"workers":workers,
        "research_controller":None if mem is None else {k:mem[k] for k in ("status","claims_used","max_rounds","complete_configs","historical_passes")},
        "historical_discovery":None if dis is None else {k:dis[k] for k in ("status","generated","verified_windows","historical_passes")},
        "issues":issues,"issue_counts":counts,"paper_qualified":0,"execution":"DISABLED",
        "database_writes":0,"market_history_gets":0,"workflow_dispatches":0,"llm_calls":0,
        "automatic_repair":False}

def run(reader,identity,github,flags,*,mode,clock=i.now_utc):
    """Run a single bounded monitor snapshot, with account identity recheck."""
    if mode not in ("dry_run","monitor"):raise ValueError("Watchdog mode differs")
    ref=identity.account_ref()
    if not isinstance(ref,str) or not i.a.REF.fullmatch(ref):raise ValueError("Paper identity unavailable")
    # Read run telemetry first, then read the latest persisted checkpoints so a
    # completed worker may be reflected in the database snapshot, not inferred
    # from GitHub status. No retry/pagination/dispatch.
    telemetry={}
    for name in WORKFLOWS:
        try:telemetry[name]=github.read(name)
        except Exception:telemetry[name]=_unknown()
    snap=i.collect(reader,ref,clock=clock)
    if identity.account_ref()!=ref:raise ValueError("Paper account changed")
    result=i.report(snap,ref,now=clock())
    return assess(result,telemetry,flags,mode=mode)

def summary(r):
    # All table cells originate in fixed labels, verified timestamps/counts,
    # and enum values. No raw API response, account identifier, key or order data.
    def cell(x):return "—" if x is None else str(x).replace("|","/").replace("\n"," ")
    def row(*xs):return "| "+" | ".join(map(cell,xs))+" |"
    lines=["## Step 193 · Automated research watchdog","",
           f"**{r['status']}** · {r['mode']} · {r['as_of']}",
           "",f"Registered virtual portfolios: **{cell(r['registered_portfolios'])}/116** · Verified research sources: **{r['verified_sources']}/4**",
           f"Evidence-ready: **{cell(r['evidence_ready'])}/96** · Research screens met: **{cell(r['research_screen_met'])}/96** · Model risk flags: **{cell(r['risk_flagged'])}/96**",
           f"Delayed scopes: **{r['delayed_scopes']}/{r['verified_scopes']} known** · Actual strategy execution: **DISABLED**","",
           "### Findings", ""]
    if r["issues"]:
        lines.extend([row("Severity","Scope","Finding","Operator guidance"),row("---","---","---","---")])
        lines.extend(row(x["level"],x["scope"],x["code"],x["detail"]) for x in r["issues"])
    else:lines.append("No actionable or review findings in this snapshot.")
    lines.extend(["","### Verified market checkpoints","",
        row("Cohort","Scope","Status","Committed bars","Due bars","Latest close UTC","Next nominal UTC","Last commit UTC"),
        row("---","---","---","---","---","---","---","---")])
    lines.extend(row(q["cohort"],q["asset"]+" "+q["frame"],q["health"],q["revision"],q["due"],q["latest_close"],q["nominal_capture"],q["last_commit"]) for q in r["scopes"])
    lines.extend(["","### Latest scheduled GitHub run (main only)","",
        row("Worker","Capture flag","Metadata","Run #","Attempt","Status","Conclusion","Created UTC"),
        row("---","---","---","---","---","---","---","---")])
    for w in r["workers"]:
        s=w["latest_scheduled"]
        lines.append(row(LABEL[w["name"]],w["capture_flag"],s["state"],s["run_number"],s["run_attempt"],s["status"],s["conclusion"],s["created_at"]))
    lines.extend(["","### Research memory",""])
    if r["research_controller"] is not None:
        m=r["research_controller"]
        lines.append(f"Step 189: {m['status']} · {m['claims_used']}/{m['max_rounds']} additional slots used · {m['complete_configs']} completed configurations.")
    else:lines.append("Step 189: unavailable.")
    if r["historical_discovery"] is not None:
        d=r["historical_discovery"]
        lines.append(f"Step 190: {d['status']} · {cell(d['verified_windows'])}/16 verified windows · {cell(d['historical_passes'])}/24 historical screen met.")
    else:lines.append("Step 190: unavailable.")
    lines.extend(["","A successful worker run is not proof of a persisted checkpoint. This watchdog did not process bars, repair, dispatch, write to Supabase or place broker orders.",
        "Dry run reports findings without failing for them. Monitor mode exits nonzero on ACTION findings. REVIEW and INFO are advisory. A missed watchdog schedule cannot report itself.",""])
    return "\n".join(lines)

def exit_code(result):
    return int(result["mode"]=="monitor" and result["status"]=="ACTION_REQUIRED")

def main():
    p=argparse.ArgumentParser(description="Read-only automated strategy research health watchdog")
    p.add_argument("--mode",choices=("dry_run","monitor"),required=True);args=p.parse_args()
    if args.mode=="monitor" and os.environ.get(ENABLE_FLAG)!="1":
        print("Watchdog monitoring is not enabled.");return 1
    if any(os.environ.get(k)!="OFF" for k in ("ALPACA_PAPER_MANUAL_EXECUTION","ALPACA_PAPER_SUPERVISED_EXECUTION")):
        print("Legacy execution flags must be OFF.");return 1
    try:
        reader=i.ResearchReader(os.environ.get("SUPABASE_URL",""),os.environ.get("STRATEGY_SHADOW_SUPABASE_KEY") or os.environ.get("SUPABASE_KEY",""))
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
                with open(path,"a",encoding="utf-8") as out:out.write("## Step 193 · Research watchdog unavailable\n\nConfiguration, source identity or snapshot verification failed. No writes, repair or orders attempted.\n")
            except OSError:pass
        return 1

if __name__=="__main__":raise SystemExit(main())
