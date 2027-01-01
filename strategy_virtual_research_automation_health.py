"""Step 209: read-only, on-demand production automation observability.

Three independent sources: existing Step206 checkpoints, main/schedule GitHub
metadata, and Healthchecks.io read-only project metadata. No pings, dispatches,
database writes, key discovery, market data, broker access or orders here.
Expected cron contracts are copied from Steps207/208, not a live MAIN YAML check.
"""
from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timedelta, timezone
import json
import re
from urllib.parse import urlencode
from urllib.request import Request, build_opener, HTTPRedirectHandler

import strategy_virtual_research_schedule_audit as audit

import strategy_virtual_research_schedule_source as ss

VERSION = "STEP209_AUTOMATION_HEALTH_STEP268_V2"
UTC = timezone.utc
REPO = "art0311/bitcoin-dashboard"
GITHUB_SECRET = "STRATEGY_RESEARCH_GITHUB_READ_TOKEN"
HEALTHCHECKS_SECRET = "STRATEGY_RESEARCH_HEALTHCHECKS_READ_KEY"
TTL_SECONDS = 1800
TIMEOUT_SECONDS = 8
MAX_BYTES = 1_048_576
GRACE = audit.GRACE
ACTIVE_LIMIT = audit.ACTIVE_LIMIT
GITHUB_BASE = "https://api.github.com/repos/" + REPO + "/actions/workflows/"
HC_URL = "https://healthchecks.io/api/v3/checks/?" + urlencode(
    [("tag","trading-desk"),("tag","research"),("tag","production")])
WORKERS = {k:(v[0],v[1],v[3],v[4]) for k,v in audit.WORKERS.items()}
WORKERS["audit"] = ("Step 207 · Schedule audit","virtual-arena-research-schedule-audit.yml",17,(13,))
CHECKS = {
    "watchdog":"Step 206 - Research Watchdog",
    "recovery":"Step 203 - Research Recovery",
    "audit":"Step 207 - Research Schedule Audit",
}
CHECK_TAGS = {"trading-desk","research","production"}
HC_STATES = {"new","up","grace","down","paused"}
# The management API omits these fields for read-only credentials.
PRIVATE_FIELDS = {"uuid","ping_url","update_url","pause_url","resume_url","channels"}


class NoRedirect(HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        return None


def now_utc():
    return datetime.now(UTC)


def good_secret(value):
    return isinstance(value,str) and 0 < len(value) <= 4096 and not any(c.isspace() for c in value)


def read_json(url, headers):
    req = Request(url,headers=headers,method="GET")
    with build_opener(NoRedirect()).open(req,timeout=TIMEOUT_SECONDS) as resp:
        if resp.status!=200 or resp.geturl()!=url:
            raise ValueError("Read response unavailable")
        body=resp.read(MAX_BYTES+1)
    if len(body)>MAX_BYTES:
        raise ValueError("Read response exceeds bound")
    return json.loads(body,object_pairs_hook=audit.pairs,parse_constant=audit.reject_constant)


def cron_for(name):
    _,_,minute,hours=WORKERS[name]
    return f"{minute} {','.join(map(str,hours))} * * *"


def slots(name,now):
    now=audit.utc(now)
    _,_,minute,hours=WORKERS[name]
    midnight=now.replace(hour=0,minute=0,second=0,microsecond=0)
    candidates=[midnight+timedelta(days=d,hours=h,minutes=minute)
                for d in (-2,-1,0,1) for h in hours]
    return (max(t for t in candidates if t<=now),
            max(t for t in candidates if t+GRACE<=now),
            min(t for t in candidates if t>now))


def clean_workflow(raw,name,now):
    if not isinstance(raw,dict) or not audit.positive(raw.get("id")):
        raise ValueError("Workflow identity unverified")
    if raw.get("path")!=".github/workflows/"+WORKERS[name][1]:
        raise ValueError("Workflow identity differs")
    created=audit.utc(raw["created_at"])
    updated=audit.utc(raw["updated_at"])
    if not created<=updated<=now+audit.CLOCK_TOLERANCE:
        raise ValueError("Workflow timestamp unverified")
    state=raw.get("state")
    if not isinstance(state,str) or not audit.WORD.fullmatch(state):
        raise ValueError("Workflow state unverified")
    return {"id":raw["id"],"state":state if state in audit.KNOWN_WORKFLOW_STATES else "other",
            "created_at":audit.stamp(created)}


def read_source(token,clock=now_utc,reader=read_json):
    """One fixed read of the shared scheduler selector; never infer it from a run."""
    if not good_secret(token) or not token.startswith("github_pat_"):return "UNAVAILABLE"
    url="https://api.github.com/repos/"+REPO+"/actions/variables/"+ss.SOURCE_VAR
    try:
        raw=reader(url,{"Authorization":"Bearer "+token,"Accept":"application/vnd.github+json",
                        "User-Agent":"research-automation-health","X-GitHub-Api-Version":"2022-11-28"})
        if raw.get("name")!=ss.SOURCE_VAR or raw.get("value") not in (ss.NATIVE,ss.EXTERNAL):return "UNAVAILABLE"
        return raw["value"]
    except Exception:return "UNAVAILABLE"


def read_github(name,token,clock=now_utc,reader=read_json,*,selected=ss.NATIVE):
    """At most two GETs to the fixed workflow. No redirects/retries/raw response."""
    if name not in WORKERS:
        raise ValueError("Workflow outside roster")
    # Fine-grained PAT only. Its actual granted permissions must be checked by owner.
    if not good_secret(token) or not token.startswith("github_pat_"):
        return {"metadata":"NOT_CONFIGURED" if not token else "TOKEN_TYPE_UNVERIFIED","workflow":None,"run":None}
    base=GITHUB_BASE+WORKERS[name][1]
    headers={"Authorization":"Bearer "+token,"Accept":"application/vnd.github+json",
             "User-Agent":"research-automation-health","X-GitHub-Api-Version":"2022-11-28"}
    try:
        meta=clean_workflow(reader(base,headers),name,audit.utc(clock()))
    except Exception:
        return {"metadata":"WORKFLOW_UNAVAILABLE","workflow":None,"run":None}
    try:
        url=base+"/runs?"+urlencode(ss.query(selected))
        result=audit.clean_run(ss.select(reader(url,headers),name,selected,meta["id"]),meta,audit.utc(clock()),event=ss.query(selected)["event"])
    except Exception:
        return {"metadata":"RUN_UNAVAILABLE","workflow":meta,"run":None}
    return {"metadata":result["state"],"workflow":meta,"run":result["run"]}


def github_row(name,record,observed_at,now):
    """Display latest-run recency, *not* Step207's flag/cron audit."""
    latest,matured,following=slots(name,now)
    meta=record["workflow"]
    run=record["run"]
    state=record["metadata"]
    if state not in ("VERIFIED","NO_SCHEDULED_RUN"):
        health="UNAVAILABLE"
    elif meta is None:
        health="UNAVAILABLE"
    elif meta["state"]!="active":
        health="WORKFLOW_NOT_ACTIVE"
    elif run is not None and run["status"]=="completed" and run["conclusion"] in audit.BAD_CONCLUSIONS:
        health="LAST_RUN_NOT_SUCCESS"
    elif run is not None and run["status"] in audit.PENDING and run["conclusion"] is None:
        health="RUN_PENDING" if now-audit.utc(run["created_at"])<ACTIVE_LIMIT else "RUN_STALLED"
    elif run is not None and (run["status"]!="completed" or run["conclusion"]!="success"):
        health="RUN_STATUS_UNVERIFIED"
    elif run is not None and audit.utc(run["created_at"])>=matured:
        health="RECENT_SCHEDULED_SUCCESS"
    elif audit.utc(meta["created_at"])>matured:
        health="FIRST_SLOT_PENDING"
    elif run is None:
        health="NO_SCHEDULED_RUN_OBSERVED"
    else:
        health="SCHEDULED_RUN_STALE"
    return {"worker":name,"label":WORKERS[name][0],"cron_utc":cron_for(name),
            "metadata":state,"workflow_state":None if meta is None else meta["state"],
            "health":health,"latest_nominal_utc":audit.stamp(latest),
            "last_grace_expired_nominal_utc":audit.stamp(matured),"next_nominal_utc":audit.stamp(following),
            "run":run,"observed_utc":observed_at}


def clean_check(raw,name,now):
    if not isinstance(raw,dict) or PRIVATE_FIELDS.intersection(raw):
        raise ValueError("Read-only response required")
    key=raw.get("unique_key")
    if not isinstance(key,str) or not re.fullmatch(r"[A-Za-z0-9_-]{16,128}",key):
        raise ValueError("Check identity unverified")
    tags=raw.get("tags")
    if raw.get("name")!=CHECKS[name] or not isinstance(tags,str):
        raise ValueError("Check identity differs")
    n=raw.get("n_pings")
    last=raw.get("last_ping")
    next_ping=raw.get("next_ping")
    if type(n) is not int or not 0<=n<10**18 or "last_ping" not in raw or "next_ping" not in raw:
        raise ValueError("Check metadata unavailable")
    if last is not None:
        last=audit.utc(last)
        if last>now+audit.CLOCK_TOLERANCE or n==0:
            raise ValueError("Check clock unverified")
    if next_ping is not None:
        next_ping=audit.utc(next_ping)
    state=raw.get("status")
    if state not in HC_STATES or (state=="up" and (last is None or next_ping is None)):
        raise ValueError("Check status unavailable")
    grace=raw.get("grace")
    schedule=raw.get("schedule")
    tz=raw.get("tz")
    config_ok=(isinstance(schedule,str) and " ".join(schedule.split())==cron_for(name)
               and tz=="UTC" and type(grace) is int and grace==7200
               and CHECK_TAGS<=set(tags.split()) and raw.get("methods","")=="")
    # Keep only approved display fields, not identifiers, URLs, tags, or payload.
    return {"metadata":"VERIFIED" if config_ok else "CONFIG_MISMATCH",
            "external_status":state.upper(),"last_ping":audit.stamp(last),"next_ping":audit.stamp(next_ping),
            "n_pings":n,"schedule_matches":config_ok}


def blank_check(metadata):
    return {"metadata":metadata,"external_status":None,"last_ping":None,"next_ping":None,
            "n_pings":None,"schedule_matches":False}


def read_healthchecks(key,clock=now_utc,reader=read_json):
    """One filtered, read-only API GET. No ping URL, settings mutation or output."""
    def blank(reason):return {k:blank_check(reason) for k in CHECKS}
    if not key:return blank("NOT_CONFIGURED")
    if not good_secret(key) or not re.fullmatch(r"[A-Za-z0-9_-]+",key):return blank("KEY_UNVERIFIED")
    try:
        raw=reader(HC_URL,{"X-Api-Key":key,"Accept":"application/json","User-Agent":"research-automation-health"})
        rows=raw["checks"]
        if not isinstance(rows,list) or len(rows)>100 or any(not isinstance(x,dict) for x in rows):
            return blank("RESPONSE_UNAVAILABLE")
        # Fail closed for any apparent read-write response. Never retain fields.
        if any(PRIVATE_FIELDS.intersection(x) or not isinstance(x.get("unique_key"),str) for x in rows):
            return blank("READ_ONLY_KEY_REQUIRED")
        keys=[x["unique_key"] for x in rows]
        if len(keys)!=len(set(keys)):
            return blank("IDENTITY_UNVERIFIED")
        out={}
        for name,label in CHECKS.items():
            matches=[x for x in rows if x.get("name")==label]
            if len(matches)!=1:
                out[name]=blank_check("CHECK_NOT_FOUND" if not matches else "DUPLICATE_CHECK")
                continue
            try:out[name]=clean_check(matches[0],name,audit.utc(clock()))
            except Exception:out[name]=blank_check("CHECK_METADATA_UNVERIFIED")
        return out
    except Exception:
        return blank("API_UNAVAILABLE")


def collect(github_token,hc_key,*,clock=now_utc,github_reader=read_github,hc_reader=read_healthchecks,source_reader=read_source):
    """Explicit refresh only. 18 GitHub GETs + one HC GET maximum. Parallel bounded reads."""
    started=audit.utc(clock())
    def safe_source():
        try:
            v=source_reader(github_token,clock)
            return v if v in (ss.NATIVE,ss.EXTERNAL) else "UNAVAILABLE"
        except Exception:return "UNAVAILABLE"
    selected=safe_source()
    # Parallel independent reads: four threads max, no raw responses retained.
    def one(name):
        try:record=github_reader(name,github_token,clock,selected=selected) if selected!="UNAVAILABLE" else {"metadata":"SCHEDULER_SOURCE_UNAVAILABLE","workflow":None,"run":None}
        except Exception:record={"metadata":"WORKFLOW_UNAVAILABLE","workflow":None,"run":None}
        return {"record":record,"observed_utc":audit.stamp(clock())}
    def external():
        try:hc=hc_reader(hc_key,clock)
        except Exception:hc={k:blank_check("API_UNAVAILABLE") for k in CHECKS}
        return hc,audit.stamp(clock())
    with ThreadPoolExecutor(max_workers=4) as pool:
        pending=pool.submit(external)
        gh=dict(zip(WORKERS,pool.map(one,WORKERS)))
        hc,hc_observed=pending.result()
    if selected!="UNAVAILABLE" and safe_source()!=selected:
        selected="UNAVAILABLE"
        gh={k:{"record":{"metadata":"SCHEDULER_SOURCE_UNAVAILABLE","workflow":None,"run":None},"observed_utc":audit.stamp(clock())} for k in WORKERS}
    return {"version":VERSION,"schedule_source":selected,"started_utc":audit.stamp(started),"finished_utc":audit.stamp(clock()),
            "github":gh,"healthchecks":hc,"healthchecks_read_by_utc":hc_observed}


def fresh(snapshot,now):
    try:
        if snapshot["version"]!=VERSION or snapshot.get("schedule_source") not in (ss.NATIVE,ss.EXTERNAL,"UNAVAILABLE"):return False
        start=audit.utc(snapshot["started_utc"])
        end=audit.utc(snapshot["finished_utc"])
        now=audit.utc(now)
        return start<=end<=now and (now-start).total_seconds()<=TTL_SECONDS and set(snapshot["github"])==set(WORKERS) and set(snapshot["healthchecks"])==set(CHECKS)
    except Exception:return False


def report(snapshot,now=None):
    now=audit.utc(now or now_utc())
    if not fresh(snapshot,now):
        raise ValueError("Automation snapshot expired or unavailable")
    gh=[github_row(name,snapshot["github"][name]["record"],snapshot["github"][name]["observed_utc"],audit.utc(snapshot["github"][name]["observed_utc"])) for name in WORKERS]
    # Provider status is explicitly as observed. Do not silently claim current
    # UP while the saved deadline has already passed at the display clock.
    hc=[]
    for name,x in snapshot["healthchecks"].items():
        state=x["metadata"]
        if state=="VERIFIED":
            state=x["external_status"]
            if state=="UP" and x["next_ping"] and now>=audit.utc(x["next_ping"]):
                state="REFRESH_FOR_CURRENT_STATUS"
        hc.append({"worker":name,"label":CHECKS[name],"cron_utc":cron_for(name),**x,"health":state})
    return {"version":VERSION,"schedule_source":snapshot["schedule_source"],"github":gh,"healthchecks":hc,"read_finished":snapshot["finished_utc"],
            "healthchecks_read_by_utc":snapshot["healthchecks_read_by_utc"],
            "github_recent_success":sum(x["health"]=="RECENT_SCHEDULED_SUCCESS" for x in gh),
            "github_metadata_verified":sum(x["metadata"] in ("VERIFIED","NO_SCHEDULED_RUN") for x in gh),
            "heartbeat_up":sum(x["health"]=="UP" for x in hc),
            "heartbeat_verified":sum(x["metadata"]=="VERIFIED" for x in hc),
            "execution":"DISABLED"}
