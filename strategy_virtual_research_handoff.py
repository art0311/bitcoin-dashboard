"""Step232: versioned research-to-agent context contract, observation only.

A whitelisted snapshot of existing Step204/205/210/228 evidence. Context
availability is a serialization boundary, not a strategy eligibility rule.
No new data collection, model invocation, rank, authorization, storage or order.
An exported packet is not a signed or trusted credential; a future consumer
must rebuild from an authorized, fresh source snapshot before using it.
"""
from __future__ import annotations

from collections import Counter
from datetime import timedelta
import json
import strategy_virtual_research_review_worklist as work
import strategy_virtual_research_robustness as rob

ev,z,i,a=work.ev,work.z,work.i,work.a
VERSION="STEP232_RESEARCH_HANDOFF_V1"
NAMES=ev.NAMES
STATES={
    "CURRENT_CONTEXT":("Current modeled evidence","#0f9476"),
    "FINAL_TRIAL_CONTEXT":("Completed fixed-trial evidence","#167d8d"),
    "AWAITING_FIRST":("Awaiting first observation","#94a3b8"),
    "CAPTURE_PENDING":("Capture due inside grace","#d97706"),
    "CAPTURE_DELAYED":("Capture delayed","#c2414a"),
    "CALENDAR_UNKNOWN":("Calendar / due status unknown","#8b6491"),
    "QUALITY_WITHHELD":("Input quality withheld","#a61b29"),
    "UNMEASURED":("Comparison unmeasured","#64748b"),
    "SOURCE_UNAVAILABLE":("Cohort evidence unavailable","#64748b"),
    "BATCH_WITHHELD":("Handoff verification incomplete","#9f466d"),
}
CONTEXT=frozenset(("CURRENT_CONTEXT","FINAL_TRIAL_CONTEXT"))
BLOCKERS={
    "SOURCES_UNVERIFIED":"Research source verification incomplete",
    "FAMILY_LINK_UNVERIFIED":"Family source linkage unverified",
    "ROSTER_INCOMPLETE":"Frozen lane or shared-scope verification incomplete",
    "REVIEW_REGISTERS_UNVERIFIED":"Existing review registers not both verified",
    "REVIEW_QUEUE_WITHHELD":"Authoritative human review worklist withheld",
}
METRICS=("net_pct","vs_cash_pp","vs_passive_pp","vs_baseline_pp","drawdown_pct")
# Contracts are intentionally versioned separately from the frozen research
# gates. Their identity is a compatibility checksum, NOT an entitlement.
POLICY={
    "version":VERSION,"evidence_policy":ev.POLICY_ID,"review_policy":work.life.POLICY_ID,
    "comparison_version":rob.VERSION,"worklist_version":work.VERSION,
    "scope":"FROZEN_RESEARCH_CONTEXT_ONLY","states":list(STATES),"batch_blockers":list(BLOCKERS),
    "economics_fields":list(METRICS),"context_states":sorted(CONTEXT),
    "current_context":"Step210 comparable checkpoint, complete batch verification; fixed completed trials labeled separately",
    "expiry":"Original enclosing research snapshot start plus existing cache limit; rebuild and compare at consumption",
    "authority":"NONE","actual_strategy_execution":"DISABLED",
}
CONTRACT_ID=a.digest(POLICY)
MAX_PACKET_BYTES=1_048_576


def _canonical(obj):
    return json.dumps(obj,sort_keys=True,separators=(",",":"),ensure_ascii=True,allow_nan=False)


def _packet_bytes(obj):
    b=_canonical(obj).encode("utf-8")
    if len(b)>MAX_PACKET_BYTES:raise ValueError("Research handoff exceeds bounded packet size")
    return b


def _scope_key(x):
    return x["cohort"],x["scope_asset"],x["frame"]


def _state(x,c,blocked):
    """Keep local evidence quality distinct from whole-packet availability."""
    if not x["verified"]:return "SOURCE_UNAVAILABLE"
    if x["hold"] or c["comparison"]=="QUALITY_WITHHELD":return "QUALITY_WITHHELD"
    if x["capture"]=="DELAYED":return "CAPTURE_DELAYED"
    if x["due"] is None:return "CALENDAR_UNKNOWN"
    if x["due"]>0:return "CAPTURE_PENDING"
    if x["revision"]==0:return "AWAITING_FIRST"
    if not c["compared"]:return "UNMEASURED"
    if blocked:return "BATCH_WITHHELD"
    if x["capture"]=="TRIAL_COMPLETE":return "FINAL_TRIAL_CONTEXT"
    if x["capture"]=="CURRENT":return "CURRENT_CONTEXT"
    raise ValueError("Comparable checkpoint freshness differs")


def _lane(x,c,blocked):
    fields=("cohort","lane_id","asset","frame","strategy","policy","scope_asset","verified","capture","category")
    out={k:x[k] for k in fields}
    if not x["verified"]:
        if c is not None:raise ValueError("Unverified lane has comparison context")
        return dict(**out,availability="SOURCE_UNAVAILABLE",checkpoint_identity=None,revision=None,due=None,
                    hold=None,stage=None,comparison=None,comparability_verified=None,review_ready=None,
                    review_to_document=None,lifecycle_state=None,context=None)
    if (c is None or any(x[k]!=c[k] for k in ("lane_id","asset","frame","strategy","policy","stage","checkpoint_identity","revision","due","closed_trades",
                "screen_met","review_ready","evidence_ready","risk_flag","metrics_basis")) or x["capture"]!=c["capture_health"] or
        c["observed"]!=(x["revision"]>0) or c["completed"]!=x["observed_units"] or c["unit"]!=x["observation_unit"] or
        c["compared"]!=(c["comparison"] in rob.COMPARED) or c["comparison"] not in rob.STATES or
        set(x["gates"])!=set(ev.GATES[x["cohort"]])):
        raise ValueError("Comparison/worklist checkpoint identity differs")
    state=_state(x,c,blocked)
    context=None
    if state in CONTEXT:
        if x["due"]!=0 or x["hold"] or not c["compared"] or x["revision"]<=0:
            raise ValueError("Handoff context lacks comparable observation")
        if state=="FINAL_TRIAL_CONTEXT" and (x["cohort"]=="arena" or x["horizon_bars_remaining"]!=0):
            raise ValueError("Final trial horizon differs")
        if state=="CURRENT_CONTEXT" and x["cohort"]!="arena" and x["horizon_bars_remaining"]==0:
            raise ValueError("Fixed horizon needs final trial label")
        context={
            "basis":c["metrics_basis"],"completed_observation_units":c["completed"],"observation_unit":c["unit"],
            "latest_close_utc":c["latest_close"],"last_observation":c["last_observation"],
            "closed_modeled_trades":c["closed_trades"],"duration_observations_remaining":x["duration_bars_remaining"],
            "closed_trades_remaining":x["trades_remaining"],"final_horizon_observations_remaining":x["horizon_bars_remaining"],
            "exact_existing_gates":dict(x["gates"]),"modeled_display_metrics":{k:c[k] for k in METRICS},
            "matched_benchmark_comparison":c["comparison"],"evidence_ready":c["evidence_ready"],"screen_met":c["screen_met"],
            "human_research_review_ready":c["review_ready"],"model_risk_flag":c["risk_flag"],"model_risk_reasons":list(c["risk_reasons"]),
            "review_register_state":x["register_state"],"stored_review_count":x["record_count"],"review_limit":x["record_limit"],
            "latest_review_revision":x["latest_review_revision"],"latest_review_link":x["latest_review_link"],
            "latest_review_decision":x["latest_decision"],"latest_review_recorded_at":x["latest_recorded_at"],
        }
    # The diagnostic envelope intentionally omits archived gate outcomes and
    # returns. It is safe to inspect why context is withheld without consuming
    # the earlier economics as if they were current.
    return dict(**out,availability=state,checkpoint_identity=x["checkpoint_identity"],revision=x["revision"],due=x["due"],
                hold=x["hold"],stage=x["stage"],comparison=c["comparison"] if state in CONTEXT else None,
                comparability_verified=c["compared"],review_ready=x["review_ready"],review_to_document=x["review_to_document"],
                lifecycle_state=x["lifecycle_state"],context=context)


def _summary(rows):
    counts=Counter(x["availability"] for x in rows)
    if sum(counts.values())!=len(rows) or not set(counts)<=set(STATES):
        raise ValueError("Handoff state partition differs")
    n=sum(counts[k] for k in CONTEXT)
    if n!=sum(x["context"] is not None for x in rows):raise ValueError("Handoff context coverage differs")
    return dict(planned=len(rows),verified=sum(x["verified"] for x in rows),contexts=n,
                current_contexts=counts["CURRENT_CONTEXT"],final_trial_contexts=counts["FINAL_TRIAL_CONTEXT"],
                diagnostic_only=len(rows)-n,batch_withheld=counts["BATCH_WITHHELD"],
                comparable_before_batch_check=sum(x["comparability_verified"] is True for x in rows),
                review_ready_contexts=sum(x["context"] is not None and x["review_ready"] is True for x in rows),
                states={k:counts[k] for k in STATES})


def build_packet(saved,ref,*,now=None):
    """Build only from existing account-bound validated caches, with no I/O."""
    now=i.utc(now or z.now_utc())
    w=work.report(saved,ref,now=now)
    r=rob.report(saved["snapshot"],ref,now=now)
    if (w["version"]!=work.VERSION or r["version"]!=rob.VERSION or
        w["policy_id"]!=ev.POLICY_ID or r["policy_id"]!=ev.POLICY_ID or w["lifecycle_policy_id"]!=work.life.POLICY_ID or
        w["evidence_id"]!=r["evidence_id"] or w["as_of"]!=r["as_of"] or w["evidence_read_finished"]!=r["read_finished"] or
        w["known_lanes"]!=r["known_lanes"] or w["verified_sources"]!=r["verified_sources"] or
        w["source_link"]!=r["source_link"] or w["planned_lanes"]!=162 or r["planned_lanes"]!=162 or w["planned_scopes"]!=17 or
        w["planned_sources"]!=5 or r["planned_sources"]!=5 or
        any(q["execution"]!="DISABLED" or any(q[k]!=0 for k in ("paper_qualified","broker_orders","database_writes","market_history_gets")) for q in (w,r)) or
        w["llm_calls"]!=0):
        raise ValueError("Handoff source identity or authority differs")
    blocked=[]
    if w["verified_sources"]!=5:blocked.append("SOURCES_UNVERIFIED")
    if w["source_link"]!="VERIFIED":blocked.append("FAMILY_LINK_UNVERIFIED")
    if w["known_lanes"]!=162 or w["verified_scopes"]!=17:blocked.append("ROSTER_INCOMPLETE")
    if set(w["ledger_states"])!={"legacy","expansion"}:raise ValueError("Review register roster differs")
    if any(s!="VERIFIED" for s in w["ledger_states"].values()):blocked.append("REVIEW_REGISTERS_UNVERIFIED")
    if w["actionable_reviews"] is None:blocked.append("REVIEW_QUEUE_WITHHELD")
    lookup={}
    for k,c in r["cohorts"].items():
        for config in c["configurations"]:
            for cell in config["cells"]:
                key=(k,cell["lane_id"])
                if key in lookup:raise ValueError("Duplicate comparison lane")
                lookup[key]=cell
    rowkeys={(x["cohort"],x["lane_id"]) for x in w["lanes"]}
    expected={(k,lane) for k in NAMES for lane in rob.roster(k)}
    if len(w["lanes"])!=162 or rowkeys!=expected or set(lookup)!={(x["cohort"],x["lane_id"]) for x in w["lanes"] if x["verified"]}:
        raise ValueError("Frozen context roster differs")
    rows=[_lane(x,lookup.get((x["cohort"],x["lane_id"])),bool(blocked)) for x in w["lanes"]]
    rows.sort(key=lambda x:(x["cohort"],x["lane_id"]))
    scopes=sorted(w["scopes"],key=lambda q:(q["cohort"],q["asset"],q["frame"]))
    if len(scopes)!=17 or len({(q["cohort"],q["asset"],q["frame"]) for q in scopes})!=17:
        raise ValueError("Capture roster differs")
    scope_rows=[]
    for q in scopes:
        members=[x for x in rows if _scope_key(x)==(q["cohort"],q["asset"],q["frame"])]
        if len(members)!=q["affected_lanes"] or any(x["verified"]!=q["verified"] or x["revision"]!=q["revision"] or x["due"]!=q["due"] or x["capture"]!=q["health"] for x in members):
            raise ValueError("Shared evidence scope differs")
        scope_rows.append({**{k:q[k] for k in ("cohort","asset","frame","verified","health","revision","due","hold","last_commit","affected_lanes")},
                           "contexts":sum(x["context"] is not None for x in members)})
    if sum(q["affected_lanes"] for q in scope_rows)!=162:raise ValueError("Shared scope partition differs")
    cohorts={k:_summary([x for x in rows if x["cohort"]==k]) for k in NAMES}
    summary=_summary(rows)
    if (summary["verified"]!=w["known_lanes"] or sum(q["contexts"] for q in scope_rows)!=summary["contexts"] or
        (r["totals"]["compared"] is not None and summary["comparable_before_batch_check"]!=r["totals"]["compared"]) or
        (blocked and summary["contexts"]) or (not blocked and summary["contexts"]!=summary["comparable_before_batch_check"]) or
        (w["evidence_review_ready"] is not None and sum(x["review_ready"] is True for x in rows)!=w["evidence_review_ready"]) or
        (w["actionable_reviews"] is not None and sum(x["review_to_document"] is True for x in rows)!=w["actionable_reviews"])):
        raise ValueError("Handoff context/diagnostic totals differ")
    body=dict(evidence_id=w["evidence_id"],evidence_policy_id=w["policy_id"],review_policy_id=w["lifecycle_policy_id"],
              verified_sources=w["verified_sources"],planned_sources=5,source_link=w["source_link"],
              source_states={k:v["state"] for k,v in w["sources"].items()},verified_scopes=w["verified_scopes"],planned_scopes=17,
              review_registers=dict(w["ledger_states"]),human_review_ready=w["evidence_review_ready"],
              human_reviews_to_document=w["actionable_reviews"],batch_state="WITHHELD" if blocked else "VERIFIED",
              batch_blockers=blocked,summary=summary,cohorts=cohorts,scopes=scope_rows,lanes=rows,
              automation_context="NOT_INCLUDED_SEE_STEP231",live_market_context="NOT_INCLUDED",broker_context="NOT_INCLUDED")
    started=a.parse_stamp(saved["snapshot"]["started"])
    end=a.parse_stamp(w["evidence_read_finished"]); reviewed=a.parse_stamp(w["read_finished"])
    # Underlying Step201 limit is measured from the enclosing read START.
    # Do not restart its lifetime when refreshing the display or exporting.
    expiry=started+timedelta(seconds=min(z.CACHE_SECONDS,i.CACHE_SECONDS))
    if not started<=end<=reviewed<=now<=expiry:raise ValueError("Handoff snapshot timing differs")
    packet=dict(version=VERSION,contract_id=CONTRACT_ID,authority="RESEARCH_CONTEXT_ONLY",execution="DISABLED",
                paper_qualified=0,broker_orders=0,database_writes=0,llm_calls=0,market_history_gets=0,
                as_of_utc=now.isoformat(),source_read_started_utc=started.isoformat(),evidence_read_finished_utc=end.isoformat(),
                review_read_finished_utc=reviewed.isoformat(),expires_utc=expiry.isoformat(),body=body)
    packet["packet_digest"]=a.digest(packet)
    _packet_bytes(packet)
    return packet


def revalidate_packet(packet,saved,ref,*,now=None):
    """Return a newly rebuilt packet, never trust imported packet claims.

    Check exact schema/checksum, non-renewable expiry, policy, and complete
    semantic equality against the authorized cached source at CONSUMPTION
    time. Even a correctly rehashed altered packet is rejected. This does
    not prove current external data or grant permission to execute.
    """
    now=i.utc(now or z.now_utc())
    if not isinstance(packet,dict):raise ValueError("Research handoff packet must be an object")
    _packet_bytes(packet)
    rebuilt=build_packet(saved,ref,now=now)
    if set(packet)!=set(rebuilt):raise ValueError("Unknown or missing packet fields")
    digest=packet["packet_digest"]
    if not isinstance(digest,str) or not a.REF.fullmatch(digest) or a.digest({k:v for k,v in packet.items() if k!="packet_digest"})!=digest:
        raise ValueError("Research handoff checksum differs")
    created=a.parse_stamp(packet["as_of_utc"])
    if not a.parse_stamp(rebuilt["review_read_finished_utc"])<=created<=now<=a.parse_stamp(rebuilt["expires_utc"]):
        raise ValueError("Research handoff packet expired or clock differs")
    # Dates in the original packet are canonical and tied to the source
    # read. Explicitly exclude only creation clock/checksum, not the body.
    if packet["as_of_utc"]!=created.isoformat():raise ValueError("Research handoff clock encoding differs")
    common=lambda p:{k:v for k,v in p.items() if k not in ("as_of_utc","packet_digest")}
    if _canonical(common(packet))!=_canonical(common(rebuilt)):
        raise ValueError("Research handoff changed since export")
    return rebuilt


def report(saved,ref,*,now=None):
    """Same contract for Streamlit and later software consumers."""
    return build_packet(saved,ref,now=now)
