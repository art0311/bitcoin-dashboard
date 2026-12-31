"""Step228: read-only research review worklist and operational triage.

Join Step204 exact evidence and Step205 lifecycle outcomes from the SAME
validated, account-bound snapshot. A task category is navigation guidance,
not an added gate or an authorization. No reads, writes, ranks or repairs.
"""
from __future__ import annotations

from collections import Counter
import strategy_virtual_research_lifecycle_multi_asset as life
import strategy_virtual_research_robustness as rob

ev,z,i,a=life.z,life.u,life.i,life.a
VERSION="STEP228_RESEARCH_REVIEW_WORKLIST_V1"
NAMES=ev.NAMES
# Display order is a worklist grouping, never a ranking of strategies.
CATEGORIES={
    "UNVERIFIED":("Evidence unavailable / not initialized","#64748b","Step 209 / 221"),
    "QUALITY_HOLD":("Persisted input-quality hold","#a61b29","Step 206 / 203"),
    "CAPTURE_DELAYED":("Capture delayed","#c2414a","Step 209 / 203"),
    "CALENDAR_UNKNOWN":("Calendar / due status unknown","#8b6491","Step 206 / 221"),
    "CAPTURE_PENDING":("Capture due inside grace","#d97706","Step 209"),
    "QUALITY_GATE":("Recorded volume / quality gate not met","#b45369","Step 220 / 213"),
    "REVIEW_WITHHELD":("Review verification needed","#9f466d","Step 205 / 206"),
    "REVIEW_PENDING":("Human review to document","#2563eb","Step 205"),
    "REVIEW_RECORDED":("Current checkpoint already reviewed","#0f9476","Step 205"),
    "REVIEW_LIMIT":("Existing review limit reached","#687993","Step 205"),
    "AWAITING_FIRST":("Awaiting first observation","#94a3b8","Step 226"),
    "DURATION":("Collecting required observations","#7594b5","Step 226 / 220"),
    "TRADES":("Collecting required closed trades","#6477ae","Step 212 / 216"),
    "FINAL_INSUFFICIENT":("Fixed trial ended; insufficient trades","#856d8a","Step 216 / 220"),
    "INTERIM":("Interim screen met; final horizon pending","#167d8d","Step 226 / 216"),
    "SCREEN_NOT_MET":("Existing screen not met","#a96f58","Step 220 / 216"),
}
SCOPE_HEALTH={
    "CURRENT":("Current","#0f9476","Step 226"),
    "TRIAL_COMPLETE":("Trial complete","#167d8d","Step 216"),
    "AWAITING_FIRST_BAR":("Awaiting first observation","#94a3b8","Step 226"),
    "WAITING_FOR_CAPTURE":("Due inside grace","#d97706","Step 209"),
    "DELAYED":("Delayed","#c2414a","Step 209 / 203"),
    "CALENDAR_UNVERIFIED":("Calendar unknown","#8b6491","Step 206 / 221"),
    "QUALITY_HOLD":("Persisted quality hold","#a61b29","Step 206 / 203"),
    "UNAVAILABLE":("Unverified / not initialized","#64748b","Step 209 / 221"),
}
OPERATIONAL=frozenset(("DELAYED","CALENDAR_UNVERIFIED","QUALITY_HOLD","UNAVAILABLE"))
PENDING=frozenset(("REVIEW_PENDING","NEW_CHECKPOINT_REVIEW_AVAILABLE"))
REVIEW_UNCERTAIN=frozenset(("PROVENANCE_WITHHELD","SNAPSHOT_BEHIND_REVIEW"))


def _scope_key(cohort,spec):
    return ("BTC + ETH" if cohort=="family" else spec[0],spec[1])


def _category(x,q,review,queued):
    # The source validates exact stage and gates; we do not evaluate them
    # against percentages or invent an eligibility threshold.
    if x["review_ready"]:
        if queued:return "REVIEW_PENDING"
        if review["state"]=="RECORDED_CURRENT":return "REVIEW_RECORDED"
        if review["state"]=="REVIEW_LIMIT_REACHED":return "REVIEW_LIMIT"
        if review["state"] in PENDING|REVIEW_UNCERTAIN:return "REVIEW_WITHHELD"
        raise ValueError("Review-ready evidence and register disagree")
    if queued:raise ValueError("Queue contains non-ready lane")
    if q["quality_hold"]:return "QUALITY_HOLD"
    if q["health"]=="DELAYED":return "CAPTURE_DELAYED"
    if q["due"] is None:return "CALENDAR_UNKNOWN"
    if q["due"]:return "CAPTURE_PENDING"
    quality="quality" if x["cohort"]=="expansion" else "volume"
    if q["revision"] and x["gates"][quality]=="NOT_MET":return "QUALITY_GATE"
    stage=x["stage"]
    stages={"AWAITING_FIRST_BAR":"AWAITING_FIRST",
            "ACCUMULATING_DURATION":"DURATION","ACCUMULATING_TRADES":"TRADES",
            "LONG_RUNNING_INSUFFICIENT_TRADES":"TRADES","FINAL_INSUFFICIENT_TRADES":"FINAL_INSUFFICIENT",
            "INTERIM_SCREEN_MET":"INTERIM","SCREEN_NOT_MET":"SCREEN_NOT_MET"}
    if stage not in stages:raise ValueError("Unexpected existing research stage")
    return stages[stage]


def _row(cohort,x,q,h,queued,register_state):
    if (x["cohort"]!=cohort or h["cohort"]!=cohort or
        any(x[k]!=h[k] for k in ("lane_id","asset","frame","strategy","policy","stage","checkpoint_identity",
                                 "review_ready","screen_met","risk_flag","closed_trades","observed_units","observation_unit")) or
        x["checkpoint_identity"]!=q["checkpoint_identity"] or h["revision"]!=q["revision"] or x["due"]!=q["due"] or
        x["duration_bars_remaining"]!=q["duration_bars_remaining"] or
        set(x["gates"])!=set(ev.GATES[cohort]) or any(g not in ev.GATE_STATES for g in x["gates"].values()) or
        x["stage"] not in ev.STAGES or h["state"] not in life.STATES or x["paper_qualified"] is not False or
        any(type(x[k]) is not bool for k in ("review_ready","screen_met","risk_flag","evidence_ready")) or
        (x["review_ready"] and (not x["evidence_ready"] or not x["screen_met"] or q["due"]!=0 or q["quality_hold"])) or
        (queued and (register_state!="VERIFIED" or h["state"] not in PENDING))):
        raise ValueError("Evidence and review linkage differs")
    count=h["record_count"];limit=h["max_per_lane"]
    if (limit!=life.MAX_PER_LANE[cohort] or
        (count is not None and (type(count) is not int or not 0<=count<=limit)) or
        (queued and (count is None or count>=limit)) or
        (h["state"]=="RECORDED_CURRENT" and (not count or h["latest_link"]!="CURRENT" or h["latest_revision"]!=q["revision"])) or
        (h["state"]=="REVIEW_LIMIT_REACHED" and count!=limit)):
        raise ValueError("Review record count differs")
    status=_category(x,q,h,queued)
    return {**{k:x[k] for k in ("cohort","lane_id","asset","frame","strategy","policy","stage","evidence_ready","screen_met",
                                "review_ready","risk_flag","closed_trades","trades_remaining","duration_bars_remaining",
                                "observed_units","observation_unit","metrics_basis","checkpoint_identity")},
            "scope_asset":q["asset"],"category":status,"verified":True,"capture":q["health"],"revision":q["revision"],
            "due":q["due"],"hold":bool(q["quality_hold"]),"horizon_bars_remaining":q["horizon_bars_remaining"],
            "minimum_duration_eligible_utc":q["minimum_duration_eligible_utc"],"horizon_eligible_utc":q["horizon_eligible_utc"],
            "gates":dict(x["gates"]),"risk_reasons":list(x["risk_reasons"]),
            "lifecycle_state":h["state"],"register_state":register_state,"record_count":count,"record_limit":limit,
            "latest_review_revision":h["latest_revision"],"latest_review_link":h["latest_link"],
            "latest_decision":h["latest_decision"],"latest_recorded_at":h["latest_recorded_at"],
            "review_to_document":queued,"inspect":CATEGORIES[status][2]}


def _unknown(cohort,lane,spec,state):
    asset,frame,strategy,policy=spec
    return dict(cohort=cohort,lane_id=lane,asset=asset,frame=frame,strategy=strategy,policy=policy,
                scope_asset=_scope_key(cohort,spec)[0],category="UNVERIFIED",verified=False,
                capture="UNAVAILABLE",cohort_state=state,review_to_document=None,inspect=CATEGORIES["UNVERIFIED"][2])


def report(saved,ref,*,now=None):
    now=i.utc(now or z.now_utc())
    # Step205 validates account, cache lifetime, journal policies and link
    # integrity. Step204 is rerun locally against exactly the same snapshot.
    l=life.report(saved,ref,now=now)
    e=ev.report(saved["snapshot"],ref,now=now)
    if (l["version"]!=life.VERSION or l["policy_id"]!=life.POLICY_ID or
        e["version"]!=ev.VERSION or e["policy_id"]!=ev.POLICY_ID or
        l["evidence_id"]!=e["evidence_id"] or l["known_lanes"]!=e["known_lanes"] or
        l["sources_verified"]!=e["verified_sources"] or l["evidence_review_ready"]!=e["totals"]["review_ready"] or
        l["execution"]!="DISABLED" or e["execution"]!="DISABLED" or l["paper_qualified"]!=0 or l["broker_orders"]!=0 or
        any(e[k]!=0 for k in ("paper_qualified","broker_orders","database_writes","market_history_gets","llm_calls"))):
        raise ValueError("Research authority or snapshot identity differs")
    key=lambda r:(r["cohort"],r["lane_id"])
    hist={key(x):x for x in l["lanes"]}
    permitted={key(x):x for x in l["queue"]}
    if (len(hist)!=len(l["lanes"]) or len(permitted)!=len(l["queue"]) or
        not set(permitted)<=set(hist) or
        any(permitted[k]!=hist[k] for k in permitted) or
        (l["actionable_reviews"] is None and permitted) or
        (l["actionable_reviews"] is not None and l["actionable_reviews"]!=len(permitted))):
        raise ValueError("Existing review worklist differs")
    cohorts={};rows=[];scopes=[]
    for cohort,c in e["cohorts"].items():
        roster=rob.roster(cohort)
        expected={_scope_key(cohort,s) for s in roster.values()}
        qmap={(q["asset"],q["frame"]):q for q in c["scopes"]}
        emap={x["lane_id"]:x for x in c["lanes"]}
        hkeys={k[1] for k in hist if k[0]==cohort}
        if c["planned"]!=len(roster):raise ValueError("Planned roster differs")
        verified=c["state"]=="VERIFIED"
        if verified:
            if set(emap)!=set(roster) or set(emap)!=hkeys or len(emap)!=len(c["lanes"]) or set(qmap)!=expected or len(qmap)!=len(c["scopes"]):
                raise ValueError("Verified roster differs")
        elif emap or hkeys or qmap or c["counts"] is not None:raise ValueError("Unavailable cohort has apparent evidence")
        subset=[]
        for lane,spec in sorted(roster.items(),key=lambda t:t[1]):
            if verified:
                x=emap[lane];h=hist[(cohort,lane)];q=qmap[_scope_key(cohort,spec)]
                if tuple(x[k] for k in ("asset","frame","strategy","policy"))!=spec:raise ValueError("Frozen configuration differs")
                row=_row(cohort,x,q,h,(cohort,lane) in permitted,l["ledger_states"]["expansion" if cohort=="expansion" else "legacy"])
            else:row=_unknown(cohort,lane,spec,c["state"])
            if l["actionable_reviews"] is None:row["review_to_document"]=None
            subset.append(row);rows.append(row)
        if verified:
            for k in ("evidence_ready","review_ready","screen_met"):
                if sum(x[k] for x in subset)!=c["counts"][k]:raise ValueError("Existing evidence totals differ")
            if sum(x["risk_flag"] for x in subset)!=c["counts"]["risk_flagged"]:raise ValueError("Risk total differs")
        srows=[]
        for asset,frame in sorted(expected):
            members=[x for x in subset if (x["scope_asset"],x["frame"])==(asset,frame)]
            q=qmap.get((asset,frame));health=q["health"] if q else "UNAVAILABLE"
            if health not in SCOPE_HEALTH or (q is not None and health=="UNAVAILABLE"):raise ValueError("Unknown capture state")
            if not members:raise ValueError("Missing capture scope members")
            sr=dict(cohort=cohort,asset=asset,frame=frame,health=health,verified=q is not None,
                    affected_lanes=len(members),revision=q["revision"] if q else None,due=q["due"] if q else None,
                    hold=bool(q["quality_hold"]) if q else None,last_commit=q["last_commit"] if q else None,
                    operational_attention=health in OPERATIONAL,inspect=SCOPE_HEALTH[health][2])
            srows.append(sr);scopes.append(sr)
        counts=Counter(x["category"] for x in subset)
        cohorts[cohort]=dict(state=c["state"],planned=len(roster),verified=len(emap),scope_count=len(srows),
                             counts={k:counts[k] for k in CATEGORIES})
    if (len(rows)!=e["planned_lanes"] or sum(x["verified"] for x in rows)!=e["known_lanes"] or len(scopes)!=17 or
        {key(x) for x in rows if x["review_to_document"]}!=set(permitted) or
        {key(x) for x in rows if x["verified"]}!=set(hist)):
        raise ValueError("Worklist coverage differs")
    counts=Counter(x["category"] for x in rows)
    if counts["REVIEW_PENDING"]!=len(permitted):raise ValueError("Pending review total differs")
    attention=[q for q in scopes if q["operational_attention"]]
    return dict(version=VERSION,policy_id=e["policy_id"],lifecycle_policy_id=l["policy_id"],evidence_id=e["evidence_id"],
                as_of=e["as_of"],evidence_read_finished=e["read_finished"],read_finished=l["read_finished"],
                status=e["status"],sources=e["sources"],verified_sources=e["verified_sources"],planned_sources=e["planned_sources"],
                source_link=e["source_link"],known_lanes=e["known_lanes"],planned_lanes=e["planned_lanes"],cohorts=cohorts,
                verified_scopes=sum(q["verified"] for q in scopes),planned_scopes=len(scopes),
                scope_attention=len(attention),attention_lanes=sum(q["affected_lanes"] for q in attention),
                delayed_scopes=sum(q["health"]=="DELAYED" for q in scopes),pending_scopes=sum(q["health"]=="WAITING_FOR_CAPTURE" for q in scopes),
                held_scopes=sum(q["health"]=="QUALITY_HOLD" for q in scopes),unknown_scopes=sum(q["health"]=="CALENDAR_UNVERIFIED" for q in scopes),
                review_ledger=l["review_ledger"],ledger_states=l["ledger_states"],actionable_reviews=l["actionable_reviews"],
                evidence_review_ready=l["evidence_review_ready"],saved_records=l["saved_records"],documented_lanes=l["documented_lanes"],
                counts={k:counts[k] for k in CATEGORIES},scopes=scopes,lanes=rows,
                execution="DISABLED",paper_qualified=0,broker_orders=0,database_writes=0,market_history_gets=0,llm_calls=0)
