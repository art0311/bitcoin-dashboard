"""Step233: deterministic research-only agent intake eligibility.

Use the Step232 packet rebuilt from an authorized Step205 cache; never trust
an exported packet without Step232 source revalidation. No change to frozen
Step204 research gates, Step205 review decisions, paper qualification, or
trading authority. The extra intake boundary is intentionally conservative:
only current explicitly linked FURTHER_RESEARCH notes at fully review-ready,
unflagged checkpoints may be referred for further research evaluation.
No AI invocation, ranking, allocations, broker calls, records or writes.
"""
from __future__ import annotations

from collections import Counter
import strategy_virtual_research_handoff as handoff

ev,z,i,a=handoff.ev,handoff.z,handoff.i,handoff.a
life=handoff.work.life
NAMES=handoff.NAMES
VERSION="STEP233_AGENT_RESEARCH_INTAKE_V1"
STATES={
    "INTAKE_CURRENT":("Research intake · current checkpoint","#0f9476"),
    "INTAKE_FINAL":("Research intake · completed trial","#167d8d"),
    "BATCH_WITHHELD":("Source/register verification withheld","#83569c"),
    "CONTEXT_WITHHELD":("Comparable context unavailable","#64748b"),
    "MODEL_RISK_REVIEW":("Recorded model risk flag","#a61b29"),
    "ACCUMULATING":("Existing evidence requirements pending","#94a3b8"),
    "SCREEN_NOT_MET":("Existing research screen not met","#b45369"),
    "FINAL_HORIZON_PENDING":("Interim family screen only","#d97706"),
    "REVIEW_REQUIRED":("Current human research review required","#2563eb"),
    "REVIEW_LIMIT":("Existing review record limit reached","#6b7280"),
    "REVIEW_DEFERRED":("Current research review deferred","#d97706"),
    "REVIEW_CLOSED":("Current research review closed","#64748b"),
}
INTAKE=frozenset(("INTAKE_CURRENT","INTAKE_FINAL"))
GUIDANCE={
    "INTAKE_CURRENT":"Reference for future read-only research evaluation; no market signal or trading permission.",
    "INTAKE_FINAL":"Reference for historical completed-trial evaluation only; not a live strategy.",
    "BATCH_WITHHELD":"Inspect Step231/232 and existing source/register verification.",
    "CONTEXT_WITHHELD":"Inspect Step209/220/232 capture, observation and quality evidence.",
    "MODEL_RISK_REVIEW":"Inspect existing model risk flags in Step213/220; no automatic reset.",
    "ACCUMULATING":"Continue frozen research collection; do not shorten existing requirements.",
    "SCREEN_NOT_MET":"Inspect exact existing Step204/220 gate outcomes; do not alter the frozen screen.",
    "FINAL_HORIZON_PENDING":"Await the registered final family horizon; interim screen is not final review readiness.",
    "REVIEW_REQUIRED":"Use the existing Step205 human research review path if available. No review recorded here.",
    "REVIEW_LIMIT":"Existing recorded-review limit is exhausted at a newer checkpoint; do not add a slot.",
    "REVIEW_DEFERRED":"Honor the existing checkpoint-specific deferred note; no intake at this checkpoint.",
    "REVIEW_CLOSED":"Honor the existing checkpoint-specific closed note; no intake at this checkpoint.",
}
CHECKS={
    "batch":"Step232 source and register verification complete",
    "context":"Step232 comparable current or completed-trial context",
    "review_ready":"Existing Step204 final human research review criteria met",
    "risk_clear":"No existing recorded model risk flag",
    "review_current":"Step205 current checkpoint research review linked",
    "further_research":"Current review decision documents further research",
}
CHECK_STATES=("MET","NOT_MET","UNKNOWN")
POLICY={
    "version":VERSION,"handoff_contract":handoff.CONTRACT_ID,"evidence_policy":ev.POLICY_ID,
    "review_policy":life.POLICY_ID,"checks":CHECKS,"states":list(STATES),
    "current_decision":"FURTHER_RESEARCH","candidate_roles":{"INTAKE_CURRENT":"CURRENT_CHECKPOINT_RESEARCH_ONLY","INTAKE_FINAL":"FINAL_TRIAL_RESEARCH_ONLY"},
    "batch_withheld":"No intake references if Step232 verification is incomplete",
    "expiry":"Same non-renewable source cache limit and current context checks as Step232; must rebuild at use",
    "authority":"RESEARCH_INTAKE_ONLY","paper_qualified":False,"live_qualified":False,"execution":"DISABLED",
}
POLICY_ID=a.digest(POLICY)
MAX_BYTES=handoff.MAX_PACKET_BYTES


def _boolstate(v):
    return "UNKNOWN" if v is None else "MET" if v is True else "NOT_MET" if v is False else None


def _lane(x,batch):
    """Classify one already verified Step232 row; not a public trust entry."""
    ctx=x["context"];present=ctx is not None
    if (x["availability"] not in handoff.STATES or present!=(x["availability"] in handoff.CONTEXT) or
        (present and not batch) or (present and (not x["verified"] or x["due"]!=0 or x["hold"] is not False or
        x["comparability_verified"] is not True or not isinstance(x["checkpoint_identity"],str) or not a.REF.fullmatch(x["checkpoint_identity"]) or
        type(x["revision"]) is not int or x["revision"]<=0))):
        raise ValueError("Intake context boundary differs")
    ready=riskclear=current=further=None
    link=decision=latest_revision=recorded_at=count=limit=None
    unmet=[];unobserved=[]
    if present:
        gates=ctx["exact_existing_gates"]
        if (set(gates)!=set(ev.GATES[x["cohort"]]) or any(v not in ev.GATE_STATES for v in gates.values()) or
            any(type(ctx[k]) is not bool for k in ("evidence_ready","screen_met","human_research_review_ready","model_risk_flag")) or
            x["review_ready"] is not ctx["human_research_review_ready"] or x["stage"] not in ev.STAGES or
            ctx["review_register_state"]!="VERIFIED"):
            raise ValueError("Intake existing gate or register differs")
        ready=ctx["human_research_review_ready"]
        if ready and (x["stage"]!="RESEARCH_REVIEW_READY" or not ctx["evidence_ready"] or not ctx["screen_met"] or
                      any(v!="PASS" for v in gates.values()) or (x["cohort"]!="arena" and x["availability"]!="FINAL_TRIAL_CONTEXT")):
            raise ValueError("Review-ready checkpoint contradicts existing screen")
        riskclear=not ctx["model_risk_flag"]
        unmet=[k for k,v in gates.items() if v=="NOT_MET"]
        unobserved=[k for k,v in gates.items() if v=="UNOBSERVED"]
        link=ctx["latest_review_link"];decision=ctx["latest_review_decision"];latest_revision=ctx["latest_review_revision"]
        recorded_at=ctx["latest_review_recorded_at"];count=ctx["stored_review_count"];limit=ctx["review_limit"]
        if (type(limit) is not int or limit!=life.MAX_PER_LANE[x["cohort"]] or type(count) is not int or not 0<=count<=limit or
            (count==0 and any(k is not None for k in (link,decision,latest_revision,recorded_at))) or
            (count>0 and (link not in ("CURRENT","RECENT_VERIFIED","OLDER_THAN_RETAINED_CHAIN") or decision not in life.DECISIONS or
                          type(latest_revision) is not int or not 0<latest_revision<=x["revision"] or recorded_at is None))):
            raise ValueError("Intake review register identity differs")
        if count:a.parse_stamp(recorded_at)
        current=bool(count and latest_revision==x["revision"] and link=="CURRENT")
        if count and (link=="CURRENT")!=(latest_revision==x["revision"]):
            raise ValueError("Intake review linkage differs")
        if ready and (x["lifecycle_state"]=="RECORDED_CURRENT")!=current:
            raise ValueError("Intake review lifecycle differs")
        further=decision=="FURTHER_RESEARCH" if current else None
        if x["review_to_document"] is True and (not ready or current or count>=limit or x["lifecycle_state"] not in handoff.work.PENDING):
            raise ValueError("Intake worklist identity differs")
    # Precedence is a partition for operational navigation, not a ranking.
    if not batch:state="BATCH_WITHHELD"
    elif not present:state="CONTEXT_WITHHELD"
    elif not riskclear:state="MODEL_RISK_REVIEW"
    elif not ready:
        if x["stage"]=="INTERIM_SCREEN_MET":state="FINAL_HORIZON_PENDING"
        elif x["stage"]=="SCREEN_NOT_MET":state="SCREEN_NOT_MET"
        else:state="ACCUMULATING"
    elif not current:
        if x["lifecycle_state"]=="REVIEW_LIMIT_REACHED" and count==limit:state="REVIEW_LIMIT"
        elif x["review_to_document"] is True:state="REVIEW_REQUIRED"
        else:raise ValueError("Unexplained missing current review")
    elif decision=="DEFER_REVIEW":state="REVIEW_DEFERRED"
    elif decision=="CLOSE_REVIEW":state="REVIEW_CLOSED"
    elif further is True:
        state="INTAKE_FINAL" if x["availability"]=="FINAL_TRIAL_CONTEXT" else "INTAKE_CURRENT"
    else:raise ValueError("Current review decision differs")
    checkvals=dict(batch=batch,context=present,review_ready=ready,risk_clear=riskclear,review_current=current,further_research=further)
    checks={k:_boolstate(v) for k,v in checkvals.items()}
    eligible=state in INTAKE
    if set(checks)!=set(CHECKS) or any(v not in CHECK_STATES for v in checks.values()) or eligible!=all(v=="MET" for v in checks.values()):
        raise ValueError("Intake checks and state differ")
    out={k:x[k] for k in ("cohort","lane_id","asset","frame","strategy","policy","scope_asset","availability","verified","capture",
                          "revision","due","hold","stage","checkpoint_identity","review_ready","review_to_document","lifecycle_state")}
    return dict(**out,context_available=present,state=state,research_intake_eligible=eligible,
                research_role=POLICY["candidate_roles"].get(state),checks=checks,
                existing_gates_not_met=unmet if present else None,existing_gates_unobserved=unobserved if present else None,
                latest_review_revision=latest_revision,latest_review_link=link,latest_review_decision=decision,
                latest_review_recorded_at=recorded_at,stored_review_count=count,review_limit=limit,
                model_risk_flag=ctx["model_risk_flag"] if present else None,
                model_risk_reasons=list(ctx["model_risk_reasons"]) if present else None,
                paper_qualified=False,live_qualified=False,execution="DISABLED",guidance=GUIDANCE[state])


def _summary(rows):
    c=Counter(x["state"] for x in rows)
    if set(c)-set(STATES) or sum(c.values())!=len(rows):raise ValueError("Intake partition differs")
    eligible=sum(x["research_intake_eligible"] for x in rows)
    if eligible!=sum(c[k] for k in INTAKE):raise ValueError("Intake count differs")
    return dict(planned=len(rows),verified=sum(x["verified"] for x in rows),contexts=sum(x["context_available"] for x in rows),
                human_review_ready_known=sum(x["review_ready"] is True for x in rows),
                review_ready_contexts=sum(x["review_ready"] is True and x["context_available"] for x in rows),
                review_current_contexts=sum(x["checks"]["review_current"]=="MET" and x["review_ready"] is True for x in rows),
                intake_eligible=eligible,current_intake=c["INTAKE_CURRENT"],final_trial_intake=c["INTAKE_FINAL"],
                withheld_or_pending=len(rows)-eligible,states={k:c[k] for k in STATES},
                checks={k:{v:sum(x["checks"][k]==v for x in rows) for v in CHECK_STATES} for k in CHECKS})


def report(saved,ref,*,now=None,handoff_packet=None):
    """Build from source or revalidate an import against source at consumption."""
    now=i.utc(now or z.now_utc())
    pkt=handoff.build_packet(saved,ref,now=now) if handoff_packet is None else handoff.revalidate_packet(handoff_packet,saved,ref,now=now)
    if (pkt["version"]!=handoff.VERSION or pkt["contract_id"]!=handoff.CONTRACT_ID or pkt["authority"]!="RESEARCH_CONTEXT_ONLY" or
        pkt["execution"]!="DISABLED" or any(pkt[k]!=0 for k in ("paper_qualified","broker_orders","database_writes","llm_calls","market_history_gets")) or
        a.digest({k:v for k,v in pkt.items() if k!="packet_digest"})!=pkt["packet_digest"]):
        raise ValueError("Intake handoff identity or authority differs")
    b=pkt["body"];batch=b["batch_state"]=="VERIFIED"
    if (b["batch_state"] not in ("VERIFIED","WITHHELD") or batch!=(not bool(b["batch_blockers"])) or
        b["evidence_policy_id"]!=ev.POLICY_ID or b["review_policy_id"]!=life.POLICY_ID or
        len(b["lanes"])!=162 or len(b["scopes"])!=17):
        raise ValueError("Intake handoff coverage differs")
    rows=[_lane(x,batch) for x in b["lanes"]]
    rows.sort(key=lambda x:(x["cohort"],x["lane_id"]))
    expected={(k,lane) for k in NAMES for lane in handoff.rob.roster(k)}
    if {(x["cohort"],x["lane_id"]) for x in rows}!=expected:raise ValueError("Intake frozen roster differs")
    counts=_summary(rows)
    cohorts={k:_summary([x for x in rows if x["cohort"]==k]) for k in NAMES}
    if (counts["verified"]!=b["summary"]["verified"] or counts["contexts"]!=b["summary"]["contexts"] or
        counts["review_ready_contexts"]!=b["summary"]["review_ready_contexts"] or
        (b["human_review_ready"] is not None and counts["human_review_ready_known"]!=b["human_review_ready"]) or
        (not batch and counts["intake_eligible"]) or sum(c["intake_eligible"] for c in cohorts.values())!=counts["intake_eligible"]):
        raise ValueError("Intake summary differs")
    # References only, no order, target, ranking, model prompt, credentials,
    # capital allocation, or standalone strategy permission. A future consumer
    # must verify these again against the authorized source, not trust JSON.
    subjects=[{**{k:x[k] for k in ("cohort","lane_id","asset","frame","strategy","policy","revision","checkpoint_identity","research_role","latest_review_recorded_at")},
               "authority":"RESEARCH_INTAKE_ONLY","paper_qualified":False,"live_qualified":False,"execution":"DISABLED"}
              for x in rows if x["research_intake_eligible"]]
    if len(subjects)!=counts["intake_eligible"]:raise ValueError("Intake subject count differs")
    result=dict(version=VERSION,policy_id=POLICY_ID,handoff_contract_id=pkt["contract_id"],handoff_packet_digest=pkt["packet_digest"],
                evidence_id=b["evidence_id"],evidence_policy_id=b["evidence_policy_id"],review_policy_id=b["review_policy_id"],
                as_of_utc=pkt["as_of_utc"],source_read_started_utc=pkt["source_read_started_utc"],
                evidence_read_finished_utc=pkt["evidence_read_finished_utc"],review_read_finished_utc=pkt["review_read_finished_utc"],expires_utc=pkt["expires_utc"],
                batch_state=b["batch_state"],batch_blockers=list(b["batch_blockers"]),verified_sources=b["verified_sources"],planned_sources=b["planned_sources"],
                verified_scopes=b["verified_scopes"],planned_scopes=b["planned_scopes"],review_registers=dict(b["review_registers"]),
                human_review_ready=b["human_review_ready"],human_reviews_to_document=b["human_reviews_to_document"],
                summary=counts,cohorts=cohorts,lanes=rows,intake_subjects=subjects,
                authority="RESEARCH_INTAKE_ONLY",execution="DISABLED",paper_qualified=0,live_qualified=0,
                broker_orders=0,database_writes=0,llm_calls=0,market_history_gets=0)
    result["manifest_digest"]=a.digest(result)
    handoff._packet_bytes(result)
    return result
