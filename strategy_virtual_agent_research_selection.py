"""Step234: bounded, explicit selection of Step233 research-only references.

Selection means a human-selected set of research subjects, not a strategy
ranking, signal, backtest change, model invocation, paper qualification or
execution approval. A completed fixed trial is historical research only.
Every public build/revalidation uses the authorized existing Step205 snapshot;
a checksum is not a credential. No I/O, writes, market or broker calls.
"""
from __future__ import annotations

import strategy_virtual_agent_research_eligibility as eligibility

rr=eligibility
a,i,z=rr.a,rr.i,rr.z
VERSION="STEP234_AGENT_RESEARCH_SELECTION_V1"
MAX_SUBJECTS=5
MAX_REQUEST_BYTES=4096
MAX_SELECTION_BYTES=32768
PURPOSES={
    "CURRENT_CHECKPOINT_RESEARCH":"Review current modeled checkpoints",
    "COMPLETED_TRIAL_RESEARCH":"Review completed historical trials",
}
ROLES={
    "CURRENT_CHECKPOINT_RESEARCH":"CURRENT_CHECKPOINT_RESEARCH_ONLY",
    "COMPLETED_TRIAL_RESEARCH":"FINAL_TRIAL_RESEARCH_ONLY",
}
POLICY={
    "version":VERSION,"intake_policy":rr.POLICY_ID,
    "purposes":PURPOSES,"roles":ROLES,"max_subjects":MAX_SUBJECTS,
    "selection":"Explicit human-specified unique eligible checkpoint references; one purpose per batch",
    "ordering":"Canonical cohort and lane identity; never rank or sort by performance",
    "invalidations":"Source read, evidence, review state, due status or other manifest change invalidates selection; no substitution",
    "expiry":"Original Step232/233 source expiry, never extended by selection or revalidation",
    "authority":"RESEARCH_SELECTION_ONLY","execution":"DISABLED",
}
POLICY_ID=a.digest(POLICY)
AUTHORITY="RESEARCH_SELECTION_ONLY"
ZERO=("paper_qualified","live_qualified","broker_orders","database_writes","llm_calls","market_history_gets")
SUBJECT_FIELDS=("cohort","lane_id","asset","frame","strategy","policy","revision","checkpoint_identity","research_role","latest_review_recorded_at")


def _bounded(obj,limit):
    # Canonical serialized lengths and strict JSON equality avoid accepting
    # bool for integer or extra fields in imported requests and plans.
    b=rr.handoff._packet_bytes(obj)
    if len(b)>limit:raise ValueError("Research selection exceeds bounded size")
    return b


def _hex(s):
    return isinstance(s,str) and bool(a.REF.fullmatch(s))


def _catalog(m):
    """Internal adapter, only for a manifest rebuilt by eligibility.report."""
    if (m["version"]!=rr.VERSION or m["policy_id"]!=rr.POLICY_ID or
        m["authority"]!="RESEARCH_INTAKE_ONLY" or m["execution"]!="DISABLED" or
        any(type(m[k]) is not int or m[k]!=0 for k in ZERO) or
        a.digest({k:v for k,v in m.items() if k!="manifest_digest"})!=m["manifest_digest"] or
        m["batch_state"] not in ("VERIFIED","WITHHELD")):
        raise ValueError("Research intake identity differs")
    s=m["summary"]
    if (len(m["lanes"])!=162 or s["planned"]!=162 or
        s["intake_eligible"]!=len(m["intake_subjects"]) or
        (m["batch_state"]=="WITHHELD" and m["intake_subjects"])):
        raise ValueError("Research intake coverage differs")
    # Ignore only changing display/packet clocks and their checksums. The
    # remaining entire manifest is bound, including original read timestamps,
    # all checkpoint and review diagnostics, and the original expiry.
    semantic={k:v for k,v in m.items() if k not in ("as_of_utc","handoff_packet_digest","manifest_digest")}
    catalog_id=a.digest({"selection_policy":POLICY_ID,"intake":semantic})
    eligible={(x["cohort"],x["lane_id"]):x for x in m["lanes"] if x["research_intake_eligible"]}
    if len(eligible)!=s["intake_eligible"]:raise ValueError("Duplicate intake lane")
    subjects=[]
    seen=set()
    for x in m["intake_subjects"]:
        q=eligible.get((x["cohort"],x["lane_id"]))
        purpose=next((k for k,v in ROLES.items() if v==x["research_role"]),None)
        if (q is None or any(q[k]!=x[k] for k in SUBJECT_FIELDS) or
            purpose is None or x["authority"]!="RESEARCH_INTAKE_ONLY" or
            x["paper_qualified"] is not False or x["live_qualified"] is not False or x["execution"]!="DISABLED" or
            any(v!="MET" for v in q["checks"].values()) or set(q["checks"])!=set(rr.CHECKS) or
            q["state"]!=("INTAKE_CURRENT" if purpose=="CURRENT_CHECKPOINT_RESEARCH" else "INTAKE_FINAL")):
            raise ValueError("Selection reference differs from eligible lane")
        subject={k:x[k] for k in SUBJECT_FIELDS}
        subject_id=a.digest({"catalog_id":catalog_id,"purpose":purpose,"subject":subject})
        if subject_id in seen:raise ValueError("Duplicate research subject")
        seen.add(subject_id)
        subjects.append(dict(**subject,subject_id=subject_id,purpose=purpose))
    subjects.sort(key=lambda x:(x["cohort"],x["lane_id"]))
    counts={k:sum(x["purpose"]==k for x in subjects) for k in PURPOSES}
    if counts["CURRENT_CHECKPOINT_RESEARCH"]!=s["current_intake"] or counts["COMPLETED_TRIAL_RESEARCH"]!=s["final_trial_intake"]:
        raise ValueError("Intake role counts differ")
    return dict(version=VERSION,policy_id=POLICY_ID,intake_policy_id=rr.POLICY_ID,
                catalog_id=catalog_id,source_manifest_digest=m["manifest_digest"],evidence_id=m["evidence_id"],
                as_of_utc=m["as_of_utc"],source_read_started_utc=m["source_read_started_utc"],
                evidence_read_finished_utc=m["evidence_read_finished_utc"],review_read_finished_utc=m["review_read_finished_utc"],
                expires_utc=m["expires_utc"],batch_state=m["batch_state"],batch_blockers=list(m["batch_blockers"]),
                planned=s["planned"],verified=s["verified"],eligible=len(subjects),withheld_or_pending=s["withheld_or_pending"],
                verified_sources=m["verified_sources"],verified_scopes=m["verified_scopes"],counts=counts,
                cohorts={k:{p:sum(x["cohort"]==k and x["purpose"]==p for x in subjects) for p in PURPOSES} for k in rr.NAMES},
                subjects=subjects,authority=AUTHORITY,execution="DISABLED",**{k:0 for k in ZERO})


def catalog(saved,ref,*,now=None):
    """Rebuild the selectable catalog from existing source and review evidence."""
    return _catalog(rr.report(saved,ref,now=now))


def _build(c,request,created=None):
    """Internal builder from the freshly rebuilt catalog; no fallback selection."""
    if not isinstance(request,dict) or set(request)!={"catalog_id","purpose","subject_ids"}:
        raise ValueError("Unknown or missing research request fields")
    ids=request["subject_ids"];purpose=request["purpose"]
    if (not _hex(request["catalog_id"]) or not isinstance(purpose,str) or purpose not in PURPOSES or
        not isinstance(ids,list) or not 1<=len(ids)<=MAX_SUBJECTS or
        not all(_hex(s) for s in ids) or len(set(ids))!=len(ids)):
        raise ValueError("Select one to five distinct eligible references for one purpose")
    _bounded(request,MAX_REQUEST_BYTES)
    if c["batch_state"]!="VERIFIED" or request["catalog_id"]!=c["catalog_id"]:
        raise ValueError("Selection catalog changed or is withheld")
    lookup={x["subject_id"]:x for x in c["subjects"]}
    if any(s not in lookup or lookup[s]["purpose"]!=purpose for s in ids):
        raise ValueError("Reference is stale, ineligible or belongs to another research purpose")
    chosen=sorted((lookup[s] for s in ids),key=lambda x:(x["cohort"],x["lane_id"]))
    created=created or a.parse_stamp(c["as_of_utc"])
    if not a.parse_stamp(c["review_read_finished_utc"])<=created<=a.parse_stamp(c["as_of_utc"])<=a.parse_stamp(c["expires_utc"]):
        raise ValueError("Research selection timing differs")
    # Only narrow research references. The full eligibility manifest has
    # already been verified, but no economics, prompts or account IDs are
    # carried as task data. Later consumers must independently rebuild.
    plan=dict(version=VERSION,policy_id=POLICY_ID,intake_policy_id=rr.POLICY_ID,
              catalog_id=c["catalog_id"],source_evidence_id=c["evidence_id"],
              source_read_started_utc=c["source_read_started_utc"],
              evidence_read_finished_utc=c["evidence_read_finished_utc"],review_read_finished_utc=c["review_read_finished_utc"],
              created_utc=created.isoformat(),expires_utc=c["expires_utc"],purpose=purpose,
              request={"catalog_id":c["catalog_id"],"purpose":purpose,"subject_ids":[x["subject_id"] for x in chosen]},
              selected_count=len(chosen),max_subjects=MAX_SUBJECTS,
              unselected_eligible_for_purpose=c["counts"][purpose]-len(chosen),
              subjects=chosen,authority=AUTHORITY,execution="DISABLED",**{k:0 for k in ZERO})
    plan["selection_digest"]=a.digest(plan)
    _bounded(plan,MAX_SELECTION_BYTES)
    return plan


def build_selection(saved,ref,request,*,now=None):
    """Validate and build only an explicitly requested non-empty research set."""
    return _build(catalog(saved,ref,now=now),request)


def _revalidate(c,plan):
    """Internal comparison against a catalog rebuilt in this use."""
    if not isinstance(plan,dict):raise ValueError("Selection must be a JSON object")
    _bounded(plan,MAX_SELECTION_BYTES)
    if not _hex(plan.get("selection_digest")) or a.digest({k:v for k,v in plan.items() if k!="selection_digest"})!=plan["selection_digest"]:
        raise ValueError("Selection checksum differs")
    created=a.parse_stamp(plan["created_utc"])
    rebuilt=_build(c,plan["request"],created=created)
    if _bounded(rebuilt,MAX_SELECTION_BYTES)!=_bounded(plan,MAX_SELECTION_BYTES):
        raise ValueError("Selection no longer matches the verified source")
    # Return the verified original non-renewable selection, not a new grant.
    return rebuilt


def revalidate_selection(plan,saved,ref,*,now=None):
    """Reject altered, stale, cross-snapshot or expired selection even if rehashed.

    The caller is responsible for authorized fresh source collection; this
    function validates an existing account-bound cache and cannot establish
    whether an external source changed after it was read. Does not invoke AI.
    """
    return _revalidate(catalog(saved,ref,now=now),plan)
