"""Step221: read-only observation provenance and retained-history audit.

Reuse the Step204 account-bound five-source read and its authoritative cohort
validation. Distinguish retained receipts, older sampled marks, full canonical
input chains and revisions not individually exposed by these read RPCs.
No reconstructed missing receipts, historical downloads, or new audit writes.
Hashes establish internal linkage of the supplied records, not an external
timestamp, independent market verification, or proof of live trade execution.
"""
from __future__ import annotations

from collections import Counter
from datetime import timedelta
from statistics import median
import strategy_virtual_research_evidence_multi_asset as ev

z=ev.z
i=z.i
a=i.a
f=i.f
v=i.v
p=z.p
VERSION="STEP221_OBSERVATION_PROVENANCE_V1"
NAMES=ev.NAMES
SCOPES={"arena":tuple(f.SCOPES),"family":tuple(("BTC + ETH",frame) for frame in a.FRAMES),
        "expansion":tuple((asset,"Daily") for asset in p.r.ASSETS)}
SOURCE_NAMES={**i.LABEL,"expansion":z.LABEL["expansion"]}
COVERAGE={
    "RECEIPT":("Retained receipt","#167d8d"),
    "TAPE":("Committed input chain","#2563eb"),
    "SAMPLE":("Older sampled mark only","#d6a65f"),
    "NOT_EXPOSED":("Not individually exposed","#94a3b8"),
}
BASIS={"GENESIS":"Registered · awaiting observations","FULL_RECEIPTS":"Complete retained receipt chain",
       "BOUNDED_RECEIPTS":"Bounded recent receipt chain","FULL_TAPE":"Full committed input chain"}
SCOPE_COUNTS={"arena":(18,2),"family":(12,6),"expansion":(6,2)}


def _stamp(d):
    return d.isoformat().replace("+00:00","Z")


def _record(rev,observation,kind,eligible=None,commit=None,head=None,previous=None,input_digest=None,state_digest=None):
    if type(rev) is not int or rev<1 or kind not in ("RECEIPT","TAPE","SAMPLE"):
        raise ValueError("Invalid provenance record")
    if kind=="SAMPLE":
        if any(x is not None for x in (eligible,commit,head,previous,input_digest,state_digest)):
            raise ValueError("Sample is not a receipt")
        lag=None
    else:
        if not all(isinstance(h,str) and f.HEX.fullmatch(h) for h in (head,previous)):
            raise ValueError("Invalid stored chain identity")
        lag=(a.parse_stamp(commit)-a.parse_stamp(eligible)).total_seconds()
        if lag<0:
            raise ValueError("Stored commit precedes observation eligibility")
        for h in (input_digest,state_digest):
            if h is not None and (not isinstance(h,str) or not f.HEX.fullmatch(h)):
                raise ValueError("Invalid evidence digest")
        lag=round(lag/60,6)
    return dict(revision=rev,observation=observation,kind=kind,eligible_at=eligible,committed_at=commit,
                minutes_after_eligibility=lag,head=head,previous_head=previous,input_digest=input_digest,
                state_digest=state_digest)


def _legacy(raw,cohort,q,group):
    n=q["revision"];asset=q["asset"];frame=q["frame"];step,lag=a.FRAMES[frame]
    if (group["revision"]!=n or f.stamp(group["first_open"])!=q["first_open"] or
        q["latest_close"]!=(f.stamp(group["first_open"]+n*step) if n else None) or
        group["updated_at"]!=q["last_commit"] or
        len(group["states"])!=sum(SCOPE_COUNTS[cohort])):
        raise ValueError("Legacy provenance cursor differs")
    expected=a.digest([cohort,asset,frame,q["first_open"],n,group["head"]])
    if expected!=q["checkpoint_identity"]:raise ValueError("Legacy checkpoint identity differs")
    matched=lambda x:x["frame"]==frame and (cohort=="family" or x["asset"]==asset)
    receipts=sorted((x for x in raw["recent"] if matched(x)),key=lambda x:x["revision"])
    if [x["revision"] for x in receipts]!=list(range(n-min(n,f.RECENT_LIMIT)+1,n+1)):
        raise ValueError("Retained receipt revisions differ")
    # Every receipt and overlap already passed the source validator via Step204.
    # Recheck exposed head links and endpoint against the exact scope cursor.
    rows=[]
    for rec in receipts:
        b=rec["payload"];end=rec["bar_open"]+step
        inputs=b["input_digest"] if cohort=="arena" else None
        rows.append(_record(rec["revision"],f.stamp(end),"RECEIPT",
                            f.stamp(end+lag),rec["committed_at"],rec["receipt_id"],b["previous_head"],
                            inputs,b["state_digest"]))
        if cohort=="family":rows[-1]["paired_input_digests"]=dict(b["input_digests"])
    if rows and (rows[-1]["head"]!=group["head"] or rows[-1]["state_digest"]!=a.digest(group["states"]) or
                 any(x["head"]!=y["previous_head"] for x,y in zip(rows,rows[1:])) or
                 (rows[0]["revision"]==1 and rows[0]["previous_head"]!=f.ZERO_HEAD)):
        raise ValueError("Legacy chain endpoint differs")
    before=rows[0]["revision"] if rows else 1
    samples=[]
    if cohort=="family":
        samples=[_record(x["revision"],f.stamp(x["bar_open"]+step),"SAMPLE")
                 for x in raw["curve"] if matched(x) and x["revision"]<before]
        samples.sort(key=lambda x:x["revision"])
    if cohort=="arena":
        reg=raw["genesis"]["registry"]
        plan_id=reg["plan_digest"];source=None
    else:
        reg=raw["registry"]
        plan_id=reg["plan_id"];source=reg["source_digest"]
    return rows,samples,dict(plan_id=plan_id,registered_at=reg["created_at"],
        registered_source_digest=source,head=group["head"],seed_digest=None,
        warmup_inputs=None,frozen_calendar_observations=None,hold=None,
        state_digest=a.digest(group["states"]) if n else None)


def _expansion(raw,reg,q,group):
    n=q["revision"];asset=q["asset"]
    if (len(group["bars"])!=n or q["last_commit"]!=group["last_commit"] or
        bool(q["quality_hold"])!=bool(group["hold"])):
        raise ValueError("Expansion provenance cursor differs")
    checkpoint=a.digest(["expansion",asset,"Daily",p.PLAN_ID,reg["source_evaluation_digest"],
                         reg["not_before"],n,group["head"],group["hold"]])
    if q["checkpoint_identity"]!=checkpoint:raise ValueError("Expansion checkpoint identity differs")
    checkpoints=[b for b in raw["checkpoints"] if b["asset"]==asset]
    if [x["revision"] for x in checkpoints]!=list(range(1,n+1)):
        raise ValueError("Committed tape revisions differ")
    rows=[]
    for b in checkpoints:
        eligible=z._eligible(asset,p.day(b["day"]))
        rows.append(_record(b["revision"],b["day"],"TAPE",_stamp(eligible),b["committed_at"],
                            b["head"],b["prev_head"],p.hashtext(b["bar_text"])))
    if rows and (rows[-1]["head"]!=group["head"] or rows[0]["previous_head"]!=group["seed_digest"] or
                 rows[-1]["observation"]!=q["last_observation"] or
                 any(x["head"]!=y["previous_head"] for x,y in zip(rows,rows[1:]))):
        raise ValueError("Expansion chain endpoint differs")
    return rows,[],dict(plan_id=p.PLAN_ID,registered_at=reg["registered_at"],
        registered_source_digest=reg["source_evaluation_digest"],head=group["head"],seed_digest=group["seed_digest"],
        warmup_inputs=len(group["seed"]["warmup"]) if group.get("seed") else None,
        frozen_calendar_observations=len(group["obs_days"]) if group.get("obs_days") else None,
        hold=dict(group["hold"]) if group["hold"] else None,state_digest=None)


def _scope(cohort,q,details):
    chain,samples,meta=details
    n=q["revision"];counts={k:0 for k in COVERAGE}
    records=sorted(chain+samples,key=lambda x:x["revision"])
    revs=[r["revision"] for r in records]
    if len(revs)!=len(set(revs)) or any(not 1<=rev<=n for rev in revs):
        raise ValueError("Observation provenance partitions overlap")
    for r in records:counts[r["kind"]]+=1
    counts["NOT_EXPOSED"]=n-len(records)
    if sum(counts.values())!=n or counts["NOT_EXPOSED"]<0:
        raise ValueError("Observation provenance counts differ")
    basis=("GENESIS" if not n else "FULL_TAPE" if cohort=="expansion" else
           "FULL_RECEIPTS" if len(chain)==n else "BOUNDED_RECEIPTS")
    if n and not chain:raise ValueError("Committed cursor has no exposed chain")
    if basis=="FULL_TAPE" and len(chain)!=n:raise ValueError("Expansion full tape not exposed")
    lags=[x["minutes_after_eligibility"] for x in chain]
    # Commit timestamps are storage metadata. They are not proof of when the
    # scheduler fired or when historical decisions were actually made.
    timing=None if not lags else dict(count=len(lags),minimum=min(lags),median=round(median(lags),6),
        maximum=max(lags),latest=lags[-1],commit_order_regressions=sum(a.parse_stamp(b["committed_at"])<a.parse_stamp(c["committed_at"])
                      for c,b in zip(chain,chain[1:])))
    return {**{k:q[k] for k in ("asset","frame","revision","health","due","first_open","latest_close",
            "last_observation","last_commit","checkpoint_identity")},**meta,"cohort":cohort,
            "experimental_lanes":SCOPE_COUNTS[cohort][0],"control_lanes":SCOPE_COUNTS[cohort][1],
            "basis":basis,"counts":counts,"chain_count":len(chain),"sample_count":len(samples),
            "chain_first_revision":chain[0]["revision"] if chain else None,
            "chain_last_revision":chain[-1]["revision"] if chain else None,
            "earliest_observation":records[0]["observation"] if records else None,
            "latest_observation":records[-1]["observation"] if records else None,
            "chain_first_previous_head":chain[0]["previous_head"] if chain else None,
            "timing":timing,"records":records}


def report(snapshot,ref,*,now=None):
    e=ev.report(snapshot,ref,now=now)
    if (e["version"]!=ev.VERSION or e["policy_id"]!=ev.POLICY_ID or e["execution"]!="DISABLED" or
        any(e[k]!=0 for k in ("paper_qualified","broker_orders","database_writes","market_history_gets","llm_calls"))):
        raise ValueError("Provenance research authority differs")
    if set(e["cohorts"])!=set(NAMES) or set(e["sources"])!=set(SOURCE_NAMES):
        raise ValueError("Provenance source roster differs")
    cohorts={}
    for cohort,c in e["cohorts"].items():
        expected=SCOPES[cohort]
        row=dict(state=c["state"],planned_scopes=len(expected),scopes=[],planned_lanes=c["planned"],verified_lanes=0)
        cohorts[cohort]=row
        if c["state"]!="VERIFIED":continue
        if {(q["asset"],q["frame"]) for q in c["scopes"]}!=set(expected) or len(c["scopes"])!=len(expected):
            raise ValueError("Provenance scope roster differs")
        if cohort=="expansion":
            raw=snapshot["expansion"]["raw"]
            reg,groups=p.validate_snapshot(raw,ref)
            if reg is None:raise ValueError("Expansion provenance registration missing")
        else:
            raw=snapshot["legacy"]["sources"][cohort]["raw"]
            groups=f.groups_from(raw) if cohort=="arena" else v.groups(raw)
        for q in sorted(c["scopes"],key=lambda q:(q["asset"],q["frame"])):
            group=groups[q["asset"]] if cohort=="expansion" else groups[(q["asset"],q["frame"])] if cohort=="arena" else groups[q["frame"]]
            details=_expansion(raw,reg,q,group) if cohort=="expansion" else _legacy(raw,cohort,q,group)
            row["scopes"].append(_scope(cohort,q,details))
        row["verified_lanes"]=sum(q["experimental_lanes"] for q in row["scopes"])
        if row["verified_lanes"]!=len(c["lanes"]) or row["verified_lanes"]!=row["planned_lanes"]:
            raise ValueError("Provenance experimental roster differs")
    scopes=[q for c in cohorts.values() for q in c["scopes"]]
    if sum(c["verified_lanes"] for c in cohorts.values())!=e["known_lanes"]:
        raise ValueError("Provenance verified experimental totals differ")
    counts=Counter(q["basis"] for q in scopes)
    total={k:sum(q["counts"][k] for q in scopes) for k in COVERAGE}
    if sum(total.values())!=sum(q["revision"] for q in scopes):
        raise ValueError("Provenance aggregate partition differs")
    out={k:e[k] for k in ("policy_id","evidence_id","as_of","read_finished","status","source_link","verified_sources",
                         "planned_sources","known_lanes","planned_lanes","execution","paper_qualified",
                         "broker_orders","database_writes","market_history_gets","llm_calls","authority")}
    out.update(version=VERSION,read_started=snapshot["started"],cohorts=cohorts,
        sources={k:{"state":s["state"],"read_at":s["read_at"]} for k,s in e["sources"].items()},
        planned_scopes=sum(len(s) for s in SCOPES.values()),verified_scopes=len(scopes),
        observed_scopes=sum(q["revision"]>0 for q in scopes),
        observed_full_chain_scopes=counts["FULL_RECEIPTS"]+counts["FULL_TAPE"],
        bounded_receipt_scopes=counts["BOUNDED_RECEIPTS"],genesis_scopes=counts["GENESIS"],
        controls_verified=sum(q["control_lanes"] for q in scopes),coverage=total,
        known_committed_observations=sum(q["revision"] for q in scopes))
    return out
