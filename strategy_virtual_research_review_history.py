"""Step230: research review history, linkage and record-budget inventory.

Reads the authoritative Step205 lifecycle report from the same account-bound
cache. Historical reviews are checkpoint-specific. Older retained-chain gaps,
unavailable cohorts and invalid linkage are not treated as verified reviews.
Register capacity is policy arithmetic, never authority to record or trade.
No requests, records, writes, repairs, ranks or new evidence rules.
"""
from __future__ import annotations

from collections import Counter, defaultdict
import strategy_virtual_research_lifecycle_multi_asset as life
import strategy_virtual_research_robustness as rob

ev,z,i,a=life.z,life.u,life.i,life.a
VERSION="STEP230_RESEARCH_REVIEW_HISTORY_V1"
NAMES=ev.NAMES
LINKS={
    "CURRENT":("Current checkpoint linked","#0f9476"),
    "RECENT_VERIFIED":("Historical retained receipt linked","#2563eb"),
    "OLDER_THAN_RETAINED_CHAIN":("Older than exposed receipt chain","#d97706"),
    "SNAPSHOT_BEHIND":("Review newer than read checkpoint","#b45369"),
    "MISMATCH":("Recorded linkage mismatch","#c2414a"),
    "COHORT_UNAVAILABLE":("Research cohort unavailable","#64748b"),
}
LINKED=frozenset(("CURRENT","RECENT_VERIFIED"))
WITHHELD=frozenset(("SNAPSHOT_BEHIND","MISMATCH","COHORT_UNAVAILABLE"))
REGISTER_STATES=("VERIFIED","NOT_INITIALIZED","UNAVAILABLE")
DECISIONS=life.DECISIONS
REASONS=life.REASONS
REGISTERS={"legacy":("arena","family"),"expansion":("expansion",)}


def _reg(cohort):
    return "expansion" if cohort=="expansion" else "legacy"


def _record(row,roster,lane):
    cohort=row["cohort"];key=row["lane_id"]
    spec=roster[key]
    asset,frame,strategy,policy=spec
    if ((row["asset"],row["frame"])!=(asset,frame) or row["link"] not in LINKS or
        type(row["slot"]) is not int or not 1<=row["slot"]<=life.MAX_PER_LANE[cohort] or
        row["decision"] not in DECISIONS or row["reason"] not in REASONS or row["authority"]!=life.AUTHORITY or
        row["policy_id"]!=(life.POLICY_ID if cohort=="expansion" else life.old.POLICY_ID) or
        type(row["revision"]) is not int or row["revision"]<=0):
        raise ValueError("Review history record differs")
    link=row["link"];rev=row["revision"];current=lane["revision"] if lane else None
    if (lane is None)!=(link=="COHORT_UNAVAILABLE"):
        raise ValueError("Review cohort linkage differs")
    if lane is not None:
        if tuple(lane[k] for k in ("asset","frame","strategy","policy"))!=spec:
            raise ValueError("Current review lane configuration differs")
        if (link=="CURRENT" and current!=rev or link in ("RECENT_VERIFIED","OLDER_THAN_RETAINED_CHAIN") and current<=rev or
            link=="SNAPSHOT_BEHIND" and current>=rev):
            raise ValueError("Review revision linkage differs")
        # The existing evaluator owns registration/seed validation; this
        # check only corroborates the current endpoint it already verified.
        if link=="CURRENT" and row["head"]!=lane["head"]:
            raise ValueError("Current review head differs")
    if cohort=="expansion":
        if link in ("RECENT_VERIFIED","OLDER_THAN_RETAINED_CHAIN"):
            raise ValueError("Expansion has one final review and a full tape")
        basis="Expansion final tape and exact replay" if link=="CURRENT" else "Expansion final stored record"
        boundary=dict(not_before=row["not_before"],first_observation_date=row["first_day"],last_observation_date=row["last_day"],
                      seed_digest=row["seed_digest"],source_evaluation_digest=row["source_evaluation_digest"])
    else:
        step,_=a.FRAMES[frame]
        boundary=dict(first_open_utc=life.f.stamp(row["first_open"]),reviewed_observation_close_utc=life.f.stamp(row["first_open"]+rev*step))
        basis=("Legacy current head" if link=="CURRENT" else "Legacy retained receipt" if link=="RECENT_VERIFIED" else
               "Legacy stored review outside exposed receipt window" if link=="OLDER_THAN_RETAINED_CHAIN" else "Legacy stored record")
    timestamp=a.parse_stamp(row["recorded_at"])
    # Copy only validated journal fields. No account ref, connection or raw
    # source snapshot is exported. Metrics retain stored units/precision.
    return dict(cohort=cohort,lane_id=key,asset=asset,frame=frame,strategy=strategy,policy=policy,register=_reg(cohort),
                slot=row["slot"],reviewed_revision=rev,current_revision=current,
                revision_difference=current-rev if lane is not None and link not in ("MISMATCH","COHORT_UNAVAILABLE") else None,
                link=link,linked=link in LINKED,basis=basis,
                decision=row["decision"],reason=row["reason"],recorded_at=row["recorded_at"],recorded_utc_day=timestamp.date().isoformat(),
                record_evidence_id=row["evidence_id"],record_policy_id=row["policy_id"],reviewed_head=row["head"],
                boundary=boundary,metrics=dict(row["metrics"]),authority=row["authority"],
                current_review_ready=lane["review_ready"] if lane else None,
                current_lifecycle_state=lane["state"] if lane else None)


def _summary(records,rows,register_known):
    capacity=sum(x["record_limit"] for x in rows)
    n=len(records)
    groups=Counter(x["link"] for x in records)
    decisions=Counter(x["decision"] for x in records)
    reasons=Counter(x["reason"] for x in records)
    if (n>capacity or sum(groups.values())!=n or sum(decisions.values())!=n or sum(reasons.values())!=n or
        register_known and sum(x["stored_records"] for x in rows)!=n or not register_known and n):
        raise ValueError("Review register coverage differs")
    return dict(planned_lanes=len(rows),verified_lanes=sum(x["checkpoint_verified"] for x in rows),
                policy_capacity=capacity,stored_records=n if register_known else None,
                slots_remaining=capacity-n if register_known else None,
                documented_lanes=sum(x["stored_records"]>0 for x in rows) if register_known else None,
                lanes_at_record_limit=sum(x["stored_records"]==x["record_limit"] for x in rows) if register_known else None,
                linked_records=sum(groups[k] for k in LINKED) if register_known else None,
                outside_exposed_chain=groups["OLDER_THAN_RETAINED_CHAIN"] if register_known else None,
                withheld_records=sum(groups[k] for k in WITHHELD) if register_known else None,
                links={k:groups[k] if register_known else None for k in LINKS},
                decisions={k:decisions[k] if register_known else None for k in DECISIONS},
                reasons={k:reasons[k] if register_known else None for k in REASONS})


def report(saved,ref,*,now=None):
    r=life.report(saved,ref,now=now)
    if (r["version"]!=life.VERSION or r["policy_id"]!=life.POLICY_ID or
        r["authority"]!=life.AUTHORITY or r["execution"]!="DISABLED" or r["paper_qualified"]!=0 or r["broker_orders"]!=0 or
        r["max_per_lane"]!=life.MAX_PER_LANE or r["max_records"]!=life.MAX_RECORDS or
        set(r["ledger_states"])!=set(REGISTERS) or any(s not in REGISTER_STATES for s in r["ledger_states"].values())):
        raise ValueError("Research review history authority differs")
    roster={k:rob.roster(k) for k in NAMES}
    key=lambda x:(x["cohort"],x["lane_id"])
    live={key(x):x for x in r["lanes"]}
    if len(live)!=r["known_lanes"] or len(live)!=len(r["lanes"]) or not set(live)<={(k,lane) for k,v in roster.items() for lane in v}:
        raise ValueError("Review lane roster differs")
    records=[];hist=defaultdict(list);slots=set()
    for row in r["history"]:
        k=key(row)
        if k[0] not in roster or k[1] not in roster[k[0]] or r["ledger_states"][_reg(k[0])]!="VERIFIED":
            raise ValueError("History has no verified register or frozen lane")
        sig=(*k,row["slot"])
        if sig in slots:raise ValueError("Duplicate review record")
        slots.add(sig)
        item=_record(row,roster[k[0]],live.get(k));records.append(item);hist[k].append(item)
    records.sort(key=lambda x:(a.parse_stamp(x["recorded_at"]),x["cohort"],x["lane_id"],x["slot"]))
    queue={key(x):x for x in r["queue"]}
    if (len(queue)!=len(r["queue"]) or not set(queue)<=set(live) or
        any(queue[k]!=live[k] for k in queue) or
        (r["actionable_reviews"] is None and queue) or
        (r["actionable_reviews"] is not None and r["actionable_reviews"]!=len(queue))):
        raise ValueError("Existing review queue differs")
    rows=[];cohorts={}
    for cohort,specs in roster.items():
        state=r["ledger_states"][_reg(cohort)];known=state=="VERIFIED";subset=[]
        for lane,spec in sorted(specs.items(),key=lambda kv:kv[1]):
            k=(cohort,lane);asset,frame,strategy,policy=spec
            h=sorted(hist.get(k,[]),key=lambda x:x["slot"])
            limit=life.MAX_PER_LANE[cohort];c=live.get(k)
            if ([x["slot"] for x in h]!=list(range(1,len(h)+1)) or len(h)>limit or
                any(x["reviewed_revision"]>=y["reviewed_revision"] for x,y in zip(h,h[1:])) or
                (not known and h)):
                raise ValueError("Review record slots differ")
            last=h[-1] if h else None
            if c is not None:
                if (tuple(c[k] for k in ("asset","frame","strategy","policy"))!=spec or
                    c["max_per_lane"]!=limit or c["state"] not in life.STATES or
                    known and c["record_count"]!=len(h) or
                    (not known and c["record_count"] not in (None,0)) or
                    any(c.get(ck)!=(last[rk] if last else None)
                        for ck,rk in (("latest_revision","reviewed_revision"),("latest_link","link"),
                                      ("latest_decision","decision"),("latest_recorded_at","recorded_at")))):
                    raise ValueError("Current lifecycle history differs")
            if k in queue and (not known or c is None or not c["review_ready"] or len(h)>=limit):
                raise ValueError("Authoritative review candidate differs")
            row=dict(cohort=cohort,lane_id=lane,asset=asset,frame=frame,strategy=strategy,policy=policy,
                     register=_reg(cohort),register_state=state,checkpoint_verified=c is not None,
                     current_revision=c["revision"] if c else None,current_review_ready=c["review_ready"] if c else None,
                     current_lifecycle_state=c["state"] if c else None,record_limit=limit,
                     stored_records=len(h) if known else None,slots_remaining=limit-len(h) if known else None,
                     latest_reviewed_revision=last["reviewed_revision"] if last else None,
                     latest_link=last["link"] if last else None,latest_decision=last["decision"] if last else None,
                     latest_recorded_at=last["recorded_at"] if last else None,
                     review_to_document=(k in queue) if r["actionable_reviews"] is not None and c is not None else None)
            subset.append(row);rows.append(row)
        cohorts[cohort]={"register_state":state,**_summary([x for x in records if x["cohort"]==cohort],subset,known)}
    registers={}
    for reg,ks in REGISTERS.items():
        state=r["ledger_states"][reg];known=state=="VERIFIED"
        registers[reg]={"state":state,**_summary([x for x in records if x["cohort"] in ks],[x for x in rows if x["cohort"] in ks],known)}
    complete=all(x["state"]=="VERIFIED" for x in registers.values())
    known_capacity=sum(x["policy_capacity"] for x in registers.values() if x["state"]=="VERIFIED")
    capacity=sum(x["policy_capacity"] for x in registers.values())
    if (capacity!=r["max_records"] or len(rows)!=r["planned_lanes"] or
        sum(x["checkpoint_verified"] for x in rows)!=r["known_lanes"] or
        len(records)!=sum(x["stored_records"] or 0 for x in registers.values()) or
        (r["saved_records"] is not None and r["saved_records"]!=len(records)) or
        (r["documented_lanes"] is not None and r["documented_lanes"]!=len(hist)) or
        (r["saved_records"] is None and complete)):
        raise ValueError("Review history totals differ")
    # A UTC day series contains only observed record days: no invented empty
    # days or review activity when a register is not verified.
    daily=defaultdict(Counter)
    for x in records:daily[x["recorded_utc_day"]][x["cohort"]]+=1
    timeline=[dict(utc_day=d,**{k:daily[d][k] if r["ledger_states"][_reg(k)]=="VERIFIED" else None for k in NAMES})
              for d in sorted(daily)]
    if sum(sum(day[k] or 0 for k in NAMES) for day in timeline)!=len(records):
        raise ValueError("Review history timeline differs")
    return dict(version=VERSION,policy_id=r["policy_id"],legacy_policy_id=life.old.POLICY_ID,current_evidence_id=r["evidence_id"],
                as_of=r["as_of"],read_finished=r["read_finished"],source_status=r["source_status"],
                sources_verified=r["sources_verified"],planned_sources=len(z.SOURCES),known_lanes=r["known_lanes"],planned_lanes=r["planned_lanes"],
                review_ledger=r["review_ledger"],ledger_states=r["ledger_states"],registers=registers,cohorts=cohorts,
                max_records=capacity,known_register_capacity=known_capacity,known_stored_records=len(records),
                stored_records=len(records) if complete else None,slots_remaining=capacity-len(records) if complete else None,
                documented_lanes=len(hist) if complete else None,verified_registers=sum(s=="VERIFIED" for s in r["ledger_states"].values()),
                linked_records=sum(x["linked"] for x in records),outside_exposed_chain=sum(x["link"]=="OLDER_THAN_RETAINED_CHAIN" for x in records),
                withheld_records=sum(x["link"] in WITHHELD for x in records),evidence_review_ready=r["evidence_review_ready"],
                actionable_reviews=r["actionable_reviews"],records=records,lanes=rows,timeline=timeline,
                authority=life.AUTHORITY,execution="DISABLED",paper_qualified=0,broker_orders=0,database_writes=0,
                market_history_gets=0,llm_calls=0)
