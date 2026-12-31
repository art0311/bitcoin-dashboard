"""Step227: compare a pinned, compact, session-local research baseline.

Each current view is revalidated by Step204 and Step221 provenance helpers.
Revision/gate changes require identical registration and a verifiable head
link. Retention gaps, reversed cursors and missing sources withhold deltas.
No raw snapshots in the baseline, external data, writes, rankings or orders.
"""
from __future__ import annotations

from copy import deepcopy
from collections import Counter
from datetime import timedelta
import strategy_virtual_research_provenance as pr

ev,z,i,a,f,v,p=pr.ev,pr.z,pr.i,pr.a,pr.f,pr.v,pr.p
VERSION="STEP227_CHECKPOINT_CHANGE_MONITOR_V1"
NAMES=ev.NAMES
BASELINE_DAYS=7
LINK_STATES={
    "SAME_HEAD":("Same committed head","#64748b"),
    "LINKED_ADVANCE":("Verified chain advance","#0f9476"),
    "SEEDED":("Verified expansion seed registered","#167d8d"),
    "RETENTION_GAP":("Prior head outside exposed chain","#d97706"),
    "REGISTRATION_CHANGED":("Registration differs","#c2414a"),
    "SEED_CHANGED":("Registered seed differs","#c2414a"),
    "CURSOR_REGRESSION":("Revision regressed","#c2414a"),
    "HEAD_MISMATCH":("Stored head linkage differs","#c2414a"),
    "LANE_COUNTER_MISMATCH":("Lane count or identity differs","#c2414a"),
    "BASELINE_UNAVAILABLE":("Baseline scope unavailable","#94a3b8"),
    "CURRENT_UNAVAILABLE":("Current scope unavailable","#94a3b8"),
    "BOTH_UNAVAILABLE":("Both scopes unavailable","#94a3b8"),
}
COMPARABLE=frozenset(("SAME_HEAD","LINKED_ADVANCE","SEEDED"))
LANE_FLAGS=("evidence_ready","screen_met","review_ready","risk_flag")


def _scope(cohort,q,lanes,raw,reg,group):
    details=pr._expansion(raw,reg,q,group) if cohort=="expansion" else pr._legacy(raw,cohort,q,group)
    prov=pr._scope(cohort,q,details)
    # Expansion first_open can become available at seed initialization. The
    # immutable registration boundary, not that initially unknown calendar,
    # identifies the prospective trial. Seed identity is checked separately.
    registration=a.digest([cohort,q["asset"],q["frame"],prov["plan_id"],prov["registered_at"],
        prov["registered_source_digest"],reg["not_before"] if cohort=="expansion" else q["first_open"]])
    chain=[x for x in prov["records"] if x["kind"] in ("RECEIPT","TAPE")]
    ancestry={str(x["revision"]):x["head"] for x in chain}
    if chain:ancestry[str(chain[0]["revision"]-1)]=chain[0]["previous_head"]
    else:ancestry[str(q["revision"])]=prov["head"]
    # The prior predecessor of the first retained receipt is also a valid link.
    if ancestry.get(str(q["revision"]))!=prov["head"]:raise ValueError("Scope ancestry endpoint differs")
    if len(lanes)!=prov["experimental_lanes"] or len({x["lane_id"] for x in lanes})!=len(lanes):
        raise ValueError("Scope lane roster differs")
    rows=[]
    for x in sorted(lanes,key=lambda x:x["lane_id"]):
        if (x["checkpoint_identity"]!=q["checkpoint_identity"] or x["paper_qualified"] is not False or
            set(x["gates"])!=set(ev.GATES[cohort]) or any(k not in ev.GATE_STATES for k in x["gates"].values()) or
            any(type(x[k]) is not bool for k in LANE_FLAGS)):
            raise ValueError("Scope lane evidence differs")
        rows.append({**{k:x[k] for k in ("lane_id","asset","frame","strategy","policy","stage","closed_trades","trades_remaining","duration_bars_remaining",*LANE_FLAGS)},
                     "gates":dict(x["gates"])})
    return dict(cohort=cohort,asset=q["asset"],frame=q["frame"],registration=registration,
                revision=q["revision"],head=prov["head"],seed_digest=prov["seed_digest"],checkpoint_identity=q["checkpoint_identity"],
                health=q["health"],due=q["due"],hold=bool(q["quality_hold"]),last_commit=q["last_commit"],
                basis=prov["basis"],ancestry=ancestry,lanes=rows)


def capture(snapshot,ref,*,now=None):
    e=ev.report(snapshot,ref,now=now)
    if (e["version"]!=ev.VERSION or e["policy_id"]!=ev.POLICY_ID or e["execution"]!="DISABLED" or any(e[k]!=0 for k in
            ("paper_qualified","broker_orders","database_writes","market_history_gets","llm_calls"))):
        raise ValueError("Research checkpoint authority differs")
    if set(e["cohorts"])!=set(pr.SCOPES) or set(e["sources"])!=set(pr.SOURCE_NAMES):
        raise ValueError("Research roster differs")
    cohorts={}
    for k,c in e["cohorts"].items():
        expected=set(pr.SCOPES[k]);out=dict(state=c["state"],planned=c["planned"],scopes=[]);cohorts[k]=out
        if c["state"]!="VERIFIED":
            if c["lanes"] or c["scopes"] or c["counts"] is not None:raise ValueError("Unverified apparent scope evidence")
            continue
        if {(q["asset"],q["frame"]) for q in c["scopes"]}!=expected or len(c["scopes"])!=len(expected):raise ValueError("Scope roster differs")
        reg=None
        if k=="expansion":
            raw=snapshot["expansion"]["raw"];reg,groups=p.validate_snapshot(raw,ref)
            if reg is None:raise ValueError("Expansion registration unavailable")
        else:
            raw=snapshot["legacy"]["sources"][k]["raw"];groups=f.groups_from(raw) if k=="arena" else v.groups(raw)
        assigned=[]
        for q in sorted(c["scopes"],key=lambda q:(q["asset"],q["frame"])):
            group=groups[q["asset"]] if k=="expansion" else groups[(q["asset"],q["frame"])] if k=="arena" else groups[q["frame"]]
            lanes=[x for x in c["lanes"] if x["frame"]==q["frame"] and (k=="family" or x["asset"]==q["asset"])]
            assigned.extend(x["lane_id"] for x in lanes)
            out["scopes"].append(_scope(k,q,lanes,raw,reg,group))
        if len(assigned)!=c["planned"] or len(set(assigned))!=len(assigned) or set(assigned)!={x["lane_id"] for x in c["lanes"]}:
            raise ValueError("Experimental roster differs")
    scopes=[q for c in cohorts.values() for q in c["scopes"]]
    if sum(len(q["lanes"]) for q in scopes)!=e["known_lanes"]:raise ValueError("Verified lane coverage differs")
    return {**{k:e[k] for k in ("policy_id","evidence_id","as_of","read_finished","status","verified_sources","planned_sources",
                "known_lanes","planned_lanes","sources","execution","paper_qualified","broker_orders","database_writes","market_history_gets","llm_calls","authority")},
            "version":VERSION,"read_started":snapshot["started"],"account_guard":a.digest([VERSION,ref]),
            "cohorts":cohorts,"verified_scopes":len(scopes),"planned_scopes":sum(len(x) for x in pr.SCOPES.values())}


def pin(current):
    if current["version"]!=VERSION or current["policy_id"]!=ev.POLICY_ID or current["execution"]!="DISABLED" or not current["verified_scopes"]:
        raise ValueError("No verified research scope to pin")
    # Retain only the compact endpoint + recorded gate states; ancestry needed
    # to prove continuity comes from the later validated view, not the pin.
    baseline=deepcopy(current)
    for c in baseline["cohorts"].values():
        for q in c["scopes"]:q.pop("ancestry")
    baseline["pinned_at"]=baseline["as_of"]
    baseline["baseline_digest"]=a.digest(baseline)
    return baseline


def baseline_valid(b,current):
    try:
        if (b["version"]!=VERSION or b["policy_id"]!=current["policy_id"] or b["account_guard"]!=current["account_guard"] or
            b["execution"]!="DISABLED" or b["pinned_at"]!=b["as_of"] or not b["verified_scopes"] or
            a.digest({k:v for k,v in b.items() if k!="baseline_digest"})!=b["baseline_digest"]):return False
        pin_at=a.parse_stamp(b["pinned_at"]);now=a.parse_stamp(current["as_of"])
        return (pin_at<=now<=pin_at+timedelta(days=BASELINE_DAYS) and
                a.parse_stamp(b["read_finished"])<=a.parse_stamp(current["read_finished"]))
    except Exception:return False


def _link(old,new):
    if old is None:return "BOTH_UNAVAILABLE" if new is None else "BASELINE_UNAVAILABLE"
    if new is None:return "CURRENT_UNAVAILABLE"
    if old["registration"]!=new["registration"]:return "REGISTRATION_CHANGED"
    if new["revision"]<old["revision"]:return "CURSOR_REGRESSION"
    if old["seed_digest"] is not None and old["seed_digest"]!=new["seed_digest"]:return "SEED_CHANGED"
    if new["cohort"]=="expansion" and old["seed_digest"] is None and new["seed_digest"] is not None:
        # A verified unseeded, revision-zero registration can gain a validated
        # seed. Step221 verifies the entire expansion input chain from that seed.
        if old["revision"]!=0 or old["head"]!=p.ZERO or new["ancestry"].get("0")!=new["seed_digest"]:
            return "HEAD_MISMATCH"
        return "SEEDED" if new["revision"]==0 else "LINKED_ADVANCE"
    if old["revision"]==new["revision"]:
        return "SAME_HEAD" if old["head"]==new["head"] else "HEAD_MISMATCH"
    actual=new["ancestry"].get(str(old["revision"]))
    if actual is None:return "RETENTION_GAP"
    return "LINKED_ADVANCE" if actual==old["head"] else "HEAD_MISMATCH"


def _changes(old,new):
    o={x["lane_id"]:x for x in old["lanes"]};n={x["lane_id"]:x for x in new["lanes"]}
    if set(o)!=set(n) or len(o)!=len(old["lanes"]) or len(n)!=len(new["lanes"]):return None
    out=[]
    for key in sorted(o):
        a0,b0=o[key],n[key]
        if (any(a0[k]!=b0[k] for k in ("asset","frame","strategy","policy")) or set(a0["gates"])!=set(b0["gates"]) or
            b0["closed_trades"]<a0["closed_trades"] or b0["duration_bars_remaining"]>a0["duration_bars_remaining"] or
            (old["revision"]==new["revision"] and (a0["closed_trades"]!=b0["closed_trades"] or a0["duration_bars_remaining"]!=b0["duration_bars_remaining"]))):
            return None
        gates=[dict(gate=k,before=a0["gates"][k],after=b0["gates"][k]) for k in ev.GATES[new["cohort"]] if a0["gates"][k]!=b0["gates"][k]]
        flags={k:dict(before=a0[k],after=b0[k]) for k in LANE_FLAGS if a0[k]!=b0[k]}
        out.append(dict(lane_id=key,asset=b0["asset"],frame=b0["frame"],strategy=b0["strategy"],policy=b0["policy"],
                        before_stage=a0["stage"],current_stage=b0["stage"],
                        before_closed_trades=a0["closed_trades"],current_closed_trades=b0["closed_trades"],
                        added_closed_trades=b0["closed_trades"]-a0["closed_trades"],
                        before_duration_remaining=a0["duration_bars_remaining"],current_duration_remaining=b0["duration_bars_remaining"],
                        gates=gates,flags=flags,changed=bool(gates or flags or a0["stage"]!=b0["stage"] or
                            a0["closed_trades"]!=b0["closed_trades"] or a0["duration_bars_remaining"]!=b0["duration_bars_remaining"])))
    return out


def compare(baseline,current):
    if not baseline_valid(baseline,current):raise ValueError("Baseline expired or account/read identity differs")
    previous_finish=a.parse_stamp(baseline["read_finished"]);finish=a.parse_stamp(current["read_finished"])
    same_read=baseline["read_started"]==current["read_started"] and baseline["read_finished"]==current["read_finished"]
    if not same_read and a.parse_stamp(current["read_started"])<previous_finish:raise ValueError("Read windows overlap")
    if same_read:
        def endpoint(r):
            return {(k,q["asset"],q["frame"]):(q["registration"],q["revision"],q["head"],q["checkpoint_identity"])
                    for k,c in r["cohorts"].items() for q in c["scopes"]}
        if endpoint(baseline)!=endpoint(current) or baseline["sources"]!=current["sources"]:
            raise ValueError("Stored endpoints differ at identical read interval")
    rows=[]
    for k,expected in pr.SCOPES.items():
        before={(q["asset"],q["frame"]):q for q in baseline["cohorts"][k]["scopes"]}
        after={(q["asset"],q["frame"]):q for q in current["cohorts"][k]["scopes"]}
        for asset,frame in sorted(expected):
            old=before.get((asset,frame));new=after.get((asset,frame));state=_link(old,new);changes=[]
            if state in COMPARABLE:
                changes=_changes(old,new)
                if changes is None:state="LANE_COUNTER_MISMATCH";changes=[]
            comparable=state in COMPARABLE
            def small(q):
                return {k:q[k] for k in ("revision","health","due","hold","basis","last_commit","checkpoint_identity")} if q else None
            delta=new["revision"]-old["revision"] if comparable else None
            due_change=new["due"]-old["due"] if comparable and new["due"] is not None and old["due"] is not None else None
            context_changed=(any(old[k]!=new[k] for k in ("health","due","hold","checkpoint_identity")) if comparable else None)
            rows.append(dict(cohort=k,asset=asset,frame=frame,state=state,before=small(old),current=small(new),
                added_observations=delta,due_change=due_change,context_changed=context_changed,
                compared_lanes=len(changes),changed_lanes=sum(x["changed"] for x in changes) if comparable else None,
                changed_gates=sum(len(x["gates"]) for x in changes) if comparable else None,
                newly_review_ready=sum(x["flags"].get("review_ready",{}).get("after") is True for x in changes) if comparable else None,
                no_longer_review_ready=sum(x["flags"].get("review_ready",{}).get("after") is False for x in changes) if comparable else None,
                lane_changes=changes))
    comparable=[q for q in rows if q["state"] in COMPARABLE]
    counts=Counter(q["state"] for q in rows)
    if len(rows)!=current["planned_scopes"]:raise ValueError("Scope comparison coverage differs")
    return dict(version=VERSION,policy_id=current["policy_id"],baseline_evidence_id=baseline["evidence_id"],current_evidence_id=current["evidence_id"],
                baseline_pinned_at=baseline["pinned_at"],baseline_read_finished=baseline["read_finished"],
                current_read_finished=current["read_finished"],current_as_of=current["as_of"],same_read=same_read,
                baseline_verified_scopes=baseline["verified_scopes"],current_verified_scopes=current["verified_scopes"],
                baseline_verified_lanes=baseline["known_lanes"],current_verified_lanes=current["known_lanes"],
                source_changes=[{"source":k,"before":baseline["sources"][k]["state"],"current":current["sources"][k]["state"]} for k in pr.SOURCE_NAMES],
                scopes=rows,planned_scopes=len(rows),comparable_scopes=len(comparable),link_counts={k:counts[k] for k in LINK_STATES},
                advanced_scopes=sum(q["added_observations"]>0 for q in comparable),
                added_observations=sum(q["added_observations"] for q in comparable) if comparable else None,
                compared_lanes=sum(q["compared_lanes"] for q in comparable),changed_lanes=sum(q["changed_lanes"] for q in comparable) if comparable else None,
                changed_gates=sum(q["changed_gates"] for q in comparable) if comparable else None,
                newly_review_ready=sum(q["newly_review_ready"] for q in comparable) if comparable else None,
                no_longer_review_ready=sum(q["no_longer_review_ready"] for q in comparable) if comparable else None,
                execution="DISABLED",paper_qualified=0,broker_orders=0,database_writes=0,market_history_gets=0,llm_calls=0)
