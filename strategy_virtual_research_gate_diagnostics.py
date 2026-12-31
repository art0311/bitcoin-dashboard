"""Step220: descriptive cohort-wide existing-gate diagnostics.

Consume one account-bound Step204 report. Retain each exact recorded gate,
stage, and readiness outcome. Separately label whether modeled economic
outcomes are current, archived, unobserved, or withheld. Group identical
requirement-status patterns, not strategies by merit; no score, ranking,
selection, new gate, lifecycle transition, persistence or execution.
"""
from __future__ import annotations

from collections import Counter
import strategy_virtual_research_cost_evidence as ce

tr,ev,z,a,f,v,p,rob=ce.tr,ce.ev,ce.z,ce.a,ce.f,ce.v,ce.p,ce.rob
VERSION="STEP220_GATE_DIAGNOSTICS_V1"
NAMES=ev.NAMES
GATES=ev.GATES
GATE_STATES=ev.GATE_STATES
STAGES=ev.STAGES
STATES=ce.STATES
# Economic evidence is interpreted only at its declared basis. Operational
# and accumulation gates retain their authoritative outcomes.
ECONOMIC=frozenset(("net","cash","passive","baseline","gross","drawdown"))
SHORT={"duration":"Duration","trades":"Closed trades","fresh":"Capture freshness",
       "volume":"Volume quality","quality":"Data quality","gross":"Gross return","net":"Net return",
       "cash":"Above cash","passive":"Above buy & hold","baseline":"Above baseline","drawdown":"Drawdown"}
DISPLAY={
    "PASS":("Met","#0f9476"),
    "NOT_MET":("Not met","#c2414a"),
    "UNOBSERVED":("Unobserved","#cbd5e1"),
    "ARCHIVAL_PASS":("Archived · met","#7aafd0"),
    "ARCHIVAL_NOT_MET":("Archived · not met","#ddad72"),
    "WITHHELD":("Withheld / unavailable","#8b6491"),
}
HORIZON_LABELS={"NOT_APPLICABLE":"Not applicable","PENDING":"Final family horizon pending","COMPLETE":"Final family horizon complete"}


def _gate(key,outcome,n,state):
    if key not in SHORT or outcome not in GATE_STATES or state not in STATES:
        raise ValueError("Unexpected gate or evidence state")
    if key not in ECONOMIC or outcome=="UNOBSERVED":
        return outcome
    if not n:raise ValueError("Unobserved economic gate has an outcome")
    if state=="CURRENT":return outcome
    if state=="CAPTURE":return "ARCHIVAL_"+outcome
    return "WITHHELD"


def _summarize(cohort, rows):
    gates=GATES[cohort]
    n=len(rows)
    if len({r["lane_id"] for r in rows})!=n:raise ValueError("Duplicate diagnostic lane")
    raw={};display={}
    for key in gates:
        raw[key]={k:0 for k in GATE_STATES}
        display[key]={k:0 for k in DISPLAY}
        for r in rows:
            raw[key][r["gates"][key]]+=1
            display[key][r["display_gates"][key]]+=1
        if sum(raw[key].values())!=n or sum(display[key].values())!=n:
            raise ValueError("Gate coverage differs")
    stage_counts=Counter(r["stage"] for r in rows)
    patterns={}
    for r in rows:
        # Group by all exact recorded outcomes AND present display basis,
        # and the existing family final-horizon prerequisite. Preserve
        # deterministic roster order, never sort by number of failures.
        sig=(tuple(r["gates"][k] for k in gates),tuple(r["display_gates"][k] for k in gates),r["family_horizon"])
        patterns.setdefault(sig,[]).append(r)
    groups=[]
    for j,(sig,members) in enumerate(patterns.items(),1):
        exact,shown,horizon=sig
        groups.append({"pattern":f"P{j:02d}","lanes":len(members),"lane_ids":[r["lane_id"] for r in members],
                       "recorded":dict(zip(gates,exact)),"display":dict(zip(gates,shown)),
                       "family_horizon":horizon})
    counts={"observed":sum(r["revision"]>0 for r in rows),
            "current":sum(r["evidence_state"]=="CURRENT" for r in rows),
            "evidence_ready":sum(r["evidence_ready"] for r in rows),
            "screen_met":sum(r["screen_met"] for r in rows),
            "review_ready":sum(r["review_ready"] for r in rows),
            "interim_met":sum(r["stage"]=="INTERIM_SCREEN_MET" for r in rows),
            "risk_flagged":sum(r["risk_flag"] for r in rows),
            "duration_met":raw["duration"]["PASS"],"trades_met":raw["trades"]["PASS"],
            "capture_pending":sum(r["due"] is not None and r["due"]>0 for r in rows),
            "unknown_due":sum(r["due"] is None for r in rows),
            "held":sum(r["persisted_quality_hold"] for r in rows)}
    if sum(stage_counts.values())!=n or sum(g["lanes"] for g in groups)!=n:
        raise ValueError("Diagnostic partition differs")
    return {"lanes":n,"counts":counts,"stages":{k:stage_counts[k] for k in STAGES},
            "recorded_gate_counts":raw,"display_gate_counts":display,"patterns":groups}


def _cohort(cohort,c,covered):
    roster=rob.roster(cohort)
    n=len(roster)
    if c["planned"]!=n or c["state"]!=covered["source_state"]:
        raise ValueError("Diagnostic cohort roster differs")
    out={"state":c["state"],"planned":n,"verified":0,"rows":[],"scopes":[],"summary":None}
    if c["state"]!="VERIFIED":
        if c["lanes"] or c["scopes"] or c["counts"] is not None or c["gate_counts"] is not None:
            raise ValueError("Unverified cohort has apparent evidence")
        return out
    lookup={r["lane_id"]:r for r in c["lanes"]}
    if set(lookup)!=set(roster) or len(c["lanes"])!=n:
        raise ValueError("Diagnostic experimental roster differs")
    scope_map={(q["asset"],q["frame"]):q for q in c["scopes"]}
    scope_for=lambda spec:("BTC + ETH" if cohort=="family" else spec[0],spec[1])
    if set(scope_map)!={scope_for(s) for s in roster.values()} or len(scope_map)!=len(c["scopes"]):
        raise ValueError("Diagnostic scope roster differs")
    rows=[]
    for j,(lane,spec) in enumerate(sorted(roster.items(),key=lambda kv:kv[1]),1):
        x=lookup[lane];q=scope_map[scope_for(spec)]
        preview=ce._row(cohort,x,q) # same current/archival distinction as Step214-219
        g=x["gates"];rev=q["revision"]
        if ((x["asset"],x["frame"],x["strategy"],x["policy"])!=spec or
                x["checkpoint_identity"]!=q["checkpoint_identity"] or x["stage"] not in STAGES or
                tuple(x["failed_checks"])!=tuple(k for k in g if g[k]=="NOT_MET") or
                tuple(x["unobserved_checks"])!=tuple(k for k in g if g[k]=="UNOBSERVED") or
                set(g)!=set(GATES[cohort]) or x["paper_qualified"] is not False or
                any(type(x[k]) is not bool for k in ("risk_flag","screen_met","review_ready","evidence_ready"))):
            raise ValueError("Diagnostic lane linkage differs")
        family_horizon=("COMPLETE" if q["horizon_complete"] else "PENDING") if cohort=="family" else "NOT_APPLICABLE"
        required_trades=5 if cohort=="expansion" else ev.legacy.MIN_TRADES[cohort]
        if (x["trades_remaining"]!=max(0,required_trades-x["closed_trades"]) or
                q["duration_bars_remaining"]!=max(0,q["duration_bars_required"]-rev) or
                x["duration_bars_remaining"]!=q["duration_bars_remaining"] or
                x["review_ready"] and (not x["screen_met"] or not x["evidence_ready"] or family_horizon=="PENDING")):
            raise ValueError("Existing evidence requirements differ")
        display={k:_gate(k,g[k],rev,preview["state"]) for k in GATES[cohort]}
        rows.append({**{k:x[k] for k in ("lane_id","asset","frame","strategy","policy","stage","screen_status","risk_flag",
                                        "risk_reasons","screen_met","review_ready","evidence_ready","closed_trades",
                                        "trades_remaining","due","checkpoint_identity","metrics_basis")},
                     "code":f"L{j:02d}","scope_asset":q["asset"],"revision":rev,"evidence_state":preview["state"],
                     "persisted_quality_hold":bool(q["quality_hold"]),"quality_withheld":preview["quality_withheld"],
                     "duration_bars_required":q["duration_bars_required"],"duration_bars_remaining":q["duration_bars_remaining"],
                     "family_horizon":family_horizon,"horizon_bars_remaining":q["horizon_bars_remaining"],
                     "gates":dict(g),"display_gates":display})
    summary=_summarize(cohort,rows)
    if (summary["lanes"]!=n or summary["counts"]["current"]!=covered["CURRENT"] or
            any(summary["counts"][k]!=c["counts"][k] for k in summary["counts"] if k!="current") or
            any(summary["stages"][k]!=c["stages"].get(k,0) for k in STAGES) or
            any(summary["recorded_gate_counts"][g][k]!=c["gate_counts"][g].get(k,0) for g in GATES[cohort] for k in GATE_STATES)):
        raise ValueError("Diagnostic totals disagree with Step204")
    scope_details=[]
    for key,q in sorted(scope_map.items()):
        sub=[r for r in rows if (r["scope_asset"],r["frame"])==key]
        if not sub:raise ValueError("Scope has no experimental roster")
        scope_details.append({**{k:q[k] for k in ("asset","frame","revision","observed_units","observation_unit",
                        "duration_units_required","duration_bars_required","duration_bars_remaining","minimum_duration_eligible_utc",
                        "horizon_bars","horizon_bars_remaining","horizon_eligible_utc","horizon_complete","due","health",
                        "last_commit","last_observation","latest_close","checkpoint_identity")},
                       "persisted_quality_hold":bool(q["quality_hold"]),"affected_lanes":len(sub),
                       "summary":_summarize(cohort,sub),"lane_ids":[r["lane_id"] for r in sub]})
    if sum(q["affected_lanes"] for q in scope_details)!=n:
        raise ValueError("Scope lane partition differs")
    out.update(verified=n,rows=rows,scopes=scope_details,summary=summary)
    return out


def report(snapshot,ref,*,now=None):
    e=ev.report(snapshot,ref,now=now)
    if (e["version"]!=ev.VERSION or e["policy_id"]!=ev.POLICY_ID or e["execution"]!="DISABLED" or
            any(e[k]!=0 for k in ("paper_qualified","broker_orders","database_writes","market_history_gets","llm_calls"))):
        raise ValueError("Diagnostic research authority differs")
    if set(e["cohorts"])!=set(NAMES):raise ValueError("Unexpected evidence cohorts")
    coverage,_=ce._overview(e)
    by={x["cohort"]:x for x in coverage}
    cohorts={cohort:_cohort(cohort,c,by[cohort]) for cohort,c in e["cohorts"].items()}
    if sum(c["verified"] for c in cohorts.values())!=e["known_lanes"] or sum(c["planned"] for c in cohorts.values())!=e["planned_lanes"]:
        raise ValueError("Global diagnostic coverage differs")
    # Deduplicate scope-level capture findings instead of adding the same
    # pending bars repeatedly for all strategies sharing the capture.
    scopes=[q for c in cohorts.values() for q in c["scopes"]]
    capture={"verified_scopes":len(scopes),"due_scopes":sum(q["due"] is not None and q["due"]>0 for q in scopes),
             "unknown_due_scopes":sum(q["due"] is None for q in scopes),"held_scopes":sum(q["persisted_quality_hold"] for q in scopes),
             "lanes_in_due_scopes":sum(q["affected_lanes"] for q in scopes if q["due"] is not None and q["due"]>0)}
    r={k:e[k] for k in ("policy_id","evidence_id","as_of","read_finished","status","source_link","verified_sources",
                        "planned_sources","known_lanes","planned_lanes","totals","authority","paper_qualified",
                        "execution","broker_orders","database_writes","market_history_gets","llm_calls")}
    r.update(version=VERSION,cohorts=cohorts,coverage=coverage,capture=capture,
             source_states={key:s["state"] for key,s in e["sources"].items()})
    return r
