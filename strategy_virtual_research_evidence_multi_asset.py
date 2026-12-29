"""Step204: unified exact research evidence and human review triage.

Preserve Step195 gates/identities for both legacy cohorts. Expansion reuses
Step201's exact Decimal stress gates and the Step200 immutable calendar/ledger.
No new research rules, historical downloads, writes, paper qualification,
broker orders, or promotion. Review documentation is handled separately by Step205.
"""
from __future__ import annotations

import argparse
from collections import Counter
import json
import os

import strategy_virtual_research_evidence as legacy
import strategy_virtual_research_intelligence_multi_asset as z
from strategy_virtual_arena_evaluation import PaperIdentity

i = z.i
p = z.p
VERSION = "STEP204_UNIFIED_RESEARCH_EVIDENCE_V1"
ENABLE_FLAG = legacy.ENABLE_FLAG
NAMES = {**legacy.NAMES, "expansion": "Multi-asset expansion"}
GATES = {**legacy.GATES, "expansion": {
    "duration": "180 completed daily observations",
    "trades": "5 closed modeled trades",
    "net": "Positive modeled stress net return",
    "cash": "Strictly above matched stress cash",
    "passive": "Strictly above matched stress buy and hold",
    "drawdown": "Maximum completed-mark stress drawdown ≤25%",
    "quality": "No unresolved persisted data-quality hold",
    "fresh": "Verified observation calendar / no due bars",
}}
EXPANSION_FAILURES = {
    "180 observations": "duration", "5 closed trades": "trades", "positive stress net": "net",
    "above cash": "cash", "above buy & hold": "passive", "stress drawdown": "drawdown",
    "quality hold": "quality", "freshness": "fresh", "calendar": "fresh",
}
GATE_STATES = legacy.GATE_STATES
LABELS = legacy.LABELS
STAGES = {**legacy.STAGES, "ACCUMULATING_DURATION": "Collecting required observations",
          "CALENDAR_UNVERIFIED": "Calendar / first capture unknown", "QUALITY_HOLD": "Quality hold"}
COMMON = ("observed", "duration_met", "trades_met", "evidence_ready", "screen_met",
          "interim_met", "review_ready", "risk_flagged", "capture_pending", "unknown_due", "held")
POLICY = {
    "version": VERSION, "legacy_evidence_policy": legacy.POLICY_ID,
    "expansion_plan": p.PLAN_ID, "expansion_registry_plan": p.r.PLAN_ID,
    "expansion_gate_labels": GATES["expansion"], "expansion_gate_mapping": EXPANSION_FAILURES,
    "expansion_horizon": p.HORIZON, "expansion_min_closed": 5, "cost_basis": "stress",
    "expansion_calendar": "Frozen provider exchange-session grid; UTC days for crypto. No inferred stock/ETF dates.",
    # Preserve the immutable Step204 policy fingerprint; Step205 is a separate review authority.
    "authority": "HUMAN_RESEARCH_REVIEW_ONLY", "lifecycle_register": "Step196 legacy cohorts only",
}
POLICY_ID = i.a.digest(POLICY)


def _legacy_report(unified):
    # The old evaluator consumes precisely its original four-source/cohort
    # contract; do not alter its gates, readiness or checkpoint identities.
    return legacy._from_unified({**unified, "version": i.VERSION,
            "sources": {k: unified["sources"][k] for k in i.SOURCES},
            "cohorts": {k: unified["cohorts"][k] for k in i.COHORTS}})


def _adapt_legacy(k, c):
    if c["state"] != "VERIFIED":
        return c
    scopes = [{**q, "observed_units": q["observed_days"], "observation_unit": "Calendar days",
               "duration_units_required": legacy.MIN_DAYS[k],
               "last_observation": None, "quality_hold": None} for q in c["scopes"]]
    lanes = [{**x, "observed_units": x["observed_days"], "observation_unit": "Calendar days",
              "duration_units_required": legacy.MIN_DAYS[k], "metrics_basis": "Frozen cohort model",
              "quality_hold": None} for x in c["lanes"]]
    return {**c, "scopes": scopes, "lanes": lanes,
            "counts": {**c["counts"], "unknown_due": 0, "held": 0}}


def _exp_scope(q, reg, group):
    n = q["revision"]
    asset = q["asset"]
    if (type(n) is not int or not 0 <= n <= p.HORIZON or q["max_revision"] != p.HORIZON
            or n != len(group["bars"]) or q["head"] != group["head"] or asset != group["asset"]):
        raise ValueError("Expansion scope cursor differs")
    obs = group.get("obs_days")
    if obs is None and q["asset_class"] == "Crypto":
        _, obs = p.expected_grid(asset, p.r.parse_time(reg["not_before"]))
    eligible = z._eligible(asset, obs[-1]).isoformat() if obs is not None else None
    return {
        "cohort": "expansion", "asset": asset, "frame": "Daily", "revision": n,
        "observed_days": None, "observed_units": n, "observation_unit": q["unit"],
        "duration_units_required": p.HORIZON, "duration_bars_required": p.HORIZON,
        "duration_bars_remaining": p.HORIZON - n, "minimum_duration_eligible_utc": eligible,
        "horizon_bars": p.HORIZON, "horizon_bars_remaining": p.HORIZON - n,
        "horizon_eligible_utc": eligible, "horizon_complete": n == p.HORIZON,
        "due": q["due"], "health": q["health"], "first_open": q["first_open"],
        "latest_close": q["latest_close"], "last_observation": q["last_observation"],
        "last_commit": q["last_commit"], "quality_hold": q["quality_hold"],
        # Include the immutable registration and entire hold linkage, not only
        # a revision number (a permanent hold can appear without advancing it).
        "checkpoint_identity": i.a.digest(["expansion", asset, "Daily", p.PLAN_ID,
            reg["source_evaluation_digest"], reg["not_before"], n, group["head"], group["hold"]]),
    }


def _exp_lane(x, q):
    failed, unknown = x["failed_checks"], x["unknown_checks"]
    if (not isinstance(failed, list) or not isinstance(unknown, list)
            or len(set(failed)) != len(failed) or len(set(unknown)) != len(unknown)
            or not set(failed + unknown) <= set(EXPANSION_FAILURES)):
        raise ValueError("Expansion gate vocabulary differs")
    failed = {EXPANSION_FAILURES[k] for k in failed}
    unknown = {EXPANSION_FAILURES[k] for k in unknown}
    if failed & unknown:
        raise ValueError("Expansion gate results conflict")
    gates = {k: "NOT_MET" if k in failed else "UNOBSERVED" if k in unknown else "PASS"
             for k in GATES["expansion"]}
    n, closed, due, held = q["revision"], x["closed_trades"], q["due"], q["quality_hold"]
    if (type(closed) is not int or closed < 0 or (gates["duration"] == "PASS") != (n == p.HORIZON)
            or (gates["trades"] == "PASS") != (closed >= 5)
            or gates["fresh"] != ("UNOBSERVED" if due is None else "NOT_MET" if due else "PASS")
            or (gates["quality"] == "NOT_MET") != bool(held)
            or (not n and any(gates[k] != "UNOBSERVED" for k in ("net", "cash", "passive", "drawdown")))):
        raise ValueError("Expansion gate/cursor mismatch")
    ready = bool(n == p.HORIZON and q["health"] == "TRIAL_COMPLETE" and due == 0 and not held and closed >= 5)
    met = x["status"] == "SCREEN_MET"
    if x["evidence_ready"] != ready or met != (ready and all(v == "PASS" for v in gates.values())):
        raise ValueError("Expansion gate/screen mismatch")
    if held:
        stage = "QUALITY_HOLD"
    elif due is None:
        stage = "CALENDAR_UNVERIFIED"
    elif due:
        stage = "CAPTURE_PENDING"
    elif not n:
        stage = "AWAITING_FIRST_BAR"
    elif n < p.HORIZON:
        stage = "ACCUMULATING_DURATION"
    elif closed < 5:
        stage = "FINAL_INSUFFICIENT_TRADES"
    else:
        stage = "RESEARCH_REVIEW_READY" if met else "SCREEN_NOT_MET"
    return {
        "cohort": "expansion", "lane_id": x["lane_id"], "asset": x["asset"], "frame": "Daily",
        "strategy": x["strategy"], "policy": x["policy"], "stage": stage,
        "screen_status": x["status"], "screen_met": met, "evidence_ready": ready,
        "review_ready": stage == "RESEARCH_REVIEW_READY",
        "observed_days": None, "observed_units": q["observed_units"], "observation_unit": q["observation_unit"],
        "duration_units_required": p.HORIZON, "duration_bars_remaining": q["duration_bars_remaining"],
        "closed_trades": closed, "trades_remaining": max(0, 5-closed), "due": due,
        "horizon_complete": q["horizon_complete"], "metrics_basis": "Stress modeled",
        "net_pct": x["net_pct"], "vs_passive_pp": x["vs_passive_pp"], "vs_cash_pp": x["vs_cash_pp"],
        "vs_baseline_pp": None, "drawdown_pct": x["drawdown_pct"], "risk_flag": x["risk_flag"],
        "risk_reasons": list(x["risk_reasons"]), "quality_hold": held, "gates": gates,
        "failed_checks": [k for k in gates if gates[k] == "NOT_MET"],
        "unobserved_checks": [k for k in gates if gates[k] == "UNOBSERVED"],
        "checkpoint_identity": q["checkpoint_identity"], "paper_qualified": False,
    }


def _expansion(unified, snapshot, ref):
    c = unified["cohorts"]["expansion"]
    planned, controls = z.COHORTS["expansion"]
    state = "SOURCE_UNAVAILABLE" if c is None or unified["sources"]["expansion"]["state"] != "VERIFIED" else (
        "NOT_INITIALIZED" if not c["registered"] else "VERIFIED")
    if state != "VERIFIED":
        return dict(state=state, planned=planned, controls=controls, lanes=[], scopes=[],
                    counts=None, stages=None, gate_counts=None)
    # Revalidate the same cached source to obtain immutable session labels
    # for milestone dates; this performs no additional reads or downloads.
    reg, groups = p.validate_snapshot(snapshot["expansion"]["raw"], ref)
    if not reg:
        raise ValueError("Expansion registry missing")
    scopes = [_exp_scope(q, reg, groups[q["asset"]]) for q in c["health"]]
    by_asset = {q["asset"]: q for q in scopes}
    if set(by_asset) != set(p.r.ASSETS) or len(scopes) != len(p.r.ASSETS):
        raise ValueError("Expansion scope roster differs")
    rows = [_exp_lane(x, by_asset[x["asset"]]) for x in c["lanes"] if x["kind"] == "EXPERIMENTAL"]
    rows.sort(key=lambda x: (x["asset"], x["lane_id"]))
    expected_ids = {s["lane_id"] for s in p.r.SPECS if s["kind"] == "EXPERIMENTAL"}
    if len(rows) != planned or {x["lane_id"] for x in rows} != expected_ids:
        raise ValueError("Expansion lane roster differs")
    counts = {
        "observed": sum(x["observed_units"] > 0 for x in rows),
        "duration_met": sum(x["gates"]["duration"] == "PASS" for x in rows),
        "trades_met": sum(x["gates"]["trades"] == "PASS" for x in rows),
        "evidence_ready": sum(x["evidence_ready"] for x in rows),
        "screen_met": sum(x["screen_met"] for x in rows),
        "interim_met": 0, "review_ready": sum(x["review_ready"] for x in rows),
        "risk_flagged": sum(x["risk_flag"] for x in rows),
        "capture_pending": sum(x["due"] is not None and x["due"] > 0 for x in rows),
        "unknown_due": sum(x["due"] is None for x in rows),
        "held": sum(bool(x["quality_hold"]) for x in rows),
        "volume_gate_not_met": None,  # the expansion quality gate is different
    }
    if any(counts[k] != c[k] for k in ("screen_met", "evidence_ready", "risk_flagged")):
        raise ValueError("Step201 expansion totals differ")
    return dict(state=state, planned=planned, controls=controls, scopes=scopes, lanes=rows,
                counts=counts, stages=dict(Counter(x["stage"] for x in rows)),
                gate_counts={k: dict(Counter(x["gates"][k] for x in rows)) for k in GATES["expansion"]})


def report(snapshot, ref, *, now=None):
    unified = z.report(snapshot, ref, now=now)
    if unified["version"] != z.VERSION or unified["execution"] != "DISABLED" or unified["paper_qualified"] != 0:
        raise ValueError("Unified research authority differs")
    base = _legacy_report(unified)
    cohorts = {k: _adapt_legacy(k, c) for k, c in base["cohorts"].items()}
    cohorts["expansion"] = _expansion(unified, snapshot, ref)
    rows = [x for c in cohorts.values() for x in c["lanes"]]
    all_known = len(rows) == z.TOTAL_EXPERIMENTAL
    totals = {k: sum(c["counts"][k] for c in cohorts.values()) if all_known else None for k in COMMON}
    verified = sum(s["state"] == "VERIFIED" for s in unified["sources"].values())
    partial = verified != len(z.SOURCES) or any(c["state"] not in ("VERIFIED", "NOT_INITIALIZED") for c in cohorts.values())
    uninitialized = any(c["state"] == "NOT_INITIALIZED" for c in cohorts.values())
    queue = [{**{k: x[k] for k in ("cohort", "lane_id", "asset", "frame", "strategy", "policy",
                "observed_days", "observed_units", "observation_unit", "closed_trades", "metrics_basis",
                "net_pct", "vs_passive_pp", "vs_baseline_pp", "drawdown_pct", "checkpoint_identity")},
                "lifecycle_scope": "Step205 final expansion review" if x["cohort"] == "expansion" else "Step205 / existing Step196 register"}
             for x in rows if x["review_ready"]]
    status = ("PARTIAL_EVIDENCE" if partial else "AWAITING_INITIALIZATION" if uninitialized
              else "QUALITY_REVIEW_REQUIRED" if any(x["quality_hold"] for x in rows)
              else "RESEARCH_REVIEW_AVAILABLE" if queue
              else "COLLECTING_EVIDENCE" if any(not x["evidence_ready"] for x in rows)
              else "INTERIM_FAMILY_REVIEW_PENDING" if any(x["stage"] == "INTERIM_SCREEN_MET" for x in rows)
              else "RESEARCH_REVIEW_NOT_MET")
    evidence = i.a.digest({"policy_id": POLICY_ID, "sources": {k: v["state"] for k,v in unified["sources"].items()},
                         "source_link": unified["source_link"], "cohort_states": {k:c["state"] for k,c in cohorts.items()},
                         "lanes": [[x["cohort"], x["lane_id"], x["checkpoint_identity"], x["due"], x["stage"], x["gates"]] for x in rows]})
    return dict(version=VERSION, policy_id=POLICY_ID, evidence_id=evidence, as_of=unified["as_of"],
                read_finished=unified["read_finished"], status=status, sources=unified["sources"],
                source_link=unified["source_link"], verified_sources=verified, planned_sources=len(z.SOURCES),
                known_lanes=len(rows), planned_lanes=z.TOTAL_EXPERIMENTAL, cohorts=cohorts,
                totals=totals, review_queue=queue, paper_qualified=0, execution="DISABLED",
                broker_orders=0, database_writes=0, market_history_gets=0, llm_calls=0,
                authority="HUMAN_RESEARCH_REVIEW_ONLY")


def run(reader, identity, *, mode, clock=z.now_utc):
    if mode not in ("dry_run", "review"):
        raise ValueError("Invalid evidence mode")
    ref = identity.account_ref()
    if not isinstance(ref, str) or not i.a.REF.fullmatch(ref):
        raise ValueError("Paper identity unavailable")
    snapshot = z.collect(reader, ref, clock=clock)
    if identity.account_ref() != ref:
        raise ValueError("Paper identity changed")
    return {**report(snapshot, ref, now=clock()), "mode": mode}


compact = legacy.compact


def summary(r):
    def cell(v):
        return "—" if v is None else str(v).replace("|", "/").replace("\n", " ")
    def row(*xs):
        return "| " + " | ".join(map(cell, xs)) + " |"
    def table(headers, rows):
        return [row(*headers), row(*(["---"]*len(headers))), *rows]
    t = r["totals"]
    lines = ["# Step 204 · Unified multi-asset evidence and qualification intelligence", "",
             f"**{r['status']}** · {r['mode']} · {r['as_of']}", "",
             f"Verified sources: {r['verified_sources']}/{r['planned_sources']} · Known experimental lanes: {r['known_lanes']}/{r['planned_lanes']}",
             f"Observation started: {cell(t['observed'])} · Evidence-ready: {cell(t['evidence_ready'])} · Research screen met: {cell(t['screen_met'])} · Research review ready: {cell(t['review_ready'])}",
             f"Risk-flagged lanes: {cell(t['risk_flagged'])} · Held: {cell(t['held'])} · Due unknown: {cell(t['unknown_due'])}",
             "Paper-qualified: **0** · Actual execution: **DISABLED** · Zero database writes, historical market GETs, LLM calls or broker orders.", "",
             "## Cohort evidence", ""]
    lines += table(("Cohort", "Source", "Observed", "Duration gate", "Five-trade gate", "Ready", "Screen met", "Interim family pass", "Review ready"),
                   (row(NAMES[k], c["state"], *((c["counts"] or {}).get(m) for m in
                     ("observed", "duration_met", "trades_met", "evidence_ready", "screen_met", "interim_met", "review_ready")))
                    for k,c in r["cohorts"].items()))
    lines += ["", "## Verified observation milestones", ""]
    lines += table(("Cohort", "Scope", "Completed", "Unit", "Required", "Remaining bars", "Earliest duration eligibility UTC", "Final horizon UTC", "Due", "Health"),
                   (row(NAMES[k], q["asset"]+" "+q["frame"], round(q["observed_units"],3), q["observation_unit"],
                        q["duration_units_required"], q["duration_bars_remaining"], q["minimum_duration_eligible_utc"],
                        q["horizon_eligible_utc"], q["due"], q["health"]) for k,c in r["cohorts"].items() for q in c["scopes"]))
    for k,c in r["cohorts"].items():
        if c["gate_counts"] is not None:
            lines += ["", "## "+NAMES[k]+" · exact gate outcomes", ""]
            lines += table(("Existing screen criterion", "Met", "Not met", "Unobserved"),
                           (row(GATES[k][key], *(counts.get(s,0) for s in GATE_STATES)) for key,counts in c["gate_counts"].items()))
    lines += ["", "## Human research review queue", ""]
    if r["review_queue"]:
        lines += table(("Cohort", "Asset", "Frame", "Strategy", "Observations", "Unit", "Closed trades", "Lifecycle register"),
                       (row(NAMES[x["cohort"]],x["asset"],x["frame"],x["strategy"],round(x["observed_units"],3),
                            x["observation_unit"],x["closed_trades"],x["lifecycle_scope"]) for x in r["review_queue"]))
    else:
        lines.append("No review-ready lanes in verified cohorts. Unavailable evidence is not a failed screen.")
    lines += ["", f"Family source receipt linkage: {r['source_link']}.", "",
              "Original and family gates retain the existing 90-calendar-day/five-trade criteria; final family review requires 180 completed calendar days. Expansion requires 180 exchange sessions for stocks/ETFs or 180 UTC days for crypto, five trades, exact stress gates and no unresolved hold.",
              "Unseeded equities/ETFs have no inferred completion dates. Dates are earliest eligibility based on verified calendars, not predictions of trades or performance. A quality hold remains a review finding, not an automatic reset.",
              "Step205 manages the separate append-only research review registers for all 162 lanes. The evidence queue remains read-only. Related models share markets; a screen pass is not statistical proof of an edge or qualification.",
              "", "Evidence fingerprint: "+r["evidence_id"], ""]
    return "\n".join(lines)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mode", required=True, choices=("dry_run", "review"))
    args = parser.parse_args()
    if args.mode == "review" and os.environ.get(ENABLE_FLAG) != "1":
        print("Scheduled evidence review is not enabled."); return 1
    if any(os.environ.get(k) != "OFF" for k in ("ALPACA_PAPER_MANUAL_EXECUTION", "ALPACA_PAPER_SUPERVISED_EXECUTION")):
        print("Legacy execution flags must be OFF."); return 1
    try:
        reader = z.ResearchReader(os.environ.get("SUPABASE_URL", ""),
                   os.environ.get("STRATEGY_SHADOW_SUPABASE_KEY") or os.environ.get("SUPABASE_KEY", ""))
        identity = PaperIdentity(os.environ.get("ALPACA_PAPER_API_KEY", ""), os.environ.get("ALPACA_PAPER_SECRET_KEY", ""))
        r = run(reader, identity, mode=args.mode)
        print(json.dumps(compact(r), indent=2, allow_nan=False))
        if os.environ.get("GITHUB_STEP_SUMMARY"):
            with open(os.environ["GITHUB_STEP_SUMMARY"], "a", encoding="utf-8") as fp:
                fp.write(summary(r))
        if r["status"] == "PARTIAL_EVIDENCE":
            print("::warning::Evidence source unavailable or unlinked. Inspect unified intelligence/Step202; no qualification.")
        elif r["status"] == "QUALITY_REVIEW_REQUIRED":
            print("::warning::Persisted data-quality hold requires separate review; no qualification.")
        return int(args.mode == "review" and r["status"] == "PARTIAL_EVIDENCE")
    except Exception:
        print("::error::Evidence configuration, identity or snapshot could not be verified. No writes or orders attempted.")
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
