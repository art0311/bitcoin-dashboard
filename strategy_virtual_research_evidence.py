"""Step195: read-only evidence readiness and research review triage.

Uses Step192's validated, account-bound four-source snapshot and the exact gate
outcomes from the existing Step187/191 evaluators. No optimizer, score-based
ranking, new thresholds for a screen pass, qualification, promotion, market
history, database writes, orders or new persisted state. An interim family
screen pass is not a completed-horizon review candidate.
"""
from __future__ import annotations

import argparse
from collections import Counter
from datetime import timedelta
import json
import os

import strategy_virtual_research_intelligence as i
from strategy_virtual_arena_evaluation import PaperIdentity

VERSION = "STEP195_RESEARCH_EVIDENCE_V1"
ENABLE_FLAG = "STRATEGY_VIRTUAL_EVIDENCE_ENABLED"
NAMES = {"arena": "Original arena", "family": "Prospective families"}
GATES = {
    "arena": dict(i.e.REASONS),
    "family": {
        "duration": f"{i.v.REVIEW_DAYS} completed calendar days",
        "trades": f"{i.v.MIN_CLOSED} closed modeled trades",
        "gross": "Positive modeled gross return",
        "net": "Positive modeled net return (above cash)",
        "baseline": "Strictly above matched original baseline",
        "passive": "Strictly above matched buy and hold",
        "drawdown": f"Maximum completed-mark drawdown ≤{i.v.MAX_DD}%",
        "volume": "Clean modeled action / mark volume including matched controls",
        "fresh": "No due completed bars awaiting capture",
    },
}
MIN_DAYS = {"arena": i.e.MIN_DAYS, "family": i.v.REVIEW_DAYS}
MIN_TRADES = {"arena": i.e.MIN_CLOSED, "family": i.v.MIN_CLOSED}
GATE_STATES = ("PASS", "NOT_MET", "UNOBSERVED")
STAGES = {
    "AWAITING_FIRST_BAR": "Awaiting first bar",
    "CAPTURE_PENDING": "Awaiting completed-bar capture",
    "ACCUMULATING_DURATION": "Collecting observation days",
    "ACCUMULATING_TRADES": "Collecting closed trades",
    "LONG_RUNNING_INSUFFICIENT_TRADES": "180-day review: insufficient trades",
    "FINAL_INSUFFICIENT_TRADES": "Horizon complete: insufficient trades",
    "SCREEN_NOT_MET": "Evidence ready: screen not met",
    "INTERIM_SCREEN_MET": "Interim family screen met",
    "RESEARCH_REVIEW_READY": "Research review ready",
}
LABELS = {"PASS": "Met", "NOT_MET": "Not met", "UNOBSERVED": "Unobserved"}
POLICY = {
    "version": VERSION,
    "original_policy_id": i.e.POLICY_ID,
    "family_plan_id": i.v.PLAN_ID,
    "gate_labels": GATES,
    "minimum_days": MIN_DAYS,
    "minimum_trades": MIN_TRADES,
    "family_review_requires_fixed_horizon_complete": True,
    "original_review_requires_existing_screen_met": True,
    "authority": "HUMAN_RESEARCH_REVIEW_ONLY",
}
POLICY_ID = i.a.digest(POLICY)


def _scope_row(cohort, q):
    step, lag = i.a.FRAMES[q["frame"]]
    required = MIN_DAYS[cohort] * 86400 // step
    rev = q["revision"]
    first = i.f.epoch(q["first_open"])
    expected_max = i.v.MAX_REV[q["frame"]] if cohort == "family" else None
    if (type(rev) is not int or rev < 0 or q["max_revision"] != expected_max
            or (expected_max is not None and rev > expected_max)):
        raise ValueError("Evidence scope bounds differ")
    complete = expected_max is not None and rev == expected_max
    return {
        "cohort": cohort, "asset": q["asset"], "frame": q["frame"],
        "revision": rev, "observed_days": rev * step / 86400,
        "duration_bars_required": required, "duration_bars_remaining": max(0, required - rev),
        "minimum_duration_eligible_utc": i.f.stamp(first + required * step + lag),
        "horizon_bars": expected_max,
        "horizon_bars_remaining": max(0, expected_max - rev) if expected_max is not None else None,
        "horizon_eligible_utc": i.f.stamp(first + expected_max * step + lag) if expected_max is not None else None,
        "horizon_complete": complete, "due": q["due"], "health": q["health"],
        "first_open": q["first_open"], "latest_close": q["latest_close"],
        "last_commit": q["last_commit"],
        "checkpoint_identity": i.a.digest([cohort, q["asset"], q["frame"], q["first_open"], rev, q["head"]]),
    }


def _lane(cohort, x, q):
    failed = x["failed_checks"]
    if (not isinstance(failed, list) or len(set(failed)) != len(failed)
            or not set(failed) <= set(GATES[cohort]) or x["status"] not in i.STATUS):
        raise ValueError("Evidence gates differ")
    # Only duration, trades and freshness are meaningful at genesis. Display
    # unknown economic outcomes there instead of apparent passes/failures.
    gates = {
        key: ("UNOBSERVED" if not q["revision"] and key not in ("duration", "trades", "fresh")
              else "NOT_MET" if key in failed else "PASS")
        for key in GATES[cohort]
    }
    closed = x["closed_trades"]
    if (type(closed) is not int or closed < 0
            or (gates["duration"] == "PASS") != (q["duration_bars_remaining"] == 0)
            or (gates["trades"] == "PASS") != (closed >= MIN_TRADES[cohort])
            or (gates["fresh"] == "PASS") != (q["due"] == 0)):
        raise ValueError("Evidence gate/cursor mismatch")
    # Screen outcomes are taken from the authoritative evaluator, never
    # computed from rounded displayed percentages or a weighted score.
    evidence_ready = x["status"] in i.EVIDENCE_READY
    met = x["status"] == "SCREEN_MET"
    expected_ready = bool(q["revision"] and not q["due"] and
                          gates["duration"] == "PASS" and gates["trades"] == "PASS")
    if evidence_ready != expected_ready or met != (expected_ready and not failed):
        raise ValueError("Research screen/gate mismatch")
    if q["due"]:
        stage = "CAPTURE_PENDING"
    elif not q["revision"]:
        stage = "AWAITING_FIRST_BAR"
    elif gates["duration"] != "PASS":
        stage = "ACCUMULATING_DURATION"
    elif gates["trades"] != "PASS":
        stage = ("FINAL_INSUFFICIENT_TRADES" if q["horizon_complete"]
                 else "LONG_RUNNING_INSUFFICIENT_TRADES" if cohort == "arena"
                 and q["observed_days"] >= i.e.REVIEW_DAYS else "ACCUMULATING_TRADES")
    elif not met:
        stage = "SCREEN_NOT_MET"
    elif cohort == "family" and not q["horizon_complete"]:
        stage = "INTERIM_SCREEN_MET"
    else:
        stage = "RESEARCH_REVIEW_READY"
    return {
        "cohort": cohort, "lane_id": x["lane_id"], "asset": x["asset"], "frame": x["frame"],
        "strategy": x["strategy"], "policy": x["policy"], "stage": stage,
        "screen_status": x["status"], "screen_met": met, "evidence_ready": evidence_ready,
        "review_ready": stage == "RESEARCH_REVIEW_READY",
        "observed_days": q["observed_days"], "duration_bars_remaining": q["duration_bars_remaining"],
        "closed_trades": closed, "trades_remaining": max(0, MIN_TRADES[cohort] - closed),
        "due": q["due"], "horizon_complete": q["horizon_complete"],
        "net_pct": x["net_pct"], "vs_passive_pp": x["vs_passive_pp"], "vs_cash_pp": x["vs_cash_pp"],
        "vs_baseline_pp": x["vs_baseline_pp"], "drawdown_pct": x["drawdown_pct"],
        "risk_flag": x["risk_flag"], "risk_reasons": list(x["risk_reasons"]),
        "gates": gates, "failed_checks": [k for k in gates if gates[k] == "NOT_MET"],
        "unobserved_checks": [k for k in gates if gates[k] == "UNOBSERVED"],
        "checkpoint_identity": q["checkpoint_identity"],
        "paper_qualified": False,
    }


def _cohort(cohort, unified):
    planned, controls = i.COHORTS[cohort]
    c = unified["cohorts"][cohort]
    state = "VERIFIED"
    if c is None or unified["sources"][cohort]["state"] != "VERIFIED":
        state = "SOURCE_UNAVAILABLE"
    elif not c["registered"]:
        state = "NOT_INITIALIZED"
    elif cohort == "family" and unified["source_link"] != "VERIFIED":
        state = "SOURCE_LINK_UNVERIFIED"
    if state != "VERIFIED":
        # No synthetic lane metrics, zeros or review candidates for an unknown
        # cohort. NOT_INITIALIZED is explicit, but not observed evidence.
        return dict(state=state, planned=planned, controls=controls, lanes=[], scopes=[],
                    counts=None, stages=None, gate_counts=None)
    scopes = [_scope_row(cohort, q) for q in c["health"]]
    scope_map = {(q["asset"], q["frame"]): q for q in scopes}
    expected_keys = (set(i.f.SCOPES) if cohort == "arena"
                     else {("BTC + ETH", frame) for frame in i.a.FRAMES})
    if set(scope_map) != expected_keys or len(scopes) != len(expected_keys):
        raise ValueError("Evidence scope roster differs")
    rows = []
    for x in c["lanes"]:
        if x["kind"] != "EXPERIMENTAL":
            continue
        key = (x["asset"] if cohort == "arena" else "BTC + ETH", x["frame"])
        rows.append(_lane(cohort, x, scope_map[key]))
    rows.sort(key=lambda x: (x["asset"], x["frame"], x["lane_id"]))
    if len(rows) != planned or len({x["lane_id"] for x in rows}) != planned:
        raise ValueError("Evidence lane roster differs")
    counts = {
        "observed": sum(x["observed_days"] > 0 for x in rows),
        "duration_met": sum(x["gates"]["duration"] == "PASS" for x in rows),
        "trades_met": sum(x["gates"]["trades"] == "PASS" for x in rows),
        "evidence_ready": sum(x["evidence_ready"] for x in rows),
        "screen_met": sum(x["screen_met"] for x in rows),
        "interim_met": sum(x["stage"] == "INTERIM_SCREEN_MET" for x in rows),
        "review_ready": sum(x["review_ready"] for x in rows),
        "risk_flagged": sum(x["risk_flag"] for x in rows),
        "capture_pending": sum(x["due"] > 0 for x in rows),
        "volume_gate_not_met": sum(x["gates"]["volume"] == "NOT_MET" for x in rows),
    }
    if any(counts[k] != c[k] for k in ("screen_met", "evidence_ready", "risk_flagged")):
        raise ValueError("Existing evaluator totals differ")
    return dict(state=state, planned=planned, controls=controls, lanes=rows, scopes=scopes,
                counts=counts, stages=dict(Counter(x["stage"] for x in rows)),
                gate_counts={key: dict(Counter(x["gates"][key] for x in rows)) for key in GATES[cohort]})


def _from_unified(unified):
    if (unified["version"] != i.VERSION or unified["execution"] != "DISABLED"
            or unified["paper_qualified"] != 0):
        raise ValueError("Evidence source authority differs")
    cohorts = {k: _cohort(k, unified) for k in NAMES}
    rows = [x for c in cohorts.values() for x in c["lanes"]]
    known = len(rows)
    verified_sources = sum(q["state"] == "VERIFIED" for q in unified["sources"].values())
    all_known = known == sum(n for n, _ in i.COHORTS.values())
    keys = ("observed", "duration_met", "trades_met", "evidence_ready", "screen_met",
            "interim_met", "review_ready", "risk_flagged", "capture_pending", "volume_gate_not_met")
    totals = {k: sum(c["counts"][k] for c in cohorts.values() if c["counts"] is not None)
              if all_known else None for k in keys}
    unavailable = [k for k, c in cohorts.items() if c["state"] not in ("VERIFIED", "NOT_INITIALIZED")]
    uninitialized = [k for k, c in cohorts.items() if c["state"] == "NOT_INITIALIZED"]
    queue = [{k: x[k] for k in ("cohort", "lane_id", "asset", "frame", "strategy", "policy",
                               "observed_days", "closed_trades", "net_pct", "vs_passive_pp",
                               "vs_baseline_pp", "drawdown_pct", "checkpoint_identity")}
             for x in rows if x["review_ready"]]
    status = ("PARTIAL_EVIDENCE" if unavailable or verified_sources != len(i.SOURCES)
              else "AWAITING_INITIALIZATION" if uninitialized
              else "RESEARCH_REVIEW_AVAILABLE" if queue
              else "COLLECTING_EVIDENCE" if any(not x["evidence_ready"] for x in rows)
              else "INTERIM_FAMILY_REVIEW_PENDING" if any(x["stage"]=="INTERIM_SCREEN_MET" for x in rows)
              else "RESEARCH_REVIEW_NOT_MET")
    # Content fingerprint identifies this exact derived evidence and due state.
    # No account identifier, secret, raw state or historical receipt is exported.
    evidence_id = i.a.digest({
        "policy_id": POLICY_ID, "sources": {k: v["state"] for k, v in unified["sources"].items()},
        "source_link": unified["source_link"],
        "cohort_states": {k: c["state"] for k, c in cohorts.items()},
        "lanes": [[x["cohort"], x["lane_id"], x["checkpoint_identity"], x["due"], x["stage"], x["gates"]]
                  for x in rows],
    })
    return {
        "version": VERSION, "policy_id": POLICY_ID, "evidence_id": evidence_id,
        "as_of": unified["as_of"], "read_finished": unified["read_finished"],
        "status": status, "sources": unified["sources"], "source_link": unified["source_link"],
        "verified_sources": verified_sources, "known_lanes": known, "planned_lanes": 96,
        "cohorts": cohorts, "totals": totals, "review_queue": queue,
        "paper_qualified": 0, "execution": "DISABLED", "broker_orders": 0,
        "database_writes": 0, "market_history_gets": 0, "llm_calls": 0,
        "authority": "HUMAN_RESEARCH_REVIEW_ONLY",
    }


def report(snapshot, ref, *, now=None):
    """Use only Step192's verified, expiring, account-bound read snapshot."""
    return _from_unified(i.report(snapshot, ref, now=now))


def run(reader, identity, *, mode, clock=i.now_utc):
    if mode not in ("dry_run", "review"):
        raise ValueError("Invalid evidence mode")
    ref = identity.account_ref()
    if not isinstance(ref, str) or not i.a.REF.fullmatch(ref):
        raise ValueError("Paper identity unavailable")
    snap = i.collect(reader, ref, clock=clock)
    if identity.account_ref() != ref:
        raise ValueError("Paper identity changed")
    return {**report(snap, ref, now=clock()), "mode": mode}


def compact(r):
    """Keep Actions output bounded; full lane report is available in the UI."""
    return {**{k: v for k, v in r.items() if k != "cohorts"},
            "cohorts": {k: {x: y for x, y in c.items() if x != "lanes"} for k, c in r["cohorts"].items()}}


def summary(r):
    def cell(x):
        return "—" if x is None else str(x).replace("|", "/").replace("\n", " ")
    def row(*xs):
        return "| " + " | ".join(map(cell, xs)) + " |"
    t = r["totals"]
    lines = [
        "# Step 195 · Strategy evidence and qualification intelligence", "",
        f'**{r["status"]}** · {r["mode"]} · {r["as_of"]}', "",
        f'Verified sources: {r["verified_sources"]}/4 · Known experimental lanes: {r["known_lanes"]}/96 · '
        f'Evidence-ready: {cell(t["evidence_ready"])} · Research screen met: {cell(t["screen_met"])} · '
        f'Research review ready: {cell(t["review_ready"])}', "",
        "Paper-qualified: **0** · Actual execution: **DISABLED** · Zero database writes, historical market GETs or broker orders.", "",
        "## Cohort evidence", "",
        row("Cohort", "Source", "Observed", "90-day gate", "Five-trade gate", "Evidence ready", "Screen met", "Interim family pass", "Review ready"),
        row(*(["---"] * 9)),
    ]
    for k, c in r["cohorts"].items():
        n = c["counts"] or {}
        lines.append(row(NAMES[k], c["state"], n.get("observed"), n.get("duration_met"), n.get("trades_met"),
                         n.get("evidence_ready"), n.get("screen_met"), n.get("interim_met"), n.get("review_ready")))
    lines.extend(["", "## Verified observation milestones", "",
                  row("Cohort", "Scope", "Completed days", "Bars to 90 days", "Earliest duration eligibility UTC", "Family horizon UTC", "Due bars"),
                  row(*(["---"] * 7))])
    for k, c in r["cohorts"].items():
        for q in c["scopes"]:
            lines.append(row(NAMES[k], q["asset"]+" "+q["frame"], round(q["observed_days"], 3),
                             q["duration_bars_remaining"], q["minimum_duration_eligible_utc"], q["horizon_eligible_utc"], q["due"]))
    for k, c in r["cohorts"].items():
        if c["gate_counts"] is None:
            continue
        lines.extend(["", "## " + NAMES[k] + " · exact gate outcomes", "",
                      row("Existing screen criterion", "Met", "Not met", "Unobserved"), row("---", "---", "---", "---")])
        for key, counts in c["gate_counts"].items():
            lines.append(row(GATES[k][key], *(counts.get(s, 0) for s in GATE_STATES)))
    lines.extend(["", "## Human research review queue", ""])
    if r["review_queue"]:
        lines.extend([row("Cohort", "Asset", "Frame", "Strategy", "Policy", "Days", "Closed trades"),
                      row(*(["---"] * 7))])
        for x in r["review_queue"]:
            lines.append(row(NAMES[x["cohort"]], x["asset"], x["frame"], x["strategy"], x["policy"],
                             round(x["observed_days"], 3), x["closed_trades"]))
    else:
        lines.append("No review-ready lanes in verified cohorts. Unavailable evidence is not a failed screen.")
    lines.extend(["", f'Family source receipt linkage: {r["source_link"]}.',
                  "", "Dates are earliest duration eligibility, not predictions of trade counts, profitability or qualification. "
                  "Family screen passes before day 180 remain interim; original arena has no fixed horizon. "
                  "The screen itself is unchanged. Gate outcomes are not a score or a statistical confidence measure. "
                  "The virtual lanes share markets and may be correlated; historical search, selection bias and multiple comparisons "
                  "prevent treating a screen pass as proof of an edge. No automatic qualification or promotion.",
                  "", "Evidence fingerprint: " + r["evidence_id"], ""])
    return "\n".join(lines)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--mode", required=True, choices=("dry_run", "review"))
    args = p.parse_args()
    if args.mode == "review" and os.environ.get(ENABLE_FLAG) != "1":
        print("Scheduled evidence review is not enabled."); return 1
    if any(os.environ.get(k) != "OFF" for k in ("ALPACA_PAPER_MANUAL_EXECUTION", "ALPACA_PAPER_SUPERVISED_EXECUTION")):
        print("Legacy execution flags must be OFF."); return 1
    try:
        reader = i.ResearchReader(os.environ.get("SUPABASE_URL", ""),
                   os.environ.get("STRATEGY_SHADOW_SUPABASE_KEY") or os.environ.get("SUPABASE_KEY", ""))
        identity = PaperIdentity(os.environ.get("ALPACA_PAPER_API_KEY", ""), os.environ.get("ALPACA_PAPER_SECRET_KEY", ""))
        r = run(reader, identity, mode=args.mode)
        print(json.dumps(compact(r), indent=2, allow_nan=False))
        path = os.environ.get("GITHUB_STEP_SUMMARY")
        if path:
            with open(path, "a", encoding="utf-8") as fp:
                fp.write(summary(r))
        if r["status"] == "PARTIAL_EVIDENCE":
            print("::warning::Evidence source unavailable or unlinked. Refresh/inspect Step193; no qualification.")
        return int(args.mode == "review" and r["status"] == "PARTIAL_EVIDENCE")
    except Exception:
        print("::error::Evidence configuration, identity or snapshot could not be verified. No writes or orders attempted.")
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
