"""Step 210: matched-benchmark coverage across frozen research lanes.

This is a descriptive view of the validated Step204 evidence snapshot.
It does not create a new research screen, pool returns, rank configurations,
change the cohort rosters, or authorize any execution. No I/O in this module.
"""
from __future__ import annotations

from collections import Counter
import math
import strategy_virtual_research_evidence_multi_asset as ev

VERSION = "STEP210_MATCHED_BENCHMARK_COVERAGE_V1"
NAMES = ev.NAMES
z = ev.z
a = ev.i.a

# These are display/availability states, not qualifications or trade signals.
STATES = {
    "AWAITING": ("No bars", "#64748b"),
    "PENDING": ("Capture due", "#b45309"),
    "CALENDAR_UNKNOWN": ("Calendar unknown", "#475569"),
    "QUALITY_WITHHELD": ("Quality withheld", "#7e2250"),
    "UNMEASURED": ("Not measured", "#64748b"),
    "NEITHER": ("Neither", "#9f3550"),
    "CASH_ONLY": ("Cash only", "#3864a1"),
    "PASSIVE_ONLY": ("Passive only", "#526780"),
    "BOTH": ("Both", "#087f62"),
}
COMPARED = ("NEITHER", "CASH_ONLY", "PASSIVE_ONLY", "BOTH")
MATURITY = {
    "COLLECTING": "Collecting evidence",
    "SCREEN_NOT_MET": "Evidence ready; screen not met",
    "INTERIM": "Interim screen met; final horizon pending",
    "REVIEW_READY": "Research review ready",
}
# Family cash comparison is exactly the existing strict positive net gate:
# its matched cash control has fixed zero yield, not a new estimated benchmark.
CASH_GATE = {"arena": "cash", "family": "net", "expansion": "cash"}

def roster(cohort):
    if cohort == "arena":
        specs = a.SPEC_BY_ID.values()
    elif cohort == "family":
        specs = ev.i.v.SPECS.values()
    elif cohort == "expansion":
        specs = ev.p.r.SPECS
    else:
        raise ValueError("Unknown research cohort")
    out = {s["lane_id"]: (s["asset"], s["frame"],
                           s["strategy"] if cohort == "arena" else s["name"],
                           s["policy"] if cohort == "arena" else "Frozen family")
           for s in specs if s["kind"] == "EXPERIMENTAL"}
    if len(out) != z.COHORTS[cohort][0] or len(set(out.values())) != len(out):
        raise ValueError("Research roster differs")
    return out

def _metric(x, key):
    value = x[key]
    if value is not None and (type(value) not in (int, float) or not math.isfinite(value)):
        raise ValueError("Invalid descriptive metric")
    return value

def _lane(cohort, x, q):
    g = x["gates"]
    if (set(g) != set(ev.GATES[cohort]) or any(v not in ev.GATE_STATES for v in g.values())
            or x["checkpoint_identity"] != q["checkpoint_identity"] or x["due"] != q["due"]
            or x["observed_units"] != q["observed_units"]):
        raise ValueError("Evidence gate or scope linkage differs")
    observed = q["revision"] > 0
    if q["quality_hold"]:
        state = "QUALITY_WITHHELD"
    elif q["due"] is None:
        state = "CALENDAR_UNKNOWN"
    elif q["due"] > 0:
        state = "PENDING"
    elif not observed:
        state = "AWAITING"
    elif g["fresh"] != "PASS" or q["health"] not in ("CURRENT", "TRIAL_COMPLETE"):
        state = "UNMEASURED"
    elif g["quality" if cohort == "expansion" else "volume"] != "PASS":
        state = "QUALITY_WITHHELD"
    else:
        cash, passive = g[CASH_GATE[cohort]], g["passive"]
        if "UNOBSERVED" in (cash, passive):
            state = "UNMEASURED"
        else:
            state = {(True, True): "BOTH", (True, False): "CASH_ONLY",
                     (False, True): "PASSIVE_ONLY", (False, False): "NEITHER"}[
                         cash == "PASS", passive == "PASS"]
    compared = state in COMPARED
    maturity = ("REVIEW_READY" if x["review_ready"] else
                "INTERIM" if x["screen_met"] else
                "SCREEN_NOT_MET" if x["evidence_ready"] else "COLLECTING")
    if x["review_ready"] and (not x["screen_met"] or not x["evidence_ready"] or state != "BOTH"):
        raise ValueError("Research review contradicts benchmark evidence")
    if x["screen_met"] and (not x["evidence_ready"] or state != "BOTH"):
        raise ValueError("Research screen contradicts benchmark evidence")
    # Blank rather than stale returns for excluded/unobserved comparisons.
    metrics = {k: _metric(x, k) if compared else None for k in
               ("net_pct", "vs_cash_pp", "vs_passive_pp", "vs_baseline_pp", "drawdown_pct")}
    if compared and any(metrics[k] is None for k in ("net_pct", "vs_cash_pp", "vs_passive_pp", "drawdown_pct")):
        raise ValueError("Measured comparison lacks display metrics")
    return {
        "lane_id": x["lane_id"], "asset": x["asset"], "frame": x["frame"],
        "strategy": x["strategy"], "policy": x["policy"],
        "comparison": state, "compared": compared, "observed": observed,
        "revision": q["revision"], "completed": x["observed_units"], "unit": x["observation_unit"],
        "closed_trades": x["closed_trades"], "due": q["due"], "capture_health": q["health"],
        "checkpoint_identity": q["checkpoint_identity"], "latest_close": q["latest_close"],
        "last_observation": q["last_observation"], "metrics_basis": x["metrics_basis"],
        "maturity": maturity, "stage": x["stage"], "evidence_ready": x["evidence_ready"],
        "screen_met": x["screen_met"], "review_ready": x["review_ready"],
        "risk_flag": x["risk_flag"], "risk_reasons": list(x["risk_reasons"]),
        "cash_gate": g[CASH_GATE[cohort]] if compared else None,
        "passive_gate": g["passive"] if compared else None,
        "baseline_gate": g.get("baseline") if compared else None,
        "drawdown_gate": g["drawdown"] if compared else None,
        **metrics,
    }

def _counts(rows):
    states = Counter(x["comparison"] for x in rows)
    return {
        "observed": sum(x["observed"] for x in rows),
        "compared": sum(x["compared"] for x in rows),
        "both": states["BOTH"],
        "withheld_observed": sum(x["observed"] and not x["compared"] for x in rows),
        "evidence_ready": sum(x["evidence_ready"] for x in rows),
        "both_evidence_ready": sum(x["evidence_ready"] and x["comparison"] == "BOTH" for x in rows),
        "screen_met": sum(x["screen_met"] for x in rows),
        "review_ready": sum(x["review_ready"] for x in rows),
        "risk_flagged": sum(x["risk_flag"] for x in rows),
        "states": {k: states[k] for k in STATES},
    }

def _cohort(cohort, c):
    expected = roster(cohort)
    planned = len(expected)
    if c["state"] != "VERIFIED":
        return {"state": c["state"], "planned": planned, "counts": None,
                "columns": [], "configurations": []}
    lanes = c["lanes"]
    if len(lanes) != planned or {x["lane_id"] for x in lanes} != set(expected):
        raise ValueError("Evidence lanes differ from frozen roster")
    scope_keys = {("BTC + ETH" if cohort == "family" else s[0], s[1]) for s in expected.values()}
    scopes = {(q["asset"], q["frame"]): q for q in c["scopes"]}
    if set(scopes) != scope_keys or len(scopes) != len(c["scopes"]):
        raise ValueError("Evidence scopes differ")
    # Frozen order, not order of returns, passes or review outcomes.
    assets = tuple(ev.p.r.ASSETS) if cohort == "expansion" else tuple(a.ASSETS)
    frames = ("Daily",) if cohort == "expansion" else tuple(a.FRAMES)
    columns = [(asset, frame) for asset in assets for frame in frames]
    lookup = {}
    for x in lanes:
        key = (x["asset"], x["frame"], x["strategy"], x["policy"])
        if key != expected[x["lane_id"]]:
            raise ValueError("Evidence configuration differs")
        q = scopes[("BTC + ETH" if cohort == "family" else key[0], key[1])]
        lookup[key] = _lane(cohort, x, q)
    configurations = []
    for strategy, policy in sorted({k[2:] for k in expected.values()}):
        cells = [lookup[asset,frame,strategy,policy] for asset,frame in columns]
        configurations.append({"strategy": strategy, "policy": policy, "cells": cells, "counts": _counts(cells)})
    counts = _counts(list(lookup.values()))
    for k in ("observed", "evidence_ready", "screen_met", "review_ready", "risk_flagged"):
        if counts[k] != c["counts"][k]:
            raise ValueError("Step204 evidence count differs")
    return {"state": c["state"], "planned": planned, "counts": counts,
            "columns": [{"asset": asset, "frame": frame} for asset,frame in columns],
            "configurations": configurations}

def report(snapshot, ref, *, now=None):
    evidence = ev.report(snapshot, ref, now=now)
    if (evidence["version"] != ev.VERSION or evidence["policy_id"] != ev.POLICY_ID
            or evidence["execution"] != "DISABLED" or evidence["paper_qualified"] != 0):
        raise ValueError("Step204 authority differs")
    cohorts = {k: _cohort(k, evidence["cohorts"][k]) for k in NAMES}
    known = sum(c["planned"] for c in cohorts.values() if c["counts"] is not None)
    if known != evidence["known_lanes"]:
        raise ValueError("Step204 coverage differs")
    all_known = known == evidence["planned_lanes"]
    totals = {k: sum(c["counts"][k] for c in cohorts.values()) if all_known else None
              for k in ("observed", "compared", "both", "withheld_observed", "evidence_ready",
                        "both_evidence_ready", "screen_met", "review_ready", "risk_flagged")}
    return {
        "version": VERSION, "evidence_id": evidence["evidence_id"], "policy_id": evidence["policy_id"],
        "as_of": evidence["as_of"], "read_finished": evidence["read_finished"],
        "verified_sources": evidence["verified_sources"], "planned_sources": evidence["planned_sources"],
        "source_link": evidence["source_link"], "source_status": evidence["status"],
        "known_lanes": known, "planned_lanes": evidence["planned_lanes"],
        "cohorts": cohorts, "totals": totals, "execution": "DISABLED",
        "paper_qualified": 0, "broker_orders": 0, "database_writes": 0,
        "market_history_gets": 0, "authority": "DESCRIPTIVE_RESEARCH_ONLY",
    }
