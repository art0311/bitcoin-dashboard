"""Step188 bounded deterministic hypothesis generation and historical comparison.

All historical cohorts were previously examined. A pass is not independent
validation. No new virtual portfolio is registered or advanced; no order,
strategy promotion, model retraining, or automatic parameter optimization.
"""
from __future__ import annotations
import argparse
from collections import Counter
from datetime import datetime, timezone
from decimal import Decimal, localcontext
import json
import os
from pathlib import Path
import time
from urllib.parse import urlencode, urlsplit

import strategy_virtual_arena_core as a
import strategy_virtual_arena_forward as f
import strategy_virtual_arena_evaluation as e

VERSION = "STEP188_CHALLENGER_RESEARCH_V1"
DISCOVERY = (2024, 2026)
COMPARISON = (2023, 2025)
DAYS = {"Daily": 182, "4H": 42}
MAX_GETS = 96
TIME_BUDGET = 150
MAX_DD = Decimal("25")
MIN_CLOSED = 5
PARENT_SLOTS = ("baseline", "long", "volume")
POLICY_ORDER = ("unfiltered", "bullish", "no-mixed")
MAX_CANDIDATES = len(f.SCOPES) * len(PARENT_SLOTS)
RULES = {
    "CONFIRMED_TREND": "Require known close above SMA12 above SMA30 and two consecutive rising closes.",
    "ENTRY_TRANSITION": "Add a known SMA12 crossing above SMA30, with close above SMA12 and positive known volume; existing downside watch takes precedence.",
    "REENTRY_THROTTLE": "Wait at least ten bars after each modeled exit before re-entry.",
    "BEARISH_EXIT": "Exit on known bearish regime in addition to the parent's frozen exit conditions.",
    "ANTI_CHASE": "Permit an existing entry only when known close is at or above SMA12 and no more than 3% above it.",
}
DIAG_RULES = {
    "NO_ENTRY": ("ENTRY_TRANSITION",),
    "NONPOSITIVE_GROSS": ("CONFIRMED_TREND", "ANTI_CHASE", "BEARISH_EXIT"),
    "COST_EROSION": ("REENTRY_THROTTLE", "ANTI_CHASE"),
    "DRAWDOWN": ("BEARISH_EXIT", "ANTI_CHASE"),
    "LOW_ACTIVITY": ("ENTRY_TRANSITION",),
    "BENCHMARK_LAG": ("ANTI_CHASE", "CONFIRMED_TREND", "BEARISH_EXIT"),
    "DATA_QUALITY": (),
    "NO_ACTIONABLE_DEFECT": (),
    "INCOMPLETE_DISCOVERY": (),
}
DISPOSITIONS = (
    "WITHHELD_INCOMPLETE", "EQUIVALENT_PATH", "NO_ENTRY", "DATA_QUALITY",
    "NONPOSITIVE_GROSS", "NONPOSITIVE_NET", "LOW_ACTIVITY", "PARENT_NOT_BEATEN",
    "BENCHMARK_LAG", "DRAWDOWN", "REUSED_HISTORY_SCREEN_MET",
)
POLICY = {
    "version": VERSION, "arena_plan_digest": a.PLAN_DIGEST,
    "discovery_years": list(DISCOVERY), "comparison_years": list(COMPARISON),
    "historical_windows": 16, "window_days": DAYS, "historical_reuse": True,
    "max_candidates": MAX_CANDIDATES, "parent_slots": list(PARENT_SLOTS),
    "parent_policy_priority": list(POLICY_ORDER), "rules": RULES,
    "diagnosis_to_rule_priority": {k: list(v) for k, v in DIAG_RULES.items()},
    "candidate_rule_dedup_per_scope": True,
    "minimum_closed_each_two_window_cohort": MIN_CLOSED,
    "max_completed_mark_drawdown_pct": str(MAX_DD),
    "screen": "all 4 same-window tests: distinct path, entries, clean volume, positive gross and net, strict improvement vs parent/passive/cash; 5 closed per cohort, drawdown <=25%",
    "cost_case": "Original stress (fixed), exact Step185 ledger",
    "forward_diagnosis": "Use current Step187 screen-complete evidence or 180-day insufficient-trade review; otherwise discovery only",
    "history_budget_gets": MAX_GETS, "time_budget_seconds": TIME_BUDGET,
    "authority": "DISABLED",
}
POLICY_ID = a.digest(POLICY)


def windows():
    out = []
    for cohort, years in (("discovery", DISCOVERY), ("comparison", COMPARISON)):
        for asset, frame in f.SCOPES:
            step, lag = a.FRAMES[frame]
            for year in years:
                hi = int(datetime(year, 12, 26, tzinfo=timezone.utc).timestamp())
                start = hi - DAYS[frame] * 86400
                out.append({"asset": asset, "frame": frame, "year": year, "cohort": cohort,
                            "start": start, "lo": start - f.WARMUP * step, "hi": hi})
    return out


ALLOWED_WINDOWS = {(w["asset"], w["frame"], w["lo"], w["hi"]) for w in windows()}


class HistoryMarket(f.Market):
    """Fixed-window crypto bars GET and paper identity GET only."""
    def _get(self, url):
        u = urlsplit(url)
        if url != f.PAPER_ORIGIN + "/v2/account" and not (
            u.scheme == "https" and u.netloc == "data.alpaca.markets"
            and u.path == "/v1beta3/crypto/us/bars" and not u.fragment
        ):
            raise ValueError("Unauthorized historical read")
        return super()._get(url)

    def fetch(self, asset, frame, lo, hi, token):
        if (asset, frame, lo, hi) not in ALLOWED_WINDOWS or (
            token is not None and (not isinstance(token, str) or not 0 < len(token) <= 2048)
        ):
            raise ValueError("History outside Step188 frozen windows")
        q = {"symbols": asset, "timeframe": f.FRAME_API[frame], "start": f.stamp(lo),
             "end": f.stamp(hi - 1), "limit": 2000, "sort": "asc"}
        if token is not None:
            q["page_token"] = token
        return self._get(f.MARKET_ORIGIN + "/v1beta3/crypto/us/bars?" + urlencode(q))


def scope_ids(asset, frame):
    return sorted(l for l, s in a.SPEC_BY_ID.items() if (s["asset"], s["frame"]) == (asset, frame))


def prefix(asset, frame):
    return asset.split("/")[0].lower() + "-" + frame.lower()


def money(value):
    return f.money(value)


def pct(value):
    with localcontext() as ctx:
        ctx.prec = 80
        return value * 100 / a.CAPITAL


def shown(value):
    with localcontext() as ctx:
        ctx.prec = 80
        return float(round(value, 6))


def known_features(history):
    """All inputs strictly before source_close; no target/bar-at-open prices."""
    watch, regime, vb = f.frozen_features(history)
    with localcontext() as ctx:
        ctx.prec = 28
        c = history[-1][4]
        s12 = sum(x[4] for x in history[-12:]) / 12
        s30 = sum(x[4] for x in history[-30:]) / 30
        p12 = sum(x[4] for x in history[-13:-1]) / 12
        p30 = sum(x[4] for x in history[-31:-1]) / 30
        confirm = c > s12 > s30 and history[-3][4] < history[-2][4] < c
        transition = p12 <= p30 and s12 > s30 and c > s12 and history[-1][5] > 0
        anti_chase = s12 <= c <= s12 * Decimal("1.03")
    return watch, regime, vb, confirm, transition, anti_chase


def decisions(w, data, guard):
    step, lag = a.FRAMES[w["frame"]]
    if sorted(data) != list(range(w["lo"], w["hi"], step)):
        raise ValueError("Missing exact history grid")
    out = []
    for i, t in enumerate(range(w["start"], w["hi"], step)):
        if i % 32 == 0:
            guard()
        h = [data[j] for j in range(t - f.WARMUP * step, t - step, step)]
        out.append((t, *known_features(h)))
    return out


def replay(w, data, ds, parent_id, rule, guard):
    """The existing Step185 ledger handles all cash, mark and cost accounting.
    A challenger changes one bounded decision condition, not the ledger.
    ENTRY_TRANSITION relaxes the volume-only parent's trigger via the identical
    baseline execution spec, without relabeling the volume-breakout feature.
    """
    spec = a.SPEC_BY_ID[parent_id]
    if (spec["asset"], spec["frame"]) != (w["asset"], w["frame"]):
        raise ValueError("Mismatched trial scope")
    if rule is not None and (rule not in RULES or spec["kind"] != "EXPERIMENTAL"):
        raise ValueError("Unknown challenger rule")
    shell = spec
    if rule == "ENTRY_TRANSITION" and spec["entry_type"] == "Volume breakout":
        shell = a.SPEC_BY_ID[parent_id.replace("-volume-", "-baseline-")]
        if any(shell[k] != spec[k] for k in ("cap_bars", "downside_exit", "cooldown_bars", "allowed_regimes", "cost_case")):
            raise ValueError("Entry shell changes more than the trigger")
    step, lag = a.FRAMES[w["frame"]]
    if len(ds) != (w["hi"] - w["start"]) // step:
        raise ValueError("Decision length differs")
    state = a.initial_state()
    actions = []
    for i, (t, watch, reg, volume_breakout, confirm, transition, anti_chase) in enumerate(ds):
        if i % 32 == 0:
            guard()
        if t != w["start"] + i * step:
            raise ValueError("Decision grid differs")
        held = money(state["qty"]) > 0
        if not held:
            blocked = ((rule == "CONFIRMED_TREND" and not confirm)
                       or (rule == "ANTI_CHASE" and not anti_chase)
                       or (rule == "REENTRY_THROTTLE" and state["last_exit"] is not None
                           and t - state["last_exit"] < 10 * step))
            if blocked and watch == "UPSIDE WATCH":
                watch = "NO NEW SETUP"
            if rule == "ENTRY_TRANSITION":
                original = watch == "UPSIDE WATCH" and (spec["entry_type"] != "Volume breakout" or volume_breakout)
                extra = transition and watch != "DOWNSIDE WATCH"
                if original or extra:
                    watch = "UPSIDE WATCH"
                elif watch == "UPSIDE WATCH":
                    watch = "NO NEW SETUP"
        elif rule == "BEARISH_EXIT" and reg == "Bearish" and spec["downside_exit"]:
            watch = "DOWNSIDE WATCH"
        bar = data[t]
        before = state
        state = a.advance_lane(shell, state, bar_open=t, expected_open=t,
                               reference_open=bar[1], reference_close=bar[4], volume=bar[5],
                               source_close=t - step, decision_at=t - step + lag,
                               watch=watch, regime=reg, volume_breakout=volume_breakout,
                               asof=w["hi"] + lag)
        actions.append((state["buys"] - before["buys"]) - (state["sells"] - before["sells"]))
    f.validate_state(shell, state, len(ds), w["start"])
    return {
        "net": state["net"], "gross": state["gross"], "cost": state["total_cost"],
        "drawdown": state["drawdown"], "buys": state["buys"], "closed": state["sells"],
        "wins": state["wins"], "dirty": bool(state["zero_volume_actions"] or state["final_zero_volume"]),
        "action_digest": a.digest(actions),
    }


def _historical_diagnosis(parent, control):
    """Inputs are discovery windows only. The comparison cohort is not read yet."""
    if len(parent) != 2 or len(control) != 2:
        return "INCOMPLETE_DISCOVERY"
    if any(r["dirty"] for r in parent + control):
        return "DATA_QUALITY"
    if any(r["buys"] == 0 for r in parent):
        return "NO_ENTRY"
    if any(money(r["gross"]) <= 0 for r in parent):
        return "NONPOSITIVE_GROSS"
    if any(money(r["net"]) <= 0 for r in parent):
        return "COST_EROSION"
    if any(money(r["drawdown"]) > MAX_DD for r in parent):
        return "DRAWDOWN"
    if sum(r["closed"] for r in parent) < MIN_CLOSED:
        return "LOW_ACTIVITY"
    if any(money(r["net"]) <= money(b["net"]) for r, b in zip(parent, control)):
        return "BENCHMARK_LAG"
    return "NO_ACTIONABLE_DEFECT"


def _forward_diagnosis(row):
    # No adaptation from immature, stale, or zero-trade early mark changes.
    if row["status"] == "SCREEN_MET":
        return "NO_ACTIONABLE_DEFECT"
    if row["status"] == "REVIEW_INSUFFICIENT_EVIDENCE":
        if "volume" in row["risk_flags"]:
            return "DATA_QUALITY"
        if "drawdown" in row["risk_flags"]:
            return "DRAWDOWN"
        return "LOW_ACTIVITY"
    if row["status"] != "SCREEN_NOT_MET":
        return None
    fail = set(row["failed_checks"])
    if "volume" in fail:
        return "DATA_QUALITY"
    if ("net" in fail or "cash" in fail) and row["gross_pct"] is not None and row["gross_pct"] <= 0:
        return "NONPOSITIVE_GROSS"
    if "net" in fail or "cash" in fail:
        return "COST_EROSION"
    if "drawdown" in fail:
        return "DRAWDOWN"
    if "passive" in fail:
        return "BENCHMARK_LAG"
    return None


def freeze_plan(discovery, forward):
    """No comparison results or returns are passed into this function."""
    diagnostics, candidates = [], []
    for asset, frame in f.SCOPES:
        group = prefix(asset, frame)
        keys = [(asset, frame, year) for year in DISCOVERY]
        full = all(key in discovery for key in keys)
        fw = next(q for q in forward["scopes"] if (q["asset"], q["frame"]) == (asset, frame))
        fwrows = {r["lane_id"]: r for r in fw["active"]}
        lookup = {}
        for lane in scope_ids(asset, frame):
            spec = a.SPEC_BY_ID[lane]
            if spec["kind"] != "EXPERIMENTAL":
                continue
            rr = [discovery[k]["parents"][lane] for k in keys] if full else []
            passive = [discovery[k]["parents"][group+"-passive"] for k in keys] if full else []
            hist = _historical_diagnosis(rr, passive)
            obs = _forward_diagnosis(fwrows[lane])
            # Discovery quality / coverage blocks even a mature forward diagnosis.
            if hist in ("INCOMPLETE_DISCOVERY", "DATA_QUALITY") or obs is None:
                chosen, origin = hist, "HISTORICAL_DISCOVERY"
            else:
                chosen, origin = obs, "MATURE_FORWARD_EVIDENCE"
            d = {"lane_id": lane, "asset": asset, "frame": frame, "strategy": spec["strategy"],
                 "policy": spec["policy"], "historical_diagnosis": hist,
                 "forward_status": fwrows[lane]["status"], "diagnosis": chosen,
                 "diagnosis_source": origin}
            diagnostics.append(d)
            lookup[lane] = d
        used = set()
        for family in PARENT_SLOTS:
            # Fixed enumeration, not highest returns, no comparison cohort access.
            found = None
            for policy in POLICY_ORDER:
                lane = f"{group}-{family}-{policy}"
                d = lookup[lane]
                rule = next((r for r in DIAG_RULES[d["diagnosis"]] if r not in used), None)
                if rule:
                    found = (lane, d, rule)
                    break
            if found:
                lane, d, rule = found
                used.add(rule)
                config = {"parent_id": lane, "asset": asset, "frame": frame, "rule": rule,
                          "policy_id": POLICY_ID}
                candidates.append({**config, "candidate_id": a.digest(config),
                                   "diagnosis": d["diagnosis"], "diagnosis_source": d["diagnosis_source"]})
    if len(diagnostics) != 72 or len(candidates) > MAX_CANDIDATES or len({c["candidate_id"] for c in candidates}) != len(candidates):
        raise ValueError("Hypothesis plan bound differs")
    plan = {"policy_id": POLICY_ID, "forward_evidence_id": forward["evidence_id"],
            "discovery_digests": [[*k, discovery[k]["history_digest"]] for k in sorted(discovery)],
            "candidates": candidates}
    return plan, diagnostics


def experiment_key(plan):
    """Identity for future deduplication: not affected by an unchanged rule set
    merely observing a new forward checkpoint. Discovery data digests are bound.
    """
    return a.digest({"policy_id": plan["policy_id"], "discovery_digests": plan["discovery_digests"],
                     "candidate_ids": [c["candidate_id"] for c in plan["candidates"]]})


def _score(candidate, trials, full_batch, earlier):
    asset, frame, parent = candidate["asset"], candidate["frame"], candidate["parent_id"]
    cid = candidate["candidate_id"]
    keys = [(asset, frame, y) for y in (*DISCOVERY, *COMPARISON)]
    valid = [k for k in keys if k in trials and cid in trials[k]["challengers"]]
    out = {**candidate, "verified_windows": len(valid), "disposition": "WITHHELD_INCOMPLETE",
           "failed_checks": ["WITHHELD_INCOMPLETE"], "parent_wins": None, "benchmark_wins": None,
           "mean_parent_delta_pp": None, "worst_drawdown_pct": None,
           "equivalent_to": None, "windows": []}
    passive = prefix(asset, frame) + "-passive"
    for k in valid:
        rr, p, b = trials[k]["challengers"][cid], trials[k]["parents"][parent], trials[k]["parents"][passive]
        with localcontext() as ctx:
            ctx.prec = 80
            out["windows"].append({
                "year": k[2], "cohort": "discovery" if k[2] in DISCOVERY else "comparison",
                "parent_net_pct": shown(pct(money(p["net"]))), "challenger_net_pct": shown(pct(money(rr["net"]))),
                "passive_net_pct": shown(pct(money(b["net"]))), "parent_delta_pp": shown(pct(money(rr["net"])-money(p["net"]))),
                "gross_pct": shown(pct(money(rr["gross"]))), "cost_drag_pp": shown(pct(money(rr["cost"]))),
                "drawdown_pct": shown(money(rr["drawdown"])), "buys": rr["buys"], "closed": rr["closed"],
                "dirty": rr["dirty"], "action_digest": rr["action_digest"],
            })
    if len(valid) != 4:
        return out
    rr = [trials[k]["challengers"][cid] for k in keys]
    pp = [trials[k]["parents"][parent] for k in keys]
    bb = [trials[k]["parents"][passive] for k in keys]
    sig = [r["action_digest"] for r in rr]
    equivalent = next((lane for lane in scope_ids(asset, frame) if
                       sig == [trials[k]["parents"][lane]["action_digest"] for k in keys]), None)
    if equivalent is None:
        equivalent = next((other["candidate_id"] for other in earlier if
                           (other["asset"], other["frame"]) == (asset, frame)
                           and other["verified_windows"] == 4
                           and sig == [w["action_digest"] for w in other["windows"]]), None)
    parent_wins = sum(money(r["net"]) > money(p["net"]) for r, p in zip(rr, pp))
    benchmark_wins = sum(money(r["net"]) > max(Decimal(0), money(b["net"])) for r, b in zip(rr, bb))
    with localcontext() as ctx:
        ctx.prec = 80
        mean_delta = shown(pct(sum(money(r["net"])-money(p["net"]) for r,p in zip(rr,pp))/4))
    dd = max(money(r["drawdown"]) for r in rr)
    failed = []
    checks = (
        ("EQUIVALENT_PATH", equivalent is not None),
        ("NO_ENTRY", any(r["buys"] == 0 for r in rr)),
        ("DATA_QUALITY", any(r["dirty"] for r in rr + pp + bb)),
        ("NONPOSITIVE_GROSS", any(money(r["gross"]) <= 0 for r in rr)),
        ("NONPOSITIVE_NET", any(money(r["net"]) <= 0 for r in rr)),
        ("LOW_ACTIVITY", min(sum(r["closed"] for r in rr[:2]), sum(r["closed"] for r in rr[2:])) < MIN_CLOSED),
        ("PARENT_NOT_BEATEN", parent_wins != 4),
        ("BENCHMARK_LAG", benchmark_wins != 4),
        ("DRAWDOWN", dd > MAX_DD),
    )
    if not full_batch:
        failed.append("WITHHELD_INCOMPLETE")
    failed.extend(k for k, bad in checks if bad)
    out.update(disposition=failed[0] if failed else "REUSED_HISTORY_SCREEN_MET",
               failed_checks=failed, parent_wins=parent_wins, benchmark_wins=benchmark_wins,
               mean_parent_delta_pp=mean_delta, worst_drawdown_pct=shown(dd), equivalent_to=equivalent)
    return out


def run(store, market, *, clock=None, monotonic=time.monotonic, progress=None, access=None,
        planner=None, expected_history=None, prior_candidates=()):
    clock = clock or (lambda: datetime.now(timezone.utc))
    access = access or (lambda: True)
    started = clock(); t0 = monotonic(); gets = 0
    if expected_history is not None:
        keys={(w["asset"],w["frame"],w["year"]) for w in windows()}
        if set(expected_history)!=keys or any(not isinstance(v,str) or not f.HEX.fullmatch(v) for v in expected_history.values()):
            raise ValueError("Expected frozen historical evidence differs")
    if not isinstance(prior_candidates,(list,tuple)) or len(prior_candidates)>48:
        raise ValueError("Prior challenger evidence bound differs")
    if started.tzinfo is None or not access():
        raise ValueError("Research access or clock unavailable")
    ref = market.account_ref()
    raw = store.read(ref)
    forward = e.evaluate(raw, ref, now=clock())
    def guard():
        if not access() or monotonic() - t0 >= TIME_BUDGET:
            raise RuntimeError("Research access or time budget reached")
    def reserve():
        nonlocal gets
        guard()
        if gets >= MAX_GETS:
            raise RuntimeError("Research bar GET budget reached")
        gets += 1
    jobs = windows(); coverage = {}; trials = {}; discovery_data = {}
    def process(w, candidates=None, stored=None):
        key = (w["asset"],w["frame"],w["year"])
        step, lag = a.FRAMES[w["frame"]]
        guard()
        if int(clock().timestamp()) < w["hi"] + lag:
            raise ValueError("Historical window not complete")
        if stored is None:
            bars = f.read_bars(market,*key[:2],w["lo"],w["hi"],reserve)
            ds = decisions(w,bars,guard)
            hd = a.digest([[v if isinstance(v,int) else str(v) for v in bars[t]] for t in sorted(bars)])
            if expected_history is not None and hd!=expected_history[key]:
                raise ValueError("Frozen historical window changed")
            parents = {lane: replay(w,bars,ds,lane,None,guard) for lane in scope_ids(*key[:2])}
            rec = {"history_digest": hd, "parents": parents, "challengers": {}}
        else:
            bars,ds,rec = stored
        if candidates is not None:
            rec = {**rec, "challengers": {c["candidate_id"]: replay(w,bars,ds,c["parent_id"],c["rule"],guard)
                                        for c in candidates if (c["asset"],c["frame"]) == key[:2]}}
        guard()
        return bars,ds,rec

    # Read and diagnose discovery first; hold the bounded data in memory only.
    for i,w in enumerate(jobs[:8]):
        k=(w["asset"],w["frame"],w["year"]);before=gets
        cov={**w,"complete":False,"history_digest":None,"issue":None}
        try:
            bars,ds,rec=process(w)
            trials[k]=rec;discovery_data[k]=(bars,ds,rec)
            cov.update(complete=True,history_digest=rec["history_digest"])
        except Exception:
            cov["issue"]="Discovery history withheld or research budget reached"
        cov["bar_gets"]=gets-before;coverage[k]=cov
        if progress:progress((i+1)/24,f"Discovery · {k[0]} · {k[1]} · {k[2]}")
    plan,diagnostics=(planner or freeze_plan)(trials,forward)
    plan_digest=a.digest(plan)
    if len(plan["candidates"])>MAX_CANDIDATES or plan["policy_id"]!=POLICY_ID:
        raise ValueError("Research plan bound differs")
    candidates=plan["candidates"]

    # Retest frozen challengers on the cached discovery window, no new GETs.
    for i,w in enumerate(jobs[:8]):
        k=(w["asset"],w["frame"],w["year"])
        if k in discovery_data:
            try:
                _,_,trials[k]=process(w,candidates,discovery_data[k])
            except Exception:
                coverage[k].update(complete=False,issue="Discovery challenger replay withheld")
                trials.pop(k,None)
        if progress:progress((9+i)/24,f"Frozen challengers · {k[0]} · {k[1]} · {k[2]}")
    # Only after the plan fingerprint exists can comparison-window reads begin.
    if a.digest(plan)!=plan_digest:
        raise ValueError("Frozen plan changed")
    for i,w in enumerate(jobs[8:]):
        k=(w["asset"],w["frame"],w["year"]);before=gets
        cov={**w,"complete":False,"history_digest":None,"issue":None}
        try:
            _,_,rec=process(w,candidates)
            trials[k]=rec;cov.update(complete=True,history_digest=rec["history_digest"])
        except Exception:
            cov["issue"]="Comparison history or challenger replay withheld"
        cov["bar_gets"]=gets-before;coverage[k]=cov
        if progress:progress((17+i)/24,f"Comparison · {k[0]} · {k[1]} · {k[2]}")
    if not access() or market.account_ref()!=ref or a.digest(plan)!=plan_digest:
        raise ValueError("Research account or frozen plan changed")
    complete=len(trials)==len(jobs) and all(c["complete"] for c in coverage.values())
    results=[]
    for c in candidates:
        results.append(_score(c,trials,complete,[*prior_candidates,*results]))
    qualified=sum(r["disposition"]=="REUSED_HISTORY_SCREEN_MET" for r in results)
    report={
        "version":VERSION,"policy":POLICY,"policy_id":POLICY_ID,"plan":plan,"plan_digest":plan_digest,
        "experiment_key":experiment_key(plan),
        "comparison_evidence_key":a.digest({"experiment_key":experiment_key(plan),
            "windows":[[*k,trials[k]["history_digest"]] for k in sorted(trials)]}) if complete else None,
        "started_at":started.isoformat(),"finished_at":clock().isoformat(),
        "status":"COMPLETE" if complete else "PARTIAL" if trials else "WITHHELD",
        "verified_windows":len(trials),"planned_windows":len(jobs),"bar_gets":gets,
        "forward_context":{"evidence_id":forward["evidence_id"],"status_counts":forward["status_counts"],
                           "current_scopes":forward["current_scopes"],"paper_qualified":forward["paper_qualified"]},
        "diagnostics":diagnostics,"candidates":results,"coverage":list(coverage.values()),
        "research_screen_met":qualified,"portfolio_registrations":0,"database_writes":0,
        "paper_qualified":0,"execution":"DISABLED",
        "next_action":"REPAIR_COVERAGE" if not complete else "REVIEW_REUSED_HISTORY_ONLY" if qualified else "CLOSE_ROUND_NO_SCREEN_PASS",
    }
    return {"report":report,"report_digest":a.digest(report)}


def validate_receipt(receipt):
    # Portable digest detects accidental change, not external authentication.
    if not isinstance(receipt,dict) or set(receipt)!={"report","report_digest"}:
        raise ValueError("Invalid research receipt")
    r=receipt["report"]
    try:
        plan=r["plan"]
        expected={(w["asset"],w["frame"],w["year"]):w for w in windows()}
        coverage={(w["asset"],w["frame"],w["year"]):w for w in r["coverage"]}
        if len(r["coverage"])!=16 or set(coverage)!=set(expected):
            raise ValueError("Research window roster differs")
        for key,w in coverage.items():
            if any(w[k]!=v for k,v in expected[key].items()) or type(w["complete"]) is not bool:
                raise ValueError("Research window identity differs")
            if w["complete"] and not (isinstance(w["history_digest"],str) and f.HEX.fullmatch(w["history_digest"])):
                raise ValueError("Missing verified history digest")
        completed=sum(w["complete"] for w in coverage.values())
        status="COMPLETE" if completed==16 else "PARTIAL" if completed else "WITHHELD"
        expected_evidence=(a.digest({"experiment_key":experiment_key(plan),
            "windows":[[*k,coverage[k]["history_digest"]] for k in sorted(coverage)]}) if status=="COMPLETE" else None)
        if (receipt["report_digest"]!=a.digest(r) or r["version"]!=VERSION or r["policy"]!=POLICY
            or r["policy_id"]!=POLICY_ID or plan["policy_id"]!=POLICY_ID or a.digest(plan)!=r["plan_digest"]
            or r["experiment_key"]!=experiment_key(plan) or r["comparison_evidence_key"]!=expected_evidence
            or r["status"]!=status or r["verified_windows"]!=completed or r["planned_windows"]!=16
            or type(r["bar_gets"]) is not int or not 0<=r["bar_gets"]<=MAX_GETS
            or sum(w["bar_gets"] for w in coverage.values())!=r["bar_gets"]
            or r["execution"]!="DISABLED" or r["paper_qualified"]!=0 or r["database_writes"]!=0
            or r["portfolio_registrations"]!=0 or len(r["diagnostics"])!=72
            or {d["lane_id"] for d in r["diagnostics"]}!={l for l,v in a.SPEC_BY_ID.items() if v["kind"]=="EXPERIMENTAL"}
            or len(r["candidates"])>MAX_CANDIDATES or len(r["candidates"])!=len(plan["candidates"])
            or len({p["candidate_id"] for p in plan["candidates"]})!=len(plan["candidates"])
            or r["research_screen_met"]!=sum(c["disposition"]=="REUSED_HISTORY_SCREEN_MET" for c in r["candidates"])
            or (r["status"]!="COMPLETE" and r["research_screen_met"])):
            raise ValueError("Research receipt differs")
        for c,p in zip(r["candidates"],plan["candidates"]):
            spec=a.SPEC_BY_ID[p["parent_id"]]
            config={k:p[k] for k in ("parent_id","asset","frame","rule","policy_id")}
            if (p["rule"] not in RULES or p["policy_id"]!=POLICY_ID or spec["kind"]!="EXPERIMENTAL"
                or (p["asset"],p["frame"])!=(spec["asset"],spec["frame"])
                or a.digest(config)!=p["candidate_id"] or any(c[k]!=v for k,v in p.items())
                or c["disposition"] not in DISPOSITIONS or c["verified_windows"]!=len(c["windows"])
                or not 0<=c["verified_windows"]<=4):
                raise ValueError("Challenger scope differs")
        return r
    except (KeyError,TypeError,AttributeError,IndexError) as exc:
        raise ValueError("Research receipt shape differs") from exc


def main():
    parser=argparse.ArgumentParser(description="Bounded read-only Step188 challenger research")
    parser.add_argument("--output",required=True)
    args=parser.parse_args()
    if any(os.environ.get(k)!="OFF" for k in ("ALPACA_PAPER_MANUAL_EXECUTION","ALPACA_PAPER_SUPERVISED_EXECUTION")):
        print("Research withheld: legacy order flags must be OFF.")
        return 1
    try:
        store=e.EvaluationStore(os.environ.get("SUPABASE_URL",""),
            os.environ.get("STRATEGY_SHADOW_SUPABASE_KEY") or os.environ.get("SUPABASE_KEY",""))
        market=HistoryMarket(os.environ.get("ALPACA_PAPER_API_KEY",""),os.environ.get("ALPACA_PAPER_SECRET_KEY",""))
        receipt=run(store,market)
        r=validate_receipt(receipt)
        output=Path(args.output)
        output.write_text(json.dumps(receipt,indent=2,sort_keys=True,allow_nan=False),encoding="utf-8")
        print(json.dumps({k:r[k] for k in ("status","verified_windows","planned_windows","bar_gets","research_screen_met",
                                         "paper_qualified","execution","database_writes","next_action","plan_digest")}
                         | {"generated":len(r["candidates"]),"report_digest":receipt["report_digest"]},indent=2))
        return int(r["status"]!="COMPLETE")
    except Exception:
        print("Challenger research unavailable or unverified; no writes to arena or orders attempted.")
        return 1

if __name__=="__main__":
    raise SystemExit(main())
