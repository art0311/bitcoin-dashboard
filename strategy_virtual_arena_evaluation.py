"""Step 187: deterministic, read-only evaluation of the fixed Step185/186 arena.

Consumes verified durable cumulative checkpoints and the most recent 24 receipts
per scope. Never advances a portfolio, changes a strategy, or submits an order.
A screen pass is a research observation, not statistical proof or paper approval.
"""
from __future__ import annotations

import argparse
from collections import Counter
from datetime import datetime, timezone
from decimal import Decimal, localcontext
import json
import os

import strategy_virtual_arena_core as a
import strategy_virtual_arena_forward as f

VERSION = "STEP187_VIRTUAL_EVALUATION_V1"
MIN_DAYS = 90
MIN_CLOSED = 5
REVIEW_DAYS = 180
MAX_DRAWDOWN = Decimal("20")
MIN_RATIO_DRAWDOWN = Decimal("0.01")
POLICY = {
    "version": VERSION,
    "plan_digest": a.PLAN_DIGEST,
    "minimum_completed_calendar_days": MIN_DAYS,
    "minimum_closed_modeled_trades": MIN_CLOSED,
    "insufficient_evidence_review_days": REVIEW_DAYS,
    "maximum_completed_mark_drawdown_pct": str(MAX_DRAWDOWN),
    "positive_net_and_strictly_above_both_matched_benchmarks": True,
    "no_zero_volume_actions_or_open_zero_volume_mark": True,
    "no_due_completed_bars": True,
    "cost_case": "Original stress (fixed)",
    "authority": "RESEARCH_SCREEN_ONLY",
}
POLICY_ID = a.digest(POLICY)
STATUS_ORDER = (
    "AWAITING_FIRST_BAR", "DATA_PENDING", "EARLY_EVIDENCE",
    "INSUFFICIENT_TRADES", "REVIEW_INSUFFICIENT_EVIDENCE",
    "SCREEN_NOT_MET", "SCREEN_MET",
)
LABELS = {
    "AWAITING_FIRST_BAR": "Awaiting first bar",
    "DATA_PENDING": "Data pending",
    "EARLY_EVIDENCE": "Early evidence",
    "INSUFFICIENT_TRADES": "Insufficient closed trades",
    "REVIEW_INSUFFICIENT_EVIDENCE": "180-day review: insufficient evidence",
    "SCREEN_NOT_MET": "Research screen not met",
    "SCREEN_MET": "Research screen met",
}
REASONS = {
    "duration": "90 completed calendar days",
    "trades": "5 closed modeled trades",
    "net": "Positive modeled net return",
    "cash": "Strictly above cash",
    "passive": "Strictly above matched buy and hold",
    "drawdown": "Maximum completed-mark drawdown ≤20%",
    "volume": "No zero-volume modeled actions / current open zero-volume mark",
    "fresh": "No due completed bars awaiting capture",
}


class EvaluationStore(f.ForwardStore):
    """Only the existing forward READ RPC is callable through this class."""
    def _forward(self, name, args):
        if name != "strategy_virtual_arena_forward_read" or set(args) != {"p_account_ref"}:
            raise ValueError("Evaluation is read only")
        return super()._forward(name, args)

    def initialize(self, *args, **kwargs):
        raise ValueError("Evaluation cannot initialize")

    def commit(self, *args, **kwargs):
        raise ValueError("Evaluation cannot commit")


class PaperIdentity(f.Market):
    """Read-only account identity; no historical market requests in Step187."""
    def _get(self, url):
        if url != f.PAPER_ORIGIN + "/v2/account":
            raise ValueError("Evaluation only reads paper identity")
        return super()._get(url)

    def fetch(self, *args, **kwargs):
        raise ValueError("Evaluation does not fetch market history")


def _pct(amount):
    return amount * 100 / a.CAPITAL


def _number(x):
    # Gates use exact Decimal; six-decimal presentation only. Ratio suppressed
    # below a nontrivial drawdown, avoiding unstable zero/tiny denominators.
    return None if x is None else float(round(x, 6))


def _metrics(s, rev):
    net, gross, cost = (f.money(s[k]) for k in ("net", "gross", "total_cost"))
    dd = f.money(s["drawdown"])
    return {
        "equity_usd": _number(f.money(s["equity"])),
        "net_pct": _number(_pct(net)) if rev else None,
        "gross_pct": _number(_pct(gross)) if rev else None,
        "cost_drag_pp": _number(_pct(cost)) if rev else None,
        "drawdown_pct": _number(dd) if rev else None,
        "return_to_drawdown": _number(_pct(net) / dd) if rev and dd >= MIN_RATIO_DRAWDOWN else None,
        "buys": s["buys"],
        "closed_trades": s["sells"],
        "wins": s["wins"],
        "losses": s["losses"],
        "even": s["even"],
        "closed_win_pct": _number(Decimal(s["wins"]) * 100 / s["sells"]) if s["sells"] else None,
        "realized_usd": _number(f.money(s["realized"])),
        "invested_pct": _number(Decimal(s["invested_bars"]) * 100 / rev) if rev else None,
        "open_position": f.money(s["qty"]) > 0,
        "zero_volume_actions": s["zero_volume_actions"],
        "open_zero_volume_mark": s["final_zero_volume"],
        "cap_exits": s["cap_exits"],
        "downside_exits": s["downside_exits"],
    }


def _recent_regimes(receipts, ids):
    """Mark-to-mark changes by the *known lagged decision label*, not forward
    regime classification. Omit the first retained interval if its predecessor
    is no longer in the bounded read. Display marks are rounded by Step186.
    """
    totals = {lane: {r: Decimal(0) for r in f.REGIMES} for lane in ids}
    counts = dict.fromkeys(f.REGIMES, 0)
    previous = None
    if receipts and receipts[0]["revision"] == 1:
        previous = {lane: a.CAPITAL for lane in ids}
    for row in receipts:
        p = row["payload"]
        marks = {lane: f.money(p["marks"][lane][0]) for lane in ids}
        if previous is not None:
            reg = p["regime"]
            counts[reg] += 1
            for lane in ids:
                totals[lane][reg] += marks[lane] - previous[lane]
        previous = marks
    return {
        "receipt_count": len(receipts),
        "attributed_intervals": sum(counts.values()),
        "counts": counts,
        "net_contribution_pp": {
            lane: {reg: _number(_pct(v)) if counts[reg] else None for reg, v in d.items()}
            for lane, d in totals.items()
        },
    }


def _scope(group, receipts, asof):
    asset, frame = group["asset"], group["frame"]
    step, lag = a.FRAMES[frame]
    rev = group["revision"]
    ids = sorted(group["states"])
    states = group["states"]
    by_strategy = {a.SPEC_BY_ID[lane]["strategy"]: lane for lane in ids
                   if a.SPEC_BY_ID[lane]["kind"] == "BENCHMARK"}
    cash, passive = by_strategy["Cash"], by_strategy["Buy and hold"]
    net_cash, net_passive = (f.money(states[lane]["net"]) for lane in (cash, passive))
    elapsed_seconds = rev * step
    days = Decimal(elapsed_seconds) / 86400
    due = max(0, (asof - lag - group["next_open"]) // step)
    # An evaluation cannot claim bars that are not yet eligible at its as-of.
    if rev and asof < group["next_open"] + lag:
        raise ValueError("Checkpoint extends beyond evaluation time")
    if any(f.epoch(r["committed_at"]) > asof for r in receipts):
        raise ValueError("Forward receipt committed after evaluation time")
    if group["updated_at"] is not None and f.epoch(group["updated_at"]) > asof:
        raise ValueError("Forward checkpoint updated after evaluation time")
    regime = _recent_regimes(receipts, ids)
    rows = []
    for lane in ids:
        s, spec = states[lane], a.SPEC_BY_ID[lane]
        net, dd = f.money(s["net"]), f.money(s["drawdown"])
        m = _metrics(s, rev)
        row = {
            "lane_id": lane, "strategy": spec["strategy"], "policy": spec["policy"],
            "kind": spec["kind"], **m,
            "excess_cash_pp": _number(_pct(net - net_cash)) if rev else None,
            "excess_passive_pp": _number(_pct(net - net_passive)) if rev else None,
            "execution": "DISABLED",
        }
        parent = next((l for l in ids if a.SPEC_BY_ID[l]["strategy"] == spec["strategy"]
                       and a.SPEC_BY_ID[l]["policy"] == "Unfiltered"), None)
        row["excess_unfiltered_pp"] = _number(_pct(net - f.money(states[parent]["net"]))) if rev and parent and parent != lane else None
        if spec["kind"] == "BENCHMARK":
            row.update(status="BENCHMARK", failed_checks=[], risk_flags=[])
        else:
            gates = {
                "duration": elapsed_seconds >= MIN_DAYS * 86400,
                "trades": s["sells"] >= MIN_CLOSED,
                "net": net > 0,
                "cash": net > net_cash,
                "passive": net > net_passive,
                "drawdown": dd <= MAX_DRAWDOWN,
                "volume": s["zero_volume_actions"] == 0 and not s["final_zero_volume"],
                "fresh": due == 0,
            }
            failed = [k for k, passed in gates.items() if not passed]
            # Risk flags are independent of maturity; no immature winner or automatic retirement.
            risk = [k for k in ("drawdown", "volume") if not gates[k]]
            if due:
                status = "DATA_PENDING"
            elif not rev:
                status = "AWAITING_FIRST_BAR"
            elif not gates["duration"]:
                status = "EARLY_EVIDENCE"
            elif not gates["trades"]:
                status = "REVIEW_INSUFFICIENT_EVIDENCE" if elapsed_seconds >= REVIEW_DAYS * 86400 else "INSUFFICIENT_TRADES"
            elif failed:
                status = "SCREEN_NOT_MET"
            else:
                status = "SCREEN_MET"
            row.update(status=status, failed_checks=failed, risk_flags=risk)
        rows.append(row)
    active = [r for r in rows if r["kind"] == "EXPERIMENTAL"]
    # Comparable only within this matched scope. The UI uses a descriptive
    # net-return ordering; never selects a winner or uses rounded return in gates.
    active.sort(key=lambda r: (-f.money(states[r["lane_id"]]["net"]),
                               f.money(states[r["lane_id"]]["drawdown"]), r["lane_id"]))
    counts = Counter(r["status"] for r in active)
    return {
        "asset": asset, "frame": frame, "revision": rev,
        "completed_days": _number(days),
        "first_open": f.stamp(group["first_open"]),
        "next_open": f.stamp(group["next_open"]),
        "latest_close": f.stamp(group["next_open"]) if rev else None,
        "last_commit": receipts[-1]["committed_at"] if receipts else None,
        "head": group["head"],
        "due_bars": due,
        "data_status": "DATA_PENDING" if due else "CURRENT" if rev else "AWAITING_FIRST_BAR",
        "status_counts": {s: counts[s] for s in STATUS_ORDER},
        "risk_flagged": sum(bool(r["risk_flags"]) for r in active),
        "active": active,
        "benchmarks": [next(r for r in rows if r["lane_id"] == l) for l in (passive, cash)],
        "recent_regimes": regime,
    }


def evaluate(raw, account_ref, *, now=None):
    """Pure evaluation; validates the existing snapshot before deriving output."""
    now = now or datetime.now(timezone.utc)
    if not isinstance(now, datetime) or now.tzinfo is None:
        raise ValueError("Evaluation requires a zoned clock")
    asof = int(now.timestamp())
    raw = f.validate_forward(raw, account_ref)
    if raw["genesis"]["code"] != "READY":
        raise ValueError("Initialize fixed arena before evaluation")
    if int(a.parse_stamp(raw["genesis"]["registry"]["created_at"]).timestamp()) > asof:
        raise ValueError("Genesis created after evaluation time")
    groups = f.groups_from(raw)
    with localcontext() as ctx:
        ctx.prec = 80
        scopes = []
        for key in f.SCOPES:
            recent = sorted((r for r in raw["recent"] if (r["asset"], r["frame"]) == key),
                            key=lambda r: r["revision"])
            scopes.append(_scope(groups[key], recent, asof))
    status = {s: sum(q["status_counts"][s] for q in scopes) for s in STATUS_ORDER}
    if sum(status.values()) != 72 or sum(len(q["benchmarks"]) for q in scopes) != 8:
        raise ValueError("Evaluation roster differs")
    # Stable evidence fingerprint, not a persisted attestation: changes if a
    # checkpoint or its overdue count changes, even when the UI is cached.
    identity = {
        "policy_id": POLICY_ID, "plan_digest": a.PLAN_DIGEST,
        "genesis_digest": a.digest(raw["genesis"]),
        "scopes": [[q["asset"], q["frame"], q["revision"], q["head"], q["due_bars"]] for q in scopes],
    }
    return {
        "version": VERSION, "policy_id": POLICY_ID, "evidence_id": a.digest(identity),
        "as_of": f.stamp(asof), "policy": dict(POLICY),
        "status_counts": status,
        "risk_flagged": sum(q["risk_flagged"] for q in scopes),
        "current_scopes": sum(q["data_status"] == "CURRENT" for q in scopes),
        "due_scopes": sum(q["due_bars"] > 0 for q in scopes),
        "scopes": scopes,
        "paper_qualified": 0, "execution": "DISABLED",
    }


def compact_report(report):
    """Bounded workflow log, no account identity, credentials or raw OHLC history."""
    return {
        k: report[k] for k in ("version", "policy_id", "evidence_id", "as_of", "status_counts",
                                "risk_flagged", "current_scopes", "due_scopes", "paper_qualified", "execution")
    } | {
        "scope_results": [
            {**{k: q[k] for k in ("asset", "frame", "revision", "completed_days", "data_status",
                                    "due_bars", "status_counts", "risk_flagged", "head")},
             "benchmarks": [{k: r[k] for k in ("lane_id", "net_pct", "drawdown_pct")} for r in q["benchmarks"]],
             "candidates": [
                 {k: r[k] for k in ("lane_id", "status", "net_pct", "excess_passive_pp", "drawdown_pct",
                                     "closed_trades", "failed_checks", "risk_flags")} for r in q["active"]
             ]} for q in report["scopes"]
        ],
        "market_history_gets": 0,
        "database_writes": 0,
        "qualification": "Research screen only; no strategy promotion",
    }


def run(store, identity, *, now=None):
    ref = identity.account_ref()
    raw = store.read(ref)
    if identity.account_ref() != ref:
        raise ValueError("Paper account changed")
    # Read completion time, not start time; committed_at may advance mid-read.
    return evaluate(raw, ref, now=now or datetime.now(timezone.utc))


def main():
    parser = argparse.ArgumentParser(description="Evaluate persisted virtual research without writes")
    parser.add_argument("--mode", choices=("read_only",), default="read_only")
    parser.parse_args()
    if any(os.environ.get(k) != "OFF" for k in ("ALPACA_PAPER_MANUAL_EXECUTION", "ALPACA_PAPER_SUPERVISED_EXECUTION")):
        print("Virtual evaluation withheld: legacy execution flags must be OFF.")
        return 1
    try:
        store = EvaluationStore(os.environ.get("SUPABASE_URL", ""),
                                os.environ.get("STRATEGY_SHADOW_SUPABASE_KEY") or os.environ.get("SUPABASE_KEY", ""))
        identity = PaperIdentity(os.environ.get("ALPACA_PAPER_API_KEY", ""),
                                 os.environ.get("ALPACA_PAPER_SECRET_KEY", ""))
        result = compact_report(run(store, identity))
        print(json.dumps(result, separators=(",", ":"), allow_nan=False))
        return 0
    except Exception:
        print("Virtual evaluation unavailable or unverified; no writes or orders attempted.")
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
