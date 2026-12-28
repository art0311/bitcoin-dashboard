"""Step194: bounded recovery of already-registered virtual checkpoints.

No broker orders, registration, strategy changes, research reservations, new
tables, dispatches or retries. Each job uses its existing frozen worker once,
under the same GitHub concurrency group and existing database CAS/receipt rules.
Dry run only inspects persisted evidence; even an overdue scope never writes.
"""
from __future__ import annotations

import argparse
from collections import Counter
from datetime import timedelta
import json
import os

import strategy_virtual_arena_core as a
import strategy_virtual_arena_forward as f
import strategy_virtual_arena_evaluation as e
import strategy_virtual_family_discovery as d
import strategy_virtual_family_forward as v
import strategy_virtual_research_intelligence as i

VERSION = "STEP194_RESEARCH_RECOVERY_V1"
RECOVERY_FLAG = "STRATEGY_VIRTUAL_RECOVERY_ENABLED"
CAPTURE_FLAGS = {"arena": "STRATEGY_VIRTUAL_ARENA_CAPTURE", "family": v.CAPTURE_FLAG}
SAFE_MODES = ("dry_run", "recover")
OK = {"NO_RECOVERY_NEEDED", "CAPTURE_PAUSED", "READY_TO_RECOVER", "RECOVERED",
      "ALREADY_CURRENT", "DISABLED"}


class Blocked(ValueError):
    """Operator-readable fixed codes only."""


def require_flags(cohort, env):
    if any(env.get(k) != "OFF" for k in (
        "ALPACA_PAPER_MANUAL_EXECUTION", "ALPACA_PAPER_SUPERVISED_EXECUTION"
    )):
        raise Blocked("LEGACY_EXECUTION_FLAGS_NOT_OFF")
    if cohort not in CAPTURE_FLAGS:
        raise Blocked("UNKNOWN_COHORT")


def snapshot_clock(raw, begin, end):
    if end < begin:
        raise Blocked("CLOCK_MOVED_BACKWARD")
    if "server_at" in raw:
        server = a.parse_stamp(raw["server_at"])
        tolerance = timedelta(seconds=i.CLOCK_TOLERANCE)
        if not begin - tolerance <= server <= end + tolerance:
            raise Blocked("SOURCE_CLOCK_OUTSIDE_BOUND")
        return server
    return end


def key_for(cohort, g):
    return (g["asset"], g["frame"]) if cohort == "arena" else (g["frame"],)


def registry(cohort, raw):
    if cohort == "arena":
        if raw["genesis"]["code"] != "READY":
            raise Blocked("ORIGINAL_ARENA_NOT_INITIALIZED")
        return raw["genesis"]
    if raw["registry"] is None:
        raise Blocked("FAMILY_ARENA_NOT_INITIALIZED")
    if not raw["source_ready"]:
        raise Blocked("FAMILY_DISCOVERY_SOURCE_UNAVAILABLE")
    return raw["registry"]


def validated_read(cohort, store, ref, clock):
    begin = i.utc(clock())
    raw = store.read(ref)
    (f.validate_forward if cohort == "arena" else v.validate_snapshot)(raw, ref)
    end = i.utc(clock())
    asof = snapshot_clock(raw, begin, end)
    identity = a.digest(registry(cohort, raw))
    if cohort == "arena":
        # Exact Step187 chronology and roster checks, in addition to receipts.
        ev = e.evaluate(raw, ref, now=asof)
        health = [i._health("arena", q["asset"], q["frame"], q["revision"],
                  f.epoch(q["first_open"]), q["last_commit"], q["head"],
                  int(asof.timestamp())) for q in ev["scopes"]]
    else:
        ev = v.evaluate(raw)
        health = [i._health("family", "BTC + ETH", q["frame"], q["revision"],
                  q["first_open"], q["updated_at"], q["head"],
                  int(asof.timestamp()), q["max_revision"]) for q in ev["scopes"]]
    expected = set(f.SCOPES) if cohort == "arena" else {(frame,) for frame in a.FRAMES}
    if len(health) != len(expected) or {key_for(cohort, q) for q in health} != expected:
        raise Blocked("SCOPE_ROSTER_DIFFERS")
    return raw, identity, asof, health


def verify_discovery(discovery, raw, ref, clock):
    begin = i.utc(clock())
    source = discovery.read(ref)
    d.validate_memory(source, ref)
    snapshot_clock(source, begin, i.utc(clock()))
    row = source["row"]
    if not source["registered"] or row is None or row["status"] != "COMPLETE":
        raise Blocked("FAMILY_DISCOVERY_SOURCE_UNAVAILABLE")
    obj, report = d.read_receipt(row["receipt_text"])
    if (obj["report_digest"] != raw["registry"]["source_digest"]
            or report["verified_windows"] != 16 or report["historical_screen_met"] != 0):
        raise Blocked("FAMILY_DISCOVERY_SOURCE_MISMATCH")


class PinnedMarket:
    """Expose only the worker's identity and approved bounded bars interface."""
    def __init__(self, market, ref, max_gets):
        self.market, self.ref, self.max_gets = market, ref, max_gets
        self.gets = 0

    def account_ref(self):
        if self.market.account_ref() != self.ref:
            raise Blocked("PAPER_IDENTITY_CHANGED")
        return self.ref

    def fetch(self, asset, frame, lo, hi, token):
        if self.gets >= self.max_gets:
            raise Blocked("MARKET_GET_CAP")
        self.gets += 1
        return self.market.fetch(asset, frame, lo, hi, token)


class PinnedStore:
    """No initialization or other RPC surface exposed to a recovery worker."""
    def __init__(self, cohort, store, ref, identity, clock, env):
        self.cohort, self.store, self.ref, self.identity = cohort, store, ref, identity
        self.clock, self.env = clock, env
        self.cap = f.MAX_SCOPE_BARS if cohort == "arena" else v.MAX_PER_FRAME
        self.attempts = Counter()
        self.responses = Counter()

    def read(self, ref):
        if ref != self.ref:
            raise Blocked("PAPER_IDENTITY_CHANGED")
        raw, identity, _, _ = validated_read(self.cohort, self.store, ref, self.clock)
        if identity != self.identity:
            raise Blocked("REGISTRY_CHANGED")
        return raw

    def initialize(self, *args, **kwargs):
        raise Blocked("RECOVERY_CANNOT_INITIALIZE")

    def commit(self, ref, group, payload, states):
        require_flags(self.cohort, self.env)
        if self.env.get(RECOVERY_FLAG) != "1" or self.env.get(CAPTURE_FLAGS[self.cohort]) != "1":
            raise Blocked("CAPTURE_OR_RECOVERY_DISABLED")
        if ref != self.ref:
            raise Blocked("PAPER_IDENTITY_CHANGED")
        key = key_for(self.cohort, group)
        allowed = set(f.SCOPES) if self.cohort == "arena" else {(frame,) for frame in a.FRAMES}
        if key not in allowed or self.attempts[key] >= self.cap:
            raise Blocked("CHECKPOINT_CAP")
        self.attempts[key] += 1
        result = self.store.commit(ref, group, payload, states)
        code = result.get("code")
        if code in ("RECORDED", "ALREADY_RECORDED"):
            self.responses[code] += 1
        return result


def compact(rows):
    return [{k: q[k] for k in ("asset", "frame", "revision", "due", "health",
                              "latest_close", "nominal_capture", "last_commit")} for q in rows]


def reconcile(cohort, before, after, raw):
    """Verify monotone cursor continuity across the recovery read interval."""
    old = {key_for(cohort, q): q for q in before}
    delta = 0
    for q in after:
        key = key_for(cohort, q)
        prior = old[key]
        n = q["revision"] - prior["revision"]
        if q["first_open"] != prior["first_open"] or n < 0:
            raise Blocked("CHECKPOINT_REGRESSED")
        if not n:
            if q["head"] != prior["head"]:
                raise Blocked("CHECKPOINT_HEAD_CHANGED")
        else:
            anchor = next((r for r in raw["recent"] if key_for(cohort, r) == key
                           and r["revision"] == prior["revision"] + 1), None)
            if anchor is None or anchor["payload"]["previous_head"] != prior["head"]:
                raise Blocked("CHECKPOINT_CONTINUITY_UNCONFIRMED")
        delta += n
    return delta


def run(cohort, store, market, *, mode, discovery=None, env=None, clock=i.now_utc):
    env = os.environ if env is None else env
    if mode not in SAFE_MODES:
        raise ValueError("Invalid recovery mode")
    out = dict(version=VERSION, cohort=cohort, mode=mode, status="UNAVAILABLE",
               capture_enabled=env.get(CAPTURE_FLAGS.get(cohort, "")) == "1",
               recovery_enabled=env.get(RECOVERY_FLAG) == "1",
               grace_minutes=i.SCHEDULE_GRACE_SECONDS // 60, before=None, after=None,
               worker_called=False, market_gets=0, checkpoint_commit_attempts=0,
               recorded_responses=0, already_recorded_responses=0,
               independently_verified_receipts=0, verified_revision_delta=None,
               worker_scope_results=None, registration_writes=0, research_reservations=0,
               execution="DISABLED", broker_orders=0, paper_qualified=0)
    try:
        require_flags(cohort, env)
        ref = market.account_ref()
        if not isinstance(ref, str) or not a.REF.fullmatch(ref):
            raise Blocked("PAPER_IDENTITY_UNAVAILABLE")
        pm = PinnedMarket(market, ref, f.MAX_MARKET_GETS if cohort == "arena" else v.MAX_GETS)
        raw, identity, asof, before = validated_read(cohort, store, ref, clock)
        if cohort == "family":
            verify_discovery(discovery, raw, ref, clock)
        pm.account_ref()
        out.update(as_of=asof.isoformat(), before=compact(before),
                   delayed_before=sum(q["health"] == "DELAYED" for q in before),
                   max_checkpoints_per_scope=f.MAX_SCOPE_BARS if cohort == "arena" else v.MAX_PER_FRAME,
                   max_market_gets=f.MAX_MARKET_GETS if cohort == "arena" else v.MAX_GETS)
        if cohort == "arena" and any(q["revision"] == f.MAX_REVISION and q["due"] for q in before):
            raise Blocked("ORIGINAL_CURSOR_LIMIT_REQUIRES_REVIEW")
        if not out["capture_enabled"]:
            out["status"] = "BLOCKED_CAPTURE_DISABLED" if out["delayed_before"] else "CAPTURE_PAUSED"
            return out
        if not out["delayed_before"]:
            out["status"] = "NO_RECOVERY_NEEDED"
            return out
        if mode == "dry_run":
            out["status"] = "READY_TO_RECOVER"
            return out
        if not out["recovery_enabled"]:
            out["status"] = "DISABLED"
            return out
    except Blocked as exc:
        out.update(status="BLOCKED", reason=str(exc))
        return out
    except Exception:
        out.update(status="UNAVAILABLE", reason="PRECHECK_UNVERIFIED")
        return out

    # No automatic loop or retries: the frozen worker may also process other
    # eligible scopes in this cohort, using its original bounded rules.
    ps = PinnedStore(cohort, store, ref, identity, clock, env)
    result = None
    out.update(worker_called=True, independently_verified_receipts=None)
    try:
        pm.account_ref()
        if cohort == "arena":
            result = f.run(ps, pm, mode="save", now=i.utc(clock()))
        else:
            # Never allow the forward worker to register a missing family.
            result = v.run(ps, None, pm, mode="save", allow_initialize=False)
        out["independently_verified_receipts"] = result["independently_verified_receipts"]
        out["worker_scope_results"] = result["scope_results"]
    except Exception:
        pass  # One independent read remains mandatory even after an exception.
    finally:
        out.update(market_gets=pm.gets, checkpoint_commit_attempts=sum(ps.attempts.values()),
                   recorded_responses=ps.responses["RECORDED"],
                   already_recorded_responses=ps.responses["ALREADY_RECORDED"])
    try:
        final, final_identity, final_asof, after = validated_read(cohort, store, ref, clock)
        if final_identity != identity:
            raise Blocked("REGISTRY_CHANGED")
        if cohort == "family":
            verify_discovery(discovery, final, ref, clock)
        pm.account_ref()
        delta = reconcile(cohort, before, after, final)
        remaining = sum(q["health"] == "DELAYED" for q in after)
        out.update(after=compact(after), after_as_of=final_asof.isoformat(),
                   delayed_after=remaining, verified_revision_delta=delta)
        if result is None:
            out.update(status="RECOVERY_UNCONFIRMED", reason="WORKER_RESULT_UNVERIFIED")
        elif result.get("incomplete"):
            out.update(status="INCOMPLETE", reason="WORKER_WITHHELD_OR_UNCONFIRMED")
        elif cohort == "arena" and any(q["revision"] == f.MAX_REVISION and q["due"] for q in after):
            out.update(status="BLOCKED", reason="ORIGINAL_CURSOR_LIMIT_REQUIRES_REVIEW")
        elif remaining:
            out["status"] = "PARTIAL_BACKLOG" if delta else "NO_PROGRESS"
        else:
            out["status"] = "RECOVERED" if delta else "ALREADY_CURRENT"
    except Exception:
        out.update(status="RECOVERY_UNCONFIRMED", reason="POSTCHECK_UNVERIFIED")
    return out


def summary(out):
    lines = ["# Step 194 · Autonomous research recovery", "",
             f'**{out["status"]}** · {out["cohort"]} · {out["mode"]}', "",
             f'Capture enabled: {out["capture_enabled"]} · Recovery enabled: {out["recovery_enabled"]} · '
             f'Grace: {out["grace_minutes"]} minutes', "",
             f'Worker invoked: {out["worker_called"]} · Historical bar GETs: {out["market_gets"]} · '
             f'Checkpoint commit attempts: {out["checkpoint_commit_attempts"]}', "",
             f'Independently verified worker receipts: {out["independently_verified_receipts"]} · '
             f'Verified revision advance: {out["verified_revision_delta"]}', ""]
    if out.get("reason"):
        lines.extend(["Reason: " + out["reason"], ""])
    for stage in ("before", "after"):
        lines.extend(["## " + stage.title() + " · persisted checkpoints", ""])
        if out[stage] is None:
            lines.extend(["Not evaluated / unavailable.", ""])
            continue
        lines.extend(["| Asset | Frame | Committed | Due | Health | Latest close UTC |",
                      "|---|---|---:|---:|---|---|"])
        for q in out[stage]:
            lines.append(f'| {q["asset"]} | {q["frame"]} | {q["revision"]} | {q["due"]} | '
                         f'{q["health"]} | {q["latest_close"] or "—"} |')
        lines.append("")
    lines.extend(["Actual execution **DISABLED** · 0 broker orders · 0 registrations · 0 research reservations.",
                  "", "No-op/dry run does not read historical bars or commit checkpoints. "
                  "Recovery invokes only the existing bounded virtual worker once; no skipped bars, "
                  "no reset, no automatic retry. Remaining backlog is reported for the next run. "
                  "The scheduler shares GitHub Actions infrastructure, not an independent uptime guarantee."])
    return "\n".join(lines) + "\n"


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--cohort", choices=tuple(CAPTURE_FLAGS), required=True)
    p.add_argument("--mode", choices=SAFE_MODES, required=True)
    args = p.parse_args()
    try:
        require_flags(args.cohort, os.environ)
        url = os.environ.get("SUPABASE_URL", "")
        key = os.environ.get("STRATEGY_SHADOW_SUPABASE_KEY") or os.environ.get("SUPABASE_KEY", "")
        creds = (os.environ.get("ALPACA_PAPER_API_KEY", ""), os.environ.get("ALPACA_PAPER_SECRET_KEY", ""))
        if args.cohort == "arena":
            store, market, discovery = f.ForwardStore(url, key), f.Market(*creds), None
        else:
            store, market, discovery = v.FamilyStore(url, key), v.FamilyMarket(*creds), d.DiscoveryStore(url, key)
        out = run(args.cohort, store, market, mode=args.mode, discovery=discovery)
        print(json.dumps(out, indent=2, allow_nan=False))
        if os.environ.get("GITHUB_STEP_SUMMARY"):
            with open(os.environ["GITHUB_STEP_SUMMARY"], "a", encoding="utf-8") as fp:
                fp.write(summary(out))
        return int(out["status"] not in OK)
    except Exception:
        print("Recovery configuration or report unavailable. No further attempt; inspect persisted checkpoints.")
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
