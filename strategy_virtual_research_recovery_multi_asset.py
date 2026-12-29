"""Step203: bounded autonomous recovery of three registered research cohorts.

Legacy cohorts delegate unchanged to Step194. Expansion only invokes the existing
Step200 worker after the 60-minute nominal grace period and verified overdue
observations. Calendar probing for unseeded equities never infers session dates.
No new registries, resets, broker orders, qualification, retries or dispatch.
"""
from __future__ import annotations

import argparse
from copy import deepcopy
from datetime import timedelta
import json
import os

import strategy_virtual_research_recovery as old
import strategy_virtual_research_intelligence_multi_asset as z

p = z.p
VERSION = "STEP203_UNIFIED_RESEARCH_RECOVERY_V1"
RECOVERY_FLAG = old.RECOVERY_FLAG
CAPTURE_FLAGS = {**old.CAPTURE_FLAGS, "expansion": p.FLAG}
SAFE_MODES = old.SAFE_MODES
OK = old.OK | {"CALENDAR_CHECK_REQUIRED"}
Blocked = old.Blocked


def safe(env):
    return all(env.get(k) == "OFF" for k in
               ("ALPACA_PAPER_MANUAL_EXECUTION", "ALPACA_PAPER_SUPERVISED_EXECUTION"))


def enabled(env):
    return safe(env) and env.get(RECOVERY_FLAG) == "1" and env.get(p.FLAG) == "1"


def read(store, ref, clock):
    raw, reg, groups = p.checked_read(store, ref, clock)
    if reg is None:
        raise Blocked("EXPANSION_NOT_REGISTERED")
    return raw, reg, groups, p.r.parse_time(raw["server_at"])


def health(reg, groups, now):
    return [z.expansion_health(reg, g, now) for g in groups.values()]


def compact(rows):
    return [{k: q[k] for k in ("asset", "asset_class", "frame", "revision", "due",
            "health", "last_observation", "nominal_capture", "last_commit", "quality_hold")}
            for q in rows]


def needs_calendar(reg, rows, asof):
    # Earliest possible session label only establishes when probing may begin;
    # it is NOT evidence that the exchange was open or a bar was due.
    earliest = p.r.parse_time(reg["not_before"]).date()
    return any(q["health"] == "CALENDAR_UNVERIFIED" for q in rows) and asof >= z._nominal(earliest) + z.GRACE


def calendar_health(reg, groups, rows, calendar, asof):
    """Transient read-only provider calendar verification for missing seeds."""
    result = []
    for q in rows:
        g = groups[q["asset"]]
        if q["health"] == "CALENDAR_UNVERIFIED":
            _, obs = p.expected_grid(q["asset"], p.r.parse_time(reg["not_before"]), calendar)
            result.append(z.expansion_health(reg, {**g, "obs_days": obs}, asof))
        else:
            result.append(q)
    return result


class PinnedMarket:
    """At most two actual identities, one calendar and Step200's history budget.

    The initial identity is reused only for the worker's entry; its second
    identity call is a real check immediately before writes. A preflight
    calendar result (including failure) is reused, never fetched twice.
    """
    def __init__(self, market, ref, access):
        self.market, self.ref, self.access = market, ref, access
        self.calls = 0
        self.confirmed = False
        self.calendar_attempted = False
        self.calendar_request = None
        self.calendar_result = None
        self.history = 0
        self.counts = market.counts

    def confirm(self):
        if self.confirmed or self.market.identity() != self.ref:
            raise Blocked("PAPER_IDENTITY_CHANGED")
        self.confirmed = True
        return self.ref

    def identity(self):
        if not self.access():
            raise Blocked("CAPTURE_OR_RECOVERY_DISABLED")
        self.calls += 1
        if self.calls == 1:
            return self.ref
        if self.calls == 2:
            return self.confirm()
        raise Blocked("IDENTITY_BUDGET_EXCEEDED")

    def calendar(self, start, end):
        if not self.access():
            raise Blocked("CAPTURE_OR_RECOVERY_DISABLED")
        if not self.calendar_attempted:
            self.calendar_attempted = True
            self.calendar_request = (start, end)
            try:
                self.calendar_result = self.market.calendar(start, end)
            except p.Error:
                self.calendar_result = None
        if self.calendar_request != (start, end) or self.calendar_result is None:
            raise p.Error("Verified exchange calendar unavailable")
        return deepcopy(self.calendar_result)

    def forward_bars(self, asset, days, token):
        if not self.access():
            raise Blocked("CAPTURE_OR_RECOVERY_DISABLED")
        if self.history >= len(p.r.ASSETS) * p.MAX_PAGES:
            raise Blocked("HISTORY_GET_CAP")
        self.history += 1
        return self.market.forward_bars(asset, days, token)


def reconcile(before, after):
    """Immutable full-prefix and hold continuity (Step200 keeps entire tapes)."""
    delta = 0
    for a, g in before.items():
        new = after[a]
        n = len(g["bars"])
        if len(new["bars"]) < n or new["bars"][:n] != g["bars"]:
            raise Blocked("CHECKPOINT_REGRESSED_OR_CHANGED")
        if g["seed_text"] is not None and (new["seed_text"], new["seed_digest"], new["seed_at"]) != (
                g["seed_text"], g["seed_digest"], g["seed_at"]):
            raise Blocked("SEED_CHANGED")
        if g["hold"] is not None and (new["hold"] != g["hold"] or len(new["bars"]) != n):
            raise Blocked("QUALITY_HOLD_CHANGED")
        if len(new["bars"]) == n and (new["head"] != g["head"] or new["last_commit"] != g["last_commit"]):
            raise Blocked("CHECKPOINT_HEAD_CHANGED")
        delta += len(new["bars"]) - n
    return delta


class PinnedStore:
    """Expose only the normal Step200 read, append, and quality-hold operations."""
    def __init__(self, store, ref, reg, groups, clock, market, access):
        self.store, self.ref, self.reg = store, ref, deepcopy(reg)
        self.groups, self.clock = deepcopy(groups), clock
        self.market, self.access = market, access
        self.attempts = {}
        self.reads = 0

    def read(self, ref):
        if ref != self.ref or not self.access():
            raise Blocked("PAPER_IDENTITY_OR_ACCESS_CHANGED")
        if self.reads >= 2:
            raise Blocked("WORKER_READ_CAP")
        self.reads += 1
        raw, reg, groups, _ = read(self.store, ref, self.clock)
        if reg != self.reg:
            raise Blocked("REGISTRY_CHANGED")
        if self.reads == 1 and groups != self.groups:
            raise Blocked("CHECKPOINT_CHANGED_BEFORE_WORKER")
        reconcile(self.groups, groups)
        return raw

    def guard(self, ref, q, kind):
        if not self.access() or not self.market.confirmed or ref != self.ref:
            raise Blocked("PAPER_IDENTITY_OR_ACCESS_CHANGED")
        asset = q["asset"]
        if asset not in self.groups or asset in self.attempts:
            raise Blocked("SCOPE_ATTEMPT_CAP")
        g = self.groups[asset]
        if g["hold"] or len(g["bars"]) >= p.HORIZON or q["revision"] != len(g["bars"]) or q["head"] != g["head"]:
            raise Blocked("CHECKPOINT_OR_QUALITY_HOLD_CHANGED")
        if kind == "commit":
            if q["state"] != "PREPARED" or not 1 <= len(q["batch"]) <= p.MAX_BATCH:
                raise Blocked("CHECKPOINT_CAP")
        elif q["state"] != "HOLD_REQUIRED" or q["hold_code"] not in p.HOLD_CODES:
            raise Blocked("QUALITY_HOLD_INVALID")
        # Record attempted mutation before delegating: a lost RPC response is
        # never retried here and must be reconciled from persisted evidence.
        self.attempts[asset] = (kind, deepcopy(q))

    def commit(self, ref, q):
        self.guard(ref, q, "commit")
        return self.store.commit(ref, q)

    def hold(self, ref, q):
        self.guard(ref, q, "hold")
        return self.store.hold(ref, q)

    def verified(self, groups):
        bars = holds = 0
        for asset, (kind, q) in self.attempts.items():
            g = groups[asset]
            if kind == "commit":
                n = q["revision"]
                batch = q["batch"]
                if g["bars"][n:n+len(batch)] == [b["bar_text"] for b in batch]:
                    if q["seed_text"] is not None and g["seed_text"] != q["seed_text"]:
                        raise Blocked("ATTEMPT_SEED_READBACK_DIFFERS")
                    # Validated full chain proves every bar's predecessor/head.
                    bars += len(batch)
            else:
                hold = g["hold"]
                if hold and (hold["code"], hold["evidence_digest"], hold["revision"], hold["head"]) == (
                    q["hold_code"], q["evidence_digest"], q["revision"], q["head"]):
                    holds += 1
        return bars, holds


def run_expansion(store, market, *, mode, env=None, clock=z.now_utc):
    env = os.environ if env is None else env
    if mode not in SAFE_MODES:
        raise ValueError("Invalid recovery mode")
    out = dict(version=VERSION, cohort="expansion", mode=mode, status="UNAVAILABLE",
        capture_enabled=env.get(p.FLAG) == "1", recovery_enabled=env.get(RECOVERY_FLAG) == "1",
        grace_minutes=60, before=None, after=None, calendar_verified=None,
        calendar_probe_required=False, worker_called=False, market_gets=0, calendar_gets=0,
        identity_gets=0, database_reads=0, checkpoint_commit_attempts=0, hold_attempts=0,
        independently_verified_receipts=0, verified_hold_writes=0, verified_revision_delta=None,
        worker_scope_results=None, max_checkpoints_per_scope=p.MAX_BATCH, max_market_gets=len(p.r.ASSETS)*p.MAX_PAGES,
        execution="DISABLED", broker_orders=0, paper_qualified=0, registration_writes=0,
        research_reservations=0, workflow_dispatches=0, llm_calls=0)
    pm = ps = None
    def read_count(ref):
        out["database_reads"] += 1
        return read(store, ref, clock)
    try:
        if not safe(env):
            raise Blocked("LEGACY_EXECUTION_FLAGS_NOT_OFF")
        ref = market.identity()
        if not p.r.hex_ok(ref):
            raise Blocked("PAPER_IDENTITY_UNAVAILABLE")
        raw, reg, groups, asof = read_count(ref)
        before = health(reg, groups, asof)
        out.update(as_of=asof.isoformat(), before=compact(before),
                   registered_lanes=len(p.r.SPECS), delayed_before=sum(q["health"] == "DELAYED" for q in before),
                   held_before=sum(q["health"] == "QUALITY_HOLD" for q in before),
                   unknown_due_before=sum(q["due"] is None for q in before))
        probe = needs_calendar(reg, before, asof)
        out["calendar_probe_required"] = probe
        due = bool(out["delayed_before"])
        pm = PinnedMarket(market, ref, lambda: enabled(env))
        # For every no-worker path, recheck actual account identity after the read.
        def finish_without_worker(status, reason=None):
            pm.confirm()
            out["status"] = status
            if reason:
                out["reason"] = reason
            return out

        if not out["capture_enabled"]:
            return finish_without_worker("BLOCKED_CAPTURE_DISABLED" if due or probe else "CAPTURE_PAUSED")
        if not due and not probe:
            return finish_without_worker("REVIEW_REQUIRED" if out["held_before"] else "NO_RECOVERY_NEEDED",
                                         "PERMANENT_QUALITY_HOLD" if out["held_before"] else None)
        if mode == "dry_run":
            return finish_without_worker("READY_TO_RECOVER" if due else "CALENDAR_CHECK_REQUIRED")
        if not enabled(env):
            return finish_without_worker("DISABLED")

        if probe:
            bound = p.r.parse_time(reg["not_before"]).date()
            try:
                calendar = pm.calendar(bound-timedelta(days=100), bound+timedelta(days=320))
                assessed = calendar_health(reg, groups, before, calendar, asof)
                out["calendar_verified"] = True
                out["calendar_probe_health"] = compact(assessed)
                due = due or any(q["health"] == "DELAYED" for q in assessed)
            except (p.Error, ValueError, TypeError):
                out["calendar_verified"] = False
                if not due:
                    return finish_without_worker("REVIEW_REQUIRED", "EXCHANGE_CALENDAR_UNVERIFIED")
            if not due:
                return finish_without_worker("REVIEW_REQUIRED" if out["held_before"] else "NO_RECOVERY_NEEDED",
                                             "PERMANENT_QUALITY_HOLD" if out["held_before"] else None)
        # The unchanged normal worker may also capture other eligible scopes
        # in this cohort, under its own exact calendar/input and batch rules.
        ps = PinnedStore(store, ref, reg, groups, clock, pm, lambda: enabled(env))
        out.update(worker_called=True, independently_verified_receipts=None, verified_hold_writes=None)
        result = None
        try:
            result = p.run(ps, pm, mode="save", clock=clock, access=lambda: enabled(env))
            out["worker_scope_results"] = result["candidates"]
            out["worker_status"] = result["status"]
        except Exception:
            pass  # No retry. Independent final persisted read is mandatory.
        try:
            final, final_reg, final_groups, final_asof = read_count(ref)
            if final_reg != reg:
                raise Blocked("REGISTRY_CHANGED")
            delta = reconcile(groups, final_groups)
            final_rows = {(b["asset"], b["revision"]): b for b in final["checkpoints"]}
            if any(final_rows.get((b["asset"], b["revision"])) != b for b in raw["checkpoints"]):
                raise Blocked("PERSISTED_CHECKPOINT_ROW_CHANGED")
            receipts, holds = ps.verified(final_groups)
            after = health(final_reg, final_groups, final_asof)
            # A verified calendar may prove an unseeded equity has no overdue
            # session (weekend/holiday). Keep persisted health unknown and
            # label any calendar-assisted postcheck separately.
            assessed_after = after
            if needs_calendar(final_reg, after, final_asof) and out["calendar_verified"] is True:
                assessed_after = calendar_health(final_reg, final_groups, after, calendar, final_asof)
                out["calendar_postcheck_health"] = compact(assessed_after)
            remaining = sum(q["health"] == "DELAYED" for q in assessed_after)
            unknown = sum(q["due"] is None for q in after)
            held = sum(q["health"] == "QUALITY_HOLD" for q in after)
            out.update(after=compact(after), after_as_of=final_asof.isoformat(), verified_revision_delta=delta,
                       delayed_after=remaining, held_after=held, unknown_due_after=unknown,
                       independently_verified_receipts=receipts, verified_hold_writes=holds)
            if (result is None or not pm.confirmed or result.get("checkpoint_writes") != receipts
                    or result.get("hold_writes") != holds or result.get("commit_attempts") != len(ps.attempts)):
                out.update(status="RECOVERY_UNCONFIRMED", reason="WORKER_RESULT_UNVERIFIED")
            elif result["status"] == "REVIEW_REQUIRED" or held or out["calendar_verified"] is False:
                out.update(status="REVIEW_REQUIRED", reason="WORKER_WITHHELD_OR_QUALITY_HOLD")
            elif remaining:
                out["status"] = "PARTIAL_BACKLOG" if delta else "NO_PROGRESS"
            elif needs_calendar(final_reg, assessed_after, final_asof):
                out.update(status="REVIEW_REQUIRED", reason="FIRST_CAPTURE_CALENDAR_STILL_UNPERSISTED")
            else:
                out["status"] = "RECOVERED" if delta else "ALREADY_CURRENT"
        except Exception:
            out.update(status="RECOVERY_UNCONFIRMED", reason="POSTCHECK_UNVERIFIED")
        return out
    except Blocked as exc:
        out.update(status="BLOCKED", reason=str(exc))
        return out
    except Exception:
        out.update(status="UNAVAILABLE", reason="PRECHECK_UNVERIFIED")
        return out
    finally:
        out.update(market_gets=market.counts.get("stocks", 0)+market.counts.get("crypto", 0),
                   calendar_gets=market.counts.get("calendar", 0), identity_gets=market.counts.get("identity", 0))
        if ps is not None:
            out["database_reads"] += ps.reads
            out["checkpoint_commit_attempts"] = sum(k=="commit" for k, _ in ps.attempts.values())
            out["hold_attempts"] = sum(k=="hold" for k, _ in ps.attempts.values())


def run(cohort, store, market, *, mode, discovery=None, env=None, clock=z.now_utc):
    if cohort == "expansion":
        return run_expansion(store, market, mode=mode, env=env, clock=clock)
    return {**old.run(cohort, store, market, mode=mode, discovery=discovery, env=env, clock=clock), "version": VERSION}


def summary(out):
    if out["cohort"] != "expansion":
        return old.summary(out).replace("Step 194 · Autonomous research recovery",
                                        "Step 203 · Unified autonomous research recovery")
    def cell(v):
        return "—" if v is None else str(v).replace("|", "/").replace("\n", " ")
    lines = ["# Step 203 · Unified autonomous research recovery", "",
             f"**{out['status']}** · expansion · {out['mode']}", "",
             f"Registered virtual portfolios: {out.get('registered_lanes', '—')}/88 · Observation scopes: {len(out['before'] or [])}/11",
             f"Capture enabled: {out['capture_enabled']} · Recovery enabled: {out['recovery_enabled']} · Grace: {out['grace_minutes']} minutes",
             f"Worker invoked: {out['worker_called']} · Historical bar GETs: {out['market_gets']} · Calendar GETs: {out['calendar_gets']} · Identity GETs: {out['identity_gets']}",
             f"Database reads: {out['database_reads']} · Checkpoint commit attempts: {out['checkpoint_commit_attempts']} · Hold attempts: {out['hold_attempts']}",
             f"Independently verified new observations: {cell(out['independently_verified_receipts'])} · Verified revision advance: {cell(out['verified_revision_delta'])} · Verified new holds: {cell(out['verified_hold_writes'])}",
             f"First-capture calendar probe required: {out['calendar_probe_required']} · Calendar probe verified: {cell(out['calendar_verified'])}", ""]
    if out.get("reason"):
        lines += ["Reason: " + out["reason"], ""]
    for name, label in (("before", "Before · persisted checkpoints"), ("calendar_probe_health", "Transient calendar verification (not persisted)"), ("after", "After · persisted checkpoints"), ("calendar_postcheck_health", "After · transient calendar verification")):
        if name.startswith("calendar_") and name not in out:
            continue
        lines += ["## " + label, ""]
        if out.get(name) is None:
            lines += ["Not evaluated / unavailable.", ""]
            continue
        lines += ["| Asset | Class | Committed | Due | Health | Last observation | Next nominal UTC | Hold reason |",
                  "|---|---|---:|---:|---|---|---|---|"]
        for q in out[name]:
            lines.append("| " + " | ".join(cell(q[k]) for k in ("asset", "asset_class", "revision", "due",
                         "health", "last_observation", "nominal_capture", "quality_hold")) + " |")
        lines.append("")
    lines += ["Actual execution **DISABLED** · 0 broker orders · 0 registrations · 0 research reservations.",
              "", "Dry run never reads a calendar or historical bars and never writes. Recovery may verify a calendar after the earliest possible nominal grace; unknown sessions are not counted as due without validation. The normal Step200 worker may process other eligible scopes in the same invocation.",
              "Maximum three observations per asset per run; no reset, skipped observations, hold clearing or immediate retry. Unresolved backlog is reported for the next scheduled check. GitHub Actions remains the shared scheduler.", ""]
    return "\n".join(lines)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cohort", choices=tuple(CAPTURE_FLAGS), required=True)
    parser.add_argument("--mode", choices=SAFE_MODES, required=True)
    args = parser.parse_args()
    try:
        if not safe(os.environ):
            raise Blocked("LEGACY_EXECUTION_FLAGS_NOT_OFF")
        url = os.environ.get("SUPABASE_URL", "")
        key = os.environ.get("STRATEGY_SHADOW_SUPABASE_KEY") or os.environ.get("SUPABASE_KEY", "")
        creds = (os.environ.get("ALPACA_PAPER_API_KEY", ""), os.environ.get("ALPACA_PAPER_SECRET_KEY", ""))
        if args.cohort == "arena":
            store, market, discovery = old.f.ForwardStore(url, key), old.f.Market(*creds), None
        elif args.cohort == "family":
            store, market, discovery = old.v.FamilyStore(url, key), old.v.FamilyMarket(*creds), old.d.DiscoveryStore(url, key)
        else:
            store, market, discovery = p.Store(url, key), p.Market(*creds, access=lambda: safe(os.environ)), None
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
