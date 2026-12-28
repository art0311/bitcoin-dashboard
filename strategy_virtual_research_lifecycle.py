"""Step196: lifecycle intelligence + bounded human research review journal.

Reads existing Step195 verified evidence. Only an explicitly requested review of
a currently review-ready frozen lane can append one research-only record. SQL
independently verifies the exact live checkpoint, screen predicates and budget.
No paper approval, broker orders, portfolio changes, strategy disabling, automatic
retirement, scheduled writes, optimization or market-history requests.
"""
from __future__ import annotations

from collections import Counter
from datetime import timedelta
from decimal import Decimal
from urllib.parse import urlsplit
from urllib.request import Request, build_opener
import json

import strategy_virtual_research_evidence as z

i = z.i
a = i.a
f = i.f
v = i.v
VERSION = "STEP196_RESEARCH_LIFECYCLE_V1"
POLICY_ID = z.POLICY_ID
MAX_PER_LANE = 3
MAX_ROWS = 96 * MAX_PER_LANE
MAX_BYTES = 1024 * 1024
AUTHORITY = "RESEARCH_REVIEW_ONLY"
DECISIONS = {
    "FURTHER_RESEARCH": "Document further research",
    "DEFER_REVIEW": "Defer research review",
    "CLOSE_REVIEW": "Close this research review",
}
REASONS = {
    "INDEPENDENT_EVIDENCE": "Additional independent evidence needed",
    "COST_OR_EXECUTION": "Cost / execution assumptions need review",
    "ROBUSTNESS_OR_RISK": "Robustness / risk needs review",
    "RESEARCH_PRIORITY": "Research priority decision",
    "OTHER_RESEARCH": "Other research consideration",
}
STATES = {
    "NOT_YET_ELIGIBLE": "Not yet eligible",
    "REVIEW_PENDING": "Awaiting human review",
    "NEW_CHECKPOINT_REVIEW_AVAILABLE": "New checkpoint available for review",
    "RECORDED_CURRENT": "Review recorded for current checkpoint",
    "HISTORICAL_REVIEW_ONLY": "Prior review; not currently eligible",
    "REVIEW_LIMIT_REACHED": "Review record limit reached",
    "PROVENANCE_WITHHELD": "Review provenance withheld",
    "SNAPSHOT_BEHIND_REVIEW": "Refresh: review is newer than snapshot",
}
ROW_FIELDS = {
    "cohort", "lane_id", "asset", "frame", "slot", "first_open", "revision",
    "head", "evidence_id", "policy_id", "decision", "reason", "metrics",
    "recorded_at", "authority",
}
METRIC_FIELDS = {"net", "gross", "drawdown", "closed_trades", "cash_net",
                 "passive_net", "baseline_net", "volume_clean"}


def spec_for(cohort, lane):
    if cohort not in z.NAMES or not isinstance(lane, str):
        raise ValueError("Invalid research lane")
    spec = (a.SPEC_BY_ID if cohort == "arena" else v.SPECS).get(lane)
    if spec is None or spec["kind"] != "EXPERIMENTAL":
        raise ValueError("Review is limited to experimental frozen lanes")
    return spec


def checkpoint_identity(cohort, asset, frame, first, rev, head):
    return a.digest([cohort, asset if cohort == "arena" else "BTC + ETH",
                     frame, f.stamp(first), rev, head])


def validate_ledger(raw, ref):
    if (not isinstance(ref, str) or not a.REF.fullmatch(ref)
            or not isinstance(raw, dict) or set(raw) != {"registered", "policy_id", "server_at", "rows"}
            or type(raw["registered"]) is not bool or raw["policy_id"] != POLICY_ID
            or not isinstance(raw["rows"], list) or len(raw["rows"]) > MAX_ROWS):
        raise ValueError("Invalid review ledger")
    server = a.parse_stamp(raw["server_at"])
    if raw["rows"] and not raw["registered"]:
        raise ValueError("Reviews without registered arena")
    histories = {}
    for row in raw["rows"]:
        if not isinstance(row, dict) or set(row) != ROW_FIELDS:
            raise ValueError("Invalid review row")
        cohort, lane = row["cohort"], row["lane_id"]
        spec = spec_for(cohort, lane)
        rev, first, slot = row["revision"], row["first_open"], row["slot"]
        frame = row["frame"]
        if (row["asset"], frame) != (spec["asset"], spec["frame"]):
            raise ValueError("Review scope differs")
        step, lag = a.FRAMES[frame]
        if (type(rev) is not int or not 1 <= rev <= f.MAX_REVISION
                or type(first) is not int or first <= 0 or first % step
                or rev * step < z.MIN_DAYS[cohort] * 86400
                or (cohort == "family" and rev != v.MAX_REV[frame])
                or type(slot) is not int or not 1 <= slot <= MAX_PER_LANE
                or any(not isinstance(row[k], str) or not a.REF.fullmatch(row[k]) for k in ("head", "evidence_id"))
                or row["policy_id"] != POLICY_ID or row["authority"] != AUTHORITY
                or row["decision"] not in DECISIONS or row["reason"] not in REASONS):
            raise ValueError("Review row bounds differ")
        recorded = a.parse_stamp(row["recorded_at"])
        if recorded > server or recorded.timestamp() < first + rev * step + lag:
            raise ValueError("Review chronology differs")
        m = row["metrics"]
        if (not isinstance(m, dict) or set(m) != METRIC_FIELDS
                or type(m["closed_trades"]) is not int or not z.MIN_TRADES[cohort] <= m["closed_trades"] <= rev
                or m["volume_clean"] is not True):
            raise ValueError("Review metric shape differs")
        net, gross, dd, cash, passive = (f.money(m[k]) for k in ("net", "gross", "drawdown", "cash_net", "passive_net"))
        if not (net > max(Decimal(0), cash, passive) and 0 <= dd <= (i.e.MAX_DRAWDOWN if cohort == "arena" else v.MAX_DD)):
            raise ValueError("Recorded review did not meet research screen")
        if cohort == "arena":
            if m["baseline_net"] is not None:
                raise ValueError("Unexpected original baseline metric")
        elif not (gross > 0 and net > f.money(m["baseline_net"])):
            raise ValueError("Family review did not meet research screen")
        histories.setdefault((cohort, lane), []).append(row)
    for rows in histories.values():
        rows.sort(key=lambda r: r["slot"])
        if ([r["slot"] for r in rows] != list(range(1, len(rows) + 1))
                or len({r["first_open"] for r in rows}) != 1
                or any(x["revision"] >= y["revision"] or a.parse_stamp(x["recorded_at"]) > a.parse_stamp(y["recorded_at"])
                       for x, y in zip(rows, rows[1:]))):
            raise ValueError("Review history is not contiguous and monotone")
    return raw


class ReviewStore:
    READ = "strategy_virtual_research_lifecycle_read"
    RECORD = "strategy_virtual_research_lifecycle_record"

    def __init__(self, url, key):
        u = urlsplit(str(url).strip())
        if u.scheme != "https" or not u.hostname or u.username or u.password or u.query or u.fragment or u.path not in ("", "/") or not key:
            raise ValueError("Invalid server-only review configuration")
        self._base = str(url).strip().rstrip("/") + "/rest/v1/rpc/"
        self._headers = {"apikey": str(key), "Content-Type": "application/json", "Accept": "application/json"}
        if not str(key).startswith("sb_"):
            self._headers["Authorization"] = "Bearer " + str(key)

    def _call(self, name, args):
        fields = ({"p_account_ref"} if name == self.READ else
                  {"p_account_ref", "p_cohort", "p_lane_id", "p_first_open", "p_revision",
                   "p_head", "p_evidence_id", "p_decision", "p_reason"})
        if name not in (self.READ, self.RECORD) or set(args) != fields or not isinstance(args["p_account_ref"], str) or not a.REF.fullmatch(args["p_account_ref"]):
            raise ValueError("Forbidden review RPC")
        try:
            url = self._base + name
            body = json.dumps(args, separators=(",", ":"), allow_nan=False).encode()
            if len(body) > 2048:
                raise ValueError("Review request exceeds bound")
            req = Request(url, data=body, headers=self._headers, method="POST")
            with build_opener(a.NoRedirect()).open(req, timeout=15) as res:
                if res.geturl() != url:
                    raise ValueError("Review redirect refused")
                data = res.read(MAX_BYTES + 1)
            if len(data) > MAX_BYTES:
                raise ValueError("Review response exceeds bound")
            raw = json.loads(data, object_pairs_hook=i._pairs, parse_constant=i._constant)
            if not isinstance(raw, dict):
                raise ValueError("Invalid review response")
            return raw
        except Exception:
            raise RuntimeError("Review RPC unavailable or unconfirmed. Refresh before any retry.") from None

    def read(self, ref):
        return validate_ledger(self._call(self.READ, {"p_account_ref": ref}), ref)

    def record(self, ref, candidate, decision, reason, evidence_id):
        spec_for(candidate["cohort"], candidate["lane_id"])
        if decision not in DECISIONS or reason not in REASONS or not a.REF.fullmatch(evidence_id):
            raise ValueError("Invalid research review decision")
        args = {"p_account_ref": ref, "p_cohort": candidate["cohort"], "p_lane_id": candidate["lane_id"],
                "p_first_open": candidate["first_open"], "p_revision": candidate["revision"],
                "p_head": candidate["head"], "p_evidence_id": evidence_id, "p_decision": decision, "p_reason": reason}
        result = self._call(self.RECORD, args)
        if result.get("code") in ("RECORDED", "ALREADY_RECORDED"):
            if set(result) != {"code", "slot"} or type(result["slot"]) is not int or not 1 <= result["slot"] <= MAX_PER_LANE:
                raise RuntimeError("Review commit response unconfirmed")
        elif result not in ({"code": "STALE"}, {"code": "NOT_REVIEW_READY"}, {"code": "LIMIT_REACHED"}, {"code": "CONFLICT"}):
            raise RuntimeError("Review commit response unconfirmed")
        return result


def read_ledger(store, ref, clock):
    begin = i.utc(clock())
    raw = validate_ledger(store.read(ref), ref)
    end = i.utc(clock())
    server = a.parse_stamp(raw["server_at"])
    tol = timedelta(seconds=i.CLOCK_TOLERANCE)
    if end < begin or not begin - tol <= server <= end + tol:
        raise ValueError("Review source clock differs")
    return raw


def collect(reader, store, identity, *, clock=i.now_utc, access=lambda: True):
    if not access():
        raise ValueError("Research access blocked")
    ref = identity.account_ref()
    if not isinstance(ref, str) or not a.REF.fullmatch(ref):
        raise ValueError("Paper identity unavailable")
    snapshot = i.collect(reader, ref, clock=clock, access=access)
    if not access():
        raise ValueError("Research access changed")
    try:
        ledger = read_ledger(store, ref, clock)
    except Exception:
        ledger = None
    if identity.account_ref() != ref or not access():
        raise ValueError("Research access changed")
    return {"version": VERSION, "ref": ref, "snapshot": snapshot, "ledger": ledger,
            "finished": i.utc(clock()).isoformat()}


def _group(cohort, frame, asset, raw):
    # Only called after Step195's verified source and cohort validation.
    if cohort == "arena":
        return f.groups_from(raw)[(asset, frame)]
    return v.groups(raw)[frame]


def _link(row, g, recent):
    if row["first_open"] != g["first_open"]:
        return "MISMATCH"
    if row["revision"] > g["revision"]:
        return "SNAPSHOT_BEHIND"
    if row["revision"] == g["revision"]:
        return "CURRENT" if row["head"] == g["head"] else "MISMATCH"
    found = next((x for x in recent if x["revision"] == row["revision"]), None)
    if found is not None:
        return "RECENT_VERIFIED" if found["receipt_id"] == row["head"] else "MISMATCH"
    return ("OLDER_THAN_RETAINED_CHAIN" if g["revision"] - row["revision"] >= 24 else "MISMATCH")


def report(saved, ref, *, now=None):
    now = i.utc(now or i.now_utc())
    if (not isinstance(saved, dict) or saved.get("version") != VERSION or saved.get("ref") != ref
            or not isinstance(ref, str) or not a.REF.fullmatch(ref)):
        raise ValueError("Review snapshot identity differs")
    finished = a.parse_stamp(saved["finished"])
    if not 0 <= (now - finished).total_seconds() <= i.CACHE_SECONDS:
        raise ValueError("Review snapshot expired")
    evidence = z.report(saved["snapshot"], ref, now=now)
    ledger = None
    try:
        raw = validate_ledger(saved["ledger"], ref)
        if not a.parse_stamp(saved["snapshot"]["started"]) - timedelta(seconds=i.CLOCK_TOLERANCE) <= a.parse_stamp(raw["server_at"]) <= finished + timedelta(seconds=i.CLOCK_TOLERANCE):
            raise ValueError("Review ledger clock leads capture")
        ledger = raw
    except Exception:
        pass
    histories = {}
    for row in ledger["rows"] if ledger is not None else []:
        histories.setdefault((row["cohort"], row["lane_id"]), []).append(row)
    rows = []
    queue = []
    provenance = {}
    for cohort, c in evidence["cohorts"].items():
        if c["state"] != "VERIFIED":
            continue
        raw = saved["snapshot"]["sources"][cohort]["raw"]
        for x in c["lanes"]:
            lane, frame, asset = x["lane_id"], x["frame"], x["asset"]
            g = _group(cohort, frame, asset, raw)
            cp = checkpoint_identity(cohort, asset, frame, g["first_open"], g["revision"], g["head"])
            if cp != x["checkpoint_identity"]:
                raise ValueError("Checkpoint identity differs")
            hist = sorted(histories.get((cohort, lane), []), key=lambda r: r["slot"])
            recent = [y for y in raw["recent"] if y["frame"] == frame and (cohort == "family" or y["asset"] == asset)]
            links = [_link(y, g, recent) for y in hist]
            for y, link in zip(hist, links):
                provenance[(cohort, lane, y["slot"])] = link
            latest = hist[-1] if hist else None
            if ledger is None or not ledger["registered"] or "MISMATCH" in links:
                state = "PROVENANCE_WITHHELD"
            elif "SNAPSHOT_BEHIND" in links:
                state = "SNAPSHOT_BEHIND_REVIEW"
            elif not x["review_ready"]:
                state = "HISTORICAL_REVIEW_ONLY" if hist else "NOT_YET_ELIGIBLE"
            elif latest and latest["revision"] == g["revision"]:
                state = "RECORDED_CURRENT"
            elif len(hist) >= MAX_PER_LANE:
                state = "REVIEW_LIMIT_REACHED"
            else:
                state = "NEW_CHECKPOINT_REVIEW_AVAILABLE" if hist else "REVIEW_PENDING"
            item = {**{k:x[k] for k in ("cohort","lane_id","asset","frame","strategy","policy","stage",
                       "observed_days","closed_trades","review_ready","screen_met","risk_flag",
                       "net_pct","vs_passive_pp","drawdown_pct","checkpoint_identity")},
                    "first_open": g["first_open"], "revision": g["revision"], "head": g["head"],
                    "state": state, "record_count": len(hist) if ledger is not None else None,
                    "latest_decision": latest["decision"] if latest else None,
                    "latest_recorded_at": latest["recorded_at"] if latest else None,
                    "latest_revision": latest["revision"] if latest else None,
                    "latest_link": links[-1] if links else None}
            rows.append(item)
            if state in ("REVIEW_PENDING", "NEW_CHECKPOINT_REVIEW_AVAILABLE"):
                queue.append(item)
    # Retained record summary; never fabricate eligibility when source withheld.
    history = []
    for row in ledger["rows"] if ledger is not None else []:
        history.append({**row, "link": provenance.get((row["cohort"], row["lane_id"], row["slot"]), "COHORT_UNAVAILABLE")})
    known = len(rows)
    registry_state = "UNAVAILABLE" if ledger is None else "VERIFIED" if ledger["registered"] else "NOT_INITIALIZED"
    counts = dict(Counter(x["state"] for x in rows))
    complete = known == 96 and registry_state == "VERIFIED" and evidence["verified_sources"] == 4 and not any(
        x["state"] in ("PROVENANCE_WITHHELD", "SNAPSHOT_BEHIND_REVIEW") for x in rows)
    return {
        "version": VERSION, "as_of": now.isoformat(), "read_finished": saved["finished"],
        "evidence_id": evidence["evidence_id"], "policy_id": POLICY_ID,
        "source_status": evidence["status"], "sources_verified": evidence["verified_sources"],
        "review_ledger": registry_state, "known_lanes": known, "planned_lanes": 96,
        "evidence_review_ready": evidence["totals"]["review_ready"],
        "actionable_reviews": len(queue) if complete else None,
        "documented_lanes": len(histories) if ledger is not None else None,
        "saved_records": len(history) if ledger is not None else None,
        "max_records": MAX_ROWS, "max_per_lane": MAX_PER_LANE,
        "counts": counts, "lanes": rows, "queue": queue, "history": history,
        "authority": AUTHORITY, "execution": "DISABLED", "paper_qualified": 0, "broker_orders": 0,
    }


def record_review(reader, store, identity, *, expected_ref, expected_checkpoint, cohort, lane_id,
                  decision, reason, confirmed, clock=i.now_utc, access=lambda: True):
    # Only direct, confirmed human UI action can invoke this method. No
    # scheduled caller uses it. Recollect live sources, not the display cache.
    if confirmed is not True or not access() or decision not in DECISIONS or reason not in REASONS:
        raise ValueError("Explicit research review confirmation required")
    if not isinstance(expected_ref, str) or not a.REF.fullmatch(expected_ref):
        raise ValueError("Expected paper identity unavailable")
    if identity.account_ref() != expected_ref:
        raise ValueError("Paper identity changed since displayed review")
    fresh = collect(reader, store, identity, clock=clock, access=access)
    ref = fresh["ref"]
    if ref != expected_ref:
        raise ValueError("Paper identity changed since displayed review")
    r = report(fresh, ref, now=clock())
    candidate = next((x for x in r["queue"] if (x["cohort"], x["lane_id"]) == (cohort, lane_id)), None)
    if r["actionable_reviews"] is None or candidate is None or candidate["checkpoint_identity"] != expected_checkpoint:
        return {"code": "REFRESH_REQUIRED", "saved": fresh}
    if identity.account_ref() != ref or not access():
        raise ValueError("Research access changed")
    response = store.record(ref, candidate, decision, reason, r["evidence_id"])
    if response["code"] not in ("RECORDED", "ALREADY_RECORDED"):
        # No automatic retry. The caller asks the operator to refresh.
        return {"code": response["code"], "saved": None}
    # Independent ledger readback, including exact request identity.
    ledger = read_ledger(store, ref, clock)
    row = next((y for y in ledger["rows"] if (y["cohort"], y["lane_id"], y["slot"]) ==
                (cohort, lane_id, response["slot"])), None)
    if row is None or any(row[k] != candidate[k] for k in ("first_open", "revision", "head")) or (
            row["decision"], row["reason"], row["evidence_id"]) != (decision, reason, r["evidence_id"]):
        raise RuntimeError("Independent research review readback unconfirmed")
    if identity.account_ref() != ref or not access():
        raise RuntimeError("Review outcome cannot be displayed after access changed; refresh")
    fresh.update(ledger=ledger, finished=i.utc(clock()).isoformat())
    return {"code": response["code"], "saved": fresh}
