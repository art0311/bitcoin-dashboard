"""Step 172: descriptive ranking of current watches against frozen prospective evidence.

Pure read-only join. Never generates a broker instruction, modifies a receipt,
or infers outcomes for pending dates. The screen is exploratory, not a forecast.
"""
from collections import Counter
from datetime import date, datetime
from decimal import Decimal, InvalidOperation
from market_opportunity_intelligence import (
    VERSION as INTEL_VERSION, MARKETS, CANDIDATES, HORIZONS, REVIEW,
    NO_PASS, INSUFFICIENT, AWAITING, NO_OBSERVATIONS,
)
from market_opportunity_evaluation import MARKET_BY_ASSET

VERSION = "STEP172_OPPORTUNITY_RANKING_V1"
SCAN_VERSION = "STEP168_DAILY_OPPORTUNITY_V1"
MIN_ASSET_DATES = 3


def number(x):
    if x is None or isinstance(x, bool):
        return None
    try:
        q = Decimal(str(x))
        return q if q.is_finite() else None
    except (InvalidOperation, ValueError, TypeError):
        return None


def rank_key(r):
    return (-r["weaker_gap"], -r["weaker_net"], -r["asset_gap"],
            -r["matched_dates"], r["horizon"], r["condition"] == "UPSIDE WATCH",
            r["condition"], r["asset"])


def local_match(c, asset, regime, source):
    """Require distinct matched signal dates, already matured by source date."""
    fields = ("earlier_gap_stress", "later_gap_stress",
              "earlier_signal_stress", "later_signal_stress")
    values = [number(c.get(k)) for k in fields]
    if c.get("enough") is not True or any(v is None or v <= 0 for v in values):
        return None
    pairs = {}
    for p in c.get("pairs", []):
        # No other asset or regime can supply local evidence.
        if p.get("asset") != asset or p.get("regime") != regime:
            continue
        try:
            d = date.fromisoformat(p["signal_date"])
            end = date.fromisoformat(p["signal_end"])
            control_end = date.fromisoformat(p["control_end"])
            if not control_end < d <= end <= source or d in pairs:
                return None
        except (KeyError, TypeError, ValueError):
            return None
        stress, gap = number(p.get("signal_stress")), number(p.get("gap_stress"))
        if stress is None or gap is None:
            return None
        pairs[d] = stress, gap
    if len(pairs) < MIN_ASSET_DATES:
        return None
    net = sum(v[0] for v in pairs.values()) / len(pairs)
    gap = sum(v[1] for v in pairs.values()) / len(pairs)
    if net <= 0 or gap <= 0:
        return None
    return {"asset": asset, "regime": regime, "condition": c["condition"],
            "market": c["market"], "horizon": c["horizon"],
            "weaker_gap": min(values[:2]), "weaker_net": min(values[2:]),
            "asset_net": net, "asset_gap": gap, "asset_dates": len(pairs),
            "matched_dates": c["matched_dates"], "matched_assets": c["matched_assets"],
            "matched_gap": c["matched_gap_stress"], "matched_net": c["matched_signal_stress"]}


def build(scan, intelligence=None, *, horizon=None):
    """Join validated in-memory snapshots; caller enforces freshness/binding."""
    if horizon is not None and horizon not in HORIZONS:
        raise ValueError("Unknown fixed horizon")
    if scan.get("version") != SCAN_VERSION or scan.get("authority") != "DISABLED":
        raise ValueError("Unknown observation schema")
    if scan.get("status") not in ("COMPLETE", "PARTIAL", "WITHHELD"):
        raise ValueError("Unknown observation state")
    available = intelligence is not None
    grid = {}
    if available:
        if (intelligence.get("version") != INTEL_VERSION or
            intelligence.get("authority") != "DISABLED" or
            intelligence.get("binding") != scan.get("binding")):
            raise ValueError("Evidence schema/binding mismatch")
        for c in intelligence["candidates"]:
            k = (c["market"], c["condition"], c["horizon"])
            if k in grid:
                raise ValueError("Duplicate candidate")
            grid[k] = c
        if set(grid) != {(m,c,h) for m in MARKETS for c in CANDIDATES for h in HORIZONS}:
            raise ValueError("Incomplete validation grid")
    rows = []
    alternatives = []
    seen = set()
    for row in scan["rows"]:
        asset, market, regime, watch = (row[k] for k in ("Asset", "Market", "Regime", "Watch"))
        if MARKET_BY_ASSET.get(asset) != market or asset in seen:
            raise ValueError("Observation universe invalid")
        seen.add(asset)
        source = date.fromisoformat(row["Source date"])
        target = datetime.fromisoformat(row["Future reference open UTC"])
        if target.tzinfo is None or target <= scan["finished"]:
            raise ValueError("Invalid prospective reference")
        setups = set(row["Setups"].split(", "))
        matching = [c for (m,cond,h),c in grid.items()
                    if m == market and (horizon is None or h == horizon)
                    and (cond == "UPSIDE WATCH" or cond in setups)]
        support = []
        if watch == "UPSIDE WATCH":
            if not available:
                status = "RESEARCH UNAVAILABLE"
            else:
                reviews = [c for c in matching if c["status"] == REVIEW]
                support = [s for c in reviews if (s := local_match(c, asset, regime, source)) is not None]
                support.sort(key=rank_key)
                if support:
                    status = "EVIDENCE-SUPPORTED WATCH"
                elif reviews:
                    status = "LOCAL EVIDENCE NOT SUPPORTED"
                elif any(c["status"] == NO_PASS for c in matching):
                    status = "NO MATCHING REVIEW"
                elif any(c["status"] == INSUFFICIENT for c in matching):
                    status = "INSUFFICIENT EVIDENCE"
                elif any(c["status"] == AWAITING for c in matching):
                    status = "AWAITING OUTCOMES"
                else:
                    status = "NO MATCHING OBSERVATIONS"
        else:
            status = {"DOWNSIDE WATCH":"DOWNSIDE OBSERVATION",
                      "NO NEW SETUP":"NO NEW SETUP", "QUOTE / NO VOLUME":"QUOTE ONLY"}.get(watch)
            if status is None:
                raise ValueError("Unknown watch")
        alternatives.extend(support)
        rows.append({"asset":asset,"market":market,"row":row,"status":status,
                     "best":support[0] if support else None,"alternatives":len(support)})
    if scan["status"] == "WITHHELD" and rows:
        raise ValueError("Withheld scan contains observations")
    shortlist = sorted((r for r in rows if r["best"]), key=lambda r:rank_key(r["best"]))
    for i,r in enumerate(shortlist,1):
        r["rank"] = i
    rows.sort(key=lambda r:(r.get("rank",999),r["market"],r["asset"]))
    return {"version":VERSION,"authority":"DISABLED","research_available":available,
            "rows":rows,"shortlist":shortlist,"alternatives":sorted(alternatives,key=rank_key),
            "status_counts":dict(Counter(r["status"] for r in rows)),"horizon":horizon}
