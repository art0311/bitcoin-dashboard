"""Step212 — read-only modeled trade evidence, never broker trades.

Full lifetime counters for legacy lanes come from verified compact checkpoints.
Trade-by-trade amounts are replayed ONLY with a complete genesis receipt chain
(legacy) or the complete committed tape (expansion). No missing inputs fetched.
Existing Step204 evidence gates remain the sole research qualification criteria.
"""
from __future__ import annotations

from collections import Counter
from decimal import Decimal as D, localcontext, ROUND_HALF_EVEN
import json
import math

import strategy_virtual_research_trajectory as tr

ev, z, a, f, v, p, rob = tr.ev, tr.z, tr.a, tr.f, tr.v, tr.p, tr.rob
VERSION = "STEP212_MODELED_TRADE_EVIDENCE_V1"
NAMES = tr.NAMES
choices = tr.choices
ACTIVITY = {
    "UNOBSERVED": ("Awaiting observations", "#94a3b8"),
    "NO_CLOSED": ("Observed · no closed trades", "#64748b"),
    "BELOW_TRADE_GATE": ("Closed trades · below existing gate", "#d97706"),
    "TRADE_GATE_MET": ("Existing trade-count gate met", "#047857"),
    "UNKNOWN": ("Unverified / unregistered", "#475569"),
}
COVERAGE = {
    "GENESIS": "No committed observations",
    "FULL_RECEIPTS": "Complete retained receipt replay",
    "BOUNDED_RECEIPTS": "Cumulative checkpoint + bounded action receipts",
    "FULL_TAPE": "Complete committed input replay",
}


def _num(x):
    if x is None:
        return None
    y = float(round(x, 6))
    if not math.isfinite(y):
        raise ValueError("Invalid modeled amount")
    return y


def _scope_for(c, cohort, asset, frame):
    scope_asset = "BTC + ETH" if cohort == "family" else asset
    return next(q for q in c["scopes"] if (q["asset"], q["frame"]) == (scope_asset, frame))


def _activity(lane, scope):
    if lane["checkpoint_identity"] != scope["checkpoint_identity"] or lane["due"] != scope["due"]:
        raise ValueError("Research scope linkage differs")
    n, closed = scope["revision"], lane["closed_trades"]
    if type(closed) is not int or not 0 <= closed <= n or (not n and closed):
        raise ValueError("Invalid closed-trade count")
    if not n:
        return "UNOBSERVED"
    if lane["gates"]["trades"] == "PASS":
        return "TRADE_GATE_MET"
    return "BELOW_TRADE_GATE" if closed else "NO_CLOSED"


def _coverage(evidence):
    rows, summary = {}, []
    for cohort, c in evidence["cohorts"].items():
        expected = rob.roster(cohort)
        planned = len(expected)
        lanes = []
        if c["state"] == "VERIFIED":
            if len(c["lanes"]) != planned or {x["lane_id"] for x in c["lanes"]} != set(expected):
                raise ValueError("Research activity roster differs")
            for x in c["lanes"]:
                q = _scope_for(c, cohort, x["asset"], x["frame"])
                if (x["asset"], x["frame"], x["strategy"], x["policy"]) != expected[x["lane_id"]]:
                    raise ValueError("Frozen configuration differs")
                score = _activity(x, q)
                lanes.append({k: x[k] for k in ("lane_id", "asset", "frame", "strategy", "policy",
                                               "closed_trades", "trades_remaining", "stage",
                                               "evidence_ready", "review_ready", "risk_flag") } |
                             {"activity": score, "revision": q["revision"], "due": q["due"],
                              "health": q["health"], "checkpoint_identity": q["checkpoint_identity"]})
        counts = Counter(x["activity"] for x in lanes)
        counts["UNKNOWN"] = planned - len(lanes)
        summary.append({"cohort": cohort, "state": c["state"], "planned": planned, "verified": len(lanes),
                        **{k: counts[k] for k in ACTIVITY}})
        rows[cohort] = sorted(lanes, key=lambda x: (x["asset"], x["frame"], x["strategy"], x["policy"]))
    return summary, rows


def _stats(n, entries, closed, wins, losses, even, invested, held, realized, mark, entry):
    if (any(type(k) is not int or k < 0 for k in (n, entries, closed, wins, losses, even, invested))
            or entries - closed != int(held) or wins + losses + even != closed
            or entries + closed > n or invested > n or bool(entry) != bool(held)
            or not mark.is_finite() or not realized.is_finite() or mark < 0):
        raise ValueError("Modeled trade ledger differs")
    with localcontext() as ctx:
        ctx.prec = 80
        net = mark - a.CAPITAL
        open_net = net - realized
        # The exact expansion replay uses 50-digit arithmetic; flat endpoint
        # realized is computed from cash-capital, not from rounded trade rows.
        if not held and open_net != 0:
            raise ValueError("Flat modeled mark differs")
        if not n and (mark != a.CAPITAL or realized):
            raise ValueError("Non-flat genesis")
        return {"entries": entries, "closed": closed, "wins": wins, "losses": losses, "even": even,
                "win_pct": _num(D(wins)*100/closed) if closed else None,
                "invested_bars": invested, "invested_pct": _num(D(invested)*100/n) if n else None,
                "open": held, "entry": entry,
                "realized_usd": _num(realized) if n else None,
                "open_net_usd": _num(open_net) if n else None,
                "net_usd": _num(net) if n else None,
                "net_pct": _num(net*100/a.CAPITAL) if n else None,
                "avg_closed_usd": _num(realized/closed) if closed else None}


def _trade(lot, revision, label, price, pnl, reason):
    with localcontext() as ctx:
        ctx.prec = 80
        if lot is None or lot["basis"] <= 0 or revision <= lot["revision"]:
            raise ValueError("Unmatched modeled exit")
        return {"entry_revision": lot["revision"], "entry": lot["label"], "exit_revision": revision,
                "exit": label, "held_observations": revision-lot["revision"],
                "entry_reference": _num(lot["price"]), "exit_reference": _num(price),
                "entry_debit_usd": _num(lot["basis"]), "net_pnl_usd": _num(pnl),
                "net_return_pct": _num(pnl*100/lot["basis"]),
                "outcome": "WIN" if pnl > 0 else "LOSS" if pnl < 0 else "EVEN",
                "exit_reason": reason}


def _refs(cohort, payload, asset):
    if cohort == "arena":
        return tuple(f.money(payload[k]) for k in ("reference_open", "reference_close", "volume"))
    return tuple(f.money(x) for x in payload["references"][asset])


def _legacy_replay(rows, cohort, asset, frame, lane_id, target, first):
    """Replay selected experimental lane from genesis using stored inputs only."""
    spec = a.SPEC_BY_ID[lane_id] if cohort == "arena" else v.shell(lane_id)
    s = a.initial_state()
    step = a.FRAMES[frame][0]
    lot, trades = None, []
    for j, row in enumerate(rows, 1):
        payload = row["payload"]
        t = row["bar_open"]
        o, c, volume = _refs(cohort, payload, asset)
        if cohort == "arena":
            watch, regime, vb = (payload[k] for k in ("watch", "regime", "volume_breakout"))
        else:
            en, ex = payload["signals"][asset][v.SPECS[lane_id]["family"]]
            held = f.money(s["qty"]) > 0
            watch = "DOWNSIDE WATCH" if held and ex else "UPSIDE WATCH" if not held and en else "NO NEW SETUP"
            regime, vb = "Mixed", False
        nxt = a.advance_lane(spec, s, bar_open=t, expected_open=first+(j-1)*step,
                        reference_open=o, reference_close=c, volume=volume,
                        source_close=payload["source_close"], decision_at=payload["decision_at"],
                        watch=watch, regime=regime, volume_breakout=vb,
                        asof=f.epoch(row["committed_at"]))
        f.validate_state(spec, nxt, j, first)
        action = (nxt["buys"]-s["buys"])-(nxt["sells"]-s["sells"])
        with localcontext() as ctx:
            ctx.prec = 80
            displayed = f.money(nxt["equity"]).quantize(D(".0001"), rounding=ROUND_HALF_EVEN)
            if row["revision"] != j or action != payload["marks"][lane_id][1] or displayed != f.money(payload["marks"][lane_id][0]):
                raise ValueError("Selected receipt replay differs")
            if action == 1:
                lot = {"revision": j, "label": f.stamp(t), "price": o, "basis": f.money(nxt["entry_basis"])}
            elif action == -1:
                pnl = f.money(nxt["realized"])-f.money(s["realized"])
                reason = "Holding cap" if nxt["cap_exits"]>s["cap_exits"] else "Downside / family exit"
                trades.append(_trade(lot, j, f.stamp(t), o, pnl, reason))
                lot = None
        s = nxt
    # Numeric fields may have equivalent decimal string formatting.
    for k in s:
        if (f.money(s[k]) != f.money(target[k]) if k in a.MONEY else s[k] != target[k]):
            raise ValueError("Selected genesis replay differs from checkpoint")
    return trades


def _legacy(snapshot, cohort, asset, frame, lane_id, q):
    raw = snapshot["legacy"]["sources"][cohort]["raw"]
    if cohort == "arena":
        g = f.groups_from(raw)[asset, frame]
        rows = [x for x in raw["recent"] if (x["asset"],x["frame"]) == (asset,frame)]
        spec = a.SPEC_BY_ID[lane_id]
    else:
        g = v.groups(raw)[frame]
        rows = [x for x in raw["recent"] if x["frame"] == frame]
        spec = v.shell(lane_id)
    n = q["revision"]
    if g["revision"] != n or q["first_open"] != f.stamp(g["first_open"]):
        raise ValueError("Ledger checkpoint differs")
    s = f.validate_state(spec, g["states"][lane_id], n, g["first_open"])
    rows.sort(key=lambda r:r["revision"])
    if [r["revision"] for r in rows] != list(range(n-min(n,f.RECENT_LIMIT)+1,n+1)):
        raise ValueError("Receipt coverage differs")
    held = f.money(s["qty"]) > 0
    stats = _stats(n,s["buys"],s["sells"],s["wins"],s["losses"],s["even"],
                   s["invested_bars"],held,f.money(s["realized"]),f.money(s["equity"]),
                   f.stamp(s["entered_at"]) if held else None)
    actions = []
    # Walk backwards from verified end position to check transition consistency.
    position = int(held)
    for row in reversed(rows):
        payload = row["payload"]
        action = payload["marks"][lane_id][1]
        if action:
            if (action == 1 and position != 1) or (action == -1 and position != 0):
                raise ValueError("Retained action transition differs")
            o, _, volume = _refs(cohort,payload,asset)
            actions.append({"revision": row["revision"], "observation": f.stamp(row["bar_open"]),
                            "action": "ENTRY" if action == 1 else "EXIT",
                            "reference_open": _num(o), "source": "Retained receipt",
                            "zero_volume": volume == 0})
            position -= action
    actions.reverse()
    buys = sum(x["action"]=="ENTRY" for x in actions)
    sells = sum(x["action"]=="EXIT" for x in actions)
    if buys > s["buys"] or sells > s["sells"] or (n==len(rows) and (position or buys!=s["buys"] or sells!=s["sells"])):
        raise ValueError("Retained action counters differ")
    coverage = "GENESIS" if not n else "FULL_RECEIPTS" if len(rows)==n else "BOUNDED_RECEIPTS"
    trades = _legacy_replay(rows,cohort,asset,frame,lane_id,s,g["first_open"]) if coverage=="FULL_RECEIPTS" else []
    if coverage=="FULL_RECEIPTS" and (len(trades)!=s["sells"] or Counter(x["outcome"] for x in trades)!=
            Counter({k:s[field] for k,field in (("WIN","wins"),("LOSS","losses"),("EVEN","even")) if s[field]})):
        raise ValueError("Replayed trade outcomes differ")
    return stats,actions,trades,coverage,len(rows),{
        "cap_exits":s["cap_exits"],"downside_exits":s["downside_exits"],
        "zero_volume_actions":s["zero_volume_actions"],"open_zero_volume_mark":s["final_zero_volume"]}


def _exp_replay(asset, tape, key):
    n=len(tape)-p.WARMUP
    if not 1<=n<=p.HORIZON or key not in p.h.FAMILY_KEYS:
        raise ValueError("Expansion selected replay differs")
    with localcontext() as ctx:
        ctx.prec=50
        rate=D(p.h.COST_BPS[p.x.ASSETS[asset]][1])/10000
        capital=D(p.r.CAPITAL)
        cash,qty,peak,dd=capital,D(0),capital,D(0)
        entries=closed=invested=wins=losses=even=0
        actions,trades,lot=[],[],None
        for i in range(p.WARMUP,len(tape)):
            b=tape[i];revision=i-p.WARMUP+1
            en,ex=p.h.signals(tape[:i-1])[key]
            action=None
            if qty and ex:
                cash=qty*b[1]*(1-rate)
                pnl=cash-lot["basis"]
                wins+=int(pnl>0);losses+=int(pnl<0);even+=int(pnl==0)
                trades.append(_trade(lot,revision,b[0],b[1],pnl,"Frozen family exit"))
                qty=D(0);lot=None;closed+=1;action="EXIT"
            elif not qty and en:
                lot={"revision":revision,"label":b[0],"price":b[1],"basis":cash}
                qty=cash/(b[1]*(1+rate));cash=D(0);entries+=1;action="ENTRY"
            if action:
                actions.append({"revision":revision,"observation":b[0],"action":action,
                                "reference_open":_num(b[1]),"source":"Replayed committed tape","zero_volume":None})
            invested+=int(bool(qty))
            mark=cash+qty*b[4]*(1-rate)
            if not mark.is_finite() or mark<=0:
                raise ValueError("Invalid expansion mark")
            peak=max(peak,mark);dd=max(dd,(peak-mark)/peak)
        # Independently reconcile all selected Step200 stress metrics.
        metrics={"equity":p.h.number(mark),"net_pct":p.h.number((mark/capital-1)*100),
                 "drawdown_pct":p.h.number(dd*100),"closed_trades":closed,"entries":entries,
                 "invested_pct":p.h.number(D(invested)*100/n),"open":bool(qty)}
        # Use capital difference at 80-digit precision to reconcile flat marks exactly.
        with localcontext() as precise:
            precise.prec=80
            realized=(lot["basis"] if lot else cash)-capital
        stats=_stats(n,entries,closed,wins,losses,even,invested,bool(qty),realized,mark,
                     lot["label"] if lot else None)
    return stats,actions,trades,metrics


def _expansion(snapshot,ref,asset,lane_id,q):
    reg,groups=p.validate_snapshot(snapshot["expansion"]["raw"],ref)
    n=q["revision"];g=groups[asset]
    if reg is None or n!=len(g["bars"]):
        raise ValueError("Expansion checkpoint differs")
    if not n:
        return _stats(0,0,0,0,0,0,0,False,D(0),a.CAPITAL,None),[],[],"GENESIS",0,None
    tape=[p.decode_bar(t,json.loads(t)[0]) for t in g["seed"]["warmup"]+g["bars"]]
    key=next(s["family"] for s in p.r.SPECS if s["lane_id"]==lane_id)
    if tape[-1][0]!=q["last_observation"]:
        raise ValueError("Expansion date differs")
    stats,actions,trades,metrics=_exp_replay(asset,tape,key)
    expected=next(x["metrics"]["stress"] for x in p.replay(asset,tape) if x["family"]==key)
    if expected!=metrics:
        raise ValueError("Selected stress replay differs")
    return stats,actions,trades,"FULL_TAPE",n,None


def report(snapshot,ref,cohort,asset,frame,lane_id,*,now=None):
    if lane_id not in {x["lane_id"] for x in choices(cohort,asset,frame)}:
        raise ValueError("Lane does not belong to scope")
    evidence=ev.report(snapshot,ref,now=now)
    if (evidence["version"]!=ev.VERSION or evidence["policy_id"]!=ev.POLICY_ID or
            evidence["execution"]!="DISABLED" or evidence["paper_qualified"]!=0):
        raise ValueError("Evidence authority differs")
    summary, rows=_coverage(evidence)
    c=evidence["cohorts"][cohort]
    r={"version":VERSION,"cohort":cohort,"asset":asset,"frame":frame,"lane_id":lane_id,
       "state":c["state"],"source_status":evidence["status"],"known_lanes":evidence["known_lanes"],
       "planned_lanes":evidence["planned_lanes"],"verified_sources":evidence["verified_sources"],
       "planned_sources":evidence["planned_sources"],"read_finished":evidence["read_finished"],
       "as_of":evidence["as_of"],"evidence_id":evidence["evidence_id"],"policy_id":evidence["policy_id"],
       "summary":summary,"cohort_activity":rows[cohort],"scope":None,"stats":None,"actions":[],
       "trades":[],"coverage":None,"execution":"DISABLED","paper_qualified":0,
       "database_writes":0,"market_history_gets":0,"broker_orders":0,"authority":"DESCRIPTIVE_RESEARCH_ONLY"}
    if c["state"]!="VERIFIED":
        return r
    x=next(y for y in c["lanes"] if y["lane_id"]==lane_id)
    q=_scope_for(c,cohort,asset,frame)
    stats,actions,trades,coverage,covered,exit_details=(
        _expansion(snapshot,ref,asset,lane_id,q) if cohort=="expansion" else
        _legacy(snapshot,cohort,asset,frame,lane_id,q))
    if (stats["closed"]!=x["closed_trades"] or
            (stats["net_pct"] is None)!=(x["net_pct"] is None) or
            (stats["net_pct"] is not None and abs(stats["net_pct"]-x["net_pct"])>0.000002)):
        raise ValueError("Step204 checkpoint trade or return reconciliation differs")
    quality=bool(q["quality_hold"]) or (q["revision"]>0 and
                    x["gates"]["quality" if cohort=="expansion" else "volume"]!="PASS")
    # A hold/volume failure cannot be made into a performance claim by exporting
    # a different view. Verified structural activity and action evidence remain.
    if quality:
        for k in ("wins","losses","even","win_pct","realized_usd","open_net_usd","net_usd","net_pct","avg_closed_usd"):
            stats[k]=None
        trades=[]
    r.update(scope={k:q[k] for k in ("revision","health","due","observed_units","observation_unit",
                  "latest_close","last_observation","last_commit","quality_hold","checkpoint_identity")},
             latest={k:x[k] for k in ("strategy","policy","stage","gates","evidence_ready","screen_met",
                       "review_ready","trades_remaining","risk_flag","risk_reasons","metrics_basis")},
             stats=stats,actions=actions,trades=trades,coverage=coverage,covered_observations=covered,
             individual_pnl_available=coverage in ("FULL_RECEIPTS","FULL_TAPE") and not quality,
             quality_withheld=quality,exit_details=exit_details)
    return r
