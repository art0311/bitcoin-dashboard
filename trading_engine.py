"""Autonomous Trading Desk V1: deterministic, offline paper-execution core.

NO network calls, API keys, broker clients, Supabase imports or live execution.
Prices and decisions MUST be supplied by a separate, timestamp-aware upstream adapter.
The in-memory ledger is a development harness, NOT durable accounting.
"""
from __future__ import annotations
from dataclasses import dataclass, asdict
from datetime import datetime, timezone
from decimal import Decimal, ROUND_DOWN
from typing import Literal
import json

D = lambda x: Decimal(str(x))
ZERO = D(0)


def utcnow():
    return datetime.now(timezone.utc).isoformat()


@dataclass(frozen=True)
class Limits:
    starting_cash: Decimal = D('10000')
    max_asset_fraction: Decimal = D('0.25')
    max_total_fraction: Decimal = D('0.50')
    max_order_fraction: Decimal = D('0.10')
    daily_loss_fraction: Decimal = D('0.03')
    fee_fraction: Decimal = D('0.001')
    slippage_fraction: Decimal = D('0.0005')

    def __post_init__(self):
        if self.starting_cash <= 0:
            raise ValueError('starting_cash must be positive')
        for name in ('max_asset_fraction','max_total_fraction','max_order_fraction', 'daily_loss_fraction'):
            val = getattr(self, name)
            if not ZERO < val <= 1:
                raise ValueError(f'{name} must be between 0 and 1')
        if self.max_asset_fraction > self.max_total_fraction:
            raise ValueError('single-asset allocation cannot exceed total exposure')
        for name in ('fee_fraction','slippage_fraction'):
            val = getattr(self, name)
            if not ZERO <= val < 1:
                raise ValueError(f'{name} must be between 0 and 1')


@dataclass(frozen=True)
class Decision:
    decision_id: str
    asset: Literal['BTC', 'ETH']
    action: Literal['BUY','SELL','HOLD']
    notional_usd: Decimal
    signal_time: str
    model_version: str
    reason: str


class PaperEngine:
    """No broker access; all state held in memory for repeatable tests.

    Use one instance per isolated strategy and provide current mark prices explicitly.
    The decision timestamp must precede the supplied quote timestamp to prevent
    look-ahead. Market data adapters must separately reject stale quotes.
    """
    ASSETS = ('BTC', 'ETH')

    def __init__(self, limits: Limits | None = None):
        self.limits = limits or Limits()
        self.cash = self.limits.starting_cash
        self.units = {a: ZERO for a in self.ASSETS}
        self.ledger = []
        self.seen_ids = set()
        self.halted = False
        self.day = None
        self.day_start_equity = self.limits.starting_cash

    def equity(self, marks: dict[str, Decimal]) -> Decimal:
        self._check_marks(marks)
        return self.cash + sum(self.units[a] * D(marks[a]) for a in self.ASSETS)

    def _check_marks(self, marks):
        for asset in self.ASSETS:
            px = D(marks.get(asset, ZERO))
            if not px.is_finite() or px <= 0:
                raise ValueError(f'Missing/invalid positive market quote for {asset}')

    def _entry(self, decision: Decision, status: str, detail: str, **extra):
        row = {'at': utcnow(), 'decision_id': decision.decision_id, 'asset': decision.asset,
               'action': decision.action, 'status': status, 'detail': detail,
               'model_version': decision.model_version, 'reason': decision.reason,
               'signal_time': decision.signal_time, 'requested_notional_usd': str(decision.notional_usd), **extra}
        self.ledger.append(row)
        return row

    def process(self, decision: Decision, marks: dict[str, Decimal], quote_time: str) -> dict:
        """Simulate an order after passing independent constraints.

        BUY notional means total cash budget INCLUDING estimated fee, slippage.
        SELL notional is the reference marked value to reduce (capped by owned units).
        """
        if not decision.decision_id or not decision.model_version or not decision.reason:
            raise ValueError('decision_id, model_version and reason required')
        if decision.decision_id in self.seen_ids:
            # Do not insert a second event; return the original immutable decision result.
            return next(r for r in self.ledger if r['decision_id'] == decision.decision_id)
        self.seen_ids.add(decision.decision_id)
        if decision.asset not in self.ASSETS or decision.action not in ('BUY','SELL','HOLD'):
            return self._entry(decision, 'REJECTED', 'Unsupported asset/action')
        try:
            amount = D(decision.notional_usd)
            if not amount.is_finite() or amount < 0:
                raise ValueError('notional must be finite and nonnegative')
            issued = datetime.fromisoformat(decision.signal_time.replace('Z','+00:00'))
            quote = datetime.fromisoformat(quote_time.replace('Z','+00:00'))
            if issued.tzinfo is None or quote.tzinfo is None or quote < issued:
                raise ValueError('Quote must be timezone-aware and no earlier than signal')
            self._check_marks(marks)
        except (ValueError, TypeError, OverflowError) as exc:
            return self._entry(decision, 'REJECTED', str(exc))
        if decision.action == 'HOLD':
            return self._entry(decision, 'HELD', 'No trade requested')
        if self.halted:
            return self._entry(decision, 'REJECTED', 'Risk kill switch engaged')
        today = quote.date().isoformat()
        nav = self.equity(marks)
        if self.day != today:
            self.day = today
            self.day_start_equity = nav
        if nav < self.day_start_equity * (1-self.limits.daily_loss_fraction):
            self.halted = True
            return self._entry(decision, 'REJECTED', 'Daily loss limit breached; halted')
        if amount <= 0:
            return self._entry(decision, 'REJECTED', 'Trade notional must be positive')
        asset = decision.asset
        mark = D(marks[asset])
        exposure = sum(self.units[a]*D(marks[a]) for a in self.ASSETS)
        if decision.action == 'BUY':
            if amount > self.cash:
                return self._entry(decision, 'REJECTED', 'Cash-only: insufficient cash')
            if amount > nav * self.limits.max_order_fraction:
                return self._entry(decision, 'REJECTED', 'Order exceeds per-order risk limit')
            # Fee is deducted from the cash budget, so no accidental margin use.
            fee = amount*self.limits.fee_fraction/(1+self.limits.fee_fraction)
            traded = amount-fee
            fill_price = mark*(1+self.limits.slippage_fraction)
            qty = traded/fill_price
            if self.units[asset]*mark + qty*mark > nav*self.limits.max_asset_fraction:
                return self._entry(decision,'REJECTED','Per-asset exposure limit exceeded')
            if exposure + qty*mark > nav*self.limits.max_total_fraction:
                return self._entry(decision,'REJECTED','Total exposure limit exceeded')
            self.cash -= amount
            self.units[asset] += qty
            proceeds_or_cost = -amount
        else:
            if self.units[asset] <= 0:
                return self._entry(decision,'REJECTED','Spot-only: cannot sell unowned asset')
            qty = min(self.units[asset], amount/mark)
            if qty <= 0:
                return self._entry(decision,'REJECTED','Zero quantity')
            fill_price = mark*(1-self.limits.slippage_fraction)
            gross = qty*fill_price
            fee = gross*self.limits.fee_fraction
            proceeds_or_cost = gross-fee
            self.cash += proceeds_or_cost
            self.units[asset] -= qty
        return self._entry(decision, 'FILLED', 'Offline simulated fill; no broker order',
                           fill_price=str(fill_price), units=str(qty), fee_usd=str(fee),
                           cash_delta_usd=str(proceeds_or_cost), quote_time=quote_time)

    def snapshot(self, marks):
        return {'cash_usd':str(self.cash), 'equity_usd':str(self.equity(marks)),
                'units':{k:str(v) for k,v in self.units.items()},
                'halted':self.halted,'events':len(self.ledger)}


def demo():
    from datetime import timedelta
    e = PaperEngine()
    now = datetime.now(timezone.utc)
    signal = (now-timedelta(minutes=1)).isoformat()
    quote = now.isoformat()
    marks = {'BTC':D('60000'), 'ETH':D('1800')}
    for decision in [Decision('demo-001','BTC','BUY',D('500'),signal,'demo-v1','Example action only'),
                     Decision('demo-002','ETH','HOLD',ZERO,signal,'demo-v1','No independent signal yet')]:
        print(json.dumps(e.process(decision,marks,quote),sort_keys=True))
    print('VIRTUAL PORTFOLIO:',json.dumps(e.snapshot(marks),sort_keys=True))
    print('SAFETY: no API keys, network calls, database writes, or brokerage orders')


if __name__ == '__main__':
    demo()
