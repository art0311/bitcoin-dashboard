"""MANUAL isolated live Supabase integration test. No Alpaca API, no broker orders.

Creates one random devtest portfolio, tests atomic BUY/HOLD/SELL, rejection,
asset positions, idempotence, and cleans up in finally. The production virtual
portfolio ai-desk-v1-paper is only read, never written.

Requires SUPABASE_URL, SUPABASE_KEY (service_role), PAPER_LEDGER_DEVTEST=1.
"""
from __future__ import annotations

import os
import sys
import uuid
from datetime import datetime, timezone, timedelta
from decimal import Decimal

import paper_ledger_client as ledger
from trading_engine import Decision

MAIN_STRATEGY = 'ai-desk-v1-paper'


def check(condition, description):
    if not condition:
        raise AssertionError(description)
    print('PASS:', description)


def money(value):
    return Decimal(str(value))


def main():
    if os.getenv('PAPER_LEDGER_DEVTEST') != '1':
        raise RuntimeError('Run requires PAPER_LEDGER_DEVTEST=1')
    if os.getenv('PAPER_LEDGER_WRITES') != '1':
        raise RuntimeError('Run requires PAPER_LEDGER_WRITES=1')
    strategy = 'ai-desk-v1-devtest-' + uuid.uuid4().hex[:12]
    print('Test portfolio:', strategy)
    baseline = ledger.get_portfolio(MAIN_STRATEGY)
    check(len(baseline) == 1, 'Main portfolio exists (read only)')
    main_start = baseline[0]
    created = False
    failure = None
    try:
        ledger._request('POST', '/rest/v1/paper_portfolios', {
            'strategy_key': strategy, 'cash_usd': '10000', 'starting_cash_usd': '10000'
        })
        created = True
        portfolio = ledger.get_portfolio(strategy)
        check(len(portfolio) == 1, 'Isolated devtest portfolio created')
        pid = str(portfolio[0]['id'])
        check(money(portfolio[0]['cash_usd']) == 10000, 'Devtest starts with $10,000')

        marks = {'BTC': Decimal('60000'), 'ETH': Decimal('1800')}

        def perform(action, amount, asset, decision_id):
            # Each request uses fresh timestamps; avoids stale-quote assumptions.
            signal_time = datetime.now(timezone.utc) - timedelta(seconds=3)
            quote_time = datetime.now(timezone.utc)
            decision = Decision(decision_id, asset, action, Decimal(str(amount)),
                                signal_time.isoformat(), 'integration-test-v1',
                                'Synthetic database integrity test; no actual market signal')
            return ledger.apply_virtual_decision(decision, marks, quote_time.isoformat(), strategy)

        buy_id = 'integration-buy-' + uuid.uuid4().hex[:10]
        buy = perform('BUY', '500', 'BTC', buy_id)
        check(buy['status'] == 'FILLED' and buy['duplicate'] is False,
              'Synthetic BTC buy filled exactly once')
        cash_after_buy = money(ledger.get_portfolio(strategy)[0]['cash_usd'])
        check(cash_after_buy == 9500, 'Virtual $500 buy debited cash atomically')
        positions = ledger.get_positions(pid)
        btc_units = {p['asset']: money(p['units']) for p in positions}.get('BTC', Decimal(0))
        check(btc_units > 0, 'BTC position persisted')
        duplicate = perform('BUY', '500', 'BTC', buy_id)
        check(duplicate['duplicate'] is True, 'Same decision ID is idempotent')
        check(money(ledger.get_portfolio(strategy)[0]['cash_usd']) == cash_after_buy,
              'Duplicate request did not debit cash again')

        hold = perform('HOLD', '0', 'ETH', 'integration-hold-' + uuid.uuid4().hex[:10])
        check(hold['status'] == 'HELD', 'ETH HOLD persisted without a trade')
        rejected = perform('BUY', '50000', 'ETH', 'integration-reject-' + uuid.uuid4().hex[:10])
        check(rejected['status'] == 'REJECTED', 'Oversized buy is rejected')
        check(money(ledger.get_portfolio(strategy)[0]['cash_usd']) == cash_after_buy,
              'Rejected trade did not debit cash')

        sell = perform('SELL', '100', 'BTC', 'integration-sell-' + uuid.uuid4().hex[:10])
        check(sell['status'] == 'FILLED', 'Synthetic partial BTC sale filled')
        end_cash = money(ledger.get_portfolio(strategy)[0]['cash_usd'])
        check(end_cash > cash_after_buy, 'Sale proceeds credited to virtual cash')
        new_btc = {p['asset']: money(p['units']) for p in ledger.get_positions(pid)}.get('BTC', Decimal(0))
        check(Decimal(0) < new_btc < btc_units, 'BTC units reduced correctly')
        events = ledger.get_events(pid, 50)
        check(len(events) == 4, 'Four immutable events persisted: buy, hold, reject, sell')
        check(len({e['decision_id'] for e in events}) == 4, 'No duplicate events stored')
        check(all(e['asset'] in ('BTC', 'ETH') for e in events), 'Events remain asset-identified')
    except Exception as exc:
        failure = exc
    finally:
        # Always run, even following failed assertions or partial creation.
        try:
            cleaned = ledger._request('POST', '/rest/v1/rpc/paper_devtest_cleanup', {
                'p_strategy_key': strategy})
            print('Cleanup result:', cleaned)
            remaining = ledger.get_portfolio(strategy)
            check(remaining == [], 'Isolated test portfolio removed; no residual records')
            # The dedicated cleanup procedure only targets the temporary strategy.
            check(not created or cleaned.get('deleted_portfolios') == 1,
                  'Cleanup deleted exactly the temporary portfolio')
            main_end = ledger.get_portfolio(MAIN_STRATEGY)
            check(len(main_end) == 1 and all(main_end[0][field] == main_start[field]
                  for field in ('id', 'cash_usd', 'starting_cash_usd', 'halted', 'baseline_day')),
                  'Main ai-desk-v1-paper portfolio unchanged')
        except Exception as cleanup_exc:
            print('CLEANUP / MAIN PORTFOLIO VERIFICATION FAILED:', str(cleanup_exc), file=sys.stderr)
            print('Manual inspection required for temporary strategy:', strategy, file=sys.stderr)
            raise
    if failure:
        raise failure
    print('ALL REAL SUPABASE PAPER LEDGER INTEGRATION CHECKS PASSED')
    print('NO ALPACA ORDERS; NO CHANGES TO MAIN PAPER PORTFOLIO')


if __name__ == '__main__':
    try:
        main()
    except Exception as exc:
        # Do not print credentials or database responses that may contain secrets.
        print('Integration test failed:', type(exc).__name__, str(exc), file=sys.stderr)
        sys.exit(1)
