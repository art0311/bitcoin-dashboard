"""Broker-independent Supabase paper ledger adapter; NEVER submits Alpaca orders.

Trading state changes happen only inside the SQL paper_apply_decision RPC, not
by multiple independent REST PATCH calls. Do not expose service-role creds to Streamlit browsers.
"""
from __future__ import annotations
import json
import os
from datetime import datetime, timezone
from decimal import Decimal
from urllib.request import Request, urlopen
from urllib.error import HTTPError, URLError

URL = ""  # Always read SUPABASE_URL from environment, never hardcode it.
STRATEGY = 'ai-desk-v1-paper'

class LedgerError(RuntimeError):
    pass


def _request(method: str, path: str, data=None):
    base = os.environ.get('SUPABASE_URL', '').rstrip('/')
    key = os.environ.get('SUPABASE_KEY', '')
    if not base.startswith('https://') or not key:
        raise LedgerError('SUPABASE_URL or SUPABASE_KEY unavailable')
    headers = {'apikey': key, 'Authorization': 'Bearer ' + key,
               'Accept': 'application/json'}
    if data is not None:
        headers['Content-Type'] = 'application/json'
    req = Request(base + path, method=method,
                  data=json.dumps(data, allow_nan=False).encode() if data is not None else None,
                  headers=headers)
    try:
        with urlopen(req, timeout=20) as response:
            body = response.read().decode()
            return json.loads(body) if body else None
    except HTTPError as err:
        raise LedgerError(f'Paper ledger request rejected: HTTP {err.code}') from None
    except (URLError, TimeoutError):
        raise LedgerError('Paper ledger connection failed') from None


def get_portfolio(strategy_key: str = STRATEGY):
    """Read virtual cash/risk state; no brokerage access."""
    from urllib.parse import urlencode
    return _request('GET', '/rest/v1/paper_portfolios?' + urlencode({
        'select': 'id,strategy_key,cash_usd,starting_cash_usd,halted,baseline_day',
        'strategy_key': 'eq.' + strategy_key, 'limit': '1'}))


def get_positions(portfolio_id: str):
    from urllib.parse import urlencode
    return _request('GET', '/rest/v1/paper_positions?' + urlencode({
        'select':'asset,units','portfolio_id':'eq.'+portfolio_id,'order':'asset.asc'}))


def get_events(portfolio_id: str, limit=20):
    from urllib.parse import urlencode
    return _request('GET','/rest/v1/paper_trade_events?' + urlencode({
        'select':'decision_id,asset,action,status,detail,created_at',
        'portfolio_id':'eq.'+portfolio_id,'order':'created_at.desc','limit':str(min(int(limit),100))}))


def apply_virtual_decision(decision, marks: dict, quote_time: str, strategy_key: str = STRATEGY):
    """Explicit opt-in virtual order. No broker client is imported or instantiated.

    Decision is a trading_engine.Decision. Requires PAPER_LEDGER_WRITES=1 and
    never runs from a scheduled job in this initial phase.
    """
    if os.environ.get('PAPER_LEDGER_WRITES', '') != '1':
        raise LedgerError('Virtual writes disabled: PAPER_LEDGER_WRITES must equal 1')
    fields = ['decision_id','asset','action','notional_usd','signal_time','model_version','reason']
    payload = {k: str(getattr(decision,k)) for k in fields}
    return _request('POST', '/rest/v1/rpc/paper_apply_decision', {
        'p_strategy_key': strategy_key, 'p_decision': payload,
        'p_marks': {k: str(Decimal(str(v))) for k,v in marks.items()},
        'p_quote_time': quote_time,
    })

if __name__ == '__main__':
    print('Paper ledger module loaded. No requests or writes performed.')
