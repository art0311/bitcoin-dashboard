"""Read-only integration check of directional_signal_history in real Supabase.

Designed for manual GitHub Actions use. All network calls are GET; no row
creation, updates, deletion, scoring, or evaluation occurs.
"""
from __future__ import annotations

import os
from datetime import datetime, timezone

from directional_score_storage import StoreError, due_snapshots, request

COLUMNS = (
    'id,asset,model_version,sample_bucket,issued_at,target_at,'
    'starting_price,starting_price_at,score_up,score_down,direction,'
    'coverage,components,inputs,actual_price,actual_price_at,'
    'evaluated_at,status,created_at'
)


def check_records(rows: list, asset: str, *, pending_due: bool = False) -> None:
    if not isinstance(rows, list):
        raise AssertionError(f'{asset}: expected list response')
    now = datetime.now(timezone.utc)
    for row in rows:
        if row.get('asset') != asset:
            raise AssertionError(f'{asset}: CROSS-ASSET RECORD RETURNED')
        if pending_due:
            if row.get('status', 'pending') != 'pending':
                raise AssertionError(f'{asset}: non-pending row in due query')
            timestamp = datetime.fromisoformat(row['target_at'].replace('Z', '+00:00'))
            if timestamp > now:
                raise AssertionError(f'{asset}: future target returned as due')


def main() -> None:
    if not os.getenv('SUPABASE_URL') or not os.getenv('SUPABASE_KEY'):
        raise StoreError('Missing SUPABASE_URL or SUPABASE_KEY in Actions secrets')

    print('READ-ONLY INTEGRATION TEST: Supabase GET requests only')
    print('Checking actual table columns (zero-row query)...')
    schema = request('GET', filters={'select': COLUMNS, 'limit': '0'})
    assert schema == [], 'Expected an empty zero-row schema query'
    print('PASS: all directional history columns accepted by Supabase')

    for asset in ('BTC', 'ETH'):
        print(f'\nChecking {asset} recent records...')
        recent = request('GET', filters={
            'select': 'id,asset,model_version,sample_bucket,issued_at,target_at,status',
            'asset': 'eq.' + asset,
            'order': 'issued_at.desc',
            'limit': '5',
        })
        check_records(recent, asset)
        print(f'PASS: {asset} recent records returned = {len(recent)} (max 5)')

        print(f'Checking {asset} due-record query in storage module...')
        due = due_snapshots(asset=asset, limit=20)
        check_records(due, asset, pending_due=True)
        print(f'PASS: {asset} pending/due records returned = {len(due)} (max 20)')

    print('\nPASS: real Supabase schema and BTC/ETH asset-scoped reads')
    print('CONFIRMED: no INSERT, PATCH, DELETE, or other database writes attempted')
    print('Note: zero ETH rows is valid before ETH recording is enabled.')


if __name__ == '__main__':
    main()
