"""Live Supabase write/evaluate test, limited to an isolated DEVTEST table.

Only synthetic BTC/ETH records are used. A finally block attempts cleanup;
verify the printed cleanup status. Production table is never addressed.
"""
from __future__ import annotations

import os
import uuid
from datetime import datetime, timedelta, timezone

import directional_score_storage as storage

TEST_TABLE = 'directional_signal_history_devtest'
EXPECTED_PROD_TABLE = 'directional_signal_history'


def require(condition, message):
    if not condition:
        raise AssertionError(message)
    print('PASS:', message)


def get_records(**filters):
    return storage.request('GET', filters={'select': '*', **filters})


def synthetic(asset, marker, bucket, now):
    # Backdated target permits evaluation with synthetic prices; no external price API.
    issued = now - timedelta(hours=26)
    start_price = 60000.0 if asset == 'BTC' else 1600.0
    return {
        'asset': asset,
        'model_version': marker,
        'sample_bucket': bucket.isoformat(),
        'issued_at': issued.isoformat(),
        'target_at': (issued + timedelta(hours=24)).isoformat(),
        'starting_price': start_price,
        'starting_price_at': issued.isoformat(),
        'score_up': 65,
        'score_down': 35,
        'direction': 'Bullish lean',
        'coverage': 0.85,
        'components': [],
        'inputs': {'synthetic_test': True, 'test_marker': marker},
        'status': 'pending',
    }


def main():
    require(storage.TABLE == EXPECTED_PROD_TABLE, 'Original storage module table name is expected')
    require(bool(os.getenv('SUPABASE_URL')) and bool(os.getenv('SUPABASE_KEY')),
            'Supabase credentials are present')
    # Redirect ALL underlying storage requests BEFORE any call to insert/read/update.
    storage.TABLE = TEST_TABLE
    require(storage.TABLE == TEST_TABLE, 'Storage redirected to the isolated devtest table')
    marker = 'devtest-' + uuid.uuid4().hex
    now = datetime.now(timezone.utc)
    bucket = (now - timedelta(hours=27)).replace(minute=0, second=0, microsecond=0)
    test_ids = []
    completed = False

    try:
        # Verify table exists without altering any records.
        storage.request('GET', filters={'select': 'id,asset,model_version', 'limit': '0'})
        print('Isolated test table schema verified.')

        for asset in ('BTC', 'ETH'):
            result = storage.insert_snapshot(synthetic(asset, marker, bucket, now))
            require(isinstance(result, list) and len(result) == 1,
                    f'{asset} synthetic insert returned exactly one row')
            test_ids.append(int(result[0]['id']))

        # Exact same bucket and model, different assets: both should coexist.
        rows = get_records(model_version='eq.' + marker, order='asset.asc')
        require(len(rows) == 2 and {r['asset'] for r in rows} == {'BTC', 'ETH'},
                'Two assets coexist under one model and bucket')
        require(all(r['status'] == 'pending' for r in rows), 'Both synthetic records start pending')

        duplicate = storage.insert_snapshot(synthetic('ETH', marker, bucket, now))
        require(duplicate == [], 'Same-asset duplicate bucket is ignored')
        require(len(get_records(model_version='eq.' + marker)) == 2,
                'Duplicate insert did not create another record')

        btc_id = next(int(r['id']) for r in rows if r['asset'] == 'BTC')
        eth_id = next(int(r['id']) for r in rows if r['asset'] == 'ETH')

        # Cross-asset update MUST be a no-op and leave the BTC record untouched.
        blocked = storage.record_actual(btc_id, 1700.0, now.isoformat(), now.isoformat(), asset='ETH')
        require(blocked == [], 'ETH update cannot modify BTC record')

        # Due query is real, not mocked. It may include older devtest records after
        # prior failed runs, so select the record with this run's marker only.
        due_eth = storage.due_snapshots(asset='ETH', limit=250)
        due_btc = storage.due_snapshots(asset='BTC', limit=250)
        require(any(r['id'] == eth_id for r in due_eth) and all(r['asset'] == 'ETH' for r in due_eth),
                'ETH due query includes ETH test ID and no BTC records')
        require(any(r['id'] == btc_id for r in due_btc) and all(r['asset'] == 'BTC' for r in due_btc),
                'BTC due query includes BTC test ID and no ETH records')

        # Simulate an observed ETH outcome, testing storage state changes only.
        updated = storage.record_actual(eth_id, 1680.0, now.isoformat(), now.isoformat(), asset='ETH')
        require(isinstance(updated, list) and len(updated) == 1 and updated[0]['id'] == eth_id,
                'ETH synthetic evaluation was saved')
        after = get_records(model_version='eq.' + marker)
        eth_after = next(r for r in after if r['asset'] == 'ETH')
        btc_after = next(r for r in after if r['asset'] == 'BTC')
        require(eth_after['status'] == 'evaluated' and float(eth_after['actual_price']) == 1680.0,
                'ETH evaluated record has expected actual price')
        require(btc_after['status'] == 'pending' and btc_after['actual_price'] is None,
                'BTC test record remains unmodified')
        require(storage.record_actual(eth_id, 1690.0, now.isoformat(), now.isoformat(), asset='ETH') == [],
                'Already evaluated ETH record cannot be updated again')
        completed = True
        print('ALL ISOLATED SUPABASE WRITE TESTS PASSED')
    finally:
        # Delete ONLY this run's uniquely marked synthetic rows from test table.
        # If the delete fails, print marker for manual cleanup in the test table.
        try:
            removed = storage.request('DELETE', filters={
                'model_version': 'eq.' + marker,
                'select': 'id',
            }, prefer='return=representation')
            leftover = get_records(model_version='eq.' + marker)
            if leftover:
                raise AssertionError(f'{len(leftover)} test rows remain')
            print(f'CLEANUP VERIFIED: {len(removed)} devtest rows deleted; 0 left')
        except Exception as exc:
            print(f'CLEANUP FAILED in {TEST_TABLE} for model_version={marker}: {exc}')
            raise
        finally:
            storage.TABLE = EXPECTED_PROD_TABLE
    require(completed, 'All isolated checks completed')
    print('CONFIRMED: production directional_signal_history table never targeted')


if __name__ == '__main__':
    main()
