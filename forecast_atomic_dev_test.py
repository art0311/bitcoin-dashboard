"""Isolated Supabase integration test. Never accesses production forecast rows."""
from datetime import datetime, timedelta, timezone
from urllib.parse import urlsplit
from urllib.request import build_opener, HTTPRedirectHandler
from uuid import uuid4
from unittest.mock import patch

import forecast_storage as storage

TEST_TABLE = 'forecast_predictions_dev_test'
ASSETS = ('BTC', 'ETH')


class NoRedirect(HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        return None


def run():
    url, _ = storage._credentials()
    base = urlsplit(url)
    if base.scheme != 'https' or not base.netloc or base.path not in ('', '/') or base.query or base.fragment:
        raise RuntimeError('Expected a bare HTTPS Supabase project URL')
    opener = build_opener(NoRedirect())
    calls = []

    def guarded_open(request, *args, **kwargs):
        dest = urlsplit(request.full_url)
        if (dest.scheme, dest.netloc, dest.path) != (base.scheme, base.netloc, '/rest/v1/' + TEST_TABLE):
            raise RuntimeError('BLOCKED: request outside isolated test table')
        if request.get_method() not in ('GET', 'POST'):
            raise RuntimeError('BLOCKED: only GET and POST permitted')
        calls.append(request.get_method())
        return opener.open(request, *args, **kwargs)

    def check(condition, message):
        if not condition:
            raise AssertionError(message)

    issued = datetime.now(timezone.utc).replace(hour=12, minute=0, second=0, microsecond=0)
    origin = issued.replace(hour=0)
    version = 'atomic-dev-test-' + uuid4().hex

    def make_rows(v, stamp=issued):
        return [dict(asset=a, model=m, model_version=v, forecast_date=stamp.isoformat(),
                     horizon_days=h, target_date=(origin+timedelta(days=h)).isoformat(),
                     starting_price=100.0, predicted_price=100.0 if m == 'No-change baseline' else 101.0)
                for a in ASSETS for h in sorted(storage.VALID_HORIZONS) for m in sorted(storage.BATCH_MODELS)]

    def read(v):
        result = storage._request('GET', query={'model_version': 'eq.'+v, 'select': '*', 'order': 'id.asc', 'limit': '100'})
        check(isinstance(result, list) and len(result)<100, 'Invalid test query response')
        return result

    def reject(fn, expected):
        try:
            fn()
        except storage.StorageError as exc:
            check(expected in str(exc), 'Unexpected error: '+str(exc))
        else:
            raise AssertionError('Expected rejection did not occur')

    with patch.object(storage, 'TABLE', TEST_TABLE), patch.object(storage, 'urlopen', guarded_open):
        print('Target: '+TEST_TABLE, flush=True)
        print('Test run version: '+version, flush=True)
        rows = make_rows(version)
        check(len(rows)==32 and not read(version), 'Expected empty run scope')
        n = len(calls)
        inserted = storage.save_forecast_batch(rows, ASSETS)
        check(len(inserted)==32 and calls[n:]==['POST'], 'Expected one POST for 32 records')
        snapshot = read(version)
        check(len(snapshot)==32, 'Expected 32 stored rows')
        print('PASS: 32 records saved in one POST', flush=True)

        reject(lambda: storage.save_forecast_batch(rows, ASSETS), 'HTTP 409')
        check(read(version)==snapshot, 'Repeat changed existing records')
        print('PASS: exact repeat rejected; original 32 unchanged', flush=True)

        n = len(calls)
        reject(lambda: storage.save_forecast_batch(rows[:-1], ASSETS), 'Incomplete or duplicate')
        check(len(calls)==n, 'Incomplete batch attempted network access')
        print('PASS: incomplete batch rejected before network access', flush=True)

        conflict_version = version+'-conflict'
        mixed = make_rows(conflict_version)
        check(not read(conflict_version), 'Expected empty conflict scope')
        seed = dict(mixed[-1], forecast_date=(issued-timedelta(seconds=1)).isoformat())
        # Deliberately seed ONE isolated row, with a different issuance timestamp.
        storage._request('POST', body=seed, prefer='return=representation')
        before = read(conflict_version)
        check(len(before)==1, 'Expected one seed record')
        reject(lambda: storage.save_forecast_batch(mixed, ASSETS), 'HTTP 409')
        check(read(conflict_version)==before, 'Mixed conflict left partial rows or changed seed')
        check(read(version)==snapshot, 'Original successful batch changed')
        print('PASS: mixed batch (31 new + 1 daily conflict) fully rejected', flush=True)
        print('PASS: 33 isolated records retained for this run (32 + 1 seed); no production requests', flush=True)


if __name__ == '__main__':
    run()
