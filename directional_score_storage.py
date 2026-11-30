"""Server-side storage for versioned directional snapshots.

Use with trusted service-role credentials only. Requests for pending records and
updates are explicitly asset-scoped so BTC data cannot be evaluated as ETH.
"""
from __future__ import annotations

import json
import os
from datetime import datetime, timezone
from urllib.error import HTTPError, URLError
from urllib.parse import urlencode
from urllib.request import Request, urlopen

TABLE = 'directional_signal_history'
ALLOWED_ASSETS = frozenset(('BTC', 'ETH'))


class StoreError(RuntimeError):
    pass


def _asset_code(asset: str) -> str:
    code = str(asset).strip().upper()
    if code not in ALLOWED_ASSETS:
        raise ValueError(f'Unsupported directional asset for storage: {asset!r}')
    return code


def request(method, *, filters=None, payload=None, prefer=None):
    base = os.environ.get('SUPABASE_URL', '').rstrip('/')
    key = os.environ.get('SUPABASE_KEY', '')
    if not base or not key:
        raise StoreError('SUPABASE_URL / SUPABASE_KEY not configured')
    url = f'{base}/rest/v1/{TABLE}'
    if filters:
        url += '?' + urlencode(filters)
    headers = {'apikey': key, 'Authorization': 'Bearer ' + key, 'Accept': 'application/json'}
    if payload is not None:
        headers['Content-Type'] = 'application/json'
    if prefer:
        headers['Prefer'] = prefer
    data = json.dumps(payload, allow_nan=False).encode() if payload is not None else None
    try:
        with urlopen(Request(url, data=data, headers=headers, method=method), timeout=22) as response:
            body = response.read().decode()
            return json.loads(body) if body else []
    except HTTPError as exc:
        raise StoreError(f'Supabase {TABLE}: HTTP {exc.code} (check table/schema/credentials)') from None
    except (URLError, TimeoutError):
        raise StoreError('Supabase network request failed') from None


def insert_snapshot(row):
    """Conflict key includes asset, model version, and half-hour bucket."""
    row = dict(row)
    row['asset'] = _asset_code(row['asset'])
    return request('POST', filters={'on_conflict': 'asset,model_version,sample_bucket'},
                   payload=row, prefer='resolution=ignore-duplicates,return=representation')


def due_snapshots(*, asset: str, limit: int = 250):
    """Never fetch pending records from another asset."""
    code = _asset_code(asset)
    now = datetime.now(timezone.utc).isoformat()
    return request('GET', filters={
        'select': 'id,asset,issued_at,target_at,starting_price,score_up,direction',
        'asset': 'eq.' + code, 'status': 'eq.pending', 'target_at': 'lte.' + now,
        'order': 'target_at.asc', 'limit': str(limit),
    })


def record_actual(row_id, actual, price_at, eval_at, *, asset: str):
    """Updates require BOTH row ID and asset, with pending status retained."""
    code = _asset_code(asset)
    return request('PATCH', filters={
        'id': 'eq.' + str(row_id), 'asset': 'eq.' + code,
        'status': 'eq.pending', 'select': 'id',
    }, payload={
        'actual_price': actual, 'actual_price_at': price_at,
        'evaluated_at': eval_at, 'status': 'evaluated',
    }, prefer='return=representation')
