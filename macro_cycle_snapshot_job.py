"""Phase 9J Step 10: append-only BTC cycle-analog forecast snapshots.

Run from repository root, on a trusted backend only:
  python macro_cycle_snapshot_job.py              # dry-run, no database writes
  python macro_cycle_snapshot_job.py --save       # requires Supabase secret and SQL table

No Streamlit UI writes, orders, or scheduler modifications. The forecast
is a historical-analog window, NOT an AI forecast or a price prediction.
"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone, timedelta
import importlib.util
import json
import os
from pathlib import Path
import sys
from urllib.error import HTTPError, URLError
from urllib.parse import urlencode
from urllib.request import Request, urlopen

import pandas as pd
from macro_cycle_live import refresh

ROOT = Path(__file__).resolve().parent
TABLE = 'macro_cycle_forecast_snapshots'
MODEL = 'historical_analog_first_signal_v1'
STAGES = {'Recovery buy', 'Exit watch', 'Accumulate'}


def dashboard_page_path(root: Path | None = None) -> Path:
    """Resolve the single Macro Cycle page during DEV/PROD filename alignment."""
    pages = (ROOT if root is None else Path(root)) / 'pages'
    candidates = (
        pages / '0_Macro_Cycle_Intelligence.py',
        pages / 'Macro_Cycle_Intelligence.py',
    )
    present = [page for page in candidates if page.is_file()]
    if len(present) != 1:
        found = ', '.join(str(page) for page in present) or 'none'
        raise RuntimeError(
            'Expected exactly one Macro Cycle dashboard source '
            f'({candidates[0]} or {candidates[1]}); found: {found}'
        )
    return present[0]


def load_dashboard_module():
    page = dashboard_page_path()
    spec = importlib.util.spec_from_file_location('macro_cycle_dashboard_step10', page)
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    for name in ('adaptive_signals', 'dated_forecast_rows'):
        if not hasattr(module, name):
            raise RuntimeError(f'Dashboard is missing required function: {name}')
    return module


def verified_daily_prices(now: datetime, preview_stale: bool = False, catch_up: bool = False) -> pd.DataFrame:
    path = ROOT / 'macro_cycle_data' / 'daily_indicators.csv'
    if not path.is_file():
        raise RuntimeError(f'Missing research price history: {path}')
    frame = pd.read_csv(path, usecols=['date', 'close'])
    frame.date = pd.to_datetime(frame.date)
    frame = frame.sort_values('date')
    if frame.date.isna().any() or frame.date.duplicated().any() or not frame.date.diff().dropna().eq(pd.Timedelta(days=1)).all():
        raise RuntimeError('Historical research price dates are not contiguous')
    indexed = frame.set_index('date')['close']
    # Reuses the same overlap and daily completeness checks as the dashboard.
    # Does not backfill guesses if Yahoo data is incomplete or mismatched.
    refreshed, max_error = refresh(indexed)
    expected = pd.Timestamp(now.date() - timedelta(days=1))
    if refreshed.empty:
        raise RuntimeError('No completed UTC candles returned; no snapshots saved.')
    last = pd.Timestamp(refreshed.date.iloc[-1]).normalize()
    if last != expected:
        lag = (expected - last).days
        if (preview_stale and 1 <= lag <= 7) or (catch_up and 0 <= lag <= 14):
            print(f'HISTORICAL_PREVIEW ONLY: expected {expected.date()}, latest available {last.date()} '
                  f'({lag} day(s) behind). No writes permitted.')
        else:
            raise RuntimeError(f'Latest completed UTC candle missing: expected {expected.date()}, got '
                               f'{last}. No snapshots saved.')
    if max_error > 0.02:
        raise RuntimeError(f'Cross-source discrepancy {max_error:.2%}; no snapshots saved')
    return refreshed


def build_rows(dashboard, daily, now: datetime) -> list[dict]:
    sig = dashboard.adaptive_signals(daily)
    rows = dashboard.dated_forecast_rows(sig, True, issue_time=now)
    if rows.empty:
        return []
    asof = daily.date.iloc[-1].date().isoformat()
    future = rows[rows.issue_status.eq('forward_forecast')].copy()
    records = []
    for row in future.to_dict('records'):
        if row['stage'] not in STAGES or row['asof_candle_utc'] != asof:
            raise RuntimeError('Bad generated forecast stage or observation candle')
        records.append({
            'asof_candle_utc': row['asof_candle_utc'],
            'issued_at_utc': row['issued_at_utc'],
            'cycle': int(row['cycle']),
            'stage': row['stage'],
            'earliest_utc': row['earliest_utc'],
            'middle_utc': row['middle_utc'],
            'latest_utc': row['latest_utc'],
            'model_kind': row['model_kind'],
            'historical_cycles': int(row['historical_cycles']),
        })
    return records


def _request(method: str, query: dict | None = None, payload: list[dict] | None = None):
    base, key = os.environ.get('SUPABASE_URL', '').rstrip('/'), os.environ.get('SUPABASE_KEY', '')
    if not base.startswith('https://') or not key:
        raise RuntimeError('SUPABASE_URL (https) and SUPABASE_KEY must be configured for --save')
    url = f'{base}/rest/v1/{TABLE}'
    if query:
        url += '?' + urlencode(query)
    headers = {'apikey': key, 'Authorization': f'Bearer {key}', 'Accept': 'application/json'}
    if payload is not None:
        headers['Content-Type'] = 'application/json'
        headers['Prefer'] = 'resolution=ignore-duplicates,return=representation'
    req = Request(url, data=json.dumps(payload).encode() if payload is not None else None,
                  headers=headers, method=method)
    try:
        with urlopen(req, timeout=20) as response:
            body = response.read()
            return json.loads(body) if body else []
    except HTTPError as exc:
        detail = exc.read().decode('utf-8', errors='replace')[:400]
        raise RuntimeError(f'Supabase HTTP {exc.code}: {detail}') from exc
    except URLError as exc:
        raise RuntimeError(f'Supabase connection failed: {exc.reason}') from exc


def save_missing(rows: list[dict]):
    if not rows:
        return (0, 0)
    # Unique SQL constraint provides final race-safe idempotency.
    # PostgREST ignore-duplicates prevents reruns from rewriting old forecasts.
    inserted = _request('POST', query={'on_conflict': 'asof_candle_utc,stage,model_kind'}, payload=rows)
    if not isinstance(inserted, list):
        raise RuntimeError('Unexpected database insert result')
    return len(inserted), len(rows)-len(inserted)



# Phase 9J catch-up: scan every saved observation date, not just MAX(date).
# Reconstructions use prices only through the original observation date, but
# are issued NOW and explicitly marked as reconstructed (not live forecasts).
# Database read permissions are required for --catch-up and --catch-up --save.
def _saved_snapshot_pairs() -> set[tuple[str, str]]:
    pairs = set()
    page_size = 500
    for offset in range(0, 10000, page_size):
        page = _request('GET', query={
            'select': 'asof_candle_utc,stage',
            'cycle': 'eq.2026',
            'model_kind': f'eq.{MODEL}',
            'order': 'asof_candle_utc.asc,stage.asc',
            'limit': str(page_size), 'offset': str(offset),
        })
        if not isinstance(page, list):
            raise RuntimeError('Malformed Supabase snapshot history response')
        for item in page:
            if not isinstance(item, dict) or not item.get('asof_candle_utc') or item.get('stage') not in STAGES:
                raise RuntimeError('Malformed snapshot history row; stopping catch-up')
            pairs.add((str(item['asof_candle_utc']), str(item['stage'])))
        if len(page) < page_size:
            return pairs
    raise RuntimeError('Snapshot history exceeds read safety limit; no catch-up writes')


def catch_up(*, save: bool = False, now: datetime | None = None, max_dates: int = 14) -> str:
    now = now or datetime.now(timezone.utc)
    if now.tzinfo is None:
        raise ValueError('Issue timestamp must be timezone aware')
    if not 1 <= max_dates <= 31:
        raise ValueError('max_dates must be between 1 and 31')

    # Refresh from Yahoo with the same overlap and source-discrepancy checks.
    # Unlike strict mode, a missing newest candle doesn't block earlier gaps.
    dashboard = load_dashboard_module()
    daily = verified_daily_prices(now, preview_stale=True, catch_up=True)
    latest = pd.Timestamp(daily.date.iloc[-1]).normalize()
    expected = pd.Timestamp(now.date() - timedelta(days=1))
    if latest > expected:
        raise RuntimeError('Provider returned an uncompleted candle; refusing catch-up')

    saved = _saved_snapshot_pairs()
    if not saved:
        print('CATCH_UP_NO_BASELINE: No existing records. Run the strict manual SAVE first.')
        return 'no_baseline'
    first_saved = max(pd.Timestamp(min(d for d, _ in saved)), pd.Timestamp('2026-11-03'))
    # Never manufacture rows before the first genuinely recorded baseline.
    available_dates = pd.to_datetime(daily.date).dt.normalize()
    candidates = [d for d in available_dates if first_saved <= d <= latest]
    work = []
    for day in candidates:
        prefix = daily.loc[available_dates <= day].copy()
        # as-of-only rerun: no future candles in any indicator or forecasting input.
        rows = build_rows(dashboard, prefix, now)
        missing = [r for r in rows if (r['asof_candle_utc'], r['stage']) not in saved]
        if not missing:
            continue
        for r in missing:
            r['record_origin'] = 'recorded' if day == expected else 'reconstructed'
        work.append((day, missing))
        if len(work) >= max_dates:
            break

    if not work:
        print(f'CATCH_UP_CURRENT: No missing eligible rows through {latest.date()}. No writes.')
        return 'current'

    planned = sum(len(items) for _, items in work)
    print(f'CATCH_UP_PLAN: {len(work)} missing candle date(s), {planned} eligible snapshot(s). '
          f'Latest available={latest.date()}, expected={expected.date()}.')
    for day, items in work:
        kinds = ','.join(r['stage'] for r in items)
        print(f'  {day.date()}: {kinds} — '
              f"{'recorded' if day == expected else 'reconstructed'} at {now.isoformat()}")
    if not save:
        print('CATCH_UP_DRY_RUN VERIFIED: no database writes.')
        return 'verified'
    totals = [0, 0]
    # Insert sequentially so failed dates are visible and retries are idempotent.
    for day, items in work:
        added, already = save_missing(items)
        totals[0] += added
        totals[1] += already
        print(f'CATCH_UP_SAVED {day.date()}: {added} inserted, {already} already present')
    print(f'CATCH_UP_COMPLETE: {totals[0]} inserted, {totals[1]} already present; '
          'existing rows never updated. Reconstructed forecasts are NOT historical issuance claims.')
    return 'saved'

def run(save=False, now=None, allow_missing_candle=False, preview_stale=False):
    now = now or datetime.now(timezone.utc)
    if now.tzinfo is None:
        raise ValueError('Issue timestamp must be timezone aware')
    if preview_stale and (save or allow_missing_candle):
        raise ValueError('Historical preview cannot be combined with save or allow-missing-candle')
    dashboard = load_dashboard_module()
    try:
        daily = verified_daily_prices(now, preview_stale=preview_stale)
    except RuntimeError as exc:
        # Missing an otherwise expected candle is a normal upstream publication delay.
        # Fail closed for saves and for all other integrity / network / schema failures.
        if allow_missing_candle and not save and str(exc).startswith('Latest completed UTC candle missing:'):
            print(f'SKIPPED_DATA: {exc}')
            print('DRY RUN ONLY: no forecast generated and no Supabase writes.')
            return 'skipped_data'
        raise
    rows = build_rows(dashboard, daily, now)
    print(f'Verified completed UTC candle: {daily.date.iloc[-1].date()} | eligible future stage windows: {len(rows)}')
    for row in rows:
        print(f"  {row['stage']}: {row['earliest_utc']} to {row['latest_utc']} (middle {row['middle_utc']})")
    if preview_stale:
        print('HISTORICAL_PREVIEW COMPLETE: calculations only; source is stale, no forecasts saved or verified as current.')
        return 'historical_preview'
    if not save:
        print('DRY RUN VERIFIED: no database writes. Do not interpret historical analogs as trading instructions.')
        return 'verified'
    inserted, skipped = save_missing(rows)
    print(f'SAVED: {inserted} new snapshot(s), {skipped} already present. Original rows never updated.')
    return 'saved'


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--save', action='store_true', help='Append verified future-only forecasts to Supabase')
    parser.add_argument('--catch-up', action='store_true', help='Find and reconstruct missing saved candle dates using as-of-only data; requires Supabase')
    parser.add_argument('--allow-missing-candle', action='store_true',
                        help='Dry-run only: report an unpublished expected candle as SKIPPED_DATA, not a failure')
    parser.add_argument('--preview-stale', action='store_true',
                        help='Dry-run only: preview calculations on source up to 7 days stale; NEVER save')
    args = parser.parse_args()
    if args.catch_up and (args.preview_stale or args.allow_missing_candle):
        parser.error('--catch-up cannot be combined with --preview-stale or --allow-missing-candle')
    if args.save and args.preview_stale:
        parser.error('--preview-stale cannot be used with --save')
    if args.allow_missing_candle and args.preview_stale:
        parser.error('--preview-stale cannot be combined with --allow-missing-candle')
    if args.save and args.allow_missing_candle:
        parser.error('--allow-missing-candle cannot be used with --save')
    try:
        if args.catch_up:
            status = catch_up(save=args.save)
        else:
            status = run(save=args.save, allow_missing_candle=args.allow_missing_candle,
                         preview_stale=args.preview_stale)
        if status == 'skipped_data':
            print('::notice title=Macro snapshot skipped::Yahoo has not supplied the expected completed UTC candle; no forecasts saved.')
        return 0
    except (RuntimeError, ValueError, KeyError, TypeError) as exc:
        print(f'SNAPSHOT NOT RECORDED: {exc}', file=sys.stderr)
        return 1


if __name__ == '__main__':
    sys.exit(main())
