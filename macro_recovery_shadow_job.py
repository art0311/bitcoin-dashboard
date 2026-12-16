"""Phase 9K Step 22: manual, prospective-only BTC recovery-shadow capture.

No schedule; never executes trades; does not alter existing macro forecasts.
Modes: --dry-run (no DB access), --activate (one-time DB server timestamp),
--save (capture only a newly observed live anchor, mature stored checkpoints).

A historical replay anchor is NEVER inserted. The first eligible anchor must
be (a) strictly after the persisted activation date and (b) exactly the most
recent verified completed UTC candle. Missing anchors are not backdated.
"""
from __future__ import annotations

import argparse
from datetime import datetime, timedelta, timezone
import json
import os
from urllib.error import HTTPError, URLError
from urllib.parse import urlencode
from urllib.request import Request, urlopen

import pandas as pd

from macro_cycle_snapshot_job import verified_daily_prices
from macro_exit_regime import build_regime_context
from macro_exit_transition import build_transition_audit
from macro_exit_bear_stages import build_bear_stages
from macro_exit_episode_research import build_early_episode_levels
from macro_exit_recovery_step21 import (
    OBSERVATION_DAYS, OUTCOME_DAYS, VERSION,
    classify_frozen_checkpoint, observed_episode_anchors,
)

CONTROL = 'macro_recovery_shadow_activation'
EVENTS = 'macro_recovery_shadow_events'
MAX_EVENTS = 1000  # fail closed rather than silently miss unprocessed events


def query_db(table: str, method: str = 'GET', query: dict | None = None,
             row: dict | None = None, prefer: str | None = None):
    base = os.environ.get('SUPABASE_URL', '').rstrip('/')
    key = os.environ.get('SUPABASE_KEY', '').strip()
    if not base.startswith('https://') or not key:
        raise RuntimeError('Missing trusted Supabase URL/key; no writes performed')
    if table not in (CONTROL, EVENTS):
        raise ValueError('Unexpected Supabase table')
    url = f'{base}/rest/v1/{table}'
    if query:
        url += '?' + urlencode(query)
    headers = {
        'apikey': key, 'Authorization': f'Bearer {key}',
        'Accept': 'application/json',
    }
    if row is not None:
        headers['Content-Type'] = 'application/json'
    if prefer:
        headers['Prefer'] = prefer
    req = Request(url, data=json.dumps(row).encode() if row is not None else None,
                  headers=headers, method=method)
    try:
        with urlopen(req, timeout=30) as resp:
            payload = resp.read()
            return json.loads(payload) if payload else []
    except HTTPError as exc:
        detail = exc.read().decode('utf-8', errors='replace')[:300]
        raise RuntimeError(f'Supabase HTTP {exc.code}: {detail}') from exc
    except URLError as exc:
        raise RuntimeError(f'Supabase network error: {exc.reason}') from exc


def activation():
    rows = query_db(CONTROL, query={'select':'activated_at_utc,model_kind','id':'eq.1'})
    if not isinstance(rows, list) or len(rows) > 1:
        raise RuntimeError('Invalid activation lookup')
    if rows and rows[0]['model_kind'] != VERSION:
        raise RuntimeError('Shadow activation has different frozen model version')
    return pd.Timestamp(rows[0]['activated_at_utc']) if rows else None


def activate():
    existing = activation()
    if existing is not None:
        print(f'ALREADY_ACTIVATED: {existing.isoformat()}; never reset automatically')
        return
    # Activation time comes from Supabase now(), not a user-controlled backdate.
    inserted = query_db(CONTROL, 'POST', {'on_conflict':'id'},
                        {'id':1, 'model_kind':VERSION},
                        'resolution=ignore-duplicates,return=representation')
    if not isinstance(inserted, list):
        raise RuntimeError('Unexpected activation result')
    stored = activation()
    if stored is None:
        raise RuntimeError('Activation did not persist')
    print(f'ACTIVATED_AT_UTC: {stored.isoformat()}; earlier anchors ineligible')


def build_watch(daily):
    return build_early_episode_levels(
        build_bear_stages(build_transition_audit(build_regime_context(
            daily[['date','close']].copy()))))


def load_verified(now, strict):
    # Reuse the macro scheduler's source-overlap and no-incomplete-candle rules.
    daily = verified_daily_prices(now, preview_stale=not strict)
    last = pd.Timestamp(daily.date.iloc[-1]).date()
    expected = now.date() - timedelta(days=1)
    if strict and last != expected:
        raise RuntimeError(f'Completed candle stale: expected {expected}, found {last}; no writes')
    return daily, build_watch(daily)


def pending_events():
    rows = query_db(EVENTS, query={
        'select':'record_key,episode_anchor_utc,checkpoint_due_utc,outcome_due_utc,checkpoint_state,checkpoint_price,outcome_price',
        'order':'episode_anchor_utc.asc', 'limit':str(MAX_EVENTS),
    })
    if not isinstance(rows, list) or len(rows) >= MAX_EVENTS:
        raise RuntimeError('Event read limit reached or malformed response; no updates')
    return rows


def get_price(daily, day):
    values = daily.loc[pd.to_datetime(daily.date).dt.date.eq(day), 'close']
    if len(values) != 1:
        raise RuntimeError(f'Completed candle {day} missing/duplicate; no update')
    price = float(values.iloc[0])
    if not (0 < price < float('inf')):
        raise RuntimeError('Invalid completed candle price')
    return price


def process_saved(now, daily, watch):
    cut = activation()
    if cut is None:
        raise RuntimeError('NOT_ACTIVATED: run manual activate first; no writes')
    asof = pd.Timestamp(daily.date.iloc[-1]).date()
    event_rows = pending_events()
    print(f'LIVE_SHADOW: activation={cut.isoformat()}, verified_candle={asof}, existing_events={len(event_rows)}')
    anchors = observed_episode_anchors(watch)
    # Only first warning ON THE LATEST VERIFIED CANDLE can create a new live row.
    # If prior warnings happened while the workflow was inactive, they are not
    # backfilled or misrepresented as prospective observations.
    if not anchors.empty:
        latest_anchor = anchors.iloc[-1]
        anchor_day = pd.Timestamp(latest_anchor['Episode anchor UTC']).date()
        if anchor_day == asof and anchor_day > cut.date():
            new = {
                'record_key':str(latest_anchor['Deterministic record key']),
                'model_kind':VERSION,'asset':'BTC',
                'episode_anchor_utc':str(anchor_day),
                'anchor_severity':int(latest_anchor['Anchor severity']),
                'checkpoint_due_utc':str(anchor_day+timedelta(days=OBSERVATION_DAYS)),
                'outcome_due_utc':str(anchor_day+timedelta(days=OBSERVATION_DAYS+OUTCOME_DAYS)),
            }
            result = query_db(EVENTS,'POST', {'on_conflict':'record_key'}, new,
                              'resolution=ignore-duplicates,return=representation')
            if not isinstance(result,list):
                raise RuntimeError('Unexpected insert response')
            print('ANCHOR_SAVED' if result else 'ANCHOR_ALREADY_PRESENT', anchor_day)
        else:
            print('NO_NEW_ELIGIBLE_ANCHOR: latest replay anchor', anchor_day,
                  '(history is never backfilled)')
    index_for_date = {pd.Timestamp(d).date():i for i,d in enumerate(watch.date)}
    for ev in event_rows:
        key = str(ev['record_key'])
        anchor = pd.Timestamp(ev['episode_anchor_utc']).date()
        if anchor <= cut.date():
            raise RuntimeError('Existing event predates activation date; refusing modification')
        anchor_idx = index_for_date.get(anchor)
        if anchor_idx is None:
            raise RuntimeError('Stored anchor missing in verified contiguous candle history')
        checkpoint = pd.Timestamp(ev['checkpoint_due_utc']).date()
        outcome_date = pd.Timestamp(ev['outcome_due_utc']).date()
        if ev['checkpoint_state'] is None and asof >= checkpoint:
            classification = classify_frozen_checkpoint(watch, anchor_idx)
            if classification['Status'] != 'ELIGIBLE_READ_ONLY':
                raise RuntimeError('Mature checkpoint unexpectedly not eligible')
            if pd.Timestamp(classification['Checkpoint UTC']).date() != checkpoint:
                raise RuntimeError('Checkpoint date differs from stored immutable due date')
            patch = {
                'checkpoint_state':classification['Checkpoint state'],
                'checkpoint_price':get_price(daily,checkpoint),
                'checkpoint_candle_utc':str(checkpoint),
                'checkpoint_issued_at_utc':now.isoformat(),
            }
            updated = query_db(EVENTS,'PATCH', {
                'record_key':f'eq.{key}', 'checkpoint_state':'is.null'}, patch,
                'return=representation')
            if not isinstance(updated,list):
                raise RuntimeError('Unexpected checkpoint update result')
            print('CHECKPOINT_SAVED' if updated else 'CHECKPOINT_ALREADY_PRESENT', anchor)
            if updated:
                ev.update(patch)
        if ev['checkpoint_state'] is not None and ev['outcome_price'] is None and asof >= outcome_date:
            start = float(ev['checkpoint_price'])
            finish = get_price(daily,outcome_date)
            patch = {
                'outcome_price':finish,
                'outcome_return_pct':round(100*(finish/start-1),6),
                'outcome_candle_utc':str(outcome_date),
                'evaluated_at_utc':now.isoformat(),
            }
            updated = query_db(EVENTS,'PATCH', {
                'record_key':f'eq.{key}', 'outcome_price':'is.null'}, patch,
                'return=representation')
            if not isinstance(updated,list):
                raise RuntimeError('Unexpected outcome result')
            print('OUTCOME_SAVED' if updated else 'OUTCOME_ALREADY_PRESENT', anchor)
    print('SAVE_COMPLETE: existing records preserved; no changes to standard macro snapshots')


def main():
    p = argparse.ArgumentParser()
    group = p.add_mutually_exclusive_group(required=True)
    group.add_argument('--dry-run', action='store_true')
    group.add_argument('--activate', action='store_true')
    group.add_argument('--save', action='store_true')
    args = p.parse_args()
    if args.activate:
        activate()
        return
    now = datetime.now(timezone.utc)
    daily, watch = load_verified(now, strict=args.save)
    anchors = observed_episode_anchors(watch)
    recent = anchors.tail(1).to_dict('records') if not anchors.empty else []
    print(f'MODEL={VERSION} VERIFIED_CANDLE={pd.Timestamp(daily.date.iloc[-1]).date()} '
          f'LATEST_REPLAY_ANCHOR={recent} CHECKPOINT_DAYS={OBSERVATION_DAYS} '
          f'OUTCOME_DAYS={OUTCOME_DAYS}')
    if args.dry_run:
        print('DRY_RUN: NO Supabase calls, inserts, updates, or forecasts issued.')
        return
    process_saved(now, daily, watch)


if __name__ == '__main__':
    main()
