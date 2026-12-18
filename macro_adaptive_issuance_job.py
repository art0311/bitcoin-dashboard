"""Phase 9L Step 6: manual prospective macro adaptive timing issuance.

    python macro_adaptive_issuance_job.py --dry-run
    python macro_adaptive_issuance_job.py --save

SAVE issues only still-forward, unchanged-model conditional windows on a
freshness-verified completed UTC candle; the issue time comes from Supabase.
This is NOT a daily adaptive forecast revision, or a price/trading forecast.
"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone, timedelta
import json
import os
from urllib.error import HTTPError, URLError
from urllib.parse import urlencode
from urllib.request import Request, urlopen

import pandas as pd

from macro_cycle_snapshot_job import load_dashboard_module, verified_daily_prices
from macro_forecast_revision_audit import build_revision_preview, MODEL_KIND

TABLE = 'macro_adaptive_forecast_issuances'
PREDECESSORS = {'Recovery buy': 'Accumulate', 'Exit watch': 'Recovery buy'}


def _request(method: str, query=None, payload=None):
    url = os.environ.get('SUPABASE_URL', '').rstrip('/')
    key = os.environ.get('SUPABASE_KEY', '')
    if not url.startswith('https://') or not key:
        raise RuntimeError('Supabase service-role secrets missing; no write attempted')
    url += '/rest/v1/' + TABLE
    if query:
        url += '?' + urlencode(query)
    headers = {'apikey': key, 'Authorization': 'Bearer ' + key,
               'Accept': 'application/json'}
    if payload is not None:
        headers['Content-Type'] = 'application/json'
        headers['Prefer'] = 'resolution=ignore-duplicates,return=representation'
    req = Request(url, data=json.dumps(payload).encode() if payload is not None else None,
                  headers=headers, method=method)
    try:
        with urlopen(req, timeout=25) as resp:
            raw = resp.read()
            return json.loads(raw) if raw else []
    except HTTPError as exc:
        detail = exc.read().decode('utf-8', errors='replace')[:450]
        raise RuntimeError(f'Supabase returned HTTP {exc.code}: {detail}') from exc
    except URLError as exc:
        raise RuntimeError(f'Supabase connection failed: {exc.reason}') from exc


def _observed_first(signals, last):
    recent = signals.loc[signals.date.between(pd.Timestamp('2026-11-03'), last)]
    observed = {}
    for stage, col in [('Accumulate','early_event'), ('Recovery buy','recovery_entry_event'),
                       ('Exit watch','exit_event')]:
        hit = recent.loc[recent[col]]
        observed[stage] = hit.date.iloc[0] if not hit.empty else None
    return observed


def build_candidates(dashboard, daily, now):
    """Calculate as-of-only predictions: no later candles, no borrowed issue time."""
    if daily.empty or daily.date.isna().any() or daily.date.duplicated().any():
        raise RuntimeError('Invalid daily candle history')
    latest = pd.Timestamp(daily.date.iloc[-1]).normalize()
    if latest > pd.Timestamp(now.date() - timedelta(days=1)):
        raise RuntimeError('Uncompleted candle in source; no forecast may be issued')
    signals = dashboard.adaptive_signals(daily)
    history, windows = dashboard.historical_zone_analog(signals)
    if history.empty or windows.empty:
        return []
    observed = _observed_first(signals,latest)
    preview = build_revision_preview(history,windows,observed,latest,True)
    eligible=[]
    for row in preview.to_dict('records'):
        stage=row['Stage']
        if stage not in PREDECESSORS:
            continue
        # Pandas missing dates may be None, NaN or NaT. In particular, the Exit watch
        # row has no conditional dates before Recovery buy is confirmed.
        if (pd.isna(row['Deterministic candidate key'])
                or pd.isna(row['Conditional earliest'])
                or pd.isna(row['Conditional midpoint'])
                or pd.isna(row['Conditional latest'])
                or pd.isna(row['Predecessor event (observed)'])):
            continue
        # Never issue a historical result or a past/active/expired window as a forward issuance.
        if (pd.notna(row['Observed target'])
                or pd.Timestamp(row['Conditional earliest']).date() <= now.date()):
            print(f'SKIPPED_{stage.upper().replace(" ", "_")}: target observed or earliest window already reached')
            continue
        anchor=pd.Timestamp(row['Predecessor event (observed)'])
        if anchor > latest:
            raise RuntimeError('Predecessor event later than latest candle')
        rec={
            'candidate_key': row['Deterministic candidate key'],
            'model_kind': MODEL_KIND,
            'asset': 'BTC', 'cycle': 2026, 'stage':stage,
            'predecessor_stage':PREDECESSORS[stage],
            'predecessor_candle_utc':row['Predecessor event (observed)'],
            'asof_candle_utc': row['As-of completed UTC candle'],
            'original_midpoint_utc':row['Original midpoint'],
            'earliest_utc':row['Conditional earliest'],
            'middle_utc':row['Conditional midpoint'],
            'latest_utc':row['Conditional latest'],
            'historical_pairs':int(row['Historical pairs']),
        }
        if rec['historical_pairs'] < 2:
            continue
        eligible.append(rec)
    return eligible


def plan_versions(candidates, saved):
    """Use same candidate identity for reruns, and link a genuinely revised version."""
    result=[]
    existing={r['candidate_key']:r for r in saved}
    for rec in candidates:
        if rec['candidate_key'] in existing:
            print(f'ALREADY_ISSUED: {rec["stage"]}, candidate={rec["candidate_key"]}')
            continue
        past=[x for x in saved if x['stage']==rec['stage'] and x['model_kind']==MODEL_KIND]
        next_record=dict(rec)
        if past:
            newest=max(past,key=lambda x:(x['issued_at_utc'],int(x['id'])))
            next_record['supersedes_id']=int(newest['id'])
        result.append(next_record)
    return result


def run(*, save=False, now=None, load_prices=None, loader=None):
    now=now or datetime.now(timezone.utc)
    if now.tzinfo is None:
        raise ValueError('Timestamp must be UTC aware')
    dashboard = (loader or load_dashboard_module)()
    # Strict source verification for writes; preview can inspect a slightly late candle.
    daily=(load_prices or verified_daily_prices)(now, preview_stale=not save)
    latest=pd.Timestamp(daily.date.iloc[-1]).normalize()
    expected=pd.Timestamp(now.date()-timedelta(days=1))
    print(f'VERIFIED_SOURCE_CANDLE={latest.date()} EXPECTED={expected.date()} MODE={"SAVE" if save else "DRY_RUN"}')
    if save and latest != expected:
        raise RuntimeError('Incomplete or delayed source candle; refusing issuance')
    candidates=build_candidates(dashboard,daily,now)
    for c in candidates:
        print('CANDIDATE: stage={stage} key={candidate_key} asof={asof_candle_utc} '
              'anchor={predecessor_candle_utc} window={earliest_utc}/{middle_utc}/{latest_utc}'.format(**c))
    if not save:
        print(f'DRY_RUN: {len(candidates)} forward candidate(s). No database calls/writes, no issuance.')
        return {'mode':'dry_run','eligible':len(candidates),'saved':0}
    if not candidates:
        print('NO_FORWARD_CANDIDATE: nothing to issue. No writes.')
        return {'mode':'save','eligible':0,'saved':0}
    saved=_request('GET',{'select':'id,candidate_key,model_kind,stage,issued_at_utc',
                           'model_kind':f'eq.{MODEL_KIND}', 'limit':'200',
                           'order':'issued_at_utc.asc'})
    if not isinstance(saved,list) or len(saved)>=200:
        raise RuntimeError('Ledger query ambiguous/too large; refusing writes')
    new=plan_versions(candidates,saved)
    if not new:
        print('UNCHANGED_CANDIDATES: no inserts, original issuances preserved')
        return {'mode':'save','eligible':len(candidates),'saved':0}
    inserted=_request('POST', {'on_conflict':'candidate_key'},new)
    if not isinstance(inserted,list):
        raise RuntimeError('Unexpected insert result; inspect database before retry')
    for r in inserted:
        print(f'ISSUED: id={r["id"]} stage={r["stage"]} '
              f'issued_at_utc={r["issued_at_utc"]} candidate={r["candidate_key"]}')
    print(f'SAVE_COMPLETE: {len(inserted)} inserted, {len(new)-len(inserted)} duplicate(s); '
          'all older versions retained, no existing macro snapshot changes')
    return {'mode':'save','eligible':len(candidates),'saved':len(inserted)}


def _test():
    import types
    from macro_adaptive_timing import BASE
    # Small deterministic parity test: build same preview as the UI.
    h = pd.DataFrame([{'Cycle':year,'Stage':stage,'Offset':off}
                      for year,a,r,e in [(2014,20,120,560),(2018,30,180,700),(2022,40,220,820)]
                      for stage,off in [('Accumulate',a),('Recovery buy',r),('Exit watch',e)]])
    w = pd.DataFrame([{'Stage':'Recovery buy','Earliest':BASE+pd.Timedelta(days=120),
                       'Middle':BASE+pd.Timedelta(days=180),'Latest':BASE+pd.Timedelta(days=220)}])
    signals = pd.DataFrame({'date':pd.date_range('2026-11-03',periods=90)})
    signals['early_event']=signals.date.eq(pd.Timestamp('2026-11-23'))
    signals['recovery_entry_event']=False; signals['exit_event']=False
    fake=types.SimpleNamespace(adaptive_signals=lambda _: signals,
                               historical_zone_analog=lambda _: (h,w))
    daily=pd.DataFrame({'date':pd.date_range('2026-11-03',periods=50), 'close':50000.})
    t=datetime(2026,12,23,tzinfo=timezone.utc)
    rows=build_candidates(fake,daily,t)
    assert len(rows)==1 and rows[0]['stage']=='Recovery buy'
    assert rows[0]['predecessor_candle_utc']=='2026-11-23'
    assert all('issued_at_utc' not in r for r in rows)  # Supabase server owns issue times
    assert len(plan_versions(rows, []))==1
    # Regression: an unconfirmed Exit watch may have pandas NaT dates.
    # It must be ignored instead of comparing NaT against a datetime.date.
    original_preview = globals()['build_revision_preview']
    try:
        globals()['build_revision_preview'] = lambda *args: pd.DataFrame([{
            'Stage': 'Exit watch',
            'Deterministic candidate key': None,
            'Conditional earliest': pd.NaT,
            'Conditional midpoint': pd.NaT,
            'Conditional latest': pd.NaT,
            'Predecessor event (observed)': pd.NaT,
            'Observed target': pd.NaT,
        }])
        assert build_candidates(fake, daily, t) == []
    finally:
        globals()['build_revision_preview'] = original_preview
    old=dict(rows[0]);old.update(id=1,issued_at_utc='2026-12-23T12:00:00+00:00')
    assert not plan_versions(rows,[old])
    revised=dict(rows[0]);revised['candidate_key']='f'*24
    assert plan_versions([revised],[old])[0]['supersedes_id']==1
    # Confirm old anchors can be the basis of a NOW-issued forward forecast.
    print('Phase 9L Step 6 issuance tests passed')

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--dry-run',action='store_true',help='No database calls or issuance')
    p.add_argument('--save',action='store_true',help='Append approved, fresh prospective forecast issuances')
    p.add_argument('--self-test',action='store_true')
    a=p.parse_args()
    if sum(bool(x) for x in (a.dry_run,a.save,a.self_test)) != 1:
        p.error('Choose exactly one of --dry-run, --save, --self-test')
    if a.self_test:_test()
    else:run(save=a.save)
