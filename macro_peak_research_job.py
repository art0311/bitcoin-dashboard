"""Phase 10C Step 5B — prospective peak-date research issuance only.

--dry-run: verified completed UTC candle + SELECT only; print proposed rows.
--save: append current eligible variant(s) to the separate research ledger.
--self-test: synthetic guards; no network, credentials or database writes.

No historical backfill, no official forecast writes, no orders. Peak target is
the earliest highest BTC daily close in the completed 2026–2030 fixed cycle.
The current milestone stage must be observed at recording time.
"""
from __future__ import annotations

import argparse
from datetime import date, datetime, timezone, timedelta
import json
import os
from statistics import median
from urllib.error import HTTPError, URLError
from urllib.parse import urlencode
from urllib.request import Request, urlopen

import pandas as pd

TABLE = 'macro_peak_research_issuances'
MODEL = 'peak_milestone_research_v1'
CYCLE = 2026
BASE = date(2026, 11, 3)
END = date(2030, 11, 5)
TRAINING = {
    'training_cycles': [2014, 2018, 2022],
    'midterm_lags_days': [1138, 1098, 1063],
    'recovery_lags_days': [1019, 977, 996],
    'halving_lags_days': [525, 546, 534],
}
VARIANTS = {
    'Midterm only': 'midterm_only',
    'Recovery only': 'recovery_only',
    'Halving only': 'halving_only',
    'Recovery + halving': 'recovery_halving',
}
FIELDS = (
    'asset', 'cycle', 'model_kind', 'variant', 'asof_candle_utc',
    'midterm_anchor_utc', 'recovery_anchor_utc', 'halving_anchor_utc',
    'earliest_utc', 'middle_utc', 'latest_utc', *TRAINING,
)
SIGNATURE_FIELDS = tuple(k for k in FIELDS if k != 'asof_candle_utc')


def request(method, query=None, rows=None):
    """Only this table; GET or insert-ignore, no mutation methods."""
    if (method == 'GET' and rows is not None or
            method == 'POST' and not rows or method not in ('GET', 'POST')):
        raise ValueError('Unsupported research ledger operation')
    url = os.environ.get('SUPABASE_URL', '').rstrip('/')
    key = os.environ.get('SUPABASE_KEY', '')
    if not url.startswith('https://') or not key:
        raise RuntimeError('Missing SUPABASE_URL or service-role SUPABASE_KEY')
    endpoint = f'{url}/rest/v1/{TABLE}'
    if query:
        endpoint += '?' + urlencode(query)
    headers = {'apikey': key, 'Authorization': 'Bearer ' + key, 'Accept': 'application/json'}
    if method == 'POST':
        headers.update({'Content-Type': 'application/json',
                        'Prefer': 'resolution=ignore-duplicates,return=representation'})
    req = Request(endpoint, data=json.dumps(rows).encode('utf-8') if rows else None,
                  headers=headers, method=method)
    try:
        with urlopen(req, timeout=25) as response:
            raw = response.read()
            result = json.loads(raw) if raw else []
            if not isinstance(result, list):
                raise RuntimeError('Unexpected peak research ledger response')
            return result
    except HTTPError as exc:
        detail = exc.read().decode('utf-8', errors='replace')[:350]
        raise RuntimeError(f'Peak research ledger HTTP {exc.code}: {detail}') from exc
    except URLError as exc:
        raise RuntimeError(f'Peak research ledger connection failed: {exc.reason}') from exc


def get_issuances():
    return request('GET', {
        'select': ','.join(('id', 'issued_at_utc', *FIELDS)),
        'asset': 'eq.BTC', 'cycle': f'eq.{CYCLE}', 'model_kind': f'eq.{MODEL}',
        'order': 'issued_at_utc.asc,id.asc', 'limit': '5',
    })


def submit_issuances(rows):
    return request('POST', {
        'on_conflict': 'asset,cycle,model_kind,variant',
    }, rows)


def day(value):
    if value is None or pd.isna(value):
        return None
    t = pd.Timestamp(value)
    if t.tzinfo:
        t = t.tz_convert('UTC')
    return t.date()


def date_text(value):
    d = day(value)
    return d.isoformat() if d is not None else None


def utc_now(value=None):
    t = value if value is not None else datetime.now(timezone.utc)
    if t.tzinfo is None or t.utcoffset() is None:
        raise ValueError('Issue time must be timezone-aware')
    return t.astimezone(timezone.utc)


def frozen_training(lags):
    """Do not silently train a different V1 model after a source correction."""
    ordered = lags.sort_values('Cycle')
    got = {'training_cycles': ordered.Cycle.tolist(),
           'midterm_lags_days': ordered['Midterm lag (days)'].tolist(),
           'recovery_lags_days': ordered['Recovery Buy lag (days)'].tolist(),
           'halving_lags_days': ordered['Halving lag (days)'].tolist()}
    if got != TRAINING:
        raise RuntimeError(f'Frozen V1 training inputs differ; refuse recording. Observed={got}')
    return {k: list(v) for k, v in TRAINING.items()}


def expected_window(variant, recovery, halving):
    """Independent exact-date check of Step 4 calculation (including blend)."""
    if variant == 'midterm_only' and recovery is None and halving is None:
        dates = [(BASE, TRAINING['midterm_lags_days'])]
    elif variant == 'recovery_only' and recovery is not None and halving is None:
        dates = [(recovery, TRAINING['recovery_lags_days'])]
    elif variant == 'halving_only' and recovery is None and halving is not None:
        dates = [(halving, TRAINING['halving_lags_days'])]
    elif (variant == 'recovery_halving' and recovery is not None and
          halving is not None and recovery < halving):
        dates = [(recovery, TRAINING['recovery_lags_days']),
                 (halving, TRAINING['halving_lags_days'])]
    else:
        raise ValueError('Invalid research variant or observed anchor combination')
    offsets = [(d-BASE).days for d, _ in dates]
    analogs = [sum(offsets[j]+lags[i] for j, (_, lags) in enumerate(dates))//len(dates)
               for i in range(len(TRAINING['training_cycles']))]
    middle = sum(offsets[j]+int(median(lags)) for j, (_, lags) in enumerate(dates))//len(dates)
    return tuple(BASE+timedelta(days=n) for n in (min(analogs), middle, max(analogs)))


def validate_payload(row, issued_day=None):
    """Check schema and frozen model math; issue-window guard if supplied."""
    if not all(k in row for k in FIELDS):
        raise ValueError('Research issuance missing required fields')
    if (row['asset'], row['cycle'], row['model_kind']) != ('BTC', CYCLE, MODEL):
        raise ValueError('Research issuance model scope mismatch')
    if any(row[k] != v for k, v in TRAINING.items()):
        raise ValueError('Research issuance training inputs differ from frozen V1')
    asof = day(row['asof_candle_utc'])
    midterm = day(row['midterm_anchor_utc'])
    recovery, halving = day(row['recovery_anchor_utc']), day(row['halving_anchor_utc'])
    if midterm != BASE or asof is None or not BASE <= asof < END:
        raise ValueError('Invalid source or midterm anchor')
    if any(d is not None and not BASE <= d <= asof for d in (recovery, halving)):
        raise ValueError('Unobserved or out-of-cycle milestone')
    window = tuple(day(row[k]) for k in ('earliest_utc', 'middle_utc', 'latest_utc'))
    if window != expected_window(row['variant'], recovery, halving):
        raise ValueError('Research range differs from frozen model calculation')
    if issued_day is not None:
        if asof != issued_day-timedelta(days=1):
            raise ValueError('Only yesterday’s completed UTC candle can be recorded')
        if not issued_day < window[0] <= window[1] <= window[2] < END:
            raise ValueError('Range no longer fully prospective or extends outside target cycle')
    return row


def validate_saved(row):
    stamp = datetime.fromisoformat(str(row['issued_at_utc']).replace('Z', '+00:00'))
    if stamp.tzinfo is None or stamp.utcoffset() is None:
        raise ValueError('Saved research row missing UTC timestamp')
    if int(row['id']) <= 0:
        raise ValueError('Saved research row missing valid ID')
    return validate_payload(row, stamp.astimezone(timezone.utc).date())


def all_candidates(result, lags):
    """Convert only actual dashboard model rows; never use projected milestones."""
    training = frozen_training(lags)
    if not result['fresh'] or tuple(result['training_cycles']) != tuple(TRAINING['training_cycles']):
        raise ValueError('Source or matched training cycles not verified')
    answer = {}
    for _, model in result['rows'].iterrows():
        variant = VARIANTS[model.Model]
        if variant in answer or int(model['Historical cycles']) != len(TRAINING['training_cycles']):
            raise ValueError('Duplicate or mismatched dashboard candidate')
        row = {
            'asset': 'BTC', 'cycle': CYCLE, 'model_kind': MODEL, 'variant': variant,
            'asof_candle_utc': date_text(result['as_of']),
            'midterm_anchor_utc': date_text(result['midterm']),
            'recovery_anchor_utc': date_text(result['recovery']) if variant in ('recovery_only', 'recovery_halving') else None,
            'halving_anchor_utc': date_text(result['halving']) if variant in ('halving_only', 'recovery_halving') else None,
            'earliest_utc': date_text(model['Historical earliest']),
            'middle_utc': date_text(model['Analog midpoint']),
            'latest_utc': date_text(model['Historical latest']),
            **{k: list(v) for k, v in training.items()},
        }
        answer[variant] = validate_payload(row)
    if 'midterm_only' not in answer:
        raise ValueError('Missing baseline candidate')
    return answer


def signatures_match(a, b):
    return all(a[k] == b[k] for k in SIGNATURE_FIELDS)


def plan_issuances(candidates, existing, issue_day, log=False):
    """No late backfill of a passed stage; no repeated or corrected V1 version.

    At halving, record both eligible candidates together (where ordered), so
    the blend and halving-only comparison has the same observation date.
    If a milestone is discovered late after a halving-only row was recorded,
    don't manufacture a matched comparison or overwrite the earlier row.
    """
    if len(existing) > len(VARIANTS):
        raise ValueError('Unexpected ledger size')
    by_variant = {}
    for row in existing:
        validate_saved(row)
        variant = row['variant']
        if variant in by_variant:
            raise ValueError('Duplicate saved V1 variant')
        if day(row['asof_candle_utc']) > issue_day-timedelta(days=1):
            raise ValueError('Saved issuance appears later than current source')
        if variant not in candidates or not signatures_match(row, candidates[variant]):
            raise ValueError(f'Saved {variant} no longer matches model or observed anchors; preserve row and investigate')
        by_variant[variant] = row
    if 'recovery_halving' in by_variant:
        h, b = by_variant.get('halving_only'), by_variant['recovery_halving']
        if (h is None or h['asof_candle_utc'] != b['asof_candle_utc']
                or h['halving_anchor_utc'] != b['halving_anchor_utc']):
            raise ValueError('Saved blend lacks a same-candle halving-only comparison')

    if 'halving_only' in candidates:
        stage = ['halving_only']
        if 'recovery_halving' in candidates:
            stage.append('recovery_halving')
    elif 'recovery_only' in candidates:
        stage = ['recovery_only']
    else:
        stage = ['midterm_only']
    plan, eligible = [], []
    for variant in stage:
        row = candidates[variant]
        try:
            validate_payload(row, issue_day)
        except ValueError as exc:
            if log:
                print(f'PEAK_SKIP: variant={variant} reason={exc}')
            continue
        eligible.append(variant)
        if variant in by_variant:
            if log:
                print(f'PEAK_ALREADY_RECORDED: variant={variant} id={by_variant[variant]["id"]}')
            continue
        if variant == 'recovery_halving' and ('halving_only' in by_variant or 'halving_only' not in eligible):
            if log:
                print('PEAK_SKIP: recovery_halving requires a new eligible halving-only comparison in the same run')
            continue
        plan.append(row)
    if log:
        for variant in candidates:
            if variant not in stage and variant not in by_variant:
                print(f'PEAK_SKIP_PAST_STAGE: {variant}; no backfill')
    return plan


def run(save=False, now=None, price_loader=None, dashboard_loader=None,
        ledger_loader=None, submit=None, actual_halvings=None):
    from macro_adaptive_timing import exit_timing_coverage, peak_anchor_research, current_peak_outlook
    if price_loader is None or dashboard_loader is None:
        from macro_cycle_snapshot_job import verified_daily_prices, load_dashboard_module
        price_loader = price_loader or verified_daily_prices
        dashboard_loader = dashboard_loader or load_dashboard_module
    if actual_halvings is None:
        from macro_cycle_live import HALVINGS
        actual_halvings = HALVINGS
    now = utc_now(now)
    issue_day = now.date()
    daily = price_loader(now, preview_stale=False)
    if daily.empty:
        raise RuntimeError('No completed source candles')
    asof = day(daily.date.iloc[-1])
    expected = issue_day-timedelta(days=1)
    print(f'PEAK_SOURCE: last={asof} expected={expected}')
    if asof != expected:
        raise RuntimeError('Source is stale or incomplete. No record saved.')
    dashboard = dashboard_loader()
    signals = dashboard.adaptive_signals(daily)
    if signals.empty or day(signals.date.iloc[-1]) != asof:
        raise RuntimeError('Signal source differs from verified completed candle')
    history, _ = dashboard.historical_zone_analog(signals)
    audit, incomplete = exit_timing_coverage(signals, history)
    lags, _, _, excluded = peak_anchor_research(audit)
    if incomplete or excluded:
        raise RuntimeError(f'Frozen training coverage incomplete: {incomplete+excluded}')
    frozen_training(lags)
    result = current_peak_outlook(signals, lags, asof, actual_halvings, True)
    candidates = all_candidates(result, lags)
    read = ledger_loader or get_issuances
    existing = read()
    plan = plan_issuances(candidates, existing, issue_day, log=True)
    print(f'PEAK_MILESTONES: midterm={date_text(result["midterm"])} '
          f'recovery={date_text(result["recovery"])} halving={date_text(result["halving"])}')
    for row in plan:
        print('PEAK_CANDIDATE: ' + json.dumps(row, sort_keys=True))
    print(f'PEAK_RESEARCH_PLAN: existing={len(existing)} new={len(plan)} mode={"SAVE" if save else "DRY_RUN"}')
    if not save:
        print('DRY_RUN: Supabase SELECT only; no INSERT, UPDATE or official forecast issuance.')
        return {'existing': len(existing), 'new': len(plan), 'saved': 0}
    if not plan:
        print('NO_NEW_PEAK_ISSUANCE: existing history unchanged.')
        return {'existing': len(existing), 'new': 0, 'saved': 0}
    # Database sets actual issuance time and enforces the previous-candle
    # constraint; the unique variant key prevents races from rewriting rows.
    submitted = (submit or submit_issuances)(plan)
    if not isinstance(submitted, list) or len(submitted) > len(plan):
        raise RuntimeError('Unexpected insert result')
    for row in submitted:
        validate_saved(row)
    # Read after insert, including conflict-ignored rows from another run.
    final = read()
    plan_issuances(candidates, final, issue_day)
    final_by_variant = {r['variant']: r for r in final}
    for row in plan:
        stored = final_by_variant.get(row['variant'])
        if stored is None or not signatures_match(row, stored):
            raise RuntimeError(f'Could not verify saved research variant {row["variant"]}')
        print(f'PEAK_RECORDED: variant={stored["variant"]} id={stored["id"]} '
              f'issued_at={stored["issued_at_utc"]} midpoint={stored["middle_utc"]}')
    print(f'PEAK_SAVE_COMPLETE: inserted={len(submitted)} total={len(final)}; no official forecast changes')
    return {'existing': len(existing), 'new': len(plan), 'saved': len(submitted)}


def self_test():
    from macro_adaptive_timing import current_peak_outlook
    # All dates below beyond the historical replay are synthetic test inputs.
    lags = pd.DataFrame({
        'Cycle': [2014, 2018, 2022],
        'Midterm': pd.to_datetime(['2014-11-04','2018-11-06','2022-11-08']),
        'Recovery Buy': pd.to_datetime(['2015-03-03','2019-03-07','2023-01-14']),
        'Halving': pd.to_datetime(['2016-07-09','2020-05-11','2024-04-20']),
        'Cycle end (exclusive)': pd.to_datetime(['2018-11-06','2022-11-08','2026-11-03']),
        'Midterm lag (days)': TRAINING['midterm_lags_days'],
        'Recovery Buy lag (days)': TRAINING['recovery_lags_days'],
        'Halving lag (days)': TRAINING['halving_lags_days'],
    })
    signals = pd.DataFrame({'date': pd.date_range(BASE, '2028-05-01'), 'recovery_entry_event': False})
    recovery, halving = date(2027,3,1), date(2028,4,1)
    signals.loc[signals.date.eq(pd.Timestamp(recovery)), 'recovery_entry_event'] = True

    def generate(asof, data=signals, half=(halving,)):
        result = current_peak_outlook(data, lags, asof, half, True)
        return all_candidates(result, lags)

    def stored(row, i):
        issue = day(row['asof_candle_utc'])+timedelta(days=1)
        return dict(row, id=i, issued_at_utc=f'{issue.isoformat()}T01:00:00Z')

    init_day=date(2026,12,19)
    a=generate(init_day-timedelta(days=1))
    plan=plan_issuances(a,[],init_day)
    assert len(plan)==1 and plan[0]['variant']=='midterm_only'
    assert [plan[0][k] for k in ('earliest_utc','middle_utc','latest_utc')]==['2029-10-01','2029-11-05','2029-12-15']
    initial=stored(plan[0],1)
    assert not plan_issuances(a,[initial],init_day)
    b=generate(init_day)
    assert not plan_issuances(b,[initial],init_day+timedelta(days=1))
    rd=recovery+timedelta(days=1)
    c=generate(recovery)
    plan=plan_issuances(c,[initial],rd)
    assert len(plan)==1 and plan[0]['variant']=='recovery_only'
    # A missing baseline after recovery is not retrospectively issued.
    assert [r['variant'] for r in plan_issuances(c,[],rd)]==['recovery_only']
    rec=stored(plan[0],2)
    hd=halving+timedelta(days=1)
    d=generate(halving)
    plan=plan_issuances(d,[initial,rec],hd)
    assert [r['variant'] for r in plan]==['halving_only','recovery_halving']
    saved=[initial,rec,stored(plan[0],3),stored(plan[1],4)]
    assert not plan_issuances(generate(halving+timedelta(days=1)),saved,hd+timedelta(days=1))
    # A halving-only issuance already recorded cannot retroactively gain a same-stage blend.
    assert not plan_issuances(d,saved[:3],hd)
    # Halving with no observed recovery is single-anchor only.
    no_rec=signals.assign(recovery_entry_event=False)
    assert [r['variant'] for r in plan_issuances(generate(halving,no_rec),[initial],hd)]==['halving_only']
    # Valid chronology and fixed model arithmetic are enforced for all saved records.
    for bad in [dict(initial,middle_utc='2029-11-06'),dict(initial,issued_at_utc='2026-12-18T01:00:00Z')]:
        try: plan_issuances(a,[bad],init_day)
        except ValueError: pass
        else: raise AssertionError('Invalid saved row accepted')
    try: plan_issuances(a,[initial,initial],init_day)
    except ValueError: pass
    else: raise AssertionError('Duplicate ledger row accepted')
    bad_lags=lags.copy()
    bad_lags.loc[0,'Midterm lag (days)']+=1
    try: frozen_training(bad_lags)
    except RuntimeError: pass
    else: raise AssertionError('Changed training lags accepted')
    try: validate_payload(a['midterm_only'],init_day+timedelta(days=1))
    except ValueError: pass
    else: raise AssertionError('Stale candle accepted')
    print('PEAK_RESEARCH_SELF_TEST: PASS — frozen inputs, chronology, no backfill, pair comparison, deduplication, exact dates, stale guard')


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    mode=parser.add_mutually_exclusive_group(required=True)
    mode.add_argument('--dry-run',action='store_true')
    mode.add_argument('--save',action='store_true')
    mode.add_argument('--self-test',action='store_true')
    args=parser.parse_args()
    if args.self_test:
        self_test()
    else:
        run(save=args.save)


if __name__=='__main__':
    main()
