"""Phase 10A Step 3 — prospective evidence revision SHADOW ONLY.

python macro_revision_shadow_job.py --dry-run   # GET records, no writes
python macro_revision_shadow_job.py --save      # append ONLY eligible new decisions
python macro_revision_shadow_job.py --self-test

The official adaptive issuance ledger is never modified. No backfill: only the
latest fully verified completed UTC candle may be evaluated. The original
Step 8 hypothesis and ±14-day limit remain unchanged.
Select the latest official issuance BEFORE checking eligibility; never fall back
to a superseded forecast while the latest one is waiting, resolved or expired.
Read-only prospective timing accuracy is derived from saved records and
confirmed completed-candle milestones; no accuracy rows are persisted.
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

ISSUANCE_TABLE = 'macro_adaptive_forecast_issuances'
SHADOW_TABLE = 'macro_revision_shadow_decisions'
MODEL = 'research_evidence_revision_v1'
ISSUANCE_MODEL = 'macro_milestone_conditional_v1'
CYCLE = 2026
STAGES = ('Recovery buy', 'Exit watch')
MIN_ISSUANCE_AGE_DAYS = 14


def request(method, table, query=None, rows=None):
    url = os.environ.get('SUPABASE_URL', '').rstrip('/')
    key = os.environ.get('SUPABASE_KEY', '')
    if not url.startswith('https://') or not key:
        raise RuntimeError('Missing SUPABASE_URL or service-role SUPABASE_KEY')
    endpoint = f'{url}/rest/v1/{table}'
    if query:
        endpoint += '?' + urlencode(query)
    headers = {'apikey':key,'Authorization':'Bearer '+key, 'Accept':'application/json'}
    if rows is not None:
        headers['Content-Type'] = 'application/json'
        headers['Prefer'] = 'resolution=ignore-duplicates,return=representation'
    req = Request(endpoint,
                  data=json.dumps(rows).encode('utf-8') if rows is not None else None,
                  headers=headers, method=method)
    try:
        with urlopen(req, timeout=25) as response:
            raw = response.read()
            result = json.loads(raw) if raw else []
            if not isinstance(result, list):
                raise RuntimeError(f'Unexpected {table} response structure')
            return result
    except HTTPError as exc:
        body=exc.read().decode('utf-8',errors='replace')[:350]
        raise RuntimeError(f'Supabase {table}: HTTP {exc.code}, {body}') from exc
    except URLError as exc:
        raise RuntimeError(f'Supabase {table}: connection error ({exc.reason})') from exc


def get_issuances():
    rows=request('GET', ISSUANCE_TABLE, {
        'select':'id,candidate_key,model_kind,asset,cycle,stage,issued_at_utc,asof_candle_utc,predecessor_candle_utc,original_midpoint_utc,earliest_utc,middle_utc,latest_utc',
        'model_kind':f'eq.{ISSUANCE_MODEL}', 'asset':'eq.BTC', 'cycle':f'eq.{CYCLE}',
        'order':'issued_at_utc.asc,id.asc', 'limit':'200',
    })
    if len(rows)>=200:
        raise RuntimeError('Issuance result limit reached; refuse ambiguous selection')
    return rows


def get_decisions():
    rows=request('GET',SHADOW_TABLE,{
        'select':'id,issuance_id,model_kind,asset,stage,observed_candle_utc,recorded_at_utc,evidence_state,proposed_shift_days,baseline_midpoint_utc,research_midpoint_utc,decision_status',
        'model_kind':f'eq.{MODEL}', 'order':'observed_candle_utc.asc,id.asc',
        'limit':'1000',
    })
    if len(rows)>=1000:
        raise RuntimeError('Shadow decision result limit reached; refuse ambiguous selection')
    return rows


def _day(value):
    if value is None or pd.isna(value):
        return None
    t=pd.Timestamp(value)
    if t.tzinfo:
        t=t.tz_convert('UTC').tz_localize(None)
    return t.normalize()


def eligible_forecasts(issuances, observed, asof, *, log_skips=False):
    """Choose the latest official issuance per stage, THEN check eligibility.

    A newer issuance supersedes older records even during its 14-day waiting
    period. Never fall back to an older eligible row if the latest is ineligible.
    The official ledger is read-only; eligibility uses the fetched ledger.
    """
    asof = _day(asof)
    if asof is None:
        raise RuntimeError('Missing as-of candle for revision eligibility')

    # Pass 1: identify the current official issuance for each independent stage.
    # Do not filter on age, source candle, outcome or end of forecast window yet.
    by_stage = {}
    for rec in issuances:
        if (rec.get('model_kind') != ISSUANCE_MODEL
                or rec.get('asset') != 'BTC'
                or rec.get('cycle') != CYCLE
                or rec.get('stage') not in STAGES):
            continue
        issued_at = pd.Timestamp(rec['issued_at_utc'])
        if pd.isna(issued_at) or issued_at.tzinfo is None:
            raise RuntimeError('Official issuance timestamp missing or timezone-naive')
        ordering = (issued_at.tz_convert('UTC'), int(rec['id']))
        stage = rec['stage']
        if stage not in by_stage or ordering > by_stage[stage][0]:
            by_stage[stage] = (ordering, rec)

    # Pass 2: apply the unchanged prospective gates only to those records.
    eligible = []
    for stage in STAGES:
        if stage not in by_stage:
            if log_skips:
                print(f'REVISION_ELIGIBILITY: stage={stage} status=NO_OFFICIAL_ISSUANCE')
            continue
        _, rec = by_stage[stage]
        issued = _day(rec['issued_at_utc'])
        source = _day(rec['asof_candle_utc'])
        window_end = _day(rec['latest_utc'])
        target = _day(observed.get(stage))
        if source is None or window_end is None:
            raise RuntimeError(f'Invalid official issuance dates: id={rec["id"]}')
        first_possible = issued + pd.Timedelta(days=MIN_ISSUANCE_AGE_DAYS)
        if target is not None and target <= asof:
            status = 'TARGET_ALREADY_OBSERVED'
        elif asof > window_end:
            status = 'FORECAST_WINDOW_EXPIRED'
        elif asof <= issued or asof <= source:
            status = 'NOT_YET_PROSPECTIVE'
        elif asof < first_possible:
            status = 'WAITING_14_DAYS'
        else:
            status = 'ELIGIBLE'
            eligible.append(rec)
        if log_skips:
            print(f'REVISION_ELIGIBILITY: stage={stage} issuance={rec["id"]} '
                  f'status={status} first_possible_candle={first_possible.date()}')
    return eligible


def _utc_timestamp(value):
    ts = pd.Timestamp(value)
    if pd.isna(ts) or ts.tzinfo is None:
        raise ValueError('Missing or timezone-naive ledger timestamp')
    return ts.tz_convert('UTC')


def _date_text(day):
    return day.date().isoformat() if day is not None else None


def _timing_error(midpoint, actual):
    """Signed error: forecast minus confirmed target; negative = early."""
    return (midpoint - actual).days


def _accuracy_window(record):
    lo, mid, hi = (_day(record[k]) for k in
                   ('earliest_utc', 'middle_utc', 'latest_utc'))
    if lo is None or mid is None or hi is None or not lo <= mid <= hi:
        raise ValueError('Invalid recorded official forecast window')
    return lo, mid, hi


def prospective_accuracy(issuances, decisions, observed, asof):
    """One read-only prospective comparison per stage/event, not per version.

    Before the actual milestone: display the ledger dates only. When observed:
    score the first and last official issuances strictly before the target's UTC
    date. The calendar midpoint is a reference captured in the first such row,
    not claimed as a separately issued live prediction. Compare ONE most recent
    pre-target shadow decision for the last eligible official issuance to that
    exact official midpoint. Never select a revision based on realized error.
    The real server-recorded date, not just the observed evidence date, must
    precede the actual target. Same-day cases are conservatively unscored.
    """
    asof = _day(asof)
    if asof is None:
        raise ValueError('Accuracy requires a completed source candle')
    by_stage = {stage: [] for stage in STAGES}
    ids = set()
    for rec in issuances:
        if (rec.get('model_kind') != ISSUANCE_MODEL or rec.get('asset') != 'BTC'
                or rec.get('cycle') != CYCLE or rec.get('stage') not in STAGES):
            continue
        rec_id = int(rec['id'])
        if rec_id in ids:
            raise ValueError('Duplicate official issuance ID in accuracy input')
        ids.add(rec_id)
        by_stage[rec['stage']].append(rec)
    output = []
    for stage in STAGES:
        actual = _day(observed.get(stage))
        if actual is not None and actual > asof:
            actual = None  # no incomplete or future milestone
        row = {'stage': stage, 'actual': _date_text(actual),
               'status': 'NO_OFFICIAL_ISSUANCE', 'shadow_status': 'NOT_SCORED'}
        ordered = sorted(by_stage[stage],
                         key=lambda r: (_utc_timestamp(r['issued_at_utc']), int(r['id'])))
        if not ordered:
            output.append(row)
            continue
        if actual is None:
            first, latest = ordered[0], ordered[-1]
            _, first_mid, _ = _accuracy_window(first)
            _, latest_mid, latest_hi = _accuracy_window(latest)
            row.update(status=('WINDOW_ELAPSED_TARGET_PENDING' if asof > latest_hi
                               else 'PENDING_TARGET'),
                       calendar_reference=_date_text(_day(first['original_midpoint_utc'])),
                       first_official_id=int(first['id']),
                       first_official_midpoint=_date_text(first_mid),
                       latest_official_id=int(latest['id']),
                       latest_official_midpoint=_date_text(latest_mid))
            output.append(row)
            continue

        # Actual outcome now exists. Only genuine pre-target issuances qualify.
        eligible = []
        for rec in ordered:
            issued = _day(_utc_timestamp(rec['issued_at_utc']))
            source = _day(rec['asof_candle_utc'])
            if source is None or source >= issued:
                raise ValueError('Official forecast did not follow a completed source day')
            if issued < actual and source < actual:
                eligible.append(rec)
        if not eligible:
            row['status'] = 'TARGET_ON_OR_BEFORE_ISSUANCE'
            output.append(row)
            continue
        first, latest = eligible[0], eligible[-1]
        first_lo, first_mid, first_hi = _accuracy_window(first)
        latest_lo, latest_mid, latest_hi = _accuracy_window(latest)
        calendar = _day(first['original_midpoint_utc'])
        if calendar is None:
            raise ValueError('Missing calendar reference in first official issuance')
        first_error = _timing_error(first_mid, actual)
        latest_error = _timing_error(latest_mid, actual)
        calendar_error = _timing_error(calendar, actual)
        row.update(status='OFFICIAL_SCORED',
                   calendar_reference=_date_text(calendar),
                   calendar_signed_error_days=calendar_error,
                   calendar_abs_error_days=abs(calendar_error),
                   first_official_id=int(first['id']),
                   first_official_midpoint=_date_text(first_mid),
                   first_official_signed_error_days=first_error,
                   first_official_abs_error_days=abs(first_error),
                   first_official_window_hit=first_lo <= actual <= first_hi,
                   first_official_lead_days=(actual-_day(first['issued_at_utc'])).days,
                   latest_official_id=int(latest['id']),
                   latest_official_midpoint=_date_text(latest_mid),
                   latest_official_signed_error_days=latest_error,
                   latest_official_abs_error_days=abs(latest_error),
                   latest_official_window_hit=latest_lo <= actual <= latest_hi,
                   latest_official_lead_days=(actual-_day(latest['issued_at_utc'])).days,
                   official_first_vs_latest_improvement_days=abs(first_error)-abs(latest_error),
                   shadow_status='NO_PRE_TARGET_DECISION')

        # The latest pre-target decision must belong to this same issuance.
        # A decision for a superseded official forecast is never substituted.
        before = []
        for d in decisions:
            if int(d['issuance_id']) != int(latest['id']) or d.get('model_kind') != MODEL:
                continue
            if d.get('asset') != 'BTC' or d.get('stage') != stage:
                raise ValueError('Shadow decision scope differs from its official issuance')
            recorded = _utc_timestamp(d['recorded_at_utc'])
            candle = _day(d['observed_candle_utc'])
            if candle is None or candle >= _day(recorded):
                raise ValueError('Shadow record did not follow a completed evidence day')
            if _day(recorded) < actual and candle < actual:
                before.append((recorded, int(d['id']), d))
        if before:
            recorded, decision_id, d = max(before, key=lambda x: (x[0], x[1]))
            candle = _day(d['observed_candle_utc'])
            midpoint = _day(d['research_midpoint_utc'])
            baseline = _day(d['baseline_midpoint_utc'])
            official_day = _day(latest['issued_at_utc'])
            shift = int(d['proposed_shift_days'])
            if (baseline != latest_mid or midpoint is None or shift not in (-14, 0, 14)
                    or midpoint != baseline + pd.Timedelta(days=shift)
                    or candle < official_day + pd.Timedelta(days=MIN_ISSUANCE_AGE_DAYS)
                    or candle <= _day(latest['asof_candle_utc'])
                    or candle > latest_hi):
                raise ValueError('Saved shadow decision fails official baseline or timing checks')
            decision_status = d['decision_status']
            row.update(shadow_decision_id=decision_id,
                       shadow_recorded_date=_date_text(_day(recorded)),
                       shadow_evidence_candle=_date_text(candle),
                       shadow_midpoint=_date_text(midpoint))
            if decision_status == 'PAST_DATE_SUPPRESSED':
                row['shadow_status'] = 'PAST_DATE_SUPPRESSED'
            elif decision_status not in ('PROPOSED', 'NO_CHANGE'):
                raise ValueError('Unexpected saved shadow decision status')
            elif (decision_status == 'PROPOSED') != (shift != 0):
                raise ValueError('Shadow shift and decision status disagree')
            elif midpoint <= _day(recorded):
                row['shadow_status'] = 'NOT_FORWARD_WHEN_RECORDED'
            else:
                error = _timing_error(midpoint, actual)
                improvement = abs(latest_error) - abs(error)
                row.update(shadow_status='SCORED',
                           shadow_signed_error_days=error,
                           shadow_abs_error_days=abs(error),
                           shadow_lead_days=(actual-_day(recorded)).days,
                           shadow_improvement_days=improvement,
                           shadow_result=('HELPED' if improvement > 0 else
                                          'HURT' if improvement < 0 else 'UNCHANGED'))
        output.append(row)
    return output


def log_prospective_accuracy(issuances, decisions, observed, asof):
    rows = prospective_accuracy(issuances, decisions, observed, asof)
    for row in rows:
        print('PROSPECTIVE_ACCURACY: ' + json.dumps(row, sort_keys=True))
    print('PROSPECTIVE_ACCURACY_TOTAL: '
          f'observed_events={sum(r["actual"] is not None for r in rows)} '
          f'official_scored_events={sum(r["status"] == "OFFICIAL_SCORED" for r in rows)} '
          f'shadow_scored_events={sum(r["shadow_status"] == "SCORED" for r in rows)} '
          'unit=stage_event; read_only=true; not_independent_cycle_validation')
    return rows


def build_decision(record, proposal, asof):
    """Convert Step 8's existing frozen decision into a typed append-only row."""
    if proposal['Stage']!=record['stage'] or int(proposal['Saved issuance ID'])!=int(record['id']):
        raise RuntimeError('Step 8 proposal does not match official issuance')
    baseline=_day(record['middle_utc'])
    research=_day(proposal['Research midpoint'])
    shift=int(proposal['Proposed shift (days)'])
    if shift not in (-14,0,14) or research!=baseline+pd.Timedelta(days=shift):
        raise RuntimeError('Step 8 revision violates frozen ±14-day rule')
    state=proposal['Evidence']
    if state not in ('Improving','Weakening','Mixed / unconfirmed','Insufficient'):
        raise RuntimeError('Unknown Step 8 evidence state')
    rawstatus=str(proposal['Research status'])
    status=('PAST_DATE_SUPPRESSED' if 'PAST-DATED' in rawstatus else
            'PROPOSED' if shift else 'NO_CHANGE')
    def optional_number(key):
        v=proposal.get(key)
        return float(v) if v is not None and pd.notna(v) else None
    return {
        'issuance_id':int(record['id']), 'model_kind':MODEL, 'asset':'BTC',
        'stage':record['stage'], 'observed_candle_utc':asof.date().isoformat(),
        'evidence_state':state, 'proposed_shift_days':shift,
        'baseline_midpoint_utc':baseline.date().isoformat(),
        'research_midpoint_utc':research.date().isoformat(),
        'evidence_return_14_pct':optional_number('BTC return (14d %)'),
        'evidence_recovery_delta_14':optional_number('Recovery-strength change (14d)'),
        'evidence_sma30_slope_14_pct':optional_number('SMA30 slope (14d %)'),
        'decision_status':status, 'reason':str(proposal['Why'])[:600],
    }


def plan_decisions(new_candidates, prior):
    """Save first eligible assessment and later genuine state/shift transitions only."""
    by_id={}
    for r in prior:
        k=int(r['issuance_id'])
        if k not in by_id or (_day(r['observed_candle_utc']),int(r['id'])) > (_day(by_id[k]['observed_candle_utc']),int(by_id[k]['id'])):
            by_id[k]=r
    selected=[]
    for candidate in new_candidates:
        k=int(candidate['issuance_id'])
        prev=by_id.get(k)
        if prev:
            if _day(candidate['observed_candle_utc'])<=_day(prev['observed_candle_utc']):
                continue
            if (prev['evidence_state']==candidate['evidence_state']
                and int(prev['proposed_shift_days'])==int(candidate['proposed_shift_days'])
                and prev['decision_status']==candidate['decision_status']):
                continue
        selected.append(candidate)
    return selected


def run(save=False, now=None, price_loader=None, dashboard_loader=None,
        issuance_loader=None, shadow_loader=None, submit=None):
    from macro_cycle_snapshot_job import load_dashboard_module, verified_daily_prices
    from macro_evidence_revision_step8 import propose
    from macro_adaptive_issuance_job import _observed_first
    now=now or datetime.now(timezone.utc)
    if now.tzinfo is None:
        raise RuntimeError('Now must have an explicit UTC timezone')
    daily=(price_loader or verified_daily_prices)(now, preview_stale=False)
    asof=_day(daily.date.iloc[-1])
    expected=_day(now.date()-timedelta(days=1))
    print(f'REVISION_SHADOW_SOURCE: last={asof.date()} expected={expected.date()}')
    if asof != expected:
        raise RuntimeError('Source is stale or incomplete. No decision saved.')
    dashboard=(dashboard_loader or load_dashboard_module)()
    signals=dashboard.adaptive_signals(daily)
    if signals.empty or _day(signals.date.iloc[-1])!=asof:
        raise RuntimeError('Signal source does not match verified completed candle')
    observed=_observed_first(signals,asof)
    issuances=(issuance_loader or get_issuances)()
    prior=(shadow_loader or get_decisions)()
    # Accuracy is diagnostic only. If a ledger row is malformed, refuse to
    # publish that accuracy result without changing the existing capture path.
    try:
        log_prospective_accuracy(issuances, prior, observed, asof)
    except (ValueError, RuntimeError, KeyError, TypeError, OverflowError) as exc:
        print(f'PROSPECTIVE_ACCURACY_UNAVAILABLE: {exc}')
    candidates=[]
    for record in eligible_forecasts(issuances,observed,asof,log_skips=True):
        proposal=propose(record,signals,asof,require_prospective=True)
        if proposal['Evidence']=='Insufficient':
            print(f'SKIP_INCOMPLETE_EVIDENCE: issuance {record["id"]}')
            continue
        decision=build_decision(record,proposal,asof)
        candidates.append(decision)
        print(f'DECISION: issuance={decision["issuance_id"]} state={decision["evidence_state"]} '
              f'shift={decision["proposed_shift_days"]:+d}d research_midpoint={decision["research_midpoint_utc"]}')
    plan=plan_decisions(candidates,prior)
    print(f'REVISION_SHADOW_PLAN: eligible={len(candidates)} new_transitions={len(plan)} '
          f'existing={len(prior)} mode={"SAVE" if save else "DRY_RUN"}')
    if not save:
        print('DRY_RUN: Supabase SELECT only; no INSERT, UPDATE, or forecast issuance.')
        return {'eligible':len(candidates),'new':len(plan),'saved':0}
    if not plan:
        print('NO_NEW_SHADOW_DECISION: no changes. Official issuance ledger untouched.')
        return {'eligible':len(candidates),'new':0,'saved':0}
    inserted=(submit or (lambda rows:request('POST',SHADOW_TABLE,{'on_conflict':'issuance_id,observed_candle_utc'},rows)))(plan)
    for r in inserted:
        print(f'SHADOW_SAVED: decision_id={r["id"]} issuance={r["issuance_id"]} '
              f'asof={r["observed_candle_utc"]} recorded_at={r["recorded_at_utc"]}')
    print(f'SHADOW_SAVE_COMPLETE: inserted={len(inserted)} duplicates={len(plan)-len(inserted)}; '
          'no official forecast revision and no trading action')
    return {'eligible':len(candidates),'new':len(plan),'saved':len(inserted)}


def self_test():
    record={
        'id':1,'model_kind':ISSUANCE_MODEL,'asset':'BTC','cycle':CYCLE,'stage':'Recovery buy',
        'issued_at_utc':'2026-12-18T17:26:24+00:00','asof_candle_utc':'2026-12-17',
        'original_midpoint_utc':'2027-03-02',
        'earliest_utc':'2027-01-28','middle_utc':'2027-03-05','latest_utc':'2027-03-11',
    }
    asof=pd.Timestamp('2027-01-03')
    assert len(eligible_forecasts([record],{},asof))==1
    assert eligible_forecasts([record],{},pd.Timestamp('2026-12-31'))==[]
    assert eligible_forecasts([record],{'Recovery buy':'2026-12-29'},asof)==[]

    # The actual first possible shadow candle for the Dec 18 official forecast.
    assert eligible_forecasts([record], {}, pd.Timestamp('2027-01-01')) == [record]

    # A superseding issuance is NOT eligible yet. The older one would pass the
    # original eligibility checks, but must not receive another shadow decision.
    newer = dict(record, id=2, issued_at_utc='2027-01-02T18:00:00+00:00',
                 asof_candle_utc='2027-01-01', middle_utc='2027-03-10')
    assert eligible_forecasts([record, newer], {}, asof) == []
    assert eligible_forecasts([newer, record], {}, asof) == []  # input order irrelevant
    assert eligible_forecasts([record, newer], {}, pd.Timestamp('2027-01-15')) == []
    assert eligible_forecasts([record, newer], {}, pd.Timestamp('2027-01-16')) == [newer]
    assert eligible_forecasts([record, newer], {}, pd.Timestamp('2027-01-01')) == []
    assert eligible_forecasts([record, newer], {'Recovery buy':'2027-01-16'},
                              pd.Timestamp('2027-01-16')) == []
    expired = dict(newer, earliest_utc='2027-01-05', middle_utc='2027-01-10',
                   latest_utc='2027-01-15')
    assert eligible_forecasts([record, expired], {}, pd.Timestamp('2027-01-16')) == []
    assert eligible_forecasts([record], {}, pd.Timestamp('2027-03-11')) == [record]
    assert eligible_forecasts([record], {}, pd.Timestamp('2027-03-12')) == []

    # Recovery and Exit are independent; a waiting recovery cannot block an
    # otherwise eligible Exit issuance in the eligibility selector.
    exit_record = dict(record, id=3, stage='Exit watch')
    assert eligible_forecasts([record, newer, exit_record], {}, asof) == [exit_record]
    assert eligible_forecasts([record, dict(newer, cycle=2030)], {}, asof) == [record]
    assert eligible_forecasts([record, dict(newer, asset='ETH')], {}, asof) == [record]
    assert eligible_forecasts([record, dict(newer, model_kind='other')], {}, asof) == [record]
    assert eligible_forecasts([record], {'Recovery buy':pd.NaT}, asof) == [record]
    assert eligible_forecasts([], {}, asof) == []

    # Server timestamp first, stable ID tie-break second.
    tied = dict(record, id=4)
    assert eligible_forecasts([tied, record], {}, asof) == [tied]
    assert eligible_forecasts([record, tied], {}, asof) == [tied]
    example={
        'Stage':'Recovery buy','Saved issuance ID':1,'Saved midpoint':'2027-03-05',
        'Evidence':'Weakening','Proposed shift (days)':14,
        'Research midpoint':'2027-03-19','Research status':'PROPOSED (research only) — NOT ISSUED',
        'Why':'Two days of weakening', 'BTC return (14d %)':-9.0,
        'Recovery-strength change (14d)':-13.0,'SMA30 slope (14d %)':-4.5,
    }
    d=build_decision(record,example,asof)
    assert d['proposed_shift_days']==14 and d['research_midpoint_utc']=='2027-03-19'
    assert len(plan_decisions([d],[]))==1
    prev=dict(d,id=10)
    assert plan_decisions([dict(d,observed_candle_utc='2027-01-04')],[prev])==[]
    d2=dict(d,observed_candle_utc='2027-01-05',evidence_state='Improving',
            proposed_shift_days=-14,research_midpoint_utc='2027-02-19')
    assert len(plan_decisions([d2],[prev]))==1
    assert plan_decisions([d],[prev])==[]
    try:
        build_decision(record,dict(example,**{'Proposed shift (days)':15}),asof)
        raise AssertionError('Failed invalid-shift guard')
    except RuntimeError:
        pass
    print('Step 10 synthetic deduplication, eligibility and revision guards passed')
    print('Phase 10A Step 2 supersession and 14-day boundary tests passed')


def accuracy_self_test():
    record = dict(id=1, asset='BTC', cycle=CYCLE, stage='Recovery buy',
                  model_kind=ISSUANCE_MODEL, issued_at_utc='2026-12-18T17:26:24Z',
                  asof_candle_utc='2026-12-17', original_midpoint_utc='2027-03-02',
                  earliest_utc='2027-01-28', middle_utc='2027-03-05', latest_utc='2027-03-11')
    proposal = dict(id=1, issuance_id=1, asset='BTC', stage='Recovery buy',
                    model_kind=MODEL, observed_candle_utc='2027-01-01',
                    recorded_at_utc='2027-01-02T00:50:00Z', decision_status='PROPOSED',
                    baseline_midpoint_utc='2027-03-05', research_midpoint_utc='2027-03-19',
                    proposed_shift_days=14)

    def recovery(issuances, decisions, actual, asof='2027-03-25'):
        return prospective_accuracy(issuances, decisions, {'Recovery buy':actual}, asof)[0]

    # No future outcome can be scored. Actual is a candle-based milestone, not a price low.
    pending = recovery([record], [], None, '2026-12-18')
    assert pending['status'] == 'PENDING_TARGET'
    assert pending['calendar_reference'] == '2027-03-02'
    assert pending['latest_official_midpoint'] == '2027-03-05'
    assert 'latest_official_abs_error_days' not in pending
    assert recovery([record], [], '2027-03-20', '2027-03-12')['actual'] is None
    assert recovery([record], [], '2026-12-18')['status'] == 'TARGET_ON_OR_BEFORE_ISSUANCE'
    assert recovery([record], [], None)['status'] == 'WINDOW_ELAPSED_TARGET_PENDING'
    assert recovery([], [], '2027-03-20')['status'] == 'NO_OFFICIAL_ISSUANCE'

    # Worked example: official 15 days early, challenger 1 day early, improvement 14.
    good = recovery([record], [proposal], '2027-03-20')
    assert good['calendar_signed_error_days'] == -18
    assert good['latest_official_signed_error_days'] == -15
    assert good['latest_official_abs_error_days'] == 15
    assert good['latest_official_window_hit'] is False
    assert good['shadow_signed_error_days'] == -1
    assert good['shadow_improvement_days'] == 14
    assert good['shadow_result'] == 'HELPED'
    bad = recovery([record], [proposal], '2027-03-08')
    assert bad['latest_official_abs_error_days'] == 3 and bad['latest_official_window_hit']
    assert bad['shadow_abs_error_days'] == 11 and bad['shadow_improvement_days'] == -8
    assert bad['shadow_result'] == 'HURT'

    # Real recorded time must predate actual; same-day or late observations cannot be scored.
    assert recovery([record], [dict(proposal, recorded_at_utc='2027-03-08T01:00:00Z')],
                    '2027-03-08')['shadow_status'] == 'NO_PRE_TARGET_DECISION'
    assert recovery([record], [dict(proposal, recorded_at_utc='2027-03-09T01:00:00Z')],
                    '2027-03-08')['shadow_status'] == 'NO_PRE_TARGET_DECISION'

    # Use the most recent pre-target decision even if another one would look better.
    no_change = dict(proposal, id=2, observed_candle_utc='2027-01-08',
                     recorded_at_utc='2027-01-09T00:50:00Z', decision_status='NO_CHANGE',
                     research_midpoint_utc='2027-03-05', proposed_shift_days=0)
    same = recovery([record], [no_change, proposal], '2027-03-20')
    assert same['shadow_decision_id'] == 2 and same['shadow_result'] == 'UNCHANGED'
    suppressed = dict(no_change, id=3, decision_status='PAST_DATE_SUPPRESSED',
                      observed_candle_utc='2027-03-06', recorded_at_utc='2027-03-07T01:00:00Z')
    assert recovery([record], [proposal, no_change, suppressed],
                    '2027-03-20')['shadow_status'] == 'PAST_DATE_SUPPRESSED'
    not_forward = dict(suppressed, decision_status='NO_CHANGE')
    assert recovery([record], [proposal, not_forward],
                    '2027-03-20')['shadow_status'] == 'NOT_FORWARD_WHEN_RECORDED'

    # Do not borrow a shadow decision from an older, superseded official issuance.
    newer = dict(record, id=2, issued_at_utc='2027-01-15T01:00:00Z',
                 asof_candle_utc='2027-01-14', middle_utc='2027-03-10')
    superseded = recovery([newer, record], [proposal], '2027-03-20')
    assert superseded['first_official_id'] == 1 and superseded['latest_official_id'] == 2
    assert superseded['official_first_vs_latest_improvement_days'] == 5
    assert superseded['shadow_status'] == 'NO_PRE_TARGET_DECISION'
    # An issuance on the actual target date cannot improve a prospective score.
    later = dict(newer, issued_at_utc='2027-03-20T01:00:00Z', asof_candle_utc='2027-03-19')
    assert recovery([later, record], [proposal], '2027-03-20')['latest_official_id'] == 1
    rows = prospective_accuracy([record, newer], [proposal, no_change],
                                 {'Recovery buy':'2027-03-20'}, '2027-03-25')
    assert len(rows) == 2 and sum(r['status'] == 'OFFICIAL_SCORED' for r in rows) == 1
    # Invalid shift must not pass as a credible stored forecast.
    try:
        recovery([record], [dict(proposal, research_midpoint_utc='2027-03-21')], '2027-03-20')
        raise AssertionError('Invalid stored shadow shift accepted')
    except ValueError:
        pass
    print('Phase 10A Step 3 prospective accuracy, no-hindsight, and event-count tests passed')


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    group=parser.add_mutually_exclusive_group(required=True)
    group.add_argument('--dry-run',action='store_true')
    group.add_argument('--save',action='store_true')
    group.add_argument('--self-test',action='store_true')
    args=parser.parse_args()
    if args.self_test:
        self_test()
        accuracy_self_test()
    else:
        run(save=args.save)
