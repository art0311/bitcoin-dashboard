"""Phase 9L Step 9 + Phase 10B Step 1 — read-only historical revision research.

Compares a frozen conditional midpoint against an as-of-day-30 +/-14-day
candidate using the SAME historical target and training cycles. A day-45
observation is a stability diagnostic only; it is never an additional forecast.
Phase 10B compares the frozen daily v1 rule with a predeclared three-state-day
confirmation challenger at the same fixed checkpoints and over the same days.
No database or network operations, no live issuance or threshold training.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
import streamlit as st
from macro_adaptive_timing import pair_lags
from macro_evidence_revision_step8 import evidence_at, SHIFT_DAYS

MIDTERMS = {2014: '2014-11-04', 2018: '2018-11-06', 2022: '2022-11-08'}
# Fixed before running the new historical replay. No parameter search.
STABILITY_CONFIRM_DAYS = 3
STABILITY_FIRST_DAY = 15  # simulated issuance the day AFTER anchor + 14-day wait
STABILITY_LAST_DAY = 60
STABILITY_CHECKPOINTS = (30, 45, 60)
MIXED = 'Mixed / unconfirmed'
EVIDENCE_STATES = ('Improving', 'Weakening', MIXED)


def revision_audit(signals: pd.DataFrame, history: pd.DataFrame) -> pd.DataFrame:
    """Only completed historical cycles; all candle features restricted to as-of."""
    need = {'Cycle', 'Stage', 'Offset'}
    if not need.issubset(history.columns):
        raise ValueError('Historical cycle stages are missing')
    if not {'date', 'close', 'recovery_strength', 'accumulation', 'weekly_rsi14'}.issubset(signals.columns):
        raise ValueError('Historical technical signals are missing')
    pivot = history.pivot(index='Cycle', columns='Stage', values='Offset')
    out = []
    for cycle, midterm in MIDTERMS.items():
        if cycle not in pivot.index or not {'Accumulate', 'Recovery buy'}.issubset(pivot.columns):
            continue
        v = pivot.loc[cycle]
        if pd.isna(v['Accumulate']) or pd.isna(v['Recovery buy']):
            continue
        start = pd.Timestamp(midterm)
        anchor = start + pd.Timedelta(days=int(v['Accumulate']))
        actual = start + pd.Timedelta(days=int(v['Recovery buy']))
        if actual <= anchor:
            continue
        train = history.loc[history.Cycle.ne(cycle)]
        lags = pair_lags(train, 'Recovery buy')['Lag days'].to_numpy(dtype=int)
        if len(lags) < 2:
            continue
        base = anchor + pd.Timedelta(days=int(np.median(lags)))
        checkpoint = anchor + pd.Timedelta(days=30)
        # No hindsight: an already observed target is not eligible for revision.
        if checkpoint >= actual:
            out.append({'Cycle': cycle, 'Reason': 'Target already reached by day 30 — excluded',
                        'Actual target': actual.date(), 'Day 30 as-of': checkpoint.date(),
                        'Baseline midpoint': base.date(), 'Day 30 evidence': 'N/A',
                        'Revision shift': None, 'Research midpoint': None,
                        'Baseline error (days)': None, 'Revision error (days)': None,
                        'Improvement (days)': None, 'Day 45 evidence': 'N/A',
                        'Evidence changed by day 45': None})
            continue
        info = evidence_at(signals, checkpoint)
        if info is None:
            out.append({'Cycle': cycle, 'Reason': 'Missing complete candle history — excluded',
                        'Actual target': actual.date(), 'Day 30 as-of': checkpoint.date(),
                        'Baseline midpoint': base.date(), 'Day 30 evidence': 'Unavailable',
                        'Revision shift': None, 'Research midpoint': None,
                        'Baseline error (days)': None, 'Revision error (days)': None,
                        'Improvement (days)': None, 'Day 45 evidence': 'N/A',
                        'Evidence changed by day 45': None})
            continue
        state = info['state']
        shift = -SHIFT_DAYS if state == 'Improving' else SHIFT_DAYS if state == 'Weakening' else 0
        proposed = base + pd.Timedelta(days=shift)
        # Same no-past-dated midpoint guard used by Step 8.
        if shift and proposed <= checkpoint:
            shift, proposed = 0, base
        base_err = abs((base - actual).days)
        revised_err = abs((proposed - actual).days)
        checkpoint45 = anchor + pd.Timedelta(days=45)
        info45 = evidence_at(signals, checkpoint45) if checkpoint45 < actual else None
        state45 = info45['state'] if info45 else 'Target reached / unavailable'
        out.append({'Cycle': cycle, 'Reason': 'Eligible: fixed day-30 assessment',
                    'Actual target': actual.date(), 'Day 30 as-of': checkpoint.date(),
                    'Baseline midpoint': base.date(), 'Day 30 evidence': state,
                    'Revision shift': shift, 'Research midpoint': proposed.date(),
                    'Baseline error (days)': base_err, 'Revision error (days)': revised_err,
                    'Improvement (days)': base_err - revised_err,
                    'Day 45 evidence': state45,
                    'Evidence changed by day 45': state45 != state if info45 else None})
    return pd.DataFrame(out)


def audit_summary(audit: pd.DataFrame) -> dict:
    if audit.empty:
        return {'eligible': 0, 'helped': 0, 'hurt': 0, 'unchanged': 0, 'baseline_mae': None,
                'revised_mae': None, 'state_changes': 0, 'comparable_day45': 0}
    eligible = audit.loc[audit['Reason'].eq('Eligible: fixed day-30 assessment')]
    if eligible.empty:
        return {'eligible': 0, 'helped': 0, 'hurt': 0, 'unchanged': 0, 'baseline_mae': None,
                'revised_mae': None, 'state_changes': 0, 'comparable_day45': 0}
    differences = eligible['Improvement (days)'].astype(float)
    compared = eligible['Evidence changed by day 45'].dropna().astype(bool)
    return {'eligible': len(eligible), 'helped': int((differences > 0).sum()),
            'hurt': int((differences < 0).sum()), 'unchanged': int((differences == 0).sum()),
            'baseline_mae': float(eligible['Baseline error (days)'].mean()),
            'revised_mae': float(eligible['Revision error (days)'].mean()),
            'state_changes': int(compared.sum()), 'comparable_day45': len(compared)}


def _forward_shift(state, baseline, asof):
    """Exactly the frozen v1 midpoint shift and past-date suppression."""
    shift = (-SHIFT_DAYS if state == 'Improving' else
             SHIFT_DAYS if state == 'Weakening' else 0)
    midpoint = baseline + pd.Timedelta(days=shift)
    if shift and midpoint <= asof:
        return 0
    return shift


def replay_evidence_states(daily_states, baseline):
    """Causal comparison; the challenger needs 3 consecutive classified days.

    Start from the neutral issued midpoint. Missing evidence breaks continuity
    and produces no comparison on that day; it is never treated as neutral
    market evidence. The next available day starts a new confirmation streak.
    """
    baseline = pd.Timestamp(baseline).normalize()
    active = MIXED
    streak_state, streak = None, 0
    previous = None
    result = []
    for candle, state in daily_states:
        candle = pd.Timestamp(candle).normalize()
        if previous is not None and candle <= previous:
            raise ValueError('Evidence replay dates must strictly increase')
        if previous is not None and candle != previous + pd.Timedelta(days=1):
            active, streak_state, streak = MIXED, None, 0
        previous = candle
        if state is None:
            active, streak_state, streak = MIXED, None, 0
            result.append({'Candle':candle, 'Evidence':'Insufficient',
                           'Challenger state':'Insufficient',
                           'V1 shift':None, '3-day shift':None})
            continue
        if state not in EVIDENCE_STATES:
            raise ValueError(f'Unexpected evidence classification: {state}')
        if state == streak_state:
            streak += 1
        else:
            streak_state, streak = state, 1
        if streak >= STABILITY_CONFIRM_DAYS:
            active = state
        raw_shift = _forward_shift(state, baseline, candle)
        stable_shift = _forward_shift(active, baseline, candle)
        result.append({'Candle':candle, 'Evidence':state, 'Challenger state':active,
                       'V1 shift':raw_shift, '3-day shift':stable_shift})
    return pd.DataFrame(result, columns=['Candle','Evidence','Challenger state',
                                         'V1 shift','3-day shift'])


def _movement_stats(replay, shift_col):
    """Count actual midpoint movement on adjacent comparable days only."""
    if replay.empty:
        return 0, 0
    consecutive = replay['Candle'].diff().eq(pd.Timedelta(days=1))
    # diff is NaN on either side of missing data; never bridge unknown days.
    movement = replay[shift_col].diff().abs()
    movement = movement[consecutive & movement.notna()]
    return int(movement.gt(0).sum()), int(movement.sum())


def stability_replay(signals, history, evidence_fn=None):
    """Same held-out-cycle lag reference and evidence for both policies.

    For each of the three formerly studied Recovery Buy episodes, simulate
    issuance the day after the Accumulate anchor. First eligible evidence =
    anchor + 15 days. Stop at day 60, before the observed target, before the
    baseline midpoint, or after the original analog window, whichever comes
    first. Target dates are used only to censor already-resolved forecasts
    and score fixed checkpoints, not to choose a candidate or thresholds.
    Leave-one-cycle-out lag estimates may use other later historical cycles.
    This is a matched retrospective sensitivity study, NOT a live-time backtest.
    """
    evidence_fn = evidence_fn or evidence_at
    if not {'Cycle','Stage','Offset'}.issubset(history.columns):
        raise ValueError('Missing historical cycle stage fields')
    known = history.loc[history.Cycle.isin(MIDTERMS)].copy()
    pivot = known.pivot(index='Cycle', columns='Stage', values='Offset')
    cycles, checkpoints, detailed = [], [], []
    for cycle, midterm in MIDTERMS.items():
        if cycle not in pivot.index or not {'Accumulate','Recovery buy'}.issubset(pivot.columns):
            continue
        item = pivot.loc[cycle]
        if pd.isna(item['Accumulate']) or pd.isna(item['Recovery buy']):
            continue
        anchor = pd.Timestamp(midterm) + pd.Timedelta(days=int(item['Accumulate']))
        actual = pd.Timestamp(midterm) + pd.Timedelta(days=int(item['Recovery buy']))
        if actual <= anchor:
            continue
        lags = pair_lags(known.loc[known.Cycle.ne(cycle)], 'Recovery buy')['Lag days'].to_numpy(dtype=int)
        if len(lags) < 2 or (lags <= 0).any():
            continue
        baseline = anchor + pd.Timedelta(days=int(np.median(lags)))
        window_end = anchor + pd.Timedelta(days=int(np.max(lags)))
        first = anchor + pd.Timedelta(days=STABILITY_FIRST_DAY)
        last = min(anchor + pd.Timedelta(days=STABILITY_LAST_DAY),
                   actual - pd.Timedelta(days=1),
                   baseline - pd.Timedelta(days=1), window_end)
        if last < first:
            continue
        daily = []
        for candle in pd.date_range(first, last, freq='D'):
            info = evidence_fn(signals, candle)
            daily.append((candle, info['state'] if info else None))
        replay = replay_evidence_states(daily, baseline)
        replay.insert(0, 'Cycle', cycle)
        replay['Review day'] = (replay['Candle'] - anchor).dt.days
        v1moves, v1travel = _movement_stats(replay, 'V1 shift')
        chmoves, chtravel = _movement_stats(replay, '3-day shift')
        comparable = replay[['V1 shift','3-day shift']].notna().all(axis=1)
        v1_adjusted = replay.loc[comparable & replay['V1 shift'].ne(0), 'Review day']
        ch_adjusted = replay.loc[comparable & replay['3-day shift'].ne(0), 'Review day']
        adjacent_pairs = int((comparable & comparable.shift(1, fill_value=False)
                              & replay.Candle.diff().eq(pd.Timedelta(days=1))).sum())
        cycles.append({'Cycle':cycle, 'Comparable days':int(comparable.sum()),
                       'Adjacent comparable pairs':adjacent_pairs,
                       'V1 midpoint moves':v1moves, '3-day midpoint moves':chmoves,
                       'V1 date travel (days)':v1travel, '3-day date travel (days)':chtravel,
                       'Different midpoint days':int((comparable & replay['V1 shift'].ne(replay['3-day shift'])).sum()),
                       'V1 first adjusted day':int(v1_adjusted.iloc[0]) if len(v1_adjusted) else None,
                       '3-day first adjusted day':int(ch_adjusted.iloc[0]) if len(ch_adjusted) else None})
        for _, r in replay.loc[comparable & replay['Review day'].isin(STABILITY_CHECKPOINTS)].iterrows():
            raw = baseline + pd.Timedelta(days=int(r['V1 shift']))
            stable = baseline + pd.Timedelta(days=int(r['3-day shift']))
            raw_err, stable_err = abs((raw-actual).days), abs((stable-actual).days)
            checkpoints.append({'Cycle':cycle, 'Review day':int(r['Review day']),
                                'Actual target (hindsight)':actual.date(),
                                'Unchanged midpoint':baseline.date(),
                                'V1 midpoint':raw.date(), '3-day midpoint':stable.date(),
                                'Unchanged error (days)':abs((baseline-actual).days),
                                'V1 error (days)':raw_err, '3-day error (days)':stable_err,
                                '3-day improvement vs V1 (days)':raw_err-stable_err})
        detailed.append(replay)
    return (pd.DataFrame(cycles), pd.DataFrame(checkpoints),
            pd.concat(detailed, ignore_index=True) if detailed else pd.DataFrame())


def checkpoint_summary(checkpoints):
    """Separate fixed-day comparisons; never pool correlated daily rows."""
    if checkpoints.empty:
        return pd.DataFrame()
    rows = []
    for day, group in checkpoints.groupby('Review day', sort=True):
        if group['Cycle'].duplicated().any():
            raise ValueError('Duplicate historical event at the same checkpoint')
        rows.append({'Review day':int(day), 'Matched cycles':int(group['Cycle'].nunique()),
                    'Unchanged MAE (days)':round(float(group['Unchanged error (days)'].mean()),1),
                    'V1 MAE (days)':round(float(group['V1 error (days)'].mean()),1),
                    '3-day MAE (days)':round(float(group['3-day error (days)'].mean()),1),
                    '3-day helped':int(group['3-day improvement vs V1 (days)'].gt(0).sum()),
                    '3-day hurt':int(group['3-day improvement vs V1 (days)'].lt(0).sum())})
    return pd.DataFrame(rows)


def render_stability_research(signals, history):
    st.markdown('**Phase 10B Step 1 — Historical revision stability (research only)**')
    st.caption('Existing two-candle evidence rule versus a challenger that waits for '
               'three consecutive DAILY EVIDENCE classifications, including mixed evidence. '
               'The challenger holds the prior confirmed state until that test passes. '
               'Both use the same ±14-day limit and unchanged historical lag reference. '
               'Hypothetical issuance is the day after the accumulation anchor; '
               'reviews begin at day 15 and end by day 60, before target or midpoint.')
    try:
        cycles, checkpoints, _ = stability_replay(signals, history)
        summary = checkpoint_summary(checkpoints)
    except (ValueError, KeyError, TypeError, IndexError, OverflowError) as exc:
        st.warning(f'Phase 10B stability research unavailable: {exc}')
        return
    if cycles.empty:
        st.info('No comparable historical recovery episodes.')
        return
    a, b, c = st.columns(3)
    a.metric('Matched historical cycles', int(cycles.loc[cycles['Comparable days'].gt(0),'Cycle'].nunique()))
    b.metric('V1 midpoint movements', int(cycles['V1 midpoint moves'].sum()))
    c.metric('3-day midpoint movements', int(cycles['3-day midpoint moves'].sum()))
    st.dataframe(cycles, hide_index=True, use_container_width=True)
    st.caption('Date travel = sum of absolute calendar-day changes between adjacent comparable '
               'days; fewer moves alone do not establish better forecasts. Missing evidence '
               'breaks a streak and is not counted as a move. First adjusted day measures '
               'responsiveness from the original accumulation anchor.')
    if summary.empty:
        st.info('No unresolved pair was available at a fixed day-30/45/60 checkpoint.')
    else:
        st.markdown('**Matched timing accuracy at preselected checkpoints**')
        st.dataframe(summary, hide_index=True, use_container_width=True)
        st.dataframe(checkpoints, hide_index=True, use_container_width=True)
    st.caption('This examines only previously studied Recovery Buy rule-trigger dates. '
               'Other historical cycles, including later ones, may inform the held-out lag '
               'reference; the three cycles and repeated checkpoints are not independent '
               'live predictions. No promotion, parameter tuning, database writes, or '
               'change to the frozen official/shadow model is implied.')


def render_revision_validation(signals, history):
    st.markdown('### Step 9 — Did evidence-based revisions improve recovery timing?')
    st.caption('Read-only historical audit of the unchanged Step 8 rule. Each historical cycle '
               'uses other cycles for lag estimates and its own day-30 technical information. '
               'The later recovery date is used ONLY to score errors. These cycles were '
               'previously studied, so this is not independent validation.')
    try:
        audit = revision_audit(signals, history)
        summ = audit_summary(audit)
    except (ValueError, KeyError, TypeError, IndexError) as exc:
        st.warning(f'Step 9 audit unavailable: {exc}')
        return
    if not summ['eligible']:
        st.info('No evaluable historical cycles for day-30 revision analysis.')
        if not audit.empty:
            st.dataframe(audit, hide_index=True, use_container_width=True)
        return
    a, b, c, d = st.columns(4)
    a.metric('Eligible historical cycles', summ['eligible'])
    b.metric('Revision helped / hurt', f"{summ['helped']} / {summ['hurt']}")
    c.metric('Unchanged error', f"{summ['baseline_mae']:.1f} days")
    d.metric('Revised error', f"{summ['revised_mae']:.1f} days",
             delta=f"{summ['baseline_mae'] - summ['revised_mae']:+.1f} days improvement",
             delta_color='normal')
    st.markdown('**Fixed day-30 comparisons — same target and held-aside lag data**')
    cols = ['Cycle', 'Actual target', 'Baseline midpoint', 'Day 30 evidence',
            'Revision shift', 'Research midpoint', 'Baseline error (days)',
            'Revision error (days)', 'Improvement (days)']
    st.dataframe(audit[cols], hide_index=True, use_container_width=True)
    if summ['comparable_day45']:
        st.caption(f"Day-30 to day-45 evidence-state changes: {summ['state_changes']} "
                   f"of {summ['comparable_day45']} evaluable cycles. Day 45 is a stability "
                   'check, NOT another chosen forecast or an optimized checkpoint.')
    with st.expander('Full chronological eligibility and stability audit'):
        st.dataframe(audit, hide_index=True, use_container_width=True)
        render_stability_research(signals, history)
    st.caption('A positive improvement means the proposed midpoint was closer to the '
               'historically observed Recovery Buy RULE TRIGGER, not necessarily the BTC '
               'price bottom. No revision is issued, saved, or automatically scheduled.')
    if summ['eligible'] < 5:
        st.warning('Extremely small historical sample. Even if apparent error improves, '
                   'do not promote this +/-14-day rule to automatic issuance on this evidence.')


def _self_test():
    # Deterministic aggregation + eligibility, including missing cases.
    examples = pd.DataFrame([
        {'Reason':'Eligible: fixed day-30 assessment', 'Improvement (days)':10,
         'Baseline error (days)':25, 'Revision error (days)':15,
         'Evidence changed by day 45':True},
        {'Reason':'Eligible: fixed day-30 assessment', 'Improvement (days)':-5,
         'Baseline error (days)':10, 'Revision error (days)':15,
         'Evidence changed by day 45':False},
        {'Reason':'Target already reached by day 30 — excluded', 'Improvement (days)':None,
         'Baseline error (days)':None, 'Revision error (days)':None,
         'Evidence changed by day 45':None},
    ])
    x = audit_summary(examples)
    assert x['eligible'] == 2 and x['helped'] == 1 and x['hurt'] == 1
    assert x['baseline_mae'] == 17.5 and x['revised_mae'] == 15
    assert x['state_changes'] == 1 and x['comparable_day45'] == 2
    print('Phase 9L Step 9 calculation tests passed')


def _stability_self_test():
    days = pd.date_range('2026-01-01', periods=13)
    baseline = pd.Timestamp('2026-03-01')
    states = ['Improving','Weakening','Improving','Improving','Improving',
              MIXED,MIXED,MIXED,'Weakening',None,'Weakening','Weakening','Weakening']
    replay = replay_evidence_states(list(zip(days, states)), baseline)
    assert replay['V1 shift'].iloc[:5].tolist() == [-14,14,-14,-14,-14]
    assert replay['3-day shift'].iloc[:5].tolist() == [0,0,0,0,-14]
    assert replay['3-day shift'].iloc[5:8].tolist() == [-14,-14,0]
    assert pd.isna(replay['3-day shift'].iloc[9])
    assert replay['3-day shift'].iloc[10:13].tolist() == [0,0,14]
    assert _movement_stats(replay, '3-day shift')[0] < _movement_stats(replay, 'V1 shift')[0]
    gaps = replay_evidence_states([(days[0],'Improving'),(days[2],'Improving'),
                                  (days[3],'Improving')], baseline)
    assert gaps['3-day shift'].tolist() == [0,0,0]
    assert _forward_shift('Improving', pd.Timestamp('2026-01-20'), pd.Timestamp('2026-01-07')) == 0
    try:
        replay_evidence_states([(days[0],MIXED),(days[0],MIXED)],baseline)
        raise AssertionError('Duplicate evidence day accepted')
    except ValueError:
        pass
    # Prefix invariance: later state changes do not change earlier proposals.
    prefix = replay_evidence_states(list(zip(days[:7], states[:7])), baseline)
    pd.testing.assert_frame_equal(prefix, replay.iloc[:7].reset_index(drop=True), check_dtype=False)
    historical = pd.DataFrame([{'Cycle':cycle,'Stage':stage,'Offset':offset}
                               for cycle, recovery in [(2014,90),(2018,110),(2022,130)]
                               for stage,offset in [('Accumulate',10),('Recovery buy',recovery)]])
    calls = []
    def evidence(_signals, candle):
        calls.append(candle)
        return {'state':'Improving'}
    cycle, cp, details = stability_replay(pd.DataFrame(), historical, evidence_fn=evidence)
    assert len(cycle) == 3 and set(cp['Review day']) == {30,45,60}
    assert checkpoint_summary(cp)['Matched cycles'].tolist() == [3,3,3]
    assert (cycle['3-day first adjusted day'] - cycle['V1 first adjusted day']).eq(2).all()
    # Actual target and future days never enter a forecast review.
    short = historical.copy()
    short.loc[(short.Cycle == 2014)&(short.Stage == 'Recovery buy'),'Offset'] = 34
    _, cut, d = stability_replay(pd.DataFrame(), short, evidence_fn=evidence)
    assert d.loc[d.Cycle.eq(2014),'Review day'].max() == 23
    assert not cut.Cycle.eq(2014).any()
    print('Phase 10B Step 1 fixed-checkpoint and causal stability replay tests passed')


if __name__ == '__main__':
    _self_test()
    _stability_self_test()
