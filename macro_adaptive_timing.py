"""Phase 9L Step 4: read-only, milestone-conditioned macro timing research.

Uses first confirmed events of COMPLETED midterm cycles, and only observed
milestones of the active cycle. Does NOT revise saved historical analog forecasts.
Historical leave-one-cycle-out timing errors are retrospective diagnostics,
not out-of-sample validation of the user-researched strategy.
"""
from __future__ import annotations

import json
import os
from urllib.error import HTTPError, URLError
from urllib.parse import urlencode
from urllib.request import Request, urlopen

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

BASE = pd.Timestamp('2026-11-03')
STAGES = ('Accumulate', 'Recovery buy', 'Exit watch')
MILESTONE = {'Accumulate': 'early_event', 'Recovery buy': 'recovery_entry_event', 'Exit watch': 'exit_event'}
PREDECESSOR = {'Recovery buy': 'Accumulate', 'Exit watch': 'Recovery buy'}


def _date(value):
    return pd.Timestamp(value).tz_localize(None).normalize() if pd.Timestamp(value).tzinfo else pd.Timestamp(value).normalize()


def _events(history: pd.DataFrame) -> pd.DataFrame:
    needed = {'Cycle', 'Stage', 'Offset'}
    if not needed.issubset(history.columns):
        raise ValueError(f'Historical event data missing {needed - set(history.columns)}')
    h = history.loc[history.Stage.isin(STAGES), ['Cycle', 'Stage', 'Offset']].copy()
    h['Cycle'] = pd.to_numeric(h.Cycle, errors='raise').astype(int)
    h['Offset'] = pd.to_numeric(h.Offset, errors='raise').astype(int)
    if h.duplicated(['Cycle','Stage']).any() or h.Offset.lt(0).any():
        raise ValueError('Historical first-event offsets must be unique and nonnegative')
    return h


def pair_lags(history: pd.DataFrame, stage: str) -> pd.DataFrame:
    """Use only complete same-cycle ordered stage pairs."""
    if stage not in PREDECESSOR:
        raise ValueError('Stage requires an observed predecessor')
    h = _events(history)
    p = h.pivot(index='Cycle', columns='Stage', values='Offset')
    prior = PREDECESSOR[stage]
    if prior not in p.columns or stage not in p.columns:
        return pd.DataFrame(columns=['Cycle', 'Lag days'])
    paired = p.loc[p[stage].notna() & p[prior].notna() & (p[stage] > p[prior])]
    return pd.DataFrame({'Cycle': paired.index.to_numpy(dtype=int),
                         'Lag days': (paired[stage] - paired[prior]).to_numpy(dtype=int)})


def _range(anchor, offsets):
    values = sorted(int(x) for x in offsets)
    if len(values)<2:
        return None
    a = _date(anchor)
    return (a + pd.Timedelta(days=values[0]),
            a + pd.Timedelta(days=int(np.median(values))),
            a + pd.Timedelta(days=values[-1]))


def adaptive_timing_rows(history, windows, observed, last):
    """Two conditional projections, never a moving target from elapsed calendar alone."""
    h = _events(history)
    last = _date(last)
    outlook=[]
    for stage,prior in PREDECESSOR.items():
        analog = windows.loc[windows.Stage.eq(stage)]
        if analog.empty:
            continue
        old = analog.iloc[0]
        original = (_date(old.Earliest), _date(old.Middle), _date(old.Latest))
        origin = observed.get(prior)
        reached = observed.get(stage)
        pairs = pair_lags(h,stage)
        conditional = _range(origin, pairs['Lag days']) if origin is not None else None
        if reached is not None:
            status = f'Observed {_date(reached):%Y-%m-%d}'
        elif conditional is None:
            status = f'Awaiting confirmed {prior.lower()}'
        elif last > conditional[2]:
            status = 'Conditional window expired — no stage trigger'
        elif last >= conditional[0]:
            status = 'In conditional window — unconfirmed'
        else:
            status = f'{(conditional[0]-last).days} days until earliest conditional date'
        if conditional is not None and last > original[2] and reached is None:
            status += '; original analog expired'
        outlook.append({
            'Stage':stage,'Based on':prior,
            'Observed anchor': _date(origin) if origin is not None else pd.NaT,
            'Original earliest':original[0], 'Original midpoint':original[1], 'Original latest':original[2],
            'Adaptive earliest':conditional[0] if conditional else pd.NaT,
            'Adaptive midpoint':conditional[1] if conditional else pd.NaT,
            'Adaptive latest':conditional[2] if conditional else pd.NaT,
            'Historical pairs':len(pairs), 'Observed target': _date(reached) if reached is not None else pd.NaT,
            'Status':status,
        })
    return pd.DataFrame(outlook)


def leave_one_cycle_out(history):
    """Retrospective comparison using other cycles only; never target-cycle timings."""
    h=_events(history)
    out=[]
    for target in sorted(h.Cycle.unique()):
        test=h.loc[h.Cycle.eq(target)].set_index('Stage')['Offset']
        train=h.loc[~h.Cycle.eq(target)]
        for stage,prior in PREDECESSOR.items():
            if stage not in test or prior not in test or test[stage] <= test[prior]:
                continue
            fixed=train.loc[train.Stage.eq(stage),'Offset'].to_numpy(dtype=int)
            lags=pair_lags(train,stage)['Lag days'].to_numpy(dtype=int)
            if len(fixed)<2 or len(lags)<2:
                continue
            actual=int(test[stage])
            base_err = int(np.median(fixed)) - actual
            adaptive_err = int(test[prior]+int(np.median(lags))) - actual
            out.append({'Cycle':int(target),'Target milestone':stage,
                        'Calendar error (days)':base_err,'Conditional error (days)':adaptive_err,
                        'Calendar absolute error (days)':abs(base_err),
                        'Conditional absolute error (days)':abs(adaptive_err),
                        'Pairs in training':len(lags)})
    return pd.DataFrame(out)


# Same fixed completed-cycle boundaries as historical_zone_analog.
EXIT_AUDIT_BOUNDS = pd.to_datetime(
    ['2014-11-04', '2018-11-06', '2022-11-08', '2026-11-03']
)


def exit_timing_coverage(signals: pd.DataFrame, history: pd.DataFrame):
    """Historical legacy-rule coverage, not a new forecast or an exit-risk model.

    Include every fully observed fixed cycle, even when its legacy exit rule
    never fired. A hindsight peak is the earliest highest daily close in that
    whole completed cycle. It is a different target, never a substitute label
    for a missing rule trigger. Incomplete/invalid candle cycles are reported
    separately, not counted as misses.
    """
    h = _events(history)
    needed = {'date', 'close', 'recovery_entry_event', 'exit_event'}
    if not needed.issubset(signals.columns):
        raise ValueError(f'Missing exit audit fields: {sorted(needed - set(signals.columns))}')
    x = signals.loc[:, sorted(needed)].copy()
    x['date'] = pd.to_datetime(x['date'], utc=True).dt.tz_convert(None)
    x = x.sort_values('date')
    rows, incomplete = [], []
    for start, end in zip(EXIT_AUDIT_BOUNDS[:-1], EXIT_AUDIT_BOUNDS[1:]):
        year = int(start.year)
        c = x.loc[x.date.between(start, end, inclusive='left')]
        expected = pd.date_range(start, end - pd.Timedelta(days=1), freq='D')
        if not pd.DatetimeIndex(c.date).equals(expected):
            incomplete.append(year)
            continue
        closes = pd.to_numeric(c.close, errors='coerce')
        if (not np.isfinite(closes).all() or closes.le(0).any()
                or c[['recovery_entry_event', 'exit_event']].isna().any().any()
                or not c[['recovery_entry_event', 'exit_event']].isin([True, False]).all().all()):
            incomplete.append(year)
            continue
        events = {}
        for label, col in [('Recovery buy', 'recovery_entry_event'), ('Exit watch', 'exit_event')]:
            found = c.loc[c[col].astype(bool), 'date']
            event = found.iloc[0] if not found.empty else pd.NaT
            offsets = h.loc[h.Cycle.eq(year) & h.Stage.eq(label), 'Offset']
            # Cross-check the target definition used by the existing timing engine.
            if pd.isna(event):
                if not offsets.empty:
                    raise ValueError(f'{year} {label}: historical offset has no matching event')
            elif len(offsets) != 1 or int(offsets.iloc[0]) != (event - start).days:
                raise ValueError(f'{year} {label}: historical offset differs from candle event')
            events[label] = event
        recovery, exit_day = events['Recovery buy'], events['Exit watch']
        # c is sorted. Choose earliest date for ties, independent of index labels.
        peak = c.loc[closes.eq(closes.max()), 'date'].iloc[0]
        paired = pd.notna(recovery) and pd.notna(exit_day) and exit_day > recovery
        if pd.isna(exit_day):
            status = 'No legacy exit trigger'
        elif pd.isna(recovery):
            status = 'No recovery anchor'
        elif not paired:
            status = 'Exit not after recovery'
        else:
            status = 'Ordered pair'
        rows.append({
            'Cycle': year,
            'First recovery': recovery,
            'First legacy exit': exit_day,
            'Peak close date (hindsight)': peak,
            'Exit minus peak (days)': (exit_day - peak).days if pd.notna(exit_day) else None,
            'Recovery to exit (days)': (exit_day - recovery).days if paired else None,
            'Recovery to peak (days)': (peak - recovery).days if pd.notna(recovery) else None,
            'Status': status,
        })
    audit = pd.DataFrame(rows, columns=['Cycle', 'First recovery', 'First legacy exit',
                                       'Peak close date (hindsight)', 'Exit minus peak (days)',
                                       'Recovery to exit (days)', 'Recovery to peak (days)', 'Status'])
    # A held-aside exit timing test needs its own ordered target pair plus
    # at least two OTHER complete ordered pairs, matching leave_one_cycle_out.
    n_pairs = int(audit.Status.eq('Ordered pair').sum())
    audit['Other ordered pairs available'] = n_pairs - audit.Status.eq('Ordered pair').astype(int)
    audit['Eligible held-aside timing test'] = (
        audit.Status.eq('Ordered pair') & audit['Other ordered pairs available'].ge(2)
    )
    return audit, incomplete


# Actual historical halving dates, matching macro_cycle_live.HALVINGS.
# Each is the halving INSIDE its corresponding fixed midterm cycle.
PEAK_HALVINGS = {
    2014: pd.Timestamp('2016-07-09'),
    2018: pd.Timestamp('2020-05-11'),
    2022: pd.Timestamp('2024-04-20'),
}
PEAK_ANCHORS = ('Midterm', 'Halving', 'Recovery Buy')


def peak_anchor_research(audit: pd.DataFrame):
    """Compare matched hindsight peak dates using the same median-lag estimator.

    LOO is retrospective: earlier targets can use later completed cycles.
    Chronological replay trains only on cycles fully completed by the target
    midterm. Each estimate adds the median training lag to ITS realized anchor
    date, so halving and recovery estimates become available later than midterm.
    This evaluates a hindsight target, not a live peak signal or trade date.
    """
    needed = {'Cycle', 'First recovery', 'Peak close date (hindsight)'}
    if not needed.issubset(audit.columns):
        raise ValueError('Peak anchor research requires the completed-cycle coverage audit')
    if audit.Cycle.duplicated().any():
        raise ValueError('Duplicate cycle in peak anchor audit')
    boundaries = {int(start.year): (start, end)
                  for start, end in zip(EXIT_AUDIT_BOUNDS[:-1], EXIT_AUDIT_BOUNDS[1:])}
    matched, excluded = [], []
    for _, row in audit.sort_values('Cycle').iterrows():
        year = int(row.Cycle)
        if year not in boundaries or year not in PEAK_HALVINGS:
            excluded.append(year)
            continue
        start, end = boundaries[year]
        peak = row['Peak close date (hindsight)']
        recovery = row['First recovery']
        halving = PEAK_HALVINGS[year]
        if pd.isna(peak) or pd.isna(recovery):
            excluded.append(year)
            continue
        peak, recovery = _date(peak), _date(recovery)
        if not (start <= recovery < peak < end and start <= halving < peak):
            excluded.append(year)
            continue
        dates = {'Midterm': start, 'Halving': halving, 'Recovery Buy': recovery}
        matched.append({'Cycle': year, 'Peak close date': peak,
                        'Cycle end (exclusive)': end, **dates,
                        **{a+' lag (days)': (peak-dates[a]).days for a in PEAK_ANCHORS}})
    lag_cols = ['Cycle', 'Peak close date', 'Cycle end (exclusive)', *PEAK_ANCHORS,
                *[a+' lag (days)' for a in PEAK_ANCHORS]]
    lags = pd.DataFrame(matched, columns=lag_cols)
    detail_cols = ['Test', 'Cycle', 'Anchor', 'Anchor date', 'Training cycles',
                   'Median lag (days)', 'Estimated peak', 'Actual peak',
                   'Signed error (days)', 'Absolute error (days)']
    detail = []
    for _, target in lags.iterrows():
        other = lags.loc[lags.Cycle.ne(target.Cycle)]
        for test, train in (
            ('Held-aside (retrospective)', other),
            ('Chronological (prior cycles only)',
             other.loc[other['Cycle end (exclusive)'].le(target['Midterm'])]),
        ):
            if len(train) < 2:
                continue
            for anchor in PEAK_ANCHORS:
                lag = int(np.median(train[anchor+' lag (days)']))
                predicted = target[anchor] + pd.Timedelta(days=lag)
                error = int((predicted - target['Peak close date']).days)
                detail.append({'Test': test, 'Cycle': int(target.Cycle), 'Anchor': anchor,
                               'Anchor date': target[anchor],
                               'Training cycles': ', '.join(str(int(y)) for y in train.Cycle),
                               'Median lag (days)': lag, 'Estimated peak': predicted,
                               'Actual peak': target['Peak close date'],
                               'Signed error (days)': error, 'Absolute error (days)': abs(error)})
    tests = pd.DataFrame(detail, columns=detail_cols)
    summary = []
    for anchor in PEAK_ANCHORS:
        h = tests.loc[tests.Anchor.eq(anchor) & tests.Test.eq('Held-aside (retrospective)')]
        c = tests.loc[tests.Anchor.eq(anchor) & tests.Test.eq('Chronological (prior cycles only)')]
        lag = lags[anchor+' lag (days)']
        summary.append({'Anchor': anchor, 'Matched cycles': len(lags),
                        'Mean anchor-to-peak (days)': round(lag.mean(), 1) if len(lag) else None,
                        'Historical lag span (days)': int(lag.max()-lag.min()) if len(lag) else None,
                        'Held-aside tests': len(h),
                        'Held-aside MAE (days)': round(h['Absolute error (days)'].mean(), 1) if len(h) else None,
                        'Chronological tests': len(c),
                        'Chronological MAE (days)': round(c['Absolute error (days)'].mean(), 1) if len(c) else None})
    return lags, tests, pd.DataFrame(summary), excluded


# Research candidates fixed before running this comparison. No fitted weights.
# Each stage has its newest available single-anchor estimate as a reference.
PEAK_BLEND_MODELS = (
    ('At midterm', 'Midterm only', ('Midterm',), 'Midterm'),
    ('At recovery', 'Recovery only', ('Recovery Buy',), 'Recovery Buy'),
    ('At recovery', 'Midterm + recovery', ('Midterm', 'Recovery Buy'), 'Recovery Buy'),
    ('At halving', 'Halving only', ('Halving',), 'Halving'),
    ('At halving', 'Recovery + halving', ('Recovery Buy', 'Halving'), 'Halving'),
    ('At halving', 'All three anchors', ('Midterm', 'Recovery Buy', 'Halving'), 'Halving'),
)
PEAK_BLEND_HELD = 'Held-aside (retrospective)'
PEAK_BLEND_CHRONO = 'Chronological (prior cycles only)'


def peak_combination_research(lags: pd.DataFrame, tests: pd.DataFrame):
    """Evaluate fixed equal-weight date blends at historical milestone dates.

    Reuse the Step 2 matched training sets and the actual as-of anchor dates.
    No future anchor is used at any stage. The historical midpoint dates are
    averaged in integer UTC days, flooring a fractional day to the earlier day.
    The target peak is used only for scoring, never to tune a blend or weights.
    """
    needed_lags = {'Cycle', 'Midterm', 'Halving', 'Recovery Buy', 'Peak close date'}
    needed_tests = {'Test', 'Cycle', 'Anchor', 'Anchor date', 'Training cycles',
                    'Estimated peak', 'Actual peak'}
    if not needed_lags.issubset(lags.columns) or not needed_tests.issubset(tests.columns):
        raise ValueError('Combined peak research requires the matched Step 2 outputs')
    if lags.Cycle.duplicated().any() or tests.duplicated(['Test', 'Cycle', 'Anchor']).any():
        raise ValueError('Duplicate cycle or anchor forecast in Step 2 outputs')
    details, excluded = [], []
    ordered = lags['Midterm'].le(lags['Recovery Buy']) & lags['Recovery Buy'].lt(lags['Halving'])
    eligible = lags.loc[ordered]
    excluded = lags.loc[~ordered, 'Cycle'].astype(int).tolist()
    for _, target in eligible.iterrows():
        cycle = int(target.Cycle)
        for mode in (PEAK_BLEND_HELD, PEAK_BLEND_CHRONO):
            part = tests.loc[tests.Cycle.eq(cycle) & tests.Test.eq(mode)]
            if part.empty:
                continue
            if set(part.Anchor) != set(PEAK_ANCHORS) or part['Training cycles'].nunique() != 1:
                raise ValueError(f'{cycle}: unmatched anchor estimates or training sets')
            part = part.set_index('Anchor')
            peak = _date(target['Peak close date'])
            if any(_date(part.loc[a, 'Anchor date']) != _date(target[a])
                   or _date(part.loc[a, 'Actual peak']) != peak for a in PEAK_ANCHORS):
                raise ValueError(f'{cycle}: anchor date or scoring target mismatch')
            # Training cohorts are fixed at target midterm in Step 2. The
            # same cohort is reused at each milestone within this target.
            for stage, model, anchors, newest in PEAK_BLEND_MODELS:
                asof = _date(target[newest])
                if any(_date(target[a]) > asof for a in anchors):
                    raise ValueError(f'{cycle}: future anchor for {model}')
                estimated = [_date(part.loc[a, 'Estimated peak']) for a in anchors]
                if any(pd.isna(d) for d in estimated):
                    raise ValueError(f'{cycle}: invalid estimate for {model}')
                # Integer-date average with flooring. Subtract a known date to
                # keep arithmetic exact without floating-point epoch timestamps.
                midpoint = asof + pd.Timedelta(days=sum((d-asof).days for d in estimated)//len(estimated))
                reference = _date(part.loc[newest, 'Estimated peak'])
                err = (midpoint-peak).days
                ref_err = abs((reference-peak).days)
                details.append({
                    'Test': mode, 'Cycle': cycle, 'Stage': stage, 'Model': model,
                    'As-of date': asof, 'Training cycles': part.iloc[0]['Training cycles'],
                    'Estimated peak': midpoint, 'Actual peak': peak,
                    'Signed error (days)': err, 'Absolute error (days)': abs(err),
                    'Error change vs newest anchor (days)': abs(err)-ref_err,
                })
    columns = ['Test', 'Cycle', 'Stage', 'Model', 'As-of date', 'Training cycles',
               'Estimated peak', 'Actual peak', 'Signed error (days)',
               'Absolute error (days)', 'Error change vs newest anchor (days)']
    detail = pd.DataFrame(details, columns=columns)
    summary = []
    for stage, model, _, _ in PEAK_BLEND_MODELS:
        matched = detail.loc[detail.Stage.eq(stage) & detail.Model.eq(model)]
        h = matched.loc[matched.Test.eq(PEAK_BLEND_HELD)]
        c = matched.loc[matched.Test.eq(PEAK_BLEND_CHRONO)]
        summary.append({
            'Available at': stage, 'Model': model,
            'Held-aside tests': len(h),
            'Held-aside MAE (days)': round(h['Absolute error (days)'].mean(), 1) if len(h) else None,
            'Held-aside MAE change vs newest (days)': round(h['Error change vs newest anchor (days)'].mean(), 1) if len(h) else None,
            'Chronological tests': len(c),
            'Chronological MAE (days)': round(c['Absolute error (days)'].mean(), 1) if len(c) else None,
        })
    return detail, pd.DataFrame(summary), excluded


def _render_peak_combination_research(lags, tests):
    st.markdown('**Phase 10C Step 3 — Combined adaptive peak model (research only)**')
    st.caption('Fixed equal-weight averages of available anchor estimates, rounded down to a whole UTC day. '
               'Before recovery, use only midterm. At recovery, compare recovery alone with midterm + recovery. '
               'At halving, compare halving alone with recovery + halving and all three. '
               'Each same-stage comparison uses the same historical cycles and same training dates. '
               'The replay is restricted in hindsight to cycles with all three ordered anchors; it is not an all-cycle prospective evaluation. '
               'Negative MAE change means smaller error than the newest anchor alone.')
    try:
        detail, summary, excluded = peak_combination_research(lags, tests)
    except (ValueError, TypeError, KeyError) as exc:
        st.warning(f'Combined peak model comparison unavailable: {exc}')
        return
    if excluded:
        st.caption('Excluded from this fixed midterm → recovery → halving sequence: ' +
                   ', '.join(str(y) for y in excluded) + '.')
    if detail.empty:
        st.info('Insufficient ordered matched cycles for a combined-model comparison.')
        return
    st.dataframe(summary, hide_index=True, use_container_width=True)
    chronology = detail.loc[detail.Test.eq(PEAK_BLEND_CHRONO)]
    st.markdown('**Chronological milestone-by-milestone replay**')
    if chronology.empty:
        st.info('No chronological test with at least two earlier completed training cycles.')
    else:
        st.dataframe(chronology.drop(columns='Test'), hide_index=True, use_container_width=True)
    if st.checkbox('Show all held-aside blend estimates', value=False, key='phase10c_peak_blend_details'):
        held = detail.loc[detail.Test.eq(PEAK_BLEND_HELD)]
        st.dataframe(held.drop(columns='Test'), hide_index=True, use_container_width=True)
    st.warning('Blends are fixed research candidates, not fitted or optimized. '
               'Retrospective held-aside errors can use later cycles in training; the chronological replay '
               'uses only earlier completed cycles but has extremely limited coverage. '
               'Do not select or promote a model based on these results alone.')
    st.caption('Historical dates only. No active-cycle peak estimate, official forecast issuance, '
               'changes to Exit Watch or other production signals, or database writes.')


def _render_peak_anchor_research(audit):
    st.markdown('**Phase 10C Step 2 — Recovery-to-peak timing research**')
    st.caption('Same completed-cycle peak target and matched cycles for all three anchors. '
               'Every estimate uses the median anchor-to-peak lag from at least two training cycles, '
               'rounded down to a whole day. Negative date error = early; positive = late.')
    try:
        lags, tests, summary, excluded = peak_anchor_research(audit)
    except (ValueError, TypeError, KeyError) as exc:
        st.warning(f'Peak anchor comparison unavailable: {exc}')
        return
    if excluded:
        st.caption('Excluded from all three anchors (missing or unordered anchor/peak): ' +
                   ', '.join(str(y) for y in excluded) + '.')
    if lags.empty:
        st.info('No completed cycles with all three ordered anchors and a valid hindsight peak.')
        return
    st.dataframe(summary, hide_index=True, use_container_width=True)
    st.caption('MAE = mean absolute date error; smaller is closer to the hindsight peak. '
               'Mean anchor-to-peak days describe lead time in the matched history. A halving-anchored '
               'estimate cannot use the actual halving date before it occurs; the comparisons are not '
               'forecasts issued on the same calendar date.')
    chronological = tests.loc[tests.Test.eq('Chronological (prior cycles only)')]
    st.markdown('**Chronological replay — earlier completed cycles only**')
    if chronological.empty:
        st.info('Insufficient prior complete matched cycles for a chronological comparison.')
    else:
        st.dataframe(chronological.drop(columns='Test'),
                     hide_index=True, use_container_width=True)
    if st.checkbox('Show per-cycle anchor lags and held-aside errors', value=False, key='phase10c_peak_anchor_details'):
        st.dataframe(lags.drop(columns='Cycle end (exclusive)'), hide_index=True, use_container_width=True)
        held = tests.loc[tests.Test.eq('Held-aside (retrospective)')]
        if held.empty:
            st.info('Insufficient other matched cycles for held-aside testing.')
        else:
            st.dataframe(held.drop(columns='Test'), hide_index=True, use_container_width=True)
    st.warning('The held-aside comparison may train on later cycles; the chronological replay avoids this, '
               'but only a very small number of cycles can be tested. The anchors and study design were '
               'chosen after observing historical cycles. Neither comparison is genuinely unseen validation.')
    st.caption('No active-cycle peak projection, official forecast issuance, model promotion, '
               'trade instructions or database writes. Hindsight peak dates are distinct from Exit Watch triggers.')
    _render_peak_combination_research(lags, tests)


def _render_exit_timing_coverage(signals, history):
    st.markdown('**Phase 10C Step 1 — Exit Watch timing coverage (research only)**')
    try:
        audit, incomplete = exit_timing_coverage(signals, history)
    except (ValueError, TypeError, KeyError) as exc:
        st.warning(f'Exit timing coverage unavailable: {exc}')
        return
    n = len(audit)
    if incomplete:
        st.caption('Excluded incomplete or invalid daily candle cycles: ' +
                   ', '.join(str(y) for y in incomplete) + '.')
    if not n:
        st.info('No fully observed historical cycles are available for this audit.')
        return
    triggered = int(audit['First legacy exit'].notna().sum())
    pairs = int(audit.Status.eq('Ordered pair').sum())
    tests = int(audit['Eligible held-aside timing test'].sum())
    cols = st.columns(3)
    cols[0].metric('Legacy exit trigger coverage', f'{triggered} / {n}')
    cols[1].metric('Recovery → exit ordered pairs', f'{pairs} / {n}')
    cols[2].metric('Eligible held-aside exit tests', tests)
    st.dataframe(audit, hide_index=True, use_container_width=True)
    st.caption('Peak = earliest highest daily BTC close in each completed midterm cycle, known only in hindsight. '
               'Negative exit-minus-peak days mean the legacy rule triggered before the peak; positive means after. '
               'Missing triggers remain missing, rather than being replaced by a peak date or silently excluded '
               'from the coverage denominator. Recovery-to-peak is a descriptive lag, not a live prediction.')
    if tests == 0:
        st.warning('Insufficient historical exit pairs for a held-aside timing-error comparison with at least '
                   'two other training pairs. Existing exit date ranges remain descriptive analogs; '
                   'no evidence-based improvement in exit timing has been established.')
    st.caption('This audits the legacy Exit Watch event used by the existing timing engine, not the separate '
               'exit-risk warnings. No model changes, forecast revisions or database writes.')
    _render_peak_anchor_research(audit)


# Current fixed midterm cycle. Do not silently roll the target into a later
# cycle or substitute a projected halving date for a verified actual date.
PEAK_CURRENT_END = pd.Timestamp('2030-11-05')


def current_peak_outlook(signals: pd.DataFrame, lags: pd.DataFrame, last,
                         actual_halvings, fresh: bool):
    """Read-only active-cycle analog, staged by observed milestones.

    Training uses completed historical cycles with all three ordered anchors
    (the same cohort as Step 3). Midpoints are the individual median-lag
    estimates, or their equal-weight average; range endpoints use the minimum
    and maximum of the same-cycle analog estimates, paired for a blend.
    Recomputing with a new candle cannot move these dates unless a confirmed
    anchor, the reference data, or the configured actual halving dates change.
    """
    last = _date(last)
    if pd.isna(last) or last < BASE:
        raise ValueError('No completed candle in the current midterm cycle')
    if last >= PEAK_CURRENT_END:
        raise ValueError('2026–2030 cycle has ended; this outlook does not roll forward')
    required = {'date', 'recovery_entry_event'}
    if not required.issubset(signals.columns):
        raise ValueError('Current-cycle recovery evidence is unavailable')
    x = signals.loc[:, ['date', 'recovery_entry_event']].copy()
    x['date'] = pd.to_datetime(x.date, utc=True).dt.tz_convert(None)
    x = x.loc[x.date.between(BASE, last)].sort_values('date')
    expected = pd.date_range(BASE, last, freq='D')
    if (not pd.DatetimeIndex(x.date).equals(expected)
            or x.recovery_entry_event.isna().any()
            or not x.recovery_entry_event.isin([True, False]).all()):
        raise ValueError('Missing, duplicated or invalid current-cycle candle evidence')
    seen = x.loc[x.recovery_entry_event.astype(bool), 'date']
    recovery = seen.iloc[0] if not seen.empty else pd.NaT

    # Source contract: actual_halvings contains confirmed historical dates
    # only. Future entries are not eligible even if the list was prefilled.
    halving_dates = pd.DatetimeIndex(pd.to_datetime(list(actual_halvings), utc=True)).tz_convert(None)
    halving_dates = halving_dates.normalize().dropna().unique().sort_values()
    eligible_halvings = halving_dates[(halving_dates >= BASE) & (halving_dates <= last)]
    if len(eligible_halvings) > 1:
        raise ValueError('Multiple configured actual halvings in the current fixed cycle')
    halving = eligible_halvings[0] if len(eligible_halvings) else pd.NaT

    needed = {'Cycle', 'Cycle end (exclusive)', 'Midterm', 'Recovery Buy', 'Halving',
              *[a+' lag (days)' for a in PEAK_ANCHORS]}
    if not needed.issubset(lags.columns):
        raise ValueError('Matched historical anchor lags are unavailable')
    if lags.Cycle.duplicated().any():
        raise ValueError('Duplicate historical anchor cycle')
    train = lags.loc[lags['Cycle end (exclusive)'].le(BASE)
                     & lags['Midterm'].le(lags['Recovery Buy'])
                     & lags['Recovery Buy'].lt(lags['Halving'])].sort_values('Cycle')
    if len(train) < 2:
        raise ValueError('Fewer than two completed ordered historical training cycles')
    for a in PEAK_ANCHORS:
        offsets = pd.to_numeric(train[a+' lag (days)'], errors='coerce')
        if not np.isfinite(offsets).all() or offsets.le(0).any() or not offsets.mod(1).eq(0).all():
            raise ValueError('Invalid historical peak lags')

    dates = {'Midterm': BASE, 'Recovery Buy': recovery, 'Halving': halving}
    candidates = [('Midterm only', ('Midterm',))]
    if pd.notna(recovery):
        candidates.append(('Recovery only', ('Recovery Buy',)))
    if pd.notna(halving):
        candidates.append(('Halving only', ('Halving',)))
        if pd.notna(recovery) and recovery < halving:
            candidates.append(('Recovery + halving', ('Recovery Buy', 'Halving')))
    # No selection using realized current peak or daily market price.
    # The blend is only a displayed research challenger, not a promoted model.
    active_model = candidates[-1][0]
    rows = []
    for model, anchors in candidates:
        milestone = max(dates[a] for a in anchors)
        individual = [dates[a]+pd.Timedelta(days=int(np.median(train[a+' lag (days)'])))
                      for a in anchors]
        midpoint = milestone + pd.Timedelta(days=sum((d-milestone).days for d in individual)//len(anchors))
        per_cycle = []
        for _, sample in train.iterrows():
            analog = [dates[a]+pd.Timedelta(days=int(sample[a+' lag (days)'])) for a in anchors]
            per_cycle.append(milestone + pd.Timedelta(days=sum((d-milestone).days for d in analog)//len(anchors)))
        lo, hi = min(per_cycle), max(per_cycle)
        status = ('Analog range elapsed; peak unconfirmed' if last > hi else
                  'Within historical analog range; peak unconfirmed' if last >= lo else
                  'Before historical analog range')
        rows.append({'Model': model, 'Latest anchor date': milestone,
                     'Historical earliest': lo, 'Analog midpoint': midpoint,
                     'Historical latest': hi, 'Historical cycles': len(train),
                     'Assessment': status, 'Current research candidate': model == active_model})
    if pd.notna(halving) and (pd.isna(recovery) or recovery >= halving):
        milestone_status = ('Halving observed; recovery absent or not before halving. '
                            'Only the halving candidate is used at this stage; the blend sequence was not tested.')
    elif pd.notna(halving):
        milestone_status = 'Recovery and actual halving observed. Compare the blend with the individual anchors.'
    elif pd.notna(recovery):
        milestone_status = 'Recovery Buy confirmed. Waiting for the actual next halving date.'
    else:
        milestone_status = 'Midterm observed. Waiting for confirmed Recovery Buy and actual next halving.'
    return {
        'rows': pd.DataFrame(rows), 'midterm': BASE, 'recovery': recovery,
        'halving': halving, 'as_of': last, 'fresh': bool(fresh),
        'training_cycles': tuple(int(y) for y in train.Cycle),
        'milestone_status': milestone_status,
    }


def _render_current_peak_outlook(signals, history, last, fresh):
    st.markdown('**Phase 10C Step 4 — Current cycle peak outlook (research only)**')
    st.caption('Historical peak-date analogs, separate from the official Exit Watch and Recovery Buy forecasts. '
               'No projected milestone is treated as an observed event. This is not a peak confirmation, '
               'probability interval, price target or sell signal.')
    try:
        # The existing canonical actual-halving list is maintained in this
        # module; it presently contains actual dates only through 2024.
        from macro_cycle_live import HALVINGS
        audit, incomplete = exit_timing_coverage(signals, history)
        lags, _, _, excluded = peak_anchor_research(audit)
        result = current_peak_outlook(signals, lags, last, HALVINGS, fresh)
    except (ImportError, ValueError, TypeError, KeyError) as exc:
        st.warning(f'Current cycle peak analog unavailable: {exc}')
        return
    if incomplete or excluded:
        st.caption('Historical cycles excluded from this matched study: ' +
                   ', '.join(str(y) for y in sorted(set(incomplete+excluded))) + '.')
    rows = result['rows']
    chosen = rows.loc[rows['Current research candidate']].iloc[0]
    cols = st.columns([1.1, 1.25, 1.65])
    cols[0].metric('Research midpoint', f"{chosen['Analog midpoint']:%b %d, %Y}")
    cols[1].metric('Available anchor model', chosen.Model)
    cols[2].metric('Historical analog range',
                   f"{chosen['Historical earliest']:%b %d, %Y} – {chosen['Historical latest']:%b %d, %Y}")
    st.caption(f"{chosen.Assessment}. As of completed UTC candle {result['as_of']:%Y-%m-%d}. "
               f"Training cycles: {', '.join(map(str, result['training_cycles']))}.")
    milestones = st.columns(3)
    milestones[0].metric('Midterm (observed)', f"{result['midterm']:%Y-%m-%d}")
    milestones[1].metric('Recovery Buy (observed only)',
                         f"{result['recovery']:%Y-%m-%d}" if pd.notna(result['recovery']) else 'Not observed')
    milestones[2].metric('Halving (actual only)',
                         f"{result['halving']:%Y-%m-%d}" if pd.notna(result['halving']) else 'Not configured')
    st.caption(result['milestone_status'] + ' Recovery uses the first confirmed rule trigger, '
               'not the saved forecast midpoint. Halving requires a verified actual UTC date in '
               'macro_cycle_live.HALVINGS; no live halving-date API is queried.')
    if not result['fresh']:
        st.warning('Candle freshness not verified. These milestone observations are limited to the displayed '
                   'as-of candle and may be stale; no new current assessment is implied.')
    if st.checkbox('Show individual research peak estimates', value=False, key='phase10c_current_peak_details'):
        st.dataframe(rows, hide_index=True, use_container_width=True)
    st.caption('Three-cycle research, not calibrated accuracy. The historical range is the minimum/maximum '
               'paired analog date; it can expire without a peak confirmation. Dates only change when '
               'the anchor or historical inputs change, not merely because another candle arrives. '
               'No database writes or official forecast issuance.')


# Phase 10C Step 6: display the actual, separately recorded research
# issuances. Never reconstruct a missing issuance from today's analog.
PEAK_LEDGER_TABLE = 'macro_peak_research_issuances'
PEAK_LEDGER_MODEL = 'peak_milestone_research_v1'
PEAK_LEDGER_VARIANTS = {
    'midterm_only': 'Midterm only',
    'recovery_only': 'Recovery only',
    'halving_only': 'Halving only',
    'recovery_halving': 'Recovery + halving',
}
PEAK_LEDGER_COLUMNS = (
    'id', 'asset', 'cycle', 'model_kind', 'variant', 'issued_at_utc',
    'asof_candle_utc', 'midterm_anchor_utc', 'recovery_anchor_utc',
    'halving_anchor_utc', 'earliest_utc', 'middle_utc', 'latest_utc',
    'training_cycles', 'midterm_lags_days', 'recovery_lags_days', 'halving_lags_days',
)


def _peak_history_credentials():
    """Reuse the existing macro page's server-side connection settings."""
    base = os.environ.get('MACRO_SUPABASE_URL')
    key = os.environ.get('MACRO_SUPABASE_READ_KEY')
    if not base or not key:
        try:
            sec = st.secrets
            base = base or sec.get('MACRO_SUPABASE_URL') or sec.get('SUPABASE_URL')
            key = key or sec.get('MACRO_SUPABASE_READ_KEY')
        except Exception:
            # This optional section must not interrupt the macro dashboard
            # if secrets are unavailable; never display their contents.
            return None
    return (str(base), str(key)) if base and key else None


@st.cache_data(ttl=300, show_spinner=False)
def read_peak_research_history(base_url, secret_key):
    """One server-side GET, no writes, using the existing macro read key."""
    if not base_url.startswith('https://') or not secret_key:
        raise ValueError('Missing valid server-side Supabase settings.')
    query = urlencode({'select': ','.join(PEAK_LEDGER_COLUMNS),
                       'asset': 'eq.BTC', 'cycle': 'eq.2026',
                       'model_kind': 'eq.' + PEAK_LEDGER_MODEL,
                       'order': 'issued_at_utc.asc,id.asc',
                       'limit': '5'})
    url = f"{base_url.rstrip('/')}/rest/v1/{PEAK_LEDGER_TABLE}?{query}"
    request = Request(url, headers={'apikey': secret_key,
                                  'Authorization': f'Bearer {secret_key}',
                                  'Accept': 'application/json'}, method='GET')
    try:
        with urlopen(request, timeout=10) as response:
            records = json.load(response)
    except (HTTPError, URLError, TimeoutError, OSError, ValueError) as exc:
        raise RuntimeError('Peak research history read failed. Check the existing macro read key and SELECT access.') from exc
    if not isinstance(records, list):
        raise ValueError('Unexpected peak research history response.')
    return records


def peak_research_history_rows(records):
    """Validate frozen V1 rows and compare actual recorded midpoints.

    A date change is not an accuracy improvement. The first and latest rows
    are ordered by actual UTC recording time, then ID, not the live analog.
    """
    if not isinstance(records, list) or len(records) > len(PEAK_LEDGER_VARIANTS):
        raise ValueError('Unexpected number of V1 peak research records.')
    if not records:
        return pd.DataFrame()
    if any(not isinstance(r, dict) or not set(PEAK_LEDGER_COLUMNS).issubset(r) for r in records):
        raise ValueError('Peak research history is missing required fields.')
    frame = pd.DataFrame(records, columns=PEAK_LEDGER_COLUMNS)
    if (not frame.asset.eq('BTC').all() or not frame.cycle.eq(2026).all()
            or not frame.model_kind.eq(PEAK_LEDGER_MODEL).all()
            or not frame.variant.isin(PEAK_LEDGER_VARIANTS).all()
            or frame.variant.duplicated().any() or frame.id.duplicated().any()):
        raise ValueError('Unexpected or duplicate peak research records.')
    if any(type(r['id']) is not int or r['id'] <= 0 for r in records):
        raise ValueError('Invalid peak research record ID.')
    frozen = {
        'training_cycles': [2014, 2018, 2022],
        'midterm_lags_days': [1138, 1098, 1063],
        'recovery_lags_days': [1019, 977, 996],
        'halving_lags_days': [525, 546, 534],
    }
    if any(r[field] != values for r in records for field, values in frozen.items()):
        raise ValueError('Peak research V1 training inputs do not match the frozen model.')
    # PostgREST timestamps may have different fractional-second precision.
    issued = pd.to_datetime(frame.issued_at_utc.map(
        lambda value: pd.to_datetime(value, utc=True, errors='raise')), utc=True)
    frame['issued_at_utc'] = issued
    required_dates = ('asof_candle_utc', 'midterm_anchor_utc', 'earliest_utc', 'middle_utc', 'latest_utc')
    for field in (*required_dates, 'recovery_anchor_utc', 'halving_anchor_utc'):
        frame[field] = pd.to_datetime(frame[field], format='%Y-%m-%d', errors='raise')
    if frame[list(required_dates) + ['issued_at_utc']].isna().any().any():
        raise ValueError('Peak research history contains missing required dates.')
    issued_date = issued.dt.tz_convert(None).dt.normalize()
    if not (frame.midterm_anchor_utc.eq(BASE)
            & frame.asof_candle_utc.ge(BASE)
            & frame.asof_candle_utc.eq(issued_date-pd.Timedelta(days=1))
            & frame.earliest_utc.gt(issued_date)
            & frame.earliest_utc.le(frame.middle_utc)
            & frame.middle_utc.le(frame.latest_utc)
            & frame.latest_utc.lt(PEAK_CURRENT_END)).all():
        raise ValueError('Peak research history has invalid prospective dates.')
    for row in frame.itertuples(index=False):
        recovery = row.recovery_anchor_utc
        halving = row.halving_anchor_utc
        has_recovery, has_halving = pd.notna(recovery), pd.notna(halving)
        if ((has_recovery, has_halving) != {
                'midterm_only': (False, False), 'recovery_only': (True, False),
                'halving_only': (False, True), 'recovery_halving': (True, True),
            }[row.variant]
                or (has_recovery and not BASE <= recovery <= row.asof_candle_utc)
                or (has_halving and not BASE <= halving <= row.asof_candle_utc)
                or (has_recovery and has_halving and recovery >= halving)):
            raise ValueError('Peak research row has inconsistent observed anchors.')
    frame = frame.sort_values(['issued_at_utc', 'id']).reset_index(drop=True)
    first = frame.middle_utc.iloc[0]
    out = pd.DataFrame({
        'ID': frame.id,
        'Recorded (UTC)': frame.issued_at_utc.dt.strftime('%Y-%m-%d %H:%M:%S'),
        'Source candle (UTC)': frame.asof_candle_utc.dt.strftime('%Y-%m-%d'),
        'Model': frame.variant.map(PEAK_LEDGER_VARIANTS),
        'Recovery anchor': frame.recovery_anchor_utc.dt.strftime('%Y-%m-%d').fillna('—'),
        'Halving anchor': frame.halving_anchor_utc.dt.strftime('%Y-%m-%d').fillna('—'),
        'Earliest': frame.earliest_utc.dt.strftime('%Y-%m-%d'),
        'Midpoint': frame.middle_utc.dt.strftime('%Y-%m-%d'),
        'Latest': frame.latest_utc.dt.strftime('%Y-%m-%d'),
        'Shift vs first (days)': (frame.middle_utc-first).dt.days,
    })
    return out


def _render_peak_research_history(last):
    """Optional history display; independent of current candidate generation."""
    with st.expander('Phase 10C Step 6 — Recorded peak forecast history (research only)'):
        st.caption('Actual append-only issuances from Supabase, not recomputed daily estimates. '
                   'Separate from official Recovery Buy and Exit Watch forecasts.')
        credentials = _peak_history_credentials()
        if credentials is None:
            st.info('Peak research history requires the existing server-side macro history connection.')
            return
        try:
            history = peak_research_history_rows(read_peak_research_history(*credentials))
        except Exception:
            # Fail locally without interrupting the rest of the dashboard or
            # exposing credentials, request URLs, or server error payloads.
            st.warning('Peak research history unavailable. Verify the existing macro history connection '
                       'and SELECT access to the peak research table.')
            return
        if history.empty:
            st.info('No prospective peak research forecasts have been recorded yet.')
            return
        first, latest = history.iloc[0], history.iloc[-1]
        shift = int(latest['Shift vs first (days)'])
        cols = st.columns(3)
        cols[0].metric('Recorded forecasts', len(history))
        cols[1].metric('First recorded midpoint', f"{pd.Timestamp(first.Midpoint):%b %d, %Y}")
        cols[2].metric('Latest recorded midpoint', f"{pd.Timestamp(latest.Midpoint):%b %d, %Y}")
        change = 'No change' if shift == 0 else f"{abs(shift)} days {'later' if shift > 0 else 'earlier'}"
        st.caption(f"Latest recorded model: {latest.Model}. Change from first recorded midpoint: {change}. "
                   'A changed date is not evidence of improved accuracy.')
        st.dataframe(history, hide_index=True, use_container_width=True)
        # The final maximum closing price cannot be identified from a
        # still-open cycle. Do not score against a running high.
        if _date(last) < PEAK_CURRENT_END-pd.Timedelta(days=1):
            st.caption('Accuracy pending: the earliest highest daily BTC close in the fixed '
                       '2026-11-03 through 2030-11-04 UTC cycle is only known after that cycle completes.')
        else:
            st.caption('The fixed cycle has reached its final candle. Accuracy requires a separate '
                       'verified complete-cycle scoring audit; it is not calculated in this history view.')
        st.caption('Read-only. Up to four distinct V1 milestone variants can be recorded; '
                   'unchanged daily runs do not create another issuance. History is cached for five minutes.')


# Phase 10D Step 1. Freeze the comparison before scoring. The 180-day
# warning horizon is the existing Phase 9K evaluation horizon, not fitted
# to these outcomes. Calendar proximity alone never creates a warning.
EXIT_CONTEXT_LEAD_DAYS = 180


def peak_context_timeline(dates, start, recovery, halving, train):
    """Daily as-of analogs with the unchanged Step 4 staged model rules.

    Training data must already be restricted to cycles completed by the
    target midterm. Milestone dates are used only on/after their own candle.
    The target cycle's closing prices/peak are NOT inputs to this function.
    """
    days = pd.DatetimeIndex(dates)
    start = _date(start)
    if (days.empty or not days.equals(pd.date_range(days[0], days[-1], freq='D'))
            or days[0] < start):
        raise ValueError('Exit context requires contiguous cycle candle dates')
    if len(train) < 2 or train.Cycle.duplicated().any() or not train['Cycle end (exclusive)'].le(start).all():
        raise ValueError('Exit context requires two earlier completed training cycles')
    anchors = {'Midterm': start, 'Recovery Buy': recovery, 'Halving': halving}
    for key in ('Recovery Buy', 'Halving'):
        if pd.notna(anchors[key]):
            anchors[key] = _date(anchors[key])
            if anchors[key] < start:
                raise ValueError('Exit context observed anchor precedes cycle')
    r, h = anchors['Recovery Buy'], anchors['Halving']
    out = pd.DataFrame({'date': days})
    out['Model'] = ''
    for col in ('Earliest', 'Midpoint', 'Latest'):
        out[col] = pd.NaT
    # Exactly the Step 4 model priority: midterm -> observed recovery ->
    # actual halving alone, or recovery + halving if ordered.
    stages = [('Midterm only', ('Midterm',), start)]
    if pd.notna(r):
        stages.append(('Recovery only', ('Recovery Buy',), r))
    if pd.notna(h):
        stages.append(('Halving only', ('Halving',), h))
        if pd.notna(r) and r < h:
            stages.append(('Recovery + halving', ('Recovery Buy', 'Halving'), h))
    for name, used, milestone in stages:
        mask = out.date.ge(milestone)
        # Later recovery after a halving must not supersede the halving.
        if name == 'Recovery only' and pd.notna(h):
            mask &= out.date.lt(h)
        individual, paired = [], []
        for key in used:
            offsets = pd.to_numeric(train[key+' lag (days)'], errors='raise')
            if not np.isfinite(offsets).all() or offsets.le(0).any() or not offsets.mod(1).eq(0).all():
                raise ValueError('Invalid exit context training lags')
            individual.append((anchors[key]-start).days + int(np.median(offsets)))
            paired.append((anchors[key]-start).days + offsets.to_numpy(dtype=int))
        midpoint = start + pd.Timedelta(days=sum(individual)//len(individual))
        analog = np.sum(paired, axis=0)//len(used)
        out.loc[mask, 'Model'] = name
        out.loc[mask, 'Earliest'] = start + pd.Timedelta(days=int(analog.min()))
        out.loc[mask, 'Midpoint'] = midpoint
        out.loc[mask, 'Latest'] = start + pd.Timedelta(days=int(analog.max()))
    out['Monitor from'] = out.Midpoint-pd.Timedelta(days=EXIT_CONTEXT_LEAD_DAYS)
    out['Calendar context'] = np.select(
        [out.date.lt(out['Monitor from']), out.date.gt(out.Latest)],
        ['Before monitoring window', 'After analog range'],
        default='Within monitoring window')
    out['Calendar aligned'] = out.date.between(out['Monitor from'], out.Latest)
    return out


# Phase 10D Step 2: a fixed full-week persistence challenger uses
# already-confirmed market-watch days, not consecutive calendar alignment.
# It is a research comparison, never a replacement for the existing watch.
EXIT_CONTEXT_PERSISTENCE_DAYS = 7


def confirmed_watch_streak(watch):
    """Consecutive true candle count, reset on the first unconfirmed day."""
    if watch.isna().any() or not watch.isin([True, False]).all():
        raise ValueError('Invalid completed-candle watch classification')
    active = watch.astype(bool)
    return active.astype(int).groupby((~active).cumsum()).cumsum().astype(int)


def current_watch_persistence(risk, start=BASE):
    """Describe the unchanged watch in this cycle, not a price recovery rule."""
    x = risk.loc[risk.date.ge(start)].reset_index(drop=True)
    if x.empty or not pd.DatetimeIndex(x.date).equals(pd.date_range(x.date.iloc[0], x.date.iloc[-1])) or x.date.iloc[0] != start:
        raise ValueError('Incomplete current-cycle watch observations')
    active = x.exit_watch_confirmed
    streak = confirmed_watch_streak(active)
    active = active.astype(bool)
    cleared = x.loc[~active & active.shift(1, fill_value=False), 'date']
    return {
        'streak': int(streak.iloc[-1]),
        'persistent': bool(streak.iloc[-1] >= EXIT_CONTEXT_PERSISTENCE_DAYS),
        'last_clear': cleared.iloc[-1] if len(cleared) else pd.NaT,
        'ever_active': bool(active.any()),
    }


def exit_context_replay(risk, audit, lags, *, include_persistence=False):
    """Matched chronological comparison of unchanged Step 1 exit WATCH states.

    Episode entries count false->true transitions (including a first cycle
    candle already active). Near-peak active days also count persistent states
    that entered earlier. The hindsight peak is a scoring label only.
    """
    required = {'date', 'exit_watch_confirmed'}
    if not required.issubset(risk.columns):
        raise ValueError('Existing exit risk state unavailable')
    bounds = {int(start.year): (start, end)
              for start, end in zip(EXIT_AUDIT_BOUNDS[:-1], EXIT_AUDIT_BOUNDS[1:])}
    summaries, coverage = [], []
    for _, target in audit.sort_values('Cycle').iterrows():
        cycle = int(target.Cycle)
        if cycle not in bounds:
            continue
        start, end = bounds[cycle]
        train = lags.loc[lags['Cycle end (exclusive)'].le(start)].sort_values('Cycle')
        training = ', '.join(str(int(y)) for y in train.Cycle) or 'None'
        if len(train) < 2:
            coverage.append({'Cycle': cycle, 'Earlier training cycles': training, 'Status': 'Insufficient earlier cycles'})
            continue
        section = risk.loc[risk.date.ge(start) & risk.date.lt(end)].reset_index(drop=True)
        expected = pd.date_range(start, end-pd.Timedelta(days=1))
        if (not pd.DatetimeIndex(section.date).equals(expected)
                or section.exit_watch_confirmed.isna().any()
                or not section.exit_watch_confirmed.isin([True, False]).all()):
            coverage.append({'Cycle': cycle, 'Earlier training cycles': training, 'Status': 'Incomplete risk evidence'})
            continue
        peak = _date(target['Peak close date (hindsight)'])
        if pd.isna(peak) or not start <= peak < end:
            coverage.append({'Cycle': cycle, 'Earlier training cycles': training, 'Status': 'Missing completed-cycle peak'})
            continue
        timeline = peak_context_timeline(section.date, start, target['First recovery'],
                                         PEAK_HALVINGS.get(cycle, pd.NaT), train)
        active = section.exit_watch_confirmed.astype(bool)
        near = section.date.between(peak-pd.Timedelta(days=EXIT_CONTEXT_LEAD_DAYS), peak)
        early = section.date.lt(peak-pd.Timedelta(days=EXIT_CONTEXT_LEAD_DAYS))
        late = section.date.gt(peak)
        comparisons = [
            ('Market evidence alone', active),
            ('Evidence + calendar context', active & timeline['Calendar aligned']),
        ]
        if include_persistence:
            persistent = confirmed_watch_streak(active).ge(EXIT_CONTEXT_PERSISTENCE_DAYS)
            comparisons.extend([
                ('7-day market persistence', persistent),
                ('7-day persistence + calendar', persistent & timeline['Calendar aligned']),
            ])
        for label, state in comparisons:
            entries = state & ~state.shift(1, fill_value=False)
            near_entries = section.loc[entries & near, 'date']
            summaries.append({
                'Cycle': cycle, 'Research comparison': label,
                'Warning episodes': int(entries.sum()),
                'Early entries': int((entries & early).sum()),
                'Near-peak entries': int((entries & near).sum()),
                'Post-peak entries': int((entries & late).sum()),
                'Near-peak active days': int((state & near).sum()),
                'First near-peak entry lead (days)': int((peak-near_entries.iloc[0]).days) if len(near_entries) else None,
                'Any near-peak warning': bool((state & near).any()),
            })
        coverage.append({'Cycle': cycle, 'Earlier training cycles': training, 'Status': 'Evaluated'})
    return pd.DataFrame(summaries), pd.DataFrame(coverage)


def _render_exit_calendar_context(signals, history, last, fresh):
    with st.expander('Phase 10D Steps 1–2 — Exit risk, peak timing and persistence (research only)'):
        st.caption('Unchanged Phase 9K Step 1 confirmed exit-risk state, compared with a fixed monitoring '
                   'window from 180 days before the available research peak midpoint through the upper '
                   'historical analog date. The window alone is not a warning; warnings outside it '
                   'remain valid observations of the existing rule. No signal or forecast changes.')
        try:
            from macro_cycle_live import HALVINGS
            from macro_exit_intelligence import build_exit_risk
            last = _date(last)
            observed = signals.loc[pd.to_datetime(signals.date, utc=True).dt.tz_convert(None).le(last)]
            risk = build_exit_risk(observed)
            if risk.date.iloc[-1] != last:
                raise ValueError('Latest risk candle differs from the completed source candle')
            audit, incomplete = exit_timing_coverage(observed, history)
            lags, _, _, _ = peak_anchor_research(audit)
            outlook = current_peak_outlook(observed, lags, last, HALVINGS, fresh)
            training = lags.loc[lags['Cycle end (exclusive)'].le(BASE)
                                & lags['Midterm'].le(lags['Recovery Buy'])
                                & lags['Recovery Buy'].lt(lags['Halving'])]
            timeline = peak_context_timeline(pd.date_range(BASE, last), BASE,
                                             outlook['recovery'], outlook['halving'], training)
            current = timeline.iloc[-1]
            chosen = outlook['rows'].loc[outlook['rows']['Current research candidate']].iloc[0]
            if (current.Model != chosen.Model or current.Midpoint != chosen['Analog midpoint']
                    or current.Earliest != chosen['Historical earliest'] or current.Latest != chosen['Historical latest']):
                raise ValueError('Exit context differs from the existing peak analog')
            replay, coverage = exit_context_replay(risk, audit, lags.loc[
                lags['Midterm'].le(lags['Recovery Buy']) & lags['Recovery Buy'].lt(lags['Halving'])],
                include_persistence=True)
            persistence = current_watch_persistence(risk)
        except (ImportError, ValueError, TypeError, KeyError, IndexError, OverflowError) as exc:
            st.warning('Exit timing alignment unavailable: ' + str(exc))
            return
        now = risk.iloc[-1]
        confirmed = bool(now.exit_watch_confirmed)
        aligned = bool(current['Calendar aligned'])
        agreement = ('Watch in window' if confirmed and aligned else
                     'Watch outside window' if confirmed else 'No mature watch')
        cols = st.columns(3)
        cols[0].metric('Existing market-risk state', str(now.exit_risk_state))
        cols[1].metric('Calendar context', str(current['Calendar context']))
        cols[2].metric('Current alignment', agreement)
        st.caption(f"As of completed UTC candle {last:%Y-%m-%d}. {current.Model} research monitoring window: "
                   f"{current['Monitor from']:%Y-%m-%d} – {current.Latest:%Y-%m-%d}. "
                   'Market-risk state is unchanged regardless of this date range.')
        if not fresh:
            st.warning('Candle freshness not verified; the displayed alignment is historical, not a current assessment.')
        st.markdown('**Phase 10D Step 2 — Market-watch persistence and clearing**')
        state = ('7-day persistence confirmed' if persistence['persistent'] else
                 'Watch active; full week not yet confirmed' if persistence['streak'] else 'Mature watch inactive')
        cleared = (f"{persistence['last_clear']:%Y-%m-%d} UTC" if pd.notna(persistence['last_clear'])
                   else 'Not yet cleared' if persistence['ever_active'] else 'No previous mature watch this cycle')
        persistence_cols = st.columns(2)
        persistence_cols[0].metric('Consecutive confirmed watch days', persistence['streak'])
        persistence_cols[1].metric('Full-week research threshold', 'Met' if persistence['persistent'] else 'Not met')
        st.caption(f"{state}. Last mature-watch clearing: {cleared}. "
                   'Clearing means the existing confirmation is no longer active; it does not confirm price recovery or safety.')
        st.caption('Fixed challenger: require seven consecutive completed days of the already-confirmed '
                   'market watch. It resets on the first unconfirmed day. Calendar proximity never starts '
                   'or extends the market streak. Compare with and without the calendar condition; this '
                   'threshold is not tuned to the historical outcomes.')
        st.markdown('**Chronological replay — earlier completed cycles only**')
        if coverage.empty:
            st.info('No completed cycles available for this comparison.')
        else:
            st.dataframe(coverage, hide_index=True, use_container_width=True)
        if replay.empty:
            st.info('No eligible chronological comparison with at least two earlier training cycles.')
        else:
            st.dataframe(replay, hide_index=True, use_container_width=True)
            st.caption('Near-peak means the 180 days before and including the final hindsight peak. '
                       'Early/post-peak entries are not automatically false alerts; near-peak active days '
                       'include watches already active at the start of that period. A calendar-aligned '
                       'episode can begin simply because its timing window opens while a market '
                       'warning is already active; it is not necessarily a NEW market warning. '
                       'The full-week variants can delay or miss important warnings; fewer episodes '
                       'alone do not establish a better model.')
        if incomplete:
            st.caption('Incomplete source cycles, excluded: ' + ', '.join(map(str, incomplete)) + '.')
        st.warning('Very small, previously studied sample. Chronological replay avoids using future '
                   'training cycles, but does not establish independent validation. Calendar alignment '
                   'is a research comparison, not a new Exit Watch rule or a trading instruction.')


def render_adaptive_timing(signals, history, windows, observed, last, fresh):
    """Render separate experimental forecast; original chart/snapshots not modified."""
    st.markdown('### Adaptive cycle outlook — milestones vs. fixed dates')
    st.caption('**Experimental, read-only.** The original midterm-based forecast remains fixed. '
               'Conditional windows are anchored to a genuinely observed accumulation or recovery event; '
               'they do **not** slide forward simply because time passes. Dates are ranges derived from '
               'a maximum of three previous cycles—not calibrated confidence intervals.')
    rows=adaptive_timing_rows(history,windows,observed,last)
    if rows.empty:
        st.info('Not enough completed-cycle timing information for milestone-conditioned windows.')
        return
    for _,r in rows.iterrows():
        cols=st.columns([1.35,1.25,1.5])
        cols[0].metric(r['Stage']+' — original midpoint',f"{r['Original midpoint']:%b %d, %Y}")
        midpoint=r['Adaptive midpoint']
        cols[1].metric('Conditioned midpoint',f'{midpoint:%b %d, %Y}' if pd.notna(midpoint) else 'Not issued')
        cols[2].metric('Current assessment',str(r.Status),help='Status is evaluated from latest completed candle; not a market-top/bottom forecast')
    fig=go.Figure()
    palette={'Recovery buy':'#16a34a','Exit watch':'#dc2626'}
    for i,(_,r) in enumerate(rows.iterrows()):
        stage=r.Stage; color=palette.get(stage,'#64748b')
        fig.add_trace(go.Scatter(x=[r['Original earliest'],r['Original latest']],
                                 y=[stage+' · original']*2,mode='lines',
                                 line=dict(width=13,color=color),opacity=.28,
                                 name=stage+' original'))
        if pd.notna(r['Adaptive earliest']):
            fig.add_trace(go.Scatter(x=[r['Adaptive earliest'],r['Adaptive latest']],
                                     y=[stage+' · conditioned']*2,mode='lines+markers',
                                     line=dict(width=12,color=color),
                                     marker=dict(size=8,color=color),
                                     name=stage+' conditional'))
    fig.add_vline(x=_date(last),line=dict(width=2,dash='dash',color='#475569'))
    fig.update_layout(height=265,margin=dict(l=10,r=15,t=10,b=20),
                      xaxis_title='UTC candle dates',showlegend=False)
    st.plotly_chart(fig,use_container_width=True)
    with st.expander('All forecast dates, observed milestones, and expiration states'):
        display=rows[['Stage','Based on','Observed anchor','Original earliest','Original midpoint','Original latest',
                      'Adaptive earliest','Adaptive midpoint','Adaptive latest','Historical pairs','Observed target','Status']].copy()
        st.dataframe(display,hide_index=True,use_container_width=True)
    _render_current_peak_outlook(signals, history, last, fresh)
    _render_peak_research_history(last)
    _render_exit_calendar_context(signals, history, last, fresh)
    errors=leave_one_cycle_out(history)
    with st.expander('Retrospective timing-error audit — fixed vs milestone conditioned'):
        if errors.empty:
            st.info('Not enough independent historical first-event pairs to estimate an error comparison.')
        else:
            st.dataframe(errors,hide_index=True,use_container_width=True)
            summary=errors.groupby('Target milestone')[['Calendar absolute error (days)',
                'Conditional absolute error (days)']].mean().round(1)
            st.markdown('**Mean absolute midpoint date error (days), across held-aside cycles**')
            st.dataframe(summary,use_container_width=True)
            st.caption('The target cycle is excluded from each timing estimate, but the study design '
                       'was developed after inspecting these cycles. This is NOT a genuinely unseen validation.')
        _render_exit_timing_coverage(signals, history)
    st.caption(('Completed candle freshness verified.' if fresh else 'The input candle is stale or not freshness-verified.')+
               ' Timing accuracy can only be measured after an independent target event is observed. '
               'An exit-watch rule trigger is not the hindsight BTC price peak; similarly recovery confirmation '
               'is not necessarily the exact cycle bottom. No Supabase writes, price forecasts or trade signals.')


def _test():
    # Synthetic completed historical cycles, one with delayed recovery and exit.
    rows=[]
    for year,a,r,e in [(2014,20,120,560),(2018,30,180,700),(2022,40,220,820)]:
        rows += [{'Cycle':year,'Stage':s,'Offset':o} for s,o in [('Accumulate',a),('Recovery buy',r),('Exit watch',e)]]
    h=pd.DataFrame(rows)
    w=pd.DataFrame([{'Stage':'Recovery buy','Earliest':BASE+pd.Timedelta(days=120),
                     'Middle':BASE+pd.Timedelta(days=180),'Latest':BASE+pd.Timedelta(days=220)},
                    {'Stage':'Exit watch','Earliest':BASE+pd.Timedelta(days=560),
                     'Middle':BASE+pd.Timedelta(days=700),'Latest':BASE+pd.Timedelta(days=820)}])
    obs={'Accumulate':pd.Timestamp('2026-11-12'),'Recovery buy':None,'Exit watch':None}
    x=adaptive_timing_rows(h,w,obs,pd.Timestamp('2026-12-16'))
    assert pd.notna(x.iloc[0]['Adaptive midpoint'])
    assert pd.isna(x.iloc[1]['Adaptive midpoint'])
    err=leave_one_cycle_out(h)
    assert len(err)==6 and (err['Pairs in training']==2).all()
    # Chronology: adding a new future candle does not move issued ranges.
    y=adaptive_timing_rows(h,w,obs,pd.Timestamp('2026-12-17'))
    assert x[['Adaptive earliest','Adaptive midpoint','Adaptive latest']].equals(
        y[['Adaptive earliest','Adaptive midpoint','Adaptive latest']])
    # Baseline is immutable when conditions change.
    obs2=dict(obs);obs2['Recovery buy']=pd.Timestamp('2027-02-09')
    z=adaptive_timing_rows(h,w,obs2,pd.Timestamp('2027-02-09'))
    assert pd.notna(z.iloc[1]['Adaptive midpoint'])
    assert z.iloc[0]['Original midpoint']==x.iloc[0]['Original midpoint']
    print('Phase 9L Step 4 adaptive timing tests passed')

if __name__=='__main__':
    _test()
