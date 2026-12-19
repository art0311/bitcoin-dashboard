"""Phase 9L Step 4: read-only, milestone-conditioned macro timing research.

Uses first confirmed events of COMPLETED midterm cycles, and only observed
milestones of the active cycle. Does NOT revise saved historical analog forecasts.
Historical leave-one-cycle-out timing errors are retrospective diagnostics,
not out-of-sample validation of the user-researched strategy.
"""
from __future__ import annotations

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
