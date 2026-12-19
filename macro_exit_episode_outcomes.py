"""Phase 9K Step 16 — read-only, retrospective first-warning episode outcomes.

Consumes Step 15 point-in-time observations. Episode boundaries reuse Step 15's
predefined 30-quiet-day grouping. Future prices, hindsight peaks and outcome
labels are NEVER used to form warnings, alter historical data, or select trades.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from macro_exit_validation import CYCLE_BOUNDS
from macro_exit_episode_research import completed_cycle_episodes

HORIZON_DAYS = (30, 90, 180)


def evaluate_first_warning_paths(watch: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Return episode-level path outcomes and per-cycle summary.

    Recovery: touches/exceeds the *observed* 90-day closing high established
    on/before warning day within 180 completed days after warning.
    Sustained deterioration (proxy): next 180-day window dips at least 20% below
    first-warning close AND day-180 close remains at least 10% below it.
    Other complete windows are labelled Mixed / neither; incomplete ones
    Unresolved — incomplete follow-up. All are retrospective diagnostics.
    """
    required = {'date', 'close', 'step15_level'}
    missing = required - set(watch.columns)
    if missing:
        raise ValueError(f'Step 16 missing inputs: {sorted(missing)}')
    x = watch.sort_values('date').copy().reset_index(drop=True)
    x['date'] = pd.to_datetime(x.date, utc=True).dt.tz_localize(None)
    if x.empty or x.date.duplicated().any() or not x.date.diff().dropna().eq(pd.Timedelta(days=1)).all():
        raise ValueError('Step 16 requires unique contiguous daily candles')
    values = pd.to_numeric(x.close, errors='coerce')
    if not np.isfinite(values).all() or (values <= 0).any():
        raise ValueError('Step 16 requires positive finite daily close prices')
    x['observed_prior_90d_close_high'] = values.rolling(90, min_periods=90).max()
    episodes, _ = completed_cycle_episodes(x)
    if episodes.empty:
        return pd.DataFrame(), pd.DataFrame()
    outputs = []
    for _, event in episodes.iterrows():
        cycle = int(event['Cycle'])
        begin, end = CYCLE_BOUNDS[cycle]
        segment = x.loc[x.date.ge(pd.Timestamp(begin)) & x.date.lt(pd.Timestamp(end))].reset_index(drop=True)
        event_date = pd.Timestamp(event['First warning date'])
        matching = segment.index[segment.date.eq(event_date)]
        if len(matching) != 1:
            raise ValueError('First-warning date is missing from completed cycle')
        idx = int(matching[0])
        start_price = float(segment.close.iloc[idx])
        prior_high = float(segment.observed_prior_90d_close_high.iloc[idx])
        later = segment.iloc[idx + 1:idx + 181].copy()
        complete180 = len(later) == 180
        row = {
            'Cycle': cycle,
            'Episode': int(event['Episode']),
            'First warning date': event_date.date().isoformat(),
            'First warning level': event['First warning level'],
            'BTC close at warning ($)': round(start_price, 2),
            'Observed 90d closing high ($)': round(prior_high, 2) if np.isfinite(prior_high) else np.nan,
            'Observed 90d price damage (%)': round(100 * (start_price / prior_high - 1), 2) if np.isfinite(prior_high) else np.nan,
            'Observed 365d price damage (%)': event['First-warning observed 365d damage (%)'],
            'Highest level eventually reached (hindsight)': int(event['Highest level reached']),
        }
        cycle_peak_row = segment.loc[segment.close.idxmax()]
        peak_date = cycle_peak_row.date
        row['Days before hindsight cycle peak'] = int((peak_date - event_date).days) if event_date <= peak_date else np.nan
        row['Within 180d before hindsight peak'] = bool(peak_date >= event_date and (peak_date-event_date).days <= 180)
        for n in HORIZON_DAYS:
            window = later.iloc[:n]
            complete = len(window) == n
            row[f'{n}d follow-up complete'] = bool(complete)
            row[f'{n}d final return (%)'] = round(100*(float(window.close.iloc[-1])/start_price - 1), 2) if complete else np.nan
            row[f'{n}d maximum upside (%)'] = round(100*(float(window.close.max())/start_price - 1), 2) if complete else np.nan
            row[f'{n}d maximum downside (%)'] = round(100*(float(window.close.min())/start_price - 1), 2) if complete else np.nan
        if complete180 and np.isfinite(prior_high):
            recovery = later.loc[later.close.ge(prior_high)]
            row['Recovered observed 90d high within 180d'] = not recovery.empty
            row['Days to 90d-high recovery'] = int((recovery.date.iloc[0]-event_date).days) if not recovery.empty else np.nan
            sustained = bool(float(later.close.min()) <= .80*start_price and float(later.close.iloc[-1]) <= .90*start_price)
            row['Sustained deterioration proxy'] = sustained
            # Recovery is prioritized to avoid classifying a recovered dip as sustained-only.
            row['180d episode outcome'] = ('Recovered prior 90d high' if not recovery.empty else
                                          'Sustained deterioration' if sustained else
                                          'Mixed / neither')
        else:
            row['Recovered observed 90d high within 180d'] = pd.NA
            row['Days to 90d-high recovery'] = np.nan
            row['Sustained deterioration proxy'] = pd.NA
            row['180d episode outcome'] = 'Unresolved — incomplete follow-up'
        outputs.append(row)
    detail = pd.DataFrame(outputs)
    summary = []
    for cycle, group in detail.groupby('Cycle', sort=True):
        complete = group.loc[group['180d follow-up complete']]
        summary.append({
            'Cycle': cycle,
            'Distinct episodes': len(group),
            'Complete 180d outcomes': len(complete),
            'Recovered prior 90d high': int(complete['180d episode outcome'].eq('Recovered prior 90d high').sum()),
            'Sustained deterioration': int(complete['180d episode outcome'].eq('Sustained deterioration').sum()),
            'Mixed / neither': int(complete['180d episode outcome'].eq('Mixed / neither').sum()),
            'Within 180d before cycle peak (hindsight)': int(group['Within 180d before hindsight peak'].sum()),
            'Median first warning 365d damage (%)': round(float(group['Observed 365d price damage (%)'].median()), 2),
            'Median 180d maximum upside (%)': round(float(complete['180d maximum upside (%)'].median()), 2) if len(complete) else np.nan,
            'Median 180d maximum downside (%)': round(float(complete['180d maximum downside (%)'].median()), 2) if len(complete) else np.nan,
        })
    return detail, pd.DataFrame(summary)


def episode_paths(watch: pd.DataFrame, detail: pd.DataFrame, cycle: int) -> pd.DataFrame:
    """Indexed realized price trajectories for charting, not forward inputs."""
    bounds = CYCLE_BOUNDS[int(cycle)]
    x = watch.copy()
    x['date'] = pd.to_datetime(x.date, utc=True).dt.tz_localize(None)
    cycle_close = x.loc[x.date.ge(pd.Timestamp(bounds[0])) & x.date.lt(pd.Timestamp(bounds[1])), ['date','close']]
    records = []
    for _, episode in detail.loc[detail.Cycle.eq(cycle)].iterrows():
        anchor = pd.Timestamp(episode['First warning date'])
        selected = cycle_close.loc[cycle_close.date.ge(anchor) & cycle_close.date.le(anchor + pd.Timedelta(days=180))].copy()
        if selected.empty:
            continue
        base = float(selected.close.iloc[0])
        for _, candle in selected.iterrows():
            records.append({'Episode': int(episode['Episode']),
                            'Day': int((candle.date-anchor).days),
                            'Return from warning (%)': 100*(float(candle.close)/base - 1),
                            'Outcome': episode['180d episode outcome']})
    return pd.DataFrame(records)


def _self_test():
    from macro_exit_regime import build_regime_context
    from macro_exit_transition import build_transition_audit
    from macro_exit_bear_stages import build_bear_stages
    from macro_exit_episode_research import build_early_episode_levels
    # Enough complete observations to exercise at least one completed historical cycle.
    rng = np.random.default_rng(10)
    n = 3200
    closes = 100*np.exp(np.cumsum(rng.normal(.0005, .023, n)))
    raw = pd.DataFrame({'date': pd.date_range('2014-01-01', periods=n), 'close': closes})
    def build(inp):
        return build_early_episode_levels(build_bear_stages(build_transition_audit(build_regime_context(inp))))
    original = build(raw)
    det, smry = evaluate_first_warning_paths(original)
    assert isinstance(det, pd.DataFrame) and isinstance(smry, pd.DataFrame)
    if not det.empty:
        assert det['Episode'].gt(0).all()
        assert det['180d episode outcome'].isin(['Recovered prior 90d high', 'Sustained deterioration', 'Mixed / neither', 'Unresolved — incomplete follow-up']).all()
        assert (smry['Complete 180d outcomes'] <= smry['Distinct episodes']).all()
        chart = episode_paths(original, det, int(det.Cycle.iloc[0]))
        assert isinstance(chart,pd.DataFrame)
    altered = raw.copy()
    altered.loc[n-1,'close'] *= 3
    revised = build(altered)
    assert original.step15_level.iloc[:-1].equals(revised.step15_level.iloc[:-1])
    print('Step 16 self-test passed')


if __name__ == '__main__':
    _self_test()
