"""Phase 9K Step 5: read-only trend confirmation experiments.

All warning conditions are computed from observed/current and prior completed
candles. Historical peaks are used only AFTER warning creation to score timing.
The confirmation candidates are hypotheses, not validated exit or sell signals.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from macro_exit_validation import CYCLE_BOUNDS

BASE = 'Trend deterioration (Step 4 baseline)'
EITHER = 'Trend + exhaustion OR distribution'
BOTH = 'Trend + exhaustion AND distribution'
MATURE = 'Trend + cycle maturity >=540d'
CONFIRMATION_NAMES = (BASE, EITHER, BOTH, MATURE)


def build_confirmations(comparison: pd.DataFrame, *, cooldown_days: int = 45) -> pd.DataFrame:
    """Return point-in-time candidate states and first-alert episodes.

    A confirmation must remain true for two complete daily candles. A 45-day
    alert cooldown only suppresses repeat notifications, never signal states.
    """
    if not 1 <= cooldown_days <= 365:
        raise ValueError('cooldown_days must be between 1 and 365')
    required = {'date', 'close', 'Trend deterioration',
                'Momentum exhaustion (Step 3)', 'distribution', 'days_since_midterm'}
    missing = required - set(comparison)
    if missing:
        raise ValueError(f'Missing Step 5 columns: {sorted(missing)}')
    x = comparison.sort_values('date').reset_index(drop=True).copy()
    x['date'] = pd.to_datetime(x.date, utc=True).dt.tz_localize(None)
    if x.date.duplicated().any() or not x.date.diff().dropna().eq(pd.Timedelta(days=1)).all():
        raise ValueError('Step 5 needs contiguous unique daily candles')
    trend = x['Trend deterioration'].fillna(False).astype(bool)
    exhaustion = x['Momentum exhaustion (Step 3)'].fillna(False).astype(bool)
    # The distribution filter is deliberately evaluated on its own, rather than
    # requiring Step 4's cycle-aware candidate, which adds other price filters.
    dist = pd.to_numeric(x.distribution, errors='coerce').ge(60).fillna(False)
    mature = pd.to_numeric(x.days_since_midterm, errors='coerce').ge(540).fillna(False)
    # Base preserves the exact Step 4 state; other candidates require two
    # consecutive qualifying candles, to avoid isolated confirmation spikes.
    raw = {
        BASE: trend,
        EITHER: trend & (exhaustion | dist),
        BOTH: trend & exhaustion & dist,
        MATURE: trend & mature,
    }
    for name, signal in raw.items():
        active = signal if name == BASE else signal & signal.shift(1, fill_value=False)
        x[name] = active.astype(bool)
        previous = False
        last_alert = None
        alerts = []
        for day, is_active in zip(x.date, active):
            onset = bool(is_active and not previous)
            can_alert = last_alert is None or (day - last_alert).days >= cooldown_days
            send = onset and can_alert
            alerts.append(send)
            if send:
                last_alert = day
            previous = bool(is_active)
        x[name + ' alert'] = alerts
    return x


def evaluate_confirmations(x: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Retrospective completed-cycle scoring; peaks never enter alert rules."""
    summaries, episodes = [], []
    for cycle, (start_s, end_s) in CYCLE_BOUNDS.items():
        start, end = pd.Timestamp(start_s), pd.Timestamp(end_s)
        if x.empty or x.date.min() > start or x.date.max() < end - pd.Timedelta(days=1):
            continue
        period = x.loc[x.date.ge(start) & x.date.lt(end)]
        if period.empty:
            continue
        peak = period.loc[period.close.idxmax()]
        peak_date = peak.date
        peak_price = float(peak.close)
        for name in CONFIRMATION_NAMES:
            events = period.loc[period[name + ' alert']]
            within = events.loc[events.date.ge(peak_date - pd.Timedelta(days=180)) & events.date.le(peak_date)]
            early = events.loc[events.date.lt(peak_date - pd.Timedelta(days=180))]
            late = events.loc[events.date.gt(peak_date)]
            first = within.iloc[0] if len(within) else None
            last = within.iloc[-1] if len(within) else None
            summaries.append({
                'Cycle': cycle, 'Candidate': name,
                'Peak (hindsight)': peak_date.date(),
                'Total alerts': len(events), 'Premature (>180d)': len(early),
                'Within 180d before peak': len(within), 'After peak': len(late),
                'First advance alert': first.date.date() if first is not None else 'None',
                'Lead days': int((peak_date-first.date).days) if first is not None else None,
                'Closest pre-peak alert': last.date.date() if last is not None else 'None',
                'Closest lead days': int((peak_date-last.date).days) if last is not None else None,
                'Advance warning found': first is not None,
            })
            for _, event in events.iterrows():
                close = float(event.close)
                record = {
                    'Cycle': cycle, 'Candidate': name,
                    'Alert date': event.date.date(),
                    'Days vs peak': int((event.date-peak_date).days),
                    'BTC close ($)': round(close,2),
                    'Below eventual peak (%)': round(100*(close/peak_price-1),1),
                }
                for horizon in (30,90,180):
                    future = period.loc[period.date.eq(event.date+pd.Timedelta(days=horizon)), 'close']
                    record[f'{horizon}d forward return (%)'] = (
                        round(100*(float(future.iloc[0])/close-1),1) if len(future) else np.nan
                    )
                episodes.append(record)
    return pd.DataFrame(summaries), pd.DataFrame(episodes)


def self_test() -> None:
    d = pd.date_range('2022-11-08', periods=700, freq='D')
    n = len(d)
    x = pd.DataFrame({'date':d, 'close': np.linspace(100,350,n),
                      'Trend deterioration': [False]*370 + [True]*330,
                      'Momentum exhaustion (Step 3)': [False]*390 + [True]*310,
                      'distribution': [40]*400 + [70]*300,
                      'days_since_midterm': range(n)})
    result = build_confirmations(x)
    prior = build_confirmations(x.iloc[:-1])
    for name in CONFIRMATION_NAMES:
        assert result.iloc[:-1][name].reset_index(drop=True).equals(prior[name])
        assert result.iloc[:-1][name+' alert'].reset_index(drop=True).equals(prior[name+' alert'])
    assert not result.loc[result.days_since_midterm.lt(540),MATURE].any()
    assert result.loc[result.days_since_midterm.eq(370),BASE].iloc[0]
    assert not result.loc[result.days_since_midterm.eq(390),EITHER].iloc[0]
    assert result.loc[result.days_since_midterm.eq(391),EITHER].iloc[0]
    assert not result.loc[result.days_since_midterm.eq(400),BOTH].iloc[0]
    assert result.loc[result.days_since_midterm.eq(401),BOTH].iloc[0]
    assert sum(result[EITHER+' alert']) == 1
    assert evaluate_confirmations(result)[0].empty  # incomplete 2022 cycle
    print('PHASE_9K_STEP5_SELF_TEST: PASS (no-lookahead, two-candle, maturity, cooldown)')

if __name__ == '__main__':
    self_test()
