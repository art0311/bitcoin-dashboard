"""Phase 9K Step 6 — read-only, causal exit-warning structure research.

Compare trend + maturity with persistence and SMA structure. Thresholds are
research hypotheses, not calibrated sell signals. No live orders or writes.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from macro_exit_validation import CYCLE_BOUNDS

BASE = 'Trend + maturity (Step 5 baseline)'
PERSIST3 = 'Trend + maturity + 3-day persistence'
PERSIST5 = 'Trend + maturity + 5-day persistence'
STRUCTURE = 'Trend + maturity + SMA30 below SMA90'
STRUCTURE3 = 'Trend + maturity + SMA30<SMA90 for 3 days'
STRUCTURE_NAMES = (BASE, PERSIST3, PERSIST5, STRUCTURE, STRUCTURE3)


def build_structure_candidates(comparison: pd.DataFrame, *, cooldown_days: int = 45) -> pd.DataFrame:
    """Append point-in-time states and event flags to the existing comparison frame."""
    required = {'date', 'close', 'Trend deterioration', 'days_since_midterm'}
    missing = required.difference(comparison.columns)
    if missing:
        raise ValueError(f'Step 6 missing columns: {sorted(missing)}')
    if not 1 <= cooldown_days <= 365:
        raise ValueError('cooldown_days must be 1..365')
    x = comparison.sort_values('date').reset_index(drop=True).copy()
    x['date'] = pd.to_datetime(x['date'], utc=True).dt.tz_localize(None)
    if x.empty or x.date.duplicated().any() or not x.date.diff().dropna().eq(pd.Timedelta(days=1)).all():
        raise ValueError('Step 6 requires contiguous, unique completed daily candles')
    close = pd.to_numeric(x.close, errors='coerce')
    if not np.isfinite(close).all() or close.le(0).any():
        raise ValueError('Step 6 requires finite positive BTC closing prices')
    trend = x['Trend deterioration'].fillna(False).astype(bool)
    maturity = pd.to_numeric(x.days_since_midterm, errors='coerce').ge(540)
    raw = trend & maturity
    sma30 = close.rolling(30, min_periods=30).mean()
    sma90 = close.rolling(90, min_periods=90).mean()
    below = (sma30 < sma90).fillna(False)
    # Only past/current observations are used in all lookbacks.
    p3 = raw.rolling(3, min_periods=3).sum().eq(3)
    p5 = raw.rolling(5, min_periods=5).sum().eq(5)
    below3 = below.rolling(3, min_periods=3).sum().eq(3)
    states = {
        BASE: raw,
        PERSIST3: p3,
        PERSIST5: p5,
        STRUCTURE: raw & below,
        STRUCTURE3: raw & below3,
    }
    x['sma30_step6'] = sma30
    x['sma90_step6'] = sma90
    # Drawdown from already-observed closing prices (not a hindsight cycle peak).
    observed_90_high = close.rolling(90, min_periods=1).max()
    observed_365_high = close.rolling(365, min_periods=1).max()
    x['drawdown_from_90d_observed_high_pct'] = (close / observed_90_high - 1) * 100
    x['drawdown_from_365d_observed_high_pct'] = (close / observed_365_high - 1) * 100
    x['trend_watch_run_days'] = raw.groupby((~raw).cumsum()).cumcount().add(1).where(raw, 0)
    for name, active in states.items():
        active = active.fillna(False).astype(bool)
        x[name] = active
        prior = False
        last_alert = None
        alerts = []
        for date, state in zip(x.date, active):
            onset = bool(state and not prior)
            allowed = last_alert is None or (date - last_alert).days >= cooldown_days
            alert = onset and allowed
            alerts.append(alert)
            if alert:
                last_alert = date
            prior = bool(state)
        x[name + ' alert'] = alerts
    return x


def evaluate_structure_candidates(x: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Hindsight evaluation; complete-cycle peaks used only after events are fixed."""
    summaries, episodes = [], []
    for cycle, (start_s, end_s) in CYCLE_BOUNDS.items():
        start, end = pd.Timestamp(start_s), pd.Timestamp(end_s)
        if x.empty or x.date.min() > start or x.date.max() < end - pd.Timedelta(days=1):
            continue
        period = x.loc[x.date.ge(start) & x.date.lt(end)]
        if period.empty:
            continue
        peak = period.loc[period.close.idxmax()]
        peak_date, peak_close = peak.date, float(peak.close)
        for candidate in STRUCTURE_NAMES:
            events = period.loc[period[candidate + ' alert']]
            nearby = events.loc[events.date.ge(peak_date-pd.Timedelta(days=180)) & events.date.le(peak_date)]
            premature = events.loc[events.date.lt(peak_date-pd.Timedelta(days=180))]
            after = events.loc[events.date.gt(peak_date)]
            first = nearby.iloc[0] if len(nearby) else None
            last = nearby.iloc[-1] if len(nearby) else None
            summaries.append({
                'Cycle': cycle, 'Candidate': candidate,
                'Peak (hindsight)': peak_date.date(),
                'Total alerts': len(events), 'Premature (>180d)': len(premature),
                'Within 180d before peak': len(nearby), 'After peak': len(after),
                'First nearby alert': first.date.date() if first is not None else 'None',
                'First lead days': (peak_date-first.date).days if first is not None else None,
                'Closest pre-peak alert': last.date.date() if last is not None else 'None',
                'Closest lead days': (peak_date-last.date).days if last is not None else None,
                'Advance warning found': first is not None,
            })
            for _, event in events.iterrows():
                price = float(event.close)
                record = {
                    'Cycle': cycle, 'Candidate': candidate,
                    'Alert date': event.date.date(),
                    'Days vs peak': int((event.date-peak_date).days),
                    'BTC close ($)': round(price, 2),
                    'Below eventual peak (%) [hindsight]': round(100*(price/peak_close-1), 1),
                    'Drawdown from prior 90d high (%) [known then]': round(float(event.drawdown_from_90d_observed_high_pct), 1),
                    'Drawdown from prior 365d high (%) [known then]': round(float(event.drawdown_from_365d_observed_high_pct), 1),
                    'Trend run (days)': int(event.trend_watch_run_days),
                }
                for days in (30,90,180):
                    future = period.loc[period.date.eq(event.date+pd.Timedelta(days=days)), 'close']
                    record[f'{days}d forward return (%)'] = (
                        round(100*(float(future.iloc[0])/price-1),1) if len(future) else np.nan
                    )
                episodes.append(record)
    summary = pd.DataFrame(summaries)
    event_frame = pd.DataFrame(episodes)
    if summary.empty:
        return summary, event_frame, pd.DataFrame()
    grouped = summary.groupby('Candidate', sort=False).agg(
        **{'Cycles warned': ('Advance warning found','sum'),
           'Premature alerts': ('Premature (>180d)','sum'),
           'Nearby alerts': ('Within 180d before peak','sum'),
           'Post-peak alerts': ('After peak','sum'),
           'Total alerts': ('Total alerts','sum')}
    ).reset_index()
    order = {name:i for i,name in enumerate(STRUCTURE_NAMES)}
    grouped = grouped.sort_values('Candidate', key=lambda s:s.map(order)).reset_index(drop=True)
    return summary, event_frame, grouped


def self_test() -> None:
    dates = pd.date_range('2022-11-08', periods=850, freq='D')
    prices = np.r_[np.linspace(100, 450, 700), np.linspace(449, 240, 150)]
    trend = [False]*550 + [True]*300
    frame = pd.DataFrame({'date':dates, 'close':prices,
                          'Trend deterioration': trend,
                          'days_since_midterm':range(len(dates))})
    full = build_structure_candidates(frame)
    prior = build_structure_candidates(frame.iloc[:-1])
    for key in STRUCTURE_NAMES:
        assert full[key].iloc[:-1].reset_index(drop=True).equals(prior[key])
        assert full[key+' alert'].iloc[:-1].reset_index(drop=True).equals(prior[key+' alert'])
    assert full.loc[full.days_since_midterm.eq(550), BASE].iloc[0]
    assert full.loc[full.days_since_midterm.eq(552), PERSIST3].iloc[0]
    assert not full.loc[full.days_since_midterm.eq(551), PERSIST3].iloc[0]
    assert full.loc[full.days_since_midterm.eq(554), PERSIST5].iloc[0]
    assert not full.loc[full.days_since_midterm.lt(540), list(STRUCTURE_NAMES)].any().any()
    assert evaluate_structure_candidates(full)[0].empty
    print('PHASE_9K_STEP6_SELF_TEST: PASS (causal, persistence, maturity, cooldown)')

if __name__ == '__main__':
    self_test()
