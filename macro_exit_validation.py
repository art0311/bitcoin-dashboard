"""Phase 9K Step 2: retrospective evaluation of the fixed Step 1 exit-risk classifier.

Read-only. The exit-risk engine generates point-in-time signals; this module
uses future prices ONLY to score those past signals with hindsight. A cycle's
hindsight peak is not a live forecast or a confirmed sell date.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

# Fixed comparison windows, established independently of signals.
CYCLE_BOUNDS = {
    2014: ('2014-11-04', '2018-11-06'),
    2018: ('2018-11-06', '2022-11-08'),
    2022: ('2022-11-08', '2026-11-03'),
}
EVENT_STATES = ('Elevated exit watch', 'High exit risk')


def evaluate_exit_history(risk: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Return completed-cycle summaries and first day of each elevated-risk episode.

    Warnings are produced by the upstream point-in-time classifier. Peaks and
    forward outcomes are scored only after the full historical cycle is present.
    """
    required = {'date', 'close', 'exit_risk_state', 'state_change',
                'days_since_midterm', 'independent_warnings'}
    missing = required - set(risk.columns)
    if missing:
        raise ValueError(f'Missing historical validation fields: {sorted(missing)}')
    x = risk.copy().sort_values('date').reset_index(drop=True)
    x['date'] = pd.to_datetime(x['date'], utc=True).dt.tz_localize(None)
    if x['date'].duplicated().any():
        raise ValueError('Duplicate daily observations')
    summaries, episodes = [], []
    for cycle, (start_s, end_s) in CYCLE_BOUNDS.items():
        start, end = pd.Timestamp(start_s), pd.Timestamp(end_s)
        # Only assess a complete cycle; last candle is the day BEFORE next midterm.
        if x.empty or x['date'].min() > start or x['date'].max() < end - pd.Timedelta(days=1):
            continue
        c = x.loc[x['date'].between(start, end, inclusive='left')].copy()
        if c.empty or c['close'].isna().any():
            continue
        peak_row = c.loc[c['close'].idxmax()]
        peak_date, peak_price = peak_row['date'], float(peak_row['close'])
        # A risk episode begins on transition into elevated/high, or an upgrade
        # from elevated to high. This measures alert transitions, not every day.
        event = c.loc[c['exit_risk_state'].isin(EVENT_STATES) & c['state_change']].copy()
        pre = event.loc[event['date'].le(peak_date)]
        within = pre.loc[pre['date'].ge(peak_date - pd.Timedelta(days=180))]
        first_near = within.iloc[0] if not within.empty else None
        mature_pre = event.loc[event['date'].lt(peak_date - pd.Timedelta(days=180))]
        after = event.loc[event['date'].gt(peak_date)]
        summaries.append({
            'Cycle': cycle,
            'Hindsight peak': peak_date.date(),
            'Peak close ($)': round(peak_price, 2),
            'Elevated/high alerts': len(event),
            'Early alerts (>180d before peak)': len(mature_pre),
            'Pre-peak alerts (last 180d)': len(within),
            'Post-peak alerts': len(after),
            'First nearby warning': first_near['date'].date() if first_near is not None else 'None',
            'Lead time (days)': int((peak_date - first_near['date']).days) if first_near is not None else None,
            'Last-180d warning found': first_near is not None,
        })
        for _, e in event.iterrows():
            date = e['date']
            days = int((date - peak_date).days)
            # Retrospective forward returns, never a feature in classification.
            outcomes = {}
            for horizon in (30, 90, 180):
                target = date + pd.Timedelta(days=horizon)
                later = c.loc[c['date'].eq(target), 'close']
                outcomes[f'{horizon}d subsequent return (%)'] = (
                    round(100 * (float(later.iloc[0]) / float(e['close']) - 1), 1)
                    if len(later) else np.nan
                )
            episodes.append({
                'Cycle': cycle,
                'Warning date': date.date(),
                'State': e['exit_risk_state'],
                'BTC close ($)': round(float(e['close']), 2),
                'Days relative to peak': days,
                'Timing': ('Early (>180d prior)' if days < -180 else
                           'Within 180d before peak' if days <= 0 else 'After peak'),
                'Warnings active': int(e['independent_warnings']),
                **outcomes,
            })
    return pd.DataFrame(summaries), pd.DataFrame(episodes)


def self_test():
    # A known peak and one early + one nearby + one late event.
    d = pd.date_range('2022-11-08', '2026-11-02', freq='D')
    peak_at = pd.Timestamp('2025-10-06')
    prices = 100 + 100 * np.exp(-((d - peak_at).days / 170) ** 2)
    x = pd.DataFrame({'date': d, 'close': prices,
                      'exit_risk_state': 'No confirmed exit-risk warning',
                      'state_change': False, 'days_since_midterm': (d - d[0]).days,
                      'independent_warnings': 0})
    for day in ('2024-06-01', '2025-09-01', '2025-12-01'):
        row = x.date.eq(pd.Timestamp(day))
        x.loc[row, ['exit_risk_state', 'state_change', 'independent_warnings']] = [
            'Elevated exit watch', True, 2]
    s, e = evaluate_exit_history(x)
    assert len(s) == 1 and len(e) == 3
    assert s.iloc[0]['Early alerts (>180d before peak)'] == 1
    assert s.iloc[0]['Lead time (days)'] == 35
    assert s.iloc[0]['Post-peak alerts'] == 1
    assert not evaluate_exit_history(x.iloc[:-1])[0].shape[0]
    print('PHASE_9K_STEP2_SELF_TEST: PASS')


if __name__ == '__main__':
    self_test()
