"""Phase 9K Step 7 — retrospective usefulness and stability of exit watches.

Only complete historical cycles are scored. Signals originate in Step 6 and are
never fitted to future prices. Forward returns, later highs/lows, and hindsight
peaks are evaluation labels, never signal inputs. No orders or database writes.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from macro_exit_validation import CYCLE_BOUNDS
from macro_exit_structure import BASE, PERSIST5

CANDIDATES = (BASE, PERSIST5)
HORIZONS = (30, 90, 180)


def evaluate_warning_outcomes(frame: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Return cycle-level metrics, individual alerts, and cross-cycle summaries.

    Alert counts use existing Step 6 cooldown events. State episodes instead
    track contiguous watch=True periods (including episodes with no new alert).
    A forward window is unavailable if it crosses the completed cycle boundary;
    unavailable results are NaN, never treated as zero.
    """
    required = {'date', 'close'} | {c for name in CANDIDATES for c in (name, name + ' alert')}
    missing = required - set(frame.columns)
    if missing:
        raise ValueError(f'Step 7 missing columns: {sorted(missing)}')
    x = frame.sort_values('date').reset_index(drop=True).copy()
    x['date'] = pd.to_datetime(x.date, utc=True).dt.tz_localize(None)
    if x.empty or x.date.duplicated().any() or not x.date.diff().dropna().eq(pd.Timedelta(days=1)).all():
        raise ValueError('Step 7 requires contiguous, unique daily candles')
    x['close'] = pd.to_numeric(x.close, errors='coerce')
    if (~np.isfinite(x.close)).any() or x.close.le(0).any():
        raise ValueError('Step 7 requires positive finite close prices')
    cycle_rows, alert_rows = [], []
    for cycle, (start_s, end_s) in CYCLE_BOUNDS.items():
        start, end = pd.Timestamp(start_s), pd.Timestamp(end_s)
        if x.date.iloc[0] > start or x.date.iloc[-1] < end - pd.Timedelta(days=1):
            continue
        period = x.loc[(x.date >= start) & (x.date < end)].reset_index(drop=True)
        peak_idx = int(period.close.idxmax())
        peak_date, peak_price = period.date.iloc[peak_idx], float(period.close.iloc[peak_idx])
        for candidate in CANDIDATES:
            active = period[candidate].fillna(False).astype(bool).to_numpy()
            event = period[candidate + ' alert'].fillna(False).astype(bool).to_numpy()
            starts = np.flatnonzero(active & ~np.r_[False, active[:-1]])
            ends = np.flatnonzero(active & ~np.r_[active[1:], False])
            durations = (ends - starts + 1).tolist()
            alert_idxs = np.flatnonzero(event)
            premature = nearby = postpeak = 0
            for i in alert_idxs:
                date = period.date.iloc[i]
                price = float(period.close.iloc[i])
                relative_days = int((date - peak_date).days)
                if relative_days < -180:
                    classification = 'Early (>180d before peak)'
                    premature += 1
                elif relative_days <= 0:
                    classification = 'Within 180d before peak'
                    nearby += 1
                else:
                    classification = 'After peak'
                    postpeak += 1
                row = {
                    'Cycle': cycle, 'Candidate': candidate,
                    'Alert date': date.date(), 'BTC close ($)': round(price, 2),
                    'Timing (hindsight)': classification, 'Days vs hindsight peak': relative_days,
                    'Upside remaining to peak (%) [hindsight]': round(100 * (peak_price / price - 1), 1) if i <= peak_idx else np.nan,
                }
                for lookback in (90, 365):
                    # Include current day, and only dates in available price history.
                    historical = x.loc[x.date.le(date) & x.date.gt(date - pd.Timedelta(days=lookback)), 'close']
                    row[f'Damage from observed {lookback}d high (%)'] = (
                        round(100 * (price / float(historical.max()) - 1), 1) if len(historical) else np.nan
                    )
                for horizon in HORIZONS:
                    last = i + horizon
                    complete = last < len(period)
                    row[f'{horizon}d window complete'] = bool(complete)
                    if complete:
                        future = period.close.iloc[i + 1:last + 1].astype(float)
                        row[f'{horizon}d return (%)'] = round(100 * (float(period.close.iloc[last]) / price - 1), 1)
                        row[f'{horizon}d maximum further upside (%)'] = round(100 * (float(future.max()) / price - 1), 1)
                        row[f'{horizon}d maximum subsequent decline (%)'] = round(100 * (float(future.min()) / price - 1), 1)
                    else:
                        row[f'{horizon}d return (%)'] = np.nan
                        row[f'{horizon}d maximum further upside (%)'] = np.nan
                        row[f'{horizon}d maximum subsequent decline (%)'] = np.nan
                alert_rows.append(row)
            nearby_idx = [i for i in alert_idxs if peak_idx - 180 <= i <= peak_idx]
            cycle_rows.append({
                'Cycle': cycle, 'Candidate': candidate,
                'Hindsight peak': peak_date.date(),
                'Alerts': int(len(alert_idxs)), 'Premature alerts': premature,
                'Nearby alerts': nearby, 'Postpeak alerts': postpeak,
                'First nearby lead (days)': int(peak_idx - nearby_idx[0]) if nearby_idx else np.nan,
                'Closest nearby lead (days)': int(peak_idx - nearby_idx[-1]) if nearby_idx else np.nan,
                'Watch episodes': len(durations), 'Watch days': int(active.sum()),
                'Median episode duration (days)': float(np.median(durations)) if durations else np.nan,
                'Longest episode (days)': max(durations, default=0),
                'Alerts without active watch': int((event & ~active).sum()),
            })
    cycle_table = pd.DataFrame(cycle_rows)
    alerts = pd.DataFrame(alert_rows)
    if cycle_table.empty:
        return cycle_table, alerts, pd.DataFrame()
    combined = []
    for candidate in CANDIDATES:
        c = cycle_table.loc[cycle_table.Candidate.eq(candidate)]
        a = alerts.loc[alerts.Candidate.eq(candidate)] if not alerts.empty else pd.DataFrame()
        nearby = c['Nearby alerts'].gt(0)
        pre = a.loc[a['Days vs hindsight peak'].le(0)] if not a.empty else pd.DataFrame()
        combined.append({
            'Candidate': candidate,
            'Cycles warned (of completed)': f'{int(nearby.sum())}/{len(c)}',
            'Premature alerts': int(c['Premature alerts'].sum()),
            'Nearby alerts': int(c['Nearby alerts'].sum()),
            'Postpeak alerts': int(c['Postpeak alerts'].sum()),
            'Watch episodes': int(c['Watch episodes'].sum()),
            'Median watch duration (days)': round(float(c['Median episode duration (days)'].median()),1) if c['Median episode duration (days)'].notna().any() else np.nan,
            'Median damage at prepeak alert (%)': round(float(pre['Damage from observed 365d high (%)'].median()),1) if not pre.empty else np.nan,
            'Median 90d missed upside (%)': round(float(pre['90d maximum further upside (%)'].median()),1) if not pre.empty and pre['90d maximum further upside (%)'].notna().any() else np.nan,
            'Median closest lead (days)': round(float(c['Closest nearby lead (days)'].median()),1) if c['Closest nearby lead (days)'].notna().any() else np.nan,
            '180d windows available': int(a['180d window complete'].sum()) if not a.empty else 0,
        })
    return cycle_table, alerts, pd.DataFrame(combined)


def self_test():
    dates = pd.date_range('2022-11-08', '2026-11-02', freq='D')
    n = len(dates)
    close = np.linspace(100, 300, n)
    base = np.zeros(n, dtype=bool)
    base[400:405] = True
    base[800:812] = True
    strict = np.zeros(n, dtype=bool)
    strict[804:812] = True
    frame = pd.DataFrame({'date': dates, 'close':close, BASE:base, PERSIST5:strict,
                          BASE+' alert': np.isin(np.arange(n), [400,800]),
                          PERSIST5+' alert': np.isin(np.arange(n), [804])})
    cycle, alerts, cross = evaluate_warning_outcomes(frame)
    assert len(cycle) == 2 and len(alerts) == 3 and len(cross) == 2
    assert cycle.loc[cycle.Candidate.eq(BASE), 'Watch episodes'].iloc[0] == 2
    assert alerts.loc[alerts.Candidate.eq(BASE), '90d window complete'].all()
    assert alerts['180d maximum further upside (%)'].notna().all()
    # Append an incomplete near-end window: avoid silently scoring it as 0.
    frame.loc[n-2:n-1, BASE] = True
    frame.loc[n-2, BASE+' alert'] = True
    _, alerts2, _ = evaluate_warning_outcomes(frame)
    last = alerts2.loc[alerts2['Alert date'].eq(dates[-2].date())].iloc[0]
    assert not last['30d window complete'] and np.isnan(last['30d return (%)'])
    assert not bool(last['180d window complete'])
    # Only subsequently available prices can change hindsight labels, not at-alert damage.
    changed = frame.copy()
    changed.loc[n-1, 'close'] *= 1.5
    future_changed = evaluate_warning_outcomes(changed)[1]
    common = ['Alert date', 'Candidate', 'Damage from observed 365d high (%)']
    pd.testing.assert_frame_equal(alerts2[common], future_changed[common])
    print('PHASE_9K_STEP7_SELF_TEST: PASS')

if __name__ == '__main__':
    self_test()
