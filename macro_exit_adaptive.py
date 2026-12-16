"""Phase 9K Step 9: fixed, causal, tiered exit-watch experiment.

This is research only: it does not issue trading decisions or perform database writes.
All tier assignments use historical/current completed candles exclusively.
The later historical peak is used only in retrospective scoring.

IMPORTANT: These thresholds were developed after inspecting completed historical
cycles, including 2025. Chronological replay is NOT independent validation.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from macro_exit_validation import CYCLE_BOUNDS
from macro_exit_robustness import build_robustness_grid

TIERS = ('Early caution', 'Persistent deterioration', 'Elevated exit watch')
# The three rules have been fixed BEFORE running the Step 9 comparison.
# Each candidate comes from Step 8's fully point-in-time grid, with no peak inputs.
RULES = {
    'Early caution': '3d persistence / 450d maturity',
    'Persistent deterioration': '5d persistence / 540d maturity',
    'Elevated exit watch': '6d persistence / 630d maturity',
}
TIER_COLORS = {'Early caution': '#eab308',
               'Persistent deterioration': '#f97316',
               'Elevated exit watch': '#dc2626'}
COOLDOWN_DAYS = 45


def build_adaptive_watches(grid: pd.DataFrame, *, cooldown_days: int = COOLDOWN_DAYS) -> pd.DataFrame:
    """Create nested severity tiers and first-entry notifications from Step 8 features.

    The severity state changes immediately on the current candle. Notification
    cooldown suppresses repeat messages, NOT state, escalation, or history.
    A stronger tier can generate its first alert despite an earlier lower-tier
    notification; each tier's cooldown is tracked independently.
    """
    if not 1 <= cooldown_days <= 365:
        raise ValueError('cooldown_days must be between 1 and 365')
    required = {'date', 'close', 'sideways_90d',
                'observed_365d_drawdown_pct', *RULES.values()}
    absent = required - set(grid.columns)
    if absent:
        raise ValueError('Step 9 missing Step 8 fields: ' + str(sorted(absent)))
    x = grid.sort_values('date').reset_index(drop=True).copy()
    x['date'] = pd.to_datetime(x.date, utc=True).dt.tz_localize(None)
    if x.empty or x.date.duplicated().any() or not x.date.diff().dropna().eq(pd.Timedelta(days=1)).all():
        raise ValueError('Step 9 requires unique contiguous daily candles')
    masks = {tier: x[col].fillna(False).astype(bool) for tier, col in RULES.items()}
    # Nested masks are essential: a "high" warning cannot occur without a
    # contemporaneous caution/persistent warning.
    if (masks[TIERS[2]] & ~masks[TIERS[1]]).any() or (masks[TIERS[1]] & ~masks[TIERS[0]]).any():
        raise ValueError('Step 9 risk levels must be nested; check Step 8 input')
    codes = np.zeros(len(x), dtype=int)
    for i, tier in enumerate(TIERS, 1):
        codes[masks[tier].to_numpy()] = i
    x['step9_severity'] = codes
    labels = ('No watch', *TIERS)
    x['step9_state'] = [labels[i] for i in codes]
    prev = np.r_[0, codes[:-1]]
    x['step9_changed'] = codes != prev
    x['step9_escalated'] = codes > prev
    x['step9_deescalated'] = codes < prev
    for i, tier in enumerate(TIERS, 1):
        on = codes >= i
        onset = on & ~np.r_[False, on[:-1]]
        x[tier+' entry'] = onset
        latest = None
        alerts = []
        for dt, entry in zip(x.date, onset):
            send = bool(entry) and (latest is None or (dt - latest).days >= cooldown_days)
            alerts.append(send)
            if send:
                latest = dt
        x[tier+' alert'] = alerts
    return x


def evaluate_adaptive_watches(x: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Score fixed tiers against completed cycles, without training/selection.

    Peaks and forward outcomes are strictly ex-post labels and are never
    returned into the algorithm constructing risk states.
    """
    per_cycle, events = [], []
    for cycle, (start_s, end_s) in CYCLE_BOUNDS.items():
        start, end = pd.Timestamp(start_s), pd.Timestamp(end_s)
        if x.empty or x.date.min() > start or x.date.max() < end - pd.Timedelta(days=1):
            continue
        section = x.loc[x.date.ge(start) & x.date.lt(end)].reset_index(drop=True)
        if section.empty:
            continue
        peak_i = int(section.close.idxmax())
        peak_dt = section.date.iloc[peak_i]
        for tier in TIERS:
            ev = section.loc[section[tier+' alert']]
            near = ev.loc[ev.date.between(peak_dt-pd.Timedelta(days=180),peak_dt)]
            early = ev.loc[ev.date.lt(peak_dt-pd.Timedelta(days=180))]
            late = ev.loc[ev.date.gt(peak_dt)]
            closest = near.iloc[-1] if len(near) else None
            per_cycle.append({
                'Cycle': cycle, 'Tier': tier,
                'Advance warning': bool(len(near)),
                'Nearby alerts': len(near), 'Premature alerts': len(early),
                'Postpeak alerts': len(late), 'Total alerts': len(ev),
                'Sideways alerts': int(ev.sideways_90d.sum()),
                'Closest lead (days)': int((peak_dt-closest.date).days) if closest is not None else np.nan,
                'First nearby date': near.date.iloc[0].date().isoformat() if len(near) else 'None',
            })
            for _, r in ev.iterrows():
                dt = r.date
                i = int(section.index[section.date.eq(dt)][0])
                record = {
                    'Cycle': cycle, 'Tier': tier, 'Alert date': dt.date().isoformat(),
                    'Relative to peak (days)': int((dt-peak_dt).days),
                    'Observed 365d drawdown (%)': round(float(r.observed_365d_drawdown_pct), 1),
                    'Sideways 90d': bool(r.sideways_90d),
                }
                for days in (30, 90, 180):
                    later = section.close.iloc[i+1:i+days+1]
                    if len(later) < days:
                        record[f'{days}d max upside (%)'] = np.nan
                        record[f'{days}d max downside (%)'] = np.nan
                    else:
                        price = float(r.close)
                        record[f'{days}d max upside (%)'] = round(100*(float(later.max())/price-1), 1)
                        record[f'{days}d max downside (%)'] = round(100*(float(later.min())/price-1), 1)
                events.append(record)
    cyc = pd.DataFrame(per_cycle)
    if cyc.empty:
        return cyc, pd.DataFrame(), pd.DataFrame()
    agg = cyc.groupby('Tier', sort=False).agg(
        **{'Cycles warned': ('Advance warning', 'sum'),
           'Premature alerts': ('Premature alerts', 'sum'),
           'Nearby alerts': ('Nearby alerts', 'sum'),
           'Postpeak alerts': ('Postpeak alerts', 'sum'),
           'Total alerts': ('Total alerts', 'sum'),
           'Sideways alerts': ('Sideways alerts', 'sum'),
           'Median closest lead (days)': ('Closest lead (days)', 'median')}
    ).reset_index()
    return cyc, agg, pd.DataFrame(events)


def self_test():
    dates = pd.date_range('2014-11-04', periods=4400, freq='D')
    n = len(dates)
    frame = pd.DataFrame({'date': dates, 'close': 200+np.arange(n)*.05 + 8*np.sin(np.arange(n)/30),
                          'Trend deterioration': (np.arange(n)%190 < 26),
                          'days_since_midterm': np.arange(n)%1461})
    grid = build_robustness_grid(frame)
    full = build_adaptive_watches(grid)
    shortened = build_adaptive_watches(build_robustness_grid(frame.iloc[:-1]))
    for field in ('step9_state', 'step9_severity', 'step9_escalated', 'step9_deescalated',
                  *(t+' alert' for t in TIERS)):
        assert full[field].iloc[:-1].reset_index(drop=True).equals(shortened[field]), field
    assert (full['step9_severity'].between(0,3)).all()
    assert not (full.loc[full.days_since_midterm.lt(450),'step9_severity'] > 0).any()
    assert (full.loc[full.days_since_midterm.lt(540),'step9_severity'] < 2).all()
    assert (full.loc[full.days_since_midterm.lt(630),'step9_severity'] < 3).all()
    for tier in TIERS:
        assert not (full[tier+' alert'] & ~full[tier+' entry']).any()
    cyc, agg, events = evaluate_adaptive_watches(full)
    assert len(cyc) == 9 and len(agg) == 3
    # A later-close modification cannot alter earlier warnings.
    amended = frame.copy()
    amended.loc[n-1,'close'] *= 2
    check = build_adaptive_watches(build_robustness_grid(amended))
    assert full['step9_state'].iloc[:-1].equals(check['step9_state'].iloc[:-1])
    print('PHASE_9K_STEP9_SELF_TEST: PASS (nested tiers, no-lookahead, chronology, holdouts)')


if __name__ == '__main__':
    self_test()
