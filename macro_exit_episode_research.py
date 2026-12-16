"""Phase 9K Step 15: early weakness and non-overlapping deterioration episodes.

Read-only research. Point-in-time three-level observations are computed solely
from completed candles at or before each row. Episode segmentation and forward
returns are retrospective diagnostics, never used to generate the observations.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from macro_exit_validation import CYCLE_BOUNDS

LEVEL_NAMES = {0: 'No watch', 1: 'Early trend weakness',
               2: 'Bearish deterioration (Step 14 A)',
               3: 'Confirmed bearish structure (Step 14 B)'}
LEVEL_COLORS = {1: '#eab308', 2: '#f97316', 3: '#dc2626'}


def build_early_episode_levels(stage14: pd.DataFrame) -> pd.DataFrame:
    """Independent early weakness + untouched Step 14 severe stages."""
    needed = {'date','close','step14_stage_a_active','step14_stage_b_active'}
    if not needed.issubset(stage14.columns):
        raise ValueError(f'Step 15 missing fields: {sorted(needed-set(stage14.columns))}')
    x = stage14.sort_values('date').copy().reset_index(drop=True)
    x['date'] = pd.to_datetime(x.date, utc=True).dt.tz_localize(None)
    if x.empty or x.date.duplicated().any() or not x.date.diff().dropna().eq(pd.Timedelta(days=1)).all():
        raise ValueError('Step 15 needs unique contiguous daily candles')
    close = pd.to_numeric(x.close, errors='coerce')
    if not np.isfinite(close).all() or (close <= 0).any():
        raise ValueError('Invalid historical close')
    sma30 = close.rolling(30, min_periods=30).mean()
    sma180 = close.rolling(180, min_periods=180).mean()
    high90 = close.rolling(90, min_periods=90).max()
    ret30 = close.div(close.shift(30)).sub(1)
    dd90 = close.div(high90).sub(1)
    ready = sma180.notna() & sma30.shift(10).notna() & high90.notna() & ret30.notna()
    # No market-top hindsight, no 25%-60% prior-price-damage gate.
    weakness_raw = (ready & (close < sma30) & (sma30 < sma30.shift(10)) &
                    (ret30 <= -.03) & (dd90 <= -.08))
    weakness = weakness_raw & weakness_raw.shift(1, fill_value=False) & weakness_raw.shift(2, fill_value=False)
    a = x.step14_stage_a_active.astype(bool)
    b = x.step14_stage_b_active.astype(bool)
    level = np.select([b, a, weakness], [3, 2, 1], default=0).astype(int)
    x['step15_ready'] = ready.astype(bool)
    x['step15_weakness_raw'] = weakness_raw.astype(bool)
    x['step15_weakness_confirmed'] = weakness.astype(bool)
    x['step15_level'] = level
    x['step15_label'] = [LEVEL_NAMES[i] for i in level]
    x['step15_30d_return_pct'] = 100*ret30
    x['step15_90d_drawdown_pct'] = 100*dd90
    x['step15_vs_sma30_pct'] = 100*(close/sma30-1)
    x['step15_sma30_slope10_pct'] = 100*(sma30/sma30.shift(10)-1)
    return x


def latest_conditions(x: pd.DataFrame) -> pd.DataFrame:
    r = x.iloc[-1]
    return pd.DataFrame([
        ('180 days of completed data available', bool(r.step15_ready)),
        ('Close below SMA30', bool(r.step15_vs_sma30_pct < 0)),
        ('SMA30 declining over 10 days', bool(r.step15_sma30_slope10_pct < 0)),
        ('30-day return <= -3%', bool(r.step15_30d_return_pct <= -3)),
        ('Drawdown from observed 90-day high >=8%', bool(r.step15_90d_drawdown_pct <= -8)),
        ('Early weakness confirmed over 3 completed days', bool(r.step15_weakness_confirmed)),
        ('Unchanged Step 14 Stage A active', bool(r.step14_stage_a_active)),
        ('Unchanged Step 14 Stage B active', bool(r.step14_stage_b_active)),
    ], columns=['Research condition','Met on latest candle'])


def completed_cycle_episodes(x: pd.DataFrame, quiet_days: int = 30):
    """One event per deterioration spell separated by quiet days, not every onset.

    Segmentation is retrospective, with a constant no-warning period required to
    end the previous episode. This changes only historical counting, not signals.
    """
    if quiet_days < 1:
        raise ValueError('quiet_days must be positive')
    records = []
    for cycle, (beg, end) in CYCLE_BOUNDS.items():
        start, stop = pd.Timestamp(beg), pd.Timestamp(end)
        if x.date.iloc[0] > start or x.date.iloc[-1] < stop - pd.Timedelta(days=1):
            continue
        part = x.loc[x.date.ge(start) & x.date.lt(stop)].reset_index(drop=True)
        # Identify active episodes from observed level>0, coalescing intervals
        # with fewer than quiet_days fully quiet daily observations in between.
        hits = np.flatnonzero(part.step15_level.to_numpy() > 0)
        if not len(hits):
            continue
        clusters = [[int(hits[0])]]
        for pos in hits[1:]:
            if int(pos)-clusters[-1][-1]-1 >= quiet_days:
                clusters.append([int(pos)])
            else:
                clusters[-1].append(int(pos))
        for episode_idx, group in enumerate(clusters, 1):
            first, last = group[0], group[-1]
            view = part.iloc[first:last+1]
            begin_close = float(part.close.iloc[first])
            row = {'Cycle': cycle, 'Episode': episode_idx,
                   'First warning date': part.date.iloc[first].date().isoformat(),
                   'First warning level': LEVEL_NAMES[int(part.step15_level.iloc[first])],
                   'Episode last active date': part.date.iloc[last].date().isoformat(),
                   'Active days': len(group),
                   'First-warning observed 90d damage (%)': round(float(part.step15_90d_drawdown_pct.iloc[first]),2),
                   'First-warning observed 365d damage (%)': round(float(part.step14_365d_drawdown_pct.iloc[first]),2),
                   'Highest level reached': int(view.step15_level.max())}
            for level, label in ((1,'Early weakness'),(2,'Stage A'),(3,'Stage B')):
                entries = view.loc[view.step15_level.ge(level)]
                # Level 1 is the earliest *any* warning, not necessarily weakness.
                date = entries.date.iloc[0] if not entries.empty else pd.NaT
                row[f'{label} first date'] = date.date().isoformat() if pd.notna(date) else None
                row[f'{label} damage 365d (%)'] = (round(float(entries.step14_365d_drawdown_pct.iloc[0]),2)
                                                      if not entries.empty else np.nan)
            row['Days first warning → Stage A'] = (pd.Timestamp(row['Stage A first date'])-part.date.iloc[first]).days if row['Stage A first date'] else np.nan
            row['Days first warning → Stage B'] = (pd.Timestamp(row['Stage B first date'])-part.date.iloc[first]).days if row['Stage B first date'] else np.nan
            row['Stage A and B entered same day'] = bool(row['Stage A first date'] and row['Stage A first date'] == row['Stage B first date'])
            for days in (30,90):
                future = part.close.iloc[first+1:first+days+1]
                complete = len(future) == days
                row[f'{days}d complete'] = complete
                row[f'{days}d final return (%)'] = round(100*(float(future.iloc[-1])/begin_close-1),2) if complete else np.nan
                row[f'{days}d max upside (%)'] = round(100*(float(future.max())/begin_close-1),2) if complete else np.nan
                row[f'{days}d max downside (%)'] = round(100*(float(future.min())/begin_close-1),2) if complete else np.nan
            records.append(row)
    detail = pd.DataFrame(records)
    if detail.empty:
        return detail, pd.DataFrame()
    summary = []
    for cycle, grp in detail.groupby('Cycle', sort=True):
        valid = grp[grp['90d complete']]
        delays = grp['Days first warning → Stage A'].dropna()
        summary.append({
            'Cycle': cycle, 'Distinct deterioration episodes': len(grp),
            'Reached Stage A': int(grp['Stage A first date'].notna().sum()),
            'Reached Stage B': int(grp['Stage B first date'].notna().sum()),
            'A/B same-day entries': int(grp['Stage A and B entered same day'].sum()),
            'Median lead to A (days)': round(float(delays.median()),1) if len(delays) else np.nan,
            'Median first-warning 365d damage (%)': round(float(grp['First-warning observed 365d damage (%)'].median()),2),
            'Complete 90d outcomes': len(valid),
            'Median 90d final return (%)': round(float(valid['90d final return (%)'].median()),2) if len(valid) else np.nan,
            'Median 90d max upside (%)': round(float(valid['90d max upside (%)'].median()),2) if len(valid) else np.nan,
            'Median 90d max downside (%)': round(float(valid['90d max downside (%)'].median()),2) if len(valid) else np.nan,
        })
    return detail, pd.DataFrame(summary)


def _self_test():
    from macro_exit_regime import build_regime_context
    from macro_exit_transition import build_transition_audit
    from macro_exit_bear_stages import build_bear_stages
    p = np.r_[np.linspace(100,320,500), np.linspace(320,240,70),
              np.linspace(240,290,50), np.linspace(290,90,250),
              np.linspace(90,150,150)]
    raw = pd.DataFrame({'date':pd.date_range('2018-01-01',periods=len(p)), 'close':p})
    prior = build_bear_stages(build_transition_audit(build_regime_context(raw)))
    x = build_early_episode_levels(prior)
    assert (x.step15_level.eq(3) == prior.step14_stage_b_active).all()
    assert (x.step15_level.ge(2) == prior.step14_stage_a_active).all()
    assert (x.step15_level.ge(1).sum() >= x.step15_level.ge(2).sum())
    assert len(latest_conditions(x)) == 8
    updated = raw.copy()
    updated.loc[len(updated)-1,'close'] = 500
    newer = build_early_episode_levels(build_bear_stages(build_transition_audit(build_regime_context(updated))))
    assert x.step15_level.iloc[:-1].equals(newer.step15_level.iloc[:-1]), 'future information leaked'
    det, smry = completed_cycle_episodes(x)
    assert isinstance(det,pd.DataFrame) and isinstance(smry,pd.DataFrame)
    print('Step 15 self-test passed')

if __name__ == '__main__':
    _self_test()
