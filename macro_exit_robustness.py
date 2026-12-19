"""Phase 9K Step 8 — causal persistence/maturity sensitivity and chronological holdouts.

Read-only research. Candidate thresholds are fixed as a grid before scoring.
Hindsight peaks and forward returns are used exclusively in evaluation.
Three historical cycles are too few to establish statistical generalization.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from macro_exit_validation import CYCLE_BOUNDS

PERSISTENCES = (3, 4, 5, 6, 7)
MATURITIES = (450, 540, 630)
COOLDOWN_DAYS = 45
PREDEFINED = (5, 540)


def _label(persistence: int, maturity: int) -> str:
    return f'{persistence}d persistence / {maturity}d maturity'


def build_robustness_grid(frame: pd.DataFrame) -> pd.DataFrame:
    """Chronological per-candle candidate states; no future or peak-derived inputs."""
    required = {'date', 'close', 'Trend deterioration', 'days_since_midterm'}
    if required - set(frame):
        raise ValueError(f'Step 8 missing columns: {sorted(required - set(frame))}')
    x = frame.sort_values('date').reset_index(drop=True).copy()
    x['date'] = pd.to_datetime(x.date, utc=True).dt.tz_localize(None)
    if x.empty or x.date.duplicated().any() or not x.date.diff().dropna().eq(pd.Timedelta(days=1)).all():
        raise ValueError('Step 8 requires contiguous, unique daily candle dates')
    close = pd.to_numeric(x.close, errors='coerce')
    if not np.isfinite(close).all() or close.le(0).any():
        raise ValueError('Step 8 requires finite positive closes')
    x['close'] = close
    trend = x['Trend deterioration'].fillna(False).astype(bool)
    age = pd.to_numeric(x.days_since_midterm, errors='coerce')
    # Sideways context is observable at the time: preceding 90 daily closes only.
    hi = close.rolling(90, min_periods=90).max()
    lo = close.rolling(90, min_periods=90).min()
    ret = close.div(close.shift(89)).sub(1).abs()
    x['sideways_90d'] = (ret.le(.10) & hi.div(lo).sub(1).le(.20)).fillna(False)
    x['observed_365d_drawdown_pct'] = 100 * (close.div(close.rolling(365, min_periods=1).max()) - 1)
    for maturity in MATURITIES:
        active = trend & age.ge(maturity)
        for persistence in PERSISTENCES:
            name = _label(persistence, maturity)
            state = active.rolling(persistence, min_periods=persistence).sum().eq(persistence).fillna(False)
            x[name] = state
            alerts = []
            prior = False
            last = None
            for day, on in zip(x.date, state):
                warn = bool(on) and not prior and (last is None or (day-last).days >= COOLDOWN_DAYS)
                alerts.append(warn)
                if warn:
                    last = day
                prior = bool(on)
            x[name+' alert'] = alerts
    return x


def score_robustness(x: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Retrospective per-cycle results and aggregate sensitivity table."""
    results = []
    for cycle, (begin, finish) in CYCLE_BOUNDS.items():
        start, end = pd.Timestamp(begin), pd.Timestamp(finish)
        if x.date.iloc[0] > start or x.date.iloc[-1] < end - pd.Timedelta(days=1):
            continue
        c = x.loc[(x.date >= start) & (x.date < end)].reset_index(drop=True)
        peak_i = int(c.close.idxmax())
        peak_date = c.date.iloc[peak_i]
        for maturity in MATURITIES:
            for persistence in PERSISTENCES:
                name = _label(persistence, maturity)
                alerts = c[name+' alert'].fillna(False).astype(bool).to_numpy()
                on = c[name].fillna(False).astype(bool).to_numpy()
                indices = np.flatnonzero(alerts)
                near = [i for i in indices if 0 <= (peak_date-c.date.iloc[i]).days <= 180]
                early = [i for i in indices if (peak_date-c.date.iloc[i]).days > 180]
                late = [i for i in indices if c.date.iloc[i] > peak_date]
                upside90 = []
                for i in indices:
                    if i <= peak_i and i+90 < len(c):
                        upside90.append(100*(float(c.close.iloc[i+1:i+91].max())/float(c.close.iloc[i])-1))
                episodes = int((on & ~np.r_[False, on[:-1]]).sum())
                results.append({
                    'Cycle': cycle, 'Candidate': name, 'Persistence (days)': persistence,
                    'Maturity (days)': maturity,
                    'Advance warning': bool(near), 'Nearby alerts': len(near),
                    'Premature alerts': len(early), 'Postpeak alerts': len(late),
                    'Total alerts': len(indices), 'Watch episodes': episodes,
                    'Closest lead days': int((peak_date-c.date.iloc[near[-1]]).days) if near else np.nan,
                    'Median 90d missed upside (%)': float(np.median(upside90)) if upside90 else np.nan,
                    'Sideways days': int(c.sideways_90d.sum()),
                    'Sideways alerts': int((c[name+' alert'].astype(bool) & c.sideways_90d.astype(bool)).sum()),
                })
    per_cycle = pd.DataFrame(results)
    if per_cycle.empty:
        return per_cycle, pd.DataFrame()
    grouped = per_cycle.groupby(['Candidate', 'Persistence (days)', 'Maturity (days)'], sort=False).agg(
        **{'Cycles warned': ('Advance warning', 'sum'),
           'Premature alerts': ('Premature alerts', 'sum'),
           'Nearby alerts': ('Nearby alerts', 'sum'),
           'Postpeak alerts': ('Postpeak alerts', 'sum'),
           'Watch episodes': ('Watch episodes', 'sum'),
           'Sideways alerts': ('Sideways alerts', 'sum'),
           'Sideways days': ('Sideways days', 'sum'),
           'Median closest lead (days)': ('Closest lead days', 'median'),
           'Median missed upside 90d (%)': ('Median 90d missed upside (%)', 'median')}
    ).reset_index()
    return per_cycle, grouped


def _train_rank(rows: pd.DataFrame) -> pd.DataFrame:
    """Explicit in-sample selection heuristic, never using the held-out cycle."""
    grouped = rows.groupby(['Candidate', 'Persistence (days)', 'Maturity (days)'], sort=False).agg(
        warned=('Advance warning', 'sum'), early=('Premature alerts', 'sum'),
        episodes=('Watch episodes', 'sum'), late=('Postpeak alerts', 'sum'),
    ).reset_index()
    # Maximize cycles warned; then minimize premature alerts, watch episodes,
    # and post-peak alerts. Fixed deterministic tie-break: closest to 5d/540d.
    grouped['distance_to_predefined'] = (grouped['Persistence (days)']-5).abs() + (grouped['Maturity (days)']-540).abs()/90
    return grouped.sort_values(['warned','early','episodes','late','distance_to_predefined',
                                'Persistence (days)','Maturity (days)'],
                               ascending=[False,True,True,True,True,True,True]).reset_index(drop=True)


def chronological_holdouts(per_cycle: pd.DataFrame) -> pd.DataFrame:
    """Train on earlier *completed* cycles, score one later untouched cycle."""
    if per_cycle.empty:
        return pd.DataFrame()
    cycles = sorted(per_cycle.Cycle.unique())
    rows = []
    for k in range(1, len(cycles)):
        train, test = cycles[:k], cycles[k]
        choices = _train_rank(per_cycle.loc[per_cycle.Cycle.isin(train)])
        winner = choices.iloc[0]
        scored = per_cycle.loc[(per_cycle.Cycle == test) & per_cycle.Candidate.eq(winner.Candidate)]
        if len(scored) != 1:
            raise ValueError('Step 8 holdout candidate lookup failed')
        scored = scored.iloc[0]
        rows.append({
            'Training cycles': ', '.join(map(str,train)), 'Held-out cycle': test,
            'Selected on training': winner.Candidate,
            'Training cycles warned': int(winner.warned),
            'Holdout advance warning': bool(scored['Advance warning']),
            'Holdout premature alerts': int(scored['Premature alerts']),
            'Holdout nearby alerts': int(scored['Nearby alerts']),
            'Holdout closest lead (days)': scored['Closest lead days'],
            'Holdout watch episodes': int(scored['Watch episodes']),
        })
    return pd.DataFrame(rows)


def self_test() -> None:
    d = pd.date_range('2014-11-04', periods=4400, freq='D')
    n = len(d)
    x = pd.DataFrame({'date': d, 'close': 100+np.arange(n)*.04 + 10*np.sin(np.arange(n)/30),
                      'Trend deterioration': np.arange(n)%130 < 20,
                      'days_since_midterm': np.arange(n)%1461})
    full = build_robustness_grid(x)
    partial = build_robustness_grid(x.iloc[:-1])
    for m in MATURITIES:
        for p in PERSISTENCES:
            name = _label(p,m)
            assert full[name].iloc[:-1].reset_index(drop=True).equals(partial[name])
            assert full[name+' alert'].iloc[:-1].reset_index(drop=True).equals(partial[name+' alert'])
            assert not full.loc[full.days_since_midterm.lt(m), name].any()
    cyc, agg = score_robustness(full)
    assert len(agg) == 15 and len(cyc) == 45
    holds = chronological_holdouts(cyc)
    assert len(holds) == 2 and holds['Held-out cycle'].tolist() == [2018, 2022]
    # Change a later candle: previously produced signals cannot change.
    y = x.copy()
    y.loc[n-1,'close'] *= 1.2
    z = build_robustness_grid(y)
    assert full[_label(5,540)+' alert'].equals(z[_label(5,540)+' alert'])
    assert full['observed_365d_drawdown_pct'].iloc[:-1].equals(z['observed_365d_drawdown_pct'].iloc[:-1])
    print('PHASE_9K_STEP8_SELF_TEST: PASS (grid, chronology, holdouts, no future input)')

if __name__ == '__main__':
    self_test()
