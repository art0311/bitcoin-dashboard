"""Phase 9K Step 14: two-stage bearish-structure research (read only).

All classifications use same-day or prior completed daily closes. Future closes
are used solely in retrospective event outcomes; historical cycle boundaries are
used solely for retrospective groupings, not model inputs.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from macro_exit_validation import CYCLE_BOUNDS

STAGE_LABELS = ('No two-stage bearish watch', 'Stage A — Bearish deterioration',
                'Stage B — Confirmed bearish structure')
STAGE_COLORS = {0: '#94a3b8', 1: '#f59e0b', 2: '#dc2626'}


def build_bear_stages(transition: pd.DataFrame) -> pd.DataFrame:
    """Build a staged classification using observed deterioration and crossover.

    A requires a >=25% observed 365d drawdown, <=-10% observed 30d return,
    price >=8% below SMA180, and declining SMA90, confirmed over 2 candles.
    B requires A plus SMA90<SMA180, confirmed over 2 candles. Research-only
    thresholds; chosen as descriptive hypotheses, not fitted peak predictions.
    """
    required = {'date', 'close', 'regime_context', 'step13_transition_state'}
    missing = required - set(transition.columns)
    if missing:
        raise ValueError('Step 14 missing input fields: ' + ', '.join(sorted(missing)))
    x = transition.sort_values('date').copy().reset_index(drop=True)
    x['date'] = pd.to_datetime(x['date'], utc=True).dt.tz_localize(None)
    close = pd.to_numeric(x['close'], errors='coerce')
    if x.empty or x.date.duplicated().any() or not x.date.diff().dropna().eq(pd.Timedelta(days=1)).all():
        raise ValueError('Step 14 needs contiguous unique daily observations')
    if not np.isfinite(close).all() or (close <= 0).any():
        raise ValueError('Step 14 requires valid positive daily closes')
    sma90 = close.rolling(90, min_periods=90).mean()
    sma180 = close.rolling(180, min_periods=180).mean()
    high365 = close.rolling(365, min_periods=365).max()
    ret30 = close / close.shift(30) - 1
    dd365 = close / high365 - 1
    ready = sma90.shift(10).notna() & high365.notna() & ret30.notna()
    raw_a = (ready & (close <= sma180 * .92) &
             (sma90 < sma90.shift(10)) & (ret30 <= -.10) & (dd365 <= -.25))
    raw_b = raw_a & (sma90 < sma180)
    a = raw_a & raw_a.shift(1, fill_value=False)
    b = raw_b & raw_b.shift(1, fill_value=False)
    stage = np.select([b, a], [2, 1], default=0).astype(int)
    x['step14_ready'] = ready.astype(bool)
    x['step14_raw_a'] = raw_a.astype(bool)
    x['step14_raw_b'] = raw_b.astype(bool)
    x['step14_stage'] = stage
    x['step14_label'] = [STAGE_LABELS[n] for n in stage]
    x['step14_stage_a_onset'] = a & ~a.shift(1, fill_value=False)
    x['step14_stage_b_onset'] = b & ~b.shift(1, fill_value=False)
    x['step14_stage_a_active'] = a.astype(bool)
    x['step14_stage_b_active'] = b.astype(bool)
    x['step14_audit_vs_sma180_pct'] = 100 * (close / sma180 - 1)
    x['step14_30d_return_pct'] = 100 * ret30
    x['step14_365d_drawdown_pct'] = 100 * dd365
    return x


def current_stage_audit(x: pd.DataFrame) -> pd.DataFrame:
    r = x.iloc[-1]
    fields = [
        ('Enough completed price history', bool(r.step14_ready)),
        ('Price >=8% below SMA180', bool(r.step14_audit_vs_sma180_pct <= -8)),
        ('SMA90 falling over 10 days', bool(r.audit_sma90_falling_10d)),
        ('30-day return <= -10%', bool(r.step14_30d_return_pct <= -10)),
        ('Drawdown from observed 365d high >=25%', bool(r.step14_365d_drawdown_pct <= -25)),
        ('Stage A raw conditions 2 days in a row', bool(r.step14_stage_a_active)),
        ('SMA90 below SMA180 (additional Stage B rule)', bool(r.audit_sma90_below_sma180)),
        ('Stage B raw conditions 2 days in a row', bool(r.step14_stage_b_active)),
    ]
    return pd.DataFrame(fields, columns=['Requirement', 'Met on latest candle'])


def stage_event_study(x: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Count independent entry events; study subsequent completed 30/90d outcomes.

    An event is evaluated only when its subsequent window falls inside the same
    retrospective completed-cycle boundary. Absence of an eligible window is
    reported, never treated as a zero return.
    """
    observations = []
    episodes = []
    for cycle, (begin, end) in CYCLE_BOUNDS.items():
        start, stop = pd.Timestamp(begin), pd.Timestamp(end)
        if x.date.min() > start or x.date.max() < stop - pd.Timedelta(days=1):
            continue
        part = x.loc[x.date.ge(start) & x.date.lt(stop)].reset_index(drop=True)
        for stage, onset_field in ((1, 'step14_stage_a_onset'), (2, 'step14_stage_b_onset')):
            idx = np.flatnonzero(part[onset_field].to_numpy())
            for i in idx:
                r = part.iloc[i]
                row = {
                    'Cycle': cycle, 'Stage entered': 'Stage A' if stage == 1 else 'Stage B',
                    'Activation date': r.date.date().isoformat(),
                    'Activation close ($)': round(float(r.close), 2),
                    'Observed 365d drawdown at activation (%)': round(float(r.step14_365d_drawdown_pct), 2),
                    'Step 12 regime at activation': str(r.regime_context),
                }
                for horizon in (30, 90):
                    future = part.close.iloc[i+1:i+horizon+1]
                    valid = len(future) == horizon
                    row[f'{horizon}d complete'] = valid
                    row[f'{horizon}d final return (%)'] = round(100*(float(future.iloc[-1])/r.close-1), 2) if valid else np.nan
                    row[f'{horizon}d maximum upside (%)'] = round(100*(float(future.max())/r.close-1), 2) if valid else np.nan
                    row[f'{horizon}d maximum downside (%)'] = round(100*(float(future.min())/r.close-1), 2) if valid else np.nan
                # A short-lived condition: not proof of a false warning.
                following = part.step14_stage.iloc[i+1:i+31]
                row['Stage cleared within 30d (retrospective)'] = bool((following == 0).any()) if len(following) == 30 else None
                observations.append(row)
        # Link each A onset to the first subsequent B onset within 180 days;
        # pairing is descriptive hindsight, never an input to the stage signals.
        b_dates = part.loc[part.step14_stage_b_onset, 'date']
        for first in part.loc[part.step14_stage_a_onset, 'date']:
            candidate = b_dates[(b_dates >= first) & (b_dates <= first + pd.Timedelta(days=180))]
            episodes.append({
                'Cycle': cycle, 'Stage A date': first.date().isoformat(),
                'Stage B reached within 180d': not candidate.empty,
                'Days A → first B': int((candidate.iloc[0]-first).days) if not candidate.empty else np.nan,
            })
    detail = pd.DataFrame(observations)
    pairing = pd.DataFrame(episodes)
    if detail.empty:
        return detail, pd.DataFrame(), pairing
    totals = []
    for stage, group in detail.groupby('Stage entered', sort=False):
        comp90 = group[group['90d complete']]
        totals.append({
            'Stage': stage,
            'Activations': len(group), 'Cycles represented': group.Cycle.nunique(),
            'Complete 90d windows': len(comp90),
            'Median 365d drawdown at activation (%)': round(group['Observed 365d drawdown at activation (%)'].median(), 2),
            'Median 90d final return (%)': round(comp90['90d final return (%)'].median(), 2) if len(comp90) else np.nan,
            'Median 90d max upside (%)': round(comp90['90d maximum upside (%)'].median(), 2) if len(comp90) else np.nan,
            'Median 90d max downside (%)': round(comp90['90d maximum downside (%)'].median(), 2) if len(comp90) else np.nan,
            'Cleared within 30d (complete windows)': sum(bool(v) for v in group['Stage cleared within 30d (retrospective)'] if v is not None),
        })
    return detail, pd.DataFrame(totals), pairing


def _self_test():
    from macro_exit_regime import build_regime_context
    from macro_exit_transition import build_transition_audit
    prices = np.r_[np.linspace(100, 300, 520), np.linspace(300, 75, 280), np.linspace(75, 190, 250)]
    raw = pd.DataFrame({'date': pd.date_range('2018-01-01', periods=len(prices)), 'close': prices})
    step13 = build_transition_audit(build_regime_context(raw))
    x = build_bear_stages(step13)
    assert len(x) == len(step13) and x.regime_context.equals(step13.regime_context)
    assert set(x.step14_stage.unique()).issubset({0, 1, 2})
    assert (x.step14_stage_b_active <= x.step14_stage_a_active).all()
    assert not (x.step14_stage_b_onset & ~x.step14_stage_b_active).any()
    assert len(current_stage_audit(x)) == 8
    changed = raw.copy()
    changed.loc[len(changed)-1, 'close'] = 1_000
    altered = build_bear_stages(build_transition_audit(build_regime_context(changed)))
    assert x.step14_stage.iloc[:-1].equals(altered.step14_stage.iloc[:-1]), 'future-data leakage'
    detail, summary, pair = stage_event_study(x)
    assert isinstance(detail, pd.DataFrame) and isinstance(summary, pd.DataFrame) and isinstance(pair, pd.DataFrame)
    print('Step 14 self-test passed')


if __name__ == '__main__':
    _self_test()
