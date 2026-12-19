"""Phase 9K Step 3: experimental, causal pre-breakdown BTC top-watch research.

This is a separate candidate model. It never changes the Step 1 classifier,
production signals, snapshots, or orders. Each output uses only its own and
preceding completed daily candles. Thresholds are hypotheses, not optimized.
"""
from __future__ import annotations

import numpy as np
import pandas as pd


def build_early_top_watch(risk: pd.DataFrame) -> pd.DataFrame:
    """Compute a pre-breakdown watch from the already chronologically scored risk frame."""
    required = {'date', 'close', 'weekly_rsi14', 'distribution', 'days_since_midterm'}
    missing = required - set(risk.columns)
    if missing:
        raise ValueError(f'Missing early-top input columns: {sorted(missing)}')
    x = risk[list(required)].copy().sort_values('date').reset_index(drop=True)
    x['date'] = pd.to_datetime(x['date'], utc=True).dt.tz_localize(None)
    if x.empty or x['date'].duplicated().any():
        raise ValueError('Early top research requires unique daily candles')
    if not x['date'].diff().dropna().eq(pd.Timedelta(days=1)).all():
        raise ValueError('Early top research requires contiguous daily candles')
    close = pd.to_numeric(x['close'], errors='coerce')
    rsi = pd.to_numeric(x['weekly_rsi14'], errors='coerce')
    distribution = pd.to_numeric(x['distribution'], errors='coerce')
    if not np.isfinite(close).all() or (close <= 0).any():
        raise ValueError('Invalid BTC close in early-top research')

    # Avoid treating a deep bear-market collapse as an advance TOP warning.
    high90 = close.rolling(90, min_periods=90).max()
    x['pct_from_high90'] = 100 * (close / high90 - 1)
    x['near_high'] = x['pct_from_high90'].ge(-15).fillna(False)

    # Previous RSI peak excludes today; weekly RSI comes from the existing
    # historical daily dataset, and must be assembled causally upstream.
    previous_rsi_peak = rsi.shift(1).rolling(120, min_periods=120).max()
    x['rsi_fade_points'] = previous_rsi_peak - rsi
    x['momentum_exhaustion'] = (
        previous_rsi_peak.ge(70) & x['rsi_fade_points'].ge(10)
        & rsi.ge(50) & x['near_high']
    ).fillna(False)

    # Compare adjacent, completed 30-day returns. This is a deceleration
    # flag, not a forecast; prior performance must be strong first.
    recent30 = close / close.shift(30) - 1
    prior30 = close.shift(30) / close.shift(60) - 1
    x['trend_deceleration'] = (
        prior30.ge(.20) & recent30.le(prior30 * .5)
        & x['near_high']
    ).fillna(False)
    x['distribution_pressure'] = distribution.ge(60).fillna(False)
    x['cycle_eligible'] = x['days_since_midterm'].ge(360).fillna(False)

    # Momentum exhaustion is compulsory: high distribution or deceleration
    # alone should never turn into an early topping alert.
    supporting = x[['trend_deceleration', 'distribution_pressure']].sum(axis=1)
    preliminary = x['cycle_eligible'] & x['momentum_exhaustion'] & supporting.ge(1)
    stronger = preliminary & supporting.eq(2)
    # Two-day persistence; no retroactive marking of the first day.
    x['early_top_watch'] = preliminary & preliminary.shift(1, fill_value=False)
    x['strong_early_top_watch'] = stronger & stronger.shift(1, fill_value=False)
    x['early_top_state'] = np.select(
        [x['strong_early_top_watch'], x['early_top_watch']],
        ['Strong early top watch', 'Early top watch'],
        default='No early top watch',
    )
    x['early_top_transition'] = (
        x['early_top_state'].ne('No early top watch')
        & x['early_top_state'].shift(1).eq('No early top watch')
    )
    x['early_warning_count'] = (
        x['momentum_exhaustion'].astype(int) + supporting.astype(int)
    )
    return x


def evaluate_early_top_watch(early: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Retrospective, completed-cycle-only evaluation. Never used to issue signals."""
    from macro_exit_validation import CYCLE_BOUNDS

    x = early.copy()
    x['date'] = pd.to_datetime(x['date'], utc=True).dt.tz_localize(None)
    x = x.sort_values('date')
    summaries, episodes = [], []
    for cycle, (begin, finish) in CYCLE_BOUNDS.items():
        start, end = pd.Timestamp(begin), pd.Timestamp(finish)
        if x.empty or x.date.min() > start or x.date.max() < end - pd.Timedelta(days=1):
            continue
        c = x.loc[(x.date >= start) & (x.date < end)]
        if c.empty:
            continue
        peak = c.loc[c.close.idxmax()]
        peak_date = peak.date
        hits = c.loc[c.early_top_transition]
        nearby = hits.loc[(hits.date >= peak_date - pd.Timedelta(days=180)) & (hits.date <= peak_date)]
        early_hits = hits.loc[hits.date < peak_date - pd.Timedelta(days=180)]
        late = hits.loc[hits.date > peak_date]
        first = nearby.iloc[0] if len(nearby) else None
        summaries.append({
            'Cycle': cycle, 'Hindsight peak': peak_date.date(),
            'Alerts': len(hits), 'Premature (>180d)': len(early_hits),
            'Within 180d before peak': len(nearby), 'After peak': len(late),
            'First nearby alert': first.date.date() if first is not None else 'None',
            'Lead days': int((peak_date - first.date).days) if first is not None else None,
            'Advance watch found': first is not None,
        })
        for _, e in hits.iterrows():
            outcome = {'Cycle': cycle, 'Alert date': e.date.date(),
                       'State': e.early_top_state, 'Days vs peak': int((e.date - peak_date).days),
                       'Close ($)': float(e.close)}
            for window in (30, 90, 180):
                later = c.loc[c.date.eq(e.date + pd.Timedelta(days=window)), 'close']
                outcome[f'{window}d return (%)'] = (
                    round(100 * (float(later.iloc[0]) / float(e.close) - 1), 1)
                    if len(later) else np.nan
                )
            episodes.append(outcome)
    return pd.DataFrame(summaries), pd.DataFrame(episodes)


def self_test() -> None:
    n = 900
    dates = pd.date_range('2022-11-08', periods=n)
    close = np.linspace(100, 400, n)
    rsi = np.full(n, 74.)
    rsi[650:] = 58.
    data = pd.DataFrame({'date': dates, 'close': close, 'weekly_rsi14': rsi,
                         'distribution': np.full(n, 65.),
                         'days_since_midterm': np.arange(n)})
    out = build_early_top_watch(data)
    assert not out.loc[out.days_since_midterm.lt(360), 'early_top_watch'].any()
    assert out.early_top_watch.any()
    assert out.early_top_transition.sum() == 1
    assert not out.loc[out.index < 651, 'early_top_watch'].any()
    old = build_early_top_watch(data.iloc[:-1])
    assert old[['early_top_state', 'early_warning_count']].equals(
        out.iloc[:-1][['early_top_state', 'early_warning_count']].reset_index(drop=True))
    print('PHASE_9K_STEP3_SELF_TEST: PASS')


if __name__ == '__main__':
    self_test()
