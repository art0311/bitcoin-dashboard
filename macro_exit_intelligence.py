"""Phase 9K Step 1: causal, read-only BTC exit-risk research.

Signals are experimental risk classifications, NOT sell instructions, forecasts,
probabilities, or confirmed cycle tops. No Supabase calls or file writes.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

ELECTION_ANCHORS = pd.to_datetime([
    '2010-11-02', '2014-11-04', '2018-11-06',
    '2022-11-08', '2026-11-03', '2030-11-05',
])


def build_exit_risk(daily: pd.DataFrame) -> pd.DataFrame:
    """One row per completed UTC candle; only current/prior values may inform a signal.

    The 540-day maturity threshold and all risk thresholds are fixed hypotheses,
    not backtested-optimal parameters. The election anchor is known in advance.
    """
    required = {'date', 'close', 'distribution', 'weekly_rsi14'}
    missing = required.difference(daily.columns)
    if missing:
        raise ValueError(f'Missing exit intelligence columns: {sorted(missing)}')
    x = daily[['date', 'close', 'distribution', 'weekly_rsi14']].copy()
    x['date'] = pd.to_datetime(x['date'], utc=True).dt.tz_localize(None)
    x = x.sort_values('date').reset_index(drop=True)
    if x.empty or x['date'].duplicated().any():
        raise ValueError('Expected nonempty, unique completed daily candles')
    if not x['date'].diff().dropna().eq(pd.Timedelta(days=1)).all():
        raise ValueError('Exit risk research requires contiguous daily candles')
    if (~np.isfinite(x['close'])).any() or (x['close'] <= 0).any():
        raise ValueError('Invalid BTC closing prices')

    anchors = ELECTION_ANCHORS.values
    positions = np.searchsorted(anchors, x['date'].values, side='right') - 1
    valid = positions >= 0
    elected = np.full(len(x), np.datetime64('NaT'), dtype='datetime64[ns]')
    elected[valid] = anchors[positions[valid]]
    x['cycle_anchor'] = pd.to_datetime(elected)
    x['days_since_midterm'] = (x['date'] - x['cycle_anchor']).dt.days
    x['mature_cycle'] = x['days_since_midterm'].ge(540).fillna(False)

    sma90 = x['close'].rolling(90, min_periods=90).mean()
    high90 = x['close'].rolling(90, min_periods=90).max()
    x['sma90'] = sma90
    x['drawdown_90d_pct'] = 100 * (x['close'] / high90 - 1)
    x['distribution_warning'] = x['distribution'].ge(70).fillna(False)
    x['trend_warning'] = (
        x['close'].lt(sma90) & sma90.lt(sma90.shift(14))
    ).fillna(False)
    # Past reading excludes current candle. Avoid treating the RSI >65
    # at the current observation as a pre-existing overheated episode.
    past_overheated = x['weekly_rsi14'].shift(1).rolling(180, min_periods=180).max().ge(65)
    x['momentum_warning'] = (past_overheated & x['weekly_rsi14'].lt(55)).fillna(False)
    x['drawdown_warning'] = x['drawdown_90d_pct'].le(-20).fillna(False)

    independent = ['distribution_warning', 'trend_warning', 'momentum_warning']
    x['independent_warnings'] = x[independent].sum(axis=1).astype(int)
    x['warning_count'] = x['independent_warnings'] + x['drawdown_warning'].astype(int)
    # Must persist for two completed daily candles; isolated alarms don't qualify.
    risk_ready = x['mature_cycle'] & x['independent_warnings'].ge(2)
    x['exit_watch_confirmed'] = risk_ready & risk_ready.shift(1, fill_value=False)
    high_ready = risk_ready & x['independent_warnings'].eq(3) & x['drawdown_warning']
    x['high_exit_risk'] = high_ready & high_ready.shift(1, fill_value=False)
    correction_ready = ~x['mature_cycle'] & x['warning_count'].ge(2)
    x['correction_watch'] = correction_ready & correction_ready.shift(1, fill_value=False)
    x['exit_risk_state'] = np.select(
        [x['high_exit_risk'], x['exit_watch_confirmed'], x['correction_watch']],
        ['High exit risk', 'Elevated exit watch', 'Correction watch'],
        default='No confirmed exit-risk warning',
    )
    changed = x['exit_risk_state'].ne(x['exit_risk_state'].shift(1))
    x['state_change'] = changed
    return x


def self_test() -> None:
    """Small deterministic check: no lookahead, mature gate, confirmation and date continuity."""
    n = 850
    dates = pd.date_range('2022-11-08', periods=n, freq='D')
    close = np.concatenate([np.linspace(100, 200, 600), np.linspace(199, 70, 250)])
    raw = pd.DataFrame({'date': dates, 'close': close,
                        'distribution': np.full(n, 75),
                        'weekly_rsi14': np.r_[np.full(720, 70), np.full(n-720, 45)]})
    out = build_exit_risk(raw)
    assert not out.loc[out.days_since_midterm.lt(540), 'exit_watch_confirmed'].any()
    assert out.iloc[-1]['exit_risk_state'] == 'High exit risk'
    # A future candle cannot modify results for an already-seen candle.
    older = build_exit_risk(raw.iloc[:-1])
    cols = ['exit_risk_state', 'independent_warnings', 'drawdown_warning']
    assert older[cols].equals(out.iloc[:-1][cols].reset_index(drop=True))
    print('PHASE_9K_STEP1_SELF_TEST: PASS (chronology, mature gate, high-risk classification)')


if __name__ == '__main__':
    self_test()
