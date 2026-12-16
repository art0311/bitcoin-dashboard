"""Phase 9K Step 12: point-in-time market-regime context and read-only diagnostics.

Exploratory BTC context, NOT a peak predictor, calibrated probability, trade signal,
or independently validated regime classifier. No database or API operations.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from macro_exit_validation import CYCLE_BOUNDS

REGIMES = (
    'Bull trend', 'Bull-market correction', 'Possible top transition',
    'Established bearish deterioration', 'Mixed / insufficient context',
)
REGIME_COLORS = {
    'Bull trend': '#16a34a',
    'Bull-market correction': '#eab308',
    'Possible top transition': '#f97316',
    'Established bearish deterioration': '#dc2626',
    'Mixed / insufficient context': '#94a3b8',
}


def build_regime_context(frame: pd.DataFrame) -> pd.DataFrame:
    """Assign descriptive regimes using only current and prior completed closes.

    Long-history gating avoids labeling warm-up periods as confident signals.
    The 90/180-day moving averages and trailing drawdowns describe observed
    conditions; they do NOT detect an actual top or guarantee future outcomes.
    """
    required = {'date', 'close'}
    if not required.issubset(frame.columns):
        raise ValueError('Step 12 missing date/close columns')
    x = frame.copy().sort_values('date').reset_index(drop=True)
    x['date'] = pd.to_datetime(x.date, utc=True).dt.tz_localize(None)
    x['close'] = pd.to_numeric(x.close, errors='coerce')
    if (x.empty or x.date.duplicated().any() or
        not x.date.diff().dropna().eq(pd.Timedelta(days=1)).all() or
        not np.isfinite(x.close).all() or x.close.le(0).any()):
        raise ValueError('Step 12 requires positive finite, contiguous unique daily closes')

    close = x.close
    sma90 = close.rolling(90, min_periods=90).mean()
    sma180 = close.rolling(180, min_periods=180).mean()
    high90 = close.rolling(90, min_periods=90).max()
    high365 = close.rolling(365, min_periods=365).max()
    x['regime_90d_return_pct'] = (100 * (close / close.shift(90) - 1)).round(2)
    x['regime_30d_return_pct'] = (100 * (close / close.shift(30) - 1)).round(2)
    x['regime_365d_drawdown_pct'] = (100 * (close / high365 - 1)).round(2)
    x['regime_90d_drawdown_pct'] = (100 * (close / high90 - 1)).round(2)
    x['regime_vs_sma90_pct'] = (100 * (close / sma90 - 1)).round(2)
    x['regime_vs_sma180_pct'] = (100 * (close / sma180 - 1)).round(2)

    # Weak rebounds: the close has failed to reclaim the trailing 30-day
    # high and remains below the 90-day average. The lookback is causal.
    hi30 = close.rolling(30, min_periods=30).max()
    missed_reclaim = close.lt(hi30 * .95) & close.lt(sma90)
    sma90_falling = sma90.lt(sma90.shift(10))
    long_weak = close.lt(sma180) & sma90.lt(sma180) & sma90_falling
    long_down = (close.div(sma180) - 1).le(-.08)
    deep_down = (close.div(high365) - 1).le(-.30)
    near_high = close.ge(high90 * .88)
    short_weak = close.lt(sma90) & sma90_falling
    prior_strength = close.shift(30).ge(sma180.shift(30))
    # A possible transition means weakness near an observed (not future)
    # recent high after a period of long-trend strength.
    transition = short_weak & near_high & prior_strength & missed_reclaim
    bear = long_weak & (long_down | deep_down)
    correction = (close.ge(sma180 * .92) & close.lt(sma90) &
                  (close.div(high90) - 1).ge(-.30) & ~bear)
    bull = close.ge(sma90) & sma90.ge(sma180) & ~bear
    enough = sma180.notna() & high365.notna() & sma90.shift(10).notna()
    labels = np.full(len(x), 'Mixed / insufficient context', dtype=object)
    labels[(enough & bull).to_numpy()] = 'Bull trend'
    labels[(enough & correction).to_numpy()] = 'Bull-market correction'
    labels[(enough & transition).to_numpy()] = 'Possible top transition'
    labels[(enough & bear).to_numpy()] = 'Established bearish deterioration'
    x['regime_context'] = labels
    x['regime_ready'] = enough
    x['regime_change'] = x.regime_context.ne(x.regime_context.shift(1))
    return x


def evaluate_regime_activations(frame: pd.DataFrame, activation_events: pd.DataFrame):
    """Join Step 11 ACTUAL tier entries to observable same-day regime contexts.

    Only complete 90d windows enter outcome summaries. Later regime states
    are never used to assign today's regime. Retrospective cycle boundaries
    and outcomes are analysis-only.
    """
    required = {'date', 'regime_context', 'regime_ready', 'close'}
    if not required.issubset(frame.columns):
        raise ValueError('Step 12 input lacks regime features')
    if activation_events.empty:
        return pd.DataFrame(), pd.DataFrame(), pd.DataFrame()
    events = activation_events.copy()
    events['date_key'] = pd.to_datetime(events['Activation date']).dt.normalize()
    context = frame[['date', 'regime_context', 'regime_ready',
                     'regime_365d_drawdown_pct', 'regime_90d_return_pct']].rename(
                         columns={'date':'date_key'})
    joined = events.merge(context, on='date_key', how='left', validate='many_to_one')
    if joined.regime_context.isna().any():
        raise ValueError('Step 12 could not match an activation to a same-day candle')
    joined = joined.rename(columns={
        'regime_context': 'Regime at activation',
        'regime_365d_drawdown_pct': 'Observed 365d drawdown (%)',
        'regime_90d_return_pct': 'Observed 90d return (%)'})
    joined = joined.drop(columns=['date_key'])
    valid = joined.loc[joined['90d final return (%)'].notna() & joined.regime_ready].copy()
    if valid.empty:
        return joined, pd.DataFrame(), pd.DataFrame()
    summary = valid.groupby(['Tier entered', 'Regime at activation'], sort=False, dropna=False).agg(
        **{'Completed 90d cases': ('90d final return (%)', 'size'),
           'Median max upside 90d (%)': ('90d max upside (%)','median'),
           'Median max downside 90d (%)': ('90d max downside (%)','median'),
           'Median final return 90d (%)': ('90d final return (%)','median'),
           'Sustained downside cases': ('90d sustained downside proxy','sum'),
           'Rebound cases': ('90d rebound proxy','sum')}).reset_index().round(2)
    per_cycle = valid.groupby(['Cycle', 'Regime at activation'], sort=False).agg(
        **{'Completed 90d cases': ('90d final return (%)','size'),
           'Median final return 90d (%)': ('90d final return (%)','median'),
           'Sustained downside cases': ('90d sustained downside proxy','sum'),
           'Rebound cases': ('90d rebound proxy','sum')}).reset_index().round(2)
    return joined, summary, per_cycle


def regime_histories(frame: pd.DataFrame) -> pd.DataFrame:
    """Completed-cycle regime-day composition (descriptive, not predictive)."""
    records=[]
    for cycle, (start, stop) in CYCLE_BOUNDS.items():
        begin, end = pd.Timestamp(start), pd.Timestamp(stop)
        if frame.date.iloc[0] > begin or frame.date.iloc[-1] < end-pd.Timedelta(days=1):
            continue
        part=frame.loc[(frame.date>=begin)&(frame.date<end)&frame.regime_ready]
        counts=part.regime_context.value_counts()
        for regime in REGIMES:
            records.append({'Cycle':cycle, 'Regime':regime,
                            'Days':int(counts.get(regime,0))})
    return pd.DataFrame(records)


def _self_test():
    ix=pd.date_range('2020-01-01',periods=900,freq='D')
    px=np.concatenate([np.linspace(100,200,450),np.linspace(200,130,450)])
    raw=pd.DataFrame({'date':ix,'close':px})
    a=build_regime_context(raw)
    assert len(a)==len(raw) and not a.regime_ready.iloc[100]
    assert a.regime_ready.iloc[-1] and a.regime_context.iloc[-1] in REGIMES
    changed=raw.copy();changed.loc[899,'close']=9999
    b=build_regime_context(changed)
    assert a.regime_context.iloc[:899].equals(b.regime_context.iloc[:899])
    assert a.regime_365d_drawdown_pct.iloc[:899].equals(b.regime_365d_drawdown_pct.iloc[:899])
    assert set(a.regime_context.unique()).issubset(REGIMES)
    print('Step 12 self-test passed')

if __name__=='__main__':
    _self_test()
