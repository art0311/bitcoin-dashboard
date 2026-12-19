"""Phase 9K Step 13: causal regime audit and transition experiment.

Read-only research, no data stores / APIs / signals modified. All classification
inputs depend on same-day and preceding completed closes only. Later returns
and completed cycle boundaries are used exclusively in retrospective reports.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from macro_exit_validation import CYCLE_BOUNDS

TRANSITIONS = (
    'Bull acceleration',
    'Bull trend cooling',
    'Recovery attempt',
    'Possible top transition',
    'Established bearish structure',
    'Mixed / insufficient context',
)
TRANSITION_COLORS = {
    'Bull acceleration': '#16a34a',
    'Bull trend cooling': '#eab308',
    'Recovery attempt': '#38bdf8',
    'Possible top transition': '#f97316',
    'Established bearish structure': '#dc2626',
    'Mixed / insufficient context': '#94a3b8',
}


def build_transition_audit(regime: pd.DataFrame) -> pd.DataFrame:
    """Audit Step 12's original bearish rule and label separate research states.

    The Step 12 regime_context field is copied unchanged. No final cycle peak,
    future price, forecast, or return outcome affects these classifications.
    """
    required = {'date', 'close', 'regime_context', 'regime_ready'}
    missing = required - set(regime.columns)
    if missing:
        raise ValueError('Step 13 input lacks fields: ' + ', '.join(sorted(missing)))
    x = regime.copy().sort_values('date').reset_index(drop=True)
    x['date'] = pd.to_datetime(x['date'], utc=True).dt.tz_localize(None)
    close = pd.to_numeric(x['close'], errors='coerce')
    if x.empty or x.date.duplicated().any() or not x.date.diff().dropna().eq(pd.Timedelta(days=1)).all():
        raise ValueError('Step 13 requires contiguous, unique daily observations')
    if not np.isfinite(close).all() or (close <= 0).any():
        raise ValueError('Step 13 requires positive finite closes')
    s30 = close.rolling(30, min_periods=30).mean()
    s90 = close.rolling(90, min_periods=90).mean()
    s180 = close.rolling(180, min_periods=180).mean()
    h90 = close.rolling(90, min_periods=90).max()
    h365 = close.rolling(365, min_periods=365).max()
    x['audit_below_sma180'] = close < s180
    x['audit_sma90_below_sma180'] = s90 < s180
    x['audit_sma90_falling_10d'] = s90 < s90.shift(10)
    x['audit_8pct_below_sma180'] = close <= s180 * .92
    x['audit_30pct_below_high365'] = close <= h365 * .70
    x['audit_step12_bear_rule'] = (
        x.audit_below_sma180 & x.audit_sma90_below_sma180 &
        x.audit_sma90_falling_10d &
        (x.audit_8pct_below_sma180 | x.audit_30pct_below_high365)
    )
    x['audit_vs_sma30_pct'] = (100 * (close / s30 - 1)).round(2)
    x['audit_sma30_slope10_pct'] = (100 * (s30 / s30.shift(10) - 1)).round(2)
    x['audit_sma90_slope10_pct'] = (100 * (s90 / s90.shift(10) - 1)).round(2)
    x['audit_30d_return_pct'] = (100 * (close / close.shift(30) - 1)).round(2)
    x['audit_prior30d_return_pct'] = (100 * (close.shift(30) / close.shift(60) - 1)).round(2)
    x['audit_90d_drawdown_pct'] = (100 * (close / h90 - 1)).round(2)
    x['audit_365d_drawdown_pct'] = (100 * (close / h365 - 1)).round(2)
    x['audit_ready'] = (s180.notna() & h365.notna() & s30.shift(10).notna() &
                        close.shift(90).notna()).astype(bool)

    # The recovery-failure proxy never asserts that a local maximum is a
    # cycle top. It flags current short-term deterioration after observed strength.
    prior_strength = close.shift(30) >= s180.shift(30)
    near_high = close >= h90 * .85
    cooling = (x.audit_30d_return_pct < x.audit_prior30d_return_pct * .60) & (
        x.audit_sma30_slope10_pct <= 0)
    topping = (prior_strength & near_high & (close < s30) & cooling &
               (x.audit_30d_return_pct < 0))
    long_bear = (close < s180 * .92) & (s90 < s180) & (
        s90 < s90.shift(10))
    # No future data: current and prior observed up/down conditions only.
    recovery = (close < s180) & (close > s30) & (
        x.audit_30d_return_pct > 0) & (~long_bear)
    accelerating = (close >= s90) & (s30 > s90) & (
        x.audit_30d_return_pct > 0) & (
        x.audit_30d_return_pct >= x.audit_prior30d_return_pct)
    bull_cooling = (close >= s180) & (s30 >= s90) & (
        cooling | (x.audit_30d_return_pct < 0))

    labels = np.full(len(x), 'Mixed / insufficient context', dtype=object)
    # Priority reflects observed structural evidence; distinct from Step 12.
    for mask, label in ((accelerating, 'Bull acceleration'),
                        (bull_cooling, 'Bull trend cooling'),
                        (recovery, 'Recovery attempt'),
                        (topping, 'Possible top transition'),
                        (long_bear, 'Established bearish structure')):
        labels[(x.audit_ready & mask).to_numpy()] = label
    x['step13_transition_state'] = labels
    x['step13_state_change'] = x.step13_transition_state.ne(
        x.step13_transition_state.shift(1))
    x['step13_state_age'] = x.groupby(x.step13_state_change.cumsum()).cumcount() + 1
    return x


def bearish_audit_table(x: pd.DataFrame) -> pd.DataFrame:
    """Explain exactly which part of the unchanged Step 12 bear rule fails."""
    r = x.iloc[-1]
    fields = [
        ('Enough history for Step 12', 'regime_ready'),
        ('Price below 180-day SMA', 'audit_below_sma180'),
        ('90-day SMA below 180-day SMA', 'audit_sma90_below_sma180'),
        ('90-day SMA below its level 10 days ago', 'audit_sma90_falling_10d'),
        ('Price >=8% below SMA180', 'audit_8pct_below_sma180'),
        ('Price >=30% below observed 365-day high', 'audit_30pct_below_high365'),
        ('Step 12 full bear condition satisfied', 'audit_step12_bear_rule'),
    ]
    return pd.DataFrame({'Step 12 condition': [n for n, _ in fields],
                         'Satisfied on latest candle': [bool(r[k]) for _, k in fields]})


def transition_event_study(x: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Retrospective 90-day outcomes following point-in-time state changes.

    Reports one change into a labeled state per episode, not every day in state.
    Completed-cycle boundaries used only to select retrospective observations.
    Future prices never enter the state calculation.
    """
    events = []
    for cycle, (begin, end) in CYCLE_BOUNDS.items():
        start, stop = pd.Timestamp(begin), pd.Timestamp(end)
        if x.date.min() > start or x.date.max() < stop - pd.Timedelta(days=1):
            continue
        part = x.loc[x.date.ge(start) & x.date.lt(stop)].reset_index(drop=True)
        for i, r in part.loc[part.step13_state_change & part.audit_ready].iterrows():
            later = part.close.iloc[i+1:i+91]
            complete = len(later) == 90
            base = float(r.close)
            events.append({
                'Cycle': cycle, 'Date': r.date.date().isoformat(),
                'State entered': str(r.step13_transition_state),
                'Prior Step 12 regime': str(r.regime_context),
                'Observed drawdown 365d (%)': float(r.audit_365d_drawdown_pct),
                '90d outcome complete': complete,
                '90d final return (%)': round(100 * (float(later.iloc[-1]) / base - 1), 2) if complete else np.nan,
                '90d maximum upside (%)': round(100 * (float(later.max()) / base - 1), 2) if complete else np.nan,
                '90d maximum downside (%)': round(100 * (float(later.min()) / base - 1), 2) if complete else np.nan,
            })
    detail = pd.DataFrame(events)
    if detail.empty:
        return detail, pd.DataFrame()
    completed = detail.loc[detail['90d outcome complete']]
    if completed.empty:
        return detail, pd.DataFrame()
    grouped = completed.groupby('State entered', sort=False).agg(**{
        'Complete 90d changes': ('90d final return (%)', 'size'),
        'Cycles represented': ('Cycle', 'nunique'),
        'Median 90d final return (%)': ('90d final return (%)', 'median'),
        'Median 90d max upside (%)': ('90d maximum upside (%)', 'median'),
        'Median 90d max downside (%)': ('90d maximum downside (%)', 'median'),
    }).reset_index().round(2)
    return detail, grouped


def _self_test():
    dates = pd.date_range('2019-01-01', periods=900, freq='D')
    prices = np.r_[np.linspace(100, 250, 500), np.linspace(250, 110, 400)]
    raw = pd.DataFrame({'date': dates, 'close': prices})
    from macro_exit_regime import build_regime_context
    original = build_regime_context(raw)
    result = build_transition_audit(original)
    assert len(result) == len(original)
    assert original.regime_context.equals(result.regime_context)
    assert result.iloc[-1].audit_ready
    assert len(bearish_audit_table(result)) == 7
    assert set(result.step13_transition_state.unique()).issubset(TRANSITIONS)
    altered = raw.copy()
    altered.loc[899, 'close'] = 9000
    rerun = build_transition_audit(build_regime_context(altered))
    assert result.step13_transition_state.iloc[:-1].equals(rerun.step13_transition_state.iloc[:-1])
    assert result.audit_step12_bear_rule.iloc[:-1].equals(rerun.audit_step12_bear_rule.iloc[:-1])
    details, summary = transition_event_study(result)
    assert isinstance(details, pd.DataFrame) and isinstance(summary, pd.DataFrame)
    print('Phase 9K Step 13 self-test passed')


if __name__ == '__main__':
    _self_test()
