"""Phase 9K Step 4: read-only, causal comparison of competing exit-watch hypotheses.

Research classifications are NOT trade instructions. All signals use current and
prior completed candles only. Historical peaks/forward outcomes are used solely
for retrospective evaluation, never as model inputs. No storage/network calls.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from macro_exit_validation import CYCLE_BOUNDS

MODEL_NAMES = ('Momentum exhaustion (Step 3)', 'Trend deterioration', 'Cycle-aware distribution')


def build_candidate_comparison(risk: pd.DataFrame, early: pd.DataFrame) -> pd.DataFrame:
    required = {'date','close','distribution','days_since_midterm','sma90','drawdown_90d_pct'}
    missing = required - set(risk)
    if missing:
        raise ValueError(f'Missing Step 4 source columns: {sorted(missing)}')
    x = risk.sort_values('date').reset_index(drop=True).copy()
    x['date'] = pd.to_datetime(x.date, utc=True).dt.tz_localize(None)
    e = early.sort_values('date').reset_index(drop=True)
    if len(x) != len(e) or not x.date.equals(pd.to_datetime(e.date, utc=True).dt.tz_localize(None)):
        raise ValueError('Step 3 and exit risk dates must match')
    if x.date.duplicated().any() or not x.date.diff().dropna().eq(pd.Timedelta(days=1)).all():
        raise ValueError('Daily candles must be unique and contiguous')
    close = pd.to_numeric(x.close, errors='coerce')
    if not np.isfinite(close).all() or close.le(0).any():
        raise ValueError('Invalid close prices')
    dist = pd.to_numeric(x.distribution, errors='coerce')
    maturity = x.days_since_midterm.ge(360).fillna(False)
    high90 = close.rolling(90, min_periods=90).max()
    near_recent_high = close.ge(high90 * .65).fillna(False)
    sma30 = close.rolling(30, min_periods=30).mean()
    # Candidate B: sustained short-term trend breakdown after an established
    # positive 90-day return. 90-day lookback excludes today's 30d weakness.
    prior_strength = (close.shift(30) / close.shift(120) - 1).ge(.20)
    weakening = close.lt(sma30) & sma30.lt(sma30.shift(10))
    trend_raw = maturity & near_recent_high & prior_strength & weakening
    trend_watch = trend_raw & trend_raw.shift(1, fill_value=False)
    # Candidate C: distribution during a matured, previously appreciated cycle.
    # Only close-to-close past prices; no future peak, eventual low or future return.
    cycle_group = pd.Series(0, index=x.index)  # fallback for missing anchors
    if 'cycle_anchor' in x.columns:
        cycle_group = x.cycle_anchor
    cycle_running_low = close.groupby(cycle_group, dropna=False).cummin()
    prior_365_gain = close / close.shift(365) - 1
    cycle_appreciated = (close / cycle_running_low).ge(1.8) & prior_365_gain.ge(.35)
    distribution_raw = (maturity & cycle_appreciated & near_recent_high
                        & dist.ge(60) & ((close / close.shift(30) - 1).le(0)
                                              | x.drawdown_90d_pct.le(-15)))
    distribution_watch = distribution_raw & distribution_raw.shift(1, fill_value=False)
    columns = [e.early_top_watch.fillna(False).astype(bool).reset_index(drop=True),
               trend_watch.fillna(False), distribution_watch.fillna(False)]
    for name, states in zip(MODEL_NAMES, columns):
        x[name] = states.astype(bool)
        x[name + ' alert'] = states & ~states.shift(1, fill_value=False)
    return x


def evaluate_candidate_comparison(comparison: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Equal completed-cycle scoring for all candidates; no future data in signals."""
    summary, alerts = [], []
    for cycle, (start_s, end_s) in CYCLE_BOUNDS.items():
        start, end = pd.Timestamp(start_s), pd.Timestamp(end_s)
        if comparison.empty or comparison.date.min() > start or comparison.date.max() < end-pd.Timedelta(days=1):
            continue
        c = comparison.loc[(comparison.date >= start) & (comparison.date < end)].copy()
        peak = c.loc[c.close.idxmax()]
        peak_date, peak_price = peak.date, float(peak.close)
        for name in MODEL_NAMES:
            events = c.loc[c[name + ' alert']]
            before = events.loc[(events.date >= peak_date - pd.Timedelta(days=180)) & (events.date <= peak_date)]
            premature = events.loc[events.date < peak_date - pd.Timedelta(days=180)]
            after = events.loc[events.date > peak_date]
            first = before.iloc[0] if len(before) else None
            summary.append({
                'Cycle':cycle, 'Candidate':name, 'Peak (hindsight)':peak_date.date(),
                'Total alerts':len(events), 'Premature (>180d)':len(premature),
                'Within 180d before peak':len(before), 'After peak':len(after),
                'First advance alert':first.date.date() if first is not None else 'None',
                'Lead days':(peak_date-first.date).days if first is not None else None,
                'Advance warning found':first is not None,
            })
            for _, event in events.iterrows():
                row = {'Cycle':cycle, 'Candidate':name, 'Alert date':event.date.date(),
                       'Days vs peak':int((event.date-peak_date).days),
                       'Close ($)':round(float(event.close), 2),
                       'Below eventual peak (%)':round(100*(float(event.close)/peak_price-1),1)}
                for days in (30,90,180):
                    future = c.loc[c.date.eq(event.date+pd.Timedelta(days=days)), 'close']
                    row[f'{days}d forward return (%)'] = (round(100*(float(future.iloc[0])/float(event.close)-1),1)
                                                          if not future.empty else np.nan)
                alerts.append(row)
    return pd.DataFrame(summary), pd.DataFrame(alerts)


def self_test():
    from macro_exit_intelligence import build_exit_risk
    from macro_exit_early_warning import build_early_top_watch
    n = 1100
    dt = pd.date_range('2022-11-08',periods=n,freq='D')
    px = np.r_[np.linspace(100, 450, 750),np.linspace(449,220,n-750)]
    raw = pd.DataFrame({'date':dt,'close':px,'distribution':np.full(n, 65.),
                        'weekly_rsi14':np.r_[np.full(750,74.),np.full(n-750,52.)]})
    risk = build_exit_risk(raw)
    early = build_early_top_watch(risk)
    full = build_candidate_comparison(risk,early)
    short = build_candidate_comparison(risk.iloc[:-1],early.iloc[:-1])
    assert all(full.iloc[:-1][list(MODEL_NAMES)].reset_index(drop=True)[m].equals(short[m]) for m in MODEL_NAMES)
    assert not full.loc[full.days_since_midterm.lt(360), MODEL_NAMES].any().any()
    assert full.date.is_monotonic_increasing
    print('PHASE_9K_STEP4_SELF_TEST: PASS (date alignment, no lookahead, maturity)')

if __name__ == '__main__':
    self_test()
