"""Phase 9K Step 11: read-only, point-of-activation exit-watch diagnostics.

Step 9 severity is taken as-is. Future data are used exclusively for retrospective
labels and hypothetical comparisons, never for triggering an alert. Not advice,
execution, or a validated market-top predictor.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from macro_exit_validation import CYCLE_BOUNDS

TIER_NAMES = {1: 'Early caution', 2: 'Persistent deterioration', 3: 'Elevated exit watch'}
HORIZONS = (7, 30, 90)


def _data(frame: pd.DataFrame) -> pd.DataFrame:
    required = {'date', 'close', 'step9_severity'}
    if not required.issubset(frame.columns):
        raise ValueError(f'Step 11 missing columns: {sorted(required-set(frame.columns))}')
    x = frame[['date', 'close', 'step9_severity']].copy()
    x['date'] = pd.to_datetime(x['date'], utc=True).dt.tz_localize(None)
    x = x.sort_values('date').reset_index(drop=True)
    if x.empty or x.date.duplicated().any() or not x.date.diff().dropna().eq(pd.Timedelta(days=1)).all():
        raise ValueError('Step 11 requires unique, contiguous daily closes')
    x['close'] = pd.to_numeric(x.close, errors='coerce')
    x['step9_severity'] = pd.to_numeric(x.step9_severity, errors='coerce')
    if not np.isfinite(x.close).all() or x.close.le(0).any():
        raise ValueError('Step 11 requires positive finite close prices')
    if not x.step9_severity.isin([0, 1, 2, 3]).all():
        raise ValueError('Step 11 requires valid severity values 0 through 3')
    x['step9_severity'] = x.step9_severity.astype(int)
    return x


def _max_ups_down(prices: np.ndarray, base: float) -> tuple[float, float]:
    return (round(100 * (prices.max() / base - 1), 2),
            round(100 * (prices.min() / base - 1), 2))


def evaluate_activation_quality(frame: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Evaluate each level at first crossing, without future-maximum-tier grouping.

    Crossing from 0 straight to 3 correctly generates first-entry events for all
    three levels. A level re-triggers only after the severity drops BELOW it.
    Horizons that extend outside a completed historical cycle are censored.
    """
    x = _data(frame)
    rows = []
    for cycle, (begin, end) in CYCLE_BOUNDS.items():
        start, finish = pd.Timestamp(begin), pd.Timestamp(end)
        if x.date.iloc[0] > start or x.date.iloc[-1] < finish-pd.Timedelta(days=1):
            continue
        c = x.loc[(x.date >= start) & (x.date < finish)].reset_index(drop=True)
        p = c.close.to_numpy(dtype=float)
        severity = c.step9_severity.to_numpy(dtype=int)
        prev = np.r_[0, severity[:-1]]
        peak_idx = int(p.argmax())
        for level, tier in TIER_NAMES.items():
            for i in np.flatnonzero((severity >= level) & (prev < level)):
                base = float(p[i]); row = {
                    'Cycle': cycle, 'Tier entered': tier,
                    'Activation date': c.date.iloc[i].date().isoformat(),
                    'Activation close ($)': round(base, 2),
                    'Severity on activation': int(severity[i]),
                    'Days to cycle peak (hindsight)': int(peak_idx - i),
                    'Drawdown from prior 90d close high (%)': round(100*(base/np.max(p[max(0,i-89):i+1])-1), 2),
                    'Drawdown from prior 365d close high (%)': round(100*(base/np.max(p[max(0,i-364):i+1])-1), 2),
                }
                for h in HORIZONS:
                    if i+h >= len(p):
                        row.update({f'{h}d max upside (%)': np.nan,
                                    f'{h}d max downside (%)': np.nan,
                                    f'{h}d final return (%)': np.nan})
                    else:
                        high, low = _max_ups_down(p[i+1:i+h+1], base)
                        row.update({f'{h}d max upside (%)': high,
                                    f'{h}d max downside (%)': low,
                                    f'{h}d final return (%)': round(100*(p[i+h]/base-1), 2)})
                # Clearly retrospective operational definition: not an actual cycle-top label.
                complete_90 = pd.notna(row['90d final return (%)'])
                row['90d sustained downside proxy'] = (
                    bool(row['90d max downside (%)'] <= -20 and row['90d final return (%)'] <= -10)
                    if complete_90 else pd.NA)
                row['90d rebound proxy'] = (
                    bool(row['90d max upside (%)'] >= 20 and row['90d final return (%)'] > 0)
                    if complete_90 else pd.NA)
                rows.append(row)
    events = pd.DataFrame(rows)
    if events.empty:
        return events, pd.DataFrame(), pd.DataFrame()
    records=[]
    for tier in TIER_NAMES.values():
        g=events.loc[events['Tier entered'].eq(tier)]
        valid=g.loc[g['90d final return (%)'].notna()]
        records.append({
            'Tier at activation': tier,
            'Activations': len(g), 'Completed 90d windows': len(valid),
            'Cycles with activation': int(g.Cycle.nunique()),
            'Median price damage 365d (%)': g['Drawdown from prior 365d close high (%)'].median(),
            'Median 90d maximum upside (%)': valid['90d max upside (%)'].median(),
            'Median 90d maximum downside (%)': valid['90d max downside (%)'].median(),
            '90d sustained-downside proxy count': int(valid['90d sustained downside proxy'].sum()),
            '90d rebound proxy count': int(valid['90d rebound proxy'].sum()),
        })
    summary = pd.DataFrame(records).round(2)
    per_cycle = (events.groupby(['Cycle','Tier entered'], sort=False)
                 .agg(Activations=('Activation date','size'),
                      **{'Complete 90d windows': ('90d final return (%)','count'),
                         'Median 90d upside (%)': ('90d max upside (%)','median'),
                         'Median 90d downside (%)': ('90d max downside (%)','median'),
                         'Median 365d-high price damage (%)': ('Drawdown from prior 365d close high (%)','median')})
                 .reset_index().round(2))
    return events, summary, per_cycle


def illustrative_30d_cash_comparison(frame: pd.DataFrame, tier: int = 3,
                                      one_way_cost_pct: float = .2) -> pd.DataFrame:
    """Non-overlapping 30-day episode experiments, never execution or strategy advice.

    At each tier crossing, compare holding BTC with being in cash starting at the
    NEXT completed close and re-entering 30 completed closes later. Cash return is
    zero before modeled costs; both legs incur specified friction. Independent
    windows are selected chronologically without looking at their price outcome.
    """
    if tier not in TIER_NAMES or one_way_cost_pct < 0:
        raise ValueError('Unsupported tier or negative costs')
    x=_data(frame)
    records=[]
    for cycle, (begin, end) in CYCLE_BOUNDS.items():
        start, finish=pd.Timestamp(begin),pd.Timestamp(end)
        if x.date.iloc[0] > start or x.date.iloc[-1] < finish-pd.Timedelta(days=1):
            continue
        c=x.loc[(x.date >= start)&(x.date < finish)].reset_index(drop=True)
        p=c.close.to_numpy(dtype=float); s=c.step9_severity.to_numpy(dtype=int)
        prev=np.r_[0,s[:-1]]; last_exit=-1
        for i in np.flatnonzero((s >= tier)&(prev < tier)):
            if i+31 >= len(p) or i <= last_exit:
                continue
            # Signal at close i; reference entry at next complete close i+1,
            # re-entry at i+31, so execution prices cannot be known at i.
            buy_and_hold=100*(p[i+31]/p[i+1]-1)
            cash_after_costs=-2*one_way_cost_pct
            records.append({
                'Cycle': cycle, 'Signal date': c.date.iloc[i].date().isoformat(),
                'Hypothetical exit date': c.date.iloc[i+1].date().isoformat(),
                'Hypothetical re-entry date': c.date.iloc[i+31].date().isoformat(),
                'BTC hold return over 30d (%)': round(float(buy_and_hold),2),
                'Cash less two-way costs (%)': round(cash_after_costs,2),
                'Cash minus hold (% points)': round(cash_after_costs-buy_and_hold,2),
            })
            last_exit=i+31
    return pd.DataFrame(records)


def self_test():
    dates=pd.date_range('2014-11-04','2026-11-02',freq='D')
    n=len(dates); prices=100+np.arange(n)*.03
    sv=np.zeros(n,dtype=int)
    sv[1000:1003]=1; sv[1003:1010]=2; sv[1010:1019]=3
    sv[1200:1210]=3; sv[2700:2710]=2; sv[3800:3820]=3
    test=pd.DataFrame({'date':dates,'close':prices,'step9_severity':sv})
    events,summary,cyc=evaluate_activation_quality(test)
    assert len(summary)==3 and not cyc.empty
    assert len(events.loc[events['Tier entered'].eq('Elevated exit watch')])==3
    # Both a progressive episode and a jump straight to 3 get level-entry timestamps.
    assert len(events.loc[events['Tier entered'].eq('Early caution')])==4
    assert events['90d max downside (%)'].dropna().ge(0).all()
    demo=illustrative_30d_cash_comparison(test)
    assert len(demo)==3 and (demo['Cash less two-way costs (%)']==-.4).all()
    # Later candles may change outcomes, never the initial alert dates or prices.
    alt=test.copy(); alt.loc[alt.index[-1],'close']*=1.5
    changed,_,_=evaluate_activation_quality(alt)
    cols=['Cycle','Tier entered','Activation date','Activation close ($)']
    assert events[cols].equals(changed[cols])
    print('PHASE_9K_STEP11_SELF_TEST: PASS')

if __name__=='__main__':
    self_test()
