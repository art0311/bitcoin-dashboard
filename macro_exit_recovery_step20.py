"""Phase 9K Step 20: frozen 30-day recovery-model audit (read-only).

No strategy/trades, database I/O, requests, or parameter selection. All returns
are hindsight labels; classifications remain untouched Step 18 observations.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from macro_exit_recovery_intelligence import _prepare
from macro_exit_validation import CYCLE_BOUNDS

DAYS = 30
OUTCOME = 'Next 90d final return (%)'
STATES = ('Recovery failing', 'Mixed / developing', 'Recovery strengthening')


def _price_context(watch: pd.DataFrame) -> pd.DataFrame:
    x = _prepare(watch).copy()
    x['drawdown90'] = 100 * (x.close / x.close.rolling(90, min_periods=90).max() - 1)
    x['return30'] = 100 * (x.close / x.close.shift(30) - 1)
    x['above_sma90'] = x.close.ge(x.step17_sma90)
    return x


def matched_regime_benchmark(watch: pd.DataFrame, checkpoints: pd.DataFrame,
                             drawdown_tolerance: float = 10.0,
                             return_tolerance: float = 10.0,
                             min_controls: int = 5) -> pd.DataFrame:
    """Each event compared to past-cycle daily starts with similar observable state.

    Controls are drawn from SAME completed cycle, similar 90d drawdown and 30d
    return, and same SMA90 side; 90-day follow-up must fit inside cycle. Exclude
    +/-90 days surrounding the event from its control pool to avoid near-duplicate
    outcome windows. Do not force a match where controls are insufficient.
    """
    x = _price_context(watch)
    records = []
    if checkpoints is None or checkpoints.empty:
        return pd.DataFrame()
    sample = checkpoints.loc[checkpoints['Observation days'].eq(DAYS) &
                             checkpoints['Next 90d complete'].eq(True)].copy()
    for cycle, (start, end) in CYCLE_BOUNDS.items():
        part = x.loc[x.date.ge(pd.Timestamp(start)) & x.date.lt(pd.Timestamp(end))].copy()
        if len(part) <= 90:
            continue
        part['forward90'] = 100 * (part.close.shift(-90) / part.close - 1)
        eligible = part.loc[part.forward90.notna() & part.drawdown90.notna() &
                            part.return30.notna() & part.step17_sma90.notna()].copy()
        events = sample.loc[sample.Cycle.eq(int(cycle))]
        for _, event in events.iterrows():
            date = pd.Timestamp(event['Observation date'])
            r = part.loc[part.date.eq(date)]
            if len(r) != 1:
                raise ValueError('Step 20 missing unique 30-day observation date')
            current = r.iloc[0]
            candidates = eligible.loc[
                eligible.drawdown90.sub(current.drawdown90).abs().le(drawdown_tolerance) &
                eligible.return30.sub(current.return30).abs().le(return_tolerance) &
                eligible.above_sma90.eq(bool(current.above_sma90)) &
                eligible.date.sub(date).abs().gt(pd.Timedelta(days=90))
            ]
            n = len(candidates)
            base = float(candidates.forward90.median()) if n >= min_controls else np.nan
            real = float(event[OUTCOME])
            records.append({
                'Cycle':int(cycle),'Episode':int(event['Episode']),
                'Observation date':date.date().isoformat(),
                'Checkpoint state':event['Checkpoint state'],
                'Observed 90d drawdown (%)':round(float(current.drawdown90),2),
                'Observed 30d return (%)':round(float(current.return30),2),
                'Matching independent daily starts':n,
                'Benchmark available':bool(n >= min_controls),
                'Next 90d hold (%)':round(real,2),
                'Matched context 90d median (%)':round(base,2) if np.isfinite(base) else np.nan,
                'Difference from context (pp)':round(real-base,2) if np.isfinite(base) else np.nan,
            })
    return pd.DataFrame(records)


def episode_independence(checkpoints:pd.DataFrame) -> pd.DataFrame:
    """Greedy 90-day spaced subset, independently within each cycle.

    Used only to display sensitivity to correlated episode observations; not a
    tuned trade strategy or statistically independent sample.
    """
    if checkpoints is None or checkpoints.empty:
        return pd.DataFrame()
    d = checkpoints.loc[checkpoints['Observation days'].eq(DAYS) &
                         checkpoints['Next 90d complete'].eq(True)].copy()
    d['date_sort'] = pd.to_datetime(d['Observation date'])
    d = d.sort_values(['Cycle','date_sort','Episode'])
    selected=[]
    for cyc, group in d.groupby('Cycle', sort=True):
        last = None
        for _, e in group.iterrows():
            if last is None or (e.date_sort-last).days >= 90:
                selected.append(e.drop(labels=['date_sort']).to_dict())
                last = e.date_sort
    return pd.DataFrame(selected)


def balanced_state_audit(checkpoints:pd.DataFrame, matched_controls:pd.DataFrame,
                         nonoverlap:pd.DataFrame) -> tuple[pd.DataFrame,pd.DataFrame]:
    """Per-cycle fixed-rule diagnostics and leave-one-cycle-out *report*.

    There is no fitting or parameter choice, so 'leave-one-out' here is a
    stability/transfer diagnostic, not unseen out-of-sample validation.
    """
    d = checkpoints.loc[checkpoints['Observation days'].eq(DAYS) &
                         checkpoints['Next 90d complete'].eq(True)].copy()
    if d.empty:
        return pd.DataFrame(),pd.DataFrame()
    results=[]
    for (cycle,state),grp in d.groupby(['Cycle','Checkpoint state'],sort=True):
        c = (matched_controls.loc[matched_controls.Cycle.eq(cycle) &
                                   matched_controls['Checkpoint state'].eq(state)]
             if matched_controls is not None and not matched_controls.empty else pd.DataFrame())
        valid = c.loc[c['Benchmark available']] if not c.empty else pd.DataFrame()
        spaced = nonoverlap.loc[nonoverlap.Cycle.eq(cycle) &
                                nonoverlap['Checkpoint state'].eq(state)] if not nonoverlap.empty else pd.DataFrame()
        results.append({'Cycle':int(cycle),'Checkpoint state':state,
                        'All completed episodes':len(grp),
                        'Median all-episode 90d hold (%)':round(float(grp[OUTCOME].median()),2),
                        'Episodes with context match':len(valid),
                        'Median event minus context (pp)':round(float(valid['Difference from context (pp)'].median()),2) if len(valid) else np.nan,
                        '90d-spaced episodes':len(spaced),
                        'Median spaced-episode 90d hold (%)':round(float(spaced[OUTCOME].median()),2) if len(spaced) else np.nan})
    per=pd.DataFrame(results)
    loo=[]
    cycles=sorted(d.Cycle.unique().tolist())
    for holdout in cycles:
        test=per.loc[per.Cycle.eq(holdout)]
        other=per.loc[per.Cycle.ne(holdout)]
        for state in STATES:
            a=test.loc[test['Checkpoint state'].eq(state)]
            b=other.loc[other['Checkpoint state'].eq(state)]
            loo.append({'Held-out cycle (report only)':int(holdout),
                        'State':state,
                        'Prior cycles with state':len(b),
                        'Prior equal-cycle mean median (%)':round(float(b['Median all-episode 90d hold (%)'].mean()),2) if len(b) else np.nan,
                        'Held-out cycle median (%)':float(a['Median all-episode 90d hold (%)'].iloc[0]) if len(a) else np.nan,
                        'Held-out episode count':int(a['All completed episodes'].iloc[0]) if len(a) else 0})
    return per,pd.DataFrame(loo)


def shadow_preview(watch:pd.DataFrame) -> pd.DataFrame:
    """Preview metadata needed by a *future* recorder, without storing data.

    This intentionally does not synthesize a live episode ID or a current 30d
    classification: historical episode anchors come from research-only grouping.
    """
    x=_prepare(watch)
    if x.empty:
        return pd.DataFrame()
    at=x.iloc[-1]
    fields=[
        ('last_verified_candle_utc',at.date.date().isoformat()),
        ('frozen_observation_days',30),
        ('model_kind','research_recovery_day30_v1'),
        ('current_live_30d_state','NOT ISSUED — prospective episode anchoring not enabled'),
        ('write_mode','READ ONLY — no inserts or updates'),
        ('future_required_fields','episode_anchor, checkpoint_date, classification, rule_version, issued_at, maturity_utc'),
    ]
    return pd.DataFrame(fields,columns=['Field','Value'])


def evaluate_step20(watch:pd.DataFrame, step18_detail:pd.DataFrame):
    d=step18_detail.loc[step18_detail['Observation days'].eq(DAYS)].copy()
    controls=matched_regime_benchmark(watch,d)
    spaced=episode_independence(d)
    per,holdout=balanced_state_audit(d,controls,spaced)
    preview=shadow_preview(watch)
    return controls,spaced,per,holdout,preview


def _self_test():
    rng=np.random.default_rng(20)
    dates=pd.date_range('2014-01-01',periods=4700)
    close=100*np.exp(np.cumsum(rng.normal(0,.012,len(dates))))
    raw=pd.DataFrame({'date':dates,'close':close,'step15_level':0})
    rows=[]
    for cycle,(start,end) in CYCLE_BOUNDS.items():
        for e,date in enumerate(pd.date_range(pd.Timestamp(start)+pd.Timedelta(days=200),
                                            pd.Timestamp(end)-pd.Timedelta(days=200),freq='120D'),1):
            rows.append({'Cycle':cycle,'Episode':e,'Observation days':30,
                         'Observation date':date.date().isoformat(),
                         'Checkpoint state':STATES[e%3], 'Next 90d complete':True,
                         OUTCOME:float(e*2-10)})
    detail=pd.DataFrame(rows)
    control,spaced,per,loo,preview=evaluate_step20(raw,detail)
    assert len(control)==len(detail) and len(spaced)>0 and len(per)>0
    assert (spaced.groupby('Cycle')['Observation date'].apply(lambda s:pd.to_datetime(s).diff().dropna().ge(pd.Timedelta(days=90)).all())).all()
    assert set(loo['Held-out cycle (report only)'])==set(CYCLE_BOUNDS)
    assert preview.iloc[3].Value.startswith('NOT ISSUED')
    # Later price mutation must not affect earlier observed context or controls
    # for an early historical event (it can affect unrelated future benchmarks).
    changed=raw.copy(); changed.loc[changed.index[-1],'close']*=2
    first=control.iloc[0]
    other=matched_regime_benchmark(changed,detail)
    a=other.loc[(other.Cycle==first.Cycle)&(other.Episode==first.Episode)].iloc[0]
    assert first['Observed 90d drawdown (%)']==a['Observed 90d drawdown (%)']
    print('Step 20 self-test passed: frozen checkpoints, cohort matching, 90d spacing, no shadow writes.')


if __name__ == '__main__':
    _self_test()
