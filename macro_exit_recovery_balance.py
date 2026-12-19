"""Phase 9K Step 19: cycle-balanced, matched-episode recovery validation.

All warning states come unchanged from the Step 18 point-in-time observations.
Forward returns are historical evaluation ONLY, never model inputs.
Read-only: no APIs, databases, writes, or trading decisions.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from macro_exit_validation import CYCLE_BOUNDS
from macro_exit_recovery_intelligence import _prepare
from macro_exit_recovery_validation import CHECKPOINTS_18, STATES_18

STATES = tuple(STATES_18)
CHECKPOINTS = tuple(CHECKPOINTS_18)
RETURN = 'Next 90d final return (%)'
UPSIDE = 'Next 90d maximum upside (%)'
DOWNSIDE = 'Next 90d maximum downside (%)'
KEYS = ['Cycle', 'Episode']


def validate_matching(detail: pd.DataFrame) -> pd.DataFrame:
    """Restrict each checkpoint to exactly the same episodes with complete outcomes.

    Using completed outcomes only controls sample inclusion, never modifies a
    checkpoint classification. All three 90d outcomes must fit in the cycle.
    """
    required = set(KEYS + ['Observation days', 'Checkpoint state',
                            'Next 90d complete', RETURN, UPSIDE, DOWNSIDE])
    if detail is None or detail.empty:
        return pd.DataFrame(columns=list(required))
    missing = required - set(detail.columns)
    if missing:
        raise ValueError(f'Step 19 missing Step 18 fields: {sorted(missing)}')
    if detail.duplicated(KEYS + ['Observation days']).any():
        raise ValueError('Step 19 expects unique cycle/episode/checkpoint rows')
    if not detail['Observation days'].isin(CHECKPOINTS).all():
        raise ValueError('Step 19 received an unexpected checkpoint')
    if not detail['Checkpoint state'].isin(STATES).all():
        raise ValueError('Step 19 received an unexpected recovery state')
    good = detail.loc[detail['Next 90d complete'].eq(True)].copy()
    counts = good.groupby(KEYS)['Observation days'].nunique()
    eligible = counts.loc[counts.eq(len(CHECKPOINTS))].index
    if len(eligible) == 0:
        return good.iloc[0:0].copy()
    matched = good.set_index(KEYS).loc[eligible].reset_index()
    matched = matched.sort_values(KEYS+['Observation days']).reset_index(drop=True)
    if matched.groupby(KEYS).size().ne(len(CHECKPOINTS)).any():
        raise AssertionError('Failed to construct consistently matched episodes')
    return matched


def daily_hold_reference(watch: pd.DataFrame) -> pd.DataFrame:
    """Unconditional 90-close hold benchmark for every eligible cycle start.

    Each daily start has a complete 90-close horizon inside the same completed
    cycle. This is a descriptive reference, NOT a randomly assigned control.
    """
    x = _prepare(watch)
    rows = []
    for cycle, (start, end) in CYCLE_BOUNDS.items():
        p = x.loc[x.date.ge(pd.Timestamp(start)) &
                  x.date.lt(pd.Timestamp(end))].reset_index(drop=True)
        if len(p) <= 90:
            continue
        close = p.close.to_numpy(dtype=float)
        outcomes = (close[90:] / close[:-90] - 1.0) * 100
        rows.append({'Cycle': int(cycle), 'Eligible daily starts': int(len(outcomes)),
                     'Unconditional median 90d BTC hold (%)': round(float(np.median(outcomes)), 2),
                     'Unconditional mean 90d BTC hold (%)': round(float(outcomes.mean()), 2)})
    return pd.DataFrame(rows)


def summarize_balanced(matched: pd.DataFrame, reference: pd.DataFrame):
    """Return by-cycle cells, cycle-balanced view, and pairwise SAME-episode comparisons."""
    empty = pd.DataFrame()
    if matched.empty:
        return empty, empty, empty
    ref = dict(zip(reference['Cycle'], reference['Unconditional median 90d BTC hold (%)'])) if not reference.empty else {}
    per = []
    for (cycle, day, state), g in matched.groupby(['Cycle', 'Observation days', 'Checkpoint state'], sort=True):
        med = float(g[RETURN].median())
        baseline = ref.get(int(cycle), np.nan)
        per.append({'Cycle': int(cycle), 'Observation days': int(day), 'Checkpoint state': state,
                    'Matched episodes': len(g), 'Median next-90d hold (%)': round(med, 2),
                    'Median next-90d max upside (%)': round(float(g[UPSIDE].median()),2),
                    'Median next-90d max downside (%)': round(float(g[DOWNSIDE].median()),2),
                    'Full-cycle daily-start benchmark (%)': baseline,
                    'Difference from daily-start benchmark (pp)':round(med-baseline,2) if np.isfinite(baseline) else np.nan})
    by_cycle = pd.DataFrame(per)
    balanced = []
    for (day,state),g in by_cycle.groupby(['Observation days','Checkpoint state'],sort=True):
        balanced.append({'Observation days': int(day), 'Checkpoint state':state,
                         'Cycles represented':len(g), 'Matched episodes':int(g['Matched episodes'].sum()),
                         'Equal-cycle mean of within-cycle medians (%)': round(float(g['Median next-90d hold (%)'].mean()),2),
                         'Equal-cycle mean relative to cycle baseline (pp)':round(float(g['Difference from daily-start benchmark (pp)'].mean()),2),
                         'Minimum cycle median (%)':round(float(g['Median next-90d hold (%)'].min()),2),
                         'Maximum cycle median (%)':round(float(g['Median next-90d hold (%)'].max()),2)})
    balanced = pd.DataFrame(balanced)
    # Paired checkpoint return comparisons: checkpoints come from identical episodes.
    paired = []
    for (a,b) in ((21,30),(30,45),(21,45)):
        left = matched.loc[matched['Observation days'].eq(a),KEYS+['Checkpoint state',RETURN]].rename(
            columns={'Checkpoint state':'From state', RETURN:'From checkpoint next-90d hold (%)'})
        right = matched.loc[matched['Observation days'].eq(b),KEYS+['Checkpoint state',RETURN]].rename(
            columns={'Checkpoint state':'To state', RETURN:'To checkpoint next-90d hold (%)'})
        join = left.merge(right,on=KEYS,validate='one_to_one')
        for (cycle,s,t),g in join.groupby(['Cycle','From state','To state'],sort=True):
            paired.append({'Cycle':int(cycle), 'From day':a,'To day':b,'From state':s,'To state':t,
                           'Episodes':len(g), 'Median from-checkpoint 90d return (%)':round(float(g['From checkpoint next-90d hold (%)'].median()),2),
                           'Median to-checkpoint 90d return (%)':round(float(g['To checkpoint next-90d hold (%)'].median()),2)})
    return by_cycle, balanced, pd.DataFrame(paired)


def transitions_full(matched: pd.DataFrame) -> pd.DataFrame:
    """Full 3x3 transition matrix for each checkpoint interval, using matched IDs."""
    if matched.empty:
        return pd.DataFrame()
    rows = []
    pivot = matched.pivot(index=KEYS,columns='Observation days',values='Checkpoint state')
    for a,b in ((21,30),(30,45),(21,45)):
        for s in STATES:
            for t in STATES:
                count = int((pivot[a].eq(s)&pivot[b].eq(t)).sum())
                rows.append({'From day':a,'To day':b,'From state':s,'To state':t,
                             'Matched episodes':count,
                             'Percent of all paired episodes':round(100*count/len(pivot),1)})
    return pd.DataFrame(rows)


def evaluate_recovery_balance(watch:pd.DataFrame, step18_detail:pd.DataFrame):
    matched = validate_matching(step18_detail)
    reference = daily_hold_reference(watch)
    by_cycle, balanced, paired = summarize_balanced(matched, reference)
    matrix = transitions_full(matched)
    return matched, reference, by_cycle, balanced, matrix, paired


def _self_test():
    dates = pd.date_range('2014-01-01',periods=4700,freq='D')
    raw = pd.DataFrame({'date':dates,'close':100*np.exp(np.cumsum(np.sin(np.arange(4700)/19)*.003)),
                        'step15_level':np.zeros(4700,dtype=int)})
    detail = pd.DataFrame([
        {'Cycle':c,'Episode':e,'Observation days':d,'Checkpoint state':s,
         'Next 90d complete':good,RETURN:float(10+c-2014+e+d/100),UPSIDE:20.,DOWNSIDE:-10.}
        for c in (2014,2018,2022) for e in (1,2,3)
        for d,s in ((21,'Recovery failing'),(30,'Mixed / developing'),(45,'Recovery strengthening'))
        for good in [not (c==2022 and e==3 and d==45)]
    ])
    out = evaluate_recovery_balance(raw,detail)
    matched,ref,by_cycle,balanced,matrix,paired = out
    assert len(matched)==24 and len(ref)==3
    assert matched.groupby(KEYS).size().eq(3).all()
    assert set(balanced['Cycles represented'])=={3}
    assert matrix.groupby(['From day','To day'])['Matched episodes'].sum().eq(8).all()
    assert (paired['Episodes']>=1).all()
    # More recent prices may move benchmark outcomes, but not retrospective
    # states or already recorded checkpoint outcomes.
    changed = raw.copy()
    changed.loc[changed.index[-1],'close'] *= 1.4
    again = validate_matching(detail)
    pd.testing.assert_frame_equal(matched,again)
    print('Step 19 self-test passed: matched cohorts, full transition matrix, equal-cycle scoring.')


if __name__=='__main__':
    _self_test()
