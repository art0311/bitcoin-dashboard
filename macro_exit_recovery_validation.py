"""Phase 9K Step 18: read-only recovery checkpoint timing/stability research.

Classifications use completed closes through each checkpoint. Forward 90d
performance is retrospective, not a live signal or forecast. Episode anchors
come unchanged from Step 16. No external I/O, database writes or trades.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from macro_exit_validation import CYCLE_BOUNDS
from macro_exit_recovery_intelligence import _prepare, checkpoint_observations

CHECKPOINTS_18 = (21, 30, 45)
STATES_18 = ('Recovery strengthening', 'Recovery failing', 'Mixed / developing')


def evaluate_recovery_checkpoint_timing(watch: pd.DataFrame, episodes: pd.DataFrame):
    """Return checkpoint observations, per-cycle outcomes, aggregate outcomes,
    and within-episode state-transition summary for days 21/30/45.

    Every row is scored from the checkpoint close onward (90 later closes);
    incomplete windows are excluded from return/outcome medians.
    """
    x = _prepare(watch)
    cols = ['Cycle', 'Episode', 'First warning date', 'Observation days',
            'Observation date', 'Checkpoint state', 'Price change since warning (%)',
            'Reclaimed SMA30', 'Reclaimed SMA90', 'Higher recent low',
            'Failed rally observed', 'Warning active days (%)',
            'Next 90d complete', 'Next 90d final return (%)',
            'Next 90d maximum upside (%)', 'Next 90d maximum downside (%)',
            'Next 90d sustained downside proxy']
    if episodes is None or episodes.empty:
        return pd.DataFrame(columns=cols), pd.DataFrame(), pd.DataFrame(), pd.DataFrame()
    rows = []
    for _, event in episodes.iterrows():
        cycle = int(event['Cycle'])
        if cycle not in CYCLE_BOUNDS:
            raise ValueError(f'Unknown completed cycle {cycle}')
        start, end = CYCLE_BOUNDS[cycle]
        part = x.loc[x.date.ge(pd.Timestamp(start)) & x.date.lt(pd.Timestamp(end))].reset_index(drop=True)
        anchor = pd.Timestamp(event['First warning date'])
        indices = part.index[part.date.eq(anchor)]
        if len(indices) != 1:
            raise ValueError('Step 18: missing unique original first-warning anchor')
        i = int(indices[0])
        start_price = float(part.close.iloc[i])
        for horizon in CHECKPOINTS_18:
            j = i + horizon
            if j >= len(part):
                continue
            observed = part.iloc[i:j+1]
            at = part.iloc[j]
            price = float(at.close)
            sma30 = float(at.step17_sma30) if pd.notna(at.step17_sma30) else np.nan
            sma90 = float(at.step17_sma90) if pd.notna(at.step17_sma90) else np.nan
            reclaim30 = bool(price >= sma30) if np.isfinite(sma30) else False
            reclaim90 = bool(price >= sma90) if np.isfinite(sma90) else False
            middle = max(i, j-7)
            prev = part.iloc[max(i,middle-7):middle]
            tail = part.iloc[middle:j+1]
            higher_low = bool(len(prev)>=3 and len(tail)>=3 and float(tail.close.min())>float(prev.close.min()))
            local_peak = float(observed.close.max())
            failed_rally = bool(local_peak >= 1.05*start_price and price <= .97*local_peak)
            active_fraction = float(observed.step15_level.iloc[1:].gt(0).mean())
            change = 100*(price/start_price-1)
            # Deliberately identical to Step 17; checked in self-test.
            if reclaim90 and higher_low and not failed_rally:
                state = 'Recovery strengthening'
            elif (not reclaim30 and (failed_rally or not higher_low) and
                  change < -5 and active_fraction >= .5):
                state = 'Recovery failing'
            else:
                state = 'Mixed / developing'
            future = part.close.iloc[j+1:j+91]
            complete = len(future)==90
            rows.append({
                'Cycle':cycle, 'Episode':int(event['Episode']),
                'First warning date': anchor.date().isoformat(),
                'Observation days': horizon,
                'Observation date': at.date.date().isoformat(),
                'Checkpoint state':state,
                'Price change since warning (%)':round(change,2),
                'Reclaimed SMA30':reclaim30, 'Reclaimed SMA90':reclaim90,
                'Higher recent low':higher_low, 'Failed rally observed':failed_rally,
                'Warning active days (%)':round(100*active_fraction,1),
                'Next 90d complete':complete,
                'Next 90d final return (%)': round(100*(float(future.iloc[-1])/price-1),2) if complete else np.nan,
                'Next 90d maximum upside (%)': round(100*(float(future.max())/price-1),2) if complete else np.nan,
                'Next 90d maximum downside (%)': round(100*(float(future.min())/price-1),2) if complete else np.nan,
                'Next 90d sustained downside proxy':bool(float(future.min())<=.8*price and float(future.iloc[-1])<=.9*price) if complete else pd.NA,
            })
    detail = pd.DataFrame(rows, columns=cols)
    if detail.empty:
        return detail, pd.DataFrame(), pd.DataFrame(), pd.DataFrame()

    def summarize(group, cycle=None):
        complete = group.loc[group['Next 90d complete']]
        def median(name):
            return round(float(complete[name].median()),2) if len(complete) else np.nan
        return {
            **({'Cycle':int(cycle)} if cycle is not None else {}),
            'Observation days':int(group['Observation days'].iloc[0]),
            'Checkpoint state':str(group['Checkpoint state'].iloc[0]),
            'Episodes observed':len(group),
            'Complete 90d paths':len(complete),
            'Cycles represented':int(complete.Cycle.nunique()),
            'Median final 90d BTC return (%)':median('Next 90d final return (%)'),
            'Median max 90d upside (%)':median('Next 90d maximum upside (%)'),
            'Median max 90d downside (%)':median('Next 90d maximum downside (%)'),
            'Sustained downside cases':int(complete['Next 90d sustained downside proxy'].eq(True).sum()),
        }
    by_cycle = pd.DataFrame([summarize(g,cyc) for (cyc,_,_),g in detail.groupby(['Cycle','Observation days','Checkpoint state'],sort=True)])
    aggregate = pd.DataFrame([summarize(g) for (_, _),g in detail.groupby(['Observation days','Checkpoint state'],sort=True)])

    # Transition counts are matched on one fixed episode ID and never use future
    # results as inputs to earlier states.
    lookup = {(int(r.Cycle),int(r.Episode),int(r['Observation days'])): r['Checkpoint state']
              for _,r in detail.iterrows()}
    transition_rows=[]
    for a,b in ((21,30),(30,45),(21,45)):
        paired = []
        for (cycle,episode,h),state in lookup.items():
            if h == a and (cycle,episode,b) in lookup:
                paired.append((cycle,state,lookup[(cycle,episode,b)]))
        for cycle in sorted(set(c for c,_,_ in paired)):
            group=[(s,t) for c,s,t in paired if c==cycle]
            transition_rows.append({'Cycle':cycle,'From day':a,'To day':b,
                'Episodes paired':len(group),'Same state':sum(s==t for s,t in group),
                'Changed state':sum(s!=t for s,t in group),
                'Failing → Strengthening':sum(s=='Recovery failing' and t=='Recovery strengthening' for s,t in group),
                'Strengthening → Failing':sum(s=='Recovery strengthening' and t=='Recovery failing' for s,t in group)})
    transition = pd.DataFrame(transition_rows)
    return detail, by_cycle, aggregate, transition


def test_step17_consistency(watch:pd.DataFrame, episodes:pd.DataFrame) -> bool:
    """Validate that the Step 18 day-30 logic reproduces Step 17 exactly."""
    original,_ = checkpoint_observations(watch,episodes)
    updated,_,_,_ = evaluate_recovery_checkpoint_timing(watch,episodes)
    if original.empty or updated.empty:
        return True
    prior = original.loc[original['Observation days'].eq(30)]
    newer = updated.loc[updated['Observation days'].eq(30)]
    cols = ['Cycle','Episode','Checkpoint state','Reclaimed SMA30','Reclaimed SMA90',
            'Higher recent low','Failed rally observed','Warning active days (%)',
            'Price change since warning (%)','Next 90d complete','Next 90d final return (%)']
    a=prior[cols].sort_values(['Cycle','Episode']).reset_index(drop=True)
    b=newer[cols].sort_values(['Cycle','Episode']).reset_index(drop=True)
    pd.testing.assert_frame_equal(a,b,check_dtype=False)
    return True


def _self_test():
    from macro_exit_regime import build_regime_context
    from macro_exit_transition import build_transition_audit
    from macro_exit_bear_stages import build_bear_stages
    from macro_exit_episode_research import build_early_episode_levels
    from macro_exit_episode_outcomes import evaluate_first_warning_paths
    rng=np.random.default_rng(190)
    n=3600
    raw=pd.DataFrame({'date':pd.date_range('2014-01-01',periods=n),
        'close':100*np.exp(np.cumsum(rng.normal(.0004,.02,n)))})
    def build(data):
        return build_early_episode_levels(build_bear_stages(build_transition_audit(build_regime_context(data))))
    watch=build(raw)
    episodes,_=evaluate_first_warning_paths(watch)
    d,cycles,agg,trans=evaluate_recovery_checkpoint_timing(watch,episodes)
    assert not d.empty
    assert set(d['Observation days']).issubset(set(CHECKPOINTS_18))
    assert d['Checkpoint state'].isin(STATES_18).all()
    assert d.loc[~d['Next 90d complete'],'Next 90d final return (%)'].isna().all()
    assert test_step17_consistency(watch,episodes)
    # Mutation after checkpoint cannot change classification at that checkpoint.
    sample=d.iloc[0]
    modified=raw.copy()
    later_date=pd.Timestamp(sample['Observation date'])+pd.Timedelta(days=4)
    indexes=modified.index[modified.date.eq(later_date)]
    if len(indexes):
        modified.loc[indexes[0],'close']*=1.9
        changed=build(modified)
        d2,_,_,_=evaluate_recovery_checkpoint_timing(changed,episodes)
        key=(d2.Cycle.eq(sample.Cycle)&d2.Episode.eq(sample.Episode)&d2['Observation days'].eq(sample['Observation days']))
        row=d2.loc[key].iloc[0]
        for col in ('Checkpoint state','Reclaimed SMA30','Reclaimed SMA90','Higher recent low',
                    'Failed rally observed','Warning active days (%)','Price change since warning (%)'):
            assert row[col]==sample[col],col
    print('Step 18 self-test passed')

if __name__=='__main__':
    _self_test()
