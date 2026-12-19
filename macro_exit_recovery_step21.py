"""Phase 9K / Step 21: FROZEN 30-close recovery-model prospective shadow audit.

Read only. Never writes, schedules, executes trades, or issues a dated forecast.
The underlying Step 15 warning levels and Step 17 recovery rules are unchanged.
Only point-in-time candles are eligible for the classifier. Retrospective 90d
outcomes are not evaluated here and cannot influence the shadow classification.
"""
from __future__ import annotations

import hashlib
import json
from datetime import timedelta

import numpy as np
import pandas as pd
from macro_exit_recovery_intelligence import _prepare

VERSION = 'research_recovery_day30_v1'
OBSERVATION_DAYS = 30
QUIET_DAYS = 30
OUTCOME_DAYS = 90
STATES = ('Recovery failing', 'Mixed / developing', 'Recovery strengthening')


def observed_episode_anchors(watch: pd.DataFrame, quiet_days: int = QUIET_DAYS) -> pd.DataFrame:
    """Replay a prospective state machine through completed daily candles.

    A new anchor is recorded immediately on the first warning after >=quiet_days
    consecutive zero-warning candles (or at the start of available history).
    The active episode *cannot* become eligible for another anchor until a run
    of quiet_days zero-warning candles has been observed. No future candle is
    consulted to create an earlier anchor. No retrospective peak/cycle boundaries.
    """
    if quiet_days < 1:
        raise ValueError('quiet_days must be positive')
    x = _prepare(watch)
    hits = x.step15_level.to_numpy(dtype=int)
    if np.any((hits < 0) | (hits > 3)):
        raise ValueError('Unexpected Step 15 warning severity')
    open_episode = False
    zeros = 0
    anchors = []
    for i, level in enumerate(hits):
        if level > 0:
            if not open_episode:
                anchors.append(i)
                open_episode = True
            zeros = 0
        elif open_episode:
            zeros += 1
            if zeros >= quiet_days:
                open_episode = False
                zeros = 0
    rows=[]
    for n, i in enumerate(anchors, 1):
        day = x.date.iloc[i].date().isoformat()
        key_data=f'{VERSION}|BTC|{day}|{QUIET_DAYS}|{OBSERVATION_DAYS}'
        rows.append({'Replay episode':n,'Episode anchor UTC':day,
                     'Anchor candle index':int(i),
                     'Anchor severity':int(hits[i]),
                     'Deterministic record key':hashlib.sha256(key_data.encode()).hexdigest()[:24]})
    return pd.DataFrame(rows,columns=['Replay episode','Episode anchor UTC',
                                     'Anchor candle index','Anchor severity',
                                     'Deterministic record key'])


def classify_frozen_checkpoint(watch: pd.DataFrame, anchor_index: int,
                               observation_days: int = OBSERVATION_DAYS) -> dict:
    """Apply *exact* Step 17 30-day decision logic, no future outcomes.

    Unlike the retrospective Step 17 evaluator, this supports open cycles. The
    caller must supply an episode anchor identified without hindsight.
    """
    x = _prepare(watch)
    i=int(anchor_index)
    j=i+observation_days
    if i<0 or i>=len(x):
        raise ValueError('Invalid episode anchor')
    if observation_days != OBSERVATION_DAYS:
        raise ValueError('Recovery shadow version is frozen at day 30')
    if j>=len(x):
        return {'Status':'PENDING_CHECKPOINT','Observation days':observation_days,
                'Checkpoint UTC':(x.date.iloc[i]+pd.Timedelta(days=observation_days)).date().isoformat(),
                'Candles remaining':j-len(x)+1,'Checkpoint state':None}
    observed=x.iloc[i:j+1]
    at=x.iloc[j]
    first_price=float(x.close.iloc[i])
    current=float(at.close)
    sma30=float(at.step17_sma30)
    sma90=float(at.step17_sma90)
    reclaim30=current >= sma30 if np.isfinite(sma30) else False
    reclaim90=current >= sma90 if np.isfinite(sma90) else False
    mid=max(i,j-7)
    pre=x.iloc[max(i,mid-7):mid]
    last=x.iloc[mid:j+1]
    higher_low=(len(pre)>=3 and len(last)>=3 and
                float(last.close.min()) > float(pre.close.min()))
    peak=float(observed.close.max())
    failed_rally=bool(peak >= first_price*1.05 and current <= peak*.97)
    active_fraction=float(observed.step15_level.iloc[1:].gt(0).mean())
    change_pct=100*(current/first_price-1)
    if reclaim90 and higher_low and not failed_rally:
        state='Recovery strengthening'
    elif (not reclaim30 and (failed_rally or not higher_low) and
          change_pct < -5 and active_fraction >= .5):
        state='Recovery failing'
    else:
        state='Mixed / developing'
    return {'Status':'ELIGIBLE_READ_ONLY','Observation days':observation_days,
            'Checkpoint UTC':at.date.date().isoformat(),
            'Candles remaining':0,'Checkpoint state':state,
            'Reclaimed SMA30':bool(reclaim30),'Reclaimed SMA90':bool(reclaim90),
            'Higher recent low':bool(higher_low),
            'Failed rally observed':bool(failed_rally),
            'Warning active days (%)':round(100*active_fraction,1),
            'Price change since warning (%)':round(change_pct,2)}


def prospective_preview(watch:pd.DataFrame) -> tuple[pd.DataFrame,pd.DataFrame]:
    """Historical replay *preview*, not an issued or backdated prediction."""
    x=_prepare(watch)
    anchors=observed_episode_anchors(x)
    columns=['Field','Value']
    if anchors.empty:
        return pd.DataFrame([('model_kind',VERSION),('status','NO_REPLAY_ANCHOR'),
                             ('write_mode','READ ONLY; NO SUPABASE WRITES')],columns=columns),anchors
    anchor=anchors.iloc[-1]
    outcome=classify_frozen_checkpoint(x,int(anchor['Anchor candle index']))
    recorded_at=x.date.iloc[-1].date().isoformat()
    candidate=[('model_kind',VERSION),('latest_verified_candle_utc',recorded_at),
               ('replay_episode_anchor_utc',anchor['Episode anchor UTC']),
               ('deterministic_key',anchor['Deterministic record key']),
               ('required_checkpoint_utc',outcome['Checkpoint UTC']),
               ('checkpoint_status',outcome['Status']),
               ('replay_checkpoint_state',outcome.get('Checkpoint state') or 'PENDING'),
               ('candles_to_checkpoint',outcome['Candles remaining']),
               ('evaluation_due_utc',str(pd.Timestamp(outcome['Checkpoint UTC'])+pd.Timedelta(days=OUTCOME_DAYS))[:10]),
               ('issuance_status','NOT ISSUED — historical replay only'),
               ('write_mode','READ ONLY — no inserts, updates, secrets or network calls'),
               ('future_live_activation','REQUIRES separate explicit approval and first live anchor after activation')]
    return pd.DataFrame(candidate,columns=columns),anchors.tail(10).drop(columns=['Anchor candle index'])


def chronological_stability(per_cycle:pd.DataFrame) -> pd.DataFrame:
    """Correct Step 20's misleading 'prior' label: strict earlier cycles only.

    No re-fitting; the model was previously studied across all cycles, so these
    comparisons are chronological reports, NOT untouched out-of-sample tests.
    """
    if per_cycle is None or per_cycle.empty:
        return pd.DataFrame()
    rows=[]
    cycles=sorted(int(v) for v in per_cycle.Cycle.unique())
    for target in cycles:
        held=per_cycle.loc[per_cycle.Cycle.eq(target)]
        older=per_cycle.loc[per_cycle.Cycle.lt(target)]
        for state in STATES:
            reference=older.loc[older['Checkpoint state'].eq(state)]
            current=held.loc[held['Checkpoint state'].eq(state)]
            rows.append({'Report cycle':target,'Checkpoint state':state,
                         'Earlier cycles with observations':int(len(reference)),
                         'Earlier equal-cycle mean of medians (%)':
                             round(float(reference['Median all-episode 90d hold (%)'].mean()),2) if len(reference) else np.nan,
                         'Report cycle median (%)':
                             float(current['Median all-episode 90d hold (%)'].iloc[0]) if len(current) else np.nan,
                         'Report cycle episode count':
                             int(current['All completed episodes'].iloc[0]) if len(current) else 0})
    return pd.DataFrame(rows)


def audit_parity(watch:pd.DataFrame, step18_detail:pd.DataFrame) -> pd.DataFrame:
    """Cross-check new live classifier against existing Step 18 on frozen anchors.

    Historical Step 18 anchors may be retrospectively grouped, but this check
    reuses their fixed dates only for calculation parity, not live anchoring.
    """
    x=_prepare(watch)
    details=step18_detail.loc[step18_detail['Observation days'].eq(30)].copy()
    lookup={d.date().isoformat():i for i,d in enumerate(x.date)}
    comparison=[]
    for _,row in details.iterrows():
        at=lookup.get(str(row['First warning date']))
        if at is None:
            continue
        outcome=classify_frozen_checkpoint(x,at)
        comparison.append({'Historical anchor':row['First warning date'],
                           'Step 18 state':row['Checkpoint state'],
                           'Step 21 replay state':outcome.get('Checkpoint state'),
                           'Match':bool(row['Checkpoint state']==outcome.get('Checkpoint state'))})
    return pd.DataFrame(comparison)


def evaluate_step21(watch:pd.DataFrame, step18_detail:pd.DataFrame, per_cycle:pd.DataFrame):
    preview,anchors=prospective_preview(watch)
    chrono=chronological_stability(per_cycle)
    parity=audit_parity(watch,step18_detail)
    if not parity.empty and not parity.Match.all():
        raise AssertionError('Frozen day-30 classification differs from Step 18')
    return preview,anchors,chrono,parity


def _self_test():
    x=pd.DataFrame({'date':pd.date_range('2025-01-01',periods=300),
                    'close':np.linspace(100,120,300),'step15_level':np.zeros(300,dtype=int)})
    x.loc[200:205,'step15_level']=1
    x.loc[220:224,'step15_level']=2   # same episode (only 14 quiet days)
    x.loc[260:270,'step15_level']=1   # new episode (35 quiet days)
    a=observed_episode_anchors(x)
    assert list(a['Anchor candle index'])==[200,260]
    y=x.iloc[:220].copy()
    assert classify_frozen_checkpoint(y,200)['Status']=='PENDING_CHECKPOINT'
    assert classify_frozen_checkpoint(x,200)['Status']=='ELIGIBLE_READ_ONLY'
    modified=x.copy(); modified.loc[298,'close']=1000
    assert classify_frozen_checkpoint(x,200)==classify_frozen_checkpoint(modified,200)
    per=pd.DataFrame([{'Cycle':k,'Checkpoint state':state,
                       'Median all-episode 90d hold (%)':k/100+v,
                       'All completed episodes':3} for k in (2014,2018,2022)
                      for v,state in enumerate(STATES)])
    chk=chronological_stability(per)
    assert chk.loc[chk['Report cycle'].eq(2014),'Earlier cycles with observations'].eq(0).all()
    assert chk.loc[chk['Report cycle'].eq(2018),'Earlier cycles with observations'].eq(1).all()
    assert chk.loc[chk['Report cycle'].eq(2022),'Earlier cycles with observations'].eq(2).all()
    print('Step 21 self-test passed: causal anchors, frozen checkpoint, chronological reports, read-only.')


if __name__=='__main__':
    _self_test()
