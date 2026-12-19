"""Phase 9K Step 17 — read-only post-warning recovery-strength research.

All checkpoint features use prices at/before observation day; subsequent
90-day outcomes are used only as retrospective scoring labels. Distinct warning
anchors are reused from Step 16 unchanged. No Supabase writes or trades.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from macro_exit_validation import CYCLE_BOUNDS

CHECKPOINTS = (7, 14, 30)


def _prepare(watch: pd.DataFrame) -> pd.DataFrame:
    required = {'date', 'close', 'step15_level'}
    if not required.issubset(watch.columns):
        raise ValueError(f'Step 17 missing columns: {sorted(required-set(watch.columns))}')
    x = watch.sort_values('date').copy().reset_index(drop=True)
    x['date'] = pd.to_datetime(x.date, utc=True).dt.tz_localize(None)
    if x.empty or x.date.duplicated().any() or not x.date.diff().dropna().eq(pd.Timedelta(days=1)).all():
        raise ValueError('Step 17 expects unique contiguous completed daily candles')
    c = pd.to_numeric(x.close, errors='coerce')
    if not np.isfinite(c).all() or (c <= 0).any():
        raise ValueError('Step 17 expects strictly positive finite closes')
    x['close'] = c
    x['step17_sma30'] = c.rolling(30, min_periods=30).mean()
    x['step17_sma90'] = c.rolling(90, min_periods=90).mean()
    return x


def checkpoint_observations(watch: pd.DataFrame, step16_episodes: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Observe each episode 7/14/30 days after its first warning.

    Features are point-in-time as of the checkpoint close, while targets are
    separate future 90-close windows. Drop cases crossing completed-cycle end.
    Late cases remain visible as 'Pending' without fabricated outcomes.
    """
    x = _prepare(watch)
    if step16_episodes is None or step16_episodes.empty:
        return pd.DataFrame(), pd.DataFrame()
    rows = []
    for _, ev in step16_episodes.iterrows():
        cycle = int(ev['Cycle'])
        begin, end = CYCLE_BOUNDS[cycle]
        part = x.loc[x.date.ge(pd.Timestamp(begin)) & x.date.lt(pd.Timestamp(end))].reset_index(drop=True)
        date = pd.Timestamp(ev['First warning date'])
        pos = part.index[part.date.eq(date)]
        if len(pos) != 1:
            raise ValueError('Step 17 first-warning anchor missing in cycle')
        i = int(pos[0])
        start_price = float(part.close.iloc[i])
        for horizon in CHECKPOINTS:
            j = i + horizon
            if j >= len(part):
                continue
            observed = part.iloc[i:j+1]  # exclusively observed candles
            at = part.iloc[j]
            checkpoint_price = float(at.close)
            sma30 = float(at.step17_sma30)
            sma90 = float(at.step17_sma90)
            reclaim30 = checkpoint_price >= sma30 if np.isfinite(sma30) else False
            reclaim90 = checkpoint_price >= sma90 if np.isfinite(sma90) else False
            mid = max(i, j-7)
            pre = part.iloc[max(i,mid-7):mid]
            last = part.iloc[mid:j+1]
            higher_low = (len(pre) >= 3 and len(last) >= 3 and
                          float(last.close.min()) > float(pre.close.min()))
            # Attempted rally followed by retreat: at least +5% over first close
            # within observed period, but ended at least 3% below observed max.
            rally_high = float(observed.close.max())
            failed_rally = (rally_high >= start_price*1.05 and checkpoint_price <= rally_high*.97)
            active_fraction = float(observed.step15_level.iloc[1:].gt(0).mean())
            price_change = 100*(checkpoint_price/start_price-1)
            # Explicitly interpretable descriptive context, not a probability.
            if reclaim90 and higher_low and not failed_rally:
                state = 'Recovery strengthening'
            elif (not reclaim30 and (failed_rally or not higher_low) and
                  price_change < -5 and active_fraction >= .5):
                state = 'Recovery failing'
            else:
                state = 'Mixed / developing'
            future = part.close.iloc[j+1:j+91]
            complete = len(future) == 90
            row = {
                'Cycle': cycle, 'Episode': int(ev['Episode']),
                'First warning date': date.date().isoformat(),
                'Observation days': horizon,
                'Observation date': at.date.date().isoformat(),
                'Checkpoint state': state,
                'Price change since warning (%)': round(price_change,2),
                'Reclaimed SMA30': bool(reclaim30),
                'Reclaimed SMA90': bool(reclaim90),
                'Higher recent low': bool(higher_low),
                'Failed rally observed': bool(failed_rally),
                'Warning active days (%)': round(100*active_fraction,1),
                'Next 90d complete': bool(complete),
                'Next 90d final return (%)': round(100*(float(future.iloc[-1])/checkpoint_price-1),2) if complete else np.nan,
                'Next 90d maximum upside (%)': round(100*(float(future.max())/checkpoint_price-1),2) if complete else np.nan,
                'Next 90d maximum downside (%)': round(100*(float(future.min())/checkpoint_price-1),2) if complete else np.nan,
                'Next 90d sustained downside proxy': (bool(float(future.min()) <= checkpoint_price*.8 and
                                                     float(future.iloc[-1]) <= checkpoint_price*.9) if complete else pd.NA),
            }
            rows.append(row)
    detail = pd.DataFrame(rows)
    if detail.empty:
        return detail, pd.DataFrame()
    completed = detail.loc[detail['Next 90d complete']]
    summary = []
    for (horizon, state), grp in detail.groupby(['Observation days','Checkpoint state'],sort=True):
        scores = completed.loc[(completed['Observation days']==horizon) & (completed['Checkpoint state']==state)]
        summary.append({
            'Observation days': int(horizon), 'Checkpoint state': state,
            'Observed episodes': len(grp), 'Complete 90d outcomes': len(scores),
            'Cycles represented': int(scores.Cycle.nunique()),
            'Median next-90d final return (%)': round(float(scores['Next 90d final return (%)'].median()),2) if len(scores) else np.nan,
            'Median next-90d max upside (%)': round(float(scores['Next 90d maximum upside (%)'].median()),2) if len(scores) else np.nan,
            'Median next-90d max downside (%)': round(float(scores['Next 90d maximum downside (%)'].median()),2) if len(scores) else np.nan,
            'Sustained downside cases': int(scores['Next 90d sustained downside proxy'].eq(True).sum()),
        })
    return detail, pd.DataFrame(summary)


def _self_test():
    from macro_exit_regime import build_regime_context
    from macro_exit_transition import build_transition_audit
    from macro_exit_bear_stages import build_bear_stages
    from macro_exit_episode_research import build_early_episode_levels
    from macro_exit_episode_outcomes import evaluate_first_warning_paths
    rng = np.random.default_rng(21)
    n = 3400
    raw = pd.DataFrame({'date':pd.date_range('2014-01-01', periods=n),
                        'close':100*np.exp(np.cumsum(rng.normal(.0004,.028,n)))})
    def build(src):
        return build_early_episode_levels(build_bear_stages(build_transition_audit(build_regime_context(src))))
    original = build(raw)
    episodes, _ = evaluate_first_warning_paths(original)
    detail, summary = checkpoint_observations(original, episodes)
    assert isinstance(detail,pd.DataFrame) and isinstance(summary,pd.DataFrame)
    if not detail.empty:
        assert detail['Observation days'].isin(CHECKPOINTS).all()
        assert detail['Checkpoint state'].isin(['Recovery strengthening','Recovery failing','Mixed / developing']).all()
        assert detail['Next 90d complete'].ge(0).all()
        assert detail.loc[~detail['Next 90d complete'],'Next 90d final return (%)'].isna().all()
    # Mutation strictly after one checkpoint must not affect its features.
    if len(detail):
        sample = detail.iloc[0]
        later = raw.copy()
        date = pd.Timestamp(sample['Observation date'])
        ix = later.index[later.date.eq(date + pd.Timedelta(days=4))]
        if len(ix):
            later.loc[ix[0],'close'] *= 1.8
            changed = build(later)
            # Keep anchored episode fixed to test point-in-time checkpoint.
            rerun,_ = checkpoint_observations(changed, episodes)
            key = ((rerun.Cycle==sample.Cycle) & (rerun.Episode==sample.Episode) &
                   (rerun['Observation days']==sample['Observation days']))
            match = rerun.loc[key]
            assert len(match)==1
            for name in ('Checkpoint state','Price change since warning (%)','Reclaimed SMA30',
                         'Reclaimed SMA90','Higher recent low','Failed rally observed','Warning active days (%)'):
                assert match.iloc[0][name] == sample[name], f'Future leaked into {name}'
    print('Step 17 self-test passed')


if __name__ == '__main__':
    _self_test()
