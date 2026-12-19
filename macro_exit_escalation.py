"""Phase 9K Step 10 — retrospective escalation and tier-outcome diagnostics.

Read-only research on the fixed Step 9 severity series. State and initial warning
are computed in Step 9 from point-in-time candles. ALL forward paths, completed
cycle peaks, and later escalations in this module are hindsight evaluation labels;
none feed back into signals. Not a trading strategy or probability estimate.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from macro_exit_validation import CYCLE_BOUNDS

LEVELS = ('No watch', 'Early caution', 'Persistent deterioration', 'Elevated exit watch')
HORIZONS = (7, 30, 90)


def _check(x: pd.DataFrame) -> pd.DataFrame:
    needed = {'date', 'close', 'step9_severity', 'step9_state'}
    missing = needed - set(x.columns)
    if missing:
        raise ValueError('Step 10 missing Step 9 fields: ' + ', '.join(sorted(missing)))
    df = x.sort_values('date').reset_index(drop=True).copy()
    df['date'] = pd.to_datetime(df.date, utc=True).dt.tz_localize(None)
    if df.empty or df.date.duplicated().any() or not df.date.diff().dropna().eq(pd.Timedelta(days=1)).all():
        raise ValueError('Step 10 requires unique contiguous daily candles')
    df['close'] = pd.to_numeric(df.close, errors='coerce')
    if df.close.le(0).any() or not np.isfinite(df.close).all():
        raise ValueError('Step 10 requires finite positive closes')
    severity = pd.to_numeric(df.step9_severity, errors='coerce')
    if severity.isna().any() or not severity.isin((0, 1, 2, 3)).all():
        raise ValueError('Step 10 requires integer severity states 0–3')
    df['step9_severity'] = severity.astype(int)
    if not (df.step9_state.astype(str).to_numpy() == np.asarray(LEVELS)[severity.astype(int).to_numpy()]).all():
        raise ValueError('Step 10 inconsistent state/severity labels')
    return df


def _events(segment: pd.DataFrame, cycle: int, *, full_dates: bool = False) -> pd.DataFrame:
    """Each consecutive nonzero interval is one episode, counted once.

    A higher tier inside the episode counts as escalation rather than a new
    independent watch. Split at completed cycle boundaries for honest scoring.
    No future observations enter the episode's starting level or start date.
    """
    sev = segment.step9_severity.to_numpy(dtype=int)
    close = segment.close.to_numpy(dtype=float)
    dates = segment.date.reset_index(drop=True)
    starts = np.flatnonzero((sev > 0) & ~np.r_[False, sev[:-1] > 0])
    # Each episode ends at the next zero-severity day.
    rows = []
    for idx in starts:
        stop = idx
        while stop + 1 < len(segment) and sev[stop + 1] > 0:
            stop += 1
        active = sev[idx:stop + 1]
        max_level = int(active.max())
        first_max = int(idx + np.flatnonzero(active == max_level)[0])
        entry_level = int(sev[idx])
        duration = int(stop-idx+1)
        r = {
            'Cycle': cycle,
            'Start date': dates.iloc[idx].date().isoformat(),
            'End date': dates.iloc[stop].date().isoformat(),
            'Entry tier': LEVELS[entry_level],
            'Highest tier': LEVELS[max_level],
            'Escalated': bool(max_level > entry_level),
            'Days to highest tier': first_max - idx if max_level > entry_level else np.nan,
            'Watch duration (days)': duration,
            'Start price ($)': round(float(close[idx]), 2),
            'Start price damage 365d (%)': (
                round(float(segment.observed_365d_drawdown_pct.iloc[idx]), 2)
                if 'observed_365d_drawdown_pct' in segment else np.nan
            ),
            'Episode ended in completed cycle': bool(stop < len(segment) - 1),
        }
        for window in HORIZONS:
            # Require the entire forward window within the SAME completed cycle.
            future = close[idx+1:idx+window+1]
            if len(future) != window:
                r[f'{window}d maximum upside (%)'] = np.nan
                r[f'{window}d maximum downside (%)'] = np.nan
                r[f'{window}d final return (%)'] = np.nan
            else:
                r[f'{window}d maximum upside (%)'] = round(100*(float(future.max())/close[idx]-1),2)
                r[f'{window}d maximum downside (%)'] = round(100*(float(future.min())/close[idx]-1),2)
                r[f'{window}d final return (%)'] = round(100*(float(future[-1])/close[idx]-1),2)
        rows.append(r)
    return pd.DataFrame(rows)


def evaluate_escalation(watches: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Return completed-cycle episode rows, one row per cycle, and tier outcomes.

    Forward outcomes and escalation completion are known *after* warning onset.
    Report them as retrospective analysis, never as live warnings.
    """
    x = _check(watches)
    episodes = []
    summaries = []
    for cycle, (begin, finish) in CYCLE_BOUNDS.items():
        start, end = pd.Timestamp(begin), pd.Timestamp(finish)
        if x.date.iloc[0] > start or x.date.iloc[-1] < end - pd.Timedelta(days=1):
            continue
        c = x.loc[x.date.ge(start) & x.date.lt(end)].reset_index(drop=True)
        if c.empty:
            continue
        ep = _events(c, cycle)
        if not ep.empty:
            ep['Peak date (hindsight)'] = c.date.iloc[int(c.close.idxmax())].date().isoformat()
            peak = pd.Timestamp(ep['Peak date (hindsight)'].iloc[0])
            ep['Start lead to peak (days)'] = (peak - pd.to_datetime(ep['Start date'])).dt.days
            ep['Peak window'] = np.select(
                [ep['Start lead to peak (days)'].gt(180),
                 ep['Start lead to peak (days)'].between(0,180),
                 ep['Start lead to peak (days)'].lt(0)],
                ['>180d before peak', 'Within 180d before peak', 'After peak'], default='Unknown'
            )
            episodes.append(ep)
        sev = c.step9_severity.to_numpy(dtype=int)
        trans = np.r_[sev[0], sev[1:]] - np.r_[0, sev[:-1]]
        zero_to_watch = int(((sev > 0) & ~np.r_[False, sev[:-1] > 0]).sum())
        decrease = int((trans < 0).sum())
        increases = int((trans > 0).sum())
        entries = len(ep)
        escalated = int(ep.Escalated.sum()) if entries else 0
        peak_date = c.date.iloc[int(c.close.idxmax())]
        near_ep = ep[ep['Peak window'].eq('Within 180d before peak')] if entries else pd.DataFrame()
        summaries.append({
            'Cycle': cycle,
            'Peak date (hindsight)': peak_date.date().isoformat(),
            'Watch episodes': entries,
            'Episodes escalated': escalated,
            'Episodes faded without escalation': int(entries - escalated),
            'Escalation rate (%)': round(100*escalated/entries,1) if entries else np.nan,
            'Severity increases (daily)': increases,
            'Severity decreases (daily)': decrease,
            'Days Early caution': int((sev == 1).sum()),
            'Days Persistent deterioration': int((sev == 2).sum()),
            'Days Elevated exit watch': int((sev == 3).sum()),
            'First 180d watch episodes': len(near_ep),
            'Nearest 180d watch lead (days)': int(near_ep['Start lead to peak (days)'].min()) if len(near_ep) else np.nan,
        })
    event_df = pd.concat(episodes, ignore_index=True) if episodes else pd.DataFrame()
    cycle_df = pd.DataFrame(summaries)
    if event_df.empty:
        return event_df, cycle_df, pd.DataFrame()
    # Grouping by highest attained tier is HINDSIGHT, for diagnostics only.
    tier_df = event_df.groupby('Highest tier', sort=False).agg(**{
        'Episodes': ('Start date','count'),
        'Escalated episodes': ('Escalated','sum'),
        'Median watch duration (days)': ('Watch duration (days)','median'),
        'Median 30d maximum upside (%)': ('30d maximum upside (%)','median'),
        'Median 30d maximum downside (%)': ('30d maximum downside (%)','median'),
        'Median 90d maximum upside (%)': ('90d maximum upside (%)','median'),
        'Median 90d maximum downside (%)': ('90d maximum downside (%)','median'),
    }).reset_index()
    tier_df['Escalation rate (%)'] = (100*tier_df['Escalated episodes']/tier_df['Episodes']).round(1)
    tier_df['Incomplete 90d follow-ups'] = event_df.groupby('Highest tier')['90d final return (%)'].apply(lambda s:int(s.isna().sum())).reindex(tier_df['Highest tier']).to_numpy()
    return event_df, cycle_df, tier_df


def latest_transition_history(watches: pd.DataFrame, count: int = 25) -> pd.DataFrame:
    """Recent point-in-time state changes; not hindsight predictions."""
    x = _check(watches)
    n = x.step9_severity.to_numpy(dtype=int)
    changed = np.flatnonzero(n != np.r_[0, n[:-1]])
    rows = []
    for j in changed[-count:][::-1]:
        prev = int(n[j-1]) if j else 0
        rows.append({'Date': x.date.iloc[j].date().isoformat(),
                     'From': LEVELS[prev], 'To': LEVELS[int(n[j])],
                     'Change': 'Escalation' if int(n[j]) > prev else 'De-escalation',
                     'BTC close ($)': round(float(x.close.iloc[j]),2)})
    return pd.DataFrame(rows)


def self_test():
    # Construct deterministic disjoint episodes with tier escalations and fade-outs.
    dates = pd.date_range('2014-11-04', '2026-11-03', freq='D')
    n = len(dates)
    severities = np.zeros(n,dtype=int)
    severities[800:803] = 1
    severities[803:809] = 2
    severities[809:812] = 3
    severities[1050:1054] = 1
    severities[2600:2604] = 1
    severities[2604:2611] = 2
    severities[3650:3657] = 1
    severities[3657:3663] = 3
    frame = pd.DataFrame({'date':dates, 'close':300+np.arange(n)*.12,
        'step9_severity':severities,
        'step9_state':np.array(LEVELS,dtype=object)[severities],
        'observed_365d_drawdown_pct':np.zeros(n)})
    ev,cyc,tier = evaluate_escalation(frame)
    assert len(cyc) == 3 and not ev.empty and not tier.empty
    assert ev['Escalated'].any() and (~ev['Escalated']).any()
    assert (ev['Watch duration (days)'] > 0).all()
    assert all(ev['30d maximum downside (%)'].ge(0).fillna(True))  # monotonic synthetic prices
    history = latest_transition_history(frame)
    assert not history.empty
    prefix=frame.iloc[:3000]
    old=latest_transition_history(prefix, count=100)
    earlier=history.loc[history.Date.le(prefix.date.iloc[-1].date().isoformat())]
    # Later observations cannot alter the earlier event series.
    assert earlier[['Date','From','To']].reset_index(drop=True).equals(old[['Date','From','To']].reset_index(drop=True))
    # Cycle 2014 starts at 2014-11-04; only completed cycles are evaluated.
    amended=frame.copy(); amended.loc[n-1,'close']*=2
    lhs=latest_transition_history(frame).iloc[1:]
    rhs=latest_transition_history(amended).iloc[1:]
    assert lhs.equals(rhs)
    print('PHASE_9K_STEP10_SELF_TEST: PASS')

if __name__ == '__main__':
    self_test()
