"""Phase 9L Step 8 — evidence-driven adaptive timing revision RESEARCH ONLY.

No writes, no forecast issuance, no changes to the archived calendar model. A
revision is a hypothesis, NOT the latest issued forecast. Inputs as-of an
observed candle use no future rows. Three previously examined cycles are not
independent validation.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
import streamlit as st
from macro_adaptive_timing import pair_lags
from macro_adaptive_ledger_view import read_issuances

MODEL = 'research_evidence_revision_v1'
SHIFT_DAYS = 14  # A research perturbation, NOT a fitted or calibrated value.
WAIT_AFTER_ISSUANCE_DAYS = 14
LOOKBACK = 14


def day(value):
    if value is None or pd.isna(value):
        return None
    t = pd.Timestamp(value)
    if t.tzinfo:
        t = t.tz_convert('UTC').tz_localize(None)
    return t.normalize()


def evidence_at(signals: pd.DataFrame, asof):
    """Use only dates <= asof; require enough continuous observed daily history."""
    date = day(asof)
    cols = {'date', 'close', 'recovery_strength', 'accumulation', 'weekly_rsi14'}
    if not cols.issubset(signals.columns):
        raise ValueError('Step 8 requires daily price and existing technical signal columns')
    x = signals.loc[pd.to_datetime(signals.date).le(date)].sort_values('date').copy()
    if x.empty or day(x.date.iloc[-1]) != date or len(x) < 45:
        return None
    if x.date.duplicated().any() or not x.date.diff().dropna().eq(pd.Timedelta(days=1)).all():
        raise ValueError('Step 8 requires unique contiguous completed daily candles')
    for col in ['close', 'recovery_strength', 'accumulation', 'weekly_rsi14']:
        x[col] = pd.to_numeric(x[col], errors='coerce')
    y = x.iloc[-1]
    prior = x.iloc[-1-LOOKBACK]
    if not np.isfinite(x[['close', 'recovery_strength', 'accumulation', 'weekly_rsi14']].tail(45).to_numpy()).all():
        return None
    if y.close <= 0 or prior.close <= 0:
        raise ValueError('Invalid BTC closing price')
    sma30 = x.close.rolling(30, min_periods=30).mean()
    now_sma = float(sma30.iloc[-1])
    earlier_sma = float(sma30.iloc[-1-LOOKBACK])
    if not np.isfinite(now_sma) or not np.isfinite(earlier_sma):
        return None
    recovery_delta = float(y.recovery_strength - prior.recovery_strength)
    return_14 = 100.0 * (float(y.close) / float(prior.close) - 1.0)
    sma_slope = 100.0 * (now_sma / earlier_sma - 1.0)
    # A proposed fixed, simple research rule; no classification trained to peak labels.
    improving = [
        recovery_delta >= 12,
        return_14 >= 6,
        float(y.close) > now_sma and sma_slope > 0,
    ]
    weakening = [
        recovery_delta <= -12,
        return_14 <= -6,
        float(y.close) < now_sma and sma_slope < 0,
    ]
    # Evidence persists over two completed candles: evaluate same conditions on
    # yesterday's data. Because of the rolling condition, this still uses only past.
    prev = evidence_conditions_only(x.iloc[:-1])
    up = sum(improving) >= 2 and prev == 'Improving'
    down = sum(weakening) >= 2 and prev == 'Weakening'
    state = 'Improving' if up else 'Weakening' if down else 'Mixed / unconfirmed'
    return {
        'asof': date, 'state': state,
        'recovery_strength_delta_14': round(recovery_delta, 2),
        'return_14_pct': round(return_14, 2), 'sma30_slope_14_pct': round(sma_slope, 2),
        'above_sma30': bool(y.close > now_sma),
        'improving_votes': sum(improving), 'weakening_votes': sum(weakening),
    }


def evidence_conditions_only(x):
    if len(x) < 45:
        return 'Mixed'
    y, prior = x.iloc[-1], x.iloc[-1-LOOKBACK]
    sma = x.close.rolling(30, min_periods=30).mean()
    cur_sma, old_sma = float(sma.iloc[-1]), float(sma.iloc[-1-LOOKBACK])
    rd = float(y.recovery_strength - prior.recovery_strength)
    r = 100 * (float(y.close) / float(prior.close) - 1)
    slope = 100 * (cur_sma / old_sma - 1)
    up = sum((rd >= 12, r >= 6, y.close > cur_sma and slope > 0))
    down = sum((rd <= -12, r <= -6, y.close < cur_sma and slope < 0))
    return 'Improving' if up >= 2 else 'Weakening' if down >= 2 else 'Mixed'


def propose(record, signals, asof, *, require_prospective=True):
    """Compare a candidate revision to a SAVED baseline without overwriting it.

    As-of must be strictly later than source candle and at least 14 complete
    days after actual issuance when prospective mode is requested.
    """
    asof = day(asof)
    source = day(record['asof_candle_utc'])
    issue = day(record['issued_at_utc'])
    anchor = day(record['predecessor_candle_utc'])
    baseline = day(record['middle_utc'])
    earliest = day(record['earliest_utc'])
    latest = day(record['latest_utc'])
    if not (source and issue and anchor and earliest and baseline and latest):
        raise ValueError('Saved forecast is missing required dates')
    if not earliest <= baseline <= latest:
        raise ValueError('Saved forecast has invalid window dates')
    info = evidence_at(signals, asof)
    enough_new = asof > source and asof >= issue + pd.Timedelta(days=WAIT_AFTER_ISSUANCE_DAYS)
    if require_prospective and not enough_new:
        reason = 'Insufficient new post-issuance evidence (14 completed days required)'
        shift = 0
    elif info is None:
        reason = 'Incomplete point-in-time technical history'
        shift = 0
    elif asof > latest:
        reason = 'Saved window expired; no automatic rollover or backdated revision'
        shift = 0
    elif info['state'] == 'Improving':
        reason = 'Two completed days of improving multi-factor evidence'
        shift = -SHIFT_DAYS
    elif info['state'] == 'Weakening':
        reason = 'Two completed days of weakening multi-factor evidence'
        shift = SHIFT_DAYS
    else:
        reason = 'Mixed evidence — retain issued forecast unchanged'
        shift = 0
    # Proposed dates are NOT automatically issued. They are bounded in magnitude
    # relative to the original saved midpoint, never allowed to slide each day.
    candidate = baseline + pd.Timedelta(days=shift)
    status = 'PROPOSED (research only) — NOT ISSUED' if shift else 'NO CHANGE PROPOSED'
    # An "earlier" candidate may fall behind the observation date; do not issue
    # false forward-looking forecasts or silently adjust its date.
    if shift and candidate <= asof:
        status = 'PAST-DATED CANDIDATE SUPPRESSED'
        candidate = baseline
        shift = 0
        reason += '; proposed midpoint no longer in the future'
    return {'Stage':record['stage'], 'Saved issuance ID':int(record['id']),
            'Original issuance (UTC)':str(record['issued_at_utc']),
            'Last completed candle':asof.date().isoformat(),
            'Observed predecessor':anchor.date().isoformat(),
            'Saved midpoint':baseline.date().isoformat(),
            'Evidence': info['state'] if info else 'Insufficient',
            'Proposed shift (days)':shift,
            'Research midpoint':candidate.date().isoformat(),
            'Research status':status, 'Why':reason,
            'Recovery-strength change (14d)':info['recovery_strength_delta_14'] if info else None,
            'BTC return (14d %)':info['return_14_pct'] if info else None,
            'SMA30 slope (14d %)':info['sma30_slope_14_pct'] if info else None,
            'Evidence as-of':info['asof'].date().isoformat() if info else None}


def chronological_sanity_audit(signals, history):
    """Previously studied cycles; exclude target cycle when estimating lag.

    A single fixed review at day 30 after accumulation; drop cases where the
    recovery signal had already happened by then. NOT prospective validation.
    """
    bounds = {2014:pd.Timestamp('2014-11-04'),2018:pd.Timestamp('2018-11-06'),
              2022:pd.Timestamp('2022-11-08')}
    frames = history.pivot(index='Cycle',columns='Stage',values='Offset')
    rows=[]
    for cycle, start in bounds.items():
        if cycle not in frames.index:
            continue
        cell=frames.loc[cycle]
        if pd.isna(cell.get('Accumulate',np.nan)) or pd.isna(cell.get('Recovery buy',np.nan)):
            continue
        anchor = start + pd.Timedelta(days=int(cell['Accumulate']))
        target = start + pd.Timedelta(days=int(cell['Recovery buy']))
        checkpoint = anchor + pd.Timedelta(days=30)
        pairs=pair_lags(history.loc[history.Cycle.ne(cycle)], 'Recovery buy')
        if len(pairs)<2 or checkpoint>=target:
            continue
        mid = anchor+pd.Timedelta(days=int(np.median(pairs['Lag days'])))
        data=evidence_at(signals,checkpoint)
        shift = -SHIFT_DAYS if data and data['state']=='Improving' else SHIFT_DAYS if data and data['state']=='Weakening' else 0
        revised=mid+pd.Timedelta(days=shift)
        rows.append({'Cycle':cycle,'Checkpoint (observed)':checkpoint.date(),
                     'Recovery actual (hindsight)':target.date(),
                     'Baseline midpoint':mid.date(),'Evidence':data['state'] if data else 'Insufficient',
                     'Proposed shift (days)':shift, 'Research midpoint':revised.date(),
                     'Baseline absolute error (days)':abs((mid-target).days),
                     'Revised absolute error (days)':abs((revised-target).days)})
    return pd.DataFrame(rows)


def render_evidence_revision(signals, history, observed, last, fresh, credentials):
    st.markdown('### Evidence-driven forecast revisions — Step 8 (research)')
    st.caption('Frozen original and saved adaptive forecasts remain unchanged. This proposed '
               'multi-factor rule is evaluated using completed candles only. It cannot issue '
               'or alter a prediction and is NOT a calibrated probability or a price forecast.')
    if credentials is None:
        st.info('No read connection to saved adaptive forecast ledger; revision proposals are suppressed.')
        return
    try:
        saved=read_issuances(*credentials)
    except (ValueError, RuntimeError, KeyError, TypeError) as exc:
        st.warning(f'Could not read issued forecast ledger: {exc}')
        return
    if not saved:
        st.info('No prospectively issued adaptive forecasts to compare against.')
        return
    active=[]
    for stage in ('Recovery buy','Exit watch'):
        candidates=[r for r in saved if r.get('stage')==stage]
        if not candidates:
            continue
        newest=sorted(candidates,key=lambda r:(r['issued_at_utc'],r['id']))[-1]
        if observed.get(stage) is not None:
            st.caption(f'{stage} signal already observed; no new revision candidate for this stage.')
            continue
        active.append(propose(newest,signals,last))
    if active:
        view=pd.DataFrame(active)
        st.dataframe(view[['Stage','Saved issuance ID','Saved midpoint','Evidence',
                           'Proposed shift (days)','Research midpoint','Research status']],
                     hide_index=True,use_container_width=True)
        with st.expander('Why the model did or did not propose a revision'):
            st.dataframe(view,hide_index=True,use_container_width=True)
        if not fresh:
            st.warning('The current candle is not freshness-verified. Research candidates '
                       'are not eligible for real issuance.')
        st.caption('A new daily candle alone cannot move a date. A 14-day post-issuance '
                   'observation and two-candle multi-factor confirmation are required; the '
                   'maximum proposed adjustment is 14 days relative to the SAVED midpoint. '
                   'No automatic issuance or rolling deadline.')
    else:
        st.info('No outstanding stage with an issued adaptive forecast.')
    with st.expander('Historical chronological sensitivity — previously examined cycles'):
        audit=chronological_sanity_audit(signals,history)
        if audit.empty:
            st.info('Insufficient historically complete stage pairs for this fixed experiment.')
        else:
            st.dataframe(audit,hide_index=True,use_container_width=True)
            a=audit['Baseline absolute error (days)'].mean()
            b=audit['Revised absolute error (days)'].mean()
            st.caption(f'Illustrative error across {len(audit)} previously studied cycles: '
                       f'baseline {a:.1f} days; revision {b:.1f} days. '
                       'Cohorts are tiny and studied in advance, so even an apparent '
                       'improvement is not independent forecast validation.')
    st.caption('The first forecast remains Supabase issuance #1. Original calendar windows, '
               'Step 6 manual SAVE, recovery shadow and scheduled snapshots are untouched. '
               'No new ledger versions are fabricated.')


def _test():
    idx=pd.date_range('2026-10-01',periods=90)
    close=np.linspace(100,160,len(idx))
    x=pd.DataFrame({'date':idx,'close':close,
                    'recovery_strength':np.linspace(20,90,len(idx)),
                    'accumulation':np.linspace(65,40,len(idx)),
                    'weekly_rsi14':np.linspace(25,60,len(idx))})
    r={'id':1,'stage':'Recovery buy','issued_at_utc':'2026-12-01T12:00:00+00:00',
       'asof_candle_utc':'2026-11-30', 'predecessor_candle_utc':'2026-11-23',
       'earliest_utc':'2027-01-28','middle_utc':'2027-03-05','latest_utc':'2027-03-11'}
    before=propose(r,x,'2026-12-10')
    assert before['Proposed shift (days)']==0
    at=propose(r,x,'2026-12-20')
    assert at['Evidence'] in ('Improving','Weakening','Mixed / unconfirmed')
    assert at['Research midpoint'] in ('2027-02-19','2027-03-05','2027-03-19')
    new=x.copy(); new.loc[new.date.gt(pd.Timestamp('2026-12-20')),'close']*=0.4
    assert propose(r,x,'2026-12-20')==propose(r,new,'2026-12-20')
    no_change=propose(r,x,'2026-12-21')
    assert no_change['Research midpoint'] in ('2027-02-19','2027-03-05','2027-03-19')
    print('Phase 9L Step 8 evidence-revision self-test passed')


if __name__=='__main__':
    _test()
