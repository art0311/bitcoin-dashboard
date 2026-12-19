"""Phase 9L Step 9 — read-only audit of Step 8 forecast revision hypothesis.

Compares a frozen conditional midpoint against an as-of-day-30 +/-14-day
candidate using the SAME historical target and training cycles. A day-45
observation is a stability diagnostic only; it is never an additional forecast.
No database or network operations, no live issuance or threshold training.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
import streamlit as st
from macro_adaptive_timing import pair_lags
from macro_evidence_revision_step8 import evidence_at, SHIFT_DAYS

MIDTERMS = {2014: '2014-11-04', 2018: '2018-11-06', 2022: '2022-11-08'}


def revision_audit(signals: pd.DataFrame, history: pd.DataFrame) -> pd.DataFrame:
    """Only completed historical cycles; all candle features restricted to as-of."""
    need = {'Cycle', 'Stage', 'Offset'}
    if not need.issubset(history.columns):
        raise ValueError('Historical cycle stages are missing')
    if not {'date', 'close', 'recovery_strength', 'accumulation', 'weekly_rsi14'}.issubset(signals.columns):
        raise ValueError('Historical technical signals are missing')
    pivot = history.pivot(index='Cycle', columns='Stage', values='Offset')
    out = []
    for cycle, midterm in MIDTERMS.items():
        if cycle not in pivot.index or not {'Accumulate', 'Recovery buy'}.issubset(pivot.columns):
            continue
        v = pivot.loc[cycle]
        if pd.isna(v['Accumulate']) or pd.isna(v['Recovery buy']):
            continue
        start = pd.Timestamp(midterm)
        anchor = start + pd.Timedelta(days=int(v['Accumulate']))
        actual = start + pd.Timedelta(days=int(v['Recovery buy']))
        if actual <= anchor:
            continue
        train = history.loc[history.Cycle.ne(cycle)]
        lags = pair_lags(train, 'Recovery buy')['Lag days'].to_numpy(dtype=int)
        if len(lags) < 2:
            continue
        base = anchor + pd.Timedelta(days=int(np.median(lags)))
        checkpoint = anchor + pd.Timedelta(days=30)
        # No hindsight: an already observed target is not eligible for revision.
        if checkpoint >= actual:
            out.append({'Cycle': cycle, 'Reason': 'Target already reached by day 30 — excluded',
                        'Actual target': actual.date(), 'Day 30 as-of': checkpoint.date(),
                        'Baseline midpoint': base.date(), 'Day 30 evidence': 'N/A',
                        'Revision shift': None, 'Research midpoint': None,
                        'Baseline error (days)': None, 'Revision error (days)': None,
                        'Improvement (days)': None, 'Day 45 evidence': 'N/A',
                        'Evidence changed by day 45': None})
            continue
        info = evidence_at(signals, checkpoint)
        if info is None:
            out.append({'Cycle': cycle, 'Reason': 'Missing complete candle history — excluded',
                        'Actual target': actual.date(), 'Day 30 as-of': checkpoint.date(),
                        'Baseline midpoint': base.date(), 'Day 30 evidence': 'Unavailable',
                        'Revision shift': None, 'Research midpoint': None,
                        'Baseline error (days)': None, 'Revision error (days)': None,
                        'Improvement (days)': None, 'Day 45 evidence': 'N/A',
                        'Evidence changed by day 45': None})
            continue
        state = info['state']
        shift = -SHIFT_DAYS if state == 'Improving' else SHIFT_DAYS if state == 'Weakening' else 0
        proposed = base + pd.Timedelta(days=shift)
        # Same no-past-dated midpoint guard used by Step 8.
        if shift and proposed <= checkpoint:
            shift, proposed = 0, base
        base_err = abs((base - actual).days)
        revised_err = abs((proposed - actual).days)
        checkpoint45 = anchor + pd.Timedelta(days=45)
        info45 = evidence_at(signals, checkpoint45) if checkpoint45 < actual else None
        state45 = info45['state'] if info45 else 'Target reached / unavailable'
        out.append({'Cycle': cycle, 'Reason': 'Eligible: fixed day-30 assessment',
                    'Actual target': actual.date(), 'Day 30 as-of': checkpoint.date(),
                    'Baseline midpoint': base.date(), 'Day 30 evidence': state,
                    'Revision shift': shift, 'Research midpoint': proposed.date(),
                    'Baseline error (days)': base_err, 'Revision error (days)': revised_err,
                    'Improvement (days)': base_err - revised_err,
                    'Day 45 evidence': state45,
                    'Evidence changed by day 45': state45 != state if info45 else None})
    return pd.DataFrame(out)


def audit_summary(audit: pd.DataFrame) -> dict:
    if audit.empty:
        return {'eligible': 0, 'helped': 0, 'hurt': 0, 'unchanged': 0, 'baseline_mae': None,
                'revised_mae': None, 'state_changes': 0, 'comparable_day45': 0}
    eligible = audit.loc[audit['Reason'].eq('Eligible: fixed day-30 assessment')]
    if eligible.empty:
        return {'eligible': 0, 'helped': 0, 'hurt': 0, 'unchanged': 0, 'baseline_mae': None,
                'revised_mae': None, 'state_changes': 0, 'comparable_day45': 0}
    differences = eligible['Improvement (days)'].astype(float)
    compared = eligible['Evidence changed by day 45'].dropna().astype(bool)
    return {'eligible': len(eligible), 'helped': int((differences > 0).sum()),
            'hurt': int((differences < 0).sum()), 'unchanged': int((differences == 0).sum()),
            'baseline_mae': float(eligible['Baseline error (days)'].mean()),
            'revised_mae': float(eligible['Revision error (days)'].mean()),
            'state_changes': int(compared.sum()), 'comparable_day45': len(compared)}


def render_revision_validation(signals, history):
    st.markdown('### Step 9 — Did evidence-based revisions improve recovery timing?')
    st.caption('Read-only historical audit of the unchanged Step 8 rule. Each historical cycle '
               'uses other cycles for lag estimates and its own day-30 technical information. '
               'The later recovery date is used ONLY to score errors. These cycles were '
               'previously studied, so this is not independent validation.')
    try:
        audit = revision_audit(signals, history)
        summ = audit_summary(audit)
    except (ValueError, KeyError, TypeError, IndexError) as exc:
        st.warning(f'Step 9 audit unavailable: {exc}')
        return
    if not summ['eligible']:
        st.info('No evaluable historical cycles for day-30 revision analysis.')
        if not audit.empty:
            st.dataframe(audit, hide_index=True, use_container_width=True)
        return
    a, b, c, d = st.columns(4)
    a.metric('Eligible historical cycles', summ['eligible'])
    b.metric('Revision helped / hurt', f"{summ['helped']} / {summ['hurt']}")
    c.metric('Unchanged error', f"{summ['baseline_mae']:.1f} days")
    d.metric('Revised error', f"{summ['revised_mae']:.1f} days",
             delta=f"{summ['baseline_mae'] - summ['revised_mae']:+.1f} days improvement",
             delta_color='normal')
    st.markdown('**Fixed day-30 comparisons — same target and held-aside lag data**')
    cols = ['Cycle', 'Actual target', 'Baseline midpoint', 'Day 30 evidence',
            'Revision shift', 'Research midpoint', 'Baseline error (days)',
            'Revision error (days)', 'Improvement (days)']
    st.dataframe(audit[cols], hide_index=True, use_container_width=True)
    if summ['comparable_day45']:
        st.caption(f"Day-30 to day-45 evidence-state changes: {summ['state_changes']} "
                   f"of {summ['comparable_day45']} evaluable cycles. Day 45 is a stability "
                   'check, NOT another chosen forecast or an optimized checkpoint.')
    with st.expander('Full chronological eligibility and stability audit'):
        st.dataframe(audit, hide_index=True, use_container_width=True)
    st.caption('A positive improvement means the proposed midpoint was closer to the '
               'historically observed Recovery Buy RULE TRIGGER, not necessarily the BTC '
               'price bottom. No revision is issued, saved, or automatically scheduled.')
    if summ['eligible'] < 5:
        st.warning('Extremely small historical sample. Even if apparent error improves, '
                   'do not promote this +/-14-day rule to automatic issuance on this evidence.')


def _self_test():
    # Deterministic aggregation + eligibility, including missing cases.
    examples = pd.DataFrame([
        {'Reason':'Eligible: fixed day-30 assessment', 'Improvement (days)':10,
         'Baseline error (days)':25, 'Revision error (days)':15,
         'Evidence changed by day 45':True},
        {'Reason':'Eligible: fixed day-30 assessment', 'Improvement (days)':-5,
         'Baseline error (days)':10, 'Revision error (days)':15,
         'Evidence changed by day 45':False},
        {'Reason':'Target already reached by day 30 — excluded', 'Improvement (days)':None,
         'Baseline error (days)':None, 'Revision error (days)':None,
         'Evidence changed by day 45':None},
    ])
    x = audit_summary(examples)
    assert x['eligible'] == 2 and x['helped'] == 1 and x['hurt'] == 1
    assert x['baseline_mae'] == 17.5 and x['revised_mae'] == 15
    assert x['state_changes'] == 1 and x['comparable_day45'] == 2
    print('Phase 9L Step 9 calculation tests passed')


if __name__ == '__main__':
    _self_test()
