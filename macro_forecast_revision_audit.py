"""Phase 9L Step 5: read-only issuance and forecast-revision audit.

No network calls, database operations, or trading logic. Historical reconstruction is
never represented as a genuinely issued forecast. The only legitimate long-lived
issuance history must eventually be recorded by a separate, explicitly approved job.
"""
from __future__ import annotations

import hashlib
import json

import numpy as np
import pandas as pd
import streamlit as st

from macro_adaptive_timing import adaptive_timing_rows, leave_one_cycle_out

MODEL_KIND = "macro_milestone_conditional_v1"


def _day(value):
    if pd.isna(value):
        return None
    ts = pd.Timestamp(value)
    return ts.tz_localize(None).normalize() if ts.tzinfo is not None else ts.normalize()


def _iso(value):
    day = _day(value)
    return day.strftime('%Y-%m-%d') if day is not None else None


def build_revision_preview(history, windows, observed, last, fresh):
    """Compute the current read-only forecast *candidate* and deterministic identity.

    No issue time is invented. 'Observed anchor' is historical, even if the first
    time this page is visited is much later. This function cannot reconstruct when
    an estimate would actually have been available on an earlier day.
    """
    last_day = _day(last)
    result = adaptive_timing_rows(history, windows, observed, last_day)
    output = []
    for _, r in result.iterrows():
        stage = str(r['Stage'])
        anchor = _iso(r['Observed anchor'])
        target = _iso(r['Observed target'])
        earliest, midpoint, latest = (_iso(r[f'Adaptive {suffix}']) for suffix in
                                      ('earliest', 'midpoint', 'latest'))
        fixed_mid = _iso(r['Original midpoint'])
        key_source = {
            'model_kind': MODEL_KIND, 'stage': stage, 'anchor': anchor,
            'earliest': earliest, 'midpoint': midpoint, 'latest': latest,
            'historical_pairs': int(r['Historical pairs']),
        }
        key = hashlib.sha256(json.dumps(key_source, sort_keys=True).encode()).hexdigest()[:24]
        active = anchor is not None and midpoint is not None
        if target is not None:
            status = 'Target observed — retrospective scoring only'
        elif not active:
            status = 'Not eligible — prerequisite not confirmed'
        elif not fresh:
            status = 'Candidate available — stale candle; NOT issued'
        elif last_day > _day(r['Adaptive latest']):
            status = 'Conditional window expired — target unconfirmed; NOT issued'
        else:
            status = 'Candidate available — NOT issued or saved'
        conditional_error = ((_day(midpoint) - _day(target)).days
                             if midpoint and target else None)
        fixed_error = ((_day(fixed_mid) - _day(target)).days
                       if fixed_mid and target else None)
        output.append({
            'Model': MODEL_KIND,
            'Stage': stage,
            'As-of completed UTC candle': _iso(last_day),
            'Predecessor event (observed)': anchor,
            'Original midpoint': fixed_mid,
            'Conditional earliest': earliest,
            'Conditional midpoint': midpoint,
            'Conditional latest': latest,
            'Observed target': target,
            'Calendar signed error (days)': fixed_error,
            'Conditional signed error (days)': conditional_error,
            'Deterministic candidate key': key if active else None,
            'Issuance': 'NOT ISSUED / NO PERSISTENT RECORD',
            'Status': status,
            'Historical pairs': int(r['Historical pairs']),
        })
    return pd.DataFrame(output)


def error_comparison(history):
    """Retrospective error scoring only; never uses current/unobserved outcomes."""
    rows = leave_one_cycle_out(history)
    if rows.empty:
        return rows, pd.DataFrame()
    grouped = (rows.groupby('Target milestone', as_index=False)
               [['Calendar absolute error (days)', 'Conditional absolute error (days)']]
               .mean())
    grouped['Difference (calendar minus conditional, days)'] = (
        grouped['Calendar absolute error (days)'] -
        grouped['Conditional absolute error (days)'])
    return rows, grouped.round(2)


def render_forecast_revision_audit(history, windows, observed, last, fresh):
    st.markdown('### Forecast issuance & revision accuracy — Step 5')
    st.caption('Read-only audit. The calendar forecast is an unchanged baseline; the '
               'milestone-conditioned calculation is a **candidate**, not a recorded issuance. '
               'A candle refresh does not create a new forecast version. Existing Supabase '
               'macro snapshots remain untouched.')
    preview = build_revision_preview(history, windows, observed, last, fresh)
    if preview.empty:
        st.info('No stages have enough historical data for the revision audit.')
        return
    cols = st.columns(3)
    eligible = preview['Conditional midpoint'].notna().sum()
    cols[0].metric('Conditional candidates', int(eligible))
    cols[1].metric('Recorded adaptive issuances', 'Not tracked')
    cols[2].metric('Observed current-cycle outcomes', int(preview['Observed target'].notna().sum()))
    view = preview[['Stage', 'Original midpoint', 'Conditional midpoint',
                    'Predecessor event (observed)', 'Status']].copy()
    st.dataframe(view, hide_index=True, use_container_width=True)
    st.caption('The predecessor event date is not an issuance timestamp. This display '
               'cannot determine what was actually published or recorded on that date.')
    with st.expander('Candidate identities and future event-ledger schema'):
        st.dataframe(preview[['Model','Stage','As-of completed UTC candle',
                              'Predecessor event (observed)','Conditional earliest',
                              'Conditional midpoint','Conditional latest',
                              'Deterministic candidate key','Issuance']],
                     hide_index=True,use_container_width=True)
        st.caption('When future automatic recording is approved, an append-only ledger '
                   'will need actual issued_at_utc from the server, asof_candle_utc, '
                   'anchor, model version, candidate key, projected window, and '
                   'supersedes_id (if a new version is genuinely issued). '
                   'Previous rows must never be overwritten.')
        st.download_button('Download candidate preview CSV (not issuance history)',
                           preview.to_csv(index=False).encode('utf-8'),
                           file_name='macro_adaptive_candidate_preview.csv',
                           mime='text/csv', key='macro_step5_export')
    rows, summary = error_comparison(history)
    with st.expander('Retrospective calendar vs. conditional timing errors'):
        if rows.empty:
            st.info('No completed cycles have enough first-event pairs for comparison.')
        else:
            st.dataframe(rows, hide_index=True, use_container_width=True)
            st.dataframe(summary, hide_index=True, use_container_width=True)
            st.caption('These are retrospectively reconstructed forecasts on previously '
                       'examined cycles, NOT actual time-stamped historical issuances '
                       'or a validated prospective improvement.')
    st.info('No adaptive revision sequence exists yet: the current rule fixes each '
            'conditional window when its predecessor milestone is observed. '
            'New daily candles update status but do not refine the dates. '
            'To test whether subsequent revisions improve accuracy, we first need '
            'append-only prospective issuance records and a separately tested '
            'revision rule. No revisions are fabricated here.')


def _test():
    from macro_adaptive_timing import BASE
    historic = pd.DataFrame([
        {'Cycle':cy, 'Stage':s, 'Offset':off}
        for cy, a, r, e in [(2014,20,120,560),(2018,30,180,700),(2022,40,220,820)]
        for s,off in [('Accumulate',a),('Recovery buy',r),('Exit watch',e)]])
    windows = pd.DataFrame([
        {'Stage': s, 'Earliest': BASE+pd.Timedelta(days=lo),
         'Middle':BASE+pd.Timedelta(days=mid),'Latest':BASE+pd.Timedelta(days=hi)}
        for s,lo,mid,hi in [('Recovery buy',120,180,220),('Exit watch',560,700,820)]])
    observed={'Accumulate':pd.Timestamp('2026-11-12'), 'Recovery buy':None,'Exit watch':None}
    p=build_revision_preview(historic,windows,observed,pd.Timestamp('2026-12-16'),True)
    assert len(p)==2
    assert p.iloc[0]['Conditional midpoint'] is not None
    assert p.iloc[1]['Conditional midpoint'] is None
    assert p['Issuance'].eq('NOT ISSUED / NO PERSISTENT RECORD').all()
    later=build_revision_preview(historic,windows,observed,pd.Timestamp('2026-12-17'),False)
    assert p.iloc[0]['Deterministic candidate key']==later.iloc[0]['Deterministic candidate key']
    assert p.iloc[0]['Conditional midpoint']==later.iloc[0]['Conditional midpoint']
    assert p.iloc[0]['As-of completed UTC candle'] != later.iloc[0]['As-of completed UTC candle']
    observed2=dict(observed); observed2['Recovery buy']=pd.Timestamp('2027-02-09')
    p2=build_revision_preview(historic,windows,observed2,pd.Timestamp('2027-02-10'),True)
    assert p2.iloc[1]['Conditional midpoint'] is not None
    assert p2.iloc[0]['Original midpoint']==p.iloc[0]['Original midpoint']
    assert not p2['Deterministic candidate key'].dropna().duplicated().any()
    errors,agg=error_comparison(historic)
    assert len(errors)==6 and len(agg)==2
    print('Phase 9L Step 5 revision-audit tests passed')

if __name__ == '__main__':
    _test()
