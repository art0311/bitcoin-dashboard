"""Phase 9L Step 4: read-only, milestone-conditioned macro timing research.

Uses first confirmed events of COMPLETED midterm cycles, and only observed
milestones of the active cycle. Does NOT revise saved historical analog forecasts.
Historical leave-one-cycle-out timing errors are retrospective diagnostics,
not out-of-sample validation of the user-researched strategy.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

BASE = pd.Timestamp('2026-11-03')
STAGES = ('Accumulate', 'Recovery buy', 'Exit watch')
MILESTONE = {'Accumulate': 'early_event', 'Recovery buy': 'recovery_entry_event', 'Exit watch': 'exit_event'}
PREDECESSOR = {'Recovery buy': 'Accumulate', 'Exit watch': 'Recovery buy'}


def _date(value):
    return pd.Timestamp(value).tz_localize(None).normalize() if pd.Timestamp(value).tzinfo else pd.Timestamp(value).normalize()


def _events(history: pd.DataFrame) -> pd.DataFrame:
    needed = {'Cycle', 'Stage', 'Offset'}
    if not needed.issubset(history.columns):
        raise ValueError(f'Historical event data missing {needed - set(history.columns)}')
    h = history.loc[history.Stage.isin(STAGES), ['Cycle', 'Stage', 'Offset']].copy()
    h['Cycle'] = pd.to_numeric(h.Cycle, errors='raise').astype(int)
    h['Offset'] = pd.to_numeric(h.Offset, errors='raise').astype(int)
    if h.duplicated(['Cycle','Stage']).any() or h.Offset.lt(0).any():
        raise ValueError('Historical first-event offsets must be unique and nonnegative')
    return h


def pair_lags(history: pd.DataFrame, stage: str) -> pd.DataFrame:
    """Use only complete same-cycle ordered stage pairs."""
    if stage not in PREDECESSOR:
        raise ValueError('Stage requires an observed predecessor')
    h = _events(history)
    p = h.pivot(index='Cycle', columns='Stage', values='Offset')
    prior = PREDECESSOR[stage]
    if prior not in p.columns or stage not in p.columns:
        return pd.DataFrame(columns=['Cycle', 'Lag days'])
    paired = p.loc[p[stage].notna() & p[prior].notna() & (p[stage] > p[prior])]
    return pd.DataFrame({'Cycle': paired.index.to_numpy(dtype=int),
                         'Lag days': (paired[stage] - paired[prior]).to_numpy(dtype=int)})


def _range(anchor, offsets):
    values = sorted(int(x) for x in offsets)
    if len(values)<2:
        return None
    a = _date(anchor)
    return (a + pd.Timedelta(days=values[0]),
            a + pd.Timedelta(days=int(np.median(values))),
            a + pd.Timedelta(days=values[-1]))


def adaptive_timing_rows(history, windows, observed, last):
    """Two conditional projections, never a moving target from elapsed calendar alone."""
    h = _events(history)
    last = _date(last)
    outlook=[]
    for stage,prior in PREDECESSOR.items():
        analog = windows.loc[windows.Stage.eq(stage)]
        if analog.empty:
            continue
        old = analog.iloc[0]
        original = (_date(old.Earliest), _date(old.Middle), _date(old.Latest))
        origin = observed.get(prior)
        reached = observed.get(stage)
        pairs = pair_lags(h,stage)
        conditional = _range(origin, pairs['Lag days']) if origin is not None else None
        if reached is not None:
            status = f'Observed {_date(reached):%Y-%m-%d}'
        elif conditional is None:
            status = f'Awaiting confirmed {prior.lower()}'
        elif last > conditional[2]:
            status = 'Conditional window expired — no stage trigger'
        elif last >= conditional[0]:
            status = 'In conditional window — unconfirmed'
        else:
            status = f'{(conditional[0]-last).days} days until earliest conditional date'
        if conditional is not None and last > original[2] and reached is None:
            status += '; original analog expired'
        outlook.append({
            'Stage':stage,'Based on':prior,
            'Observed anchor': _date(origin) if origin is not None else pd.NaT,
            'Original earliest':original[0], 'Original midpoint':original[1], 'Original latest':original[2],
            'Adaptive earliest':conditional[0] if conditional else pd.NaT,
            'Adaptive midpoint':conditional[1] if conditional else pd.NaT,
            'Adaptive latest':conditional[2] if conditional else pd.NaT,
            'Historical pairs':len(pairs), 'Observed target': _date(reached) if reached is not None else pd.NaT,
            'Status':status,
        })
    return pd.DataFrame(outlook)


def leave_one_cycle_out(history):
    """Retrospective comparison using other cycles only; never target-cycle timings."""
    h=_events(history)
    out=[]
    for target in sorted(h.Cycle.unique()):
        test=h.loc[h.Cycle.eq(target)].set_index('Stage')['Offset']
        train=h.loc[~h.Cycle.eq(target)]
        for stage,prior in PREDECESSOR.items():
            if stage not in test or prior not in test or test[stage] <= test[prior]:
                continue
            fixed=train.loc[train.Stage.eq(stage),'Offset'].to_numpy(dtype=int)
            lags=pair_lags(train,stage)['Lag days'].to_numpy(dtype=int)
            if len(fixed)<2 or len(lags)<2:
                continue
            actual=int(test[stage])
            base_err = int(np.median(fixed)) - actual
            adaptive_err = int(test[prior]+int(np.median(lags))) - actual
            out.append({'Cycle':int(target),'Target milestone':stage,
                        'Calendar error (days)':base_err,'Conditional error (days)':adaptive_err,
                        'Calendar absolute error (days)':abs(base_err),
                        'Conditional absolute error (days)':abs(adaptive_err),
                        'Pairs in training':len(lags)})
    return pd.DataFrame(out)


def render_adaptive_timing(signals, history, windows, observed, last, fresh):
    """Render separate experimental forecast; original chart/snapshots not modified."""
    st.markdown('### Adaptive cycle outlook — milestones vs. fixed dates')
    st.caption('**Experimental, read-only.** The original midterm-based forecast remains fixed. '
               'Conditional windows are anchored to a genuinely observed accumulation or recovery event; '
               'they do **not** slide forward simply because time passes. Dates are ranges derived from '
               'a maximum of three previous cycles—not calibrated confidence intervals.')
    rows=adaptive_timing_rows(history,windows,observed,last)
    if rows.empty:
        st.info('Not enough completed-cycle timing information for milestone-conditioned windows.')
        return
    for _,r in rows.iterrows():
        cols=st.columns([1.35,1.25,1.5])
        cols[0].metric(r['Stage']+' — original midpoint',f"{r['Original midpoint']:%b %d, %Y}")
        midpoint=r['Adaptive midpoint']
        cols[1].metric('Conditioned midpoint',f'{midpoint:%b %d, %Y}' if pd.notna(midpoint) else 'Not issued')
        cols[2].metric('Current assessment',str(r.Status),help='Status is evaluated from latest completed candle; not a market-top/bottom forecast')
    fig=go.Figure()
    palette={'Recovery buy':'#16a34a','Exit watch':'#dc2626'}
    for i,(_,r) in enumerate(rows.iterrows()):
        stage=r.Stage; color=palette.get(stage,'#64748b')
        fig.add_trace(go.Scatter(x=[r['Original earliest'],r['Original latest']],
                                 y=[stage+' · original']*2,mode='lines',
                                 line=dict(width=13,color=color),opacity=.28,
                                 name=stage+' original'))
        if pd.notna(r['Adaptive earliest']):
            fig.add_trace(go.Scatter(x=[r['Adaptive earliest'],r['Adaptive latest']],
                                     y=[stage+' · conditioned']*2,mode='lines+markers',
                                     line=dict(width=12,color=color),
                                     marker=dict(size=8,color=color),
                                     name=stage+' conditional'))
    fig.add_vline(x=_date(last),line=dict(width=2,dash='dash',color='#475569'))
    fig.update_layout(height=265,margin=dict(l=10,r=15,t=10,b=20),
                      xaxis_title='UTC candle dates',showlegend=False)
    st.plotly_chart(fig,use_container_width=True)
    with st.expander('All forecast dates, observed milestones, and expiration states'):
        display=rows[['Stage','Based on','Observed anchor','Original earliest','Original midpoint','Original latest',
                      'Adaptive earliest','Adaptive midpoint','Adaptive latest','Historical pairs','Observed target','Status']].copy()
        st.dataframe(display,hide_index=True,use_container_width=True)
    errors=leave_one_cycle_out(history)
    with st.expander('Retrospective timing-error audit — fixed vs milestone conditioned'):
        if errors.empty:
            st.info('Not enough independent historical first-event pairs to estimate an error comparison.')
        else:
            st.dataframe(errors,hide_index=True,use_container_width=True)
            summary=errors.groupby('Target milestone')[['Calendar absolute error (days)',
                'Conditional absolute error (days)']].mean().round(1)
            st.markdown('**Mean absolute midpoint date error (days), across held-aside cycles**')
            st.dataframe(summary,use_container_width=True)
            st.caption('The target cycle is excluded from each timing estimate, but the study design '
                       'was developed after inspecting these cycles. This is NOT a genuinely unseen validation.')
    st.caption(('Completed candle freshness verified.' if fresh else 'The input candle is stale or not freshness-verified.')+
               ' Timing accuracy can only be measured after an independent target event is observed. '
               'An exit-watch rule trigger is not the hindsight BTC price peak; similarly recovery confirmation '
               'is not necessarily the exact cycle bottom. No Supabase writes, price forecasts or trade signals.')


def _test():
    # Synthetic completed historical cycles, one with delayed recovery and exit.
    rows=[]
    for year,a,r,e in [(2014,20,120,560),(2018,30,180,700),(2022,40,220,820)]:
        rows += [{'Cycle':year,'Stage':s,'Offset':o} for s,o in [('Accumulate',a),('Recovery buy',r),('Exit watch',e)]]
    h=pd.DataFrame(rows)
    w=pd.DataFrame([{'Stage':'Recovery buy','Earliest':BASE+pd.Timedelta(days=120),
                     'Middle':BASE+pd.Timedelta(days=180),'Latest':BASE+pd.Timedelta(days=220)},
                    {'Stage':'Exit watch','Earliest':BASE+pd.Timedelta(days=560),
                     'Middle':BASE+pd.Timedelta(days=700),'Latest':BASE+pd.Timedelta(days=820)}])
    obs={'Accumulate':pd.Timestamp('2026-11-12'),'Recovery buy':None,'Exit watch':None}
    x=adaptive_timing_rows(h,w,obs,pd.Timestamp('2026-12-16'))
    assert pd.notna(x.iloc[0]['Adaptive midpoint'])
    assert pd.isna(x.iloc[1]['Adaptive midpoint'])
    err=leave_one_cycle_out(h)
    assert len(err)==6 and (err['Pairs in training']==2).all()
    # Chronology: adding a new future candle does not move issued ranges.
    y=adaptive_timing_rows(h,w,obs,pd.Timestamp('2026-12-17'))
    assert x[['Adaptive earliest','Adaptive midpoint','Adaptive latest']].equals(
        y[['Adaptive earliest','Adaptive midpoint','Adaptive latest']])
    # Baseline is immutable when conditions change.
    obs2=dict(obs);obs2['Recovery buy']=pd.Timestamp('2027-02-09')
    z=adaptive_timing_rows(h,w,obs2,pd.Timestamp('2027-02-09'))
    assert pd.notna(z.iloc[1]['Adaptive midpoint'])
    assert z.iloc[0]['Original midpoint']==x.iloc[0]['Original midpoint']
    print('Phase 9L Step 4 adaptive timing tests passed')

if __name__=='__main__':
    _test()
