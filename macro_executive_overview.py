"""Phase 9L Step 3 — matching the original BTC dashboard S/R calculation.

Reproduces the pivot/clustering and nearest-S/R calculation used in btc_dashboard.py
from the macro page's already loaded, completed daily BTC CLOSE history.
Values can vary if the main dashboard uses different time range, intraday candles,
or source updates. No persistence, trades, network calls, or scheduling.
"""
from __future__ import annotations

from html import escape
import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from macro_exit_regime import build_regime_context
from macro_exit_transition import build_transition_audit
from macro_exit_bear_stages import build_bear_stages
from macro_exit_episode_research import build_early_episode_levels

PALETTE = {
    'green': ('#16a34a', '#dcfce7'),
    'amber': ('#ca8a04', '#fef9c3'),
    'orange': ('#ea580c', '#ffedd5'),
    'red': ('#dc2626', '#fee2e2'),
    'blue': ('#2563eb', '#dbeafe'),
    'grey': ('#64748b', '#f1f5f9'),
}


def _card(title: str, value: str, note: str, tone: str) -> None:
    fg, bg = PALETTE[tone]
    st.markdown(
        '<div style="border:1px solid rgba(128,128,128,.23);border-top:5px solid '+fg+';'
        'background:linear-gradient(180deg,'+bg+'99,transparent 85%);'
        'border-radius:12px;padding:14px 16px;min-height:138px">'
        '<div style="font-size:.76rem;opacity:.8;font-weight:750;letter-spacing:.04em">'
        + escape(title.upper()) + '</div>'
        '<div style="font-size:1.08rem;font-weight:800;line-height:1.3;margin-top:10px;color:'
        + fg + '">' + escape(value) + '</div>'
        '<div style="font-size:.81rem;opacity:.8;line-height:1.4;margin-top:8px">'
        + escape(note) + '</div></div>',
        unsafe_allow_html=True,
    )


def executive_snapshot(signals: pd.DataFrame, daily: pd.DataFrame, fresh: bool) -> dict:
    """Read-only point-in-time executive data from completed BTC closes."""
    if signals.empty or daily.empty:
        raise ValueError('Missing BTC daily candles or macro signals')
    if any(k not in signals.columns for k in ('early_confirmed','recovery_confirmed','recent_early','exit_confirmed')):
        raise ValueError('Macro confirmation flags missing')
    last = signals.iloc[-1]
    accumulation = bool(last.early_confirmed)
    recovery = bool(last.recovery_confirmed and last.recent_early)
    exit_confirmed = bool(last.exit_confirmed)
    if exit_confirmed:
        primary = ('EXIT WATCH','orange','Legacy distribution / reversal conditions confirmed; not a sell order.')
    elif recovery:
        primary = ('RECOVERY SETUP','green','Legacy recovery conditions confirmed after prior accumulation.')
    elif accumulation:
        primary = ('ACCUMULATION ZONE','blue','Depressed conditions; a bottom and recovery remain unconfirmed.')
    else:
        primary = ('WAIT / MONITOR','grey','No confirmed legacy accumulation, recovery or exit event.')

    source = daily[['date','close']].copy()
    source['date'] = pd.to_datetime(source['date'], utc=True).dt.tz_localize(None)
    source = source.sort_values('date').reset_index(drop=True)
    if source.date.duplicated().any() or not source.date.diff().dropna().eq(pd.Timedelta(days=1)).all():
        raise ValueError('Completed BTC daily closes must be unique and consecutive')
    prices = pd.to_numeric(source.close,errors='coerce')
    if prices.isna().any() or not np.isfinite(prices.to_numpy()).all() or (prices<=0).any():
        raise ValueError('Invalid BTC daily closing prices')
    if pd.Timestamp(last.date) != source.date.iloc[-1]:
        raise ValueError('Macro signals and price dates disagree')

    frame=build_early_episode_levels(build_bear_stages(build_transition_audit(build_regime_context(source))))
    level=int(frame.iloc[-1].step15_level)
    structure={
        0: ('No new deterioration watch','grey','This does not mean market risk is low.'),
        1: ('Early trend weakness','amber','Research warning; corrections may recover.'),
        2: ('Bearish deterioration','orange','Sustained price weakness in the research model.'),
        3: ('Bearish structure confirmed','red','Additional longer-term deterioration confirmed.'),
    }[level]
    return {
        'date':source.date.iloc[-1].strftime('%Y-%m-%d'),
        'fresh':bool(fresh),'price':float(prices.iloc[-1]),
        'primary':primary,'structure':structure,
        'recovery':('Recovery confirmed','green','Legacy technical confirmation; shadow model separate.') if recovery
                   else ('Not confirmed','grey','Prospective day-30 assessment not issued yet.'),
        'exit_risk':('Legacy exit watch','orange','Not a validated SELL classification.') if exit_confirmed
                     else ('No confirmed exit','grey','Lack of an alert does not establish safety.'),
        'low30':float(prices.tail(30).min()) if len(prices)>=30 else np.nan,
        'high30':float(prices.tail(30).max()) if len(prices)>=30 else np.nan,
        'low90':float(prices.tail(90).min()) if len(prices)>=90 else np.nan,
        'high90':float(prices.tail(90).max()) if len(prices)>=90 else np.nan,
    }


def detect_support_resistance(series, window=20, tolerance=0.015, pivot_eps=0.002):
    """Exact pivot/cluster algorithm from BTC dashboard; no unconfirmed pivots.

    Keep formula synchronized with btc_dashboard.py's detect_support_resistance.
    """
    prices = pd.Series(series).dropna().to_numpy(dtype=float)
    n = len(prices)
    if n < (2 * window + 1):
        return [], []

    supports = []
    resistances = []
    for i in range(window, n - window):
        seg = prices[i - window : i + window + 1]
        cur = prices[i]
        seg_min = float(np.min(seg))
        seg_max = float(np.max(seg))
        if cur <= seg_min * (1 + pivot_eps):
            supports.append(cur)
        if cur >= seg_max * (1 - pivot_eps):
            resistances.append(cur)

    def cluster(levels):
        if not levels:
            return []
        levels = sorted(levels)
        clustered = [levels[0]]
        for lvl in levels[1:]:
            if abs(lvl - clustered[-1]) / max(abs(clustered[-1]), 1e-9) > tolerance:
                clustered.append(lvl)
        return clustered

    return cluster(supports), cluster(resistances)


def nearest_sr_from_lists(price: float, supports, resistances):
    """Exact nearest-level selection rule from BTC dashboard."""
    if price is None or not np.isfinite(price):
        return None, None
    valid_supports = sorted(float(x) for x in supports if np.isfinite(x) and float(x) < price)
    valid_resistances = sorted(float(x) for x in resistances if np.isfinite(x) and float(x) > price)
    nearest_support = valid_supports[-1] if valid_supports else None
    nearest_resistance = valid_resistances[0] if valid_resistances else None
    return nearest_support, nearest_resistance


def matching_btc_sr(daily: pd.DataFrame, period: str = '1y'):
    """Use same period-dependent S/R procedure as the original BTC dashboard.

    Original user-selectable day ranges: 1mo, 1y (default), 2y, 5y, max.
    Intraday 1d/7d are deliberately omitted: this macro page has daily candles.
    """
    source = daily[['date', 'close']].copy()
    source['date'] = pd.to_datetime(source['date'], utc=True).dt.tz_localize(None)
    source = source.sort_values('date')
    if period != 'max':
        period_days = {'1mo': 30, '1y': 365, '2y': 730, '5y': 1826}
        if period not in period_days:
            raise ValueError(f'Unsupported daily BTC S/R period: {period}')
        source = source.loc[source.date > source.date.iloc[-1] - pd.Timedelta(days=period_days[period])]
    values = pd.to_numeric(source.close, errors='coerce')
    if values.empty or not np.isfinite(values.to_numpy()).all():
        return None, None, [], [], source
    n = len(values)
    sr_window = int(np.clip(n * 0.12, 4, 40))
    sr_tol = 0.02 if n < 60 else 0.015
    supports, resistances = detect_support_resistance(values, window=sr_window, tolerance=sr_tol, pivot_eps=0.002)
    nearest_support, nearest_resistance = nearest_sr_from_lists(float(values.iloc[-1]), supports, resistances)
    return nearest_support, nearest_resistance, supports, resistances, source


def _price_chart(daily: pd.DataFrame, price: float, support, resistance) -> None:
    x=daily[['date','close']].copy()
    x['date']=pd.to_datetime(x.date)
    fig=go.Figure()
    fig.add_trace(go.Scatter(x=x.date,y=x.close,mode='lines',name='Completed UTC close',
                             line={'color':'#3b82f6','width':2.6},
                             hovertemplate='%{x|%b %d, %Y}<br>BTC close: $%{y:,.2f}<extra></extra>'))
    for value,label,color in ((support,'Nearest support','#16a34a'),
                              (resistance,'Nearest resistance','#dc2626')):
        if value is not None:
            fig.add_hline(y=value,line_dash='dash',line_color=color,line_width=1.5,
                          annotation_text=f'{label}  ${value:,.0f}',
                          annotation_position='top right',annotation_font_color=color)
    fig.update_layout(height=365,margin=dict(l=5,r=30,t=14,b=10),
                      hovermode='x unified',dragmode='zoom',
                      xaxis=dict(showspikes=True,spikemode='across',spikedash='dot',
                                 spikecolor='#94a3b8',spikethickness=1,
                                 rangeselector=dict(buttons=[
                                    dict(count=1,label='1M',step='month',stepmode='backward'),
                                    dict(count=3,label='3M',step='month',stepmode='backward'),
                                    dict(count=6,label='6M',step='month',stepmode='backward'),
                                    dict(count=1,label='1Y',step='year',stepmode='backward'),
                                    dict(step='all',label='ALL')]),
                                 rangeslider=dict(visible=False)),
                      yaxis=dict(tickprefix='$',tickformat=',.0f',fixedrange=False),
                      showlegend=False)
    st.plotly_chart(fig,use_container_width=True,config={'displaylogo':False,
                                                          'scrollZoom':True})


# Phase 10E Step 1 — concise integration of existing research and saved
# issuances. No new trade rules, model fitting, database writes or paid API.
def executive_cycle_milestones(signals):
    """First observed rule onsets in the current fixed 2026–2030 cycle."""
    required={'date','early_event','recovery_entry_event','exit_event',
              'early_confirmed','recovery_confirmed','recent_early','exit_confirmed'}
    if not required.issubset(signals.columns):
        raise ValueError('Current-cycle milestone fields unavailable')
    base,end=pd.Timestamp('2026-11-03'),pd.Timestamp('2030-11-05')
    x=signals.copy()
    x['date']=pd.to_datetime(x.date,utc=True).dt.tz_convert(None)
    x=x.loc[x.date.ge(base)&x.date.lt(end)].sort_values('date').reset_index(drop=True)
    flags=list(required-{'date'})
    if (x.empty or x.date.iloc[-1]!=pd.to_datetime(signals.date.iloc[-1],utc=True).tz_convert(None)
            or not pd.DatetimeIndex(x.date).equals(pd.date_range(base,x.date.iloc[-1]))
            or x[flags].isna().any().any() or not x[flags].isin([True,False]).all().all()):
        raise ValueError('Current fixed cycle evidence incomplete or outside cycle')
    observed={}
    for label,col in [('Accumulate','early_event'),('Recovery buy','recovery_entry_event'),('Exit watch','exit_event')]:
        found=x.loc[x[col].astype(bool),'date']
        observed[label]=found.iloc[0] if len(found) else None
    return observed


def executive_stage_cards(signals, observed, risk=None, persistence=None):
    """Presentation only; the original primary legacy classification is unchanged.

    Hold is a monitoring context after an observed recovery, never an inferred
    portfolio position or recommendation. A mature risk alert cannot be
    suppressed by the calendar, and a cleared alert does not mean safety.
    """
    last=signals.iloc[-1]
    def onset_note(label):
        date=observed.get(label)
        return f"First cycle trigger: {date:%b %d, %Y}." if date is not None else 'No observed rule onset in this cycle.'
    def stage(label, active, confirmed_tone):
        if active:
            return ('Conditions confirmed',confirmed_tone,onset_note(label))
        if observed.get(label) is not None:
            return ('Previously confirmed',confirmed_tone,onset_note(label)+' Not active on latest candle.')
        return ('Not confirmed','grey',onset_note(label))
    accumulation=stage('Accumulate',bool(last.early_confirmed),'blue')
    recovery=stage('Recovery buy',bool(last.recovery_confirmed and last.recent_early),'green')
    legacy_exit=bool(last.exit_confirmed)
    mature_watch=bool(risk['exit_watch_confirmed']) if risk is not None else False
    if legacy_exit or mature_watch:
        hold=('Exit-risk review','orange','An existing exit condition is active; no position or trade is inferred.')
    elif observed.get('Recovery buy') is None:
        hold=('Awaiting recovery','grey','Post-recovery monitoring begins only after an observed Recovery Buy trigger.')
    elif risk is None:
        hold=('Risk check unavailable','grey','Recovery observed; the additional market-risk assessment is unavailable.')
    elif observed.get('Exit watch') is not None:
        hold=('Prior exit trigger','amber','A prior legacy exit was observed; review current evidence, not an assumed holding.')
    else:
        hold=('Post-recovery monitor','green','Recovery observed; neither current legacy nor mature exit confirmation is active. Not a safety assessment.')
    if legacy_exit:
        exit_value=('Legacy exit watch','orange',onset_note('Exit watch')+' Current legacy conditions confirmed.')
    elif risk is None:
        exit_value=('Research unavailable','grey','No current legacy exit confirmation; separate risk context unavailable.')
    else:
        name=str(risk['exit_risk_state'])
        tone={'High exit risk':'red','Elevated exit watch':'orange','Correction watch':'amber'}.get(name,'grey')
        note='Separate market-risk classifier; no current legacy exit confirmation.'
        if mature_watch and persistence is not None:
            note+=f" Confirmed watch: {persistence['streak']} consecutive days."
        elif observed.get('Exit watch') is not None:
            note+=' '+onset_note('Exit watch')
        exit_value=(name if name!='No confirmed exit-risk warning' else 'No confirmed watch',tone,note)
    return (accumulation,recovery,hold,exit_value)


def _exec_shift(first, latest):
    days=(pd.Timestamp(latest)-pd.Timestamp(first)).days
    return f'{days:+d}d' if days else '0d'


def executive_recorded_timing(official, peak):
    """Build the compact saved-history summary. None denotes a failed read,
    an empty frame a successful read with no saved issuance. Never substitute
    a computed analog for a missing historical forecast.
    """
    rows=[]
    def absent(name,unavailable):
        return {'Target':name,'Calendar reference¹':'—','First saved':'—',
                'Latest saved':'—','Shift²':'—','Latest issued (UTC)':'—',
                'Status':'History unavailable' if unavailable else 'Not issued'}
    for stage, label in (('Recovery buy','Recovery Buy'),('Exit watch','Exit Watch')):
        if official is None:
            rows.append(absent(label,True)); continue
        group=official.loc[official.Stage.eq(stage)].sort_values('Version') if not official.empty else official
        if group.empty:
            rows.append(absent(label,False)); continue
        first,latest=group.iloc[0],group.iloc[-1]
        status=str(latest['Status'])
        rows.append({'Target':label,'Calendar reference¹':first['Original midpoint'],
                     'First saved':first.Midpoint,'Latest saved':latest.Midpoint,
                     'Shift²':_exec_shift(first.Midpoint,latest.Midpoint),
                     'Latest issued (UTC)':str(latest['Issued at (UTC)'])[:10],
                     'Status':status})
    label='Cycle peak (research)'
    if peak is None or peak.empty:
        rows.append(absent(label,peak is None))
    else:
        # The existing peak ledger reader sorts by actual timestamp and ID.
        first,latest=peak.iloc[0],peak.iloc[-1]
        rows.append({'Target':label,'Calendar reference¹':'—','First saved':first.Midpoint,
                     'Latest saved':latest.Midpoint,'Shift²':_exec_shift(first.Midpoint,latest.Midpoint),
                     'Latest issued (UTC)':str(latest['Recorded (UTC)'])[:10],
                     'Status':str(latest.Model)+' · final peak unscored'})
    return pd.DataFrame(rows)


# Phase 10E Step 2: chart-first executive presentation. Stage colors indicate
# the type of milestone, not a probability or a recommendation to transact.
ROADMAP_COLORS={
    'Accumulate':'#d69b10','Recovery buy':'#16a34a',
    'Hold':'#2563eb','Exit watch':'#dc2626','Peak':'#7c3aed',
}


def _compact_stage_card(title, item, accent, observed_date=None):
    value,tone,_=item
    fg,_=PALETTE[tone]
    date_note=f'First trigger · {observed_date:%b %d, %Y}' if observed_date is not None else ''
    note_html=('<div style="font-size:.76rem;opacity:.8;margin-top:5px">'+escape(date_note)+'</div>') if date_note else ''
    st.markdown(
        '<div style="border:1px solid rgba(128,128,128,.28);border-left:5px solid '+accent+';'
        'border-radius:10px;padding:11px 13px;min-height:104px;'
        'background:linear-gradient(135deg,'+accent+'18,transparent 85%)">'
        '<div style="font-size:.78rem;font-weight:750;color:'+accent+'">'+escape(title.upper())+'</div>'
        '<div style="font-size:1.09rem;font-weight:850;margin-top:6px;color:'+fg+'">'+escape(value)+'</div>'
        +note_html+'</div>',unsafe_allow_html=True)


def executive_historical_windows(signals):
    """Same first-trigger calendar analog calculation as the detailed page.

    Only fully observed earlier cycles contribute; never fit new parameters.
    This display helper is kept independent of the Streamlit page entrypoint.
    """
    bounds=pd.to_datetime(['2014-11-04','2018-11-06','2022-11-08','2026-11-03'])
    x=signals.copy()
    x['date']=pd.to_datetime(x.date,utc=True).dt.tz_convert(None)
    x=x.sort_values('date').reset_index(drop=True)
    rows=[]
    for start,end in zip(bounds[:-1],bounds[1:]):
        section=x.loc[x.date.ge(start)&x.date.lt(end)]
        if not pd.DatetimeIndex(section.date).equals(pd.date_range(start,end-pd.Timedelta(days=1))):
            continue
        for col,stage in [('early_event','Accumulate'),('recovery_entry_event','Recovery buy'),('exit_event','Exit watch')]:
            if section[col].isna().any() or not section[col].isin([True,False]).all():
                raise ValueError('Invalid historical milestone flags')
            found=section.loc[section[col].astype(bool),'date']
            if len(found):
                rows.append({'Cycle':int(start.year),'Stage':stage,'Offset':int((found.iloc[0]-start).days)})
    h=pd.DataFrame(rows,columns=['Cycle','Stage','Offset'])
    result=[]
    for stage in ('Accumulate','Recovery buy','Exit watch'):
        sample=h.loc[h.Stage.eq(stage),'Offset'].astype(int)
        if len(sample)<2:
            continue
        result.append({'Stage':stage,'Cycles observed':len(sample),
                       'Earliest':bounds[-1]+pd.Timedelta(days=int(sample.min())),
                       'Middle':bounds[-1]+pd.Timedelta(days=int(np.median(sample))),
                       'Latest':bounds[-1]+pd.Timedelta(days=int(sample.max()))})
    return h,pd.DataFrame(result,columns=['Stage','Cycles observed','Earliest','Middle','Latest'])


def _executive_cycle_data(signals,daily,fresh):
    observed=executive_cycle_milestones(signals)
    risk_now=persistence=None
    try:
        from macro_exit_intelligence import build_exit_risk
        from macro_adaptive_timing import current_watch_persistence
        risk=build_exit_risk(daily)
        if risk.date.iloc[-1]!=pd.to_datetime(signals.date.iloc[-1],utc=True).tz_convert(None):
            raise ValueError('Market-risk and signal candles disagree')
        risk_now=risk.iloc[-1]
        persistence=current_watch_persistence(risk)
    except Exception:
        risk_now=persistence=None
    cards=executive_stage_cards(signals,observed,risk_now,persistence)
    official=records=peak=None
    try:
        from macro_adaptive_timing import _peak_history_credentials
        credentials=_peak_history_credentials()
    except Exception:
        credentials=None
    if credentials is not None:
        try:
            from macro_adaptive_ledger_view import read_issuances, summarize_issuances
            records=read_issuances(*credentials)
            official=summarize_issuances(records,observed,signals.date.iloc[-1])
        except Exception:
            official=records=None
        try:
            from macro_adaptive_timing import read_peak_research_history, peak_research_history_rows
            peak=peak_research_history_rows(read_peak_research_history(*credentials))
        except Exception:
            peak=None
    return {'observed':observed,'cards':cards,'official':official,
            'records':records,'peak':peak,'fresh':bool(fresh)}


def executive_roadmap_rows(signals,data):
    """Calendar, ACTUAL saved adaptive, and separate saved peak analog lanes.

    Unissued or unavailable ranges stay blank; no live recomputation is passed
    off as a recorded issuance. Holding is the original conditional calendar
    illustration, not a safe period or a trade.
    """
    _,windows=executive_historical_windows(signals)
    fixed={r.Stage:r for r in windows.itertuples(index=False)}
    official,records,peak=data['official'],data['records'],data['peak']
    observed=data['observed']
    lanes=[]
    def window(label,stage,kind,start=None,mid=None,end=None,actual=None,note=''):
        lo,middle,hi=[pd.Timestamp(d) if d is not None and pd.notna(d) else None for d in (start,mid,end)]
        if (lo is not None or middle is not None or hi is not None) and not (lo is not None and middle is not None and hi is not None and lo<=middle<=hi):
            raise ValueError('Executive roadmap received invalid forecast dates')
        lanes.append({'label':label,'stage':stage,'kind':kind,'start':lo,'mid':middle,'end':hi,
                      'observed':actual,'note':note})
    def fixed_lane(label,stage):
        r=fixed.get(stage)
        if r is None:
            window(label,stage,'calendar',actual=observed.get(stage),note='Insufficient earlier cycles')
        else:
            window(label,stage,'calendar',r.Earliest,r.Middle,r.Latest,
                   actual=observed.get(stage),note='Historical calendar analog, not an issuance')
    def official_lane(label,stage):
        if official is None:
            window(label,stage,'saved',note='History unavailable'); return
        group=official.loc[official.Stage.eq(stage)].sort_values('Version') if not official.empty else official
        if group.empty:
            window(label,stage,'saved',note='Not issued'); return
        latest=group.iloc[-1]
        matches=[r for r in records if r['id']==latest['Record ID']]
        if len(matches)!=1:
            window(label,stage,'saved',note='History unavailable'); return
        rec=matches[0]
        window(label,stage,'saved',rec['earliest_utc'],rec['middle_utc'],rec['latest_utc'],
               note='Actual saved official issuance · '+str(latest['Issued at (UTC)'])[:10])
    fixed_lane('Accumulate','Accumulate')
    fixed_lane('Recovery · calendar','Recovery buy')
    official_lane('Recovery · saved adaptive','Recovery buy')
    recovery,exit_analog=fixed.get('Recovery buy'),fixed.get('Exit watch')
    if recovery is not None and exit_analog is not None and exit_analog.Earliest>recovery.Middle+pd.Timedelta(days=1):
        begin=recovery.Middle+pd.Timedelta(days=1)
        window('Hold / monitor · conditional','Hold','conditional',begin,begin,exit_analog.Earliest,
               note='Calendar illustration only; not a predicted safe interval')
    else:
        window('Hold / monitor · conditional','Hold','conditional',note='Conditional on observed recovery')
    fixed_lane('Exit Watch · calendar','Exit watch')
    official_lane('Exit Watch · saved adaptive','Exit watch')
    if peak is None:
        window('Cycle peak · research','Peak','research',note='History unavailable')
    elif peak.empty:
        window('Cycle peak · research','Peak','research',note='Not recorded')
    else:
        last=peak.iloc[-1]
        window('Cycle peak · research','Peak','research',last.Earliest,last.Midpoint,last.Latest,
               note='Actual saved research analog · '+str(last.Model))
    return lanes


def _roadmap_chart(signals,data):
    lanes=executive_roadmap_rows(signals,data)
    base,end=pd.Timestamp('2026-11-03'),pd.Timestamp('2030-11-05')
    last=pd.to_datetime(signals.date.iloc[-1],utc=True).tz_convert(None)
    fig=go.Figure()
    for i,lane in enumerate(lanes):
        color=ROADMAP_COLORS[lane['stage']]
        label=lane['label']
        start,mid,finish=lane['start'],lane['mid'],lane['end']
        actual=lane['observed']
        if start is not None:
            kind=lane['kind']
            dotted=kind=='conditional'
            fig.add_trace(go.Scatter(
                x=[start,finish],y=[i,i],mode='lines',
                line=dict(color=color,width=9 if dotted else 17,dash='dot' if dotted else 'solid'),
                opacity=.45 if kind in ('calendar','conditional') else .90,
                showlegend=False,
                hovertemplate=(label+'<br>'+f'{start:%b %d, %Y} – {finish:%b %d, %Y}'
                               +'<br>'+lane['note']+'<extra></extra>')))
            if not dotted:
                # If an observed accumulation marker is nearby, avoid two
                # overlapping labels. All values are still available on hover.
                caption='' if actual is not None and abs((pd.Timestamp(actual)-mid).days)<75 else f'{mid:%b %d, %Y}'
                # Dates near the end of the fixed cycle are placed to the left.
                textposition='top left' if (end-mid).days<130 else 'top center'
                fig.add_trace(go.Scatter(
                    x=[mid],y=[i],mode='markers+text',text=[caption],textposition=textposition,
                    textfont=dict(size=12,color=color),
                    marker=dict(size=12,color=color,symbol='diamond',line=dict(width=1,color='white')),
                    showlegend=False,cliponaxis=False,
                    hovertemplate=label+'<br>Midpoint: %{x|%b %d, %Y}<extra></extra>'))
        elif actual is None:
            fig.add_annotation(x=base+pd.Timedelta(days=105),y=i,text=escape(lane['note']),
                               showarrow=False,xanchor='left',font=dict(size=12,color='#64748b'))
        if actual is not None:
            fig.add_trace(go.Scatter(
                x=[actual],y=[i],mode='markers+text',text=[f'Observed {actual:%b %d, %Y}'],
                textposition='top right',textfont=dict(size=12),
                marker=dict(size=12,color='#0f766e',symbol='circle',line=dict(width=2,color='white')),
                cliponaxis=False,showlegend=False,
                hovertemplate='Observed milestone: %{x|%b %d, %Y}<extra></extra>'))
    fig.add_vline(x=last,line=dict(color='#64748b',dash='dash',width=2))
    fig.add_annotation(x=last,y=1.04,xref='x',yref='paper',text='LAST CANDLE',
                       xanchor='left',showarrow=False,font=dict(size=10,color='#64748b'))
    fig.update_layout(height=418,margin=dict(l=12,r=45,t=24,b=30),showlegend=False,
        hovermode='closest',
        xaxis=dict(range=[base,end],tickformat='%b %Y',dtick='M6',showgrid=True,
                   gridcolor='rgba(128,128,128,.14)',title=None,ticks='outside'),
        yaxis=dict(tickmode='array',tickvals=list(range(len(lanes))),
                   ticktext=[lane['label'] for lane in lanes],range=[len(lanes)-.45,-.55],
                   showgrid=False,zeroline=False,automargin=True))
    st.plotly_chart(fig,use_container_width=True,config={'displaylogo':False,'scrollZoom':True})


def _render_executive_details(data,v,daily,period,scoped):
    with st.expander('Forecast records, assessment explanations and methodology'):
        st.markdown('**Saved cycle forecast timing**')
        official,peak=data['official'],data['peak']
        st.dataframe(executive_recorded_timing(official,peak),hide_index=True,use_container_width=True)
        st.caption('Calendar reference is from the first saved official issuance. Shift is measured from '
                   'first saved to latest saved. Peak research is separate from official Exit Watch. '
                   'An unavailable history source is not a missing issuance.')
        for title,item in zip(('Accumulate','Recovery','Hold / monitor','Exit Watch'),data['cards']):
            st.markdown(f'**{title}: {item[0]}** — {item[2]}')
        st.markdown('**Primary assessment:** '+v['primary'][2])
        st.markdown('**Market structure:** '+v['structure'][0]+'. '+v['structure'][2])
        st.caption('The roadmap uses the same earlier-cycle calendar windows as the detailed outlook. '
                   'Solid saved ranges come from the append-only prospective ledgers; the dotted holding '
                   'interval is a calendar illustration, not a forecast of a safe period. '
                   'No history is reconstructed or written by this display. Detailed analog and evidence research remains below.')
        st.caption(f'Original BTC dashboard S/R pivot and clustering formula · {period} of completed daily BTC closes '
                   f'({len(scoped)} candles). Levels may differ from the main BTC dashboard if its last candle, '
                   'data source or selected range differs.')
        st.caption('Full RSI, MACD, SMA, volume and indicator controls remain on the original BTC dashboard. '
                   'The prospective day-30 recovery-shadow classification is separately issued and tracked.')
        if not data['fresh']:
            st.caption('Observed status is limited to the displayed historical/stale candle. Saved dates remain unchanged.')


def render_executive_overview(signals: pd.DataFrame, daily: pd.DataFrame, fresh: bool, *, defer_details: bool = False):
    st.subheader('Executive overview · BTC')
    try:
        v=executive_snapshot(signals,daily,fresh)
    except (ValueError,KeyError,TypeError,IndexError) as exc:
        st.warning(f'Executive overview unavailable: {exc}')
        return
    st.caption(f"Completed UTC candle: {v['date']} · "+
               ('Freshness verified' if v['fresh'] else 'Historical / stale — not live')+
               ' · Research, not trade instructions')
    name,tone,_=v['primary'];color,bg=PALETTE[tone]
    st.markdown(
        '<div style="border-radius:12px;border:1px solid rgba(128,128,128,.25);'
        'border-left:6px solid '+color+';background:linear-gradient(90deg,'+bg+'bb,transparent 85%);'
        'padding:11px 16px">'
        '<div style="font-size:.75rem;font-weight:750;opacity:.75">PRIMARY ASSESSMENT</div>'
        '<div style="font-size:1.65rem;font-weight:850;color:'+color+'">'+escape(name)+'</div>'
        '<div style="font-size:.85rem">Market structure: '+escape(v['structure'][0])+'</div></div>',
        unsafe_allow_html=True)
    data=None
    try:
        data=_executive_cycle_data(signals,daily,fresh)
        observed=data['observed']
        for col,title,item,stage,accent in zip(
            st.columns(4),('Accumulate','Recovery','Hold / monitor','Exit Watch'),data['cards'],
            ('Accumulate','Recovery buy',None,'Exit watch'),
            (ROADMAP_COLORS['Accumulate'],ROADMAP_COLORS['Recovery buy'],ROADMAP_COLORS['Hold'],ROADMAP_COLORS['Exit watch'])):
            with col: _compact_stage_card(title,item,accent,observed.get(stage))
    except (ValueError,KeyError,TypeError,IndexError,OverflowError):
        data=None
        st.caption('Integrated cycle view unavailable; existing assessments shown.')
        for col,title,item in zip(st.columns(3),
                                 ('Market structure','Recovery confirmation','Cycle exit risk'),
                                 (v['structure'],v['recovery'],v['exit_risk'])):
            with col: _card(title,item[0],item[2],item[1])

    st.markdown('**BTC price & support / resistance**')
    period=st.selectbox('S/R time range',['1mo','1y','2y','5y','max'],index=1,
                        key='macro_exec_sr_time_range',
                        help='Same original BTC dashboard calculation. Daily candle ranges only.')
    support,resistance,all_supports,all_resistances,scoped=matching_btc_sr(daily,period)
    for col,label,val in zip(st.columns(3),
                             ('BTC last completed close','Nearest support','Nearest resistance'),
                             (v['price'],support,resistance)):
        col.metric(label,f'${val:,.2f}' if val is not None else 'Not established',
                   delta=(f'{(val/v["price"]-1)*100:+.1f}% vs close' if val is not None and label!='BTC last completed close' else None),
                   delta_color='off')
    _price_chart(scoped,v['price'],support,resistance)

    # The same detailed controls and analytics remain after both charts.
    if data is not None:
        st.subheader('2026–2030 · Cycle roadmap')
        st.caption('Pale = calendar analog · Solid = saved forecast · Diamonds = midpoints · Circles = observed milestones · Dotted blue = conditional, not a safe holding period.')
        try:
            _roadmap_chart(signals,data)
        except (ValueError,KeyError,TypeError,IndexError,OverflowError):
            st.info('Executive roadmap unavailable; the detailed cycle outlook is still available below.')
    detail_context = {
        'data': data, 'snapshot': v, 'daily': daily, 'period': period,
        'scoped': scoped, 'all_supports': all_supports,
        'all_resistances': all_resistances,
    }
    if not defer_details:
        render_executive_research(detail_context)
    return detail_context


def render_executive_research(detail_context):
    """Render existing lower executive details only when the page requests them."""
    if detail_context is None:
        return
    data=detail_context['data']
    v=detail_context['snapshot']
    daily=detail_context['daily']
    period=detail_context['period']
    scoped=detail_context['scoped']
    all_supports=detail_context['all_supports']
    all_resistances=detail_context['all_resistances']
    if data is not None:
        _render_executive_details(data,v,daily,period,scoped)
    else:
        with st.expander('Assessment explanations and methodology'):
            st.markdown('**Primary assessment:** '+v['primary'][2])
            st.markdown('**Market structure:** '+v['structure'][2])
            st.caption('Research classifications are not validated probabilities or trade instructions.')
    with st.expander('Other original-algorithm pivot levels for selected range'):
        if all_supports or all_resistances:
            st.dataframe(pd.DataFrame({
                'Support levels (USD)':pd.Series(sorted(all_supports,reverse=True)),
                'Resistance levels (USD)':pd.Series(sorted(all_resistances))
            }),hide_index=True,use_container_width=True)
        else:
            st.info('Not enough completed daily candles or no confirmed pivot levels for this range.')
    with st.expander('Additional 30/90-day closing-price extremes (not S/R)'):
        for col,label,val in zip(st.columns(4),
            ('30d closing low','30d closing high','90d closing low','90d closing high'),
            (v['low30'],v['high30'],v['low90'],v['high90'])):
            col.metric(label,f'${val:,.0f}' if np.isfinite(val) else 'N/A')


def _self_test() -> None:
    n=700
    vals=np.r_[np.linspace(150,300,380),np.linspace(300,190,n-380)]
    days=pd.date_range('2024-01-01',periods=n)
    d=pd.DataFrame({'date':days,'close':vals})
    s=pd.DataFrame({'date':days,'early_confirmed':False,'recovery_confirmed':False,
                    'recent_early':False,'exit_confirmed':False})
    a=executive_snapshot(s,d,True)
    assert a['primary'][0]=='WAIT / MONITOR'
    assert a['low30']<=a['price']<=a['high30']
    b=executive_snapshot(s,d.assign(close=d.close.where(d.index<n-1,350)),True)
    assert a['price']!=b['price']
    assert a['date']==b['date']
    # The exact BTC pivot algorithm identifies confirmed pivots after its right wing.
    values=[100,105,110,105,100,95,100,105,110,105,100,95,100,105,100,95,100]
    su,re=detect_support_resistance(values,window=2,tolerance=0.015,pivot_eps=0.002)
    assert nearest_sr_from_lists(100,su,re)==(95.0,105.0)
    su,re,_,_,scoped=matching_btc_sr(d,'1y')
    assert 360<=len(scoped)<=366
    assert su is None or su<a['price']
    assert re is None or re>a['price']
    print('Phase 9L Step 3 executive support/resistance self-test passed')

if __name__=='__main__':
    _self_test()
