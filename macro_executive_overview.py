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


def _render_executive_cycle(signals, daily, fresh):
    """Optional additional context; failure never hides the existing price/S/R."""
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
        # Keep the official legacy information available on partial failure.
        risk_now=persistence=None
    cards=executive_stage_cards(signals,observed,risk_now,persistence)
    for col,title,item in zip(st.columns(4),('Accumulate','Recovery','Hold / monitor','Exit Watch'),cards):
        with col: _card(title,item[0],item[2],item[1])
    st.markdown('**Saved cycle forecast timing**')
    official=peak=None
    try:
        from macro_adaptive_timing import _peak_history_credentials
        credentials=_peak_history_credentials()
    except Exception:
        credentials=None
    if credentials is not None:
        try:
            from macro_adaptive_ledger_view import read_issuances, summarize_issuances
            official=summarize_issuances(read_issuances(*credentials),observed,signals.date.iloc[-1])
        except Exception:
            official=None
        try:
            from macro_adaptive_timing import read_peak_research_history, peak_research_history_rows
            peak=peak_research_history_rows(read_peak_research_history(*credentials))
        except Exception:
            peak=None
    st.dataframe(executive_recorded_timing(official,peak),hide_index=True,use_container_width=True)
    st.caption('¹ Calendar reference from the first saved official issuance. ² Shift from first saved '
               'to latest saved midpoint, not from the calendar reference. Peak research is separate '
               'from official Exit Watch. Dates are recorded forecasts, not observed signals.')
    if official is None or peak is None:
        st.caption('An unavailable history source is not a missing issuance. Other dashboard sections remain usable.')
    if not fresh:
        st.caption('Observed status is limited to the displayed historical/stale candle. Saved dates remain unchanged.')


def render_executive_overview(signals: pd.DataFrame, daily: pd.DataFrame, fresh: bool) -> None:
    st.subheader('Executive overview · BTC')
    try:
        v=executive_snapshot(signals,daily,fresh)
    except (ValueError,KeyError,TypeError,IndexError) as exc:
        st.warning(f'Executive overview unavailable: {exc}')
        return
    st.caption(f"Completed BTC UTC candle: {v['date']} · " +
               ('Current completed-candle data' if v['fresh'] else 'Historical / stale candle — not live') +
               ' · Research classifications only')
    name,tone,explanation=v['primary'];color,bg=PALETTE[tone]
    combined=explanation+' Market structure: '+v['structure'][0]+'. '+v['structure'][2]+' Recovery: '+v['recovery'][0]+'.'
    st.markdown(
        '<div style="border-radius:14px;border:1px solid rgba(128,128,128,.25);'
        'border-left:6px solid '+color+';background:linear-gradient(90deg,'+bg+'88,transparent 70%);'
        'padding:16px 19px">'
        '<div style="font-size:.76rem;opacity:.8;font-weight:750">PRIMARY MARKET ASSESSMENT</div>'
        '<div style="font-size:1.55rem;font-weight:850;color:'+color+'">'+escape(name)+'</div>'
        '<div style="font-size:.88rem;line-height:1.5">'+escape(combined)+'</div></div>',
        unsafe_allow_html=True)
    try:
        _render_executive_cycle(signals,daily,fresh)
    except (ValueError,KeyError,TypeError,IndexError,OverflowError):
        # Keep the deployed overview if observed milestones are unavailable.
        st.caption('Integrated cycle timing unavailable; showing existing assessments.')
        for col,title,item in zip(st.columns(3),
                                 ('Market structure','Recovery confirmation','Cycle exit risk'),
                                 (v['structure'],v['recovery'],v['exit_risk'])):
            with col: _card(title,item[0],item[2],item[1])

    st.markdown('**BTC price & support / resistance**')
    period = st.selectbox('S/R calculation time range (same selection as BTC dashboard)',
                          ['1mo','1y','2y','5y','max'], index=1,
                          key='macro_exec_sr_time_range',
                          help='The original BTC dashboard defaults to 1y. Use the same time range on both pages to compare. Intraday ranges are unavailable on this completed-daily-candle page.')
    support, resistance, all_supports, all_resistances, scoped = matching_btc_sr(daily,period)
    for col,label,val in zip(st.columns(3),
                             ('BTC last completed close','Nearest support','Nearest resistance'),
                             (v['price'],support,resistance)):
        col.metric(label, f'${val:,.2f}' if val is not None else 'Not established',
                   delta=(f'{(val/v["price"]-1)*100:+.1f}% vs close' if val is not None and label!='BTC last completed close' else None),
                   delta_color='off')
    st.caption(f'Original BTC dashboard S/R pivot and clustering formula · {period} of completed daily BTC closes '
               f'({len(scoped)} candles). Calculated using the macro page’s validated source. '
               'Levels may differ from the main BTC dashboard if its last candle, data source or selected range differs.')
    _price_chart(scoped,v['price'],support,resistance)
    st.caption('Interactive chart: completed BTC closes, zoom/pan and dotted hover crosshair. '
               'Full RSI, MACD, SMA, volume and indicator controls remain on the original BTC dashboard.')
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
    st.caption('All statuses are experimental research, not validated probabilities or trade instructions. '
               'The prospective day-30 recovery-shadow classification is separately issued and tracked.')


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
