"""Phase 9L Step 2 — visual BTC macro executive overview (DEV, read-only).

Does not replace or claim to reproduce the support/resistance algorithm in
btc_dashboard.py. All displayed prices come from previously loaded completed
UTC BTC closes, not a live ticker. No persistence or network calls.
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


def _observed_swing_reference(daily: pd.DataFrame, price: float, lookback: int = 180, wing: int = 4):
    """Nearby *closing-price* swing pivots, NOT original BTC support/resistance.

    A pivot is recognized only after wing subsequent completed candles, so it
    never marks the unfinished right edge as a confirmed historic pivot.
    """
    a=pd.to_numeric(daily['close'],errors='coerce').to_numpy(dtype=float)[-lookback:]
    if len(a)<2*wing+1 or not np.isfinite(a).all():
        return None,None
    lows=[];highs=[]
    for i in range(wing,len(a)-wing):
        neighborhood=a[i-wing:i+wing+1]
        if a[i]==min(neighborhood) and np.sum(neighborhood==a[i])==1: lows.append(float(a[i]))
        if a[i]==max(neighborhood) and np.sum(neighborhood==a[i])==1: highs.append(float(a[i]))
    supports=[v for v in lows if v<price]
    resistances=[v for v in highs if v>price]
    return (max(supports) if supports else None,
            min(resistances) if resistances else None)


def _price_chart(daily: pd.DataFrame, price: float, support, resistance) -> None:
    x=daily[['date','close']].copy().tail(365)
    x['date']=pd.to_datetime(x.date)
    fig=go.Figure()
    fig.add_trace(go.Scatter(x=x.date,y=x.close,mode='lines',name='Completed UTC close',
                             line={'color':'#3b82f6','width':2.6},
                             hovertemplate='%{x|%b %d, %Y}<br>BTC close: $%{y:,.2f}<extra></extra>'))
    for value,label,color in ((support,'Observed swing low','#16a34a'),
                              (resistance,'Observed swing high','#dc2626')):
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
    combined=explanation+' Market structure: '+v['structure'][0]+'. Recovery: '+v['recovery'][0]+'.'
    st.markdown(
        '<div style="border-radius:14px;border:1px solid rgba(128,128,128,.25);'
        'border-left:6px solid '+color+';background:linear-gradient(90deg,'+bg+'88,transparent 70%);'
        'padding:16px 19px">'
        '<div style="font-size:.76rem;opacity:.8;font-weight:750">PRIMARY MARKET ASSESSMENT</div>'
        '<div style="font-size:1.55rem;font-weight:850;color:'+color+'">'+escape(name)+'</div>'
        '<div style="font-size:.88rem;line-height:1.5">'+escape(combined)+'</div></div>',
        unsafe_allow_html=True)
    for col,title,item in zip(st.columns(3),
                             ('Market structure','Recovery confirmation','Cycle exit risk'),
                             (v['structure'],v['recovery'],v['exit_risk'])):
        with col: _card(title,item[0],item[2],item[1])

    st.markdown('**BTC price & nearby observed levels**')
    # Distinct from established support/resistance in btc_dashboard.py.
    support,resistance=_observed_swing_reference(daily,v['price'])
    for col,label,val in zip(st.columns(3),
                             ('BTC last completed close','Nearby swing-low close','Nearby swing-high close'),
                             (v['price'],support,resistance)):
        col.metric(label, f'${val:,.2f}' if val is not None else 'Not established',
                   delta=(f'{(val/v["price"]-1)*100:+.1f}% vs close' if val is not None and label!='BTC last completed close' else None),
                   delta_color='off')
    st.caption('Swing levels are provisional local extrema of *daily closing prices* over the last 180 candles. '
               'They are NOT the support/resistance calculations on the main BTC price dashboard. '
               'A missing nearby swing is shown as “Not established,” never invented.')
    _price_chart(daily,v['price'],support,resistance)
    st.caption('Interactive chart: completed BTC closes, zoom/pan and dotted hover crosshair. '
               'For the original support/resistance algorithm and full RSI, MACD, SMA, and volume indicators, '
               'keep using the existing BTC price dashboard.')
    with st.expander('Additional historical price references (not support/resistance)'):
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
    sp,rp=_observed_swing_reference(pd.DataFrame({'close':[100,105,110,105,100,95,100,105,110,105,100,95,100,105,100,95,100]}),100,wing=2)
    assert sp==95 and rp==105, (sp,rp)
    print('Phase 9L Step 2 executive overview self-test passed')

if __name__=='__main__':
    _self_test()
