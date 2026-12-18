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
