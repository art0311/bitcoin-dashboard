"""Read-only Phase 9J research dashboard. No live orders or database writes; read-only market data refresh."""
from pathlib import Path
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st
from macro_cycle_live import refresh, current_forecasts

DATA = Path(__file__).resolve().parents[1] / 'macro_cycle_data'

@st.cache_data
def read(name):
    return pd.read_csv(DATA / (name + '.csv'))

CONFIGS = {'Original': (0,36,1,1), 'Highest historical growth': (90,36,1,3), 'Most consistent minimum return': (0,33,1,3)}

@st.cache_data(ttl=900, show_spinner=False)
def refreshed(history):
    return refresh(history)

@st.cache_data(ttl=900, show_spinner=False)
def forecasts(d):
    return current_forecasts(d)

def select_config(df, config):
    keys = ['delay','exit_months','buy_tranches','sell_tranches']
    return df.loc[(df[keys] == pd.Series(config,index=keys)).all(axis=1)].copy()

def score_band(v):
    if v > 80: return 'Very strong'
    if v > 60: return 'Strong'
    if v > 40: return 'Moderate'
    if v > 20: return 'Weak'
    return 'Very weak'


RULES = {
    'Buy and hold':'Buy once at the start; keep BTC until the end.',
    'DCA 12 months':'Invest initial cash in 12 monthly installments; then hold.',
    'Calendar cycle':'Buy after midterm; exit 1,095 days after the midterm signal.',
    'Accumulation / distribution':'Enter at accumulation >=70; exit at distribution >=70.',
    'Technical AI':'Hold BTC when archived 365-day technical Forest forecast is positive; otherwise cash.',
    'Cycle-aware AI':'Hold BTC when archived 365-day cycle-aware Forest forecast is positive; otherwise cash.',
    'Hybrid':'Enter when accumulation >=70 and cycle-aware AI is positive; exit when distribution >=70 or AI is negative.'
}
COLORS = dict(zip(RULES, ['#1764ab','#56a5dc','#d97706','#db2777','#0d9488','#16a34a','#8b5cf6']))

def replay_ledger(prices, trades, start, end, capital):
    """Reconstruct archived fills, not new signals; capital scales the original $10k simulation."""
    px=prices.loc[prices.date.between(pd.Timestamp(start),pd.Timestamp(end)),['date','close']].copy().sort_values('date')
    if px.empty or px.date.duplicated().any() or not px.date.diff().dropna().eq(pd.Timedelta(days=1)).all():
        raise ValueError('Incomplete archived price history')
    t=trades.copy(); t['date']=pd.to_datetime(t.date)
    if not t.date.isin(px.date).all(): raise ValueError('Trade outside price history')
    t=t.merge(px,on='date',validate='many_to_one')
    if not np.allclose(t.price,t.close,rtol=1e-9): raise ValueError('Archived fill price mismatch')
    t['cash_change']=-t.notional-t.cost; t['btc_change']=t.notional/t.price
    changes=t.groupby('date')[['cash_change','btc_change']].sum()
    px=px.join(changes,on='date'); px[['cash_change','btc_change']]=px[['cash_change','btc_change']].fillna(0)
    px['cash']=10000+px.cash_change.cumsum(); px['btc']=px.btc_change.cumsum()
    if (px.cash < -1e-6).any() or (px.btc < -1e-9).any(): raise ValueError('Negative archived balance')
    px['cash']=px.cash.clip(lower=0); px['btc']=px.btc.clip(lower=0)
    px['value']=px.cash+px.btc*px.close
    px['exposure']=100*px.btc*px.close/px.value
    px['state']=np.select([px.btc<1e-9,px.cash<1e-6],['Cash','Hold BTC'],default='Hold BTC + cash')
    if capital==0: px['state']='No capital'; px['exposure']=0.
    px[['cash','btc','value']]*=capital/10000
    return px

def dollars(x): return f'${x:,.2f}'
def pct(x): return f'{x:.2%}'
def multiple(x): return f'{x:.2f}×'

def show_table(df, winner=None, formats=None):
    sty=df.style.format(formats or {},na_rep='—')
    if winner and not df.empty:
        sty=sty.apply(lambda s:['background-color: #166534; color: white' if v==df[winner].max() else '' for v in s],subset=[winner])
    st.dataframe(sty,hide_index=True,use_container_width=True)


def updated_turning_points(cycles, daily):
    """Update only the open cycle using the same completed closes as the page."""
    out = cycles.copy()
    open_rows = out.index[out['retrospective_complete'].eq(False)]
    if len(open_rows) != 1:
        raise ValueError('Expected exactly one provisional cycle')
    i = open_rows[0]
    start = pd.Timestamp(out.at[i, 'peak'])
    p = daily.loc[daily.date.ge(start), ['date', 'close']].sort_values('date').reset_index(drop=True)
    if p.empty or p.date.iloc[0] != start or p.date.duplicated().any() or not p.date.diff().dropna().eq(pd.Timedelta(days=1)).all():
        raise ValueError('Incomplete current-cycle price history')
    if not np.isfinite(p.close).all() or p.close.le(0).any():
        raise ValueError('Invalid current-cycle closing prices')
    # If a new closing high occurs, restart the provisional drawdown from that high.
    peak = p.loc[p.close.idxmax()]
    low = p.loc[p.date.ge(peak.date)].sort_values(['close', 'date']).iloc[0]
    for key, val in {'peak': peak.date.strftime('%Y-%m-%d'), 'peak_close': float(peak.close),
                     'bottom': low.date.strftime('%Y-%m-%d'), 'bottom_close': float(low.close),
                     'drawdown_pct': 100*(low.close/peak.close-1),
                     'peak_to_bottom_days': (low.date-peak.date).days}.items():
        out.at[i,key] = val
    return out




# Phase 9J: research-only adaptive signals. This does not change archived strategies.
ADAPTIVE_NAME = 'Adaptive Market Signals (experimental)'


def adaptive_signals(daily):
    """Chronological signal replay from completed candles, without future-looking inputs.

    Signals are deliberately conservative, exploratory rules, not optimized backtests.
    Execution is *not* simulated; only a next-day hypothetical observation is shown.
    """
    required = ['date', 'close', 'accumulation', 'distribution',
                'recovery_strength', 'weekly_rsi14', 'drawdown_pct']
    missing = [col for col in required if col not in daily.columns]
    if missing:
        raise ValueError(f'Missing adaptive signal columns: {", ".join(missing)}')
    x = daily[required].copy().sort_values('date').reset_index(drop=True)
    x['date'] = pd.to_datetime(x['date'])
    if x.date.duplicated().any() or not x.date.diff().dropna().eq(pd.Timedelta(days=1)).all():
        raise ValueError('Adaptive signals require continuous completed daily candles')
    if x['close'].isna().any() or x.close.le(0).any():
        raise ValueError('Invalid daily prices')
    # Past-only moving averages. No centered windows or backfilled observations.
    x['sma30'] = x.close.rolling(30, min_periods=30).mean()
    x['sma90'] = x.close.rolling(90, min_periods=90).mean()
    x['sma30_rising'] = x.sma30 > x.sma30.shift(7)
    x['trend_recovered'] = (x.close > x.sma30) & x.sma30_rising
    x['trend_breakdown'] = (x.close < x.sma30) & (~x.sma30_rising)
    x['entry_ready'] = (
        x.accumulation.ge(65) & x.recovery_strength.ge(50)
        & x.weekly_rsi14.between(35, 65, inclusive='both')
        & x.drawdown_pct.le(-20) & x.trend_recovered
        & x.distribution.lt(65)
    )
    x['exit_ready'] = (
        x.distribution.ge(70)
        & (x.trend_breakdown | x.weekly_rsi14.gt(70))
    )
    # Two consecutive completed candles reduce one-day signal noise.
    x['entry_confirmed'] = x.entry_ready & x.entry_ready.shift(1, fill_value=False)
    x['exit_confirmed'] = x.exit_ready & x.exit_ready.shift(1, fill_value=False)
    # Rules are *diagnostics* independent of portfolio position.
    x['Signal'] = np.select(
        [x.exit_confirmed, x.entry_confirmed, x.exit_ready, x.entry_ready],
        ['Exit conditions confirmed', 'Entry conditions confirmed',
         'Exit watch', 'Entry watch'], default='No confirmed signal')
    return x


def render_adaptive_ai(daily, fresh):
    """Show *current* cycle-aware forecasts only; never repaint past signals with today's forecast."""
    st.markdown('**Current cycle-aware AI outlook (separate confirmation)**')
    if not fresh:
        st.info('Current AI confirmation is withheld until the latest completed UTC candle passes the source check. The technical assessment above remains historical.')
        return
    try:
        outlook = forecasts(daily)
    except (ValueError, KeyError, TypeError, IndexError) as exc:
        st.warning(f'Current AI outlook unavailable: {exc}')
        return
    if outlook.empty:
        st.info('Insufficient eligible model-training history for a current AI outlook.')
        return
    rows = []
    for _, r in outlook.sort_values('Horizon (days)').iterrows():
        rows.append({
            'Horizon': f"{int(r['Horizon (days)'])} days",
            'Direction': r['Direction'],
            'Estimated model return': f"{r['Model return (%)']:+.2f}%",
            'Target candle (UTC)': str(r['Target candle']),
            'Training rows': int(r['Training rows']),
        })
    st.dataframe(pd.DataFrame(rows), hide_index=True, use_container_width=True)
    directions = outlook['Direction'].tolist()
    if all(v == 'Up' for v in directions):
        assessment = 'All available horizons are bullish.'
    elif all(v == 'Down' for v in directions):
        assessment = 'All available horizons are bearish.'
    else:
        assessment = 'Mixed AI horizons; no uniform directional confirmation.'
    st.caption(f'{assessment} These are uncalibrated cycle-aware Random Forest estimates, not probabilities. This AI outlook does NOT change historical adaptive markers, and does not independently authorize a purchase or sale.')


def render_adaptive_calendar(daily, latest, fresh):
    st.subheader('Adaptive entry / exit intelligence — experimental')
    st.caption('Different from all three fixed calendars. Signals depend on observed completed candles, not a fixed February 2027 purchase date. Read-only; no orders.')
    x = adaptive_signals(daily)
    recent = x[x.date.ge(pd.Timestamp('2026-11-03'))].copy()
    if recent.empty:
        st.info('No completed 2026-cycle candles available for adaptive analysis.')
        return
    now = recent.iloc[-1]
    st.metric('Current technical assessment', now['Signal'])
    if not fresh:
        st.warning('Data is not verified through the latest completed UTC candle. This is a historical snapshot, not a current market recommendation.')
    conditions = [
        ('Accumulation >= 65', now.accumulation, now.accumulation >= 65),
        ('Recovery strength >= 50', now.recovery_strength, now.recovery_strength >= 50),
        ('Weekly RSI 35–65', now.weekly_rsi14, 35 <= now.weekly_rsi14 <= 65),
        ('Drawdown <= -20%', now.drawdown_pct, now.drawdown_pct <= -20),
        ('Price above rising 30-day SMA', now.close, bool(now.trend_recovered)),
        ('Distribution < 65', now.distribution, now.distribution < 65),
    ]
    view = pd.DataFrame([{'Entry condition': k, 'Observed value': f'{v:.1f}' if pd.notna(v) else 'Unavailable', 'Met': bool(ok) if pd.notna(v) else False} for k,v,ok in conditions])
    st.dataframe(view, hide_index=True, use_container_width=True)
    st.caption('Entry requires all six conditions for two consecutive completed candles. Exit requires distribution >= 70 and either trend breakdown or weekly RSI > 70, also for two candles. These thresholds are research defaults, not historically optimized.')
    render_adaptive_ai(daily, fresh)
    # Show every change into a *confirmed* entry/exit condition; no unverified future dates.
    events = recent.loc[
        (recent.entry_confirmed & ~recent.entry_confirmed.shift(1, fill_value=False))
        | (recent.exit_confirmed & ~recent.exit_confirmed.shift(1, fill_value=False))
    ].copy()
    st.markdown('**Observed signal history since November 3, 2026**')
    if events.empty:
        st.info('No confirmed adaptive entry or exit signals yet. No future transaction date is assigned.')
    else:
        event_rows=[]
        for _, r in events.iterrows():
            following = x.loc[x.date.eq(r.date + pd.Timedelta(days=1))]
            event_rows.append({
                'Signal date (UTC)': r.date.date(),
                'Signal': r['Signal'],
                'BTC closing price ($)': round(float(r.close), 2),
                'Next completed candle': following.iloc[0].date.date() if not following.empty else 'Not observed yet',
                'Next closing price ($)': round(float(following.iloc[0].close), 2) if not following.empty else None,
            })
        st.dataframe(pd.DataFrame(event_rows).iloc[::-1], hide_index=True, use_container_width=True)
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=recent.date, y=recent.close, mode='lines', name='BTC close', line=dict(width=2)))
    for col, name, color, symbol in [
        ('entry_confirmed', 'Entry confirmed', '#16a34a', 'triangle-up'),
        ('exit_confirmed', 'Exit confirmed', '#dc2626', 'triangle-down')]:
        signals = recent.loc[recent[col] & ~recent[col].shift(1, fill_value=False)]
        if not signals.empty:
            fig.add_trace(go.Scatter(x=signals.date, y=signals.close, mode='markers', name=name,
                                     marker=dict(color=color, size=13, symbol=symbol)))
    fig.update_layout(xaxis_title='Completed candle date (UTC)', yaxis_title='BTC close ($)',
                      hovermode='x unified', legend_title='Observed signals')
    st.plotly_chart(fig, use_container_width=True)
    st.caption('Markers indicate diagnostic conditions at the candle close, not filled trades or proven bottoms/tops. No future signal, return, or execution price is predicted. Chronological AI backtesting is a separate validation step.')

def main():
    st.set_page_config(page_title='Macro Cycle Intelligence', layout='wide')
    st.title('Bitcoin Macro Cycle Intelligence')
    st.caption('Phase 9J • Experimental long-term investment research • Read-only')
    try:
        indicators=read('daily_indicators'); scores=read('daily_scores'); cycles=read('cycle_comparison')
        metrics=read('metrics'); nonoverlap=read('nonoverlap_metrics'); strategies=read('strategy_metrics'); equity=read('equity_curves')
        sensitivity=read('sensitivity'); forward=read('forward_selection')
        d=indicators.merge(scores,on=['date','close'],validate='one_to_one').sort_values('date')
        if len(d)!=len(indicators) or len(d)!=len(scores): raise ValueError('Research dates or prices do not match')
        d['date']=pd.to_datetime(d.date); latest=d.iloc[-1]
    except (OSError,ValueError,KeyError) as exc:
        st.error(f'Research files unavailable or inconsistent: {exc}'); st.stop(); return
    frozen=d.copy(); source_ok=False
    if st.checkbox('Refresh completed daily candles',value=True):
        try:
            with st.spinner('Checking recent BTC candles…'):
                d,error=refreshed(frozen.set_index('date').close)
            latest=d.iloc[-1]; source_ok=True
            st.caption(f'Yahoo Finance overlap check: maximum difference {error:.2%}. Historical source retained; new completed closes appended.')
        except Exception as exc:
            st.warning(f'Refresh unavailable: {exc}. Showing frozen research only.')
    expected=pd.Timestamp.now(tz='UTC').tz_localize(None).normalize()-pd.Timedelta(days=1)
    fresh=source_ok and latest.date==expected
    if fresh: st.info(f'Completed daily candle through {latest.date:%Y-%m-%d} UTC. Experimental scores, not probabilities or trade instructions.')
    else: st.warning(f'Historical snapshot through {latest.date:%Y-%m-%d} UTC — not live market data. Source prices have not been independently cross-validated. Scores are not probabilities or trade instructions.')
    cols=st.columns(4)
    cols[0].metric('BTC completed close' if fresh else 'BTC research close',f'${latest.close:,.2f}')
    for col,label,key in zip(cols[1:],['Accumulation','Distribution','Recovery strength'],['accumulation','distribution','recovery_strength']):
        v=latest[key]; col.metric(label,f'{v:.1f}/100' if pd.notna(v) else 'Unavailable')
        if pd.notna(v):
            color='green' if v>60 else 'orange' if v>40 else 'red' if v>20 else 'gray'
            if key=='distribution' and v>60: color='red'
            col.markdown(f':{color}[● {score_band(v)}]')
            col.progress(float(np.clip(v/100,0,1)))
    a,di,r=latest.accumulation,latest.distribution,latest.recovery_strength
    phase=('Distribution conditions' if di>=60 else 'Accumulation / early recovery' if a>=60 and r>=50 else 'Accumulation conditions; recovery unconfirmed' if a>=60 else 'Recovery / expansion conditions' if r>=60 else 'Mixed / uncertain') if pd.notna([a,di,r]).all() else 'Unavailable'
    st.markdown(f'**Estimated conditions (heuristic):** {phase}')
    cols=st.columns(4)
    for col,label,value in zip(cols,['Weekly RSI','ATH drawdown','Days since ATH','Days since midterm'],[f'{latest.weekly_rsi14:.2f}',f'{latest.drawdown_pct:.1f}%',str(int(latest.days_since_ath)),str(int(latest.days_from_nearest_midterm))]): col.metric(label,value)
    tabs=st.tabs(['Cycle calendar','Historical overlay','Score history','AI research','Strategy simulator'])
    with tabs[0]:
        st.subheader('2026–2030 calendar scenarios')
        election=pd.Timestamp('2026-11-03'); end=pd.Timestamp('2030-11-05')
        st.progress(float(np.clip((latest.date-election).days/(end-election).days,0,1)))
        st.caption('Calendar elapsed as of displayed candle; not a measured market phase.')
        choice=st.selectbox('Calendar configuration', list(CONFIGS) + [ADAPTIVE_NAME])
        if choice == ADAPTIVE_NAME:
            try:
                render_adaptive_calendar(d, latest, fresh)
            except (ValueError, KeyError, TypeError) as exc:
                st.warning(f'Adaptive signals unavailable: {exc}')
        else:
            delay,months,buys,sells=CONFIGS[choice]
            dates=[]
            for label,base,n in [('Purchase',election+pd.Timedelta(days=delay),buys),('Sale',election+pd.Timedelta(days=1095) if months==36 else election+pd.DateOffset(months=months),sells)]:
                for i in range(n): dates.append({'Scenario event':f'{label} {i+1}/{n}','Signal date':(base+pd.Timedelta(days=30*i)).date(),'Execution date':(base+pd.Timedelta(days=30*i+1)).date()})
            st.dataframe(pd.DataFrame(dates),hide_index=True,use_container_width=True)
            st.caption('Mechanical hypothetical dates, not orders or predicted turning points. No orders are submitted.')
        st.subheader('Historical turning points')
        try:
            turning = updated_turning_points(cycles, d)
            table = turning[['peak','peak_close','bottom','bottom_close','drawdown_pct','peak_to_bottom_days','retrospective_complete']].copy()
            table.columns = ['Peak date','Peak close ($)','Bottom / observed low date','Bottom / observed low ($)','Drawdown (%)','Peak-to-low days','Complete']
            styled = table.style.apply(lambda row: ['background-color: #fff3b0; color: #332900' if not row['Complete'] else '' for _ in row], axis=1)
            st.dataframe(styled,hide_index=True,use_container_width=True,column_config={'Peak close ($)':st.column_config.NumberColumn(format='$%.2f'),'Bottom / observed low ($)':st.column_config.NumberColumn(format='$%.2f'),'Drawdown (%)':st.column_config.NumberColumn(format='%.1f%%')})
            st.caption(f'Prices through {latest.date:%Y-%m-%d} UTC ({"latest completed candle" if fresh else "historical or stale snapshot"}). Yellow row = provisional current-cycle closing low, not a confirmed bottom. Completed cycles remain archived. Peak-to-low days count to the observed low, not to today. A new closing high resets the provisional drawdown.')
        except (ValueError, KeyError) as exc:
            st.warning(f'Current-cycle turning points unavailable: {exc}')
    with tabs[1]:
        st.subheader('Election-aligned price paths')
        selected=st.multiselect('Historical cycles to compare',['2014','2018','2022'],default=['2022'])
        include_current=st.checkbox('Include current 2026 cycle',value=True)
        same_window=st.checkbox('Compare only through current cycle day',value=False)
        log_scale=st.checkbox('Log scale',value=True)
        active=selected+(['2026'] if include_current else [])
        paths=[]
        for year,day in [(2014,'2014-11-04'),(2018,'2018-11-06'),(2022,'2022-11-08'),(2026,'2026-11-03')]:
            if str(year) not in active: continue
            event=pd.Timestamp(day); base=d.loc[d.date.eq(event),'close'].iloc[0]
            p=d.loc[d.date.between(event-pd.Timedelta(days=180),event+pd.Timedelta(days=1095)),['date','close']].copy()
            p['Days from election']=(p.date-event).dt.days; p['Indexed price']=100*p.close/base; p['Cycle']=str(year); paths.append(p)
        if paths:
            chart=pd.concat(paths)
            if same_window: chart=chart[chart['Days from election']<=(latest.date-pd.Timestamp('2026-11-03')).days]
            fig=px.line(chart,x='Days from election',y='Indexed price',color='Cycle',log_y=log_scale,color_discrete_map={'2014':'#1764ab','2018':'#8b5cf6','2022':'#e07a16','2026':'#16a34a'},hover_data={'date':True,'close':':,.2f'})
            fig.update_traces(line_width=2); fig.for_each_trace(lambda tr: tr.update(line_width=4) if tr.name=='2026' else None)
            fig.add_vline(x=0,line_dash='dot'); st.plotly_chart(fig,use_container_width=True)
        else: st.info('Select at least one cycle.')
        st.caption('Election close = 100. The 2026 line stops at the last observed price; no extrapolation.')
    with tabs[2]:
        years=st.selectbox('History window',['All history','Last 5 years','Last 2 years'],index=1)
        p=d if years=='All history' else d[d.date>=latest.date-pd.DateOffset(years=int(years.split()[1]))]
        fig=px.line(p,x='date',y=['accumulation','distribution','recovery_strength'],labels={'value':'Score','variable':'Indicator'},color_discrete_map={'accumulation':'#16a34a','distribution':'#dc2626','recovery_strength':'#d97706'}).update_yaxes(range=[0,100])
        for level in [60,80]: fig.add_hline(y=level,line_dash='dot',annotation_text=f'{level} research reference')
        st.plotly_chart(fig,use_container_width=True)
        st.plotly_chart(px.line(p,x='date',y='close',log_y=True),use_container_width=True)
        st.caption('Phase 9D fixed heuristic rules. Distribution detection remains weak in recent cycles. Missing history is not filled.')
    with tabs[3]:
        if fresh:
            try:
                st.subheader('Experimental current directional forecasts')
                current=forecasts(d)
                if current.empty:
                    st.info('Insufficient eligible training history for current forecasts.')
                else:
                    reference=nonoverlap.loc[nonoverlap.model.eq('Cycle-aware Forest'), ['horizon','n','direction_accuracy']].rename(columns={'horizon':'Horizon (days)'})
                    current=current.merge(reference,on='Horizon (days)',how='left',validate='many_to_one')
                    for col,(_,row) in zip(st.columns(len(current)),current.iterrows()):
                        direction={'Up':('green','Bullish'),'Down':('red','Bearish'),'Flat':('gray','Neutral')}.get(row['Direction'],('gray','Unavailable'))
                        col.markdown(f"**{int(row['Horizon (days)'])}-day outlook**")
                        col.markdown(f':{direction[0]}[● {direction[1]}]')
                        col.metric('Estimated model return',f"{row['Model return (%)']:+.2f}%")
                        col.caption(f"Target candle: {row['Target candle']}")
                        if pd.notna(row.direction_accuracy) and pd.notna(row.n):
                            col.caption(f'Historical direction: {row.direction_accuracy:.1%} ({int(round(row.direction_accuracy*row.n))}/{int(row.n)} non-overlapping forecasts)')
                        else: col.caption('Historical directional accuracy unavailable')
                        col.caption(f"Training rows: {int(row['Training rows'])}")
                    st.caption('Historical hit rates are not probabilities of the current forecast being correct.')
                st.caption('Cycle-aware Random Forest, Phase 9E fixed configuration. Returns are uncalibrated model estimates; no price targets or saved forecasts.')
            except Exception as exc: st.warning(f'Forecast unavailable: {exc}')
        else: st.info('Current forecasts withheld until the latest completed candle passes the source check. Historical evaluation remains available.')
        st.divider()
        st.subheader('Archived chronological model evaluation')
        h=st.selectbox('Forecast horizon',[90,180,365,730],index=2)
        m=nonoverlap if st.checkbox('Non-overlapping observations',value=True) else metrics
        m=m[m.horizon.eq(h)].copy(); m['Directional accuracy (%)']=100*m.direction_accuracy
        st.dataframe(m[['model','n','mape','Directional accuracy (%)']].rename(columns={'model':'Model','n':'Observations','mape':'Mean absolute price error (%)'}),hide_index=True,use_container_width=True,column_config={'Mean absolute price error (%)':st.column_config.NumberColumn(format='%.2f%%'),'Directional accuracy (%)':st.column_config.NumberColumn(format='%.2f%%')})
        valid=m.dropna(subset=['Directional accuracy (%)']).copy()
        if not valid.empty:
            best=valid['Directional accuracy (%)'].max()
            valid['Historical rank']=np.where(np.isclose(valid['Directional accuracy (%)'],best),'Highest direction accuracy','Other models')
            fig=px.bar(valid,x='model',y='Directional accuracy (%)',color='Historical rank',color_discrete_map={'Highest direction accuracy':'#16a34a','Other models':'#64748b'},labels={'model':'Model'},hover_data={'n':True}).update_yaxes(range=[0,100])
            fig.update_layout(showlegend=False)
            st.plotly_chart(fig,use_container_width=True)
            leaders=', '.join(valid.loc[np.isclose(valid['Directional accuracy (%)'],best),'model'])
            st.caption(f'Highest historical directional accuracy in this selection: {leaders} ({best:.1f}%). Not a validated winner.')
        else: st.info('No directional observations available.')
        st.caption('Overlapping horizons and very few independent cycles limit confidence. No-change benchmark has no directional call.')
    with tabs[4]:
        st.subheader('Investment settings')
        capital=st.number_input('Hypothetical starting capital ($)',min_value=0.0,value=10000.0,step=1000.0)
        fee=st.selectbox('Transaction cost per side',[0.0025,0.005,0.01],index=1,format_func=lambda x:f'{x:.2%}')
        tax=st.checkbox('Illustrative realized gain tax (25% long-term, 35% short-term)')
        st.caption('Capital and fee apply throughout. Tax applies only to the calendar-cycle and cumulative calendar sections; Phase 9F remains before tax.')
        with st.expander('How the strategies work'):
            for name,rule in RULES.items(): st.markdown(f'**{name}:** {rule}')
            st.markdown('**Highest historical growth:** buy 90 days after midterm; sell in three installments from month 36. **Most consistent:** buy near midterm; sell in three installments from month 33. Installments are 30 days apart.')
            st.caption('These are archived rules, not current trade recommendations. Highest growth and most consistent were selected using historical results.')
        names={'original':'Original','best_in_sample':'Highest historical growth','robust_in_sample':'Most consistent minimum return','buy_hold':'Buy and Hold'}
        q=sensitivity[np.isclose(sensitivity.fee,fee)&sensitivity.tax.eq(tax)].copy(); q['Configuration']=q.strategy.map(names).fillna(q.strategy); q['Final value ($)']=q.multiple*capital; q['Profit ($)']=q['Final value ($)']-capital
        st.subheader('Individual four-year cycles')
        cfg=st.multiselect('Calendar configurations to compare',list(names.values()),default=list(names.values()),key='calendar_filter')
        qv=q[q.Configuration.isin(cfg)]
        if not qv.empty:
            st.plotly_chart(px.bar(qv,x='cycle',y='Final value ($)',color='Configuration',barmode='group',labels={'cycle':'Midterm year'}).update_xaxes(type='category'),use_container_width=True)
            table=qv[['Configuration','cycle','multiple','drawdown','Final value ($)','Profit ($)']].rename(columns={'cycle':'Cycle','multiple':'Investment growth','drawdown':'Maximum drawdown'})
            show_table(table,'Final value ($)',{'Investment growth':multiple,'Maximum drawdown':pct,'Final value ($)':dollars,'Profit ($)':dollars})
            st.caption('Green cell marks highest selected final value across displayed cycles. Each cycle is independently funded. Tax scenario is illustrative; unrealized holdings are not taxed.')
        else: st.info('Select at least one calendar configuration.')
        st.subheader('Cumulative calendar investment simulator')
        st.caption('Reinvest each selected configuration’s ending balance into its next complete election-to-election cycle. No new contributions; no mixing configurations. Includes selected fee and illustrative tax assumptions.')
        cum=[]; totals=[]
        for name in cfg:
            rows=q[q.Configuration.eq(name)].sort_values('cycle'); balance=capital
            if rows.empty: continue
            cum.append({'Period':'Start','Configuration':name,'Portfolio value ($)':balance})
            for _,row in rows.iterrows():
                balance*=row.multiple; cum.append({'Period':f"{int(row.cycle)}–{int(row.cycle)+4}",'Configuration':name,'Portfolio value ($)':balance})
            totals.append({'Configuration':name,'Final value ($)':balance,'Profit ($)':balance-capital,'Investment growth':float(rows.multiple.prod())})
        if cum:
            st.plotly_chart(px.line(pd.DataFrame(cum),x='Period',y='Portfolio value ($)',color='Configuration',markers=True,log_y=capital>0),use_container_width=True)
            show_table(pd.DataFrame(totals),'Final value ($)',{'Final value ($)':dollars,'Profit ($)':dollars,'Investment growth':multiple})
        st.caption('Compounded historical cycle multiples, not a daily replay or future projection. Buy and Hold here compounds separately simulated cycle purchases; it is not an uninterrupted holding benchmark. Under tax assumptions, untaxed ending holdings do not include any liquidation tax.')
        st.divider()
        st.subheader('Phase 9F strategy comparison')
        p=strategies[np.isclose(strategies.fee,fee)].copy(); p['Final value ($)']=p.final*capital/10000; p['Profit ($)']=p['Final value ($)']-capital
        selected=st.multiselect('Strategies to display',list(RULES),default=['Calendar cycle'],key='strategy_filter')
        p=p[p.strategy.isin(selected)]
        if p.empty: st.info('Select at least one strategy to compare.')
        else:
            table=p[['strategy','Final value ($)','Profit ($)','cagr','max_drawdown','trades']].rename(columns={'strategy':'Strategy','cagr':'Annualized return','max_drawdown':'Maximum drawdown','trades':'Transactions'})
            if capital==0: table[['Annualized return','Maximum drawdown']]=np.nan; table['Transactions']=0
            show_table(table,'Final value ($)',{'Final value ($)':dollars,'Profit ($)':dollars,'Annualized return':pct,'Maximum drawdown':pct})
            st.caption('2018–2025 archived comparison, before taxes; starting near a cycle peak disadvantages Buy and Hold. Green highlights the highest selected final value.')
            c1,c2,c3=st.columns(3)
            log=c1.checkbox('Log portfolio scale',value=True,key='strategy_log',disabled=capital==0)
            markers=c2.checkbox('Show buy / sell markers',value=True,key='strategy_markers')
            shade=c3.checkbox('Show holding / cash shading',value=True,key='strategy_shade')
            try:
                ledger=read('trades'); ledger=ledger[np.isclose(ledger.fee,fee)].copy()
                ledger['date']=pd.to_datetime(ledger.date)
                fig=go.Figure(); exposure=go.Figure(); events=[]; summaries=[]; periods=[]
                for name in selected:
                    row=p[p.strategy.eq(name)].iloc[0]; t=ledger[ledger.strategy.eq(name)].sort_values('date').copy()
                    replay=replay_ledger(frozen,t,row.start,row.end,capital)
                    if not np.isclose(replay.value.iloc[-1],row['Final value ($)'],rtol=1e-8,atol=1e-6): raise ValueError(f'Final value mismatch: {name}')
                    fig.add_trace(go.Scatter(x=replay.date,y=replay.value,name=name,line=dict(color=COLORS[name],width=2),customdata=replay[['state','exposure']],hovertemplate='%{x|%Y-%m-%d}<br>Portfolio $%{y:,.2f}<br>%{customdata[0]}<br>BTC exposure %{customdata[1]:.1f}%<extra>%{fullData.name}</extra>'))
                    exposure.add_trace(go.Scatter(x=replay.date,y=replay.exposure,name=name,line=dict(color=COLORS[name],width=2),hovertemplate='%{x|%Y-%m-%d}<br>BTC exposure %{y:.1f}%<extra>%{fullData.name}</extra>'))
                    runs=replay.groupby(replay.state.ne(replay.state.shift()).cumsum(),sort=False)
                    for _,run in runs:
                        state=run.state.iloc[0]; start=run.date.iloc[0]; end=run.date.iloc[-1]
                        periods.append({'Strategy':name,'From':start.date(),'Through':end.date(),'State':state,'Days':len(run)})
                        if shade and len(selected)==1 and capital>0:
                            fig.add_vrect(x0=start,x1=end+pd.Timedelta(days=1),fillcolor={'Cash':'#94a3b8','Hold BTC':'#16a34a','Hold BTC + cash':'#d97706'}[state],opacity=.10,line_width=0,layer='below')
                    if capital>0:
                        t['Action']=np.where(t.notional>0,'Buy','Sell'); t=t.merge(replay[['date','value','state']],on='date',validate='many_to_one')
                        for action,color,symbol in [('Buy','#16a34a','triangle-up'),('Sell','#dc2626','triangle-down')]:
                            tr=t[t.Action.eq(action)]
                            if markers and not tr.empty:
                                fig.add_trace(go.Scatter(x=tr.date,y=tr.value,mode='markers',name=f'{name} — {action}',marker=dict(color=color,symbol=symbol,size=12,line=dict(color='white',width=1)),customdata=tr[['price','notional']].assign(notional=lambda x:x.notional.abs()*capital/10000),hovertemplate='%{x|%Y-%m-%d}<br>Portfolio $%{y:,.2f}<br>BTC close $%{customdata[0]:,.2f}<br>Trade $%{customdata[1]:,.2f}<extra>%{fullData.name}</extra>'))
                        for _,r in t.iterrows(): events.append({'Date':r.date.date(),'Strategy':name,'Action':r.Action,'BTC price ($)':r.price,'Trade value ($)':abs(r.notional)*capital/10000,'Fee ($)':r.cost*capital/10000,'Portfolio ($)':r.value,'After trade':r.state})
                    last=replay.iloc[-1]
                    summaries.append({'Strategy':name,'As of':last.date.date(),'End state':last.state,'BTC exposure (%)':last.exposure,'Cash ($)':last.cash,'Portfolio ($)':last.value,'Last action':f"{t.iloc[-1]['Action']} {t.iloc[-1].date:%Y-%m-%d}" if capital>0 and not t.empty else 'None','Next action':'Not evaluated (archive ends)'})
                fig.update_layout(xaxis_title='Date',yaxis_title='Portfolio value ($)',yaxis_type='log' if log and capital>0 else 'linear',hovermode='closest',legend_title_text='Strategy / action')
                fig.update_xaxes(rangeslider_visible=True)
                st.plotly_chart(fig,use_container_width=True)
                st.caption('▲ Green = executed buy; ▼ red = executed sell. Single-strategy shading: green = holding BTC, gray = cash, amber = partial BTC allocation. Shading is omitted for multiple strategies to avoid overlap. Markers are archived next-close fills, not predicted turning points.')
                st.subheader('Holding versus cash timeline')
                exposure.update_layout(yaxis_title='BTC exposure (%)',xaxis_title='Date',hovermode='x unified'); exposure.update_yaxes(range=[0,100])
                st.plotly_chart(exposure,use_container_width=True)
                st.caption('100% = fully invested, 0% = cash, intermediate = partial allocation. Exposure is calculated from archived balances and prices.')
                st.subheader('State at end of historical backtest')
                show_table(pd.DataFrame(summaries),formats={'BTC exposure (%)':'{:.1f}%','Cash ($)':dollars,'Portfolio ($)':dollars})
                st.warning('These states are as of the archived backtest end, not current market positions. Next live AI or score action is unknown; see Cycle calendar for hypothetical calendar dates. No orders are generated.')
                st.subheader('Buy / sell action history')
                if events:
                    ev=pd.DataFrame(events).sort_values(['Date','Strategy']); show_table(ev,formats={x:dollars for x in ['BTC price ($)','Trade value ($)','Fee ($)','Portfolio ($)']})
                    st.download_button('Download selected trade history',ev.to_csv(index=False),'macro_strategy_trades.csv','text/csv')
                else: st.info('No trades for the selected capital and strategies.')
                with st.expander('Detailed holding and cash periods'):
                    show_table(pd.DataFrame(periods))
            except (OSError,ValueError,KeyError,IndexError) as exc:
                st.error(f'Archived trade replay unavailable: {exc}. Check that macro_cycle_data/trades.csv was uploaded.')
        st.subheader('Forward selection test')
        ft=forward.rename(columns={'test_cycle':'Test cycle','delay':'Days until buying','exit_months':'Months until selling','buy_tranches':'Purchases','sell_tranches':'Sales','multiple':'Investment growth','drawdown':'Maximum drawdown'})
        show_table(ft,formats={'Investment growth':multiple,'Maximum drawdown':pct})
        st.caption('Optimization won one of two forward-selection rounds. No configuration is validated for future use.')
    st.divider(); st.caption('Read-only Yahoo Finance refresh; no database writes, scheduler changes or trading execution. Historical research and experimental forecasts.')

if __name__=='__main__': main()
