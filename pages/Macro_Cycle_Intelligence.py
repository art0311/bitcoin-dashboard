"""Read-only Phase 9H research dashboard. No live orders or database writes; read-only market data refresh."""
from pathlib import Path
import numpy as np
import pandas as pd
import plotly.express as px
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

def main():
    st.set_page_config(page_title='Macro Cycle Intelligence', layout='wide')
    st.title('Bitcoin Macro Cycle Intelligence')
    st.caption('Phase 9H • Experimental long-term investment research • Read-only')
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
        choice=st.selectbox('Calendar configuration',list(CONFIGS))
        delay,months,buys,sells=CONFIGS[choice]
        dates=[]
        for label,base,n in [('Purchase',election+pd.Timedelta(days=delay),buys),('Sale',election+pd.Timedelta(days=1095) if months==36 else election+pd.DateOffset(months=months),sells)]:
            for i in range(n): dates.append({'Scenario event':f'{label} {i+1}/{n}','Signal date':(base+pd.Timedelta(days=30*i)).date(),'Execution date':(base+pd.Timedelta(days=30*i+1)).date()})
        st.dataframe(pd.DataFrame(dates),hide_index=True,use_container_width=True)
        st.caption('Mechanical hypothetical dates, not orders or predicted turning points. No orders are submitted.')
        st.subheader('Historical turning points')
        table=cycles[['peak','peak_close','bottom','bottom_close','drawdown_pct','peak_to_bottom_days','retrospective_complete']].copy()
        table.columns=['Peak date','Peak close ($)','Bottom date','Bottom close ($)','Drawdown (%)','Bear market days','Complete']
        st.dataframe(table,hide_index=True,use_container_width=True,column_config={'Peak close ($)':st.column_config.NumberColumn(format='$%.2f'),'Bottom close ($)':st.column_config.NumberColumn(format='$%.2f'),'Drawdown (%)':st.column_config.NumberColumn(format='%.1f%%')})
        st.caption('The latest bear-market low is provisional. Earlier turning points were identified retrospectively.')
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
        capital=st.number_input('Hypothetical starting capital ($)',min_value=0.0,value=10000.0,step=1000.0)
        fee=st.selectbox('Transaction cost per side',[0.0025,0.005,0.01],index=1,format_func=lambda x:f'{x:.2%}')
        tax=st.checkbox('Illustrative realized gain tax (25% long-term, 35% short-term)')
        names={'original':'Original','best_in_sample':'Highest historical growth','robust_in_sample':'Most consistent minimum return','buy_hold':'Buy and Hold'}
        q=sensitivity[np.isclose(sensitivity.fee,fee)&sensitivity.tax.eq(tax)].copy(); q['Configuration']=q.strategy.map(names).fillna(q.strategy); q['Final value ($)']=q.multiple*capital
        st.plotly_chart(px.bar(q,x='cycle',y='Final value ($)',color='Configuration',barmode='group').update_xaxes(type='category'),use_container_width=True)
        st.caption('Each cycle is independently funded. Tax scenario is illustrative; unrealized holdings are not taxed, including Buy and Hold.')
        st.dataframe(q[['Configuration','cycle','multiple','drawdown','Final value ($)']],hide_index=True,use_container_width=True)
        st.subheader('Phase 9F strategy comparison')
        p=strategies[np.isclose(strategies.fee,fee)].copy(); p['Scaled final value ($)']=p.final*capital/10000
        st.dataframe(p[['strategy','Scaled final value ($)','cagr','max_drawdown','trades']],hide_index=True,use_container_width=True)
        st.caption('2018–2025 comparison, before taxes; starting near a cycle peak disadvantages Buy and Hold.')
        if np.isclose(fee,.005):
            e=equity.copy(); e.iloc[:,1:]=e.iloc[:,1:]*capital/10000
            st.plotly_chart(px.line(e,x='date',y=list(e.columns[1:]),log_y=capital>0),use_container_width=True)
        st.subheader('Forward selection test'); st.dataframe(forward,hide_index=True,use_container_width=True)
        st.caption('Optimization won one of two forward-selection rounds. No configuration is validated for future use.')
    st.divider(); st.caption('Read-only Yahoo Finance refresh; no database writes, scheduler changes or trading execution. Historical research and experimental forecasts.')

if __name__=='__main__': main()
