"""Read-only Phase 9H research dashboard. No live orders, database or network calls."""
from pathlib import Path
import numpy as np
import pandas as pd
import plotly.express as px
import streamlit as st

DATA = Path(__file__).resolve().parents[1] / 'macro_cycle_data'

@st.cache_data
def read(name):
    return pd.read_csv(DATA / (name + '.csv'))

CONFIGS = {'Original': (0,36,1,1), 'Highest historical growth': (90,36,1,3), 'Most consistent minimum return': (0,33,1,3)}

def select_config(df, config):
    keys = ['delay','exit_months','buy_tranches','sell_tranches']
    return df.loc[(df[keys] == pd.Series(config,index=keys)).all(axis=1)].copy()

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
    st.warning(f'Historical snapshot through {latest.date:%Y-%m-%d} UTC — not live market data. Source prices have not been independently cross-validated. Scores are not probabilities or trade instructions.')
    cols=st.columns(4)
    cols[0].metric('BTC research close',f'${latest.close:,.2f}')
    for col,label,key in zip(cols[1:],['Accumulation','Distribution','Recovery strength'],['accumulation','distribution','recovery_strength']):
        v=latest[key]; col.metric(label,f'{v:.1f}/100' if pd.notna(v) else 'Unavailable')
        if pd.notna(v): col.progress(float(np.clip(v/100,0,1)))
    cols=st.columns(4)
    for col,label,value in zip(cols,['Weekly RSI','ATH drawdown','Days since ATH','Days since midterm'],[f'{latest.weekly_rsi14:.2f}',f'{latest.drawdown_pct:.1f}%',str(int(latest.days_since_ath)),str(int(latest.days_from_nearest_midterm))]): col.metric(label,value)
    tabs=st.tabs(['Cycle calendar','Historical overlay','Score history','AI research','Strategy simulator'])
    with tabs[0]:
        st.subheader('2026–2030 calendar scenarios')
        election=pd.Timestamp('2026-11-03'); end=pd.Timestamp('2030-11-05')
        st.progress(float(np.clip((latest.date-election).days/(end-election).days,0,1)))
        st.caption('Calendar elapsed as of research snapshot; not a measured market phase.')
        choice=st.selectbox('Calendar configuration',list(CONFIGS))
        delay,months,buys,sells=CONFIGS[choice]
        dates=[]
        for label,base,n in [('Purchase',election+pd.Timedelta(days=delay),buys),('Sale',election+pd.Timedelta(days=1095) if months==36 else election+pd.DateOffset(months=months),sells)]:
            for i in range(n): dates.append({'Scenario event':f'{label} {i+1}/{n}','Signal date':(base+pd.Timedelta(days=30*i)).date(),'Execution date':(base+pd.Timedelta(days=30*i+1)).date()})
        st.dataframe(pd.DataFrame(dates),hide_index=True,use_container_width=True)
        st.caption('Mechanical hypothetical dates, not orders or predicted turning points. No orders are submitted.')
        st.subheader('Historical turning points')
        st.dataframe(cycles[['peak','peak_close','bottom','bottom_close','drawdown_pct','peak_to_bottom_days','retrospective_complete']],hide_index=True,use_container_width=True)
        st.caption('The latest bear-market low is provisional. Earlier turning points were identified retrospectively.')
    with tabs[1]:
        st.subheader('Election-aligned price paths')
        paths=[]
        for year,day in [(2014,'2014-11-04'),(2018,'2018-11-06'),(2022,'2022-11-08'),(2026,'2026-11-03')]:
            event=pd.Timestamp(day); base=d.loc[d.date.eq(event),'close'].iloc[0]
            p=d.loc[d.date.between(event-pd.Timedelta(days=180),event+pd.Timedelta(days=1095)),['date','close']].copy()
            p['Days from election']=(p.date-event).dt.days; p['Indexed price']=100*p.close/base; p['Cycle']=str(year); paths.append(p)
        fig=px.line(pd.concat(paths),x='Days from election',y='Indexed price',color='Cycle',log_y=st.checkbox('Log scale',value=True)); fig.add_vline(x=0,line_dash='dot'); st.plotly_chart(fig,use_container_width=True)
        st.caption('Election close = 100. The 2026 line stops at the last observed price; no extrapolation.')
    with tabs[2]:
        years=st.selectbox('History window',['All history','Last 5 years','Last 2 years'],index=1)
        p=d if years=='All history' else d[d.date>=latest.date-pd.DateOffset(years=int(years.split()[1]))]
        st.plotly_chart(px.line(p,x='date',y=['accumulation','distribution','recovery_strength'],labels={'value':'Score','variable':'Indicator'}).update_yaxes(range=[0,100]),use_container_width=True)
        st.plotly_chart(px.line(p,x='date',y='close',log_y=True),use_container_width=True)
        st.caption('Phase 9D fixed heuristic rules. Distribution detection remains weak in recent cycles. Missing history is not filled.')
    with tabs[3]:
        st.subheader('Archived chronological model evaluation')
        st.info('No current long-term AI forecast is issued in this version. These are historical evaluation metrics, not a live prediction.')
        h=st.selectbox('Forecast horizon',[90,180,365,730],index=2)
        m=nonoverlap if st.checkbox('Non-overlapping observations',value=True) else metrics
        m=m[m.horizon.eq(h)].copy(); m['Directional accuracy (%)']=100*m.direction_accuracy
        st.dataframe(m[['model','n','mape','Directional accuracy (%)']].rename(columns={'n':'Observations','mape':'Mean absolute price error (%)'}),hide_index=True,use_container_width=True)
        st.plotly_chart(px.bar(m,x='model',y='Directional accuracy (%)').update_yaxes(range=[0,100]),use_container_width=True)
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
    st.divider(); st.caption('No database writes, external API requests, scheduler changes or trading execution. Historical research only.')

if __name__=='__main__': main()
