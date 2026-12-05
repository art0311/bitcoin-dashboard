"""Read-only prospective shadow forecast dashboard; no training or writes."""
from __future__ import annotations
import os, json
from urllib.request import Request, urlopen
from urllib.parse import urlencode, urlsplit
from urllib.error import HTTPError, URLError
import numpy as np
import pandas as pd
import streamlit as st

VERSION='shadow-research-v1'
PROD_VERSION='phase3-daily-v1'
CANDIDATES={'btc60-v1-forest':('BTC-USD',60,'Optimized Random Forest'),
'btc60-v1-boosting':('BTC-USD',60,'Gradient Boosting'),
'btc7-v2-extra':('BTC-USD',7,'Extra Trees'),
'eth30-v2-forest':('ETH-USD',30,'Optimized Random Forest'),
'eth60-v2-forest':('ETH-USD',60,'Optimized Random Forest')}
HISTORICAL_EVIDENCE={'btc60-v1-forest': {'n': 14, 'correct': 9, 'bounds': None, 'last_target': '2026-10-12', 'first_origin': '2024-02-25', 'source_model': 'v1_frozen_forest'}, 'btc60-v1-boosting': {'n': 14, 'correct': 11, 'bounds': None, 'last_target': '2026-10-12', 'first_origin': '2024-02-25', 'source_model': 'v1_frozen_boosting'}, 'btc7-v2-extra': {'n': 47, 'correct': 28, 'bounds': [0.9292839652898418, 1.0524587756101833], 'last_target': '2026-11-29', 'first_origin': '2026-01-04', 'source_model': 'price_candidate'}, 'eth30-v2-forest': {'n': 21, 'correct': 15, 'bounds': [0.7610899457896232, 1.3255638762726951], 'last_target': '2026-11-11', 'first_origin': '2025-01-20', 'source_model': 'price_candidate'}, 'eth60-v2-forest': {'n': 9, 'correct': 5, 'bounds': None, 'last_target': '2026-10-12', 'first_origin': '2024-02-25', 'source_model': 'price_candidate'}}
HISTORICAL_SOURCE_SHA256='2273ae01d366b57b9b25aa4133453814c186e890ee1b14e0ee1c3783f2a511c3'
MIN_RANGE_SAMPLE=20
MODELS=('Ridge Regression','Random Forest','No-change baseline','7-day momentum benchmark')
SHADOW_FIELDS='id,candidate_id,asset,model_version,origin_date,forecast_date,horizon_days,target_date,starting_price,predicted_price,predicted_return,eligible_training_rows,actual_price,evaluated_at'
PROD_FIELDS='id,asset,model,model_version,forecast_date,horizon_days,target_date,starting_price,predicted_price,actual_price,evaluated_at'

def read_pages(table, filters, fields):
    if table not in ('forecast_shadow_predictions','forecast_predictions'): raise ValueError('Unexpected table')
    url=os.environ.get('SUPABASE_URL') or st.secrets.get('SUPABASE_URL')
    key=os.environ.get('SUPABASE_KEY') or st.secrets.get('SUPABASE_KEY')
    if not url or not key or urlsplit(str(url)).scheme!='https': raise RuntimeError('Supabase configuration unavailable')
    headers={'apikey':str(key),'Accept':'application/json'}
    if str(key).startswith('eyJ'): headers['Authorization']='Bearer '+str(key)
    rows=[]; cursor=0
    while True:
        query=dict(filters,select=fields,order='id.asc',limit='500',id=f'gt.{cursor}')
        endpoint=str(url).rstrip('/')+'/rest/v1/'+table+'?'+urlencode(query)
        try:
            with urlopen(Request(endpoint,headers=headers,method='GET'),timeout=25) as resp: page=json.load(resp)
        except HTTPError as exc: raise RuntimeError(f'Supabase HTTP {exc.code}') from None
        except (URLError,TimeoutError): raise RuntimeError('Supabase unavailable') from None
        if not isinstance(page,list): raise RuntimeError('Unexpected database response')
        if not page: return rows,False
        ids=[r['id'] for r in page]
        if ids!=sorted(set(ids)) or ids[0]<=cursor: raise RuntimeError('Invalid pagination')
        rows.extend(page); cursor=ids[-1]
        if len(rows)>=20000: return rows,True

@st.cache_data(ttl=120,show_spinner=False)
def load(asset):
    shadow,scap=read_pages('forecast_shadow_predictions',{'asset':'eq.'+asset,'model_version':'eq.'+VERSION},SHADOW_FIELDS)
    if not shadow: return shadow,[],scap,False
    first=min(r['target_date'] for r in shadow)
    prod,pcap=read_pages('forecast_predictions',{'asset':'eq.'+asset.split('-')[0],'model_version':'eq.'+PROD_VERSION,'target_date':'gte.'+first},PROD_FIELDS)
    return shadow,prod,scap,pcap

def frame(rows,shadow=True):
    fields=(SHADOW_FIELDS if shadow else PROD_FIELDS).split(',')
    d=pd.DataFrame(rows,columns=fields)
    for c in ['forecast_date','target_date','evaluated_at']: d[c]=pd.to_datetime(d[c],utc=True,errors='coerce',format='mixed')
    for c in ['starting_price','predicted_price','actual_price','horizon_days']: d[c]=pd.to_numeric(d[c],errors='coerce')
    d['origin_close']=d.target_date-pd.to_timedelta(d.horizon_days,unit='D')
    d['origin_date_calc']=(d.origin_close-pd.Timedelta(days=1)).dt.date
    d['delay_hours']=(d.forecast_date-d.origin_close).dt.total_seconds()/3600
    d['timing_valid']=d.delay_hours.ge(0)&d.forecast_date.lt(d.target_date)&d.target_date.eq(d.target_date.dt.normalize())&d.horizon_days.isin([1,7,30,60])
    if shadow:
        d['timing_valid'] &= pd.to_datetime(d.origin_date,errors='coerce').dt.date.eq(d.origin_date_calc)
        known=pd.Series([CANDIDATES.get(c,('',0,''))[:2]==(a,h) for c,a,h in zip(d.candidate_id,d.asset,d.horizon_days)],index=d.index,dtype=bool)
        d['timing_valid'] &= known
    valid=np.isfinite(d[['starting_price','predicted_price','actual_price']]).all(axis=1)&d[['starting_price','predicted_price','actual_price']].gt(0).all(axis=1)
    d['evaluated']=valid&d.timing_valid&d.evaluated_at.ge(d.target_date)&d.target_date.le(pd.Timestamp.now(tz='UTC'))
    d['return_pct']=(d.predicted_price/d.starting_price-1)*100
    d['error_pct']=((d.predicted_price-d.actual_price).abs()/d.actual_price*100).where(d.evaluated)
    d['direction_correct']=(np.sign(d.predicted_price-d.starting_price)==np.sign(d.actual_price-d.starting_price)).where(d.evaluated)
    return d

def compare(s,p,max_gap):
    results=[]
    for candidate,g in s[s.evaluated].groupby('candidate_id'):
        for model in MODELS:
            a=g.copy(); b=p[p.evaluated & p.model.eq(model)].copy()
            keys=['target_date','horizon_days','origin_date_calc']
            a=a[~a.duplicated(keys,keep=False)]; b=b[~b.duplicated(keys,keep=False)]
            m=a.merge(b,on=keys,suffixes=('_s','_p'))
            if m.empty: continue
            gap=(m.forecast_date_s-m.forecast_date_p).abs().dt.total_seconds()/3600
            good=np.isclose(m.starting_price_s,m.starting_price_p,rtol=1e-7,atol=.005)&np.isclose(m.actual_price_s,m.actual_price_p,rtol=1e-7,atol=.005)&gap.le(max_gap)
            m=m[good]; gap=gap[good]
            if m.empty: continue
            se=m.error_pct_s.mean(); pe=m.error_pct_p.mean()
            results.append({'Candidate':candidate,'Comparator':model,'Matched N':len(m),'Shadow MAPE %':se,'Comparator MAPE %':pe,'Skill %':100*(1-se/pe) if pe>0 else np.nan,'Mean issuance gap h':gap.mean()})
    return pd.DataFrame(results)

def candidate_label(candidate):
    spec=CANDIDATES.get(candidate)
    return f'{spec[1]}d · {spec[2]}' if spec else str(candidate)

def sync_candidate_filter(state, asset, options):
    """Reset on asset change; preserve intentional empty/subset selections otherwise."""
    key='shadow_history_candidates'
    if state.get('shadow_history_asset')!=asset or key not in state:
        state[key]=list(options)
    else:
        state[key]=[c for c in state[key] if c in options]
    state['shadow_history_asset']=asset

def historical_range(candidate, price, origin):
    """Fixed historical error quantiles; never calibrated future coverage."""
    info=HISTORICAL_EVIDENCE.get(candidate)
    if not info or info['n']<MIN_RANGE_SAMPLE or not info['bounds']:
        return None
    if pd.Timestamp(origin)<=pd.Timestamp(info['last_target']) or not np.isfinite(price) or price<=0:
        return None
    lo,hi=info['bounds']; return price*lo,price*hi

def render_range_visual(start, prediction, bounds):
    """Presentation only: plot the fixed historical bounds on a linear price axis."""
    lo, hi = map(float, bounds)
    start, prediction = float(start), float(prediction)
    if not all(np.isfinite(v) and v > 0 for v in (lo, hi, start, prediction)) or hi < lo:
        st.caption('Range visualization unavailable for invalid prices.')
        return
    left, right = min(lo, start, prediction), max(hi, start, prediction)
    span = max(right-left, right*.001)
    left -= span*.08; right += span*.08
    def x(v): return 100*(v-left)/(right-left)
    def price(v): return f'${v:,.2f}'
    def change(v): return f'{100*(v/start-1):+.2f}%'
    st.markdown(f"""
    <div role="img" aria-label="Historical range {price(lo)} to {price(hi)}; predicted {price(prediction)}; starting {price(start)}" style="margin:12px 0 5px; padding:12px; border:1px solid rgba(128,128,128,.25); border-radius:8px;">
      <div style="position:relative;height:56px;">
        <div style="position:absolute;top:23px;left:0;right:0;height:12px;border-radius:6px;background:rgba(128,128,128,.12);"></div>
        <div style="position:absolute;top:19px;left:{x(lo):.5f}%;width:{max(x(hi)-x(lo),0):.5f}%;height:20px;background:rgba(100,116,139,.32);border-radius:5px;"></div>
        <div style="position:absolute;left:{x(start):.5f}%;top:5px;height:46px;border-left:2px dashed #94a3b8;"></div>
        <div style="position:absolute;left:{x(prediction):.5f}%;top:7px;height:44px;border-left:3px solid #3b82f6;"></div>
        <div style="position:absolute;left:{x(prediction):.5f}%;top:24px;width:10px;height:10px;border-radius:50%;background:#3b82f6;transform:translateX(-4px);"></div>
      </div>
      <div style="display:flex;flex-wrap:wrap;justify-content:space-between;gap:12px;font-size:0.85rem;">
        <div>Lower bound<br><strong>{price(lo)}</strong><br>{change(lo)}</div>
        <div style="text-align:right;">Upper bound<br><strong>{price(hi)}</strong><br>{change(hi)}</div>
      </div>
      <div style="display:flex;flex-wrap:wrap;gap:16px;margin-top:12px;font-size:0.85rem;">
        <span><span style="color:#3b82f6;">●</span> Predicted: <strong>{price(prediction)}</strong></span>
        <span><span style="color:#94a3b8;">┆</span> Starting: <strong>{price(start)}</strong></span>
      </div>
    </div>""", unsafe_allow_html=True)
    st.caption('Historical error range only. Bound returns are relative to the starting candle price; future coverage is not established.')

def render_uncertainty(latest, history):
    st.subheader('Forecast uncertainty and evidence')
    st.caption('Historical error ranges use the 10th and 90th percentiles of actual/predicted closing-price ratios from exact frozen model configurations. These are retrospective estimates, not validated 80% prediction intervals or guarantees.')
    for _,r in latest.sort_values(['horizon_days','candidate_id']).iterrows():
        info=HISTORICAL_EVIDENCE.get(r.candidate_id)
        if not info: continue
        st.markdown('**'+candidate_label(r.candidate_id)+'**')
        bounds=historical_range(r.candidate_id,r.predicted_price,r.origin_date)
        if bounds:
            st.write('Historical error range')
            render_range_visual(r.starting_price,r.predicted_price,bounds)
        else: st.caption(f'Historical range unavailable: requires at least {MIN_RANGE_SAMPLE} non-overlapping historical observations and a new forecast origin.')
        st.caption(f'Historical directional accuracy: {info["correct"]}/{info["n"]} ({100*info["correct"]/info["n"]:.1f}%). Retrospective sample, not a probability for this forecast.')
        live=history[history.evaluated & history.candidate_id.eq(r.candidate_id)].copy()
        live=live[~live.duplicated(['origin_date','target_date'],keep=False)].sort_values('origin_close')
        nonoverlap=[]; last=None
        for _,v in live.iterrows():
            if last is None or v.origin_close>=last:
                nonoverlap.append(v); last=v.target_date
        st.caption(f'Prospective evidence: {len(live)} evaluated forecasts; {len(nonoverlap)} non-overlapping observations. Directional confidence: not calibrated.')
        if bounds:
            tested=[]
            for v in nonoverlap:
                b=historical_range(v.candidate_id,v.predicted_price,v.origin_date)
                if b: tested.append(b[0]<=v.actual_price<=b[1])
            if tested: st.caption(f'Retrospective range coverage on live non-overlapping outcomes: {sum(tested)}/{len(tested)} ({100*sum(tested)/len(tested):.1f}%). Descriptive only.')
            else: st.caption('Live range coverage: awaiting eligible matured outcomes.')
    st.info('Evidence strength: not established for production use. Historical model selection reused these periods; non-overlapping observations can still be dependent. No calibrated confidence percentage is available.')

def render_shadow_performance():
    st.title('Optimized AI Forecasts — Shadow Performance')
    st.caption('EXPERIMENTAL · Recorded forecasts only · UTC dates · No model training or database writes')
    asset=st.radio('Asset',['BTC-USD','ETH-USD'],horizontal=True,key='shadow_asset')
    if st.button('Refresh recorded forecasts',key='shadow_refresh'): load.clear()
    try:
        sr,pr,scap,pcap=load(asset); s=frame(sr); p=frame(pr,False)
    except Exception:
        st.error('Unable to load shadow forecast history. Check Supabase credentials, permissions and application logs.'); return
    if scap or pcap: st.warning('History reached the 20,000-row safety limit; summaries may be incomplete.')
    if s.empty: st.info('No recorded shadow predictions for this asset yet.'); return
    valid=s[s.timing_valid]; n=int(s.evaluated.sum()); pending=int(s.actual_price.isna().sum())
    cols=st.columns(4)
    for col,label,value in zip(cols,['Recorded forecasts','Evaluated','Active candidates','Pending outcomes'],[len(s),n,s.candidate_id.nunique(),pending]): col.metric(label,value)
    if len(valid)!=len(s): st.warning('Some records have invalid timing or candidate identifiers; excluded from performance.')
    if not valid.empty:
        expected={k for k,v in CANDIDATES.items() if v[0]==asset}; latest=None
        for _,g in valid.sort_values('origin_date',ascending=False).groupby('origin_date',sort=False):
            if len(g)==len(expected) and set(g.candidate_id)==expected and g.forecast_date.nunique()==1: latest=g; break
        if latest is None: st.warning('No complete saved forecast batch found for this asset.')
        else:
            st.subheader('Latest complete saved forecasts')
            issue=latest.forecast_date.iloc[0]; st.caption(f'Origin candle: {latest.origin_date.iloc[0]} · Issued: {issue:%Y-%m-%d %H:%M UTC} · Delay: {latest.delay_hours.iloc[0]:.1f}h')
            prices=latest.starting_price
            common_price=prices.notna().all() and prices.nunique()==1
            if common_price: st.markdown(f'**Starting price (completed candle): ${prices.iloc[0]:,.2f}**')
            if pd.Timestamp.now(tz='UTC')-issue>pd.Timedelta(hours=48): st.warning('Latest complete batch is older than 48 hours.')
            for col,(_,r) in zip(st.columns(len(latest)),latest.sort_values(['horizon_days','candidate_id']).iterrows()):
                move=r.return_pct; icon='🟢' if move>0 else '🔴' if move<0 else '🟡'
                col.metric(f'{r.horizon_days:g}d · {CANDIDATES[r.candidate_id][2]}',f'${r.predicted_price:,.2f}',f'{move:+.2f}%')
                if not common_price: col.caption(f'Starting price: ${r.starting_price:,.2f}')
                col.caption(f'{icon} Target close: {r.target_date:%Y-%m-%d %H:%M UTC}')
            st.caption('Color indicates predicted return direction, not calibrated confidence or a trading recommendation.')
            render_uncertainty(latest,s)
    st.subheader('Prospective accuracy')
    e=s[s.evaluated]
    if e.empty:
        next_due=s.loc[s.actual_price.isna(),'target_date'].min()
        st.info('Awaiting matured forecasts.'+(f' Earliest pending target: {next_due:%Y-%m-%d %H:%M UTC}.' if pd.notna(next_due) else ''))
    else:
        stats=e.groupby('candidate_id').agg(N=('id','size'),MAPE_pct=('error_pct','mean'),Direction_accuracy=('direction_correct','mean')).reset_index()
        stats['Direction_accuracy']=pd.to_numeric(stats.Direction_accuracy)*100
        st.dataframe(stats.round(3),hide_index=True,use_container_width=True)
        st.warning('Descriptive results only. Small samples and overlapping forecast horizons limit reliability; no candidate is production-approved.')
        st.subheader('Predicted vs actual closing price')
        candidate=st.selectbox('Candidate',sorted(e.candidate_id.unique()),key='shadow_chart_candidate_'+asset,format_func=candidate_label)
        chart=e[e.candidate_id.eq(candidate)].sort_values('target_date').set_index('target_date')[['predicted_price','actual_price']]
        st.line_chart(chart)
    st.subheader('Matched production comparisons')
    gap=st.select_slider('Maximum time difference between original and optimized forecasts',options=[1,3,6,12,24],value=6,format_func=lambda h:f'{h}h',key='shadow_gap')
    st.caption(f'Only compare forecasts issued within {gap} hours of each other. Smaller values enforce closer timing but may reduce the number of comparisons. This filter does not change forecast prices or horizons.')
    st.caption('Matches same asset, origin, horizon, target and comparable starting/actual prices. Excludes ambiguous duplicate keys. Skill uses matched mean absolute percentage price error; positive is better.')
    comparison=compare(s,p,gap)
    if comparison.empty: st.info('No eligible matched evaluated forecasts yet for this timing filter.')
    else: st.dataframe(comparison.round(3),hide_index=True,use_container_width=True)
    st.subheader('Recorded shadow history')
    options=sorted(s.candidate_id.unique())
    sync_candidate_filter(st.session_state,asset,options)
    ids=st.multiselect('Candidates',options,key='shadow_history_candidates',format_func=candidate_label)
    st.caption('All available candidates are selected when you switch assets. Remove any candidate to narrow the history.')
    status=st.selectbox('Evaluation status',['All','Pending','Evaluated','Overdue'],key='shadow_history_status')
    h=s[s.candidate_id.isin(ids)].copy()
    if status=='Pending': h=h[h.actual_price.isna()]
    elif status=='Evaluated': h=h[h.evaluated]
    elif status=='Overdue': h=h[h.actual_price.isna()&h.target_date.le(pd.Timestamp.now(tz='UTC'))]
    h=h.sort_values(['forecast_date','candidate_id'],ascending=[False,True])
    columns=['candidate_id','origin_date','forecast_date','horizon_days','target_date','starting_price','predicted_price','return_pct','actual_price','error_pct','delay_hours','evaluated_at']
    if not ids: st.info('No candidates selected. Select one or more models above to display their forecast history.')
    elif h.empty: st.info(f'No forecast records match the selected candidates and evaluation status ({status}).')
    st.dataframe(h[columns],hide_index=True,use_container_width=True)
    st.download_button('Download filtered shadow history (CSV)',h[columns].to_csv(index=False).encode(),'shadow_history_'+asset+'.csv','text/csv',key='shadow_download')

if __name__=='__main__':
    st.set_page_config(page_title='Shadow Forecast Performance',layout='wide')
    render_shadow_performance()
