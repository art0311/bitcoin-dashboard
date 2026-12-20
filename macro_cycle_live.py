"""Read-only macro refresh and experimental forecast helpers."""
import numpy as np
import pandas as pd
HALVINGS = pd.to_datetime(['2012-11-28','2016-07-09','2020-05-11','2024-04-20'])
MIDTERMS = pd.to_datetime(['2010-11-02','2014-11-04','2018-11-06','2022-11-08','2026-11-03'])

def wilder_rsi(s,n=14):
    delta=s.diff(); gain=delta.clip(lower=0); loss=-delta.clip(upper=0)
    def smooth(x):
        a=x.copy()*np.nan
        if len(x)>n:
            a.iloc[n]=x.iloc[1:n+1].mean()
            for i in range(n+1,len(x)): a.iloc[i]=(a.iloc[i-1]*(n-1)+x.iloc[i])/n
        return a
    g,l=smooth(gain),smooth(loss)
    r=100-100/(1+g/l)
    return r.mask((g==0)&(l==0),50).mask((g>0)&(l==0),100)

def features(s):
    f=pd.DataFrame({'close':s}); ath=s.cummax()
    f['drawdown_pct']=100*(s/ath-1)
    f['days_since_ath']=(s.index-pd.Series(s.index.where(s.eq(ath)),index=s.index).ffill()).dt.days
    f['sma200d_ratio']=s/s.rolling(200,min_periods=200).mean()
    # Sunday UTC closing prices, discard first partial week and any unfinished week.
    w=s.resample('W-SUN').last(); w=w[(w.index<=s.index.max()) & (w.index-pd.Timedelta(days=6)>=s.index.min())]
    f['weekly_rsi14']=wilder_rsi(w).reindex(s.index,method='ffill')
    f['sma200w_ratio']=s/w.rolling(200,min_periods=200).mean().reindex(s.index,method='ffill')
    for n in [30,90,180,365]: f[f'return_{n}d_pct']=100*(s/s.shift(n)-1)
    f['days_since_halving']=[(d-HALVINGS[HALVINGS<=d][-1]).days if (HALVINGS<=d).any() else np.nan for d in s.index]
    f['days_from_nearest_midterm']=[(d-MIDTERMS[np.argmin(abs(MIDTERMS-d))]).days for d in s.index]
    return f

def ramp(x,lo,hi): return ((x-lo)/(hi-lo)).clip(0,1)
def components(f):
    a=pd.DataFrame({'drawdown':ramp(-f.drawdown_pct,30,75),'weekly_rsi':ramp(50-f.weekly_rsi14,0,20),'sma200d':ramp(1-f.sma200d_ratio,0,.35),'sma200w':ramp(1-f.sma200w_ratio,0,.25),'ath_age':ramp(f.days_since_ath,120,365),'midterm':1-ramp(f.days_from_nearest_midterm.abs(),30,180)})
    d=pd.DataFrame({'weekly_rsi':ramp(f.weekly_rsi14,50,80),'sma200d':ramp(f.sma200d_ratio,1,2),'momentum':ramp(f.return_90d_pct,0,100),'halving_age':1-ramp((f.days_since_halving-530).abs(),60,240),'near_ath':1-ramp(-f.drawdown_pct,0,25)})
    r=pd.DataFrame({'weekly_rsi':ramp(f.weekly_rsi14,30,55),'momentum30':ramp(f.return_30d_pct,-10,20),'momentum90':ramp(f.return_90d_pct,-20,30),'sma200d':ramp(f.sma200d_ratio,.75,1.1),'bounce':ramp(f.close/f.close.rolling(90,min_periods=90).min()-1,0,.30)})
    return a,d,r

def weighted(c,w):
    w=pd.Series(w,dtype=float); return 100*c[w.index].mul(w).sum(axis=1,min_count=len(w))/w.sum()

def score(f):
    a,d,r=components(f)
    aw={'drawdown':25,'weekly_rsi':25,'sma200d':15,'sma200w':10,'ath_age':15,'midterm':10}
    dw={'weekly_rsi':25,'sma200d':20,'momentum':15,'halving_age':25,'near_ath':15}
    rw={'weekly_rsi':25,'momentum30':25,'momentum90':20,'sma200d':15,'bounce':15}
    return pd.DataFrame({'accumulation':weighted(a,aw),'distribution':weighted(d,dw),'recovery_strength':weighted(r,rw),'accumulation_no_midterm':weighted(a,{k:v for k,v in aw.items() if k!='midterm'}),'distribution_no_halving':weighted(d,{k:v for k,v in dw.items() if k!='halving_age'})})

from sklearn.linear_model import Ridge
from sklearn.ensemble import RandomForestRegressor
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
TECH=['drawdown_pct','sma200d_ratio','weekly_rsi14','return_30d_pct','return_90d_pct','return_180d_pct','return_365d_pct']
CYCLE=['days_since_ath','halving_sin','halving_cos','midterm_sin','midterm_cos']


def extend_history(history, recent, today):
    """Preserve original source; reject gaps or material source disagreement."""
    history=history.copy(); recent=recent.copy(); today=pd.Timestamp(today).normalize()
    recent=recent.loc[recent.index<today].sort_index()
    if not recent.index.is_unique or not np.isfinite(recent).all() or (recent<=0).any(): raise ValueError('Invalid recent closes')
    overlap=history.index.intersection(recent.index)
    if len(overlap)<14 or history.index[-1] not in overlap: raise ValueError('Insufficient source overlap')
    error=(recent.loc[overlap]/history.loc[overlap]-1).abs()
    if error.max()>.02: raise ValueError(f'Source mismatch: maximum overlapping close difference {error.max():.1%} exceeds 2%; historical snapshot retained')
    new=recent[recent.index>history.index[-1]]
    combined=pd.concat([history,new])
    if not combined.index.equals(pd.date_range(combined.index[0],combined.index[-1])): raise ValueError('Missing completed daily candles')
    return combined, float(error.max())

def refresh(history, *, through_now=False):
    import yfinance as yf
    now=pd.Timestamp.now(tz='UTC')
    today=now.tz_localize(None).normalize()
    # The UI requests an up-to-the-current-time range so its refresh is not
    # tied to a fixed historical request for the whole UTC day. It may
    # contain today's unfinished candle, which extend_history always removes.
    # Scheduled jobs retain their original exclusive midnight end date.
    end=now.to_pydatetime() if through_now else today.strftime('%Y-%m-%d')
    raw=yf.download('BTC-USD',start=(history.index[-1]-pd.Timedelta(days=30)).strftime('%Y-%m-%d'),end=end,interval='1d',auto_adjust=False,progress=False,threads=False,timeout=15)
    recent=raw['Close']
    if isinstance(recent,pd.DataFrame): recent=recent['BTC-USD']
    recent.index=pd.to_datetime(recent.index,utc=True).tz_convert(None).normalize()
    combined,error=extend_history(history,recent,today)
    f=features(combined); d=f.join(score(f)).reset_index().rename(columns={'index':'date'})
    return d,error

def current_forecasts(d):
    d=d.set_index('date').copy(); t=d.index[-1]
    for name,col in [('halving','days_since_halving'),('midterm','days_from_nearest_midterm')]:
        angle=2*np.pi*d[col]/1461; d[name+'_sin']=np.sin(angle); d[name+'_cos']=np.cos(angle)
    cols=TECH+CYCLE; good=d[cols].notna().all(axis=1); rows=[]
    for h in [90,180,365]:
        y=np.log(d.close.shift(-h)/d.close); eligible=good & (d.index+pd.Timedelta(days=h)<=t) & y.notna(); idx=d.index[eligible][::7]
        if eligible.sum()<730 or not good.iloc[-1]: continue
        model=RandomForestRegressor(n_estimators=24,max_depth=5,min_samples_leaf=10,random_state=42,n_jobs=1)
        model.fit(d.loc[idx,cols],y.loc[idx]); pred=float(model.predict(d.loc[[t],cols])[0]); rows.append({'Horizon (days)':h,'Target candle':(t+pd.Timedelta(days=h)).date(),'Direction':'Up' if pred>0 else 'Down' if pred<0 else 'Flat','Model return (%)':100*np.expm1(pred),'Training rows':len(idx)})
    return pd.DataFrame(rows)
