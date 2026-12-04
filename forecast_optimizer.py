"""Exploratory feature engineering using immutable Phase 3 research inputs. No network/database writes."""
import argparse, hashlib, io, json, zipfile
from pathlib import Path
import importlib.metadata as metadata
import numpy as np
import pandas as pd
from forecast_backtest import FEATURES, _models, feature_frame, validate_daily_history

PIN='8692d6c378843c6c6743e0ec872017bf38ad02a6'

def load(path):
    with zipfile.ZipFile(path) as z:
        m=json.loads(z.read('manifest.json'))
        if m['commit']!=PIN: raise ValueError('Unexpected research commit')
        for name,digest in m['hashes'].items():
            if hashlib.sha256(z.read(name)).hexdigest()!=digest: raise ValueError(f'Hash mismatch: {name}')
        data={name:pd.read_csv(io.BytesIO(z.read(name)),float_precision='round_trip') for name in m['hashes'] if name.endswith('.csv') and name!='feature_diagnostics.csv'}
    return m,data

def configs(rank,model):
    f=list(FEATURES)
    def top(r):
        selected=r.groupby('feature').permutation_delta_pp.mean().sort_values(ascending=False,kind='stable').head(7).index
        return [x for x in f if x in selected]
    return {'A_control':f,'B_no_vol30':[x for x in f if x!='vol_30'],
      'C_no_volume_ratio':[x for x in f if x!='volume_ratio'], 'D_no_sma7':[x for x in f if x!='sma_7_gap'],
      'E_combined':[x for x in f if x not in ('vol_30','volume_ratio','sma_7_gap')],
      'F_global_top7':top(rank),'G_model_top7':top(rank[rank.model==model])}

GROUPS = {'trend':['sma_50_gap','sma_200_gap','sma_50_200','adx14'], 'volatility':['atr20_pct','bb_width','vol_ratio_7_30'], 'momentum':['rsi_change_7','ret_90','bb_position'], 'drawdown':['drawdown_30','drawdown_90'], 'volume':['volume_z30']}

def engineered(raw, out):
    out=out.copy(); c=raw.Close; hi=raw.High; lo=raw.Low; v=raw.Volume
    for n in (50,200): out[f'sma_{n}_gap']=c/c.rolling(n).mean()-1
    out['sma_50_200']=c.rolling(50).mean()/c.rolling(200).mean()-1
    tr=pd.concat([hi-lo,(hi-c.shift()).abs(),(lo-c.shift()).abs()],axis=1).max(axis=1)
    out['atr20_pct']=tr.rolling(20).mean()/c
    mid=c.rolling(20).mean(); sd=c.rolling(20).std()
    out['bb_position']=(c-mid)/(2*sd.replace(0,np.nan)); out['bb_width']=4*sd/mid
    out['vol_ratio_7_30']=out.vol_7/out.vol_30.replace(0,np.nan)
    for n in (30,90): out[f'drawdown_{n}']=c/c.rolling(n).max()-1
    out['rsi_change_7']=out.rsi_14.diff(7)
    up=hi.diff(); down=-lo.diff(); atr=tr.ewm(alpha=1/14,adjust=False,min_periods=14).mean()
    plus=up.where((up>down)&(up>0),0).ewm(alpha=1/14,adjust=False,min_periods=14).mean()/atr
    minus=down.where((down>up)&(down>0),0).ewm(alpha=1/14,adjust=False,min_periods=14).mean()/atr
    out['adx14']=((plus-minus).abs()/(plus+minus).replace(0,np.nan)).ewm(alpha=1/14,adjust=False,min_periods=14).mean()*100
    out['volume_z30']=(v-v.rolling(30).mean())/v.rolling(30).std().replace(0,np.nan)
    out['ret_90']=c.pct_change(90,fill_method=None)
    return out.replace([np.inf,-np.inf],np.nan)

from sklearn.linear_model import Ridge
from sklearn.ensemble import RandomForestRegressor, ExtraTreesRegressor, HistGradientBoostingRegressor
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
import os
NEW=[f for g in GROUPS.values() for f in g]
ALL=list(FEATURES)+NEW
CUT=pd.Timestamp('2026-01-01',tz='UTC')

def spec(kind,fs,p,window=0,shrink=1.):
    return dict(kind=kind,features=list(fs),params=p,window=window,shrink=shrink)
def model(s):
    k=s['kind']; p=s['params']
    if k=='ridge': return make_pipeline(StandardScaler(),Ridge(**p))
    if k=='forest': return RandomForestRegressor(random_state=42,n_jobs=1,**p)
    if k=='extra': return ExtraTreesRegressor(random_state=42,n_jobs=1,**p)
    return HistGradientBoostingRegressor(random_state=42,early_stopping=False,**p)
def bases():
    return [spec('ridge',FEATURES,{'alpha':10.}),spec('forest',FEATURES,{'n_estimators':80,'max_depth':5,'min_samples_leaf':8,'max_features':.8})]
def pool(rank,budget):
    rng=np.random.default_rng(42); out=[]; seen=set()
    def add(s):
        key=json.dumps(s,sort_keys=True)
        if key not in seen: seen.add(key); out.append(s)
    for b,name in zip(bases(),_models()):
        add(b)
        for key,fs in configs(rank,name).items():
            if key[0] in 'ABFG':
                add(spec(b['kind'],fs,b['params']))
                for g in GROUPS.values(): add(spec(b['kind'],fs+g,b['params']))
    while len(out)<budget:
        k=str(rng.choice(['ridge','forest','extra','hist']))
        name='Ridge Regression' if k=='ridge' else 'Random Forest'
        fs=configs(rank,name)[str(rng.choice(['A_control','B_no_vol30','F_global_top7','G_model_top7']))].copy()
        if rng.random()<.5: fs=[f for f in fs if rng.random()>.25]
        for g in GROUPS.values():
            if rng.random()<.35: fs+=g
        if len(fs)<3: fs=list(FEATURES[:3])
        if k=='ridge': p={'alpha':float(rng.choice([.1,1,10,30,100,300,1000]))}
        elif k in ('forest','extra'): p={'n_estimators':80,'max_depth':int(rng.choice([2,3,5,8])),'min_samples_leaf':int(rng.choice([5,8,15,30,60])),'max_features':float(rng.choice([.5,.8,1.]))}
        else: p={'max_iter':int(rng.choice([40,80,120])),'learning_rate':float(rng.choice([.03,.06,.1])),'max_leaf_nodes':int(rng.choice([7,15,31])),'min_samples_leaf':int(rng.choice([15,30,60])),'l2_regularization':float(rng.choice([0,1,10]))}
        add(spec(k,[f for f in ALL if f in fs],p,int(rng.choice([0,365,730])),float(rng.choice([.25,.5,.75,1.]))))
    return out[:budget]
def prepare(data,asset,h):
    raw=data[f'{asset}_candles.csv'].set_index('Date'); raw.index=pd.to_datetime(raw.index,utc=True)
    raw=validate_daily_history(raw,today_utc='2026-12-04',require_latest=True)
    df=engineered(raw,feature_frame(raw)); y=df.Close.shift(-h)/df.Close-1
    pd.testing.assert_frame_equal(df.iloc[:400],engineered(raw.iloc[:400],feature_frame(raw.iloc[:400])),check_exact=False,rtol=1e-10,atol=1e-12)
    ref=data['predictions.csv']; ref=ref[(ref.asset==asset)&(ref.horizon==h)]
    if ref.duplicated(['origin','model']).any(): raise ValueError('Duplicate reference')
    items=[]
    for date,rr in ref.groupby('origin',sort=True):
        i=df.index.get_loc(pd.Timestamp(date,tz='UTC')); actual=float(y.iloc[i]); target=df.index[i+h]
        if len(rr)!=4 or not np.allclose(rr.actual_return,actual,rtol=0,atol=1e-12) or not np.allclose(rr.starting_price,df.Close.iloc[i],rtol=0,atol=1e-8) or not (rr.target==str(target.date())).all(): raise ValueError('Reference alignment failed')
        train=df[ALL].assign(y=y).iloc[:i-h+1].dropna(); orig=df[list(FEATURES)].assign(y=y).iloc[:i-h+1].dropna()
        if len(train)<180 or not np.isfinite(df.iloc[i][ALL].astype(float)).all(): continue
        items.append(dict(origin=date,target=str(target.date()),actual=actual,regime=str(df.iloc[i]['Market regime']),train=train,original=orig,test=df.iloc[[i]],ref=rr.set_index('model').predicted_return.to_dict()))
    dev=[x for x in items if pd.Timestamp(x['target'],tz='UTC')<CUT]; audit=[x for x in items if pd.Timestamp(x['origin'],tz='UTC')>=CUT]
    if len(dev)<6 or len(audit)<3: raise ValueError(f'Insufficient origins {len(dev)}/{len(audit)}')
    return dev,audit
def predict(s,x,original=False):
    train=x['original'] if original else x['train']; fs=s['features']
    if s['window']: train=train.tail(s['window'])
    m=model(s); m.fit(train[fs],train.y); p=float(m.predict(x['test'][fs])[0])*s['shrink']
    if not np.isfinite(p) or p<=-1: raise ValueError('Invalid return')
    return p
def metrics(v,items):
    a=np.array([x['actual'] for x in items]); v=np.asarray(v); err=100*np.abs(v-a)/(1+a); no=100*np.abs(a)/(1+a)
    return dict(tests=len(a),price_error_pct=float(err.mean()),skill_pct=float(100*(1-err.mean()/no.mean())),direction_pct=float(100*(np.sign(v)==np.sign(a)).mean()),bias_pp=float(100*(v-a).mean()),rmse_return_pp=float(100*np.sqrt(np.mean((v-a)**2))))
def evenly(items,n): return [items[i] for i in np.unique(np.linspace(0,len(items)-1,min(n,len(items)),dtype=int))]
def run(args,m,data):
    out=Path(args.output); out.mkdir(parents=True,exist_ok=True)
    dev,audit=prepare(data,args.asset,args.horizon)
    if args.smoke: dev=evenly(dev,6); audit=evenly(audit,3)
    names=list(_models()); b=bases(); diff=max(abs(predict(s,x,True)-x['ref'][name]) for x in dev+audit for s,name in zip(b,names))
    print(f'Development {len(dev)}, retrospective audit {len(audit)}, control max difference {diff}',flush=True)
    if diff>1e-7: raise ValueError('Original control reproduction failed')
    budget={'quick':50,'thorough':250,'deep':1000}[args.level]; specs=pool(data['feature_rankings.csv'],max(50,int(budget*.8)))
    if args.smoke:
        specs=[next(s for s in specs if s['kind']==k) for k in ['ridge','forest','extra','hist']]; budget=len(specs)
    (out/'candidate_specs.json').write_text(json.dumps(specs,indent=2)); cache={}; trials=[]; ids=list(range(len(specs)))
    def pred(cid,items):
        for x in items:
            key=(cid,x['origin'])
            if key not in cache: cache[key]=predict(specs[cid],x)
        return [cache[cid,x['origin']] for x in items]
    def pricekey(r): return (r['price_error_pct'],r['candidate'])
    def dirkey(r): return (-r['direction_pct'],r['price_error_pct'],r['candidate'])
    for stage,n,keep in [(1,8,40),(2,20,10),(3,len(dev),3)]:
        items=evenly(dev,n); rows=[]
        for cid in ids:
            try:
                r=dict(stage=stage,candidate=cid,kind=specs[cid]['kind'],**metrics(pred(cid,items),items)); rows.append(r); trials.append(r)
            except ValueError as e: trials.append(dict(stage=stage,candidate=cid,error=str(e)))
        pd.DataFrame(trials).to_csv(out/'search_trials.csv',index=False)
        if not rows: raise ValueError('All candidates failed')
        ids=list(dict.fromkeys(r['candidate'] for r in sorted(rows,key=pricekey)[:keep]+sorted(rows,key=dirkey)[:max(2,keep//4)]))
        print(f'Stage {stage}: {len(rows)} successful, {len(ids)} retained',flush=True)
        if stage==1 and not args.smoke and len(specs)<budget:
            # Adapt the next generation to development winners only.
            import copy
            rng=np.random.default_rng(314); parents=ids.copy(); seen={json.dumps(s,sort_keys=True) for s in specs}; attempts=0
            while len(specs)<budget and attempts<budget*100:
                attempts+=1; child=copy.deepcopy(specs[int(rng.choice(parents))]); fs=child['features']; f=str(rng.choice(ALL))
                if f in fs and len(fs)>3: fs.remove(f)
                elif f not in fs: fs.append(f)
                child['features']=[f for f in ALL if f in fs]; child['shrink']=float(rng.choice([.25,.5,.75,1.])); child['window']=int(rng.choice([0,365,730]))
                key=json.dumps(child,sort_keys=True)
                if key not in seen: seen.add(key); ids.append(len(specs)); specs.append(child)
            if len(specs)!=budget: raise ValueError('Could not fill candidate budget')
            (out/'candidate_specs.json').write_text(json.dumps(specs,indent=2))
    price=sorted(rows,key=pricekey); d=sorted(rows,key=dirkey)[0]['candidate']; ensemble=[r['candidate'] for r in price[:3]]
    p=ensemble if metrics(np.mean([pred(c,dev) for c in ensemble],axis=0),dev)['price_error_pct']<price[0]['price_error_pct'] else [price[0]['candidate']]
    (out/'frozen_candidates.json').write_text(json.dumps(dict(price_ids=p,direction_ids=[d],price_specs=[specs[c] for c in p],direction_specs=[specs[d]]),indent=2))
    details=[]; summaries=[]
    for split,items in [('development',dev),('retrospective_audit',audit)]:
        values={'no_change':[0.]*len(items),'momentum':[x['ref']['7-day momentum benchmark'] for x in items],'original_ridge':[x['ref'][names[0]] for x in items],'original_forest':[x['ref'][names[1]] for x in items],'matched_ridge':[predict(b[0],x) for x in items],'matched_forest':[predict(b[1],x) for x in items],'price_candidate':np.mean([pred(c,items) for c in p],axis=0),'direction_candidate':pred(d,items),'majority_direction':[.01 if (x['original'].y>0).mean()>=.5 else -.01 for x in items]}
        for name,v in values.items():
            met=metrics(v,items)
            if name=='no_change': met['direction_pct']=None
            if name=='majority_direction':
                for k in ['price_error_pct','skill_pct','bias_pp','rmse_return_pp']: met[k]=None
            summaries.append(dict(asset=args.asset,horizon=args.horizon,split=split,model=name,**met))
            for x,val in zip(items,v): details.append(dict(asset=args.asset,horizon=args.horizon,split=split,model=name,origin=x['origin'],target=x['target'],regime=x['regime'],actual_return=x['actual'],predicted_return=val))
    summary=pd.DataFrame(summaries); summary.to_csv(out/'summary.csv',index=False); pd.DataFrame(details).to_csv(out/'predictions.csv',index=False)
    a=summary[summary.split=='retrospective_audit'].set_index('model'); c=a.loc['price_candidate']; d=a.loc['direction_candidate']
    screen=dict(price_beats_no_change=bool(c.skill_pct>0),price_beats_originals=bool(c.price_error_pct<min(a.loc['original_ridge','price_error_pct'],a.loc['original_forest','price_error_pct'])),direction_beats_benchmarks=bool(d.direction_pct>max(a.loc['momentum','direction_pct'],a.loc['majority_direction','direction_pct'])),prospective_validation_required=True)
    (out/'manifest.json').write_text(json.dumps(dict(asset=args.asset,horizon=args.horizon,level=args.level,smoke=args.smoke,source_commit=PIN,optimizer_commit=os.getenv('OPTIMIZER_COMMIT','local'),input_sha256=hashlib.sha256(Path(args.input).read_bytes()).hexdigest(),versions={k:metadata.version(k) for k in ['numpy','pandas','scikit-learn']},control_max_diff=diff,development_dates=[x['origin'] for x in dev],audit_dates=[x['origin'] for x in audit],search_budget=budget,screen=screen,hashes={f.name:hashlib.sha256(f.read_bytes()).hexdigest() for f in out.iterdir() if f.is_file() and f.name!='manifest.json'}),indent=2))
    print(summary.to_string(index=False),flush=True)
def main():
    a=argparse.ArgumentParser(); a.add_argument('--input',default='phase3-feature-research.zip'); a.add_argument('--output',required=True); a.add_argument('--asset',choices=['BTC','ETH'],required=True); a.add_argument('--horizon',type=int,choices=[1,7,30,60],required=True); a.add_argument('--level',choices=['quick','thorough','deep'],default='thorough'); a.add_argument('--smoke',action='store_true'); args=a.parse_args(); m,data=load(args.input)
    if not args.smoke:
        for k in ['numpy','pandas','scikit-learn']:
            if metadata.version(k)!=m['versions'][k]: raise ValueError(f'Dependency mismatch: {k}')
    run(args,m,data)
if __name__=='__main__': main()
