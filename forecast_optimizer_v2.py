"""Research-only nested chronological optimizer; reuses V1's frozen data and functions."""
import argparse, hashlib, json, os, copy
from pathlib import Path
import importlib.metadata as metadata
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
import forecast_optimizer as v1


V1_BTC60 = {'v1_frozen_forest': {'kind': 'forest', 'features': ['ret_1', 'ret_14', 'vol_7', 'sma_7_gap', 'sma_30_gap', 'volume_ratio', 'macd_hist', 'sma_50_gap', 'sma_200_gap', 'sma_50_200', 'adx14', 'rsi_change_7', 'ret_90', 'bb_position'], 'params': {'n_estimators': 80, 'max_depth': 2, 'min_samples_leaf': 15, 'max_features': 1.0}, 'window': 0, 'shrink': 0.5}, 'v1_frozen_boosting': {'kind': 'hist', 'features': ['sma_7_gap', 'sma_30_gap', 'volume_ratio', 'sma_50_gap', 'sma_50_200', 'adx14', 'rsi_change_7', 'ret_90', 'bb_position', 'volume_z30'], 'params': {'max_iter': 120, 'learning_rate': 0.03, 'max_leaf_nodes': 15, 'min_samples_leaf': 30, 'l2_regularization': 0.0}, 'window': 0, 'shrink': 0.25}}

def prepare(data, asset, h):
    raw=data[f'{asset}_candles.csv'].set_index('Date'); raw.index=pd.to_datetime(raw.index,utc=True)
    raw=v1.validate_daily_history(raw,today_utc='2026-12-04',require_latest=True)
    df=v1.engineered(raw,v1.feature_frame(raw)); y=df.Close.shift(-h)/df.Close-1
    pd.testing.assert_frame_equal(df.iloc[:400],v1.engineered(raw.iloc[:400],v1.feature_frame(raw.iloc[:400])),check_exact=False,rtol=1e-10,atol=1e-12)
    items=[]
    start=df.index.searchsorted(pd.Timestamp('2023-01-01',tz='UTC'))
    for i in range(start,len(df)-h,max(h,3)):
        train=df[v1.ALL].assign(y=y).iloc[:i-h+1].dropna()
        original=df[list(v1.FEATURES)].assign(y=y).iloc[:i-h+1].dropna()
        if len(train)<180 or not np.isfinite(df.iloc[i][v1.ALL].astype(float)).all(): continue
        items.append(dict(origin=str(df.index[i].date()),target=str(df.index[i+h].date()),actual=float(y.iloc[i]),regime=str(df.iloc[i]['Market regime']),train=train,original=original,test=df.iloc[[i]],momentum=float((1+df.ret_7.iloc[i])**(h/7)-1)))
    return items


def candidates(budget):
    rng=np.random.default_rng(42); specs=[]; seen=set()
    def add(s):
        key=json.dumps(s,sort_keys=True)
        if key not in seen: seen.add(key); specs.append(s)
    for b in v1.bases():
        add(b)
        for group in v1.GROUPS.values(): add(v1.spec(b['kind'],b['features']+group,b['params']))
    kinds=['ridge','forest','extra','hist','logistic','class_forest']
    while len(specs)<budget:
        k=kinds[(len(specs)-12)%6]; fs=[f for f in v1.ALL if rng.random()<.5]
        if len(fs)<3: continue
        if k=='ridge': p={'alpha':float(rng.choice([1,10,100,1000]))}
        elif k=='logistic': p={'C':float(rng.choice([.01,.1,1,10])),'max_iter':1000}
        elif k in ('forest','extra','class_forest'): p={'n_estimators':80,'max_depth':int(rng.choice([2,3,5,8])),'min_samples_leaf':int(rng.choice([8,15,30,60])),'max_features':float(rng.choice([.5,.8,1.]))}
        else: p={'max_iter':int(rng.choice([40,80])),'learning_rate':float(rng.choice([.03,.1])),'max_leaf_nodes':int(rng.choice([7,15])),'min_samples_leaf':int(rng.choice([15,30,60])),'l2_regularization':float(rng.choice([0,1,10]))}
        add(v1.spec(k,fs,p,int(rng.choice([0,365,730])),1. if k in ('logistic','class_forest') else float(rng.choice([.25,.5,.75,1.]))))
    return specs[:budget]


def classifier(s): return s['kind'] in ('logistic','class_forest')
def predict(s,x):
    if not classifier(s): return v1.predict(s,x)
    tr=x['train']; tr=tr.tail(s['window']) if s['window'] else tr
    y=(tr.y>0).astype(int); fs=s['features']
    if y.nunique()<2: return float(y.iloc[0])
    m=make_pipeline(StandardScaler(),LogisticRegression(**s['params'])) if s['kind']=='logistic' else RandomForestClassifier(random_state=42,n_jobs=1,**s['params'])
    m.fit(tr[fs],y); return float(m.predict_proba(x['test'][fs])[0,1])


def run(args,data):
    out=Path(args.output); out.mkdir(parents=True,exist_ok=True)
    items=prepare(data,args.asset,args.horizon)
    d,a=v1.prepare(data,args.asset,args.horizon); checks=v1.evenly(d+a,4) if args.smoke else d+a
    diff=max(abs(v1.predict(s,x,True)-x['ref'][name]) for x in checks for s,name in zip(v1.bases(),v1._models()))
    if diff>1e-7: raise ValueError('Control reproduction failed')
    budget={'quick':24,'thorough':60,'deep':120}[args.level]; specs=candidates(budget)
    if args.smoke: specs=[next(s for s in specs if s['kind']==k) for k in ['ridge','forest','extra','hist','logistic','class_forest']]
    initial_ids=list(range(len(specs))); cache={}; trials=[]; details=[]; winners=[]
    def pred(cid,x):
        key=(cid,x['origin'])
        if key not in cache: cache[key]=predict(specs[cid],x)
        return cache[key]
    def score(cid,xx,objective):
        p=np.array([pred(cid,x) for x in xx]); a=np.array([x['actual'] for x in xx]); groups=np.array([x['origin'][:4] for x in xx]); vals=[]
        for year in np.unique(groups):
            mask=groups==year; aa=a[mask]; pp=p[mask]
            if objective=='price': val=1-np.mean(np.abs(pp-aa)/(1+aa))/max(np.mean(np.abs(aa)/(1+aa)),1e-12)
            else: val=np.mean((pp>=.5 if classifier(specs[cid]) else pp>0)==(aa>0))
            vals.append(float(val))
        return float(np.mean(vals)-.25*np.std(vals))
    for year in [2024,2025,2026]:
        cut=f'{year}-01-01'; end=f'{year+1}-01-01'
        inner=[x for x in items if x['target']<cut]; outer=[x for x in items if cut<=x['origin'] and x['target']<end]
        if len(inner)<3 or not outer: raise ValueError(f'Insufficient fold {year}: {len(inner)}/{len(outer)}')
        if args.smoke: inner=v1.evenly(inner,3); outer=v1.evenly(outer,2)
        selected={}
        for objective in ['price','direction']:
            ids=[i for i in initial_ids if objective=='direction' or not classifier(specs[i])]
            for stage,n,keep in [(1,8,8),(2,32,1)]:
                xx=v1.evenly(inner,n); rows=[]
                for cid in ids:
                    value=score(cid,xx,objective); rows.append((value,cid)); trials.append(dict(fold=year,stage=stage,objective=objective,candidate=cid,score=value,tests=len(xx)))
                ids=[cid for _,cid in sorted(rows,key=lambda r:(-r[0],r[1]))[:keep]]
                if stage==1 and not args.smoke:
                    # Mutations use only the inner winners of this particular fold.
                    rng=np.random.default_rng(year+(0 if objective=='price' else 10000)); parents=ids.copy()
                    seen={json.dumps(s,sort_keys=True) for s in specs}; added=0
                    for _ in range(200):
                        child=copy.deepcopy(specs[int(rng.choice(parents))]); fs=child['features']; f=str(rng.choice(v1.ALL))
                        if f in fs and len(fs)>3: fs.remove(f)
                        elif f not in fs: fs.append(f)
                        child['features']=[f for f in v1.ALL if f in fs]
                        child['window']=int(rng.choice([0,365,730]))
                        if not classifier(child): child['shrink']=float(rng.choice([.25,.5,.75,1.]))
                        key=json.dumps(child,sort_keys=True)
                        if key in seen: continue
                        seen.add(key); ids.append(len(specs)); specs.append(child); added+=1
                        if added>=max(4,budget//5): break
            selected[objective]=ids[0]
        winners.append(dict(fold=year,inner_tests=len(inner),outer_tests=len(outer),price_id=selected['price'],direction_id=selected['direction'],price_spec=specs[selected['price']],direction_spec=specs[selected['direction']]))
        for x in outer:
            actual=x['actual']; values={'no_change':0.,'momentum':x['momentum'],'original_ridge':v1.predict(v1.bases()[0],x,True),'original_forest':v1.predict(v1.bases()[1],x,True),'price_candidate':pred(selected['price'],x)}
            if args.asset=='BTC' and args.horizon==60:
                values.update({name:predict(s,x) for name,s in V1_BTC60.items()})
            for name,p in values.items(): details.append(dict(asset=args.asset,horizon=args.horizon,fold=year,origin=x['origin'],target=x['target'],regime=x['regime'],model=name,actual_return=actual,predicted_return=p,direction_up=None if name=='no_change' else int(p>0),probability_up=None))
            cid=selected['direction']; p=pred(cid,x); cl=classifier(specs[cid])
            for name,up,prob in [('direction_candidate',int(p>=.5) if cl else int(p>0),p if cl else None),('majority_direction',int((x['original'].y>0).mean()>=.5),None)]:
                details.append(dict(asset=args.asset,horizon=args.horizon,fold=year,origin=x['origin'],target=x['target'],regime=x['regime'],model=name,actual_return=actual,predicted_return=None,direction_up=up,probability_up=prob))
        print(f'Fold {year}: {len(inner)} inner / {len(outer)} outer; selected {selected}',flush=True)
    df=pd.DataFrame(details); df.to_csv(out/'predictions.csv',index=False); pd.DataFrame(trials).to_csv(out/'search_trials.csv',index=False)
    (out/'candidate_specs.json').write_text(json.dumps(specs,indent=2)); (out/'frozen_candidates.json').write_text(json.dumps(winners,indent=2))
    rows=[]
    for scope,part in [('all',df)]+[(str(y),df[df.fold==y]) for y in [2024,2025,2026]]+[(str(r),g) for r,g in df.groupby('regime')]:
        for name,g in part.groupby('model'):
            a=g.actual_return.to_numpy(); p=g.predicted_return.to_numpy(dtype=float); up=g.direction_up.to_numpy(); err=np.abs(p-a)/(1+a); base=np.abs(a)/(1+a)
            rows.append(dict(asset=args.asset,horizon=args.horizon,scope=scope,model=name,tests=len(g),price_error_pct=float(100*err.mean()) if np.isfinite(err).all() else None,skill_pct=float(100*(1-err.mean()/base.mean())) if np.isfinite(err).all() and base.mean()>0 else None,direction_pct=float(100*np.mean(up==(a>0))) if pd.notna(up).all() else None))
    pd.DataFrame(rows).to_csv(out/'summary.csv',index=False)
    # Paired descriptive moving-block bootstrap within chronological folds.
    # Not a significance test: historical research and candidate selection can bias results.
    rng=np.random.default_rng(731); uncertainty=[]; screening={}
    for candidate,benchmarks,objective in [('price_candidate',['no_change','original_ridge','original_forest'],'price'),('direction_candidate',['momentum','majority_direction'],'direction')]:
        c=df[df.model==candidate].set_index(['fold','origin']).sort_index()
        for benchmark in benchmarks:
            b=df[df.model==benchmark].set_index(['fold','origin']).reindex(c.index)
            a=c.actual_return.to_numpy()
            if objective=='price':
                delta=100*(np.abs(b.predicted_return.to_numpy()-a)-np.abs(c.predicted_return.to_numpy()-a))/(1+a)
            else: delta=100*((c.direction_up.to_numpy()==(a>0)).astype(float)-(b.direction_up.to_numpy()==(a>0)).astype(float))
            groups=[np.flatnonzero(c.index.get_level_values('fold')==f) for f in sorted(c.index.get_level_values('fold').unique())]
            sims=[]
            for _ in range(1000):
                sampled=[]
                for g in groups:
                    block=min(len(g),max(2,int(np.sqrt(len(g)))))
                    starts=rng.integers(0,len(g),size=int(np.ceil(len(g)/block)))
                    sampled.extend(g[((starts[:,None]+np.arange(block))%len(g)).ravel()[:len(g)]])
                sims.append(float(delta[sampled].mean()))
            lo,hi=np.quantile(sims,[.025,.975]); positive=sum(delta[g].mean()>0 for g in groups)
            uncertainty.append(dict(candidate=candidate,benchmark=benchmark,objective=objective,tests=len(delta),improvement_pp=float(delta.mean()),lower_95_pp=float(lo),upper_95_pp=float(hi),positive_folds=int(positive),folds=len(groups),small_sample=len(delta)<30))
        checks=[r for r in uncertainty if r['candidate']==candidate]
        screening[objective]=all(r['improvement_pp']>0 and r['positive_folds']>=2 and r['lower_95_pp']>0 and not r['small_sample'] for r in checks)
    pd.DataFrame(uncertainty).to_csv(out/'uncertainty.csv',index=False)
    (out/'screening.json').write_text(json.dumps(dict(retrospective_screen=screening,prospective_validation_required=True,production_eligible=False,notes='V1 BTC60 comparators were selected using historical data and are not nested candidates.'),indent=2))
    (out/'manifest.json').write_text(json.dumps(dict(asset=args.asset,horizon=args.horizon,level=args.level,smoke=args.smoke,optimizer_commit=os.getenv('OPTIMIZER_COMMIT','local'),input_sha256=hashlib.sha256(Path(args.input).read_bytes()).hexdigest(),control_max_diff=diff,versions={k:metadata.version(k) for k in ['numpy','pandas','scikit-learn']},source_commit=v1.PIN,retrospective_only=True,hashes={f.name:hashlib.sha256(f.read_bytes()).hexdigest() for f in out.iterdir() if f.is_file() and f.name!='manifest.json'}),indent=2))

if __name__=='__main__':
    p=argparse.ArgumentParser(); p.add_argument('--input',default='phase3-feature-research.zip'); p.add_argument('--output',required=True); p.add_argument('--asset',choices=['BTC','ETH'],required=True); p.add_argument('--horizon',type=int,choices=[1,7,30,60],required=True); p.add_argument('--level',choices=['quick','thorough','deep'],default='thorough'); p.add_argument('--smoke',action='store_true'); args=p.parse_args(); m,data=v1.load(args.input)
    if not args.smoke:
        for k in ['numpy','pandas','scikit-learn']:
            if metadata.version(k)!=m['versions'][k]: raise ValueError(f'Dependency mismatch: {k}')
    run(args,data)
