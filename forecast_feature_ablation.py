"""Exploratory feature removal using immutable Phase 3 research inputs. No network/database writes."""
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

def run(data,smoke=False):
    p=data['predictions.csv']; rank=data['feature_rankings.csv']; rows=[]; selections=[]
    keys=['asset','horizon','origin','model']
    if p.duplicated(keys).any(): raise ValueError('Duplicate reference forecasts')
    for asset in ['BTC','ETH']:
        raw=data[f'{asset}_candles.csv'].set_index('Date'); raw.index=pd.to_datetime(raw.index,utc=True)
        df=feature_frame(validate_daily_history(raw,today_utc='2026-12-04',require_latest=True))
        for h in [1,7,30,60]:
            target=df.Close.shift(-h)/df.Close-1
            ref=p[(p.asset==asset)&(p.horizon==h)]
            for name in _models():
                rr=ref[ref.model==name].sort_values('origin')
                if smoke: rr=rr.head(1)
                if rr.empty: raise ValueError('Missing reference forecasts')
                choices=configs(rank,name)
                for exp,features in choices.items():
                    selections.append(dict(asset=asset,horizon=h,model=name,experiment=exp,features=';'.join(features),feature_count=len(features)))
                for r in rr.itertuples():
                    i=df.index.get_loc(pd.Timestamp(r.origin,tz='UTC'))
                    train=df[list(FEATURES)].assign(target=target).iloc[:i-h+1].dropna()
                    actual=float(target.iloc[i]); start=float(df.Close.iloc[i])
                    if len(train)<180 or not np.isclose(actual,r.actual_return,atol=1e-12) or not np.isclose(start,r.starting_price,atol=1e-8) or str(df.index[i+h].date())!=r.target: raise ValueError('Reference alignment failed')
                    cache={}
                    for exp,features in choices.items():
                        k=tuple(features)
                        if k not in cache:
                            model=_models()[name]; model.fit(train[features],train.target)
                            cache[k]=float(model.predict(df.iloc[[i]][features])[0])
                        value=cache[k]
                        if not np.isfinite(value): raise ValueError('Nonfinite forecast')
                        rows.append(dict(asset=asset,horizon=h,origin=r.origin,target=r.target,model=name,experiment=exp,actual_return=actual,predicted_return=value,reference_return=r.predicted_return,price_error_pct=100*abs(value-actual)/(1+actual),baseline_error_pct=100*abs(actual)/(1+actual),direction_correct=int(np.sign(value)==np.sign(actual)),regime=r.regime,training_rows=len(train)))
                print(f'{asset} {h}d {name}: {len(rr)} origins x 7 experiments',flush=True)
    return pd.DataFrame(rows),pd.DataFrame(selections)

def main():
    a=argparse.ArgumentParser(); a.add_argument('--input',default='phase3-feature-research.zip'); a.add_argument('--output',default='ablation_results'); a.add_argument('--smoke',action='store_true'); args=a.parse_args()
    manifest,data=load(args.input)
    versions={k:metadata.version(k) for k in ['numpy','pandas','scikit-learn']}
    if not args.smoke and any(v!=manifest['versions'][k] for k,v in versions.items()): raise ValueError(f'Dependency mismatch: {versions}')
    pred,selection=run(data,args.smoke)
    control=pred[pred.experiment=='A_control'].copy(); control['abs_return_difference']=(control.predicted_return-control.reference_return).abs()
    maxdiff=float(control.abs_return_difference.max())
    out=Path(args.output); out.mkdir(parents=True,exist_ok=True)
    control.to_csv(out/'control_verification.csv',index=False)
    if not args.smoke and maxdiff>1e-7: raise ValueError(f'Control reproduction failed: max return difference {maxdiff}; no candidate rankings produced')
    keys=['asset','horizon','model']; metrics=pred.groupby(keys+['experiment']).agg(tests=('origin','size'),price_error_pct=('price_error_pct','mean'),baseline_error_pct=('baseline_error_pct','mean'),direction_accuracy=('direction_correct','mean')).reset_index()
    metrics.direction_accuracy*=100
    metrics['skill_pct']=100*(1-metrics.price_error_pct/metrics.baseline_error_pct)
    base=metrics[metrics.experiment=='A_control'][keys+['price_error_pct']].rename(columns={'price_error_pct':'control_error_pct'})
    metrics=metrics.merge(base,on=keys,validate='many_to_one'); metrics['improvement_vs_control_pct']=100*(1-metrics.price_error_pct/metrics.control_error_pct)
    for name,frame in [('predictions',pred),('metrics',metrics),('feature_sets',selection)]: frame.to_csv(out/f'{name}.csv',index=False)
    (out/'manifest.json').write_text(json.dumps(dict(source_commit=PIN,input_sha256=hashlib.sha256(Path(args.input).read_bytes()).hexdigest(),versions=versions,smoke=args.smoke,max_control_return_difference=maxdiff,control_pass=maxdiff<=1e-7,hashes={f.name:hashlib.sha256(f.read_bytes()).hexdigest() for f in out.glob('*.csv')}),indent=2))
    print(f'Control max return difference: {maxdiff}; smoke={args.smoke}')
if __name__=='__main__': main()
