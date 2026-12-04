"""Phase 3 feature diagnostics. Research only; no database or production writes."""
import argparse
import hashlib
import importlib.metadata as metadata
import json
from pathlib import Path
import subprocess

import numpy as np
import pandas as pd
from forecast_backtest import FEATURES, HORIZONS, _models, feature_frame, validate_daily_history

START = '2021-12-04'
END = '2026-12-04'  # exclusive, frozen historical snapshot
TEST_START = '2023-01-01'
ASSETS = {'BTC': 'BTC-USD', 'ETH': 'ETH-USD'}


def study(raw, asset, max_tests=60, repeats=5, horizons=HORIZONS):
    df = feature_frame(raw)
    features = list(FEATURES)
    pred_rows, importance_rows = [], []
    for h in horizons:
        target = df.Close.shift(-h) / df.Close - 1
        first = max(180 + h + 35, df.index.searchsorted(pd.Timestamp(TEST_START, tz='UTC')))
        grid = np.arange(first, len(df)-h, h, dtype=int)
        if len(grid) > max_tests:
            grid = grid[np.linspace(0, len(grid)-1, max_tests, dtype=int)]
        origins = [i for i in grid if df.iloc[i][features].notna().all()
                   and pd.notna(target.iloc[i]) and np.isfinite(target.iloc[i])
                   and pd.concat([df[features], target.rename('target')], axis=1).iloc[:i-h+1].dropna().shape[0] >= 180]
        if len(origins) < 2:
            raise ValueError(f'{asset} {h}d: fewer than two valid test origins')
        X = df.iloc[origins][features].to_numpy(dtype=float)
        rng = np.random.default_rng(42 + h)
        # Offline diagnostic only: shuffle across held-out origin dates, never in training.
        permutations = np.array([[rng.permutation(len(origins)) for _ in features] for _ in range(repeats)])
        for j, i in enumerate(origins):
            train = df[features].assign(target=target).iloc[:i-h+1].dropna()
            actual = float(target.iloc[i]); current = float(df.Close.iloc[i])
            base = dict(asset=asset, horizon=h, origin=str(df.index[i].date()),
                        target=str(df.index[i+h].date()), actual_return=actual,
                        starting_price=current, regime=df['Market regime'].iloc[i])
            def record(name, value):
                pred_rows.append(dict(base, model=name, predicted_return=float(value),
                                      price_error_pct=100*abs(value-actual)/(1+actual),
                                      direction_correct=int(np.sign(value)==np.sign(actual)) if name!='No-change baseline' else np.nan))
            record('No-change baseline', 0.0)
            record('7-day momentum benchmark', (current/float(df.Close.iloc[i-7]))**(h/7)-1)
            perturbed = np.tile(X[j], (repeats*len(features), 1))
            for r in range(repeats):
                for k in range(len(features)):
                    perturbed[r*len(features)+k,k] = X[permutations[r,k,j],k]
            inputs = pd.DataFrame(np.vstack([X[j], perturbed]), columns=features)
            for name, model in _models().items():
                model.fit(train[features], train.target)
                estimates = model.predict(inputs)
                if not np.isfinite(estimates).all():
                    raise ValueError('Nonfinite prediction')
                record(name, estimates[0])
                original_error = 100*abs(estimates[0]-actual)/(1+actual)
                delta = (100*np.abs(estimates[1:]-actual)/(1+actual)-original_error).reshape(repeats,len(features))
                native = model[-1].coef_ if name=='Ridge Regression' else model.feature_importances_
                for k, feature in enumerate(features):
                    importance_rows.append(dict(base, model=name, feature=feature,
                        native_importance=float(native[k]), permutation_delta_pp=float(delta[:,k].mean())))
        print(f'{asset} {h}d: {len(origins)} matched walk-forward origins', flush=True)
    return pd.DataFrame(pred_rows), pd.DataFrame(importance_rows)


def summaries(pred, imp):
    keys=['asset','horizon','model']
    metrics=pred.groupby(keys).agg(tests=('origin','size'), price_error_pct=('price_error_pct','mean'), direction_accuracy=('direction_correct','mean')).reset_index()
    baseline=metrics[metrics.model=='No-change baseline'][['asset','horizon','price_error_pct']].rename(columns={'price_error_pct':'baseline_error_pct'})
    metrics=metrics.merge(baseline,on=['asset','horizon'],validate='many_to_one')
    metrics['skill_pct']=100*(1-metrics.price_error_pct/metrics.baseline_error_pct.replace(0,np.nan))
    metrics['direction_accuracy']*=100
    ranking=imp.groupby(keys+['feature']).agg(tests=('origin','size'), mean_native=('native_importance','mean'),mean_abs_native=('native_importance',lambda s:s.abs().mean()), permutation_delta_pp=('permutation_delta_pp','mean')).reset_index()
    ranking['rank']=ranking.groupby(keys).permutation_delta_pp.rank(ascending=False,method='min').astype(int)
    return metrics, ranking.sort_values(keys+['rank','feature'])


def main():
    import yfinance as yf
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--output', default='research_results')
    p.add_argument('--max-tests',type=int,default=60)
    p.add_argument('--repeats',type=int,default=5)
    args=p.parse_args()
    if args.max_tests<2 or args.repeats<1: p.error('Need at least two tests and one repeat')
    out=Path(args.output); out.mkdir(parents=True,exist_ok=True)
    preds=[]; imps=[]
    for asset,ticker in ASSETS.items():
        raw=yf.download(ticker,start=START,end=END,interval='1d',auto_adjust=True,progress=False,threads=False)
        raw=validate_daily_history(raw,today_utc=END,require_latest=True)
        if raw.index[0] != pd.Timestamp(START,tz='UTC'):
            raise ValueError(f'{asset}: missing start of frozen history')
        raw.to_csv(out/f'{asset}_candles.csv')
        a,b=study(raw,asset,args.max_tests,args.repeats); preds.append(a); imps.append(b)
    pred=pd.concat(preds,ignore_index=True); imp=pd.concat(imps,ignore_index=True)
    metrics,ranking=summaries(pred,imp)
    for name,frame in [('predictions',pred),('feature_diagnostics',imp),('model_metrics',metrics),('feature_rankings',ranking)]:
        frame.to_csv(out/f'{name}.csv',index=False)
    manifest=dict(start=START,end_exclusive=END,test_start=TEST_START,max_tests=args.max_tests,repeats=args.repeats,
                  commit=subprocess.run(['git','rev-parse','HEAD'],capture_output=True,text=True).stdout.strip(),
                  versions={k:metadata.version(k) for k in ['numpy','pandas','scikit-learn','yfinance']},
                  hashes={f.name:hashlib.sha256(f.read_bytes()).hexdigest() for f in sorted(out.glob('*.csv'))})
    (out/'manifest.json').write_text(json.dumps(manifest,indent=2))
    print(metrics.to_string(index=False)); print('Research complete. No Supabase access.')

if __name__=='__main__': main()
