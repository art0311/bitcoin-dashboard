"""Shadow forecasts: read-only historical verification and current UTC dry run."""
import argparse, hashlib, json, math, zipfile
from pathlib import Path
from datetime import datetime, timezone, timedelta
import numpy as np
import pandas as pd
import forecast_optimizer as engine

EXPECTED = {'btc60-v1-forest', 'btc60-v1-boosting', 'btc7-v2-extra', 'eth30-v2-forest', 'eth60-v2-forest'}
CONFIG_SHA = '31bb3d1e86ecdb74b1f29e81bd3af781f7fb78130014988ff629332fb93e5826'

def load_config(path):
    b=Path(path).read_bytes()
    if hashlib.sha256(b).hexdigest()!=CONFIG_SHA: raise ValueError('Frozen configuration hash mismatch')
    config=json.loads(b)
    cs=config['candidates']
    if len(cs)!=5 or {c['candidate_id'] for c in cs}!=EXPECTED: raise ValueError('Unexpected candidates')
    return config

def predict(raw, c):
    df=engine.engineered(raw,engine.feature_frame(raw))
    h=c['horizon_days']; i=len(df)-1
    y=df.Close.shift(-h)/df.Close-1
    train=df[engine.ALL].assign(y=y).iloc[:i-h+1].dropna()
    if len(train)<180 or not np.isfinite(train.to_numpy()).all() or not np.isfinite(df.iloc[-1][engine.ALL].astype(float)).all():
        raise ValueError('Insufficient or invalid training data')
    p=engine.predict(c['spec'],dict(train=train,test=df.iloc[[-1]]))
    return p,len(train),float(df.Close.iloc[-1])

def verify(config, archive):
    m,data=engine.load(archive)
    for c in config['candidates']:
        asset=c['asset'].split('-')[0]; h=c['horizon_days']
        raw=data[f'{asset}_candles.csv'].set_index('Date'); raw.index=pd.to_datetime(raw.index,utc=True)
        raw=engine.validate_daily_history(raw,today_utc='2026-12-04',require_latest=True)
        # Verify prefix-only calculation against the optimizer's original training pipeline.
        dev,audit=engine.prepare(data,asset,h)
        for item in [dev[-1],audit[-1]]:
            prefix=raw.loc[:pd.Timestamp(item['origin'],tz='UTC')]
            actual,_,_=predict(prefix,c)
            expected=engine.predict(c['spec'],item)
            if not math.isclose(actual,expected,rel_tol=0,abs_tol=1e-10): raise ValueError(f"Reproduction mismatch {c['candidate_id']}")
            print(f"PASS {c['candidate_id']} {item['origin']} difference={abs(actual-expected):.3g}")
    print('Historical verification passed: 10 prefix-only comparisons. No forecasts saved.')

def generate(config):
    import yfinance as yf
    start=datetime.now(timezone.utc); today=start.date(); rows=[]
    for asset in ['BTC-USD','ETH-USD']:
        raw=yf.download(asset,period='5y',interval='1d',auto_adjust=True,progress=False,threads=False)
        raw=engine.validate_daily_history(raw,today_utc=today,require_latest=True)
        origin=raw.index[-1].date()
        for c in config['candidates']:
            if c['asset']!=asset: continue
            p,n,price=predict(raw,c); h=c['horizon_days']; target=origin+timedelta(days=h+1)
            rows.append(dict(candidate_id=c['candidate_id'],asset=asset,horizon_days=h,model_version=config['version'],origin_date=str(origin),target_date=target.isoformat()+'T00:00:00+00:00',starting_price=price,predicted_price=price*(1+p),predicted_return=p,eligible_training_rows=n))
    issued=datetime.now(timezone.utc)
    if issued.date()!=today or len(rows)!=5: raise ValueError('UTC rollover or incomplete batch; retry')
    for r in rows:
        r['forecast_date']=issued.isoformat()
    return rows

def dry_run(config):
    for r in generate(config): print(json.dumps(r,allow_nan=False))
    print('Generated five current shadow forecasts. DRY RUN ONLY; no database writes.')

def main():
    p=argparse.ArgumentParser();p.add_argument('--config',default='shadow_candidates_v1.json');p.add_argument('--archive',default='phase3-feature-research.zip');p.add_argument('--mode',choices=['verify','dry_run'],default='verify');a=p.parse_args();c=load_config(a.config)
    if a.mode=='verify': verify(c,a.archive)
    else: dry_run(c)
if __name__=='__main__': main()
