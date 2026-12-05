"""Atomic, insert-only storage for the five frozen shadow candidates."""
import argparse
import json
import math
import os
from datetime import date, datetime, timedelta, timezone
from urllib.parse import urlencode
from urllib.request import Request, urlopen
from urllib.error import HTTPError, URLError

TABLE = 'forecast_shadow_predictions'
VERSION = 'shadow-research-v1'
EXPECTED = {
    ('btc60-v1-forest', 'BTC-USD', 60),
    ('btc60-v1-boosting', 'BTC-USD', 60),
    ('btc7-v2-extra', 'BTC-USD', 7),
    ('eth30-v2-forest', 'ETH-USD', 30),
    ('eth60-v2-forest', 'ETH-USD', 60),
}
FIELDS = {'candidate_id','asset','horizon_days','model_version','origin_date','target_date','starting_price','predicted_price','predicted_return','eligible_training_rows','forecast_date'}

def utc(value):
    dt = datetime.fromisoformat(value)
    if dt.tzinfo is None: raise ValueError('Missing timestamp timezone')
    return dt.astimezone(timezone.utc)

def validate(rows, origin, now):
    if len(rows)!=5 or {(r['candidate_id'],r['asset'],r['horizon_days']) for r in rows}!=EXPECTED:
        raise ValueError('Incomplete or unexpected candidate batch')
    stamps=set(); prices={}
    for r in rows:
        if set(r)!=FIELDS or r['model_version']!=VERSION or date.fromisoformat(r['origin_date'])!=origin:
            raise ValueError('Unexpected fields, version or origin')
        issued=utc(r['forecast_date']); target=utc(r['target_date'])
        if target!=datetime.combine(origin+timedelta(days=r['horizon_days']+1),datetime.min.time(),timezone.utc):
            raise ValueError('Incorrect target date')
        if issued.date()!=origin+timedelta(days=1) or issued>now or issued>=target:
            raise ValueError('Invalid issuance timestamp; no backfill permitted')
        stamps.add(issued)
        a,b,p=(float(r[k]) for k in ('starting_price','predicted_price','predicted_return'))
        if not all(map(math.isfinite,(a,b,p))) or min(a,b)<=0 or p<=-1 or not math.isclose(b,a*(1+p),rel_tol=1e-10):
            raise ValueError('Invalid prices or return')
        if type(r['eligible_training_rows']) is not int or r['eligible_training_rows']<180:
            raise ValueError('Invalid training count')
        if prices.setdefault(r['asset'],a)!=a: raise ValueError('Inconsistent starting price')
    if len(stamps)!=1: raise ValueError('Multiple issuance timestamps')

def request(method, query=None, rows=None):
    url=os.environ.get('SUPABASE_URL','').rstrip('/')
    key=os.environ.get('SUPABASE_KEY','')
    if not url.startswith('https://') or not key: raise RuntimeError('Missing or invalid Supabase credentials')
    headers={'apikey':key,'Accept':'application/json'}
    if key.startswith('eyJ'): headers['Authorization']='Bearer '+key
    if rows is not None: headers.update({'Content-Type':'application/json','Prefer':'return=representation'})
    endpoint=f'{url}/rest/v1/{TABLE}'+('?' + urlencode(query) if query else '')
    try:
        with urlopen(Request(endpoint,headers=headers,method=method,data=json.dumps(rows,allow_nan=False).encode() if rows is not None else None),timeout=30) as response:
            return json.loads(response.read())
    except HTTPError as e:
        raise RuntimeError(f'Shadow database HTTP {e.code}; no automatic overwrite or merge') from None
    except (URLError,TimeoutError):
        raise RuntimeError('Shadow database unavailable; rerun to reconcile batch status') from None

def existing(origin):
    rows=request('GET',{'select':','.join(sorted(FIELDS)), 'origin_date':'eq.'+origin.isoformat(),'model_version':'eq.'+VERSION,'limit':'6'})
    if not isinstance(rows,list): raise RuntimeError('Unexpected database response')
    if rows:
        validate(rows,origin,datetime.now(timezone.utc))
    return rows

def run(mode,confirmed,config_path):
    if mode=='save' and not confirmed: raise ValueError('Save requires explicit write authorization')
    import shadow_forecast_job as engine
    config=engine.load_config(config_path)
    origin=datetime.now(timezone.utc).date()-timedelta(days=1)
    if mode=='save' and existing(origin):
        print('Complete five-record shadow batch already exists; skipping. No writes.'); return
    rows=engine.generate(config)
    validate(rows,origin,datetime.now(timezone.utc))
    for r in rows: print(json.dumps(r,allow_nan=False))
    if mode=='dry_run':
        print('DRY RUN: five forecasts validated. No database requests or writes.'); return
    if datetime.now(timezone.utc).date()!=origin+timedelta(days=1): raise ValueError('UTC rollover; retry')
    # No upsert, no conflict ignore, one POST for all five rows.
    inserted=request('POST',{'select':','.join(sorted(FIELDS))},rows)
    validate(inserted,origin,datetime.now(timezone.utc))
    print('Database writes: five shadow forecasts inserted in one batch.')

if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--mode',choices=['dry_run','save'],default='dry_run')
    parser.add_argument('--confirm-write',action='store_true')
    parser.add_argument('--config',default='shadow_candidates_v1.json')
    args=parser.parse_args()
    run(args.mode,args.confirm_write,args.config)
