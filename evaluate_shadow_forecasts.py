"""Evaluate only matured shadow forecasts; never overwrite an existing outcome."""
import argparse
from datetime import datetime, timedelta, timezone
from collections import defaultdict
import math
from shadow_forecast_storage import request, utc, VERSION, EXPECTED

LIMIT = 500

def fetch_closes(asset, days, now):
    import pandas as pd
    import yfinance as yf
    raw = yf.download(asset, start=min(days).isoformat(),
                      end=(max(days)+timedelta(days=1)).isoformat(),
                      interval='1d', auto_adjust=True, progress=False, threads=False)
    if raw is None or raw.empty:
        return {}
    if isinstance(raw.columns, pd.MultiIndex):
        raw.columns = raw.columns.get_level_values(0)
    if 'Close' not in raw or not raw.columns.is_unique:
        raise ValueError('Ambiguous or missing Close column')
    result = {}; seen = set()
    for stamp, value in zip(pd.to_datetime(raw.index, utc=True), raw['Close']):
        day = stamp.date()
        if day not in days or day >= now.date(): continue
        if day in seen: raise ValueError('Duplicate daily candle')
        seen.add(day)
        price = float(value)
        if math.isfinite(price) and price > 0: result[day] = price
    return result

def evaluate(mode='dry_run', confirmed=False, now=None):
    if mode not in ('dry_run','save') or (mode=='save' and not confirmed):
        raise ValueError('Save requires explicit write authorization')
    now = (now or datetime.now(timezone.utc)).astimezone(timezone.utc)
    rows = request('GET', {'select':'id,candidate_id,asset,horizon_days,origin_date,target_date,actual_price,evaluated_at,model_version',
        'model_version':'eq.'+VERSION,'actual_price':'is.null','evaluated_at':'is.null',
        'target_date':'lte.'+now.isoformat(),'order':'target_date.asc,id.asc','limit':str(LIMIT)})
    if not isinstance(rows,list): raise ValueError('Unexpected database response')
    targets = defaultdict(set); work = []; ids = set()
    for row in rows:
        target = utc(row['target_date']); day = target.date()-timedelta(days=1)
        origin = datetime.strptime(row['origin_date'],'%Y-%m-%d').date()
        if (row['candidate_id'],row['asset'],row['horizon_days']) not in EXPECTED or row['model_version'] != VERSION or row['actual_price'] is not None or row['evaluated_at'] is not None:
            raise ValueError('Unexpected shadow row')
        if target.time()!=datetime.min.time() or target>now or day>=now.date() or day!=origin+timedelta(days=row['horizon_days']):
            raise ValueError('Invalid or unmatured target')
        if type(row['id']) is not int or row['id'] in ids: raise ValueError('Invalid or duplicate row ID')
        ids.add(row['id']); targets[row['asset']].add(day); work.append((row,day))
    prices = {asset:fetch_closes(asset,days,now) for asset,days in targets.items()}
    saved=missing=skipped=eligible=0
    for row,day in work:
        price=prices[row['asset']].get(day)
        if price is None:
            missing+=1; continue
        if not math.isfinite(price) or price<=0: raise ValueError('Invalid actual close')
        eligible+=1
        if mode=='save':
            updated=request('PATCH',{'id':'eq.'+str(row['id']),'model_version':'eq.'+VERSION,
                'actual_price':'is.null','evaluated_at':'is.null','select':'id,actual_price,evaluated_at'},
                {'actual_price':price,'evaluated_at':datetime.now(timezone.utc).isoformat()})
            if updated == []: skipped+=1; continue
            if not isinstance(updated,list) or len(updated)!=1 or updated[0]['id']!=row['id']:
                raise RuntimeError('Unexpected update response; inspect database before retry')
            saved+=1
        print(f"{row['candidate_id']} | #{row['id']} | candle {day} | actual ${price:,.2f} | {'SAVED' if mode=='save' else 'DRY RUN'}")
    print(f'Shadow evaluation summary: {len(rows)} due; {eligible} eligible; {saved} saved; {missing} missing closes; {skipped} already evaluated.')
    if mode=='dry_run': print('DRY RUN: database reads only; no updates.')
    if len(rows)==LIMIT: print('Batch limit reached; rerun for remaining records.')
    return len(rows),saved,missing,skipped

if __name__=='__main__':
    p=argparse.ArgumentParser(); p.add_argument('--mode',choices=['dry_run','save'],default='dry_run'); p.add_argument('--confirm-write',action='store_true'); a=p.parse_args()
    evaluate(a.mode,a.confirm_write)
