"""V3 research-only meta-forecast replay on verified V2 out-of-fold predictions.
No network, database, or fitting of the underlying models. All adaptive state uses
strictly earlier matured forecast outcomes. Historical results are exploratory.
"""
import argparse, csv, hashlib, io, json, math, statistics, zipfile
from pathlib import Path
from collections import defaultdict

HORIZONS=(1,7,30,60)
BASE=('no_change','original_ridge','original_forest','price_candidate')
METHODS=('equal_ensemble','adaptive_global','adaptive_regime')
MIN_CAL=20
MIN_BIN=8
MIN_INTERVAL=20
THRESHOLD=.60

def sha(b): return hashlib.sha256(b).hexdigest()
def read_rows(z,name): return list(csv.DictReader(io.StringIO(z.read(name).decode('utf-8'))))
def number(s): return float(s) if s not in ('',None) else None
def mean(xs): return statistics.fmean(xs) if xs else None
def err(p,a): return abs(p-a)/(1+a)
def write_csv(path, rows):
    if not rows: raise ValueError(f'No rows for {path}')
    keys=list(dict.fromkeys(k for r in rows for k in r))
    with path.open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=keys); w.writeheader(); w.writerows(rows)

def load(path):
    parts={}; commits=set(); inputs=set(); hashes=0
    with zipfile.ZipFile(path) as z:
        status=json.loads(z.read('status.json'))
        if not status['complete'] or not status['research_only']: raise ValueError('V2 incomplete or not research-only')
        for asset in ('BTC','ETH'):
            for h in HORIZONS:
                prefix=f'{asset}-{h}/'; m=json.loads(z.read(prefix+'manifest.json'))
                if (m['asset'],m['horizon'],m['smoke'])!=(asset,h,False) or m['level']!='thorough': raise ValueError('Wrong V2 partition')
                for name,digest in m['hashes'].items():
                    if sha(z.read(prefix+name))!=digest: raise ValueError('Hash mismatch: '+prefix+name)
                    hashes+=1
                commits.add(m['optimizer_commit']); inputs.add(m['input_sha256'])
                grouped={}
                for r in read_rows(z,prefix+'predictions.csv'):
                    from datetime import date
                    if r['asset']!=asset or int(r['horizon'])!=h or (date.fromisoformat(r['target'])-date.fromisoformat(r['origin'])).days!=h or int(r['fold'])!=int(r['origin'][:4]): raise ValueError('Invalid dates/partition')
                    a=float(r['actual_return']); key=r['origin']; p=number(r['predicted_return']); d=number(r['direction_up']); q=number(r['probability_up'])
                    if not math.isfinite(a) or a<=-1 or (p is not None and (not math.isfinite(p) or p<=-1)) or (d is not None and d not in (0,1)) or (q is not None and not 0<=q<=1): raise ValueError('Invalid values')
                    x=grouped.setdefault(key,dict(origin=key,target=r['target'],regime=r['regime'],fold=int(r['fold']),actual=a,models={}))
                    if (x['target'],x['regime'],x['actual'])!=(r['target'],r['regime'],a) or r['model'] in x['models']: raise ValueError('Misalignment/duplicate')
                    x['models'][r['model']]=(p,d,q)
                items=sorted(grouped.values(),key=lambda x:x['origin'])
                required=set(BASE)|{'momentum','direction_candidate','majority_direction'}
                for x in items:
                    if not required<=x['models'].keys() or any(x['models'][n][0] is None for n in BASE): raise ValueError('Missing base predictions')
                parts[asset,h]=items
    if len(commits)!=1 or len(inputs)!=1: raise ValueError('Mixed provenance')
    return parts,dict(v2_commits=sorted(commits),frozen_data_hashes=sorted(inputs),verified_hashes=hashes)

def weights(history, regime=None):
    # Regularized inverse relative error, with a fixed prior toward equal weights.
    if not history: return [1/len(BASE)]*len(BASE)
    scale=max(mean([err(0,x['actual']) for x in history]),1e-8)
    losses=[mean([err(x['models'][n][0],x['actual']) for x in history]) for n in BASE]
    if regime is not None:
        subset=[x for x in history if x['regime']==regime]
        if subset:
            k=len(subset); losses=[(12*g+k*mean([err(x['models'][n][0],x['actual']) for x in subset]))/(12+k) for n,g in zip(BASE,losses)]
    raw=[1/(.25+l/scale) for l in losses]; total=sum(raw)
    return [.25/len(BASE)+.75*w/total for w in raw]

def bucket(x):
    _,d,q=x['models']['direction_candidate']
    if q is None: return ('binary',int(d))
    return ('probability',min(3,int(q*4)))

def calibrate(x,history):
    # Empirical calibration of archived direction outputs, not a probability guarantee.
    if len(history)<MIN_CAL: return None,0
    same=[v for v in history if bucket(v)==bucket(x)]
    if len(same)<MIN_BIN: return None,len(same)
    prior=(1+sum(v['actual']>0 for v in history))/(2+len(history))
    return (sum(v['actual']>0 for v in same)+8*prior)/(len(same)+8),len(same)

def interval(p, history):
    # Symmetric empirical return residual band, using past issued ensemble errors.
    if len(history)<MIN_INTERVAL: return None,None
    residuals=sorted(abs(v['actual']-v['predicted_return']) for v in history)
    k=min(len(residuals),math.ceil(.8*(len(residuals)+1)))
    width=residuals[k-1]; return max(-1,p-width),p+width

def replay(items,asset,h):
    out=[]; prior=[]; issued=[]
    for x in items:
        origin=x['origin']; matured=[v for v in prior if v['target']<origin]
        past_issued=[v for v in issued if v['target']<origin]
        common=dict(asset=asset,horizon=h,origin=origin,target=x['target'],fold=x['fold'],regime=x['regime'],actual_return=x['actual'],matured_history=len(matured),evaluation=x['fold']>=2025)
        for name in BASE+('momentum','v1_frozen_forest','v1_frozen_boosting'):
            if name in x['models']:
                p,d,q=x['models'][name]; out.append(dict(common,model=name,predicted_return=p,direction_up=d,probability_up=q))
        for name in ('direction_candidate','majority_direction'):
            p,d,q=x['models'][name]; out.append(dict(common,model=name,predicted_return=p,direction_up=d,probability_up=q))
        for name,w in zip(METHODS,([1/len(BASE)]*len(BASE),weights(matured),weights(matured,x['regime']))):
            p=sum(wi*x['models'][n][0] for wi,n in zip(w,BASE))
            lo,hi=interval(p,[v for v in past_issued if v['model']==name])
            row=dict(common,model=name,predicted_return=p,direction_up=int(p>0) if p!=0 else None,lower_return=lo,upper_return=hi,weights=json.dumps(dict(zip(BASE,w)),sort_keys=True))
            out.append(row); issued.append(dict(row,actual=x['actual']))
        q,n=calibrate(x,matured); d=None if q is None or 1-THRESHOLD<q<THRESHOLD else int(q>=THRESHOLD)
        out.append(dict(common,model='calibrated_abstain',probability_up=q,direction_up=d,calibration_bin_count=n,signal='neutral' if d is None else ('bullish' if d else 'bearish')))
        prior.append(x)
    return out

def summarize(rows):
    groups=defaultdict(list)
    for r in rows:
        if not r['evaluation']: continue
        for scope in ('all',str(r['fold']),r['regime']): groups[r['asset'],r['horizon'],scope,r['model']].append(r)
    out=[]
    for (asset,h,scope,model),g in sorted(groups.items()):
        p=[r for r in g if r.get('predicted_return') is not None]; d=[r for r in g if r.get('direction_up') is not None]; q=[r for r in g if r.get('probability_up') is not None]; b=[r for r in g if r.get('lower_return') is not None]
        pe=mean([err(r['predicted_return'],r['actual_return']) for r in p]); base=mean([err(0,r['actual_return']) for r in p]);
        out.append(dict(asset=asset,horizon=h,scope=scope,model=model,tests=len(g),price_error_pct=None if pe is None else 100*pe,skill_pct=None if not base else 100*(1-pe/base),direction_calls=len(d),direction_coverage_pct=100*len(d)/len(g),direction_accuracy_pct=None if not d else 100*mean([r['direction_up']==int(r['actual_return']>0) for r in d]),probability_tests=len(q),brier_score=mean([(r['probability_up']-int(r['actual_return']>0))**2 for r in q]),interval_tests=len(b),interval_coverage_pct=None if not b else 100*mean([r['lower_return']<=r['actual_return']<=r['upper_return'] for r in b]),mean_interval_width_pp=None if not b else 100*mean([r['upper_return']-r['lower_return'] for r in b])))
    return out

def main():
    ap=argparse.ArgumentParser(); ap.add_argument('--input',default='phase3-automated-optimization-v2.zip'); ap.add_argument('--output',default='results-v3'); args=ap.parse_args()
    parts,provenance=load(args.input); rows=[]
    for (asset,h),items in parts.items():
        result=replay(items,asset,h)
        # Verify that appending future rows never changes earlier issued predictions.
        mid=len(items)//2; prefix=replay(items[:mid],asset,h)
        if prefix!=result[:len(prefix)]: raise ValueError('Prefix invariance failed')
        rows.extend(result)
    out=Path(args.output); out.mkdir(parents=True,exist_ok=True)
    write_csv(out/'predictions.csv',rows); write_csv(out/'summary.csv',summarize(rows))
    policy=dict(base_models=BASE,ensemble_methods=METHODS,regime_prior_observations=12,weight_equal_prior=.25,min_calibration_history=MIN_CAL,min_calibration_bin=MIN_BIN,directional_threshold=THRESHOLD,min_interval_history=MIN_INTERVAL,nominal_interval=.8,initial_warmup='2024',evaluation_years=[2025,2026],maturity_rule='target strictly before origin',prospective_validation_required=True)
    (out/'research_policy.json').write_text(json.dumps(policy,indent=2))
    manifest=dict(**provenance,input_sha256=sha(Path(args.input).read_bytes()),partitions=len(parts),prefix_checks=len(parts),origin_counts={f'{a}-{h}':len(v) for (a,h),v in parts.items()},research_only=True,production_eligible=False,limitations=['Archived V2 predictions, not fresh underlying fits','Historical data previously explored','Empirical probability and interval estimates are uncalibrated for future markets','V1 BTC60 fixed comparisons are retrospective only','No deployable V2 model frozen; fold-specific selection varies'],hashes={p.name:sha(p.read_bytes()) for p in out.iterdir() if p.is_file() and p.name!='manifest.json'})
    (out/'manifest.json').write_text(json.dumps(manifest,indent=2)); print(json.dumps(manifest,indent=2))
if __name__=='__main__': main()
