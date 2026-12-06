"""Phase 9A: descriptive UTC-close cycle research; no trading or database access."""
import argparse
from pathlib import Path
import hashlib
import json
import pandas as pd

SOURCE = 'https://raw.githubusercontent.com/Maketocom/bitcoin-historical-returns/main/bitcoin_daily_prices.csv'
CREDIT = 'Maketo, https://maketo.com/bitcoin/historical-returns (CC BY 4.0)'
HORIZONS = (90, 180, 365, 730)

def load(source, as_of):
    raw = pd.read_csv(source)
    date, price = ('date', 'close_usd') if 'close_usd' in raw else ('date', 'close') if 'close' in raw else ('Date', 'Close')
    dates = pd.to_datetime(raw[date], utc=True, errors='raise').dt.tz_convert(None).dt.normalize()
    p = pd.Series(pd.to_numeric(raw[price], errors='raise').to_numpy(), index=dates, name='close').sort_index()
    p = p[p.index < pd.Timestamp(as_of)]
    if p.empty or p.index.has_duplicates or p.isna().any() or not ((p > 0) & (p < float('inf'))).all():
        raise ValueError('Invalid or duplicate price data')
    if not p.index.equals(pd.date_range(p.index.min(), p.index.max(), freq='D')):
        raise ValueError('Missing calendar days: no interpolation allowed')
    return p

def election(year):
    d = pd.Timestamp(year, 11, 2)
    return d + pd.Timedelta(days=(1-d.weekday()) % 7)

def study(p):
    rows = []
    for year in range(2010, p.index.max().year + 1):
        e = election(year)
        start, end = e-pd.Timedelta(days=90), e+pd.Timedelta(days=90)
        if e not in p.index: continue
        window = p.loc[start:end]
        full = start in p.index and end in p.index
        low = window.idxmin()
        row = dict(year=year, election_type='midterm' if year%4==2 else 'presidential' if year%4==0 else 'other year', anchor_date=e.date(), window_complete=full, observed_low_date=low.date(), observed_low_price=p[low], low_offset_days=(low-e).days, anchor_close=p[e], drawdown_at_anchor_pct=100*(p[e]/p.loc[:e].max()-1))
        for h in HORIZONS:
            target=e+pd.Timedelta(days=h)
            row[f'anchor_return_{h}d_pct']=100*(p[target]/p[e]-1) if target in p.index else None
        rows.append(row)
    return pd.DataFrame(rows)

def main():
    a=argparse.ArgumentParser(description=__doc__)
    a.add_argument('--source',default=SOURCE)
    a.add_argument('--as-of',default=pd.Timestamp.now(tz='UTC').strftime('%Y-%m-%d'),help='UTC day excluded from analysis')
    a.add_argument('--out',default='macro_cycle_results')
    args=a.parse_args()
    p=load(args.source,args.as_of)
    out=Path(args.out); out.mkdir(parents=True,exist_ok=True)
    results=study(p)
    snapshot=p.to_csv(index_label='date').encode()
    (out/'daily_close.csv').write_bytes(snapshot)
    results.to_csv(out/'election_windows.csv',index=False)
    meta=dict(source=args.source,credit=CREDIT if args.source==SOURCE else 'User supplied snapshot',first=str(p.index.min().date()),last=str(p.index.max().date()),rows=len(p),as_of=args.as_of,sha256=hashlib.sha256(snapshot).hexdigest(),method='Fixed +/-90 days around November Tuesday anchor; lows retrospective only; returns from anchor close; incomplete windows flagged; no trade simulation.')
    (out/'manifest.json').write_text(json.dumps(meta,indent=2))
    print(json.dumps(meta,indent=2)); print(results.to_string(index=False))

if __name__=='__main__': main()
