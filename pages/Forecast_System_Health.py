"""Read-only forecast database health. No scheduler API calls or writes."""
from datetime import date, timedelta
from collections import Counter
import numpy as np
import pandas as pd
import streamlit as st
from pages.Shadow_Performance import (read_pages, frame, CANDIDATES, MODELS,
    VERSION, PROD_VERSION, SHADOW_FIELDS, PROD_FIELDS)

SHADOW_START = date(2026, 12, 5)  # first genuine issuance UTC day
HORIZONS = (1, 7, 30, 60)

@st.cache_data(ttl=120, show_spinner=False)
def retrieve(shadow, first):
    table = 'forecast_shadow_predictions' if shadow else 'forecast_predictions'
    version = VERSION if shadow else PROD_VERSION
    field = 'origin_date' if shadow else 'forecast_date'
    cutoff = str(first-timedelta(days=1)) if shadow else str(first)+'T00:00:00Z'
    return read_pages(table, {'model_version':'eq.'+version, field:'gte.'+cutoff},
                      SHADOW_FIELDS if shadow else PROD_FIELDS)

def expected_keys(shadow, asset):
    if shadow:
        return {(k,v[1]) for k,v in CANDIDATES.items() if v[0]==asset+'-USD'}
    return {(m,h) for m in MODELS for h in HORIZONS}

def summarize(rows, shadow, first, now):
    d=frame(rows, shadow)
    d['day'] = (pd.to_datetime(d.origin_date,errors='coerce').dt.date.map(
        lambda x: x+timedelta(days=1) if pd.notna(x) else None) if shadow
        else d.forecast_date.dt.date)
    d['short_asset'] = d.asset.str.replace('-USD','',regex=False)
    today=now.date(); results=[]
    for day in pd.date_range(first,today).date:
        if shadow and day<SHADOW_START: continue
        for asset in ('BTC','ETH'):
            g=d[d.day.eq(day)&d.short_asset.eq(asset)]
            expected=expected_keys(shadow,asset)
            keys=list(zip(g.candidate_id if shadow else g.model,g.horizon_days))
            counts=Counter(keys); duplicates=sum(n-1 for n in counts.values())
            invalid=(~(g.timing_valid & g.forecast_date.le(now) &
                g.forecast_date.dt.date.eq(day) &
                g.origin_date_calc.eq(day-timedelta(days=1)) &
                np.isfinite(g[['starting_price','predicted_price']]).all(axis=1) &
                g[['starting_price','predicted_price']].gt(0).all(axis=1))).sum()
            complete=(set(keys)==expected and not duplicates and not invalid and
                      g.forecast_date.nunique()==1 and g.starting_price.nunique()==1)
            if complete: status='Complete'
            elif len(g): status='Integrity issue'
            elif day==today and now<now.normalize()+pd.Timedelta(hours=15): status='Awaiting batch'
            else: status='Missing'
            results.append({'UTC issuance day':str(day),'System':'Shadow' if shadow else 'Production',
                'Asset':asset,'Records':len(g),'Expected':len(expected),'Status':status,
                'Duplicate rows':duplicates,'Invalid rows':int(invalid),
                'Missing keys':len(expected-set(keys)),'Unexpected keys':len(set(keys)-expected),
                'Issuances':g.forecast_date.nunique(),
                'Delay h':round(float(g.delay_hours.max()),2) if len(g) else None})
    # Evaluation grace uses the usual final recovery window plus 20–30 minutes.
    due=d.target_date.le(now)
    overdue=d.target_date.add(pd.Timedelta(hours=15)).le(now)&~d.evaluated
    metrics={'duplicates':sum(r['Duplicate rows'] for r in results),
             'overdue':int(overdue.sum()),'due_pending':int((due&~d.evaluated).sum()),
             'unassigned':int((d.day.isna()|~d.short_asset.isin(['BTC','ETH'])|d.day.gt(today)).sum()),
             'latest_issue':d.forecast_date.max()}
    return pd.DataFrame(results), metrics

def main():
    st.set_page_config(page_title='Forecast System Health',layout='wide')
    st.title('🛡️ Forecast System Health')
    st.caption('Read-only Supabase inspection · UTC · Current model versions only · Not GitHub or cron-job.org uptime monitoring')
    days=st.selectbox('History window (UTC issuance days)',[7,14,30,90],index=1)
    if st.button('Refresh system health'): retrieve.clear()
    now=pd.Timestamp.now(tz='UTC'); first=now.date()-timedelta(days=days-1)
    st.caption(f'Checked {now:%Y-%m-%d %H:%M UTC} · database results cached up to 2 minutes. Shadow history starts {SHADOW_START}.')
    tables=[]
    for shadow in (False,True):
        name='Shadow' if shadow else 'Production'
        st.subheader(name+' forecast health')
        try:
            rows,capped=retrieve(shadow,first)
            if capped: raise RuntimeError('Retrieval safety limit reached')
            report,m=summarize(rows,shadow,first,now)
        except Exception:
            st.error(name+' health unavailable — database retrieval or validation failed. No healthy status inferred.')
            continue
        current=report[report['UTC issuance day'].eq(str(now.date()))]
        cols=st.columns(4)
        cols[0].metric('Latest UTC batch',f"{current.Records.sum()}/{current.Expected.sum()}")
        cols[1].metric('Duplicate rows (window)',m['duplicates'])
        cols[2].metric('Overdue outcomes (window)',m['overdue'])
        cols[3].metric('Due, not evaluated (window)',m['due_pending'])
        for _,r in current.iterrows():
            icon={'Complete':'🟢','Awaiting batch':'🟡','Integrity issue':'🔴','Missing':'🔴'}[r.Status]
            st.write(f"{icon} {r.Asset}: {r.Status} — {r.Records}/{r.Expected}")
        if m['unassigned']: st.warning(f"{m['unassigned']} retrieved records have invalid or unexpected dates/assets; inspect source records.")
        if pd.notna(m['latest_issue']): st.caption(f"Latest recorded issuance: {m['latest_issue']:%Y-%m-%d %H:%M UTC}")
        tables.append(report)
    st.caption('Missing current-day batches are marked awaiting until 15:00 UTC. Outcomes become overdue 15 hours after target close. Counts cover the selected issuance window only; older unresolved outcomes are not included.')
    if tables:
        history=pd.concat(tables,ignore_index=True)
        st.subheader('Daily batch integrity')
        st.caption('Complete requires exact model/horizon keys, one issuance timestamp, consistent starting price and valid timing/prices. Dates before shadow launch are excluded.')
        pivot=history.pivot(index='UTC issuance day',columns=['System','Asset'],values='Status').sort_index(ascending=False)
        st.dataframe(pivot.replace({'Complete':'🟢 Complete','Missing':'🔴 Missing','Integrity issue':'🔴 Integrity issue','Awaiting batch':'🟡 Awaiting batch'}).fillna('—'),use_container_width=True)
        with st.expander('Detailed daily diagnostics'):
            st.dataframe(history.sort_values('UTC issuance day',ascending=False),hide_index=True,use_container_width=True)
            st.download_button('Download health diagnostics CSV',history.to_csv(index=False).encode(),'forecast_health.csv','text/csv')

if __name__=='__main__':
    main()
