"""Compact read-only view of saved experimental forecasts; no model fitting or writes."""
import numpy as np
import pandas as pd
import streamlit as st
from pages.Shadow_Performance import (
    CANDIDATES, VERSION, SHADOW_FIELDS, read_pages, frame,
    candidate_label, historical_range, HISTORICAL_EVIDENCE,
)

@st.cache_data(ttl=120, show_spinner=False)
def load_recent_shadow(asset, earliest):
    return read_pages('forecast_shadow_predictions', {
        'asset': 'eq.' + asset, 'model_version': 'eq.' + VERSION,
        'origin_date': 'gte.' + earliest,
    }, SHADOW_FIELDS)


def latest_complete(rows, asset, now):
    """Return only an intact, valid per-asset batch from the frozen candidate set."""
    d = frame(rows)
    if d.empty:
        return None
    expected = {k for k, v in CANDIDATES.items() if v[0] == asset}
    d = d[d.asset.eq(asset) & d.model_version.eq(VERSION)]
    for _, g in d.sort_values('origin_date', ascending=False).groupby('origin_date', sort=False):
        if (len(g) == len(expected) and set(g.candidate_id) == expected
                and g.timing_valid.all() and g.forecast_date.nunique() == 1
                and g.forecast_date.le(now).all()
                and g.starting_price.nunique() == 1
                and np.isfinite(g[['starting_price','predicted_price']]).all().all()
                and g[['starting_price','predicted_price']].gt(0).all().all()):
            return g.sort_values(['horizon_days','candidate_id'])
    return None


def freshness(origin, now):
    expected = (now.normalize() - pd.Timedelta(days=1)).date()
    if origin == expected:
        return 'current', 'Latest completed UTC candle is represented.'
    # Final recovery dispatch at 14:40 UTC; allow 20 minutes for retries/runtime.
    if now < now.normalize() + pd.Timedelta(hours=15):
        return 'waiting', f'Awaiting the {expected} candle batch; scheduled recovery window is open.'
    return 'late', f'Expected origin {expected} is missing after the usual recovery window.'


def render_shadow_main_panel(asset):
    if asset not in ('BTC-USD','ETH-USD'):
        return
    st.subheader('🧪 Optimized AI Forecasts — Experimental')
    st.caption('Saved shadow predictions only · Independent of chart time range · Not production-approved or calibrated trading signals.')
    now = pd.Timestamp.now(tz='UTC')
    try:
        rows, capped = load_recent_shadow(asset, str((now.normalize()-pd.Timedelta(days=7)).date()))
        latest = latest_complete(rows, asset, now)
    except Exception:
        st.warning('Saved optimized forecasts could not be retrieved. Existing production forecasts are unaffected.')
        return
    if capped:
        st.warning('History retrieval reached its safety limit; latest batch cannot be guaranteed.')
        return
    if latest is None:
        st.info('No complete saved optimized batch in the last seven UTC days.')
        return
    origin = pd.Timestamp(latest.origin_date.iloc[0]).date()
    issue = latest.forecast_date.iloc[0]
    state, message = freshness(origin, now)
    if state == 'current': st.caption('🟢 ' + message)
    elif state == 'waiting': st.info('🟡 ' + message)
    else: st.warning('🔴 ' + message)
    st.caption(f'Origin candle: {origin} · Issued: {issue:%Y-%m-%d %H:%M UTC} · Issuance delay: {latest.delay_hours.iloc[0]:.1f}h')
    st.markdown(f'**Starting price (completed candle): ${latest.starting_price.iloc[0]:,.2f}**')
    for col, (_, r) in zip(st.columns(len(latest)), latest.iterrows()):
        move = r.return_pct
        icon = '🟢' if move > 0 else '🔴' if move < 0 else '🟡'
        col.metric(candidate_label(r.candidate_id), f'${r.predicted_price:,.2f}', f'{move:+.2f}%')
        col.caption(f'{icon} Target close: {r.target_date:%Y-%m-%d %H:%M UTC}')
        bounds = historical_range(r.candidate_id, r.predicted_price, r.origin_date)
        if bounds:
            col.caption(f'Historical error range: ${bounds[0]:,.2f} – ${bounds[1]:,.2f}')
        else:
            col.caption('Historical range: insufficient evidence')
        info = HISTORICAL_EVIDENCE.get(r.candidate_id)
        if info:
            col.caption(f'Historical direction: {info["correct"]}/{info["n"]} ({100*info["correct"]/info["n"]:.1f}%)')
    st.caption('Historical ranges and accuracy are retrospective, not future probabilities. Calibrated confidence is not established. Freshness reflects saved records, not scheduler uptime.')
    st.caption('Open Shadow Performance in the sidebar for full history, visual ranges and matched performance comparisons.')
