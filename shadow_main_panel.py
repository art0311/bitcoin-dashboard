"""Compact read-only view of saved experimental forecasts; no model fitting or writes."""
import numpy as np
import pandas as pd
import streamlit as st
import plotly.graph_objects as go
from html import escape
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


def _shadow_card(label, price, move, target, historical_direction):
    tone = "#159c59" if move > 0 else "#dc3447" if move < 0 else "#64748b"
    return (f'<div style="border:1px solid rgba(128,128,128,.24);border-left:5px solid {tone};'
            f'border-radius:12px;background:linear-gradient(125deg,{tone}14,transparent 90%);'
            'padding:13px 15px;min-height:124px;box-sizing:border-box;display:flex;flex-direction:column;gap:6px">'
            f'<div style="font-size:.76rem;font-weight:750;color:{tone};text-transform:uppercase">{escape(label)}</div>'
            f'<div style="font-size:clamp(1.2rem,1.7vw,1.85rem);font-weight:750;line-height:1.15;overflow-wrap:anywhere">${price:,.2f}</div>'
            f'<div style="font-size:.86rem;font-weight:650;color:{tone}">{move:+.2f}% vs recorded start</div>'
            f'<div style="font-size:.82rem;line-height:1.35">Target: {escape(target)}</div>'
            f'<div style="font-size:.79rem;line-height:1.35;opacity:.85">Past direction: {escape(historical_direction)}</div></div>')


def build_shadow_move_chart(latest):
    """Show saved candidate moves, in existing horizon order, without pooling horizons."""
    labels = [candidate_label(c) for c in latest.candidate_id]
    moves = [float(v) for v in latest.return_pct]
    if not moves or not all(np.isfinite(v) for v in moves):
        raise ValueError("Invalid saved candidate returns")
    custom = [[float(r.predicted_price), r.target_date.strftime("%Y-%m-%d %H:%M UTC")]
              for _, r in latest.iterrows()]
    colors = ["#159c59" if v > 0 else "#dc3447" if v < 0 else "#64748b" for v in moves]
    fig = go.Figure(go.Bar(x=moves, y=labels, orientation="h",
                           marker_color=colors, customdata=custom,
                           text=[f"{v:+.2f}%" for v in moves],
                           textposition="outside", cliponaxis=False,
                           hovertemplate="%{y}<br>Recorded target: $%{customdata[0]:,.2f}<br>"
                                         "%{customdata[1]}<br>Predicted move: %{x:+.2f}%<extra></extra>"))
    low, high = min(0.0, min(moves)), max(0.0, max(moves))
    pad = max(1.0, (high - low) * 0.28)
    fig.update_layout(height=max(210, 50 * len(moves) + 105),
                      margin={"l": 10, "r": 35, "t": 12, "b": 42}, showlegend=False,
                      bargap=.4, xaxis_title="Recorded forecast move from starting price",
                      hovermode="closest")
    fig.update_xaxes(range=[low-pad, high+pad], ticksuffix="%", zeroline=True,
                     zerolinewidth=1.2, zerolinecolor="#64748b")
    fig.update_yaxes(autorange="reversed", automargin=True)
    return fig


def render_shadow_main_panel(asset):
    if asset not in ('BTC-USD','ETH-USD'):
        return
    st.subheader('Optimized AI Forecasts — Experimental')
    st.caption('Saved research forecasts · not production-approved or calibrated trading signals.')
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
    start_price = float(latest.starting_price.iloc[0])
    st.markdown(f'**Starting price (completed candle): ${start_price:,.2f}**')
    try:
        chart = build_shadow_move_chart(latest)
    except (ValueError, TypeError, KeyError, OverflowError) as exc:
        st.warning(f'Saved candidate chart unavailable: {exc}')
        return
    for col, (_, r) in zip(st.columns(len(latest)), latest.iterrows()):
        info = HISTORICAL_EVIDENCE.get(r.candidate_id)
        direction = (f'{info["correct"]}/{info["n"]} ({100*info["correct"]/info["n"]:.1f}%)'
                     if info else 'Insufficient evidence')
        col.markdown(_shadow_card(candidate_label(r.candidate_id), float(r.predicted_price),
                                  float(r.return_pct), r.target_date.strftime('%Y-%m-%d %H:%M UTC'),
                                  direction), unsafe_allow_html=True)
    st.plotly_chart(chart, use_container_width=True,
                    config={"displayModeBar": False, "displaylogo": False})
    st.caption('Different horizons are separate saved estimates. Past direction counts are retrospective, not future probabilities.')

    with st.expander('Historical evidence & error ranges', expanded=False):
        evidence = []
        for _, r in latest.iterrows():
            bounds = historical_range(r.candidate_id, r.predicted_price, r.origin_date)
            info = HISTORICAL_EVIDENCE.get(r.candidate_id)
            evidence.append({
                'Candidate': candidate_label(r.candidate_id),
                'Historical direction': (f'{info["correct"]}/{info["n"]} ({100*info["correct"]/info["n"]:.1f}%)'
                                         if info else 'Insufficient evidence'),
                'Historical error range': (f'${bounds[0]:,.2f} – ${bounds[1]:,.2f}'
                                           if bounds else 'Insufficient evidence'),
            })
        st.dataframe(pd.DataFrame(evidence), hide_index=True, use_container_width=True)
        st.caption('Retrospective accuracy and error ranges are not future probabilities. '
                   'Calibrated confidence is not established. Freshness reflects saved records, not scheduler uptime.')
        st.caption('Open Shadow Performance in the sidebar for full history and matched performance comparisons.')
