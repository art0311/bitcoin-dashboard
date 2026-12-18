"""Phase 9L Step 1: read-only executive summary of existing BTC macro research.

Uses only the completed daily candles already loaded by Macro_Cycle_Intelligence.
No Supabase calls, schedules, trade instructions or changes to model thresholds.
The existing interactive BTC/ETH/DIS chart pages remain untouched.
"""
from __future__ import annotations

from html import escape
import numpy as np
import pandas as pd
import streamlit as st

from macro_exit_regime import build_regime_context
from macro_exit_transition import build_transition_audit
from macro_exit_bear_stages import build_bear_stages
from macro_exit_episode_research import build_early_episode_levels


PALETTE = {
    'green': ('#16a34a', '#dcfce7'),
    'amber': ('#ca8a04', '#fef9c3'),
    'orange': ('#ea580c', '#ffedd5'),
    'red': ('#dc2626', '#fee2e2'),
    'blue': ('#2563eb', '#dbeafe'),
    'grey': ('#64748b', '#f1f5f9'),
}


def _card(title: str, value: str, note: str, tone: str) -> None:
    color, _ = PALETTE[tone]
    # Values are escaped before insertion into HTML. No external assets or dependencies.
    st.markdown(
        '<div style="border:1px solid rgba(128,128,128,.25);border-top:4px solid '
        + color + ';border-radius:12px;padding:13px 15px;min-height:150px">'
        '<div style="font-size:.76rem;opacity:.75;font-weight:700;letter-spacing:.05em">'
        + escape(title.upper()) + '</div>'
        '<div style="font-size:1.18rem;font-weight:750;line-height:1.35;margin-top:9px;color:'
        + color + '">' + escape(value) + '</div>'
        '<div style="font-size:.79rem;opacity:.77;line-height:1.4;margin-top:8px">'
        + escape(note) + '</div></div>',
        unsafe_allow_html=True,
    )


def executive_snapshot(signals: pd.DataFrame, daily: pd.DataFrame, fresh: bool) -> dict:
    """Point-in-time executive values; never reads future returns or forecast outcomes."""
    if signals.empty or daily.empty:
        raise ValueError('Missing BTC daily candles or macro signals')
    last = signals.iloc[-1]
    required = ('early_confirmed', 'recovery_confirmed', 'recent_early', 'exit_confirmed')
    if any(key not in signals.columns for key in required):
        raise ValueError('Macro confirmation flags missing')

    accumulation = bool(last.early_confirmed)
    recovery = bool(last.recovery_confirmed and last.recent_early)
    exit_confirmed = bool(last.exit_confirmed)

    if exit_confirmed:
        primary = ('EXIT WATCH', 'orange', 'Legacy distribution/reversal conditions confirmed; not a sell instruction.')
    elif recovery:
        primary = ('RECOVERY SETUP', 'green', 'Legacy recovery conditions confirmed after prior accumulation.')
    elif accumulation:
        primary = ('ACCUMULATION ZONE', 'blue', 'Depressed technical conditions; bottom and recovery not confirmed.')
    else:
        primary = ('WAIT / MONITOR', 'grey', 'No new confirmed legacy accumulation, recovery or exit signal.')

    frame = build_early_episode_levels(build_bear_stages(build_transition_audit(build_regime_context(daily[['date','close']]))))
    level = int(frame.iloc[-1].step15_level)
    structure = {
        0: ('No new deterioration watch', 'grey', 'Not a statement that market risk is low.'),
        1: ('Early trend weakness', 'amber', 'Research warning; recoverable corrections are common.'),
        2: ('Bearish deterioration', 'orange', 'Sustained price weakness detected in the research model.'),
        3: ('Bearish structure confirmed', 'red', 'Longer-term bearish research conditions also satisfied.'),
    }[level]

    prices = pd.to_numeric(daily['close'], errors='coerce').tail(90)
    if prices.empty or prices.isna().any() or (prices<=0).any():
        raise ValueError('Invalid observed daily prices')
    price = float(prices.iloc[-1])
    low30 = float(prices.tail(30).min()) if len(prices)>=30 else np.nan
    high30 = float(prices.tail(30).max()) if len(prices)>=30 else np.nan
    low90 = float(prices.min()) if len(prices)>=90 else np.nan
    high90 = float(prices.max()) if len(prices)>=90 else np.nan

    return {
        'date': pd.Timestamp(last.date).strftime('%Y-%m-%d'),
        'fresh': bool(fresh),
        'price': price,
        'primary': primary,
        'structure': structure,
        'recovery': ('Recovery confirmed', 'green', 'Legacy technical confirmation only.') if recovery
                    else ('Not confirmed', 'grey', 'Live 30-day shadow classification not yet issued.'),
        'exit_risk': ('Legacy exit watch', 'orange', 'Experimental tier research is not a validated sell signal.')
                     if exit_confirmed else ('No confirmed exit', 'grey', 'Absence of confirmation does not establish safety.'),
        'low30': low30, 'high30': high30, 'low90': low90, 'high90': high90,
    }


def render_executive_overview(signals: pd.DataFrame, daily: pd.DataFrame, fresh: bool) -> None:
    """Compact summary above existing research; does not replace price/indicators."""
    st.subheader('Executive overview · BTC')
    try:
        v = executive_snapshot(signals, daily, fresh)
    except (ValueError, KeyError, TypeError, IndexError) as exc:
        st.warning(f'Executive overview unavailable: {exc}')
        return

    if not v['fresh']:
        st.warning('Historical candle only — all conditions below are stale, not live trading alerts.')
    st.caption(f"Source: completed BTC UTC candle {v['date']} · Technical research · No automatic trading")
    title, tone, detail = v['primary']
    color, _ = PALETTE[tone]
    st.markdown(
        '<div style="border-radius:14px;border:1px solid rgba(128,128,128,.3);'
        'border-left:6px solid '+color+';padding:15px 18px">'
        '<div style="font-size:.74rem;opacity:.7;font-weight:700">PRIMARY MARKET ASSESSMENT</div>'
        '<div style="font-size:1.55rem;font-weight:800;color:'+color+'">'+escape(title)+'</div>'
        '<div style="font-size:.87rem;opacity:.83">'+escape(detail)+'</div></div>',
        unsafe_allow_html=True,
    )
    cards=st.columns(3)
    for col, name, item in zip(cards, ('Market structure', 'Recovery confirmation', 'Cycle exit risk'),
                               (v['structure'], v['recovery'], v['exit_risk'])):
        with col:
            _card(name, item[0], item[2], item[1])
    st.markdown('**Observed BTC price references**')
    r = st.columns(4)
    for col, label, val in zip(r,
                               ('30d observed low', '30d observed high', '90d observed low', '90d observed high'),
                               (v['low30'],v['high30'],v['low90'],v['high90'])):
        col.metric(label, f'${val:,.0f}' if np.isfinite(val) else 'N/A')
    st.caption('These are historical closing-price reference levels, NOT the support/resistance calculations '
               'from the interactive BTC price dashboard. That dashboard and its indicators remain unchanged.')
    st.caption('All research-based statuses are descriptive, not validated probabilities or BUY/SELL orders. '
               'The prospective recovery-shadow job runs separately and must issue its own 30-day classification.')


def _self_test() -> None:
    # Independent of Streamlit UI and live data sources; verify chronology and state calculation.
    n=700
    vals=np.r_[np.linspace(150,300,380),np.linspace(300,190,n-380)]
    days=pd.date_range('2024-01-01',periods=n)
    d=pd.DataFrame({'date':days,'close':vals})
    s=pd.DataFrame({'date':days,'early_confirmed':False,'recovery_confirmed':False,
                    'recent_early':False,'exit_confirmed':False})
    a=executive_snapshot(s,d,True)
    assert a['primary'][0]=='WAIT / MONITOR'
    assert a['low30']<=a['price']<=a['high30']
    updated=d.copy();updated.loc[n-1,'close']=350
    b=executive_snapshot(s,updated,True)
    assert a['price']!=b['price']
    assert a['date']==b['date']
    print('Executive overview self-test passed')

if __name__=='__main__':
    _self_test()
