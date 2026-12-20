"""Read-only Phase 9J staged signals, concise decision overview, and robustness research."""
from pathlib import Path
from io import BytesIO
import os
import json
from urllib.request import Request, urlopen
from urllib.parse import urlencode
from urllib.error import HTTPError, URLError
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st
from macro_cycle_live import refresh, current_forecasts
from macro_exit_intelligence import build_exit_risk
from macro_exit_validation import evaluate_exit_history
from macro_exit_early_warning import build_early_top_watch, evaluate_early_top_watch
from macro_exit_model_comparison import build_candidate_comparison, evaluate_candidate_comparison, MODEL_NAMES
from macro_exit_confirmation import build_confirmations, evaluate_confirmations, CONFIRMATION_NAMES
from macro_exit_structure import build_structure_candidates, evaluate_structure_candidates, STRUCTURE_NAMES
from macro_exit_outcomes import evaluate_warning_outcomes, CANDIDATES as STEP7_CANDIDATES
from macro_exit_robustness import build_robustness_grid, score_robustness, chronological_holdouts
from macro_exit_adaptive import build_adaptive_watches, evaluate_adaptive_watches, TIERS as STEP9_TIERS, TIER_COLORS as STEP9_COLORS
from macro_exit_escalation import evaluate_escalation, latest_transition_history
from macro_exit_decision_quality import evaluate_activation_quality, illustrative_30d_cash_comparison
from macro_exit_regime import build_regime_context, evaluate_regime_activations, regime_histories, REGIME_COLORS
from macro_exit_transition import (build_transition_audit, bearish_audit_table,
                                   transition_event_study, TRANSITION_COLORS)
from macro_exit_bear_stages import (build_bear_stages, current_stage_audit,
                                    stage_event_study, STAGE_COLORS)
from macro_exit_episode_research import (build_early_episode_levels, latest_conditions,
                                         completed_cycle_episodes, LEVEL_COLORS)
from macro_exit_episode_outcomes import evaluate_first_warning_paths, episode_paths
from macro_exit_recovery_intelligence import checkpoint_observations
from macro_exit_recovery_validation import evaluate_recovery_checkpoint_timing, test_step17_consistency
from macro_exit_recovery_balance import evaluate_recovery_balance
from macro_exit_recovery_step20 import evaluate_step20
from macro_exit_recovery_step21 import evaluate_step21
from macro_executive_overview import render_executive_overview, render_executive_research
from macro_adaptive_timing import render_adaptive_timing
from macro_forecast_revision_audit import render_forecast_revision_audit
from macro_adaptive_ledger_view import render_adaptive_ledger
from macro_evidence_revision_step8 import render_evidence_revision
from macro_revision_validation_step9 import render_revision_validation

DATA = Path(__file__).resolve().parents[1] / 'macro_cycle_data'

@st.cache_data
def read(name):
    return pd.read_csv(DATA / (name + '.csv'))

CONFIGS = {'Original': (0,36,1,1), 'Highest historical growth': (90,36,1,3), 'Most consistent minimum return': (0,33,1,3)}

@st.cache_data(ttl=900, show_spinner=False)
def refreshed(history, utc_day):
    # utc_day is deliberately part of the cache key: a new UTC day must
    # never reuse the previous day's completed-candle lookup.
    return refresh(history, through_now=True)

@st.cache_data(ttl=900, show_spinner=False)
def forecasts(d):
    return current_forecasts(d)

def select_config(df, config):
    keys = ['delay','exit_months','buy_tranches','sell_tranches']
    return df.loc[(df[keys] == pd.Series(config,index=keys)).all(axis=1)].copy()

def score_band(v):
    if v > 80: return 'Very strong'
    if v > 60: return 'Strong'
    if v > 40: return 'Moderate'
    if v > 20: return 'Weak'
    return 'Very weak'


RULES = {
    'Buy and hold':'Buy once at the start; keep BTC until the end.',
    'DCA 12 months':'Invest initial cash in 12 monthly installments; then hold.',
    'Calendar cycle':'Buy after midterm; exit 1,095 days after the midterm signal.',
    'Accumulation / distribution':'Enter at accumulation >=70; exit at distribution >=70.',
    'Technical AI':'Hold BTC when archived 365-day technical Forest forecast is positive; otherwise cash.',
    'Cycle-aware AI':'Hold BTC when archived 365-day cycle-aware Forest forecast is positive; otherwise cash.',
    'Hybrid':'Enter when accumulation >=70 and cycle-aware AI is positive; exit when distribution >=70 or AI is negative.'
}
COLORS = dict(zip(RULES, ['#1764ab','#56a5dc','#d97706','#db2777','#0d9488','#16a34a','#8b5cf6']))

def replay_ledger(prices, trades, start, end, capital):
    """Reconstruct archived fills, not new signals; capital scales the original $10k simulation."""
    px=prices.loc[prices.date.between(pd.Timestamp(start),pd.Timestamp(end)),['date','close']].copy().sort_values('date')
    if px.empty or px.date.duplicated().any() or not px.date.diff().dropna().eq(pd.Timedelta(days=1)).all():
        raise ValueError('Incomplete archived price history')
    t=trades.copy(); t['date']=pd.to_datetime(t.date)
    if not t.date.isin(px.date).all(): raise ValueError('Trade outside price history')
    t=t.merge(px,on='date',validate='many_to_one')
    if not np.allclose(t.price,t.close,rtol=1e-9): raise ValueError('Archived fill price mismatch')
    t['cash_change']=-t.notional-t.cost; t['btc_change']=t.notional/t.price
    changes=t.groupby('date')[['cash_change','btc_change']].sum()
    px=px.join(changes,on='date'); px[['cash_change','btc_change']]=px[['cash_change','btc_change']].fillna(0)
    px['cash']=10000+px.cash_change.cumsum(); px['btc']=px.btc_change.cumsum()
    if (px.cash < -1e-6).any() or (px.btc < -1e-9).any(): raise ValueError('Negative archived balance')
    px['cash']=px.cash.clip(lower=0); px['btc']=px.btc.clip(lower=0)
    px['value']=px.cash+px.btc*px.close
    px['exposure']=100*px.btc*px.close/px.value
    px['state']=np.select([px.btc<1e-9,px.cash<1e-6],['Cash','Hold BTC'],default='Hold BTC + cash')
    if capital==0: px['state']='No capital'; px['exposure']=0.
    px[['cash','btc','value']]*=capital/10000
    return px

def dollars(x): return f'${x:,.2f}'
def pct(x): return f'{x:.2%}'
def multiple(x): return f'{x:.2f}×'

def show_table(df, winner=None, formats=None):
    sty=df.style.format(formats or {},na_rep='—')
    if winner and not df.empty:
        sty=sty.apply(lambda s:['background-color: #166534; color: white' if v==df[winner].max() else '' for v in s],subset=[winner])
    st.dataframe(sty,hide_index=True,use_container_width=True)


def updated_turning_points(cycles, daily):
    """Update only the open cycle using the same completed closes as the page."""
    out = cycles.copy()
    open_rows = out.index[out['retrospective_complete'].eq(False)]
    if len(open_rows) != 1:
        raise ValueError('Expected exactly one provisional cycle')
    i = open_rows[0]
    start = pd.Timestamp(out.at[i, 'peak'])
    p = daily.loc[daily.date.ge(start), ['date', 'close']].sort_values('date').reset_index(drop=True)
    if p.empty or p.date.iloc[0] != start or p.date.duplicated().any() or not p.date.diff().dropna().eq(pd.Timedelta(days=1)).all():
        raise ValueError('Incomplete current-cycle price history')
    if not np.isfinite(p.close).all() or p.close.le(0).any():
        raise ValueError('Invalid current-cycle closing prices')
    # If a new closing high occurs, restart the provisional drawdown from that high.
    peak = p.loc[p.close.idxmax()]
    low = p.loc[p.date.ge(peak.date)].sort_values(['close', 'date']).iloc[0]
    for key, val in {'peak': peak.date.strftime('%Y-%m-%d'), 'peak_close': float(peak.close),
                     'bottom': low.date.strftime('%Y-%m-%d'), 'bottom_close': float(low.close),
                     'drawdown_pct': 100*(low.close/peak.close-1),
                     'peak_to_bottom_days': (low.date-peak.date).days}.items():
        out.at[i,key] = val
    return out




# Phase 9J: research-only adaptive signals. This does not change archived strategies.
ADAPTIVE_NAME = 'Adaptive Market Signals (experimental)'


def adaptive_signals(daily, accumulation_min=65, recovery_min=50):
    """Historical point-in-time technical research; no present-day AI projected backward."""
    required = ['date','close','accumulation','distribution','recovery_strength','weekly_rsi14','drawdown_pct']
    missing = [c for c in required if c not in daily.columns]
    if missing:
        raise ValueError(f'Missing adaptive signal columns: {missing}')
    x = daily[required].copy().sort_values('date').reset_index(drop=True)
    x['date'] = pd.to_datetime(x.date)
    if x.date.duplicated().any() or not x.date.diff().dropna().eq(pd.Timedelta(days=1)).all():
        raise ValueError('Adaptive signals require contiguous completed daily candles')
    if not np.isfinite(x.close).all() or x.close.le(0).any():
        raise ValueError('Invalid closing prices')
    x['sma30'] = x.close.rolling(30,min_periods=30).mean()
    x['sma30_rising'] = x.sma30.gt(x.sma30.shift(7))
    x['trend_recovered'] = x.close.gt(x.sma30) & x.sma30_rising
    x['trend_breakdown'] = x.close.lt(x.sma30) & ~x.sma30_rising
    # Stage 1 identifies depressed/oversold conditions, NOT a confirmed bottom.
    x['early_ready'] = (x.accumulation.ge(accumulation_min) & x.drawdown_pct.le(-20)
                        & x.distribution.lt(65)
                        & (x.weekly_rsi14.le(35) | x.recovery_strength.le(30)))
    # Stage 2 looks for recovery; no requirement that an accumulation score remains high.
    x['recovery_ready'] = (x.recovery_strength.ge(recovery_min)
                           & x.weekly_rsi14.ge(35) & x.weekly_rsi14.le(70)
                           & x.trend_recovered & x.distribution.lt(65))
    x['exit_ready'] = x.distribution.ge(70) & (x.trend_breakdown | x.weekly_rsi14.gt(70))
    # Alternative EXIT-WATCH research diagnostics, separate from the existing exit rule.
    # Both use only information available through the observation candle; neither
    # alters historical trades, the main decision signal, or calendar simulations.
    rolling90=x.close.rolling(90,min_periods=90).max()
    sma90=x.close.rolling(90,min_periods=90).mean()
    x['alt_trend_ready']=(x.close.le(rolling90*0.80) &
                          x.close.lt(sma90) & sma90.lt(sma90.shift(14)))
    # Momentum fading after a previously overheated weekly reading.
    had_overheated=x.weekly_rsi14.shift(1).rolling(180,min_periods=180).max().ge(65)
    x['alt_momentum_ready']=(had_overheated & x.weekly_rsi14.lt(55) &
                             x.close.lt(sma90))
    for key in ['alt_trend','alt_momentum']:
        ready=x[f'{key}_ready'].fillna(False)
        confirmed=ready & ready.shift(1,fill_value=False)
        x[f'{key}_event']=confirmed & ~confirmed.shift(1,fill_value=False)
    for kind in ['early','recovery','exit']:
        ready=x[f'{kind}_ready']
        x[f'{kind}_confirmed']=ready & ready.shift(1,fill_value=False)
        x[f'{kind}_event']=x[f'{kind}_confirmed'] & ~x[f'{kind}_confirmed'].shift(1,fill_value=False)
    # Recent prior oversold episode is a prerequisite for a recovery-stage entry.
    x['recent_early'] = x.early_confirmed.shift(1,fill_value=False).rolling(180,min_periods=1).max().fillna(0).astype(bool)
    x['recovery_entry_event'] = x.recovery_event & x.recent_early
    x['Signal'] = np.select([x.exit_event,x.recovery_entry_event,x.early_event],
                            ['Exit conditions confirmed','Recovery confirmed','Early accumulation'],
                            default='No new confirmed signal')
    return x


def _simulate_cycle(signals, event_date, next_date, label, fee):
    """Fair one-cycle, fully funded comparison. Signals on close T execute at close T+1.

    Fee is charged on both buy and sell; idle cash earns zero; remaining BTC is
    marked to market at the common end date, without fictitious liquidation.
    """
    x=signals.loc[signals.date.between(event_date,next_date)].reset_index(drop=True)
    if len(x)<366 or x.date.iloc[0]!=event_date or x.date.iloc[-1]!=next_date:
        return None,None
    cash=10000.0; units=0.0; peak=10000.0; maxdd=0.0; actions=[]; curve=[]
    held_once=False; sold_once=False; sell_count=0
    delay,months,buys,sells=CONFIGS.get(label,(0,0,1,1))
    if label in CONFIGS:
        purchase=event_date+pd.Timedelta(days=delay)
        sale_start=(event_date+pd.Timedelta(days=1095) if months==36 else event_date+pd.DateOffset(months=months))
        planned={purchase:('Buy',1.0)}
        for j in range(sells):
            planned[sale_start+pd.Timedelta(days=30*j)]=('Sell',1/(sells-j))
    else:
        planned={}
    for i,row in x.iterrows():
        when=row.date; price=float(row.close)
        # Only a signal from the previous completed close can execute today.
        if i>0:
            prior=x.iloc[i-1]
            instruction=None
            if label in CONFIGS:
                instruction=planned.get(prior.date)
            elif not held_once:
                signal_key='early_event' if label=='Early accumulation' else 'recovery_entry_event'
                if bool(prior[signal_key]): instruction=('Buy',1.0)
            elif units>1e-12 and bool(prior.exit_event):
                instruction=('Sell',1.0)
            if instruction:
                side,fraction=instruction
                if side=='Buy' and cash>1e-9 and not held_once:
                    amount=cash; units+=amount*(1-fee)/price; cash-=amount
                    held_once=True
                    actions.append({'Strategy':label,'Signal date':prior.date.date(),'Execution date':when.date(),'Action':'Buy','BTC close ($)':price})
                elif side=='Sell' and units>1e-12:
                    sell_units=min(units,units*fraction)
                    cash+=sell_units*price*(1-fee); units-=sell_units
                    sold_once=units<1e-12; sell_count+=1
                    actions.append({'Strategy':label,'Signal date':prior.date.date(),'Execution date':when.date(),'Action':'Sell','BTC close ($)':price})
        value=cash+units*price
        peak=max(peak,value)
        maxdd=min(maxdd,value/peak-1)
        curve.append({'Date':when,'Strategy':label,'Value ($)':value})
    years=(next_date-event_date).days/365.25
    final=curve[-1]['Value ($)']
    summary={'Cycle':str(event_date.year),'Strategy':label,'Final ($)':final,
             'Growth (x)':final/10000,'Annualized return (%)':100*((final/10000)**(1/years)-1),
             'Max drawdown (%)':100*maxdd,'Trades':len(actions),
             'End state':'BTC + cash' if units>1e-12 and cash>1e-9 else 'BTC (unrealized)' if units>1e-12 else 'Cash',
             'Entered':held_once,'Exited fully':sold_once}
    return summary,(pd.DataFrame(curve),actions)


def adaptive_backtest(x, fee):
    """Only COMPLETED election-to-election cycles; no unfinished 2026 hindsight."""
    elections=pd.to_datetime(['2014-11-04','2018-11-06','2022-11-08','2026-11-03'])
    summary=[]; curves=[]; trades=[]
    for left,right in zip(elections[:-1],elections[1:]):
        for name in list(CONFIGS)+['Early accumulation','Recovery confirmation']:
            result,detail=_simulate_cycle(x,left,right,name,fee)
            if result is None: continue
            summary.append(result)
            chart,events=detail
            chart['Cycle']=str(left.year); curves.append(chart); trades.extend(events)
    return pd.DataFrame(summary), pd.concat(curves,ignore_index=True) if curves else pd.DataFrame(), pd.DataFrame(trades)



# Phase 9J Step 4: descriptive forward-outcome diagnostics and threshold robustness.
# Forward outcomes are retrospective measurements, NEVER forecasts or trade fills.
def adaptive_forward_outcomes(signals, horizons=(30, 90, 180)):
    """Measure next-close entry prices and subsequent observed close-to-close outcomes.

    For a signal on T, hypothetical entry is T+1. A h-day result requires the
    observed candle on T+1+h. Partial current-cycle outcomes are censored.
    The interim adverse excursion uses daily *closing* prices, not intraday lows.
    """
    x=signals.reset_index(drop=True)
    events=[('Early accumulation','early_event'),
            ('Recovery confirmation','recovery_entry_event'),
            ('Distribution / exit','exit_event')]
    records=[]
    for name,key in events:
        for signal_i in np.flatnonzero(x[key].to_numpy(dtype=bool)):
            signal=x.iloc[signal_i]
            for horizon in horizons:
                end_i=signal_i+1+horizon
                eligible=end_i<len(x)
                entry_i=signal_i+1
                base={'Signal':name,'Signal date':signal.date.date(),
                      'Signal close ($)':float(signal.close),
                      'Horizon (days)':horizon,'Status':'Observed' if eligible else 'Pending / censored',
                      'Entry close T+1 ($)':float(x.close.iloc[entry_i]) if entry_i<len(x) else np.nan,
                      'Forward return (%)':np.nan,'Worst interim close (%)':np.nan,
                      'Best interim close (%)':np.nan}
                if eligible:
                    entry=float(x.close.iloc[entry_i])
                    path=x.close.iloc[entry_i:end_i+1].astype(float)
                    base['Forward return (%)']=100*(float(path.iloc[-1])/entry-1)
                    base['Worst interim close (%)']=100*(float(path.min())/entry-1)
                    base['Best interim close (%)']=100*(float(path.max())/entry-1)
                records.append(base)
    return pd.DataFrame(records,columns=['Signal','Signal date','Signal close ($)',
         'Horizon (days)','Status','Entry close T+1 ($)','Forward return (%)',
         'Worst interim close (%)','Best interim close (%)'])


def adaptive_sensitivity(daily, fee):
    """Small PREDECLARED 3x3 neighborhood around the original fixed thresholds.

    Every variant shares the same completed election windows, fee and fill rule.
    This is an in-sample fragility diagnostic, NOT a parameter optimizer.
    """
    rows=[]
    for accumulation_min in (60,65,70):
        for recovery_min in (45,50,55):
            signals=adaptive_signals(daily,accumulation_min,recovery_min)
            for left,right in zip(pd.to_datetime(['2014-11-04','2018-11-06','2022-11-08']),
                                  pd.to_datetime(['2018-11-06','2022-11-08','2026-11-03'])):
                for strategy in ('Early accumulation','Recovery confirmation'):
                    result,_=_simulate_cycle(signals,left,right,strategy,fee)
                    if result is not None:
                        rows.append({'Accumulation threshold':accumulation_min,
                                     'Recovery threshold':recovery_min,
                                     'Cycle':str(left.year),'Strategy':strategy,
                                     'Growth (x)':result['Growth (x)'],
                                     'Max drawdown (%)':result['Max drawdown (%)'],
                                     'Entered':result['Entered'],
                                     'Exited fully':result['Exited fully'],
                                     'Trades':result['Trades']})
    return pd.DataFrame(rows)


def render_robustness(daily, signals, fee):
    st.divider()
    st.subheader('Signal quality & robustness — Phase 9J Steps 4–5')
    st.caption('Retrospective research only. Outcomes are measured from the NEXT completed daily close after the signal. '
               'Open 2026-cycle outcomes are withheld until their full horizon has elapsed. '
               'Overlapping observations are dependent, and these thresholds were not selected out of sample.')
    outcomes=adaptive_forward_outcomes(signals)
    if outcomes.empty:
        st.info('No historical stage-change events are available to evaluate.')
    else:
        observed=outcomes[outcomes.Status.eq('Observed')]
        summary=[]
        for (signal,horizon),group in observed.groupby(['Signal','Horizon (days)'],sort=False):
            summary.append({'Signal':signal,'Horizon (days)':horizon,
                            'Observations':len(group),
                            'Median forward return (%)':group['Forward return (%)'].median(),
                            'Positive outcomes (%)':100*group['Forward return (%)'].gt(0).mean(),
                            'Median worst interim close (%)':group['Worst interim close (%)'].median()})
        st.markdown('**Historical forward outcomes after signals**')
        if summary:
            st.dataframe(pd.DataFrame(summary),hide_index=True,use_container_width=True,
                         column_config={c:st.column_config.NumberColumn(format='%.2f%%') for c in
                            ['Median forward return (%)','Positive outcomes (%)','Median worst interim close (%)']})
        else:
            st.info('No events have yet matured into complete forward observations.')
        with st.expander('Individual signal follow-through, including pending observations'):
            st.dataframe(outcomes.sort_values(['Signal date','Horizon (days)'],ascending=[False,True]),
                         hide_index=True,use_container_width=True)
        st.caption('A positive return after an exit signal means BTC appreciated after the warning; it is not a profitable short trade. '
                   'Worst interim close is measured relative to the next-candle entry close, not the candle low.')

    st.markdown('**Threshold sensitivity: neighboring entry rules**')
    st.caption('Fixed settings tested: accumulation score 60 / 65 / 70 and recovery score 45 / 50 / 55. '
               'Other rules and exit conditions remain unchanged. These are historical stress tests, not suggested new thresholds.')
    sensitivity=adaptive_sensitivity(daily,fee)
    if sensitivity.empty:
        st.info('Complete election-to-election windows are unavailable for sensitivity testing.')
        return
    strategy=st.selectbox('Adaptive strategy to stress-test',
                          ['Early accumulation','Recovery confirmation'],key='adaptive_robust_strategy')
    cycle=st.selectbox('Cycle for sensitivity comparison',
                       sorted(sensitivity.Cycle.unique()),key='adaptive_robust_cycle')
    selected=sensitivity[sensitivity.Strategy.eq(strategy)&sensitivity.Cycle.eq(cycle)].copy()
    selected['Baseline rules']=selected['Accumulation threshold'].eq(65) & selected['Recovery threshold'].eq(50)
    st.dataframe(selected,hide_index=True,use_container_width=True,
                 column_config={'Growth (x)':st.column_config.NumberColumn(format='%.2fx'),
                                'Max drawdown (%)':st.column_config.NumberColumn(format='%.2f%%')})
    fig=px.line(selected.sort_values(['Accumulation threshold','Recovery threshold']),
                x='Recovery threshold',y='Growth (x)',color='Accumulation threshold',markers=True,
                title=f'In-sample sensitivity: {strategy}, {cycle} cycle')
    fig.update_layout(hovermode='x unified')
    st.plotly_chart(fig,use_container_width=True)
    grouped=sensitivity.groupby(['Strategy','Accumulation threshold','Recovery threshold'],as_index=False).agg(
        Cycles=('Cycle','nunique'),
        **{'Worst cycle growth (x)':('Growth (x)','min'),
           'Median cycle growth (x)':('Growth (x)','median'),
           'Cycles entered':('Entered','sum'),
           'Cycles fully exited':('Exited fully','sum')})
    with st.expander('Across-cycle sensitivity summary (all nine settings)'):
        st.dataframe(grouped,hide_index=True,use_container_width=True)
    st.markdown('**Cycle holdout stress test (retrospective, not truly out-of-sample)**')
    st.caption('For each completed cycle, select a threshold pair using only the OTHER two cycles, then report its '
               'result on the withheld cycle. The nine candidate settings and signal designs were already inspected '
               'in this project, so these are diagnostics rather than prospective validation.')
    holdout=[]
    for strategy_name in ('Early accumulation','Recovery confirmation'):
        data=sensitivity[sensitivity.Strategy.eq(strategy_name)]
        for withheld in sorted(data.Cycle.unique()):
            train=data[data.Cycle.ne(withheld)]
            candidates=train.groupby(['Accumulation threshold','Recovery threshold'],as_index=False).agg(
                **{'Training worst growth (x)':('Growth (x)','min'),
                   'Training median growth (x)':('Growth (x)','median')})
            candidates=candidates.sort_values(['Training worst growth (x)','Training median growth (x)',
                                                'Accumulation threshold','Recovery threshold'],
                                               ascending=[False,False,True,True])
            best=candidates.iloc[0]
            chosen=data[(data.Cycle.eq(withheld)) &
                        (data['Accumulation threshold'].eq(best['Accumulation threshold'])) &
                        (data['Recovery threshold'].eq(best['Recovery threshold']))].iloc[0]
            base=data[(data.Cycle.eq(withheld)) &
                      (data['Accumulation threshold'].eq(65)) &
                      (data['Recovery threshold'].eq(50))].iloc[0]
            holdout.append({'Withheld cycle':withheld,'Strategy':strategy_name,
                            'Selected accumulation':int(best['Accumulation threshold']),
                            'Selected recovery':int(best['Recovery threshold']),
                            'Holdout growth (x)':float(chosen['Growth (x)']),
                            'Fixed baseline growth (x)':float(base['Growth (x)']),
                            'Difference (x)':float(chosen['Growth (x)']-base['Growth (x)'])})
    with st.expander('Cross-cycle threshold transfer — additional Step 5 diagnostic'):
        st.dataframe(pd.DataFrame(holdout),hide_index=True,use_container_width=True,
                     column_config={c:st.column_config.NumberColumn(format='%.2fx') for c in
                                    ['Holdout growth (x)','Fixed baseline growth (x)','Difference (x)']})
        st.caption('This is not a walk-forward AI evaluation: parameters were chosen from a small, already examined '
                   'set of historical cycles. A future untouched cycle is needed for genuine prospective validation.')
    st.warning('Sensitivity is IN SAMPLE: nine nearby parameter sets were examined on the same historical cycles. '
               'This is not forward validation and does not establish a winning strategy or reliably predict future entries/exits. '
               'Unentered strategies remain cash; unexited BTC remains marked to market. No trades are generated.')

def adaptive_decision_snapshot(signals):
    """Plain-language research states from the LAST observed candle, never personalized orders."""
    row=signals.iloc[-1]
    early=bool(row.early_confirmed)
    recovery=bool(row.recovery_confirmed and row.recent_early)
    exit_alert=bool(row.exit_confirmed)
    if exit_alert:
        return {'accumulate':'Paused', 'buy':'Not confirmed', 'hold':'Review exit risk',
                'sell':'EXIT WATCH', 'reason':'Distribution and reversal/overheating rules confirmed.'}
    if recovery:
        return {'accumulate':'Recovery underway', 'buy':'BUY SETUP', 'hold':'Monitor trend',
                'sell':'No exit signal', 'reason':'Two-candle recovery conditions followed an earlier accumulation episode.'}
    if early:
        return {'accumulate':'ACCUMULATE ZONE', 'buy':'Await recovery', 'hold':'HOLD / MONITOR',
                'sell':'No exit signal', 'reason':'Oversold/deep drawdown conditions; recovery remains unconfirmed.'}
    return {'accumulate':'Not confirmed', 'buy':'Not confirmed', 'hold':'HOLD / MONITOR',
            'sell':'No exit signal', 'reason':'No active two-candle entry or exit confirmation.'}


def render_decision_overview(signals, daily, fresh):
    """One primary cycle condition with two supporting checks, directly below BTC price."""
    last=signals.iloc[-1]
    state=adaptive_decision_snapshot(signals)
    st.subheader('BTC cycle assessment')
    if not fresh:
        st.warning(f'Historical snapshot through {last.date:%b %d, %Y} UTC — not a current trading alert.')

    if state['sell']=='EXIT WATCH':
        headline='EXIT WATCH'
        detail='Existing distribution and reversal conditions confirmed.'
    elif state['buy']=='BUY SETUP':
        headline='RECOVERY BUY SETUP'
        detail='Recovery conditions confirmed following an accumulation episode.'
    elif state['accumulate']=='ACCUMULATE ZONE':
        headline='ACCUMULATION ZONE'
        detail='Depressed conditions observed; a sustained recovery has NOT been confirmed.'
    else:
        headline='WAIT / MONITOR'
        detail='No qualifying new entry or exit condition is confirmed.'
    a,b,c=st.columns([2.2,1,1])
    with a:
        st.caption('PRIMARY MARKET CONDITION')
        st.markdown(f'### {headline}')
        st.caption(detail)
    with b:
        st.caption('RECOVERY CONFIRMATION')
        st.markdown('**Confirmed**' if state['buy']=='BUY SETUP' else '**Not confirmed**')
    with c:
        st.caption('SELL / EXIT RISK')
        st.markdown('**Exit watch**' if state['sell']=='EXIT WATCH' else '**No confirmed exit**')
    st.caption('A market condition is not a trade instruction. No exit signal does not establish that holding is safe.')
    with st.expander('Why these signals?'):
        st.write(state['reason'])
        st.markdown('- **Accumulation:** depressed conditions can persist during further declines.\n'
                    '- **Recovery buy:** requires sustained momentum and trend confirmation after accumulation.\n'
                    '- **Exit watch:** requires distribution and reversal/overheating; historical accuracy remains weak.')
    st.markdown('**AI outlook**')
    if not fresh:
        st.info('AI forecasts withheld until the latest completed UTC candle passes freshness validation.')
    else:
        try:
            outlook=forecasts(daily)
            if outlook.empty:
                st.info('No eligible cycle-aware forecasts for the latest candle.')
            else:
                cols=st.columns(len(outlook))
                for col,(_,prediction) in zip(cols,outlook.sort_values('Horizon (days)').iterrows()):
                    with col:
                        horizon=int(prediction['Horizon (days)'])
                        direction={'Up':'Bullish','Down':'Bearish','Flat':'Neutral'}.get(prediction['Direction'],'Unavailable')
                        st.metric(f'{horizon}-day',direction,
                                  f"{prediction['Model return (%)']:+.1f}% estimated",delta_color='off')
                        st.caption(f"Target candle: {prediction['Target candle']}")
                st.caption('Uncalibrated Random Forest estimates, not probabilities, price targets or independent entry confirmations.')
        except (ValueError,KeyError,TypeError,IndexError) as exc:
            st.warning(f'AI outlook unavailable: {exc}')


# Phase 9J Step 6: point-in-time market-state map with explicitly retrospective
# reference lows/highs. No revised historical rules or artificial future dates.
def build_zone_map(signals, start, end):
    """Derive state from chronological signals; never from later price extrema."""
    x=signals.loc[signals.date.between(start,end)].copy().reset_index(drop=True)
    if x.empty:
        return x,pd.DataFrame()
    phase='HOLD / WAIT'
    phases=[]
    for _,r in x.iterrows():
        # Confirmed conditions represent what was known at this candle close.
        if bool(r.exit_event):
            phase='SELL / EXIT WATCH'
        elif bool(r.recovery_entry_event):
            phase='BUY CONFIRMED'
        elif bool(r.early_confirmed):
            phase='BUY / ACCUMULATE'
        elif phase=='BUY CONFIRMED':
            phase='HOLD / MONITOR'
        elif phase=='BUY / ACCUMULATE':
            phase='HOLD / WAIT'
        elif phase=='SELL / EXIT WATCH':
            phase='HOLD / WAIT'
        phases.append(phase)
    x['Zone']=phases
    blocks=[]
    for _,g in x.groupby(x.Zone.ne(x.Zone.shift()).cumsum(),sort=False):
        blocks.append({'Zone':g.Zone.iloc[0], 'Start (UTC)':g.date.iloc[0].date(),
                       'End (UTC)':g.date.iloc[-1].date(), 'Days':len(g),
                       'Start BTC ($)':float(g.close.iloc[0]),
                       'End BTC ($)':float(g.close.iloc[-1])})
    return x,pd.DataFrame(blocks)


def render_cycle_zone_map(signals):
    st.divider()
    st.subheader('Cycle zone map — when did buying, holding and selling conditions appear?')
    st.caption('Shaded areas show point-in-time **research states** from the rules already in use; '
               'dots show first confirmed events. Historical best prices are hindsight references, '
               'NOT signals that could have been known on those dates.')
    cycles={'2014 cycle':'2014-11-04','2018 cycle':'2018-11-06',
            '2022 cycle':'2022-11-08','2026 cycle (in progress)':'2026-11-03'}
    chosen=st.selectbox('Historical cycle to inspect',list(cycles),index=2,key='zone_map_cycle')
    start=pd.Timestamp(cycles[chosen])
    dates=list(map(pd.Timestamp,cycles.values()))
    next_dates=[date for date in dates if date>start]
    complete=bool(next_dates and signals.date.iloc[-1]>=next_dates[0])
    end=next_dates[0] if complete else signals.date.iloc[-1]
    z,blocks=build_zone_map(signals,start,end)
    if z.empty or z.date.iloc[0]!=start:
        st.info('The selected cycle does not have complete starting price/indicator data.')
        return
    colors={'BUY / ACCUMULATE':'rgba(234,179,8,0.19)',
            'BUY CONFIRMED':'rgba(22,163,74,0.22)',
            'HOLD / MONITOR':'rgba(59,130,246,0.10)',
            'HOLD / WAIT':'rgba(148,163,184,0.08)',
            'SELL / EXIT WATCH':'rgba(220,38,38,0.18)'}
    fig=go.Figure()
    fig.add_trace(go.Scatter(x=z.date,y=z.close,mode='lines',name='BTC completed close',
                             line=dict(color='#2563eb',width=2),
                             hovertemplate='%{x|%b %d, %Y} UTC<br>Close $%{y:,.2f}<extra></extra>'))
    for _,b in blocks.iterrows():
        fig.add_vrect(x0=pd.Timestamp(b['Start (UTC)']),
                      x1=pd.Timestamp(b['End (UTC)'])+pd.Timedelta(days=1),
                      fillcolor=colors[b.Zone],line_width=0,layer='below')
    for key,name,color,symbol in [('early_event','Early accumulation','#ca8a04','circle'),
                                  ('recovery_entry_event','Recovery-confirmed buy','#16a34a','triangle-up'),
                                  ('exit_event','Exit warning','#dc2626','triangle-down')]:
        e=z.loc[z[key]]
        if not e.empty:
            fig.add_trace(go.Scatter(x=e.date,y=e.close,mode='markers',name=name,
                                     marker=dict(color=color,size=12,symbol=symbol,line=dict(color='white',width=1)),
                                     hovertemplate='%{x|%b %d, %Y} UTC<br>BTC $%{y:,.2f}<extra>'+name+'</extra>'))
    if complete:
        # Retrospective optimum for *this exact window*: earliest minimum close,
        # followed by the largest closing price after that low. Not tradeable foresight.
        lowrow=z.loc[z.close.idxmin()]
        after=z.loc[z.date.ge(lowrow.date)]
        highrow=after.loc[after.close.idxmax()]
        for row,label,symbol in [(lowrow,'Hindsight lowest close','star'),
                                  (highrow,'Hindsight highest close after low','star-diamond')]:
            fig.add_trace(go.Scatter(x=[row.date],y=[row.close],mode='markers',name=label,
                                     marker=dict(color='#7c3aed',symbol=symbol,size=16,line=dict(color='white',width=1)),
                                     hovertemplate='%{x|%b %d, %Y} UTC<br>$%{y:,.2f}<extra>'+label+'</extra>'))
    else:
        st.warning('2026 is still unfolding. Any observed low could be replaced; no final hindsight bottom/top or future zone date is assigned.')
    fig.update_layout(height=440,hovermode='x unified',margin=dict(t=18,b=20,l=15,r=15),
                      xaxis_title='Completed UTC candle',yaxis_title='BTC close ($)',
                      legend=dict(orientation='h',y=-0.32))
    fig.update_xaxes(rangeslider_visible=True)
    st.plotly_chart(fig,use_container_width=True)
    st.caption('Yellow shading = accumulation, green = buy confirmation, blue = hold/monitor, '
               'gray = wait, red = exit watch. These are experimental conditions, not investment instructions. '
               'A zone boundary becomes known only after its confirming candle closes; no same-close execution is assumed.')
    if not blocks.empty:
        left,right=st.columns(2)
        with left:
            st.markdown('**Observed zone start and end dates**')
            recent_blocks=blocks.iloc[::-1].head(12)
            st.dataframe(recent_blocks,hide_index=True,use_container_width=True,
                         column_config={'Start BTC ($)':st.column_config.NumberColumn(format='$%.2f'),
                                        'End BTC ($)':st.column_config.NumberColumn(format='$%.2f')})
        with right:
            st.markdown('**Historical signal timing versus realized prices**')
            if complete:
                lowrow=z.loc[z.close.idxmin()]
                highrow=z.loc[z.date.ge(lowrow.date)].sort_values(['close','date'],ascending=[False,True]).iloc[0]
                checks=[]
                for key,name,ref in [('early_event','First accumulate signal',lowrow),
                                     ('recovery_entry_event','First recovery buy',lowrow),
                                     ('exit_event','First exit warning',highrow)]:
                    event=z.loc[z[key]]
                    if event.empty:
                        checks.append({'Event':name,'Signal date':'No warning triggered','Days vs reference':'Not applicable',
                                       'Price vs reference (%)':'Not applicable'})
                    else:
                        first=event.iloc[0]
                        checks.append({'Event':name,'Signal date':str(first.date.date()),
                                       'Days vs reference':f"{int((first.date-ref.date).days):+d} days",
                                       'Price vs reference (%)':f"{100*(float(first.close)/float(ref.close)-1):+.1f}%"})
                st.dataframe(pd.DataFrame(checks),hide_index=True,use_container_width=True)
                st.caption(f"Retrospective lowest close: {lowrow.date:%b %d, %Y} (${lowrow.close:,.2f}); "
                           f"highest close after that low: {highrow.date:%b %d, %Y} (${highrow.close:,.2f}). "
                           'Negative days = signal before reference, positive = after. '
                           'These are first signals in the selected window, not hindsight-picked closest signals.')
            else:
                st.info('Historical signal-vs-bottom/top error is available for completed cycles only. '
                        'For 2026, continue recording signals and compare once outcomes mature.')
    # Historical analog timing is descriptive and conditional. It never assigns an order.
    st.markdown('**When have these zones started in previous cycles?**')
    analog=[]
    events_to_show=[('early_event','Accumulate'),('recovery_entry_event','Recovery buy'),('exit_event','Exit watch')]
    anchors=[pd.Timestamp('2014-11-04'),pd.Timestamp('2018-11-06'),
             pd.Timestamp('2022-11-08'),pd.Timestamp('2026-11-03')]
    for left,right in zip(anchors[:-1],anchors[1:]):
        part=signals.loc[signals.date.between(left,right)]
        if part.empty or part.date.iloc[0]!=left or part.date.iloc[-1]!=right:
            continue
        for key,label in events_to_show:
            found=part.loc[part[key]]
            if not found.empty:
                d=found.date.iloc[0]
                analog.append({'Cycle':str(left.year),'Zone':label,'First signal (UTC)':d.date(),
                               'Days after midterm':int((d-left).days)})
    if analog:
        adf=pd.DataFrame(analog)
        st.dataframe(adf,hide_index=True,use_container_width=True)
        estimates=[]
        base=anchors[-1]
        for _,label in events_to_show:
            a=adf.loc[adf.Zone.eq(label),'Days after midterm']
            if len(a)<2: continue
            offsets=sorted(a.astype(int).tolist())
            med=int(np.median(offsets))
            estimates.append({'Zone':label,'Past cycles with signal':len(offsets),
                              'Earliest analog':(base+pd.Timedelta(days=min(offsets))).date(),
                              'Median analog':(base+pd.Timedelta(days=med)).date(),
                              'Latest analog':(base+pd.Timedelta(days=max(offsets))).date()})
        if estimates:
            st.markdown('**2026 calendar analog — illustrative, NOT a forecast**')
            st.dataframe(pd.DataFrame(estimates),hide_index=True,use_container_width=True)
            st.caption('Dates shift prior-cycle first-signal offsets onto November 3, 2026. '
                       'Only two or three historical cycles may contribute; any forecast precision would be misleading. '
                       'These dates can be in the past or future and do not supersede observed current-cycle signals. '
                       'They are not validated predictions, market-bottom dates, or trading instructions.')
    else:
        st.info('Not enough complete historical cycles to derive timing analogs.')
    st.caption('Rules and thresholds are unchanged by this chart. Selecting a cycle is a visual research comparison, '
               'not tuning or evidence of forecast accuracy. Genuine prediction-error tracking requires saving '
               'dated, forward-looking estimates before their targets occur.')



# Step 11: explicit exit-warning diagnostics. No parameters are fitted to these cycles.
EXIT_DIAGNOSTICS = [
    ('Existing distribution exit', 'exit_event'),
    ('Trend breakdown watch (90d)', 'alt_trend_event'),
    ('Momentum fade watch (weekly RSI)', 'alt_momentum_event'),
]


def exit_warning_comparison(signals):
    """Compare each warning's first point-in-time event against a hindsight peak.

    Use completed midterm windows to measure, but never to trigger the warnings.
    This table is not a simulated sale or a recommendation.
    """
    anchors=pd.to_datetime(['2014-11-04','2018-11-06','2022-11-08','2026-11-03'])
    rows=[]
    last=signals.date.iloc[-1]
    for k,left in enumerate(anchors):
        right=anchors[k+1] if k+1<len(anchors) else None
        complete=right is not None and last>=right
        stop=right if complete else last
        x=signals.loc[signals.date.between(left,stop)].reset_index(drop=True)
        if x.empty or x.date.iloc[0]!=left:
            continue
        if complete:
            low=x.loc[x.close.idxmin()]
            post=x.loc[x.date.ge(low.date)]
            peak=post.loc[post.close.idxmax()]
        else:
            low=peak=None
        for label,key in EXIT_DIAGNOSTICS:
            # For completed cycles, compare the *first* post-low warning with the
            # post-low peak; for the active cycle only display observed first warning.
            subset=x.loc[x[key]]
            if complete:
                subset=subset.loc[subset.date.ge(low.date)]
            event=subset.iloc[0] if not subset.empty else None
            status=('No warning triggered' if event is None else
                    'In progress — not scored' if not complete else
                    'Before peak' if event.date<peak.date else
                    'On peak' if event.date==peak.date else 'After peak')
            result={'Cycle':int(left.year),'Rule':label,
                    'Cycle status':'Completed' if complete else 'In progress',
                    'First warning (UTC)':event.date.date() if event is not None else None,
                    'Signal close ($)':float(event.close) if event is not None else None,
                    'Days vs peak':None,'Next-close gap vs peak (%)':None,
                    'Peak upside after warning (%)':None,
                    'Status':status}
            if complete and event is not None:
                result['Days vs peak']=int((event.date-peak.date).days)
                nextday=x.loc[x.date.gt(event.date)].head(1)
                if not nextday.empty:
                    filled=float(nextday.close.iloc[0])
                    result['Next-close gap vs peak (%)']=100*(filled/float(peak.close)-1)
                    if event.date<peak.date:
                        result['Peak upside after warning (%)']=100*(float(peak.close)/filled-1)
            rows.append(result)
    return pd.DataFrame(rows)




def full_cycle_exit_events(signals):
    """All rising-edge exit warnings. No use of future prices in signal generation.

    Known future prices enter only the separately labeled retrospective evaluation.
    """
    dates=pd.to_datetime(['2014-11-04','2018-11-06','2022-11-08','2026-11-03'])
    future_horizons=(30,90,180)
    out=[]
    last_date=signals.date.iloc[-1]
    for index,start in enumerate(dates):
        end=dates[index+1] if index+1<len(dates) else last_date
        complete=index+1<len(dates) and last_date>=end
        frame=signals.loc[signals.date.between(start,end, inclusive='left' if complete else 'both')]
        if frame.empty or frame.date.iloc[0]!=start:
            continue
        # Retrospective low/peak ONLY for scoring; never used to filter events.
        peak=None
        if complete:
            low_row=frame.loc[frame.close.idxmin()]
            peak_frame=frame.loc[frame.date.ge(low_row.date)]
            if not peak_frame.empty:
                peak=peak_frame.loc[peak_frame.close.idxmax()]
        for label,event_col in EXIT_DIAGNOSTICS:
            for _,ev in frame.loc[frame[event_col].fillna(False)].iterrows():
                age=(ev.date-start).days
                mature=age>=540
                record={
                    'Cycle':start.year,'Rule':label,
                    'Context':'Mature-cycle watch' if mature else 'Early-cycle correction',
                    'Warning date':ev.date,
                    'BTC close ($)':float(ev.close),
                    'Days vs hindsight peak':int((ev.date-peak.date).days) if peak is not None else np.nan,
                    'Status':'Completed-cycle retrospect' if complete else 'In progress — unscored',
                }
                for horizon in future_horizons:
                    future_date=ev.date+pd.Timedelta(days=horizon)
                    future=signals.loc[signals.date.eq(future_date)]
                    record[f'{horizon}d return (%)']=(100*(float(future.close.iloc[0])/float(ev.close)-1)
                        if future_date<=last_date and len(future)==1 else np.nan)
                out.append(record)
    return pd.DataFrame(out)


def render_exit_diagnostics(signals):
    st.subheader('Sell / exit warning diagnostics — experimental comparison')
    st.caption('We preserve the original distribution rule and compare two independent '
               'candidate warnings: a 20% retreat from the past 90-day closing high '
               'below a declining 90-day average; and a weekly RSI fade below 55 '
               'after a prior reading of at least 65. Both require two daily closes. '
               'These are research alerts, NOT automatic sells or validated improvements.')
    results=exit_warning_comparison(signals)
    if results.empty:
        st.info('Not enough continuous cycle history to compare exit warnings.')
        return
    st.dataframe(results,hide_index=True,use_container_width=True,
                 column_config={
                     'Signal close ($)':st.column_config.NumberColumn(format='$%.2f'),
                     'Next-close gap vs peak (%)':st.column_config.NumberColumn(format='%.1f%%'),
                     'Peak upside after warning (%)':st.column_config.NumberColumn(format='%.1f%%'),
                 })
    active=results.loc[results.Cycle.eq(2026)]
    if not active.empty:
        st.caption('2026 is in progress. The table shows observed warnings only; '
                   'no future peak date, missed-upside score, or exit prediction is assigned.')


    st.divider()
    st.subheader('Step 12 — Full-cycle exit-warning research')
    st.caption('All confirmed warning episodes, not only the first. These rules are frozen '
               'research diagnostics; the original main SELL signal is unchanged.')
    event_details=full_cycle_exit_events(signals)
    if event_details.empty:
        st.info('No complete historical windows are available for event diagnostics.')
    else:
        chosen=st.selectbox('Inspect warnings from cycle', 
                            [int(v) for v in sorted(event_details['Cycle'].unique(),reverse=True)],
                            index=([int(v) for v in sorted(event_details['Cycle'].unique(),reverse=True)].index(2022)
                                   if 2022 in event_details.Cycle.unique() else 0),
                            key='exit_full_cycle_selector')
        selected=event_details.loc[event_details.Cycle.eq(chosen)].copy()
        st.markdown('**Summary — warning counts**')
        counts=(selected.groupby(['Rule','Context'],dropna=False)
                .size().unstack(fill_value=0).reset_index())
        st.dataframe(counts,hide_index=True,use_container_width=True)
        st.caption('Mature-cycle = at least 540 days after the midterm election; '
                   'an elapsed-calendar filter, NOT knowledge of the future cycle peak. '
                   'Early warnings are classified as correction/watch diagnostics, '
                   'not automatically interpreted as final exits.')
        st.markdown('**Warning episodes and what BTC did afterward**')
        show=selected[['Rule','Context','Warning date','BTC close ($)','Days vs hindsight peak',
                       '30d return (%)','90d return (%)','180d return (%)','Status']].copy()
        for col in ['30d return (%)','90d return (%)','180d return (%)']:
            show[col]=show[col].map(lambda v: 'Pending' if pd.isna(v) else f'{v:+.1f}%')
        show['Days vs hindsight peak']=show['Days vs hindsight peak'].map(
            lambda v: 'Not established' if pd.isna(v) else f'{int(v):+d} days')
        st.dataframe(show,hide_index=True,use_container_width=True,
                     column_config={'BTC close ($)':st.column_config.NumberColumn(format='$%.2f')})
        if chosen==2022:
            st.markdown('**2022 cycle: warnings around the 2025 peak**')
            post=selected.loc[selected['Warning date'].between(
                pd.Timestamp('2024-10-06'),pd.Timestamp('2026-10-06'))]
            if post.empty:
                st.warning('No qualifying warnings in the 12 months before or after '
                           'the October 6, 2025 hindsight peak. These tested rules '
                           'failed to warn during this interval.')
            else:
                st.dataframe(post[['Rule','Context','Warning date','BTC close ($)',
                                   'Days vs hindsight peak','Status']],
                             hide_index=True,use_container_width=True)
        st.caption('30/90/180-day returns are subsequent BTC close-to-close price changes, '
                   'not portfolio returns or proof a warning was useful. Pending outcomes '
                   'are not filled with future information. All event definitions operate '
                   'on previously observed candles.')
        if chosen in [2014,2018,2022]:
            cycle_start=pd.Timestamp(f'{chosen}-11-01')
            cycle_end=pd.Timestamp(f'{chosen+4}-11-30')
            points=signals.loc[signals.date.between(cycle_start,cycle_end)]
            if not points.empty:
                figure=go.Figure()
                figure.add_trace(go.Scatter(
                    x=points.date,y=points.close,mode='lines',
                    line=dict(color='#3b82f6',width=2),name='BTC daily close'))
                palette={'Existing distribution exit':'#dc2626',
                         'Trend breakdown watch (90d)':'#d97706',
                         'Momentum fade watch (weekly RSI)':'#8b5cf6'}
                for label,color in palette.items():
                    events=selected[selected.Rule.eq(label)]
                    if not events.empty:
                        figure.add_trace(go.Scatter(
                            x=events['Warning date'],y=events['BTC close ($)'],
                            mode='markers',name=label,
                            marker=dict(symbol='triangle-down',size=10,color=color)))
                figure.update_layout(height=410,hovermode='x unified',
                                     xaxis_title='UTC date',yaxis_title='BTC close ($)')
                st.plotly_chart(figure,use_container_width=True)
    st.caption('Missing timing/price figures mean not applicable or not yet measurable. '
               'For completed cycles, retrospective comparisons reference the lowest '
               'closing price and subsequent highest close. These definitions are '
               'for evaluation only; they are not available to the trading rules. '
               'Three completed cycles are insufficient to validate a new exit method.')


# Phase 9J Step 7: retrospective timing diagnostics, not optimized entry/exit rules.
def historical_timing_diagnostics(signals):
    """Compare first point-in-time signal with hindsight low and subsequent high.

    Only completed midterm-to-midterm cycles. Signal known at T close;
    simulated actionable reference uses T+1 completed close. No live orders.
    """
    anchors=pd.to_datetime(['2014-11-04','2018-11-06','2022-11-08','2026-11-03'])
    rows=[]
    for start,end in zip(anchors[:-1],anchors[1:]):
        z=signals.loc[signals.date.between(start,end)].reset_index(drop=True)
        if len(z)<367 or z.date.iloc[0]!=start or z.date.iloc[-1]!=end:
            continue
        if not z.date.diff().dropna().eq(pd.Timedelta(days=1)).all():
            continue
        low_idx=int(z.close.idxmin()); low=z.iloc[low_idx]
        after=z.iloc[low_idx:]; high=after.loc[after.close.idxmax()]
        for key,label,reference in [('early_event','Accumulate',low),
                                     ('recovery_entry_event','Recovery buy',low),
                                     ('exit_event','Sell / exit watch',high)]:
            # First signal on/after election for entries. An exit prior to cycle low
            # is not considered an exit for the post-low rally.
            candidates=z.loc[z[key] & (z.date.ge(low.date) if key=='exit_event' else True)]
            row={'Cycle':int(start.year),'Signal':label,
                 'Reference date':reference.date.date(),
                 'Reference close ($)':round(float(reference.close),2),
                 'First signal (UTC)':None,'Days vs reference':np.nan,
                 'Signal close ($)':np.nan,'Next-close execution ($)':np.nan,
                 'Execution price gap (%)':np.nan,'Post-signal peak upside (%)':np.nan,
                 'Peak-to-execution decline (%)':np.nan,'Status':'No qualifying signal'}
            if not candidates.empty:
                at=int(candidates.index[0]); event=z.iloc[at]
                row['First signal (UTC)']=event.date.date()
                row['Days vs reference']=int((event.date-reference.date).days)
                row['Signal close ($)']=round(float(event.close),2)
                if at+1<len(z):
                    trade=z.iloc[at+1]
                    row['Next-close execution ($)']=round(float(trade.close),2)
                    row['Execution price gap (%)']=round(100*(float(trade.close)/float(reference.close)-1),2)
                    if key=='exit_event':
                        if trade.date<=high.date:
                            row['Post-signal peak upside (%)']=round(100*(float(high.close)/float(trade.close)-1),2)
                            row['Status']='Before peak (possible missed upside)'
                        else:
                            row['Peak-to-execution decline (%)']=round(100*(float(trade.close)/float(high.close)-1),2)
                            row['Status']='After peak (decline already occurred)'
                    else:
                        row['Status']='Before low' if event.date<low.date else 'On low' if event.date==low.date else 'After low'
                else:
                    row['Status']='No next-cycle candle for execution'
            rows.append(row)
    return pd.DataFrame(rows)


def render_timing_accuracy(signals):
    st.divider()
    st.subheader('Buy / sell timing accuracy — Phase 9J Step 7')
    st.caption('Historical diagnostic only. Purple bottom/top markers are known in hindsight, '
               'not predictions. Signals come from rules available on their original candle; '
               'possible execution uses the NEXT completed daily close. '
               'No threshold tuning or order placement occurs here.')
    t=historical_timing_diagnostics(signals)
    if t.empty:
        st.info('No completed, contiguous cycles available for timing diagnostics.')
        return
    cycle_name=st.session_state.get('zone_map_cycle','2022 cycle')
    try: year=int(cycle_name[:4])
    except (ValueError, TypeError): year=2022
    available=sorted(t.Cycle.unique().tolist())
    if year not in available:
        st.info('The selected 2026 cycle is still in progress. Final timing errors cannot be measured until it completes. Historical completed cycles are shown below.')
    else:
        selected=t.loc[t.Cycle.eq(year)].copy()
        st.markdown(f'**{year} historical cycle — first observed signals vs actual price extrema**')
        st.dataframe(selected[['Signal','First signal (UTC)','Reference date','Days vs reference',
                               'Next-close execution ($)','Execution price gap (%)','Status']],
                     hide_index=True,use_container_width=True,
                     column_config={'Next-close execution ($)':st.column_config.NumberColumn(format='$%.2f'),
                                    'Execution price gap (%)':st.column_config.NumberColumn(format='%.2f%%'),
                                    'Days vs reference':st.column_config.NumberColumn(format='%d days')})
        exits=selected[selected.Signal.eq('Sell / exit watch')]
        if not exits.empty:
            e=exits.iloc[0]
            if e.Status.startswith('No qualifying'):
                st.warning('No sell/exit warning occurred after the cycle low. This rule did not identify a post-low exit opportunity.')
            elif e.Status.startswith('Before peak'):
                st.info(f"First exit warning was {abs(int(e['Days vs reference']))} days before the hindsight peak. "
                        f"BTC subsequently rose {e['Post-signal peak upside (%)']:.1f}% from the next close to the peak. "
                        'That is potential forgone upside if all BTC had been sold at the warning.')
            elif e.Status.startswith('After peak'):
                st.warning(f"First exit warning came {int(e['Days vs reference'])} days after the peak. "
                           f"The next-close price was {abs(e['Peak-to-execution decline (%)']):.1f}% below the peak.")
    st.markdown('**All cycles — signal timing (2026 remains in progress)**')
    shown=t[['Cycle','Signal','First signal (UTC)','Days vs reference',
             'Execution price gap (%)','Post-signal peak upside (%)',
             'Peak-to-execution decline (%)','Status']].copy()
    # Display strings to distinguish a genuine lack of signal from a metric
    # that doesn't apply to a before-/after-peak observation.
    shown['First signal (UTC)']=shown['First signal (UTC)'].map(
        lambda v: 'No warning triggered' if pd.isna(v) else str(v))
    for col in ['Execution price gap (%)','Post-signal peak upside (%)','Peak-to-execution decline (%)']:
        shown[col]=shown[col].map(lambda v: 'Not applicable' if pd.isna(v) else f'{v:+.2f}%')
    shown['Days vs reference']=shown['Days vs reference'].map(
        lambda v: 'Not applicable' if pd.isna(v) else f'{int(v):+d} days')
    if signals.date.iloc[-1]>=pd.Timestamp('2026-11-03'):
        current=signals.loc[signals.date.ge(pd.Timestamp('2026-11-03'))]
        new=[]
        for col,label in [('early_event','Accumulate'),
                          ('recovery_entry_event','Recovery buy'),
                          ('exit_event','Sell / exit watch')]:
            events=current.loc[current[col]]
            new.append({'Cycle':2026,'Signal':label,
                        'First signal (UTC)':str(events.date.iloc[0].date()) if not events.empty else 'Not triggered yet',
                        'Days vs reference':'Pending cycle completion',
                        'Execution price gap (%)':'Pending cycle completion',
                        'Post-signal peak upside (%)':'Not applicable',
                        'Peak-to-execution decline (%)':'Not applicable',
                        'Status':'In progress — not scored'})
        shown=pd.concat([shown,pd.DataFrame(new)],ignore_index=True)
    st.dataframe(shown,hide_index=True,use_container_width=True)
    render_exit_diagnostics(signals)
    st.caption('Negative timing = signal before hindsight reference, positive = after. '
               'Entry price gap is relative to the lowest cycle close; exit gap is relative '
               'to the highest close following that low. Because trade references are next-day closes, '
               'a signal on the exact low/high does not imply execution at that price. '
               'The first exit is deliberately measured after the cycle low; this is a retrospective '
               'diagnostic convention, NOT an executable selection rule. '               'Only three completed cycles are available; these observations cannot validate predictions.')

# Phase 9J Step 8: dated, read-only historical analog scenario windows.
# These are NOT fitted price forecasts or persisted predictions.
def historical_zone_analog(signals):
    """First qualifying events in each complete midterm cycle, using only old cycles."""
    boundaries=pd.to_datetime(['2014-11-04','2018-11-06','2022-11-08','2026-11-03'])
    event_types=[('early_event','Accumulate'),
                 ('recovery_entry_event','Recovery buy'),
                 ('exit_event','Exit watch')]
    rows=[]
    for start,end in zip(boundaries[:-1],boundaries[1:]):
        cycle=signals.loc[(signals.date>=start)&(signals.date<end)]
        expected_days=(end-start).days
        if (len(cycle)!=expected_days or cycle.empty or cycle.date.iloc[0]!=start
                or cycle.date.iloc[-1]!=end-pd.Timedelta(days=1)):
            continue
        for col,label in event_types:
            found=cycle.loc[cycle[col]]
            if not found.empty:
                first=found.date.iloc[0]
                rows.append({'Cycle':int(start.year),'Stage':label,
                             'Offset':int((first-start).days)})
    historical=pd.DataFrame(rows,columns=['Cycle','Stage','Offset'])
    if historical.empty:
        return historical,pd.DataFrame()
    base=pd.Timestamp('2026-11-03')
    outlook=[]
    for label in ['Accumulate','Recovery buy','Exit watch']:
        sample=historical.loc[historical.Stage.eq(label),'Offset'].astype(int)
        if len(sample)<2:
            continue
        offsets=sample.sort_values().to_numpy()
        outlook.append({'Stage':label,'Cycles observed':len(sample),
                        'Earliest':base+pd.Timedelta(days=int(offsets[0])),
                        'Middle':base+pd.Timedelta(days=int(np.median(offsets))),
                        'Latest':base+pd.Timedelta(days=int(offsets[-1]))})
    return historical,pd.DataFrame(outlook)


def render_forward_cycle_outlook(signals, fresh):
    """Simple schedule analog; observed signals always take precedence over analog dates."""
    st.divider()
    st.subheader('2026–2030: projected cycle windows')
    st.caption('Projected **date windows** are formed from first signals in completed 2014, 2018, '
               'and 2022 cycles. They are not a fitted probability forecast, price forecast, '
               'or buy/sell instruction. A band can expire without a signal.')
    history,windows=historical_zone_analog(signals)
    if windows.empty:
        st.info('Fewer than two complete historical observations for each stage. No timing windows can be estimated.')
        return
    base=pd.Timestamp('2026-11-03')
    last=signals.date.iloc[-1]
    current=signals.loc[signals.date.ge(base)]
    stage_cols={'Accumulate':'early_event','Recovery buy':'recovery_entry_event','Exit watch':'exit_event'}
    observed={}
    for stage,col in stage_cols.items():
        seen=current.loc[current[col]]
        observed[stage]=seen.date.iloc[0] if not seen.empty else None
    colors={'Accumulate':'#d8a51b','Recovery buy':'#16a34a','Hold / monitor':'#3b82f6','Exit watch':'#dc2626'}
    fig=go.Figure()
    chart_rows=['Exit watch','Hold / monitor','Recovery buy','Accumulate']
    points=[]
    for _,r in windows.iterrows():
        fig.add_trace(go.Scatter(x=[r.Earliest,r.Latest],y=[r.Stage,r.Stage],
                                 mode='lines',line=dict(color=colors[r.Stage],width=18),
                                 opacity=.48,showlegend=False,
                                 hovertemplate=f'{r.Stage} historical-analog range<br>%{{x|%b %d, %Y}}<extra></extra>'))
        points.append((r.Middle,r.Stage,colors[r.Stage]))
    # Conditional HOLD illustration: begins after the recovery middle analog.
    # Its illustrated endpoint is the earliest EXIT-WATCH analog, not a forecast
    # that holding remains safe until then. Show with a dashed line for distinction.
    recovery=windows.loc[windows.Stage.eq('Recovery buy')]
    exit_analog=windows.loc[windows.Stage.eq('Exit watch')]
    if not recovery.empty:
        rr=recovery.iloc[0]
        hold_start=rr.Middle+pd.Timedelta(days=1)
        if not exit_analog.empty:
            illustrative_end=exit_analog.iloc[0].Earliest
            if illustrative_end>hold_start:
                fig.add_trace(go.Scatter(
                    x=[hold_start,illustrative_end],y=['Hold / monitor']*2,
                    mode='lines',line=dict(color=colors['Hold / monitor'],width=12,dash='dot'),
                    opacity=.55,showlegend=False,
                    hovertemplate='Conditional hold illustration, NOT a predicted safe holding interval'
                                  '<br>%{x|%b %d, %Y}<extra></extra>'))
        points.append((hold_start,'Hold / monitor',colors['Hold / monitor']))
    for day,stage,color in points:
        fig.add_trace(go.Scatter(x=[day],y=[stage],mode='markers',
                                 marker=dict(color=color,size=13,symbol='diamond'),showlegend=False,
                                 hovertemplate='%{y}<br>Middle historical date: %{x|%b %d, %Y}<extra></extra>'))
    for stage,day in observed.items():
        if day is not None:
            fig.add_trace(go.Scatter(x=[day],y=[stage],mode='markers+text',
                                     text=['Observed'],textposition='top center',
                                     marker=dict(symbol='circle',color='#111827',size=12,
                                                 line=dict(color='white',width=2)),showlegend=False,
                                     hovertemplate='Actually observed: %{x|%b %d, %Y}<extra>'+stage+'</extra>'))
    fig.add_vline(x=last,line=dict(color='#111827',dash='dash',width=2))
    fig.add_annotation(x=last,y=1.12,xref='x',yref='paper',text='LAST OBSERVED CANDLE',
                       showarrow=False,font=dict(size=10,color='#475569'))
    fig.update_layout(height=300,margin=dict(l=10,r=10,t=24,b=25),
                      yaxis=dict(categoryorder='array',categoryarray=list(reversed(chart_rows))),
                      xaxis=dict(title='UTC dates',range=[base,pd.Timestamp('2030-11-05')]),
                      showlegend=False)
    st.plotly_chart(fig,use_container_width=True)
    st.caption('Yellow = accumulation · Green = recovery buy · Dotted blue = **conditional** holding '
               'illustration (NOT a predicted safe period) · Red = exit-watch analog. '
               'Black dot = observed signal; vertical line = last completed candle.')
    rows=[]
    for _,r in windows.iterrows():
        actual=observed[r.Stage]
        if actual is not None:
            status=f'Observed {actual:%b %d, %Y}'
        elif last>r.Latest:
            status='Analog window passed; no event'
        elif last>=r.Earliest:
            status='Inside analog window; no event'
        else:
            status='Analog window ahead'
        rows.append({'Stage':r.Stage,'Earlier analog':r.Earliest.date(),
                     'Middle analog':r.Middle.date(),'Later analog':r.Latest.date(),
                     'Past cycles':int(r['Cycles observed']),'2026 observed status':status})
    if not recovery.empty:
        rr=recovery.iloc[0]
        rows.insert(2,{'Stage':'Hold / monitor',
                       'Earlier analog':(rr.Earliest+pd.Timedelta(days=1)).date(),
                       'Middle analog':(rr.Middle+pd.Timedelta(days=1)).date(),
                       'Later analog':(rr.Latest+pd.Timedelta(days=1)).date(),
                       'Past cycles':int(rr['Cycles observed']),
                       '2026 observed status':'Conditional after recovery buy; no end date estimated'})
    render_adaptive_timing(signals, history, windows, observed, last, fresh)
    render_forecast_revision_audit(history, windows, observed, last, fresh)
    render_adaptive_ledger(observed, last, fresh, read_macro_credentials())
    render_evidence_revision(signals, history, observed, last, fresh, read_macro_credentials())
    render_revision_validation(signals, history)
    with st.expander('Historical analog dates and observed signals'):
        st.dataframe(pd.DataFrame(rows),hide_index=True,use_container_width=True)
    if not fresh:
        st.warning(f'Observed data ends {last:%b %d, %Y} UTC and is not freshness-verified. '
                   'Treat this as a historical research snapshot, not a current cycle alert.')
    st.caption('Diamonds = middle historical analog date. Black dots = actual 2026 rule triggers. '
               'Bands are earliest-to-latest dates from a tiny sample, NOT statistical confidence intervals. '
               'The hold illustration is conditional and has no predicted end. '
               'Saved forecasts are read from Supabase in the next section.')



# Phase 9J Step 9: portable, user-managed forecast history.
# Neither Streamlit session state nor its file system is durable storage.
# This feature NEVER writes to Supabase, GitHub, or the server disk.
FORECAST_COLUMNS = ['schema_version', 'issued_at_utc', 'asof_candle_utc', 'cycle',
                    'stage', 'earliest_utc', 'middle_utc', 'latest_utc',
                    'issue_status', 'model_kind', 'historical_cycles']
FORECAST_STAGES = {'Accumulate': 'early_event', 'Recovery buy': 'recovery_entry_event',
                   'Exit watch': 'exit_event'}


def dated_forecast_rows(signals, freshness_verified, issue_time=None):
    """Freeze analog windows as they were visible at issue time; do not backdate."""
    issued = pd.Timestamp.now(tz='UTC') if issue_time is None else pd.Timestamp(issue_time)
    if issued.tzinfo is None:
        issued = issued.tz_localize('UTC')
    else:
        issued = issued.tz_convert('UTC')
    issued = issued.floor('s')
    cutoff = pd.Timestamp(signals.date.iloc[-1]).normalize()
    _, windows = historical_zone_analog(signals.loc[signals.date.le(cutoff)])
    observed = signals[signals.date.ge(pd.Timestamp('2026-11-03')) & signals.date.le(cutoff)]
    rows = []
    for _, r in windows.iterrows():
        stage = str(r['Stage'])
        past_events = observed.loc[observed[FORECAST_STAGES[stage]]]
        if not past_events.empty:
            status = 'already_observed'
        elif r.Earliest <= cutoff:
            status = 'window_started_or_passed'
        elif not freshness_verified:
            status = 'unverified_snapshot'
        else:
            status = 'forward_forecast'
        rows.append({'schema_version': 1, 'issued_at_utc': issued.isoformat(),
                     'asof_candle_utc': cutoff.date().isoformat(), 'cycle': 2026,
                     'stage': stage,
                     'earliest_utc': pd.Timestamp(r.Earliest).date().isoformat(),
                     'middle_utc': pd.Timestamp(r.Middle).date().isoformat(),
                     'latest_utc': pd.Timestamp(r.Latest).date().isoformat(),
                     'issue_status': status,
                     'model_kind': 'historical_analog_first_signal_v1',
                     'historical_cycles': int(r['Cycles observed'])})
    return pd.DataFrame(rows, columns=FORECAST_COLUMNS)


def validate_forecast_ledger(df):
    """Fail closed on a malformed or conflicting imported ledger."""
    if not set(FORECAST_COLUMNS).issubset(df.columns):
        raise ValueError('Uploaded CSV is missing forecast ledger columns.')
    if len(df) > 50000:
        raise ValueError('Forecast ledger is unexpectedly large.')
    df = df[FORECAST_COLUMNS].copy()
    for c in ['issued_at_utc', 'asof_candle_utc', 'earliest_utc', 'middle_utc', 'latest_utc']:
        dt = pd.to_datetime(df[c], utc=True, errors='coerce')
        if dt.isna().any():
            raise ValueError(f'Invalid date in {c}.')
    if not df['schema_version'].astype(str).eq('1').all():
        raise ValueError('Unknown forecast ledger schema version.')
    if not df['cycle'].astype(str).eq('2026').all():
        raise ValueError('Unexpected cycle in forecast ledger.')
    if not df['stage'].isin(FORECAST_STAGES).all():
        raise ValueError('Unknown stage in forecast ledger.')
    if not df['issue_status'].isin(['already_observed', 'window_started_or_passed',
                                   'unverified_snapshot', 'forward_forecast']).all():
        raise ValueError('Unknown ledger status.')
    if not df['model_kind'].eq('historical_analog_first_signal_v1').all():
        raise ValueError('Unexpected model identifier.')
    earliest = pd.to_datetime(df.earliest_utc, utc=True)
    middle = pd.to_datetime(df.middle_utc, utc=True)
    latest = pd.to_datetime(df.latest_utc, utc=True)
    issued = pd.to_datetime(df.issued_at_utc, utc=True)
    candle = pd.to_datetime(df.asof_candle_utc, utc=True)
    if not ((earliest <= middle) & (middle <= latest)).all():
        raise ValueError('Forecast window dates are out of order.')
    if (candle > issued.dt.normalize()).any():
        raise ValueError('A forecast is dated before its latest observation.')
    forward = df.issue_status.eq('forward_forecast')
    if (earliest[forward] <= candle[forward]).any():
        raise ValueError('A forward forecast predates its observation cutoff.')
    if df.duplicated(['asof_candle_utc', 'stage']).any():
        raise ValueError('Duplicate observation candle and stage in ledger.')
    return df.sort_values(['issued_at_utc', 'stage']).reset_index(drop=True)


def evaluate_forecast_ledger(ledger, signals):
    """Score only actual subsequent events; an unresolved future forecast remains pending."""
    evaluated = []
    last = pd.Timestamp(signals.date.iloc[-1]).normalize()
    for _, row in ledger.iterrows():
        status = row.issue_status
        if status != 'forward_forecast':
            outcome = 'Not scored — ' + status.replace('_', ' ')
            event_date = None
            error = None
        else:
            cutoff = pd.Timestamp(row.asof_candle_utc).normalize()
            # An event on the cutoff is already known and is never scored as a prediction.
            future = signals.loc[(signals.date > cutoff) & (signals.date <= last)]
            event = future.loc[future[FORECAST_STAGES[row.stage]]]
            if not event.empty:
                event_date = pd.Timestamp(event.date.iloc[0]).normalize()
                middle = pd.Timestamp(row.middle_utc).normalize()
                earliest = pd.Timestamp(row.earliest_utc).normalize()
                latest = pd.Timestamp(row.latest_utc).normalize()
                error = (event_date - middle).days
                outcome = ('Within predicted window' if earliest <= event_date <= latest
                           else 'Earlier than window' if event_date < earliest else 'Later than window')
            elif last > pd.Timestamp(row.latest_utc).normalize():
                outcome, event_date, error = 'Window elapsed — no event yet', None, None
            else:
                outcome, event_date, error = 'Pending', None, None
        evaluated.append({'Issued (UTC)': row.issued_at_utc,
                          'Observed through': row.asof_candle_utc,
                          'Stage': row.stage,
                          'Predicted middle': row.middle_utc,
                          'Forecast range': f'{row.earliest_utc} to {row.latest_utc}',
                          'Actual signal date': event_date.date().isoformat() if event_date is not None else '—',
                          'Timing error (days)': error,
                          'Status': outcome})
    return pd.DataFrame(evaluated)


@st.cache_data(ttl=900, show_spinner=False)
def read_macro_snapshots(base_url, secret_key):
    """Read-only PostgREST GET; server-side credentials; no database changes."""
    if not base_url.startswith('https://') or not secret_key:
        raise ValueError('Missing valid server-side Supabase connection settings')
    columns='asof_candle_utc,issued_at_utc,cycle,stage,earliest_utc,middle_utc,latest_utc,model_kind,historical_cycles,record_origin'
    records=[]
    page_size=500
    # Paginate from oldest to newest so the original is never dropped by
    # a default PostgREST row limit. Stop explicitly if the safety cap is reached.
    for offset in range(0,10000,page_size):
        query=urlencode({'select':columns,'cycle':'eq.2026',
                         'model_kind':'eq.historical_analog_first_signal_v1',
                         'order':'asof_candle_utc.asc,stage.asc',
                         'limit':str(page_size),'offset':str(offset)})
        endpoint=f"{base_url.rstrip('/')}/rest/v1/macro_cycle_forecast_snapshots?{query}"
        request=Request(endpoint, headers={'apikey':secret_key,'Authorization':f'Bearer {secret_key}',
                                           'Accept':'application/json'}, method='GET')
        try:
            with urlopen(request,timeout=15) as response:
                batch=json.load(response)
        except (HTTPError,URLError,TimeoutError) as exc:
            # Never print request headers or credentials in UI errors.
            raise RuntimeError('Supabase history read failed. Check server-side credentials and SELECT permission.') from exc
        if not isinstance(batch,list):
            raise ValueError('Supabase returned an unexpected history response.')
        records.extend(batch)
        if len(batch)<page_size:
            return records
    raise ValueError('Forecast history exceeds the 10,000-row safety cap; paginate or archive before displaying.')


def read_macro_credentials():
    """Secrets remain server-side. Requires trusted Streamlit secrets, not browser input."""
    try:
        sec=st.secrets
        base=os.environ.get('MACRO_SUPABASE_URL') or sec.get('MACRO_SUPABASE_URL') or sec.get('SUPABASE_URL')
        key=os.environ.get('MACRO_SUPABASE_READ_KEY') or sec.get('MACRO_SUPABASE_READ_KEY')
    except (FileNotFoundError,KeyError):
        base=key=None
    if not base or not key:
        return None
    return str(base),str(key)


def macro_snapshot_summary(records, signals):
    """Immutable original/latest comparison. No invented scoring of pending events."""
    if not records:
        return pd.DataFrame(),pd.DataFrame(),pd.DataFrame()
    data=pd.DataFrame(records)
    expected={'asof_candle_utc','issued_at_utc','cycle','stage','earliest_utc',
              'middle_utc','latest_utc','model_kind','historical_cycles'}
    if not expected.issubset(data.columns):
        raise ValueError('Forecast history is missing required fields.')
    for c in ['asof_candle_utc','earliest_utc','middle_utc','latest_utc']:
        data[c]=pd.to_datetime(data[c],errors='raise').dt.normalize()
    data['issued_at_utc']=pd.to_datetime(data.issued_at_utc,utc=True,errors='raise')
    if not ((data.earliest_utc<=data.middle_utc)&(data.middle_utc<=data.latest_utc)).all():
        raise ValueError('Forecast history has invalid date ranges.')
    data['record_origin']=data['record_origin'].fillna('recorded')
    if not data.record_origin.isin(['recorded','reconstructed']).all():
        raise ValueError('Unknown forecast provenance in snapshot history.')
    data=data.sort_values(['asof_candle_utc','issued_at_utc','stage']).reset_index(drop=True)
    rows=[]
    for stage,g in data.groupby('stage',sort=False):
        original_recordings=g.loc[g.record_origin.eq('recorded')].sort_values('issued_at_utc')
        first=original_recordings.iloc[0] if not original_recordings.empty else g.iloc[0]
        latest=g.iloc[-1]
        shift=int((latest.middle_utc-first.middle_utc).days)
        rows.append({'Stage':stage,
                     'Original middle':first.middle_utc.strftime('%b %d, %Y'),
                     'Latest middle':latest.middle_utc.strftime('%b %d, %Y'),
                     'Change':('No change' if shift==0 else f'{abs(shift)} days '+('later' if shift>0 else 'earlier')),
                     'Latest range':f"{latest.earliest_utc:%b %d, %Y} – {latest.latest_utc:%b %d, %Y}",
                     'Original observation':first.asof_candle_utc.date(),
                     'Latest observation':latest.asof_candle_utc.date(),
                     'Snapshots':len(g)})
    overview=pd.DataFrame(rows)
    # Only score the ORIGINAL saved forecast for each stage. No backdating.
    recorded=data.loc[data.record_origin.eq('recorded')].sort_values('issued_at_utc')
    earliest=pd.concat([recorded, data.loc[data.record_origin.eq('reconstructed')]], ignore_index=True)
    earliest=earliest.drop_duplicates(['stage'],keep='first').copy()
    for c in ['asof_candle_utc','earliest_utc','middle_utc','latest_utc']:
        earliest[c]=earliest[c].dt.strftime('%Y-%m-%d')
    earliest['issued_at_utc']=earliest.issued_at_utc.dt.strftime('%Y-%m-%dT%H:%M:%SZ')
    earliest['schema_version']=1
    earliest['issue_status']=earliest.record_origin.map({'recorded':'forward_forecast',
                                                         'reconstructed':'unverified_snapshot'})
    ledger=earliest.rename(columns={'stage':'stage'})
    ledger=ledger[FORECAST_COLUMNS]
    scored=evaluate_forecast_ledger(ledger,signals)
    details=data[['asof_candle_utc','stage','earliest_utc','middle_utc','latest_utc','record_origin','issued_at_utc']].copy()
    for c in ['asof_candle_utc','earliest_utc','middle_utc','latest_utc']:
        details[c]=details[c].dt.strftime('%Y-%m-%d')
    details=details.rename(columns={'asof_candle_utc':'Source candle','stage':'Stage',
                                   'earliest_utc':'Window starts','middle_utc':'Middle',
                                   'latest_utc':'Window ends',
                                   'record_origin':'Record type','issued_at_utc':'Actually recorded (UTC)'})
    details['Record type']=details['Record type'].map({'recorded':'Recorded','reconstructed':'Reconstructed later'})
    details['Actually recorded (UTC)']=details['Actually recorded (UTC)'].dt.strftime('%Y-%m-%d %H:%M UTC')
    return overview,scored,details.sort_values('Source candle',ascending=False)


def render_forecast_tracking(signals, fresh):
    st.divider()
    st.subheader('Saved cycle forecasts — original vs latest')
    st.caption('Automatic Supabase history · read-only · historical timing analogs, not price targets or trade instructions.')
    credentials=read_macro_credentials()
    if credentials is None:
        st.info('Forecast history is not connected in this Streamlit deployment. '
                'Set server-side MACRO_SUPABASE_URL and MACRO_SUPABASE_READ_KEY '
                'in the DEV app secrets to enable the read-only view. '
                'No database write permissions are required.')
        return
    try:
        records=read_macro_snapshots(*credentials)
        overview,scored,history=macro_snapshot_summary(records,signals)
    except (RuntimeError,ValueError,TypeError,KeyError,OverflowError) as exc:
        st.warning(f'Forecast history unavailable: {exc}')
        return
    if overview.empty:
        st.info('No saved macro forecasts yet. The scheduler will add forecasts when a valid UTC candle is available.')
        return
    st.dataframe(overview[['Stage','Latest range','Change']],
                 hide_index=True,use_container_width=True)
    reconstructed=sum(r.get('record_origin')=='reconstructed' for r in records)
    if reconstructed:
        st.info(f'{reconstructed} reconstructed snapshot(s) were calculated later from historical candles; '
                'they are not contemporaneous predictions and are excluded from original issuance accuracy.')
    st.caption(f"{len(records):,} snapshots loaded · latest saved candle: "
               f"{overview['Latest observation'].max():%b %d, %Y}. "
               'Original dates are preserved, never overwritten.')
    if not fresh:
        st.warning('The dashboard price feed is not freshness-verified; historical outcomes may lag.')
    with st.expander('Original predictions, accuracy and full history'):
        st.dataframe(overview[['Stage','Original middle','Latest middle','Change','Latest range']],
                     hide_index=True,use_container_width=True)
        st.markdown('**Original forecast accuracy**')
        shown=scored[['Stage','Forecast range','Actual signal date','Timing error (days)','Status']].copy()
        shown['Timing error (days)']=shown['Timing error (days)'].map(
            lambda v:'Pending' if pd.isna(v) else f'{int(v):+d} days')
        st.dataframe(shown,hide_index=True,use_container_width=True)
        st.caption('Accuracy compares forecast windows with later confirmed signals, not exact BTC bottoms/tops.')
        st.markdown('**All saved snapshots**')
        st.dataframe(history,hide_index=True,use_container_width=True)

def render_adaptive_calendar(daily, latest, fresh):
    x=adaptive_signals(daily)
    recent=x.loc[x.date.ge(pd.Timestamp('2026-11-03'))].copy()
    if recent.empty:
        st.info('No completed current-cycle candles available.')
        return
    summary_tab, research_tab = st.tabs(['Cycle timeline & saved forecasts', 'Detailed research & backtesting'])
    with summary_tab:
        render_forward_cycle_outlook(x,fresh)
        render_forecast_tracking(x,fresh)
    now=recent.iloc[-1]
    with research_tab:
        st.subheader('Phase 9K — Multi-signal EXIT risk (experimental)')
        st.caption('Early research prototype. Separates potential corrections from mature-cycle exit risk; '
                   'NOT an automatic sell decision, verified peak forecast, or calibrated probability. '
                   'No Supabase writes. Existing original signals and forecasts remain unchanged.')
        try:
            exit_risk = build_exit_risk(daily)
            exit_now = exit_risk.iloc[-1]
            metrics_9k = st.columns(4)
            metrics_9k[0].metric('Exit-risk state', str(exit_now.exit_risk_state))
            metrics_9k[1].metric('Independent warnings', f'{int(exit_now.independent_warnings)}/3')
            metrics_9k[2].metric('Cycle maturity',
                                  'Mature watch' if bool(exit_now.mature_cycle) else 'Early cycle')
            metrics_9k[3].metric('90-day close drawdown',
                                  f'{exit_now.drawdown_90d_pct:.1f}%' if pd.notna(exit_now.drawdown_90d_pct) else 'Not ready')
            explanations = pd.DataFrame([
                {'Signal': 'Distribution >= 70', 'Present': bool(exit_now.distribution_warning)},
                {'Signal': 'Below declining SMA90', 'Present': bool(exit_now.trend_warning)},
                {'Signal': 'Weekly RSI fade after overheating', 'Present': bool(exit_now.momentum_warning)},
                {'Signal': 'At least 20% off prior 90-day closing high', 'Present': bool(exit_now.drawdown_warning)},
            ])
            st.dataframe(explanations, hide_index=True, use_container_width=True)
            with st.expander('EXIT risk state transitions — chronological research'):
                events_9k = exit_risk.loc[exit_risk.state_change].tail(40)
                st.dataframe(events_9k[['date','close','days_since_midterm',
                                        'independent_warnings','exit_risk_state']],
                             hide_index=True, use_container_width=True)
            st.markdown('**Phase 9K — Step 2: Historical exit-risk validation**')
            st.caption('Retrospective scoring of the unchanged Step 1 classifier. '
                       'A historical cycle peak is identified only after the cycle ends; '
                       'it is never used to generate warnings. Counts refer to transitions '
                       'into Elevated / High risk, not every day spent in those states.')
            summary_9k, episodes_9k = evaluate_exit_history(exit_risk)
            if summary_9k.empty:
                st.info('No complete historical cycles in the current dataset for 9K validation.')
            else:
                st.dataframe(summary_9k, hide_index=True, use_container_width=True,
                             column_config={
                                 'Peak close ($)': st.column_config.NumberColumn(format='$%.2f'),
                             })
                with st.expander('Phase 9K — historical warning episodes and subsequent returns'):
                    if episodes_9k.empty:
                        st.info('No elevated/high exit warnings during completed historical cycles.')
                    else:
                        st.dataframe(episodes_9k, hide_index=True, use_container_width=True,
                                     column_config={
                                         'BTC close ($)': st.column_config.NumberColumn(format='$%.2f'),
                                     })
                st.caption('Early alerts >180 days before the hindsight peak are potential '
                           'false alarms, not automatically proven false signals. '
                           'No nearby alert indicates a missed advance-warning opportunity '
                           'under this 180-day test. Forward returns are hindsight outcomes, '
                           'not inputs to the signal. The ongoing 2026 cycle is excluded.')
            st.markdown('**Phase 9K — Step 3: Early cycle-top watch (candidate model)**')
            st.caption('Separate PRE-breakdown candidate: momentum exhaustion near a recent high, '
                       'plus distribution pressure and/or trend deceleration, with a two-candle '
                       'confirmation and a >=360-day maturity hypothesis. Not a SELL order. '
                       'Thresholds were not fitted to the historical peaks; keep Step 2 as baseline.')
            early_9k = build_early_top_watch(exit_risk)
            early_now = early_9k.iloc[-1]
            metrics_early = st.columns(3)
            metrics_early[0].metric('Early top watch', str(early_now.early_top_state))
            metrics_early[1].metric('Momentum exhaustion',
                                    'Yes' if bool(early_now.momentum_exhaustion) else 'No')
            metrics_early[2].metric('Supporting conditions',
                                    f'{int(early_now.trend_deceleration) + int(early_now.distribution_pressure)}/2')
            detail_early = pd.DataFrame([
                {'Condition': 'Near 90-day close high (within 15%)', 'Present': bool(early_now.near_high)},
                {'Condition': 'Weekly RSI faded >=10 after prior >=70', 'Present': bool(early_now.momentum_exhaustion)},
                {'Condition': '30-day return deceleration', 'Present': bool(early_now.trend_deceleration)},
                {'Condition': 'Distribution >=60', 'Present': bool(early_now.distribution_pressure)},
                {'Condition': 'At least 360 days since midterm', 'Present': bool(early_now.cycle_eligible)},
            ])
            st.dataframe(detail_early, hide_index=True, use_container_width=True)
            early_summary, early_episodes = evaluate_early_top_watch(early_9k)
            if early_summary.empty:
                st.info('Step 3 needs complete archived cycles before scoring.')
            else:
                st.markdown('**Early-watch historical evaluation — compare with Step 2 above**')
                st.dataframe(early_summary, hide_index=True, use_container_width=True)
                with st.expander('Step 3 early-watch episodes and forward returns'):
                    if early_episodes.empty:
                        st.info('No qualifying early-top watch transitions in completed cycles.')
                    else:
                        st.dataframe(early_episodes, hide_index=True, use_container_width=True)
            st.caption('A peak is known only in hindsight. Premature alerts are potential false '
                       'alarms; alert counts and 30/90/180d returns are exploratory, not '
                       'out-of-sample performance. The ongoing cycle is excluded.')
            st.markdown('**Phase 9K — Step 4: Competing exit-watch models (research only)**')
            st.caption('Three causal hypotheses compared using identical retrospective 180-day windows. '
                       'Momentum Step 3 remains unchanged; trend deterioration and cycle-aware '
                       'distribution are independent candidates. None is a SELL order or validated probability.')
            comparison_9k = build_candidate_comparison(exit_risk, early_9k)
            compare_now = comparison_9k.iloc[-1]
            st.dataframe(pd.DataFrame([
                {'Candidate': name, 'Current watch': bool(compare_now[name]),
                 'New alert today': bool(compare_now[name + ' alert'])}
                for name in MODEL_NAMES
            ]), hide_index=True, use_container_width=True)
            compare_summary, compare_episodes = evaluate_candidate_comparison(comparison_9k)
            if compare_summary.empty:
                st.info('Step 4 requires completed historical cycles for evaluation.')
            else:
                st.dataframe(compare_summary, hide_index=True, use_container_width=True)
                st.caption('Premature = >180 days before hindsight peak, not automatically a false alarm. '
                           'Three cycles alone cannot establish out-of-sample accuracy.')
                cycle_options = sorted(compare_summary.Cycle.unique())
                chosen = st.selectbox('Historical cycle — BTC close and warning markers',
                                      cycle_options, index=len(cycle_options)-1,
                                      key='exit_step4_cycle')
                from macro_exit_validation import CYCLE_BOUNDS
                begin, finish = CYCLE_BOUNDS[int(chosen)]
                section = comparison_9k.loc[(comparison_9k.date >= pd.Timestamp(begin)) &
                                            (comparison_9k.date < pd.Timestamp(finish))]
                if not section.empty:
                    fig = go.Figure()
                    fig.add_trace(go.Scatter(x=section.date, y=section.close,
                                             name='BTC daily close', mode='lines',
                                             line=dict(color='#60a5fa', width=2)))
                    peak = section.loc[section.close.idxmax()]
                    fig.add_trace(go.Scatter(x=[peak.date], y=[peak.close], mode='markers',
                                             name='Peak (hindsight only)',
                                             marker=dict(color='#e11d48', symbol='star', size=13)))
                    for name, color, shape in zip(MODEL_NAMES,
                                                   ('#eab308', '#a855f7', '#f97316'),
                                                   ('circle', 'diamond', 'triangle-up')):
                        hits = section.loc[section[name + ' alert']]
                        fig.add_trace(go.Scatter(x=hits.date, y=hits.close, mode='markers',
                                                 name=name,
                                                 marker=dict(color=color, symbol=shape, size=9),
                                                 hovertemplate='%{x|%Y-%m-%d} | $%{y:,.0f}<extra>%{fullData.name}</extra>'))
                    fig.update_layout(height=430, margin=dict(l=10, r=10, t=15, b=10),
                                      hovermode='closest', xaxis_title='Date',
                                      yaxis_title='BTC close (USD)',
                                      legend=dict(orientation='h', y=-.25))
                    st.plotly_chart(fig, use_container_width=True)
                with st.expander('Step 4 alerts — timing and 30/90/180-day subsequent returns'):
                    if compare_episodes.empty:
                        st.info('No historical candidate alerts.')
                    else:
                        st.dataframe(compare_episodes, hide_index=True, use_container_width=True)
            st.markdown('**Phase 9K — Step 5: Trend confirmation and alert-noise research**')
            st.caption('Compare unchanged Step 4 trend deterioration with three causal '
                       'confirmation hypotheses. Two completed candles for new confirmation '
                       'states; 45-day alert cooldown to avoid repeated notifications. '
                       'No trade orders, tuning against peaks, or Supabase writes.')
            confirmation_9k = build_confirmations(comparison_9k)
            current_5 = confirmation_9k.iloc[-1]
            st.dataframe(pd.DataFrame([
                {'Candidate': name, 'Current watch': bool(current_5[name]),
                 'New alert on latest candle': bool(current_5[name + ' alert'])}
                for name in CONFIRMATION_NAMES
            ]), hide_index=True, use_container_width=True)
            confirm_summary, confirm_episodes = evaluate_confirmations(confirmation_9k)
            if confirm_summary.empty:
                st.info('Step 5 needs complete historical cycles for comparison.')
            else:
                st.dataframe(confirm_summary, hide_index=True, use_container_width=True)
                st.caption('A promising confirmation should reduce premature alerts '
                           'without losing meaningful advance warnings. Peak proximity '
                           'and forward returns are hindsight scoring only, never inputs.')
                grouped = confirm_summary.groupby('Candidate', sort=False).agg(
                    cycles_with_advance_warning=('Advance warning found','sum'),
                    premature_alerts=('Premature (>180d)','sum'),
                    nearby_alerts=('Within 180d before peak','sum'),
                    post_peak_alerts=('After peak','sum'),
                ).reset_index().rename(columns={
                    'cycles_with_advance_warning':'Cycles warned',
                    'premature_alerts':'Premature alerts',
                    'nearby_alerts':'Nearby alerts',
                    'post_peak_alerts':'Post-peak alerts',
                })
                st.markdown('**Cross-cycle comparison**')
                st.dataframe(grouped, hide_index=True, use_container_width=True)
                with st.expander('Step 5 — warning dates, peak distance, and 30/90/180-day returns'):
                    if confirm_episodes.empty:
                        st.info('No alerts in completed cycles for the Step 5 candidates.')
                    else:
                        st.dataframe(confirm_episodes, hide_index=True, use_container_width=True)
            st.markdown('**Phase 9K — Step 6: Persistence, trend structure, and price-damage research**')
            st.caption('Does a longer-lived trend warning or SMA30/SMA90 structure reduce noise? '
                       'All new signals use current/prior daily candles only. Drawdown is measured '
                       'against already-observed 90/365-day highs, never the eventual peak.')
            structure_9k = build_structure_candidates(comparison_9k)
            newest_6 = structure_9k.iloc[-1]
            cols_6 = st.columns(3)
            cols_6[0].metric('Latest observed drawdown from 90d high',
                             f'{float(newest_6.drawdown_from_90d_observed_high_pct):.1f}%')
            cols_6[1].metric('Latest observed drawdown from 365d high',
                             f'{float(newest_6.drawdown_from_365d_observed_high_pct):.1f}%')
            cols_6[2].metric('Consecutive trend + maturity days',
                             str(int(newest_6.trend_watch_run_days)))
            st.dataframe(pd.DataFrame([
                {'Candidate': name, 'Current watch': bool(newest_6[name]),
                 'New alert on latest candle': bool(newest_6[name + ' alert'])}
                for name in STRUCTURE_NAMES
            ]), hide_index=True, use_container_width=True)
            structure_summary, structure_events, structure_cross = evaluate_structure_candidates(structure_9k)
            if structure_summary.empty:
                st.info('Step 6 needs completed historical cycles before scoring.')
            else:
                st.markdown('**Cross-cycle Step 6 comparison**')
                st.dataframe(structure_cross, hide_index=True, use_container_width=True)
                with st.expander('Step 6 — cycle-by-cycle warning timing'):
                    st.dataframe(structure_summary, hide_index=True, use_container_width=True)
                with st.expander('Step 6 — price damage at alert and forward outcomes'):
                    if structure_events.empty:
                        st.info('No Step 6 candidate alerts in completed cycles.')
                    else:
                        st.dataframe(structure_events, hide_index=True, use_container_width=True)
                st.caption('A reduction in the number of alerts is not automatically better: '
                           'check whether warnings become late or miss peaks. Future BTC returns '
                           'and hindsight peaks are evaluation labels only. Three cycles do not '
                           'demonstrate reliable out-of-sample prediction.')
            st.markdown('**Phase 9K — Step 7: Exit-watch usefulness and false-exit exposure**')
            st.caption('Compare the unchanged Step 5 baseline and the Step 6 five-day persistence candidate. '
                       'At-alert price damage uses only known previous closes; future price paths and '
                       'cycle peaks are strictly retrospective evaluation labels. This is not a sell strategy.')
            outcomes_cycles, outcomes_alerts, outcomes_cross = evaluate_warning_outcomes(structure_9k)
            if outcomes_cycles.empty:
                st.info('Step 7 needs completed historical cycles to assess warning outcomes.')
            else:
                st.markdown('**Cross-cycle warning quality**')
                st.dataframe(outcomes_cross, hide_index=True, use_container_width=True)
                st.caption('Premature means over 180 days before the eventual hindsight peak; it is NOT '
                           'a proven false signal. Missed upside is the maximum subsequent closing-price '
                           'gain over 90 days, not an achievable trading return. Incomplete follow-up '
                           'windows are excluded from return medians rather than counted as zero.')
                st.markdown('**Signal stability and cycle-by-cycle timing**')
                st.dataframe(outcomes_cycles, hide_index=True, use_container_width=True)
                with st.expander('Step 7 — each warning: price damage, possible missed upside, and forward drawdowns'):
                    if outcomes_alerts.empty:
                        st.info('No alerts in completed historical cycles.')
                    else:
                        chosen_7 = st.selectbox('Step 7 candidate', STEP7_CANDIDATES,
                                                index=1, key='exit_step7_candidate')
                        st.dataframe(outcomes_alerts.loc[outcomes_alerts.Candidate.eq(chosen_7)],
                                     hide_index=True, use_container_width=True)
                st.caption('Watch episodes describe consecutive active-state runs; cooldown-suppressed '
                           'alerts still count toward watch duration. Cycle-end-censored episode lengths '
                           'are observational, not completed episode durations. Three historical cycles '
                           'are insufficient to establish out-of-sample reliability.')
            st.markdown('**Phase 9K — Step 8: Robustness, sensitivity, and chronological holdouts**')
            st.caption('Fixed research grid: persistence 3–7 consecutive days and maturity '
                       '450/540/630 days. Each candidate uses a 45-day alert cooldown. '
                       'All candidate signals use current and earlier candles only; '
                       'future cycle peaks are used ONLY to score historical warnings.')
            robustness_9k = build_robustness_grid(comparison_9k)
            robust_cycle, robust_grid = score_robustness(robustness_9k)
            if robust_cycle.empty:
                st.info('Step 8 needs completed historical cycles to score sensitivity.')
            else:
                predefined = robust_grid.loc[
                    robust_grid['Persistence (days)'].eq(5) &
                    robust_grid['Maturity (days)'].eq(540)]
                st.markdown('**Predefined five-day / 540-day reference**')
                st.dataframe(predefined, hide_index=True, use_container_width=True)
                st.markdown('**Full fixed-parameter sensitivity grid**')
                st.dataframe(robust_grid, hide_index=True, use_container_width=True)
                st.caption('Premature alerts are >180 days before the final hindsight peak, '
                           'not necessarily failed warnings. Median 90-day upside is a '
                           'retrospective maximum, not an achievable return. Sideways market '
                           'means a 90-day close range <=20% and absolute 90-day return <=10%.')
                st.markdown('**Chronological train-earlier / test-later evaluation**')
                st.caption('The candidate selected using completed earlier cycles is evaluated '
                           'on the next cycle. This is a small-sample retrospective holdout, '
                           'NOT an independent live or statistically reliable validation. '
                           'No parameters are changed in the existing live model.')
                holds_8 = chronological_holdouts(robust_cycle)
                if holds_8.empty:
                    st.info('Need at least two completed historical cycles for holdout comparison.')
                else:
                    st.dataframe(holds_8, hide_index=True, use_container_width=True)
                with st.expander('Step 8 — per-cycle sensitivity details'):
                    st.dataframe(robust_cycle, hide_index=True, use_container_width=True)
            st.markdown('**Phase 9K — Step 9: Adaptive caution and exit-watch tiers (research)**')
            st.caption('Three fixed, nested point-in-time caution levels: 3-day / 450-day early '
                       'caution, 5-day / 540-day persistent deterioration, and 6-day / '
                       '630-day elevated exit watch. We do not automatically classify '
                       'the highest level as a SELL. Each tier has its own 45-day alert '
                       'cooldown; states update on completed daily candles regardless of cooldown.')
            adaptive_9k = build_adaptive_watches(robustness_9k)
            latest_9 = adaptive_9k.iloc[-1]
            indicators_9 = st.columns(3)
            indicators_9[0].metric('Adaptive research state', str(latest_9.step9_state))
            indicators_9[1].metric('Risk severity (0–3)', str(int(latest_9.step9_severity)))
            indicators_9[2].metric('Escalation on latest candle',
                                   'Yes' if bool(latest_9.step9_escalated) else 'No')
            st.dataframe(pd.DataFrame([
                {'Research tier': tier, 'Current watch': bool(latest_9.step9_severity >= level),
                 'New alert today': bool(latest_9[tier+' alert']),
                 'State change today': bool(latest_9.step9_changed)}
                for level, tier in enumerate(STEP9_TIERS, 1)
            ]), hide_index=True, use_container_width=True)
            step9_cycles, step9_summary, step9_events = evaluate_adaptive_watches(adaptive_9k)
            if step9_summary.empty:
                st.info('Step 9 needs completed historical cycles for retrospective scoring.')
            else:
                st.markdown('**Fixed-tier historical comparison**')
                st.dataframe(step9_summary, hide_index=True, use_container_width=True)
                with st.expander('Step 9 — warning timing by completed cycle'):
                    st.dataframe(step9_cycles, hide_index=True, use_container_width=True)
                with st.expander('Step 9 — individual alert outcomes and missed-upside exposure'):
                    st.dataframe(step9_events, hide_index=True, use_container_width=True)
                with st.expander('Step 9 — historical price and severity timeline'):
                    cycle_9 = st.selectbox('Completed cycle for adaptive tier review',
                                           sorted(step9_cycles.Cycle.unique()),
                                           index=len(step9_cycles.Cycle.unique())-1,
                                           key='exit_step9_cycle')
                    from macro_exit_validation import CYCLE_BOUNDS as STEP9_BOUNDS
                    begin_9, end_9 = STEP9_BOUNDS[int(cycle_9)]
                    segment_9 = adaptive_9k.loc[
                        (adaptive_9k.date >= pd.Timestamp(begin_9)) &
                        (adaptive_9k.date < pd.Timestamp(end_9))]
                    fig_9 = go.Figure()
                    fig_9.add_trace(go.Scatter(x=segment_9.date, y=segment_9.close,
                                              mode='lines', name='BTC close',
                                              line=dict(color='#60a5fa',width=2)))
                    for tier_9 in STEP9_TIERS:
                        hits_9 = segment_9.loc[segment_9[tier_9+' alert']]
                        fig_9.add_trace(go.Scatter(x=hits_9.date, y=hits_9.close,
                                                  mode='markers', name=tier_9,
                                                  marker=dict(color=STEP9_COLORS[tier_9],size=9),
                                                  hovertemplate='%{x|%Y-%m-%d} | $%{y:,.0f}<extra>%{fullData.name}</extra>'))
                    fig_9.update_layout(height=420, margin=dict(l=10,r=10,t=10,b=10),
                                        hovermode='closest', xaxis_title='Date',
                                        yaxis_title='BTC close (USD)',
                                        legend=dict(orientation='h',y=-.25))
                    st.plotly_chart(fig_9, use_container_width=True)
            st.markdown('**Phase 9K — Step 10: Tier escalation and historical outcomes**')
            st.caption('Read-only evaluation of the unchanged Step 9 tiers. An episode begins '
                       'when severity rises above zero and ends when it returns to zero. '
                       'Escalation, maximum future returns, and completed-cycle peak dates '
                       'are retrospective labels, NEVER inputs to a real-time warning.')
            episodes_10, cycles_10, tiers_10 = evaluate_escalation(adaptive_9k)
            if cycles_10.empty:
                st.info('Step 10 requires completed historical cycles to evaluate escalation.')
            else:
                st.markdown('**Completed-cycle watch behavior**')
                st.dataframe(cycles_10, hide_index=True, use_container_width=True)
                st.markdown('**Outcome by highest tier ultimately reached (hindsight grouping)**')
                st.caption('Episodes are grouped by the maximum tier reached later in that '
                           'episode; this is NOT information available at the original '
                           'caution date. Forward return statistics omit incomplete windows.')
                st.dataframe(tiers_10, hide_index=True, use_container_width=True)
                with st.expander('Step 10 — each watch episode and 7/30/90-day price outcomes'):
                    st.dataframe(episodes_10, hide_index=True, use_container_width=True)
                with st.expander('Step 10 — severity timeline by completed cycle'):
                    cycle_10 = st.selectbox('Cycle for Step 10 timeline',
                         sorted(cycles_10.Cycle.unique()),
                         index=len(cycles_10.Cycle.unique()) - 1,
                         key='exit_step10_cycle')
                    from macro_exit_validation import CYCLE_BOUNDS as STEP10_BOUNDS
                    b10, e10 = STEP10_BOUNDS[int(cycle_10)]
                    part_10 = adaptive_9k.loc[
                        adaptive_9k.date.ge(pd.Timestamp(b10)) &
                        adaptive_9k.date.lt(pd.Timestamp(e10))]
                    graphic_10 = go.Figure()
                    graphic_10.add_trace(go.Scatter(x=part_10.date, y=part_10.close,
                        name='BTC daily close', mode='lines',
                        line=dict(color='#60a5fa', width=2)))
                    for level_10, tier_10 in enumerate(STEP9_TIERS, 1):
                        state_10 = part_10.loc[part_10.step9_severity.eq(level_10)]
                        graphic_10.add_trace(go.Scatter(x=state_10.date, y=state_10.close,
                            name=tier_10 + ' days', mode='markers',
                            marker=dict(color=STEP9_COLORS[tier_10], size=4, opacity=.55),
                            hovertemplate='%{x|%Y-%m-%d} | $%{y:,.0f}<extra>%{fullData.name}</extra>'))
                    peak_10 = part_10.loc[part_10.close.idxmax()]
                    graphic_10.add_vline(x=peak_10.date.timestamp() * 1000,
                        line_dash='dot', line_color='#94a3b8')
                    graphic_10.update_layout(height=420,
                        margin=dict(l=10,r=10,t=10,b=10),
                        xaxis_title='Completed candle date',
                        yaxis_title='BTC close (USD)',
                        legend=dict(orientation='h',y=-.25))
                    st.plotly_chart(graphic_10, use_container_width=True)
            with st.expander('Step 10 — latest point-in-time tier transitions'):
                changes_10 = latest_transition_history(adaptive_9k)
                if changes_10.empty:
                    st.info('No tier transitions observed in loaded candles.')
                else:
                    st.dataframe(changes_10, hide_index=True, use_container_width=True)
            st.caption('A fade-out is not proof of a false alarm; an escalation is not proof '
                       'of an accurate top forecast. Only three completed cycles are '
                       'available. This step does not place trades, change thresholds, '
                       'rewrite snapshots, or modify automated jobs.')
            st.markdown('**Phase 9K — Step 11: At-activation decision-quality research**')
            st.caption('Compare warnings at the ACTUAL day each severity threshold was first crossed, '
                       'not by the highest level reached later. Future prices are retrospective outcomes '
                       'only; no signal rules or stored data are modified.')
            events_11, quality_11, cycle_quality_11 = evaluate_activation_quality(adaptive_9k)
            if events_11.empty:
                st.info('Step 11 requires complete historical cycles and qualifying alert crossings.')
            else:
                st.markdown('**Cross-cycle quality measured at tier activation**')
                st.dataframe(quality_11, hide_index=True, use_container_width=True)
                st.caption('A sustained-downside proxy means BTC fell at least 20% at some point '
                           'in 90 days and remained at least 10% below the activation close on day 90. '
                           'A rebound proxy means at least 20% upside during 90 days AND a positive '
                           'day-90 return. Both definitions are retrospective, arbitrary diagnostic '
                           'labels, NOT market-top predictions. Incomplete windows are omitted.')
                st.markdown('**Outcome comparison by completed cycle**')
                st.dataframe(cycle_quality_11, hide_index=True, use_container_width=True)
                with st.expander('Step 11 — every level crossing and 7/30/90-day path'):
                    sel_11 = st.selectbox('Tier to inspect at activation',
                        ['All tiers', 'Early caution', 'Persistent deterioration', 'Elevated exit watch'],
                        key='exit_step11_tier')
                    visible_11 = events_11 if sel_11 == 'All tiers' else events_11.loc[
                        events_11['Tier entered'].eq(sel_11)]
                    st.dataframe(visible_11, hide_index=True, use_container_width=True)
                st.markdown('**Illustrative 30-day cash-vs-hold diagnostic (Level 3 only)**')
                st.caption('This is NOT a trade recommendation or executable backtest. '
                           'For each non-overlapping Elevated Exit Watch activation, the toy comparison '
                           'assumes acting at the NEXT completed daily close and re-entering '
                           '30 closes later. Cash earns zero; assumed 0.2% per leg covers fees/slippage. '
                           'No taxes, funding, spread variation, or intraday execution are modeled. '
                           'The same fixed 30-day window is used regardless of what prices later did.')
                cash_11 = illustrative_30d_cash_comparison(adaptive_9k,
                                                           tier=3, one_way_cost_pct=.2)
                if cash_11.empty:
                    st.info('No complete 30-day hypothetical comparison windows.')
                else:
                    avg_11 = cash_11['Cash minus hold (% points)'].mean()
                    n_11 = len(cash_11)
                    st.metric('Average cash-minus-hold over complete 30d experiments',
                              f'{avg_11:+.2f} percentage points',
                              help=f'{n_11} non-overlapping historical experiments, NOT a forecast')
                    with st.expander('Step 11 — inspect the hypothetical windows'):
                        st.dataframe(cash_11, hide_index=True, use_container_width=True)
            st.markdown('**Phase 9K — Step 12: Market regime and cycle-context research**')
            st.caption('Experimental, descriptive price-based regimes computed from current and prior '
                       'completed daily closes only. Regimes are NOT independently validated, '
                       'market-top predictors, trading instructions, or probabilities. '
                       'Step 9 tier thresholds and Step 11 activation dates are unchanged.')
            regime_12 = build_regime_context(adaptive_9k)
            latest_12 = regime_12.iloc[-1]
            cols_12 = st.columns(4)
            cols_12[0].metric('Observed market regime', str(latest_12.regime_context))
            cols_12[1].metric('Vs. SMA90',
                 f'{float(latest_12.regime_vs_sma90_pct):+.1f}%' if pd.notna(latest_12.regime_vs_sma90_pct) else 'N/A')
            cols_12[2].metric('Vs. SMA180',
                 f'{float(latest_12.regime_vs_sma180_pct):+.1f}%' if pd.notna(latest_12.regime_vs_sma180_pct) else 'N/A')
            cols_12[3].metric('Observed 365d drawdown',
                 f'{float(latest_12.regime_365d_drawdown_pct):.1f}%' if pd.notna(latest_12.regime_365d_drawdown_pct) else 'N/A')
            st.caption('Bull-market correction requires price weakness with partial long-trend support; '
                       'possible transition requires near-high short-trend deterioration after long-trend strength; '
                       'established bearish deterioration requires broader sustained breakdown. '
                       'Unclassified means ambiguous or insufficient context—not safety.')
            joined_12, summary_12, cycles_regime_12 = evaluate_regime_activations(regime_12, events_11)
            if summary_12.empty:
                st.info('No completed, regime-qualified activation windows for Step 12.')
            else:
                st.markdown('**90-day outcomes by regime KNOWN at warning activation**')
                st.dataframe(summary_12, hide_index=True, use_container_width=True)
                st.markdown('**Regime context across completed cycles**')
                st.dataframe(cycles_regime_12, hide_index=True, use_container_width=True)
                st.caption('The same event may enter multiple tiers; rows are not independent samples. '
                           'Sustained-downside and rebound definitions come from Step 11. '
                           'Forward returns are hindsight outcomes, NOT regime inputs.')
            with st.expander('Step 12 — individual warning activations with same-day regimes'):
                if joined_12.empty:
                    st.info('No completed-cycle warning activations available.')
                else:
                    st.dataframe(joined_12, hide_index=True, use_container_width=True)
            with st.expander('Step 12 — BTC price and market-regime timeline'):
                regime_history_12 = regime_histories(regime_12)
                cycle_opts_12 = (sorted(regime_history_12.Cycle.astype(int).unique().tolist())
                                 if not regime_history_12.empty else [])
                if not cycle_opts_12:
                    st.info('Historical cycles are not complete in the loaded data.')
                else:
                    chosen_12 = st.selectbox('Completed cycle for Step 12', cycle_opts_12,
                                            index=len(cycle_opts_12)-1, key='exit_step12_cycle')
                    from macro_exit_validation import CYCLE_BOUNDS as STEP12_BOUNDS
                    begin_12, end_12 = STEP12_BOUNDS[chosen_12]
                    part_12 = regime_12.loc[(regime_12.date >= pd.Timestamp(begin_12)) &
                                              (regime_12.date < pd.Timestamp(end_12))]
                    fig_12 = go.Figure()
                    fig_12.add_trace(go.Scatter(x=part_12.date, y=part_12.close,
                        name='BTC daily close', mode='lines',
                        line=dict(color='#60a5fa', width=2)))
                    for state_12, color_12 in REGIME_COLORS.items():
                        subset_12 = part_12.loc[part_12.regime_context.eq(state_12)]
                        if not subset_12.empty:
                            fig_12.add_trace(go.Scatter(x=subset_12.date, y=subset_12.close,
                                name=state_12, mode='markers',
                                marker=dict(color=color_12, size=4, opacity=.65),
                                hovertemplate='%{x|%Y-%m-%d} | $%{y:,.0f}<extra>%{fullData.name}</extra>'))
                    fig_12.update_layout(height=440, margin=dict(l=10,r=10,t=10,b=10),
                        xaxis_title='Completed candle date', yaxis_title='BTC close (USD)',
                        legend=dict(orientation='h', y=-.3))
                    st.plotly_chart(fig_12, use_container_width=True)
            st.markdown('**Phase 9K — Step 13: Bearish-regime audit and transition research**')
            st.caption('Read-only research. Step 12 classifications remain unchanged. '
                       'Audit the bearish conditions on the most recent completed candle; '
                       'then compare separate, point-in-time market-transition labels '
                       'and retrospective 90-day outcomes. Not validated SELL signals.')
            transition_13 = build_transition_audit(regime_12)
            now_13 = transition_13.iloc[-1]
            cols_13 = st.columns(3)
            cols_13[0].metric('Step 12 regime (unchanged)', str(now_13.regime_context))
            cols_13[1].metric('Step 13 research context', str(now_13.step13_transition_state))
            cols_13[2].metric('Days in current research state', int(now_13.step13_state_age))
            st.markdown('**Why the existing Step 12 bearish condition did or did not trigger**')
            st.dataframe(bearish_audit_table(transition_13),
                         hide_index=True, use_container_width=True)
            st.caption('Step 12 requires: close below SMA180 AND SMA90 below SMA180 AND '
                       'SMA90 declining versus 10 days earlier, plus either an 8% SMA180 '
                       'shortfall or 30% observed-365d drawdown. The first three '
                       'are all required; a large drawdown alone cannot satisfy the rule.')
            st.markdown('**Current observable transition features**')
            current_features_13 = pd.DataFrame([{
                'Last candle': now_13.date.date().isoformat(),
                '30d return (%)': now_13.audit_30d_return_pct,
                'Prior 30d return (%)': now_13.audit_prior30d_return_pct,
                'SMA30 slope over 10d (%)': now_13.audit_sma30_slope10_pct,
                'SMA90 slope over 10d (%)': now_13.audit_sma90_slope10_pct,
                'Vs SMA30 (%)': now_13.audit_vs_sma30_pct,
                '90d drawdown (%)': now_13.audit_90d_drawdown_pct,
                '365d drawdown (%)': now_13.audit_365d_drawdown_pct,
            }])
            st.dataframe(current_features_13, hide_index=True, use_container_width=True)
            transitions_13, summary_13 = transition_event_study(transition_13)
            st.markdown('**Historical 90-day outcomes after a research-state transition**')
            if summary_13.empty:
                st.info('No complete, historical 90-day transition windows to compare.')
            else:
                st.dataframe(summary_13, hide_index=True, use_container_width=True)
            st.caption('These state changes are exploratory research and may occur repeatedly. '
                       'Historical events and future 90-day prices are evaluation-only, '
                       'not inputs to the state classification. Completed-cycle samples '
                       'are small, overlapping, and not independent tests.')
            with st.expander('Step 13 — individual transitions and 90-day outcomes'):
                if transitions_13.empty:
                    st.info('No transition events in completed cycles.')
                else:
                    st.dataframe(transitions_13, hide_index=True, use_container_width=True)
            with st.expander('Step 13 — BTC price and transition timeline'):
                from macro_exit_validation import CYCLE_BOUNDS as STEP13_BOUNDS
                options_13 = [cycle_13 for cycle_13, (start_13, end_13) in STEP13_BOUNDS.items()
                              if transition_13.date.iloc[0] <= pd.Timestamp(start_13)
                              and transition_13.date.iloc[-1] >= pd.Timestamp(end_13)-pd.Timedelta(days=1)]
                if not options_13:
                    st.info('No fully observed historical cycle in the available daily closes.')
                else:
                    selected_13 = st.selectbox('Completed cycle for Step 13', options_13,
                                               index=len(options_13)-1, key='exit_step13_cycle')
                    start_13, end_13 = STEP13_BOUNDS[selected_13]
                    history_13 = transition_13.loc[
                        transition_13.date.ge(pd.Timestamp(start_13)) &
                        transition_13.date.lt(pd.Timestamp(end_13))]
                    fig_13 = go.Figure()
                    fig_13.add_trace(go.Scatter(x=history_13.date, y=history_13.close,
                                    name='BTC daily close', mode='lines',
                                    line=dict(color='#60a5fa', width=2)))
                    for state_13, color_13 in TRANSITION_COLORS.items():
                        entries_13 = history_13.loc[
                            history_13.step13_transition_state.eq(state_13) &
                            history_13.step13_state_change]
                        if not entries_13.empty:
                            fig_13.add_trace(go.Scatter(
                                x=entries_13.date, y=entries_13.close,
                                name=state_13, mode='markers',
                                marker=dict(color=color_13, size=8, symbol='circle'),
                                hovertemplate='%{x|%Y-%m-%d} | $%{y:,.0f}<extra>%{fullData.name}</extra>'))
                    fig_13.update_layout(height=440, margin=dict(l=10,r=10,t=10,b=10),
                        xaxis_title='Completed candle date', yaxis_title='BTC close (USD)',
                        legend=dict(orientation='h', y=-.3))
                    st.plotly_chart(fig_13, use_container_width=True)
            st.caption('Step 13 is a separate, uncalibrated research classification. '
                       'No original BUY/HOLD/EXIT signal, Step 12 regime, Supabase '
                       'record, automatic job, or production file is modified.')
            st.markdown('**Phase 9K — Step 14: Two-stage bearish-structure research**')
            st.caption('Experimental, read-only comparison: Stage A recognizes severe observed '
                       'deterioration without requiring the SMA90/SMA180 crossover. Stage B '
                       'adds the crossover. Both require two completed daily candles. '
                       'Neither is a SELL instruction or validated probability.')
            bear_14 = build_bear_stages(transition_13)
            now_14 = bear_14.iloc[-1]
            cols_14 = st.columns(4)
            cols_14[0].metric('Current research stage', str(now_14.step14_label))
            cols_14[1].metric('30d price return', f'{now_14.step14_30d_return_pct:+.1f}%' if pd.notna(now_14.step14_30d_return_pct) else 'N/A')
            cols_14[2].metric('365d observed drawdown', f'{now_14.step14_365d_drawdown_pct:+.1f}%' if pd.notna(now_14.step14_365d_drawdown_pct) else 'N/A')
            cols_14[3].metric('Below SMA180', f'{now_14.step14_audit_vs_sma180_pct:+.1f}%' if pd.notna(now_14.step14_audit_vs_sma180_pct) else 'N/A')
            st.markdown('**Current Stage A / Stage B condition audit**')
            st.dataframe(current_stage_audit(bear_14), hide_index=True, use_container_width=True)
            st.caption('Stage A: close at least 8% below SMA180, SMA90 declining over '
                       '10 days, 30-day return <= -10%, and at least 25% observed-365d '
                       'drawdown. Stage B: Stage A plus SMA90 below SMA180. Each needs '
                       'two consecutive completed daily candles. All are exploratory thresholds.')
            stage_events_14, stage_summary_14, stage_pairing_14 = stage_event_study(bear_14)
            st.markdown('**Completed-cycle comparison — stage-entry outcomes**')
            if stage_summary_14.empty:
                st.info('No completed historical Stage A or B entry episodes in available data.')
            else:
                st.dataframe(stage_summary_14, hide_index=True, use_container_width=True)
            st.markdown('**Stage A to Stage B timing (retrospective)**')
            if stage_pairing_14.empty:
                st.info('No completed-cycle Stage A entries available for pairing.')
            else:
                stage_a_total_14 = len(stage_pairing_14)
                stage_b_reached_14 = int(stage_pairing_14['Stage B reached within 180d'].sum())
                median_delay_14 = stage_pairing_14['Days A → first B'].median()
                pair_cols_14 = st.columns(3)
                pair_cols_14[0].metric('Stage A onsets', stage_a_total_14)
                pair_cols_14[1].metric('Followed by Stage B within 180d', stage_b_reached_14)
                pair_cols_14[2].metric('Median days from A to B',
                                       f'{median_delay_14:.0f}' if pd.notna(median_delay_14) else 'N/A')
            with st.expander('Step 14 — stage-entry dates and 30/90-day outcomes'):
                if stage_events_14.empty:
                    st.info('No historical stage activations available.')
                else:
                    st.dataframe(stage_events_14, hide_index=True, use_container_width=True)
            with st.expander('Step 14 — Stage A to B pairing by completed cycle'):
                if not stage_pairing_14.empty:
                    st.dataframe(stage_pairing_14, hide_index=True, use_container_width=True)
            with st.expander('Step 14 — price and bearish-stage timeline'):
                from macro_exit_validation import CYCLE_BOUNDS as STEP14_BOUNDS
                available_14 = [cycle_14 for cycle_14, (start_14, end_14) in STEP14_BOUNDS.items()
                                if bear_14.date.iloc[0] <= pd.Timestamp(start_14)
                                and bear_14.date.iloc[-1] >= pd.Timestamp(end_14)-pd.Timedelta(days=1)]
                if not available_14:
                    st.info('No fully observed completed cycle to chart.')
                else:
                    selected_14 = st.selectbox('Completed cycle for Step 14', available_14,
                                               index=len(available_14)-1, key='exit_step14_cycle')
                    start_14, end_14 = STEP14_BOUNDS[selected_14]
                    view_14 = bear_14.loc[bear_14.date.ge(pd.Timestamp(start_14)) &
                                          bear_14.date.lt(pd.Timestamp(end_14))]
                    fig_14 = go.Figure()
                    fig_14.add_trace(go.Scatter(x=view_14.date, y=view_14.close,
                                                name='BTC daily close', mode='lines',
                                                line=dict(color='#60a5fa', width=2)))
                    for level_14, field_14, name_14 in ((1, 'step14_stage_a_onset', 'Stage A entry'),
                                                        (2, 'step14_stage_b_onset', 'Stage B entry')):
                        hits_14 = view_14.loc[view_14[field_14]]
                        if not hits_14.empty:
                            fig_14.add_trace(go.Scatter(x=hits_14.date, y=hits_14.close,
                                             name=name_14, mode='markers',
                                             marker=dict(color=STAGE_COLORS[level_14], size=10,
                                                         symbol='triangle-down' if level_14 == 2 else 'circle'),
                                             hovertemplate='%{x|%Y-%m-%d} | $%{y:,.0f}<extra>%{fullData.name}</extra>'))
                    fig_14.update_layout(height=430, margin=dict(l=10,r=10,t=10,b=10),
                                         xaxis_title='Completed daily candle', yaxis_title='BTC close (USD)',
                                         legend=dict(orientation='h', y=-.28))
                    st.plotly_chart(fig_14, use_container_width=True)
            st.caption('All stage classifications use current or earlier daily data. '
                       '30/90-day returns and Stage A→B pairing are hindsight comparisons only. '
                       'Cycles and future outcomes never enter stage classification. '
                       'Repeated events and overlapping windows are not independent samples. '
                       'No existing signals, prior regimes, Supabase rows, or scheduled jobs change.')
            st.markdown('**Phase 9K — Step 15: Early trend weakness & distinct bear episodes**')
            st.caption('Separate point-in-time early weakness from unchanged Step 14 Stage A/B. '
                       'An episode is a retrospective grouping of nonzero warning days, '
                       'with 30 fully quiet days required between independent episodes. '
                       'Grouping is never an input to a live warning or a SELL recommendation.')
            watch_15 = build_early_episode_levels(bear_14)
            last_15 = watch_15.iloc[-1]
            metric_15 = st.columns(4)
            metric_15[0].metric('Current research severity', str(last_15.step15_label))
            metric_15[1].metric('30-day return',
                 f'{last_15.step15_30d_return_pct:+.1f}%' if pd.notna(last_15.step15_30d_return_pct) else 'N/A')
            metric_15[2].metric('90-day observed drawdown',
                 f'{last_15.step15_90d_drawdown_pct:+.1f}%' if pd.notna(last_15.step15_90d_drawdown_pct) else 'N/A')
            metric_15[3].metric('SMA30 trend (10d)',
                 f'{last_15.step15_sma30_slope10_pct:+.1f}%' if pd.notna(last_15.step15_sma30_slope10_pct) else 'N/A')
            st.markdown('**Early weakness conditions — most recent completed candle**')
            st.dataframe(latest_conditions(watch_15), hide_index=True, use_container_width=True)
            st.caption('Early weakness requires close below a declining SMA30, 30-day '
                       'return <=−3%, 90-day drawdown >=8%, three completed daily candles. '
                       'Stage A/B are copied without modification from Step 14. '
                       'This model was proposed after observing previous cycles, not validated out of sample.')
            episodes_15, summary_15 = completed_cycle_episodes(watch_15)
            st.markdown('**Completed-cycle comparison — distinct deterioration episodes**')
            if summary_15.empty:
                st.info('No fully observed completed-cycle deterioration episodes available.')
            else:
                st.dataframe(summary_15, hide_index=True, use_container_width=True)
            with st.expander('Step 15 — first entry per episode, A/B timing and forward outcomes'):
                if episodes_15.empty:
                    st.info('No completed episodes to evaluate.')
                else:
                    st.dataframe(episodes_15, hide_index=True, use_container_width=True)
            with st.expander('Step 15 — BTC price and first warnings by episode'):
                from macro_exit_validation import CYCLE_BOUNDS as STEP15_BOUNDS
                completed_15 = [key_15 for key_15,(begin_15,end_15) in STEP15_BOUNDS.items()
                                if watch_15.date.iloc[0] <= pd.Timestamp(begin_15)
                                and watch_15.date.iloc[-1] >= pd.Timestamp(end_15)-pd.Timedelta(days=1)]
                if not completed_15:
                    st.info('No fully observed completed cycle to chart.')
                else:
                    selected_15 = st.selectbox('Completed cycle for Step 15', completed_15,
                                             index=len(completed_15)-1, key='exit_step15_cycle')
                    begin_15,end_15 = STEP15_BOUNDS[selected_15]
                    series_15 = watch_15.loc[watch_15.date.ge(pd.Timestamp(begin_15)) &
                                             watch_15.date.lt(pd.Timestamp(end_15))]
                    fig_15 = go.Figure()
                    fig_15.add_trace(go.Scatter(x=series_15.date, y=series_15.close,
                                                 name='BTC daily close', mode='lines',
                                                 line=dict(color='#60a5fa',width=2)))
                    prior_level_15 = series_15.step15_level.shift(1, fill_value=0)
                    for level_15, name_15 in ((1,'Early weakness'),(2,'Stage A'),(3,'Stage B')):
                        crossings_15 = series_15.loc[series_15.step15_level.ge(level_15) &
                                                      prior_level_15.lt(level_15)]
                        if not crossings_15.empty:
                            fig_15.add_trace(go.Scatter(x=crossings_15.date,y=crossings_15.close,
                                              name=name_15,mode='markers',
                                              marker=dict(color=LEVEL_COLORS[level_15],size=9),
                                              hovertemplate='%{x|%Y-%m-%d} | $%{y:,.0f}<extra>%{fullData.name}</extra>'))
                    fig_15.update_layout(height=440,margin=dict(l=10,r=10,t=10,b=10),
                                         xaxis_title='Completed candle date',yaxis_title='BTC close (USD)',
                                         legend=dict(orientation='h',y=-.3))
                    st.plotly_chart(fig_15,use_container_width=True)
            st.caption('Step 15 uses observed price history only for its point-in-time '
                       'classifications. Episode-level first Stage A/B dates and 30/90-day '
                       'returns are retrospective analysis, not forecast inputs. '
                       'One episode may include multiple warning transitions. '
                       'Results come from three previously examined cycles and are not independent validation.')
            st.markdown('**Phase 9K — Step 16: First-warning outcomes & recovery versus deterioration**')
            st.caption('Each row begins at the FIRST warning of one Step 15 deterioration episode. '
                       'All 30/90/180-day outcomes are hindsight measurements only. '
                       'Recovery means BTC revisited the observed 90-day closing high that existed '
                       'when the warning began; sustained deterioration is a separate 180-day proxy. '
                       'Warnings and all earlier research rules are unchanged.')
            detail_16, summary_16 = evaluate_first_warning_paths(watch_15)
            if detail_16.empty:
                st.info('No completed-cycle first-warning episodes available for Step 16.')
            else:
                st.markdown('**Completed-cycle comparison — outcomes after first warning**')
                st.dataframe(summary_16, hide_index=True, use_container_width=True)
                completed_16 = detail_16.loc[detail_16['180d follow-up complete']]
                metrics_16 = st.columns(4)
                metrics_16[0].metric('Distinct episodes', len(detail_16))
                metrics_16[1].metric('Complete 180-day paths', len(completed_16))
                metrics_16[2].metric('Recovered prior 90-day high',
                                     int(completed_16['180d episode outcome'].eq('Recovered prior 90d high').sum()))
                metrics_16[3].metric('Sustained deterioration',
                                     int(completed_16['180d episode outcome'].eq('Sustained deterioration').sum()))
                st.caption('Other completed paths are Mixed / neither; incomplete paths remain unresolved. '
                           'A recovery can occur after substantial temporary downside. '
                           'These categories are research diagnostics, not future forecasts or trade signals.')
                with st.expander('Step 16 — each episode, historical peak distance and 30/90/180-day outcomes'):
                    st.dataframe(detail_16, hide_index=True, use_container_width=True)
                with st.expander('Step 16 — normalized BTC price path after first warning'):
                    options_16 = sorted(detail_16.Cycle.astype(int).unique().tolist())
                    chosen_16 = st.selectbox('Completed cycle for Step 16', options_16,
                                             index=len(options_16)-1, key='exit_step16_cycle')
                    trajectories_16 = episode_paths(watch_15, detail_16, chosen_16)
                    if trajectories_16.empty:
                        st.info('No episode trajectories available for this cycle.')
                    else:
                        fig_16 = go.Figure()
                        colors_16 = {'Recovered prior 90d high':'#16a34a',
                                     'Sustained deterioration':'#dc2626',
                                     'Mixed / neither':'#f59e0b',
                                     'Unresolved — incomplete follow-up':'#94a3b8'}
                        for (episode_id_16, outcome_16), subset_16 in trajectories_16.groupby(['Episode','Outcome'],sort=True):
                            fig_16.add_trace(go.Scatter(
                                x=subset_16['Day'], y=subset_16['Return from warning (%)'],
                                mode='lines', name=f'Episode {episode_id_16}: {outcome_16}',
                                line=dict(color=colors_16.get(outcome_16,'#64748b'),width=1.8),
                                hovertemplate='Day %{x} | %{y:+.1f}%<extra>%{fullData.name}</extra>'))
                        fig_16.add_hline(y=0, line_dash='dot', line_color='#94a3b8')
                        fig_16.update_layout(height=430, margin=dict(l=10,r=10,t=10,b=10),
                                             xaxis_title='Completed daily candles since first warning',
                                             yaxis_title='BTC return from warning close (%)',
                                             legend=dict(orientation='h', y=-.35))
                        st.plotly_chart(fig_16, use_container_width=True)
            st.caption('Step 16 groups distinct historical episodes using the unchanged 30-quiet-day '
                       'rule. Future closes, recovery labels, and hindsight cycle peaks are used '
                       'only for retrospective scoring. Incomplete follow-ups are not treated as '
                       'negative outcomes. Three previously examined cycles are insufficient '
                       'to validate a future SELL strategy. No Supabase or production changes.')
            st.markdown('**Phase 9K — Step 17: Recovery strength and failed-rally research**')
            st.caption('Observe each distinct Step 15 first-warning episode after 7, 14, or 30 '
                       'completed daily closes. Indicators at each checkpoint use only data known '
                       'on that date. Subsequent 90-day returns are retrospective labels, NOT '
                       'inputs, forecasts, or executable SELL instructions.')
            detail_17, summary_17 = checkpoint_observations(watch_15, detail_16)
            if detail_17.empty:
                st.info('No completed-cycle checkpoint observations to evaluate.')
            else:
                st.markdown('**Historical outcomes by checkpoint and observed recovery state**')
                st.dataframe(summary_17, hide_index=True, use_container_width=True)
                st.caption('Checkpoints from one warning episode are correlated and should not '
                           'be counted as independent cases. Incomplete future windows are excluded '
                           'from outcome medians rather than treated as losses or zeros.')
                latest_17 = detail_17.loc[detail_17['Observation days'].eq(30)]
                with st.expander('Step 17 — checkpoint conditions and subsequent 90-day price paths'):
                    st.dataframe(detail_17, hide_index=True, use_container_width=True)
                with st.expander('Step 17 — explore recovery versus failed-rally outcomes by cycle'):
                    options_17 = sorted(detail_17.Cycle.astype(int).unique().tolist())
                    chosen_17 = st.selectbox('Historical cycle for Step 17', options_17,
                                             index=len(options_17)-1, key='exit_step17_cycle')
                    horizon_17 = st.selectbox('Checkpoint days for Step 17', [7,14,30],
                                              index=2, key='exit_step17_days')
                    view_17 = detail_17.loc[detail_17.Cycle.eq(chosen_17) &
                                            detail_17['Observation days'].eq(horizon_17)].copy()
                    if view_17.empty:
                        st.info('No observations for this combination.')
                    else:
                        fig_17 = go.Figure()
                        shades_17 = {'Recovery strengthening':'#16a34a',
                                     'Recovery failing':'#dc2626',
                                     'Mixed / developing':'#eab308'}
                        for state_17, group_17 in view_17.groupby('Checkpoint state', sort=True):
                            completed_17 = group_17.loc[group_17['Next 90d complete']]
                            if not completed_17.empty:
                                fig_17.add_trace(go.Scatter(
                                    x=completed_17['Observation date'],
                                    y=completed_17['Next 90d final return (%)'],
                                    mode='markers', name=state_17,
                                    marker=dict(color=shades_17.get(state_17,'#94a3b8'),size=11),
                                    customdata=completed_17[['Episode']].to_numpy(),
                                    hovertemplate='Checkpoint %{x}<br>Episode %{customdata[0]}'
                                                  '<br>Next 90d final return %{y:+.1f}%<extra>%{fullData.name}</extra>'))
                        fig_17.add_hline(y=0, line_dash='dot', line_color='#94a3b8')
                        fig_17.update_layout(height=390,margin=dict(l=10,r=10,t=10,b=10),
                                             xaxis_title='Checkpoint date (completed daily candle)',
                                             yaxis_title='Retrospective next-90d BTC return (%)',
                                             legend=dict(orientation='h',y=-.3))
                        st.plotly_chart(fig_17,use_container_width=True)
                st.caption('The 7/14/30-day research states describe observable conditions after '
                           'an earlier warning; comparisons use three previously studied cycles. '
                           'The 2025 cycle is not an unseen holdout; this study is exploratory.')
            st.markdown('**Phase 9K — Step 18: Recovery checkpoint timing and stability validation**')
            st.caption('Compare the same unchanged Step 17 recovery rules at 21, 30, and 45 '
                       'completed closes after each Step 15 first warning. Every checkpoint '
                       'uses only its own or earlier candles; subsequent 90-day outcomes are '
                       'retrospective labels. The BTC hold return is the baseline, not a trading simulation.')
            detail_18, cycles_18, summary_18, transitions_18 = evaluate_recovery_checkpoint_timing(watch_15, detail_16)
            if detail_18.empty:
                st.info('No completed-cycle checkpoint episodes available for Step 18.')
            else:
                # A fixed day-30 parity check prevents silently changing Step 17.
                test_step17_consistency(watch_15, detail_16)
                st.markdown('**Cross-cycle checkpoint comparison — subsequent 90-day BTC hold returns**')
                st.dataframe(summary_18, hide_index=True, use_container_width=True)
                st.markdown('**Cycle-by-cycle checkpoint comparison**')
                st.dataframe(cycles_18, hide_index=True, use_container_width=True)
                st.markdown('**Within-episode warning stability**')
                st.dataframe(transitions_18, hide_index=True, use_container_width=True)
                st.caption('An episode appears at several checkpoints; those repeated observations '
                           'are correlated, not independent samples. Unfinished 90-day windows '
                           'are excluded from return medians, not counted as flat returns.')
                with st.expander('Step 18 — all checkpoint states, conditions and forward outcomes'):
                    st.dataframe(detail_18, hide_index=True, use_container_width=True)
                with st.expander('Step 18 — compare recovery states within an individual cycle'):
                    opts_18 = sorted(detail_18.Cycle.astype(int).unique().tolist())
                    chosen_18 = st.selectbox('Historical cycle for Step 18', opts_18,
                                             index=len(opts_18)-1,key='exit_step18_cycle')
                    complete_18 = detail_18.loc[detail_18.Cycle.eq(chosen_18) &
                                                  detail_18['Next 90d complete']].copy()
                    if complete_18.empty:
                        st.info('No completed 90-day follow-up for the selected cycle.')
                    else:
                        fig_18 = go.Figure()
                        colors_18 = {'Recovery strengthening':'#16a34a',
                                     'Recovery failing':'#dc2626',
                                     'Mixed / developing':'#eab308'}
                        for state_18, grouped_18 in complete_18.groupby('Checkpoint state',sort=True):
                            fig_18.add_trace(go.Scatter(
                                x=grouped_18['Observation days'],
                                y=grouped_18['Next 90d final return (%)'],
                                mode='markers',name=state_18,
                                marker=dict(color=colors_18.get(state_18,'#94a3b8'),size=11,opacity=.8),
                                customdata=grouped_18[['Episode','Observation date']].to_numpy(),
                                hovertemplate='Day %{x} | Episode %{customdata[0]}'
                                              '<br>Observed %{customdata[1]}'
                                              '<br>Next 90d BTC hold: %{y:+.1f}%<extra>%{fullData.name}</extra>'))
                        fig_18.add_hline(y=0,line_color='#94a3b8',line_dash='dot')
                        fig_18.update_layout(height=420,margin=dict(l=10,r=10,t=10,b=10),
                                             xaxis=dict(title='Observation day after first warning',
                                                        tickmode='array',tickvals=[21,30,45]),
                                             yaxis_title='Next 90-day BTC hold return (%)',
                                             legend=dict(orientation='h',y=-.3))
                        st.plotly_chart(fig_18,use_container_width=True)
            st.markdown('**Phase 9K — Step 19: Cycle-balanced and matched-episode recovery validation**')
            st.caption('Use exactly the same episodes with complete future 90-day paths at '
                       'all three 21/30/45-day checkpoints. Each state is calculated using '
                       'only information available by its checkpoint. Later BTC returns are '
                       'retrospective scoring labels, never inputs to the states.')
            matched_19, reference_19, by_cycle_19, balance_19, matrix_19, paired_19 = \
                evaluate_recovery_balance(watch_15, detail_18)
            if matched_19.empty:
                st.info('No episodes with complete matching 90-day follow-ups at all three checkpoints.')
            else:
                s19 = st.columns(3)
                s19[0].metric('Matched historical episodes',
                              len(matched_19[['Cycle','Episode']].drop_duplicates()))
                s19[1].metric('Checkpoints per episode', 3)
                s19[2].metric('Cycles represented', int(matched_19.Cycle.nunique()))
                st.markdown('**Cycle-balanced comparison — equally weighted cycle medians**')
                st.dataframe(balance_19, hide_index=True, use_container_width=True)
                st.caption('An equal-cycle mean averages available within-cycle median BTC returns, '
                           'not episode counts. If fewer than 3 cycles represent a state, '
                           'that state is NOT a cross-cycle validation result.')
                st.markdown('**Full recovery-state transition matrix — matched episodes**')
                choices_19 = ['21 → 30', '30 → 45', '21 → 45']
                pick_19 = st.selectbox('Checkpoint transition to examine', choices_19,
                                        key='exit_step19_transition')
                a19, b19 = [int(z.strip()) for z in pick_19.split('→')]
                transition_19 = matrix_19.loc[matrix_19['From day'].eq(a19) &
                                              matrix_19['To day'].eq(b19)]
                pivot_19 = transition_19.pivot(index='From state',columns='To state',
                                               values='Matched episodes').reindex(
                                               index=['Recovery failing','Mixed / developing','Recovery strengthening'],
                                               columns=['Recovery failing','Mixed / developing','Recovery strengthening'],
                                               fill_value=0)
                st.dataframe(pivot_19, use_container_width=True)
                with st.expander('Step 19 — per-cycle recovery outcomes against historical BTC hold baseline'):
                    st.dataframe(by_cycle_19,hide_index=True,use_container_width=True)
                    st.markdown('**Unconditional daily-start BTC 90-day hold reference**')
                    st.dataframe(reference_19,hide_index=True,use_container_width=True)
                with st.expander('Step 19 — matched episode checkpoint observations and transitions'):
                    st.dataframe(matched_19,hide_index=True,use_container_width=True)
                    st.dataframe(paired_19,hide_index=True,use_container_width=True)
                st.caption('Baseline: every day with 90 future closes inside the same completed '
                           'cycle, not a matched risk-adjusted control. These historical '
                           'daily-start returns overlap and can differ from event-date returns '
                           'for reasons unrelated to signal quality. All checkpoints are '
                           'correlated repeated observations; no execution, fees, or taxes modeled.')
            st.markdown('**Phase 9K — Step 20: Frozen 30-day recovery audit & context-matched benchmarks**')
            st.caption('Step 17/18 recovery rules are FROZEN at the 30-day checkpoint. '
                       'For each completed historical episode, controls use the same cycle, '
                       'SMA90 side, and similar *observed* 90-day drawdown and 30-day return. '
                       'Comparison outcomes are hindsight labels only; this is not a trade simulation.')
            controls_20, independent_20, per_cycle_20, heldout_20, preview_20 = \
                evaluate_step20(watch_15, detail_18)
            if per_cycle_20.empty:
                st.info('No completed historical 30-day checkpoint episodes available for Step 20.')
            else:
                count_20 = int(controls_20['Benchmark available'].sum()) if not controls_20.empty else 0
                k20 = st.columns(3)
                k20[0].metric('Completed 30-day episodes',len(controls_20))
                k20[1].metric('Context-matched comparisons',count_20)
                k20[2].metric('90-day-spaced episodes',len(independent_20))
                st.markdown('**Cycle-by-cycle fixed-rule audit — 30-day observations**')
                st.dataframe(per_cycle_20,hide_index=True,use_container_width=True)
                st.caption('The context benchmark requires >=5 similar eligible daily starts, '
                           'within +/-10 percentage points of both observed 90-day drawdown '
                           'and 30-day return, on the same SMA90 side and >90 days from the '
                           'warning date. Unmatched cases remain missing, not zero.')
                st.markdown('**Train-earlier / report-later fixed-rule stability**')
                st.dataframe(heldout_20,hide_index=True,use_container_width=True)
                st.caption('No model is trained, selected or adjusted here; the later cycle is '
                           'NOT an unseen holdout, because all three have already influenced research.')
                with st.expander('Step 20 — each episode and its context-matched daily-start comparison'):
                    st.dataframe(controls_20,hide_index=True,use_container_width=True)
                with st.expander('Step 20 — 90-day-spaced episode sensitivity'):
                    st.dataframe(independent_20,hide_index=True,use_container_width=True)
            st.markdown('**Prospective shadow-tracking schema (preview only)**')
            st.dataframe(preview_20,hide_index=True,use_container_width=True)
            st.caption('No live 30-day classification is issued by this preview. '
                       'Future shadow recording requires explicit episode-anchoring rules, '
                       'deduplication and separate approval. No Supabase writes, '
                       'existing signal changes, workflow changes, or PROD changes.')
            st.markdown('**Phase 9K — Step 21: Frozen 30-day recovery shadow protocol (read-only)**')
            st.caption('A chronological episode state machine identifies first warning anchors '
                       'using only completed daily candles. The original Step 17 day-30 rule is '
                       'unchanged. This preview is a historical replay, not an issued forecast. '
                       'No live recording is enabled or backdated.')
            preview_21, anchors_21, chronological_21, parity_21 = evaluate_step21(
                watch_15, detail_18, per_cycle_20)
            st.markdown('**Prospective recording protocol — preview, no issuance**')
            st.dataframe(preview_21,hide_index=True,use_container_width=True)
            st.markdown('**Correct chronological comparison — only earlier cycles**')
            if chronological_21.empty:
                st.info('No completed earlier-cycle reference records available.')
            else:
                st.dataframe(chronological_21,hide_index=True,use_container_width=True)
            st.caption('The first historical cycle has no earlier reference. '
                       'All three cycles have already influenced our research; '
                       'these reports are NOT independent out-of-sample validation.')
            count_parity_21 = int(parity_21.Match.sum()) if not parity_21.empty else 0
            st.metric('Frozen Step 17/18 checkpoint parity',
                      f'{count_parity_21}/{len(parity_21)} historical checkpoints')
            with st.expander('Step 21 — historical replay anchors (not issued forecasts)'):
                st.dataframe(anchors_21,hide_index=True,use_container_width=True)
            with st.expander('Step 21 — individual frozen checkpoint parity audit'):
                st.dataframe(parity_21,hide_index=True,use_container_width=True)
            st.caption('A future live recorder requires separate approval, a first anchor '
                       'observed after activation, durable deduplication, and maturity checks. '
                       'This version has no database/network calls and does not schedule jobs, '
                       'alter production, or change existing BUY/HOLD/EXIT conditions.')
            st.caption('Step 19 is a read-only retrospective audit, not a live SELL decision or '
                       'new calibrated probability. Rules from Steps 1–18, Supabase snapshots, '
                       'schedules, and PROD files remain unchanged.')
            st.caption('Step 18 is an exploratory sensitivity test, not a new SELL signal. '
                       'Historical cycles, including 2025, were previously examined; these are '
                       'not independent holdouts. No Step 1–17 signal rules, production files, '
                       'Supabase snapshots, or scheduled workflows are changed.')
            st.caption('Step 17 makes no changes to Step 1–16 signals, BTC/ETH dashboards, '
                       'Supabase snapshots, scheduled workflows, or production.')
            st.caption('Regime definitions were designed after observing prior cycles; '
                       'this is exploratory descriptive research, not independent validation. '
                       'No Supabase writes, changed live signals, or scheduled jobs.')
            st.caption('The 2025 cycle has already influenced research choices and is NOT an unseen '
                       'holdout. Step 11 is exploratory; three completed cycles cannot validate '
                       'future SELL decisions. Existing snapshots, schedulers and signal thresholds '
                       'are untouched.')
            st.caption('Step 9 is an observational warning ladder, not a validated forecast '
                       'or trade instruction. Thresholds were designed after inspecting prior '
                       'cycles, including 2025; those cycles are NOT truly unseen holdouts. '
                       'No existing signal, stored snapshot, or scheduler is changed.')
            st.caption('Step 8 is read-only and does not select or promote a live SELL signal. '
                       'Three completed cycles and in-sample parameter comparisons are insufficient '
                       'to establish predictive reliability.')
            st.caption('Step 5 is read-only and experimental. Three historical cycles cannot '
                       'demonstrate out-of-sample reliability. Step 1–4 baseline signals '
                       'and production workflows are unchanged.')
            st.caption('Research only: no modifications to Step 1–3 signals, Supabase, '
                       'original forecasts, or automated workflows. Peak and subsequent returns '
                       'are hindsight evaluation labels only.')
            st.caption('Two completed daily candles required. Mature-cycle filter: >=540 days '
                       'from the last midterm; it is a heuristic and can miss early exits. '
                       'A green/no-warning classification does not establish safety.')
        except (ValueError, KeyError, TypeError, IndexError) as exc:
            st.warning(f'9K exit research unavailable: {exc}')
        st.divider()
        render_cycle_zone_map(x)
        render_timing_accuracy(x)
        st.caption('Two-stage mechanical signals; exit conditions are independent. Read-only; no orders.')
        labels=[('Early accumulation',now.early_confirmed),('Recovery confirmation',now.recovery_entry_event),('Exit conditions',now.exit_confirmed)]
        columns=st.columns(3)
        for col,(name,on) in zip(columns,labels):
            col.metric(name,'Confirmed' if on else 'Not confirmed')
        st.caption('Recovery confirmation also requires an early-accumulation episode in the preceding 180 days. An isolated recovery condition does not automatically constitute an entry.')
        checks=[('Accumulation >= 65',now.accumulation,now.accumulation>=65),
                ('Drawdown <= -20%',now.drawdown_pct,now.drawdown_pct<=-20),
                ('Weekly RSI <= 35 OR recovery strength <= 30',now.weekly_rsi14,
                 now.weekly_rsi14<=35 or now.recovery_strength<=30),
                ('Distribution < 65',now.distribution,now.distribution<65),
                ('Recovery strength >= 50',now.recovery_strength,now.recovery_strength>=50),
                ('Weekly RSI 35–70',now.weekly_rsi14,35<=now.weekly_rsi14<=70),
                ('Price above rising SMA30',now.close,bool(now.trend_recovered)),
                ('Exit: distribution >=70',now.distribution,now.distribution>=70),
                ('Exit: breakdown OR RSI >70',now.weekly_rsi14,bool(now.trend_breakdown or now.weekly_rsi14>70))]
        st.dataframe(pd.DataFrame([{'Condition':k,'Observed':round(float(v),1) if pd.notna(v) else None,'Met':bool(ok)}
                                   for k,v,ok in checks]),hide_index=True,use_container_width=True)
        st.caption('Stage/exit confirmation requires two consecutive completed daily candles. Research thresholds are provisional, not optimized or proven. An oversold RSI can stay low while price declines.')
        st.subheader('Observed 2026-cycle signals')
        events=recent.loc[recent[['early_event','recovery_entry_event','exit_event']].any(axis=1)].copy()
        if events.empty:
            st.info('No confirmed NEW stage-change event yet since November 3, 2026. No future transaction date is assigned.')
        else:
            records=[]
            for _,r in events.iterrows():
                for key,label in [('early_event','Early accumulation'),('recovery_entry_event','Recovery confirmation'),('exit_event','Exit conditions')]:
                    if r[key]: records.append({'UTC signal candle':r.date.date(),'Condition':label,'BTC close ($)':round(r.close,2)})
            st.dataframe(pd.DataFrame(records).iloc[::-1],hide_index=True,use_container_width=True)
        fig=go.Figure()
        fig.add_trace(go.Scatter(x=recent.date,y=recent.close,mode='lines',name='BTC close',line=dict(width=2)))
        for key,label,color,symbol in [('early_event','Early accumulation','#eab308','circle'),
                                       ('recovery_entry_event','Recovery confirmed','#16a34a','triangle-up'),
                                       ('exit_event','Exit conditions','#dc2626','triangle-down')]:
            e=recent.loc[recent[key]]
            if not e.empty:
                fig.add_trace(go.Scatter(x=e.date,y=e.close,mode='markers',name=label,marker=dict(color=color,size=13,symbol=symbol),
                                        hovertemplate='%{x|%Y-%m-%d}<br>BTC $%{y:,.2f}<extra>'+label+'</extra>'))
        fig.update_layout(xaxis_title='Completed candle (UTC)',yaxis_title='BTC close ($)',hovermode='x unified')
        st.plotly_chart(fig,use_container_width=True)
        st.caption('Markers are stage observations, not fills, exact bottoms or tops. Signals change with future completed candles; no future dates are forecast.')
        st.divider()
        st.subheader('Historical validation — common election-to-election windows')
        st.caption('Compare all three original calendar rules against early accumulation and recovery confirmation on identical completed cycles. Initial $10,000 per cycle, no contributions, cash earns 0%, fees on both sides, no taxes. All hypothetical fills occur at NEXT completed daily close; ending BTC is marked to market, not sold.')
        fee=st.selectbox('Test transaction fee per side',[0.0025,0.005,0.01],index=1,format_func=lambda v:f'{v:.2%}',key='adaptive_fee')
        history,curves,trades=adaptive_backtest(x,fee)
        if history.empty:
            st.warning('No complete historical election-to-election windows in the loaded data. A fair strategy comparison cannot be shown.')
            return
        names=list(CONFIGS)+['Early accumulation','Recovery confirmation']
        selected=st.multiselect('Strategies to compare',names,default=names,key='adaptive_comparison')
        displayed=history.loc[history.Strategy.isin(selected)].copy()
        if displayed.empty:
            st.info('Select at least one strategy.')
            return
        st.dataframe(displayed,hide_index=True,use_container_width=True,column_config={
            'Final ($)':st.column_config.NumberColumn(format='$%.2f'),
            'Growth (x)':st.column_config.NumberColumn(format='%.2fx'),
            'Annualized return (%)':st.column_config.NumberColumn(format='%.2f%%'),
            'Max drawdown (%)':st.column_config.NumberColumn(format='%.2f%%')})
        plot=curves.loc[curves.Strategy.isin(selected)].copy()
        chosen_cycle=st.selectbox('Cycle to chart',sorted(plot.Cycle.unique()),key='adaptive_cycle')
        fig=px.line(plot.loc[plot.Cycle.eq(chosen_cycle)],x='Date',y='Value ($)',color='Strategy',
                    title=f'Portfolio value: {chosen_cycle} to next midterm')
        fig.update_layout(hovermode='x unified');fig.update_xaxes(rangeslider_visible=True)
        st.plotly_chart(fig,use_container_width=True)
        if not trades.empty:
            with st.expander('Historical simulated transactions (next-close fills)'):
                st.dataframe(trades.loc[trades.Strategy.isin(selected)],hide_index=True,use_container_width=True)
        st.warning('Research-only comparison. The adaptive thresholds were chosen heuristically, are not out-of-sample validated, and may never generate an exit. No AI forecasts are backfilled into historical decisions. This test does not establish superior future performance.')
        render_robustness(daily,x,fee)

def main():
    st.set_page_config(page_title='Macro Cycle Intelligence', layout='wide')
    st.title('Bitcoin Macro Cycle Intelligence')
    st.caption('Phase 9J • Experimental long-term investment research • Read-only')
    try:
        indicators=read('daily_indicators'); scores=read('daily_scores'); cycles=read('cycle_comparison')
        metrics=read('metrics'); nonoverlap=read('nonoverlap_metrics'); strategies=read('strategy_metrics'); equity=read('equity_curves')
        sensitivity=read('sensitivity'); forward=read('forward_selection')
        d=indicators.merge(scores,on=['date','close'],validate='one_to_one').sort_values('date')
        if len(d)!=len(indicators) or len(d)!=len(scores): raise ValueError('Research dates or prices do not match')
        d['date']=pd.to_datetime(d.date); latest=d.iloc[-1]
    except (OSError,ValueError,KeyError) as exc:
        st.error(f'Research files unavailable or inconsistent: {exc}'); st.stop(); return
    frozen=d.copy(); source_ok=False
    refresh_col, force_col=st.columns([3,2])
    refresh_enabled=refresh_col.checkbox('Refresh completed daily candles',value=True)
    force_refresh=force_col.button('Force refresh',key='macro_force_refresh',
                                   disabled=not refresh_enabled,
                                   help='Clear only the Macro Cycle candle cache and request fresh completed BTC candles.')
    if refresh_enabled:
        try:
            with st.spinner('Checking recent BTC candles…'):
                if force_refresh:
                    refreshed.clear()
                utc_day=pd.Timestamp.now(tz='UTC').date()
                d,error=refreshed(frozen.set_index('date').close,utc_day)
            latest=d.iloc[-1]; source_ok=True
            st.caption(f'Yahoo Finance overlap check: maximum difference {error:.2%}. Historical source retained; new completed closes appended.')
        except Exception as exc:
            st.warning(f'Refresh unavailable: {exc}. Showing frozen research only.')
    expected=pd.Timestamp.now(tz='UTC').tz_localize(None).normalize()-pd.Timedelta(days=1)
    fresh=source_ok and latest.date==expected
    if fresh: st.info(f'Completed daily candle through {latest.date:%Y-%m-%d} UTC. Experimental scores, not probabilities or trade instructions.')
    else: st.warning(f'Historical snapshot through {latest.date:%Y-%m-%d} UTC — expected {expected:%Y-%m-%d} UTC. Not live market data. Source prices have not been independently cross-validated. Scores are not probabilities or trade instructions.')
    st.metric('BTC last completed UTC close' if fresh else 'BTC historical close',
              f'${latest.close:,.2f}')
    # Phase 10E Step 3: executive visuals always load. Detailed research
    # only renders on request, so existing expanders are never nested.
    current_signals=None
    executive_details=None
    try:
        current_signals=adaptive_signals(d)
        executive_details=render_executive_overview(current_signals,d,fresh,defer_details=True)
    except (ValueError,KeyError,TypeError,IndexError) as exc:
        st.warning(f'Cycle assessment unavailable: {exc}')

    show_research=st.checkbox('Detailed Research & Forecast History',value=False,
                              key='macro_show_detailed_research',
                              help='Show all saved forecast history, technical indicators, historical comparisons, AI research and strategy simulations.')
    if not show_research:
        return

    render_executive_research(executive_details)
    if current_signals is not None:
        try:
            with st.expander('Existing cycle assessment & AI forecasts'):
                render_decision_overview(current_signals,d,fresh)
        except (ValueError,KeyError,TypeError,IndexError) as exc:
            st.warning(f'Cycle assessment unavailable: {exc}')
    with st.expander('Technical indicator details (accumulation, distribution, RSI and drawdown)'):
        cols=st.columns(3)
        for col,label,key in zip(cols,['Accumulation','Distribution','Recovery strength'],
                                 ['accumulation','distribution','recovery_strength']):
            v=latest[key]
            col.metric(label,f'{v:.1f}/100' if pd.notna(v) else 'Unavailable')
            if pd.notna(v):
                col.progress(float(np.clip(v/100,0,1)))
        a,di,r=latest.accumulation,latest.distribution,latest.recovery_strength
        phase=('Distribution conditions' if di>=60 else 'Accumulation / early recovery' if a>=60 and r>=50 else 'Accumulation conditions; recovery unconfirmed' if a>=60 else 'Recovery / expansion conditions' if r>=60 else 'Mixed / uncertain') if pd.notna([a,di,r]).all() else 'Unavailable'
        st.markdown(f'**Estimated conditions (heuristic):** {phase}')
        cols=st.columns(4)
        for col,label,value in zip(cols,['Weekly RSI','ATH drawdown','Days since ATH','Days since midterm'],
                                   [f'{latest.weekly_rsi14:.2f}',f'{latest.drawdown_pct:.1f}%',
                                    str(int(latest.days_since_ath)),str(int(latest.days_from_nearest_midterm))]):
            col.metric(label,value)
    tabs=st.tabs(['Cycle outlook','Historical overlay','Score history','AI research','Strategy simulator'])
    with tabs[0]:
        election=pd.Timestamp('2026-11-03'); end=pd.Timestamp('2030-11-05')
        choice=st.selectbox('Cycle view', [ADAPTIVE_NAME] + list(CONFIGS), index=0)
        if choice != ADAPTIVE_NAME:
            st.subheader('2026–2030 calendar scenarios')
            st.progress(float(np.clip((latest.date-election).days/(end-election).days,0,1)))
            st.caption('Calendar elapsed as of displayed candle; not a measured market phase.')
        if choice == ADAPTIVE_NAME:
            try:
                render_adaptive_calendar(d, latest, fresh)
            except (ValueError, KeyError, TypeError) as exc:
                st.warning(f'Adaptive signals unavailable: {exc}')
        else:
            delay,months,buys,sells=CONFIGS[choice]
            dates=[]
            for label,base,n in [('Purchase',election+pd.Timedelta(days=delay),buys),('Sale',election+pd.Timedelta(days=1095) if months==36 else election+pd.DateOffset(months=months),sells)]:
                for i in range(n): dates.append({'Scenario event':f'{label} {i+1}/{n}','Signal date':(base+pd.Timedelta(days=30*i)).date(),'Execution date':(base+pd.Timedelta(days=30*i+1)).date()})
            st.dataframe(pd.DataFrame(dates),hide_index=True,use_container_width=True)
            st.caption('Mechanical hypothetical dates, not orders or predicted turning points. No orders are submitted.')
        with st.expander('Historical turning points — detailed reference'):
            st.subheader('Historical turning points')
            try:
                turning = updated_turning_points(cycles, d)
                table = turning[['peak','peak_close','bottom','bottom_close','drawdown_pct','peak_to_bottom_days','retrospective_complete']].copy()
                table.columns = ['Peak date','Peak close ($)','Bottom / observed low date','Bottom / observed low ($)','Drawdown (%)','Peak-to-low days','Complete']
                styled = table.style.apply(lambda row: ['background-color: #fff3b0; color: #332900' if not row['Complete'] else '' for _ in row], axis=1)
                st.dataframe(styled,hide_index=True,use_container_width=True,column_config={'Peak close ($)':st.column_config.NumberColumn(format='$%.2f'),'Bottom / observed low ($)':st.column_config.NumberColumn(format='$%.2f'),'Drawdown (%)':st.column_config.NumberColumn(format='%.1f%%')})
                st.caption(f'Prices through {latest.date:%Y-%m-%d} UTC ({"latest completed candle" if fresh else "historical or stale snapshot"}). Yellow row = provisional current-cycle closing low, not a confirmed bottom. Completed cycles remain archived. Peak-to-low days count to the observed low, not to today. A new closing high resets the provisional drawdown.')
            except (ValueError, KeyError) as exc:
                st.warning(f'Current-cycle turning points unavailable: {exc}')
    with tabs[1]:
        st.subheader('Election-aligned price paths')
        selected=st.multiselect('Historical cycles to compare',['2014','2018','2022'],default=['2022'])
        include_current=st.checkbox('Include current 2026 cycle',value=True)
        same_window=st.checkbox('Compare only through current cycle day',value=False)
        log_scale=st.checkbox('Log scale',value=True)
        active=selected+(['2026'] if include_current else [])
        paths=[]
        for year,day in [(2014,'2014-11-04'),(2018,'2018-11-06'),(2022,'2022-11-08'),(2026,'2026-11-03')]:
            if str(year) not in active: continue
            event=pd.Timestamp(day); base=d.loc[d.date.eq(event),'close'].iloc[0]
            p=d.loc[d.date.between(event-pd.Timedelta(days=180),event+pd.Timedelta(days=1095)),['date','close']].copy()
            p['Days from election']=(p.date-event).dt.days; p['Indexed price']=100*p.close/base; p['Cycle']=str(year); paths.append(p)
        if paths:
            chart=pd.concat(paths)
            if same_window: chart=chart[chart['Days from election']<=(latest.date-pd.Timestamp('2026-11-03')).days]
            fig=px.line(chart,x='Days from election',y='Indexed price',color='Cycle',log_y=log_scale,color_discrete_map={'2014':'#1764ab','2018':'#8b5cf6','2022':'#e07a16','2026':'#16a34a'},hover_data={'date':True,'close':':,.2f'})
            fig.update_traces(line_width=2); fig.for_each_trace(lambda tr: tr.update(line_width=4) if tr.name=='2026' else None)
            fig.add_vline(x=0,line_dash='dot'); st.plotly_chart(fig,use_container_width=True)
        else: st.info('Select at least one cycle.')
        st.caption('Election close = 100. The 2026 line stops at the last observed price; no extrapolation.')
    with tabs[2]:
        years=st.selectbox('History window',['All history','Last 5 years','Last 2 years'],index=1)
        p=d if years=='All history' else d[d.date>=latest.date-pd.DateOffset(years=int(years.split()[1]))]
        fig=px.line(p,x='date',y=['accumulation','distribution','recovery_strength'],labels={'value':'Score','variable':'Indicator'},color_discrete_map={'accumulation':'#16a34a','distribution':'#dc2626','recovery_strength':'#d97706'}).update_yaxes(range=[0,100])
        for level in [60,80]: fig.add_hline(y=level,line_dash='dot',annotation_text=f'{level} research reference')
        st.plotly_chart(fig,use_container_width=True)
        st.plotly_chart(px.line(p,x='date',y='close',log_y=True),use_container_width=True)
        st.caption('Phase 9D fixed heuristic rules. Distribution detection remains weak in recent cycles. Missing history is not filled.')
    with tabs[3]:
        if fresh:
            try:
                st.subheader('Experimental current directional forecasts')
                current=forecasts(d)
                if current.empty:
                    st.info('Insufficient eligible training history for current forecasts.')
                else:
                    reference=nonoverlap.loc[nonoverlap.model.eq('Cycle-aware Forest'), ['horizon','n','direction_accuracy']].rename(columns={'horizon':'Horizon (days)'})
                    current=current.merge(reference,on='Horizon (days)',how='left',validate='many_to_one')
                    for col,(_,row) in zip(st.columns(len(current)),current.iterrows()):
                        direction={'Up':('green','Bullish'),'Down':('red','Bearish'),'Flat':('gray','Neutral')}.get(row['Direction'],('gray','Unavailable'))
                        col.markdown(f"**{int(row['Horizon (days)'])}-day outlook**")
                        col.markdown(f':{direction[0]}[● {direction[1]}]')
                        col.metric('Estimated model return',f"{row['Model return (%)']:+.2f}%")
                        col.caption(f"Target candle: {row['Target candle']}")
                        if pd.notna(row.direction_accuracy) and pd.notna(row.n):
                            col.caption(f'Historical direction: {row.direction_accuracy:.1%} ({int(round(row.direction_accuracy*row.n))}/{int(row.n)} non-overlapping forecasts)')
                        else: col.caption('Historical directional accuracy unavailable')
                        col.caption(f"Training rows: {int(row['Training rows'])}")
                    st.caption('Historical hit rates are not probabilities of the current forecast being correct.')
                st.caption('Cycle-aware Random Forest, Phase 9E fixed configuration. Returns are uncalibrated model estimates; no price targets or saved forecasts.')
            except Exception as exc: st.warning(f'Forecast unavailable: {exc}')
        else: st.info('Current forecasts withheld until the latest completed candle passes the source check. Historical evaluation remains available.')
        st.divider()
        st.subheader('Archived chronological model evaluation')
        h=st.selectbox('Forecast horizon',[90,180,365,730],index=2)
        m=nonoverlap if st.checkbox('Non-overlapping observations',value=True) else metrics
        m=m[m.horizon.eq(h)].copy(); m['Directional accuracy (%)']=100*m.direction_accuracy
        st.dataframe(m[['model','n','mape','Directional accuracy (%)']].rename(columns={'model':'Model','n':'Observations','mape':'Mean absolute price error (%)'}),hide_index=True,use_container_width=True,column_config={'Mean absolute price error (%)':st.column_config.NumberColumn(format='%.2f%%'),'Directional accuracy (%)':st.column_config.NumberColumn(format='%.2f%%')})
        valid=m.dropna(subset=['Directional accuracy (%)']).copy()
        if not valid.empty:
            best=valid['Directional accuracy (%)'].max()
            valid['Historical rank']=np.where(np.isclose(valid['Directional accuracy (%)'],best),'Highest direction accuracy','Other models')
            fig=px.bar(valid,x='model',y='Directional accuracy (%)',color='Historical rank',color_discrete_map={'Highest direction accuracy':'#16a34a','Other models':'#64748b'},labels={'model':'Model'},hover_data={'n':True}).update_yaxes(range=[0,100])
            fig.update_layout(showlegend=False)
            st.plotly_chart(fig,use_container_width=True)
            leaders=', '.join(valid.loc[np.isclose(valid['Directional accuracy (%)'],best),'model'])
            st.caption(f'Highest historical directional accuracy in this selection: {leaders} ({best:.1f}%). Not a validated winner.')
        else: st.info('No directional observations available.')
        st.caption('Overlapping horizons and very few independent cycles limit confidence. No-change benchmark has no directional call.')
    with tabs[4]:
        st.subheader('Investment settings')
        capital=st.number_input('Hypothetical starting capital ($)',min_value=0.0,value=10000.0,step=1000.0)
        fee=st.selectbox('Transaction cost per side',[0.0025,0.005,0.01],index=1,format_func=lambda x:f'{x:.2%}')
        tax=st.checkbox('Illustrative realized gain tax (25% long-term, 35% short-term)')
        st.caption('Capital and fee apply throughout. Tax applies only to the calendar-cycle and cumulative calendar sections; Phase 9F remains before tax.')
        with st.expander('How the strategies work'):
            for name,rule in RULES.items(): st.markdown(f'**{name}:** {rule}')
            st.markdown('**Highest historical growth:** buy 90 days after midterm; sell in three installments from month 36. **Most consistent:** buy near midterm; sell in three installments from month 33. Installments are 30 days apart.')
            st.caption('These are archived rules, not current trade recommendations. Highest growth and most consistent were selected using historical results.')
        names={'original':'Original','best_in_sample':'Highest historical growth','robust_in_sample':'Most consistent minimum return','buy_hold':'Buy and Hold'}
        q=sensitivity[np.isclose(sensitivity.fee,fee)&sensitivity.tax.eq(tax)].copy(); q['Configuration']=q.strategy.map(names).fillna(q.strategy); q['Final value ($)']=q.multiple*capital; q['Profit ($)']=q['Final value ($)']-capital
        st.subheader('Individual four-year cycles')
        cfg=st.multiselect('Calendar configurations to compare',list(names.values()),default=list(names.values()),key='calendar_filter')
        qv=q[q.Configuration.isin(cfg)]
        if not qv.empty:
            st.plotly_chart(px.bar(qv,x='cycle',y='Final value ($)',color='Configuration',barmode='group',labels={'cycle':'Midterm year'}).update_xaxes(type='category'),use_container_width=True)
            table=qv[['Configuration','cycle','multiple','drawdown','Final value ($)','Profit ($)']].rename(columns={'cycle':'Cycle','multiple':'Investment growth','drawdown':'Maximum drawdown'})
            show_table(table,'Final value ($)',{'Investment growth':multiple,'Maximum drawdown':pct,'Final value ($)':dollars,'Profit ($)':dollars})
            st.caption('Green cell marks highest selected final value across displayed cycles. Each cycle is independently funded. Tax scenario is illustrative; unrealized holdings are not taxed.')
        else: st.info('Select at least one calendar configuration.')
        st.subheader('Cumulative calendar investment simulator')
        st.caption('Reinvest each selected configuration’s ending balance into its next complete election-to-election cycle. No new contributions; no mixing configurations. Includes selected fee and illustrative tax assumptions.')
        cum=[]; totals=[]
        for name in cfg:
            rows=q[q.Configuration.eq(name)].sort_values('cycle'); balance=capital
            if rows.empty: continue
            cum.append({'Period':'Start','Configuration':name,'Portfolio value ($)':balance})
            for _,row in rows.iterrows():
                balance*=row.multiple; cum.append({'Period':f"{int(row.cycle)}–{int(row.cycle)+4}",'Configuration':name,'Portfolio value ($)':balance})
            totals.append({'Configuration':name,'Final value ($)':balance,'Profit ($)':balance-capital,'Investment growth':float(rows.multiple.prod())})
        if cum:
            st.plotly_chart(px.line(pd.DataFrame(cum),x='Period',y='Portfolio value ($)',color='Configuration',markers=True,log_y=capital>0),use_container_width=True)
            show_table(pd.DataFrame(totals),'Final value ($)',{'Final value ($)':dollars,'Profit ($)':dollars,'Investment growth':multiple})
        st.caption('Compounded historical cycle multiples, not a daily replay or future projection. Buy and Hold here compounds separately simulated cycle purchases; it is not an uninterrupted holding benchmark. Under tax assumptions, untaxed ending holdings do not include any liquidation tax.')
        st.divider()
        st.subheader('Phase 9F strategy comparison')
        p=strategies[np.isclose(strategies.fee,fee)].copy(); p['Final value ($)']=p.final*capital/10000; p['Profit ($)']=p['Final value ($)']-capital
        selected=st.multiselect('Strategies to display',list(RULES),default=['Calendar cycle'],key='strategy_filter')
        p=p[p.strategy.isin(selected)]
        if p.empty: st.info('Select at least one strategy to compare.')
        else:
            table=p[['strategy','Final value ($)','Profit ($)','cagr','max_drawdown','trades']].rename(columns={'strategy':'Strategy','cagr':'Annualized return','max_drawdown':'Maximum drawdown','trades':'Transactions'})
            if capital==0: table[['Annualized return','Maximum drawdown']]=np.nan; table['Transactions']=0
            show_table(table,'Final value ($)',{'Final value ($)':dollars,'Profit ($)':dollars,'Annualized return':pct,'Maximum drawdown':pct})
            st.caption('2018–2025 archived comparison, before taxes; starting near a cycle peak disadvantages Buy and Hold. Green highlights the highest selected final value.')
            c1,c2,c3=st.columns(3)
            log=c1.checkbox('Log portfolio scale',value=True,key='strategy_log',disabled=capital==0)
            markers=c2.checkbox('Show buy / sell markers',value=True,key='strategy_markers')
            shade=c3.checkbox('Show holding / cash shading',value=True,key='strategy_shade')
            try:
                ledger=read('trades'); ledger=ledger[np.isclose(ledger.fee,fee)].copy()
                ledger['date']=pd.to_datetime(ledger.date)
                fig=go.Figure(); exposure=go.Figure(); events=[]; summaries=[]; periods=[]
                for name in selected:
                    row=p[p.strategy.eq(name)].iloc[0]; t=ledger[ledger.strategy.eq(name)].sort_values('date').copy()
                    replay=replay_ledger(frozen,t,row.start,row.end,capital)
                    if not np.isclose(replay.value.iloc[-1],row['Final value ($)'],rtol=1e-8,atol=1e-6): raise ValueError(f'Final value mismatch: {name}')
                    fig.add_trace(go.Scatter(x=replay.date,y=replay.value,name=name,line=dict(color=COLORS[name],width=2),customdata=replay[['state','exposure']],hovertemplate='%{x|%Y-%m-%d}<br>Portfolio $%{y:,.2f}<br>%{customdata[0]}<br>BTC exposure %{customdata[1]:.1f}%<extra>%{fullData.name}</extra>'))
                    exposure.add_trace(go.Scatter(x=replay.date,y=replay.exposure,name=name,line=dict(color=COLORS[name],width=2),hovertemplate='%{x|%Y-%m-%d}<br>BTC exposure %{y:.1f}%<extra>%{fullData.name}</extra>'))
                    runs=replay.groupby(replay.state.ne(replay.state.shift()).cumsum(),sort=False)
                    for _,run in runs:
                        state=run.state.iloc[0]; start=run.date.iloc[0]; end=run.date.iloc[-1]
                        periods.append({'Strategy':name,'From':start.date(),'Through':end.date(),'State':state,'Days':len(run)})
                        if shade and len(selected)==1 and capital>0:
                            fig.add_vrect(x0=start,x1=end+pd.Timedelta(days=1),fillcolor={'Cash':'#94a3b8','Hold BTC':'#16a34a','Hold BTC + cash':'#d97706'}[state],opacity=.10,line_width=0,layer='below')
                    if capital>0:
                        t['Action']=np.where(t.notional>0,'Buy','Sell'); t=t.merge(replay[['date','value','state']],on='date',validate='many_to_one')
                        for action,color,symbol in [('Buy','#16a34a','triangle-up'),('Sell','#dc2626','triangle-down')]:
                            tr=t[t.Action.eq(action)]
                            if markers and not tr.empty:
                                fig.add_trace(go.Scatter(x=tr.date,y=tr.value,mode='markers',name=f'{name} — {action}',marker=dict(color=color,symbol=symbol,size=12,line=dict(color='white',width=1)),customdata=tr[['price','notional']].assign(notional=lambda x:x.notional.abs()*capital/10000),hovertemplate='%{x|%Y-%m-%d}<br>Portfolio $%{y:,.2f}<br>BTC close $%{customdata[0]:,.2f}<br>Trade $%{customdata[1]:,.2f}<extra>%{fullData.name}</extra>'))
                        for _,r in t.iterrows(): events.append({'Date':r.date.date(),'Strategy':name,'Action':r.Action,'BTC price ($)':r.price,'Trade value ($)':abs(r.notional)*capital/10000,'Fee ($)':r.cost*capital/10000,'Portfolio ($)':r.value,'After trade':r.state})
                    last=replay.iloc[-1]
                    summaries.append({'Strategy':name,'As of':last.date.date(),'End state':last.state,'BTC exposure (%)':last.exposure,'Cash ($)':last.cash,'Portfolio ($)':last.value,'Last action':f"{t.iloc[-1]['Action']} {t.iloc[-1].date:%Y-%m-%d}" if capital>0 and not t.empty else 'None','Next action':'Not evaluated (archive ends)'})
                fig.update_layout(xaxis_title='Date',yaxis_title='Portfolio value ($)',yaxis_type='log' if log and capital>0 else 'linear',hovermode='closest',legend_title_text='Strategy / action')
                fig.update_xaxes(rangeslider_visible=True)
                st.plotly_chart(fig,use_container_width=True)
                st.caption('▲ Green = executed buy; ▼ red = executed sell. Single-strategy shading: green = holding BTC, gray = cash, amber = partial BTC allocation. Shading is omitted for multiple strategies to avoid overlap. Markers are archived next-close fills, not predicted turning points.')
                st.subheader('Holding versus cash timeline')
                exposure.update_layout(yaxis_title='BTC exposure (%)',xaxis_title='Date',hovermode='x unified'); exposure.update_yaxes(range=[0,100])
                st.plotly_chart(exposure,use_container_width=True)
                st.caption('100% = fully invested, 0% = cash, intermediate = partial allocation. Exposure is calculated from archived balances and prices.')
                st.subheader('State at end of historical backtest')
                show_table(pd.DataFrame(summaries),formats={'BTC exposure (%)':'{:.1f}%','Cash ($)':dollars,'Portfolio ($)':dollars})
                st.warning('These states are as of the archived backtest end, not current market positions. Next live AI or score action is unknown; see Cycle calendar for hypothetical calendar dates. No orders are generated.')
                st.subheader('Buy / sell action history')
                if events:
                    ev=pd.DataFrame(events).sort_values(['Date','Strategy']); show_table(ev,formats={x:dollars for x in ['BTC price ($)','Trade value ($)','Fee ($)','Portfolio ($)']})
                    st.download_button('Download selected trade history',ev.to_csv(index=False),'macro_strategy_trades.csv','text/csv')
                else: st.info('No trades for the selected capital and strategies.')
                with st.expander('Detailed holding and cash periods'):
                    show_table(pd.DataFrame(periods))
            except (OSError,ValueError,KeyError,IndexError) as exc:
                st.error(f'Archived trade replay unavailable: {exc}. Check that macro_cycle_data/trades.csv was uploaded.')
        st.subheader('Forward selection test')
        ft=forward.rename(columns={'test_cycle':'Test cycle','delay':'Days until buying','exit_months':'Months until selling','buy_tranches':'Purchases','sell_tranches':'Sales','multiple':'Investment growth','drawdown':'Maximum drawdown'})
        show_table(ft,formats={'Investment growth':multiple,'Maximum drawdown':pct})
        st.caption('Optimization won one of two forward-selection rounds. No configuration is validated for future use.')
    st.divider(); st.caption('Read-only Yahoo Finance refresh; no database writes, scheduler changes or trading execution. Historical research and experimental forecasts.')

if __name__=='__main__': main()
