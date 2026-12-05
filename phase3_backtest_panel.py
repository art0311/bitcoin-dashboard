"""Historical backtest UI, separate from recorded Phase 3 forecasts."""
import streamlit as st
import pandas as pd
import numpy as np


def render_phase3_backtest_panel(symbol, load_data):
    ASSET_TICKER = symbol.replace("-USD", "")
    with st.expander("🧪 AI Forecast Performance & Backtesting — Phase 3", expanded=False):
        st.caption(
            "Daily BTC/ETH historical simulations (1, 7, 30, 60 days). "
            "At each forecast date, models train only on outcomes already known. "
            "Returns are predicted from lagged price, volatility, momentum and volume features. "
            "These are NOT archived live predictions or calibrated probabilities. "
            "The momentum benchmark projects the preceding 7-day trend at a daily compounded rate. "
            "Historical simulations are separate from evaluation of saved forecasts; these results do not establish live forecast accuracy."
        )
        from forecast_backtest import run_backtest, validate_daily_history, CandleValidationError
        import yfinance as yf

        if st.button("Run Phase 3 historical backtest", key=f"backtest_{symbol}"):
            # Clear old results so failed validation cannot display stale results as fresh.
            st.session_state.pop(f"backtest_scores_v3_{symbol}", None)
            st.session_state.pop(f"backtest_preds_v3_{symbol}", None)
            with st.spinner("Testing historical BTC/ETH forecasts..."):
                try:
                    # Fetch unfiltered data; the general dashboard loader drops invalid rows.
                    daily_data = yf.download(symbol, period="5y", interval="1d",
                                             auto_adjust=True, progress=False, threads=False)
                    daily_data = validate_daily_history(daily_data, require_latest=True)
                    st.success(f"Validated {len(daily_data)} completed UTC daily candles "
                               f"({daily_data.index[0].date()} through {daily_data.index[-1].date()}).")
                    scores, predictions = run_backtest(daily_data)
                except CandleValidationError as exc:
                    st.error(f"Historical candle validation failed: {exc}")
                except Exception:
                    st.error("Historical backtest failed. Check Streamlit logs and retry.")
                    import logging
                    logging.exception("Phase 3 historical backtest failed")
                else:
                    if scores.empty:
                        st.warning("Not enough daily history for this backtest.")
                    else:
                        st.session_state[f"backtest_scores_v3_{symbol}"] = scores
                        st.session_state[f"backtest_preds_v3_{symbol}"] = predictions

        scores = st.session_state.get(f"backtest_scores_v3_{symbol}")
        predictions = st.session_state.get(f"backtest_preds_v3_{symbol}")
        if scores is not None and not scores.empty and predictions is not None:
            # Display-only improvements: no model refitting when switching charts or horizons.
            def style_backtest_table(df):
                def error_style(value):
                    try:
                        number = float(str(value).split()[0])
                    except (ValueError, TypeError, IndexError):
                        return ""
                    if number < -1e-9:
                        return "color: #138a36; font-weight: bold"
                    if number > 1e-9:
                        return "color: #d94841; font-weight: bold"
                    return ""

                def skill_style(value):
                    try:
                        number = float(str(value).replace('%', ''))
                    except (ValueError, TypeError):
                        return ""
                    if number > 1e-9:
                        return "color: #138a36; font-weight: bold"
                    if number < -1e-9:
                        return "color: #d94841; font-weight: bold"
                    return ""

                return (df.style
                        .map(error_style, subset=['Error vs baseline'])
                        .map(skill_style, subset=['Model Skill']))

            st.dataframe(style_backtest_table(scores), use_container_width=True, hide_index=True)
            st.caption("**Model Skill:** percentage reduction in mean price error versus no-change "
                       "(positive = better; negative = worse). **Error vs baseline:** difference "
                       "in mean price error in percentage points (negative = better).")
            horizon_counts = scores.groupby('Horizon')['Tests'].min().to_dict()
            low_count = [f"{h}: {int(n)} tests" for h, n in horizon_counts.items() if int(n) < 30]
            st.caption("Sample sizes: " + "; ".join(f"{h}: {int(n)} tests" for h, n in horizon_counts.items()))
            if low_count:
                st.warning("Small historical sample: " + "; ".join(low_count) +
                           ". Interpret directional accuracy cautiously.")
            st.caption(
                "Lower absolute price/return error is better. A negative error vs baseline is an improvement. "
                "Direction accuracy measures "
                "up/down predictions; the no-change baseline makes no directional call, "
                "while 7-day momentum supplies a simple directional benchmark. "
                "Targets are spaced by horizon to avoid overlapping evaluation periods."
            )
            # Phase 3: diagnostics reuse completed predictions; no extra model fitting.
            # Regimes depend only on the trailing 30-day return at forecast time.
            with st.expander("🔎 Phase 3: When do predictions work?", expanded=False):
                st.caption(
                    "**Regime at prediction date:** Bull = previous 30-day return above +10%; "
                    "Bear = below −10%; otherwise Sideways / transition. "
                    "These thresholds are simple historical labels, not a forecast of the next regime."
                )
                diag_h = st.selectbox("Diagnostic forecast horizon", [1, 7, 30, 60],
                                      index=1, key=f"regime_horizon_{symbol}")
                dsub = predictions[predictions['Horizon'] == diag_h].copy()
                baseline_d = (dsub[dsub['Model'] == 'No-change baseline']
                              .set_index('Forecast date')['Absolute error %'])
                dsub['Baseline error %'] = dsub['Forecast date'].map(baseline_d)
                regime_rows = []
                for (regime_name, model_name), group in dsub.groupby(['Market regime', 'Model'], sort=True):
                    n = len(group)
                    mae = float(group['Absolute error %'].mean())
                    base_mae = float(group['Baseline error %'].mean())
                    skill = 100 * (1 - mae / base_mae) if base_mae > 0 else float('nan')
                    directional = group['Direction correct'].dropna()
                    regime_rows.append({
                        'Market regime': regime_name, 'Model': model_name, 'Tests': n,
                        'Price error': f'{mae:.2f}%',
                        'Model Skill': f'{skill:+.1f}%' if np.isfinite(skill) else 'N/A',
                        'Direction correct': (
                            f'{100 * directional.astype(float).mean():.1f}%'
                            if len(directional) else 'N/A'),
                    })
                regime_df = pd.DataFrame(regime_rows)
                if not regime_df.empty:
                    st.dataframe(regime_df, use_container_width=True, hide_index=True)
                    if (regime_df['Tests'] < 15).any():
                        st.warning('Some regimes have fewer than 15 forecasts. Their results are highly uncertain.')

                st.markdown('**Historical stability: earlier tests vs more recent tests**')
                st.caption(
                    "Splits the already-completed forecasts into two chronological halves. "
                    "This helps reveal whether a result depends on one market period."
                )
                stability = []
                for model_name, group in dsub.groupby('Model', sort=True):
                    group = group.sort_values('Forecast date')
                    midpoint = len(group) // 2
                    for period_name, part in [('Earlier', group.iloc[:midpoint]),
                                              ('Recent', group.iloc[midpoint:])]:
                        if part.empty:
                            continue
                        model_err = float(part['Absolute error %'].mean())
                        base_err = float(part['Baseline error %'].mean())
                        model_skill = (100 * (1 - model_err / base_err)
                                       if base_err > 0 else float('nan'))
                        stability.append({
                            'Model': model_name, 'Period': period_name,
                            'Tests': len(part), 'Price error': f'{model_err:.2f}%',
                            'Model Skill': (f'{model_skill:+.1f}%'
                                            if np.isfinite(model_skill) else 'N/A'),
                        })
                if stability:
                    st.dataframe(pd.DataFrame(stability), use_container_width=True,
                                 hide_index=True)
                st.caption(
                    "**Historical error sizes (not a future confidence interval):** "
                    "For each model, the table below gives the median and 80th-percentile "
                    "absolute return error across these completed tests. "
                    "Past performance does not guarantee future coverage."
                )
                error_rows = []
                for model_name, group in dsub.groupby('Model', sort=True):
                    if model_name == 'No-change baseline':
                        continue
                    errors = group['Return error (pp)'].dropna()
                    if errors.empty:
                        continue
                    error_rows.append({
                        'Model': model_name, 'Tests': len(errors),
                        'Median absolute return error': f'{errors.quantile(0.5):.2f} pp',
                        '80th-percentile absolute error': f'{errors.quantile(0.8):.2f} pp',
                    })
                if error_rows:
                    st.dataframe(pd.DataFrame(error_rows), use_container_width=True,
                                 hide_index=True)
                st.caption('No new regressors are trained to generate these diagnostics.')

            chosen_h = st.selectbox("Inspect forecast horizon (days)", [1, 7, 30, 60],
                                    key=f"backtest_horizon_{symbol}")
            subset = predictions[predictions['Horizon'] == chosen_h].copy()
            if not subset.empty:
                view = st.radio("Backtest chart", ["Predicted vs actual returns (%)",
                                                   "Predicted vs actual prices ($)"],
                                horizontal=True, key=f"backtest_view_{symbol}")
                if view == "Predicted vs actual returns (%)":
                    chart = subset.pivot(index='Target date', columns='Model',
                                         values='Predicted return %')
                    actual = subset.drop_duplicates('Target date').set_index('Target date')
                    chart = chart.join(actual[['Actual return %']]).sort_index()
                    st.line_chart(chart, use_container_width=True)
                    st.caption("Model returns are compared with actual BTC/ETH returns at "
                               "the same target dates. A zero return is the no-change baseline.")
                else:
                    chart = subset.pivot(index='Target date', columns='Model',
                                         values='Predicted price')
                    actual = subset.drop_duplicates('Target date').set_index('Target date')
                    chart = chart.join(actual[['Actual price']]).sort_index()
                    st.line_chart(chart, use_container_width=True)
                st.download_button("Download Phase 3 predictions (CSV)",
                                   predictions.to_csv(index=False).encode('utf-8'),
                                   file_name=f"{ASSET_TICKER.lower()}_phase3_backtest.csv",
                                   mime='text/csv', key=f"backtest_download_{symbol}")
        else:
            st.info("Click Run Phase 3 historical backtest to evaluate the models.")
