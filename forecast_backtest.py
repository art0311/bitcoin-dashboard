"""Phase 3: leakage-aware BTC/ETH daily-return forecasting and walk-forward evaluation.

This module is independent of Streamlit. It makes no API calls and writes no files.
Training at origin i includes only labels whose target date is <= origin i.
"""
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

HORIZONS = (1, 7, 30, 60)
FEATURES = (
    'ret_1', 'ret_3', 'ret_7', 'ret_14', 'ret_30',
    'vol_7', 'vol_30', 'sma_7_gap', 'sma_30_gap',
    'rsi_14', 'volume_ratio', 'macd_gap', 'macd_hist',
    'range_1', 'volume_change_7',
)


class CandleValidationError(ValueError):
    """Daily history is not safe for calendar-day forecasting."""


def validate_daily_history(raw, today_utc=None, require_latest=False):
    """Return sorted, completed UTC daily candles or reject unsafe history.

    Naive daily dates are interpreted as UTC (Yahoo crypto convention).
    No missing/duplicate dates or invalid price/volume rows are imputed or dropped.
    Today's and future candles are excluded before testing completed history.
    """
    required = ['Close', 'High', 'Low', 'Volume']
    if raw is None or raw.empty:
        raise CandleValidationError('No daily history available')
    df = raw.copy()
    if isinstance(df.columns, pd.MultiIndex):
        df.columns = df.columns.get_level_values(0)
    if df.columns.duplicated().any() or any(c not in df for c in required):
        raise CandleValidationError('Missing or ambiguous daily OHLCV columns')
    if not isinstance(df.index, pd.DatetimeIndex):
        raise CandleValidationError('Daily history must have a DatetimeIndex')
    dates = pd.to_datetime(df.index, utc=True, errors='coerce')
    if dates.isna().any():
        raise CandleValidationError('Invalid candle timestamp')
    cutoff = pd.Timestamp.now(tz='UTC').normalize() if today_utc is None else pd.Timestamp(today_utc)
    cutoff = (cutoff.tz_localize('UTC') if cutoff.tzinfo is None else cutoff.tz_convert('UTC')).normalize()
    df.index = dates
    df = df.loc[df.index < cutoff, required].copy().sort_index()
    if df.empty:
        raise CandleValidationError('No completed UTC daily candles available')
    if not (df.index == df.index.normalize()).all():
        raise CandleValidationError('Expected UTC-midnight daily candle timestamps')
    if df.index.has_duplicates:
        duplicates = df.index[df.index.duplicated()].unique()
        raise CandleValidationError(f'Duplicate daily candle dates: {list(duplicates.strftime("%Y-%m-%d")[:5])}')
    if require_latest and df.index[-1] != cutoff - pd.Timedelta(days=1):
        raise CandleValidationError(f"Does not have yesterday's completed UTC candle ({(cutoff - pd.Timedelta(days=1)).date()}); latest returned {df.index[-1].date()}; retry later")
    expected = pd.date_range(df.index[0], df.index[-1], freq='D')
    missing = expected.difference(df.index)
    if len(missing):
        raise CandleValidationError(f'Missing {len(missing)} daily candle(s); first dates: {list(missing.strftime("%Y-%m-%d")[:5])}')
    for c in required:
        df[c] = pd.to_numeric(df[c], errors='coerce').astype(float)
    finite = np.isfinite(df[required]).all(axis=1)
    valid = (finite & (df[['Close', 'High', 'Low']] > 0).all(axis=1)
             & (df['High'] >= df['Close']) & (df['Close'] >= df['Low'])
             & (df['Volume'] >= 0))
    if not valid.all():
        bad = df.index[~valid]
        raise CandleValidationError(f'Invalid OHLCV in {len(bad)} completed candle(s); first dates: {list(bad.strftime("%Y-%m-%d")[:5])}')
    return df


def feature_frame(raw):
    """Create features known at each daily candle close; no future values or global scaling."""
    df = validate_daily_history(raw)
    close = df['Close']
    volume = df['Volume'].fillna(0).clip(lower=0)
    ret = close.pct_change(fill_method=None)
    out = pd.DataFrame(index=df.index)
    for n in (1, 3, 7, 14, 30):
        out[f'ret_{n}'] = close.pct_change(n, fill_method=None)
    out['vol_7'] = ret.rolling(7, min_periods=7).std()
    out['vol_30'] = ret.rolling(30, min_periods=30).std()
    out['sma_7_gap'] = close / close.rolling(7, min_periods=7).mean() - 1
    out['sma_30_gap'] = close / close.rolling(30, min_periods=30).mean() - 1
    delta = close.diff()
    up = delta.clip(lower=0).ewm(alpha=1/14, adjust=False).mean()
    down = (-delta).clip(lower=0).ewm(alpha=1/14, adjust=False).mean()
    rs_denom = up + down
    out['rsi_14'] = (100 * up / rs_denom.where(rs_denom > 0)).fillna(50) / 100
    avg_vol = volume.rolling(30, min_periods=30).mean()
    out['volume_ratio'] = volume / avg_vol.where(avg_vol > 0)
    ema12 = close.ewm(span=12, adjust=False).mean()
    ema26 = close.ewm(span=26, adjust=False).mean()
    macd = ema12 - ema26
    signal = macd.ewm(span=9, adjust=False).mean()
    out['macd_gap'] = macd / close
    out['macd_hist'] = (macd - signal) / close
    out['range_1'] = (df['High'] - df['Low']) / close
    out['volume_change_7'] = volume / volume.shift(7).replace(0, np.nan) - 1
    # Regime is computed from trailing information only (no future leakage).
    # A simple 30-day trend classification, independent of the models.
    trend30 = close.pct_change(30, fill_method=None)
    out['Market regime'] = np.select(
        [trend30 > 0.10, trend30 < -0.10],
        ['Bull', 'Bear'], default='Sideways / transition'
    )
    out['Close'] = close
    return out.replace([np.inf, -np.inf], np.nan)


def _models():
    return {
        'Ridge Regression': make_pipeline(StandardScaler(), Ridge(alpha=10.0)),
        'Random Forest': RandomForestRegressor(
            n_estimators=80, max_depth=5, min_samples_leaf=8,
            max_features=0.8, random_state=42, n_jobs=-1,
        ),
    }


def _test_origins(first, last, horizon, max_tests):
    """Non-overlapping target periods; recent tests preferred when capped."""
    if last < first:
        return np.array([], dtype=int)
    origins = np.arange(first, last + 1, horizon, dtype=int)
    return origins[-max_tests:] if max_tests and len(origins) > max_tests else origins


def run_backtest(raw, horizons=HORIZONS, min_train=180, max_tests=60):
    """Return (summary, individual predictions), using strict time-series testing.

    Every observation predicts an h-candle *return*, converted into a future price.
    At test origin i, training rows j are allowed only when j+h <= i.
    All model preprocessing is fitted on training rows only.
    """
    feat = feature_frame(raw)
    if feat.empty:
        return pd.DataFrame(), pd.DataFrame()
    detail = []
    for h in horizons:
        h = int(h)
        if h < 1:
            continue
        data = feat.copy()
        data['target'] = data['Close'].shift(-h) / data['Close'] - 1
        first_origin = min_train + h + 35
        last_origin = len(data) - h - 1
        for i in _test_origins(first_origin, last_origin, h, max_tests):
            # Training is purged by horizon; the latest training label matures at i.
            train = data.iloc[:i-h+1].dropna(subset=list(FEATURES) + ['target'])
            test = data.iloc[[i]].dropna(subset=list(FEATURES))
            if len(train) < min_train or test.empty:
                continue
            current = float(data['Close'].iloc[i])
            actual = float(data['Close'].iloc[i+h])
            actual_return = 100.0 * (actual / current - 1)
            base = {
                'Horizon': h,
                'Forecast date': str(data.index[i].date()),
                'Target date': str(data.index[i+h].date()),
                'Current price': current,
                'Actual price': actual,
                'Actual return %': actual_return,
                'Market regime': str(data['Market regime'].iloc[i]),
            }
            for name, model in _models().items():
                model.fit(train[list(FEATURES)], train['target'])
                forecast_return = float(model.predict(test[list(FEATURES)])[0])
                # Don't silently clip model outputs: backtest should expose failures.
                predicted_price = current * (1 + forecast_return)
                if not np.isfinite(predicted_price):
                    continue
                detail.append({**base, 'Model': name,
                               'Predicted price': predicted_price,
                               'Predicted return %': forecast_return * 100.0})
            # Horizon-aware momentum benchmark: convert the trailing 7-day
            # gross return into an equivalent daily compounded growth factor,
            # then project it over the selected h-day forecast horizon.
            # Uses only prices observed at the origin; no model fitting.
            trailing_7d_factor = float(current / data['Close'].iloc[i - 7])
            momentum_return = trailing_7d_factor ** (h / 7.0) - 1.0
            detail.append({**base, 'Model': '7-day momentum benchmark',
                           'Predicted price': current * (1.0 + momentum_return),
                           'Predicted return %': momentum_return * 100.0})
            detail.append({**base, 'Model': 'No-change baseline',
                           'Predicted price': current, 'Predicted return %': 0.0})
    details = pd.DataFrame(detail)
    if details.empty:
        return pd.DataFrame(), details
    details['Absolute error %'] = (100 * (details['Predicted price'] - details['Actual price']).abs()
                                   / details['Actual price'])
    details['Return error (pp)'] = (details['Predicted return %'] - details['Actual return %']).abs()
    details['Abs price error ($)'] = (details['Predicted price'] - details['Actual price']).abs()
    details['Signed return error (pp)'] = (details['Predicted return %'] - details['Actual return %'])
    details['Direction correct'] = (np.sign(details['Predicted return %']) ==
                                    np.sign(details['Actual return %']))
    details['Direction correct'] = details['Direction correct'].astype(object)
    details.loc[details['Model'] == 'No-change baseline', 'Direction correct'] = np.nan
    baseline_by_horizon = (
        details[details['Model'] == 'No-change baseline']
        .groupby('Horizon')['Absolute error %'].mean().to_dict()
    )
    summary = []
    for (h, model), group in details.groupby(['Horizon', 'Model'], sort=True):
        direction = group['Direction correct'].dropna()
        baseline_error = baseline_by_horizon.get(h, np.nan)
        model_error = group['Absolute error %'].mean()
        # Positive skill means lower price error than the no-change baseline.
        skill = (100.0 * (baseline_error - model_error) / baseline_error
                 if np.isfinite(baseline_error) and baseline_error > 0 else np.nan)
        summary.append({
            'Horizon': f'{h}d', 'Model': model, 'Tests': len(group),
            'Mean abs. price error': f"{group['Absolute error %'].mean():.2f}%",
            'Mean abs. return error': f"{group['Return error (pp)'].mean():.2f} pp",
            'Error vs baseline': (f'{model_error - baseline_error:+.2f} pp'
                                  if model != 'No-change baseline' else '—'),
            'Model Skill': (f'{skill:+.1f}%' if model != 'No-change baseline'
                            and np.isfinite(skill) else ('0.0%' if model == 'No-change baseline' else 'N/A')),
            'Direction accuracy': (f'{100 * direction.astype(float).mean():.1f}%'
                                   if len(direction) else 'N/A'),
        })
    return pd.DataFrame(summary), details
