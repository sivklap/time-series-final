"""Reusable M4 benchmark-forecasting utilities for Task 2.

Given the METHODS registry below (name -> forecast function), this module loads M4 series
data, splits it exactly the way the M4 competition itself did (holding out the last
`horizon` points as test), runs any subset of the 12 M4 benchmark methods, and scores them
with the competition's own metrics (sMAPE, MASE, OWA). To run these methods against a
different set of M4 series, just call `forecast_series`/`score_series` with different ids --
nothing here is specific to the 10 series used in this project.
"""
import os
import warnings

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import pmdarima as pm
import torch
from sklearn.neural_network import MLPRegressor
from statsmodels.tsa.exponential_smoothing.ets import ETSModel
from torch import nn
from statsmodels.tsa.forecasting.theta import ThetaModel
from statsmodels.tsa.holtwinters import ExponentialSmoothing
from statsmodels.tsa.seasonal import seasonal_decompose
from statsmodels.tsa.stattools import acf

# M4's horizon and seasonal period (SP) are fixed per frequency by the competition itself.
FREQ_INFO = {
    'Y': dict(name='Yearly',    horizon=6,  sp=1),
    'Q': dict(name='Quarterly', horizon=8,  sp=4),
    'M': dict(name='Monthly',   horizon=18, sp=12),
    'W': dict(name='Weekly',    horizon=13, sp=1),
    'D': dict(name='Daily',     horizon=14, sp=1),
    'H': dict(name='Hourly',    horizon=48, sp=24),
}

_SKIP_DIR_NAMES = {
    '.git', '.ipynb_checkpoints', 'node_modules', '__pycache__', 'Caches',
    'Application Support', 'Containers', 'Logs', 'Trash', '.Trash', 'Applications',
}


# ---------------------------------------------------------------------------
# Data loading -- same m4_data/ resolution approach as the EDA notebook, so
# this module works whether the kernel's cwd is the project root or not.
# ---------------------------------------------------------------------------

def _resolve_data_dir(data_dir='m4_data', probe_file=None, max_scan=15000):
    """Locate the folder holding the M4 series CSVs. `probe_file`, if given, requires that
    exact file to be present (useful when you know which series you need); otherwise any
    directory named `data_dir` containing at least one *.csv is accepted, so this works for
    any set of M4 series, not just the ones this project happens to use."""
    def has_probe(d):
        if not os.path.isdir(d):
            return False
        if probe_file is not None:
            return os.path.exists(os.path.join(d, probe_file))
        return any(f.endswith('.csv') for f in os.listdir(d))

    if has_probe(data_dir):
        return data_dir

    scanned = 0
    for root in (os.getcwd(), os.path.expanduser('~')):
        if not os.path.isdir(root):
            continue
        for dirpath, dirnames, _ in os.walk(root):
            dirnames[:] = [d for d in dirnames if not d.startswith('.') and d not in _SKIP_DIR_NAMES]
            scanned += 1
            if scanned > max_scan:
                break
            if os.path.basename(dirpath) == data_dir and has_probe(dirpath):
                return dirpath

    raise FileNotFoundError(
        f"Could not find a '{data_dir}/' folder with CSVs near the current working directory "
        f"({os.getcwd()!r}) or your home folder. Set DATA_DIR by hand."
    )


def load_full_series(series_id, data_dir=None):
    """Load one M4 series as a pandas Series indexed by date.

    Note: the CSVs in m4_data/ contain the *full* M4 series (train + test concatenated,
    verified against the official M4-methods GitHub release) -- there is no separate
    holdout file. `train_test_split_m4` below recovers the official train/test split.
    """
    data_dir = data_dir or _resolve_data_dir()
    df = pd.read_csv(os.path.join(data_dir, f'{series_id}.csv'), parse_dates=['date'])
    return pd.Series(df['value'].values, index=df['date'], name=series_id)


def train_test_split_m4(series, horizon):
    """Split a full series into (train, test) the way M4 itself did: the last `horizon`
    points are the official test/actuals, everything before that is train."""
    return series.iloc[:-horizon], series.iloc[-horizon:]


# ---------------------------------------------------------------------------
# Seasonality handling, shared by Naive 2 / SES / Holt / Damped / ARIMA below.
# Mirrors the approach in the M4 team's own benchmark script: test for seasonality
# via the ACF at the seasonal lag, and only deseasonalize (classical multiplicative
# decomposition) when that test says the series is genuinely seasonal.
# ---------------------------------------------------------------------------

def seasonality_test(values, m):
    """True if the ACF at lag m is large enough (Bartlett 90% bound) to treat the series
    as seasonal with period m."""
    x = np.asarray(values, dtype=float)
    n = len(x)
    if m <= 1 or n <= 2 * m:
        return False
    r = acf(x, nlags=m, fft=True)
    bound = 1.645 * np.sqrt((1 + 2 * np.sum(r[1:m] ** 2)) / n)
    return abs(r[m]) > bound


def deseasonalize(values, m):
    """Return (seasonally-adjusted series, length-m seasonal pattern). No-op (pattern of
    all 1s) when the series doesn't pass `seasonality_test`."""
    x = np.asarray(values, dtype=float)
    if not seasonality_test(x, m):
        return x, np.ones(m)
    result = seasonal_decompose(x, model='multiplicative', period=m, extrapolate_trend='freq')
    pattern = result.seasonal[:m]
    return x / result.seasonal, pattern


def reseasonalize(forecast, pattern, n_train):
    """Multiply a forecast made on deseasonalized data back up by the seasonal pattern,
    phase-aligned to continue the cycle right after the end of the training data."""
    m = len(pattern)
    horizon = len(forecast)
    idx = np.array([pattern[(n_train + h) % m] for h in range(horizon)])
    return np.asarray(forecast) * idx


# ---------------------------------------------------------------------------
# Method registry. Each method has the signature f(train, horizon, seasonal_period) ->
# np.ndarray of length horizon. Populated incrementally, one method at a time.
# ---------------------------------------------------------------------------

Z95 = 1.959963984540054  # two-sided 95% normal critical value


def _sqrt_h_bounds(point, sigma, z=Z95):
    """The classical growing-uncertainty prediction interval: point +/- z * sigma * sqrt(h)
    for horizon steps h = 1..len(point). This is the standard textbook formula for a naive /
    seasonal-naive style forecast (Hyndman & Athanasopoulos) and is the formula M4's own
    reference benchmark script uses for prediction intervals where no model-based interval is
    otherwise available. `sigma` is the standard deviation of the method's one-step-ahead
    in-sample residuals."""
    h = np.arange(1, len(point) + 1)
    half_width = z * sigma * np.sqrt(h)
    return point - half_width, point + half_width


def _resid_sigma(residuals):
    residuals = np.asarray(residuals, dtype=float)
    return float(np.std(residuals, ddof=1)) if len(residuals) > 1 else 0.0


def naive1(train, horizon, seasonal_period):
    """Flat forecast: repeat the last observed value for the whole horizon. The 95% PI widens
    with sqrt(h), scaled by the std of the in-sample first differences."""
    point = np.full(horizon, train[-1], dtype=float)
    sigma = _resid_sigma(np.diff(train))
    lower, upper = _sqrt_h_bounds(point, sigma)
    return point, lower, upper


def naive_s(train, horizon, seasonal_period):
    """Seasonal naive: repeat the last observed seasonal cycle. Identical to Naive 1 when
    seasonal_period is 1 (Yearly/Daily in M4). PI sigma comes from the in-sample lag-m
    differences, the same scale MASE itself uses."""
    m = seasonal_period
    if m <= 1:
        return naive1(train, horizon, seasonal_period)
    last_cycle = train[-m:]
    point = np.tile(last_cycle, int(np.ceil(horizon / m)))[:horizon]
    sigma = _resid_sigma(train[m:] - train[:-m])
    lower, upper = _sqrt_h_bounds(point, sigma)
    return point, lower, upper


def naive2(train, horizon, seasonal_period):
    """Naive 1 on the seasonally-adjusted series, then reseasonalized (M4's Naive 2
    benchmark: like Naive 1, but seasonally adjusted if the series tests as seasonal). The PI
    is built the same way: sqrt(h)-growing bounds on the deseasonalized level, then
    reseasonalized alongside the point forecast."""
    adjusted, pattern = deseasonalize(train, seasonal_period)
    flat = np.full(horizon, adjusted[-1], dtype=float)
    sigma = _resid_sigma(np.diff(adjusted))
    lower_adj, upper_adj = _sqrt_h_bounds(flat, sigma)
    point = reseasonalize(flat, pattern, len(train))
    lower = reseasonalize(lower_adj, pattern, len(train))
    upper = reseasonalize(upper_adj, pattern, len(train))
    return point, lower, upper


def _fit_smoothing(train, seasonal_period, trend=None, damped_trend=False):
    """Fit statsmodels ExponentialSmoothing on the seasonally-adjusted series (same
    deseasonalization SES/Holt/Damped/Naive 2 all share), return (fit, seasonal pattern)."""
    adjusted, pattern = deseasonalize(train, seasonal_period)
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        model = ExponentialSmoothing(adjusted, trend=trend, damped_trend=damped_trend,
                                      initialization_method='estimated')
        fit = model.fit(optimized=True)
    return fit, pattern


def _smoothing_forecast(train, horizon, seasonal_period, **fit_kwargs):
    """Shared point + 95% PI logic for SES/Holt/Damped: fit on the seasonally-adjusted
    series, build the PI from the fitted model's own in-sample residual std (sqrt(h)-growing,
    same formula as the naive methods above), then reseasonalize the point forecast and both
    bounds together."""
    fit, pattern = _fit_smoothing(train, seasonal_period, **fit_kwargs)
    point_adj = np.asarray(fit.forecast(horizon))
    sigma = _resid_sigma(fit.resid)
    lower_adj, upper_adj = _sqrt_h_bounds(point_adj, sigma)
    point = reseasonalize(point_adj, pattern, len(train))
    lower = reseasonalize(lower_adj, pattern, len(train))
    upper = reseasonalize(upper_adj, pattern, len(train))
    return point, lower, upper


def ses(train, horizon, seasonal_period):
    """Simple exponential smoothing (no trend), seasonal handling as per Naive 2."""
    return _smoothing_forecast(train, horizon, seasonal_period, trend=None)


def holt(train, horizon, seasonal_period):
    """Holt's linear-trend exponential smoothing, seasonal handling as per Naive 2."""
    return _smoothing_forecast(train, horizon, seasonal_period, trend='add')


def damped(train, horizon, seasonal_period):
    """Holt's method with a damped trend, seasonal handling as per Naive 2."""
    return _smoothing_forecast(train, horizon, seasonal_period, trend='add', damped_trend=True)


def comb(train, horizon, seasonal_period):
    """The M4 'Comb' benchmark: simple arithmetic average of SES, Holt and Damped. In the
    same spirit, its 95% PI is the average of the three components' own PI bounds."""
    components = [ses(train, horizon, seasonal_period),
                  holt(train, horizon, seasonal_period),
                  damped(train, horizon, seasonal_period)]
    point = np.mean([c[0] for c in components], axis=0)
    lower = np.mean([c[1] for c in components], axis=0)
    upper = np.mean([c[2] for c in components], axis=0)
    return point, lower, upper


def theta(train, horizon, seasonal_period):
    """The Theta method (Assimakopoulos & Nikolopoulos), M4's reference benchmark.
    statsmodels' ThetaModel has its own seasonality test, deseasonalization, and a native
    95% prediction interval (`prediction_intervals`) built in -- used directly rather than
    the generic sqrt(h) approximation used for the methods without one."""
    period = seasonal_period if seasonal_period > 1 else None
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        model = ThetaModel(train, period=period, deseasonalize=period is not None)
        fit = model.fit()
        point = np.asarray(fit.forecast(horizon))
        pi = fit.prediction_intervals(steps=horizon, alpha=0.05)
    return point, pi['lower'].to_numpy(), pi['upper'].to_numpy()


def auto_ets(train, horizon, seasonal_period):
    """Automatic ETS: small grid search over error/trend/damped/seasonal configurations,
    scored by AICc -- statsmodels has no built-in auto-selector like R's forecast::ets, so
    this hand-rolls a bounded version of the same idea. The winning model's own
    `get_prediction` gives a native 95% PI (statsmodels needs a pandas-indexed series for
    that call, hence the wrap below; it does not change the values passed to the model)."""
    n = len(train)
    m = seasonal_period if seasonal_period > 1 else None
    have_seasonal_data = m is not None and n >= 2 * m
    train_s = pd.Series(train)

    trend_options = [(None, False), ('add', False), ('add', True)]
    seasonal_options = [None] + (['add', 'mul'] if have_seasonal_data else [])

    best_fit, best_aicc = None, np.inf
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        for trend, damped_trend in trend_options:
            for seasonal in seasonal_options:
                try:
                    model = ETSModel(train_s, error='add', trend=trend, damped_trend=damped_trend,
                                      seasonal=seasonal, seasonal_periods=m if seasonal else None)
                    fit = model.fit(disp=False)
                    aicc = fit.aicc
                except Exception:
                    continue
                if np.isfinite(aicc) and aicc < best_aicc:
                    best_aicc, best_fit = aicc, fit

    if best_fit is None:
        warnings.warn('auto_ets: every ETS configuration failed to fit; falling back to Naive 2.')
        return naive2(train, horizon, seasonal_period)

    point = np.asarray(best_fit.forecast(horizon))
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        pi = best_fit.get_prediction(start=n, end=n + horizon - 1).summary_frame(alpha=0.05)
    return point, pi['pi_lower'].to_numpy(), pi['pi_upper'].to_numpy()


def auto_arima_forecast(train, horizon, seasonal_period):
    """Automatic ARIMA (pmdarima, AICc-driven order search) on the seasonally-adjusted
    series -- same deseasonalization as the other stat benchmarks. Fitting is run
    non-seasonal on the adjusted series rather than a full seasonal ARIMA search, which
    keeps runtime bounded for the monthly/hourly series (seasonal order search at m=12/24
    across 10 series would be far slower) while still respecting each series' seasonality.
    pmdarima returns a native 95% confidence interval directly (`return_conf_int`), which is
    reseasonalized alongside the point forecast rather than re-derived."""
    adjusted, pattern = deseasonalize(train, seasonal_period)
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        model = pm.auto_arima(adjusted, seasonal=False, stepwise=True,
                               suppress_warnings=True, error_action='ignore',
                               max_p=5, max_q=5, max_d=2)
        point_adj, conf = model.predict(horizon, return_conf_int=True, alpha=0.05)
    point_adj = np.asarray(point_adj)
    point = reseasonalize(point_adj, pattern, len(train))
    lower = reseasonalize(conf[:, 0], pattern, len(train))
    upper = reseasonalize(conf[:, 1], pattern, len(train))
    return point, lower, upper


def _lag_window_size(n, seasonal_period):
    """A small, shared choice of lookback window for the two ML benchmarks: one full
    seasonal cycle when the series is seasonal, else a short default -- bounded so there
    are always enough training windows left over."""
    window = seasonal_period if seasonal_period > 1 else 4
    return min(window, max(2, n // 2))


def _make_lag_dataset(values, window):
    X = np.array([values[i:i + window] for i in range(len(values) - window)])
    y = values[window:]
    return X, y


def _iterative_forecast(predict_one, last_window, horizon):
    """Roll a one-step-ahead predictor forward `horizon` times, feeding each prediction
    back in as the newest lag -- shared by the MLP and RNN benchmarks."""
    history = list(last_window)
    window = len(last_window)
    preds = []
    for _ in range(horizon):
        yhat = predict_one(np.array(history[-window:]))
        preds.append(yhat)
        history.append(yhat)
    return np.array(preds)


def _detrend(values):
    """Fit and remove a linear trend. The official M4 ML benchmark script
    (ML_benchmarks.py, M4-methods GitHub repo) deseasonalizes *and* detrends before
    handing lag-window features to the MLP/RNN; our earlier version only deseasonalized.
    Without this, a trend-heavy series (e.g. Y18379's ~40x growth) forces the network to
    extrapolate a moving target instead of learning short-term dynamics around a flat
    baseline, which is why both ML benchmarks did worst on the most trend/outlier-heavy
    series in Task 2."""
    x = np.arange(len(values))
    slope, intercept = np.polyfit(x, values, 1)
    return values - (slope * x + intercept), (slope, intercept)


def _retrend(values, trend_coef, start_index):
    """Inverse of `_detrend`: add the fitted line back in, continuing from `start_index`
    (the length of the series the trend was originally fit on)."""
    slope, intercept = trend_coef
    x = start_index + np.arange(len(values))
    return values + slope * x + intercept


def _clip_forecast(fc, series_max):
    """Post-processing safety net from M4's ML_benchmarks.py: clip negative forecasts to
    0 and extreme forecasts (over 1000x the series' historical max) down to that max."""
    fc = np.where(fc < 0, 0.0, fc)
    fc = np.where(fc > 1000 * series_max, series_max, fc)
    return fc


def _ml_finish(scaled_arr, std, mean, trend_coef, n_adjusted, pattern, n_train, series_max):
    """Shared inverse-transform chain for the MLP/RNN benchmarks: un-standardize, add the
    trend line back, reseasonalize, then apply the reference script's clipping. Applied
    identically to the point forecast and both PI bounds so all three stay on a consistent
    scale."""
    detrended_arr = scaled_arr * std + mean
    arr = _retrend(detrended_arr, trend_coef, n_adjusted)
    arr = reseasonalize(arr, pattern, n_train)
    return _clip_forecast(arr, series_max)


def mlp_forecast(train, horizon, seasonal_period, hidden_layer_sizes=6, random_state=42):
    """MLP benchmark, matching the architecture and hyperparameters in M4's own
    ML_benchmarks.py reference script (`mlp_bench`): a single hidden layer of 6 units
    with a *linear* ('identity') activation, Adam with an adaptive learning rate, on
    lag-window features of the deseasonalized, detrended, standardized series, forecasting
    iteratively. With a linear activation on every layer the network is mathematically
    just a linear model of the lag features, not a nonlinear one, which is a real property
    of the M4 benchmark worth noting, not a simplification made here.

    The MLP has no native prediction interval, so its 95% PI uses the same sqrt(h) formula
    as the naive methods, with sigma taken from the network's own one-step-ahead training
    residuals (in the standardized lag-feature space, then carried through the same
    unscale/retrend/reseasonalize chain as the point forecast)."""
    adjusted, pattern = deseasonalize(train, seasonal_period)
    detrended, trend_coef = _detrend(adjusted)
    mean, std = detrended.mean(), (detrended.std() or 1.0)
    scaled = (detrended - mean) / std

    window = _lag_window_size(len(scaled), seasonal_period)
    X, y = _make_lag_dataset(scaled, window)

    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        model = MLPRegressor(hidden_layer_sizes=hidden_layer_sizes, activation='identity',
                              solver='adam', max_iter=100, learning_rate='adaptive',
                              learning_rate_init=0.001, random_state=random_state)
        model.fit(X, y)
    # The reference script trains 30 copies of this model (fixed random_state=42 each
    # time) and takes the median forecast. With a fixed seed every copy is identical, so
    # that ensembling step has no effect on the result; it is skipped here rather than
    # repeated 30x for no benefit.
    sigma_scaled = _resid_sigma(model.predict(X) - y)

    scaled_fc = _iterative_forecast(lambda x: model.predict(x.reshape(1, -1))[0],
                                     scaled[-window:], horizon)
    lower_scaled, upper_scaled = _sqrt_h_bounds(scaled_fc, sigma_scaled)

    args = (std, mean, trend_coef, len(adjusted), pattern, len(train), train.max())
    point = _ml_finish(scaled_fc, *args)
    lower = _ml_finish(lower_scaled, *args)
    upper = _ml_finish(upper_scaled, *args)
    return point, lower, upper


class _LinearRNNCell(nn.Module):
    """A single-layer Elman RNN matching M4's ML_benchmarks.py reference (`rnn_bench`):
    SimpleRNN(6, activation='linear', use_bias=False) followed by a biased linear Dense
    output layer. PyTorch's built-in nn.RNN only supports tanh/relu nonlinearities, so the
    (non-)activation and no-bias recurrent step are implemented by hand here to match the
    reference exactly, with the same glorot/orthogonal initialization it specifies."""

    def __init__(self, hidden_size=6):
        super().__init__()
        self.hidden_size = hidden_size
        self.w_ih = nn.Linear(1, hidden_size, bias=False)
        self.w_hh = nn.Linear(hidden_size, hidden_size, bias=False)
        self.fc = nn.Linear(hidden_size, 1, bias=True)
        nn.init.xavier_uniform_(self.w_ih.weight)
        nn.init.orthogonal_(self.w_hh.weight)
        nn.init.xavier_uniform_(self.fc.weight)
        nn.init.zeros_(self.fc.bias)

    def forward(self, x):
        h = torch.zeros(x.shape[0], self.hidden_size)
        for t in range(x.shape[1]):
            h = self.w_ih(x[:, t, :]) + self.w_hh(h)  # no activation: linear recurrence
        return self.fc(h).squeeze(-1)


def rnn_forecast(train, horizon, seasonal_period, hidden_size=6, epochs=100, lr=0.001,
                  random_state=42):
    """RNN benchmark, matching M4's ML_benchmarks.py reference script: a linear-activation
    SimpleRNN trained with RMSprop, one sample per gradient step (batch_size=1, as in the
    reference), on the same deseasonalized/detrended/standardized lag-window setup as the
    MLP benchmark above. Its 95% PI uses the same sqrt(h) approach as the MLP benchmark,
    with sigma from the trained network's own one-step-ahead training residuals."""
    adjusted, pattern = deseasonalize(train, seasonal_period)
    detrended, trend_coef = _detrend(adjusted)
    mean, std = detrended.mean(), (detrended.std() or 1.0)
    scaled = (detrended - mean) / std

    window = _lag_window_size(len(scaled), seasonal_period)
    X, y = _make_lag_dataset(scaled, window)

    torch.manual_seed(random_state)
    X_t = torch.tensor(X, dtype=torch.float32).unsqueeze(-1)
    y_t = torch.tensor(y, dtype=torch.float32)

    model = _LinearRNNCell(hidden_size=hidden_size)
    optimizer = torch.optim.RMSprop(model.parameters(), lr=lr)
    loss_fn = nn.MSELoss()
    model.train()
    rng = np.random.default_rng(random_state)
    n = len(X_t)
    for _ in range(epochs):
        for i in rng.permutation(n):
            optimizer.zero_grad()
            loss = loss_fn(model(X_t[i:i + 1]), y_t[i:i + 1])
            loss.backward()
            optimizer.step()
    model.eval()

    def predict_one(window_values):
        with torch.no_grad():
            x = torch.tensor(window_values, dtype=torch.float32).view(1, -1, 1)
            return model(x).item()

    with torch.no_grad():
        sigma_scaled = _resid_sigma((model(X_t) - y_t).numpy())

    scaled_fc = _iterative_forecast(predict_one, scaled[-window:], horizon)
    lower_scaled, upper_scaled = _sqrt_h_bounds(scaled_fc, sigma_scaled)

    args = (std, mean, trend_coef, len(adjusted), pattern, len(train), train.max())
    point = _ml_finish(scaled_fc, *args)
    lower = _ml_finish(lower_scaled, *args)
    upper = _ml_finish(upper_scaled, *args)
    return point, lower, upper


METHODS = {
    'Naive 1': naive1,
    'Naive S': naive_s,
    'Naive 2': naive2,
    'SES': ses,
    'Holt': holt,
    'Damped': damped,
    'Comb': comb,
    'Theta': theta,
    'ETS': auto_ets,
    'ARIMA': auto_arima_forecast,
    'MLP': mlp_forecast,
    'RNN': rnn_forecast,
}


# ---------------------------------------------------------------------------
# Metrics (official M4 definitions).
# ---------------------------------------------------------------------------

def smape(actual, forecast):
    actual = np.asarray(actual, dtype=float)
    forecast = np.asarray(forecast, dtype=float)
    denom = np.abs(actual) + np.abs(forecast)
    return float(np.mean(np.where(denom == 0, 0.0, 200 * np.abs(actual - forecast) / denom)))


def mase(actual, forecast, insample, m):
    actual = np.asarray(actual, dtype=float)
    forecast = np.asarray(forecast, dtype=float)
    insample = np.asarray(insample, dtype=float)
    m = m if m > 1 else 1
    scale = np.mean(np.abs(insample[m:] - insample[:-m]))
    return float(np.mean(np.abs(actual - forecast)) / scale) if scale > 0 else np.nan


def owa(smape_val, mase_val, smape_naive2, mase_naive2):
    return 0.5 * (smape_val / smape_naive2 + mase_val / mase_naive2)


def msis(actual, lower, upper, insample, m, alpha=0.05):
    """Mean Scaled Interval Score (official M4 definition): the interval width plus a
    penalty (2/alpha times the miss) for every point that falls outside [lower, upper],
    scaled by the same in-sample seasonal-naive MAE used by MASE. This is the metric M4
    itself used to score the competition's 95% prediction intervals (alpha=0.05), the
    interval-forecasting analogue of MASE. Lower is better; like MASE, it is unitless and
    comparable across series of different scale."""
    actual = np.asarray(actual, dtype=float)
    lower = np.asarray(lower, dtype=float)
    upper = np.asarray(upper, dtype=float)
    insample = np.asarray(insample, dtype=float)
    m = m if m > 1 else 1
    scale = np.mean(np.abs(insample[m:] - insample[:-m]))
    width = upper - lower
    penalty = (2 / alpha) * (np.where(actual < lower, lower - actual, 0.0)
                              + np.where(actual > upper, actual - upper, 0.0))
    return float(np.mean(width + penalty) / scale) if scale > 0 else np.nan


# ---------------------------------------------------------------------------
# Orchestration.
# ---------------------------------------------------------------------------

def forecast_series(series_id, methods=None, data_dir=None):
    """Load one series, split it the M4 way, and run every method in `methods`
    (defaults to the full METHODS registry). Each method returns (point, lower, upper);
    returns a dict with the train/test data and three methods x horizon-step DataFrames
    (point forecast, 95% PI lower bound, 95% PI upper bound)."""
    methods = METHODS if methods is None else methods
    info = FREQ_INFO[series_id[0]]
    horizon, sp = info['horizon'], info['sp']

    series = load_full_series(series_id, data_dir=data_dir)
    train, test = train_test_split_m4(series, horizon)

    points, lowers, uppers = {}, {}, {}
    for name, fn in methods.items():
        point, lower, upper = fn(train.values, horizon, sp)
        points[name] = np.asarray(point, dtype=float)
        lowers[name] = np.asarray(lower, dtype=float)
        uppers[name] = np.asarray(upper, dtype=float)

    def _to_df(d):
        df = pd.DataFrame(d, index=test.index).T
        df.index.name = 'method'
        return df

    return dict(series_id=series_id, frequency=info['name'], horizon=horizon,
                seasonal_period=sp, train=train, test=test, forecasts=_to_df(points),
                lower=_to_df(lowers), upper=_to_df(uppers))


def score_series(result, methods=None):
    """Score every method's forecast in `result` (from `forecast_series`) against the
    true holdout, returning a tidy DataFrame with sMAPE / MASE / OWA / MSIS per method.
    OWA (point-forecast accuracy) and MSIS (95% interval accuracy) are both computed
    relative to this series' own Naive 2 as the baseline (a documented simplification for
    a 10-series project, vs. the full-competition reference scores)."""
    methods = METHODS if methods is None else methods
    test, train, m = result['test'].values, result['train'].values, result['seasonal_period']
    fc, lo, hi = result['forecasts'], result['lower'], result['upper']

    if 'Naive 2' in fc.index:
        naive2_fc = fc.loc['Naive 2'].values
    elif 'Naive 2' in methods:
        naive2_fc = np.asarray(methods['Naive 2'](train, result['horizon'], m)[0], dtype=float)
    else:
        # Naive 2 not implemented yet (early in incremental development) -- fall back to
        # Naive 1 as the OWA reference so scoring still works while methods are being added.
        naive2_fc = np.asarray(methods['Naive 1'](train, result['horizon'], m)[0], dtype=float)
    s_naive2 = smape(test, naive2_fc)
    a_naive2 = mase(test, naive2_fc, train, m)

    rows = []
    for name in fc.index:
        f = fc.loc[name].values
        s, a = smape(test, f), mase(test, f, train, m)
        row = dict(series_id=result['series_id'], method=name, sMAPE=s, MASE=a,
                   OWA=owa(s, a, s_naive2, a_naive2))
        if name in lo.index and name in hi.index:
            row['MSIS'] = msis(test, lo.loc[name].values, hi.loc[name].values, train, m)
        rows.append(row)
    return pd.DataFrame(rows)


# ---------------------------------------------------------------------------
# Plotting. Methods are grouped into families so a 12-line forecast comparison stays
# readable instead of one axis with 12 overlapping colors.
# ---------------------------------------------------------------------------

FAMILIES = {
    'Naive family': ['Naive 1', 'Naive S', 'Naive 2'],
    'Smoothing family': ['SES', 'Holt', 'Damped', 'Comb', 'Theta'],
    'Auto & ML family': ['ETS', 'ARIMA', 'MLP', 'RNN'],
}


def plot_forecasts(result, families=None, history_points=None):
    """One row of small-multiple panels (one per method family) showing recent history,
    the true holdout, and every forecast in that family for a single series, each with its
    95% prediction interval shaded lightly behind it (low alpha so up to 5 overlapping
    bands per panel stay readable rather than turning into a solid block)."""
    families = {k: v for k, v in (families or FAMILIES).items()
                if any(m in result['forecasts'].index for m in v)}
    train, test, fc = result['train'], result['test'], result['forecasts']
    lo, hi = result.get('lower'), result.get('upper')
    history_points = history_points or max(3 * result['horizon'], 12)
    hist_tail = train.iloc[-history_points:]

    fig, axes = plt.subplots(1, len(families), figsize=(4.3 * len(families), 3), sharey=True)
    axes = np.atleast_1d(axes)
    for ax, (fam_name, methods) in zip(axes, families.items()):
        ax.plot(hist_tail.index, hist_tail.values, color='0.3', lw=1, label='history')
        ax.plot(test.index, test.values, color='black', lw=1.8, ls='--', marker='o', ms=3,
                label='actual')
        for name in methods:
            if name in fc.index:
                line, = ax.plot(test.index, fc.loc[name].values, lw=1.2, label=name)
                if lo is not None and hi is not None and name in lo.index:
                    ax.fill_between(test.index, lo.loc[name].values, hi.loc[name].values,
                                     color=line.get_color(), alpha=0.10, lw=0)
        ax.set_title(fam_name, fontsize=9)
        ax.legend(fontsize=6, loc='best')
        ax.tick_params(labelsize=7)
        ax.xaxis.set_major_locator(plt.MaxNLocator(5))
    fig.suptitle(f"{result['series_id']} ({result['frequency']}) -- forecasts by method family "
                 f"(shaded = 95% prediction interval)")
    fig.autofmt_xdate(rotation=30, ha='right')
    plt.tight_layout(rect=[0, 0, 1, 0.93])
    plt.show()


def plot_score_summary(all_scores, metric='OWA'):
    """Heatmap of `metric` (series x method) plus a bar chart of each method's mean score
    across all series, sorted best-to-worst. Returns the mean-score Series."""
    pivot = all_scores.pivot(index='series_id', columns='method', values=metric)
    fig, axes = plt.subplots(1, 2, figsize=(13, 4), gridspec_kw={'width_ratios': [2, 1]})

    im = axes[0].imshow(pivot.values, cmap='RdYlGn_r', aspect='auto', vmin=0, vmax=2)
    axes[0].set_xticks(range(len(pivot.columns)))
    axes[0].set_xticklabels(pivot.columns, rotation=45, ha='right', fontsize=8)
    axes[0].set_yticks(range(len(pivot.index)))
    axes[0].set_yticklabels(pivot.index, fontsize=8)
    axes[0].set_title(f'{metric} by series x method (lower/greener = better)', fontsize=10)
    fig.colorbar(im, ax=axes[0], shrink=0.8)

    mean_scores = pivot.mean(axis=0).sort_values()
    # Cap the axis so one extreme mean (e.g. a method destabilized by a single outlier
    # series) doesn't compress every other method's bar into an unreadable sliver; any
    # bar beyond the cap is drawn up to the cap and labelled with its true value instead.
    cap = min(mean_scores.max(), max(2.5, mean_scores.drop(mean_scores.idxmax()).max() * 1.3))
    bars = axes[1].barh(mean_scores.index[::-1], mean_scores.clip(upper=cap).values[::-1],
                         color='steelblue')
    for bar, value in zip(bars, mean_scores.values[::-1]):
        if value > cap:
            axes[1].text(cap, bar.get_y() + bar.get_height() / 2, f'  {value:.2f}',
                          va='center', fontsize=7, color='firebrick')
    axes[1].axvline(1.0, color='gray', ls='--', lw=1)
    axes[1].set_xlim(0, cap * 1.05)
    axes[1].set_title(f'Mean {metric} across {len(pivot)} series', fontsize=10)
    plt.tight_layout()
    plt.show()
    return mean_scores
