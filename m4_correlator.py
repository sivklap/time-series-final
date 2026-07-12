"""Task 3: the 'correlator' method from Ingel et al. (2020), "Correlated daily time series
and forecasting in the M4 competition" (IJF 36, 121-128), applied to our 10 series.

For a target series, the correlator searches a large corpus of *other* M4 series for a
same-length window that correlates almost perfectly (r >= 0.9999) with the target's most
recent values, then splices in (rescaled) whatever came after that matching window as the
forecast. This module downloads the official M4 corpora needed to search against (cached
locally after the first run), implements the correlator exactly as described in the paper
(Eqs. 1-6), and classifies any match found using the paper's own T1-T4 categories, which
distinguish a genuine correlation from one caused by data leakage / data-quality issues.

Reuses m4_benchmarks.py for the M4 train/test split of our own series and for the sMAPE/
MASE/OWA scoring metrics, so Task 2 and Task 3 stay consistent.
"""
import os
import urllib.request

import numpy as np
import pandas as pd

import m4_benchmarks as mb

GITHUB_BASE = 'https://raw.githubusercontent.com/Mcompetitions/M4-methods/master/Dataset'
CACHE_DIR = 'm4_corpus_cache'

FREQ_NAME = {'Y': 'Yearly', 'Q': 'Quarterly', 'M': 'Monthly', 'D': 'Daily', 'H': 'Hourly'}

# The paper's own choice of matching-window length per category (Table 3 notes): 14 points
# for everything except Yearly, where some series only have 13 observations.
MATCH_WINDOW = {'Y': 13, 'Q': 14, 'M': 14, 'D': 14, 'H': 14}

# M4's calendar step size per frequency, used to convert a StartingDate + integer offset
# into a real calendar date for the T1-T4 leakage classification.
STEP = {'Y': pd.DateOffset(years=1), 'Q': pd.DateOffset(months=3), 'M': pd.DateOffset(months=1),
        'D': pd.DateOffset(days=1), 'H': pd.DateOffset(hours=1)}


# ---------------------------------------------------------------------------
# Data acquisition -- official M4 corpora + info file, cached locally after first download
# (see m4_corpus_cache/, gitignored: large, third-party, re-derivable).
# ---------------------------------------------------------------------------

def _cache_path(name):
    os.makedirs(CACHE_DIR, exist_ok=True)
    return os.path.join(CACHE_DIR, name)


def _download(url, dest):
    if not os.path.exists(dest):
        urllib.request.urlretrieve(url, dest)
    return dest


def _parse_m4_date(date_str):
    """Parse an M4-info.csv StartingDate. Most rows use 'DD-MM-YY HH:MM', where pandas'
    default two-digit-year pivot mis-parses them (e.g. 'Y18379' -> 2063 instead of 1963),
    so the century is fixed explicitly: M4 was published in 2018, so YY<=18 -> 20YY, else
    19YY. A minority of very old Yearly series (back to the 1800s) are already stored with
    a full 4-digit year ('1866-01-01 12:00:00'), which is passed straight through."""
    if date_str[:2].isdigit() and len(date_str.split('-', 1)[0]) == 4:
        return pd.Timestamp(date_str)
    day, month, rest = date_str.split('-', 2)
    yy, time_part = rest.split(' ', 1)
    year = 2000 + int(yy) if int(yy) <= 18 else 1900 + int(yy)
    return pd.Timestamp(f'{year}-{month}-{day} {time_part}')


def load_m4_info():
    """Official M4-info.csv: true StartingDate per series id, across all 100k M4 series.
    Used for the T1-T4 leakage check -- note this is NOT the same as m4_data/'s own date
    column (see Task 3 discussion: m4_data's dates are synthetic, not authentic)."""
    dest = _cache_path('M4-info.csv')
    _download(f'{GITHUB_BASE}/M4-info.csv', dest)
    info = pd.read_csv(dest)
    info['StartingDate'] = info['StartingDate'].map(_parse_m4_date)
    return info.set_index('M4id')


def _read_m4_csv(path):
    """Read one official M4 train/test CSV (one row per series, ragged, first column = id)
    into {series_id: np.array of non-missing values}."""
    df = pd.read_csv(path, index_col=0)
    return {idx: row.dropna().to_numpy(dtype=float) for idx, row in df.iterrows()}


def download_m4_corpus(freq_letter):
    """Return {series_id: full np.array} (train+test concatenated, matching the paper's own
    post-competition retrospective analysis) for every M4 series in one frequency category.
    Cached to disk after the first call."""
    name = FREQ_NAME[freq_letter]
    cache_file = _cache_path(f'{name}_full.pkl')
    if os.path.exists(cache_file):
        return pd.read_pickle(cache_file)

    train = _read_m4_csv(_download(f'{GITHUB_BASE}/Train/{name}-train.csv', _cache_path(f'{name}-train.csv')))
    test = _read_m4_csv(_download(f'{GITHUB_BASE}/Test/{name}-test.csv', _cache_path(f'{name}-test.csv')))
    full = {sid: np.concatenate([train[sid], test[sid]]) for sid in train if sid in test}
    pd.to_pickle(full, cache_file)
    return full


# ---------------------------------------------------------------------------
# The correlator (Ingel et al., Section 2.2 / Eqs. 1-6).
# ---------------------------------------------------------------------------

def _rolling_windows(values, window):
    """All overlapping length-`window` slices of `values`, shape (len(values)-window+1, window)."""
    if len(values) < window:
        return np.empty((0, window))
    return np.lib.stride_tricks.sliding_window_view(values, window)


def _correlate_query_against_series(query, values, window):
    """Vectorized Pearson correlation (Eq. 2) of `query` against every valid window in
    `values`. Returns one correlation per window start position (NaN where the window has
    zero variance, e.g. a flat segment)."""
    windows = _rolling_windows(values, window)
    if windows.shape[0] == 0:
        return np.array([])
    q_centered = query - query.mean()
    q_std = query.std()
    w_std = windows.std(axis=1)
    cov = (windows - windows.mean(axis=1, keepdims=True)) @ q_centered / window
    with np.errstate(invalid='ignore', divide='ignore'):
        r = cov / (w_std * q_std)
    r[(w_std == 0) | (q_std == 0)] = np.nan
    return r


def find_best_matches(query, corpus, min_continuation, exclude_id=None, top_k=10):
    """Search `query` (the target's last `window` values) against every series in `corpus`
    (dict id -> full array), keeping the single best-correlated window per candidate series
    that leaves at least `min_continuation` points afterward (so a forecast of that length
    can be spliced in). Matches the paper exactly (Eqs. 1, 5): the *signed* correlation is
    maximised, not its magnitude -- a strong negative correlation does not count. Returns up
    to `top_k` (candidate_id, continuation_start_idx, r) tuples sorted by r descending. The
    trivial same-position self-match (candidate == exclude_id at the position holding `query`
    itself) is skipped so real self-correlation elsewhere in the same series (the paper's T1
    category) can still be found."""
    window = len(query)
    candidates = []
    for cid, values in corpus.items():
        n = len(values)
        max_window_end = n - min_continuation
        if max_window_end < window:
            continue
        r = _correlate_query_against_series(query, values, window)
        r_valid = r[:max_window_end - window + 1]
        if r_valid.size == 0 or np.all(np.isnan(r_valid)):
            continue
        r_valid = r_valid.copy()
        if cid == exclude_id:
            trivial = np.all(np.isclose(_rolling_windows(values, window)[:len(r_valid)], query), axis=1)
            r_valid[trivial] = np.nan
            if np.all(np.isnan(r_valid)):
                continue
        best_start = int(np.nanargmax(r_valid))
        candidates.append((cid, best_start + window, float(r_valid[best_start])))
    candidates.sort(key=lambda c: -c[2])
    return candidates[:top_k]


CORRELATION_THRESHOLD = 0.9999  # Eq. 5
STD_RATIO_THRESHOLD = 2.5       # Eq. 6


def rescale(values, donor_window, query):
    """Eq. 4: map `values` (typically the donor's continuation) from the donor window's
    scale onto the target query window's scale (z-score using the donor window, then
    re-expressed in the query window's mean/std)."""
    return (values - donor_window.mean()) * (query.std() / donor_window.std()) + query.mean()


def correlator_forecast(series_id, train, horizon, corpus, freq_letter, top_k=10):
    """The full correlator pipeline (paper's Fig. 2): find the best-correlated donor window,
    require r >= 0.9999 (Eq. 5), rescale the donor's continuation onto the target's scale
    (Eq. 4), require the rescaled forecast's std to be within 2.5x the query's std (Eq. 6),
    and retry with the next-best match if either condition fails. Returns a dict with the
    forecast and match details, or None if no candidate satisfies both conditions (the
    correlator "does not fire" -- a valid, reportable outcome)."""
    window = MATCH_WINDOW[freq_letter]
    query = np.asarray(train[-window:], dtype=float)
    matches = find_best_matches(query, corpus, min_continuation=horizon,
                                 exclude_id=series_id, top_k=top_k)
    for donor_id, cont_start, r in matches:
        if r < CORRELATION_THRESHOLD:
            break  # matches are sorted by r descending; no later one can pass either
        donor_values = corpus[donor_id]
        donor_window = donor_values[cont_start - window:cont_start]
        continuation = donor_values[cont_start:cont_start + horizon]
        forecast = rescale(continuation, donor_window, query)
        if forecast.std() <= STD_RATIO_THRESHOLD * query.std():
            return dict(forecast=forecast, donor_id=donor_id, donor_window_end=cont_start,
                        window=window, r=r)
    return None


# ---------------------------------------------------------------------------
# T1-T4 leakage classification (Section 4), using *true* M4 calendar dates from
# M4-info.csv -- not m4_data/'s own (synthetic) date column.
# ---------------------------------------------------------------------------

def _series_date_at(series_id, offset, freq_letter, info):
    """The true calendar date of the `offset`-th (0-based) observation of `series_id`."""
    start = info.loc[series_id, 'StartingDate']
    return start + offset * STEP[freq_letter]


def classify_match(target_id, train_len, window, donor_id, donor_window_end, freq_letter, info):
    """Classify a correlator match into (a scoped adaptation of) the paper's T1/T3/T4
    categories, using real calendar dates from M4-info.csv. `train_len` is the length of the
    training portion the query was drawn from (so the query's own window started at true
    index `train_len - window`, 0-based from that series' real start date); `donor_window_end`
    is the index one-past the donor's matched window in the donor's full series.

    Note: this diagnoses the specific match our correlator implementation finds, rather than
    replicating the paper's separate whole-dataset global-overlap study (their Eq. 8, a much
    larger computation comparing every pair of series over their full overlap) -- so T2
    (mutual correlation, which needs that reciprocal global search) is out of scope here."""
    if donor_id == target_id:
        return 'T1 (self-correlation)'

    target_date = _series_date_at(target_id, train_len - window, freq_letter, info)
    donor_date = _series_date_at(donor_id, donor_window_end - window, freq_letter, info)

    if target_date == donor_date:
        return 'T3 (synchronised -- data leakage)'
    return 'T4 (unsynchronised)'


# ---------------------------------------------------------------------------
# Orchestration: run the correlator for one of our 10 series against its own frequency's
# full M4 corpus, score it against Task 2's Naive 2 baseline, and classify the match if any.
# ---------------------------------------------------------------------------

def run_correlator_for_series(series_id, info=None):
    """Run the correlator for one series, scored against genuine M4 test actuals exactly
    like Task 2 (reusing mb.load_full_series/train_test_split_m4/smape/mase/owa). Returns a
    dict summarizing whether the correlator fired and, if so, its forecast, accuracy, and
    T1/T3/T4 leakage classification."""
    freq_letter = series_id[0]
    freq_info = mb.FREQ_INFO[freq_letter]
    horizon = freq_info['horizon']

    series = mb.load_full_series(series_id)
    train, test = mb.train_test_split_m4(series, horizon)

    corpus = download_m4_corpus(freq_letter)
    match = correlator_forecast(series_id, train.values, horizon, corpus, freq_letter)

    naive2_fc = mb.naive2(train.values, horizon, freq_info['sp'])[0]  # point forecast only
    s_naive2 = mb.smape(test.values, naive2_fc)
    a_naive2 = mb.mase(test.values, naive2_fc, train.values, freq_info['sp'])

    result = dict(series_id=series_id, frequency=freq_info['name'], fired=match is not None)
    if match is None:
        return result

    forecast = match['forecast']
    s = mb.smape(test.values, forecast)
    a = mb.mase(test.values, forecast, train.values, freq_info['sp'])
    result.update(
        donor_id=match['donor_id'], correlation=match['r'], forecast=forecast,
        sMAPE=s, MASE=a, OWA=mb.owa(s, a, s_naive2, a_naive2),
    )

    if info is not None:
        result['leakage'] = classify_match(series_id, len(train), match['window'],
                                            match['donor_id'], match['donor_window_end'],
                                            freq_letter, info)
    return result


def plot_correlator_forecast(result):
    """History + true holdout + correlator forecast for one series where it fired."""
    import matplotlib.pyplot as plt

    series_id, freq_letter = result['series_id'], result['series_id'][0]
    horizon = mb.FREQ_INFO[freq_letter]['horizon']
    series = mb.load_full_series(series_id)
    train, test = mb.train_test_split_m4(series, horizon)
    hist_tail = train.iloc[-3 * horizon:]

    fig, ax = plt.subplots(figsize=(8, 3.2))
    ax.plot(hist_tail.index, hist_tail.values, color='0.3', lw=1, label='history')
    ax.plot(test.index, test.values, color='black', lw=1.8, ls='--', marker='o', ms=3,
            label='actual')
    ax.plot(test.index, result['forecast'], color='firebrick', lw=1.5,
            label=f"correlator (donor {result['donor_id']}, r={result['correlation']:.4f})")
    ax.set_title(f"{series_id} ({result['frequency']}) -- correlator forecast vs. actual "
                 f"[{result.get('leakage', '?')}]")
    ax.legend(fontsize=8)
    plt.tight_layout()
    plt.show()
