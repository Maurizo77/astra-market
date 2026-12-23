"""Experimental forecasters. All train/test boundaries are dates, never random splits."""
from time import perf_counter
from functools import lru_cache

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression

from forecast import features, _validated_close, HORIZONS
from outlook import trend_features
from lstm_trial import predict_lstm


LIGHT = ("Price control", "EMA", "Random Forest", "LSTM")
BOOSTERS = ("XGBoost", "LightGBM", "CatBoost")
SENTIMENT = "EMA + sentiment"
INPUTS = ("return_1", "return_3", "return_7", "lag_1", "last_sign", "streak",
          "persistence", "trend", "reversion", "vol_ratio", "weekday_sin", "weekday_cos")
WINDOW = 720
L2_LSTM = "LSTM + L2"


def _binary(name, x, y, test):
    if y.min() == y.max() or not np.any(x):
        return np.full(len(test), (y.sum() + .5) / (len(y) + 1))
    if name in ("LSTM", L2_LSTM):
        return predict_lstm(x, y, test, l2=.001 if name == L2_LSTM else 0.)
    if name in ("Price control", "EMA", SENTIMENT):
        model = LogisticRegression(C=1/60, max_iter=150)
    elif name == "Random Forest":
        model = RandomForestClassifier(n_estimators=32, max_depth=4, min_samples_leaf=25,
                                       random_state=41, n_jobs=1)
    elif name == "XGBoost":
        from xgboost import XGBClassifier
        model = XGBClassifier(n_estimators=32, max_depth=3, min_child_weight=8,
                              learning_rate=.06, reg_lambda=5., n_jobs=1,
                              tree_method="hist", random_state=41)
    elif name == "LightGBM":
        from lightgbm import LGBMClassifier
        model = LGBMClassifier(n_estimators=32, max_depth=3, num_leaves=6, min_child_samples=30,
                               learning_rate=.06, reg_lambda=5., n_jobs=1, deterministic=True,
                               force_col_wise=True, verbosity=-1, random_state=41)
        x, test = pd.DataFrame(x), pd.DataFrame(test)
    elif name == "CatBoost":
        from catboost import CatBoostClassifier
        model = CatBoostClassifier(iterations=32, depth=3, learning_rate=.06, l2_leaf_reg=5.,
                                   thread_count=1, random_seed=41, verbose=False,
                                   allow_writing_files=False)
        model.fit(x, y)
        return model.predict_proba(test, thread_count=1)[:, 1]
    else:
        raise ValueError("Unknown experimental model")
    return model.fit(x, y).predict_proba(test)[:, 1]


def _standardize(train, test):
    valid = np.isfinite(train)
    n = valid.sum(axis=0).clip(min=1)
    avg = np.where(valid, train, 0.).sum(axis=0) / n
    centered = np.where(valid, train - avg, 0.)
    scale = np.sqrt((centered**2).sum(axis=0) / n)
    scale = np.where(scale > 1e-10, scale, np.inf)
    return (centered / scale).clip(-6, 6), np.nan_to_num((test - avg) / scale).clip(-6, 6)


@lru_cache(maxsize=96)
def _cached_fold(name, width, train, labels, test):
    """Cache one public-data fit by exact train, test and outcome bytes."""
    x = np.frombuffer(train, dtype=np.float64).reshape(-1, width)
    y = np.frombuffer(labels, dtype=np.int64)
    t = np.frombuffer(test, dtype=np.float64).reshape(-1, width)
    return _binary(name, x, y, t)


def sentiment_mask(index, dates, horizon, sentiment):
    """Eligible at the forecast date and supported before its monthly fit."""
    positions = index.get_indexer(dates)
    months = index.to_period("M")
    end = (months.searchsorted(months[positions]) - horizon).clip(min=0)
    present = sentiment.reindex(index).notna().to_numpy()
    count = np.r_[0, present.cumsum()]
    return present[positions] & ((count[end] - count[(end-WINDOW).clip(min=0)]) >= 60)


def fit_candidates(bars, horizon, dates, models=LIGHT, sentiment=None, *, cache=False):
    """Fit at the start of each month and score each date using observations through it.

    Binary inputs include flat dates to preserve LSTM sequences. Split P(not up)
    by the smoothed historical flat fraction among non-up outcomes, exactly once.
    """
    close = _validated_close(bars)
    if (isinstance(horizon, bool) or not isinstance(horizon, (int, np.integer))
            or horizon not in HORIZONS or not models or not set(models) <= set(LIGHT + BOOSTERS + (L2_LSTM,))):
        raise ValueError("Choose supported models and a 1, 3 or 7 session horizon.")
    x = features(close).loc[:, INPUTS].copy()
    trend = trend_features(close)
    x[["ema_gap", "ema_distance"]] = trend[["ema_gap", "ema_distance"]]
    if sentiment is not None:
        if (not isinstance(sentiment, pd.Series) or not sentiment.index.is_unique or
                not sentiment.dropna().between(-1, 1).all()):
            raise ValueError("Expected one eligible sentiment score per date in [-1, 1].")
        x["sentiment"] = sentiment.reindex(x.index)
    a = x.to_numpy(dtype=float)
    price = close.loc[x.index].to_numpy()
    labels = np.sign(price[horizon:] - price[:-horizon]).astype(int)
    pos = x.index.get_indexer(dates)
    if not len(pos) or (pos < 0).any() or (np.diff(pos) <= 0).any():
        raise ValueError("Choose distinct, ordered forecast dates within the price history.")
    month = x.index.to_period("M")
    if sentiment is not None:
        eligible = sentiment_mask(x.index, dates, horizon, sentiment)
        if eligible.any():
            models = (*models, SENTIMENT)
    predictions = {name: np.zeros((len(pos), 3)) for name in models}
    seconds = dict.fromkeys(models, 0.)
    for period in month[pos].unique():
        # Locate the true first session even if the requested dates start mid-month.
        rows = np.flatnonzero(month[pos] == period)
        end = month.searchsorted(period) - horizon
        if end < 60:
            raise ValueError("Insufficient history before this month's first forecast.")
        start = max(0, end - WINDOW)
        y = labels[start:end]
        up = (y > 0).astype(int)
        flat_share = ((y == 0).sum() + .5) / ((y <= 0).sum() + 1)
        # Include the h intervening price rows for the LSTM, without their targets.
        train, test = _standardize(a[start:end], a[end:pos[rows[-1]]+1])
        for name in models:
            width = {SENTIMENT: len(INPUTS)+3, "Price control": len(INPUTS)}.get(name, len(INPUTS)+2)
            t = perf_counter()
            def fit(label, size):
                xt, xv = train[:, :size], test[:, :size]
                if cache:
                    return _cached_fold(label, size, xt.tobytes(), up.astype(np.int64).tobytes(), xv.tobytes())
                return _binary(label, xt, up, xv)
            if name == SENTIMENT and not eligible[rows].all():
                # Missing or unsupported sentiment uses the paired control.
                p = fit("EMA", len(INPUTS)+2)[pos[rows]-end].copy()
                ready = eligible[rows]
                if ready.any():
                    p[ready] = fit(name, width)[pos[rows[ready]]-end]
            else:
                p = fit(name, width)[pos[rows]-end]
            seconds[name] += perf_counter() - t
            # Some estimators emit float32. Split the remainder in float64 so
            # each row sums to one even for nearly certain forecasts.
            p = p.astype(float).clip(.001, .999)
            predictions[name][rows] = np.column_stack(((1-p)*(1-flat_share), (1-p)*flat_share, p))
    return predictions, seconds
