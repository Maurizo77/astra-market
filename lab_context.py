"""Paired contextual features for the research lab's EMA and forest controls.

Inputs are completed public bars and optional data indexed by first eligibility.
The context adapter has already applied publication lags and freshness limits.
"""
from collections import OrderedDict
from hashlib import blake2b
import os
from threading import Lock

import numpy as np
import pandas as pd

from forecast import HORIZONS, WARMUP, _validated_close, features
from lab_models import INPUTS, WINDOW, _binary, _standardize, trend_features


CONTEXT_EMA = "EMA + context"
CONTEXT_FOREST = "Forest + context"
CONTEXT_MODELS = (CONTEXT_EMA, CONTEXT_FOREST)
_MACRO = ("dollar_return", "yield_10y", "yield_curve", "implied_vol", "btc_basis")
_MATRICES = OrderedDict()
_FOLDS = OrderedDict()
_LOCK = Lock()


def _key(*arrays):
    """Match the numerical inputs, including revisions at unchanged timestamps."""
    digest = blake2b(digest_size=24)
    for a in arrays:
        digest.update(repr((a.shape, a.dtype.str)).encode())
        digest.update(np.ascontiguousarray(a).tobytes())
    return digest.digest()


def _cached(store, key, limit, build):
    # Cache read-only numerical arrays in process. Never persist input tables,
    # model objects, user sessions, credentials or private journal entries.
    if key is None:
        return build()
    with _LOCK:
        if key in store:
            store.move_to_end(key)
            return store[key]
    result = build()
    result.setflags(write=False)
    with _LOCK:
        store[key] = result
        store.move_to_end(key)
        if len(store) > limit:
            store.popitem(last=False)
    return result


def _inputs(bars, context):
    close = _validated_close(bars)
    frame = close.to_frame("close")
    frame["volume"] = (pd.to_numeric(bars.volume, errors="coerce") if "volume" in bars
                       else np.nan)
    if context is not None and not isinstance(context, pd.DataFrame):
        raise ValueError("Supply a table of eligible context values.")
    if context is not None and not context.empty:
        index = context.index
        if (not isinstance(index, pd.DatetimeIndex) or index.tz is not None or index.hasnans
                or not index.is_unique or not index.equals(index.normalize())
                or not context.columns.is_unique):
            raise ValueError("Use one row per eligible UTC day for context.")
        frame = frame.join(context.reindex(columns=_MACRO), how="left")
    # Fixed width keeps the forest's feature sampling identical if a previously
    # unavailable series first appears in a future month.
    return frame.reindex(columns=["close", "volume", *_MACRO]).astype(float).replace(
        [np.inf, -np.inf], np.nan)


def _matrix(frame):
    close = frame.close
    x = features(close).loc[:, INPUTS].copy()
    trend = trend_features(close)
    x[["ema_gap", "ema_distance"]] = trend[["ema_gap", "ema_distance"]]
    r = np.log(close).diff()
    x["realized_5"] = np.sqrt(r.pow(2).rolling(5).mean())
    x["realized_21"] = np.sqrt(r.pow(2).rolling(21).mean())
    x["drawdown"] = close / close.rolling(21).max() - 1
    x["trend_by_vol"] = x.ema_gap * x.vol_ratio
    turnover = (frame.volume.where(frame.volume > 0) * close).shift()
    log_turnover = np.log(turnover)
    x["volume_surprise"] = log_turnover - log_turnover.rolling(21, min_periods=10).mean()
    x["illiquidity"] = np.log1p(1e6 * r.abs().shift() / turnover)
    x[list(_MACRO)] = frame[list(_MACRO)]
    # The adapter may carry a dollar observation over a weekend. Average
    # available signals, without counting repeated quotes as compounded gains.
    dollar = frame.dollar_return
    x["dollar_strength_5"] = dollar.rolling(5, min_periods=3).mean().where(dollar.notna())
    x["yield_change_5"] = frame.yield_10y.diff(5)
    return x.replace([np.inf, -np.inf], np.nan).to_numpy(dtype=float)


def _fit_fold(train, test, labels):
    """Use exactly the original EMA and Random Forest regularization and flat split."""
    train, test = _standardize(train, test)
    up = (labels > 0).astype(int)
    flat_share = ((labels == 0).sum() + .5) / ((labels <= 0).sum() + 1)
    result = []
    for name in ("EMA", "Random Forest"):
        p = _binary(name, train, up, test).astype(float).clip(.001, .999)
        result.append(np.column_stack(((1-p)*(1-flat_share), (1-p)*flat_share, p)))
    return np.stack(result)


def context_candidates(bars, horizon, dates, context=None, *, cache=True):
    """Predict lower, flat and higher on requested dates. Public lab inputs only.

    Pass cache=False for any private experiment. Each forecast month has its
    own content key. Appending data reuses still-identical completed folds.
    No fitting or preprocessing uses a label ending in the forecast month.
    """
    if (isinstance(horizon, bool) or not isinstance(horizon, (int, np.integer))
            or horizon not in HORIZONS):
        raise ValueError("Choose 1, 3 or 7 sessions.")
    frame = _inputs(bars, context)
    origins = frame.index[WARMUP:]
    positions = origins.get_indexer(dates)
    if not len(positions) or (positions < 0).any() or (np.diff(positions) <= 0).any():
        raise ValueError("Choose distinct, ordered dates within the price history.")
    cache = (cache and len(frame) <= 5000 and
             not (os.getenv("ASTRA_LOCAL_PAPER") == "1" and os.getenv("ASTRA_VIX_CSV")))
    key = _key(frame.index.asi8, frame.to_numpy(dtype=float)) if cache else None
    matrix = _cached(_MATRICES, key, 8, lambda: _matrix(frame))
    prices = frame.close.iloc[WARMUP:].to_numpy()
    months = origins.to_period("M")
    predictions = {name: np.empty((len(positions), 3)) for name in CONTEXT_MODELS}
    for month in months[positions].unique():
        rows = np.flatnonzero(months[positions] == month)
        # end is exclusive. The last label ends on the month’s preceding close.
        end = months.searchsorted(month) - horizon
        if end < 60:
            raise ValueError("At least 60 resolved examples are required before each month.")
        start = max(0, end - WINDOW)
        labels = np.sign(prices[start+horizon:end+horizon] - prices[start:end]).astype(int)
        train, test = matrix[start:end], matrix[positions[rows]]
        fold_key = _key(train, test, labels) if cache else None
        fold = _cached(_FOLDS, fold_key, 128, lambda: _fit_fold(train, test, labels))
        for name, values in zip(CONTEXT_MODELS, fold, strict=True):
            predictions[name][rows] = values
    return predictions
