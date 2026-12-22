"""One automatic strategy shared by live estimates, historical reports and paper fills."""
from dataclasses import replace
from threading import Lock

import numpy as np
import pandas as pd

from forecast import HORIZONS, MEMORY, _validated_close
from lab_models import LIGHT, BOOSTERS, fit_candidates
from model_lab import EVALUATION, prepare_panel, minimum_rows
from selector import reliability, select_forecasts


AUTO = "Auto select"
CLASSIC = "Astra"
CHALLENGERS = tuple(name for name in LIGHT + BOOSTERS if name != "Price control")
_lock = Lock()


def _aligned_prices(bars, horizon, base):
    """Validate the chronology before deriving an exclusive cutoff from outcome dates."""
    if (isinstance(horizon, bool) or not isinstance(horizon, (int, np.integer))
            or horizon not in HORIZONS):
        raise ValueError("Choose a horizon of 1, 3 or 7 sessions.")
    h = int(horizon)
    past = base.predictions
    n = len(past)
    if n < minimum_rows(h):
        raise ValueError("Auto select needs more history. Try a market with at least 800 sessions.")
    close = _validated_close(bars)
    if (base.latest.name != close.index[-1]
            or not past.index.equals(close.index[-n-h:-h])
            or not pd.DatetimeIndex(past.outcome_date).equals(close.index[-n:])):
        raise ValueError("Forecasts and outcomes must follow the same sessions and horizon as prices.")
    prices = close.to_numpy()
    moves = prices[-n:] / prices[-n-h:-h] - 1
    if (not np.isfinite(moves).all() or not np.array_equal(np.sign(moves), past.actual)
            or not np.allclose(moves, past.forward_return, rtol=1e-10, atol=1e-12)):
        raise ValueError("Forecast outcomes do not match the supplied prices.")
    return close.to_frame("close")


def select_from_candidates(bars, horizon, kind, base, candidates, *, stale=False):
    """Replay previously fitted, dated candidate probabilities on the original price series."""
    bars = _aligned_prices(bars, horizon, base)
    if {"Astra", "Repeat", "Drift"}.intersection(candidates):
        raise ValueError("Challengers cannot replace Astra or the benchmarks.")
    return _select(bars, horizon, kind, base, candidates, stale)


def _select(bars, horizon, kind, base, candidates, stale):
    history, _, pool, truth, stop, states, _, blocked = prepare_panel(bars, horizon, base, candidates)
    blocked = blocked.copy()
    blocked[-1] |= bool(stale)
    path = select_forecasts(pool, truth, stop, states, horizon, kind, blocked)
    path.index = history.index
    # Preserve the original benchmark probability vectors. Do not copy Astra's
    # internal probabilities or weights into a different model's diagnostics.
    path["regime"] = history.regime.to_numpy()
    for column in history:
        if column.startswith(("repeat_", "drift_")):
            path[column] = history[column].to_numpy(dtype=float)
    if stale:
        path.loc[path.index[-1], ["call", "reason"]] = ["Abstain", "Feed delay · wait for an updated price"]
    latest = path.iloc[-1].copy()
    scores = path.iloc[-EVALUATION-1:-1].copy()
    scores[["actual", "outcome_date", "forward_return"]] = base.predictions.loc[
        scores.index, ["actual", "outcome_date", "forward_return"]]
    weights = pd.Series({name: float(latest["weight_"+name]) for name in pool})
    return replace(base, probability=float(latest.probability),
                   flat_probability=float(latest.flat_probability),
                   down_probability=float(latest.down_probability),
                   call=latest.call, reason=latest.reason, latest=latest,
                   predictions=scores, weights=weights)


def automatic_forecast(bars, horizon, kind, base, *, stale=False):
    bars = _aligned_prices(bars, horizon, base)
    dates = base.predictions.index.append(bars.index[-1:])
    with _lock:
        # Requiring the full pool keeps a failed fit from changing the chosen
        # strategy silently. A failed run may never supply an entry signal.
        candidates, _ = fit_candidates(bars, horizon, dates, CHALLENGERS)
    if set(candidates) != set(CHALLENGERS):
        raise RuntimeError("Automatic selection requires the full model set.")
    return _select(bars, horizon, kind, base, candidates, stale)


def classic_confidence(base, horizon):
    """Estimate reliability on comparable resolved classes, including abstentions."""
    past = base.predictions
    row = base.latest
    direction = np.argmax([base.down_probability, base.flat_probability, base.probability])-1
    sample = past[past.outcome_date < row.name].tail(MEMORY)
    strong = max(base.probability, base.flat_probability, base.down_probability) >= .55
    bands = sample[["probability", "flat_probability", "down_probability"]].max(axis=1) >= .55
    same = sample[(sample.forecast_class == direction) & (sample.regime == row.regime) & (bands == strong)]
    n = len(same)
    confidence = reliability(int((same.actual == direction).sum()), n, horizon)
    return confidence, n
