"""Research-only model comparisons. No model here can submit a paper order."""
from dataclasses import dataclass

import numpy as np
import pandas as pd
from scipy.special import softmax

from forecast import _losses, _regime_totals, MEMORY, HORIZONS, WARMUP
from lab_context import context_candidates
from lab_metrics import summarize
from lab_models import LIGHT, SENTIMENT, L2_LSTM, fit_candidates, sentiment_mask, trend_features
from lab_stack import STACKED, stack_forecasts
from lab_audit import audit_panel

PROBS = ["down_probability", "flat_probability", "probability"]
EVALUATION = 180
LOOKBACK = 60
HALF_LIFE = 30
REGIME = "Regime blend"
ADAPTIVE = "Adaptive blend"
EQUAL = "Equal blend"


@dataclass
class Comparison:
    metrics: list[dict]
    latest: pd.DataFrame
    weights: pd.Series
    first: pd.Timestamp
    last: pd.Timestamp
    regime_weights: pd.Series
    audit: pd.DataFrame
    weight_history: pd.DataFrame


def _mix(members, truth, stop, states, horizon):
    """Reweight from resolved probability errors, giving more weight to recent dates."""
    stack = np.stack(list(members.values()), axis=1)
    loss = _losses(stack, truth)
    age = np.arange(LOOKBACK)
    index = stop[:, None] - 1 - age
    valid = index >= 0
    index = index.clip(min=0)
    decay = valid * np.exp2(-age / HALF_LIFE)
    same = states[index] == states[:, None]
    results = {EQUAL: stack.mean(axis=1)}
    for name, importance in [(ADAPTIVE, decay), (REGIME, decay * (1. + same))]:
        # Normalize to the same effective exposure for both blends.
        importance = importance * (decay.sum(1) / importance.sum(1).clip(min=1))[:, None]
        scores = (loss[index] * importance[:, :, None]).sum(axis=1)
        weights = softmax(-.5 * scores / horizon, axis=1)
        results[name] = (stack * weights[:, :, None]).sum(axis=1)
    return results, pd.Series(weights[-1], index=list(members))


def minimum_rows(horizon):
    return EVALUATION + LOOKBACK + MEMORY + 2*horizon


def prepare_panel(bars, horizon, forecast, candidates):
    """Build identical dated inputs for selection, the model lab and replay."""
    past = forecast.predictions
    if (isinstance(horizon, bool) or not isinstance(horizon, (int, np.integer))
            or horizon not in HORIZONS):
        raise ValueError("Choose 1, 3 or 7 sessions.")
    if len(past) < minimum_rows(horizon):
        raise ValueError("The comparison needs a longer history. Try 800 or more sessions.")
    dates = past.index.append(pd.DatetimeIndex([forecast.latest.name]))
    outcomes = pd.DatetimeIndex(past.outcome_date)
    if (not bars.index.is_unique or not bars.index.is_monotonic_increasing
            or not past.index.equals(bars.index[-len(past)-horizon:-horizon])
            or not outcomes.equals(bars.index[-len(past):])
            or not np.array_equal(past.actual, np.sign(bars.close.diff(horizon).iloc[-len(past):]))):
        raise ValueError("Forecast rows must have correctly dated, resolved outcomes.")
    if set(candidates).intersection(("Astra","Repeat","Drift",EQUAL,ADAPTIVE,REGIME,STACKED)):
        raise ValueError("A candidate cannot overwrite an existing model.")
    stop = outcomes.searchsorted(dates, side="left")
    truth = np.append(past.actual.to_numpy(dtype=int), 0)
    history = pd.concat([past, forecast.latest.to_frame().T])
    if not dates.equals(history.index) or dates[-1] != bars.index[-1]:
        raise ValueError("Forecast history is misaligned.")
    probs = {"Astra": history[PROBS].to_numpy(dtype=float)}
    for name in ("Repeat", "Drift"):
        prefix = name.lower() + "_"
        probs[name] = history[[prefix+s for s in ("down","flat","probability")]].to_numpy(dtype=float)
    probs.update(candidates)
    # Sentiment and the no-EMA control are paired experiments, excluded from blending.
    pool = {name: p for name, p in probs.items() if name not in ("Price control", SENTIMENT)}
    vol = history.regime.eq("High").to_numpy(dtype=int)
    trend = trend_features(bars.close).trend_state.loc[dates]
    states = (trend + "-" + history.regime).to_numpy()
    blocked = bars.close.diff().eq(0).rolling(3).sum().loc[dates].ge(3).to_numpy()
    return history, probs, pool, truth, stop, states, vol, blocked


def compare(bars, horizon, kind, forecast, candidates, seconds=None, *, context=None, sentiment=None):
    """Score the final 180 resolved forecasts after warming up weights and decision gates."""
    past = forecast.predictions
    history, probs, pool, truth, stop, states, vol, blocked = prepare_panel(
        bars, horizon, forecast, candidates)
    dates = history.index
    # Use the regularized sequence in the stack. Retain the original as a
    # separate control instead of giving one model family two nearly equal votes.
    if L2_LSTM in pool:
        pool.pop("LSTM", None)
    stack, fitted = stack_forecasts(pool, truth, dates, past.outcome_date)
    blends, regime_weights = _mix(pool, truth, stop, states, horizon)
    probs[STACKED] = stack
    probs.update(blends)
    losses = _losses(np.stack(list(probs.values()), axis=1), truth)
    totals = _regime_totals(np.column_stack([np.ones(len(truth)), losses]), vol, stop, MEMORY)
    n = totals[:, 0]
    errors = totals[:, 1:] / np.maximum(n[:, None], 1)
    edge = errors[:, 1:3].min(axis=1)[:, None] - errors
    previous = np.sign(bars.close.diff().loc[dates].to_numpy()).astype(int)
    margin = .005 if kind in ("forex", "metal") else 0.
    scored, latest = {}, []
    for i, (model, p) in enumerate(probs.items()):
        direction = previous if model == "Repeat" else p.argmax(1)-1
        side = np.where(direction > 0, "Higher", np.where(direction < 0, "Lower", "Abstain"))
        if model == "Astra":
            calls = history.call.to_numpy()
        elif model in ("Repeat", "Drift"):
            calls = side
        else:
            allow = (~blocked & (n >= 18) & (p[:, [0, 2]].max(1) >= .55) & (edge[:, i] > margin))
            calls = np.where(allow, side, "Abstain")
        frame = past[["actual", "outcome_date"]].tail(EVALUATION).copy()
        cut = slice(-EVALUATION-1, -1)
        frame[PROBS] = p[cut]
        frame["forecast_class"], frame["call"] = direction[cut], calls[cut]
        scored[model] = frame
        latest.append({"model": model, "lower": p[-1, 0], "flat": p[-1, 1], "higher": p[-1, 2]})
    metrics = summarize(bars, horizon, kind == "crypto", scored)
    for row in metrics:
        row["fit_seconds"] = (seconds or {}).get(row["model"])
    available = None
    if sentiment is not None and SENTIMENT in scored:
        available = sentiment_mask(bars.index[WARMUP:], dates, horizon, sentiment)[cut]
    audit = audit_panel(bars, horizon, past.tail(EVALUATION), scored, context, available, margin)
    fitted = fitted.tail(EVALUATION + 1)
    return Comparison(metrics, pd.DataFrame(latest), fitted.iloc[-1], frame.index[0],
                      past.outcome_date.iloc[-1], regime_weights, audit, fitted)


def run_lab(bars, horizon, kind, forecast, models=LIGHT, sentiment=None, *, context=None):
    """The experiment never calls a market provider or changes the primary forecast."""
    if len(forecast.predictions) < minimum_rows(horizon):
        raise ValueError("The comparison needs a longer history. Try 800 or more sessions.")
    dates = forecast.predictions.index.append(bars.index[-1:])
    if "LSTM" in models and L2_LSTM not in models:
        models = (*models, L2_LSTM)
    candidates, seconds = fit_candidates(bars, horizon, dates, models, sentiment)
    candidates.update(context_candidates(bars, horizon, dates, context, cache=False))
    return compare(bars, horizon, kind, forecast, candidates, seconds, context=context,
                   sentiment=sentiment)
