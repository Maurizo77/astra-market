"""A causal model selector for the daily research and paper comparison.

Each row uses only forecasts with outcome dates strictly before its own origin.
An excluded model is still scored on later outcomes, so it can return. These
thresholds are research settings. The selector never places orders.
"""

import numpy as np
import pandas as pd

from forecast import HORIZONS, MEMORY, _losses
from model_lab import LOOKBACK


MIN_MATCH = 12
DROP_MARGIN = .02
MIN_RELIABILITY = 10


def reliability(hits, support, horizon):
    """Neutral Beta(5,5) prior, discounting overlapping multi-session outcomes."""
    return (hits + 5 * horizon) / (support + 10 * horizon)


def _history(stop, width):
    """Indices newest first. Mask negatives before using any observation."""
    indices = stop[:, None] - 1 - np.arange(width)
    return indices.clip(min=0), indices >= 0


def _mean_loss(history, use):
    return (history * use[:, :, None]).sum(1) / use.sum(1).clip(min=1)[:, None]


def _rank(losses, states, vol, stop, horizon, benchmarks, fallback):
    indices, valid = _history(stop, LOOKBACK)
    exact = valid & (states[indices] == states[:, None])
    similar = valid & (vol[indices] == vol[:, None])
    enough_exact = exact.sum(1) >= MIN_MATCH
    enough_similar = similar.sum(1) >= MIN_MATCH
    use = np.where(enough_exact[:, None], exact,
                   np.where(enough_similar[:, None], similar, valid))
    ready = stop >= LOOKBACK
    scope = np.select([~ready, enough_exact, enough_similar],
                      ["Warm-up", "Trend and volatility", "Volatility only"],
                      default="All conditions")
    use = np.where(ready[:, None], use, valid)
    recent = losses[indices]
    scores = _mean_loss(recent, use)

    # Leave h-1 origins between the two windows so no price move can
    # contribute to both decisions. Compare within the same selected scope.
    width = (LOOKBACK - horizon + 1) // 2
    age = np.arange(LOOKBACK)
    excluded = np.ones_like(scores, dtype=bool)
    for part in (age < width, age >= LOOKBACK - width):
        sample = use & part
        error = _mean_loss(recent, sample)
        reference = error[:, benchmarks].min(1)
        excluded &= (ready & (sample.sum(1) >= MIN_MATCH // 2))[:, None]
        excluded &= error > reference[:, None] + DROP_MARGIN
    # At least one of the two benchmarks survives. Ties follow input order.
    choice = np.where(excluded, np.inf, scores).argmin(1)
    choice[~ready] = fallback
    return scores, excluded, choice, scope, use.sum(1)


def select_forecasts(probs, truth, stop, states, horizon, kind, blocked):
    """Select a probability vector, then score the selector's prior decisions.

    Inputs follow model_lab._mix. Each array in probs is ordered lower, flat,
    higher. stop[i] is the first ineligible row, supplied from the dated
    outcomes. The final row can skip intervening unresolved origins.
    """
    if (isinstance(horizon, bool) or not isinstance(horizon, (int, np.integer))
            or horizon not in HORIZONS or not {"Astra", "Repeat", "Drift"} <= probs.keys()
            or not all(isinstance(model, str) and model for model in probs)):
        raise ValueError("Supply Astra, Repeat and Drift for a 1, 3 or 7 session horizon.")
    if kind not in ("custom", "crypto", "forex", "metal"):
        raise ValueError("Choose a supported market type.")
    truth, stop, states, blocked = map(np.asarray, (truth, stop, states, blocked))
    n = truth.size
    if (not n or any(x.shape != (n,) for x in (truth, stop, states, blocked))
            or not all(isinstance(s, str) and s for s in states)
            or not np.isin(blocked, [False, True]).all()
            or not np.isin(truth, [-1, 0, 1]).all() or stop.dtype.kind not in "iu"
            or (stop < 0).any() or (stop[1:] < stop[:-1]).any() or (stop > np.arange(n)).any()):
        raise ValueError("Align outcomes, exclusive cutoffs, market states and price flags.")
    names = list(probs)
    stack = np.stack(list(probs.values()), axis=1).astype(float)
    if (stack.shape != (n, len(names), 3) or not np.isfinite(stack).all()
            or (stack < 0).any() or (stack > 1).any()
            or not np.allclose(stack.sum(2), 1, atol=1e-8, rtol=0)):
        raise ValueError("Each model needs aligned, three-class probabilities summing to one.")
    truth = truth.astype(int)
    stop = stop.astype(int)
    vol = np.array([s.rsplit("-", 1)[-1] for s in states])
    benchmarks = [names.index("Repeat"), names.index("Drift")]
    loss = _losses(stack, truth)
    scores, excluded, choice, scope, count = _rank(
        loss, states, vol, stop, horizon, benchmarks, names.index("Astra"))
    pos = np.arange(n)
    selected = stack[pos, choice]
    predicted = selected.argmax(1) - 1
    strong = selected.max(1) >= .55
    agree = (stack.argmax(2) - 1 == predicted[:, None]) & ~excluded
    agreement = agree.sum(1) / (~excluded).sum(1)

    # Evaluate what the selector actually chose on each earlier forecast,
    # never today's winning model applied retrospectively to earlier rows.
    indices, valid = _history(stop, MEMORY)
    comparable = valid & (stop[indices] >= LOOKBACK) & (vol[indices] == vol[:, None])
    regime_n = comparable.sum(1)
    errors = _mean_loss(np.column_stack([loss[pos, choice], loss[:, benchmarks]])[indices],
                        comparable)
    edge = errors[:, 1:].min(1) - errors[:, 0]
    similar = (comparable & (predicted[indices] == predicted[:, None])
               & (strong[indices] == strong[:, None]))
    support = similar.sum(1)
    hits = (similar & (predicted == truth)[indices]).sum(1)
    confidence = reliability(hits, support, horizon)
    margin = .005 if kind in ("forex", "metal") else 0.
    reason = np.select(
        [blocked.astype(bool), stop < LOOKBACK, regime_n < 18, predicted == 0, ~strong,
         agreement <= .5, support < MIN_RELIABILITY, confidence < .55, edge <= margin],
        ["Price data blocked or unchanged", "Fewer than 60 resolved forecasts",
         "Too few earlier selections in this volatility regime", "Flat is most likely",
         "Direction below 55%", "No majority among active models",
         "Too few comparable forecasts to assess reliability", "Historical reliability below 55%",
         "Insufficient advantage over Repeat and Drift"],
        default="Selection and confidence checks passed",
    )
    calls = np.where(reason == "Selection and confidence checks passed",
                     np.where(predicted > 0, "Higher", "Lower"), "Abstain")
    result = {
        "down_probability": selected[:, 0], "flat_probability": selected[:, 1],
        "probability": selected[:, 2], "forecast_class": predicted, "call": calls, "reason": reason,
        "selected_model": np.array(names)[choice],
        "excluded_models": [", ".join(np.array(names)[row]) for row in excluded],
        "state": states, "selection_scope": scope, "selection_n": count,
        "confidence": confidence, "confidence_n": support, "confidence_hits": hits,
        "agreement": agreement, "regime_n": regime_n, "log_loss_edge": edge,
    }
    for i, name in enumerate(names):
        result["score_" + name] = scores[:, i]
        result["weight_" + name] = (choice == i).astype(float)
    return pd.DataFrame(result)
