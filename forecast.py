"""Causal daily forecast shared by the dashboard, replay and private simulator."""

from dataclasses import dataclass

import numpy as np
import pandas as pd
from scipy.special import expit, ndtr, softmax

from outlook import MIN_RELIABILITY, add_outlook

MIN_BARS = 250
HORIZONS = (1, 3, 7)
WINDOWS = (180, 365, 720)
WARMUP = 21
MEMORY = 90
# Both the original directional logit and the context models enter the pool.
EXPERTS = ("Price logit", "180 sessions", "365 sessions", "720 sessions", "Repeat", "Drift")
CLASSES = ("Lower", "Flat", "Higher")
# At each origin only labels ending strictly before that origin are used.
EMBARGO = 1


@dataclass(frozen=True)
class Forecast:
    probability: float
    flat_probability: float
    down_probability: float
    call: str
    reason: str
    predictions: pd.DataFrame
    latest: pd.Series
    weights: pd.Series
    train_count: int
    context_used: tuple[str, ...]


def _validated_close(bars: pd.DataFrame) -> pd.Series:
    if not isinstance(bars, pd.DataFrame) or "close" not in bars or not bars.columns.is_unique:
        raise ValueError("Supply daily data with a single close column.")
    dates = bars.index
    if (not isinstance(dates, pd.DatetimeIndex) or dates.tz is not None or dates.hasnans
            or not dates.is_monotonic_increasing or not dates.normalize().is_unique):
        raise ValueError("Use an ascending, timezone-naive date index with one row per day.")
    if len(bars) < MIN_BARS:
        raise ValueError(f"At least {MIN_BARS} completed daily bars are required.")
    close = pd.to_numeric(bars["close"], errors="coerce")
    if close.dtype.kind in "bc":
        raise ValueError("Close prices must be real numbers.")
    prices = close.to_numpy(dtype=float, na_value=np.nan)
    if not np.isfinite(prices).all() or (prices <= 0).any():
        raise ValueError("All close prices must be finite and positive.")
    return pd.Series(prices, index=dates)


def features(close, context=None, kind="custom"):
    """Calendar and trailing features, with context indexed by its usable date."""
    r = np.log(close).diff()
    sign = np.sign(close.diff()).fillna(0)
    vol = r.rolling(14).std(ddof=0)
    # These first six columns are the original directional model's inputs.
    x = {f"return_{d}": np.log(close).diff(d) for d in (1, 3, 7, WARMUP)}
    x.update(volatility=vol, up_share=(r > 0).rolling(14).mean())
    for k in (1, 2, 3, 5):
        x[f"lag_{k}"] = r.shift(k)
    x["last_sign"] = sign
    x["streak"] = (sign.groupby(sign.ne(sign.shift()).cumsum()).cumcount()+1).clip(upper=21)*sign
    x["persistence"] = sign.rolling(20).corr(sign.shift()).clip(-1, 1)
    x["trend"] = (x["return_7"] / (vol*np.sqrt(7)+1e-10)).clip(-5, 5)
    x["reversion"] = ((np.log(close)-np.log(close).rolling(20).mean())/(vol+1e-10)).clip(-6, 6)
    ratio = vol / (r.rolling(60, min_periods=20).std(ddof=0)+1e-10)
    x["vol_ratio"] = ratio
    x["trend_follow"] = sign*x["persistence"]
    x["vol_direction"] = sign*ratio
    dow = close.index.dayofweek
    x["weekday_sin"] = np.sin(2*np.pi*dow/7)
    x["weekday_cos"] = np.cos(2*np.pi*dow/7)
    x["friday"] = (dow == 4).astype(float)
    x["weekend"] = (dow >= 5).astype(float)
    x["after_gap"] = (close.index.to_series().diff().dt.days > 1).astype(float)
    if context is not None and not context.empty:
        # No backfill. Feed adapters apply release lags and freshness limits.
        aligned = context.reindex(close.index)
        for name, values in aligned.items():
            x[name] = values
        if "dollar_return" in aligned:
            dollar = aligned.dollar_return
            corr = r.rolling(30, min_periods=15).corr(dollar).clip(-1, 1)
            x["dollar_correlation"] = corr
            x["dollar_lead"] = dollar.shift(1)
            x["dollar_transmission"] = dollar*corr
        if "implied_vol" in aligned:
            x["fear_direction"] = sign*aligned.implied_vol
    return pd.DataFrame(x, index=close.index).replace([np.inf, -np.inf], np.nan).iloc[WARMUP:]


def _ridge_logit(x, labels, origins, cutoff, window, penalty):
    """Parallel Newton fits, with independent centering, scaling and labels at each origin.

    Direction is conditional on a non-flat outcome. A separate smoothed flat
    frequency gives the third class. Work in small chunks to bound cloud RAM.
    """
    d = x.shape[1]
    out = np.empty((len(origins), 3))
    reg = np.eye(d+1)*penalty
    reg[-1, -1] = 1e-6
    for start in range(0, len(origins), 32):
        section = slice(start, start+32)
        end = cutoff[section]
        index = end[:, None] - np.arange(min(window, int(end.max())), 0, -1)
        valid = index >= 0
        values = x[index.clip(min=0)]
        y = labels[index.clip(min=0)]
        mask = valid & (y != 0)
        present = np.isfinite(values) & mask[:, :, None]
        count = present.sum(1).clip(min=1)
        mean = np.where(present, values, 0.).sum(1)/count
        centered = np.where(present, values-mean[:, None], 0.)
        scale = np.sqrt((centered**2).sum(1)/count)
        scale = np.where(scale > 1e-10, scale, 1.)
        z = np.ones((*index.shape, d+1))
        z[:, :, :-1] = (centered/scale[:, None]).clip(-6, 6)
        latest = np.nan_to_num((x[origins[section]]-mean)/scale, nan=0.).clip(-6, 6)
        # A missing feature, including one with no historical variance, contributes zero.
        n = mask.sum(1)
        up = (mask & (y > 0)).sum(1)
        beta = np.zeros((len(n), d+1))
        beta[:, -1] = np.log((up+.5)/(n-up+.5))
        Xt = z.transpose(0, 2, 1)
        for _ in range(6):
            pred = expit((z@beta[..., None])[..., 0])
            grad = (Xt@(((y > 0)-pred)*mask)[..., None])[..., 0] - beta@reg
            fisher = Xt@(z*(pred*(1-pred)*mask)[..., None]) + reg
            change = np.linalg.solve(fisher, grad[..., None])[..., 0]
            beta += change.clip(-2, 2)
        direction = expit((latest*beta[:, :-1]).sum(1)+beta[:, -1])
        direction = np.where((up==0)|(up==n), (up+.5)/(n+1), direction)
        flat = (valid.sum(1)-n+.5)/(valid.sum(1)+1.5)
        out[section] = np.column_stack([(1-flat)*(1-direction), flat, (1-flat)*direction])
    return out


def _sum_before(arr, end, window):
    """Sum a bounded history, excluding the first unresolved or embargoed row."""
    pref = np.concatenate([np.zeros_like(arr[:1]), np.cumsum(arr, axis=0)])
    return pref[end] - pref[np.maximum(0, end-window)]


def _regime_totals(values, groups, end, window):
    out = np.zeros_like(values, dtype=float)
    for group in np.unique(groups):
        match = groups == group
        out[match] = _sum_before(values*match[:, None], end, window)[match]
    return out


def _losses(probs, labels):
    return -np.log(np.take_along_axis(probs, (labels+1)[:, None, None], axis=2)[:, :, 0].clip(1e-9))


def reliability(hits, support, horizon):
    """Neutral Beta(5,5) prior, discounting overlapping multi-session outcomes."""
    return (hits + 5 * horizon) / (support + 10 * horizon)


def reliability_text(score, count):
    if count < MIN_RELIABILITY:
        return "Insufficient history"
    return f"{score:.1%}"


def _classic_reliability(probs, regime, labels, horizon):
    """Count prior hits in the matching class, volatility and probability band."""
    direction = probs.argmax(1)
    group = 6 * regime + 2 * direction + (probs.max(1) >= .55)
    end = np.maximum(0, np.arange(len(labels)) - horizon - EMBARGO + 1)
    stats = np.column_stack([np.ones(len(labels)), direction - 1 == labels])
    counts, hits = _regime_totals(stats, group, end, MEMORY).astype(int).T
    return reliability(hits, counts, horizon), counts


def _baselines(close, x, labels, origins, cutoff, h):
    # The hard Repeat call is sign(r_t). Probability scores use a smoothed,
    # empirical three-way distribution conditional on that sign.
    truth = np.eye(3)[labels+1]
    counts = _sum_before(truth, cutoff, WINDOWS[-1])
    prior = (counts+.5)/(counts.sum(1, keepdims=True)+1.5)
    sign = x.last_sign.to_numpy().astype(int)
    conditional = _regime_totals(truth, sign, np.maximum(0, np.arange(len(x))-h-EMBARGO+1),
                                 WINDOWS[-1])[origins]
    repeat = (conditional+20*prior)/(conditional.sum(1, keepdims=True)+20)
    r = np.log(close).diff()
    vol = r.rolling(21).std(ddof=0)
    drift = r.rolling(60, min_periods=21).mean()
    # Shrink recent mean drift, measured in units of current volatility.
    chance = ndtr((.5*np.sqrt(h)*drift/(vol+1e-10)).reindex(x.index).to_numpy()[origins].clip(-3, 3))
    rem = 1-prior[:, 1]
    return prior, repeat, np.column_stack([rem*(1-chance), prior[:, 1], rem*chance])


def _ensemble(experts, prior, truth, h, regime, kind):
    """Prequential log-loss weighting, Bayesian calibration and regime screening."""
    stop = np.maximum(0, np.arange(len(truth))-h-EMBARGO+1)
    loss = _losses(experts, truth)
    # Exponentiated log scores are the solution to entropic loss minimization.
    weights = softmax(-.5*_sum_before(loss, stop, MEMORY)/h, axis=1)
    raw = (experts*weights[:, :, None]).sum(1)
    # Five conviction bins. Update a Dirichlet prior with only earlier,
    # resolved out-of-sample class counts. Downweight overlapping outcomes.
    side = raw[:, 2]-raw[:, 0]
    bins = np.digitize(side, [-.30, -.10, .10, .30])
    evidence = _regime_totals(np.eye(3)[truth+1], bins, stop, MEMORY)/h
    posterior = 40*raw + 12*prior + evidence
    calibrated = posterior/posterior.sum(1, keepdims=True)
    scores = _losses(np.stack([calibrated, experts[:, -2], experts[:, -1]], axis=1), truth)
    comparison = _regime_totals(np.column_stack([np.ones(len(truth)), scores]), regime, stop, MEMORY)
    n = comparison[:, 0]
    advantage = (comparison[:, 2:]-comparison[:, 1:2])/np.maximum(n[:, None], 1)
    # A reference series can be persistent without the model adding anything.
    margin = .005 if kind in ("forex", "metal") else .0
    edge = advantage.min(axis=1)
    return weights, raw, calibrated, n, edge, margin

def run_forecast(bars: pd.DataFrame, horizon: int = 1, context=None, kind="custom") -> Forecast:
    """Score a rolling daily forecast using the same procedure at every origin."""
    if (isinstance(horizon, bool) or not isinstance(horizon, (int, np.integer))
            or horizon not in HORIZONS):
        raise ValueError("Choose a horizon of 1, 3 or 7 sessions.")
    close = _validated_close(bars)
    h = int(horizon)
    x = features(close, context, kind)
    with np.errstate(over="ignore"):
        moves = (close.shift(-h)/close-1).iloc[WARMUP:].to_numpy()
    if not np.isfinite(moves[:-h]).all():
        raise ValueError("The range of closing prices is too large to score.")
    # Placeholders on unknown rows can never enter a fit, weight or gate.
    labels = np.sign(np.nan_to_num(moves, nan=0.)).astype(int)
    ntest = min(365, (len(x)-h)//2)
    first = len(x)-h-ntest
    origins = np.arange(max(35, first-3*(MEMORY+h)), len(x))
    cut = origins-h-EMBARGO+1
    prior, repeat, drift = _baselines(close, x, labels, origins, cut, h)
    values = x.to_numpy(dtype=float)
    models = [_ridge_logit(values[:, :6], labels, origins, cut, 720, 20.)]
    for window in WINDOWS:
        models.append(_ridge_logit(values, labels, origins, cut, window, 60.))
    experts = np.stack([*models, repeat, drift], axis=1)
    regime = (x.vol_ratio.to_numpy()[origins] > 1.).astype(int)
    weights, raw, probs, sample, edge, margin = _ensemble(
        experts, prior, labels[origins], h, regime, kind
    )
    streak = x.last_sign.eq(0).rolling(3).sum().to_numpy()[origins]
    reason = np.select(
        [streak >= 3, sample < 18, probs[:, [0, 2]].max(axis=1) < .55, edge <= margin],
        ["Three unchanged prices", "Too few resolved forecasts in this volatility regime",
         "Neither direction reached 55%", "Insufficient advantage over Repeat and drift"],
        default="Confidence and regime checks passed",
    )
    calls = np.where(reason == "Confidence and regime checks passed",
                     np.where(probs[:, 2] > probs[:, 0], "Higher", "Lower"), "Abstain")
    dates = x.index[origins]
    confidence, support = _classic_reliability(probs, regime, labels[origins], h)
    out = pd.DataFrame({
        "probability": probs[:, 2], "flat_probability": probs[:, 1], "down_probability": probs[:, 0],
        "raw_up": raw[:, 2], "prior_up": prior[:, 2],
        "repeat_probability": repeat[:, 2], "repeat_flat": repeat[:, 1], "repeat_down": repeat[:, 0],
        "drift_probability": drift[:, 2], "drift_flat": drift[:, 1], "drift_down": drift[:, 0],
        "call": calls, "reason": reason, "regime": np.where(regime, "High", "Normal"),
        "regime_n": sample.astype(int), "log_loss_edge": edge,
        "confidence": confidence, "confidence_n": support,
    }, index=dates)
    for i, name in enumerate(EXPERTS):
        out["weight_"+name] = weights[:, i]
        out["loss_"+name] = _losses(experts[:, i:i+1], labels[origins])[:, 0]
    out = add_outlook(close, h, out.loc[x.index[first]:])
    scores = out.loc[:x.index[-h-1]].copy()
    scores["forecast_class"] = np.argmax(probs[origins>=first][:-h], axis=1)-1
    scores["actual"] = labels[first:-h]
    scores["forward_return"] = moves[first:-h]
    scores["outcome_date"] = x.index[first+h:]
    latest = out.iloc[-1].drop(labels=["loss_"+name for name in EXPERTS])
    used = tuple(context.columns[context.reindex([close.index[-1]]).notna().iloc[0]]) if (
        context is not None and not context.empty) else ()
    return Forecast(float(probs[-1, 2]), float(probs[-1, 1]), float(probs[-1, 0]),
                    latest.call, latest.reason, scores, latest, pd.Series(weights[-1], index=EXPERTS),
                    int(min(WINDOWS[-1], cut[-1])), used)
