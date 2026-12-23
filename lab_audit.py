"""Diagnostics attached after model fitting. No outcome in this file feeds a forecast."""
import numpy as np
import pandas as pd

from forecast import features
from lab_models import SENTIMENT
from paper_engine import Rules


def net_labels(bars, dates, horizon):
    """Label whether a long, short or neither clears both fills in _costs."""
    at = bars.index.get_indexer(dates)
    delayed = int("open" not in bars)
    exit_at = at + horizon + delayed
    ok = exit_at < len(bars)
    start = bars["close" if delayed else "open"].to_numpy()[at[ok]+1]
    ratio = bars.close.to_numpy()[exit_at[ok]] / start
    rules = Rules()
    fee, slip = rules.fee, rules.slippage
    result = np.full(len(at), np.nan)
    result[ok] = 0.
    for side in (1, -1):
        net = (side * (ratio-1) - slip - fee*(1+side*slip)
               - ratio*(slip + fee*(1-side*slip)))
        result[np.flatnonzero(ok)[net > 0]] = side
    return result


def audit_panel(bars, horizon, past, scored, context, eligible, margin):
    """Dated reasons, inputs, raw and cost outcomes, and paired forecast losses."""
    p = past[["down_probability", "flat_probability", "probability"]].to_numpy(float)
    inputs = features(bars.close, context).reindex(past.index)
    price = features(bars.close).reindex(past.index)
    out = past[["actual", "outcome_date", "call", "reason", "regime", "probability",
                "flat_probability", "down_probability", "log_loss_edge", "regime_n",
                "confidence_n", "confidence", "uncertainty_reason"]].copy()
    out["passes_55"] = p[:, [0, 2]].max(axis=1) >= .55
    flat_run = bars.close.diff().eq(0).rolling(3).sum().reindex(past.index).ge(3)
    out["before_uncertainty"] = (out.passes_55 & ~flat_run & out.regime_n.ge(18)
                                 & out.log_loss_edge.gt(margin))
    out["valid_probabilities"] = np.isfinite(p).all(1)
    out["missing_price_inputs"] = price.isna().sum(axis=1)
    out["missing_context_inputs"] = inputs.isna().sum(axis=1) - out.missing_price_inputs
    out["cost_label"] = net_labels(bars, past.index, horizon)
    if eligible is not None:
        out["sentiment_available"] = eligible
    target = out.actual.to_numpy(int)+1
    for name, f in scored.items():
        block = f[["down_probability", "flat_probability", "probability"]].to_numpy()
        loss = -np.log(block[np.arange(len(out)), target].clip(min=1e-9))
        if name == SENTIMENT and eligible is not None:
            loss[~eligible] = np.nan
        out["loss_"+name] = loss
    return out
