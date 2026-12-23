"""Walk-forward stacking of already out-of-sample probability vectors."""

import numpy as np
import pandas as pd
from scipy.optimize import minimize


STACKED = "Constrained stack"
CAP = .50
TRAIN = 60


def fit_weights(likelihood):
    """Minimize joint log loss on the capped simplex, using resolved rows only."""
    n, m = likelihood.shape
    start = np.full(m, 1./m)
    if n < TRAIN:
        return start
    # A common floor keeps the objective finite on rare unseen classes.
    a = np.maximum(likelihood, 1e-12)

    def objective(w):
        mixture = (a @ w).clip(min=1e-15)
        return -np.log(mixture).mean(), -(a / mixture[:, None]).mean(axis=0)

    result = minimize(objective, start, jac=True, method="SLSQP",
                      bounds=[(0., CAP)]*m, options={"ftol": 1e-10, "maxiter": 150},
                      constraints={"type": "eq", "fun": lambda w: w.sum()-1.,
                                   "jac": lambda w: np.ones_like(w)})
    if (not result.success or not np.isfinite(result.x).all()
            or abs(result.x.sum()-1.) > 1e-7 or result.x.max() > CAP+1e-7
            or result.fun > objective(start)[0]+1e-8):
        raise ValueError("The constrained stack could not fit stable weights.")
    w = result.x.clip(0., CAP)
    return w / w.sum()


def stack_forecasts(members, truth, dates, outcomes):
    """At origin t use only forecasts whose outcome date is strictly before t."""
    dates, outcomes = pd.DatetimeIndex(dates), pd.DatetimeIndex(outcomes)
    if (len(members) < 2 or len(outcomes)+1 != len(dates) or len(truth) != len(dates)
            or not dates.is_monotonic_increasing or not dates.is_unique
            or not outcomes.is_monotonic_increasing or not outcomes.is_unique
            or not (dates[:-1] < outcomes).all() or not np.isin(truth[:-1], [-1,0,1]).all()):
        raise ValueError("Check the chronological forecast panel.")
    tensor = np.stack(list(members.values()), axis=1)
    if (tensor.shape != (len(dates), len(members), 3) or not np.isfinite(tensor).all()
            or (tensor < 0).any() or not np.allclose(tensor.sum(2), 1., rtol=0, atol=1e-8)):
        raise ValueError("Each member needs aligned, finite three-class probabilities.")
    hit_probs = tensor[np.arange(len(outcomes)), :, np.asarray(truth[:-1], int)+1]
    stops = outcomes.searchsorted(dates, side="left")
    weights = np.vstack([fit_weights(hit_probs[max(0, end-TRAIN):end]) for end in stops])
    return np.einsum("tm,tmc->tc", weights, tensor), pd.DataFrame(weights, index=dates,
                                                                 columns=list(members))
