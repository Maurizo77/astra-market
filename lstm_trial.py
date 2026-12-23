"""Small, CPU-only LSTM for the walk-forward experiments.

Each example ends at its own forecast origin. Hidden and cell states start at
zero for each window. Only the final hidden state predicts the binary label.
"""

import numpy as np


_STEPS = 8
_UNITS = 6
_UPDATES = 32
_BATCH = 64


def _windows(x):
    # One row per forecast, in ascending time order within each example.
    return np.lib.stride_tricks.sliding_window_view(x, _STEPS, axis=0).swapaxes(1, 2)


def _pass(x, weights, output, labels=None):
    """Forward pass and, when training, exact binary cross-entropy gradients."""
    n = len(x)
    h = np.zeros((n, _UNITS))
    cell = np.zeros_like(h)
    bias = np.ones((n, 1))
    history = []
    for step in x.transpose(1, 0, 2):
        inputs = np.concatenate((step, h, bias), axis=1)
        z = inputs @ weights
        gates = .5 + .5 * np.tanh(.5 * z[:, :-_UNITS])
        forget, write, expose = np.split(gates, 3, axis=1)
        candidate = np.tanh(z[:, -_UNITS:])
        previous = cell
        cell = forget * previous + write * candidate
        value = np.tanh(cell)
        h = expose * value
        if labels is not None:
            history.append((inputs, previous, forget, write, expose, candidate, value))

    readout = np.concatenate((h, bias), axis=1)
    probability = .5 + .5 * np.tanh(.5 * (readout @ output))
    if labels is None:
        return probability

    # Backpropagation through the eight recurrent steps and the shared gates.
    error = (probability - labels) / n
    dh = error[:, None] * output[:-1]
    dc = np.zeros_like(h)
    gradient = np.zeros_like(weights)
    for inputs, previous, forget, write, expose, candidate, value in reversed(history):
        dc += dh * expose * (1 - value**2)
        dz = np.concatenate((
            dc * previous * forget * (1 - forget),
            dc * candidate * write * (1 - write),
            dh * value * expose * (1 - expose),
            dc * write * (1 - candidate**2),
        ), axis=1)
        gradient += inputs.T @ dz
        dh = dz @ weights[-_UNITS - 1:-1].T
        dc *= forget
    return gradient, readout.T @ error


def predict_lstm(train_x, train_y, test_x, *, l2=0.):
    """Return P(up) for each test row using consecutive, train-scaled features.

    The caller must fit preprocessing using training rows only. Include the
    intervening, unlabeled observations at the beginning of test_x and discard
    their predictions if a gap is needed between training and scoring.
    """
    x, y, future = (np.asarray(a, dtype=float) for a in (train_x, train_y, test_x))
    if (x.ndim != 2 or not len(x) or not x.shape[1] or y.shape != (len(x),)
            or future.ndim != 2 or future.shape[1] != x.shape[1]
            or not np.isfinite(x).all() or not np.isfinite(future).all()
            or not np.isin(y, (0, 1)).all()):
        raise ValueError("Supply finite, aligned feature matrices and binary training labels.")
    prior = (y.sum() + .5) / (len(y) + 1)
    targets = y[_STEPS - 1:]
    if not len(future) or not len(targets) or targets.min() == targets.max():
        return np.full(len(future), prior)
    windows = _windows(x)
    rng = np.random.default_rng(137)
    width = x.shape[1] + _UNITS
    weights = rng.normal(0., width**-.5, (width + 1, 4 * _UNITS))
    weights[-1] = 0.
    weights[-1, :_UNITS] = 1.  # Positive initial forget bias retains recent history.
    output = rng.normal(0., .25, _UNITS + 1)
    output[-1] = np.log(prior / (1 - prior))

    # Fixed-budget Adam training. No test-set early stopping or state reuse.
    params = (weights, output)
    moments = [(np.zeros_like(p), np.zeros_like(p)) for p in params]
    for iteration in range(1, _UPDATES + 1):
        rows = rng.integers(len(targets), size=_BATCH)
        gradients = _pass(windows[rows], weights, output, targets[rows])
        for param, (m, v), grad in zip(params, moments, gradients, strict=True):
            # The last row is the bias. Only shrink fitted non-bias weights.
            if l2:
                grad[:-1] += l2 * param[:-1]
            m[:] = .9 * m + .1 * grad
            v[:] = .999 * v + .001 * grad**2
            rate = .02 * np.sqrt(1 - .999**iteration) / (1 - .9**iteration)
            param -= rate * m / (np.sqrt(v) + 1e-8)
    joined = np.vstack((x[-(_STEPS - 1):], future))
    return _pass(_windows(joined), weights, output)
