import unittest

import numpy as np

from lstm_trial import _pass, _STEPS, _UNITS, predict_lstm


class LSTMTrialTests(unittest.TestCase):
    def test_learns_one_step_memory_and_ignores_future(self):
        # Today's features are independent of the label. Only the previous
        # row contains the predictive sign, including at the split boundary.
        x = np.random.default_rng(12).normal(size=(900, 2))
        y = np.r_[0, x[:-1, 0] > 0]
        probabilities = predict_lstm(x[:720], y[:720], x[720:])
        self.assertEqual(probabilities.shape, (180,))
        self.assertTrue(((probabilities > 0) & (probabilities < 1)).all())
        self.assertGreater(np.mean((probabilities > .5) == y[720:]), .62)
        for size in (1, 9, 41):
            prefix = predict_lstm(x[:720], y[:720], x[720:720 + size])
            np.testing.assert_allclose(prefix, probabilities[:size], atol=1e-12, rtol=0)

    def test_small_or_constant_histories_use_only_training_prevalence(self):
        for n, y in [(5, [1, 0, 1, 1, 1]), (60, [0] * 60), (100, [1] * 100)]:
            test = np.ones((5, 2))
            p = predict_lstm(np.zeros((n, 2)), y, test)
            np.testing.assert_allclose(p, (sum(y) + .5) / (n + 1))

    def test_invalid_inputs(self):
        x = np.ones((16, 2))
        y = np.arange(16) % 2
        self.assertEqual(predict_lstm(x, y, x[:0]).shape, (0,))
        for inputs in ((x, y + 1, x), (x, y, x[:, :1]), (x, y[1:], x),
                       (x * np.nan, y, x), (x, y, x * np.inf)):
            with self.assertRaises(ValueError):
                predict_lstm(*inputs)

    def test_backprop_matches_numerical_gradient(self):
        rng = np.random.default_rng(314)
        x = rng.normal(size=(5, _STEPS, 2))
        y = np.array([0., 0., 1., 0., 1.])
        w = rng.normal(scale=.2, size=(2 + _UNITS + 1, 4 * _UNITS))
        output = rng.normal(scale=.2, size=_UNITS + 1)
        dw, dout = _pass(x, w, output, y)

        def loss():
            p = _pass(x, w, output)
            return -np.log(np.where(y, p, 1 - p)).mean()

        # Probe all four gate blocks, including recurrent weights, and bias.
        for param, grad, indices in [
            (w, dw, [(i, j * _UNITS) for i in (0, 2, -1) for j in range(4)]),
            (output, dout, [0, -1]),
        ]:
            for idx in indices:
                before = param[idx]
                param[idx] = before + 1e-5
                upper = loss()
                param[idx] = before - 1e-5
                lower = loss()
                param[idx] = before
                self.assertAlmostEqual(grad[idx], (upper - lower) / 2e-5, places=8)
