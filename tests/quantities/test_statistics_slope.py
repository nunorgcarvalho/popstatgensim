"""The analytic standard error of ``slope``: the HC3 sandwich, not the homoscedastic one."""

from __future__ import annotations

import numpy as np

from popstatgensim.quantities import statistics as S


def _slope_se(y, x):
    value, se, method, _ = S.compute("slope", np.column_stack([y, x]), se_method="analytic")
    assert method == "analytic"
    return value, se


def test_homoscedastic_matches_ordinary_least_squares():
    rng = np.random.default_rng(0)
    n = 5000
    x = rng.normal(size=n)
    y = 1.0 + 0.5 * x + rng.normal(size=n)
    value, se = _slope_se(y, x)
    X = np.column_stack([np.ones(n), x])
    r = y - X @ value
    ols = np.sqrt(np.diag(np.linalg.inv(X.T @ X)) * (r @ r) / (n - 2))
    np.testing.assert_allclose(se, ols, rtol=0.05)


def test_regressor_zero_for_most_units_is_calibrated():
    """Like realized f on f_hat: the regressor is 0 (and the response exactly 0) for nearly every
    unit, and the slope rests on a few units whose noise grows with x. The homoscedastic SE pools
    the residual variance over the exact zeros and is far too small; HC3 is close to the spread
    of the slope over repeated draws."""
    rng = np.random.default_rng(1)
    n, k, M = 20000, 12, 2000
    x = np.zeros(n)
    x[:k] = rng.choice([1 / 64, 1 / 16, 1 / 4], size=k, p=[0.7, 0.2, 0.1])
    x[k - 1] = 1 / 4
    slopes, ses = [], []
    for _ in range(300):
        y = np.zeros(n)
        y[:k] = rng.binomial(M, x[:k]) / M
        value, se = _slope_se(y, x)
        slopes.append(value[1]), ses.append(se[1])
    sd = np.std(slopes, ddof=1)
    assert 0.6 * sd < np.median(ses) < 1.6 * sd
    # the homoscedastic SE would be about sqrt(k / n) times smaller
    X = np.column_stack([np.ones(n), x])
    r = y - X @ value
    ols = np.sqrt(np.linalg.inv(X.T @ X)[1, 1] * (r @ r) / (n - 2))
    assert ols < 0.1 * sd


def test_one_unit_determining_a_coefficient_has_no_se():
    y = np.array([0.0, 0.0, 0.0, 0.0, 1.0])
    x = np.array([0.0, 0.0, 0.0, 0.0, 1.0])
    value, se = _slope_se(y, x)
    assert value[1] == 1.0
    assert np.isnan(se).all()
