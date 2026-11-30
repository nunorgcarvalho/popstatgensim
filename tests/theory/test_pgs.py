import numpy as np
import pytest

from popstatgensim.theory import expected_r2, n_for_r2


def test_expected_r2_closed_form():
    assert expected_r2(0.4, 1000, 200) == pytest.approx(0.4**2 / (0.4 + 200 / 1000))


def test_limits():
    assert expected_r2(0.5, 1e12, 100) == pytest.approx(0.5, rel=1e-8)  # n -> inf gives h2
    assert expected_r2(0.5, 1, 0) == pytest.approx(0.5)  # no variants to estimate


@pytest.mark.parametrize("h2,n,m", [(0.4, 1000, 200), (0.8, 5e4, 1e4), (0.1, 1e5, 500)])
def test_round_trip(h2, n, m):
    assert n_for_r2(expected_r2(h2, n, m), h2, m) == pytest.approx(n)


def test_inverse_direct_number():
    # r2=0.1, h2=0.4, m=200 -> n = 0.1*200 / (0.4*0.3)
    assert n_for_r2(0.1, 0.4, 200) == pytest.approx(20 / 0.12)


def test_array_inputs():
    n = np.array([100.0, 1000.0, 10000.0])
    r2 = expected_r2(0.5, n, 100)
    assert r2.shape == (3,)
    assert np.all(np.diff(r2) > 0)
    np.testing.assert_allclose(n_for_r2(r2, 0.5, 100), n)


def test_returns_python_float_for_scalars():
    assert isinstance(expected_r2(0.4, 1000, 200), float)
    assert isinstance(n_for_r2(0.1, 0.4, 200), float)


def test_r2_at_or_above_h2_is_not_a_finite_positive_n():
    assert np.isinf(n_for_r2(0.4, 0.4, 100))
    assert n_for_r2(0.5, 0.4, 100) < 0
