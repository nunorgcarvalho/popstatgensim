import numpy as np
import pytest

from popstatgensim.theory import fst


def test_wright_direct_values():
    p1, p2 = np.array([0.6]), np.array([0.4])
    # Var of the two frequencies around their mean, (0.2)^2 / 4, over pbar (1 - pbar)
    assert fst(p1, p2, method="wright") == pytest.approx(0.01 / 0.25)
    assert fst(p1, p2, method="WRIGHT") == pytest.approx(0.04)


def test_hudson_is_the_default_and_needs_no_sample_sizes():
    p1, p2 = np.array([0.6]), np.array([0.4])
    assert fst(p1, p2) == pytest.approx(0.04 / 0.52)
    assert fst(p1, p2) == fst(p1, p2, "hudson")
    with pytest.raises(ValueError, match="both"):
        fst(p1, p2, n1=100)


def test_hudson_direct_values():
    p1, p2 = np.array([0.6]), np.array([0.4])
    # diploid sample sizes: 2n haplotypes, so the finite-sample terms divide by 2n - 1
    num = 0.04 - 0.24 / 199 - 0.24 / 399
    assert fst(p1, p2, "hudson", 100, 200) == pytest.approx(num / 0.52)


def test_identical_populations():
    p = np.array([0.1, 0.5, 0.9])
    assert fst(p, p) == 0.0
    assert fst(p, p, "wright") == 0.0
    assert fst(p, p, "hudson", 50, 50) < 0  # finite-sample correction goes negative


def test_hudson_correction_vanishes_with_large_n():
    rng = np.random.default_rng(0)
    p1, p2 = rng.uniform(0.1, 0.9, 50), rng.uniform(0.1, 0.9, 50)
    big = fst(p1, p2, "hudson", 10**12, 10**12)
    num = np.mean((p1 - p2) ** 2)
    assert big == pytest.approx(num / np.mean(p1 + p2 - 2 * p1 * p2), rel=1e-8)


def test_ratio_of_means_not_mean_of_ratios():
    p1, p2 = np.array([0.5, 0.01]), np.array([0.3, 0.02])
    pb = (p1 + p2) / 2
    expected = np.mean((p1 - p2) ** 2 / 4) / np.mean(pb * (1 - pb))
    assert fst(p1, p2, "wright") == pytest.approx(expected)
    assert expected != pytest.approx(np.mean((p1 - p2) ** 2 / 4 / (pb * (1 - pb))))


def test_monomorphic_and_nonfinite_sites_dropped():
    p1 = np.array([0.0, 1.0, np.nan, 0.6])
    p2 = np.array([0.0, 1.0, 0.5, 0.4])
    assert fst(p1, p2) == pytest.approx(fst(np.array([0.6]), np.array([0.4])))
    assert fst(p1, p2, "hudson", 10, 10) == pytest.approx(
        fst(np.array([0.6]), np.array([0.4]), "hudson", 10, 10)
    )


def test_errors():
    a = np.array([0.5, 0.5])
    with pytest.raises(ValueError, match="'wright' or 'hudson'"):
        fst(a, a, method="exact")
    with pytest.raises(ValueError, match="n1"):
        fst(a, a, "hudson", n2=10)
    with pytest.raises(ValueError):
        fst(a, a, "hudson", 0, 10)
    with pytest.raises(ValueError):
        fst(a, a[:1])
    with pytest.raises(ValueError):
        fst(a.reshape(1, 2), a.reshape(1, 2))
    with pytest.raises(ValueError):
        fst(np.array([1.2]), np.array([0.5]))
    with pytest.raises(ValueError):
        fst(np.array([np.nan]), np.array([0.5]))
    with pytest.raises(ValueError, match="informative"):
        fst(np.zeros(3), np.zeros(3))


def test_hudson_finite_sample_term_is_unbiased_for_diploid_samples():
    """Audit batch 5, #10: with F_ST = 0, samples of n diploid individuals (2n haplotypes) give
    an expected Hudson numerator of 0 with the 2n - 1 denominator (n - 1 left a bias of about
    -1/(2n))."""
    rng = np.random.default_rng(1)
    n, m = 50, 200_000
    p = rng.uniform(0.05, 0.95, m)
    p1 = rng.binomial(2 * n, p) / (2 * n)
    p2 = rng.binomial(2 * n, p) / (2 * n)
    assert abs(fst(p1, p2, "hudson", n, n)) < 1e-3
    assert fst(np.array([0.5]), np.array([0.5]), "hudson", 1, 1) == pytest.approx(-0.5 / 0.5)
