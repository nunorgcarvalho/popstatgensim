import numpy as np
import pytest

from popstatgensim.theory import (
    am_trajectory,
    effective_n_variants,
    predict_h2_eq,
    predict_rho_g_eq,
    predict_seg_var,
    predict_seg_var_exact,
    predict_VA_eq,
    predict_VA_eq_corrected,
    predict_VA_eq_exact,
)


@pytest.mark.parametrize("rho_y", [0.0, 0.2, 0.5, 0.9])
@pytest.mark.parametrize("h2_0", [0.1, 0.3, 0.5, 0.9])
def test_rhog_eq_satisfies_defining_relation(rho_y, h2_0):
    """rho_g = rho_y * h2_eq (eq:rhog-t) and the quadratic eq:rhog-quadratic."""
    rho_g = predict_rho_g_eq(rho_y, h2_0)
    assert rho_g == pytest.approx(rho_y * predict_h2_eq(h2_0, rho_g), abs=1e-12)
    assert (1 - h2_0) * rho_g**2 - rho_g + rho_y * h2_0 == pytest.approx(0, abs=1e-12)


def test_rhog_eq_numeric_value():
    # (1 - sqrt(1 - 4*0.5*0.5*0.5)) / (2*0.5) = 1 - sqrt(0.5)
    assert predict_rho_g_eq(0.5, 0.5) == pytest.approx(1 - np.sqrt(0.5))


def test_rhog_eq_h2_one_limit():
    assert predict_rho_g_eq(0.4, 1.0) == pytest.approx(0.4)
    assert predict_rho_g_eq(0.4, 1.0 - 1e-5) == pytest.approx(0.4, abs=1e-4)


@pytest.mark.parametrize("rho_y,h2_0", [(0.5, 0.5), (0.3, 0.8), (0.8, 0.2)])
def test_seg_var_reduces_to_half_base_VA(rho_y, h2_0):
    rho_g = predict_rho_g_eq(rho_y, h2_0)
    VA_eq = predict_VA_eq(1.0, rho_g)
    assert predict_seg_var(VA_eq, rho_g) == pytest.approx(0.5, rel=1e-12)


def test_no_AM_gives_no_inflation():
    assert predict_rho_g_eq(0.0, 0.5) == 0.0
    assert predict_VA_eq(1.0, 0.0) == 1.0
    assert predict_h2_eq(0.5, 0.0) == 0.5
    assert predict_seg_var(1.0, 0.0) == 0.5
    assert predict_VA_eq_corrected(1.0, 0.0, 10.0) == 1.0


def test_formulas_direct_numbers():
    assert predict_VA_eq(2.0, 0.5) == pytest.approx(4.0)
    assert predict_h2_eq(0.4, 0.5) == pytest.approx(0.4 / (1 - 0.5 * 0.6))
    assert predict_seg_var(3.0, 0.5) == pytest.approx(0.75)
    assert predict_VA_eq_exact(1.0, 0.05, 0.5) == pytest.approx((1 - 0.1) / 0.5)
    assert predict_seg_var_exact(1.0, 0.05) == pytest.approx(0.45)
    assert predict_VA_eq_corrected(1.0, 0.5, 10.0) == pytest.approx(2.0 * (1 - 0.5 / (2 * 0.5 * 10)))


def test_h2_one_means_h2_eq_one():
    assert predict_h2_eq(1.0, 0.7) == pytest.approx(1.0)


def test_exact_VA_reduces_to_approximation_without_drag():
    assert predict_VA_eq_exact(1.3, 0.0, 0.4) == pytest.approx(predict_VA_eq(1.3, 0.4))


def test_exact_seg_var_is_half_the_same_numerator():
    VA_eq = predict_VA_eq_exact(1.0, 0.03, 0.3)
    assert predict_seg_var(VA_eq, 0.3) == pytest.approx(predict_seg_var_exact(1.0, 0.03))


def test_corrected_VA_is_below_approximation_and_shrinks_like_inverse_Me():
    gap = [predict_VA_eq(1.0, 0.4) - predict_VA_eq_corrected(1.0, 0.4, m) for m in (50.0, 100.0, 200.0)]
    assert all(g > 0 for g in gap)
    assert gap[0] / gap[1] == pytest.approx(2.0)
    assert gap[1] / gap[2] == pytest.approx(2.0)


def test_invalid_inputs_raise():
    with pytest.raises(ValueError):
        predict_VA_eq(1.0, 1.0)
    with pytest.raises(ValueError):
        predict_VA_eq_exact(1.0, 0.0, 1.0)
    with pytest.raises(ValueError):
        predict_VA_eq_corrected(1.0, 1.0, 10.0)
    with pytest.raises(ValueError):
        predict_rho_g_eq(2.0, 0.5)
    with pytest.raises(ValueError):
        predict_VA_eq_corrected(1.0, 0.3, 0.0)
    with pytest.raises(ValueError):
        predict_VA_eq_corrected(1.0, 0.3, float("nan"))
    with pytest.raises(ValueError):
        predict_h2_eq(0.0, 1.0)  # denominator 0


def test_Me_equals_M_for_equal_effects():
    assert effective_n_variants(np.full(40, 0.3)) == pytest.approx(40.0)


def test_Me_smaller_when_concentrated_and_scale_invariant():
    beta = np.array([1.0, 1.0, 0.1, 0.1, 0.1])
    assert effective_n_variants(beta) < len(beta)
    assert effective_n_variants(7.0 * beta) == pytest.approx(effective_n_variants(beta))
    assert effective_n_variants(beta) == pytest.approx(
        np.sum(beta**2) ** 2 / np.sum(beta**4)
    )
    assert effective_n_variants([-0.5, 0.5]) == pytest.approx(2.0)


def test_Me_all_zero_is_nan():
    assert np.isnan(effective_n_variants(np.zeros(3)))


# --- am_trajectory ---

def test_trajectory_shapes_and_base_generation():
    tr = am_trajectory(0.4, 0.5, 6)
    assert len(tr.generation) == len(tr.VA) == len(tr.h2) == len(tr.rho_g) == 7
    assert tr.VA[0] == pytest.approx(0.4)
    assert tr.h2[0] == pytest.approx(0.4)
    assert tr.rho_g[0] == pytest.approx(0.2)
    assert len(am_trajectory(0.4, 0.5, 0).VA) == 1


def test_trajectory_first_step_matches_writeup_table():
    h2_0, rho_y = 0.4, 0.5
    tr = am_trajectory(h2_0, rho_y, 1)
    rho_g0 = rho_y * h2_0
    assert tr.VA[1] == pytest.approx(h2_0 * (1 + 0.5 * rho_g0))


@pytest.mark.parametrize("h2_0,rho_y", [(0.5, 0.5), (0.3, 0.8), (0.8, 0.2), (0.1, 0.9)])
def test_trajectory_converges_to_equilibrium(h2_0, rho_y):
    tr = am_trajectory(h2_0, rho_y, 200)
    rho_g = predict_rho_g_eq(rho_y, h2_0)
    assert tr.rho_g[-1] == pytest.approx(rho_g, abs=1e-10)
    assert tr.h2[-1] == pytest.approx(predict_h2_eq(h2_0, rho_g), abs=1e-10)
    assert tr.VA[-1] == pytest.approx(predict_VA_eq(h2_0, rho_g), rel=1e-10)
    # monotone increase from the random-mating value
    assert np.all(np.diff(tr.VA) >= 0)


def test_trajectory_no_AM_is_constant():
    tr = am_trajectory(0.5, 0.0, 5)
    np.testing.assert_allclose(tr.VA, 0.5)
    np.testing.assert_allclose(tr.h2, 0.5)
    np.testing.assert_allclose(tr.rho_g, 0.0)


def test_trajectory_h2_one():
    tr = am_trajectory(1.0, 0.4, 50)
    np.testing.assert_allclose(tr.h2, 1.0)
    np.testing.assert_allclose(tr.rho_g, 0.4)
    assert tr.VA[-1] == pytest.approx(1 / 0.6, rel=1e-8)


def test_trajectory_rejects_bad_inputs():
    with pytest.raises(ValueError):
        am_trajectory(1.5, 0.3, 3)
    with pytest.raises(ValueError):
        am_trajectory(0.5, 0.3, -1)
