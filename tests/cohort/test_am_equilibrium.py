"""The alpha's simulation tests of the AM equilibrium theory (main:tests/test_am_equilibrium.py),
on the beta `Population` and `cohort.measure`.

Primary phenotypic assortative mating on ``y = A + E`` with unlinked sites (the theory's
setting). Tolerances are about five standard deviations of the statistic across seeds,
measured on the same configurations (12 seeds each); the alpha's tests used 2-3.
"""

from __future__ import annotations

import numpy as np
import pytest

import popstatgensim as psg
from popstatgensim import theory
from popstatgensim.cohort import measure as M
from popstatgensim.quantities import bundles as B


def build_pop(n=1000, m=300, h2_0=0.5, r=0.0, seed=0):
    arch = psg.Architecture()
    arch.trait("y", psg.Additive(var=h2_0), psg.Noise(var=1.0 - h2_0))
    mating = psg.Mating(assortment=psg.Assortment(on="y", r=r)) if r else psg.Mating()
    return psg.Population(genome=psg.GenomeMap.unlinked_sites(m),
                          founders=psg.founders.Independent(n=n), traits=arch, mating=mating,
                          seed=seed)


def test_mate_correlations_track_requested_r():
    pop = build_pop(n=1000, m=100, r=0.6, seed=15).run(1)
    mc = B.mate_correlations(pop, "y")
    assert mc.n_pairs == 500
    # rank matching lands close to r (SE ~ 0.03 with 500 pairs)
    assert mc.rho_y == pytest.approx(0.6, abs=0.15)
    assert 0.0 < mc.rho_g < mc.rho_y


def test_mate_correlations_zero_under_random_mating():
    pop = build_pop(n=2000, m=100, seed=16).run(1)
    assert B.mate_correlations(pop, "y").rho_y == pytest.approx(0.0, abs=5 / np.sqrt(1000))


def test_segregation_variance_is_half_the_genic_variance_under_random_mating():
    """eq:g-seg-var at rho_g = 0: Var(eps_o) = V_A0 / 2 (relative SE about sqrt(2/N))."""
    pop = build_pop(n=2000, m=300, seed=18)
    VA_0 = B.am_quantities(pop, "y", drift=False).genic_V_A
    pop.run(1)
    assert B.segregation_variance(pop, "y") == pytest.approx(0.5 * VA_0, rel=5 * np.sqrt(2 / 2000))


def test_hardy_weinberg_holds_and_g_e_independent_in_founders():
    n = 4000
    m = B.am_quantities(build_pop(n=n, m=200, seed=50), "y", drift=False)
    assert abs(m.mean_a_kk) < 5 / np.sqrt(n)
    assert abs(m.sum_beta2_a) < 0.02 * m.genic_V_A
    assert abs(m.corr_g_e) < 5 / np.sqrt(n)
    # h2_cov_free makes the two boxed forms of eq:hsq-eq agree by construction
    rho_g = 0.28
    assert theory.predict_h2_eq(m.h2_cov_free, rho_g) == pytest.approx(
        m.V_A / (m.V_A + (1 - rho_g) * m.V_E), rel=1e-12)


@pytest.mark.slow
def test_VA_inflates_over_generations_of_AM():
    """V_A rises toward V_A0 / (1 - rho_g) (about 1.5 V_A0 here) instead of staying put."""
    pop = build_pop(n=1000, m=300, r=0.6, seed=25)
    VA_0 = B.am_quantities(pop, "y", drift=False, hw_departure=False).V_A
    trajectory = []
    for _ in range(8):
        pop.run(1)
        trajectory.append(B.am_quantities(pop, "y", drift=False, hw_departure=False).V_A)
    assert trajectory[-1] > 1.25 * VA_0
    assert np.mean(trajectory[-3:]) > np.mean(trajectory[:3])


@pytest.mark.slow
def test_a_kk_grows_positive_under_assortative_mating():
    """Equilibrium drag sum beta^2 a_kk ~ V_A0 rho_g / (2 (1 - rho_g) M_e): ~7 SD above 0 here."""
    pop = build_pop(n=4000, m=50, r=0.6, seed=51)
    before = B.am_quantities(pop, "y", drift=False).sum_beta2_a
    pop.run(10)
    after = B.am_quantities(pop, "y", drift=False).sum_beta2_a
    assert after > before and after > 0


@pytest.mark.slow
def test_unsigned_drift_accumulates():
    pop = build_pop(n=2000, m=300, r=0.5, seed=61)
    unsigned = []
    for _ in range(4):
        pop.run(5)
        d = B.am_quantities(pop, "y", hw_departure=False).drift
        unsigned.append(d["mean_rel_dsd"])
        assert d["mean_rel_dsd"] > abs(d["rel_dhet"])
    assert unsigned == sorted(unsigned)


#: Five standard deviations of (predicted / measured - 1) across 12 seeds, per equation.
TOL = {"rhog": 0.20, "VA": 0.15, "VA_exact": 0.11, "h2": 0.07, "seg": 0.065, "seg_exact": 0.055}


@pytest.mark.slow
@pytest.mark.parametrize("r,h2_0,seed", [(0.4, 0.5, 27), (0.6, 0.3, 28)])
def test_equilibrium_predictions_hold_in_simulation(r, h2_0, seed):
    """Every equilibrium equation, averaged over 12 generations after a burn-in of 10.

    ``eq:rhog-eq`` from the measured rho_y; the others from the measured rho_g. The exact forms
    take ``V_A0`` as the genic variance ``sum beta^2`` (what they are derived for).
    """
    pop = build_pop(n=4000, m=500, h2_0=h2_0, r=r, seed=seed)
    base = B.am_quantities(pop, "y", drift=False)
    pop.run(10)
    acc = {k: [] for k in ("V_A", "h2_cov_free", "rho_y", "rho_g", "var_seg", "sum_beta2_a")}
    for _ in range(12):
        pop.run(1)
        m = B.am_quantities(pop, "y", drift=False)
        for k in acc:
            acc[k].append(getattr(m, k))
    a = {k: float(np.mean(v)) for k, v in acc.items()}
    rg = a["rho_g"]
    got = {
        "rhog": (theory.predict_rho_g_eq(a["rho_y"], base.h2_cov_free), rg),
        "VA": (theory.predict_VA_eq(base.V_A, rg), a["V_A"]),
        "VA_exact": (theory.predict_VA_eq_exact(base.genic_V_A, a["sum_beta2_a"], rg), a["V_A"]),
        "h2": (theory.predict_h2_eq(base.h2_cov_free, rg), a["h2_cov_free"]),
        "seg": (theory.predict_seg_var(a["V_A"], rg), a["var_seg"]),
        "seg_exact": (theory.predict_seg_var_exact(base.genic_V_A, a["sum_beta2_a"]), a["var_seg"]),
    }
    for key, (pred, meas) in got.items():
        assert pred == pytest.approx(meas, rel=TOL[key]), key
    # compare_to_theory reports the same numbers for one generation
    cmp = M.compare_to_theory(m, base=base)
    assert cmp["eq:VA-eq"]["predicted"] == pytest.approx(theory.predict_VA_eq(base.V_A, m.rho_g))


@pytest.mark.slow
def test_relative_correlations_match_path_tracing_near_equilibrium():
    """theory.relatives at measured inputs reproduces every class's phenotypic and genetic
    correlation after 12 generations of AM (rows differ by about 0.01 across seeds, SD)."""
    arch = psg.Architecture()
    arch.trait("y", psg.Additive(var=0.5), psg.Noise(var=0.5))
    pop = psg.Population(genome=psg.GenomeMap.unlinked_sites(500),
                         founders=psg.founders.Independent(n=4000), traits=arch,
                         mating=psg.Mating(assortment=psg.Assortment(on="y", r=0.5),
                                           offspring=psg.Offspring.poisson()), seed=30)
    pop.run(12)
    rc = pop.cohort(generations=[-3, -2, -1]).relative_covariance(
        "y", ["mates", "parent_offspring", "full_siblings", "grandparent_grandchild",
              "avuncular", "first_cousins"])
    for row in rc.rows:
        assert row["n_pairs"] > 1000
        assert row["corr"] == pytest.approx(row["pred_corr"], abs=0.05), (row["kind"], row["value"])
