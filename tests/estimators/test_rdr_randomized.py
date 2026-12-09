"""The randomized RDR HE engine (estimators.rdr engine="randomized", he(..., engine=)): the
three RDR matrices as genotype operators (Cohort.rdr_operators), fitted by falconer.rdr.fit on
operators. The exact engine stays the default."""

from __future__ import annotations

import numpy as np
import pytest
from helpers.populations import falconer_available, small_population

import popstatgensim as psg
from popstatgensim.estimators import greml, he, rdr

pytestmark = pytest.mark.skipif(not falconer_available(), reason="Falconer is not installed")

KEYS = ("var[o]", "var[p]", "var[op]", "v_direct", "v_nondirect")


@pytest.fixture(scope="module")
def pop():
    arch = psg.Architecture()
    arch.trait("z", psg.Additive(var=0.4, n_causal=200), psg.ParentalGenetic(var=0.2, n_causal=200),
               psg.Noise(var=0.4))
    p = small_population(n=200, sites=800, demes=2, traits=arch,
                         mating=psg.Mating(offspring=psg.Offspring.poisson()), seed=7)
    return p.run(2)


@pytest.fixture(scope="module")
def cohort(pop):
    return pop.cohort(generations=[0, 1])


@pytest.fixture(scope="module")
def sparse():
    """Two generations, the earlier half genotyped, for imputed parents."""
    arch = psg.Architecture()
    arch.trait("z", psg.Additive(var=0.4, n_causal=200), psg.ParentalGenetic(var=0.2, n_causal=200),
               psg.Noise(var=0.4))
    p = small_population(n=400, sites=800, demes=1, traits=arch,
                         mating=psg.Mating(offspring=psg.Offspring.poisson()), seed=31).run(4)
    c = p.cohort(generations=[-2, -1])
    rng = np.random.default_rng(1)
    g = np.asarray(p.individuals.generation)[c.idx]
    return c.where((g == g.max()) | (rng.random(c.n) < 0.5))


def _products_match(mats, ops):
    w = np.random.default_rng(0).standard_normal((ops.n, 3))
    for k, g in enumerate(mats):
        K = g.K
        # the GRMs are stored in single precision
        assert np.abs(ops.symv(k, w) - K @ w).max() < 1e-4 * np.abs(K @ w).max()


def test_operators_are_the_rdr_matrices_true_parents(cohort):
    kept, mats = cohort.rdr_grms()
    used, ops = cohort.rdr_operators(n_threads=1)
    assert np.array_equal(used.idx, kept.idx) and ops.n == kept.n
    assert list(ops.names) == ["o", "p", "op"] and ops.n_snps == mats[0].n_sites
    _products_match(mats, ops)


def test_operators_are_the_rdr_matrices_imputed_parents(sparse):
    r = sparse.impute_parental("falconer:best")
    kept, mats = sparse.rdr_grms(imputed=r)
    used, ops = sparse.rdr_operators(imputed=r, n_threads=1)
    assert np.array_equal(used.idx, kept.idx)
    _products_match(mats, ops)


def test_randomized_converges_to_the_exact_fit(cohort):
    ex = he(cohort, "z", components="rdr")
    many = he(cohort, "z", components="rdr", engine="randomized", trace_probes=2000)
    for k in KEYS:
        # Monte Carlo noise at 2000 probes is a small fraction of the standard error
        assert abs(many.estimate(k) - ex.estimate(k)) < 0.15 * ex.se(k), k
    d = many.diagnostics
    assert d["engine"] == "randomized" and d["trace_probes"] == 2000 and d["trace_seed"] == 0
    assert d["se"] == "jackknife" and d["se_detail"].startswith("jackknife over sites")
    assert d["rdr_fit"]["n_pcs"] == 0 and d["components"] == ["o", "p", "op"]
    assert many.truth == ex.truth
    assert np.isfinite(many.se("var[o]"))


def test_cohort_form_is_rdr_on_the_operators(cohort):
    used, ops = cohort.rdr_operators()
    y = used.phenotype("z")
    a = he(cohort, "z", components="rdr", engine="randomized", trace_probes=30, trace_seed=4)
    b = rdr(y, ops, method="he", trace_probes=30, trace_seed=4)
    for k in KEYS:
        assert a.estimate(k) == pytest.approx(b.estimate(k), rel=1e-10)
    assert b.diagnostics["engine"] == "randomized"
    # another seed gives another (noisy) answer
    c = he(cohort, "z", components="rdr", engine="randomized", trace_probes=30, trace_seed=5)
    assert c.estimate("var[p]") != a.estimate("var[p]")


def test_pcs_and_imputed_parents(cohort, sparse):
    ex = he(cohort, "z", components="rdr", pcs=2)
    rnd = he(cohort, "z", components="rdr", pcs=2, engine="randomized", trace_probes=500)
    # the PC variance is computed exactly by both
    assert rnd.estimate("pc_var") == pytest.approx(ex.estimate("pc_var"), rel=1e-3)
    assert rnd.diagnostics["rdr"]["pc_set"] == "both"
    r = sparse.impute_parental("falconer:best")
    res = he(sparse, "z", components="rdr", imputed=r, engine="randomized", se="none")
    assert res.diagnostics["rdr"]["parents"] == "falconer:best"
    assert res.diagnostics["se"] == "none" and "neff" in res.diagnostics
    assert res.messages[0].startswith("RDR:")
    assert not any("understates" in m for m in res.messages)
    # the jackknife over sites is too small with imputed parents: warned and logged
    with pytest.warns(UserWarning, match="understates the standard errors"):
        res = he(sparse, "z", components="rdr", imputed=r, engine="randomized")
    assert any("understates" in m for m in res.messages)


def test_exact_stays_the_default(cohort):
    res = he(cohort, "z", components="rdr")
    assert "engine" not in res.diagnostics and res.diagnostics["se"] == "sandwich"


def test_the_options_of_each_engine_are_kept_apart(cohort):
    with pytest.raises(ValueError, match="no sandwich"):
        he(cohort, "z", components="rdr", engine="randomized", se="sandwich")
    with pytest.raises(ValueError, match="trace_probes"):
        he(cohort, "z", components="rdr", engine="randomized", n_probes=100)
    with pytest.raises(ValueError, match="exact engine"):
        he(cohort, "z", components="rdr", engine="randomized", se="jackknife",
           groups=np.zeros(cohort.n))
    with pytest.raises(ValueError, match="trace_probes"):
        he(cohort, "z", components="rdr", trace_probes=100)
    with pytest.raises(ValueError, match="components='rdr' alone"):
        he(cohort, "z", components=("rdr", "snp"), engine="randomized")
    with pytest.raises(ValueError, match="engine must be"):
        he(cohort, "z", components="rdr", engine="fast")
    kept, mats = cohort.rdr_grms()
    y = kept.phenotype("z")
    with pytest.raises(TypeError, match="genotypes"):
        he(y, mats, engine="randomized")
    with pytest.raises(ValueError, match="genotype operators"):
        rdr(y, mats, method="he", engine="randomized")
    _, ops = cohort.rdr_operators()
    with pytest.raises(ValueError, match="method='he'"):
        rdr(y, ops)
    with pytest.raises(ValueError, match="engine='randomized'"):
        rdr(y, ops, method="he", engine="exact")
    with pytest.raises(ValueError, match="randomized engine"):
        rdr(y, ops, method="he", n_probes=10)
    with pytest.raises((TypeError, ValueError)):
        greml(cohort, "z", components="rdr", engine="randomized")
