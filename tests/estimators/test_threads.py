"""Every Falconer-backed call passes a resolved thread count: n_threads=None (the default) is the
environment's (core.threads), an integer is used as given, and the convenience forms pass the
caller's count on to the matrices and PCs they build. Results agree across thread counts to
reduction-order rounding."""

from __future__ import annotations

import numba
import numpy as np
import pytest
from helpers.populations import falconer_available, small_population

import popstatgensim as psg
from popstatgensim.estimators import greml, he, rdr

pytestmark = pytest.mark.skipif(not falconer_available(), reason="Falconer is not installed")


@pytest.fixture(scope="module")
def pop():
    arch = psg.Architecture()
    arch.trait("z", psg.Additive(var=0.4, n_causal=100), psg.ParentalGenetic(var=0.2, n_causal=100),
               psg.Noise(var=0.4))
    p = small_population(n=150, sites=500, traits=arch,
                         mating=psg.Mating(offspring=psg.Offspring.poisson()), seed=11)
    return p.run(2)


@pytest.fixture
def seen(monkeypatch):
    """Record the n_threads every Falconer entry point of the RDR path receives."""
    import falconer.grm
    import falconer.pca
    import falconer.rdr

    calls = []

    def spy(mod, name):
        real = getattr(mod, name)

        def wrapped(*a, **kw):
            calls.append((f"{mod.__name__}.{name}", kw.get("n_threads")))
            return real(*a, **kw)

        monkeypatch.setattr(mod, name, wrapped)

    for mod, name in ((falconer.grm, "rdr"), (falconer.grm, "build"), (falconer.pca, "pca"),
                      (falconer.rdr, "fit")):
        spy(mod, name)
    return calls


def test_default_is_the_environment_count(pop, seen):
    c = pop.cohort(generations=[0, 1])
    kept, mats = c.rdr_grms()
    rdr(kept.phenotype("z"), mats, method="he")
    nt = numba.get_num_threads()
    assert [n for _, n in seen] == [nt, nt] and all(type(n) is int for _, n in seen)


@pytest.mark.parametrize("fit", [greml, he])
def test_cohort_form_passes_the_callers_count_to_every_step(pop, seen, fit):
    c = pop.cohort(generations=[0, 1])
    fit(c, "z", components="rdr", pcs=2, n_threads=2)
    names = {name for name, _ in seen}
    assert {"falconer.grm.rdr", "falconer.pca.pca", "falconer.rdr.fit"} <= names
    assert {n for _, n in seen} == {2}


def test_snp_grm_and_design_pcs_take_the_count(pop, seen):
    c = pop.cohort(generation=pop.generation)
    greml(c, "z", pcs=2, n_threads=3)
    assert {n for _, n in seen} == {3}
    assert {"falconer.grm.build", "falconer.pca.pca"} <= {name for name, _ in seen}


def test_results_agree_across_thread_counts(pop):
    c = pop.cohort(generations=[0, 1])
    k1, m1 = c.rdr_grms(n_threads=1)
    k2, m2 = c.rdr_grms(n_threads=2)
    for a, b in zip(m1, m2):
        np.testing.assert_allclose(a.K, b.K, rtol=0, atol=1e-6)
    y = k1.phenotype("z")
    for method in ("reml", "he"):
        r1 = rdr(y, m1, method=method, n_threads=1)
        r2 = rdr(y, m1, method=method, n_threads=2)
        for k, v in r1.params.items():
            assert r2.params[k] == pytest.approx(v, rel=1e-5, abs=1e-8, nan_ok=True), (method, k)
