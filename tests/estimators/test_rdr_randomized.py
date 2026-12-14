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
    # the PC variance is computed by both from the same PCs (the randomized engine's are
    # approximate, so the agreement is to a fraction of a percent, not exact)
    assert rnd.estimate("pc_var") == pytest.approx(ex.estimate("pc_var"), rel=1e-2)
    assert rnd.diagnostics["rdr"]["pc_set"] == "both"
    r = sparse.impute_parental("falconer:best")
    res = he(sparse, "z", components="rdr", imputed=r, engine="randomized", se="none")
    assert res.diagnostics["rdr"]["parents"] == "falconer:best"
    assert res.diagnostics["se"] == "none" and "neff" in res.diagnostics
    assert res.messages[0].startswith("RDR:")
    assert not any("understates" in m for m in res.messages)
    # the default se="auto" is the randomized sandwich with imputed parents: no warning
    import warnings

    with warnings.catch_warnings():
        warnings.simplefilter("error")
        res = he(sparse, "z", components="rdr", imputed=r, engine="randomized")
    assert res.diagnostics["se"] == "sandwich" and res.diagnostics["se_probes"] > 0
    assert res.diagnostics["se_detail"].startswith("randomized sandwich")
    assert np.isfinite(res.se("var[p]")) and not any("understates" in m for m in res.messages)
    # an explicit jackknife over sites is too small with imputed parents: warned and logged
    with pytest.warns(UserWarning, match="understates the standard errors"):
        res = he(sparse, "z", components="rdr", imputed=r, engine="randomized", se="jackknife")
    assert any("understates" in m for m in res.messages)


def test_small_cohorts_resolve_to_exact(cohort):
    res = he(cohort, "z", components="rdr")
    assert res.diagnostics["engine"] == "exact" and res.diagnostics["se"] == "sandwich"
    r = res.diagnostics["engine_resolution"]
    assert r["requested"] == "auto" and r["resolved"] == "exact" and "AUTO_RANDOMIZED_MIN_N" in r["reason"]
    assert not any("resolved to" in m for m in res.messages)
    assert he(cohort, "z", components="rdr", engine="exact").diagnostics.get("engine") is None


def test_the_auto_constants():
    import importlib

    rdr_mod = importlib.import_module("popstatgensim.estimators.rdr")

    assert rdr_mod.AUTO_RANDOMIZED_MIN_N == 20_000 and rdr_mod.AUTO_TRACE_PROBES == 100


def test_resolution_rule():
    from popstatgensim.estimators.rdr import AUTO_RANDOMIZED_MIN_N as N, resolve_he_engine

    def f(n, **kw):
        return resolve_he_engine(n, **{"rdr_cohort": True, "imputed": False, **kw})[0]

    assert f(N) == "randomized" and f(N - 1) == "exact" and f(10 * N) == "randomized"
    assert f(10 * N, imputed=True) == "randomized" and f(N - 1, imputed=True) == "exact"
    assert f(10 * N, exact_only_options=["groups"]) == "exact"
    assert f(10 * N, rdr_cohort=False) == "exact"


def test_auto_picks_randomized_above_the_threshold(cohort, monkeypatch):
    import importlib

    rdr_mod = importlib.import_module("popstatgensim.estimators.rdr")

    monkeypatch.setattr(rdr_mod, "AUTO_RANDOMIZED_MIN_N", 10)
    res = he(cohort, "z", components="rdr")
    d = res.diagnostics
    assert d["engine"] == "randomized" and d["trace_probes"] == rdr_mod.AUTO_TRACE_PROBES == 100
    assert d["se"] == "jackknife" and d["engine_resolution"]["resolved"] == "randomized"
    assert any("resolved to 'randomized'" in m for m in res.messages)
    # explicit settings win; the sandwich or exact-only options keep it exact
    assert he(cohort, "z", components="rdr", trace_probes=30).diagnostics["trace_probes"] == 30
    assert he(cohort, "z", components="rdr", se="none").diagnostics["se_detail"] == "none"
    assert he(cohort, "z", components="rdr", se="sandwich").diagnostics["se"] == "sandwich"
    assert he(cohort, "z", components="rdr", engine="exact").diagnostics.get("engine") is None
    assert he(cohort, "z", components="rdr", engine="randomized").diagnostics["trace_probes"] == 50


def test_auto_extends_to_imputed_parents(sparse, monkeypatch):
    import importlib

    rdr_mod = importlib.import_module("popstatgensim.estimators.rdr")

    monkeypatch.setattr(rdr_mod, "AUTO_RANDOMIZED_MIN_N", 10)
    r = sparse.impute_parental("falconer:best")
    res = he(sparse, "z", components="rdr", imputed=r)
    d = res.diagnostics
    assert d["engine"] == "randomized" and d["se"] == "sandwich"
    assert d["engine_resolution"]["resolved"] == "randomized" and "imputed" in d["engine_resolution"]["reason"]
    # below the threshold it stays exact
    monkeypatch.setattr(rdr_mod, "AUTO_RANDOMIZED_MIN_N", 10**9)
    res = he(sparse, "z", components="rdr", imputed=r)
    assert res.diagnostics["engine"] == "exact" and res.diagnostics["se"] == "sandwich"


def test_auto_is_exact_without_rdr(cohort, monkeypatch):
    import importlib

    rdr_mod = importlib.import_module("popstatgensim.estimators.rdr")

    monkeypatch.setattr(rdr_mod, "AUTO_RANDOMIZED_MIN_N", 10)
    res = he(cohort, "z", components="snp")
    assert res.diagnostics["se"] == "sandwich" and "engine" not in res.diagnostics


def test_the_options_of_each_engine_are_kept_apart(cohort):
    assert he(cohort, "z", components="rdr", engine="randomized", se="sandwich").diagnostics["se"] == "sandwich"
    with pytest.raises(ValueError, match="se must|standard errors are"):
        he(cohort, "z", components="rdr", engine="randomized", se="bootstrap")
    with pytest.raises(ValueError, match="trace_probes"):
        he(cohort, "z", components="rdr", engine="randomized", n_probes=100)
    with pytest.raises(ValueError, match="exact engine"):
        he(cohort, "z", components="rdr", engine="randomized", se="jackknife",
           groups=np.zeros(cohort.n))
    with pytest.raises(ValueError, match="trace_probes"):
        he(cohort, "z", components="rdr", engine="exact", trace_probes=100)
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
