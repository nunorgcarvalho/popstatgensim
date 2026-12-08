"""RDR from imputed parents, with the information rule (theta_perp threshold; D-0065, D-0068)."""

from __future__ import annotations

import logging

import numpy as np
import pytest
from helpers.populations import falconer_available, simple_arch, small_population

import popstatgensim as psg
from popstatgensim.cohort import rdr_grms
from popstatgensim.cohort.grm import _dense, rdr_grms_from_sums
from popstatgensim.cohort.impute import RDR_MIN_THETA_PERP
from popstatgensim.cohort.genotypes import GenotypeView

needs_falconer = pytest.mark.skipif(not falconer_available(),
                                    reason="Falconer (psg-integration, with fam_impute) not installed")

TOL = 2e-5          # Falconer's single-precision products against float64


@pytest.fixture(scope="module")
def pop():
    p = small_population(n=300, sites=240, demes=1, traits=simple_arch(n_causal=60),
                         mating=psg.Mating(offspring=psg.Offspring.poisson()), seed=21)
    return p.run(4)


@pytest.fixture(scope="module")
def sparse(pop):
    """The last two generations, with the last one fully genotyped and half of the one before."""
    c = pop.cohort(generations=[-2, -1])
    rng = np.random.default_rng(0)
    g = np.asarray(pop.individuals.generation)[c.idx]
    return c.where((g == g.max()) | (rng.random(c.n) < 0.5))


# -- the rule on built-in methods (no Falconer needed for the opt-out) -----------------------------

def test_default_threshold_is_falconers():
    assert RDR_MIN_THETA_PERP == 0.02
    if falconer_available():
        from falconer.fam_impute import RDR_MIN_THETA_PERP as theirs
        assert RDR_MIN_THETA_PERP == theirs


def test_every_imputation_records_theta_perp_and_source(pop):
    c = pop.cohort()
    for method, theta in (("freq", 0.0), ("pcs", 0.0)):
        r = c.impute_parental(method, n_pcs=3) if method == "pcs" else c.impute_parental(method)
        assert r.theta_perp.shape == (c.n,) and (r.theta_perp == theta).all()
        assert set(r.source) == {method}
    r = c.impute_parental("sibs")
    fam = c.family("sibship")
    _, inv, cnt = np.unique(fam, return_inverse=True, return_counts=True)
    single = (fam < 0) | (cnt[inv] == 1)
    assert (r.theta_perp[single] == 0).all() and np.isnan(r.theta_perp[~single]).all()


def test_callable_theta_perp_is_optional(pop):
    c = pop.cohort()
    x = c.view().dosages().astype(float)

    def plain(cohort, sites):
        return x[:, sites] + 1.0

    def informed(cohort, sites):
        return {"g_par": x[:, sites] + 1.0, "theta_perp": np.linspace(0, 1, cohort.n)}

    sites = np.arange(0, 240, 2)
    assert np.isnan(c.impute_parental(plain, sites=sites).theta_perp).all()
    r = c.impute_parental(informed, sites=sites)
    np.testing.assert_allclose(r.theta_perp, np.linspace(0, 1, c.n))
    assert set(r.source) == {"informed"}
    with pytest.raises(ValueError, match="theta_perp must have one entry per member"):
        c.impute_parental(lambda co, s: {"g_par": x[:, s], "theta_perp": np.zeros(3)}, sites=sites)


@needs_falconer
def test_lone_probands_are_left_out_by_default(pop, caplog):
    c = pop.cohort()
    r = c.impute_parental("freq")
    with caplog.at_level(logging.INFO, logger="popstatgensim.cohort.cohort"):
        with pytest.raises(ValueError, match=f"{c.n} of {c.n} imputed probands.*left out: freq {c.n}"):
            c.rdr_grms(imputed=r)
    assert f"freq {c.n}" in caplog.text
    flt = r.diagnostics["rdr_filter"]
    assert flt["n_excluded"] == c.n and flt["excluded_by_source"] == {"freq": c.n}
    assert "keep" not in flt
    r.to_dict()                                                  # still plain JSON


@pytest.mark.parametrize("backend", ["native", "falconer"])
def test_opt_out_keeps_everyone_and_needs_no_threshold(pop, backend):
    if backend == "falconer" and not falconer_available():
        pytest.skip("Falconer is not installed")
    c = pop.cohort()
    r = c.impute_parental("freq")
    kept, mats = c.rdr_grms(imputed=r, min_theta_perp=None, backend=backend)
    assert kept.n == c.n and [m.label for m in mats] == ["o", "p", "op"]
    np.testing.assert_array_equal(kept.idx, c.idx)
    np.testing.assert_array_equal(mats[0].individuals, c.idx)
    assert r.diagnostics["rdr_filter"]["n_excluded"] == 0
    # frequency-only parents: R_pp is a function of the proband's own genotype (rank-one-ish
    # copy of R_oo), which is exactly why the rule leaves them out
    Koo, Kpp = mats[0].K, mats[1].K
    assert np.corrcoef(Koo.ravel(), Kpp.ravel())[0, 1] > 0.99


@pytest.mark.skipif(not falconer_available(), reason="Falconer is not installed")
def test_sibs_leaves_out_members_without_a_sibling(pop):
    c = pop.cohort()
    r = c.impute_parental("sibs")
    kept, mats = c.rdr_grms(imputed=r)
    assert kept.n == int(np.isnan(r.theta_perp).sum())
    flt = r.diagnostics["rdr_filter"]
    assert flt["excluded_by_source"] == {"sibs": c.n - kept.n}
    assert flt["n_unknown"] == kept.n                          # theta_perp unknown: kept
    assert mats[0].K.shape == (kept.n, kept.n)


# -- the same matrices as Falconer's own path ----------------------------------------------------

@needs_falconer
def test_trios_equal_the_true_parent_matrices(sparse):
    r = sparse.impute_parental("falconer:observed")
    kept, mats = sparse.rdr_grms(imputed=r)
    covered = np.isfinite(r.g_par).any(axis=1)                   # both parents genotyped here
    assert (r.theta_perp[covered] == 1).all()
    np.testing.assert_array_equal(kept.idx, sparse.idx[covered])
    ref_cohort, ref = sparse.subset(covered).rdr_grms(backend="native")    # true parents, same rows
    np.testing.assert_array_equal(kept.idx, ref_cohort.idx)
    for a, b in zip(mats, ref):
        np.testing.assert_allclose(a.K, b.K, atol=TOL)
        assert a.n_sites == b.n_sites and a.label == b.label


@needs_falconer
def test_mixed_cascade_matches_falconers_rdr_path(sparse):
    """The probands kept, the count by method and the matrices equal falconer's own rdr_args."""
    fg = pytest.importorskip("falconer.grm")
    r = sparse.impute_parental("falconer:best")
    res = r.detail
    assert len(set(r.source) - {""}) > 1                       # several methods in one cascade
    kept, mats = sparse.rdr_grms(imputed=r)
    ours = r.diagnostics["rdr_filter"]
    theirs = res.rdr_filter(RDR_MIN_THETA_PERP)
    assert ours["excluded_by_source"] == theirs["excluded_by_source"]
    assert ours["n_excluded"] == theirs["n_excluded"] > 0
    assert ours["n_kept"] == theirs["n_kept"] == kept.n
    np.testing.assert_array_equal(kept.idx, sparse.idx[res.individuals[theirs["keep"]]])
    ref = fg.rdr((sparse.view(r.sites).packed_bed(), sparse.n), **res.rdr_args())
    assert ref.individuals.size == kept.n
    for k, m in enumerate(mats):
        np.testing.assert_allclose(m.K, _dense(ref, k, np.dtype(float)), atol=TOL)


@needs_falconer
def test_threshold_controls_who_is_left_out(sparse):
    r = sparse.impute_parental("falconer:best")
    n = {}
    for t in (None, 0.0, 0.02, 0.1, 0.5):
        kept, _ = sparse.rdr_grms(imputed=r, min_theta_perp=t)
        n[t] = kept.n
        flt = r.diagnostics["rdr_filter"]
        assert flt["min_theta_perp"] == t and flt["n_kept"] == kept.n
    assert n[None] >= n[0.0] >= n[0.02] >= n[0.1] >= n[0.5] > 0
    assert n[None] > n[0.02]
    kept, _ = sparse.rdr_grms(imputed=r, min_theta_perp=0.02)
    tp = r.theta_perp[np.searchsorted(sparse.idx, kept.idx)]   # sparse.idx is ascending
    assert (np.isnan(tp) | (tp >= 0.02)).all()


@needs_falconer
def test_missing_theta_perp_is_kept(sparse):
    """D-0068: a proband with no theta_perp is kept (and counted), as in Falconer."""
    r = sparse.impute_parental("falconer:best")
    r.theta_perp = r.theta_perp.copy()
    covered = np.isfinite(r.g_par).any(axis=1)
    r.theta_perp[covered] = np.nan
    kept, _ = sparse.rdr_grms(imputed=r)
    assert kept.n == int(covered.sum())
    assert r.diagnostics["rdr_filter"]["n_unknown"] == kept.n
    assert "no theta_perp kept" in r.rdr_filter()["message"]


# -- the matrices and the guards -------------------------------------------------------------------

@pytest.mark.skipif(not falconer_available(), reason="Falconer is not installed")
def test_sums_backends_agree_and_equal_the_parent_matrices_for_true_sums(pop):
    c = pop.cohort()
    kept, mo, fa = c.with_parents()
    store = pop.genome
    g = (GenotypeView(store, mo).dosages().astype(float) + GenotypeView(store, fa).dosages())
    a = rdr_grms_from_sums(kept.genotypes, g)
    b = rdr_grms_from_sums(kept.genotypes, g, backend="native")
    ref = rdr_grms(kept.genotypes, GenotypeView(store, mo), GenotypeView(store, fa), backend="native")
    for x, y, z in zip(a, b, ref):
        np.testing.assert_allclose(x.K, y.K, atol=TOL)
        np.testing.assert_allclose(y.K, z.K, atol=1e-10)         # same standardization exactly
        assert x.n_sites == y.n_sites == z.n_sites
    assert rdr_grms_from_sums(kept.genotypes, g, backend="native", dtype=np.float32)[0].K.dtype == np.float32


def test_guards(pop):
    c = pop.cohort()
    r = c.impute_parental("freq")
    with pytest.raises(ValueError, match="not an imputation of this cohort"):
        c.subset(np.arange(10)).rdr_grms(imputed=r, min_theta_perp=None)
    bad = np.full_like(r.g_par, np.nan)
    with pytest.raises(ValueError, match="finite"):
        rdr_grms_from_sums(c.genotypes, bad, backend="native")
    with pytest.raises(ValueError, match="must have shape"):
        rdr_grms_from_sums(c.genotypes, r.g_par[:5], backend="native")
    empty = c.impute_parental(lambda co, s: np.full((co.n, len(s)), np.nan), sites=np.arange(20))
    with pytest.raises(Exception, match="covers no member"):
        c.rdr_grms(imputed=empty, min_theta_perp=None)


def test_true_parent_path_is_unchanged(pop):
    c = pop.cohort()
    kept, mats = c.rdr_grms(backend="native")
    kept2, mats2 = c.rdr_grms(imputed=None, backend="native")
    np.testing.assert_array_equal(kept.idx, kept2.idx)
    np.testing.assert_array_equal(mats[1].K, mats2[1].K)
