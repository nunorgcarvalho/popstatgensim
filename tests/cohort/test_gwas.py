"""gwas (design section 10): every design against an explicit least-squares fit per site."""

import numpy as np
import pytest
from helpers.cohort_data import small_pop

from popstatgensim.cohort.genotypes import GenotypeView
from popstatgensim.cohort.gwas import gwas_arrays
from popstatgensim.core import OptionalDependencyError
from helpers.populations import falconer_available

needs_falconer = pytest.mark.skipif(not falconer_available(), reason="Falconer is not installed")


@pytest.fixture(params=["native", pytest.param("falconer", marks=needs_falconer)])
def backend(request):
    """The explicit-least-squares tests below run on both backends."""
    return request.param


@pytest.fixture(scope="module")
def pop():
    return small_pop(seed=11, m=60, n_chrom=2, families=30, kids=3)


@pytest.fixture(scope="module")
def data(pop):
    ind = pop.last(1)                                  # 90 offspring in 30 sibships
    view = GenotypeView(pop.store, ind)
    rng = np.random.default_rng(4)
    x = view.dosages().astype(float)
    C = np.column_stack([rng.standard_normal(ind.size), rng.integers(0, 2, ind.size)])
    Y = np.column_stack([x[:, :5] @ rng.standard_normal(5) + C @ [0.5, -1.0]
                         + rng.standard_normal(ind.size),
                         rng.standard_normal(ind.size)])
    return view, x, C, Y


def ols(D, y, j):
    """Coefficient j of y on design D, its se, and the full covariance."""
    XtX = D.T @ D
    if np.linalg.matrix_rank(XtX) < D.shape[1]:
        return np.nan, np.nan, None
    b = np.linalg.solve(XtX, D.T @ y)
    r = y - D @ b
    s2 = r @ r / (D.shape[0] - D.shape[1])
    V = s2 * np.linalg.inv(XtX)
    return b[j], np.sqrt(V[j, j]), V


def test_population_with_covariates(data, backend):
    view, x, C, Y = data
    res = gwas_arrays(view, Y, covariates=C, block_size=7, backend=backend)
    n = view.n
    for t in range(2):
        for j in range(view.m):
            D = np.column_stack([np.ones(n), C, x[:, j]])
            b, se, _ = ols(D, Y[:, t], 3)
            if np.isnan(b):
                assert np.isnan(res["beta"][j, t])
                continue
            np.testing.assert_allclose(res["beta"][j, t], b, rtol=1e-9, atol=1e-12)
            np.testing.assert_allclose(res["se"][j, t], se, rtol=1e-9)
    np.testing.assert_allclose(res["freq"], x.mean(0) / 2)
    assert res["n_used"] == n and res["df"] == n - 4


def test_population_no_covariates_and_1d(data, backend):
    view, x, _, Y = data
    res = gwas_arrays(view, Y[:, 0], backend=backend)
    for j in range(0, view.m, 7):
        D = np.column_stack([np.ones(view.n), x[:, j]])
        b, se, _ = ols(D, Y[:, 0], 1)
        np.testing.assert_allclose(res["beta"][j, 0], b, rtol=1e-9)
        np.testing.assert_allclose(res["se"][j, 0], se, rtol=1e-9)


def test_redundant_covariate_is_dropped(data, backend):
    view, _, C, Y = data
    a = gwas_arrays(view, Y, covariates=C, backend=backend)
    b = gwas_arrays(view, Y, covariates=np.column_stack([C, np.ones(view.n), 2 * C[:, 0]]),
                    backend=backend)
    np.testing.assert_allclose(a["beta"], b["beta"], rtol=1e-8)
    np.testing.assert_allclose(a["se"], b["se"], rtol=1e-8)


def test_sib_difference(pop, data, backend):
    view, x, C, Y = data
    fam = pop.family[view.individuals].copy()
    fam[:2] = -1                                       # unlabeled rows are dropped
    fam[2] = 10_000                                    # a singleton family is dropped
    res = gwas_arrays(view, Y, covariates=C, design="sib_difference", family=fam, block_size=9,
                      backend=backend)
    keep = np.flatnonzero(fam >= 0)
    keep = keep[np.isin(fam[keep], np.unique(fam[keep], return_counts=True)[0][
        np.unique(fam[keep], return_counts=True)[1] >= 2])]
    labels, gid = np.unique(fam[keep], return_inverse=True)
    dummies = np.eye(labels.size)[gid]
    assert res["n_used"] == keep.size
    for t in range(2):
        for j in range(view.m):
            D = np.column_stack([dummies, C[keep], x[keep, j]])
            b, se, _ = ols(D, Y[keep, t], D.shape[1] - 1)
            if np.isnan(b):
                assert np.isnan(res["beta"][j, t])
                continue
            np.testing.assert_allclose(res["beta"][j, t], b, rtol=1e-8, atol=1e-12)
            np.testing.assert_allclose(res["se"][j, t], se, rtol=1e-8)
    np.testing.assert_allclose(res["freq"], x[keep].mean(0) / 2)


def test_sib_pairs_equal_difference_regression(pop, backend):
    """Families of two: the deviation regression is the regression of differences."""
    p2 = small_pop(seed=12, m=20, n_chrom=1, morgans=1.0, families=25, kids=2)
    ind = p2.last(1)
    v = GenotypeView(p2.store, ind)
    x = v.dosages().astype(float)
    y = np.random.default_rng(0).standard_normal(ind.size)
    res = gwas_arrays(v, y, design="sib_difference", family=p2.family[ind],
                      backend=backend)
    dx, dy = x[0::2] - x[1::2], y[0::2] - y[1::2]
    for j in range(v.m):
        if np.all(dx[:, j] == 0):
            continue
        b = dx[:, j] @ dy / (dx[:, j] @ dx[:, j])
        r = dy - b * dx[:, j]
        se = np.sqrt(r @ r / (dx.shape[0] - 1) / (dx[:, j] @ dx[:, j]))
        np.testing.assert_allclose(res["beta"][j, 0], b, rtol=1e-9)
        np.testing.assert_allclose(res["se"][j, 0], se, rtol=1e-9)


def test_trio_joint_fit(pop, data, backend):
    view, x, C, Y = data
    mo = GenotypeView(pop.store, pop.mother[view.individuals])
    fa = GenotypeView(pop.store, pop.father[view.individuals])
    xp = mo.dosages().astype(float) + fa.dosages().astype(float)
    res = gwas_arrays(view, Y, covariates=C, design="trio", mother=mo, father=fa, block_size=11,
                      backend=backend)
    n = view.n
    assert res["df"] == n - 5
    checked = 0
    for t in range(2):
        for j in range(view.m):
            D = np.column_stack([np.ones(n), C, x[:, j], xp[:, j]])
            b, se, V = ols(D, Y[:, t], 3)
            if V is None:
                assert np.isnan(res["beta"][j, t])
                continue
            bp = np.linalg.solve(D.T @ D, D.T @ Y[:, t])[4]
            np.testing.assert_allclose(res["beta"][j, t], b, rtol=1e-8, atol=1e-12)
            np.testing.assert_allclose(res["se"][j, t], se, rtol=1e-8)
            np.testing.assert_allclose(res["beta_parental"][j, t], bp, rtol=1e-8, atol=1e-12)
            np.testing.assert_allclose(res["se_parental"][j, t], np.sqrt(V[4, 4]), rtol=1e-8)
            np.testing.assert_allclose(res["cov"][j, t], V[3, 4], rtol=1e-7, atol=1e-14)
            checked += 1
    assert checked > view.m


def test_validation(data, backend):
    view, _, _, Y = data
    with pytest.raises(ValueError):
        gwas_arrays(view, Y, design="nope", backend=backend)
    with pytest.raises(ValueError):
        gwas_arrays(view, Y, design="sib_difference", backend=backend)
    with pytest.raises(ValueError):
        gwas_arrays(view, Y, design="trio", backend=backend)
    bad = Y.copy()
    bad[0, 0] = np.nan
    with pytest.raises(ValueError):
        gwas_arrays(view, bad, backend=backend)
    with pytest.raises(ValueError):
        gwas_arrays(view, Y[:-1], backend=backend)


def _same(a, b, keys):
    """Two result dicts agree: same undefined sites, values to numerical precision."""
    for k in keys:
        np.testing.assert_array_equal(np.isnan(a[k]), np.isnan(b[k]), err_msg=k)
        np.testing.assert_allclose(a[k], b[k], rtol=1e-9, atol=1e-12, equal_nan=True, err_msg=k)
    assert a["n_used"] == b["n_used"] and a["df"] == b["df"]


@needs_falconer
@pytest.mark.parametrize("design", ["population", "sib_difference", "trio"])
def test_backends_agree(pop, data, design):
    """Falconer's kernel on packed genotypes reproduces the native numpy pass, per design."""
    view, _, C, Y = data
    kw = {}
    if design == "sib_difference":
        fam = pop.family[view.individuals].copy()
        fam[:2] = -1
        fam[2] = 10_000
        kw = dict(family=fam)
    elif design == "trio":
        kw = dict(mother=GenotypeView(pop.store, pop.mother[view.individuals]),
                  father=GenotypeView(pop.store, pop.father[view.individuals]))
    a = gwas_arrays(view, Y, covariates=C, design=design, backend="native", **kw)
    b = gwas_arrays(view, Y, covariates=C, design=design, backend="falconer", n_threads=2, **kw)
    keys = ["beta", "se", "freq"] + (["beta_parental", "se_parental", "cov"] if design == "trio" else [])
    _same(a, b, keys)
    c = gwas_arrays(view, Y[:, 0], design=design, backend="falconer", **kw)   # no covariates, 1 trait
    d = gwas_arrays(view, Y[:, 0], design=design, backend="native", **kw)
    _same(c, d, keys)


@needs_falconer
@pytest.mark.parametrize("design", ["population", "trio"])
def test_backends_agree_on_undefined_sites(pop, data, design):
    """A few individuals leave sites without variation: both backends report the same ones as NaN."""
    view, _, _, Y = data
    rows = np.arange(10)
    v = view.subset(individuals=rows)
    kw = {}
    if design == "trio":
        kw = dict(mother=GenotypeView(pop.store, pop.mother[v.individuals]),
                  father=GenotypeView(pop.store, pop.father[v.individuals]))
    a = gwas_arrays(v, Y[rows], design=design, backend="native", **kw)
    b = gwas_arrays(v, Y[rows], design=design, backend="falconer", **kw)
    assert np.isnan(a["beta"]).any()
    _same(a, b, ["beta", "se", "freq"] + (["beta_parental", "se_parental", "cov"] if design == "trio" else []))


def test_backend_argument_and_missing_falconer(data, monkeypatch):
    view, _, _, Y = data
    with pytest.raises(ValueError, match="backend"):
        gwas_arrays(view, Y, backend="plink")
    monkeypatch.setitem(__import__("sys").modules, "falconer", None)     # as if not installed
    with pytest.raises(OptionalDependencyError, match="Falconer"):
        gwas_arrays(view, Y)                                             # the default needs it
    assert gwas_arrays(view, Y, backend="native")["beta"].shape == (view.m, 2)
