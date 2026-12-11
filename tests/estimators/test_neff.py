"""Effective sample sizes of the GWAS and RDR outputs: every number is falconer.fam_impute.neff's,
the inputs are the fits' own, and the truth plug-in (true parents) has theta_perp = 1."""

from __future__ import annotations

import logging
import sys

import numpy as np
import pytest
from helpers.cohort_data import small_pop
from helpers.native_reference import gwas_arrays_native
from helpers.populations import falconer_available, small_population

import popstatgensim as psg
from popstatgensim.cohort.genotypes import GenotypeView
from popstatgensim.cohort.gwas import TrioSumStats, gwas, gwas_arrays
from popstatgensim.cohort.impute import RDR_MIN_THETA_PERP, TRUTH_OMEGA, TRUTH_THETA_PERP
from popstatgensim.core import OptionalDependencyError
from popstatgensim.estimators import _neff


def _neff_installed() -> bool:
    return falconer_available() and _neff.available()


needs_neff = pytest.mark.skipif(not _neff_installed(),
                                reason="Falconer with fam_impute.neff is not installed")


@pytest.fixture(params=["native", pytest.param("falconer", marks=needs_neff)])
def gwas_fn(request):
    """The numpy reference and Falconer's kernel."""
    return gwas_arrays_native if request.param == "native" else gwas_arrays


@pytest.fixture(scope="module")
def nf():
    if not _neff_installed():
        pytest.skip("Falconer with fam_impute.neff is not installed")
    return _neff.neff_module()


@pytest.fixture(scope="module")
def gpop():
    return small_pop(seed=11, m=60, n_chrom=2, families=30, kids=3)


@pytest.fixture(scope="module")
def data(gpop):
    ind = gpop.last(1)                                 # 90 offspring in 30 sibships
    view = GenotypeView(gpop.store, ind)
    rng = np.random.default_rng(4)
    x = view.dosages().astype(float)
    C = np.column_stack([rng.standard_normal(ind.size), rng.integers(0, 2, ind.size)])
    Y = np.column_stack([x[:, :5] @ rng.standard_normal(5) + C @ [0.5, -1.0]
                         + rng.standard_normal(ind.size),
                         rng.standard_normal(ind.size)])
    mo = GenotypeView(gpop.store, gpop.mother[ind])
    fa = GenotypeView(gpop.store, gpop.father[ind])
    return view, x, C, Y, mo, fa


def _ols(D, y):
    """Coefficients, residual variance and (X'X)^-1, or None when D is rank deficient."""
    XtX = D.T @ D
    if np.linalg.matrix_rank(XtX) < D.shape[1]:
        return None
    b = np.linalg.solve(XtX, D.T @ y)
    r = y - D @ b
    return b, r @ r / (D.shape[0] - D.shape[1]), np.linalg.inv(XtX)


# -- GWAS ---------------------------------------------------------------------------------------

def test_sigma2_is_the_residual_variance_of_each_fit(data, gwas_fn):
    """sigma2, recovered from the estimates as y'My / (df + W), is the OLS residual variance."""
    view, x, C, Y, mo, fa = data
    xp = mo.dosages().astype(float) + fa.dosages().astype(float)
    tri = gwas_fn(view, Y, covariates=C, design="trio", mother=mo, father=fa, neff=False)
    pop_ = gwas_fn(view, Y, covariates=C, neff=False)
    n = view.n
    checked = 0
    for j in range(0, view.m, 3):
        for t in range(2):
            fit = _ols(np.column_stack([np.ones(n), C, x[:, j], xp[:, j]]), Y[:, t])
            if fit is not None:
                np.testing.assert_allclose(tri["sigma2"][j, t], fit[1], rtol=1e-9)
                checked += 1
            fit = _ols(np.column_stack([np.ones(n), C, x[:, j]]), Y[:, t])
            if fit is not None:
                np.testing.assert_allclose(pop_["sigma2"][j, t], fit[1], rtol=1e-9)
    assert checked > 10
    assert "neff_dir" not in tri and "neff_summary" not in tri         # neff=False


@needs_neff
def test_trio_columns_are_falconers_functions(data, gwas_fn, nf):
    view, x, C, Y, mo, fa = data
    res = gwas_fn(view, Y, covariates=C, design="trio", mother=mo, father=fa)
    f, s2 = res["freq"][:, None], res["sigma2"]
    se_pop = np.sqrt(res["se"] ** 2 + res["se_parental"] ** 2 + 2 * res["cov"])
    np.testing.assert_allclose(res["neff_dir"], nf.neff_from_se(res["se"], f, s2, "delta"))
    np.testing.assert_allclose(res["neff_ntc"], nf.neff_from_se(res["se_parental"], f, s2, "alpha"))
    np.testing.assert_allclose(res["neff_pop"], nf.neff_from_se(se_pop, f, s2, "beta"))
    var_y = Y.var(axis=0, ddof=1)
    np.testing.assert_allclose(res["neff_dir_tan"],
                               nf.to_tan(res["neff_dir"], "delta", var_y[None, :], s2))
    # the truth plug-in: every offspring has theta_perp = 1, so the a-priori value is N
    n = res["n_used"]
    pred = nf.neff_direct(np.ones(n))
    np.testing.assert_allclose(res["neff_dir_pred"], pred["delta"])
    assert pred["delta"] == pytest.approx(n) and pred["Theta"] == pytest.approx(n)
    # independently of Falconer: 2 / (V [(X'X)^-1]_gg), the design's information on delta
    xp = mo.dosages().astype(float) + fa.dosages().astype(float)
    V = 2 * res["freq"] * (1 - res["freq"])
    for j in range(0, view.m, 5):
        fit = _ols(np.column_stack([np.ones(n), C, x[:, j], xp[:, j]]), Y[:, 0])
        if fit is None:
            assert np.isnan(res["neff_dir"][j, 0])
            continue
        inv = fit[2]
        np.testing.assert_allclose(res["neff_dir"][j, 0], 2 / (V[j] * inv[3, 3]), rtol=1e-8)
        np.testing.assert_allclose(res["neff_ntc"][j, 0], 1 / (V[j] * inv[4, 4]), rtol=1e-8)
        c = np.array([0, 0, 0, 1, 1.0])
        np.testing.assert_allclose(res["neff_pop"][j, 0], 1 / (V[j] * c @ inv @ c), rtol=1e-8)
        # Tan et al.: sigma_y^2 / (V Var(delta_hat))
        np.testing.assert_allclose(res["neff_dir_tan"][j, 0],
                                   var_y[0] / (V[j] * fit[1] * inv[3, 3]), rtol=1e-8)
    # one summary per trait, falconer's summarize and log_line
    for t, s in enumerate(res["neff_summary"]):
        assert s["estimator"] == "pooled_m1" and s["unit"] == "trio" and s["r"] == 0.0
        assert s["N"] == n and s["Theta"] == pytest.approx(n)
        sm = nf.summarize(res["neff_dir"][:, t])
        assert s["median"]["neff_dir"] == sm["median"]
        assert s["harmonic_mean"]["neff_dir"] == sm["harmonic_mean"]
        assert s["ratio"] == pytest.approx(sm["median"] / n)
        head = nf.log_line({"delta": sm["median"], "alpha": s["median"]["neff_ntc"],
                            "beta": s["median"]["neff_pop"], "N": n}, pred=pred["delta"])
        assert s["log"].startswith(head + "; median over ")
        assert s["qc_flag"] == (abs(s["ratio"] - 1) > _neff.PRED_QC_TOL)


@needs_neff
def test_sib_difference_columns(gpop, data, gwas_fn, nf):
    view, x, C, Y, _, _ = data
    fam = gpop.family[view.individuals].copy()
    fam[:2] = -1                                       # unlabeled rows are dropped
    fam[2] = 10_000                                    # a singleton family is dropped
    res = gwas_fn(view, Y, covariates=C, design="sib_difference", family=fam)
    labels, sizes = np.unique(fam[fam >= 0], return_counts=True)
    sizes = sizes[sizes >= 2]
    assert res["n_used"] == sizes.sum()
    pred = nf.neff_sibdiff(sizes)
    assert pred == pytest.approx((sizes - 1).sum())
    np.testing.assert_allclose(res["neff_dir_pred"], pred)
    np.testing.assert_allclose(res["neff_dir"], nf.neff_from_se(res["se"], res["freq"][:, None],
                                                                res["sigma2"], "delta"))
    assert {"neff_ntc", "neff_pop"}.isdisjoint(res)
    s = res["neff_summary"][0]
    assert s["estimator"] == "sibdiff" and s["Theta"] is None and s["pred"] == {"delta": pred}
    assert s["log"].startswith("N_eff (trio units) direct ") and "[pred " in s["log"]


@needs_neff
def test_population_column(data, gwas_fn, nf):
    view, _, C, Y, _, _ = data
    res = gwas_fn(view, Y, covariates=C)
    np.testing.assert_allclose(res["neff_pop"], nf.neff_from_se(res["se"], res["freq"][:, None],
                                                                res["sigma2"], "beta"))
    assert set(_neff.GWAS_COLUMNS["population"]) == {k for k in res if k.startswith("neff_")
                                                      and k != "neff_summary"}
    assert res["neff_summary"][0]["log"].startswith("N_eff (trio units) population ")


@needs_neff
def test_backends_agree_on_the_columns(data):
    view, _, C, Y, mo, fa = data
    kw = dict(covariates=C, design="trio", mother=mo, father=fa)
    a = gwas_arrays_native(view, Y, **kw)
    b = gwas_arrays(view, Y, n_threads=2, **kw)
    for k in ("sigma2",) + _neff.GWAS_COLUMNS["trio"]:
        np.testing.assert_allclose(a[k], b[k], rtol=1e-8, equal_nan=True, err_msg=k)


@needs_neff
def test_trio_sumstats_carry_the_columns_and_log_one_line(data, caplog):
    view, _, C, Y, mo, fa = data
    with caplog.at_level(logging.INFO, logger="popstatgensim.cohort.gwas"):
        out = gwas(view, Y, covariates=C, design="trio", mother=mo, father=fa,
                   trait=["a", "b"])
    lines = [r.getMessage() for r in caplog.records if "N_eff" in r.getMessage()]
    assert len(lines) == 2 and lines[0].startswith("gwas a (trio): N_eff (trio units) direct ")
    ref = gwas_arrays(view, Y, covariates=C, design="trio", mother=mo, father=fa)
    for t, r in enumerate(out):
        assert isinstance(r, TrioSumStats)
        for c in _neff.GWAS_COLUMNS["trio"]:
            np.testing.assert_allclose(getattr(r, c), ref[c][:, t], err_msg=c)
        assert r.neff_summary["log"] == ref["neff_summary"][t]["log"]
    bare = gwas(view, Y[:, 0], design="trio", mother=mo, father=fa, neff=False)
    assert bare.neff_dir is None and bare.neff_summary is None


def test_without_falconer_the_reference_gwas_has_no_columns(data, monkeypatch):
    view, _, _, Y, mo, fa = data
    monkeypatch.setitem(sys.modules, "falconer", None)                  # as if not installed
    res = gwas_arrays_native(view, Y, design="trio", mother=mo, father=fa)
    assert "sigma2" in res and "neff_dir" not in res
    with pytest.raises(OptionalDependencyError, match="Falconer"):
        gwas_arrays_native(view, Y, design="trio", mother=mo, father=fa, neff=True)


# -- the truth plug-in and RDR -------------------------------------------------------------------

def test_truth_constants_are_falconers(nf):
    assert TRUTH_THETA_PERP == 1.0
    np.testing.assert_array_equal(np.array(TRUTH_OMEGA), nf.OMEGA["trio"])
    assert nf.theta_perp_from_omega(np.array(TRUTH_OMEGA)) == pytest.approx(TRUTH_THETA_PERP)
    np.testing.assert_array_equal(_neff.truth_theta_perp(3), np.ones(3))


@pytest.fixture(scope="module")
def rpop():
    arch = psg.Architecture()
    arch.trait("z", psg.Additive(var=0.4, n_causal=200), psg.ParentalGenetic(var=0.2, n_causal=200),
               psg.Noise(var=0.4))
    p = small_population(n=200, sites=600, demes=1, traits=arch,
                         mating=psg.Mating(offspring=psg.Offspring.poisson()), seed=31)
    return p.run(3)


@pytest.fixture(scope="module")
def sparse(rpop):
    """The last two generations, the last fully genotyped and half of the one before (so some
    probands have both parents, some only siblings)."""
    c = rpop.cohort(generations=[-2, -1])
    rng = np.random.default_rng(1)
    g = np.asarray(rpop.individuals.generation)[c.idx]
    return c.where((g == g.max()) | (rng.random(c.n) < 0.5))


def test_truth_imputation_is_the_true_parents(rpop):
    c = rpop.cohort(generations=[0, 1])                 # founders have no parents
    r = c.impute_parental("truth")
    kept, _, _ = c.with_parents()
    covered = np.isfinite(r.g_par).any(axis=1)
    assert 0 < covered.sum() == kept.n < c.n
    np.testing.assert_array_equal(r.theta_perp[covered], 1.0)
    assert np.isnan(r.theta_perp[~covered]).all()
    assert set(r.source[covered]) == {"truth"} and set(r.source[~covered]) == {""}
    assert r.error["rmse"] == 0.0 and r.error["coverage"] == 1.0
    assert r.diagnostics["theta_perp"] == 1.0


@needs_neff
def test_rdr_with_true_parents_reports_the_trio_value(sparse, nf):
    from popstatgensim.estimators import he

    res = he(sparse, "z", components="rdr")
    n = res.diagnostics["n_used_cohort"]
    d = res.diagnostics["neff"]
    ref = nf.neff_rdr(np.ones(n), ncomp=3)
    assert d["available"] and d["unit"] == "trio" and d["model"] == "null" and d["ncomp"] == 3
    assert d["N"] == n and d["Theta"] == n
    for c in ("v_o", "v_p", "c"):
        assert d["neff"][c] == pytest.approx(ref[c]["neff"]) == pytest.approx(n)
    assert d["labels"] == {"v_o": "o", "v_p": "p", "c": "op"}
    assert res.messages[-1] == d["log"]
    assert d["log"].startswith("N_eff (trio units, null) v_p ")
    # the truth plug-in as an imputation gives the same fit (to the matrices' single precision)
    # and the same N_eff
    t = he(sparse, "z", components="rdr", imputed=sparse.impute_parental("truth"))
    assert t.diagnostics["neff"]["neff"] == pytest.approx(d["neff"])
    for k, (est, se) in res.params.items():
        assert t.params[k][0] == pytest.approx(est, abs=5e-3, nan_ok=True)


@needs_neff
def test_rdr_with_imputed_parents_uses_their_theta_perp(sparse, nf):
    from popstatgensim.estimators import greml
    from popstatgensim.estimators._cohort import rdr_theta_perp

    r = sparse.impute_parental("falconer:best")
    res = greml(sparse, "z", components="rdr", imputed=r)
    kept, _ = sparse.rdr_grms(imputed=r)
    tp = rdr_theta_perp(kept, r)
    assert tp.shape == (kept.n,) and np.isfinite(tp).all() and (tp >= RDR_MIN_THETA_PERP).all()
    ref = nf.neff_rdr(tp, ncomp=3)
    d = res.diagnostics["neff"]
    assert d["N"] == kept.n and d["Theta"] == pytest.approx(tp.sum())
    for c in ("v_o", "v_p", "c"):
        assert d["neff"][c] == pytest.approx(ref[c]["neff"])
    assert d["neff"]["v_p"] < kept.n                          # imputed parents count less
    assert res.messages[0].startswith("RDR:") and res.messages[-1] == d["log"]


@needs_neff
def test_rdr_array_call_and_unavailable_cases(sparse, nf):
    from popstatgensim.estimators import rdr

    kept, mats = sparse.rdr_grms()
    y = kept.phenotype("z")
    assert "neff" not in rdr(y, mats, method="he").diagnostics          # no theta_perp given
    tp = np.linspace(0.2, 1.0, kept.n)
    d = rdr(y, mats, method="he", theta_perp=tp).diagnostics["neff"]
    ref = nf.neff_rdr(tp, ncomp=3)
    assert d["neff"]["v_p"] == pytest.approx(ref["v_p"]["neff"])
    two = rdr(y, mats[:2], method="he", theta_perp=tp, direct=[0], nondirect=[1])
    assert two.diagnostics["neff"]["ncomp"] == 2
    assert two.diagnostics["neff"]["neff"]["v_p"] == pytest.approx(nf.neff_rdr(tp, ncomp=2)["v_p"]["neff"])
    # missing phenotypes drop the same individuals from theta_perp
    y2 = y.copy()
    y2[:5] = np.nan
    d2 = rdr(y2, mats, method="he", theta_perp=tp).diagnostics["neff"]
    assert d2["N"] == kept.n - 5
    assert d2["neff"]["v_p"] == pytest.approx(nf.neff_rdr(tp[5:], ncomp=3)["v_p"]["neff"])
    with pytest.raises(ValueError, match="theta_perp"):
        rdr(y, mats, method="he", theta_perp=tp[:-1])
    # unknown or negative theta_perp: no number, the reason instead
    bad = tp.copy()
    bad[0] = np.nan
    d = rdr(y, mats, method="he", theta_perp=bad).diagnostics["neff"]
    assert not d["available"] and "no theta_perp" in d["reason"] and "not available" in d["log"]
    # a negative theta_perp counts as 0 (falconer warns with the count) and is reported
    bad[0] = -1.0
    with pytest.warns(RuntimeWarning):
        d = rdr(y, mats, method="he", theta_perp=bad).diagnostics["neff"]
    assert d["available"] and d["n_negative"] == 1


def test_rdr_neff_passes_a_fitted_value_through():
    """The NEFF-4 hook: once falconer.rdr.fit reports N_eff, it is used as is."""

    class Fit:
        neff = {"N": 100, "Theta": 50.0, "v_p": {"neff": 49.5}, "v_o": 60.0, "c": {"neff": 40.0},
                "other": 1}

    d = _neff.rdr_neff(None, 3, Fit())
    assert d["source"] == "falconer.rdr.fit" and d["available"]
    assert d["neff"] == {"v_p": 49.5, "v_o": 60.0, "c": 40.0}
    assert d["log"] == ("N_eff (trio units, null) v_p 50 v_o 60 c 40; N 100, Theta 50, per proband "
                        "0.495 (falconer.rdr.fit)")
    assert _neff.rdr_neff(None, 3, object()) is None
    assert _neff.rdr_neff(np.ones(3), 4) is None
