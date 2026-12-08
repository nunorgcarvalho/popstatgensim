"""The RDR fit goes through falconer.rdr.fit (estimators.rdr): one code path for greml / he with
components="rdr", the array form and the quantity records."""

from __future__ import annotations

import numpy as np
import pytest
from helpers.populations import falconer_available, small_population

import popstatgensim as psg
from popstatgensim import quantities as Q
from popstatgensim.estimators import greml, he, rdr

pytestmark = pytest.mark.skipif(not falconer_available(), reason="Falconer is not installed")


@pytest.fixture(scope="module")
def pop():
    arch = psg.Architecture()
    arch.trait("z", psg.Additive(var=0.4, n_causal=200), psg.ParentalGenetic(var=0.2, n_causal=200),
               psg.Noise(var=0.4))
    p = small_population(n=200, sites=800, demes=2, traits=arch,
                         mating=psg.Mating(offspring=psg.Offspring.poisson()), seed=7)
    return p.run(2)


@pytest.fixture(scope="module")
def trios(pop):
    c = pop.cohort(generations=[0, 1])
    kept, mats = c.rdr_grms()
    return c, kept, mats


def _same(a, b, rel=1e-8):
    assert set(b) <= set(a)
    for k in b:
        assert a[k] == pytest.approx(b[k], rel=rel, nan_ok=True), k


def test_rdr_is_falconer_rdr_fit(trios):
    import falconer.rdr

    _, kept, mats = trios
    y = kept.phenotype("z")
    # one thread on both sides: threaded BLAS rounds differently, and the check is to 1e-10
    res = rdr(y, mats, n_threads=1)
    raw = falconer.rdr.fit([g.K for g in mats], y, solver="direct", grm_names=["o", "p", "op"],
                           n_threads=1)
    assert isinstance(res.raw, falconer.rdr.RDRResult) and res.method == "greml"
    ref = {r.name: (r.estimate, r.se) for r in list(raw.fit.table()) + list(raw.table())}
    assert {"v_direct", "v_nondirect", "h2_direct", "h2_nondirect", "var[o]", "h2[o]",
            "beta[intercept]"} <= set(res.params) <= set(ref)
    _same(res.params, {k: ref[k] for k in res.params}, rel=1e-10)
    # without PCs the totals are the components
    assert res.estimate("v_direct") == pytest.approx(res.estimate("var[o]"))
    assert res.estimate("v_nondirect") == pytest.approx(res.estimate("var[p]") + res.estimate("var[op]"))
    assert not {"pc_var", "pc_direct", "pc_seg_direct"} & set(res.params)
    assert res.diagnostics["rdr_fit"] == {"pc_effect": "fixed", "n_pcs": 0, "n_direct_pcs": 0,
                                      "direct": ["o"], "nondirect": ["p", "op"]}


@pytest.mark.parametrize("fit,method", [(greml, "reml"), (he, "he")])
def test_cohort_form_runs_through_rdr_with_the_variance_components_unchanged(trios, fit, method):
    c, kept, mats = trios
    y = kept.phenotype("z")
    res = fit(c, "z", components="rdr")
    # the one path: the cohort form is rdr() on the cohort's matrices
    _same(res.params, rdr(y, mats, method=method).params, rel=1e-10)
    # and every estimate of the plain fit is as before the delegation
    _same(res.params, fit(y, mats).params)
    assert res.messages[0].startswith("rdr:") and res.diagnostics["rdr_fit"]["n_pcs"] == 0
    assert res.truth["v_direct"] == res.truth["var[o]"]
    assert res.truth["v_nondirect"] == pytest.approx(res.truth["var[p]"] + res.truth["var[op]"])


@pytest.mark.parametrize("fit", [greml, he])
def test_pcs_are_passed_apart_and_their_variance_goes_to_the_nondirect_total(trios, fit):
    """pc_set="proband": the probands' own PCs as pcs (the only set before pc_set existed)."""
    c, kept, mats = trios
    y = kept.phenotype("z")
    res = fit(c, "z", components="rdr", pcs=2, covariates="sex", pc_set="proband")
    # the variance components are those of the fit with the PCs merged into the covariates
    old = fit(y, mats, covariates=kept.design("sex", pcs=2))
    for k, v in old.params.items():
        if not k.startswith("beta["):
            assert res.params[k] == pytest.approx(v, rel=1e-8, nan_ok=True), k
    assert res.diagnostics["rdr_fit"]["n_pcs"] == 2
    pc = res.estimate("pc_var")
    assert np.isfinite(pc) and np.isfinite(res.estimate("pc_var_raw"))
    assert res.estimate("v_nondirect") == pytest.approx(
        res.estimate("var[p]") + res.estimate("var[op]") + pc)
    assert res.estimate("v_direct") == pytest.approx(res.estimate("var[o]"))
    if fit is greml:
        assert {"beta[pc1]", "beta[pc2]", "beta[x1]"} <= set(res.params)
    assert res.diagnostics["rdr"]["pc_set"] == "proband" and "pc_direct" not in res.params


def _reference_pcs(kept, k):
    """The PCs built by hand, as a real-data analysis would: Falconer's PCA of the probands and
    falconer.rdr.parental_pcs of the true parental sums."""
    import falconer.rdr

    from popstatgensim.cohort.genotypes import GenotypeView
    from popstatgensim.cohort.pca import falconer_pca

    _, mo, fa = kept.with_parents()
    store = kept.pop.genome
    S = GenotypeView(store, mo).dosages().astype(float) + GenotypeView(store, fa).dosages()
    pca = falconer_pca(kept.genotypes, k)
    return falconer.rdr.parental_pcs(pca, S), pca.scores


@pytest.mark.parametrize("fit,method", [(greml, "reml"), (he, "he")])
def test_both_pc_sets_are_the_default(trios, fit, method):
    """pcs=k alone fits the parents' PCs as pcs and the probands' as direct_pcs (D-0083)."""
    c, kept, mats = trios
    y = kept.phenotype("z")
    P, C = _reference_pcs(kept, 2)
    np.testing.assert_array_equal(C, kept.pca(2).scores)       # the same PCA as before
    res = fit(c, "z", components="rdr", pcs=2, covariates="sex")
    ref = rdr(y, mats, method=method, pcs=P, direct_pcs=C, covariates=kept.design("sex"))
    _same(res.params, ref.params, rel=1e-8)
    assert set(res.params) == set(ref.params)
    assert {"pc_direct", "pc_parental", "pc_cross", "pc_total", "pc_var"} <= set(res.params)
    assert res.estimate("v_direct") == pytest.approx(res.estimate("var[o]") + res.estimate("pc_direct"))
    assert res.estimate("v_nondirect") == pytest.approx(
        res.estimate("var[p]") + res.estimate("var[op]") + res.estimate("pc_var"))
    assert res.diagnostics["rdr_fit"]["n_pcs"] == res.diagnostics["rdr_fit"]["n_direct_pcs"] == 2
    assert res.diagnostics["rdr"] == {"parents": "true", "pc_set": "both"}
    # the same fit again: equal to rounding (with more than one thread Falconer's REML and HE
    # kernels sum per-thread partials in a timing-dependent order, about 1e-13; bitwise at one)
    again = fit(c, "z", components="rdr", pcs=2, covariates="sex", pc_set="both").params
    assert set(again) == set(res.params)
    _same(again, res.params, rel=1e-12)
    # the truth of the PC parts stays unfilled; v_direct's is the direct genetic variance
    assert not any(k.startswith("pc_") for k in res.truth)
    assert res.truth["v_direct"] == res.truth["var[o]"]
    if fit is greml:
        assert {"beta[pc1]", "beta[pc2]", "beta[dpc1]", "beta[dpc2]", "beta[x1]"} <= set(res.params)


def test_parental_pcs_follow_the_probands_along_ancestry(trios):
    """Between two demes a proband's PC1 is its mid-parent's plus a small segregation term."""
    _, kept, _ = trios
    P, C = _reference_pcs(kept, 2)
    assert np.corrcoef(P[:, 0], C[:, 0])[0, 1] > 0.9


@pytest.mark.parametrize("fit,method", [(greml, "reml"), (he, "he")])
def test_parental_pc_set(trios, fit, method):
    c, kept, mats = trios
    y = kept.phenotype("z")
    P, _ = _reference_pcs(kept, 3)
    res = fit(c, "z", components="rdr", pcs=3, pc_set="parental")
    _same(res.params, rdr(y, mats, method=method, pcs=P).params, rel=1e-8)
    assert "pc_direct" not in res.params and res.diagnostics["rdr_fit"]["n_direct_pcs"] == 0
    assert res.estimate("v_direct") == pytest.approx(res.estimate("var[o]"))
    assert res.diagnostics["rdr"]["pc_set"] == "parental"


def test_pc_set_goes_with_the_rdr_fit(trios):
    c, kept, mats = trios
    with pytest.raises(ValueError, match="pc_set must be one of"):
        greml(c, "z", components="rdr", pcs=2, pc_set="probands")
    with pytest.raises(ValueError, match="pc_set= is used with the RDR fit"):
        he(c, "z", components="snp", pcs=2, pc_set="both")
    with pytest.raises(ValueError, match="pc_set= is used with the RDR fit"):
        greml(c, "z", components=("rdr", "snp"), pc_set="parental")
    with pytest.raises(TypeError, match="pc_set"):
        greml(kept.phenotype("z"), mats, pc_set="both")
    with pytest.raises(TypeError, match="pc_set"):
        he(kept.phenotype("z"), mats, pc_set="both")
    # without PCs pc_set changes nothing
    a = greml(c, "z", components="rdr", pc_set="parental")
    _same(a.params, greml(c, "z", components="rdr").params, rel=0)
    assert "pc_set" not in a.diagnostics["rdr"]


def test_direct_pcs_report_the_split(trios):
    _, kept, mats = trios
    y = kept.phenotype("z")
    C = kept.pca(2).scores
    res = rdr(y, mats, method="he", pcs=C + 0.1 * np.random.default_rng(1).normal(size=C.shape),
              direct_pcs=C)
    assert {"pc_direct", "pc_parental", "pc_cross", "pc_total", "pc_seg_direct"} <= set(res.params)
    assert res.estimate("v_direct") == pytest.approx(res.estimate("var[o]") + res.estimate("pc_direct"))
    assert res.diagnostics["rdr_fit"]["n_direct_pcs"] == 2 and "pc_split_corr" in res.diagnostics["rdr_fit"]


def test_rdr_checks_its_arguments(trios):
    _, kept, mats = trios
    y = kept.phenotype("z")
    with pytest.raises(ValueError, match="method"):
        rdr(y, mats, method="ols")
    with pytest.raises(ValueError, match="se must be"):
        rdr(y, mats, method="he", se="bootstrap")
    with pytest.raises(ValueError, match="one row per individual"):
        rdr(y, mats, pcs=np.zeros((3, 2)))
    with pytest.raises(ValueError, match="one phenotype"):
        rdr(np.c_[y, y], mats)


def test_rdr_records_run_through_rdr(trios):
    c, kept, _ = trios
    rows = Q.evaluate(c.pop, c, [
        {"id": "r", "quantity": "estimator.greml",
         "args": {"trait": "z", "grms": [{"kind": "grm", "args": {"component": "rdr"}}]}}])
    direct = greml(c, "z", components="rdr")
    by_id = {r.id: r for r in rows}
    for name in ("v_direct", "v_nondirect", "var[o]", "var[p]", "var[op]"):
        assert by_id[f"r:{name}"].value == pytest.approx(direct.estimate(name), rel=1e-8)
        assert by_id[f"r:{name}"].provenance["truth"] == pytest.approx(direct.truth[name])


@pytest.mark.parametrize("pc_set", [None, "parental", "proband"])
def test_rdr_records_take_pc_set(trios, pc_set):
    c, _, _ = trios
    args = {"trait": "z", "grms": [{"kind": "grm", "args": {"component": "rdr"}}], "pcs": 2}
    if pc_set is not None:
        args["pc_set"] = pc_set
    rows = Q.evaluate(c.pop, c, [{"id": "r", "quantity": "estimator.he", "args": args}])
    direct = he(c, "z", components="rdr", pcs=2, pc_set=pc_set)
    by_id = {r.id: r for r in rows}
    assert {f"r:{r.name}" for r in direct.table()} == set(by_id)
    for row in direct.table():
        assert by_id[f"r:{row.name}"].value == pytest.approx(row.estimate, rel=1e-8)
    assert ("r:pc_direct" in by_id) == (pc_set is None)
