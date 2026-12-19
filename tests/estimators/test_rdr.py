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
    res = fit(c, "z", components="rdr", pcs=2, covariates="sex", pc_set="proband", pc_fit="used")
    # the variance components are those of the fit with the PCs (of the members used, as
    # `Cohort.design` takes them) merged into the covariates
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


def _parental_sums(kept):
    from popstatgensim.cohort.genotypes import GenotypeView

    _, mo, fa = kept.with_parents()
    store = kept.pop.genome
    return GenotypeView(store, mo).dosages().astype(float) + GenotypeView(store, fa).dosages()


def _reference_pcs(c, kept, k):
    """The PCs built by hand, as a real-data analysis would (decision D-0105): Falconer's PCA
    fitted without the probands and their descendants (falconer.rdr.proband_pcs, its default
    fit set), the probands projected, and falconer.rdr.parental_pcs of the true parental sums.
    Returns (P, C, the ProbandPCs)."""
    import falconer.rdr

    from popstatgensim.cohort.famimpute import family_graph
    from popstatgensim.cohort.grm import _falconer_geno

    rows = np.searchsorted(c.idx, kept.idx)
    assert np.array_equal(c.idx[rows], kept.idx)
    res = falconer.rdr.proband_pcs(_falconer_geno(c.genotypes), family_graph(c), rows, k)
    return falconer.rdr.parental_pcs(res.pca, _parental_sums(kept)), res.scores, res


def _in_sample_pcs(kept, k):
    """The PCs before D-0105: Falconer's PCA of the probands themselves (in-sample scores)."""
    import falconer.rdr

    from popstatgensim.cohort.pca import falconer_pca

    pca = falconer_pca(kept.genotypes, k)
    return falconer.rdr.parental_pcs(pca, _parental_sums(kept)), pca.scores


@pytest.mark.parametrize("fit,method", [(greml, "reml"), (he, "he")])
def test_both_pc_sets_are_the_default(trios, fit, method):
    """pcs=k alone fits the parents' PCs as pcs and the probands' as direct_pcs (D-0083)."""
    c, kept, mats = trios
    y = kept.phenotype("z")
    P, C, ref_pcs = _reference_pcs(c, kept, 2)
    # fitted on neither the probands nor their descendants
    rows = np.searchsorted(c.idx, kept.idx)
    assert ref_pcs.fit_rows.size > 100 and not np.isin(ref_pcs.fit_rows, rows).any()
    res = fit(c, "z", components="rdr", pcs=2, covariates="sex")
    ref = rdr(y, mats, method=method, pcs=P, direct_pcs=C, covariates=kept.design("sex"))
    _same(res.params, ref.params, rel=1e-8)
    assert set(res.params) == set(ref.params)
    assert {"pc_direct", "pc_parental", "pc_cross", "pc_total", "pc_var"} <= set(res.params)
    assert res.estimate("v_direct") == pytest.approx(res.estimate("var[o]") + res.estimate("pc_direct"))
    assert res.estimate("v_nondirect") == pytest.approx(
        res.estimate("var[p]") + res.estimate("var[op]") + res.estimate("pc_var"))
    assert res.diagnostics["rdr_fit"]["n_pcs"] == res.diagnostics["rdr_fit"]["n_direct_pcs"] == 2
    assert res.diagnostics["rdr"] == {"parents": "true", "pc_set": "both", "pc_fit": "held_out",
                                      "n_pc_fit": int(ref_pcs.fit_rows.size)}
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
    c, kept, _ = trios
    P, C, _ = _reference_pcs(c, kept, 2)
    assert np.corrcoef(P[:, 0], C[:, 0])[0, 1] > 0.9


@pytest.mark.parametrize("fit,method", [(greml, "reml"), (he, "he")])
def test_parental_pc_set(trios, fit, method):
    c, kept, mats = trios
    y = kept.phenotype("z")
    P, _, _ = _reference_pcs(c, kept, 3)
    res = fit(c, "z", components="rdr", pcs=3, pc_set="parental")
    _same(res.params, rdr(y, mats, method=method, pcs=P).params, rel=1e-8)
    assert "pc_direct" not in res.params and res.diagnostics["rdr_fit"]["n_direct_pcs"] == 0
    assert res.estimate("v_direct") == pytest.approx(res.estimate("var[o]"))
    assert res.diagnostics["rdr"]["pc_set"] == "parental"


@pytest.mark.parametrize("fit,method", [(greml, "reml"), (he, "he")])
def test_pc_fit_used_is_the_fit_before_d0105(trios, fit, method):
    """pc_fit="used": the PCA of the probands themselves, every proband in-sample."""
    c, kept, mats = trios
    y = kept.phenotype("z")
    P, C = _in_sample_pcs(kept, 2)
    res = fit(c, "z", components="rdr", pcs=2, pc_fit="used")
    _same(res.params, rdr(y, mats, method=method, pcs=P, direct_pcs=C).params, rel=1e-8)
    assert res.diagnostics["rdr"]["pc_fit"] == "used"
    assert res.diagnostics["rdr"]["n_pc_fit"] == kept.n
    # the held-out probands' scores are projected, not in-sample: they differ
    _, C_out, _ = _reference_pcs(c, kept, 2)
    assert not np.allclose(np.abs(C_out), np.abs(C))


def test_held_out_scores_are_projections(trios):
    """The default fit set holds no proband (nor descendant); the probands' scores are the
    projection of their genotypes onto that fit, as their parents' are."""
    from popstatgensim.estimators._cohort import rdr_pcs

    c, kept, _ = trios
    info: dict = {}
    P, C = rdr_pcs(kept, 3, "both", cohort=c, info=info)
    Pr, Cr, ref = _reference_pcs(c, kept, 3)
    np.testing.assert_allclose(C, Cr, rtol=1e-10, atol=1e-12)
    np.testing.assert_allclose(P, Pr, rtol=1e-10, atol=1e-12)
    # Falconer projects the genotype rows in single precision
    np.testing.assert_allclose(C, ref.pca.project(kept.genotypes.dosages().astype(float)),
                               rtol=0, atol=1e-6)
    assert info == {"pc_fit": "held_out", "n_pc_fit": int(ref.fit_rows.size)}
    # without the cohort the members used are all there is to fit on: the in-sample fallback
    info = {}
    with pytest.warns(UserWarning, match="in-sample"):
        rdr_pcs(kept, 3, "proband", info=info)
    assert info["pc_fit"] == "used_fallback" and "message" in info


def test_too_few_held_out_falls_back_to_the_members_used(trios, monkeypatch):
    from popstatgensim.estimators import _cohort

    c, kept, mats = trios
    monkeypatch.setattr(_cohort, "RDR_PC_FIT_MIN", 10 * c.n)
    with pytest.warns(UserWarning, match="fewer than"):
        res = he(c, "z", components="rdr", pcs=2)
    ref = he(c, "z", components="rdr", pcs=2, pc_fit="used")
    _same(res.params, ref.params, rel=1e-10)
    assert res.diagnostics["rdr"]["pc_fit"] == "used_fallback"
    assert any(m.startswith("rdr PCs: ") and "fewer than" in m for m in res.messages)


def test_related_held_out_members_when_too_few_unrelated(trios, monkeypatch):
    """Few unrelated held-out members, more related ones: all held-out members are the fit set."""
    import falconer.rdr

    from popstatgensim.cohort.famimpute import family_graph
    from popstatgensim.estimators import _cohort

    c, kept, _ = trios
    # one child per couple fitted: the parents and the other children are held out
    _, first = np.unique(np.asarray(kept.attr("mother")), return_index=True)
    used = kept.subset(np.sort(first))
    held = _cohort._held_out(c, used)
    unrel = falconer.rdr.pc_fit_rows(family_graph(c), np.flatnonzero(~held))
    assert held.sum() > unrel.size > 3
    monkeypatch.setattr(_cohort, "RDR_PC_FIT_MIN", int(unrel.size) + 1)
    info: dict = {}
    _cohort.rdr_pcs(used, 2, "proband", cohort=c, info=info)
    assert info["pc_fit"] == "held_out_related" and info["n_pc_fit"] == int(held.sum())
    assert "relatives allowed" in info["message"]


def test_pc_fit_reference_cohort(trios):
    """A reference cohort is a fit set as given, checked to hold no proband or descendant."""
    from popstatgensim.cohort.pca import falconer_pca

    c, kept, mats = trios
    gen = np.asarray(c.pop.individuals.generation)[c.idx]
    ref = c.where(gen == gen.min())                                    # the parents' generation
    res = he(c, "z", components="rdr", pcs=2, pc_set="proband", pc_fit=ref)
    C = falconer_pca(ref.genotypes, 2).project(kept.genotypes.dosages().astype(float))
    _same(res.params, rdr(kept.phenotype("z"), mats, method="he", pcs=C).params, rel=1e-8)
    assert res.diagnostics["rdr"]["pc_fit"] == "reference"
    assert res.diagnostics["rdr"]["n_pc_fit"] == ref.n
    with pytest.raises(ValueError, match="holds 400 members used"):
        he(c, "z", components="rdr", pcs=2, pc_fit=c)


def test_pc_fit_checks_its_arguments(trios):
    c, kept, mats = trios
    with pytest.raises(ValueError, match="pc_fit must be one of"):
        he(c, "z", components="rdr", pcs=2, pc_fit="probands")
    with pytest.raises(TypeError, match="pc_fit must be one of"):
        he(c, "z", components="rdr", pcs=2, pc_fit=3)
    with pytest.raises(ValueError, match="pc_fit= is used with the RDR fit"):
        he(c, "z", components="snp", pcs=2, pc_fit="used")
    with pytest.raises(TypeError, match="pc_fit"):
        greml(kept.phenotype("z"), mats, pc_fit="used")
    with pytest.raises(TypeError, match="pc_fit"):
        he(kept.phenotype("z"), mats, pc_fit="used")


def test_identical_twins_of_probands_are_held_back():
    """An identical twin carries its co-twin's transmissions: never in the fit set."""
    from popstatgensim.estimators._cohort import _held_out

    pop = small_population(n=300, sites=200, demes=1, seed=3,
                           mating=psg.Mating(offspring=psg.Offspring.poisson(),
                                             twins=psg.mating.Twins(mz=0.3, dz=0.0)))
    pop.run(1)
    ind = pop.individuals
    co, mz = np.asarray(ind.attrs["co_twin"]), np.asarray(ind.attrs["twin_mz"])
    first = np.flatnonzero((mz == 1) & (co > np.arange(co.size)))
    assert first.size > 5
    c = pop.cohort(generations=[1])
    used = pop.cohort(idx=first)
    held = _held_out(c, used)
    pos = np.searchsorted(c.idx, co[first])
    assert not held[pos].any() and not held[np.searchsorted(c.idx, first)].any()
    assert held.sum() == c.n - 2 * first.size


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


def test_rdr_records_take_pc_fit(trios):
    c, _, _ = trios
    args = {"trait": "z", "grms": [{"kind": "grm", "args": {"component": "rdr"}}], "pcs": 2}
    for pc_fit in (None, "used"):
        a = dict(args) if pc_fit is None else {**args, "pc_fit": pc_fit}
        rows = Q.evaluate(c.pop, c, [{"id": "r", "quantity": "estimator.he", "args": a}])
        direct = he(c, "z", components="rdr", pcs=2, pc_fit=pc_fit)
        by_id = {r.id: r for r in rows}
        for row in direct.table():
            assert by_id[f"r:{row.name}"].value == pytest.approx(row.estimate, rel=1e-8)


def test_neff_theta_perp_follows_the_rows_the_fit_used(trios, monkeypatch):
    """Audit batch 5, #29: a row dropped for a missing covariate is dropped from theta_perp too
    (it was subset by the phenotype only, misaligning or mis-sizing the N_eff input)."""
    from popstatgensim.estimators import _neff

    _, kept, mats = trios
    y = kept.phenotype("z")
    X = np.random.default_rng(0).normal(size=(len(y), 1))
    X[:5, 0] = np.nan
    tp = np.linspace(0.5, 1.0, len(y))
    seen = {}
    real = _neff.rdr_neff

    def spy(theta_perp, n_components, fit=None):
        seen["tp"] = None if theta_perp is None else np.array(theta_perp)
        return real(theta_perp, n_components, fit)

    monkeypatch.setattr(_neff, "rdr_neff", spy)
    res = rdr(y, mats, method="he", covariates=X, theta_perp=tp, n_threads=1)
    used = np.asarray(res.raw.individuals)
    assert used.size == len(y) - 5
    np.testing.assert_array_equal(seen["tp"], tp[used])
