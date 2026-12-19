"""greml / he with components="rdr" on imputed parental genotypes (and the quantity records)."""

from __future__ import annotations

import numpy as np
import pytest
from helpers.populations import falconer_available, small_population

import popstatgensim as psg
from popstatgensim import quantities as Q
from popstatgensim.estimators import greml, he
from popstatgensim.estimators._cohort import cohort_inputs, cohort_truth, rdr_matrices

needs_falconer = pytest.mark.skipif(not falconer_available(),
                                    reason="Falconer (psg-integration, with fam_impute) not installed")


@pytest.fixture(scope="module")
def pop():
    arch = psg.Architecture()
    arch.trait("z", psg.Additive(var=0.4, n_causal=200), psg.ParentalGenetic(var=0.2, n_causal=200),
               psg.Noise(var=0.4))
    p = small_population(n=400, sites=800, demes=1, traits=arch,
                         mating=psg.Mating(offspring=psg.Offspring.poisson()), seed=31)
    return p.run(4)


@pytest.fixture(scope="module")
def sparse(pop):
    """The last two generations, the last fully genotyped and half of the one before (so some
    probands have both parents, some only siblings)."""
    c = pop.cohort(generations=[-2, -1])
    rng = np.random.default_rng(1)
    g = np.asarray(pop.individuals.generation)[c.idx]
    return c.where((g == g.max()) | (rng.random(c.n) < 0.5))


@needs_falconer
def test_end_to_end_from_impute_parental_with_the_rule_applied(sparse):
    r = sparse.impute_parental("falconer:best")
    res = greml(sparse, "z", components="rdr", imputed=r)
    kept, mats = sparse.rdr_grms(imputed=r)
    assert kept.n < sparse.n
    assert {"var[o]", "var[p]", "var[op]", "var_e"} <= set(res.params)
    # the count of probands left out is in the result, as one line and as numbers
    assert res.messages[0].startswith("RDR:") and "left out" in res.messages[0]
    d = res.diagnostics["rdr"]
    assert d["parents"] == "falconer:best" and d["min_theta_perp"] == 0.01
    assert d["n_kept"] == kept.n and d["n_excluded"] == sparse.n - kept.n > 0
    assert sum(d["excluded_by_source"].values()) == d["n_excluded"]
    assert res.diagnostics["n_used_cohort"] == kept.n and res.diagnostics["n_cohort"] == sparse.n
    # identical to the array call on the matrices of the same members
    ref = greml(kept.phenotype("z"), mats)
    for k in ref.params:
        assert res.params[k] == pytest.approx(ref.params[k], rel=1e-8)
    # truth is the simulator's, over the members used
    assert res.truth == cohort_truth(kept, "z", ("rdr",), ["o", "p", "op"])
    assert res.truth["var[p]"] > 0


@needs_falconer
def test_he_takes_the_same_arguments(sparse):
    r = sparse.impute_parental("falconer:best")
    a = he(sparse, "z", components="rdr", imputed=r)
    kept, mats = sparse.rdr_grms(imputed=r)
    b = he(kept.phenotype("z"), mats)
    for k in b.params:
        assert a.params[k] == pytest.approx(b.params[k], rel=1e-8)
    assert a.diagnostics["rdr"]["n_kept"] == kept.n and a.messages[0].startswith("RDR:")
    # a stricter threshold leaves more out, and the result says so
    c = he(sparse, "z", components="rdr", imputed=r, min_theta_perp=0.9)
    assert c.diagnostics["rdr"]["min_theta_perp"] == 0.9
    assert c.diagnostics["rdr"]["n_kept"] < a.diagnostics["rdr"]["n_kept"]


@needs_falconer
def test_trios_imputed_equal_the_true_parent_fit(sparse):
    """Observed trios have theta_perp 1: the imputed path is the true-parent path."""
    r = sparse.impute_parental("falconer:observed")
    covered = np.isfinite(r.g_par).any(axis=1)
    a = greml(sparse, "z", components="rdr", imputed=r)
    b = greml(sparse.subset(covered), "z", components="rdr")
    assert a.diagnostics["n_used_cohort"] == b.diagnostics["n_used_cohort"] == int(covered.sum())
    for k in b.params:
        # single-precision products and the near-collinear RDR design amplify the matrices' 2e-5
        # difference (tests/cohort/test_rdr_imputed.py) to about 1e-3 in a variance; the standard
        # errors are of order 0.1. h2_direct and h2_nondirect have no standard error (NaN)
        assert a.params[k] == pytest.approx(b.params[k], abs=5e-3, nan_ok=True)


def _imputed_reference_pcs(kept, r, k, reference=None):
    """By hand: Falconer's PCA over the imputation's sites of the members used (``reference``
    None, in-sample scores) or of a reference cohort (the members used projected), and
    falconer.rdr.parental_pcs of their imputed parental sums."""
    import falconer.rdr

    from popstatgensim.cohort.pca import falconer_pca

    pca = falconer_pca((kept if reference is None else reference).view(r.sites), k)
    C = (pca.scores if reference is None else
         pca.project(kept.view(r.sites).dosages().astype(float)))
    rows = np.searchsorted(r.individuals, kept.idx)
    assert np.array_equal(r.individuals[rows], kept.idx)
    return falconer.rdr.parental_pcs(pca, r.g_par[rows]), C


@needs_falconer
@pytest.mark.parametrize("pc_set", ["both", "parental", "proband"])
def test_imputed_parental_pcs_come_from_the_imputation(sparse, pc_set):
    from popstatgensim.estimators import rdr

    r = sparse.impute_parental("falconer:best")
    res = he(sparse, "z", components="rdr", imputed=r, pcs=2, pc_set=pc_set, pc_fit="used")
    kept, mats = sparse.rdr_grms(imputed=r)
    P, C = _imputed_reference_pcs(kept, r, 2)
    pcs, direct = {"both": (P, C), "parental": (P, None), "proband": (C, None)}[pc_set]
    ref = rdr(kept.phenotype("z"), mats, method="he", pcs=pcs, direct_pcs=direct)
    assert set(res.params) == set(ref.params)
    for k in ref.params:
        assert res.params[k] == pytest.approx(ref.params[k], rel=1e-8, nan_ok=True), k
    assert res.diagnostics["rdr"]["parents"] == "falconer:best"
    assert res.diagnostics["rdr"]["pc_set"] == pc_set
    assert ("pc_direct" in res.params) == (pc_set == "both")


@needs_falconer
def test_imputed_pcs_are_over_the_imputation_sites(sparse):
    """The PCA is over the sites of the RDR matrices, so the parental sums project onto it."""
    from popstatgensim.estimators import rdr

    r = sparse.impute_parental("sibs", sites=np.arange(0, sparse.pop.genome.n_sites, 2))
    res = greml(sparse, "z", components="rdr", imputed=r, pcs=2, pc_fit="used")
    kept, mats = sparse.rdr_grms(imputed=r)
    P, C = _imputed_reference_pcs(kept, r, 2)
    ref = rdr(kept.phenotype("z"), mats, pcs=P, direct_pcs=C)
    for k in ref.params:
        assert res.params[k] == pytest.approx(ref.params[k], rel=1e-8, nan_ok=True), k


@needs_falconer
def test_imputed_pcs_fitted_on_a_reference_cohort(sparse):
    """pc_fit=<Cohort>: the PCA of a reference over the imputation's sites, the members used
    projected (here the grandparents' generation, outside the cohort and ancestors of it)."""
    from popstatgensim.estimators import rdr

    r = sparse.impute_parental("falconer:best")
    gen = np.asarray(sparse.pop.individuals.generation)
    ref_cohort = sparse.pop.cohort(generations=[int(gen[sparse.idx].min()) - 1])
    res = he(sparse, "z", components="rdr", imputed=r, pcs=2, pc_fit=ref_cohort)
    kept, mats = sparse.rdr_grms(imputed=r)
    P, C = _imputed_reference_pcs(kept, r, 2, reference=ref_cohort)
    ref = rdr(kept.phenotype("z"), mats, method="he", pcs=P, direct_pcs=C)
    for k in ref.params:
        assert res.params[k] == pytest.approx(ref.params[k], rel=1e-8, nan_ok=True), k
    assert res.diagnostics["rdr"]["pc_fit"] == "reference"


@needs_falconer
def test_dense_imputed_cohort_falls_back_to_the_members_used(sparse):
    """With imputed parents nearly every member is a proband: no fit set without them, so the
    default falls back to the members used, warned and recorded (decision D-0105)."""
    r = sparse.impute_parental("falconer:best")
    with pytest.warns(UserWarning, match="in-sample"):
        res = he(sparse, "z", components="rdr", imputed=r, pcs=2)
    ref = he(sparse, "z", components="rdr", imputed=r, pcs=2, pc_fit="used")
    # params hold (estimate, se) tuples, which pytest.approx cannot compare: compare as arrays
    # (threaded BLAS differs at ~1e-13; user tolerance)
    assert res.params.keys() == ref.params.keys()
    for k in res.params:
        np.testing.assert_allclose(np.asarray(res.params[k], float),
                                   np.asarray(ref.params[k], float), rtol=1e-10, atol=0)
    assert res.diagnostics["rdr"]["pc_fit"] == "used_fallback"
    assert ref.diagnostics["rdr"]["pc_fit"] == "used"
    assert any("in-sample" in m for m in res.messages)


@needs_falconer
def test_true_parent_behavior_is_unchanged(pop):
    c = pop.cohort(generations=[0, 1])
    res = greml(c, "z", components="rdr")
    assert res.diagnostics["rdr"] == {"parents": "true"}
    assert res.messages[0].startswith("rdr: ") and res.diagnostics["n_used_cohort"] == 400
    kept, mats = c.rdr_grms()
    ref = greml(kept.phenotype("z"), mats)
    for k in ref.params:
        assert res.params[k] == pytest.approx(ref.params[k], rel=1e-8)
    used, y, grms, _, _, msgs, _ = cohort_inputs(c, "z", "rdr")
    used2, grms2, msgs2 = rdr_matrices(c)
    assert msgs == msgs2 and used.n == used2.n
    np.testing.assert_array_equal(grms[1].K, grms2[1].K)


def test_opt_out_keeps_every_imputed_proband(pop):
    """No threshold: frequency-only parents give every proband an (uninformative) imputation."""
    c = pop.cohort()
    r = c.impute_parental("freq")
    used, mats, msgs = rdr_matrices(c, r, None)
    assert used.n == c.n and "all" in msgs[0] and "used" in msgs[0]
    used, y, grms, _, _, msgs, _ = cohort_inputs(c, "z", "rdr", imputed=r, min_theta_perp=None)
    assert used.n == c.n and [g.label for g in grms] == ["o", "p", "op"]


@needs_falconer
def test_default_rule_leaves_frequency_only_parents_out(pop):
    c = pop.cohort()
    r = c.impute_parental("freq")
    with pytest.raises(ValueError, match="left out"):
        greml(c, "z", components="rdr", imputed=r)
    res = he(c, "z", components="rdr", imputed=r, min_theta_perp=None)
    assert res.diagnostics["rdr"]["n_excluded"] == 0 and res.diagnostics["n_used_cohort"] == c.n


def test_arguments_go_with_rdr_and_the_cohort_form(pop):
    c = pop.cohort()
    r = c.impute_parental("freq")
    with pytest.raises(ValueError, match="components='rdr'"):
        cohort_inputs(c, "z", "snp", imputed=r)
    with pytest.raises(ValueError, match="components='rdr'"):
        cohort_inputs(c, "z", ("snp",), min_theta_perp=0.1)
    with pytest.raises(TypeError, match="imputed"):
        cohort_inputs(c, "z", "rdr", min_theta_perp=0.1)          # a threshold without an imputation
    with pytest.raises(TypeError, match="cohort"):
        greml(c.phenotype("z"), c.grm(), imputed=r)
    with pytest.raises(TypeError, match="cohort"):
        he(c.phenotype("z"), c.grm(), imputed=r)
    with pytest.raises(TypeError, match="cohort"):
        greml(c.phenotype("z"), c.grm(), min_theta_perp=None)
    with pytest.raises(TypeError, match="cohort"):
        he(c.phenotype("z"), c.grm(), min_theta_perp=0.1)
    with pytest.raises(ValueError, match="not an imputation of this cohort"):
        cohort_inputs(c.subset(np.arange(10)), "z", "rdr", imputed=r, min_theta_perp=None)


# -- the quantity records -----------------------------------------------------------------------

def _rdr_record(**args):
    return {"kind": "grm", "args": {"component": "rdr", **args}}


def test_record_specs_check_the_imputed_arguments():
    from popstatgensim.quantities.estimators import _normalize

    ok = _normalize(_rdr_record(imputed="falconer:best", min_theta_perp=None), "r")
    assert ok["args"]["imputed"] == "falconer:best" and ok["args"]["min_theta_perp"] is None
    _normalize(_rdr_record(imputed={"method": "falconer:best", "window": 2}), "r")
    for bad, msg in ((_rdr_record(imputed=3), "imputed is a method name"),
                     (_rdr_record(imputed={"window": 2}), "imputed is a method name"),
                     (_rdr_record(min_theta_perp=0.1), "goes with imputed"),
                     ({"kind": "grm", "args": {"component": "snp", "imputed": "freq"}},
                      "go with component 'rdr'")):
        with pytest.raises(ValueError, match=msg):
            _normalize(bad, "r")


@needs_falconer
def test_rdr_record_with_imputed_parents_runs_through_the_estimators(sparse):
    pop = sparse.pop
    rec = _rdr_record(imputed="falconer:best")
    rows = Q.evaluate(pop, sparse, [
        {"id": "rdr", "quantity": "estimator.he", "args": {"trait": "z", "grms": [rec]}}])
    direct = he(sparse, "z", components="rdr", imputed=sparse.impute_parental("falconer:best"))
    by_id = {r.id: r for r in rows}
    for row in direct.table():
        m = by_id[f"rdr:{row.name}"]
        assert m.value == pytest.approx(row.estimate, rel=1e-8)
        assert m.n_units == direct.diagnostics["n_used"]
    truth = by_id["rdr:var[p]"].provenance["truth"]
    assert truth == pytest.approx(direct.truth["var[p]"])
    # the threshold is part of the record's address
    from popstatgensim.quantities.estimators import RecordStore
    store = RecordStore(pop)
    d = {k: store.digest(_rdr_record(imputed="falconer:best", **kw), sparse.idx)
         for k, kw in (("default", {}), ("loose", {"min_theta_perp": None}))}
    assert d["default"] != d["loose"]


@needs_falconer
def test_rdr_record_with_imputed_parents_takes_pc_set(sparse):
    from popstatgensim.quantities.estimators import RecordStore

    pop = sparse.pop
    rec = _rdr_record(imputed="falconer:best")
    rows = Q.evaluate(pop, sparse, [
        {"id": "rdr", "quantity": "estimator.he", "args": {"trait": "z", "grms": [rec], "pcs": 2}}])
    direct = he(sparse, "z", components="rdr", pcs=2,
                imputed=sparse.impute_parental("falconer:best"))
    by_id = {r.id: r for r in rows}
    assert {f"rdr:{r.name}" for r in direct.table()} == set(by_id) and "rdr:pc_direct" in by_id
    for row in direct.table():
        assert by_id[f"rdr:{row.name}"].value == pytest.approx(row.estimate, rel=1e-8)
    # the store keeps the imputation the record was built from, and makes it again for a record
    # it was given
    store = RecordStore(pop)
    mats = store.get(rec, sparse.idx)
    imp = store.imputation(rec, sparse.idx)
    assert imp is store.imputation(rec, sparse.idx) and imp.method == "falconer:best"
    other = RecordStore(pop)
    other.put(rec, sparse.idx, mats)
    np.testing.assert_array_equal(other.imputation(rec, sparse.idx).g_par, imp.g_par)
    assert store.imputation(_rdr_record(), sparse.idx) is None


@needs_falconer
def test_a_study_runs_rdr_on_imputed_parents_as_a_record():
    """The declarative path: an rdr record with imputed parents, fitted by estimator.he."""
    from popstatgensim.study import run_study

    sheet = {
        "population": {
            "genome": {"kind": "uniform", "n_sites": 600, "n_chrom": 3, "morgans": 3.0},
            "founders": {"kind": "independent", "n": 300},
            "traits": {"traits": [{"name": "y", "components": [
                {"kind": "additive", "var": 0.4, "n_causal": 200},
                {"kind": "parental_genetic", "var": 0.2, "n_causal": 200},
                {"kind": "noise", "var": 0.4}]}]},
            "seed": 5, "schedule": [{"generations": 3}]},
        "cohorts": {"latest": {"generations": [-1]}},
        "records": {"rdr_imp": {"kind": "grm", "on": {"cohort": "latest"},
                                "args": {"component": "rdr", "imputed": "falconer:best"}},
                    "rdr_true": {"kind": "grm", "on": {"cohort": "latest"},
                                 "args": {"component": "rdr"}}},
        "measurements": [
            {"id": "imp", "quantity": "estimator.he", "on": {"cohort": "latest"},
             "args": {"trait": "y", "grms": ["rdr_imp"]}},
            {"id": "true", "quantity": "estimator.he", "on": {"cohort": "latest"},
             "args": {"trait": "y", "grms": ["rdr_true"]}}]}
    r = run_study(sheet)
    assert r.records.n_built["grm"] == 2
    rows = {m.id: m for m in r.measurements}
    for lab in ("o", "p", "op"):
        a, b = rows[f"imp:var[{lab}]"], rows[f"true:var[{lab}]"]
        assert a.provenance["truth"] == b.provenance["truth"] is not None
        assert a.provenance["records"]["grms"][0]["digest"] != b.provenance["records"]["grms"][0]["digest"]
    # the parents here are not genotyped: the imputation (falconer's cascade) is all there is, and
    # it carries enough information about every proband for the rule to keep them
    assert rows["imp:var[o]"].n_units == rows["true:var[o]"].n_units == 300
    assert np.isfinite([rows[f"imp:var[{lab}]"].value for lab in ("o", "p", "op")]).all()


@needs_falconer
def test_rdr_record_proband_pcs_are_over_the_imputation_sites(sparse):
    """Audit batch 5, #30: with pc_set="proband" the quantity path fits its PCA on the
    imputation's sites, as the estimator path does (it dropped the imputation and used every
    site)."""
    pop = sparse.pop
    half = list(range(0, pop.genome.n_sites, 2))
    rec = _rdr_record(imputed={"method": "sibs", "sites": half})
    rows = Q.evaluate(pop, sparse, [
        {"id": "rdr", "quantity": "estimator.he",
         "args": {"trait": "z", "grms": [rec], "pcs": 2, "pc_set": "proband"}}])
    direct = he(sparse, "z", components="rdr", pcs=2, pc_set="proband",
                imputed=sparse.impute_parental("sibs", sites=np.asarray(half)))
    by_id = {r.id: r for r in rows}
    for row in direct.table():
        assert by_id[f"rdr:{row.name}"].value == pytest.approx(row.estimate, rel=1e-8)
