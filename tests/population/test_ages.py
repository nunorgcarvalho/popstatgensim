"""Birth years over a pedigree (population/ages.py) and sampling designs by birth year
(cohort/sampling.py)."""

from __future__ import annotations

import numpy as np
import pytest

import popstatgensim as psg
from popstatgensim.cohort import SamplingDesign, sample_cohort
from popstatgensim.core.errors import MissingDataError, SpecError
from popstatgensim.population import BirthYearModel, age_gap_stats, assign_birth_years
from popstatgensim.population import relatives as R


def _pop(n=1500, generations=5, seed=3):
    pop = psg.Population(genome=psg.GenomeMap.uniform(100, n_chrom=2, morgans=2.0),
                         founders=psg.founders.Independent(n=n), seed=seed)
    pop.run(generations)
    return pop


@pytest.fixture(scope="module")
def pop():
    p = _pop()
    assign_birth_years(p)
    return p


def test_age_gaps_match_the_generating_parameters(pop):
    m = BirthYearModel()
    st = age_gap_stats(pop)
    assert st["n_parent_child"] == pop.individuals.n - 1500
    # calibrated: the realized gaps are the model's, after the age limits
    assert st["mother_mean"] == pytest.approx(m.mean_mother, abs=0.05)
    assert st["father_mean"] == pytest.approx(m.mean_father, abs=0.05)
    assert st["parent_sd"] == pytest.approx(m.parent_gap("mother")[1], rel=0.005)
    assert st["sibling_sd"] == pytest.approx(m.sibling_gap_sd(), rel=0.005)
    # full-sibling pairs enumerated from the pedigree agree with the within-union spread
    fs = R.full_siblings(pop.pedigree)
    y = np.asarray(pop.individuals.attrs["birth_year"])
    d = y[fs[:, 0]] - y[fs[:, 1]]
    assert abs(d.mean()) < 0.3 and d.std() == pytest.approx(m.sibling_gap_sd(), rel=0.08)


def test_birth_years_limits_anchor_and_storage(pop):
    ind = pop.individuals
    y = np.asarray(ind.attrs["birth_year"])
    c = np.flatnonzero(np.asarray(ind.mother) >= 0)
    gm = y[c] - y[np.asarray(ind.mother)[c]]
    gf = y[c] - y[np.asarray(ind.father)[c]]
    assert gm.min() >= 14 and gf.min() >= 14 and gm.max() <= 50
    latest = np.asarray(ind.generation) == ind.n_generations - 1
    assert y[latest].mean() == pytest.approx(1985.0)
    # each generation about 30 years after the one before
    means = [y[ind.generation_slice(g)].mean() for g in range(ind.n_generations)]
    assert np.allclose(np.diff(means), 29.5, atol=1.0)
    coh = pop.cohort(generations=[-2, -1])
    np.testing.assert_array_equal(coh.attr("birth_year"), y[coh.idx])


def test_birth_years_reproducible_and_seeded():
    a, b = _pop(n=300, generations=3), _pop(n=300, generations=3)
    ra, rb = assign_birth_years(a, store=False), assign_birth_years(b, store=False)
    np.testing.assert_array_equal(ra.year, rb.year)
    assert "birth_year" not in a.individuals.attrs
    rc = assign_birth_years(a, seed=11, store=False)
    assert not np.allclose(rc.year, ra.year)
    # union centers sit between their children
    ind = a.individuals
    u = np.asarray(ind.union)
    has = u >= 0
    assert np.abs(ra.year[has] - ra.center[u[has]]).max() < 6 * BirthYearModel().sd_spacing * 2


def test_uncalibrated_and_violations_on_purpose():
    p = _pop(n=600, generations=4)
    raw = assign_birth_years(p, store=False, calibrate=False)
    assert raw.factors["calibration_solves"] == 0
    st = age_gap_stats(p, raw.year)
    # without calibration the loops of the pedigree tighten the gaps
    assert st["parent_sd"] < BirthYearModel().parent_gap("mother")[1]
    # a deliberately different model: heavy tails, no limits, older fathers
    m = BirthYearModel(noise="t", df=3.0, min_parent_age=None, max_mother_age=None,
                       mean_father=36.0)
    r = assign_birth_years(p, m, store=False)
    st = age_gap_stats(p, r.year)
    assert r.redraw_rounds == 0 and st["father_mean"] == pytest.approx(36.0, abs=0.05)
    with pytest.raises(SpecError):
        BirthYearModel(sd_spacing=0.0)
    with pytest.raises(SpecError):
        BirthYearModel(noise="t", df=2.0)


def test_sampling_designs(pop):
    win = sample_cohort(pop, SamplingDesign.sparse_window(fraction=0.3))
    yob = np.floor(win.cohort.attr("birth_year"))
    assert yob.min() >= 1940 and yob.max() <= 1969
    assert win.cohort.n == pytest.approx(0.3 * win.n_eligible, rel=0.15)
    assert not win.enriched.any()
    allages = sample_cohort(pop, "sparse_all_ages")
    assert allages.design.birth_window == (1925, 1997)
    # the window design is mostly one generation; all ages spans several
    assert np.bincount(win.cohort.attr("generation")).max() / win.cohort.n > 0.9
    wide = sample_cohort(pop, SamplingDesign.dense(fraction=0.5))
    assert len(np.unique(wide.cohort.attr("generation"))) >= 3
    po = len(wide.cohort.pairs("parent_offspring")) / wide.cohort.n
    assert po > 5 * len(win.cohort.pairs("parent_offspring")) / win.cohort.n
    # reproducible, and exactly n with n=
    again = sample_cohort(pop, SamplingDesign.sparse_window(fraction=0.3))
    np.testing.assert_array_equal(again.cohort.idx, win.cohort.idx)
    assert sample_cohort(pop, SamplingDesign(n=100)).cohort.n == 100
    assert sample_cohort(pop, SamplingDesign(n=100), seed=4).cohort.idx.tolist() != \
        sample_cohort(pop, SamplingDesign(n=100)).cohort.idx.tolist()


def test_sampling_enrichment_adds_first_degree_relatives(pop):
    base = sample_cohort(pop, SamplingDesign.sparse_all_ages(fraction=0.05))
    rich = sample_cohort(pop, SamplingDesign.sparse_all_ages(fraction=0.05, enrich=1.0))
    assert set(base.cohort.idx.tolist()) <= set(rich.cohort.idx.tolist())
    added = rich.cohort.idx[rich.enriched]
    assert added.size and not np.isin(added, base.cohort.idx).any()
    ped = pop.pedigree
    first = np.concatenate([R.parent_offspring(ped, rich.cohort.idx),
                            R.full_siblings(ped, rich.cohort.idx)])
    base_set = set(base.cohort.idx.tolist())
    linked = {int(b) for a, b in first if int(a) in base_set} | \
             {int(a) for a, b in first if int(b) in base_set}
    assert set(added.tolist()) <= linked
    # with enrich=1, every eligible first-degree relative of the base sample is added
    yob = np.floor(np.asarray(pop.individuals.attrs["birth_year"]))
    allf = np.concatenate([R.parent_offspring(ped), R.full_siblings(ped)])
    want = set()
    for a, b in allf.tolist():
        for x, y in ((a, b), (b, a)):
            if x in base_set and y not in base_set and 1925 <= yob[y] <= 1997:
                want.add(y)
    assert set(added.tolist()) == want


def test_sampling_enrichment_by_relationship(pop):
    """enrich_siblings / enrich_parent_offspring split ``enrich``; enrich_mates adds partners."""
    ped = pop.pedigree
    d = dict(fraction=0.05)
    base = sample_cohort(pop, SamplingDesign.sparse_all_ages(**d))
    bset = set(base.cohort.idx.tolist())
    # the default (None) is ``enrich``: the same draw
    a = sample_cohort(pop, SamplingDesign.sparse_all_ages(enrich=0.4, **d))
    b = sample_cohort(pop, SamplingDesign.sparse_all_ages(enrich=0.4, enrich_siblings=0.4,
                                                          enrich_parent_offspring=0.4, **d))
    np.testing.assert_array_equal(a.cohort.idx, b.cohort.idx)
    # siblings only: every added member is a full sibling of a base member
    sib = sample_cohort(pop, SamplingDesign.sparse_all_ages(enrich_siblings=1.0, **d))
    fs = R.full_siblings(ped)
    linked = {int(y) for x, y in np.concatenate([fs, fs[:, ::-1]]).tolist() if int(x) in bset}
    added = sib.cohort.idx[sib.enriched]
    assert added.size and set(added.tolist()) <= linked
    po = sample_cohort(pop, SamplingDesign.sparse_all_ages(enrich_parent_offspring=1.0, **d))
    pp = R.parent_offspring(ped)
    linked = {int(y) for x, y in np.concatenate([pp, pp[:, ::-1]]).tolist() if int(x) in bset}
    added = po.cohort.idx[po.enriched]
    assert added.size and set(added.tolist()) <= linked
    # mates: with enrich_mates=1 and no relatives, exactly the eligible partners are added
    um, uf = np.asarray(pop.unions.mother), np.asarray(pop.unions.father)
    yob = np.floor(np.asarray(pop.individuals.attrs["birth_year"]))
    mates = sample_cohort(pop, SamplingDesign.sparse_all_ages(enrich_mates=1.0, **d))
    want = set()
    for m, f in zip(um.tolist(), uf.tolist()):
        for x, y in ((m, f), (f, m)):
            if x in bset and y not in bset and 1925 <= yob[y] <= 1997:
                want.add(y)
    assert want and set(mates.cohort.idx[mates.enriched].tolist()) == want
    with pytest.raises(SpecError):
        SamplingDesign(enrich_mates=1.5)


def test_sampling_needs_birth_years():
    p = _pop(n=100, generations=1)
    with pytest.raises(MissingDataError, match="birth years"):
        sample_cohort(p, "dense")
    with pytest.raises(KeyError, match="presets"):
        SamplingDesign.preset("nope")
    with pytest.raises(SpecError):
        SamplingDesign(fraction=1.5)


# ---------------------------------------------------------------------------------------------
# method="forward": a child's gap flatter in the parent's year than the joint draw's
# ---------------------------------------------------------------------------------------------

def _gap_slope(pop):
    ind = pop.individuals
    y = np.asarray(ind.attrs["birth_year"])
    gen = np.asarray(ind.generation)
    mo, fa = np.asarray(ind.mother), np.asarray(ind.father)
    c = np.flatnonzero(mo >= 0)
    ch, par = np.r_[c, c], np.r_[mo[c], fa[c]]
    gm = np.array([y[gen == g].mean() for g in range(int(gen.max()) + 1)])
    return float(np.polyfit(y[par] - gm[gen[par]], y[ch] - y[par], 1)[0])


def test_forward_is_calibrated_and_flatter_than_joint():
    p = _pop(n=3000, generations=5, seed=5)
    m = BirthYearModel(method="forward")
    by = assign_birth_years(p, m, seed=1)
    st = age_gap_stats(p)
    assert st["mother_mean"] == pytest.approx(m.mean_mother, abs=0.05)
    assert st["father_mean"] == pytest.approx(m.mean_father, abs=0.05)
    assert st["parent_sd"] == pytest.approx(m.parent_gap("mother")[1], rel=0.005)
    assert st["sibling_sd"] == pytest.approx(m.sibling_gap_sd(), rel=0.005)
    assert by.n_violations < 0.001 * st["n_parent_child"] and np.isfinite(by.year).all()
    s_fwd = _gap_slope(p)
    assert s_fwd == pytest.approx(-0.39, abs=0.06)
    assign_birth_years(p, seed=1)
    assert _gap_slope(p) < s_fwd - 0.1          # the default (joint) draw regresses more


def test_forward_lineage_weight_sets_the_slope_and_validates():
    p = _pop(n=2000, generations=4, seed=6)
    assign_birth_years(p, {"method": "forward", "lineage_weight": 0.5}, seed=2)
    assert _gap_slope(p) == pytest.approx(-0.5, abs=0.07)
    with pytest.raises(ValueError):
        BirthYearModel(lineage_weight=0.5)          # needs method="forward"
    with pytest.raises(ValueError):
        BirthYearModel(method="forward", lineage_weight=1.5)


def test_forward_limits_t_noise_and_reproducibility():
    p = _pop(n=1500, generations=4, seed=7)
    a = assign_birth_years(p, {"method": "forward", "noise": "t"}, seed=3, store=False)
    b = assign_birth_years(p, {"method": "forward", "noise": "t"}, seed=3, store=False)
    np.testing.assert_array_equal(a.year, b.year)
    ind = p.individuals
    c = np.flatnonzero(np.asarray(ind.mother) >= 0)
    gm = a.year[c] - a.year[np.asarray(ind.mother)[c]]
    assert gm.min() >= 14 - 1e-9 or a.n_violations > 0
    assert np.isfinite(a.center[np.asarray(ind.union)[c]]).all()


@pytest.mark.parametrize("method", ["joint", "forward"])
def test_assign_birth_years_generation_slice_census_tail(method):
    """PSGS-A6: generations= slice solves only the census tail, leaves earlier generations NaN,
    keeps calibrated age-gap stats exact, and supports cohort sampling."""
    p = _pop(n=800, generations=16, seed=19)
    m = BirthYearModel(method=method)
    by_slice = assign_birth_years(p, m, seed=42, generations=6)
    ind = p.individuals
    gen = np.asarray(ind.generation)
    n_gens = ind.n_generations  # 17 generations (0..16)
    tail_mask = gen >= n_gens - 6
    assert np.isnan(by_slice.year[~tail_mask]).all()
    assert np.isfinite(by_slice.year[tail_mask]).all()
    assert by_slice.year[gen == n_gens - 1].mean() == pytest.approx(m.latest_mean)

    # age_gap_stats ignores excluded parents cleanly and matches calibrated targets
    st = age_gap_stats(p)
    assert st["n_parent_child"] == 5 * 800  # 5 parent-child transitions in 6-gen tail
    assert st["mother_mean"] == pytest.approx(m.mean_mother, abs=0.05)
    assert st["father_mean"] == pytest.approx(m.mean_father, abs=0.05)
    assert st["parent_sd"] == pytest.approx(m.parent_gap("mother")[1], rel=0.01)
    assert st["sibling_sd"] == pytest.approx(m.sibling_gap_sd(), rel=0.01)

    # Equivalent ways of specifying the same 6-gen slice produce identical years
    by_sl = assign_birth_years(p, m, seed=42, store=False, generations=slice(-6, None))
    by_list = assign_birth_years(p, m, seed=42, store=False, generations=list(range(-6, 0)))
    np.testing.assert_array_equal(by_slice.year, by_sl.year)
    np.testing.assert_array_equal(by_slice.year, by_list.year)

    # Cohort sampling works directly on the census-tail birth years
    win = sample_cohort(p, SamplingDesign.sparse_window(fraction=0.3))
    yob = np.floor(win.cohort.attr("birth_year"))
    assert win.cohort.n > 0 and yob.min() >= 1940 and yob.max() <= 1969
    assert (win.cohort.attr("generation") >= n_gens - 6).all()

    with pytest.raises(ValueError):
        assign_birth_years(p, m, store=False, generations=0)
    with pytest.raises(IndexError):
        assign_birth_years(p, m, store=False, generations=[100])
