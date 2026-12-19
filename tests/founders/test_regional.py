"""Structured founders by region (D-0198 to D-0204, scaled back 2026-12-18): the region map,
founder counts and placement, the minimal regional history checked with msprime's demography
debugger, the pluggable founder layer and the refusal of a panmictic run-in."""

from __future__ import annotations

import numpy as np
import pytest

msprime = pytest.importorskip("msprime")
demes = pytest.importorskip("demes")
pytest.importorskip("tszip")

import popstatgensim as psg  # noqa: E402
from popstatgensim.core import SpecError  # noqa: E402
from popstatgensim.founders import (Coalescent, FounderDraw, FounderSource,  # noqa: E402
                                    MsprimeFounders, RegionalHistory, RegionMap,
                                    ShortcutFounders, check_panmictic_runin, founder_counts,
                                    place_founders, region_deme_map, region_weights)
from popstatgensim.founders import histories as H  # noqa: E402
from popstatgensim.founders.regional import deme_names  # noqa: E402
from popstatgensim.study.genome import Sites  # noqa: E402


@pytest.fixture(autouse=True)
def _cache(tmp_path, monkeypatch):
    d = tmp_path / "tscache"
    monkeypatch.setenv("POPSTATGENSIM_TS_CACHE", str(d))
    return d


# a 4 x 3 grid of cells in three regions; cell sizes uneven, one empty cell
LABELS = np.array([0, 0, 1, 1,
                   0, 0, 1, 1,
                   2, 2, 2, 2])
SIZES = np.array([10., 30., 5., 5., 20., 0., 15., 25., 4., 4., 8., 4.])
NAMES = ("South East", "North", "Scotland")
UNIFORM = {"chromosomes": ("x",), "genetic_map": None, "length_bp": 2e5,
           "recombination_rate": 1e-8, "mutation_rate": 2e-8, "recent_model": None}


def _rm():
    return RegionMap.from_labels(LABELS, NAMES, (False, False, True))


def _hist(**kw):
    return RegionalHistory.from_region_map(_rm(), SIZES, **{"migration": 0.01, "t_merge": 40.0,
                                                           **kw})


# -- region map, counts and placement -----------------------------------------------------------

def test_region_map_validation():
    with pytest.raises(ValueError, match="at least one cell"):
        RegionMap.from_labels(np.array([0, 0, 2]), ("a", "b", "c"))
    with pytest.raises(ValueError, match="ids in"):
        RegionMap.from_labels(np.array([0, 3]), ("a", "b"))
    with pytest.raises(ValueError, match="isolate"):
        RegionMap.from_labels(np.array([0, 1]), ("a", "b"), (True,))
    rm = _rm()
    assert rm.K == rm.k == 3 and rm.n_cells == 12
    assert rm.isolate.tolist() == [False, False, True]
    # one class: the founders' name is the region partition's class, and it round-trips as JSON
    from popstatgensim.population.regions import RegionMap as PartitionRegionMap

    assert RegionMap is PartitionRegionMap
    back = RegionMap.from_dict(rm.to_dict())
    assert np.array_equal(back.region, rm.region) and back.names == rm.names
    assert np.array_equal(back.isolate, rm.isolate)
    with pytest.raises(ValueError, match="no population"):
        region_weights(rm, np.where(LABELS == 2, 0.0, 1.0))


def test_founder_counts_are_proportional_and_exact():
    w = region_weights(_rm(), SIZES)
    np.testing.assert_allclose(w, [60., 50., 20.])
    c = founder_counts(1000, w)
    assert c.sum() == 1000 and c.tolist() == [461, 385, 154]
    c = founder_counts(7, [1, 1, 1])
    assert c.sum() == 7 and c.tolist() == [3, 2, 2]
    with pytest.raises(ValueError, match="empty"):
        founder_counts(2, [1, 1, 1])


def test_region_deme_map_and_placement():
    rm = _rm()
    P = region_deme_map(rm, SIZES)
    assert P.shape == (3, 12)
    np.testing.assert_allclose(P.sum(1), 1.0)
    assert np.all(P[LABELS[None, :] != np.arange(3)[:, None]] == 0)
    np.testing.assert_allclose(P[0, [0, 1, 4]], [10 / 60, 30 / 60, 20 / 60])
    region = np.repeat(np.arange(3), [600, 500, 200])
    rng = np.random.default_rng(0)
    cells = place_founders(region, rm, SIZES, rng)
    assert np.array_equal(LABELS[cells], region)
    assert not np.any(cells == 5)              # the empty cell gets nobody
    freq = np.bincount(cells[region == 0], minlength=12)[[0, 1, 4]] / 600
    np.testing.assert_allclose(freq, [1 / 6, 1 / 2, 1 / 3], atol=0.06)
    cells = place_founders(region, rm, SIZES, rng, method="proportional")
    assert np.bincount(cells, minlength=12)[[0, 1, 4]].tolist() == [100, 300, 200]
    assert np.array_equal(LABELS[cells], region)


def test_deme_names_are_identifiers():
    assert deme_names(["South East", "1st", "a", "a", "class"]) == (
        "South_East", "r_1st", "a", "a_", "r_class")


# -- the regional history, checked with msprime's demography debugger ----------------------------

def test_history_epochs_sizes_migration_and_merge():
    h = _hist()
    R = 30.0
    assert RegionalHistory.from_dict(h.to_dict()) == h
    dem = h.demography(R)
    dbg = dem.debug()
    s = h.shares
    np.testing.assert_allclose(s, [60 / 130, 50 / 130, 20 / 130])
    ne = H.history("uk_fitted@2").size_at
    ids = [dem[d].id for d in h.demes]
    anc = dem[h.ancestor].id
    for t in (0.0, 5.0, 20.0, 39.0):
        traj = dbg.population_size_trajectory(np.array([t]))[0]
        np.testing.assert_allclose(traj[ids], s * ne(R + t), rtol=1e-9)
    # above the merge: the curve's own deme
    for t in (41.0, 100.0, 300.0):
        traj = dbg.population_size_trajectory(np.array([t]))[0]
        np.testing.assert_allclose(traj[anc], ne(R + t), rtol=1e-9)
    # the migration matrix below the merge is the history's (backward, msprime convention)
    M = dbg.epochs[0].migration_matrix[np.ix_(ids, ids)]
    np.testing.assert_allclose(M, h.migration_matrix())
    np.testing.assert_allclose(M.sum(1), 0.01)
    # islands by size: a leaving lineage picks another region by its share
    np.testing.assert_allclose(M[0, 1] / M[0, 2], s[1] / s[2])
    # one merge at t_merge above the hand-off
    splits = [e for e in dem.events if type(e).__name__ == "PopulationSplit"]
    assert len(splits) == 1 and splits[0].time == pytest.approx(40.0)
    assert set(splits[0].derived) == set(h.demes)


def test_stepping_stone_layout():
    A = np.array([[0, 1, 0], [1, 0, 1], [0, 1, 0]])
    h = _hist(layout="stepping_stone", adjacency=A, migration=0.02)
    M = h.migration_matrix()
    np.testing.assert_allclose(M, [[0, 0.02, 0], [0.01, 0, 0.01], [0, 0.02, 0]])
    dbg = h.demography(30).debug()
    ids = [h.demography(30)[d].id for d in h.demes]
    np.testing.assert_allclose(dbg.epochs[0].migration_matrix[np.ix_(ids, ids)], M)
    with pytest.raises(SpecError, match="adjacency"):
        _hist(layout="stepping_stone")
    with pytest.raises(SpecError, match="symmetric"):
        _hist(layout="stepping_stone", adjacency=np.array([[0, 1, 0], [0, 0, 1], [0, 1, 0]]))
    with pytest.raises(SpecError, match="not one size curve"):
        _hist(curve="uk_fitted@1")


def test_pooled_coalescence_starts_on_the_curve_and_returns_to_it():
    h = _hist(migration=0.001)
    steps = np.array([0.0, 10.0, 39.0, 41.0, 80.0])
    pc = h.pair_coalescence(30, steps)
    assert pc["density"].shape == (3, 3, 5)
    np.testing.assert_allclose(pc["rate"], pc["rate"].transpose(1, 0, 2))
    # within a region at the hand-off: 1 / (2 s_r Ne); between regions: none yet
    ne0 = H.history("uk_fitted@2").size_at(30.0)
    np.testing.assert_allclose(np.diag(pc["rate"][:, :, 0]), 1 / (2 * h.shares * ne0), rtol=1e-6)
    assert np.all(pc["rate"][0, 1, 0] == 0)
    pooled = h.pooled_coalescence(30, steps, pair=pc)
    # the pooled IICR equals the curve at the hand-off, departs from it below the merge
    # (structure), and is the curve again above the merge
    assert pooled["iicr"][0] == pytest.approx(pooled["ne"][0], rel=1e-6)
    assert np.all(pooled["iicr"][1:3] != pytest.approx(pooled["ne"][1:3], rel=1e-9))
    np.testing.assert_allclose(pooled["iicr"][3:], pooled["ne"][3:], rtol=1e-6)
    summ = h.summary(30)
    assert summ["t_merge_before_today"] == 70.0
    np.testing.assert_allclose(sum(summ["handoff_sizes"]), ne0)


# -- the Coalescent: hand-off sizes from the graph, layout without msprime --------------------

def test_handoff_curve_keeps_the_graph_sizes_and_old_digests():
    h = _hist()
    c = h.coalescent(30, 30.0, **UNIFORM)
    assert c.handoff_curve and list(c.samples) == list(h.demes)
    dem = c.demography_model()
    ne0 = H.history("uk_fitted@2").size_at(30.0)
    for d, s in zip(h.demes, h.shares):
        assert dem[d].initial_size == pytest.approx(s * ne0)
    # without it the sampled demes are held at their founder counts, as before
    old = Coalescent(samples=dict(c.samples), demography=c.demography, runin=30.0, **UNIFORM)
    assert old.demography_model()[h.demes[0]].initial_size == c.samples[h.demes[0]]
    assert "handoff_curve" not in old.to_dict() and "handoff_curve" not in old._history_content()
    with pytest.raises(SpecError, match="handoff_size"):
        c.replace(handoff_size=10.0)
    with pytest.raises(SpecError, match="demes graph"):
        Coalescent(samples={"pop": 3}, handoff_curve=True, **UNIFORM)


def test_multi_deme_layout_matches_the_simulated_order():
    graph = {"time_units": "generations",
             "demes": [{"name": "anc", "epochs": [{"start_size": 1000, "end_time": 200}]},
                       {"name": "A", "ancestors": ["anc"], "epochs": [{"start_size": 400}]},
                       {"name": "B", "ancestors": ["anc"], "epochs": [{"start_size": 300}]}]}
    s = Coalescent(samples={"B": 7, "A": 4}, demography=graph, **UNIFORM)
    lay = s.layout(np.random.default_rng(0))
    _, f = s.make(Sites(select="sequence"), np.random.default_rng(0))
    assert np.array_equal(lay.deme, f.deme) and lay.deme_names == f.deme_names == ["B", "A"]


# -- the pluggable founder layer --------------------------------------------------------------

def _src(n=40):
    return MsprimeFounders(history=_hist(), n_founders=n, runin=30.0, coalescent=UNIFORM)


def test_msprime_source_draw():
    src = _src()
    assert FounderSource.from_dict(src.to_dict()) == src
    assert src.structured and src.K == 3 and src.counts().tolist() == [19, 15, 6]
    lay = src.layout()
    assert lay.founders is None and lay.p0 is None and not lay.has_genomes
    d = src.draw(Sites(select="sequence"), np.random.default_rng(3))
    assert isinstance(d, FounderDraw) and d.has_genomes
    assert np.array_equal(d.region, lay.region) and d.region_names == list(deme_names(NAMES))
    # p0 is the realized frequency pooled over every founder (D-0204)
    np.testing.assert_allclose(d.p0, d.founders.realized_freq())
    reg = d.regional_freq()
    assert reg.shape == (3, d.founders.n_sites)
    np.testing.assert_allclose((reg * src.counts()[:, None]).sum(0) / src.n_total, d.p0)
    assert d.provenance["history"]["K"] == 3 and "realization" in d.provenance
    cells = d.place(_rm(), SIZES, np.random.default_rng(1))
    assert np.array_equal(LABELS[cells], d.region)
    np.testing.assert_allclose(src.deme_map(_rm(), SIZES), region_deme_map(_rm(), SIZES))
    other = RegionMap.from_labels(LABELS, ("x", "y", "z"))
    with pytest.raises(ValueError, match="region map"):
        src.deme_map(other, SIZES)
    with pytest.raises(SpecError, match="may not set"):
        MsprimeFounders(history=_hist(), n_founders=5, runin=30.0, coalescent={"runin": 3})


def test_shortcut_slot():
    sc = ShortcutFounders(n_founders=10, weights=np.array([3., 1.]), names=("a", "b"),
                          params={"edges": (0.0, 10.0, 50.0)})
    assert FounderSource.from_dict(sc.to_dict()) == sc
    assert sc.layout().region.tolist() == [0] * 8 + [1] * 2
    with pytest.raises(ValueError, match="RegionalHistory"):
        sc.draw(None, np.random.default_rng(0))
    with pytest.raises(ValueError, match="unknown keys"):
        ShortcutFounders(n_founders=10, weights=np.array([3., 1.]), names=("a", "b"),
                         params={"switch_rate": 1.0})


def test_panmictic_runin_is_refused_with_structured_founders():
    for f in (_src(), _hist(), _src().spec):
        check_panmictic_runin(f, 0)
        with pytest.raises(ValueError, match="D-0198"):
            check_panmictic_runin(f, 5)
    one = MsprimeFounders(history=RegionalHistory(weights=np.array([1.0]), names=("GB",)),
                          n_founders=5, runin=30.0, coalescent=UNIFORM)
    assert not one.structured
    check_panmictic_runin(one, 5)
    check_panmictic_runin(Coalescent(samples={"pop": 5}, **UNIFORM), 5)


# -- a population on the map ----------------------------------------------------------------

def _structure():
    from popstatgensim.population.structure import Dispersal, Structure

    return Structure.map(4, 3, 60, 10.0, Dispersal(stay=0.5, scale=8.0, long=0.1))


def test_pedigree_only_population_uses_the_layout_without_msprime(_cache):
    src = _src(60)
    S = _structure()
    w = np.asarray(S.sizes, dtype=float)
    rm = RegionMap.from_labels(LABELS, NAMES)
    src = src.replace(history=RegionalHistory.from_region_map(rm, w, migration=0.01,
                                                              t_merge=40.0))
    pop = psg.Population(genome=None, founders=src.spec, structure=S,
                         deme_map=src.deme_map(rm, w), seed=1, skip="pedigree_only")
    assert np.array_equal(np.asarray(pop.individuals.deme)[:60], src.layout().region)
    assert not _cache.exists() or not any(_cache.iterdir())     # nothing simulated
    pop.run(1)
    assert pop.individuals.n > 60


def test_adaptive_dtwf_window_with_regions_merging_inside_it():
    """Audit batch 5, #17: the regions merge at t_merge inside the adaptive window; their
    lineages pass to the merged deme there instead of crashing on its zero size (the merge at
    3 generations is before the 10-generation minimum, so the recursion must cross it)."""
    co = {**UNIFORM, "recent_model": ("dtwf", "adaptive")}
    src = MsprimeFounders(history=_hist(t_merge=3.0), n_founders=40, runin=30.0, coalescent=co)
    d = src.draw(Sites(select="sequence"), np.random.default_rng(3))
    assert d.has_genomes and d.founders.n_sites > 0
