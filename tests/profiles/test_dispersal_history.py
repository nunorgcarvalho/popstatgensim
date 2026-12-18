"""Mobility that changes over the run-in (D-0176): ``dispersal_history`` of the UK-like population
family. Earlier epochs differ from the recent one only in their kernels; the map (cells, sizes,
names, coords) is the same in every epoch."""

from __future__ import annotations

import numpy as np
import pytest

import popstatgensim as psg
from popstatgensim import profiles
from popstatgensim.profiles.families.ukb_like import UK1900To1970

EARLY = {"stay": 0.95, "scale": 12.0, "long": 0.01, "balance": True}
STILL = {"stay": 1.0, "scale": 25.4, "long": 0.0}


def test_epochs_cover_the_run_and_check_themselves():
    fam = profiles.population("uk_1900_1970@3", generations=8,
                              dispersal_history=[{"generations": 5, "dispersal": EARLY}]).family
    eps = fam._epochs()
    assert [e[0] for e in eps] == [5, 3]
    assert eps[0][1] == EARLY and eps[1][1] == fam.dispersal
    assert eps[0][2] == fam.family_moves            # left out: the profile's own family moves
    base = profiles.population("uk_1900_1970@3").family.to_dict()
    base.pop("kind")
    base["generations"] = 8
    for bad in ([{"generations": 8, "dispersal": EARLY}],            # nothing left for the recent epoch
                [{"generations": 0, "dispersal": EARLY}],
                [{"generations": 2.5, "dispersal": EARLY}],
                [{"generations": 2}],
                [{"generations": 2, "dispersal": EARLY, "extra": 1}],
                [{"generations": 2, "dispersal": {**EARLY, "stay": 1.5}}]):
        with pytest.raises(ValueError):
            UK1900To1970(**{**base, "dispersal_history": bad})
    no_map = {**base, "density": None, "dispersal": None, "family_moves": None,
              "later_move": None}
    with pytest.raises(ValueError):
        UK1900To1970(**{**no_map, "dispersal_history": [{"generations": 2, "dispersal": EARLY}]})


def test_structures_differ_only_in_their_kernels():
    fam = profiles.population(
        "uk_1900_1970@3", generations=8,
        dispersal_history=[{"generations": 3, "dispersal": STILL, "family_moves": None},
                           {"generations": 2, "dispersal": EARLY}]).family
    eps = fam.structures(100_000)
    assert [g for g, _ in eps] == [3, 2, 3]
    last = fam.structure(100_000)
    assert eps[-1][1] == last
    for _, S in eps:
        assert np.array_equal(S.coords, last.coords)
        assert S.sizes == last.sizes and S.names == last.names
        assert S.later_move == last.later_move and S.births == last.births
    assert eps[0][1].family_moves is None and eps[0][1].dispersal.long == 0.0
    assert eps[1][1].dispersal.scale == 12.0 and eps[1][1].family_moves == last.family_moves
    # without a history, one epoch: the structure itself
    one = profiles.population("uk_1900_1970@3").family
    assert one.structures(100_000) == [(one.generations, one.structure(100_000))]


def test_build_makes_one_phase_per_epoch_and_leaves_released_versions_alone():
    sim = profiles.simulation("ukb_like@3").modify(population={
        "generations": 6, "dispersal_history": [{"generations": 4, "dispersal": EARLY}]})
    ny = sim.population_size(300)
    ps, _ = sim.population_profile._prepare(ny, 1, True,
                                            {"genome": psg.GenomeMap.human_like(50)})
    d = ps.to_dict()
    assert [ph["generations"] for ph in d["schedule"]] == [4, 2]
    assert d["structure"]["dispersal"]["long"] == EARLY["long"]
    assert d["schedule"][0].get("structure") is None
    assert d["schedule"][1]["structure"]["dispersal"]["long"] == 0.08
    assert d["schedule"][1]["structure"]["coords"] == d["structure"]["coords"]
    # a released version without a history builds exactly as before: one phase
    ps3, _ = profiles.simulation("ukb_like@3").population_profile._prepare(
        ny, 1, True, {"genome": psg.GenomeMap.human_like(50)})
    assert [ph["generations"] for ph in ps3.to_dict()["schedule"]] == [10]



def test_panmictic_runin_takes_the_oldest_epochs_generations():
    """A panmictic run-in comes first; the epochs of mobility fill the rest, the oldest ones
    shortened (or dropped) by the run-in's length."""
    hist = [{"generations": 2, "dispersal": STILL, "family_moves": None},
            {"generations": 3, "dispersal": EARLY}]
    for runin, want, longs in ((1, [1, 1, 3, 3], [0.0, 0.01, 0.08]),
                               (3, [3, 2, 3], [0.01, 0.08]),
                               (5, [5, 3], [0.08])):
        sim = profiles.simulation("ukb_like@3").modify(population={
            "generations": 8, "panmictic_runin": runin, "dispersal_history": hist})
        ny = sim.population_size(300)
        ps, _ = sim.population_profile._prepare(ny, 1, True,
                                                {"genome": psg.GenomeMap.human_like(50)})
        d = ps.to_dict()
        assert [ph["generations"] for ph in d["schedule"]] == want
        assert d["schedule"][0].get("structure") is None
        assert d["schedule"][1]["deme_map"] is not None and "mating" in d["schedule"][1]
        assert [ph["structure"]["dispersal"]["long"] for ph in d["schedule"][1:]] == longs

def test_early_epoch_is_in_force_while_it_runs():
    """Under a kernel where nobody moves, every adult of the early epoch mates where it was born;
    the recent epoch's kernel is the one in force at the end."""
    sim = profiles.simulation("ukb_like@3").modify(population={
        "generations": 4,
        "dispersal_history": [{"generations": 3, "dispersal": STILL, "family_moves": None}]})
    pop = sim.population(300, population_seed=3, genome=psg.GenomeMap.human_like(50))
    assert len(pop.schedule) == 2 and pop.schedule[1]["structure"] is not None
    assert pop.structure.dispersal.long == 0.08
    ind = pop.individuals
    gen = np.asarray(ind.generation)
    home = np.asarray(ind.attrs["home_deme"])
    birth = np.asarray(ind.deme)
    # adults born in generations 1-2 mated in the early epoch (the founders, generation 0, carry
    # the founder layer's deme numbering, not the map's cells, so they are left out)
    early = (gen >= 1) & (gen <= 2) & (home >= 0)
    late = (gen == 3) & (home >= 0)          # adults who mated in generation 4 (recent epoch)
    assert early.sum() > 100 and late.sum() > 100
    assert np.all(home[early] == birth[early])
    assert np.mean(home[late] != birth[late]) > 0.05
    # children of the early epoch were born where their parents mated (no family moves)
    kids = np.flatnonzero((gen >= 1) & (gen <= 3))
    mom = np.asarray(ind.mother)[kids]
    assert np.all(birth[kids] == home[mom])


def test_version_7_carries_the_refitted_history():
    p = profiles.population("uk_1900_1970@7")
    eps = p.family.structures(10_000)
    assert [g for g, _ in eps] == [27, 3]
    early, recent = eps[0][1], eps[1][1]
    assert recent.dispersal.long == 0.08 and recent.family_moves.long == 0.06
    assert early.dispersal.long == pytest.approx(0.0187)
    # the family moves' long share is scaled by the adults' factor
    assert early.family_moves.long / 0.06 == pytest.approx(early.dispersal.long / 0.08)
    assert early.coords is recent.coords or np.array_equal(early.coords, recent.coords)
    assert profiles.simulation("ukb_like@7").population_profile.label == p.label
