"""Per-generation cohort yields: the sizing formula N_latest = n_cohort / sum_g s_g y_g, the
optional ``generation_yields`` block of a simulation profile and its fallback to one yield."""

from __future__ import annotations

import pytest

from helpers.profile_toys import (population_doc, simulation_doc, targets_doc, window_doc,
                                  write_root)
from popstatgensim import profiles
from popstatgensim.profiles import ProfileError, Registry
from popstatgensim.profiles.build import (check_generation_yields, cohort_per_latest,
                                          cohort_split, size_from_generation_yields,
                                          size_from_yield)

pytestmark = pytest.mark.filterwarnings("ignore")


# -- the formula ----------------------------------------------------------------------------------

def test_constant_sizes_reduce_to_one_yield():
    y = {0: 0.002, -1: 0.02, -2: 0.005}
    for n in (1, 49, 50, 2500, 20_000, 500_000):
        want = size_from_yield(n, sum(y.values()))
        assert size_from_generation_yields(n, y) == want
        assert size_from_generation_yields(n, y, {}) == want
        assert size_from_generation_yields(n, y, {0: 1.0, -1: 1.0, -2: 1.0}) == want
        assert size_from_generation_yields(n, y, lambda n_: None) == want


def test_known_trajectory():
    y = {0: 0.01, -1: 0.02}
    # s_{-1} = 1.5: sum s y = 0.01 + 0.03 = 0.04, so 1,000 asks for 25,000 in the latest
    assert cohort_per_latest(y, {-1: 1.5}) == pytest.approx(0.04)
    assert size_from_generation_yields(1000, y, {0: 1.0, -1: 1.5}) == 25_000
    assert size_from_generation_yields(1001, y, {-1: 1.5}) == 25_026      # ceil, then even
    split = cohort_split(y, {-1: 1.5})
    assert split == pytest.approx({0: 0.25, -1: 0.75})
    # the expected cohort at that size is the request
    n = size_from_generation_yields(5000, y, {-1: 1.5})
    assert n * cohort_per_latest(y, {-1: 1.5}) == pytest.approx(5000, abs=0.04 * 2)


def test_trajectory_depending_on_the_size_settles():
    y = {0: 0.01, -1: 0.02}

    def rel(n):            # generation -1 has a fixed 30,000 people (a curve above a tail)
        return {0: 1.0, -1: 30_000 / n}

    n = size_from_generation_yields(1000, y, rel)
    # 0.01 n + 0.02 * 30,000 = 1,000  ->  n = 40,000
    assert n == 40_000
    assert 0.01 * n + 0.02 * 30_000 == pytest.approx(1000)


def test_yields_are_checked():
    assert check_generation_yields({"0": 0.1, "-1": 0.2}) == {0: 0.1, -1: 0.2}
    for bad in ({}, {1: 0.1}, {"x": 0.1}, {0: 1.5}, {0: -0.1}, {0: 0.0}, {0.5: 0.1}, [0.1]):
        with pytest.raises(ValueError):
            check_generation_yields(bad)
    with pytest.raises(ValueError):
        size_from_generation_yields(0, {0: 0.1})


# -- the profile block ----------------------------------------------------------------------------

def _reg(tmp_path, **sim_extra):
    sim = simulation_doc(**sim_extra)
    if "generation_yields" in sim_extra and "cohort_yield" not in sim_extra:
        sim.pop("cohort_yield")
    root = write_root(tmp_path / "root", [population_doc(), window_doc(), sim, targets_doc()],
                      None)
    return Registry([root], package=False)


def test_fallback_and_equivalence(tmp_path):
    old = _reg(tmp_path / "a").simulation("toy_asc@1")
    assert old.generation_yields is None and old.cohort_split() is None
    assert old.cohort_yield == 0.25 and old.population_size(50) == 200
    # the same total split over generations, constant sizes: the same population
    new = _reg(tmp_path / "b", generation_yields={
        "values": {0: 0.05, -1: 0.15, -2: 0.05}, "se": {0: 0.001, -1: 0.002, -2: 0.001},
        "measured": {"how": "made up"}}).simulation("toy_asc@1")
    assert new.cohort_yield == pytest.approx(0.25)
    for n in (49, 50, 1000):
        assert new.population_size(n) == old.population_size(n)
    assert new.cohort_split() == pytest.approx({0: 0.2, -1: 0.6, -2: 0.2})
    assert new.digest != old.digest
    d = new.describe()
    assert d["generation_yields"] == {"0": 0.05, "-1": 0.15, "-2": 0.05}
    assert d["cohort_yield"] == pytest.approx(0.25)
    # se and measured are metadata: not in the digest
    other = _reg(tmp_path / "c", generation_yields={
        "values": {0: 0.05, -1: 0.15, -2: 0.05}}).simulation("toy_asc@1")
    assert other.digest == new.digest
    # the build record carries the yields and the expected split
    pop = new.population(50, seed=3, run=False)
    size = profiles.build_record(pop)["size"]
    assert size["n_per_generation"] == 200 and size["generation_yields"]["-1"] == 0.15
    assert size["expected_split"]["-1"] == pytest.approx(0.6)


def test_one_of_the_two_yields(tmp_path):
    with pytest.raises(ProfileError, match="not both"):
        _reg(tmp_path / "a", generation_yields={"values": {0: 0.1}},
             cohort_yield=0.25).simulation("toy_asc@1")
    with pytest.raises(ProfileError, match="cohort_yield"):
        root = write_root(tmp_path / "b", [population_doc(), window_doc(),
                                           {k: v for k, v in simulation_doc().items()
                                            if k != "cohort_yield"}], None)
        Registry([root], package=False).simulation("toy_asc@1")
    for bad in ({"values": {1: 0.1}}, {"vals": {0: 0.1}}, {"values": {0: 0.1}, "x": 1},
                {"values": {0: 0.1}, "se": {0: -1}}):
        with pytest.raises(ProfileError):
            _reg(tmp_path / f"c{len(str(bad))}", generation_yields=bad).simulation("toy_asc@1")


# -- the packaged versions ------------------------------------------------------------------------

def test_released_versions_unchanged():
    for v in (1, 2, 3, 4, 5):
        s = profiles.simulation(f"ukb_like@{v}")
        assert s.generation_yields is None
        assert s.digest == s.recorded_digest and not s.problems()


def test_ukb_like_6_sizes_from_its_trajectory():
    s = profiles.simulation("ukb_like@6")
    assert s.generation_yields is not None
    rel = s.relative_sizes(100_000)
    # the births tail: generation -1 (born 1941-1970) is 1.15 times the latest
    assert rel[-1] == pytest.approx(22274561 / 19338173, rel=1e-4)
    for n in (2500, 20_000):
        N = s.population_size(n)
        rN = s.relative_sizes(N)            # s_g at the size itself (the tail is rounded)
        expect = n / sum(rN.get(g, 1.0) * y for g, y in s.generation_yields.items())
        assert abs(N - expect) <= 4         # rounding of the tail sizes and to even
    assert s.cohort_yield == pytest.approx(
        sum(rel[g] * y for g, y in s.generation_yields.items()), rel=1e-3)
    assert sum(s.cohort_split().values()) == pytest.approx(1.0)
    # a flat tail: s_g = 1 in the tail, the same yields
    sc = dict(s.population_profile.params()["size_curve"], tail_shape=None)
    flat = s.modify(population={"size_curve": sc})
    assert flat.relative_sizes(100_000)[-1] == pytest.approx(1.0, abs=1e-4)
    assert flat.population_size(20_000) == size_from_yield(20_000,
                                                           sum(s.generation_yields.values()))
    card = profiles.card("simulation:ukb_like@6")
    assert "Per-generation yields" in card and "share of the cohort" in card
