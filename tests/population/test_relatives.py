"""Vectorized relative-pair enumeration, checked by hand and against brute-force relate()."""

import importlib.util
import itertools
from pathlib import Path

import numpy as np
import pytest

from popstatgensim.population import relatives as R
from popstatgensim.population.pedigree import Pedigree
from popstatgensim.population.relations import (
    RELATION_SETS, RELATIONS, enumerate_relation, get_relation)
from popstatgensim.theory.relatives import PathSignature


def _load_cases():
    """Shared pedigree builders (tests/population/pedigree_cases.py), loaded by path because
    pytest runs in importlib mode, where test modules cannot import their neighbors."""
    spec = importlib.util.spec_from_file_location(
        "_pedigree_cases", Path(__file__).with_name("pedigree_cases.py"))
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


_cases = _load_cases()
build = _cases.build
mating_chain_pedigree = _cases.mating_chain_pedigree
random_pedigree = _cases.random_pedigree

# Same family as test_pedigree.py.
#   gen0: 0 1 2 3 4
#   gen1: 5=(0,1) 6=(0,1) 7=(2,1) 8=(4,3) 10=(4,3)
#   gen2: 9=(5,8) 11=(6,10) 12=(7,10)
FAMILY = {5: (0, 1), 6: (0, 1), 7: (2, 1), 8: (4, 3), 10: (4, 3),
          9: (5, 8), 11: (6, 10), 12: (7, 10)}


@pytest.fixture(scope="module")
def family():
    return build(FAMILY, 13)


def as_set(pairs):
    return set(map(tuple, np.asarray(pairs).tolist()))


# -- hand-built family -------------------------------------------------------------------

def test_family_classes(family):
    assert as_set(R.full_siblings(family)) == {(5, 6), (8, 10)}
    assert as_set(R.half_siblings(family)) == {(5, 7), (6, 7), (11, 12)}
    assert as_set(R.paternal_half_siblings(family)) == {(5, 7), (6, 7), (11, 12)}
    assert as_set(R.maternal_half_siblings(family)) == set()
    assert as_set(R.mates(family)) == {(0, 1), (1, 2), (3, 4), (5, 8), (6, 10), (7, 10)}
    assert as_set(R.parent_offspring(family)) == {
        (m, c) for c, (m, f) in FAMILY.items()} | {(f, c) for c, (m, f) in FAMILY.items()}
    assert (0, 9) in as_set(R.grandparent_grandchild(family))
    assert as_set(R.first_cousins(family)) == {(9, 11), (9, 12)}
    assert as_set(R.half_first_cousins(family)) == {(9, 12), (11, 12)}
    assert as_set(R.avuncular(family)) == {(5, 11), (6, 9), (8, 11), (8, 12), (10, 9)}
    assert as_set(R.half_avuncular(family)) == {(7, 9), (7, 11), (5, 12), (6, 12)}
    assert as_set(R.parents_of_mates(family)) >= {(0, 3), (0, 4), (1, 3), (1, 4)}


def test_outputs_are_sorted_unique_int64(family):
    for name in [n for n, r in RELATIONS.items() if n != "self" and not r.sampled]:
        pairs = enumerate_relation(family, name)
        assert pairs.dtype == np.int64 and pairs.ndim == 2 and pairs.shape[1] == 2
        assert np.array_equal(pairs, np.unique(pairs, axis=0))
        assert np.all(pairs[:, 0] != pairs[:, 1])


def test_individuals_restricts_both_members(family):
    sub = [5, 6, 9, 11]
    assert as_set(R.full_siblings(family, sub)) == {(5, 6)}
    assert as_set(R.first_cousins(family, sub)) == {(9, 11)}
    assert as_set(R.avuncular(family, sub)) == {(5, 11), (6, 9)}
    with pytest.raises(ValueError, match="global indices"):
        R.full_siblings(family, [99])


def test_step_siblings_need_a_linking_mating():
    # 4 = (0, 1), 5 = (2, 3); 1 and 2 mated without children
    p = build({4: (0, 1), 5: (2, 3)}, 6, mates=[[1, 2]])
    assert as_set(R.step_siblings(p)) == {(4, 5)}
    assert p.relate(4, 5).name == "step siblings"
    assert as_set(R.step_siblings(build({4: (0, 1), 5: (2, 3)}, 6))) == set()


def test_sibling_ladder_pairs():
    for n_mu, spec in [(1, "full_siblings"), (2, "half_siblings"), (3, "step_siblings")]:
        p, a, b = mating_chain_pedigree(n_mu)
        assert (min(a, b), max(a, b)) in as_set(enumerate_relation(p, spec))
    p, a, b = mating_chain_pedigree(4)
    assert as_set(R.enumerate_paths(p, 1, 1, 4)) == {(a, b)}


def test_avuncular_drops_an_aunt_who_is_also_the_parent():
    """2 and 3 are full sibs and the parents of 4: 2 is 4's parent, never its aunt."""
    p = build({2: (0, 1), 3: (0, 1), 4: (2, 3)}, 5)
    assert as_set(R.avuncular(p)) == set()
    assert as_set(R.parent_offspring(p)) >= {(2, 4), (3, 4)}


def test_full_siblings_from_two_unions_of_one_couple():
    """A couple recorded as two unions (e.g. two rounds) still has full-sibling children."""
    p = Pedigree([-1, -1, 0, 0], [-1, -1, 1, 1], [0, 0, 1, 1], union=[-1, -1, 0, 0])
    assert as_set(R.full_siblings(p)) == {(2, 3)}


def test_children_with_an_unknown_parent_are_not_siblings():
    p = Pedigree([-1, -1, 0, 0], [-1, -1, -1, 1], [0, 0, 1, 1])
    assert R.full_siblings(p).shape == (0, 2)
    assert R.half_siblings(p).shape == (0, 2)


def test_collateral_general_and_validation(family):
    assert as_set(R.collateral(family, 0, 0)) == as_set(R.full_siblings(family))
    assert as_set(R.collateral(family, 0, 0, half=True)) == as_set(R.half_siblings(family))
    with pytest.raises(ValueError, match="non-negative"):
        R.collateral(family, -1, 0)
    with pytest.raises(ValueError, match="n_mu"):
        R.enumerate_paths(family, 1, 1, 0)
    assert R.enumerate_paths(family, 1, 0, 1).shape == (0, 2)  # the (1, 1) cell


def test_enumerate_relation_dispatch(family, monkeypatch):
    for name, rel in RELATIONS.items():
        kw = {"rng": np.random.default_rng(0)} if rel.sampled else {}
        kw2 = {"rng": np.random.default_rng(0)} if rel.sampled else {}
        assert np.array_equal(enumerate_relation(family, name, **kw), rel.enumerate(family, **kw2))
    assert np.array_equal(enumerate_relation(family, "Mates"), enumerate_relation(family, "mates"))
    for old in ("spouses", "full_sibs", "parent_parent"):
        with pytest.raises(ValueError, match="unknown relation"):
            enumerate_relation(family, old)
    with pytest.raises(ValueError, match="unknown relation"):
        enumerate_relation(family, "not_a_class")
    # several mating chains: matched pair by pair, on a bounded number of members
    multi = PathSignature(6, 2, ((2, 0), (3, 2)), "source", "sink")
    assert enumerate_relation(family, multi).shape[1] == 2
    import popstatgensim.population.relations as relations

    monkeypatch.setattr(relations, "MULTI_CHAIN_LIMIT", 3)
    with pytest.raises(NotImplementedError, match="restrict the cohort"):
        enumerate_relation(family, multi)
    with pytest.raises(ValueError, match="inconsistent"):
        enumerate_relation(family, PathSignature(2, 0, ((1, 0),), "sink", "source"))


def test_signature_enumeration_merges_splits(family):
    """(4, 2, ((1, 2),)) is first cousins and great-avuncular alike."""
    sig = PathSignature(4, 2, ((1, 2),))
    expected = as_set(R.first_cousins(family))
    for a, b in R.collateral(family, 0, 2).tolist():
        expected.add((min(a, b), max(a, b)))
    assert as_set(enumerate_relation(family, sig)) == expected
    lineal = enumerate_relation(family, PathSignature(2, 0, (), "sink", "source"))
    assert as_set(lineal) == {(b, a) for a, b in R.grandparent_grandchild(family).tolist()}


# -- brute force: enumeration == relate on every pair of a sample -------------------------

STRUCTURES = [
    # (steps_a, steps_b, n_mu): siblings ladder, collateral, in-law and mating structures
    (1, 1, 1), (1, 1, 2), (1, 1, 3), (1, 1, 4),
    (1, 2, 1), (2, 2, 1), (1, 2, 2), (2, 2, 2), (2, 3, 1), (1, 3, 1),
    (0, 0, 1), (0, 0, 2), (0, 0, 3), (-1, -1, 1), (-1, 0, 1), (-1, 0, 2),
    (0, 1, 2), (0, 2, 2), (-1, 1, 2), (-1, 2, 2), (-2, -1, 1), (1, -1, 3),
]

NAMED = {
    "full_siblings": (1, 1, 1), "half_siblings": (1, 1, 2), "step_siblings": (1, 1, 3),
    "avuncular": (1, 2, 1), "half_avuncular": (1, 2, 2), "first_cousins": (2, 2, 1),
    "half_first_cousins": (2, 2, 2), "first_cousins_once_removed": (2, 3, 1),
    "second_cousins": (3, 3, 1), "mates": (0, 0, 1), "parents_of_mates": (-1, -1, 1),
}


def brute_force(ped, sample, max_depth=4, max_mating=4):
    """{(a, b, structure)} over ordered pairs of the sample, from relate's path lists."""
    found = set()
    for a, b in itertools.combinations(sample.tolist(), 2):
        for p in ped.relate(a, b, max_depth=max_depth, max_mating=max_mating).paths:
            found.add((a, b, (p.steps_a, p.steps_b, p.n_mu)))
            found.add((b, a, (p.steps_b, p.steps_a, p.n_mu)))
    return found


def oriented(found, structure):
    sa, sb, _ = structure
    pairs = {(a, b) for a, b, s in found if s == structure}
    if sa == sb:
        pairs = {(min(a, b), max(a, b)) for a, b in pairs}
    return pairs


@pytest.fixture(scope="module", params=[
    dict(n_per_gen=60, n_gen=4, seed=3),
    dict(n_per_gen=14, n_gen=4, p_second_round=1.0, seed=11),   # loops, heavy inbreeding
])
def brute_case(request):
    ped = random_pedigree(**request.param)
    rng = np.random.default_rng(request.param["seed"])
    later = np.flatnonzero(ped.generation >= 1)
    sample = np.sort(np.concatenate([
        rng.choice(later, min(50, later.size), replace=False),
        rng.choice(np.flatnonzero(ped.generation == 0), 6, replace=False),
    ]))
    return ped, sample, brute_force(ped, sample)


def test_brute_force_fixtures_have_rounds_and_loops(brute_case):
    """Both fixtures have two matching rounds; the small one also has mate-graph cycles,
    so chains of several lengths join some pairs."""
    ped, _, found = brute_case
    assert ped.n_rounds == 2
    assert len(found) > 500
    if ped.n < 100:
        assert not ped.is_mating_forest()


@pytest.mark.parametrize("structure", STRUCTURES)
def test_enumerate_paths_agrees_with_brute_force(brute_case, structure):
    ped, sample, found = brute_case
    got = as_set(R.enumerate_paths(ped, *structure, individuals=sample))
    assert got == oriented(found, structure)


@pytest.mark.parametrize("depth", [1, 2, 3])
def test_lineal_agrees_with_brute_force(brute_case, depth):
    ped, sample, found = brute_case
    assert as_set(R.lineal(ped, depth, sample)) == oriented(found, (-depth, 0, 0))


@pytest.mark.parametrize("name", sorted(NAMED))
def test_named_classes_agree_with_brute_force(brute_case, name):
    """Named classes are their path structure, minus lineal pairs for collateral classes."""
    ped, sample, found = brute_case
    structure = NAMED[name]
    expected = oriented(found, structure)
    sa, sb, _ = structure
    if sa > 0 and sb > 0 and sa != sb:
        lineal = {(a, b) for a, b, s in found if s[2] == 0 and s[0] != 0}
        expected -= lineal
    got = as_set(enumerate_relation(ped, name, sample))
    if name == "mates":                    # listed female first: compare unordered pairs
        got = {(min(a, b), max(a, b)) for a, b in got}
    assert got == expected


def test_signature_enumeration_agrees_with_brute_force(brute_case):
    ped, sample, _ = brute_case
    sigs = [PathSignature(2, 2, ((n, 2),)) for n in (1, 2, 3)] + [
        PathSignature(4, 2, ((1, 2),)), PathSignature(3, 2, ((2, 2),)),
        PathSignature(2, 0, ((1, 0),), "source", "source"),
        PathSignature(1, 1, ((2, 1),), "terminal_mating", "sink"),
        PathSignature(0, 0, ((2, 0),), "terminal_mating", "terminal_mating"),
    ]
    for sig in sigs:
        expected = set()
        for a, b in itertools.combinations(sample.tolist(), 2):
            for p in ped.paths(a, b, max_depth=4, max_mating=4):
                if p.signature.key != sig.key:
                    continue
                if p.signature.proband_A_case == sig.proband_A_case:
                    expected.add((a, b))
                if p.signature.proband_B_case == sig.proband_A_case:
                    expected.add((b, a))
        if sig.proband_A_case == sig.proband_B_case:
            expected = {(min(a, b), max(a, b)) for a, b in expected}
        assert as_set(enumerate_relation(ped, sig, sample)) == expected, sig


# -- scale -------------------------------------------------------------------------------

def big_population(n_per_gen, n_gen, seed=0):
    """Random mating with ~30% re-pairing, built with numpy only (no per-individual loop)."""
    rng = np.random.default_rng(seed)
    n = n_per_gen * n_gen
    mother = np.full(n, -1, dtype=np.int64)
    father = np.full(n, -1, dtype=np.int64)
    gen = np.repeat(np.arange(n_gen), n_per_gen)
    half = n_per_gen // 2
    for g in range(1, n_gen):
        base = (g - 1) * n_per_gen
        fem = base + rng.permutation(half)
        mal = base + half + rng.permutation(half)
        extra = rng.random(half) < 0.3
        um = np.concatenate([fem, fem[extra]])
        uf = np.concatenate([mal, rng.permutation(mal)[: extra.sum()]])
        pick = rng.integers(0, um.size, n_per_gen)
        sl = slice(g * n_per_gen, (g + 1) * n_per_gen)
        # females first in each generation, so parents are sorted by sex
        mother[sl] = um[pick]
        father[sl] = uf[pick]
    return Pedigree(mother, father, gen)


def test_enumeration_at_scale_is_vectorized():
    """10^5 individuals per generation: every standard class in well under a minute."""
    import time
    ped = big_population(100_000, 3)
    last = np.flatnonzero(ped.generation == 2)
    t0 = time.perf_counter()
    counts = {name: enumerate_relation(ped, name, last).shape[0]
              for name in ("full_siblings", "half_siblings", "first_cousins",
                           "half_first_cousins", "mates")}
    elapsed = time.perf_counter() - t0
    assert counts["full_siblings"] > 0 and counts["first_cousins"] > 0
    assert elapsed < 60


@pytest.mark.slow
def test_enumeration_at_a_million_per_generation():
    ped = big_population(1_000_000, 3, seed=1)
    last = np.flatnonzero(ped.generation == 2)
    for name in ("full_siblings", "half_siblings", "first_cousins", "avuncular"):
        assert enumerate_relation(ped, name, last if name != "avuncular" else None).shape[0] > 0
    mat = ped.kinship_matrix(last[:100_000], base_generation=0)
    assert mat.shape == (100_000, 100_000)


def test_registry_entries_and_sets(family):
    assert "spouses" not in RELATIONS and "parents_of_spouses" not in RELATIONS
    assert RELATIONS["mates"].symmetric and not RELATIONS["parent_offspring"].symmetric
    assert get_relation("parent_offspring").role_i == "parent"
    for name, rel in RELATIONS.items():
        assert rel.name == name
        if rel.sampled:
            continue
        pairs = rel.enumerate(family)
        if rel.symmetric and name != "self":       # the family has no sexes: mates are (lo, hi)
            assert np.all(pairs[:, 0] < pairs[:, 1])
        if rel.signature is not None and name != "self":
            assert rel.signature.proband_A_case == rel.signature.proband_B_case or not rel.symmetric \
                or name in ("mates", "parents_of_mates")
    for names in RELATION_SETS.values():
        assert all(n in RELATIONS for n in names)
    assert set(RELATION_SETS["nuclear_family"]) <= set(RELATION_SETS["close_family"])
    assert not {"self", "unrelated", "random"} & set(RELATION_SETS["named"])


def test_mates_are_listed_female_first_when_sexes_are_known():
    # 2 (male) mated 3 (female), 0 (female) mated 1 (male); the relation stays symmetric
    ped = build({4: (0, 1), 5: (3, 2)}, 6)
    sexed = type(ped)(ped.mother, ped.father, ped.generation, sex=[0, 1, 1, 0, 0, 1])
    assert as_set(enumerate_relation(ped, "mates")) == {(0, 1), (2, 3)}
    assert as_set(enumerate_relation(sexed, "mates")) == {(0, 1), (3, 2)}
    assert get_relation("mates").symmetric and get_relation("mates").role_i == "member"


def _random_family_pedigree(seed=0, n0=40, generations=4):
    rng = np.random.default_rng(seed)
    parents, n, prev = {}, n0, np.arange(n0)
    for _ in range(generations):
        mo = rng.permutation(prev[prev % 2 == 0])
        fa = rng.permutation(prev[prev % 2 == 1])
        k = min(mo.size, fa.size)
        kids = []
        for m, f in zip(mo[:k], fa[:k]):
            for _ in range(2):
                parents[n] = (int(m), int(f))
                kids.append(n)
                n += 1
        prev = np.array(kids)
    return build(parents, n)


def test_sampled_relations():
    ped = _random_family_pedigree()
    rel = get_relation("unrelated")
    assert rel.sampled and rel.symmetric and rel.signature is None
    with pytest.raises(ValueError, match="rng"):
        enumerate_relation(ped, "unrelated")
    with pytest.raises(TypeError, match="sampled"):
        enumerate_relation(ped, "full_siblings", rng=np.random.default_rng(0))
    last = np.flatnonzero(ped.generation == ped.generation.max())
    pairs = enumerate_relation(ped, "unrelated", last, rng=np.random.default_rng(1), n_pairs=200,
                               depth=2)
    assert pairs.shape == (200, 2) and np.all(pairs[:, 0] < pairs[:, 1])
    assert np.array_equal(pairs, np.unique(pairs, axis=0))
    assert np.all(np.isin(pairs, last))
    assert np.all(ped.kinship(pairs[:, 0], pairs[:, 1], ped.generation.max() - 2) == 0)
    sibs = as_set(enumerate_relation(ped, "full_siblings", last))
    assert not sibs & as_set(pairs)
    again = enumerate_relation(ped, "unrelated", last, rng=np.random.default_rng(1), n_pairs=200,
                               depth=2)
    assert np.array_equal(pairs, again)                  # the stream decides the draw
    # one generation's pairs only, spread over generations in proportion
    both = np.flatnonzero(ped.generation >= ped.generation.max() - 1)
    p2 = enumerate_relation(ped, "unrelated", both, rng=np.random.default_rng(2), n_pairs=100)
    assert np.all(ped.generation[p2[:, 0]] == ped.generation[p2[:, 1]])
    # random: any distinct pairs; a small set gives all of its pairs
    r = enumerate_relation(ped, "random", np.arange(5), rng=np.random.default_rng(0), n_pairs=50)
    assert as_set(r) == {(a, b) for a in range(5) for b in range(a + 1, 5)}
    r = enumerate_relation(ped, "random", None, rng=np.random.default_rng(0))
    assert r.shape == (ped.n, 2) and np.array_equal(r, np.unique(r, axis=0))


def test_mother_and_father_offspring(family):
    po = as_set(R.parent_offspring(family))
    mo, fa = as_set(R.mother_offspring(family)), as_set(R.father_offspring(family))
    assert mo | fa == po and not (mo & fa)
    assert all(family.mother[c] == m for m, c in mo)
    assert all(family.father[c] == f for f, c in fa)
