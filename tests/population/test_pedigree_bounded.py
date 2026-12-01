"""The bounded pedigree algorithms (kinship by ``T D T'``, MRCAs by a generation sweep, coalescence
path counts by allele-level factorization) against the enumerating implementations they replace
(`pedigree_reference`), on the hand-built pedigrees of the tests and on random small pedigrees,
inbred and with overlapping generations, at several base generations."""

from __future__ import annotations

import itertools

import numpy as np
import pytest

from popstatgensim.population.pedigree import Pedigree

from population import pedigree_reference as ref
from population.figure_pedigrees import FIGURES, _ind, _spec
from population.pedigree_cases import random_pedigree

_SIDE_PAIRS = (("m", "m"), ("m", "p"), ("p", "m"), ("p", "p"))

#: The hand-check pedigree of tests/quantities/test_mrca_cpaths_handcheck.py.
HANDCHECK = _spec([
    _ind("A", 0), _ind("B", 0), _ind("C", 0), _ind("D", 0), _ind("E", 0), _ind("F", 0),
    _ind("s1", 1, "A", "B"), _ind("s2", 1, "A", "B"), _ind("h1", 1, "A", "C"),
    _ind("u1", 1, "D", "E"), _ind("u2", 1, "D", "E"), _ind("w", 1, "F"),
    _ind("c1", 2, "s1", "u1"), _ind("c2", 2, "s2", "u2"), _ind("n1", 2, "s1", "u2"),
    _ind("k1", 2, "h1", "w"),
])

#: The related-couple pedigree of tests/quantities/test_unrelated_mates_violated.py.
RELATED_COUPLE = _spec([
    _ind("GM", 0), _ind("GF", 0), _ind("Z", 2), _ind("Y", 3), _ind("F1", 3), _ind("F2", 3),
    _ind("S1", 1, "GM", "GF"), _ind("S2", 1, "GM", "GF"),
    _ind("c1", 2, "S2", "S1"), _ind("c2", 2, "S2", "S1"),
    _ind("e1", 3, "Z", "c1"), _ind("e2", 3, "Z", "c1"), _ind("u", 3, "Z", "c1"),
    _ind("w1", 4, "u", "Y"), _ind("w2", 4, "u", "Y"),
    _ind("d1", 4, "F1", "F2"), _ind("d2", 4, "F1", "F2"),
])


def overlapping_pedigree(n=36, seed=0, p_unknown=0.1):
    """Parents drawn from any earlier generation (overlapping generations), some unknown, in a
    small population so that inbreeding and multiple routes are common."""
    rng = np.random.default_rng(seed)
    gen = np.sort(rng.integers(0, 6, n))
    gen[:4] = 0
    mother = np.full(n, -1)
    father = np.full(n, -1)
    for i in range(n):
        earlier = np.flatnonzero(gen < gen[i])
        if earlier.size >= 2:
            m, f = rng.choice(earlier, 2, replace=False)
            if rng.random() > p_unknown:
                mother[i] = m
            if rng.random() > p_unknown:
                father[i] = f
    return Pedigree(mother, father, gen)


def _hand_built():
    peds = {name: Pedigree.from_spec(spec) for name, spec in FIGURES.items()}
    peds["handcheck"] = Pedigree.from_spec(HANDCHECK)
    peds["related_couple"] = Pedigree.from_spec(RELATED_COUPLE)
    return peds


HAND_BUILT = _hand_built()
RANDOM = {
    "random_inbred": random_pedigree(n_per_gen=8, n_gen=5, seed=11),
    "random_small": random_pedigree(n_per_gen=14, n_gen=4, seed=4),
    "overlapping": overlapping_pedigree(seed=2),
    "overlapping_unknown": overlapping_pedigree(n=30, seed=5, p_unknown=0.3),
}
ALL = {**HAND_BUILT, **RANDOM}


def _bases(ped):
    lo, hi = int(ped.generation.min()), int(ped.generation.max())
    return [None, *range(lo, hi)]


def _pairs(ped, max_pairs=400, seed=0):
    pairs = np.array(list(itertools.product(range(ped.n), repeat=2)))
    if len(pairs) > max_pairs:
        pairs = pairs[np.random.default_rng(seed).choice(len(pairs), max_pairs, replace=False)]
    return pairs[:, 0], pairs[:, 1]


@pytest.mark.parametrize("name", list(ALL))
def test_kinship_equals_the_recursion(name):
    ped = ALL[name]
    a, b = _pairs(ped)
    for base in _bases(ped):
        np.testing.assert_allclose(ped.kinship(a, b, base), ref.kinship(ped, a, b, base),
                                   rtol=1e-13, atol=1e-15)
        ind = np.arange(ped.n)
        expect = ref.kinship(ped, ped.mother.clip(0), ped.father.clip(0), base)
        known = (ped.mother >= 0) & (ped.father >= 0)
        if base is not None:
            known &= ped.generation > base
        np.testing.assert_allclose(ped.inbreeding(ind, base), np.where(known, expect, 0.0),
                                   rtol=1e-13, atol=1e-15)


@pytest.mark.parametrize("name", list(ALL))
def test_mrcas_and_clauses_equal_the_enumeration(name):
    ped = ALL[name]
    a, b = _pairs(ped)
    for base in _bases(ped):
        n_mrca, t_hat = ped.mrca_pairs(a, b, base)
        clauses = ped.max_mrcas_pairs(a, b, base)
        mates = ped.unrelated_mates_pairs(a, b, base)
        for k, (x, y) in enumerate(zip(a, b)):
            t, m = ref.mrca(ped, x, y, base)
            assert ped.mrca(x, y, base) == (t, m)
            assert (n_mrca[k], t_hat[k]) == (len(m), -np.inf if t is None else t)
            expect = ref.max_mrcas(ped, x, y, base)
            assert {key: (int(v[k]) if key == "n_mrca" else bool(v[k]))
                    for key, v in clauses.items()} == expect
            expect = ref.unrelated_mates(ped, x, y, base)
            assert {key: (bool(v[k]) if key == "violated" else int(v[k]))
                    for key, v in mates.items()} == expect
            assert ped.ancestors_or_self(x, base) == ref.ancestors_or_self(ped, x, base)


@pytest.mark.parametrize("name", list(ALL))
def test_coalescence_tally_equals_the_enumeration(name):
    ped = ALL[name]
    a, b = _pairs(ped, max_pairs=150, seed=1)
    for base in _bases(ped):
        tally = ped.coalescence_tally_pairs(a, b, base)
        for k, (x, y) in enumerate(zip(a, b)):
            expect = ref.coalescence_tally(ped, x, y, base)
            one = ped.coalescence_tally(x, y, base)
            for s, uv in enumerate(_SIDE_PAIRS):
                n, w = expect[uv]
                assert one[uv][0] == n and tally[k, s, 0] == n
                assert one[uv][1] == pytest.approx(w, rel=1e-13, abs=1e-15)
                assert tally[k, s, 1] == pytest.approx(w, rel=1e-13, abs=1e-15)


def test_path_counts_fall_back_to_python_integers(monkeypatch):
    """Generations of full-sibling mating, with the int64 guard lowered so that the path-count
    sums take the Python-integer route: the counts are still exact."""
    import popstatgensim.population.pedigree as pedigree_module

    monkeypatch.setattr(pedigree_module, "_INT_EXACT_LIMIT", 4.0)
    n_gen = 10
    mother = [-1, -1]
    father = [-1, -1]
    gen = [0, 0]
    for g in range(1, n_gen + 1):
        m, f = 2 * (g - 1), 2 * (g - 1) + 1
        mother += [m, m]
        father += [f, f]
        gen += [g, g]
    ped = Pedigree(np.array(mother), np.array(father), np.array(gen))
    base = n_gen - 7
    a, b = ped.n - 2, ped.n - 1
    expect = ref.coalescence_tally(ped, a, b, base)
    got = ped.coalescence_tally(a, b, base)
    for uv in _SIDE_PAIRS:
        assert got[uv][0] == expect[uv][0]
        assert got[uv][1] == pytest.approx(expect[uv][1], rel=1e-13)


def test_small_budget_chunks_give_the_same_values():
    ped = RANDOM["random_inbred"]
    a, b = _pairs(ped)
    expect = (ped.kinship(a, b), ped.max_mrcas_pairs(a, b)["violated"],
              ped.coalescence_tally_pairs(a, b))
    small = random_pedigree(n_per_gen=8, n_gen=5, seed=11)
    small.sweep_budget = 50
    np.testing.assert_allclose(small.kinship(a, b), expect[0], rtol=1e-13, atol=1e-15)
    np.testing.assert_array_equal(small.max_mrcas_pairs(a, b)["violated"], expect[1])
    np.testing.assert_allclose(small.coalescence_tally_pairs(a, b), expect[2], rtol=1e-13,
                               atol=1e-15)
