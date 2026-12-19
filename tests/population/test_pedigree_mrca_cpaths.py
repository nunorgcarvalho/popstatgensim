"""Pairwise pedigree distances, most recent common ancestors and coalescence paths, on the
writeup's figure pedigrees (inventory R6, R26-R28) and against the kinship recursion."""

from __future__ import annotations

import itertools
import math

import numpy as np
import pytest

from popstatgensim.population.pedigree import Pedigree

from population.figure_pedigrees import (DOUBLE_HALF_COUSINS, FRACTIONAL_DEGREE, IBD_COUSINS,
                                         STEP_SIB)


def _pair(ped, x, y):
    return ped.index(x), ped.index(y)


# -- mating distance (fig:step-sib, R6) ---------------------------------------------------------

def test_step_sib_mating_distances():
    """"Each parent is d_mu = 0 to themselves ... 1 to their own mate ... 2 to their mate's other
    mate ... 3 across the whole chain ... every pair [of offspring] is d_mu = infinity"."""
    ped = Pedigree.from_spec(STEP_SIB)
    d = lambda x, y: float(ped.mating_distance(*_pair(ped, x, y)))   # noqa: E731
    assert [d(x, x) for x in "ABCD"] == [0, 0, 0, 0]
    assert [d("A", "B"), d("B", "C"), d("C", "D")] == [1, 1, 1]
    assert [d("A", "C"), d("B", "D")] == [2, 2]
    assert d("A", "D") == 3
    assert all(d(x, y) == math.inf for x, y in itertools.combinations("EFG", 2))
    assert ped.label(ped.mating_chain(*_pair(ped, "A", "D"))) == ("A", "B", "C", "D")
    assert ped.mating_chain(*_pair(ped, "E", "F")) is None
    assert ped.mating_chain(0, 0) == (0,)
    # vectorized and symmetric
    a, b = np.arange(7).repeat(7), np.tile(np.arange(7), 7)
    D = ped.mating_distance(a, b).reshape(7, 7)
    np.testing.assert_array_equal(D, D.T)
    assert D[0, 3] == 3


def test_mating_distance_matches_bfs_with_cycles():
    rng = np.random.default_rng(3)
    n = 40
    edges = {tuple(sorted(rng.choice(n, 2, replace=False))) for _ in range(45)}
    ped = Pedigree(np.full(n, -1), np.full(n, -1), np.zeros(n), mates=np.array(sorted(edges)))
    assert not ped.is_mating_forest()
    adj = {x: set() for x in range(n)}
    for u, v in edges:
        adj[u].add(v)
        adj[v].add(u)

    def bfs(s):
        dist, frontier = {s: 0}, [s]
        while frontier:
            nxt = []
            for x in frontier:
                for y in adj[x]:
                    if y not in dist:
                        dist[y] = dist[x] + 1
                        nxt.append(y)
            frontier = nxt
        return dist

    a, b = np.arange(n).repeat(n), np.tile(np.arange(n), n)
    D = ped.mating_distance(a, b)
    expect = [bfs(int(x)).get(int(y), math.inf) for x, y in zip(a, b)]
    np.testing.assert_array_equal(D, expect)
    for x, y in [(0, 5), (7, 30)]:
        chain = ped.mating_chain(x, y)
        assert chain is None if D[x * n + y] == math.inf else len(chain) - 1 == D[x * n + y]


# -- lineal distance and ancestry -------------------------------------------------------------

def test_lineal_distance_and_is_ancestor():
    ped = Pedigree.from_spec(FRACTIONAL_DEGREE)
    G1, F1, M, i, j = ped.index(["G1", "F1", "M", "i", "j"])
    assert ped.is_ancestor([G1, F1, M, i, G1], [i, i, j, G1, G1]).tolist() == \
        [True, True, True, False, False]
    assert ped.lineal_distance([G1, i, i, M], [i, G1, j, M]).tolist() == [2, 2, math.inf, 0]
    for x, y in itertools.product(range(ped.n), repeat=2):
        anc = x != y and x in ped.ancestors_or_self(y)
        assert bool(ped.is_ancestor(x, y)) == anc


# -- MRCAs and Max-MRCAs ------------------------------------------------------------------------

def test_ibd_cousins_mrcas_and_coalescence_paths():
    """fig:ibd-cousins: MRCAs are the paternal grandparents; "Four such possible coalescence
    paths exist, each of length 4"; Theta = 1/16; only the paternal-paternal IBD state is
    nonzero (R26)."""
    ped = Pedigree.from_spec(IBD_COUSINS)
    i, j = _pair(ped, "i", "j")
    t_hat, mrcas = ped.mrca(i, j)
    assert t_hat == 0 and ped.label(mrcas) == ("GM", "GF")
    assert ped.max_mrcas(i, j)["violated"] is False
    assert ped.relative_class(i, j) == "full"
    paths = ped.coalescence_paths(i, j)
    assert len(paths) == 4 and {c.length for c in paths} == {4}
    assert {(ped.label(c.source[0]), c.source[1]) for c in paths} == {
        ("GM", "m"), ("GM", "p"), ("GF", "m"), ("GF", "p")}
    assert all((c.u, c.v) == ("p", "p") for c in paths)
    # the well-behaved constraints: the chains' first two states agree, the rest are fixed
    for c in paths:
        assert c.states_a[:2] == c.states_b[:2]
        assert c.states_a[2:] == c.states_b[2:] == ("p",)
    tally = ped.coalescence_tally(i, j)
    assert tally[("p", "p")] == (4, 0.25)
    assert all(tally[k] == (0, 0.0) for k in [("m", "m"), ("m", "p"), ("p", "m")])
    assert ped.kinship(i, j) == pytest.approx(1 / 16)
    assert sum(2.0 ** -c.length for c in paths) / 4 == pytest.approx(1 / 16)


def test_double_half_cousins_violate_max_mrcas():
    """fig:double-half-cousins: "Every pair of mates is unrelated and i and j only share two
    common ancestors. Yet i and j are not full-relatives in the usual sense" (R28)."""
    ped = Pedigree.from_spec(DOUBLE_HALF_COUSINS)
    i, j = _pair(ped, "i", "j")
    e = ped.mate_edges
    assert np.all(ped.kinship(e[:, 0], e[:, 1]) == 0)                    # unrelated mates
    assert ped.label(sorted(ped.common_ancestors(i, j))) == ("M", "P")   # two common ancestors
    assert ped.mating_distance(*_pair(ped, "M", "P")) == 1               # the MRCAs are mates
    check = ped.max_mrcas(i, j)
    assert check == {"n_mrca": 2, "more_than_two": False, "no_shared_child": True,
                     "stray_ancestor": False, "violated": True}
    # two MRCAs and four paths of length 4 like full first cousins, but from two half sides
    tally = ped.coalescence_tally(i, j)
    assert tally[("m", "m")] == (2, 0.125) and tally[("p", "p")] == (2, 0.125)
    assert ped.kinship(i, j) == pytest.approx(1 / 16)


def test_fractional_degree():
    """fig:fractional-degree: Theta = 1/8 + 1/16 = 3/16 and d_deg = -log2(3/8) ~ 1.42; the
    grandparents are common ancestors that are not ancestors of the MRCA M (R27)."""
    ped = Pedigree.from_spec(FRACTIONAL_DEGREE)
    i, j = _pair(ped, "i", "j")
    theta = float(ped.kinship(i, j))
    assert theta == pytest.approx(3 / 16)
    assert -math.log2(2 * theta) == pytest.approx(-math.log2(3 / 8))
    assert round(-math.log2(2 * theta), 2) == 1.42
    t_hat, mrcas = ped.mrca(i, j)
    assert t_hat == 1 and ped.label(mrcas) == ("M",)
    check = ped.max_mrcas(i, j)
    assert check["stray_ancestor"] and check["violated"] and not check["no_shared_child"]
    lengths = sorted(c.length for c in ped.coalescence_paths(i, j))
    assert lengths == [2, 2, 4, 4, 4, 4]          # 1/8 through M, 1/16 through G1 and G2
    e = ped.mate_edges
    assert np.all(ped.kinship(e[:, 0], e[:, 1]) == 0)


def _family():
    """Three generations: full and half siblings, cousins, an avuncular pair, double first
    cousins (two brothers married to two sisters)."""
    rows = [("g1", 0, None, None), ("g2", 0, None, None), ("g3", 0, None, None),
            ("g4", 0, None, None), ("x", 0, None, None),
            ("s1", 1, "g1", "g2"), ("s2", 1, "g1", "g2"), ("s3", 1, "g1", "x"),
            ("b1", 1, "g3", "g4"), ("b2", 1, "g3", "g4"), ("o", 1, None, None),
            ("c1", 2, "s1", "b1"), ("c2", 2, "s2", "b2"), ("c3", 2, "s3", "o"),
            ("c4", 2, "s1", "b1")]
    spec = {"schema": "psgs.pedigree/1", "individuals": [
        {"id": k, "generation": g, **({"mother": m} if m else {}), **({"father": f} if f else {})}
        for k, g, m, f in rows]}
    return Pedigree.from_spec(spec)


@pytest.mark.parametrize("x, y, cls, n, violated", [
    ("c1", "c1", "self", 1, False),
    ("s1", "c1", "lineal", 1, False),
    ("g1", "c1", "lineal", 1, False),
    ("c1", "c4", "full", 2, False),           # full siblings
    ("s1", "s3", "half", 1, False),           # maternal half siblings
    ("s3", "c1", "half", 1, False),           # half avuncular
    ("c1", "c3", "half", 1, False),           # half first cousins
    ("s3", "b1", "unrelated", 0, False),
    ("c1", "c2", "many_mrcas", 4, True),      # double first cousins
])
def test_relative_classes_and_max_mrcas(x, y, cls, n, violated):
    ped = _family()
    a, b = _pair(ped, x, y)
    assert ped.relative_class(a, b) == cls
    check = ped.max_mrcas(a, b)
    assert check["n_mrca"] == n and check["violated"] is violated
    if cls == "unrelated":
        assert ped.mrca(a, b) == (None, ())


def test_base_generation_limits_common_ancestors():
    ped = _family()
    c1, c2 = _pair(ped, "c1", "c2")
    assert ped.mrca(c1, c2, base_generation=1) == (None, ())
    s1, s2 = _pair(ped, "s1", "s2")
    assert ped.relative_class(s1, s2, base_generation=1) == "unrelated"
    assert ped.relative_class(s1, s2, base_generation=0) == "full"


# -- coalescence paths against the kinship recursion ------------------------------------------

def _inbred_pedigree(seed, n_gen=5, size=6):
    """Small closed population: every generation mates among the previous one's members, so
    mates are often relatives and individuals inbred."""
    rng = np.random.default_rng(seed)
    mother, father, gen = [], [], []
    prev = []
    for g in range(n_gen):
        cur = []
        for _ in range(size):
            if g == 0:
                mother.append(-1)
                father.append(-1)
            else:
                m, f = rng.choice(len(prev) // 2, 2) * 2 + np.array([0, 1])
                mother.append(prev[m])
                father.append(prev[f])
            gen.append(g)
            cur.append(len(gen) - 1)
        prev = cur
    return Pedigree(mother, father, gen)


@pytest.mark.parametrize("seed", range(4))
@pytest.mark.parametrize("base", [None, 1])
def test_coalescence_path_sum_is_kinship(seed, base):
    """eq:kinship-cpaths on inbred pedigrees: (1/4) sum 2^-|C| over Cset(i,j) = Theta_hat."""
    ped = _inbred_pedigree(seed)
    ids = np.flatnonzero(ped.generation >= 3)
    for a, b in itertools.combinations_with_replacement(ids.tolist(), 2):
        paths = ped.coalescence_paths(a, b, base_generation=base)
        total = sum(2.0 ** -c.length for c in paths) / 4
        assert total == pytest.approx(float(ped.kinship(a, b, base)), abs=1e-12), (a, b)
        tally = ped.coalescence_tally(a, b, base_generation=base)
        assert sum(n for n, _ in tally.values()) == len(paths)
        if a == b:
            # each allele with itself, and each path between the two alleles twice
            f = float(ped.inbreeding([a], base)[0])
            assert tally[("m", "m")] == (1, 1.0) and tally[("p", "p")] == (1, 1.0)
            assert tally[("m", "p")] == tally[("p", "m")]
            assert tally[("m", "p")][1] == pytest.approx(f, abs=1e-12)
        for c in paths:
            assert set(c.chain_a[1:]).isdisjoint(c.chain_b[1:])
            assert c.chain_a[0] == c.chain_b[0] == c.source
            assert c.chain_a[-1] == (a, c.u) and c.chain_b[-1] == (b, c.v)


def test_coalescence_paths_options_and_guard():
    ped = _inbred_pedigree(0, n_gen=8)
    a = int(np.flatnonzero(ped.generation == 7)[0])
    one = ped.coalescence_paths(a, a, "m", "p")
    assert all((c.u, c.v) == ("m", "p") for c in one)
    with pytest.raises(ValueError, match="both u and v"):
        ped.coalescence_paths(a, a, "m")
    with pytest.raises(ValueError, match="sides"):
        ped.coalescence_paths(a, a, "x", "m")
    with pytest.raises(ValueError, match="base_generation"):
        ped.coalescence_paths(a, a, max_chains=50)


def test_coalescence_paths_through_identical_twins_are_genetic():
    """Audit batch 5, #5: the allele graph follows genetic parents (`mz_alias`), as the F and
    path-count memos do. Founders 0 (F) and 1 (M); identical twins 2 and 3 (male); founder 4
    (F); child 5 of (4, 3) and children 6, 7 of (4, 2)."""
    from popstatgensim.population.pedigree import Pedigree

    mo = [-1, -1, 0, 0, -1, 4, 4, 4]
    fa = [-1, -1, 1, 1, -1, 3, 2, 2]
    gen = [0, 0, 1, 1, 1, 2, 2, 2]
    sex = [0, 1, 1, 1, 0, 0, 0, 0]
    co = [-1, -1, 3, 2, -1, -1, -1, -1]
    mz = [-1, -1, 1, 1, -1, -1, -1, -1]
    p = Pedigree(mo, fa, gen, sex, co_twin=co, twin_mz=mz)
    t = lambda a, b: p.coalescence_tally_pairs([a], [b], 0)[0]  # noqa: E731
    # the self-pair of the second twin's child is that of the first twin's child
    np.testing.assert_array_equal(t(5, 5), t(6, 6))
    assert np.isfinite(t(5, 5)).all()
    np.testing.assert_array_equal(t(5, 5)[0], [1.0, 1.0])
    # children of the two identical twins are genetically full sibs
    np.testing.assert_array_equal(t(5, 6), t(6, 7))
    np.testing.assert_array_equal(t(5, 6)[3], [2.0, 0.5])
    # the twins themselves are one genome
    np.testing.assert_array_equal(t(2, 3), t(2, 2))
    # sum of 2^-|C| / 4 is the (genetic) pedigree kinship
    for a, b in ((5, 6), (5, 5), (2, 3), (5, 0)):
        assert t(a, b)[:, 1].sum() / 4 == pytest.approx(p.kinship(a, b, base_generation=0))
        listed = p.coalescence_paths(a, b, base_generation=0)
        assert sum(2.0 ** -c.length for c in listed) / 4 == pytest.approx(
            p.kinship(a, b, base_generation=0))
    tally = p.coalescence_tally(5, 6, base_generation=0)
    assert tally[("p", "p")] == (2, 0.5)
