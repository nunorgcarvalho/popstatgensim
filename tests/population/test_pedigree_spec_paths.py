"""Pedigree specs (psgs.pedigree/1) and pedigree paths with several mating chains."""

from __future__ import annotations

import itertools

import numpy as np
import pytest

from popstatgensim.population.pedigree import PEDIGREE_SCHEMA, Pedigree
from popstatgensim.theory.relatives import PathSignature, predicted_cov

from population.figure_pedigrees import FIGURES, PATH_EXAMPLE, STEP_SIB


# -- specs ------------------------------------------------------------------------------------

@pytest.mark.parametrize("name", sorted(FIGURES))
def test_spec_round_trip(name):
    spec = FIGURES[name]
    ped = Pedigree.from_spec(spec)
    assert ped.n == len(spec["individuals"])
    assert ped.labels == tuple(r["id"] for r in spec["individuals"])
    assert ped.to_spec() == spec
    again = Pedigree.from_spec(ped.to_spec())
    np.testing.assert_array_equal(again.mother, ped.mother)
    np.testing.assert_array_equal(again.mate_edges, ped.mate_edges)


def test_spec_labels_index_and_sex():
    ped = Pedigree.from_spec(STEP_SIB)
    assert ped.index("C") == 2
    np.testing.assert_array_equal(ped.index(["G", "A"]), [6, 0])
    assert ped.label(4) == "E" and ped.label([0, 1]) == ("A", "B")
    assert ped.sex.tolist() == [0, 1, 0, 1, -1, -1, -1]
    with pytest.raises(KeyError):
        ped.index("Z")
    # childless matings are mates, and parent couples are implied
    edges = {tuple(ped.label(e)) for e in ped.mate_edges}
    assert edges == {("A", "B"), ("B", "C"), ("C", "D")}
    unlabeled = Pedigree([-1, -1, 0], [-1, -1, 1], [0, 0, 1])
    with pytest.raises(ValueError, match="no labels"):
        unlabeled.index("A")
    assert unlabeled.to_spec()["individuals"][2] == {"id": "2", "generation": 1,
                                                     "mother": "0", "father": "1"}


def _spec(rows, **kw):
    return {"schema": PEDIGREE_SCHEMA, "individuals": rows, **kw}


@pytest.mark.parametrize("bad, match", [
    ({"schema": "psgs.pedigree/2", "individuals": [{"id": "A", "generation": 0}]}, "schema"),
    (_spec([]), "non-empty"),
    (_spec([{"id": "A", "generation": 0}], extra=1), "unknown keys"),
    (_spec([{"id": "A", "generation": 0, "height": 0}]), "unknown keys"),
    (_spec([{"id": "A"}]), "needs 'id' and 'generation'"),
    (_spec([{"id": 3, "generation": 0}]), "non-empty string"),
    (_spec([{"id": "A", "generation": 0.5}]), "integer"),
    (_spec([{"id": "A", "generation": 0}, {"id": "A", "generation": 0}]), "duplicate"),
    (_spec([{"id": "A", "generation": 1, "mother": "Z"}]), "not listed"),
    (_spec([{"id": "A", "generation": 0}, {"id": "B", "generation": 0},
            {"id": "C", "generation": 1, "mother": "A", "father": "B"},
            {"id": "D", "generation": 1, "mother": "B", "father": "A"}]), "both as a mother"),
    (_spec([{"id": "A", "generation": 0}, {"id": "B", "generation": 0, "mother": "A"}]),
     "earlier generation"),
    (_spec([{"id": "A", "generation": 0}], matings=[["A", "Z"]]), "not listed"),
    (_spec([{"id": "A", "generation": 0}], matings=[["A"]]), "pair of ids"),
])
def test_spec_validation(bad, match):
    with pytest.raises(ValueError, match=match):
        Pedigree.from_spec(bad)


def test_negative_generations_keep_kinship():
    """Spec generations are any integers; kinship treats only true founders as unrelated."""
    rows = [{"id": "A", "generation": -2}, {"id": "B", "generation": -2},
            {"id": "C", "generation": -1, "mother": "A", "father": "B"},
            {"id": "D", "generation": -1, "mother": "A", "father": "B"}]
    ped = Pedigree.from_spec(_spec(rows))
    assert ped.kinship(2, 3) == pytest.approx(0.25)
    assert ped.kinship(2, 2) == pytest.approx(0.5)


# -- paths with several mating chains ---------------------------------------------------------

def test_path_example_figure():
    """fig:path-example: PedPath(i,j) = (Lin(i,D), Mu(D,F), Lin(Q,F), Mu(Q,L), Lin(L,j)), and
    its chain digraph with d_lin, d_mu and N_o per chain (inventory R7)."""
    ped = Pedigree.from_spec(PATH_EXAMPLE)
    i, j = ped.index("i"), ped.index("j")
    assert ped.paths(i, j, max_depth=4, max_mating=4) == []     # one chain is not enough
    paths = ped.paths(i, j, max_depth=4, max_mating=4, max_chains=2)
    assert len(paths) == 1
    (p,) = paths
    assert [(c.kind, ped.label(c.nodes)) for c in p.chains] == [
        ("lineal", ("i", "C", "D")), ("mating", ("D", "E", "F")),
        ("lineal", ("F", "G", "H", "Q")), ("mating", ("Q", "R", "K", "L")),
        ("lineal", ("L", "j"))]
    assert [c.length for c in p.lineal_chains] == [2, 3, 1]                 # d_lin
    assert [(c.length, c.n_o) for c in p.mating_chains] == [(2, 0), (3, 2)]  # d_mu, N_o
    assert ped.label([c.source for c in p.lineal_chains]) == ("i", "Q", "L")
    # Lin(Q,F) is climbed against its arrow, from F up to Q
    assert [c.ascending for c in p.lineal_chains] == [False, True, False]
    assert p.signature == PathSignature(6, 2, ((2, 0), (3, 2)), "source", "sink",
                                        mating_round_ids=((0, 0), (0, 0, 0)))
    assert p.name == "Lin6-Mu[2/0,3/2]-snk+src"
    assert (p.steps_a, p.steps_b, p.n_mu) == (-2, 1, 5)
    # chain digraph: i -> Lin(i,D) -> Mu(D,F) <- Lin(Q,F) <- Mu(Q,L) -> Lin(L,j) -> j
    assert set(p.digraph()) == {("a", 0), (0, 1), (2, 1), (3, 2), (3, 4), (4, "b")}
    # read from j, the same path reversed
    (q,) = ped.paths(j, i, max_depth=4, max_mating=4, max_chains=2)
    assert q.nodes == tuple(reversed(p.nodes))
    assert q.signature == p.signature.swapped()
    assert q.signature.mating_chains == ((3, 2), (2, 0))
    # the path product takes any number of chains
    cov = predicted_cov(p.signature, 1.0, 0.3, 0.2, phenotypic=False)
    w1 = 0.2 * 0.3                      # (N_mu, N_o) = (2, 0): c(2)
    w2 = 0.25 * (0.2 * 0.3 ** 2 + 2 * 0.2 * 0.3 + 0.2)  # (3, 2)
    assert cov == pytest.approx(((1 + 0.2) / 2) ** 4 * w1 * w2)


def test_relate_passes_max_chains():
    ped = Pedigree.from_spec(PATH_EXAMPLE)
    i, j = ped.index("i"), ped.index("j")
    assert not ped.relate(i, j, max_depth=4, max_mating=4).related
    r = ped.relate(i, j, max_depth=4, max_mating=4, max_chains=2)
    assert r.related and r.name == "Lin6-Mu[2/0,3/2]-snk+src"
    with pytest.raises(ValueError, match="max_chains"):
        ped.paths(i, j, max_chains=0)


# -- an independent enumerator of the path rules ----------------------------------------------

def _random_pedigree(seed: int, n_gen: int = 4, n0: int = 6):
    rng = np.random.default_rng(seed)
    mother, father, gen, mates = [], [], [], []

    def add(g, m=-1, f=-1):
        mother.append(m)
        father.append(f)
        gen.append(g)
        return len(gen) - 1

    layer = [add(0) for _ in range(n0)]
    for g in range(1, n_gen):
        pool = layer + [add(g - 1) for _ in range(int(rng.integers(0, 3)))]
        nxt = []
        for _ in range(int(rng.integers(2, 5))):
            m, f = rng.choice(pool, size=2, replace=False)
            for _ in range(int(rng.integers(0, 3))):
                nxt.append(add(g, int(m), int(f)))
            mates.append((int(m), int(f)))
        if len(pool) >= 2 and rng.random() < 0.7:
            u, v = rng.choice(pool, size=2, replace=False)
            mates.append((int(u), int(v)))          # a childless mating
        layer = nxt + [add(g) for _ in range(2 - len(nxt))]
    return Pedigree(mother, father, gen, mates=np.array(mates).reshape(-1, 2))


def _brute_paths(ped, a, b, max_depth, max_mating, max_chains):
    """Every simple run of edges from a to b, cut into chains and filtered by the rules."""
    nbr = {x: [] for x in range(ped.n)}
    for u, v in ped.mate_edges:
        nbr[int(u)].append((int(v), "mu"))
        nbr[int(v)].append((int(u), "mu"))
    for c in range(ped.n):
        for par in (ped.mother[c], ped.father[c]):
            if par >= 0:
                nbr[c].append((int(par), "up"))
                nbr[int(par)].append((c, "down"))
    limit = max_chains * max_mating + (max_chains + 1) * max_depth
    found = set()

    def other_parent(child, par):
        m, f = int(ped.mother[child]), int(ped.father[child])
        return f if par == m else m if par == f else -1

    def check(nodes, kinds):
        runs = [[kinds[0], [nodes[0], nodes[1]]]]
        for k in range(1, len(kinds)):
            if kinds[k] == runs[-1][0]:
                runs[-1][1].append(nodes[k + 1])
            elif "mu" not in (kinds[k], runs[-1][0]):
                return None                                  # two lineal chains meet
            else:
                runs.append([kinds[k], [nodes[k], nodes[k + 1]]])
        n_mating = sum(r[0] == "mu" for r in runs)
        if n_mating == 0 and len(runs) > 1 or n_mating > max_chains:
            return None
        for kind, ns in runs:
            if len(ns) - 1 > (max_mating if kind == "mu" else max_depth):
                return None
        chains = []
        for k, (kind, ns) in enumerate(runs):
            if kind != "mu":
                continue
            n_o = 0
            for side, lk in ((0, k - 1), (-1, k + 1)):
                if not 0 <= lk < len(runs):
                    continue
                lkind, lns = runs[lk]
                x = ns[side]
                if lk < k:          # lineal chain before: its source is x if it walked up to x
                    is_src, c = lkind == "up", lns[-2]
                    inner = ns[1]
                else:               # lineal chain after: its source is x if it walks down
                    is_src, c = lkind == "down", lns[1]
                    inner = ns[-2]
                if is_src:
                    n_o += 1
                    if inner != other_parent(c, x):
                        return None
            if len(ns) == 2 and n_o == 1:
                return None
            chains.append((len(ns) - 1, n_o))
        return tuple(chains)

    def dfs(nodes, kinds):
        x = nodes[-1]
        if x == b:
            sig = check(nodes, kinds)
            if sig is not None:
                found.add((tuple(nodes), sig))
            return
        if len(kinds) >= limit:
            return
        for y, kind in nbr[x]:
            if y not in nodes:
                dfs(nodes + [y], kinds + [kind])

    dfs([a], [])
    return found


@pytest.mark.parametrize("seed", range(6))
def test_paths_match_brute_force(seed):
    ped = _random_pedigree(seed)
    limits = dict(max_depth=2, max_mating=3, max_chains=2)
    n_multi = 0
    for a, b in itertools.combinations(range(ped.n), 2):
        got = {(p.nodes, p.signature.mating_chains)
               for p in ped.paths(a, b, **limits)}
        assert got == _brute_paths(ped, a, b, **limits), (seed, a, b)
        n_multi += sum(len(c) > 1 for _, c in got)
    if seed == 0:
        assert n_multi > 0, "the random pedigrees should contain two-chain paths"


@pytest.mark.parametrize("seed", range(3))
def test_one_chain_paths_unchanged_by_max_chains(seed):
    ped = _random_pedigree(seed + 10)
    for a, b in itertools.combinations(range(ped.n), 2):
        one = ped.paths(a, b, max_depth=3, max_mating=3)
        two = ped.paths(a, b, max_depth=3, max_mating=3, max_chains=2)
        assert [p for p in two if p.signature.n_mating_chains <= 1] == one
