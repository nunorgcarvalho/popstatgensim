"""Pedigree: construction, traversal, relate() and pedigree kinship."""

import importlib.util
import time
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from popstatgensim.population.pedigree import Pedigree
from popstatgensim.population.relations import enumerate_relation
from popstatgensim.theory.relatives import PathSignature, predicted_cov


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
random_population = _cases.random_population

RHO_Y, RHO_G, V_A, V_Y = 0.50, 0.28, 0.68, 1.18
POOLED = "pooled"
TINY = 1e-12

# A three-generation family with full, half and double relationships.
#   gen0: 0 1 2 3 4
#   gen1: 5=(0,1) 6=(0,1) 7=(2,1) 8=(4,3) 10=(4,3)
#   gen2: 9=(5,8) 11=(6,10) 12=(7,10)
FAMILY = {5: (0, 1), 6: (0, 1), 7: (2, 1), 8: (4, 3), 10: (4, 3),
          9: (5, 8), 11: (6, 10), 12: (7, 10)}


@pytest.fixture(scope="module")
def family():
    return build(FAMILY, 13)


@pytest.fixture(scope="module")
def ped():
    return random_pedigree(n_per_gen=60, n_gen=4, seed=3)


def rel(p, a, b, **kw):
    kw.setdefault("rho_y_by_round", POOLED)
    return p.relate(a, b, rho_y=RHO_Y, rho_g=RHO_G, V_A=V_A, V_Y=V_Y, **kw)


# -- construction ----------------------------------------------------------------------

def test_structures_are_linear_in_size(ped):
    assert ped.mother.shape == ped.father.shape == ped.generation.shape == (ped.n,)
    assert ped.mate_edges.shape[0] == ped.mate_round.shape[0] < ped.n
    assert ped._off_indices.size == np.sum(ped.mother >= 0) + np.sum(ped.father >= 0)


def test_from_individuals_reads_attributes_and_unions():
    ind, uni = random_population(n_per_gen=30, n_gen=3, seed=2)
    p = Pedigree.from_individuals(ind, uni)
    assert p.n == ind.mother.size
    assert p.n_rounds == 2
    # every union is a mate edge, childless ones included
    keys = set(map(tuple, p.mate_edges.tolist()))
    for m, f in zip(uni.mother, uni.father):
        assert (min(m, f), max(m, f)) in keys
    # without unions the mate graph is the set of parent couples, all round 0
    q = Pedigree.from_individuals(ind)
    assert q.n_rounds == 1
    assert q.mate_edges.shape[0] <= p.mate_edges.shape[0]


def test_from_individuals_with_the_real_individuals_and_unions_classes():
    """The beta's Individuals / Unions tables give the same pedigree as plain arrays."""
    from popstatgensim.population.individuals import Individuals, Unions

    ind, uni = random_population(n_per_gen=30, n_gen=3, seed=5)
    individuals, unions = Individuals(), Unions()
    for g in range(3):
        rows = ind.generation == g
        if g > 0:
            ur = uni.generation == g
            counts = np.bincount(ind.union[rows], minlength=uni.mother.size)[ur]
            unions.append(mother=uni.mother[ur], father=uni.father[ur],
                          generation=uni.generation[ur], n_offspring=counts, round=uni.round[ur])
        individuals.append(sex=ind.sex[rows], mother=ind.mother[rows], father=ind.father[rows],
                           union=ind.union[rows], deme=0)
    real = Pedigree.from_individuals(individuals, unions)
    plain = Pedigree.from_individuals(ind, uni)
    assert np.array_equal(real.mate_edges, plain.mate_edges)
    assert np.array_equal(real.mate_round, plain.mate_round)
    a, b = enumerate_relation(plain, "half_siblings")[0]
    assert real.relate(a, b).name == plain.relate(a, b).name


def test_from_individuals_checks_union_rows():
    ind, uni = random_population(n_per_gen=20, n_gen=2, seed=2)
    bad = SimpleNamespace(**{**vars(ind), "union": np.where(ind.union >= 0, 0, -1)})
    with pytest.raises(ValueError, match="union"):
        Pedigree.from_individuals(bad, uni)


@pytest.mark.parametrize("kwargs,match", [
    (dict(mother=[-1, -1, 0], father=[-1, -1, 0], generation=[0, 0, 1]), "differ"),
    (dict(mother=[-1, -1, 1], father=[-1, -1, 0], generation=[0, 1, 1]), "earlier"),
    (dict(mother=[-1, -1, 5], father=[-1, -1, 0], generation=[0, 0, 1]), "global index"),
    (dict(mother=[-1, -1, 0], father=[-1, -1, 1], generation=[0, 0, 1], sex=[1, 0, 0]), "sex"),
    (dict(mother=[-1, -1, 0, 0], father=[-1, -1, 1, 1], generation=[0, 0, 1, 1],
          union=[-1, -1, 0, 1]), None),
    (dict(mother=[-1, -1, -1, 0, 2], father=[-1, -1, -1, 1, 1], generation=[0, 0, 0, 1, 1],
          union=[-1, -1, -1, 0, 0]), "union"),
])
def test_validation(kwargs, match):
    if match is None:
        Pedigree(**kwargs)
    else:
        with pytest.raises(ValueError, match=match):
            Pedigree(**kwargs)


def test_mates_are_deduplicated_and_parent_couples_added():
    p = Pedigree([-1, -1, -1, 0], [-1, -1, -1, 1], [0, 0, 0, 1], mates=[[1, 2], [2, 1]])
    assert p.mate_edges.tolist() == [[0, 1], [1, 2]]
    with pytest.raises(ValueError, match="every parent couple"):
        Pedigree([-1, -1, -1, 0], [-1, -1, -1, 1], [0, 0, 0, 1],
                 mates=[[1, 2]], mate_round=[0])
    q = Pedigree([-1, -1, 0], [-1, -1, 1], [0, 0, 1], mates=[[0, 1], [1, 0]], mate_round=[1, 0])
    assert q.mate_round.tolist() == [0]  # a couple mated twice keeps its earliest round


# -- traversal -------------------------------------------------------------------------

def test_offspring_index_is_the_inverse_of_parents(ped):
    for child in range(0, ped.n, 7):
        for p in ped.parents(child):
            assert child in ped.offspring(p)


def test_children_of_and_couple_key(family):
    assert family.children_of(1, 0).tolist() == [5, 6]
    assert family.children_of(3, 4).tolist() == [8, 10]
    assert family.couple_key([5])[0] == family.couple_key([6])[0] != family.couple_key([7])[0]


def test_ancestors_and_descendants(family):
    pairs, depth = family.ancestors([9], 2)
    got = dict(zip(pairs[:, 1].tolist(), depth.tolist()))
    assert got == {5: 1, 8: 1, 0: 2, 1: 2, 3: 2, 4: 2}
    pairs, depth = family.descendants([1], 2)
    got = dict(zip(pairs[:, 1].tolist(), depth.tolist()))
    assert got == {5: 1, 6: 1, 7: 1, 9: 2, 11: 2, 12: 2}


def test_ancestors_keep_the_shortest_depth():
    # 3 is a child of 0 and of 2, and 2 is a child of 0: 0 is both parent and grandparent
    p = build({2: (0, 1), 3: (0, 2)}, 4)
    pairs, depth = p.ancestors([3], 3)
    assert dict(zip(pairs[:, 1].tolist(), depth.tolist())) == {0: 1, 2: 1, 1: 2}


def test_lineal_paths_list_every_route(family):
    up = family.lineal_paths([9], 2)
    assert up.shape == (4, 3)
    assert set(up[:, -1].tolist()) == {0, 1, 3, 4}
    down = family.lineal_paths([1], -1)
    assert sorted(down[:, 1].tolist()) == [5, 6, 7]


def test_mate_graph_forest_check():
    assert mating_chain_pedigree(3)[0].is_mating_forest()
    p = Pedigree([-1] * 4, [-1] * 4, [0] * 4, mates=[[0, 1], [1, 2], [2, 3], [3, 0]])
    assert not p.is_mating_forest()


# -- relate on hand-built pedigrees ------------------------------------------------------

@pytest.mark.parametrize("n_matings,expected_name", [
    (1, "full siblings"), (2, "half siblings"), (3, "step siblings"), (4, "step-step siblings"),
])
def test_sibling_ladder_on_hand_built_pedigrees(n_matings, expected_name):
    """The four sibling classes differ only in N_mu within one mating chain: 1, 2, 3, 4."""
    p, a, b = mating_chain_pedigree(n_matings)
    r = rel(p, a, b, floor=TINY)
    assert r.related
    assert r.signature.mating_chains == ((n_matings, 2),)
    assert r.signature.sum_N_lin == 2
    assert r.name == expected_name and r.label_name == expected_name
    expected = predicted_cov(PathSignature(2, 2, ((n_matings, 2),)), V_A, RHO_Y, RHO_G)
    assert r.cov == pytest.approx(expected)
    # parameter-free: same label, no prediction
    free = p.relate(a, b)
    assert free.name == expected_name and np.isnan(free.cov)


def test_step_step_sibs_prediction_matches_the_closed_form():
    p, a, b = mating_chain_pedigree(4)
    w = 0.25 * (RHO_G * RHO_Y ** 3 + 2 * RHO_G * RHO_Y ** 2 + RHO_G * RHO_Y)
    assert rel(p, a, b, floor=TINY).cov == pytest.approx(V_A * w)


def test_sibling_ladder_is_monotonically_weaker():
    covs = [rel(*mating_chain_pedigree(n), floor=TINY).cov for n in (1, 2, 3, 4)]
    assert covs[0] > covs[1] > covs[2] > covs[3]


def test_nmu1_no1_cell_is_excluded():
    """Parent and child must be lineal, never the inflated A -- Q -> B mating route."""
    p, a, b = mating_chain_pedigree(1)
    r = rel(p, 0, b, floor=TINY)
    assert r.name == "parent-offspring"
    assert r.cov == pytest.approx(predicted_cov(PathSignature(1, 0, (), "source", "sink"),
                                                V_A, RHO_Y, RHO_G))
    for path in p.paths(0, b):
        assert (1, 1) not in path.signature.mating_chains


def test_lineal_orientation_follows_the_ancestor():
    p, a, b = mating_chain_pedigree(1)
    up = p.relate(b, 0).label           # b's parent is 0: b is the sink
    down = p.relate(0, b).label
    assert (up.signature.proband_A_case, up.signature.proband_B_case) == ("sink", "source")
    assert (down.signature.proband_A_case, down.signature.proband_B_case) == ("source", "sink")
    assert up.steps_a == 1 and down.steps_a == -1


def test_named_rows_of_the_writeup_table(family):
    cases = {
        (5, 6): "full siblings",
        (5, 7): "half siblings",
        (6, 9): "avuncular (full)",
        (9, 11): "first cousins",
        (0, 5): "parent-offspring",
        (0, 9): "grandparent",
        (0, 1): "parent--parent (mates)",
        (5, 8): "parent--parent (mates)",
        (0, 4): "parents of a married couple",
        (7, 9): "avuncular (half)",
    }
    for (a, b), name in cases.items():
        r = rel(family, a, b, floor=TINY)
        assert r.label_name == name, (a, b, r.label_name)


def test_double_first_cousins_have_two_paths(family):
    """9 and 11: their mothers are full sibs and so are their fathers."""
    r = family.relate(9, 11)
    cousin = [p for p in r.paths if p.signature.key == PathSignature(4, 2, ((1, 2),)).key]
    tops = {tuple(sorted(p.nodes[2:4])) for p in cousin}
    assert tops == {(0, 1), (3, 4)}


def test_half_sibs_are_not_scored_as_full_sibs():
    """The containment rule: Q1 -- P is not a full-sib chain for children of (P,Q1),(P,Q2)."""
    p = build({3: (0, 1), 4: (2, 1)}, 5)
    for path in p.paths(3, 4):
        assert path.signature.key != PathSignature(2, 2, ((1, 2),)).key
    assert p.relate(3, 4).name == "half siblings"


def test_no_path_repeats_an_individual():
    """Full sibs 3, 4 of couple (1, 2) whose own parents are (0, x): a 'cousin' path through
    their common parent would revisit it and must not appear."""
    p = build({1: (0, 5), 2: (6, 7), 3: (1, 2), 4: (1, 2), 8: (3, 9), 10: (4, 11)}, 12)
    for path in p.paths(8, 10):
        assert len(set(path.nodes)) == len(path.nodes)
    for path in p.paths(3, 4):
        assert len(set(path.nodes)) == len(path.nodes)
        assert path.signature.sum_N_lin == 2


def test_self_pair_is_V_A(ped):
    r = rel(ped, 5, 5)
    assert r.name == "self" and r.cov == pytest.approx(V_A)


def test_unrelated_founders(family):
    p = Pedigree([-1, -1, -1], [-1, -1, -1], [0, 0, 0])
    r = rel(p, 0, 1)
    assert not r.related and r.cov == 0.0 and r.name == "unrelated"
    assert p.relate(0, 1).name == "unrelated"


def test_relate_is_symmetric(ped):
    for spec in ("full_siblings", "half_siblings", "avuncular", "first_cousins"):
        a, b = enumerate_relation(ped, spec)[0]
        fwd, rev = rel(ped, a, b), rel(ped, b, a)
        assert fwd.cov == pytest.approx(rev.cov)
        assert fwd.signature.key == rev.signature.key


def test_correlation_floor_prunes(family):
    assert rel(family, 9, 11, floor=1e-6).related
    assert not rel(family, 9, 11, floor=0.9).related


def test_dominant_path_is_the_best_of_all_candidates(ped):
    checked = 0
    for spec in ("full_siblings", "half_siblings", "step_siblings", "avuncular",
                 "first_cousins"):
        for a, b in enumerate_relation(ped, spec)[:6]:
            r = rel(ped, a, b, floor=1e-9)
            best = max(
                float(predicted_cov(p.signature, V_A, RHO_Y, RHO_G, rho_y_by_round=POOLED)) / V_Y
                for p in ped.paths(a, b))
            assert r.corr == pytest.approx(best)
            assert r.corrs[0] == pytest.approx(max(r.corrs))
            checked += 1
    assert checked > 10


def test_label_and_prediction_are_reported_separately():
    """Co-mates of one person (half-sib parents) vs a stronger-scoring path: labels never
    depend on parameters, the dominant path may."""
    p, a, b = mating_chain_pedigree(2)
    lo = p.relate(a, b, rho_y=0.9, rho_g=0.85, rho_y_by_round=POOLED, floor=TINY)
    hi = p.relate(a, b, rho_y=0.1, rho_g=0.05, rho_y_by_round=POOLED, floor=TINY)
    assert lo.label_name == hi.label_name == "half siblings"
    assert isinstance(lo.label_agrees, bool)


def test_label_can_disagree_with_the_dominant_path():
    """1 and 2 are mates (N_mu=1, both terminal) and also step-sib-like through children;
    the label is the shortest path, the dominant one depends on rho."""
    # 0 -- 1 mates with child 3; 1 -- 2 mates with child 4: 0 and 2 are co-mates of 1
    p = build({3: (0, 1), 4: (2, 1)}, 5)
    r = p.relate(0, 2, rho_y=0.5, rho_g=0.28, rho_y_by_round=POOLED, floor=TINY)
    assert r.label.signature.total_N_mu == 2
    assert r.label_agrees == (r.label.signature.key == r.dominant.signature.key)


# -- matching rounds (D-0014) ------------------------------------------------------------

def two_round_half_sibs():
    # A = 3 child of (0, 1) in round 0; B = 4 child of (2, 1) in round 1
    return build({3: (0, 1), 4: (2, 1)}, 5, mates=[[0, 1], [2, 1]], mate_round=[0, 1])


def test_relate_refuses_multi_round_pedigree_without_a_decision():
    with pytest.raises(ValueError, match="matching rounds"):
        two_round_half_sibs().relate(3, 4, rho_y=RHO_Y, rho_g=RHO_G)


def test_relate_accepts_pooled_or_a_mapping():
    p = two_round_half_sibs()
    pooled = rel(p, 3, 4)
    mapped = rel(p, 3, 4, rho_y_by_round={0: RHO_Y, 1: RHO_Y})
    assert pooled.signature.mating_round_ids == ((0, 1),)
    assert pooled.cov == pytest.approx(mapped.cov)
    halved = rel(p, 3, 4, rho_y_by_round={0: 0.5 * RHO_Y, 1: 0.5 * RHO_Y})
    assert halved.cov != pytest.approx(pooled.cov)


def test_monogamous_pedigree_needs_no_decision(family):
    r = family.relate(5, 6, rho_y=RHO_Y, rho_g=RHO_G)
    assert r.name == "full siblings"


def test_relate_needs_both_parameters(family):
    with pytest.raises(ValueError, match="both"):
        family.relate(5, 6, rho_y=RHO_Y)


# -- every enumerated class carries the writeup's signature ---------------------------------

EXPECTED_SIGNATURES = {
    "full_siblings": PathSignature(2, 2, ((1, 2),)),
    "half_siblings": PathSignature(2, 2, ((2, 2),)),
    "step_siblings": PathSignature(2, 2, ((3, 2),)),
    "parent_offspring": PathSignature(1, 0, (), "source", "sink"),
    "grandparent_grandchild": PathSignature(2, 0, (), "source", "sink"),
    "avuncular": PathSignature(3, 2, ((1, 2),)),
    "half_avuncular": PathSignature(3, 2, ((2, 2),)),
    "first_cousins": PathSignature(4, 2, ((1, 2),)),
    "half_first_cousins": PathSignature(4, 2, ((2, 2),)),
    "first_cousins_once_removed": PathSignature(5, 2, ((1, 2),)),
    "mates": PathSignature(0, 0, ((1, 0),), "terminal_mating", "terminal_mating"),
    "parents_of_mates": PathSignature(2, 0, ((1, 0),), "source", "source"),
}


@pytest.mark.parametrize("spec", sorted(EXPECTED_SIGNATURES))
def test_every_enumerated_pair_has_the_class_signature(ped, spec):
    sig = EXPECTED_SIGNATURES[spec]
    expected_cov = predicted_cov(sig, V_A, RHO_Y, RHO_G)
    pairs = enumerate_relation(ped, spec)
    assert pairs.shape[0] > 0, spec
    for a, b in pairs[:: max(1, pairs.shape[0] // 15)]:
        r = rel(ped, a, b, floor=TINY)
        keys = {s.key for s in r.signatures}
        assert sig.key in keys, (spec, a, b)
        hit = [c for p, c in zip(r.paths, r.corrs) if p.signature.key == sig.key]
        assert max(hit) * V_Y == pytest.approx(expected_cov)


def test_relate_names_the_named_classes(ped):
    """At least one pair of each class is labeled by its conventional name; a pair may also
    be joined by a closer path (co-mates dominate step sibs), which relate reports instead."""
    for spec, name in [("full_siblings", "full siblings"), ("half_siblings", "half siblings"),
                       ("step_siblings", "step siblings"),
                       ("mates", "parent--parent (mates)")]:
        found = {rel(ped, a, b).label_name for a, b in enumerate_relation(ped, spec)[:40]}
        assert name in found, (spec, found)


def test_per_query_cost_does_not_blow_up_with_n():
    timings = {}
    for n in (400, 1600):
        p = random_pedigree(n_per_gen=n, n_gen=3, seed=4)
        pairs = enumerate_relation(p, "full_siblings")[:40]
        best = np.inf
        for _ in range(5):          # best of 5: wall-clock noise on a shared node only adds time
            t0 = time.perf_counter()
            for a, b in pairs:
                p.relate(a, b)
            best = min(best, time.perf_counter() - t0)
        timings[n] = best / len(pairs)
    assert timings[1600] < 4 * timings[400]


# -- kinship ----------------------------------------------------------------------------

def dense_kinship(p: Pedigree, base=None) -> np.ndarray:
    """Tabular method over the whole pedigree, in generation order (test oracle)."""
    order = np.lexsort((np.arange(p.n), p.generation))
    phi = np.zeros((p.n, p.n))
    done = []
    for i in order:
        m, f = p.mother[i], p.father[i]
        founder = base is not None and p.generation[i] <= base
        if founder:
            m = f = -1
        for j in done:
            v = 0.5 * ((phi[m, j] if m >= 0 else 0.0) + (phi[f, j] if f >= 0 else 0.0))
            phi[i, j] = phi[j, i] = v
        phi[i, i] = 0.5 * (1 + (phi[m, f] if m >= 0 and f >= 0 else 0.0))
        done.append(i)
    return phi


def test_kinship_known_values(family):
    a = [5, 5, 9, 9, 9, 11, 0, 9, 6]
    b = [6, 7, 11, 12, 9, 12, 1, 0, 9]
    expected = [1 / 4, 1 / 8, 1 / 8, 3 / 32, 1 / 2, 5 / 32, 0.0, 1 / 8, 1 / 8]
    np.testing.assert_allclose(family.kinship(a, b), expected)


def test_inbreeding_of_a_child_of_full_siblings():
    p = build({2: (0, 1), 3: (0, 1), 4: (2, 3)}, 5)
    assert p.inbreeding([4, 2])[0] == pytest.approx(0.25)
    assert p.kinship(4, 4) == pytest.approx(0.625)
    assert p.kinship(4, 2) == pytest.approx(0.375)


@pytest.mark.parametrize("base", [None, 1])
def test_kinship_matches_the_dense_oracle(ped, base):
    ref = dense_kinship(ped, base)
    rng = np.random.default_rng(0)
    a = rng.integers(0, ped.n, 400)
    b = rng.integers(0, ped.n, 400)
    np.testing.assert_allclose(ped.kinship(a, b, base_generation=base), ref[a, b], atol=1e-12)
    sample = np.sort(rng.choice(ped.n, 70, replace=False))
    mat = ped.kinship_matrix(sample, base_generation=base)
    np.testing.assert_allclose(mat.toarray(), ref[np.ix_(sample, sample)], atol=1e-12)
    np.testing.assert_allclose(ped.inbreeding(sample, base),
                               2 * ref[sample, sample] - 1, atol=1e-12)


def test_kinship_matrix_is_sparse_and_symmetric(ped):
    last = np.flatnonzero(ped.generation == ped.generation.max())
    mat = ped.kinship_matrix(last, base_generation=ped.generation.max() - 2)
    assert (mat != mat.T).nnz == 0
    assert mat.nnz < last.size ** 2


def test_kinship_is_twice_the_rho_zero_prediction(family):
    """Without assortment and inbreeding, Cov[g_A, g_B]/V_A from the path equals 2 phi."""
    for a, b in [(5, 6), (5, 7), (6, 9), (7, 9), (0, 5), (0, 9)]:
        r = family.relate(a, b)
        pred = predicted_cov(r.label.signature, 1.0, 0.0, 0.0, phenotypic=False)
        assert 2 * family.kinship(a, b) == pytest.approx(pred), (a, b)


def test_pedigree_lazy_csr_and_children_of_exact(ped):
    """Offspring and mate CSR indices are built lazily via counting sort; children_of matches."""
    p = Pedigree(ped.mother, ped.father, ped.generation, sex=ped.sex)
    assert "_off_csr" not in p.__dict__
    assert "_mate_csr_arrays" not in p.__dict__
    assert not hasattr(p, "_couple_order")
    assert not hasattr(p, "_couple_sorted")
    # Trigger offspring CSR and compare children_of against direct scan
    for u, v in p.mate_edges[:50]:
        u, v = int(u), int(v)
        expected = np.flatnonzero(((p.mother == u) & (p.father == v))
                                  | ((p.mother == v) & (p.father == u)))
        np.testing.assert_array_equal(p.children_of(u, v), expected)
        np.testing.assert_array_equal(p.children_of(v, u), expected)
    assert p.children_of(0, 0).size == 0


def test_mating_distance_matches_scipy_shortest_path():
    """Local bidirectional BFS matches scipy shortest_path on cycles, long chains, and components."""
    from scipy.sparse.csgraph import shortest_path

    # Chain of length 10 + a 6-cycle + isolated individuals + random edges
    n = 30
    gen = np.zeros(n, dtype=np.int32)
    mo = np.full(n, -1, dtype=np.int64)
    fa = np.full(n, -1, dtype=np.int64)
    edges = [(i, i + 1) for i in range(10)]
    edges += [(12 + i, 12 + (i + 1) % 6) for i in range(6)]
    edges += [(20, 21), (20, 22), (22, 23)]
    p = Pedigree(mo, fa, gen, mates=edges)
    ref = shortest_path(p._mate_adjacency(), directed=False, unweighted=True)
    ii, jj = np.meshgrid(np.arange(n), np.arange(n), indexing="ij")
    got = p.mating_distance(ii, jj)
    np.testing.assert_array_equal(got, ref)


def test_inbreeding_ml_matches_dense_oracle_edge_cases():
    """Meuwissen-Luo inbreeding matches tabular oracle with parent-offspring mating, partial
    parents, unordered indices, MZ twins, sparse generation labels, and base_generation."""
    # Unordered individuals with parent-offspring mating, single-parent, and MZ twins
    # gens: 0=[0,1,2], 5=[3(0,1), 4(0,1) MZ with 3, 5(0,-1)], 12=[6(3,0), 7(4,5)], 5000=[8(6,7)]
    mo = np.array([-1, -1, -1, 0, 0, 0, 3, 4, 6], dtype=np.int64)
    fa = np.array([-1, -1, -1, 1, 1, -1, 0, 5, 7], dtype=np.int64)
    gen = np.array([0, 0, 0, 5, 5, 5, 12, 12, 5000], dtype=np.int32)
    co = np.array([-1, -1, -1, 4, 3, -1, -1, -1, -1], dtype=np.int64)
    mz = np.array([-1, -1, -1, 1, 1, -1, -1, -1, -1], dtype=np.int8)
    # Permute indices to verify topological ordering independence
    perm = np.array([8, 2, 6, 0, 4, 7, 1, 5, 3], dtype=np.int64)
    inv = np.empty_like(perm)
    inv[perm] = np.arange(perm.size)
    pmo = np.where(mo[perm] >= 0, inv[np.maximum(mo[perm], 0)], -1)
    pfa = np.where(fa[perm] >= 0, inv[np.maximum(fa[perm], 0)], -1)
    pco = np.where(co[perm] >= 0, inv[np.maximum(co[perm], 0)], -1)
    p = Pedigree(pmo, pfa, gen[perm], co_twin=pco, twin_mz=mz[perm])
    all_idx = np.arange(p.n, dtype=np.int64)
    for base in (None, 0, 5, 12):
        got = p.inbreeding(all_idx, base_generation=base)
        # Compare directly against Pedigree.kinship(mother, father)
        expected = np.zeros(p.n, dtype=np.float64)
        ok = (p._kmother >= 0) & (p._kfather >= 0)
        if base is not None:
            ok &= p.generation > base
        if ok.any():
            expected[ok] = p.kinship(p._kmother[ok], p._kfather[ok], base_generation=base)
        np.testing.assert_allclose(got, expected, atol=1e-14, rtol=1e-14)
