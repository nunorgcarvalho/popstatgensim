"""Region shares down the pedigree and expected place statistics (structured founders, Part C)."""
import numpy as np
import pytest

from popstatgensim.analysis import region_ancestry as RA


def toy_pedigree(rng, sizes=(40, 30, 30, 20), K=3):
    """Random discrete-generation pedigree: parents from the previous generation (any two
    distinct rows; sexes are not needed here)."""
    starts = np.concatenate([[0], np.cumsum(sizes)])
    mother = np.full(starts[-1], -1)
    father = np.full(starts[-1], -1)
    for g in range(1, len(sizes)):
        lo, hi = starts[g - 1], starts[g]
        for i in range(starts[g], starts[g + 1]):
            m, f = rng.choice(np.arange(lo, hi), 2, replace=False)
            mother[i], father[i] = m, f
    labels = rng.integers(0, K, sizes[0])
    return mother, father, starts, labels


def brute(mother, father, labels, K):
    n = mother.size
    A = np.zeros((n, K))
    for i in range(n):
        if mother[i] < 0:
            A[i, labels[i]] = 1
        else:
            A[i] = 0.5 * (A[mother[i]] + A[father[i]])
    return A


def test_shares_match_recursion_and_sum_to_one():
    rng = np.random.default_rng(1)
    m, f, st, lab = toy_pedigree(rng)
    A = RA.region_shares(m, f, st, lab, 3)
    assert np.array_equal(A, brute(m, f, lab, 3))
    assert np.allclose(A.sum(1), 1.0)
    keep = np.array([95, 3, 110, 50])
    assert np.array_equal(RA.region_shares(m, f, st, lab, 3, keep=keep), A[keep])


def test_skipped_generations_and_proportions():
    # parents two generations back (overlapping generations) are still found
    rng = np.random.default_rng(2)
    m, f, st, lab = toy_pedigree(rng)
    g3 = slice(st[3], st[4])
    m[g3] = rng.integers(st[1], st[3], g3.stop - g3.start)
    A = RA.region_shares(m, f, st, lab, 3)
    assert np.allclose(A, brute(m, f, lab, 3))
    P = np.eye(3)[lab] * 0.5 + 0.5 / 3       # founder proportions instead of labels
    B = RA.region_shares(m, f, st, P)
    assert np.allclose(B, 0.5 * A + 0.5 / 3)


def test_labels_from_cells():
    rm = np.array([0, 0, 1, 2, 2])
    assert RA.founder_labels_from_cells([4, 0, 2], rm).tolist() == [2, 0, 1]
    with pytest.raises(ValueError):
        RA.founder_labels_from_cells([5], rm)


def test_expected_place_pairs_equal_all_pairs_sum():
    rng = np.random.default_rng(3)
    n, K, P, nb = 60, 3, 4, 2
    a = rng.dirichlet(np.ones(K), n)
    place = rng.integers(-1, P, n)
    b = rng.random((K, K, nb))
    b = b + b.transpose(1, 0, 2)
    drop = np.array([[0, 1], [2, 5], [7, 7 + 1]])
    sums = RA.place_sums(a, place, P)
    E = RA.expected_place_pairs(sums, b, drop=drop, shares=a, place=place)
    N = RA.place_pair_counts(sums.n, drop=drop, place=place)
    Eb = np.zeros((nb, P, P))
    Nb = np.zeros((P, P))
    dset = {tuple(sorted(x)) for x in drop.tolist()}
    for i in range(n):
        for j in range(i + 1, n):
            if place[i] < 0 or place[j] < 0 or (i, j) in dset:
                continue
            v = np.einsum("r,rsk,s->k", a[i], b, a[j])
            p, q = place[i], place[j]
            Eb[:, p, q] += v
            Nb[p, q] += 1
            if p != q:
                Eb[:, q, p] += v
                Nb[q, p] += 1
    assert np.allclose(E, Eb)
    assert np.allclose(N, Nb)
    r = RA.within_between_ratio(E, N)
    iu = np.triu_indices(P, 1)
    want = (np.trace(Eb, axis1=1, axis2=2) / np.trace(Nb)) / (Eb[:, iu[0], iu[1]].sum(-1) / Nb[iu].sum())
    assert np.allclose(r, want)


def test_expected_place_fst():
    # two places made of pure region 0 and pure region 1: F_ST equals the founders' F_ST
    T = np.array([[1000.0, 1200.0], [1200.0, 1100.0]])
    a = np.repeat(np.eye(2), 5, axis=0)
    place = np.repeat([0, 1], 5)
    out = RA.expected_place_fst(RA.place_sums(a, place), T)
    assert out["fst"][0, 1] == pytest.approx(1 - 2100 / 2400)
    # a run-in offset dilutes it; mixing the places removes it
    assert RA.expected_place_fst(RA.place_sums(a, place), T, t_offset=30)["fst"][0, 1] < out["fst"][0, 1]
    mixed = RA.expected_place_fst(RA.place_sums(np.full((10, 2), 0.5), place), T)
    assert abs(mixed["fst"][0, 1]) < 1e-12
