"""Kinship within a depth (`Pedigree.kinship_within`, `Pedigree.kinship_matrix_within`): kinship
with the base generation set per pair to ``max(generation) - depth``, which bounds the work per
person; equal to full kinship whenever the window reaches the founders, and below it only for pairs
related through lines that leave the window."""

from __future__ import annotations

import itertools

import numpy as np
import pytest

from popstatgensim.population.pedigree import Pedigree

from population.pedigree_cases import random_pedigree
from population.test_pedigree_bounded import ALL, overlapping_pedigree

PEDS = {**ALL, "overlapping_large": overlapping_pedigree(n=80, seed=7)}


def _all_pairs(ped):
    p = np.array(list(itertools.product(range(ped.n), repeat=2)))
    return p[:, 0], p[:, 1]


@pytest.mark.parametrize("name", list(PEDS))
@pytest.mark.parametrize("depth", [0, 1, 2, 3])
def test_within_is_kinship_with_a_per_pair_base(name, depth):
    ped = PEDS[name]
    a, b = _all_pairs(ped)
    top = np.maximum(ped.generation[a], ped.generation[b])
    want = np.array([ped.kinship([x], [y], base_generation=int(g) - depth)[0]
                     for x, y, g in zip(a, b, top)])
    got = ped.kinship_within(a, b, depth)
    np.testing.assert_allclose(got, want, rtol=0, atol=1e-14)
    full = ped.kinship(a, b)
    assert np.all(got <= full + 1e-14)
    np.testing.assert_allclose(ped.kinship_within(a, b, depth), ped.kinship_within(b, a, depth),
                               rtol=0, atol=1e-15)


@pytest.mark.parametrize("name", list(PEDS))
@pytest.mark.parametrize("depth", [1, 2, 4])
def test_matrix_matches_the_pairs(name, depth):
    ped = PEDS[name]
    rng = np.random.default_rng(depth)
    rows = rng.choice(ped.n, size=max(1, ped.n // 2), replace=False)
    cols = rng.choice(ped.n, size=max(1, (2 * ped.n) // 3), replace=False)
    got = ped.kinship_matrix_within(rows, cols, depth=depth, chunk=3).toarray()
    want = ped.kinship_within(rows[:, None], cols[None, :], depth)
    np.testing.assert_allclose(got, want, rtol=0, atol=1e-14)
    thr = 2.0 ** -(depth + 1)
    kept = ped.kinship_matrix_within(rows, cols, depth=depth, min_kinship=thr).toarray()
    np.testing.assert_array_equal(kept, np.where(want >= thr, want, 0.0))
    np.testing.assert_allclose(ped.kinship_matrix_within(rows, depth=depth).toarray(),
                               ped.kinship_within(rows[:, None], rows[None, :], depth),
                               rtol=0, atol=1e-14)


@pytest.mark.parametrize("seed", [1, 2, 3])
def test_equal_to_full_kinship_when_the_window_reaches_the_founders(seed):
    ped = random_pedigree(n_per_gen=10, n_gen=4, seed=seed)
    ids = np.arange(ped.n)
    full = ped.kinship_matrix(ids).toarray()
    deep = int(ped.generation.max() - ped.generation.min())
    for depth in (deep, deep + 2):
        np.testing.assert_allclose(ped.kinship_matrix_within(ids, depth=depth).toarray(), full,
                                   rtol=0, atol=1e-14)


def _two_lines_out_of_the_window():
    """``i`` is ``j``'s grandparent through ``x``, and ``j``'s mother ``y`` is the child of two of
    ``i``'s children: two lines from ``j`` to ``i``, both longer than two generations by label."""
    #        0  1  2  3  4  5  6  7  8  9  10
    # names  A  B  E  W  i  x  u  v  y  j  F
    mother = np.array([-1, -1, -1, -1, 0, 2, 3, 10, 6, 8, -1])
    father = np.array([-1, -1, -1, -1, 1, 4, 4, 4, 7, 5, -1])
    gen = np.array([0, 0, 0, 0, 1, 2, 2, 2, 3, 4, 1])
    return Pedigree(mother, father, gen)


def test_pairs_related_through_lines_outside_the_window_differ():
    ped = _two_lines_out_of_the_window()
    i, j = 4, 9
    assert ped.kinship([i], [j])[0] == pytest.approx(0.25)   # degree 1 by full kinship
    # within d + 1 = 2 generations of j (base generation 2) i is a founder outside the window
    assert ped.kinship_within([i], [j], 2)[0] == 0.0
    assert ped.kinship_within([i], [j], 3)[0] == pytest.approx(0.25)
    # in the window j's parents are plain parents (full kinship adds the lines through i)
    for p in (5, 8):
        assert ped.kinship_within([p], [j], 2)[0] == pytest.approx(0.25)
        assert ped.kinship([p], [j])[0] > 0.25


def test_depth_must_be_a_nonnegative_integer():
    ped = PEDS["random_small"]
    with pytest.raises(ValueError, match="depth"):
        ped.kinship_within([0], [1], -1)
    with pytest.raises(ValueError, match="depth"):
        ped.kinship_matrix_within([0], depth=1.5)
