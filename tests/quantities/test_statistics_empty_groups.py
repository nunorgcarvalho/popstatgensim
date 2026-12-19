"""Jackknife over per-group moment sums with empty groups, and roundoff below zero (audit
batch 5, #15)."""

from __future__ import annotations

import numpy as np
import pytest

from popstatgensim.quantities.statistics import _from_moments, compute_from_group_sums


def _sums(x, g, G):
    n_g = np.bincount(g, minlength=G).astype(float)
    s_g = np.bincount(g, weights=x, minlength=G)[:, None]
    S_g = np.bincount(g, weights=x * x, minlength=G)[:, None, None]
    return n_g, s_g, S_g


def test_empty_groups_do_not_change_the_jackknife():
    rng = np.random.default_rng(0)
    x = rng.normal(size=400)
    g = rng.integers(0, 2, size=400)
    full = compute_from_group_sums("mean", *_sums(x, g, 2), np.zeros(1))
    padded = compute_from_group_sums("mean", *_sums(x, g, 100), np.zeros(1))
    np.testing.assert_allclose(padded[0], full[0])
    np.testing.assert_allclose(padded[1], full[1], rtol=1e-12)
    assert padded[3] == full[3] == 2
    # one nonempty group: no jackknife (it gave 0)
    one = compute_from_group_sums("mean", *_sums(x, np.zeros(400, int), 6), np.zeros(1))
    assert np.isnan(one[1]).all() and one[3] == 1


def test_sd_of_a_constant_is_zero_not_nan():
    C = np.array([[[-1e-18]]])
    m = np.array([[0.0]])
    assert _from_moments("sd", np.array([5.0]), m, C)[0, 0] == 0.0
    assert _from_moments("rms", np.array([5.0]), m, C)[0, 0] == 0.0
