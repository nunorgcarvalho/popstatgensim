"""A mean-aggregated check whose replicates each sampled their own labels (their own sites or site
pairs) is judged on the per-replicate means; labels are still matched where replicates share them."""

from __future__ import annotations

import numpy as np
import pytest

from popstatgensim.checks import engine as E
from popstatgensim.checks.core import expr as ex


def sampled(vals, start):
    return ex.Labeled(np.asarray(vals, float), ("site_pair",), {"site_pair": np.arange(start, start + len(vals))})


def test_disjoint_samples_still_error_in_stack():
    with pytest.raises(E._Verdict, match="share no label"):
        E._stack([sampled([1, 2], 0), sampled([3, 4], 10)], [ex.Labeled.of(0.0)] * 2, None)


def test_mean_unshared_averages_each_replicate_over_the_unshared_dimension():
    lhs = [sampled([1.0, 3.0, np.nan], 0), sampled([2.0, 4.0], 10)]
    rhs = [ex.Labeled.of(0.0)] * 2
    scale = [ex.Labeled.of(5.0)] * 2
    l2, r2, s2, w = E._mean_unshared(lhs, rhs, scale, None)
    dims, labels, L, R, S = E._stack(l2, r2, s2)
    assert dims == [] and L.shape == (2, 1)
    np.testing.assert_allclose(L[:, 0], [2.0, 3.0])
    np.testing.assert_allclose(R[:, 0], 0.0)
    np.testing.assert_allclose(S[:, 0], 5.0)


def test_mean_unshared_leaves_shared_labels_and_single_replicates_alone():
    a, b = sampled([1.0, 2.0, 3.0], 0), sampled([1.0, 2.0, 5.0], 1)       # share two labels
    out = E._mean_unshared([a, b], [ex.Labeled.of(0.0)] * 2, None, None)
    assert out[0][0] is a and out[0][1] is b
    out = E._mean_unshared([a], [ex.Labeled.of(0.0)], None, None)
    assert out[0][0] is a
