"""The trait engine's numba kernel against a plain numpy reference."""

import numpy as np
import pytest

from popstatgensim.traits import _kernels


def ref_gather_dot(x, rows, b, het, out):
    """Reference of `gather_dot`: out[i] += T(x[rows[i]]) @ b where rows[i] >= 0."""
    out = out.copy()
    t = (x == 1).astype(np.float64) if het else x.astype(np.float64)
    ok = rows >= 0
    out[ok] += t[rows[ok]] @ b
    return out


@pytest.mark.parametrize("het", [False, True])
def test_gather_dot_matches_reference(het):
    rng = np.random.default_rng(3)
    x = rng.integers(0, 3, size=(17, 40), dtype=np.uint8)
    rows = rng.integers(-1, 17, size=25).astype(np.int64)
    b = rng.standard_normal((40, 3))
    start = rng.standard_normal((25, 3))
    out = start.copy()
    _kernels.gather_dot(x, rows, b, het, out)
    np.testing.assert_allclose(out, ref_gather_dot(x, rows, b, het, start), rtol=1e-12, atol=1e-12)
    assert np.array_equal(out[rows < 0], start[rows < 0])


def test_gather_dot_accumulates_blocks():
    rng = np.random.default_rng(4)
    x = rng.integers(0, 3, size=(30, 100), dtype=np.uint8)
    b = rng.standard_normal((100, 2))
    rows = np.arange(30, dtype=np.int64)
    out = np.zeros((30, 2))
    for c0 in range(0, 100, 33):
        _kernels.gather_dot(np.ascontiguousarray(x[:, c0:c0 + 33]), rows, b[c0:c0 + 33], False, out)
    np.testing.assert_allclose(out, x @ b, rtol=1e-12)
