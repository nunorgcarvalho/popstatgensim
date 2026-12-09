"""n_threads=None is the Numba thread count (core.threads)."""

from __future__ import annotations

import numba
import pytest

from popstatgensim.core.threads import default_threads, resolve_threads


def test_none_is_numbas_thread_count():
    assert default_threads() == numba.get_num_threads()
    assert resolve_threads(None) == numba.get_num_threads()


def test_numba_set_num_threads_moves_the_default():
    before = numba.get_num_threads()
    try:
        numba.set_num_threads(1)
        assert resolve_threads(None) == 1
    finally:
        numba.set_num_threads(before)


def test_an_integer_is_used_as_given():
    assert resolve_threads(3) == 3
    assert resolve_threads(1) == 1
    for bad in (0, -2):
        with pytest.raises(ValueError, match="n_threads"):
            resolve_threads(bad)


@pytest.mark.checks  # the engine's LocalExecutor initializer
def test_pool_workers_get_their_share():
    """The LocalExecutor initializer caps a worker's Numba count (and so its n_threads=None)."""
    from popstatgensim.checks.executors import _limit_threads

    before = numba.get_num_threads()
    try:
        _limit_threads(1)
        assert resolve_threads(None) == 1
    finally:
        numba.set_num_threads(before)
        try:
            from threadpoolctl import threadpool_limits
        except ImportError:
            pass
        else:
            threadpool_limits(limits=None)
