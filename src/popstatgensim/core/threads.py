"""The default thread count of the calls that take ``n_threads=``.

``n_threads=None`` means the number of threads popstatgensim's Numba kernels already use,
``numba.get_num_threads()``: ``NUMBA_NUM_THREADS`` when it is set, otherwise the CPUs this
process may run on (its affinity mask, which on a Slurm node is the job's allocation), and
whatever ``numba.set_num_threads`` changed it to since. So a job with 4 cores uses 4 threads in
the simulation's kernels and in Falconer's kernels and BLAS alike, and capping
``NUMBA_NUM_THREADS`` caps both. An integer is used as given (at least 1).

Falconer scopes the count to each call (its BLAS limit is restored on return), so nothing is
set process-wide here.

Reproducibility. The relationship matrices, the PCA and the GWAS do not depend on the thread
count. The REML and HE fits (`estimators.greml`, `he`, `rdr`) are bitwise reproducible at
``n_threads=1``; above one thread, Falconer's fit kernels sum per-thread partials in an order
that depends on timing, so a repeated fit agrees to about 1e-13 (absolute, on estimates of
order 1), far inside any sampling error. Pass ``n_threads=1`` where bitwise equality matters.
"""

from __future__ import annotations

__all__ = ["default_threads", "resolve_threads"]


def default_threads() -> int:
    """The thread count ``n_threads=None`` stands for (module docstring)."""
    import numba

    return max(1, int(numba.get_num_threads()))


def resolve_threads(n_threads: int | None) -> int:
    """``n_threads`` as a positive int: `default_threads` for ``None``, else ``int(n_threads)``.

    Raises
    ------
    ValueError
        If ``n_threads`` is an integer below 1.
    """
    if n_threads is None:
        return default_threads()
    n = int(n_threads)
    if n < 1:
        raise ValueError(f"n_threads must be at least 1 or None, got {n_threads!r}")
    return n
