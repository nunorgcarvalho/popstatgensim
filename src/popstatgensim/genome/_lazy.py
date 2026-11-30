"""Lazy access to the numba kernels, so ``import popstatgensim`` does not import numba.

Importing numba and creating the kernel dispatchers takes about half a second; it now happens
on the first kernel call instead of at import time.
"""

from __future__ import annotations


class _LazyKernels:
    __slots__ = ()

    def __getattr__(self, name: str):
        from . import kernels

        return getattr(kernels, name)


kernels = _LazyKernels()
