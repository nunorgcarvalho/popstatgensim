"""Plots of simulation and estimation results (matplotlib, an optional dependency).

Plotting is kept apart from the computation: the functions here take result records and plain
arrays, import matplotlib only when called, and return the matplotlib ``Figure``.

`plot_pca` scatters principal-component scores colored by a grouping or a value; the easy entry
points are ``Cohort.plot_pca(color_by=...)`` and ``PCAResult.plot(color=...)``.
"""

from __future__ import annotations

__all__ = ["plot_pca", "PALETTE"]


def __getattr__(name: str):
    if name in __all__:
        from . import pca

        return getattr(pca, name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
