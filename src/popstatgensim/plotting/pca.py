"""PCA scatter plots of simulated populations.

One panel per requested pair of components, axes labeled with the share of variance each
component explains, points colored by a grouping (generation, subpopulation, family, sex, ...) or
by a continuous value (a trait, an ancestry fraction).

The colors follow three rules: *categorical* groups (identity) take the fixed-order categorical
palette `PALETTE` (more than eight groups fall back to a qualitative colormap and, past
``max_legend``, lose their legend); *ordered* groups (generations) take evenly spaced steps of a
sequential colormap, so the order reads from the colors; *continuous* values use a colorbar.
"""

from __future__ import annotations

import numpy as np

from ..core.errors import require

__all__ = ["plot_pca", "PALETTE", "resolve_kind"]

#: Categorical hues in fixed order (blue, orange, aqua, yellow, magenta, green, violet, red).
PALETTE = ("#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2", "#ec4647")

#: Integer-valued arrays with at most this many distinct values are treated as groups.
_MAX_AUTO_GROUPS = 12

_KINDS = ("auto", "categorical", "ordered", "continuous")


def _pairs(pcs, k: int) -> list[tuple[int, int]]:
    """Validated list of 1-based pairs of components."""
    arr = np.asarray(pcs)
    if arr.ndim == 1:
        arr = arr.reshape(1, -1)
    if arr.ndim != 2 or arr.shape[1] != 2:
        raise ValueError("pcs must be a pair such as (1, 2), or a list of pairs [(1, 2), (3, 4)]")
    out = []
    for a, b in arr.astype(int):
        if min(a, b) < 1 or a == b:
            raise ValueError(f"pcs are 1-based and the two of a pair must differ, got {(a, b)}")
        if max(a, b) > k:
            raise ValueError(f"pcs={(a, b)} needs {max(a, b)} components, the PCA has {k}")
        out.append((int(a), int(b)))
    return out


def resolve_kind(values: np.ndarray, kind: str = "auto") -> str:
    """The kind of coloring for ``values``: ``"categorical"``, ``"ordered"`` or ``"continuous"``.

    ``"auto"``: non-numeric values are categorical; integer or boolean values with at most
    twelve distinct levels are categorical; everything else is continuous.
    """
    if kind not in _KINDS:
        raise ValueError(f"kind must be one of {_KINDS}, got {kind!r}")
    if kind != "auto":
        return kind
    v = np.asarray(values)
    if v.dtype.kind not in "biuf":
        return "categorical"
    if v.dtype.kind in "biu" and np.unique(v).shape[0] <= _MAX_AUTO_GROUPS:
        return "categorical"
    return "continuous"


def _default_point_style(n: int) -> tuple[float, float]:
    if n <= 300:
        return 36.0, 0.85
    if n <= 3000:
        return 14.0, 0.7
    return 6.0, 0.5


def _group_colors(levels: list, kind: str, cmap: str | None, plt):
    """One color per level (in the order of ``levels``)."""
    g = len(levels)
    if kind == "ordered":
        cm = plt.get_cmap(cmap or "viridis")
        return [cm(0.08 + 0.84 * (i / max(g - 1, 1))) for i in range(g)]
    if g <= len(PALETTE):
        return list(PALETTE[:g])
    cm = plt.get_cmap("tab20")
    return [cm(i % 20) for i in range(g)]


def _level_order(values: np.ndarray, kind: str) -> tuple[list, np.ndarray]:
    """``(levels, code of every value)``; ordered/numeric levels sort, text keeps first-seen order."""
    v = np.asarray(values)
    if v.dtype.kind in "biuf":
        levels, codes = np.unique(v, return_inverse=True)
        return levels.tolist(), codes.reshape(-1)
    seen = list(dict.fromkeys(v.tolist()))
    pos = {x: i for i, x in enumerate(seen)}
    return seen, np.fromiter((pos[x] for x in v.tolist()), dtype=np.int64, count=v.shape[0])


def plot_pca(pca, color=None, *, label: str | None = None, kind: str = "auto", pcs=(1, 2),
             muted=None, ax=None, title: str | None = None, legend: bool = True, max_legend: int = 12,
             cmap: str | None = None, s: float | None = None, alpha: float | None = None,
             figsize: tuple[float, float] | None = None, equal_aspect: bool = False,
             seed: int = 0):
    """Scatter plot of principal-component scores, one panel per pair of components.

    Parameters
    ----------
    pca : PCAResult
        From `cohort.pca` (needs ``scores`` and ``explained``).
    color : (n,) array-like, optional
        Value of every individual, in the rows of ``pca``: group labels (text, or integers) or
        a continuous value. ``None`` draws plain points.
    label : str, optional
        Name of what ``color`` is, for the legend title or colorbar.
    kind : {"auto", "categorical", "ordered", "continuous"}
        How to color (see `resolve_kind` and the module docstring). Use ``"ordered"`` for
        groups with a natural order such as generations (more steps than ``max_legend`` become
        a colorbar).
    muted : str, optional
        A group drawn in grey whatever its position (for "no family" and the like).
    pcs : (int, int) or list of such pairs
        1-based components on the x and y axes; a list of pairs gives one panel each (at most
        three per row).
    ax : matplotlib Axes, optional
        Draw into this axes (a single pair only); the figure of the axes is returned.
    title : str, optional
    legend : bool
        Draw the legend (groups) when there are at most ``max_legend`` of them.
    max_legend : int
    cmap : str, optional
        Colormap of ``"ordered"`` (default ``"viridis"``) and ``"continuous"`` (default
        ``"viridis"``) coloring.
    s, alpha : float, optional
        Marker area and opacity (default by the number of points).
    figsize : (float, float), optional
    equal_aspect : bool
        Equal scales on both axes of every panel.
    seed : int
        Seed of the drawing order. Points are drawn in a random order so no group hides the
        others.

    Returns
    -------
    matplotlib.figure.Figure
    """
    plt = require("matplotlib.pyplot", "plot")
    scores = np.asarray(pca.scores)
    explained = np.asarray(pca.explained)
    n = scores.shape[0]
    pairs = _pairs(pcs, scores.shape[1])
    if ax is not None and len(pairs) != 1:
        raise ValueError("ax= takes a single pair of components")
    values = None
    if color is not None:
        values = np.asarray(color)
        if values.ndim != 1 or values.shape[0] != n:
            raise ValueError(f"color must hold one value per individual ({n}), got shape "
                             f"{values.shape}")
        kind = resolve_kind(values, kind)
        if kind == "ordered" and np.unique(values).shape[0] > max_legend:
            kind = "continuous"             # too many steps for a legend: read it off a colorbar
    size, op = _default_point_style(n)
    size = size if s is None else float(s)
    op = op if alpha is None else float(alpha)

    if ax is None:
        ncols = min(len(pairs), 3)
        nrows = -(-len(pairs) // ncols)
        figsize = figsize or (4.8 * ncols + 0.4, 4.4 * nrows)
        fig, axes = plt.subplots(nrows, ncols, figsize=figsize, squeeze=False,
                                 layout="constrained")
        axes = axes.reshape(-1)
        for extra in axes[len(pairs):]:
            extra.set_visible(False)
    else:
        fig, axes = ax.figure, np.array([ax])

    order = np.random.default_rng(seed).permutation(n)
    handles, mappable, sizes = None, None, None
    if values is not None and kind in ("categorical", "ordered"):
        levels, codes = _level_order(values, kind)
        plain = [lev for lev in levels if muted is None or lev != muted]
        by_level = dict(zip(plain, _group_colors(plain, kind, cmap, plt)))
        colors = [by_level.get(lev, "0.8") for lev in levels]      # the muted group is grey
        rgba = np.array([plt.matplotlib.colors.to_rgba(colors[c]) for c in codes])
        if muted is not None and muted in levels:
            is_muted = codes == levels.index(muted)
            order = np.concatenate([order[is_muted[order]], order[~is_muted[order]]])  # grey below
            rgba[is_muted, 3] = min(op, 0.5)
            rgba[~is_muted, 3] = 1.0
            sizes = np.where(is_muted, size, 3.0 * size)
        if len(levels) <= max_legend and legend:
            handles = [plt.Line2D([], [], marker="o", linestyle="", markersize=7,
                                  markerfacecolor=colors[i], markeredgecolor="none",
                                  label=f"{lev:g}" if isinstance(lev, float) else str(lev))
                       for i, lev in enumerate(levels)]
    for a, (i, j) in zip(axes, pairs):
        x, y = scores[order, i - 1], scores[order, j - 1]
        if values is None:
            a.scatter(x, y, s=size, alpha=op, color=PALETTE[0], edgecolors="none")
        elif kind == "continuous":
            mappable = a.scatter(x, y, s=size, alpha=op, c=values[order].astype(float),
                                 cmap=cmap or "viridis", edgecolors="none")
        else:
            a.scatter(x, y, s=size if sizes is None else sizes[order],
                      alpha=None if sizes is not None else op, c=rgba[order], edgecolors="none")
        a.set_xlabel(f"PC{i} ({100 * explained[i - 1]:.2f}%)")
        a.set_ylabel(f"PC{j} ({100 * explained[j - 1]:.2f}%)")
        a.axhline(0, color="0.8", linewidth=0.6, zorder=0)
        a.axvline(0, color="0.8", linewidth=0.6, zorder=0)
        for side in ("top", "right"):
            a.spines[side].set_visible(False)
        if equal_aspect:
            a.set_aspect("equal", adjustable="datalim")
    if title is not None:
        if ax is None:
            fig.suptitle(title)
        else:
            axes[0].set_title(title)
    if handles is not None:
        if ax is None:
            fig.legend(handles=handles, title=label, loc="outside right center", frameon=False)
        else:
            axes[0].legend(handles=handles, title=label, frameon=False, loc="best")
    if mappable is not None:
        fig.colorbar(mappable, ax=list(axes[:len(pairs)]), label=label, shrink=0.85)
    return fig
