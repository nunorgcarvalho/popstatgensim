"""Frequency-model founder generators: independent sites and Balding-Nichols trees of groups."""

from __future__ import annotations

import math
from collections.abc import Iterator

import numpy as np

from ..core.spec import Spec
from .base import (
    _CHUNK,
    _FrequencyModel,
    _Layout,
    check_afs,
    check_afs_length,
    draw_afs,
)

__all__ = ["Independent", "Node", "Structured"]

_AFS_DEFAULT = ("uniform", 0.05, 0.95)


class Independent(_FrequencyModel, kind="independent"):
    """``n`` founders at sites in linkage equilibrium, one deme.

    Each site's frequency ``p`` is drawn from ``afs`` and every allele is Bernoulli(``p``)
    independently. ``afs`` is ``("uniform", lo, hi)`` (the default, ``("uniform", 0.05, 0.95)``,
    is the alpha's), ``("beta", a, b)``, ``("neutral", maf_min)`` (density proportional to
    ``1/x`` on ``[maf_min, 1 - maf_min]``, i.e. the neutral spectrum folded to minor allele
    frequencies above ``maf_min``) or an explicit ``(M,)`` array of frequencies.

    Works on linked and unlinked maps. Random substreams: see `_FrequencyModel`.
    """

    n: int
    afs: np.ndarray | tuple[str | float, ...] = _AFS_DEFAULT

    def validate(self):
        if self.n < 1:
            raise ValueError(f"n must be >= 1, got {self.n}")
        check_afs(self.afs)

    def _layout(self, rng):
        return _Layout(leaf_n=np.array([self.n], dtype=np.int64), deme_names=["deme0"])

    def _freq_chunks(self, n_sites: int, rng) -> Iterator[tuple[np.ndarray, np.ndarray]]:
        check_afs_length(self.afs, n_sites)
        for a in range(0, n_sites, _CHUNK):
            p = draw_afs(self.afs, a, min(a + _CHUNK, n_sites), rng)
            yield p, p[None, :]


class Node(Spec):
    """A group in a `Structured` tree.

    Parameters
    ----------
    name : str or None
        Deme name of a leaf (default ``"deme<k>"``); ignored for internal nodes.
    fst : float
        Drift of this node's frequencies from its parent's, ``0 <= fst < 1``:
        ``p_node ~ Beta(p (1 - F) / F, (1 - p)(1 - F) / F)`` given the parent's ``p``. For the
        root, the parent is the allele frequency spectrum.
    n : int
        Founders sampled at a leaf (>= 0); must be 0 for internal nodes.
    children : tuple of Node
        Sub-groups; a node without children is a leaf (a deme).
    deme : int or None
        Deme index of a leaf. Either every leaf sets it (a permutation of ``0..L-1``) or none
        does, and leaves are numbered in depth-first order.
    """

    name: str | None = None
    fst: float = 0.0
    n: int = 0
    children: tuple[Node, ...] = ()
    deme: int | None = None

    def validate(self):
        if not 0.0 <= self.fst < 1.0:
            raise ValueError(f"fst must be in [0, 1), got {self.fst}")
        if self.n < 0:
            raise ValueError(f"n must be >= 0, got {self.n}")
        if self.children and self.n:
            raise ValueError("internal nodes (with children) cannot have founders; set n on leaves")
        if self.children and self.deme is not None:
            raise ValueError("deme is set on leaves only")


class _Tree:
    """Flattened tree: nodes in depth-first preorder with parent indices."""

    def __init__(self, root: Node):
        self.nodes: list[Node] = []
        self.parent: list[int] = []
        self.depth: list[int] = []
        stack = [(root, -1, 0)]
        while stack:
            node, par, dep = stack.pop()
            self.nodes.append(node)
            self.parent.append(par)
            self.depth.append(dep)
            me = len(self.nodes) - 1
            for child in reversed(node.children):
                stack.append((child, me, dep + 1))
        dfs_leaves = [i for i, nd in enumerate(self.nodes) if not nd.children]
        given = [self.nodes[i].deme for i in dfs_leaves]
        if all(d is None for d in given):
            order = list(range(len(dfs_leaves)))
        elif any(d is None for d in given):
            raise ValueError("either every leaf sets deme or none does")
        elif sorted(given) != list(range(len(dfs_leaves))):
            raise ValueError(f"leaf deme indices must be a permutation of 0..{len(dfs_leaves) - 1}")
        else:
            order = given
        self.leaves = [0] * len(dfs_leaves)           # node index of the leaf of each deme
        for node_idx, d in zip(dfs_leaves, order):
            self.leaves[d] = node_idx
        self.fst = np.array([nd.fst for nd in self.nodes])

    def path(self, node: int) -> list[int]:
        out = []
        while node >= 0:
            out.append(node)
            node = self.parent[node]
        return out[::-1]


class Structured(_FrequencyModel, kind="structured"):
    """Founders from a tree of groups (Balding-Nichols hierarchy); leaves are demes.

    Site frequencies are drawn at the root from ``afs`` (as in `Independent`) and passed down
    the tree: each node draws ``p_node ~ Beta(p (1 - F) / F, (1 - p)(1 - F) / F)`` from its
    parent's ``p`` with its own ``fst`` ``F`` (sites with ``p`` at 0 or 1 stay fixed). Each leaf
    then samples ``n`` founders with independent alleles at its frequencies. Founders are
    ordered by deme index; demes are leaves in depth-first order unless leaves set ``deme``.

    Expected F_ST. Write ``D(c -> a) = 1 - prod(1 - F_v)`` over the nodes ``v`` on the path from
    node ``c`` (excluded) down to leaf ``a``; given ``p_c``, ``Var(p_a) = p_c (1 - p_c) D(c -> a)``.
    For leaves ``a``, ``b`` with lowest common ancestor ``c``, Hudson's F_ST (a ratio of
    averages over sites, Bhatia et al. 2013) has expectation ``(D(c -> a) + D(c -> b)) / 2``,
    whatever the root spectrum, since the factor ``p_c (1 - p_c)`` is common to numerator and
    denominator at every site. `expected_fst` returns the matrix.

    Admixture. ``admixture`` adds a group of admixed founders after the leaf founders, as one
    extra deme named ``"admixed"`` (index ``L``). It is either an ``(n_admixed, L)`` array of
    ancestry proportions (rows sum to 1) or ``("dirichlet", c)`` / ``("dirichlet", c_1, ...,
    c_L)``: proportions drawn per founder from a Dirichlet with that concentration per leaf
    group, with ``n_admixed`` founders. Each allele of an admixed founder is drawn from a leaf
    chosen with its proportions, independently per site and haplotype (equivalently, from the
    frequency ``q . p``): there is no admixture LD in the founders; it arises through mating.
    Proportions are returned in ``Founders.attrs["ancestry_<deme name>"]`` for every founder
    (one-hot for leaf founders). Leaves may have ``n = 0`` to keep only admixed founders.

    Random substreams: see `_FrequencyModel` (admixture proportions come from the layout
    stream).
    """

    tree: Node
    afs: np.ndarray | tuple[str | float, ...] = _AFS_DEFAULT
    admixture: np.ndarray | tuple[str | float, ...] | None = None
    n_admixed: int | None = None
    coords: np.ndarray | None = None

    def validate(self):
        check_afs(self.afs)
        tree = _Tree(self.tree)
        n_leaves = len(tree.leaves)
        if self.coords is not None and self.coords.shape != (n_leaves, 2):
            raise ValueError(f"coords must be (n_leaves, 2) = ({n_leaves}, 2)")
        n_leaf_founders = sum(tree.nodes[i].n for i in tree.leaves)
        adm = self.admixture
        if adm is None:
            if self.n_admixed is not None:
                raise ValueError("n_admixed is only used with admixture")
            n_adm = 0
        elif isinstance(adm, np.ndarray):
            if adm.ndim != 2 or adm.shape[1] != n_leaves:
                raise ValueError(f"admixture must be an (n_admixed, {n_leaves}) array")
            if adm.size and (adm.min() < 0 or not np.allclose(adm.sum(axis=1), 1.0, atol=1e-6)):
                raise ValueError("admixture proportions must be >= 0 and each row must sum to 1")
            if self.n_admixed is not None and self.n_admixed != adm.shape[0]:
                raise ValueError("n_admixed disagrees with the rows of admixture")
            n_adm = adm.shape[0]
        else:
            if (len(adm) < 2 or adm[0] != "dirichlet" or len(adm) not in (2, n_leaves + 1)
                    or any(isinstance(c, str) or c <= 0 for c in adm[1:])):
                raise ValueError("admixture must be an array of proportions, ('dirichlet', c) "
                                 f"or ('dirichlet', c_1, ..., c_{n_leaves}) with c > 0")
            if self.n_admixed is None or self.n_admixed < 1:
                raise ValueError("admixture ('dirichlet', ...) needs n_admixed >= 1")
            n_adm = self.n_admixed
        if n_leaf_founders + n_adm < 1:
            raise ValueError("the tree has no founders (set n on its leaves)")

    # -- constructors -----------------------------------------------------------------------

    @classmethod
    def islands(cls, k: int, n: int, fst: float, *, afs=_AFS_DEFAULT, **kwargs) -> "Structured":
        """``k`` demes of ``n`` founders, each at ``fst`` from a common ancestral spectrum.

        The expected Hudson F_ST between two islands is ``fst``.
        """
        if k < 1:
            raise ValueError(f"k must be >= 1, got {k}")
        leaves = tuple(Node(name=f"deme{i}", fst=fst, n=n) for i in range(k))
        return cls(tree=Node(children=leaves), afs=afs, **kwargs)

    @classmethod
    def grid(cls, nx: int, ny: int, n: int, fst_by_level, *, afs=_AFS_DEFAULT,
             **kwargs) -> "Structured":
        """An ``nx`` x ``ny`` grid of demes of ``n`` founders, structured by a quadtree.

        Demes are numbered row-major, ``k = iy * nx + ix``, with coordinates ``(ix, iy)``
        returned in ``Founders.attrs["x"]`` and ``["y"]`` (and names ``"x<ix>y<iy>"``), so
        founder deme ``k`` is ``population.Structure.grid``'s deme ``k``.

        The tree. The root is the whole grid. At each level every cell range is split in
        halves (the first half gets ``ceil(len / 2)`` cells) along each dimension that is not
        already a single cell and is more than half as long as the other dimension, so cells
        stay roughly square; on a square grid this is the plain quadtree, splitting both
        dimensions at every level. The number of levels is ``L = ceil(log2(max(nx, ny)))``
        and ``fst_by_level`` (length ``L``, coarsest split first) gives the ``fst`` of the
        children created at each level. A cell that becomes a single deme before the last
        level continues as a chain of single-child nodes, one per remaining level, so every
        deme carries the drift of all ``L`` levels.

        Expected F_ST. Two demes that are first separated at level ``s`` (0 = coarsest) have
        expected Hudson F_ST ``1 - prod_{l=s}^{L-1} (1 - fst_by_level[l])`` (see the class
        docstring), roughly ``sum_{l>=s} fst_by_level[l]`` for small values. Nearby demes are
        separated late and share more ancestry: structure from broad to fine in one spec.
        """
        nx, ny = int(nx), int(ny)
        if nx < 1 or ny < 1 or n < 0:
            raise ValueError("grid needs nx >= 1, ny >= 1 and n >= 0")
        levels = grid_levels(nx, ny)
        fst = tuple(float(f) for f in fst_by_level)
        if len(fst) != levels:
            raise ValueError(f"a {nx} x {ny} grid has {levels} levels (ceil(log2(max(nx, ny)))), "
                             f"so fst_by_level needs {levels} values, got {len(fst)}")

        def build(x0, x1, y0, y1, level, f):
            if level == levels:
                ix, iy = x0, y0
                return Node(name=f"x{ix}y{iy}", fst=f, n=n, deme=iy * nx + ix)
            xs, ys = _halves(x0, x1, y1 - y0), _halves(y0, y1, x1 - x0)
            kids = tuple(build(a, b, c, d, level + 1, fst[level]) for c, d in ys for a, b in xs)
            return Node(fst=f, children=kids)

        coords = np.array([(k % nx, k // nx) for k in range(nx * ny)], dtype=np.float64)
        return cls(tree=build(0, nx, 0, ny, 0, 0.0), afs=afs, coords=coords, **kwargs)

    # -- derived quantities -----------------------------------------------------------------

    @property
    def n_leaves(self) -> int:
        """Number of leaf demes ``L`` (the admixed group, if any, is deme ``L``)."""
        return len(_Tree(self.tree).leaves)

    def deme_names(self) -> list[str]:
        """Names of the demes, by deme index."""
        tree = _Tree(self.tree)
        names = [tree.nodes[i].name or f"deme{d}" for d, i in enumerate(tree.leaves)]
        return names + (["admixed"] if self.admixture is not None else [])

    def expected_fst(self) -> np.ndarray:
        """Expected Hudson F_ST between leaf demes, ``(L, L)`` float64 (see the class docstring)."""
        tree = _Tree(self.tree)
        paths = [tree.path(i) for i in tree.leaves]
        L = len(paths)
        out = np.zeros((L, L))
        for a in range(L):
            for b in range(a + 1, L):
                c = 0
                while c < min(len(paths[a]), len(paths[b])) and paths[a][c] == paths[b][c]:
                    c += 1
                da = 1.0 - np.prod(1.0 - tree.fst[paths[a][c:]])
                db = 1.0 - np.prod(1.0 - tree.fst[paths[b][c:]])
                out[a, b] = out[b, a] = 0.5 * (da + db)
        return out

    def split_depth(self) -> np.ndarray:
        """Depth of the lowest common ancestor of each pair of leaf demes, ``(L, L)`` int.

        The root has depth 0, so for `grid` this is the level at which two demes are first
        separated; the diagonal holds each leaf's own depth.
        """
        tree = _Tree(self.tree)
        paths = [tree.path(i) for i in tree.leaves]
        L = len(paths)
        out = np.zeros((L, L), dtype=np.int64)
        for a in range(L):
            for b in range(L):
                c = 0
                while c < min(len(paths[a]), len(paths[b])) and paths[a][c] == paths[b][c]:
                    c += 1
                out[a, b] = c - 1
        return out

    # -- generation -------------------------------------------------------------------------

    def _layout(self, rng):
        tree = _Tree(self.tree)
        leaf_n = np.array([tree.nodes[i].n for i in tree.leaves], dtype=np.int64)
        names = self.deme_names()
        adm = self.admixture
        if adm is None:
            q = None
        elif isinstance(adm, np.ndarray):
            q = np.asarray(adm, dtype=np.float64)
            q = q / q.sum(axis=1, keepdims=True)
        else:
            conc = np.broadcast_to(np.asarray(adm[1:], dtype=np.float64), (len(leaf_n),))
            q = rng.dirichlet(conc, size=self.n_admixed)
        return _Layout(leaf_n=leaf_n, deme_names=names, ancestry=q,
                       coords=None if self.coords is None else np.asarray(self.coords, float),
                       report_ancestry=adm is not None)

    def _freq_chunks(self, n_sites: int, rng) -> Iterator[tuple[np.ndarray, np.ndarray]]:
        check_afs_length(self.afs, n_sites)
        tree = _Tree(self.tree)
        for a in range(0, n_sites, _CHUNK):
            b = min(a + _CHUNK, n_sites)
            p = np.empty((len(tree.nodes), b - a))
            root = draw_afs(self.afs, a, b, rng)
            for i, node in enumerate(tree.nodes):
                parent = root if tree.parent[i] < 0 else p[tree.parent[i]]
                p[i] = balding_nichols(parent, node.fst, rng)
            yield root, p[tree.leaves]


def balding_nichols(p: np.ndarray, fst: float, rng: np.random.Generator) -> np.ndarray:
    """One Balding-Nichols draw per site: ``Beta(p (1 - F) / F, (1 - p)(1 - F) / F)``.

    Mean ``p`` and variance ``F p (1 - p)``; sites with ``p`` at 0 or 1 stay there, and
    ``F = 0`` returns a copy of ``p`` without drawing.
    """
    out = np.array(p, dtype=np.float64, copy=True)
    if fst == 0.0:
        return out
    m = (out > 0.0) & (out < 1.0)
    s = (1.0 - fst) / fst
    out[m] = rng.beta(out[m] * s, (1.0 - out[m]) * s)
    return out


def grid_levels(nx: int, ny: int) -> int:
    """Number of quadtree levels of an ``nx`` x ``ny`` grid: ``ceil(log2(max(nx, ny)))``."""
    return math.ceil(math.log2(max(nx, ny))) if max(nx, ny) > 1 else 0


def _halves(lo: int, hi: int, other_len: int) -> list[tuple[int, int]]:
    """Split ``[lo, hi)`` in halves if it is longer than 1 and more than half the other side."""
    length = hi - lo
    if length > 1 and 2 * length > other_len:
        mid = lo + (length + 1) // 2
        return [(lo, mid), (mid, hi)]
    return [(lo, hi)]
