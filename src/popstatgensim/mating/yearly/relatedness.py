"""Expected relatedness of candidate mates, from ancestors up to a base generation.

The relatedness penalty of the pair weight (eq:pair-weight) reads ``pi_ij``, twice the
pedigree kinship. For two individuals of one generation it is Henderson's

    pi_ij = sum_s T_is T_js D_s

over their common ancestors ``s`` up to a base generation ``depth`` generations above them:
``T_is`` is the expected fraction of ``i``'s genome from ``s`` (``2^-steps`` summed over
routes) and ``D_s`` the Mendelian-sampling variance of ``s`` (``1 - (2 + F_mother +
F_father)/4``; 1 for an ancestor at the base or with an unknown parent). Ancestors at or above
the base are treated as unrelated and non-inbred, as ``Pedigree.kinship(base_generation=)``
does, so the result equals that method's ``2 phi`` with the same base.

Each individual gets one row of ancestor ids, sorted and padded with the int64 maximum, and the
values ``T_is sqrt(D_s)``; the relatedness of a pair is then a merge of two short rows
(at most ``2^(depth+1) - 2`` entries each), cheap enough to evaluate for every candidate pair.
"""

from __future__ import annotations

import numpy as np

from ._kernels import _PAD, relatedness_pairs

__all__ = ["AncestorTable", "ancestor_table"]


class AncestorTable:
    """Ancestor rows of a set of individuals (see the module docstring).

    ``ids`` (n, L) int64 sorted ancestor ids padded with the int64 maximum; ``u`` (n, L)
    float64 values ``T sqrt(D)``. ``relatedness(a, b)`` gives ``pi`` for rows ``a[k], b[k]``.
    """

    def __init__(self, ids: np.ndarray, u: np.ndarray, depth: int, base: int | None) -> None:
        self.ids = np.ascontiguousarray(ids, dtype=np.int64)
        self.u = np.ascontiguousarray(u, dtype=np.float64)
        self.depth = int(depth)
        self.base = base

    @property
    def n(self) -> int:
        return int(self.ids.shape[0])

    def relatedness(self, a, b) -> np.ndarray:
        a = np.ascontiguousarray(a, dtype=np.int64)
        b = np.ascontiguousarray(b, dtype=np.int64)
        return relatedness_pairs(self.ids, self.u, a, b)

    @classmethod
    def unrelated(cls, n: int) -> "AncestorTable":
        """Rows for ``n`` individuals with no recorded ancestors (all unrelated)."""
        return cls(np.full((n, 1), _PAD, np.int64), np.zeros((n, 1)), 0, None)


def ancestor_table(pedigree, individuals, depth: int = 3) -> AncestorTable:
    """Ancestor rows of ``individuals`` (one generation) up to ``depth`` generations above them.

    Parameters
    ----------
    pedigree : population.Pedigree
    individuals : (n,) int
        Global indices, all of one generation.
    depth : int
        Generations traced; the base generation is ``depth`` above the individuals (or the
        founders, whichever is lower). Depth 3 sees second cousins (pi = 1/32).
    """
    ind = np.asarray(individuals, dtype=np.int64)
    n = ind.size
    depth = int(depth)
    if n == 0 or depth <= 0:
        return AncestorTable.unrelated(n)
    # genetic parents: a child of the second of two identical twins descends from the first
    # (`Pedigree.mz_alias`), as in the kinship computations (audit batch 5, #14)
    mo = np.asarray(getattr(pedigree, "_kmother", pedigree.mother), dtype=np.int64)
    fa = np.asarray(getattr(pedigree, "_kfather", pedigree.father), dtype=np.int64)
    gen = np.asarray(pedigree.generation, dtype=np.int64)
    g0 = int(gen[ind].min())
    base = g0 - depth
    base_arg = base if base >= 0 else None
    rows, nodes, wts = [], [], []
    fr, fn, fw = np.arange(n, dtype=np.int64), ind, np.ones(n)
    for _ in range(depth):
        live = (gen[fn] > (base if base >= 0 else -1))
        fr, fn, fw = fr[live], fn[live], fw[live]
        nr, nn, nw = [], [], []
        for par in (mo, fa):
            p = par[fn]
            ok = p >= 0
            nr.append(fr[ok])
            nn.append(p[ok])
            nw.append(0.5 * fw[ok])
        fr, fn, fw = np.concatenate(nr), np.concatenate(nn), np.concatenate(nw)
        if not fr.size:
            break
        rows.append(fr)
        nodes.append(fn)
        wts.append(fw)
    if not rows:
        return AncestorTable.unrelated(n)
    r = np.concatenate(rows)
    s = np.concatenate(nodes)
    w = np.concatenate(wts)
    # aggregate routes: one entry per (row, ancestor)
    key = r * (int(s.max()) + 1) + s
    uk, inv = np.unique(key, return_inverse=True)
    T = np.bincount(inv, weights=w)
    r_u = uk // (int(s.max()) + 1)
    s_u = uk % (int(s.max()) + 1)
    # Mendelian-sampling variance of each ancestor relative to the base
    anc = np.unique(s_u)
    D = np.ones(anc.size)
    above = gen[anc] > base if base >= 0 else np.ones(anc.size, bool)
    both = above & (mo[anc] >= 0) & (fa[anc] >= 0)
    if both.any():
        a = anc[both]
        Fm = pedigree.inbreeding(mo[a], base_generation=base_arg)
        Ff = pedigree.inbreeding(fa[a], base_generation=base_arg)
        D[both] = 1.0 - (2.0 + Fm + Ff) / 4.0
    # one known parent: the unknown one counts as a non-inbred founder (as in Pedigree.kinship)
    one = above & ((mo[anc] >= 0) ^ (fa[anc] >= 0))
    if one.any():
        a = anc[one]
        known = np.where(mo[a] >= 0, mo[a], fa[a])
        Fk = pedigree.inbreeding(known, base_generation=base_arg)
        D[one] = 1.0 - (1.0 + Fk) / 4.0       # 3/4 - F_k/4 (audit #13)
    Ds = D[np.searchsorted(anc, s_u)]
    counts = np.bincount(r_u, minlength=n)
    L = max(int(counts.max()), 1)
    ids = np.full((n, L), _PAD, np.int64)
    u = np.zeros((n, L))
    pos = np.arange(r_u.size) - np.repeat(np.cumsum(counts) - counts, counts)
    # uk is sorted by (row, ancestor), so each row's ancestors are already sorted
    ids[r_u, pos] = s_u
    u[r_u, pos] = T * np.sqrt(np.maximum(Ds, 0.0))
    return AncestorTable(ids, u, depth, base_arg)
