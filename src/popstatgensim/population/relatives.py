"""Enumeration of every pair of a relationship class among a set of individuals.

Each function takes a :class:`~popstatgensim.population.pedigree.Pedigree` and an optional
set of global indices (``individuals``; default everyone) and returns an ``(n_pairs, 2)``
int64 array with both members in the set, each pair once, rows sorted. Intermediate
relatives (the parents, grandparents and mates a relationship runs through) need not be in
the set. Everything is a vectorized group-by or sort-join on the parent, couple and mate
columns; nothing loops over pairs in Python and nothing builds an all-pairs structure, so the
cost is proportional to the number of pairs returned (plus the lineal paths walked).

Class definitions
-----------------
A pair belongs to a class when a path of that class's structure joins them under the
writeup's path rules (see :mod:`popstatgensim.population.pedigree`): no individual repeats on
the path, and an upward lineal chain enters the mating chain through the couple that are the
parents of its second-oldest member. These are the alpha's rules (its "sibling ladder"), and
they are what makes the classes well defined under non-monogamy:

=============================  =========================================================  ===========
class                          definition                                                 pair order
=============================  =========================================================  ===========
``spouses``                    the two members of a mating (childless matings included    (lo, hi)
                               when the pedigree was given them)
``parent_offspring``           one is a parent of the other                               (parent, child)
``grandparent_grandchild``     one is a parent of a parent of the other                   (gp, gc)
``full_siblings``              same mother and same father (both known); i.e. children   (lo, hi)
                               of the same couple, whatever union records they came from
``maternal_half_siblings``     same mother, both fathers known and different             (lo, hi)
``paternal_half_siblings``     same father, both mothers known and different             (lo, hi)
``half_siblings``              either of the two above                                    (lo, hi)
``step_siblings``              children of two couples with no parent in common, whose   (lo, hi)
                               couples are joined by one mating (4 distinct parents,
                               3 matings on the chain between the two outer parents)
``avuncular``                  ``a`` is a full sibling of a parent of ``b``               (aunt/uncle, child)
``half_avuncular``             ``a`` is a half sibling of a parent of ``b``               (aunt/uncle, child)
``first_cousins``              a parent of ``a`` and a parent of ``b`` are full siblings  (lo, hi)
``half_first_cousins``         ... are half siblings                                      (lo, hi)
``first_cousins_once_removed`` a parent of ``a`` and a grandparent of ``b`` are full sibs (older, younger)
``second_cousins``             a grandparent of each are full siblings                    (lo, hi)
``parents_of_spouses``         ``a`` is a parent of ``i``, ``b`` of ``j``, ``i -- j`` mated (lo, hi)
=============================  =========================================================  ===========

General collateral classes are :func:`collateral` (an ancestor of ``a`` at ``up_a`` meioses
and one of ``b`` at ``up_b`` are full or half siblings); any single-mating-chain path
structure is :func:`enumerate_paths`; and :func:`enumerate_class` accepts a class name, an
alpha class name, or a :class:`~popstatgensim.theory.relatives.PathSignature`.

Classes are not exclusive: a pair is listed in every class whose structure joins it. In an
inbred or tightly looped pedigree a pair can, for example, be both half siblings and first
cousins; :meth:`Pedigree.relate` says which path dominates. The one exception kept from the
alpha: collateral classes drop pairs in which one member is an ancestor of the other (the
alpha dropped an "aunt" who is also the child's parent), since the lineal relationship is
always the closer one.
"""

from __future__ import annotations

from collections.abc import Callable

import numpy as np

from ..theory.relatives import PathSignature
from .pedigree import Pedigree, _expand_csr, _rows_distinct

__all__ = [
    "CLASS_SPECS",
    "ALPHA_CLASS_NAMES",
    "spouses",
    "parent_offspring",
    "grandparent_grandchild",
    "lineal",
    "full_siblings",
    "maternal_half_siblings",
    "paternal_half_siblings",
    "half_siblings",
    "step_siblings",
    "collateral",
    "avuncular",
    "half_avuncular",
    "first_cousins",
    "half_first_cousins",
    "first_cousins_once_removed",
    "second_cousins",
    "parents_of_spouses",
    "enumerate_paths",
    "enumerate_class",
]

_EMPTY = np.zeros((0, 2), dtype=np.int64)


# -- helpers ----------------------------------------------------------------------------

def _members(ped: Pedigree, individuals) -> tuple[np.ndarray, np.ndarray]:
    """(sorted unique member indices, membership mask over all n individuals)."""
    if individuals is None:
        return np.arange(ped.n, dtype=np.int64), np.ones(ped.n, dtype=bool)
    ind = np.unique(np.asarray(individuals, dtype=np.int64).ravel())
    if ind.size and (ind[0] < 0 or ind[-1] >= ped.n):
        raise ValueError(f"individuals must be global indices in [0, {ped.n}).")
    mask = np.zeros(ped.n, dtype=bool)
    mask[ind] = True
    return ind, mask


def _finish(a: np.ndarray, b: np.ndarray, symmetric: bool) -> np.ndarray:
    """Stack, canonicalize symmetric pairs to (lo, hi), drop a == b, sort and deduplicate."""
    a = np.asarray(a, dtype=np.int64)
    b = np.asarray(b, dtype=np.int64)
    if symmetric:
        a, b = np.minimum(a, b), np.maximum(a, b)
    keep = a != b
    pairs = np.column_stack([a[keep], b[keep]])
    if pairs.shape[0] == 0:
        return _EMPTY.copy()
    return np.ascontiguousarray(np.unique(pairs, axis=0))


def _join(left: np.ndarray, right: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Equi-join on int64 keys (negative keys never match): all (i, j) with left[i] == right[j]."""
    order = np.argsort(right, kind="stable")
    rs = right[order]
    lo = np.searchsorted(rs, left, "left")
    hi = np.searchsorted(rs, left, "right")
    cnt = np.where(left >= 0, hi - lo, 0)
    total = int(cnt.sum())
    il = np.repeat(np.arange(left.size, dtype=np.int64), cnt)
    offs = np.arange(total, dtype=np.int64) - np.repeat(np.cumsum(cnt) - cnt, cnt)
    ir = order[np.repeat(lo, cnt) + offs]
    return il, ir


def _within_groups(keys: np.ndarray, items: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """All unordered pairs of ``items`` sharing a key (negative keys excluded)."""
    ok = keys >= 0
    keys, items = keys[ok], items[ok]
    order = np.argsort(keys, kind="stable")
    keys, items = keys[order], items[order]
    if keys.size == 0:
        return items[:0], items[:0]
    start = np.ones(keys.size, dtype=bool)
    start[1:] = keys[1:] != keys[:-1]
    gid = np.cumsum(start) - 1
    gstart = np.flatnonzero(start)
    gend = np.append(gstart[1:], keys.size)
    pos = np.arange(keys.size)
    later = gend[gid] - pos - 1  # partners after this item in its group
    total = int(later.sum())
    first = np.repeat(pos, later)
    offs = np.arange(total) - np.repeat(np.cumsum(later) - later, later)
    second = first + 1 + offs
    return items[first], items[second]


def _ancestor_columns(ped: Pedigree, x: np.ndarray, depth: int) -> np.ndarray:
    """(len(x), 2**depth) ancestors of each x at exactly ``depth`` meioses, -1 where unknown."""
    cols = x[:, None]
    for _ in range(depth):
        safe = np.maximum(cols, 0)
        m = np.where(cols >= 0, ped.mother[safe], -1)
        f = np.where(cols >= 0, ped.father[safe], -1)
        cols = np.concatenate([m, f], axis=1)
    return cols


def _is_lineal(ped: Pedigree, a: np.ndarray, b: np.ndarray, max_depth: int = 8) -> np.ndarray:
    """True where one of the pair is an ancestor of the other (searched up to ``max_depth``)."""
    out = np.zeros(a.size, dtype=bool)
    gap = ped.generation[a].astype(np.int64) - ped.generation[b]
    young = np.where(gap > 0, a, b)
    old = np.where(gap > 0, b, a)
    gap = np.abs(gap)
    for d in range(1, min(int(gap.max(initial=0)), max_depth) + 1):
        rows = np.flatnonzero(gap >= d)
        anc = _ancestor_columns(ped, young[rows], d)
        out[rows] |= np.any(anc == old[rows, None], axis=1)
    return out


# -- direct classes ----------------------------------------------------------------------

def spouses(ped: Pedigree, individuals=None) -> np.ndarray:
    """Pairs that mated, as ``(lo, hi)``. See the module docstring."""
    _, mask = _members(ped, individuals)
    e = ped.mate_edges
    keep = mask[e[:, 0]] & mask[e[:, 1]]
    return _finish(e[keep, 0], e[keep, 1], symmetric=True)


def parent_offspring(ped: Pedigree, individuals=None) -> np.ndarray:
    """``(parent, child)`` pairs."""
    return lineal(ped, 1, individuals)


def grandparent_grandchild(ped: Pedigree, individuals=None) -> np.ndarray:
    """``(grandparent, grandchild)`` pairs."""
    return lineal(ped, 2, individuals)


def lineal(ped: Pedigree, depth: int, individuals=None) -> np.ndarray:
    """``(ancestor, descendant)`` pairs joined by a lineal chain of exactly ``depth`` meioses."""
    if depth < 1:
        raise ValueError("depth must be at least 1.")
    ind, mask = _members(ped, individuals)
    paths = ped.lineal_paths(ind, depth)
    keep = mask[paths[:, -1]]
    return _finish(paths[keep, -1], paths[keep, 0], symmetric=False)


def full_siblings(ped: Pedigree, individuals=None) -> np.ndarray:
    """Children of the same couple (both parents known), as ``(lo, hi)``."""
    ind, _ = _members(ped, individuals)
    a, b = _within_groups(ped.couple_key(ind), ind)
    return _finish(a, b, symmetric=True)


def _half(ped: Pedigree, individuals, shared: np.ndarray, other: np.ndarray) -> np.ndarray:
    ind, _ = _members(ped, individuals)
    ind = ind[(ped.mother[ind] >= 0) & (ped.father[ind] >= 0)]
    a, b = _within_groups(shared[ind], ind)
    keep = other[a] != other[b]
    return _finish(a[keep], b[keep], symmetric=True)


def maternal_half_siblings(ped: Pedigree, individuals=None) -> np.ndarray:
    """Same mother, different (known) fathers, as ``(lo, hi)``."""
    return _half(ped, individuals, ped.mother, ped.father)


def paternal_half_siblings(ped: Pedigree, individuals=None) -> np.ndarray:
    """Same father, different (known) mothers, as ``(lo, hi)``."""
    return _half(ped, individuals, ped.father, ped.mother)


def half_siblings(ped: Pedigree, individuals=None) -> np.ndarray:
    """Exactly one parent in common (both couples complete), as ``(lo, hi)``.

    The union of maternal and paternal half siblings when sexes are consistent; grouped by
    parent regardless of role, so it also holds for hand-built pedigrees without sexes.
    """
    ind, _ = _members(ped, individuals)
    ind = ind[(ped.mother[ind] >= 0) & (ped.father[ind] >= 0)]
    a, b = _within_groups(np.concatenate([ped.mother[ind], ped.father[ind]]),
                          np.concatenate([ind, ind]))
    couple = ped.couple_key()
    keep = couple[a] != couple[b]
    return _finish(a[keep], b[keep], symmetric=True)


# -- collateral classes ------------------------------------------------------------------

def _up_side(ped: Pedigree, ind: np.ndarray, k: int) -> np.ndarray:
    """Lineal paths of k meioses up from ``ind`` whose end has both parents known."""
    paths = ped.lineal_paths(ind, k)
    end = paths[:, -1]
    return paths[(ped.mother[end] >= 0) & (ped.father[end] >= 0)]


def collateral(ped: Pedigree, up_a: int, up_b: int, half: bool = False,
               individuals=None) -> np.ndarray:
    """Pairs whose ancestors at ``up_a`` and ``up_b`` meioses are full (or half) siblings.

    Parameters
    ----------
    ped : Pedigree
    up_a, up_b : int
        Meioses from ``a`` and from ``b`` up to the two siblings (0 = the proband itself).
        ``(0, 0)`` is siblings, ``(0, 1)`` avuncular, ``(1, 1)`` first cousins, ``(1, 2)``
        first cousins once removed, ``(2, 2)`` second cousins, ``(0, 2)`` great-avuncular.
    half : bool
        Half siblings (exactly one shared parent, the other parents known and different)
        instead of full siblings.
    individuals : (k,) int, optional
        Restrict both members to this set.

    Returns
    -------
    (n_pairs, 2) int64
        ``(a, b)`` with ``a`` the member at ``up_a``; ``(lo, hi)`` when ``up_a == up_b``.
        Pairs in which one member is an ancestor of the other are dropped.

    Notes
    -----
    The path is ``a``'s lineal chain up through the sibling to its "outer" parent, the
    mating chain between the siblings' parents (1 mating for full, 2 for half), and ``b``'s
    lineal chain; no individual may repeat on it. Its signature is
    ``PathSignature(up_a + up_b + 2, 2, ((1 or 2, 2),))``.
    """
    if up_a < 0 or up_b < 0:
        raise ValueError("up_a and up_b must be non-negative.")
    ind, _ = _members(ped, individuals)
    pa = _up_side(ped, ind, up_a)
    pb = pa if up_b == up_a else _up_side(ped, ind, up_b)
    sa, sb = pa[:, -1], pb[:, -1]
    mo, fa = ped.mother, ped.father
    out_a, out_b = [], []
    if not half:
        joins = [(ped.couple_key(sa), ped.couple_key(sb), None, None)]
    else:
        joins = [(mo[sa], mo[sb], fa, mo), (fa[sa], fa[sb], mo, fa)]
    for kl, kr, other, shared in joins:
        il, ir = _join(kl, kr)
        xa, xb = sa[il], sb[ir]
        if half:
            keep = other[xa] != other[xb]
            il, ir, xa, xb = il[keep], ir[keep], xa[keep], xb[keep]
            chain = np.column_stack([other[xa], shared[xa], other[xb]])
        else:
            keep = xa != xb
            il, ir, xa, xb = il[keep], ir[keep], xa[keep], xb[keep]
            chain = np.column_stack([mo[xa], fa[xa]])
        every = np.concatenate([pa[il], chain, pb[ir]], axis=1)
        ok = _rows_distinct(every)
        out_a.append(pa[il[ok], 0])
        out_b.append(pb[ir[ok], 0])
    a = np.concatenate(out_a)
    b = np.concatenate(out_b)
    if up_a != up_b and a.size:
        keep = ~_is_lineal(ped, a, b)
        a, b = a[keep], b[keep]
    return _finish(a, b, symmetric=(up_a == up_b))


def avuncular(ped: Pedigree, individuals=None) -> np.ndarray:
    """``(aunt or uncle, niece or nephew)``: ``a`` is a full sibling of a parent of ``b``."""
    return collateral(ped, 0, 1, individuals=individuals)


def half_avuncular(ped: Pedigree, individuals=None) -> np.ndarray:
    """``a`` is a half sibling of a parent of ``b``."""
    return collateral(ped, 0, 1, half=True, individuals=individuals)


def first_cousins(ped: Pedigree, individuals=None) -> np.ndarray:
    """A parent of each are full siblings."""
    return collateral(ped, 1, 1, individuals=individuals)


def half_first_cousins(ped: Pedigree, individuals=None) -> np.ndarray:
    """A parent of each are half siblings."""
    return collateral(ped, 1, 1, half=True, individuals=individuals)


def first_cousins_once_removed(ped: Pedigree, individuals=None) -> np.ndarray:
    """``(older, younger)``: a parent of ``a`` and a grandparent of ``b`` are full siblings."""
    return collateral(ped, 1, 2, individuals=individuals)


def second_cousins(ped: Pedigree, individuals=None) -> np.ndarray:
    """A grandparent of each are full siblings."""
    return collateral(ped, 2, 2, individuals=individuals)


# -- general single-mating-chain paths ----------------------------------------------------

def _end_table(ped: Pedigree, ind: np.ndarray, steps: int) -> tuple[np.ndarray, np.ndarray]:
    """Lineal chains of ``steps`` meioses from ``ind`` (proband first, attach last) and, for
    upward chains, the other parent of the second-oldest member (the forced next node)."""
    if steps == 0:
        return ind[:, None], np.full(ind.size, -1, dtype=np.int64)
    paths = ped.lineal_paths(ind, steps)
    if steps < 0:
        return paths, np.full(paths.shape[0], -1, dtype=np.int64)
    c, x = paths[:, -2], paths[:, -1]
    ok = (ped.mother[c] >= 0) & (ped.father[c] >= 0)
    other = ped.mother[c] + ped.father[c] - x
    return paths[ok], other[ok]


def enumerate_paths(ped: Pedigree, steps_a: int, steps_b: int, n_mu: int,
                    individuals=None) -> np.ndarray:
    """Pairs joined by a path of one exact single-mating-chain structure.

    Parameters
    ----------
    ped : Pedigree
    steps_a, steps_b : int
        Each proband's lineal chain, signed as in :class:`~.pedigree.Path`: ``+k`` walks up
        ``k`` meioses (the proband is a sink), ``-k`` walks down (a source), ``0`` puts the
        proband on the mating chain (terminal mating).
    n_mu : int
        Matings on the chain, at least 1.
    individuals : (k,) int, optional
        Restrict both probands to this set.

    Returns
    -------
    (n_pairs, 2) int64
        ``(a, b)`` in the roles of ``steps_a`` and ``steps_b``; ``(lo, hi)`` when the two
        are equal. Empty for the excluded ``(N_mu, N_o) = (1, 1)`` structure.

    Notes
    -----
    Exactly the paths :meth:`Pedigree.paths` finds, so for any pair the two agree. Every
    mating chain is a simple path in the mate graph; in a mate graph with cycles a pair can
    be joined by chains of several lengths and appears under each.
    """
    if n_mu < 1:
        raise ValueError("n_mu must be at least 1; use lineal() for paths without matings.")
    n_o = int(steps_a > 0) + int(steps_b > 0)
    if n_mu == 1 and n_o == 1:
        return _EMPTY.copy()
    ind, _ = _members(ped, individuals)
    n = ped.n
    pa, fa_forced = _end_table(ped, ind, steps_a)
    if steps_a > 0:
        chain = np.column_stack([pa[:, -1], fa_forced])
    else:
        chain = pa[:, -1:]
    lin_a = pa[:, :-1]
    while chain.shape[1] - 1 < n_mu:
        rows, nxt = _expand_csr(ped._mate_indptr, ped._mate_nbr, chain[:, -1])
        keep = ~np.any(chain[rows] == nxt[:, None], axis=1)
        rows, nxt = rows[keep], nxt[keep]
        chain = np.column_stack([chain[rows], nxt])
        lin_a = lin_a[rows]
        if chain.shape[0] == 0:
            return _EMPTY.copy()
    pb, fb_forced = _end_table(ped, ind, steps_b)
    if steps_b > 0:
        il, ir = _join(chain[:, -1] * n + chain[:, -2], pb[:, -1] * n + fb_forced)
    else:
        il, ir = _join(chain[:, -1], pb[:, -1])
    lin_b = pb[ir, :-1]
    every = np.concatenate([lin_a[il], chain[il], lin_b], axis=1)
    ok = _rows_distinct(every)
    first = lin_a[il, 0] if lin_a.shape[1] else chain[il, 0]
    second = lin_b[:, 0] if lin_b.shape[1] else pb[ir, 0]
    return _finish(first[ok], second[ok], symmetric=(steps_a == steps_b))


def step_siblings(ped: Pedigree, individuals=None) -> np.ndarray:
    """Children of two couples sharing no parent whose couples are joined by one mating."""
    return enumerate_paths(ped, 1, 1, 3, individuals)


def parents_of_spouses(ped: Pedigree, individuals=None) -> np.ndarray:
    """``a`` is a parent of ``i``, ``b`` a parent of ``j``, and ``i`` and ``j`` mated."""
    return enumerate_paths(ped, -1, -1, 1, individuals)


# -- dispatch -----------------------------------------------------------------------------

#: Named classes, each a function ``(pedigree, individuals=None) -> (n_pairs, 2) int64``.
CLASS_SPECS: dict[str, Callable[..., np.ndarray]] = {
    "spouses": spouses,
    "parent_offspring": parent_offspring,
    "grandparent_grandchild": grandparent_grandchild,
    "full_siblings": full_siblings,
    "maternal_half_siblings": maternal_half_siblings,
    "paternal_half_siblings": paternal_half_siblings,
    "half_siblings": half_siblings,
    "step_siblings": step_siblings,
    "avuncular": avuncular,
    "half_avuncular": half_avuncular,
    "first_cousins": first_cousins,
    "half_first_cousins": half_first_cousins,
    "first_cousins_once_removed": first_cousins_once_removed,
    "second_cousins": second_cousins,
    "parents_of_spouses": parents_of_spouses,
}

#: The alpha's ``enumerate_class`` spec names, mapped to the classes above.
ALPHA_CLASS_NAMES: dict[str, str] = {
    "full_sibs": "full_siblings",
    "half_sibs": "half_siblings",
    "step_sibs": "step_siblings",
    "parent_offspring": "parent_offspring",
    "grandparent": "grandparent_grandchild",
    "avuncular": "avuncular",
    "first_cousins": "first_cousins",
    "parent_parent": "spouses",
    "married_couple_parents": "parents_of_spouses",
}

_CASE_SIGN = {"sink": 1, "source": -1, "terminal_mating": 0}


def enumerate_class(ped: Pedigree, spec: str | PathSignature, individuals=None) -> np.ndarray:
    """All pairs of a relationship class among ``individuals``.

    Parameters
    ----------
    ped : Pedigree
    spec : str or PathSignature
        A name in :data:`CLASS_SPECS` or :data:`ALPHA_CLASS_NAMES`, or a signature. A
        signature with no mating chain gives lineal pairs (or ``(i, i)`` for ``self``); one
        with a single mating chain gives every pair joined by a path with that signature,
        over all ways of splitting ``sum_N_lin`` between the two probands (so
        ``(4, 2, ((1, 2),))`` returns first cousins *and* great-avuncular pairs, which the
        predictor treats alike).
    individuals : (k,) int, optional
        Restrict both members to this set.

    Returns
    -------
    (n_pairs, 2) int64
        For a signature, ``a`` takes ``proband_A_case`` and ``b`` ``proband_B_case``; pairs
        are ``(lo, hi)`` when the two cases are the same.
    """
    if isinstance(spec, PathSignature):
        return _enumerate_signature(ped, spec, individuals)
    name = str(spec).strip().lower()
    name = ALPHA_CLASS_NAMES.get(name, name)
    if name not in CLASS_SPECS:
        raise ValueError(
            f"unknown class spec {spec!r}; use one of {sorted(CLASS_SPECS)}, an alpha name "
            f"in {sorted(ALPHA_CLASS_NAMES)}, or a PathSignature."
        )
    return CLASS_SPECS[name](ped, individuals)


def _enumerate_signature(ped: Pedigree, sig: PathSignature, individuals) -> np.ndarray:
    ca, cb = sig.proband_A_case, sig.proband_B_case
    if sig.n_mating_chains == 0:
        if sig.sum_N_lin == 0:
            ind, _ = _members(ped, individuals)
            return np.column_stack([ind, ind]) if (ca, cb) == ("sink", "sink") else _EMPTY.copy()
        if {ca, cb} != {"sink", "source"}:
            return _EMPTY.copy()
        pairs = lineal(ped, sig.sum_N_lin, individuals)  # (ancestor = source, descendant)
        return pairs if ca == "source" else np.ascontiguousarray(pairs[:, ::-1])
    if sig.n_mating_chains > 1:
        raise NotImplementedError("paths with more than one mating chain are not enumerated.")
    (n_mu, n_o), = sig.mating_chains
    sa, sb = _CASE_SIGN[ca], _CASE_SIGN[cb]
    if n_o != int(sa > 0) + int(sb > 0):
        raise ValueError(f"signature {sig} is inconsistent: N_o must count its sink probands.")
    blocks = []
    total = sig.sum_N_lin
    for k_a in range(total + 1):
        k_b = total - k_a
        if (k_a == 0) != (sa == 0) or (k_b == 0) != (sb == 0):
            continue
        blocks.append(enumerate_paths(ped, sa * k_a, sb * k_b, n_mu, individuals))
    if not blocks:
        return _EMPTY.copy()
    pairs = np.concatenate(blocks)
    return _finish(pairs[:, 0], pairs[:, 1], symmetric=(ca == cb))
