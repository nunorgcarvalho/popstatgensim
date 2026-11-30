"""Measurements on a generation's mate graph and offspring (mechanism checks, ported from the alpha)."""

from __future__ import annotations

import numpy as np

from . import _kernels as K

__all__ = ["mate_chain_correlation", "count_cycles", "sib_pair_counts", "realized_mate_correlation"]


def _corr(a, b) -> float:
    a, b = np.asarray(a, float), np.asarray(b, float)
    if a.size < 2 or a.std() == 0 or b.std() == 0:
        return float("nan")
    return float(np.corrcoef(a, b)[0, 1])


def realized_mate_correlation(mother, father, values_f, values_m=None) -> float:
    """Correlation between mates' values over all unions (``values_*`` indexed by global index)."""
    values_m = values_f if values_m is None else values_m
    mother, father = np.asarray(mother), np.asarray(father)
    return _corr(np.asarray(values_f)[mother], np.asarray(values_m)[father])


def count_cycles(mother, father) -> int:
    """Number of independent cycles of the mate graph, ``U - (vertices - components)``."""
    a = np.asarray(mother, np.int64)
    b = np.asarray(father, np.int64)
    if a.size == 0:
        return 0
    ids, inv = np.unique(np.concatenate([a, b]), return_inverse=True)
    la, lb = inv[: a.size].astype(np.int64), inv[a.size:].astype(np.int64)
    parent = np.arange(ids.size, dtype=np.int64)
    size = np.ones(ids.size, np.int64)
    extra = 0
    for i, j in zip(la, lb):
        if not K.union(parent, size, i, j):
            extra += 1
    return extra


def sib_pair_counts(mother, father) -> tuple[int, int]:
    """(full-sib pairs, half-sib pairs) among offspring with parents ``mother``, ``father``."""
    mother = np.asarray(mother, np.int64)
    father = np.asarray(father, np.int64)
    c2 = lambda n: int((n * (n - 1) // 2).sum())  # noqa: E731
    couple = np.unique(np.column_stack([mother, father]), axis=0, return_counts=True)[1]
    full = c2(couple)
    shared = c2(np.unique(mother, return_counts=True)[1]) + c2(np.unique(father, return_counts=True)[1])
    return full, shared - 2 * full


def mate_chain_correlation(mother, father, round, values) -> dict:
    """Correlation between the values of two mates of the same individual (alpha D-0006 check).

    The rounds mechanism predicts ``Corr(y_j, y_k) = r(round of j) * r(round of k)`` for two mates
    ``j, k`` of one individual, and ``r**2`` when every round realizes the same ``r``.

    Parameters
    ----------
    mother, father : (u,) int
        Union rows (global indices).
    round : (u,) int
        Matching round of each union.
    values : array indexed by global index

    Returns
    -------
    dict
        ``corr`` (over all pairs of mates of one individual), ``n_triples``, ``rho_y`` (over all
        unions), ``rho_y_squared``, ``rho_y_product`` (mean product of the two rounds' realized
        correlations), ``round_rho_y`` (per round).
    """
    mother = np.asarray(mother, np.int64)
    father = np.asarray(father, np.int64)
    rnd = np.asarray(round, np.int64)
    values = np.asarray(values, float)
    n_rounds = int(rnd.max()) + 1 if rnd.size else 1
    round_rho = np.array([_corr(values[mother[rnd == k]], values[father[rnd == k]])
                          if (rnd == k).sum() >= 2 else np.nan for k in range(n_rounds)])
    rho = _corr(values[mother], values[father]) if mother.size > 1 else float("nan")

    who = np.concatenate([mother, father])
    mate = np.concatenate([father, mother])
    rr = np.concatenate([rnd, rnd])
    order = np.argsort(who, kind="stable")
    who, mate, rr = who[order], mate[order], rr[order]
    starts = np.flatnonzero(np.r_[True, who[1:] != who[:-1]])
    deg = np.diff(np.r_[starts, who.size])
    left, right, prod = [], [], []
    for d in np.unique(deg[deg >= 2]):
        s = starts[deg == d]
        i1, i2 = np.triu_indices(int(d), 1)
        a = (s[:, None] + i1[None, :]).ravel()
        b = (s[:, None] + i2[None, :]).ravel()
        left.append(mate[a])
        right.append(mate[b])
        prod.append(round_rho[rr[a]] * round_rho[rr[b]])
    n_triples = int(sum(x.size for x in left))
    out = {"n_triples": n_triples, "rho_y": rho, "rho_y_squared": rho ** 2,
           "round_rho_y": round_rho}
    if n_triples < 2:
        out.update(corr=float("nan"), rho_y_product=float("nan"))
        return out
    left, right, prod = np.concatenate(left), np.concatenate(right), np.concatenate(prod)
    out.update(corr=_corr(values[left], values[right]), rho_y_product=float(np.nanmean(prod)))
    return out
