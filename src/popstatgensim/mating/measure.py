"""Measurements on a generation's mate graph and offspring (mechanism checks, ported from the alpha)."""

from __future__ import annotations

import numpy as np

from . import _kernels as K

__all__ = ["mate_chain_correlation", "count_cycles", "sib_pair_counts", "sibship_counts",
           "realized_mate_correlation"]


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
    s = sibship_counts(mother, father)
    return s["N_FS"], s["N_MHS"] + s["N_PHS"]


def sibship_counts(mother, father) -> dict:
    """Sibling-pair counts and the sibship effective size of a set of offspring.

    The ``mating_model`` writeup, Section 1 (eqs. ``sib-pairs``, ``fs-per-offspring``,
    ``share-parent`` and ``Ne-sibship``), over offspring with parents ``mother`` and ``father``
    (global indices, both known): ``N_ij`` is the number of these offspring of mother ``i`` and
    father ``j``.

    Returns
    -------
    dict
        ``n`` (offspring), ``N_FS``, ``N_MHS``, ``N_PHS`` (pairs), ``fs_per``, ``mhs_per``,
        ``phs_per`` (``2 N / n``: siblings of each kind per offspring), ``half_share`` (half-sib
        pairs over all sib pairs), ``mu_N`` and ``V_N`` (mean and population variance of
        ``N_ij`` over mate pairs with ``N_ij > 0``), ``Q_m``, ``Q_p`` (probabilities that two
        distinct offspring share a mother, a father) and ``N_e = 4 / (Q_m + Q_p)`` (infinite when
        no two offspring share a parent; NaN for fewer than two offspring).
    """
    mother = np.asarray(mother, np.int64).ravel()
    father = np.asarray(father, np.int64).ravel()
    n = int(mother.size)
    c2 = lambda c: int((c * (c - 1) // 2).sum())  # noqa: E731
    if n == 0:
        nan = float("nan")
        return dict(n=0, N_FS=0, N_MHS=0, N_PHS=0, fs_per=nan, mhs_per=nan, phs_per=nan,
                    half_share=nan, mu_N=nan, V_N=nan, Q_m=nan, Q_p=nan, N_e=nan)
    c_pair = np.unique(np.column_stack([mother, father]), axis=0, return_counts=True)[1]
    c_m = np.unique(mother, return_counts=True)[1]
    c_f = np.unique(father, return_counts=True)[1]
    fs = c2(c_pair)
    mhs = c2(c_m) - fs
    phs = c2(c_f) - fs
    if n >= 2:
        q_m = float((c_m * (c_m - 1)).sum()) / (n * (n - 1))
        q_p = float((c_f * (c_f - 1)).sum()) / (n * (n - 1))
        ne = 4.0 / (q_m + q_p) if q_m + q_p > 0 else float("inf")
    else:
        q_m = q_p = ne = float("nan")
    total = fs + mhs + phs
    return dict(n=n, N_FS=fs, N_MHS=mhs, N_PHS=phs, fs_per=2 * fs / n, mhs_per=2 * mhs / n,
                phs_per=2 * phs / n, half_share=(mhs + phs) / total if total else float("nan"),
                mu_N=float(c_pair.mean()), V_N=float(c_pair.var()), Q_m=q_m, Q_p=q_p, N_e=ne)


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
