"""Numba kernel of the constraint pass of one matching round (see :mod:`.pairing`).

The pass is sequential (each accepted pair changes the mate graph the next pair is checked
against), so it is a plain loop compiled with numba. Relative avoidance needs pedigree kinship,
which lives in numpy code, so the kernel is **resumable**: when it needs a kinship answer it does
not have, it returns the position and what it needs; the caller computes it (vectorized over the
repair window) and calls the kernel again from that position. All state lives in the arrays, so
a resumed pass is identical to an uninterrupted one.

Individuals are local ids ``0..n_group-1``. The reference implementation in pure Python is in
``tests/mating/test_kernels.py``.
"""

from __future__ import annotations

import numpy as np
from numba import njit

DONE, NEED_PAIR, NEED_WINDOW = 0, 1, 2
UNKNOWN = np.int8(2)


@njit(cache=True)
def find(parent, x):
    """Union-find root with path compression."""
    root = x
    while parent[root] != root:
        root = parent[root]
    while parent[x] != root:
        nxt = parent[x]
        parent[x] = root
        x = nxt
    return root


@njit(cache=True)
def union(parent, size, x, y):
    """Merge the components of x and y (union by size; ties keep x's root). False if already one."""
    rx = find(parent, x)
    ry = find(parent, y)
    if rx == ry:
        return False
    if size[rx] < size[ry]:
        rx, ry = ry, rx
    parent[ry] = rx
    size[rx] += size[ry]
    return True


@njit(cache=True)
def add_edges(a, b, parent, size, mates, n_mates):
    """Record existing mate pairs (a[t], b[t]) in the union-find and the mate lists."""
    for t in range(a.shape[0]):
        i, j = a[t], b[t]
        union(parent, size, i, j)
        mates[i, n_mates[i]] = j
        n_mates[i] += 1
        mates[j, n_mates[j]] = i
        n_mates[j] += 1


@njit(cache=True)
def _basic_ok(i, j, parent, mates, n_mates, forbid_cycles):
    if i == j:
        return False
    for t in range(n_mates[i]):
        if mates[i, t] == j:
            return False
    if forbid_cycles and find(parent, i) == find(parent, j):
        return False
    return True


@njit(cache=True)
def constrain_round(f, m, start, parent, size, mates, n_mates, rel, win_rel, win_pos,
                    status, counts, forbid_cycles, check_rel, window):
    """Accept, repair or drop the proposed pairs ``(f[idx], m[idx])`` in rank order.

    Constraints: no self pair, no repeat of an earlier pair, no cycle in the mate graph
    (``forbid_cycles``), no relatives (``check_rel``; ``rel[idx]`` is 0 = not relatives,
    1 = relatives, 2 = unknown for the pair currently at ``idx``). A rejected pair takes the male
    of the first acceptable pair among the next ``window`` unprocessed ones (the two males swap,
    so the moved pair at the later position becomes unknown for the relative check); if there is
    none the pair is dropped.

    Parameters
    ----------
    f, m : (n,) int64
        Proposed females and males in rank order; ``m`` is permuted in place by repairs.
    start : int
        Position to resume from.
    parent, size : (n_group,) int64
        Union-find state over the group's individuals (updated).
    mates : (n_group, R) int64, n_mates : (n_group,) int64
        Each individual's mates so far (updated).
    rel : (n,) int8
        Relative status of the pair at each position (updated by swaps).
    win_rel : (window,) int8, win_pos : int
        Relative status of ``(f[win_pos], m[win_pos + 1 + t])``, valid only when resuming at
        ``win_pos``; candidates past the end must be marked 1.
    status : (n,) int8
        Out: 1 accepted, 0 dropped (-1 not yet processed).
    counts : (2,) int64
        Out (accumulated): rejections, drops.

    Returns
    -------
    (pos, need) : int, int
        ``need`` is DONE (pos = n), NEED_PAIR (fill ``rel[pos]``) or NEED_WINDOW (fill
        ``win_rel`` for position ``pos``).
    """
    n = f.shape[0]
    for idx in range(start, n):
        i = f[idx]
        j = m[idx]
        if check_rel and rel[idx] == UNKNOWN:
            return idx, NEED_PAIR
        good = _basic_ok(i, j, parent, mates, n_mates, forbid_cycles)
        if check_rel and rel[idx] != 0:
            good = False
        if not good:
            if check_rel and win_pos != idx:
                return idx, NEED_WINDOW
            counts[0] += 1
            chosen = -1
            stop = min(n, idx + window + 1)
            for c in range(idx + 1, stop):
                if check_rel and win_rel[c - idx - 1] != 0:
                    continue
                if _basic_ok(i, m[c], parent, mates, n_mates, forbid_cycles):
                    chosen = c
                    break
            if chosen < 0:
                counts[1] += 1
                status[idx] = 0
                continue
            tmp = m[idx]
            m[idx] = m[chosen]
            m[chosen] = tmp
            rel[idx] = 0
            rel[chosen] = UNKNOWN
            j = m[idx]
        status[idx] = 1
        union(parent, size, i, j)
        mates[i, n_mates[i]] = j
        n_mates[i] += 1
        mates[j, n_mates[j]] = i
        n_mates[j] += 1
    return n, DONE
