"""Pairing within one mating group by matching rounds (the alpha's ``build_mate_graph``, D-0006).

Round 0 matches every female against every male (the larger sex truncated to the smaller count by
a random subset). Round ``k >= 1`` draws a random sex-balanced subset of
``q[k] * min(n_females, n_males)`` of each sex (stochastically rounded) and matches them again.

**Who takes part in round k** (``nested``, revision 2 of the rounds model, the default). The
round-``k`` participants of each sex are drawn from the people whose round ``k - 1`` union was
kept (formed and not rejected by the constraints), so that someone with ``k + 1`` mates has had
``k`` mates first and the number of mates ``K`` follows the survival curve ``q`` of
`~.partners.Partners`: ``P(K >= k + 1) = q[k]`` among the people paired in round 0. The sex in
excess (left out of round 0) has no mates and does not enter later rounds. Round ``k`` takes
``q[k] / q[k - 1]`` of round ``k - 1``'s kept unions (stochastically rounded), which is
``q[k] * min(n_females, n_males)`` in expectation in every deme, however small; a union rejected
by the constraints ends its people's sequence of mates. The round's males are drawn among those
who are not yet a mate of any of its females (`_males_avoiding_mates`), since the pool holds
every female's previous mate.

A round-``k`` union joins two people who are both at their ``(k + 1)``-th mate. So where a deme
has a single union left after round ``k - 1``, round ``k`` can only re-propose that couple, and a
small deme with rare multi-partnering realizes fewer people with three or more mates than ``q``.

Revision 1 (``nested=False``; the released ``uk_1900_1970`` versions) drew every round's
participants from all of the group's adults, so ``P(K >= 2)`` came out above ``q[1]`` and
``P(K >= 3)`` far below ``q[2]`` (audit batch 5 #4); it is kept only to reproduce them.

**One round** (a rank copula): with ``r == 0`` both sides are randomly permuted and paired.
Otherwise every participating male gets fresh noise ``e``, centered and scaled to exact variance
``1 - r**2`` over the round's males, and a mate value ``r * a_male + e``; females are sorted by
their index ``a_female`` and males by mate value, and paired by rank. The realized correlation is
close to, not exactly, ``r``. Because every round draws fresh noise, two mates of one individual
are conditionally independent given that individual, so their indices correlate at about
``r**2`` (more precisely the product of the two rounds' realized correlations).

**Constraints** are applied after the matching, in rank order: no repeat of an earlier pair, no
cycle in the mate graph (``forbid_cycles``), no relatives (``avoid_relatives``). A rejected pair
swaps its male with the first acceptable male among the next ``window`` unprocessed pairs; with
none, the pair is dropped and counted. Rank neighbors have similar values, so repairs barely move
the correlation. In round 0 nothing can be rejected except relatives.

**Repair window.** The window is a fixed number of rank positions (default 32), not a fraction of
the deme. In a small round (32 pairs or fewer) it already reaches every remaining pair, so a larger
window could not help; in a large round, cycle and repeat rejections are rare (of order log n per
round) and almost always repaired within a few positions, while a window growing with n would allow
far-apart swaps that distort the correlation without being needed. A swap at rank distance ``d`` in
a round of ``n`` pairs moves the pair by about ``d / n`` in quantile, so the fixed window bounds the
distortion more tightly as demes grow. It is a parameter of :class:`~.Mating` for the rare case
(dense relative avoidance in small inbred demes) where drops become frequent; drops are reported.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Callable

import numpy as np

from . import _kernels as K

__all__ = ["GroupState", "RoundStats", "pair_group", "match_one_round"]


@dataclass
class GroupState:
    """Mate-graph state of one mating group: union-find and mate lists over local ids."""

    parent: np.ndarray
    size: np.ndarray
    mates: np.ndarray
    n_mates: np.ndarray

    @classmethod
    def new(cls, n: int, max_mates: int) -> "GroupState":
        return cls(np.arange(n, dtype=np.int64), np.ones(n, np.int64),
                   np.full((n, max(max_mates, 1)), -1, np.int64), np.zeros(n, np.int64))

    def add_edges(self, a: np.ndarray, b: np.ndarray) -> None:
        K.add_edges(np.ascontiguousarray(a, np.int64), np.ascontiguousarray(b, np.int64),
                    self.parent, self.size, self.mates, self.n_mates)


@dataclass
class RoundStats:
    round: int
    n_proposed: int
    n_pairs: int
    rejections: int
    dropped: int
    r_realized: float

    def to_dict(self) -> dict:
        return {k: getattr(self, k) for k in self.__dataclass_fields__}


def _exact_var(x: np.ndarray, var: float) -> np.ndarray:
    x = x - x.mean()
    v = x.var()
    if var <= 0 or v <= 0:
        return np.zeros_like(x)
    return x * np.sqrt(var / v)


def match_one_round(fp: np.ndarray, mp: np.ndarray, fval: np.ndarray, mval: np.ndarray, r: float,
                    rng: np.random.Generator) -> tuple[np.ndarray, np.ndarray]:
    """Rank-match one round of equally many females ``fp`` and males ``mp`` (local ids).

    Returns the females and males in rank order; position ``t`` is the proposed pair ``t``.
    """
    n = fp.size
    if r == 0 or n == 0:
        return rng.permutation(fp), rng.permutation(mp)
    noise = _exact_var(rng.standard_normal(n), 1.0 - r * r)
    mate_value = r * mval[mp] + noise
    return (fp[np.argsort(fval[fp], kind="stable")],
            mp[np.argsort(mate_value, kind="stable")])


def _stochastic_round(x: float, rng: np.random.Generator) -> int:
    lo = int(np.floor(x))
    return lo + int(rng.random() < x - lo)


def _males_avoiding_mates(pool_m, fp, n_take, state: GroupState, rng) -> np.ndarray:
    """``n_take`` males of ``pool_m`` for a nested round whose females are ``fp``: drawn from the
    males who are not yet a mate of any of them, topped up at random from those who are when
    too few are left (then some proposals are repeats, rejected by the constraints).

    In a nested round every female's previous mate is in the pool too, so drawing the males
    blindly would re-propose a couple with probability about one over the pool's size, which in
    a small pool (a few unions in a round of a small deme) drops most of the round. Each male
    still enters with probability ``n_take / len(pool_m)`` when the pool holds the round's
    unions only (one mate per female in it): with ``t`` of ``m`` couples' females drawn, a male
    enters when his mate is not drawn, ``(1 - t/m) t / (m - t) = t / m``, or when the pool is too
    small and he is drawn to top it up.
    """
    mates = state.mates[fp]
    taken = np.isin(pool_m, mates[mates >= 0])
    free, rest = pool_m[~taken], pool_m[taken]
    if free.size >= n_take:
        return rng.choice(free, n_take, replace=False)
    return np.concatenate([free, rng.choice(rest, n_take - free.size, replace=False)])


def _corr(a: np.ndarray, b: np.ndarray) -> float:
    if a.size < 2 or a.std() == 0 or b.std() == 0:
        return float("nan")
    return float(np.corrcoef(a, b)[0, 1])


def _constrain(of, om, state: GroupState, relatives, forbid_cycles: bool, window: int):
    """Run the resumable kernel to completion; returns (status, rejections, dropped)."""
    n = of.size
    check = relatives is not None
    rel = np.zeros(n, np.int8)
    if check and n:
        rel[:] = relatives(of, om)
    win_rel = np.ones(max(window, 1), np.int8)
    win_pos = -1
    status = np.full(n, -1, np.int8)
    counts = np.zeros(2, np.int64)
    pos = 0
    while True:
        pos, need = K.constrain_round(of, om, pos, state.parent, state.size, state.mates,
                                      state.n_mates, rel, win_rel, win_pos, status, counts,
                                      forbid_cycles, check, window)
        if need == K.DONE:
            break
        if need == K.NEED_PAIR:
            rel[pos] = relatives(of[pos:pos + 1], om[pos:pos + 1])[0]
        else:
            cand = om[pos + 1:pos + 1 + window]
            win_rel[:] = 1
            if cand.size:
                win_rel[:cand.size] = relatives(np.full(cand.size, of[pos]), cand)
            win_pos = pos
    return status, int(counts[0]), int(counts[1])


@dataclass
class GroupPairs:
    """Unions formed in one group, as local ids, in the order they were formed."""

    female: np.ndarray
    male: np.ndarray
    round: np.ndarray
    rounds: list = field(default_factory=list)


def pair_group(females: np.ndarray, males: np.ndarray, fval: np.ndarray, mval: np.ndarray,
               r: float, q: tuple[float, ...], rng: np.random.Generator, *,
               state: GroupState, forbid_cycles: bool = True, window: int = 32,
               relatives: Callable[[np.ndarray, np.ndarray], np.ndarray] | None = None,
               nested: bool = True) -> GroupPairs:
    """Form the unions of one mating group.

    Parameters
    ----------
    females, males : (n_f,), (n_m,) int64
        Local ids of the group's females and males.
    fval, mval : (n_group,) float64
        Female-side and male-side index of every local id (only the matching sex is read).
    r : float
        Target correlation.
    q : tuple of float
        Partner survival array (``Partners.q``).
    rng : numpy.random.Generator
        The group's stream; everything is drawn from it.
    state : GroupState
        Mate-graph state, updated in place (pre-seeded with earlier unions if any).
    forbid_cycles : bool
    window : int
        Repair window (rank positions).
    relatives : callable, optional
        ``relatives(a, b)`` -> (k,) bool: whether local ids ``a[t]`` and ``b[t]`` are too closely
        related to mate. None disables the check.
    nested : bool
        Draw round ``k``'s participants from round ``k - 1``'s kept unions (default; see the
        module notes). False: from all of the group's females and males (revision 1).
    """
    females = np.asarray(females, np.int64)
    males = np.asarray(males, np.int64)
    n_pairs_1 = min(females.size, males.size)
    out_f, out_m, out_r, stats = [], [], [], []
    pool_f, pool_m = females, males       # who may enter the next round
    for k, qk in enumerate(q):
        if k == 0:
            fp = females if females.size == n_pairs_1 else rng.choice(females, n_pairs_1, replace=False)
            mp = males if males.size == n_pairs_1 else rng.choice(males, n_pairs_1, replace=False)
        else:
            if nested:      # each of round k-1's unions continues with probability q[k] / q[k-1]
                n_take = _stochastic_round(qk / q[k - 1] * pool_f.size, rng)
            else:
                n_take = _stochastic_round(qk * n_pairs_1, rng)
            if n_take < 1:
                stats.append(RoundStats(k, 0, 0, 0, 0, float("nan")))
                if nested:
                    pool_f = pool_m = np.zeros(0, np.int64)
                continue
            fp = rng.choice(pool_f, n_take, replace=False)
            if nested:
                mp = _males_avoiding_mates(pool_m, fp, n_take, state, rng)
            else:
                mp = rng.choice(pool_m, n_take, replace=False)
        of, om = match_one_round(fp, mp, fval, mval, r, rng)
        of = np.ascontiguousarray(of, np.int64)
        om = np.ascontiguousarray(om, np.int64)
        status, n_rej, n_drop = _constrain(of, om, state, relatives, forbid_cycles, window)
        ok = status == 1
        af, am = of[ok], om[ok]
        if nested:      # sorted: the next draw must not depend on this round's rank order
            pool_f, pool_m = np.sort(af), np.sort(am)
        out_f.append(af)
        out_m.append(am)
        out_r.append(np.full(af.size, k, np.int32))
        stats.append(RoundStats(k, int(of.size), int(af.size), n_rej, n_drop,
                                _corr(fval[af], mval[am])))
    cat = (lambda xs, dt: np.concatenate(xs).astype(dt) if xs else np.zeros(0, dt))
    return GroupPairs(cat(out_f, np.int64), cat(out_m, np.int64), cat(out_r, np.int32), stats)
