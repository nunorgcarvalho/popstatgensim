"""Matching by pair weights (eq:matching-law) and choosing a mate for one individual
(eq:conditional-mate).

`sample_matching` draws one matching of a year's unmated females and males. It uses the exact
heat-bath sampler for small pools and, above ``Candidates.exact_below``, the candidate-set
sampler: each individual proposes ``k`` candidate mates drawn from a proposal ``q`` (uniform,
or mostly from the same and neighboring cells of a grid on the variables that localize mates,
such as location and age). The proposals of both sexes make one bipartite graph, an edge
wherever either side proposed the other, and each edge carries the weight ``w_ij / (n pi_ij)``,
``pi_ij`` the probability that the edge is in the graph; the heat-bath then runs on the graph.
Every individual's sum over its edges is an unbiased estimate of its sum over all free mates,
and because an edge is the same from both sides the sampler is an exact Gibbs sampler of the
law restricted to the graph. Cost per year: ``O(n k)`` per sweep, never ``O(n^2)``.

`PairWeights` and `MateChooser` expose the single-individual operation: given everyone else's
pairs, female ``i`` is matched with free male ``j`` with probability
``(w_ij / n) / (1 + sum_j' w_ij' / n)`` and stays unmated otherwise. `MateChooser` draws mates
one individual at a time without replacement, optionally conditional on a mate being found and
subject to a relatedness (kinship) threshold, which is how a designed pedigree completes its
matings under assortment.
"""

from __future__ import annotations

from typing import Callable

import numpy as np

from ...core.spec import Spec
from . import _kernels as K

__all__ = ["Candidates", "MateChooser", "PairWeights", "sample_matching", "pair_term_scale"]

_EMPTY_IDS = np.full((1, 1), K._PAD, np.int64)
_EMPTY_U = np.zeros((1, 1))


class Candidates(Spec):
    """How matching scales: the candidate sets of the heat-bath sampler.

    Parameters
    ----------
    k : int
        Candidate mates per individual and year (default 32).
    grid : dict of str to float, optional
        Cell widths of a grid on matching variables; candidates come mostly from the same and
        neighboring cells. None (default): automatic, on the variables whose affinity localizes
        mates (a kernel of width ``ell``, or a correlation term's ``1 / sqrt(beta)``), with cells
        of ``cell_scale`` widths, when the pool spans at least three cells. ``{}``: uniform
        candidates.
    cell_scale : float
        Cell width in units of the variable's width for the automatic grid (default 3: a pair
        one cell apart has kernel weight at most ``exp(-4.5)``).
    uniform_share : float
        Share of candidates drawn uniformly over the whole pool (default 0.1), which keeps the
        estimate unbiased for mates outside the neighboring cells.
    exact_below : int
        Pools with at most this many individuals of each sex use the exact sampler (default 1000).
    max_grid_dims : int
        At most this many variables in the automatic grid (default 3).
    """

    k: int = 32
    grid: dict[str, float] | None = None
    cell_scale: float = 3.0
    uniform_share: float = 0.1
    exact_below: int = 1000
    max_grid_dims: int = 3

    def validate(self):
        if self.k < 1:
            raise ValueError("k must be >= 1")
        if not 0.0 <= self.uniform_share <= 1.0:
            raise ValueError("uniform_share must lie in [0, 1]")
        if self.cell_scale <= 0:
            raise ValueError("cell_scale must be > 0")
        if self.grid is not None and any(w <= 0 for w in self.grid.values()):
            raise ValueError("grid cell widths must be > 0")


def _cells(vf, vm, widths):
    """Integer cells of both sexes' values on a grid with the given widths."""
    if vf.shape[1] == 0:
        return (np.zeros((vf.shape[0], 0), np.int64), np.zeros((vm.shape[0], 0), np.int64),
                np.zeros(0, np.int64))
    allv = np.concatenate([vf, vm])
    lo = allv.min(axis=0)
    cf = np.floor((vf - lo) / widths).astype(np.int64)
    cm = np.floor((vm - lo) / widths).astype(np.int64)
    ncell = np.maximum(np.maximum(cf.max(axis=0, initial=0), cm.max(axis=0, initial=0)) + 1, 1)
    return cf, cm, ncell.astype(np.int64)


def grid_columns(Zf, Zm, names, widths, cand: Candidates):
    """Columns of Z and cell widths of the candidate grid for one pool."""
    if cand.grid is not None:
        cols, cw = [], []
        for name, w in cand.grid.items():
            if name not in names:
                raise ValueError(f"candidate grid variable {name!r} is not a matching variable")
            cols.append(names.index(name))
            cw.append(float(w))
        return np.array(cols, np.int64), np.array(cw)
    scored = []
    allz = np.concatenate([Zf, Zm]) if Zf.size or Zm.size else Zf
    seen = set()
    for c, (name, w) in enumerate(zip(names, widths)):
        if not np.isfinite(w) or name in seen or allz.shape[0] == 0:
            continue
        seen.add(name)
        cell = cand.cell_scale * w
        span = float(allz[:, c].max() - allz[:, c].min())
        if span / cell >= 3.0:
            scored.append((span / cell, c, cell))
    scored.sort(reverse=True)
    scored = scored[: cand.max_grid_dims]
    return (np.array([s[1] for s in scored], np.int64), np.array([s[2] for s in scored]))


def pair_term_scale(Zf, BZm, qf, qm, rng, *, cand_f=None, lq_f=None, n_pairs: int = 20000):
    """Mean of ``exp(z_i'B z_j - quad_i - quad_j)`` over the female-male pairs of a pool.

    From the females' candidates when given (importance weighted), else exactly over all pairs
    when there are at most ``4 n_pairs`` of them, else over ``n_pairs`` random pairs.
    """
    nf, nm = Zf.shape[0], BZm.shape[0]
    if nf == 0 or nm == 0 or Zf.shape[1] == 0:
        return 1.0
    if cand_f is not None:
        return float(K._scale_cand(Zf, BZm, qf, qm, cand_f, lq_f, nm))
    if nf * nm <= 4 * n_pairs:
        a = np.repeat(np.arange(nf, dtype=np.int64), nm)
        b = np.tile(np.arange(nm, dtype=np.int64), nf)
    else:
        a = rng.integers(0, nf, n_pairs)
        b = rng.integers(0, nm, n_pairs)
    return float(K._scale_pairs(Zf, BZm, qf, qm, a, b))


def sample_matching(af, am, Zf=None, Zm=None, B=None, qf=None, qm=None, *, rng,
                    names=(), widths=None, candidates: Candidates | None = None,
                    scale: bool = True, n_norm: float | None = None, sweeps: int = 3,
                    ancestors=None, rows_f=None, rows_m=None, lam_f=None, lam_m=None,
                    max_relatedness: float = np.inf) -> tuple[np.ndarray, dict]:
    """Draw one matching of ``nf`` females and ``nm`` males from the pair-weight law.

    Parameters
    ----------
    af, am : (nf,), (nm,) float
        Mating propensities ``eta`` (the individual terms that do not involve the matching
        variables).
    Zf, Zm : (nf, D), (nm, D) float, optional
        Matching variables; ``B`` the (D, D) affinity matrix; ``qf``, ``qm`` the individual
        quadratic terms ``z' G z / 2``.
    scale : bool
        Scale the matching-variable part to average one over the pool's female-male pairs.
    candidates : Candidates, optional
        Default ``Candidates()``.
    ancestors : AncestorTable, optional
        With ``rows_f``/``rows_m`` (each individual's row of it) and the per-individual penalties
        ``lam_f``/``lam_m``: the relatedness penalty ``-(lam_i + lam_j)/2 pi_ij``; pairs with
        ``pi_ij >= max_relatedness`` are forbidden.

    Returns
    -------
    mate_of_female : (nf,) int64
        Index of each female's male, -1 for unmated.
    info : dict
        ``sampler``, ``scale`` and, for candidates, ``k`` and ``grid`` (variables gridded).
    """
    cand = Candidates() if candidates is None else candidates
    af = np.ascontiguousarray(af, dtype=np.float64)
    am = np.ascontiguousarray(am, dtype=np.float64)
    nf, nm = af.size, am.size
    info: dict = {"nf": int(nf), "nm": int(nm)}
    if nf == 0 or nm == 0:
        info.update(sampler="none", scale=1.0)
        return -np.ones(nf, np.int64), info
    if Zf is None or B is None or np.asarray(Zf).shape[1] == 0:
        Zf = np.zeros((nf, 1))
        Zm = np.zeros((nm, 1))
        B = np.zeros((1, 1))
        qf = np.zeros(nf)
        qm = np.zeros(nm)
        names, widths = (), np.zeros(0)
        scale = False
    Zf = np.ascontiguousarray(Zf, dtype=np.float64)
    Zm = np.ascontiguousarray(Zm, dtype=np.float64)
    BZm = np.ascontiguousarray(Zm @ np.asarray(B, dtype=np.float64).T)
    qf = np.zeros(nf) if qf is None else np.ascontiguousarray(qf, dtype=np.float64)
    qm = np.zeros(nm) if qm is None else np.ascontiguousarray(qm, dtype=np.float64)
    if widths is None:
        widths = np.full(Zf.shape[1], np.inf)
    n_norm = 0.5 * (nf + nm) if n_norm is None else float(n_norm)
    use_rel = ancestors is not None
    if use_rel:
        ids, u = ancestors.ids, ancestors.u
        rows_f = np.ascontiguousarray(rows_f, dtype=np.int64)
        rows_m = np.ascontiguousarray(rows_m, dtype=np.int64)
        lam_f = np.ascontiguousarray(np.broadcast_to(0.0 if lam_f is None else lam_f, (nf,)),
                                     dtype=np.float64)
        lam_m = np.ascontiguousarray(np.broadcast_to(0.0 if lam_m is None else lam_m, (nm,)),
                                     dtype=np.float64)
    else:
        ids, u = _EMPTY_IDS, _EMPTY_U
        rows_f = np.zeros(nf, np.int64)
        rows_m = np.zeros(nm, np.int64)
        lam_f, lam_m = np.zeros(nf), np.zeros(nm)
    thr = float(max_relatedness)
    seed = int(rng.integers(2 ** 31 - 1))
    exact = max(nf, nm) <= cand.exact_below
    if exact:
        c = pair_term_scale(Zf, BZm, qf, qm, rng) if scale else 1.0
        sh = 0.5 * np.log(c)
        mf = K._hb_exact(af - qf - sh, am - qm - sh, Zf, BZm, use_rel, rows_f, rows_m, ids, u,
                         lam_f, lam_m, thr, n_norm, int(sweeps), seed)
        info.update(sampler="exact", scale=float(c))
        return mf, info
    cols, cw = grid_columns(Zf, Zm, list(names), widths, cand)
    cf, cm, ncell = _cells(Zf[:, cols], Zm[:, cols], cw)
    eps = cand.uniform_share if cols.size else 1.0
    cand_f, lq_f, pool_f = K._grid_candidates(cf, cm, ncell, cand.k, eps, seed)
    cand_m, lq_m, pool_m = K._grid_candidates(cm, cf, ncell, cand.k, eps, seed + 1)
    c = pair_term_scale(Zf, BZm, qf, qm, rng, cand_f=cand_f, lq_f=lq_f) if scale else 1.0
    sh = 0.5 * np.log(c) if c > 0 else 0.0
    a_f, a_m = af - qf - sh, am - qm - sh
    # the candidate graph: an edge wherever either side proposed the other, weighted by
    # w / (n pi) with pi the probability that the edge is in the graph
    kf = np.repeat(np.arange(nf, dtype=np.int64), cand.k) * nm + cand_f.ravel()
    km = cand_m.ravel() * nm + np.repeat(np.arange(nm, dtype=np.int64), cand.k)
    keys = np.concatenate([kf[cand_f.ravel() >= 0], km[cand_m.ravel() >= 0]])
    keys.sort()                     # np.unique is far slower here (hash-based on numpy 2)
    keys = keys[np.r_[True, keys[1:] != keys[:-1]]] if keys.size else keys
    ei, ej = keys // nm, keys % nm
    w = K._edge_weights(ei, ej, a_f, a_m, Zf, BZm, use_rel, rows_f, rows_m, ids, u, lam_f, lam_m,
                        thr, n_norm, cf, cm, pool_f, pool_m, float(eps), int(cand.k))
    ptr_f = np.searchsorted(ei, np.arange(nf + 1))
    o = np.argsort(ej)
    ptr_m = np.searchsorted(ej[o], np.arange(nm + 1))
    mf = K._hb_graph(ptr_f, ej, w, ptr_m, np.ascontiguousarray(ei[o]), np.ascontiguousarray(w[o]),
                     int(sweeps), seed + 2)
    info.update(sampler="candidates", scale=float(c), k=int(cand.k),
                grid=[list(names)[int(i)] for i in cols] if len(names) else [])
    return mf, info


class PairWeights:
    """Log pair weights (eq:pair-weight) between given females and males.

    Parameters
    ----------
    zf, zm : (nf, D), (nm, D) float
        Matching variables.
    B, gamma_f, gamma_m : (D, D)
        Affinity and individual weight matrices (``gamma_*`` default to zero).
    eta_f, eta_m : float or arrays
        Mating propensities.
    n_norm : float, optional
        The ``n`` that divides every weight (default: the mean of the two numbers).
    relatedness : callable, optional
        ``relatedness(i, j) -> pi`` for arrays of female and male positions (expected
        relatedness, twice the kinship).
    penalty : float or (nf,), (nm,) pair
        Relatedness penalty ``lambda`` (``lambda_ij`` is the mean of the two mates' values).
    max_relatedness : float
        Pairs with ``pi >= max_relatedness`` have weight zero.
    scale : float
        Constant subtracted from every log weight (the log of the pair term's mean; see
        `pair_term_scale`). Default 0.
    """

    def __init__(self, zf, zm, B=None, gamma_f=None, gamma_m=None, eta_f=0.0, eta_m=0.0, *,
                 n_norm: float | None = None, relatedness: Callable | None = None,
                 penalty=0.0, max_relatedness: float = np.inf, scale: float = 0.0) -> None:
        self.zf = np.atleast_2d(np.asarray(zf, dtype=np.float64))
        self.zm = np.atleast_2d(np.asarray(zm, dtype=np.float64))
        if self.zf.shape[0] == 1 and np.ndim(zf) == 1:
            self.zf = np.asarray(zf, dtype=np.float64)[:, None]
        if self.zm.shape[0] == 1 and np.ndim(zm) == 1:
            self.zm = np.asarray(zm, dtype=np.float64)[:, None]
        nf, nm = self.zf.shape[0], self.zm.shape[0]
        D = self.zf.shape[1]
        self.B = np.zeros((D, D)) if B is None else np.atleast_2d(np.asarray(B, float))
        gf = np.zeros((D, D)) if gamma_f is None else np.atleast_2d(np.asarray(gamma_f, float))
        gm = np.zeros((D, D)) if gamma_m is None else np.atleast_2d(np.asarray(gamma_m, float))
        self.af = np.broadcast_to(np.asarray(eta_f, float), (nf,)) - 0.5 * np.einsum(
            "na,ab,nb->n", self.zf, gf, self.zf)
        self.am = np.broadcast_to(np.asarray(eta_m, float), (nm,)) - 0.5 * np.einsum(
            "na,ab,nb->n", self.zm, gm, self.zm)
        self.n_norm = 0.5 * (nf + nm) if n_norm is None else float(n_norm)
        self.relatedness = relatedness
        pen = penalty if isinstance(penalty, tuple) else (penalty, penalty)
        self.lam_f = np.broadcast_to(np.asarray(pen[0], float), (nf,))
        self.lam_m = np.broadcast_to(np.asarray(pen[1], float), (nm,))
        self.max_relatedness = float(max_relatedness)
        self.scale = float(scale)

    @property
    def nf(self) -> int:
        return int(self.zf.shape[0])

    @property
    def nm(self) -> int:
        return int(self.zm.shape[0])

    def log_weight(self, i, j) -> np.ndarray:
        """Log weights of the pairs (female ``i[k]``, male ``j[k]``), -inf where forbidden."""
        i, j = np.broadcast_arrays(np.asarray(i, np.int64), np.asarray(j, np.int64))
        lw = (self.af[i] + self.am[j] + np.einsum("ka,ab,kb->k", self.zf[i], self.B, self.zm[j])
              - self.scale)
        if self.relatedness is not None and i.size:
            pi = np.asarray(self.relatedness(i, j), dtype=np.float64)
            lw = lw - 0.5 * (self.lam_f[i] + self.lam_m[j]) * pi
            lw = np.where(pi >= self.max_relatedness, -np.inf, lw)
        return lw

    def conditional(self, focal: int, sex: int, free) -> tuple[np.ndarray, float]:
        """eq:conditional-mate for one individual: the probability of each free mate in
        ``free`` (positions in the other sex) and of staying unmated."""
        free = np.asarray(free, dtype=np.int64)
        if sex == 0:
            lw = self.log_weight(np.full(free.size, focal), free)
        else:
            lw = self.log_weight(free, np.full(free.size, focal))
        w = np.exp(lw) / self.n_norm
        tot = 1.0 + w.sum()
        return w / tot, 1.0 / tot


class MateChooser:
    """Choose mates one individual at a time, without replacement (eq:conditional-mate).

    ``choose(focal, sex)`` draws a mate for female (``sex=0``) or male ``focal`` among the
    members of the other sex not yet taken, in proportion to the pair weights against weight one
    for no mate; with ``require=True`` it draws among the mates only (conditional on mating), and
    returns -1 only when no admissible mate is left. The chosen pair is taken: both leave the
    pool. Pairs at or above ``PairWeights.max_relatedness`` are never drawn.
    """

    def __init__(self, weights: PairWeights) -> None:
        self.w = weights
        self.free_f = np.ones(weights.nf, bool)
        self.free_m = np.ones(weights.nm, bool)

    def take(self, female: int, male: int) -> None:
        """Mark a pair formed outside the chooser (a designed pair)."""
        self.free_f[female] = False
        self.free_m[male] = False

    def choose(self, focal: int, sex: int, rng: np.random.Generator, *,
               require: bool = False) -> int:
        own = self.free_f if sex == 0 else self.free_m
        if not own[focal]:
            raise ValueError(f"individual {focal} of sex {sex} is already mated")
        pool = np.flatnonzero(self.free_m if sex == 0 else self.free_f)
        if pool.size == 0:
            return -1
        p, p0 = self.w.conditional(focal, sex, pool)
        if require:
            s = p.sum()
            if s <= 0:
                return -1
            k = int(rng.choice(pool.size, p=p / s))
        else:
            r = rng.random()
            if r < p0:
                return -1
            cum = np.cumsum(p)
            k = int(np.searchsorted(cum, r - p0, side="right"))
            if k >= pool.size:
                return -1
        mate = int(pool[k])
        if sex == 0:
            self.take(focal, mate)
        else:
            self.take(mate, focal)
        return mate
