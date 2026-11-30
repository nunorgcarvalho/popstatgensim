"""Haseman-Elston regression: the one estimator implemented natively (no Falconer).

Model: ``y = C b + sum_k g_k + e`` with ``Cov(g_k) = var_k K_k`` and ``Cov(e) = var_e I``.
With ``P`` the projection off the covariates ``C`` (an intercept is always included) and
``r = P y``, every moment equation reads

    r' A_a r  =  sum_k var_k tr(P A_a P K_k)  +  var_e tr(P A_a P),

which holds in expectation exactly, for any symmetric "test" matrix ``A_a``. The estimator
solves the square system with one equation per GRM and one for the total variance (``A = I``):

* ``diagonal=False`` (default, classic Haseman-Elston cross-product regression): the GRM
  equations use only pairs of distinct individuals (``A_a`` = ``K_a`` with its diagonal set to
  zero), so the variance components are identified by covariances between individuals, and
  ``var_e`` by the total variance;
* ``diagonal=True``: ``A_a = K_a`` (the method-of-moments estimator that also uses the squares
  ``r_i^2``).

With one GRM, no covariates and ``diagonal=False`` this is the regression of ``r_i r_j`` on
``K_ij`` over pairs ``i < j`` with no intercept, as the alpha's ``run_HEreg``.

Standard errors (neither treats pairs as independent, as the alpha's OLS errors did):

* ``se="sandwich"`` (default): ``Cov(theta) = M^-1 Cov(q) M^-T`` with the moment matrix ``M``
  and the exact covariance of the quadratic forms ``q_a = r' A_a r`` of a Gaussian phenotype,
  ``Cov(q_a, q_b) = 2 tr(P A_a P V P A_b P V)``, at the fitted ``V = sum_k var_k K_k + var_e I``.
  It accounts for every covariance between pairs that share an individual, and is calibrated
  for (near-)Gaussian phenotypes, which polygenic simulated traits are. Cost: one n x n x n
  product per GRM, memory about (K + 3) n^2 doubles.
* ``se="jackknife"``: delete-one-block jackknife over **individuals** (each block removes its
  individuals and every pair they belong to; families can be kept in one block with
  ``groups=``), reusing the full-sample projection ``P``. It needs no distributional
  assumption and O(n^2) work, but like any jackknife of a degree-2 U-statistic it is
  conservative when the pair-level noise dominates, i.e. for weakly related samples
  (about 25-30% too large an SE for unrelated individuals with m ~ 2n sites).

``h2`` standard errors follow from ``Cov(theta)`` by the delta method (sandwich) or are
jackknifed directly.
"""

from __future__ import annotations

import time
from typing import Any, Mapping, Sequence

import numpy as np

from ._inputs import grm_inputs, is_grmset
from .result import EstimateResult, versions

__all__ = ["he"]


def _basis(C: np.ndarray) -> np.ndarray:
    """Orthonormal basis of the column space of C (rank-revealing SVD)."""
    U, s, _ = np.linalg.svd(C, full_matrices=False)
    keep = s > s[0] * max(C.shape) * np.finfo(float).eps
    return np.ascontiguousarray(U[:, keep])


def _blocks(n: int, n_blocks: int, groups: np.ndarray | None) -> np.ndarray:
    """(n,) block id per individual: contiguous in the given order, or whole groups."""
    if groups is None:
        B = max(2, min(int(n_blocks), n))
        return (np.arange(n) * B // n).astype(np.int64)
    groups = np.asarray(groups)
    if groups.shape != (n,):
        raise ValueError(f"groups must have one entry per individual ({n}), got shape {groups.shape}")
    _, code = np.unique(groups, return_inverse=True)
    n_groups = int(code.max()) + 1
    B = max(2, min(int(n_blocks), n_groups))
    if n_groups < 2:
        raise ValueError("groups must define at least two jackknife units")
    return (code * B // n_groups).astype(np.int64)


def _moments(mats: list[np.ndarray], r: np.ndarray, Q: np.ndarray, block: np.ndarray, n_blocks: int,
             diagonal: bool, chunk_rows: int):
    """Full-sample moments q (A,), M (A, A) and their per-block deletions.

    A = K + 1 equations (the GRMs, then the identity); unknowns ordered the same way. Individuals
    are already sorted by block. Returns q, M, Dq (B, A), DM (B, A, A), where Dq[b] and DM[b] are
    the contributions of every pair that involves an individual of block b.
    """
    n, K = len(r), len(mats)
    A = K + 1
    starts = np.flatnonzero(np.r_[True, block[1:] != block[:-1]])
    q = np.zeros(A)
    M = np.zeros((A, A))
    row_q = np.zeros((A, n))            # row sums of the pair-level terms
    row_M = np.zeros((A, A, n))
    own_q = np.zeros((A, n_blocks))     # sums over pairs inside one block
    own_M = np.zeros((A, A, n_blocks))
    QT = Q.T

    for a in range(A):
        if a < K:
            Ka = mats[a]
            dK = np.diag(Ka).copy()
            AQ = Ka @ Q
            if not diagonal:
                AQ -= dK[:, None] * Q
            QAQ = QT @ AQ
        for lo in range(0, n, chunk_rows):
            R = slice(lo, min(n, lo + chunk_rows))
            rows = np.arange(R.start, R.stop)
            if a < K:
                Ar = np.array(Ka[R], dtype=np.float64)
                if not diagonal:
                    Ar[rows - lo, rows] = 0.0
                # rows of P A P = A - Q (AQ)' - (AQ) Q' + Q (Q'AQ) Q'
                PAP = Ar - Q[R] @ AQ.T - AQ[R] @ QT + (Q[R] @ QAQ) @ QT
            else:
                Ar = None
                PAP = -(Q[R] @ QT)
                PAP[rows - lo, rows] += 1.0
            blk = block[R]
            # q: r_i A_ij r_j (A not projected: P r = r)
            Wq = (Ar if a < K else np.zeros_like(PAP)) * r[None, :]
            if a == K:
                Wq[rows - lo, rows] = r[R]
            Wq *= r[R, None]
            row_q[a, R] = Wq.sum(axis=1)
            own = np.add.reduceat(Wq, starts, axis=1)[np.arange(len(blk)), blk]
            own_q[a] += np.bincount(blk, weights=own, minlength=n_blocks)
            for k in range(A):
                if k < K:
                    W = PAP * mats[k][R]
                    row_M[a, k, R] = W.sum(axis=1)
                    own = np.add.reduceat(W, starts, axis=1)[np.arange(len(blk)), blk]
                else:                                    # model matrix I: diagonal only
                    own = PAP[rows - lo, rows]
                    row_M[a, k, R] = own
                own_M[a, k] += np.bincount(blk, weights=own, minlength=n_blocks)
        q[a] = row_q[a].sum()
        M[a] = row_M[a].sum(axis=1)

    def per_block(rowsum):
        return np.stack([rowsum[..., block == b].sum(axis=-1) for b in range(n_blocks)])

    Dq = 2.0 * per_block(row_q) - own_q.T
    DM = 2.0 * per_block(row_M) - np.moveaxis(own_M, -1, 0)
    return q, M, Dq, DM


def _sandwich(mats: list[np.ndarray], Q: np.ndarray, theta: np.ndarray, M: np.ndarray,
              diagonal: bool) -> np.ndarray:
    """Cov(theta) = M^-1 Cov(q) M^-T, Cov(q_a, q_b) = 2 tr(S_a S_b), S_a = P A_a P V."""
    K = len(mats)
    n = Q.shape[0]
    V = np.zeros((n, n))
    for k in range(K):
        V += theta[k] * mats[k]
    V[np.diag_indices(n)] += theta[K]
    PV = V - Q @ (Q.T @ V)
    del V
    S = []
    for a in range(K):
        T = mats[a] @ PV
        if not diagonal:
            T -= np.diag(mats[a])[:, None] * PV
        T -= Q @ (Q.T @ T)                    # P A P V = P A (P V)
        S.append(T)
    S.append(PV)                               # the identity equation: P I P V = P V
    A = K + 1
    Cq = np.empty((A, A))
    for a in range(A):
        for b in range(a, A):
            Cq[a, b] = Cq[b, a] = 2.0 * float(np.sum(S[a] * S[b].T))
    Minv = np.linalg.inv(M)
    return Minv @ Cq @ Minv.T


def he(
    y: np.ndarray,
    grms: Any,
    *,
    covariates: np.ndarray | None = None,
    names: Sequence[str] | None = None,
    diagonal: bool = False,
    se: str = "sandwich",
    n_blocks: int = 100,
    groups: np.ndarray | None = None,
    truth: Mapping[str, float] | None = None,
    chunk_rows: int | None = None,
    components: Sequence[str] | str | None = None,
    pcs: int = 0,
    depth: int = 3,
) -> EstimateResult:
    """Haseman-Elston regression of one phenotype on one or several GRMs.

    Also ``he(cohort, trait, components=("snp",), covariates=None, pcs=0, truth=None,
    depth=3, ...)``, building the relationship matrices from a `Cohort` exactly as `greml` does
    (``depth``: generations of ancestry the ``"pedigree"`` matrix traces).

    Parameters
    ----------
    y : (n,) array_like of float
        Phenotype, rows in the order of the GRMs; individuals with NaN are dropped.
    grms : GRM, (n, n) ndarray, or a list of them
        Labels as in :func:`greml` (``grm1``, ... for arrays). Indefinite matrices are allowed.
    covariates : (n, c) array_like, optional
        Fixed effects without an intercept (one is always added).
    names : sequence of str, optional
        Component names overriding the labels.
    diagonal : bool
        Use the squares ``r_i^2`` in the GRM equations too (see the module docstring); default
        False, the classic cross-product regression over distinct pairs.
    se : {"sandwich", "jackknife"}
        Standard errors (see the module docstring): the exact Gaussian sandwich (default) or a
        block jackknife over individuals.
    n_blocks : int
        Jackknife blocks (capped at the number of individuals or groups); ``se="jackknife"``.
    groups : (n,) array_like, optional
        Group labels (e.g. family) kept whole within one jackknife block; default contiguous
        blocks in the given order; ``se="jackknife"``.
    truth : dict, optional
        True values under the result's names.
    chunk_rows : int, optional
        Rows of the n x n matrices processed at a time (memory about 4 chunk_rows n doubles);
        default about 32 MB per temporary.

    Returns
    -------
    EstimateResult
        ``method="he"``; parameters ``var_<name>`` per GRM, ``var_e``, ``h2_<name>`` (share of
        the sum of all variance components) and ``h2`` (sum over the GRMs), each with a
        standard error. ``diagnostics``: ``n_used``, ``se`` (the method), ``diagonal``,
        ``n_covariates`` (including the intercept), ``condition`` (of the moment matrix),
        ``cov_theta`` (sandwich) or ``n_blocks`` and ``theta_jackknife_mean`` (jackknife).
    """
    t0 = time.time()
    from ._cohort import is_cohort

    if is_cohort(y):
        from ._cohort import on_cohort

        return on_cohort(he, y, grms, components, covariates=covariates, truth=truth, pcs=pcs,
                         depth=depth, diagonal=diagonal, se=se, n_blocks=n_blocks, groups=groups,
                         chunk_rows=chunk_rows)
    if components is not None or pcs or depth != 3:
        raise TypeError("components=, pcs= and depth= are used with he(cohort, trait, ...)")
    if se not in ("sandwich", "jackknife"):
        raise ValueError(f"se must be 'sandwich' or 'jackknife', got {se!r}")
    if is_grmset(grms):
        raise TypeError("he() takes GRM records or arrays, not a Falconer GRMSet")
    mats, labels, _ = grm_inputs(grms, names)
    y = np.asarray(y, dtype=np.float64)
    if y.ndim != 1:
        raise ValueError(f"he() fits one phenotype; y must be (n,), got shape {y.shape}")
    n_all = len(y)
    for k, Km in enumerate(mats):
        if Km.shape != (n_all, n_all):
            raise ValueError(f"GRM {labels[k]!r} is {Km.shape}, y has {n_all} individuals")
    C = np.ones((n_all, 1))
    if covariates is not None:
        X = np.asarray(covariates, dtype=np.float64)
        X = X[:, None] if X.ndim == 1 else X
        if X.shape[0] != n_all:
            raise ValueError(f"covariates must have one row per individual ({n_all})")
        C = np.column_stack([C, X])
    ok = np.isfinite(y) & np.all(np.isfinite(C), axis=1)
    messages = []
    if not ok.all():
        messages.append(f"{int((~ok).sum())} of {n_all} individuals dropped for missing values")
    if se == "jackknife":
        blk = _blocks(int(ok.sum()), n_blocks, None if groups is None else np.asarray(groups)[ok])
    else:
        blk = np.zeros(int(ok.sum()), dtype=np.int64)
    order = np.argsort(blk, kind="stable")
    keep = np.flatnonzero(ok)[order]
    blk = blk[order]
    B = int(blk.max()) + 1
    n = len(keep)
    if n < 10:
        raise ValueError("fewer than 10 individuals with a phenotype")
    sub = [np.asarray(Km)[np.ix_(keep, keep)] for Km in mats]
    Q = _basis(C[keep])
    yk = y[keep]
    r = yk - Q @ (Q.T @ yk)
    chunk = int(chunk_rows) if chunk_rows else max(1, (1 << 22) // n)

    q, M, Dq, DM = _moments(sub, r, Q, blk, B, bool(diagonal), chunk)
    K = len(sub)
    theta = np.linalg.solve(M, q)

    def derived(th):
        total = th.sum(axis=-1, keepdims=True)
        return np.concatenate([th, th[..., :K] / total, th[..., :K].sum(axis=-1, keepdims=True) / total],
                              axis=-1)

    est = derived(theta)
    diag = dict(n_used=n, se=se, diagonal=bool(diagonal), n_covariates=int(Q.shape[1]),
                components=list(labels), condition=float(np.linalg.cond(M)))
    if se == "jackknife":
        theta_jk = np.stack([np.linalg.solve(M - DM[b], q - Dq[b]) for b in range(B)])
        jk = derived(theta_jk)
        jk_mean = jk.mean(axis=0)
        ses = np.sqrt((B - 1) / B * np.sum((jk - jk_mean) ** 2, axis=0))
        diag.update(n_blocks=B, theta_jackknife_mean=jk_mean[: K + 1].tolist())
    else:
        cov = _sandwich(sub, Q, theta, M, bool(diagonal))
        total = theta.sum()
        J = np.zeros((2 * K + 2, K + 1))                 # d(derived) / d(theta)
        J[: K + 1] = np.eye(K + 1)
        for k in range(K):
            J[K + 1 + k] = -theta[k] / total**2
            J[K + 1 + k, k] += 1.0 / total
        J[2 * K + 1] = -theta[:K].sum() / total**2
        J[2 * K + 1, :K] += 1.0 / total
        ses = np.sqrt(np.maximum(np.diag(J @ cov @ J.T), 0.0))
        diag["cov_theta"] = cov.tolist()
    pnames = [f"var_{s}" for s in labels] + ["var_e"] + [f"h2_{s}" for s in labels] + ["h2"]
    params = {nm: (float(e), float(s)) for nm, e, s in zip(pnames, est, ses)}
    messages.append("HE regression (%s): " % ("with the diagonal" if diagonal else "distinct pairs")
                    + ", ".join(f"{nm} = {params[nm][0]:.4g} (se {params[nm][1]:.3g})" for nm in pnames))
    return EstimateResult(method="he", params=params, diagnostics=diag,
                          timing={"total": time.time() - t0}, messages=messages,
                          versions=versions(), truth=None if truth is None else dict(truth))
