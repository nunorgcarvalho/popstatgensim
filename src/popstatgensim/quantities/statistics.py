"""Statistics and their sampling uncertainty (integration design, section 3.4).

Every statistic takes a data matrix ``Z`` (rows = units, one column per argument) and returns
one value per output (``slope`` has one per coefficient, intercept first) with a standard error.
Moments are population moments (denominator ``n``), as everywhere in psgs.

Standard errors
---------------
``analytic``  independent units (individuals): ``mean`` ``sqrt(var/n)``; ``var``
              ``sqrt((m4 - var^2)/n)``; ``sd`` the delta method on ``var``; ``cov``
              ``sqrt((E[(x-mx)^2 (y-my)^2] - cov^2)/n)``; ``corr`` ``(1 - r^2)/sqrt(n)``
              (bivariate normal); ``sum`` ``sqrt(n var)``; ``fraction``
              ``sqrt(p (1 - p)/n)``; ``quantile`` half the distance between the order
              statistics one binomial SD either side; ``slope`` the HC3 sandwich
              (heteroscedasticity-consistent, leverage-adjusted; ``nan`` when one unit
              determines a coefficient).
``jackknife`` delete-one-group over the rows' groups (families for pair statistics, so that
              overlapping pairs do not understate the error), for every statistic but
              ``quantile``: ``(G-1)/G sum_g (theta_(g) - mean theta)^2``. The leave-one-out
              values come from group sums of centered moments, so the cost is one pass.
``rms``       ``sqrt(mean(z^2))``: the delta method on ``mean(z^2)`` (analytic) and the same
              moment form under the jackknife.
``max``/``min`` no standard error (``none``): an extreme is not a smooth statistic. They are
              what the identity claims of the design use (``max(abs(lhs - rhs))``), judged
              against floating-point tolerance, not a standard error.
``each``      is not computed here: it returns the expression's value per unit (section 3.4)
              and is served by `quantities.site` (``over=sites`` only).
``exact``     no sampling (``count``, and statistics of exact pedigree variables over an
              enumerated index set): ``se = 0``.
``none``      not available (``quantile`` under the jackknife).
"""

from __future__ import annotations

import math

import numpy as np

__all__ = ["STATISTICS", "MOMENT_STATISTICS", "ARITY", "compute", "compute_from_group_sums",
           "output_labels"]

#: name -> (min args, max args); None = unbounded.
ARITY = {"mean": (1, 1), "var": (1, 1), "sd": (1, 1), "rms": (1, 1), "max": (1, 1),
         "min": (1, 1), "cov": (2, 2), "corr": (2, 2), "sum": (1, 1), "count": (0, 1),
         "fraction": (1, 1), "quantile": (1, 1), "slope": (2, None), "each": (1, 1)}
STATISTICS = tuple(ARITY)


def output_labels(stat: str, args: list[str]) -> list[str] | None:
    """Labels of a statistic's outputs when it has several (slope), else None."""
    if stat == "slope":
        return ["intercept", *args[1:]]
    return None


def _n_out(stat: str, Z: np.ndarray) -> int:
    return Z.shape[1] if stat == "slope" else 1


def check_arity(stat: str, n: int) -> None:
    lo, hi = ARITY[stat]
    if n < lo or (hi is not None and n > hi):
        want = f"{lo}" if lo == hi else (f"{lo} or more" if hi is None else f"{lo} to {hi}")
        raise ValueError(f"{stat} takes {want} argument(s), got {n}")


# -- values from centered moments (vectorized over a leading axis) ---------------------------

def _from_moments(stat: str, n, m, C):
    """Statistic from row count ``n`` (...,), means ``m`` (..., k), covariances ``C``
    (..., k, k); returns (..., q)."""
    with np.errstate(divide="ignore", invalid="ignore"):
        if stat in ("mean", "fraction"):
            return m[..., :1]
        if stat == "var":
            return C[..., 0, :1]
        if stat == "sd":
            return np.sqrt(np.maximum(C[..., 0, :1], 0.0))      # roundoff below 0
        if stat == "rms":
            return np.sqrt(np.maximum(C[..., 0, :1] + m[..., :1] ** 2, 0.0))
        if stat == "cov":
            return C[..., 0, 1:2]
        if stat == "corr":
            return (C[..., 0, 1] / np.sqrt(C[..., 0, 0] * C[..., 1, 1]))[..., None]
        if stat == "sum":
            return (n * m[..., 0])[..., None]
        if stat == "count":
            return (n * m[..., 0])[..., None] if m.shape[-1] else np.asarray(n, float)[..., None]
        if stat == "slope":
            Cxx, Cxy = C[..., 1:, 1:], C[..., 1:, 0]
            # a regressor without variance (relative to its own scale), or regressors that are
            # collinear, have no least-squares solution: the coefficients are null, not noise
            d = np.diagonal(Cxx, axis1=-2, axis2=-1)
            flat = ~(d > 1e-12 * m[..., 1:] ** 2 + 1e-300)
            bad = flat.any(axis=-1) | ~np.isfinite(Cxy).all(axis=-1)
            dd = np.where(flat, 1.0, d)
            R = Cxx / np.sqrt(dd[..., :, None] * dd[..., None, :])
            if R.shape[-1] > 1:
                bad |= ~(np.linalg.cond(np.where(np.isfinite(R), R, 0.0)) < 1e10)
            eye = np.broadcast_to(np.eye(Cxx.shape[-1]), Cxx.shape)
            safe = np.where(bad[..., None, None], eye, Cxx)
            beta = np.linalg.solve(safe, np.where(bad[..., None], 0.0, Cxy)[..., None])[..., 0]
            beta = np.where(bad[..., None], np.nan, beta)
            icpt = m[..., 0] - np.einsum("...k,...k->...", beta, m[..., 1:])
            return np.concatenate([icpt[..., None], beta], axis=-1)
    raise ValueError(f"no moment form for {stat}")


def _value(stat: str, Z: np.ndarray, p: float) -> np.ndarray:
    """Direct (two-pass) value of the statistic."""
    n = Z.shape[0]
    if stat == "count":
        return np.array([float(n if Z.shape[1] == 0 else Z[:, 0].sum())])
    if n == 0:
        return np.full(_n_out(stat, Z), np.nan)
    if stat == "quantile":
        return np.array([float(np.quantile(Z[:, 0], p))])
    if stat == "sum":
        return np.array([float(Z[:, 0].sum())])
    if stat in ("max", "min"):
        return np.array([float(Z[:, 0].max() if stat == "max" else Z[:, 0].min())])
    if stat == "rms":
        return np.array([math.sqrt(float(Z[:, 0] @ Z[:, 0]) / n)])
    mu = Z.mean(axis=0)
    if stat in ("mean", "fraction"):
        return mu[:1].astype(float)
    Zc = Z - mu
    if stat in ("var", "sd"):
        v = float(Zc[:, 0] @ Zc[:, 0]) / n
        return np.array([v if stat == "var" else math.sqrt(v)])
    if stat == "cov":
        return np.array([float(Zc[:, 0] @ Zc[:, 1]) / n])
    if stat == "corr":
        if n < 2:
            return np.array([np.nan])
        xc, yc = Zc[:, 0], Zc[:, 1]
        den = math.sqrt(float(xc @ xc) * float(yc @ yc))
        return np.array([float(xc @ yc) / den if den > 0 else np.nan])
    if stat == "slope":
        C = Zc.T @ Zc / n
        return _from_moments("slope", np.float64(n), mu, C)
    raise ValueError(stat)


def _analytic(stat: str, Z: np.ndarray, value: np.ndarray, p: float) -> np.ndarray:
    n = Z.shape[0]
    if n < 2:
        return np.full(value.shape, np.nan)
    with np.errstate(divide="ignore", invalid="ignore"):
        if stat == "quantile":
            x = np.sort(Z[:, 0])
            half = math.sqrt(n * p * (1 - p))
            lo = int(np.clip(math.floor(n * p - half), 0, n - 1))
            hi = int(np.clip(math.ceil(n * p + half), 0, n - 1))
            return np.array([(x[hi] - x[lo]) / 2.0])
        mu = Z.mean(axis=0)
        Zc = Z - mu
        if stat == "mean":
            return np.array([math.sqrt(float(Zc[:, 0] @ Zc[:, 0]) / n / n)])
        if stat == "fraction":
            f = value[0]
            return np.array([math.sqrt(max(f * (1 - f), 0.0) / n)])
        if stat == "sum":
            return np.array([math.sqrt(n * float(Zc[:, 0] @ Zc[:, 0]) / n)])
        if stat == "rms":
            sq = Z[:, 0] ** 2
            r = value[0]
            if r <= 0:
                return np.array([np.nan])
            return np.array([math.sqrt(float(np.var(sq)) / n) / (2.0 * r)])
        if stat in ("var", "sd"):
            v = float(Zc[:, 0] @ Zc[:, 0]) / n
            m4 = float(np.mean(Zc[:, 0] ** 4))
            se = math.sqrt(max(m4 - v * v, 0.0) / n)
            return np.array([se if stat == "var" else (se / (2 * math.sqrt(v)) if v > 0 else np.nan)])
        if stat == "cov":
            c = value[0]
            return np.array([math.sqrt(max(float(np.mean((Zc[:, 0] * Zc[:, 1]) ** 2)) - c * c, 0.0) / n)])
        if stat == "corr":
            r = value[0]
            return np.array([(1 - r * r) / math.sqrt(n)])
        if stat == "slope":
            X = np.column_stack([np.ones(n), Z[:, 1:]])
            k = X.shape[1]
            if n <= k:
                return np.full(value.shape, np.nan)
            resid = Z[:, 0] - X @ value
            try:
                XtXi = np.linalg.inv(X.T @ X)
            except np.linalg.LinAlgError:
                return np.full(value.shape, np.nan)
            # HC3 sandwich: each unit's squared residual inflated by its leverage, so that a
            # coefficient carried by a few units is not judged on the residual variance of the
            # many others (a regressor that is zero for most units, as f_hat is)
            h = np.einsum("ij,jk,ik->i", X, XtXi, X)
            if np.any(h > 1.0 - 1e-10):
                return np.full(value.shape, np.nan)          # a unit determines a coefficient
            Xw = X * (resid / (1.0 - h))[:, None]
            cov = XtXi @ (Xw.T @ Xw) @ XtXi
            return np.sqrt(np.clip(np.diag(cov), 0.0, None))
    raise ValueError(stat)


def _group_sums(x: np.ndarray, g: np.ndarray, G: int) -> np.ndarray:
    return np.bincount(g, weights=x, minlength=G)


def _jackknife(stat: str, Z: np.ndarray, groups: np.ndarray,
               group_codes: tuple[np.ndarray, int, np.ndarray] | None = None
               ) -> tuple[np.ndarray, int]:
    """Delete-one-group jackknife SE from group sums of centered moments."""
    n, k = Z.shape
    if group_codes is not None:
        g, G, n_g = group_codes
    else:
        _, g = np.unique(groups, return_inverse=True)
        g = g.reshape(-1)
        G = int(g.max()) + 1 if n else 0
        n_g = np.bincount(g, minlength=G).astype(np.float64) if G >= 2 else None
    if G < 2:
        return np.full(_n_out(stat, Z), np.nan), G
    mu = Z.mean(axis=0) if k else np.zeros(0)
    Zc = Z - mu
    s_g = np.stack([_group_sums(Zc[:, a], g, G) for a in range(k)], axis=-1) if k else np.zeros((G, 0))
    S_g = np.zeros((G, k, k))
    for a in range(k):
        for b in range(a, k):
            S_g[:, a, b] = S_g[:, b, a] = _group_sums(Zc[:, a] * Zc[:, b], g, G)
    return _jackknife_from_sums(stat, n_g, s_g, S_g, mu)


def _jackknife_from_sums(stat: str, n_g, s_g, S_g, shift) -> tuple[np.ndarray, int]:
    """Delete-one-group jackknife SE from per-group sums of the columns' deviations from
    ``shift``: counts ``n_g`` (G,), sums ``s_g`` (G, k) and cross-product sums ``S_g``
    (G, k, k). Returns ``(se, G)``."""
    # an empty group (a `where` filter or shared group codes can empty one) is no replicate:
    # deleting it would repeat the full-sample value (audit batch 5, #15)
    nonempty = np.asarray(n_g) > 0
    if not nonempty.all():
        n_g, s_g, S_g = np.asarray(n_g)[nonempty], s_g[nonempty], S_g[nonempty]
    G, k = s_g.shape
    q = k if stat == "slope" else 1
    if G < 2:
        return np.full(q, np.nan), G
    n = n_g.sum()
    n_l = n - n_g
    keep = n_l > 0
    s_l = s_g.sum(axis=0) - s_g
    S_l = S_g.sum(axis=0) - S_g
    with np.errstate(divide="ignore", invalid="ignore"):
        d = s_l / n_l[:, None]
        m_l = shift + d
        C_l = S_l / n_l[:, None, None] - d[:, :, None] * d[:, None, :]
    theta = _from_moments(stat, n_l, m_l, C_l)[keep]
    Gk = theta.shape[0]
    if Gk < 2:
        return np.full(q, np.nan), G
    dev = theta - theta.mean(axis=0)
    return np.sqrt((Gk - 1) / Gk * (dev * dev).sum(axis=0)), G


#: Statistics `compute_from_group_sums` serves (those with a form in centered moments).
MOMENT_STATISTICS = ("mean", "var", "sd", "rms", "cov", "corr", "sum", "count", "fraction", "slope")


def compute_from_group_sums(stat: str, n_g, s_g, S_g, shift, *, se_method: str = "jackknife"
                            ) -> tuple[np.ndarray, np.ndarray, str, int | None]:
    """``(values, ses, se_method, n_groups)`` of ``stat`` from per-group moment sums (see
    `_jackknife_from_sums`), as when the rows were streamed and never held at once. The SE is the
    delete-one-group jackknife (``jackknife``) or absent (``none``)."""
    if stat not in MOMENT_STATISTICS:
        raise ValueError(f"{stat} has no form in moments; pooled statistics are "
                         f"{list(MOMENT_STATISTICS)}")
    n_g, s_g, S_g = (np.asarray(x, dtype=np.float64) for x in (n_g, s_g, S_g))
    shift = np.asarray(shift, dtype=np.float64)
    k = s_g.shape[1]
    n = float(n_g.sum())
    if n == 0:
        q = k if stat == "slope" else 1
        return np.full(q, np.nan), np.full(q, np.nan), se_method, None
    d = s_g.sum(axis=0) / n
    C = S_g.sum(axis=0) / n - np.outer(d, d)
    value = _from_moments(stat, np.float64(n), shift + d, C)
    value = np.asarray(value, dtype=np.float64).reshape(-1)
    if se_method == "none":
        return value, np.full(value.shape, np.nan), "none", None
    if se_method != "jackknife":
        raise ValueError(f"a pooled statistic has se jackknife or none, got {se_method!r}")
    se, G = _jackknife_from_sums(stat, n_g, s_g, S_g, shift)
    return value, se, "jackknife", G


def compute(stat: str, Z: np.ndarray, *, se_method: str, groups: np.ndarray | None = None,
            p: float = 0.5,
            group_codes: tuple[np.ndarray, int, np.ndarray] | None = None
            ) -> tuple[np.ndarray, np.ndarray, str, int | None]:
    """``(values, ses, se_method, n_groups)`` of statistic ``stat`` over the rows of ``Z``.

    ``se_method`` is the requested method (``analytic``, ``jackknife``, ``exact``, ``none``);
    the returned one can differ (``count`` is always exact, ``quantile`` has no jackknife).
    """
    Z = np.asarray(Z, dtype=np.float64)
    if Z.ndim == 1:
        Z = Z[:, None]
    if stat in ("fraction", "count") and Z.shape[1]:
        Z = (Z != 0).astype(np.float64)
    if stat == "quantile" and not 0.0 <= p <= 1.0:
        raise ValueError(f"quantile p must lie in [0, 1], got {p}")
    if stat == "each":
        raise ValueError("each returns a value per unit; it is served by over=sites, not computed "
                         "as a statistic")
    value = _value(stat, Z, p)
    if stat == "count":
        se_method = "exact"
    if se_method == "exact":
        return value, np.zeros(value.shape), "exact", None
    if se_method == "none":
        return value, np.full(value.shape, np.nan), "none", None
    if se_method == "jackknife":
        if stat in ("quantile", "max", "min"):
            return value, np.full(value.shape, np.nan), "none", None
        if groups is None and group_codes is None:
            raise ValueError("the jackknife needs groups")
        se, G = _jackknife(stat, Z, np.asarray(groups) if groups is not None else None,
                           group_codes=group_codes)
        return value, se, "jackknife", G
    if se_method == "analytic":
        if stat in ("max", "min"):
            return value, np.full(value.shape, np.nan), "none", None
        return value, _analytic(stat, Z, value, p), "analytic", None
    raise ValueError(f"se is one of analytic, jackknife, exact, none; got {se_method!r}")
