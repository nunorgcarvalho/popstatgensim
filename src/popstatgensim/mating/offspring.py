"""How many offspring each mate pair has, with the total fixed (alpha decision D-0005).

Population size is deterministic: a mating deme produces exactly its quota of offspring. Three
models share that constraint:

- :meth:`Offspring.equal` (the alpha's default ``'constant'``): every pair gets its expected count
  ``N * P_u`` rounded down, and the remainder goes one each to pairs drawn without replacement in
  proportion to the fractional parts. Under monogamy with an even deme size and no fertility
  differences, every pair has exactly two offspring.
- :meth:`Offspring.poisson`: ``Multinomial(N, P)``, i.e. Poisson counts conditioned on the total.
- :meth:`Offspring.pmf`: counts drawn independently from a per-pair distribution ``f``, then
  repaired to the exact total (shortfall added to pairs drawn with replacement in proportion to
  ``P``; excess removed from pairs with offspring, uniformly). The distortion the repair causes is
  reported.

``P_u`` is uniform over pairs unless ``fertility=("trait", coef)`` is given; then
``P_u`` is proportional to ``exp(coef * zbar_u)``, where ``zbar_u`` is the mean of the two
parents' values of the trait standardized over all adults of the generation. Fertility acts on the
**expected** count of every model before the draw: for ``equal`` and ``poisson`` through ``P``,
and for ``pmf`` by exponentially tilting ``f`` pair by pair to mean ``m * w_u / mean(w)`` (tilting
keeps the shape of ``f``, and turns a Poisson into a Poisson). The alpha's selection weights acted
only through the repair step of the ``pmf`` model.
"""

from __future__ import annotations

from typing import Sequence

import numpy as np
from numpy.typing import NDArray

from ..core.spec import Spec

__all__ = [
    "Offspring", "EqualOffspring", "PoissonOffspring", "PmfOffspring",
    "offspring_pmf", "tilt_pmf", "pmf_mean", "pmf_dispersion", "predict_halfsib_fullsib_ratio",
]


# --- pmf helpers (ported from the alpha) -------------------------------------------------------

def pmf_mean(f) -> float:
    """Mean of an offspring pmf ``f[k]`` = P(k offspring)."""
    f = np.asarray(f, dtype=float)
    return float(np.sum(np.arange(f.size) * f))


def pmf_dispersion(f) -> float:
    """``D = (E[n^2] - m) / m^2``, the dispersion that enters the sibship design formula.

    ``D = 1`` for Poisson counts and ``1 - 1/m`` for deterministic counts.
    """
    f = np.asarray(f, dtype=float)
    k = np.arange(f.size, dtype=float)
    m = float(np.sum(k * f))
    return (float(np.sum(k * k * f)) - m) / m ** 2


def _tilt_rows(f: np.ndarray, targets: np.ndarray, tol: float = 1e-13) -> np.ndarray:
    """Exponential tilts ``f_k exp(theta k)``, one row per target mean, solved by Newton steps."""
    k = np.arange(f.size, dtype=float)
    logf = np.log(np.where(f > 0, f, 1.0))
    logf[f <= 0] = -np.inf
    theta = np.zeros(targets.size)
    rows = None
    for _ in range(200):
        lw = logf[None, :] + theta[:, None] * k[None, :]
        lw -= lw.max(axis=1, keepdims=True)
        rows = np.exp(lw)
        rows /= rows.sum(axis=1, keepdims=True)
        mean = rows @ k
        err = targets - mean
        if np.all(np.abs(err) < tol):
            break
        var = rows @ (k * k) - mean ** 2
        step = np.where(var > 0, err / np.maximum(var, 1e-300), 0.0)
        theta += np.clip(step, -1.0, 1.0)
    return rows


def tilt_pmf(f, m: float) -> np.ndarray:
    """Tilt ``f`` exponentially (``f_k exp(theta k)``, renormalized) so its mean is exactly ``m``.

    Preserves the family's shape (a tilted Poisson is a Poisson). ``m`` must lie strictly between
    the smallest and largest count with positive probability. This is the alpha's
    ``_retarget_mean``.
    """
    f = np.asarray(f, dtype=float)
    f = f / f.sum()
    support = np.flatnonzero(f > 0)
    if np.isclose(pmf_mean(f), m, rtol=1e-12, atol=1e-15):
        return f
    if not support[0] < m < support[-1]:
        raise ValueError(f"cannot tilt a pmf on {support[0]}..{support[-1]} to mean {m}")
    return _tilt_rows(f, np.array([float(m)]))[0]


def offspring_pmf(dist: str, m: float, n_max: int | None = None, **params) -> np.ndarray:
    """An offspring-per-pair pmf with mean exactly ``m``, from a named family.

    Parameters
    ----------
    dist : {"poisson", "deterministic", "negative_binomial", "zero_inflated_poisson"}
    m : float
        Mean offspring per pair; ``Partners.mean_offspring_per_pair`` (``2 / kappa``) keeps the
        population size constant.
    n_max : int, optional
        Truncation point; default ``max(8, ceil(6 m) + 4)``.
    **params
        ``overdispersion`` (> 1, default 2: variance ``m * overdispersion``) for the negative
        binomial; ``f_zero`` (default 0.2) for the zero-inflated Poisson.

    Returns
    -------
    (n_max + 1,) float64
        Truncated, renormalized and tilted to mean exactly ``m``.
    """
    from scipy import stats

    dist = str(dist).strip().lower()
    m = float(m)
    if m <= 0:
        raise ValueError(f"m must be positive, got {m}")
    if n_max is None:
        n_max = max(8, int(np.ceil(m * 6)) + 4)
    k = np.arange(n_max + 1, dtype=float)
    if dist == "deterministic":
        lo = int(np.floor(m))
        f = np.zeros(n_max + 1)
        if np.isclose(m, lo):
            f[lo] = 1.0
        else:
            f[lo], f[lo + 1] = 1.0 - (m - lo), m - lo
        return f
    if dist == "poisson":
        f = stats.poisson.pmf(k, m)
    elif dist == "negative_binomial":
        od = float(params.get("overdispersion", 2.0))
        if od <= 1.0:
            raise ValueError("overdispersion must exceed 1 for a negative binomial")
        f = stats.nbinom.pmf(k, m / (od - 1.0), 1.0 / od)
    elif dist == "zero_inflated_poisson":
        f0 = float(params.get("f_zero", 0.2))
        if not 0.0 <= f0 < 1.0:
            raise ValueError("f_zero must lie in [0, 1)")
        f = (1.0 - f0) * stats.poisson.pmf(k, m / (1.0 - f0))
        f[0] += f0
    else:
        raise ValueError("dist must be one of 'poisson', 'deterministic', 'negative_binomial', "
                         f"'zero_inflated_poisson'; got {dist!r}")
    f = np.asarray(f, dtype=float)
    return tilt_pmf(f / f.sum(), m)


def predict_halfsib_fullsib_ratio(q: Sequence[float], f) -> float:
    """Design formula for the ratio of half-sib to full-sib pairs (an approximation; verify it).

    ``ratio ~ 2 E[K(K-1)] / (kappa D)``, with ``K`` the number of mates, ``E[K(K-1)] =
    2 sum_k (k-1) q_k``, ``kappa = sum q`` and ``D`` the dispersion of ``f``. For ``q = [1, q2]``
    and Poisson offspring this is ``4 q2 / (1 + q2)``.
    """
    q = np.asarray(q, dtype=float).ravel()
    kappa = float(q.sum())
    k = np.arange(1, q.size + 1, dtype=float)
    e_kk = 2.0 * float(np.sum((k - 1.0) * q))
    D = pmf_dispersion(f)
    return float("nan") if np.isclose(kappa * D, 0.0) else float(2.0 * e_kk / (kappa * D))


# --- the specs ---------------------------------------------------------------------------------

class Offspring(Spec, abstract=True):
    """Offspring-count model per mate pair; see the module docstring.

    Parameters
    ----------
    fertility : (source, coef), optional
        ``source`` is ``"trait"`` or ``"trait.component"``; a pair's weight is
        ``exp(coef * mean of the parents' standardized source values)``. None: equal weights.
    """

    fertility: tuple[str, float] | None = None

    def validate(self):
        if self.fertility is not None:
            src, coef = self.fertility
            if not src or src.count(".") > 1:
                raise ValueError(f"fertility source {src!r} is not 'trait' or 'trait.component'")
            if not np.isfinite(coef):
                raise ValueError("fertility coefficient must be finite")

    # constructors
    @classmethod
    def equal(cls, fertility=None) -> "EqualOffspring":
        """Counts as equal as possible (floor of the expected count plus a remainder draw)."""
        return EqualOffspring(fertility=fertility)

    @classmethod
    def poisson(cls, fertility=None) -> "PoissonOffspring":
        """Multinomial allocation: Poisson counts conditioned on the exact total."""
        return PoissonOffspring(fertility=fertility)

    @classmethod
    def pmf(cls, f, retarget: bool = True, fertility=None) -> "PmfOffspring":
        """Counts drawn from the per-pair pmf ``f`` and repaired to the exact total."""
        return PmfOffspring(f=f, retarget=retarget, fertility=fertility)

    @classmethod
    def preset(cls, name: str, fertility=None) -> "PmfOffspring":
        """A fitted preset; see :mod:`popstatgensim.mating.presets` for the derivations.

        ``"uk_1970"``: the ONS 1969-cohort completed family size allocated across mate pairs
        under the ``Partners.preset("uk_1970")`` survival curve (mean ``2/kappa = 1.660``,
        ``f_0 = 0.209``, ``D = 1.051``).
        ``"ukb_parents"``: ONS completed family size of the mothers of UK Biobank participants
        (cohorts 1920-1945) allocated across pairs under ``Partners.preset("ukb_parents")``
        (mean 1.903, ``f_0 = 0.205``, ``D = 1.199``).
        """
        from .presets import OFFSPRING_PRESETS, _lookup
        return PmfOffspring(f=_lookup(OFFSPRING_PRESETS, name, "Offspring"), fertility=fertility)

    def allocate(self, n_offspring: int, weights: np.ndarray, rng: np.random.Generator
                 ) -> tuple[np.ndarray, dict]:
        """Offspring counts of ``U = len(weights)`` pairs summing to exactly ``n_offspring``.

        Parameters
        ----------
        n_offspring : int
            Total offspring to allocate (>= 0).
        weights : (U,) float
            Positive pair weights (all ones without fertility differences); normalized here.
        rng : numpy.random.Generator

        Returns
        -------
        counts : (U,) int32
        info : dict
            ``mode``, ``n_repaired``, ``tv_distortion`` and model-specific entries.
        """
        w = np.asarray(weights, dtype=float)
        U = w.size
        if n_offspring < 0:
            raise ValueError("n_offspring must be >= 0")
        if U == 0:
            if n_offspring:
                raise ValueError("cannot allocate offspring to zero pairs")
            return np.zeros(0, np.int32), {"mode": self.kind, "n_repaired": 0, "tv_distortion": 0.0}
        if np.any(w < 0) or not np.all(np.isfinite(w)) or w.sum() <= 0:
            raise ValueError("pair weights must be finite, non-negative and not all zero")
        return self._allocate(int(n_offspring), w / w.sum(), rng)

    def _allocate(self, N, P, rng):  # pragma: no cover - abstract
        raise NotImplementedError


class EqualOffspring(Offspring, kind="equal"):
    """Counts as equal as possible: ``floor(N P_u)`` plus a remainder draw (the alpha's ``constant``).

    The ``N - sum(floor)`` extra offspring go one each to distinct pairs, pair ``u`` being chosen
    with probability exactly equal to its fractional part (systematic sampling over a random
    order), so every pair's expected count is exactly ``N P_u``. The alpha drew the remainder with
    ``choice(replace=False, p=fractions)``, whose inclusion probabilities are not proportional to
    ``p``; with equal weights (the only case the alpha used) the two are the same.
    """

    def _allocate(self, N, P, rng):
        target = N * P
        counts = np.floor(target).astype(np.int64)
        rem = int(N - counts.sum())
        if rem > 0:
            frac = np.clip(target - counts, 0.0, 1.0)
            frac *= rem / frac.sum()  # absorb rounding so the fractions sum to rem exactly
            order = rng.permutation(P.size)
            cum = np.cumsum(frac[order])
            hits = np.searchsorted(cum, rng.random() + np.arange(rem), side="right")
            counts[order[np.minimum(hits, P.size - 1)]] += 1
        return counts.astype(np.int32), {"mode": "equal", "n_repaired": 0, "tv_distortion": 0.0}


class PoissonOffspring(Offspring, kind="poisson"):
    """``Multinomial(N, P)``: Poisson counts conditioned on the exact total."""

    def _allocate(self, N, P, rng):
        counts = rng.multinomial(N, P).astype(np.int32)
        return counts, {"mode": "poisson", "n_repaired": 0, "tv_distortion": 0.0}


class PmfOffspring(Offspring, kind="pmf"):
    """Counts drawn from ``f`` (``f[k]`` = P(k offspring)), then repaired to the exact total.

    Parameters
    ----------
    f : (K,) float64
        Offspring-per-pair pmf (non-negative, sums to 1, positive mean).
    retarget : bool
        True (default): before the draw, ``f`` is tilted to mean ``N / U`` (the mean the deme's
        quota forces), so the repair only absorbs sampling noise. In one large population this
        mean is ``2 / kappa``, which a well-built ``f`` already has, and the tilt is a no-op up to
        the realized pair count. False: draw from ``f`` as given (the alpha's behavior) and let
        the repair absorb any difference.
    """

    f: NDArray[np.float64]
    retarget: bool = True

    def validate(self):
        f = self.f
        if f.ndim != 1 or f.size < 2:
            raise ValueError("f must be a 1-d pmf over at least 0 and 1 offspring")
        if np.any(f < 0) or not np.all(np.isfinite(f)):
            raise ValueError("f must be finite and non-negative")
        if not np.isclose(f.sum(), 1.0, atol=1e-8):
            raise ValueError(f"f must sum to 1, got {f.sum():.10g}")
        if pmf_mean(f) <= 0:
            raise ValueError("f must have a positive mean")

    @property
    def mean(self) -> float:
        return pmf_mean(self.f)

    @property
    def dispersion(self) -> float:
        return pmf_dispersion(self.f)

    def _allocate(self, N, P, rng):
        f = np.asarray(self.f, dtype=float)
        f = f / f.sum()
        U = P.size
        support = np.flatnonzero(f > 0)
        lo, hi = float(support[0]), float(support[-1])
        base = N / U if self.retarget else pmf_mean(f)
        rel = P * U  # w_u / mean(w)
        targets = base * rel
        eps = 1e-6 * max(hi - lo, 1.0)
        clamped = (targets <= lo + eps) | (targets >= hi - eps)
        targets = np.clip(targets, lo + eps, hi - eps) if hi > lo else targets
        # tilt once per distinct target (one row without fertility differences)
        uniq, inv = np.unique(np.round(targets, 12), return_inverse=True)
        if hi > lo and not (uniq.size == 1 and np.isclose(uniq[0], pmf_mean(f), rtol=1e-12)):
            rows = _tilt_rows(f, uniq)
        else:
            rows = np.repeat(f[None, :], uniq.size, axis=0)
        cdf = np.cumsum(rows, axis=1)
        u = rng.random(U)
        counts = (u[:, None] >= cdf[inv, :-1]).sum(axis=1).astype(np.int64)
        expected = np.bincount(inv, minlength=uniq.size) @ rows / U  # mean target pmf

        diff = int(N - counts.sum())
        n_repaired = abs(diff)
        if diff > 0:
            np.add.at(counts, rng.choice(U, size=diff, replace=True, p=P), 1)
        elif diff < 0:
            need = -diff
            while need > 0:
                eligible = np.flatnonzero(counts > 0)
                take = min(need, eligible.size)
                counts[rng.choice(eligible, size=take, replace=False)] -= 1
                need -= take
        n_max = max(expected.size, int(counts.max()) + 1)
        realized = np.bincount(counts, minlength=n_max) / U
        target = np.zeros(n_max)
        target[: expected.size] = expected
        tv = 0.5 * float(np.abs(realized - target).sum())
        info = {"mode": "pmf", "n_repaired": n_repaired, "tv_distortion": tv,
                "mean_target": float(base), "mean_f": pmf_mean(f),
                # pairs whose target mean lay outside f's support and was clipped into it
                "n_clamped": int(clamped.sum()) if hi > lo else 0}
        return counts.astype(np.int32), info
