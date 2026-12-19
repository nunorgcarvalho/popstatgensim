"""How many partners each individual has: the survival array ``q`` (alpha decision D-0005).

``q[k]`` is the fraction of individuals with **at least** ``k + 1`` mates::

    q[0] = 1            everyone mates at least once, whether or not they reproduce
    q non-increasing
    kappa = sum(q)      mean number of mates per individual
    U ~ kappa * N / 2   number of mate pairs

``q[k]`` is exactly the fraction participating in matching round ``k`` (0-based). A pmf ``p`` of
the number of mates (``p[j]`` = fraction with exactly ``j`` mates, ``p[0] = 0``) converts as
``q[k] = sum_{j > k} p[j]``. Childlessness is not expressed here but through the offspring model's
mass at zero.
"""

from __future__ import annotations

from typing import Sequence

import numpy as np

from ..core.spec import Spec

__all__ = ["Partners", "survival_from_pmf"]


def survival_from_pmf(pmf: Sequence[float]) -> np.ndarray:
    """Convert a mate-count pmf into the survival array ``q``.

    Parameters
    ----------
    pmf : (K,) float
        ``pmf[j]`` is the fraction of individuals with exactly ``j`` mates; ``pmf[0]`` must be 0
        (``q[0] = 1``: everyone mates at least once).

    Returns
    -------
    (K - 1,) float64
        ``q[k] = sum_{j >= k + 1} pmf[j]``.
    """
    pmf = np.asarray(pmf, dtype=float)
    if pmf.ndim != 1 or pmf.size == 0:
        raise ValueError("pmf must be a non-empty 1-d array")
    if np.any(pmf < 0):
        raise ValueError("pmf must be non-negative")
    total = pmf.sum()
    if not np.isclose(total, 1.0):
        raise ValueError(f"pmf must sum to 1, got {total:.6g}")
    if not np.isclose(pmf[0], 0.0):
        raise ValueError(
            f"pmf[0] must be 0: q_1 = 1 means everyone mates at least once (got {pmf[0]:.6g}); "
            "childlessness is expressed through the offspring model, not here")
    tail = np.cumsum(pmf[::-1])[::-1]
    return np.asarray(tail[1:], dtype=float)


class Partners(Spec):
    """Number of mates per individual, as the survival array ``q`` (one matching round per entry).

    Parameters
    ----------
    q : tuple of float
        ``q[k]`` = fraction of individuals with at least ``k + 1`` mates. ``q[0]`` must be 1,
        ``q`` non-increasing in [0, 1]; trailing zeros are dropped, so ``len(q)`` is the largest
        possible number of mates. Default ``(1.0,)``: monogamy.

    Notes
    -----
    In round ``k >= 1`` a random, sex-balanced subset of ``q[k] * min(n_females, n_males)`` of
    each sex re-enters the matching: under `Mating` revision 2, ``q[k] / q[k - 1]`` of the
    people whose round ``k - 1`` union was kept, so the number of mates follows ``q`` among the
    people paired in round 0; under revision 1, drawn from everyone in the mating deme, which
    does not (see `Mating`). The product is **stochastically rounded** (floor, plus one with probability equal to the
    fractional part), so that a round's expected size is exactly ``q[k]`` times the deme's pair
    count in every deme. The alpha rounded to the nearest integer, which is harmless in one large
    population but biased in small demes: with ``q[2] = 0.03`` every deme of 20 adults would round
    round 3 down to zero pairs, and the population as a whole would lose its third partners
    entirely. Small demes also have more constraint rejections in later rounds (a round of two
    pairs drawn from three couples often re-proposes a couple); those are dropped and reported in
    the mating diagnostics, never silent.
    """

    q: tuple[float, ...] = (1.0,)

    def validate(self):
        q = np.asarray(self.q, dtype=float)
        if q.size == 0:
            raise ValueError("q must be non-empty")
        if not np.isclose(q[0], 1.0):
            raise ValueError(f"q[0] must equal 1 (everyone mates at least once), got {q[0]:.6g}")
        if np.any(q < 0) or np.any(q > 1) or not np.all(np.isfinite(q)):
            raise ValueError("every q[k] must lie in [0, 1]")
        if np.any(np.diff(q) > 1e-12):
            raise ValueError("q must be non-increasing")
        keep = int(np.flatnonzero(q > 0)[-1]) + 1
        if keep < len(self.q) or q[0] != 1.0:
            trimmed = (1.0,) + tuple(float(x) for x in q[1:keep])
            object.__setattr__(self, "q", trimmed)

    # --- constructors ------------------------------------------------------------------------

    @classmethod
    def monogamous(cls) -> "Partners":
        """Everyone has exactly one mate (``q = (1,)``)."""
        return cls(q=(1.0,))

    @classmethod
    def from_pmf(cls, pmf: Sequence[float]) -> "Partners":
        """From the distribution of the number of mates (``pmf[j]`` = fraction with exactly ``j``)."""
        return cls(q=tuple(survival_from_pmf(pmf).tolist()))

    @classmethod
    def preset(cls, name: str) -> "Partners":
        """A fitted preset; see :mod:`popstatgensim.mating.presets` for the derivations.

        ``"uk_1970"``: UK multi-partner fertility (1970 British Cohort Study at age 42),
        ``q = (1, 0.1630, 0.0323, 0.0095)``, ``kappa = 1.2048``.
        ``"ukb_parents"``: the parents of UK Biobank participants (born about 1900-1945), the
        1970 curve with later rounds scaled by 0.25, ``q = (1, 0.04075, 0.008075, 0.002375)``.
        """
        from .presets import PARTNER_PRESETS, _lookup
        return cls(q=_lookup(PARTNER_PRESETS, name, "Partners"))

    # --- derived -----------------------------------------------------------------------------

    @property
    def n_rounds(self) -> int:
        return len(self.q)

    @property
    def kappa(self) -> float:
        """Mean number of mates per individual, ``sum(q)``."""
        return float(np.sum(self.q))

    @property
    def mean_offspring_per_pair(self) -> float:
        """``2 / kappa``: the mean of the offspring-per-pair distribution that keeps N constant."""
        return 2.0 / self.kappa

    @property
    def pmf(self) -> np.ndarray:
        """Distribution of the number of mates, ``pmf[j]`` = fraction with exactly ``j`` (pmf[0] = 0)."""
        q = np.append(np.asarray(self.q, dtype=float), 0.0)
        return np.concatenate([[0.0], q[:-1] - q[1:]])

    def expected_k_km1(self) -> float:
        """``E[K (K - 1)]`` for the number of mates ``K``: ``2 * sum_k (k - 1) q_k`` (1-based k)."""
        k = np.arange(1, self.n_rounds + 1, dtype=float)
        return 2.0 * float(np.sum((k - 1.0) * np.asarray(self.q)))
