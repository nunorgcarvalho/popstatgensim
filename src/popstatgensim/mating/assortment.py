"""Assortative mating on a standardized index of one or more traits (alpha D-0005/D-0006, extended).

The mate value of an adult is a weighted index of traits or trait components. In each matching
round females are ranked by their index ``a`` and males by ``r * a + e``, with fresh noise ``e`` of
exact variance ``1 - r**2``, and the two rankings are paired (a rank copula, see
:mod:`popstatgensim.mating.pairing`).
"""

from __future__ import annotations

from typing import Literal

import numpy as np

from ..core.spec import Spec

__all__ = ["Assortment", "standardize"]

Source = str | dict[str, float]


def _weights(source) -> dict[str, float]:
    return {source: 1.0} if isinstance(source, str) else dict(source)


def _check_source(name: str, source) -> None:
    if source is None:
        return
    w = _weights(source)
    if not w:
        raise ValueError(f"{name} must name at least one trait")
    for key, v in w.items():
        if not key or key.count(".") > 1 or key.startswith(".") or key.endswith("."):
            raise ValueError(f"{name}: {key!r} is not 'trait' or 'trait.component'")
        if not np.isfinite(v):
            raise ValueError(f"{name}: weight of {key!r} must be finite")
    if all(v == 0 for v in w.values()):
        raise ValueError(f"{name}: weights must not all be zero")


def standardize(x: np.ndarray, groups: np.ndarray | None = None) -> np.ndarray:
    """Center and scale to exact (population, ``ddof=0``) variance 1, overall or within groups.

    A group (or the whole array) with zero variance becomes all zeros: it carries no ranking
    information.
    """
    x = np.asarray(x, dtype=np.float64)
    out = np.zeros_like(x)
    if groups is None:
        sd = x.std()
        if x.size and sd > 0:
            out = (x - x.mean()) / sd
        return out
    for g in np.unique(groups):
        sel = groups == g
        out[sel] = standardize(x[sel])
    return out


class Assortment(Spec):
    """Assortative mating at target correlation ``r`` on a weighted index of traits.

    Parameters
    ----------
    r : float
        Target correlation between the mates' indices, in [-1, 1]. Negative values give
        disassortative mating; 0 is random mating.
    on : str or dict of str to float, optional
        The index both sexes are ranked on: one source (``"edu"``, or ``"edu.additive"`` for a
        component) or a dict of source to weight (``{"edu": 1.0, "height": 0.5}``). Each source is
        standardized, weighted, summed, and the sum standardized again, so weights are on the
        standardized scale.
    female_on, male_on : same form, optional
        Sex-specific indices for cross-trait assortment: females are ranked on ``female_on``,
        males on ``male_on`` (each defaults to ``on``). The realized correlation is then between
        the female's ``female_on`` index and the male's ``male_on`` index.
    standardize : {"population", "deme"}
        Where the index is standardized: over all adults of the generation (default) or within
        each mating deme. Identical without structure. Under the current rounds model
        (`Mating` revision 2) it is standardized within each sex as well (see
        `index_values`).

    Notes
    -----
    **What the standardization choice does when demes differ in their means.** Write a
    deme-``d`` adult's index (standardized population-wide) as ``a = mu_d + w`` with between-deme
    variance ``s_b**2`` and within-deme variance ``s_w**2 = 1 - s_b**2``. Mating happens within
    demes, so two mates always share ``mu_d``.

    - ``"population"`` (default): the noise has population-scale variance ``1 - r**2``, which is
      large relative to the within-deme spread, so the within-deme correlation of mates is
      attenuated to ``rho_w = r s_w / sqrt(r**2 s_w**2 + 1 - r**2)``, and the population-wide
      mate correlation is ``s_b**2 + rho_w s_w**2``. In particular ``r = 0`` still gives a
      population-wide mate correlation of ``s_b**2``, purely from stratification. ``r`` is the
      correlation that a single panmictic deme with this index distribution would realize.
    - ``"deme"``: the index is centered and scaled within each mating deme, so every deme
      realizes ``r`` within itself whatever its mean and spread, and the population-wide mate
      correlation (on the population-standardized index) is ``s_b**2 + r s_w**2``. Use it when
      ``r`` is meant as a within-deme (within-community) parameter.

    Both are rank copulas: the realized correlation is close to, not exactly, the formulas above.
    """

    r: float = 0.0
    on: Source | None = None
    female_on: Source | None = None
    male_on: Source | None = None
    standardize: Literal["population", "deme"] = "population"

    def validate(self):
        if not -1.0 <= self.r <= 1.0:
            raise ValueError(f"r must be in [-1, 1], got {self.r}")
        for name in ("on", "female_on", "male_on"):
            _check_source(name, getattr(self, name))
        if self.r != 0 and (self.female_source is None or self.male_source is None):
            raise ValueError("assortment with r != 0 needs an index for both sexes: give `on`, "
                             "or both `female_on` and `male_on`")

    @property
    def female_source(self) -> dict[str, float] | None:
        src = self.female_on if self.female_on is not None else self.on
        return None if src is None else _weights(src)

    @property
    def male_source(self) -> dict[str, float] | None:
        src = self.male_on if self.male_on is not None else self.on
        return None if src is None else _weights(src)

    def index_values(self, ctx, by_sex: bool = True) -> tuple[np.ndarray, np.ndarray]:
        """Female-side and male-side index of every adult of the context.

        Parameters
        ----------
        ctx : MatingContext
        by_sex : bool
            Standardize within each sex (default). Mates are always one female and one male,
            so only the females' female-side index and the males' male-side index are ranked;
            standardizing each within its own sex gives both exact variance 1, and the rank
            copula then realizes ``r`` as the correlation of the mates' values. Standardized
            over both sexes pooled (False, `Mating` revision 1), a sex difference in mean or
            spread leaves a sex's index with variance below 1 against noise of variance
            ``1 - r**2``, which attenuates the realized correlation (``r = 0.9`` on age with a
            3-year gap against a within-sex SD of about 9 years realizes about 0.897).

        Returns
        -------
        (n,) float64, (n,) float64
            The ``female_on`` index and the ``male_on`` index of every adult (both sexes), each
            standardized over all adults, or within each mating deme when
            ``standardize="deme"``, and within each sex when ``by_sex``. A side without a source
            is all zeros. With ``r == 0`` the index does not affect pairing but is still computed
            when named, so the diagnostics report the realized correlation on it.
        """
        n = ctx.n
        groups = ctx.mating_deme if self.standardize == "deme" else None
        if by_sex:
            sex = np.asarray(ctx.sex, dtype=np.int64)
            groups = sex if groups is None else np.asarray(groups, np.int64) * 2 + sex
        out = []
        for src in (self.female_source, self.male_source):
            if src is None:
                out.append(np.zeros(n))
                continue
            total = np.zeros(n)
            for key, w in src.items():
                total += w * standardize(ctx.values_of(key), groups)
            idx = standardize(total, groups)
            if self.standardize == "population" and not idx.any() and n > 1:
                raise ValueError(f"the assortment index {src} has zero variance among the adults"
                                 + (" of each sex" if by_sex else ""))
            out.append(idx)
        return out[0], out[1]
