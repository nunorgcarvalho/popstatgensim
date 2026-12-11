"""Genetic components: ``Additive``, ``Dominance``, ``ParentalGenetic`` (design section 7.1).

Each is a sum over its causal sites of a per-allele effect times a *genotype term* centered on
the reference frequencies ``p0`` (the founder model's root (ancestral) frequencies):

=================== ======================================= ================ ====================
component           value for individual i                  genotype term    genic weight v_j
=================== ======================================= ================ ====================
``Additive``        sum_j b_j (x_ij - 2 p0_j)                x_ij             2 p0_j (1 - p0_j)
``Dominance``       sum_j d_j (1[x_ij = 1] - 2 p0_j(1-p0_j)) 1[x_ij = 1]      H_j (1 - H_j),
                                                                              H_j = 2 p0_j(1-p0_j)
``ParentalGenetic`` sum_j e_j (x_mj + x_fj - 4 p0_j)         x_mj + x_fj      4 p0_j (1 - p0_j)
  ``parent="mother"`` sum_j e_j (x_mj - 2 p0_j)              x_mj             2 p0_j (1 - p0_j)
=================== ======================================= ================ ====================

The genic weight is the variance of the genotype term under random mating and linkage
equilibrium at ``p0``, so ``sum_j v_j b_j^2`` is the component's genic variance.

The engine computes ``sum_j T_ij b_j`` for every genetic component from one blocked decode of
the union of causal sites (see :mod:`popstatgensim.traits.engine`); the ``evaluate`` methods
below subtract the centering term and handle individuals without parents.

Effect sizes (shared by the three)
----------------------------------
``var``, ``n_causal``, ``alpha``, ``dist``, ``sites``, ``maf_min``, ``polymorphic_only``, ``effects``, ``calibrate``:
see :class:`GeneticComponent` and :mod:`popstatgensim.traits.effects`.
"""

from __future__ import annotations

import math
from typing import TYPE_CHECKING, Literal

import numpy as np
from numpy.typing import NDArray

from .base import VarComponent

if TYPE_CHECKING:  # pragma: no cover
    from ..engine import Evaluation

__all__ = ["GeneticComponent", "Additive", "Dominance", "ParentalGenetic", "DISTRIBUTIONS",
           "DISTRIBUTION_TAGS", "dist_tags"]

#: Named effect-size distributions (all with unit variance before calibration).
DISTRIBUTIONS = ("normal", "laplace", "equal", "equal_symmetric", "rademacher")


#: What each named distribution declares: ``symmetric`` (mean zero: the standardized draws have
#: expectation 0) and ``independent_sites`` (draws at different sites are independent, so their
#: cross-products have expectation 0 together with a zero mean). ``"equal"`` is all +1;
#: ``"equal_symmetric"`` fixes the number of -1 entries, which makes the signs negatively
#: correlated across sites. ``"rademacher"`` is an independent fair sign at each site with
#: magnitude 1. A mixture is a scale mixture of independent normals. ``deterministic_magnitude``:
#: the magnitude of the standardized draw is the constant 1, so with an annotation law the effect
#: is a function of the annotation (and the frequency) and a sign only.
DISTRIBUTION_TAGS = {
    "normal": {"symmetric": True, "independent_sites": True, "deterministic_magnitude": False},
    "laplace": {"symmetric": True, "independent_sites": True, "deterministic_magnitude": False},
    "equal": {"symmetric": False, "independent_sites": True, "deterministic_magnitude": True},
    "equal_symmetric": {"symmetric": True, "independent_sites": False,
                        "deterministic_magnitude": True},
    "rademacher": {"symmetric": True, "independent_sites": True, "deterministic_magnitude": True},
}


def dist_tags(dist) -> dict:
    """Declared properties (``symmetric``, ``independent_sites``, ``deterministic_magnitude``) of
    an effect distribution."""
    if isinstance(dist, str):
        return dict(DISTRIBUTION_TAGS[dist])
    return {"symmetric": True, "independent_sites": True,       # ("mixture", weights, variances)
            "deterministic_magnitude": False}


def _normalize_dist(dist) -> str | tuple:
    if isinstance(dist, str):
        if dist not in DISTRIBUTIONS:
            raise ValueError(f"dist must be one of {DISTRIBUTIONS} or ('mixture', weights, "
                             f"variances), got {dist!r}")
        return dist
    if not (isinstance(dist, tuple) and len(dist) == 3 and dist[0] == "mixture"):
        raise ValueError(f"dist must be one of {DISTRIBUTIONS} or ('mixture', weights, "
                         f"variances), got {dist!r}")
    try:
        w = np.asarray(dist[1], dtype=np.float64).ravel()
        v = np.asarray(dist[2], dtype=np.float64).ravel()
    except (TypeError, ValueError):
        raise ValueError("mixture weights and variances must be lists of numbers") from None
    if w.size == 0 or w.shape != v.shape:
        raise ValueError(f"mixture weights and variances must be non-empty and of equal length, "
                         f"got {w.size} and {v.size}")
    if not (np.isfinite(w).all() and np.isfinite(v).all()) or (w < 0).any() or (v < 0).any():
        raise ValueError("mixture weights and variances must be finite and >= 0")
    if not math.isclose(float(w.sum()), 1.0, rel_tol=0, abs_tol=1e-9):
        raise ValueError(f"mixture weights must sum to 1, got {w.sum()}")
    if float(w @ v) <= 0:
        raise ValueError("the mixture has zero variance (every weighted variance is 0)")
    return ("mixture", tuple(float(x) for x in w), tuple(float(x) for x in v))


def _normalize_n_causal(n):
    if n is None:
        return None
    if isinstance(n, (bool, np.bool_)):
        raise ValueError(f"n_causal must be a count (int >= 1) or a fraction in (0, 1], got {n!r}")
    if isinstance(n, (int, np.integer)):
        if n < 1:
            raise ValueError(f"n_causal must be >= 1 as a count, got {n}")
        return int(n)
    if isinstance(n, (float, np.floating)):
        n = float(n)
        if 0 < n <= 1:
            return n                          # a fraction of the candidate sites
        if n > 1 and n.is_integer():
            return int(n)                     # 1e5 in a manifest is a count
    raise ValueError(f"n_causal must be a count (int >= 1) or a fraction in (0, 1], got {n!r}")


class GeneticComponent(VarComponent, abstract=True):
    """Common effect-size options of the genetic components.

    Parameters
    ----------
    var : float or None
        Target variance (see ``calibrate``). May be None only with explicit ``effects``, which
        are then used exactly as given.
    n_causal : int, float or None
        Number of causal sites (an int >= 1), or a fraction in (0, 1] of the candidate sites
        (rounded, at least 1). None: every candidate site. Candidate sites are ``sites``
        (default all) with reference minor allele frequency above ``maf_min``.
    alpha : float
        Frequency dependence: ``Var(b_j)`` is proportional to ``[2 p0_j (1 - p0_j)]^alpha``.
        Default -1, the standardized-scale model of the alpha.
    dist : str or tuple
        Distribution of the standardized draws: ``"normal"``, ``"laplace"``, ``"equal"`` (all
        +1), ``"equal_symmetric"`` (+1, with floor(m/2) random entries -1), ``"rademacher"``
        (independent fair signs, magnitude 1), or
        ``("mixture", weights, variances)`` (a scale mixture of normals; variances are
        relative).
    sites : (M,) bool mask or (k,) int array, optional
        Candidate causal sites, e.g. an annotation.
    maf_min : float
        Causal sites need reference MAF strictly above this (default 0: polymorphic sites).
    polymorphic_only : bool
        Causal sites are drawn only from candidates polymorphic in the founders (both alleles
        present among the founder haplotypes; default True). A site fixed in the founders adds no
        variance, which matters for small Copying panels where the model frequency ``p0`` can be
        intermediate while the founders carry one allele. False: any candidate may be causal.
        Not applied to explicit ``effects`` or to an explicit index-array ``sites`` with no
        ``n_causal`` (those name the causal set). Only the sites drawn are counted.
    effects : (M,) or (len(sites),) float array, optional
        Explicit per-allele effects, bypassing the draw. A full-length vector makes its nonzero
        entries causal; a vector as long as an index array ``sites`` gives the effects at those
        sites. With ``var`` they are rescaled per ``calibrate``; without, used as given.
    annotation : str, optional
        Name of the per-site functional annotation, a column of ``Founders.site_attrs`` (one class
        label per site, strings or ints). Declares the effect law of
        :func:`~popstatgensim.traits.effects.declared_variance`: the effect at a site of class
        ``c`` has variance ``class_variance[c] [2 p0 (1 - p0)]^class_alpha[c]`` (times the sign
        draw). None (default): one class for all sites, ``Var(b_j) ~ [2 p0_j (1 - p0_j)]^alpha``.
    class_variance : dict of str -> float, optional
        Relative variance of each annotation class (default 1). Classes are matched by
        ``str(label)``. Needs ``annotation``.
    class_alpha : dict of str -> float, optional
        Frequency exponent of each annotation class (default ``alpha``). Needs ``annotation``.
    calibrate : {"genic", "realized", "none"}
        ``"genic"``: scale so that ``sum_j v_j b_j^2 = var`` (v_j the genic weight; for
        ``Additive`` this is ``sum 2 p0 (1 - p0) b^2``, the variance under random mating and
        linkage equilibrium). ``"realized"``: the component's variance in the founders equals
        ``var`` exactly. ``"none"``: keep the draw, scaled so that the genic variance equals
        ``var`` in expectation over draws.
    pin : bool
        See :class:`~popstatgensim.traits.components.base.VarComponent`.
    """

    var: float | None = None
    n_causal: object = None              # int count or float fraction (kept apart: see validate)
    alpha: float = -1.0
    dist: str | tuple[object, ...] = "normal"
    sites: np.ndarray | None = None
    maf_min: float = 0.0
    polymorphic_only: bool = True
    effects: NDArray[np.float64] | None = None
    calibrate: Literal["genic", "realized", "none"] = "genic"
    annotation: str | None = None
    class_variance: dict[str, float] | None = None
    class_alpha: dict[str, float] | None = None

    #: Whether the genotype term reads the parents (founders get 0, recorded).
    needs_parents = False

    role = "genetic"
    reads = frozenset({"own_genotype"})

    def effect_tags(self) -> dict:
        """What the effect sizes declare: ``symmetric``, ``independent_sites`` and ``drawn``.

        Explicit ``effects`` are user-supplied, not drawn from a distribution, so nothing is
        declared about them (all three False).
        """
        if self.effects is not None:
            return {"symmetric": False, "independent_sites": False, "drawn": False}
        return {**dist_tags(self.dist), "drawn": True}

    def validate(self):
        if self.var is None and self.effects is None:
            raise ValueError("var is required (it may be omitted only with explicit effects)")
        if self.var is not None and not (self.var >= 0 and math.isfinite(self.var)):
            raise ValueError(f"var must be finite and >= 0, got {self.var}")
        if self.pin and self.var is None:
            raise ValueError("pin=True needs var (the variance to pin to)")
        object.__setattr__(self, "n_causal", _normalize_n_causal(self.n_causal))
        if not math.isfinite(self.alpha):
            raise ValueError(f"alpha must be finite, got {self.alpha}")
        object.__setattr__(self, "dist", _normalize_dist(self.dist))
        if not isinstance(self.polymorphic_only, (bool, np.bool_)):
            raise ValueError(f"polymorphic_only must be a bool, got {self.polymorphic_only!r}")
        if not 0 <= self.maf_min < 0.5:
            raise ValueError(f"maf_min must be in [0, 0.5), got {self.maf_min}")
        if self.sites is not None:
            s = self.sites
            if s.ndim != 1:
                raise ValueError(f"sites must be a 1-d bool mask or index array, got shape {s.shape}")
            if s.dtype != np.bool_:
                if s.dtype.kind not in "iu":
                    raise ValueError(f"sites must be a bool mask or an int index array, got {s.dtype}")
                if s.size and s.min() < 0:
                    raise ValueError("site indices must be >= 0")
                if np.unique(s).size != s.size:
                    raise ValueError("site indices must be unique")
        if self.annotation is None:
            if self.class_variance is not None or self.class_alpha is not None:
                raise ValueError("class_variance and class_alpha need annotation= (the name of the "
                                 "per-site annotation column)")
        else:
            if not self.annotation:
                raise ValueError("annotation must be a non-empty column name")
            if self.effects is not None:
                raise ValueError("explicit effects are not drawn from an annotation law; give "
                                 "annotation or effects, not both")
            for name, d in (("class_variance", self.class_variance),
                            ("class_alpha", self.class_alpha)):
                for k, v in (d or {}).items():
                    if not math.isfinite(v) or (name == "class_variance" and v < 0):
                        raise ValueError(f"{name}[{k!r}] must be finite"
                                         + (" and >= 0" if name == "class_variance" else "")
                                         + f", got {v}")
        if self.effects is not None:
            e = self.effects
            if e.ndim != 1 or not np.isfinite(e).all():
                raise ValueError("effects must be a 1-d array of finite values")
            if self.n_causal is not None:
                raise ValueError("give n_causal or explicit effects, not both")
            if self.var is not None and self.calibrate == "none":
                raise ValueError("explicit effects with calibrate='none' are used as given; "
                                 "omit var (or choose calibrate='genic' or 'realized')")
            if self.sites is not None and self.sites.dtype != np.bool_ and e.size != self.sites.size:
                raise ValueError(f"effects ({e.size}) and the index array sites ({self.sites.size}) "
                                 "must have the same length")

    # --- the formula (see the module table) ----------------------------------------------------

    #: Genotype term T read by the engine's decode: "dosage", "het", "parents", "mother", "father".
    term = "dosage"

    def center(self, p0: np.ndarray) -> np.ndarray:
        """Expected genotype term at ``p0`` (subtracted so values are centered on ``p0``)."""
        raise NotImplementedError

    def genic_weight(self, p0: np.ndarray) -> np.ndarray:
        """Variance of the genotype term under random mating and linkage equilibrium at ``p0``."""
        raise NotImplementedError

    def founder_term(self, x: np.ndarray, p0: np.ndarray) -> tuple[np.ndarray, float]:
        """How ``calibrate="realized"`` measures the component in the founders.

        ``x`` is the founders' (n0, m) dosage at the causal sites and ``p0`` the reference
        frequencies there. Returns ``(centered_term, factor)``: the component's variance in the
        founders is ``factor * Var(centered_term @ b)``.
        """
        raise NotImplementedError

    def evaluate(self, ev: "Evaluation") -> np.ndarray:
        sites, b = ev.effects()
        tb = ev.genotype_term_dot()                        # sum_j T_ij b_j, from the blocked decode
        value = tb - float(self.center(ev.p0[sites]) @ b)  # sum_j b_j (T_ij - center_j)
        if self.needs_parents:
            value = np.where(ev.has_parents, value, 0.0)
            ev.record_no_parents()
        return value


class Additive(GeneticComponent, kind="additive"):
    """Direct additive genetic value: ``sum_j b_j (x_ij - 2 p0_j)``. Default name ``"additive"``."""

    in_g = True

    def default_name(self) -> str:
        return "additive"

    def center(self, p0):
        return 2.0 * p0

    def genic_weight(self, p0):
        return 2.0 * p0 * (1.0 - p0)

    def founder_term(self, x, p0):
        return x - 2.0 * p0, 1.0


class Dominance(GeneticComponent, kind="dominance"):
    """Dominance deviation: ``sum_j d_j (1[x_ij = 1] - 2 p0_j (1 - p0_j))``. Default name ``"dominance"``.

    The genic weight is the Hardy-Weinberg variance of the heterozygote indicator,
    ``H (1 - H)`` with ``H = 2 p0 (1 - p0)``; ``alpha`` still scales with ``2 p0 (1 - p0)``.
    """

    term = "het"
    linear_in_genotype = False
    in_g = True                    # a function of the own genotype (D-0038): part of g, not of g_add

    def default_name(self) -> str:
        return "dominance"

    def center(self, p0):
        return 2.0 * p0 * (1.0 - p0)

    def genic_weight(self, p0):
        h = 2.0 * p0 * (1.0 - p0)
        return h * (1.0 - h)

    def founder_term(self, x, p0):
        return (x == 1) - 2.0 * p0 * (1.0 - p0), 1.0


class ParentalGenetic(GeneticComponent, kind="parental_genetic"):
    """Parental (indirect) genetic effect: ``sum_j e_j (x_mother,j + x_father,j - 4 p0_j)``.

    Parameters
    ----------
    parent : {"both", "mother", "father"}
        ``"mother"`` or ``"father"`` reads one parent: ``sum_j e_j (x_parent,j - 2 p0_j)``.
        Default names ``"parental_genetic"``, ``"parental_genetic_mother"``,
        ``"parental_genetic_father"``.

    Notes
    -----
    Founders have no parents: the component is 0 for them and the engine records it.
    ``calibrate="realized"`` uses the founders' own genotypes as stand-ins for parents: the
    variance is that of ``sum_j e_j (x_ij - 2 p0_j)`` over founders, times 2 for ``"both"``
    (two independent parents), i.e. the component's variance in offspring of random founders.
    """

    parent: Literal["both", "mother", "father"] = "both"

    needs_parents = True
    reads = frozenset({"parental_genotype"})

    def default_name(self) -> str:
        return {"both": "parental_genetic", "mother": "parental_genetic_mother",
                "father": "parental_genetic_father"}[self.parent]

    @property
    def term(self) -> str:
        return {"both": "parents", "mother": "mother", "father": "father"}[self.parent]

    def center(self, p0):
        return (4.0 if self.parent == "both" else 2.0) * p0

    def genic_weight(self, p0):
        return (4.0 if self.parent == "both" else 2.0) * p0 * (1.0 - p0)

    def founder_term(self, x, p0):
        return x - 2.0 * p0, 2.0 if self.parent == "both" else 1.0
