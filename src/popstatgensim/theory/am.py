"""Closed-form assortative-mating (AM) equilibrium theory.

Pure functions of numbers and arrays, ported from the alpha's ``am_equilibrium`` module
(prediction half only). The derivations are in the ``relative_covariance`` writeup
(``popstatgenwriteups``, Section "Equilibrium"); the ``eq:`` labels in the docstrings
are that writeup's labels.

Setting: primary phenotypic AM with mate phenotypic correlation ``rho_y`` held fixed
across discrete generations, a randomly mating base generation ``t = 0`` with additive
variance ``VA_0`` and heritability ``h2_0``, unlinked variants with constant allele
frequencies, and genetic and environmental values independent. Quantities at
equilibrium are the fixed point of the per-generation recursion implemented by
:func:`am_trajectory`.

Notation: ``rho_g`` is the genetic correlation between mates, ``VA`` the additive
variance, ``h2`` the heritability ``VA / (VA + VE)``.
"""

from __future__ import annotations

from typing import NamedTuple

import numpy as np

__all__ = [
    "AMTrajectory",
    "am_trajectory",
    "effective_n_variants",
    "predict_h2_eq",
    "predict_rho_g_eq",
    "predict_seg_var",
    "predict_seg_var_exact",
    "predict_VA_eq",
    "predict_VA_eq_corrected",
    "predict_VA_eq_exact",
]


def predict_rho_g_eq(rho_y: float, h2_0: float) -> float:
    """Equilibrium genetic correlation between mates (``eq:rhog-eq``).

    ``rho_g_eq = (1 - sqrt(1 - 4 rho_y h2_0 (1 - h2_0))) / (2 (1 - h2_0))``

    This is the admissible (minus) root of ``(1 - h2_0) rho_g^2 - rho_g + rho_y h2_0 = 0``
    (``eq:rhog-quadratic``), obtained from ``rho_g = rho_y h2_eq`` (``eq:rhog-t``) and
    ``eq:hsq-eq``. It relies on the ``eq:VA-eq`` approximation (large ``M_e``).
    The discriminant is non-negative for ``rho_y`` and ``h2_0`` in ``[0, 1]``.

    Parameters
    ----------
    rho_y : float
        Phenotypic correlation between mates.
    h2_0 : float
        Base-population (random-mating) heritability. ``h2_0`` equal to 1 (within
        ``np.isclose``) returns ``rho_y``, the limit of the formula.

    Returns
    -------
    float

    Raises
    ------
    ValueError
        If the discriminant is negative (inputs outside ``[0, 1]``).
    """
    rho_y = float(rho_y)
    h2_0 = float(h2_0)
    if np.isclose(h2_0, 1.0):
        # limit of the quadratic as h2_0 -> 1: the equation degenerates to rho_g = rho_y
        return rho_y
    disc = 1.0 - 4.0 * rho_y * h2_0 * (1.0 - h2_0)
    if disc < 0:
        raise ValueError(
            f"Negative discriminant ({disc:.6g}) in eq:rhog-eq for rho_y={rho_y}, h2_0={h2_0}."
        )
    return float((1.0 - np.sqrt(disc)) / (2.0 * (1.0 - h2_0)))


def predict_VA_eq(VA_0: float, rho_g: float) -> float:
    """Equilibrium additive variance (``eq:VA-eq``).

    ``VA_eq = VA_0 / (1 - rho_g)``

    Approximation ``VA-inflation``: drops the ``O(1 / M_e)`` term kept by
    :func:`predict_VA_eq_corrected`, and so slightly overstates ``VA_eq``.

    Parameters
    ----------
    VA_0 : float
        Base-generation additive variance.
    rho_g : float
        Equilibrium genetic correlation between mates; must be below 1.

    Raises
    ------
    ValueError
        If ``rho_g >= 1``.
    """
    rho_g = float(rho_g)
    if rho_g >= 1.0:
        raise ValueError(f"rho_g must be < 1 for eq:VA-eq, got {rho_g}.")
    return float(VA_0) / (1.0 - rho_g)


def predict_h2_eq(h2_0: float, rho_g: float) -> float:
    """Equilibrium heritability (``eq:hsq-eq``).

    ``h2_eq = h2_0 / (1 - rho_g (1 - h2_0))``

    Equivalent to ``VA_0 / (VA_0 + (1 - rho_g) VE)``; relies on ``eq:VA-eq``.

    Parameters
    ----------
    h2_0 : float
        Base-population heritability.
    rho_g : float
        Equilibrium genetic correlation between mates.

    Raises
    ------
    ValueError
        If the denominator is (numerically) zero.
    """
    h2_0 = float(h2_0)
    rho_g = float(rho_g)
    denom = 1.0 - rho_g * (1.0 - h2_0)
    if np.isclose(denom, 0.0):
        raise ValueError(f"Degenerate denominator in eq:hsq-eq for h2_0={h2_0}, rho_g={rho_g}.")
    return float(h2_0 / denom)


def predict_seg_var(VA: float, rho_g: float) -> float:
    """Segregation variance of offspring genetic value (``eq:g-seg-var``).

    ``Var[g_perp_o] = 0.5 VA (1 - rho_g)``

    The variance of an offspring's genetic value around its parents' mean. ``VA`` and
    ``rho_g`` are the *equilibrium* values; under ``eq:VA-eq`` the result equals
    ``0.5 VA_0``, so AM leaves it unchanged.
    """
    return 0.5 * float(VA) * (1.0 - float(rho_g))


def predict_VA_eq_exact(VA_0: float, sum_beta2_a: float, rho_g: float) -> float:
    """Equilibrium additive variance with no approximation (``eq:VA-eq-exact``).

    ``VA_eq = (VA_0 - 2 sum_k beta_k^2 a_kk) / (1 - rho_g)``

    where ``a_kk`` is the within-individual covariance between the two haplotype
    alleles at variant ``k`` (standardized units). Feeding the measured drag term here
    removes the approximation in ``eq:VA-eq`` and ``eq:VA-eq-correction``.

    Parameters
    ----------
    VA_0 : float
        Base-generation additive variance.
    sum_beta2_a : float
        ``sum_k beta_k^2 a_kk``. This is the UN-doubled sum; the factor 2 is applied here.
    rho_g : float
        Genetic correlation between mates; must be below 1.

    Raises
    ------
    ValueError
        If ``rho_g >= 1``.
    """
    rho_g = float(rho_g)
    if rho_g >= 1.0:
        raise ValueError(f"rho_g must be < 1 for eq:VA-eq-exact, got {rho_g}.")
    return (float(VA_0) - 2.0 * float(sum_beta2_a)) / (1.0 - rho_g)


def predict_seg_var_exact(VA_0: float, sum_beta2_a: float) -> float:
    """Segregation variance with no approximation (half the numerator of ``eq:VA-eq-exact``).

    ``Var[g_perp_o] = (VA_0 - 2 sum_k beta_k^2 a_kk) / 2``

    This is ``eq:g-seg-var`` evaluated exactly, ``sum_k beta_k^2 (1/2 - a_kk)``.
    ``sum_beta2_a`` is the UN-doubled ``sum_k beta_k^2 a_kk``.
    """
    return (float(VA_0) - 2.0 * float(sum_beta2_a)) / 2.0


def predict_VA_eq_corrected(VA_0: float, rho_g: float, M_e: float) -> float:
    """Equilibrium additive variance keeping the term ``eq:VA-eq`` drops (``eq:VA-eq-correction``).

    ``VA_eq = VA_0 / (1 - rho_g) * [1 - rho_g / (2 (1 - rho_g) M_e)]``

    where ``M_e = (sum beta^2)^2 / sum beta^4`` (:func:`effective_n_variants`). The
    bracket is below 1 for ``rho_g > 0``, so :func:`predict_VA_eq` overstates ``VA_eq``.

    Parameters
    ----------
    VA_0 : float
        Base-generation additive variance.
    rho_g : float
        Genetic correlation between mates; must be below 1.
    M_e : float
        Effective number of variants; positive and finite.

    Raises
    ------
    ValueError
        If ``rho_g >= 1`` or ``M_e`` is not a positive finite number.
    """
    rho_g = float(rho_g)
    M_e = float(M_e)
    if rho_g >= 1.0:
        raise ValueError(f"rho_g must be < 1 for eq:VA-eq-correction, got {rho_g}.")
    if not np.isfinite(M_e) or M_e <= 0:
        raise ValueError(f"M_e must be a positive finite number, got {M_e}.")
    correction = 1.0 - rho_g / (2.0 * (1.0 - rho_g) * M_e)
    return float(VA_0) / (1.0 - rho_g) * correction


def effective_n_variants(beta: np.ndarray) -> float:
    """Effective number of variants (``eq:Me-def``).

    ``M_e = (sum_k beta_k^2)^2 / sum_k beta_k^4``

    Equals ``M`` when all effects have equal magnitude, and is invariant to a global
    rescaling of ``beta``.

    Parameters
    ----------
    beta : numpy.ndarray
        Standardized per-variant effects, shape ``(M,)``.

    Returns
    -------
    float
        ``M_e``, or ``nan`` if every effect is zero.
    """
    beta = np.asarray(beta, dtype=float)
    sum_b2 = float(np.sum(beta ** 2))
    sum_b4 = float(np.sum(beta ** 4))
    return float(sum_b2 ** 2 / sum_b4) if sum_b4 > 0 else float("nan")


class AMTrajectory(NamedTuple):
    """Per-generation values from :func:`am_trajectory`; each array has ``generations + 1`` entries.

    ``VA[t]`` and ``h2[t]`` describe generation ``t`` (``t = 0`` is the base population);
    ``rho_g[t]`` is the genetic correlation between the mates *of* generation ``t``, i.e.
    the pairing that produces generation ``t + 1``. ``VA`` is in units of the base
    phenotypic variance ``V_Y^(0)``.
    """

    generation: np.ndarray
    VA: np.ndarray
    h2: np.ndarray
    rho_g: np.ndarray


def am_trajectory(h2_0: float, rho_y: float, generations: int) -> AMTrajectory:
    """Genetic variance, heritability and mate genetic correlation per generation of AM.

    Infinitesimal recursion (large ``M_e``, so the per-variant drag terms
    ``a_kk = O(1 / M_e)`` in ``eq:c-recursion`` are dropped). Summing
    ``eq:c-recursion`` against ``beta_k`` (``VA = 2 sum_k beta_k c_k``, ``eq:VA-from-as``)
    with ``sum_k beta_k^2 = VA_0`` gives

    ``VA[t+1] = (VA[t] (1 + rho_g[t]) + VA_0) / 2``,
    ``h2[t] = VA[t] / (VA[t] + VE)``, ``rho_g[t] = rho_y h2[t]`` (``eq:hsq-t``, ``eq:rhog-t``),

    with ``VE`` constant. The fixed point is ``VA (1 - rho_g) = VA_0`` (``eq:VA-eq``), so
    the trajectory converges to :func:`predict_VA_eq` evaluated at
    :func:`predict_rho_g_eq`. The first step gives ``VA[1] = VA_0 (1 + rho_g[0] / 2)``
    (writeup Table ``as-recursion``). This recursion is a consequence of the writeup's
    equations rather than a displayed equation of it.

    Parameters
    ----------
    h2_0 : float
        Base-population heritability, in ``[0, 1]``.
    rho_y : float
        Phenotypic correlation between mates, fixed across generations.
    generations : int
        Number of generations of AM; the output covers ``t = 0 .. generations``.

    Returns
    -------
    AMTrajectory
        Arrays ``generation``, ``VA`` (units of ``V_Y^(0)``), ``h2``, ``rho_g``.
    """
    h2_0 = float(h2_0)
    rho_y = float(rho_y)
    generations = int(generations)
    if generations < 0:
        raise ValueError(f"generations must be >= 0, got {generations}.")
    if not 0.0 <= h2_0 <= 1.0:
        raise ValueError(f"h2_0 must lie in [0, 1], got {h2_0}.")
    VA_0 = h2_0
    VE = 1.0 - h2_0
    VA = np.empty(generations + 1)
    h2 = np.empty(generations + 1)
    rho_g = np.empty(generations + 1)
    VA[0] = VA_0
    for t in range(generations + 1):
        h2[t] = VA[t] / (VA[t] + VE) if VA[t] + VE > 0 else 0.0
        rho_g[t] = rho_y * h2[t]
        if t < generations:
            VA[t + 1] = 0.5 * (VA[t] * (1.0 + rho_g[t]) + VA_0)
    return AMTrajectory(np.arange(generations + 1), VA, h2, rho_g)
