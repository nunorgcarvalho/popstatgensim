"""The matching-variable part of the pair weight: affinity matrix and individual terms.

eq:pair-weight of mating_model.tex,

    log w_ij = z_i' B z_j - z_i' G_f z_i / 2 - z_j' G_m z_j / 2 + eta_i + eta_j - lambda_ij pi_ij,

with ``z`` the matching variables. An :class:`Affinity` is a list of :class:`AffinityTerm`
blocks; the full ``B``, ``G_f`` and ``G_m`` are block diagonal over the terms, so each term
says how mates assort on its own variables:

* :meth:`Affinity.correlation` -- standardized variables with a target mate correlation
  ``rho`` each: ``beta = rho / (1 - rho^2)``, and the individual term ``gamma = beta rho``
  (neutral: mating success does not depend on the variable, eq:neutral-scalar), ``0``
  (product only: extreme values mate more) or ``beta`` (a distance kernel: they mate less);
* :meth:`Affinity.kernel` -- a Gaussian distance kernel of width ``ell`` on raw variables
  (location coordinates, age in years): ``B = G = I / ell^2`` (eq:distance-bilinear);
* :meth:`Affinity.cross_covariance` -- a target cross-covariance ``C`` between mates'
  standardized variables, cross-trait terms included (eq:B-from-C, eq:Gamma-from-C);
* :meth:`Affinity.matrix` -- ``B``, ``G_f``, ``G_m`` given directly.

A variable is any source the mating context can read: a trait (``"edu"``) or trait component
(``"edu.A"``), ``"age"`` (years older than the generation's mean birth year), and ``"x"``,
``"y"`` (the coordinates of the adult's mating deme). Sex is not a matching variable; it is the
hard rule of the matching.
"""

from __future__ import annotations

from typing import Mapping, Sequence

import numpy as np

from ...core.spec import Spec

__all__ = ["Affinity", "AffinityTerm"]


def _mat(a, d: int, what: str) -> np.ndarray:
    m = np.asarray(a, dtype=np.float64)
    if m.ndim == 0:
        m = np.eye(d) * float(m)
    elif m.ndim == 1:
        m = np.diag(m)
    if m.shape != (d, d):
        raise ValueError(f"{what} must be ({d}, {d}), got {m.shape}")
    return m


class AffinityTerm(Spec):
    """One block of the affinity: its variables and their ``B``, ``G_f``, ``G_m``.

    Parameters
    ----------
    on : tuple of str
        The matching variables of the block (sources of the mating context).
    B : (d, d) array
        Affinity matrix: ``B[a, b]`` multiplies the female's variable ``a`` and the male's ``b``.
    gamma_f, gamma_m : (d, d) arrays
        Individual weight matrices (symmetric) of females and males.
    standardize : bool
        Standardize each variable over the generation's adults (both sexes pooled) before use.
    male_offset : tuple of float, optional
        Subtracted from the males' raw values (before standardizing): with ``on=("age",)`` and a
        kernel, ``male_offset=(2.5,)`` makes a male 2.5 years older the closest match.
    width : tuple of float, optional
        Scale on which a mate's value varies given one's own (for building candidate grids); a
        kernel's ``ell``. Filled from ``B`` when omitted.
    """

    on: tuple[str, ...]
    B: np.ndarray
    gamma_f: np.ndarray
    gamma_m: np.ndarray
    standardize: bool = False
    male_offset: tuple[float, ...] | None = None
    width: tuple[float, ...] | None = None

    def validate(self):
        d = len(self.on)
        if d == 0:
            raise ValueError("an affinity term needs at least one variable")
        for name, m in (("B", self.B), ("gamma_f", self.gamma_f), ("gamma_m", self.gamma_m)):
            if np.asarray(m).shape != (d, d):
                raise ValueError(f"{name} must be ({d}, {d}) for variables {self.on}")
        for name, m in (("gamma_f", self.gamma_f), ("gamma_m", self.gamma_m)):
            if not np.allclose(m, np.asarray(m).T):
                raise ValueError(f"{name} must be symmetric")
        if self.male_offset is not None and len(self.male_offset) != d:
            raise ValueError("male_offset needs one value per variable")
        if self.width is not None and len(self.width) != d:
            raise ValueError("width needs one value per variable")

    def widths(self) -> np.ndarray:
        """Per-variable widths (``inf`` where the variable does not localize mates)."""
        if self.width is not None:
            return np.asarray(self.width, dtype=np.float64)
        b = np.diag(np.asarray(self.B))
        with np.errstate(divide="ignore"):
            return np.where(b > 0, 1.0 / np.sqrt(np.maximum(b, 1e-300)), np.inf)


class Affinity(Spec):
    """The matching-variable part of the pair weight, as a list of blocks (module docstring)."""

    terms: tuple[AffinityTerm, ...] = ()

    # -- constructors --------------------------------------------------------------------------

    @classmethod
    def correlation(cls, rho: float | Mapping[str, float], on: str | Sequence[str] | None = None,
                    gamma: str | float = "neutral") -> "Affinity":
        """Target mate correlations on standardized variables, one per variable.

        ``Affinity.correlation({"edu": 0.4, "age": 0.9})`` or ``Affinity.correlation(0.4, "edu")``.
        ``gamma``: ``"neutral"`` (default, ``beta rho``), ``"product"`` (0), ``"kernel"``
        (``beta``) or a number (the same for every variable). The correlations are reached
        exactly by normal variables in a large market at the neutral term; others shift them.
        """
        if isinstance(rho, Mapping):
            names = tuple(rho)
            r = np.array([float(rho[k]) for k in names])
        else:
            if on is None:
                raise ValueError("give on= with a scalar rho")
            names = (on,) if isinstance(on, str) else tuple(on)
            r = np.full(len(names), float(rho))
        if np.any(np.abs(r) >= 1):
            raise ValueError("mate correlations must lie in (-1, 1)")
        beta = r / (1 - r ** 2)
        if gamma == "neutral":
            g = beta * r
        elif gamma == "product":
            g = np.zeros_like(beta)
        elif gamma == "kernel":
            g = beta.copy()
        elif isinstance(gamma, (int, float)):
            g = np.full_like(beta, float(gamma))
        else:
            raise ValueError(f"gamma must be 'neutral', 'product', 'kernel' or a number, got {gamma!r}")
        return cls(terms=(AffinityTerm(on=names, B=np.diag(beta), gamma_f=np.diag(g),
                                       gamma_m=np.diag(g), standardize=True),))

    @classmethod
    def kernel(cls, on: str | Sequence[str], width: float,
               male_offset: float | Sequence[float] | None = None) -> "Affinity":
        """Gaussian distance kernel ``exp(-|z_i - z_j|^2 / (2 width^2))`` on raw variables."""
        names = (on,) if isinstance(on, str) else tuple(on)
        d = len(names)
        ell = float(width)
        if ell <= 0:
            raise ValueError("width must be > 0")
        k = np.eye(d) / ell ** 2
        off = None
        if male_offset is not None:
            off = tuple(np.broadcast_to(np.asarray(male_offset, dtype=float), (d,)).tolist())
        return cls(terms=(AffinityTerm(on=names, B=k, gamma_f=k, gamma_m=k, standardize=False,
                                       male_offset=off, width=(ell,) * d),))

    @classmethod
    def cross_covariance(cls, on: Sequence[str], C, sigma_f=None, sigma_m=None) -> "Affinity":
        """Target cross-covariance ``C`` (female rows, male columns) of standardized variables,
        at the neutral individual terms (eq:B-from-C, eq:Gamma-from-C)."""
        names = tuple(on)
        d = len(names)
        C = _mat(C, d, "C")
        Sf = np.eye(d) if sigma_f is None else _mat(sigma_f, d, "sigma_f")
        Sm = np.eye(d) if sigma_m is None else _mat(sigma_m, d, "sigma_m")
        iSf, iSm = np.linalg.inv(Sf), np.linalg.inv(Sm)
        B = iSf @ C @ np.linalg.inv(Sm - C.T @ iSf @ C)
        Gf = np.linalg.inv(Sf - C @ iSm @ C.T) - iSf
        Gm = np.linalg.inv(Sm - C.T @ iSf @ C) - iSm
        Gf, Gm = 0.5 * (Gf + Gf.T), 0.5 * (Gm + Gm.T)
        return cls(terms=(AffinityTerm(on=names, B=B, gamma_f=Gf, gamma_m=Gm, standardize=True),))

    @classmethod
    def matrix(cls, on: Sequence[str] | str, B, gamma_f=None, gamma_m=None,
               standardize: bool = False, male_offset=None, width=None) -> "Affinity":
        """A block given by its matrices (``gamma_*`` default to zero; a scalar or a vector is a
        multiple of the identity or a diagonal)."""
        names = (on,) if isinstance(on, str) else tuple(on)
        d = len(names)
        z = np.zeros((d, d))
        off = None if male_offset is None else tuple(
            np.broadcast_to(np.asarray(male_offset, dtype=float), (d,)).tolist())
        wd = None if width is None else tuple(
            np.broadcast_to(np.asarray(width, dtype=float), (d,)).tolist())
        return cls(terms=(AffinityTerm(
            on=names, B=_mat(B, d, "B"),
            gamma_f=z if gamma_f is None else _mat(gamma_f, d, "gamma_f"),
            gamma_m=z if gamma_m is None else _mat(gamma_m, d, "gamma_m"),
            standardize=standardize, male_offset=off, width=wd),))

    def __add__(self, other: "Affinity") -> "Affinity":
        if not isinstance(other, Affinity):
            return NotImplemented
        return Affinity(terms=self.terms + other.terms)

    # -- assembled form ------------------------------------------------------------------------

    @property
    def variables(self) -> tuple[str, ...]:
        """Every variable read, in block order (a name may repeat across blocks)."""
        return tuple(v for t in self.terms for v in t.on)

    @property
    def dim(self) -> int:
        return len(self.variables)

    def matrices(self) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Block-diagonal ``B``, ``G_f``, ``G_m``."""
        D = self.dim
        B, Gf, Gm = np.zeros((D, D)), np.zeros((D, D)), np.zeros((D, D))
        s = 0
        for t in self.terms:
            d = len(t.on)
            B[s:s + d, s:s + d] = t.B
            Gf[s:s + d, s:s + d] = t.gamma_f
            Gm[s:s + d, s:s + d] = t.gamma_m
            s += d
        return B, Gf, Gm

    def widths(self) -> np.ndarray:
        return np.concatenate([t.widths() for t in self.terms]) if self.terms else np.zeros(0)

    def values(self, read, sex: np.ndarray) -> np.ndarray:
        """(n, D) matching variables: ``read(name)`` gives a variable's raw (n,) values."""
        sex = np.asarray(sex)
        cols = []
        cache: dict[str, np.ndarray] = {}
        for t in self.terms:
            for k, name in enumerate(t.on):
                if name not in cache:
                    cache[name] = np.asarray(read(name), dtype=np.float64)
                v = cache[name].copy()
                if t.male_offset is not None:
                    v = v - np.where(sex == 1, t.male_offset[k], 0.0)
                if t.standardize:
                    sd = v.std()
                    v = (v - v.mean()) / (sd if sd > 0 else 1.0)
                cols.append(v)
        if not cols:
            return np.zeros((sex.size, 0))
        return np.column_stack(cols)
