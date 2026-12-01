"""Environmental components: ``Group``, ``Field``, ``Noise`` (design section 7.1).

=========== ================================================================ ===================
component   value for individual i                                           parameters
=========== ================================================================ ===================
``Group``   sqrt(var) z_k, one N(0, 1) draw z_k per group label k = k(i),    by, var,
            shared by the group's members (0 for individuals with no label); corr_with, r
            with ``corr_with``: lam (m_k - mu0) + tau z_k (see below)
``Field``   f(c_i), f a smooth stationary random function of position with   var, scale, on
            Var f = var and Corr(f(c), f(c')) = exp(-|c - c'|^2 / (2 scale^2)),
            c_i the coordinates of i's deme or i's coordinate attributes
``Noise``   sqrt(var) e_i, e_i ~ N(0, 1) independent                         var
=========== ================================================================ ===================

Groups
------
Family groups (``by="sibship"``, ``"mother"``, ``"father"``) exist within one generation and get
fresh draws every generation, from stream ``group:<trait>.<component>`` keyed by the generation,
one draw per family in the order of the family key (the (mother, father) pair, or the parent's
global index). They are defined by parents, so founders have no family: they get 0 and the
engine records it (the alpha's sibship effect was also 0 in the founders).

Persistent groups (``by="deme"`` or an integer attribute) keep their value: label ``k``'s draw is
a pure function of ``k`` (stream ``group_label:<trait>.<component>`` keyed by ``k // 1024``, entry
``k % 1024``), made the first time ``k`` is seen and kept by the realized architecture. It does
not depend on evaluation order, on which generation first saw the label, or on other labels.
Labels must be integers >= 0; -1 or NaN means no label (value 0).

Gene-environment correlation (``corr_with``, ``r``): the group effect loads on the group mean
``m_k`` of an earlier trait or component in the current generation,

    u_i = lam (m_k(i) - mu0) + tau z_k(i),

with ``lam = r sqrt(var / V_m)``, ``tau = sqrt(var (1 - r^2))`` and ``mu0``, ``V_m`` the mean
and variance of ``m_k(i)`` over labeled individuals in the first generation evaluated where
``V_m > 0``; then frozen. So in that generation ``Var(u) = var`` in expectation and ``r`` is the
correlation, across individuals, between the group effect and the group mean of the reference
(the individual-level correlation with the reference itself is ``r sqrt(V_m / V_c)``, which the
truth report gives). Later the loading stays fixed and the realized correlation is an outcome.

Fields
------
Random Fourier features: ``f(c) = sqrt(2 var / F) sum_k w_k cos(omega_k . c + phi_k)`` with
``w_k ~ N(0, 1)``, ``omega_k ~ N(0, I / scale^2)``, ``phi_k ~ U(0, 2 pi)`` drawn once at
realization (stream ``field:<trait>.<component>``), so the field is a fixed function of position
across generations. Over draws of the features, ``E f = 0``, ``Var f(c) = var`` and the
correlation is the squared-exponential kernel above; ``F = n_features`` sets how close to
Gaussian it is.
"""

from __future__ import annotations

import math
from typing import TYPE_CHECKING

import numpy as np

from .base import Tags, VarComponent, check_name, parse_ref

if TYPE_CHECKING:  # pragma: no cover
    from ..engine import Evaluation

__all__ = ["Group", "Field", "Noise", "FAMILY_GROUPS"]

#: Groups defined by parents, redrawn every generation.
FAMILY_GROUPS = ("sibship", "mother", "father")


def _check_var(var: float) -> None:
    if not (var >= 0 and math.isfinite(var)):
        raise ValueError(f"var must be finite and >= 0, got {var}")


class Group(VarComponent, kind="group"):
    """A shared N(0, ``var``) effect per group label.

    Parameters
    ----------
    by : str
        ``"sibship"`` (full siblings: same mother and father), ``"mother"``, ``"father"``,
        ``"deme"``, or the name of an integer attribute column.
    var : float
    corr_with : str, optional
        Reference (``"trait"`` or ``"trait.component"``) declared before this component; the
        group effect then loads on its group mean (gene-environment correlation).
    r : float
        Correlation between the group effect and the group mean of ``corr_with`` (see the
        module notes).
    pin : bool
    """

    by: str
    var: float
    corr_with: str | None = None
    r: float = 0.0

    def validate(self):
        _check_var(self.var)
        check_name(self.by, "Group.by")
        if not -1.0 <= self.r <= 1.0:
            raise ValueError(f"r must be in [-1, 1], got {self.r}")
        if self.corr_with is None and self.r != 0.0:
            raise ValueError("r needs corr_with (the reference the group effect loads on)")
        if self.corr_with is not None:
            parse_ref(self.corr_with)

    def tags(self) -> Tags:
        reads = {"group"}
        if self.by == "deme":
            reads.add("deme")
        elif self.by not in FAMILY_GROUPS:
            reads.add("attribute")
        if self.corr_with is not None:
            reads.add("own_value")           # loads on the group mean of an earlier value
        attrs = () if self.by == "deme" or self.by in FAMILY_GROUPS else (self.by,)
        return Tags(role="environmental", reads=frozenset(reads), attributes=attrs)

    @property
    def persistent(self) -> bool:
        """True for deme and attribute groups (one stored draw per label)."""
        return self.by not in FAMILY_GROUPS

    def default_name(self) -> str:
        return f"group_{self.by}"

    def references(self):
        return [] if self.corr_with is None else [(self.corr_with, "now")]

    def evaluate(self, ev: "Evaluation") -> np.ndarray:
        labels = ev.group_labels(self.by)             # (n,) int64, -1 = no group
        z = ev.group_draws(labels, persistent=self.persistent)
        if self.corr_with is None:
            return math.sqrt(self.var) * z
        has = labels >= 0
        c = ev.read(self.corr_with)
        _, inv, counts = np.unique(labels[has], return_inverse=True, return_counts=True)
        m = np.zeros(ev.n)
        m[has] = (np.bincount(inv, weights=c[has]) / counts)[inv]   # group mean of the reference
        loading = ev.frozen("loading")
        if loading is None:
            mu0 = float(c[has].mean()) if has.any() else 0.0
            v_m = float(np.mean((m[has] - mu0) ** 2)) if has.any() else 0.0
            if v_m <= 0:
                ev.record("deferred", "loading: the reference has no between-group variance")
                return math.sqrt(self.var) * z
            lam = self.r * math.sqrt(self.var / v_m)
            tau = math.sqrt(self.var * (1.0 - self.r ** 2))
            loading = ev.freeze("loading", {"lam": lam, "tau": tau, "mu0": mu0, "v_m": v_m})
        u = loading["lam"] * (m - loading["mu0"]) + loading["tau"] * z
        return np.where(has, u, 0.0)


class Field(VarComponent, kind="field"):
    """A smooth random function of position with variance ``var`` and length scale ``scale``.

    Parameters
    ----------
    var : float
    scale : float
        Correlation length: ``Corr(f(c), f(c')) = exp(-|c - c'|^2 / (2 scale^2))``.
    on : str or tuple of str
        ``"deme"``: the coordinates of each individual's deme, from the ``(D, 2)`` array given
        to ``Architecture.realize(coords=...)``. Otherwise one or more attribute names giving
        per-individual coordinates (e.g. ``("x", "y")``).
    n_features : int
        Number of random Fourier features.
    pin : bool
    """

    var: float
    scale: float
    on: str | tuple[str, ...] = "deme"
    n_features: int = 256

    def validate(self):
        _check_var(self.var)
        if not (self.scale > 0 and math.isfinite(self.scale)):
            raise ValueError(f"scale must be finite and > 0, got {self.scale}")
        if self.n_features < 1:
            raise ValueError(f"n_features must be >= 1, got {self.n_features}")
        names = (self.on,) if isinstance(self.on, str) else self.on
        if not names:
            raise ValueError("on needs at least one coordinate attribute")
        for name in names:
            check_name(name, "Field.on")
        if not isinstance(self.on, str) and "deme" in self.on:
            raise ValueError("on='deme' uses the deme coordinates and cannot be mixed with attributes")

    def tags(self) -> Tags:
        attrs = self.attributes
        return Tags(role="environmental", reads=frozenset({"deme"} if attrs is None else {"attribute"}),
                    attributes=attrs or ())

    @property
    def attributes(self) -> tuple[str, ...] | None:
        """Coordinate attribute names, or None for deme coordinates."""
        if self.on == "deme":
            return None
        return (self.on,) if isinstance(self.on, str) else tuple(self.on)

    def default_name(self) -> str:
        return "field" if self.on == "deme" else "field_" + "_".join(self.attributes)

    def draw_features(self, rng: np.random.Generator, dim: int) -> dict[str, np.ndarray]:
        """Random Fourier features of the squared-exponential kernel (drawn once)."""
        f = self.n_features
        return {"omega": rng.standard_normal((f, dim)) / self.scale,
                "phi": rng.uniform(0.0, 2.0 * math.pi, f),
                "w": rng.standard_normal(f)}

    def function(self, features: dict[str, np.ndarray], coords: np.ndarray) -> np.ndarray:
        """``f`` at each row of ``coords`` (k, dim)."""
        phase = coords @ features["omega"].T + features["phi"]
        return math.sqrt(2.0 * self.var / self.n_features) * (np.cos(phase) @ features["w"])

    def evaluate(self, ev: "Evaluation") -> np.ndarray:
        coords = ev.coordinates(self.attributes)          # (n, dim)
        uniq, inv = np.unique(coords, axis=0, return_inverse=True)
        return self.function(ev.field_features(), uniq)[inv.reshape(-1)]


class Noise(VarComponent, kind="noise"):
    """Independent N(0, ``var``) per individual and generation (stream ``noise:<trait>.<name>``)."""

    var: float

    reads = frozenset({"noise"})

    def validate(self):
        _check_var(self.var)

    def default_name(self) -> str:
        return "noise"

    def evaluate(self, ev: "Evaluation") -> np.ndarray:
        return math.sqrt(self.var) * ev.rng("noise", ev.generation).standard_normal(ev.n)
