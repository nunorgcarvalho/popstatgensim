"""Components that are functions of values already in the population (design section 7.1).

=================== ====================================================== ====================
component           value for individual i                                 parameters
=================== ====================================================== ====================
``Transmission``    coef x value of ``source`` in i's parents: their mean   source, coef,
                    (``relation="parents"``; ``reduce="sum"`` sums), or     relation, reduce
                    the mother's / father's value
``Causal``          coef x value of ``source`` for i (same generation)     source, coef
``Covariate``       coef x attribute column of i (``"sex"``, ``"deme"``,   attr, coef,
                    any ``attrs`` key), optionally standardized             standardize
``Interaction``     coef x z_a(i) x z_b(i), z the standardized values of   a, b, coef
                    two earlier traits or components
=================== ====================================================== ====================

Standardization (``Covariate(standardize=True)``, ``Interaction``) subtracts a mean and divides
by a standard deviation that are measured in the first generation evaluated in which the
standard deviation is positive and then frozen, like every other parameter of the trait: the
inputs' later changes in variance (assortative mating, drift) pass through to the component.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Literal

import numpy as np

from .base import Component, Tags, _flat, parse_ref

if TYPE_CHECKING:  # pragma: no cover
    from ..engine import Evaluation

__all__ = ["Transmission", "Causal", "Covariate", "Interaction"]


def _standardize(ev: "Evaluation", key: str, columns: list[np.ndarray]) -> list[np.ndarray] | None:
    """Standardize ``columns`` with means and SDs frozen in the first generation all are > 0.

    Returns None (and records a deferral) while some column has zero variance.
    """
    frozen = ev.frozen(key)
    if frozen is None:
        sds = [float(np.std(c)) for c in columns]
        if min(sds) <= 0:
            ev.record("deferred", f"{key}: an input has zero variance in this generation")
            return None
        frozen = ev.freeze(key, [[float(np.mean(c)), sd] for c, sd in zip(columns, sds)])
    return [(c - mu) / sd for c, (mu, sd) in zip(columns, frozen)]


class Transmission(Component, kind="transmission"):
    """Vertical transmission: ``coef`` times the parents' value of ``source``.

    Parameters
    ----------
    source : str
        ``"trait"`` (its observed value) or ``"trait.component"``, of any trait (the parents'
        generation is complete), including this one.
    coef : float
    relation : {"parents", "mother", "father"}
    reduce : {"mean", "sum"}
        For ``relation="parents"``: mean or sum over the parents with a value.

    Notes
    -----
    As in the alpha, a parent whose value is undefined (NaN) is left out of the mean, and an
    individual with no parent value gets 0. Founders have no parents: they get 0 and the
    engine records it; a parent with an undefined value is recorded separately.
    """

    source: str
    coef: float
    relation: Literal["parents", "mother", "father"] = "parents"
    reduce: Literal["mean", "sum"] = "mean"

    needs_parents = True
    role = "relational"
    reads = frozenset({"parental_value"})

    def validate(self):
        parse_ref(self.source)
        if self.reduce != "mean" and self.relation != "parents":
            raise ValueError("reduce applies only to relation='parents'")

    def default_name(self) -> str:
        return {"parents": "transmission", "mother": "transmission_mother",
                "father": "transmission_father"}[self.relation]

    def references(self):
        return [(self.source, "parents")]

    def evaluate(self, ev: "Evaluation") -> np.ndarray:
        mother, father = ev.read_parents(self.source)        # NaN where no parent or no value
        if self.relation == "parents":
            both = np.stack([mother, father])
            have = ~np.isnan(both)
            total = np.where(have, both, 0.0).sum(axis=0)
            k = have.sum(axis=0)
            x = total if self.reduce == "sum" else np.divide(total, k, out=np.zeros_like(total),
                                                              where=k > 0)
            missing = ev.has_parents & (k < 2)
        else:
            v = mother if self.relation == "mother" else father
            x = np.where(np.isnan(v), 0.0, v)
            missing = ev.has_parents & np.isnan(v)
        ev.record_no_parents()
        if missing.any():
            ev.record("missing_parent_values", int(missing.sum()))
        return self.coef * x


class Causal(Component, kind="causal"):
    """``coef`` times ``source`` of the same individual: an earlier trait or component."""

    source: str
    coef: float

    role = "relational"
    reads = frozenset({"own_value"})

    def validate(self):
        parse_ref(self.source)

    def default_name(self) -> str:
        return f"causal_{_flat(self.source)}"

    def references(self):
        return [(self.source, "now")]

    def evaluate(self, ev: "Evaluation") -> np.ndarray:
        return self.coef * ev.read(self.source)


class Covariate(Component, kind="covariate"):
    """``coef`` times an individual attribute column.

    Parameters
    ----------
    attr : str
        ``"sex"`` (0 female, 1 male), ``"deme"``, or a key of ``Individuals.attrs``.
    coef : float
    standardize : bool
        Standardize the column with a mean and SD frozen in the first generation evaluated
        (see the module notes).
    """

    attr: str
    coef: float
    standardize: bool = False

    def tags(self) -> Tags:
        if self.attr == "deme":
            return Tags(role="environmental", reads=frozenset({"deme"}))
        return Tags(role="environmental", reads=frozenset({"attribute"}), attributes=(self.attr,))

    def default_name(self) -> str:
        return f"covariate_{self.attr}"

    def evaluate(self, ev: "Evaluation") -> np.ndarray:
        x = ev.attribute(self.attr)
        if self.standardize:
            z = _standardize(ev, "standardization", [x])
            if z is None:
                return np.zeros(ev.n)
            x = z[0]
        return self.coef * x


class Interaction(Component, kind="interaction"):
    """``coef`` times the product of two standardized earlier traits or components.

    Parameters
    ----------
    a, b : str
        References (``"trait"`` or ``"trait.component"``) declared before this component.
    coef : float

    Notes
    -----
    The two inputs are standardized with means and SDs frozen in the first generation in
    which both vary (until then the component is 0 and a deferral is recorded).
    """

    a: str
    b: str
    coef: float

    role = "relational"
    reads = frozenset({"own_value"})
    linear_in_genotype = False
    is_interaction = True

    def validate(self):
        parse_ref(self.a)
        parse_ref(self.b)

    def default_name(self) -> str:
        return f"{_flat(self.a)}_x_{_flat(self.b)}"

    def references(self):
        return [(self.a, "now"), (self.b, "now")]

    def evaluate(self, ev: "Evaluation") -> np.ndarray:
        z = _standardize(ev, "standardization", [ev.read(self.a), ev.read(self.b)])
        if z is None:
            return np.zeros(ev.n)
        return self.coef * z[0] * z[1]
