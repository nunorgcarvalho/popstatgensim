"""The base of trait components: names, references to other values, the evaluation interface.

A trait is a sum of named components evaluated in declaration order (design section 7.1). Every
component is a :class:`~popstatgensim.core.Spec` that also carries its own formula, as an
``evaluate(ev)`` method returning one float64 value per individual of the generation being
evaluated. ``ev`` is the engine's per-(generation, component) view (see
:class:`popstatgensim.traits.engine.Evaluation`): it reads earlier values, parents' values,
genetic values, random streams and frozen parameters, and records diagnostics.

References
----------
Components that read other values name them with a *reference*:

- ``"trait"``: the observed value ``y`` of a trait;
- ``"trait.component"``: one component of a trait (also ``"trait.liability"``, the latent value
  of a trait with a link).

A bare name is always a trait. To read an earlier component of the same trait, write
``"<this trait>.<component>"``.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import TYPE_CHECKING

import numpy as np

from ...core.spec import Spec

if TYPE_CHECKING:  # pragma: no cover
    from ..engine import Evaluation

__all__ = ["Component", "VarComponent", "Tags", "parse_ref", "check_name", "RESERVED_NAMES",
           "LIABILITY", "READS", "ROLES", "g_components"]

_NAME = re.compile(r"^[A-Za-z_][A-Za-z0-9_\-]*$")

#: Name under which a linked trait's latent value (the sum of its components) is stored.
LIABILITY = "liability"
#: Component names the engine and the truth report use themselves.
RESERVED_NAMES = (LIABILITY, "g", "g_add", "e", "D_total", "y")


def check_name(name: str, what: str) -> str:
    """Validate a trait or component name: letters, digits, ``_`` and ``-``, no dots."""
    if not isinstance(name, str) or not _NAME.match(name):
        raise ValueError(f"{what} {name!r} is not a valid name: use letters, digits, '_' and "
                         "'-', starting with a letter or '_' (no dots; dots separate "
                         "'trait.component')")
    return name


def parse_ref(ref: str) -> tuple[str, str | None]:
    """Split a reference into ``(trait, component)``; ``component`` is None for a trait's ``y``."""
    if not isinstance(ref, str) or not ref:
        raise ValueError(f"a reference must be 'trait' or 'trait.component', got {ref!r}")
    parts = ref.split(".")
    if len(parts) > 2:
        raise ValueError(f"reference {ref!r} has more than one dot; use 'trait' or "
                         "'trait.component'")
    check_name(parts[0], f"trait in reference {ref!r}:")
    if len(parts) == 2:
        check_name(parts[1], f"component in reference {ref!r}:")
        return parts[0], parts[1]
    return parts[0], None


#: What a component can read (``Tags.reads``): the individual's own or the parents' genotype, the
#: individual's own or the parents' earlier values, a group label's shared draw, the deme, an
#: individual attribute column, or a fresh random draw.
READS = frozenset({"own_genotype", "parental_genotype", "own_value", "parental_value", "group",
                   "deme", "attribute", "noise"})
#: ``Tags.role``: ``"genetic"`` and ``"environmental"`` components carry their own kind of
#: information; a ``"relational"`` component (``Transmission``, ``Causal``, ``Interaction``) only
#: passes on or combines what the values it reads carry, so its role is resolved from them.
ROLES = ("genetic", "environmental", "relational")


@dataclass(frozen=True)
class Tags:
    """What a component declares about itself, for the structural predicates (design 4.2).

    Attributes
    ----------
    role : {"genetic", "environmental", "relational"}
    reads : frozenset of str
        A subset of :data:`READS`.
    linear_in_genotype : bool
        False for a component that is a nonlinear function of the genotype it reads, or (for a
        relational one) of its inputs.
    is_interaction : bool
        The component is a product of two inputs.
    in_g : bool
        The component is a function of the individual's own genotype only, so it is summed into
        the value label ``g`` (D-0038: additive, dominance and, resolved from its inputs, a
        gene-by-gene interaction); the label ``e`` is the rest, ``e = y - g``. This is the static
        declaration: a relational component (``Interaction``, ``Causal``) declares False here and
        is resolved from what it reads by :func:`g_components`.
    attributes : tuple of str
        Individual attribute columns the component reads (``"sex"``, ...); ``deme`` is not one.
    """

    role: str
    reads: frozenset
    linear_in_genotype: bool = True
    is_interaction: bool = False
    in_g: bool = False
    attributes: tuple = ()

    def __post_init__(self):
        if self.role not in ROLES:
            raise ValueError(f"role must be one of {ROLES}, got {self.role!r}")
        if not self.reads <= READS:
            raise ValueError(f"unknown reads {sorted(self.reads - READS)}")


def g_components(traits, links=None) -> set[tuple[str, str]]:
    """The ``(trait, component)`` pairs that are functions of the own genotype only (``in_g``).

    ``traits`` maps a trait name to its list of components; ``links`` (optional) maps a trait
    name to its link or None. A component is in ``g`` when its
    tags say ``in_g`` (``Additive``, ``Dominance``), or when it is relational and every value it
    reads is one of this individual's own (not a parent's) in ``g``: a ``Causal`` on such a value
    or an ``Interaction`` of two of them (gene-by-gene interaction). A reference to a whole trait
    counts only when the trait has no link and all its components are in ``g``. Everything
    environmental or reading a relative (``ParentalGenetic``, ``Transmission``, ``Group``,
    ``Field``, ``Covariate``, ``Noise``) stays out, as does a gene-by-environment interaction.
    """
    comps = {(t, c.name): c for t, cs in traits.items() for c in cs}
    out = {k for k, c in comps.items() if c.tags().in_g}
    changed = True
    while changed:
        changed = False
        for k, c in comps.items():
            if k in out or c.tags().role != "relational":
                continue
            refs = c.references()
            if not refs or any(when != "now" for _, when in refs):
                continue
            ok = True
            for ref, _ in refs:
                t, cn = parse_ref(ref)
                if t not in traits:
                    ok = False
                elif cn is None:
                    ok = (not (links or {}).get(t) and bool(traits[t])
                          and all((t, x.name) in out for x in traits[t]))
                elif cn == LIABILITY:
                    ok = all((t, x.name) in out for x in traits[t])
                else:
                    ok = (t, cn) in out
                if not ok:
                    break
            if ok:
                out.add(k)
                changed = True
    return out


def _flat(ref: str) -> str:
    return ref.replace(".", "_")


class Component(Spec, abstract=True):
    """Base of every trait component.

    Parameters
    ----------
    name : str or None
        Unique within the trait. ``None`` gives the kind's default name (``"additive"``,
        ``"noise"``, ``"group_sibship"``, ...), which is then stored in the field.
    """

    name: str | None = None

    #: Declarations read by :meth:`tags`; a component whose tags depend on its parameters
    #: overrides :meth:`tags`. Named predicates are written against tags, never class names.
    role = "environmental"
    reads = frozenset()
    linear_in_genotype = True
    is_interaction = False
    in_g = False

    def validate(self):
        if self.name is None:
            object.__setattr__(self, "name", self.default_name())
        check_name(self.name, "component name")
        if self.name in RESERVED_NAMES:
            raise ValueError(f"component name {self.name!r} is reserved "
                             f"({', '.join(map(repr, RESERVED_NAMES))})")
        from ...quantities.names import reserved_name      # lazy: quantities reads the traits
        what = reserved_name(self.name)
        if what is not None:
            raise ValueError(f"component name {self.name!r} is a registered {what}, so a request "
                             f"could not tell the component from it; choose another name (the "
                             f"default is the lowercase kind, e.g. 'additive' or 'noise')")

    # --- interface -----------------------------------------------------------------------------

    def default_name(self) -> str:
        """The name used when ``name`` is not given."""
        raise NotImplementedError

    def tags(self) -> Tags:
        """What this component is: role, what it reads, linearity, interaction (see :class:`Tags`)."""
        return Tags(role=self.role, reads=frozenset(self.reads),
                    linear_in_genotype=self.linear_in_genotype,
                    is_interaction=self.is_interaction, in_g=self.in_g)

    def references(self) -> list[tuple[str, str]]:
        """Values this component reads, as ``(reference, when)`` pairs.

        ``when`` is ``"now"`` for a value of the same individual in the same generation (it
        must be declared earlier) or ``"parents"`` for a value of the parents (any trait).
        """
        return []

    def evaluate(self, ev: "Evaluation") -> np.ndarray:
        """Values of this component for the individuals of ``ev``'s generation, (n,) float64."""
        raise NotImplementedError

    # --- helpers -------------------------------------------------------------------------------

    def replace(self, **changes) -> "Component":
        """Copy with some fields changed; a defaulted name follows the new parameters."""
        if "name" not in changes and self.name == self.default_name():
            changes["name"] = None
        return super().replace(**changes)


class VarComponent(Component, abstract=True):
    """A component with a target variance ``var``, which ``pin=True`` enforces exactly.

    Parameters
    ----------
    pin : bool
        Rescale the component to exactly ``var`` (after centering) in every generation, the
        alpha's ``force_var``. Off by default: the variance is an outcome. The engine records
        the factor it applied, and the truth report lists pinned components.
    """

    pin: bool = False
