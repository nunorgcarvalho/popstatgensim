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
from typing import TYPE_CHECKING

import numpy as np

from ...core.spec import Spec

if TYPE_CHECKING:  # pragma: no cover
    from ..engine import Evaluation

__all__ = ["Component", "VarComponent", "parse_ref", "check_name", "RESERVED_NAMES",
           "LIABILITY"]

_NAME = re.compile(r"^[A-Za-z_][A-Za-z0-9_\-]*$")

#: Name under which a linked trait's latent value (the sum of its components) is stored.
LIABILITY = "liability"
#: Component names the engine and the truth report use themselves.
RESERVED_NAMES = (LIABILITY, "A_total", "D_total", "y")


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


def _flat(ref: str) -> str:
    return ref.replace(".", "_")


class Component(Spec, abstract=True):
    """Base of every trait component.

    Parameters
    ----------
    name : str or None
        Unique within the trait. ``None`` gives the kind's default name (``"A"``, ``"E"``,
        ``"C_sibship"``, ...), which is then stored in the field.
    """

    name: str | None = None

    def validate(self):
        if self.name is None:
            object.__setattr__(self, "name", self.default_name())
        check_name(self.name, "component name")
        if self.name in RESERVED_NAMES:
            raise ValueError(f"component name {self.name!r} is reserved "
                             f"({', '.join(map(repr, RESERVED_NAMES))})")

    # --- interface -----------------------------------------------------------------------------

    def default_name(self) -> str:
        """The name used when ``name`` is not given."""
        raise NotImplementedError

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
