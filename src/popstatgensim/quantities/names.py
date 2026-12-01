"""Reserved names: what a component (or any user-chosen name) may not be called.

A component's value is addressed by its name inside a request (integration design, section 3.2),
so a component named like a registered variable, a registered function, a statistic or an
expression function would shadow or be shadowed by it. The spec layer asks `reserved_name` (the
``complete`` step refuses a clash and names it); psgs's default component names are the lowercase
kind (``additive``, ``noise``, ``dominance``), which are not reserved.
"""

from __future__ import annotations

from .grammar import FUNCTIONS as _EXPRESSION_FUNCTIONS
from .grammar import SITE_REDUCTIONS, STATISTICS
from .origins import lookup
from .registry import FUNCTIONS

__all__ = ["reserved_name", "is_reserved_name"]


def reserved_name(name: str) -> str | None:
    """What ``name`` is reserved as, or None when it is free: ``"variable"`` (a registered
    variable, or an origin template of one: ``x_u``, ``Theta_uv``), ``"function"`` (a registered
    function or estimator), ``"statistic"`` (``mean``, ``max``, ``each``, ...) or
    ``"expression function"`` (``log``, ``sum_sites``, ...)."""
    name = str(name)
    if lookup(name) is not None:
        return "variable"
    if name in FUNCTIONS:
        return "function"
    if name in STATISTICS:
        return "statistic"
    if name in _EXPRESSION_FUNCTIONS or name in SITE_REDUCTIONS:
        return "expression function"
    return None


def is_reserved_name(name: str) -> bool:
    """Whether ``name`` is a registered variable or function, a statistic or an expression
    function (see `reserved_name` for which)."""
    return reserved_name(name) is not None
