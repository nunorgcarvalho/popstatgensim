"""Registered functions: quantities the algebra cannot express (integration design, section 3.7).

A registered function is requested by name like a statistic, with options as keywords::

    M_e(; trait=y)
    mean_ld_score(; sites=sample(200))

It is ``fn(ctx, args, **options)`` returning an `Estimate`, or a dict ``label -> Estimate``
(the measurement is then indexed by ``index``). ``cost="heavy"`` marks estimators (section 3.7;
they join this registry later).

Site-level sums over the effects of ``g`` are algebra (``sum(beta_std**4; over=sites)``, see
`quantities.site`); the functions registered there are what the algebra cannot say as one
statistic (``M_e`` is a ratio of two sums) or must not materialize (``D_matrix``).
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass

__all__ = ["Function", "FUNCTIONS", "quantity", "function_names"]


@dataclass(frozen=True)
class Function:
    name: str
    fn: Callable
    units: str = "cohort"
    needs: tuple[str, ...] = ()
    cost: str = "light"
    index: str = "component"
    doc: str = ""


#: Every registered function, by name.
FUNCTIONS: dict[str, Function] = {}


def quantity(name: str, *, units: str = "cohort", needs: tuple[str, ...] = (),
             cost: str = "light", index: str = "component"):
    """Register a function quantity (see the module notes)."""
    if cost not in ("light", "heavy"):
        raise ValueError("cost is 'light' or 'heavy'")

    def deco(fn: Callable) -> Callable:
        if name in FUNCTIONS:
            raise ValueError(f"quantity {name!r} is already registered")
        FUNCTIONS[name] = Function(name, fn, units, tuple(needs), cost, index,
                                   (fn.__doc__ or "").strip())
        return fn

    return deco


def function_names() -> list[str]:
    return list(FUNCTIONS)
