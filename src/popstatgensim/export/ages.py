"""Ages and birth dates of exported samples, and the per-individual age-at-measurement hook.

A real release gives each measurement its own age (UK Biobank: age at each assessment visit; All of
Us: the measurement date against the birth date; FinnGen: ``HEIGHT_AGE``, ``BL_AGE``, ...). The
exporter's default is the simplest model consistent with a cross-sectional cohort: everybody is
measured in the layout's **reference year**, so ``age = reference_year - year_of_birth`` (UK
Biobank-like presets use 2010; all other presets' years are unverified placeholders).

**The age hook** is the extension point for anything richer (enrollment calendars, visit
schedules, repeat measurements). It is a function

::

    def my_ages(ctx, *, reference_year: int) -> numpy.ndarray:    # (ctx.n,) float, years
        ...

given as a ``"package.module:function"`` string in the ``age_hook`` option of the outputs that use
ages (the ``table`` writer's ``age`` source, ``omop.measurement``), or ``None`` for the default
`reference_year_age`. It sees the whole `ExportContext` (birth years, sexes, cohort, named random
streams via ``ctx.rng``) and returns one age in years per exported sample, in cohort order, NaN
where unknown. It must be a pure function of ``ctx`` and ``reference_year`` (draw randomness only
from ``ctx.rng``), so an export stays a function of cohort, layout and seed. Nothing beyond this
hook is implemented: no preset ships a non-default hook.
"""

from __future__ import annotations

import importlib
from collections.abc import Callable

import numpy as np

__all__ = ["reference_year_age", "resolve_age_hook", "ages_at_measurement", "birth_dates"]

AgeHook = Callable[..., np.ndarray]


def reference_year_age(ctx, *, reference_year: int) -> np.ndarray:
    """The default age hook: ``reference_year`` minus the year of birth, as floats."""
    return float(reference_year) - ctx.birth_years.astype(np.float64)


def resolve_age_hook(hook: "str | AgeHook | None") -> AgeHook:
    """The hook function for ``hook`` (None: `reference_year_age`; a ``"module:function"``
    string; or a callable)."""
    if hook is None:
        return reference_year_age
    if callable(hook):
        return hook
    if not isinstance(hook, str) or ":" not in hook:
        raise ValueError(f"age_hook must be None or 'package.module:function', got {hook!r}")
    mod, _, fn = hook.partition(":")
    func = getattr(importlib.import_module(mod), fn, None)
    if not callable(func):
        raise TypeError(f"age_hook {hook!r} is not a function")
    return func


def ages_at_measurement(ctx, reference_year: int, hook: "str | AgeHook | None" = None
                        ) -> np.ndarray:
    """(n,) float ages in years at each sample's measurement, from ``hook`` (see the module
    notes); NaN where unknown. Raises if the hook returns the wrong shape or an infinite or
    negative age."""
    a = np.asarray(resolve_age_hook(hook)(ctx, reference_year=int(reference_year)),
                   dtype=np.float64)
    if a.shape != (ctx.n,):
        raise ValueError(f"the age hook returned shape {a.shape}, expected ({ctx.n},)")
    if np.isinf(a).any() or (a[np.isfinite(a)] < 0).any():
        raise ValueError("the age hook returned an infinite or negative age")
    return a


def birth_dates(ctx) -> tuple[np.ndarray, np.ndarray]:
    """(n,) int month (1-12) and day (1-28) of birth of every exported sample, drawn from the
    export's ``"birth_dates"`` stream (the year is `ExportContext.birth_years`). Day 29-31 are
    never drawn, so every date exists in every year."""
    rng = ctx.rng("birth_dates")
    return rng.integers(1, 13, size=ctx.n), rng.integers(1, 29, size=ctx.n)
