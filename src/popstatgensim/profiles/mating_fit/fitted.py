"""Fitted yearly-model profiles shipped with the package (``profiles/data/mating_fits``).

A fitted profile (schema ``psgs.mating_fit_profile/1``, JSON, aggregates only) is what a fit
driver exports: the parametrization, per arm the input values and the per-generation
``overrides`` of `YearlyMating` (the deviations that absorb a size trajectory), the population
setup it was fitted in, the realized cohort yield, the out-of-seed cohort statistics and the
baseline `MatingFitRecord`. ``status: provisional`` marks a fit that will be rerun.

::

    from popstatgensim.profiles import mating_fit as MF
    F = MF.fitted_profile("uk_yearly_provisional")
    F["status"], F["arms"].keys()
    model = MF.fitted_model("uk_yearly_provisional", arm="A")   # a YearlyMating
"""

from __future__ import annotations

import json
import os
from typing import Any

FITTED_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                          "data", "mating_fits")
FITTED_SCHEMA = "psgs.mating_fit_profile/1"

__all__ = ["FITTED_DIR", "FITTED_SCHEMA", "fitted_profile", "fitted_model"]


def fitted_profile(name: str) -> dict[str, Any]:
    """The fitted profile ``name`` (``profiles/data/mating_fits/<name>.json``), or the profile
    file at ``name`` when that is an existing ``.json`` path (a fit exported elsewhere)."""
    path = name if (name.endswith(".json") and os.path.isfile(name)) \
        else os.path.join(FITTED_DIR, f"{name}.json")
    if not os.path.exists(path):
        have = sorted(f[:-5] for f in os.listdir(FITTED_DIR) if f.endswith(".json")) \
            if os.path.isdir(FITTED_DIR) else []
        raise KeyError(f"no fitted mating profile {name!r}; shipped: {', '.join(have) or 'none'}")
    with open(path) as f:
        d = json.load(f)
    if d.get("schema") != FITTED_SCHEMA:
        raise ValueError(f"{path}: not a fitted mating profile (schema {d.get('schema')!r})")
    return d


def _tuples(v):
    if isinstance(v, list):
        return tuple(_tuples(x) for x in v)
    if isinstance(v, dict):
        return {k: _tuples(x) for k, x in v.items()}
    return v


def overrides_from_json(ov: dict | None) -> dict | None:
    """`YearlyMating.overrides` read from JSON (lists back to tuples)."""
    if not ov:
        return None
    return {str(t): {k: _tuples(v) for k, v in ch.items()} for t, ch in ov.items()}


def fitted_model(name: str, arm: str | None = None, *, with_overrides: bool = True):
    """The `YearlyMating` of an arm of a fitted profile (default its ``default_arm``), with the
    per-generation deviations as ``overrides`` (``with_overrides=False``: the baseline rules with
    the arm's values, for a constant-size population)."""
    from .shapes import Parametrization

    d = fitted_profile(name)
    arm = arm or d["default_arm"]
    a = d["arms"][arm]
    m = Parametrization(d["parametrization"]).build(a["values"])
    if with_overrides and a.get("overrides"):
        m = m.replace(overrides=overrides_from_json(a["overrides"]))
    return m
