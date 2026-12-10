"""Build records, seeds, and population sizes from a cohort size (design section 2.7).

A **build record** says how a population or a cohort was made from profiles: the profile's
kind-qualified reference and digest, its parts (for a simulation profile), the size and seeds,
the overrides and use parameters, the behavior versions, the compatibility findings and any notes
(outside the fitted sizes, a draft, a fit-relevant slot changed). It is stored with the
population (`Population.save` keeps it) and with a sampled cohort's ascertainment record
(`SampledCohort.save`), and read back with `build_record`.

Seeds: `derive_seeds` turns one seed into a population seed and a sampling seed (named streams
of `core.rng`, so each is a pure function of the one seed); either can be given instead.
"""

from __future__ import annotations

import math
from typing import Any

from ..core.rng import Streams
from ..core.spec import Spec, field

__all__ = ["BuildRecord", "build_record", "derive_seeds", "fresh_seed", "size_from_yield",
           "BUILD_SCHEMA", "RECORD_KEY"]

BUILD_SCHEMA = "psgs.profile_build/1"

#: Where a population keeps its build record (``Population._initial``, saved with it).
RECORD_KEY = "profile_build"

_SEED_BITS = 53   # seeds fit a double exactly, like the study seeds (study.complete)


def fresh_seed() -> int:
    """A new seed from OS entropy (recorded, so the build can be repeated)."""
    return Streams(None).seed % (2 ** _SEED_BITS)


def derive_seeds(seed: int) -> dict[str, int]:
    """``{population, sampling}``: two independent seeds derived from ``seed`` (the streams
    ``"profiles:population"`` and ``"profiles:sampling"``)."""
    s = Streams(seed)
    return {part: int(s.get(f"profiles:{part}").integers(0, 2 ** _SEED_BITS))
            for part in ("population", "sampling")}


def size_from_yield(n_cohort: int, cohort_yield: float) -> int:
    """Individuals per generation for a cohort of about ``n_cohort``: ``ceil(n_cohort / yield)``,
    rounded up to an even number (mates pair up)."""
    if isinstance(n_cohort, bool) or not isinstance(n_cohort, int) or n_cohort < 1:
        raise ValueError(f"n_cohort must be a positive integer, got {n_cohort!r}")
    if not cohort_yield > 0:
        raise ValueError(f"the yield must be > 0, got {cohort_yield!r}")
    n = int(math.ceil(n_cohort / cohort_yield))
    return n + n % 2


class BuildRecord(Spec):
    """How a population or cohort was built from a profile (see the module notes).

    Attributes
    ----------
    profile : str
        Kind-qualified reference, with ``+mods`` when fitted values were overridden.
    digest : str
        Digest of the profile as used (overrides and use parameters included).
    status : str
        The version's status when built.
    parts : dict
        For a simulation profile: ``{population: {ref, digest}, ascertainment: {ref, digest}}``.
    size : dict
        ``n_per_generation`` (and ``n_cohort`` asked, ``cohort_yield``), ``fitted_at``,
        ``valid`` (range) and ``inside`` (bool or None when no range is recorded).
    seeds : dict
        ``seed`` (the one seed, or None), ``population`` and ``sampling`` (None: the population's
        own streams).
    overrides, use : dict
        Fitted values overridden (by part for a simulation profile), and the parameters given at
        use that the version leaves free.
    slots : dict
        Slot name -> ``"given"`` or ``"default"``.
    behavior : dict
        Family name -> behavior version of the code that built it.
    mode : str or None
        For a cohort: ``"fitted"`` (drawn from the population the ascertainment was fitted on) or
        ``"transport"`` (same knob values on another population, D-0127), or ``"unfitted"`` (a
        generic profile with no fitted population: nothing is transported).
    provides : dict
        What the population provides (for a later compatibility check).
    compatibility : dict or None
        The `Compatibility` report of the draw.
    notes : tuple of str
    """

    schema: str = BUILD_SCHEMA
    profile: str
    digest: str
    status: str = "draft"
    parts: dict[str, Any] = field(default_factory=dict)
    size: dict[str, Any] = field(default_factory=dict)
    seeds: dict[str, Any] = field(default_factory=dict)
    overrides: dict[str, Any] = field(default_factory=dict)
    use: dict[str, Any] = field(default_factory=dict)
    slots: dict[str, str] = field(default_factory=dict)
    behavior: dict[str, int] = field(default_factory=dict)
    mode: str | None = None
    provides: dict[str, Any] = field(default_factory=dict)
    compatibility: dict[str, Any] | None = None
    notes: tuple[str, ...] = ()
    tool: dict[str, str] = field(default_factory=dict)

    def validate(self):
        if not self.tool:
            from .. import __version__

            object.__setattr__(self, "tool", {"name": "popstatgensim", "version": __version__})


def build_record(obj) -> dict | None:
    """The build record(s) of a population or a sampled cohort, as stored, or None.

    For a population: its record. For a `SampledCohort`: ``{"population": ..., "cohort": ...}``
    (either may be None).
    """
    initial = getattr(obj, "_initial", None)
    if isinstance(initial, dict):
        return initial.get(RECORD_KEY)
    if hasattr(obj, "profile_build") and hasattr(obj, "cohort"):
        pop = getattr(obj.cohort, "pop", None)
        return {"population": build_record(pop) if pop is not None else None,
                "cohort": obj.profile_build}
    return None
