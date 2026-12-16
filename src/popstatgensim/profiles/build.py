"""Build records, seeds, and population sizes from a cohort size (design section 2.7).

A **build record** says how a population or a cohort was made from profiles: the profile's
kind-qualified reference and digest, its parts (for a simulation profile), the size and seeds,
the overrides and use parameters, the behavior versions, the compatibility findings and any notes
(outside the fitted sizes, a draft, a fit-relevant slot changed). It is stored with the
population (`Population.save` keeps it) and with a sampled cohort's ascertainment record
(`SampledCohort.save`), and read back with `build_record`.

Sizes: a simulation profile sizes its population from the cohort asked for. With one yield
(``cohort_yield``, cohort members per person of a generation) the size per generation is
``n_cohort / yield`` (`size_from_yield`), which assumes every generation the cohort draws from has
the same size. With **per-generation yields** ``y_g`` (the fraction of generation ``g``, counted
from the latest: 0, -1, -2, ..., that ends up in the cohort) and the population's size trajectory
(``s_g``: generation ``g``'s target size over the latest's), the latest generation's size is
``N_latest = n_cohort / sum_g s_g y_g`` (`size_from_generation_yields`); "per generation" then
means the latest generation, and the other generations follow the trajectory. Constant sizes
(``s_g = 1``) give back ``n_cohort / sum_g y_g``.

Seeds: `derive_seeds` turns one seed into a population seed and a sampling seed (named streams
of `core.rng`, so each is a pure function of the one seed); either can be given instead.
"""

from __future__ import annotations

import math
from typing import Any, Mapping

from ..core.rng import Streams
from ..core.spec import Spec, field

__all__ = ["BuildRecord", "build_record", "derive_seeds", "fresh_seed", "size_from_yield",
           "size_from_generation_yields", "check_generation_yields", "cohort_per_latest",
           "cohort_split", "BUILD_SCHEMA", "RECORD_KEY"]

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


def _check_n_cohort(n_cohort) -> None:
    if isinstance(n_cohort, bool) or not isinstance(n_cohort, int) or n_cohort < 1:
        raise ValueError(f"n_cohort must be a positive integer, got {n_cohort!r}")


def size_from_yield(n_cohort: int, cohort_yield: float) -> int:
    """Individuals per generation for a cohort of about ``n_cohort``: ``ceil(n_cohort / yield)``,
    rounded up to an even number (mates pair up)."""
    _check_n_cohort(n_cohort)
    if not cohort_yield > 0:
        raise ValueError(f"the yield must be > 0, got {cohort_yield!r}")
    n = int(math.ceil(n_cohort / cohort_yield))
    return n + n % 2


def check_generation_yields(yields: Mapping) -> dict[int, float]:
    """``{generation: yield}`` with integer keys <= 0 (0 the latest generation, -1 the one
    before, ...) and values in [0, 1], at least one positive. Keys may be written as strings."""
    if not isinstance(yields, Mapping) or not yields:
        raise ValueError(f"generation yields must be a non-empty mapping, got {yields!r}")
    out = {}
    for k, v in yields.items():
        try:
            g = int(k)
        except (TypeError, ValueError):
            raise ValueError(f"generation yields: keys are generations relative to the latest "
                             f"(0, -1, ...), got {k!r}") from None
        if str(g) != str(k).strip() and g != k:
            raise ValueError(f"generation yields: key {k!r} is not an integer")
        if g > 0:
            raise ValueError(f"generation yields: generation {g} is after the latest (keys are "
                             "0, -1, -2, ...)")
        if isinstance(v, bool) or not isinstance(v, (int, float)) or not 0.0 <= v <= 1.0:
            raise ValueError(f"generation yields: the yield of generation {g} must be in [0, 1], "
                             f"got {v!r}")
        out[g] = float(v)
    if not any(v > 0 for v in out.values()):
        raise ValueError("generation yields: at least one yield must be > 0")
    return dict(sorted(out.items(), reverse=True))


def cohort_per_latest(yields: Mapping[int, float],
                      relative_sizes: Mapping[int, float] | None = None) -> float:
    """``sum_g s_g y_g``: the expected cohort over the latest generation's size, for the yields
    ``y_g`` and the sizes ``s_g`` of each generation relative to the latest (missing or None: 1,
    every generation the latest's size)."""
    rel = relative_sizes or {}
    return float(sum(float(rel.get(g, 1.0)) * y for g, y in yields.items()))


def size_from_generation_yields(n_cohort: int, yields: Mapping[int, float],
                                relative_sizes=None, *, max_iter: int = 50) -> int:
    """The latest generation's size for a cohort of about ``n_cohort``:
    ``N_latest = ceil(n_cohort / sum_g s_g y_g)``, rounded up to an even number (mates pair up).

    ``yields`` maps generations relative to the latest (0, -1, ...) to ``y_g``, the fraction of
    generation ``g`` that ends up in the cohort. ``relative_sizes`` gives ``s_g``, the target
    size of generation ``g`` over the latest's: a mapping, a function of the latest's size
    returning one (for a trajectory whose shape depends on the size, such as a size curve with a
    tail scaled to the latest generation; solved by fixed-point iteration), or None (constant
    sizes: ``s_g = 1``, which is `size_from_yield` with the yield ``sum_g y_g``)."""
    _check_n_cohort(n_cohort)
    y = check_generation_yields(yields)
    if relative_sizes is None or isinstance(relative_sizes, Mapping):
        return size_from_yield(n_cohort, cohort_per_latest(y, relative_sizes))
    n = size_from_yield(n_cohort, cohort_per_latest(y, None))
    seen = {n}
    for _ in range(int(max_iter)):
        new = size_from_yield(n_cohort, cohort_per_latest(y, relative_sizes(n)))
        if new == n:
            return n
        if new in seen:             # a cycle between neighbors (rounding): take the larger
            return max(n, new)
        seen.add(new)
        n = new
    raise ValueError(f"the latest generation's size for a cohort of {n_cohort} did not settle "
                     f"in {max_iter} iterations (last {n})")


def cohort_split(yields: Mapping[int, float], relative_sizes: Mapping[int, float] | None = None
                 ) -> dict[int, float]:
    """Share of the expected cohort from each generation: ``s_g y_g / sum_h s_h y_h``."""
    rel = relative_sizes or {}
    tot = cohort_per_latest(yields, rel)
    return {g: float(rel.get(g, 1.0)) * y / tot for g, y in yields.items()}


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
