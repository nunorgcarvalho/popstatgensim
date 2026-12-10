"""The ``window`` ascertainment family: a birth window and a sampled fraction, with optional
family enrichment (design section 6; the sparse and dense presets of `cohort.sampling`).

It is `cohort.sampling.SamplingDesign` as an ascertainment function: everyone born in
``birth_window`` is eligible; each is recruited with probability ``fraction`` (or exactly ``n``
are), with age-specific participation ``year_quantiles``; relatives and mates of the recruited
are added with the ``enrich*`` probabilities. The versions fix named settings::

    profiles.ascertainment("sparse_window")      # 1940-1969, 1%
    profiles.ascertainment("sparse_all_ages")    # 1925-1997, 1%
    profiles.ascertainment("dense")              # 1925-1997, 20%
    profiles.ascertainment("window", birth_window=(1950, 1980), fraction=0.05)

All need birth years in the population (``requires: birth_years``).
"""

from __future__ import annotations

from ..base import AscertainmentFamily

__all__ = ["Window"]


class Window(AscertainmentFamily, kind="window"):
    """See the module notes; the fields are those of `SamplingDesign` (without its ``name``)."""

    birth_window: tuple[int, int] | None = None
    fraction: float = 0.01
    n: int | None = None
    enrich: float = 0.0
    enrich_siblings: float | None = None
    enrich_parent_offspring: float | None = None
    enrich_twins: float = 0.0
    enrich_mates: float = 0.0
    year_quantiles: tuple[float, ...] | None = None

    def _design(self):
        from ...cohort.sampling import SamplingDesign

        return SamplingDesign(name="window", **{
            k: getattr(self, k) for k in ("birth_window", "fraction", "n", "enrich",
                                          "enrich_siblings", "enrich_parent_offspring",
                                          "enrich_twins", "enrich_mates", "year_quantiles")})

    def validate(self):
        self._design()          # SamplingDesign's own checks

    def to_ascertainment(self, facts, data):
        return self._design().to_ascertainment()
