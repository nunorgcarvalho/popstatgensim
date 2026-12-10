"""The ``generations`` ascertainment family: a sampled fraction of each of the latest
generations (design section 6; falconer's benchmark cohorts).

``fractions`` lists the share sampled in each of the last ``len(fractions)`` generations, oldest
first: ``(0.2, 0.35, 0.6)`` samples 20% of the third generation from the end, 35% of the one
before the latest and 60% of the latest. Each person is recruited independently with their
generation's probability (a share of 1 includes the whole generation, 0 none of it). It needs
no birth years, only that the population has that many generations::

    A = profiles.ascertainment("generations", fractions=(0.2, 0.35, 0.6))
    A.sample(pop, seed=1)
"""

from __future__ import annotations

from ..base import AscertainmentFamily

__all__ = ["Generations"]


class Generations(AscertainmentFamily, kind="generations"):
    """See the module notes."""

    fractions: tuple[float, ...] = (0.2, 0.35, 0.6)

    def validate(self):
        if not self.fractions:
            raise ValueError("fractions must name at least one generation")
        for f in self.fractions:
            if not 0.0 <= f <= 1.0:
                raise ValueError(f"every fraction must be in [0, 1], got {f}")
        if not any(self.fractions):
            raise ValueError("at least one fraction must be positive")

    def to_ascertainment(self, facts, data):
        from ...cohort.ascertainment import Ascertainment, AtRisk, Base, Stage

        k = len(self.fractions)
        stages = []
        for i, f in enumerate(self.fractions):
            if f == 0.0:
                continue
            ar = AtRisk(generation=(i - k,))
            stages.append(Stage(name=f"generation_{k - i}", at_risk=ar) if f == 1.0 else
                          Stage(name=f"generation_{k - i}", at_risk=ar, link="log",
                                base=Base(rate=f)))
        return Ascertainment(name="generations", stages=tuple(stages),
                             sample=tuple(s.name for s in stages))
