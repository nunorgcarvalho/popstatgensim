"""Target size of each generation (`SizeTrajectory`).

A population keeps its structure's ``sizes`` (or, without a structure, its adults' number)
generation after generation. A `SizeTrajectory` gives a different target per generation instead:
a table of generation to the target number of individuals born in it, or a rule tabulated into
one (`SizeTrajectory.from_rule`). `Population(target_sizes=...)` reads it as each generation is
made (`Population.target_size`) and hands it to the mating model in force through the context's
``sizes``, rescaled over the demes to the target's total:

- the rounds model (`Mating`) makes exactly that many offspring;
- the yearly model (`YearlyMating`) makes it the expected number under soft size regulation
  (``size="target"``, the default), or exactly that many under ``size="exact"``.

Size is per generation, not per year.
"""
from __future__ import annotations

from collections.abc import Callable, Iterable, Mapping

import numpy as np

from ..core.spec import Spec

__all__ = ["SizeTrajectory", "as_size_trajectory", "rescale_sizes"]


class SizeTrajectory(Spec, kind="size_trajectory"):
    """Target size of each generation.

    Parameters
    ----------
    sizes : dict of str to int
        Generation index (a string key, as in a spec file; generation 1 is the first born
        after the founders) to the target number of individuals born in it. A generation
        after the last entry keeps the latest earlier target; a generation before the first
        entry keeps the population's own size (`Population.target_size`).
    """

    sizes: dict[str, int]

    def validate(self):
        if not self.sizes:
            raise ValueError("sizes must have at least one generation")
        for key, n in self.sizes.items():
            try:
                g = int(key)
            except (TypeError, ValueError):
                raise ValueError(f"sizes keys are generations, got {key!r}") from None
            if g < 1 or str(g) != str(key):
                raise ValueError(f"sizes keys are generations >= 1 written as integers, got {key!r}")
            if int(n) != n or n < 1:
                raise ValueError(f"sizes[{key!r}] must be an integer >= 1, got {n!r}")

    @classmethod
    def from_table(cls, table: Mapping) -> "SizeTrajectory":
        """From a mapping of generation (int or str) to target size."""
        return cls(sizes={str(int(g)): int(n) for g, n in table.items()})

    @classmethod
    def from_rule(cls, rule: Callable[[int], float], generations: Iterable[int]
                  ) -> "SizeTrajectory":
        """Tabulate ``rule(g)`` (rounded to the nearest integer) for each ``g`` of
        ``generations``; a spec stores the table, not the rule."""
        return cls(sizes={str(int(g)): int(round(float(rule(int(g))))) for g in generations})

    def _keys(self) -> np.ndarray:
        return np.array(sorted(int(k) for k in self.sizes), dtype=np.int64)

    def target_size(self, generation: int, default: int | None = None) -> int:
        """The target size of ``generation``: its entry, else the latest earlier entry's; before
        the first entry, ``default`` (an error when there is none)."""
        g = int(generation)
        keys = self._keys()
        i = int(np.searchsorted(keys, g, side="right")) - 1
        if i < 0:
            if default is None:
                raise ValueError(f"no target size for generation {g}: the table starts at "
                                 f"generation {int(keys[0])}")
            return int(default)
        return int(self.sizes[str(int(keys[i]))])


def as_size_trajectory(x) -> SizeTrajectory | None:
    """None, a `SizeTrajectory`, its dict (``{"sizes": {...}}``) or a plain table of generation
    to size."""
    if x is None or isinstance(x, SizeTrajectory):
        return x
    if isinstance(x, Mapping):
        if set(x) <= {"sizes", "kind"} and isinstance(x.get("sizes"), Mapping):
            return SizeTrajectory.from_dict(x)
        return SizeTrajectory.from_table(x)
    raise TypeError(f"target_sizes must be a SizeTrajectory or a mapping of generation to size, "
                    f"got {type(x).__name__}")


def rescale_sizes(sizes: np.ndarray, total: int) -> np.ndarray:
    """Deme sizes with the given total, in proportion to ``sizes`` (equal shares when they are
    all zero), rounded by largest remainder (ties to the lower deme index)."""
    sizes = np.asarray(sizes, dtype=np.int64)
    total = int(total)
    w = sizes.astype(np.float64)
    if w.sum() <= 0:
        w = np.ones(sizes.size)
    exact = total * w / w.sum()
    out = np.floor(exact).astype(np.int64)
    short = total - int(out.sum())
    if short > 0:
        order = np.lexsort((np.arange(w.size), -(exact - out)))
        out[order[:short]] += 1
    return out
