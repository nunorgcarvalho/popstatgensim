"""popstatgensim: forward-time simulation for population and statistical genetics.

A scalable simulator of population genetics with trait architectures written as structural
equations that can interact, mating that can depend on them, complete pedigrees and exact
transmission records, population structure from broad to fine scale, and estimators fed in
memory to Falconer. See ``docs/architecture/beta_design.md``.

::

    import popstatgensim as psg

    arch = psg.Architecture()
    arch.trait("y", psg.Additive(var=0.4, n_causal=1000), psg.Group(by="deme", var=0.1),
               psg.Noise(var=0.5))
    pop = psg.Population(genome=psg.GenomeMap.uniform(20_000, n_chrom=10, morgans=10),
                         founders=psg.founders.Structured.islands(4, n=500, fst=0.02),
                         traits=arch, mating=psg.Mating(assortment=psg.Assortment(on="y", r=0.3)),
                         structure=psg.Structure.islands(4, n=500, m=0.01), seed=1)
    pop.run(5)
    cohort = pop.cohort()
    psg.estimators.greml(cohort, "y").compare()      # estimate vs truth

The names below are imported lazily, on first use, so ``import popstatgensim`` is cheap and
optional dependencies (matplotlib, pandas, Falconer) are imported only by the functions that
need them.

Simulation: `Population`, `Cohort`, `GenomeMap`, `Structure`, `Pedigree`, `Streams`.
Founders: the subpackage `founders` (``founders.Independent``, ``founders.Structured``,
``founders.Copying``, ``founders.FromArrays``).
Traits: `Architecture`, `Trait`, `Threshold`, and the components `Additive`, `Dominance`,
`ParentalGenetic`, `Transmission`, `Causal`, `Covariate`, `Group`, `Field`, `Interaction`,
`Noise`.
Mating: `Mating`, `Assortment`, `Partners`, `Offspring`.
Analysis and estimation: the subpackages `cohort` (records and analysis functions),
`estimators` (Falconer wrappers, `EstimateResult`) and `theory` (closed-form expectations).
Plots: the subpackage `plotting` (``cohort.plot_pca("generation")``; needs matplotlib).
Profiles: the subpackage `profiles` (named, versioned population, ascertainment and simulation
profiles; ``profiles.simulation("ukb_like").cohort(20_000, seed=1)``).
Capabilities: `capabilities()`, what the simulator can do at all.
Errors: `PopStatGenError`, `SpecError`, `PedigreeError`, `MissingDataError`,
`OptionalDependencyError`.
"""

from __future__ import annotations

import importlib
from typing import TYPE_CHECKING

__version__ = "0.2.0b0"

#: Subpackages reachable as attributes (``psg.founders``, ``psg.estimators``, ...).
_SUBPACKAGES = ("core", "genome", "founders", "population", "mating", "traits", "simulation",
                "cohort", "estimators", "theory", "io", "quantities", "export", "plotting",
                "profiles")

#: Public name -> subpackage that defines it.
_NAMES = {
    "Population": "simulation",
    "Cohort": "cohort",
    "GenomeMap": "genome",
    "Structure": "population",
    "Pedigree": "population",
    "Streams": "core",
    "Architecture": "traits",
    "Trait": "traits",
    "Threshold": "traits",
    "Additive": "traits",
    "Dominance": "traits",
    "ParentalGenetic": "traits",
    "Transmission": "traits",
    "Causal": "traits",
    "Covariate": "traits",
    "Group": "traits",
    "Field": "traits",
    "Interaction": "traits",
    "Noise": "traits",
    "Truth": "traits",
    "Mating": "mating",
    "Assortment": "mating",
    "Partners": "mating",
    "Offspring": "mating",
    "EstimateResult": "estimators",
    "capabilities": "core",
    "PopStatGenError": "core",
    "SpecError": "core",
    "PedigreeError": "core",
    "MissingDataError": "core",
    "OptionalDependencyError": "core",
}

__all__ = sorted(_NAMES) + list(_SUBPACKAGES) + ["__version__"]


def __getattr__(name: str):
    if name in _SUBPACKAGES:
        mod = importlib.import_module(f"{__name__}.{name}")
    elif name in _NAMES:
        mod = getattr(importlib.import_module(f"{__name__}.{_NAMES[name]}"), name)
    else:
        raise AttributeError(f"module 'popstatgensim' has no attribute {name!r}")
    globals()[name] = mod
    return mod


def __dir__() -> list[str]:
    return sorted(set(globals()) | set(__all__))


if TYPE_CHECKING:  # pragma: no cover - for type checkers and IDEs only
    from . import (cohort, core, estimators, export, founders, genome, mating, plotting, population,
                   profiles, quantities, simulation, theory, traits)
    from .cohort import Cohort
    from .core import (MissingDataError, OptionalDependencyError, PedigreeError, PopStatGenError,
                       SpecError, Streams, capabilities)
    from .estimators import EstimateResult
    from .genome import GenomeMap
    from .mating import Assortment, Mating, Offspring, Partners
    from .population import Pedigree, Structure
    from .simulation import Population
    from .traits import (Additive, Architecture, Causal, Covariate, Dominance, Field, Group,
                         Interaction, Noise, ParentalGenetic, Threshold, Trait, Transmission, Truth)
