"""Fitting the yearly mating model's inputs to family-structure statistics.

Given a population (a `PopulationSetup`: size, generations, optional per-generation target
sizes, generic founders or a population profile, recruited cohorts) and target statistics (a
`FitTargetSet`: registered quantities, components, values, tolerances and sources, as data),
find the inputs of `mating.YearlyMating` that reproduce them on the pedigree-only path, and save
the result as a `MatingFitRecord` that rebuilds the model. Design and results:
``docs/architecture/mating_fit.md``.

::

    from popstatgensim.profiles import mating_fit as MF

    targets = MF.target_set("sweden_parents_1985").with_trends(["childless"])
    problem = MF.MatingFitProblem(
        parametrization=MF.Parametrization.default(),        # the prototype's curves
        inputs=MF.default_inputs(),                          # its 13 inputs (12 at constant size)
        populations=[MF.FitPopulation("SE", MF.PopulationSetup(n=20_000, generations=8), targets)],
        settings=MF.FitSettings(seeds=(11,), workers=8))
    rec = MF.fit_mating(problem, checkpoint="se_fit.json")
    model = rec.model()                                      # the fitted YearlyMating

Parts: `shapes` (`Parametrization`: model fields as literals or shapes with named coefficients),
`inputs` (`Input`: transform, bounds, start, step; `default_inputs`), `targets` (`FitTarget`,
`FitTargetSet`, `valid_generations`), `evaluate` (`PopulationSetup`, `simulate`, `measure`),
`problem` (`MatingFitProblem`, `FitPopulation`, `Deviation`, `FitSettings`), `fit`
(`fit_mating`, `sensitivity`), `record` (`MatingFitRecord`). Target sets shipped with the
package: `target_set` (``profiles/data/mating_targets``).
"""

from __future__ import annotations

import os

from .evaluate import PopulationSetup, measure, simulate
from .fit import fit_mating, sensitivity
from .fitted import FITTED_DIR, fitted_model, fitted_profile
from .inputs import Input, default_inputs
from .problem import Deviation, FitPopulation, FitSettings, MatingFitProblem
from .record import MATING_FIT_SCHEMA, MatingFitRecord
from .shapes import DEFAULT_PARAMETERS, SHAPES, Parametrization, shape
from .targets import FitTarget, FitTargetSet, valid_generations

__all__ = ["PopulationSetup", "measure", "simulate", "fit_mating", "sensitivity", "Input",
           "default_inputs", "Deviation", "FitPopulation", "FitSettings", "MatingFitProblem",
           "MATING_FIT_SCHEMA", "MatingFitRecord", "DEFAULT_PARAMETERS", "SHAPES",
           "Parametrization", "shape", "FitTarget", "FitTargetSet", "valid_generations",
           "target_set", "TARGET_SETS_DIR", "fitted_profile", "fitted_model", "FITTED_DIR"]

#: Directory of the target sets shipped with the package.
TARGET_SETS_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                               "data", "mating_targets")


def target_set(name: str) -> FitTargetSet:
    """A target set shipped with the package (``profiles/data/mating_targets/<name>.yaml``)."""
    path = os.path.join(TARGET_SETS_DIR, f"{name}.yaml")
    if not os.path.exists(path):
        have = sorted(f[:-5] for f in os.listdir(TARGET_SETS_DIR) if f.endswith(".yaml")) \
            if os.path.isdir(TARGET_SETS_DIR) else []
        raise KeyError(f"no mating target set {name!r}; shipped: {', '.join(have) or 'none'}")
    return FitTargetSet.read(path)
