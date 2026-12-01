"""Study specs: a population, its schedule, cohorts and measurements, and how to run them.

See ``docs/architecture/integration_design.md`` section 2 and the docstrings of `study.spec`
(the fields) and `study.complete` (defaults, seeds, idempotence). ``run_study`` is imported
lazily so that reading and completing specs does not load the simulator.
"""

from .canonical import canonical_json, digest
from .complete import BEHAVIOR, complete, complete_population, derive_seed
from .genome import GenomeSpec
from .spec import (AddedTrait, CohortSpec, GrmPartitionRecord, GrmRecord,
                   LdBlocksRecord, LdScoresRecord,
                   MeasurementSpec, PhaseSpec, PopulationSpec, RecordSpec, StudySpec,
                   SumstatsRecord, ToolSpec, UnrelatedSpec, effective_phases, n_generations)

__all__ = ["AddedTrait", "BEHAVIOR", "CohortSpec", "GenomeSpec", "MeasurementSpec", "PhaseSpec",
           "PopulationSpec", "RecordSpec", "GrmRecord", "GrmPartitionRecord", "SumstatsRecord", "LdScoresRecord",
           "LdBlocksRecord", "StudyResult", "StudySpec", "ToolSpec", "UnrelatedSpec",
           "canonical_json", "complete", "complete_population", "derive_seed", "digest",
           "effective_phases", "n_generations", "run_study"]


def __getattr__(name: str):
    if name in ("run_study", "StudyResult", "build_cohorts"):
        from . import run

        return getattr(run, name)
    raise AttributeError(f"module 'popstatgensim.study' has no attribute {name!r}")
