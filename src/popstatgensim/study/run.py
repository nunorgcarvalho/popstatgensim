"""`run_study`: a study spec in, a population, its cohorts and measurement records out.

``run_study`` completes the spec first (idempotent, so a complete spec is unchanged), builds the
population with `Population.from_spec`, builds every cohort, and evaluates the measurements with
the quantity API (`popstatgensim.quantities.evaluate`). The same complete spec gives identical
arrays: every random draw is a named stream of the population's seed.

The call made on the quantity API is ``evaluate(pop, cohort, requests)`` with one cohort at a
time: the named cohort of ``on: {cohort: name}``, or the census cohort (every individual) for
``on: {generation: ...}``, whose generations the quantity engine selects itself; ``requests`` is
a list of the measurements' dicts (``id``, ``quantity``, ``on``, ``args``). It returns a list of
measurement records, which `StudyResult.measurements` keeps in that order. An estimator
measurement gives several records (one per estimate); the study's ``records:`` are shared
between them through one `quantities.estimators.RecordStore`, and `StudyResult.records` keeps it.
"""

from __future__ import annotations

import json
import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import Mapping

import numpy as np

from ..core.errors import SpecError
from .canonical import canonical_json
from .complete import complete
from .spec import CohortSpec, StudySpec

__all__ = ["StudyResult", "build_cohorts", "run_study"]


@dataclass
class StudyResult:
    """What `run_study` returns.

    Attributes
    ----------
    spec : dict
        The complete study spec that was run.
    population : Population
    cohorts : dict of str to Cohort
        In the order of ``spec["cohorts"]``.
    measurements : list
        The measurement records, grouped by cohort in order of first use.
    records : RecordStore, optional
        The records the estimators built (``save`` writes them as ``.npz`` files).
    """

    spec: dict
    population: object
    cohorts: dict = field(default_factory=dict)
    measurements: list = field(default_factory=list)
    records: object = None

    def write(self, out, *, population: bool = True, overwrite: bool = False) -> Path:
        """Write the run to the directory ``out``: ``spec.json`` (the complete spec, canonical
        JSON), ``cohorts.npz`` (each cohort's global member indices), ``measurements.jsonl`` (one
        record per line), ``records/`` (the records the estimators built, as ``.npz``) and,
        unless ``population=False``, ``population/`` (`Population.save`)."""
        out = Path(out)
        if out.exists() and any(out.iterdir()) and not overwrite:
            raise FileExistsError(f"{out} is not empty; pass overwrite=True to replace the run")
        out.mkdir(parents=True, exist_ok=True)
        (out / "spec.json").write_text(canonical_json(self.spec) + "\n", encoding="utf-8")
        np.savez(out / "cohorts.npz", **{k: c.idx for k, c in self.cohorts.items()})
        with open(out / "measurements.jsonl", "w", encoding="utf-8") as fh:
            for m in self.measurements:
                rec = m.to_dict() if hasattr(m, "to_dict") else m
                fh.write(canonical_json(rec) + "\n")
        if self.records is not None and self.records.n_built:
            self.records.save(out / "records")
        if population:
            self.population.save(out / "population", overwrite=overwrite)
        return out


def build_cohorts(pop, cohorts: Mapping[str, CohortSpec | Mapping]) -> dict:
    """The named cohorts of a study on ``pop`` (see `study.spec` for the order of the steps)."""
    specs = {k: v if isinstance(v, CohortSpec) else CohortSpec.from_dict(v)
             for k, v in cohorts.items()}
    built: dict = {}

    def get(name: str):
        if name not in built:
            built[name] = _build(pop, name, specs[name], None if specs[name].source is None
                                 else get(specs[name].source))
        return built[name]

    for name in specs:
        get(name)
    return {name: built[name] for name in specs}


def _build(pop, name: str, spec: CohortSpec, parent):
    where = f"cohorts[{name!r}]"
    c = parent if parent is not None else pop.cohort(idx=np.arange(pop.individuals.n))
    if spec.generations is not None:
        n_gen = pop.n_generations
        gens = [g + n_gen if g < 0 else g for g in spec.generations]
        bad = [g for g in gens if not 0 <= g < n_gen]
        if bad:
            raise SpecError(f"{where}.generations: {list(spec.generations)} is out of range for "
                            f"a population of {n_gen} generations (0..{n_gen - 1}, or negative "
                            "from the latest)")
        if len(set(gens)) != len(gens):
            raise SpecError(f"{where}.generations: {list(spec.generations)} lists a generation "
                            f"twice once counted from the latest ({n_gen} generations)")
        c = c.where(np.isin(c.attr("generation"), gens))
    if spec.unrelated is not None:
        c = c.unrelated(spec.unrelated.max_kinship, base_generation=spec.unrelated.base_generation)
    if spec.ascertain is not None:
        c = c.ascertain(spec.ascertain,
                        rng=pop.streams.get("study:ascertain", spec.seed_key, c.n))
    if spec.with_parents:
        c = c.with_parents()[0]
    if spec.n is not None:
        if spec.n > c.n:
            raise SpecError(f"{where}.n: cannot sample {spec.n} of {c.n} members")
        c = c.sample(spec.n, rng=pop.streams.get("study:sample", spec.seed_key, c.n, spec.n))
    return c


def _measure(pop, cohorts: Mapping, measurements, store) -> list:
    if not measurements:
        return []
    from .. import quantities
    from ..quantities.context import QuantityContext
    from ..quantities.estimators import attach_records

    census = pop.cohort(idx=np.arange(pop.individuals.n))
    groups: dict = {}
    for m in measurements:
        groups.setdefault(m.on.get("cohort"), []).append(m.to_dict())
    out: list = []
    for cohort_name, requests in groups.items():
        cohort = census if cohort_name is None else cohorts[cohort_name]
        ctx = QuantityContext(pop, cohort)
        attach_records(ctx, store)
        out.extend(quantities.evaluate(pop, cohort, requests, context=ctx))
    return out


def run_study(study: Mapping | StudySpec, *, measure: bool = True) -> StudyResult:
    """Run a study (sheet or complete spec): population, cohorts, measurements.

    ``measure=False`` skips the measurements (population and cohorts only)."""
    from ..simulation.population import Population

    spec = complete(study)
    parsed = StudySpec.from_dict(spec)
    pop = Population.from_spec(parsed.population)
    cohorts = build_cohorts(pop, parsed.cohorts)
    from ..quantities.estimators import RecordStore

    store = RecordStore(pop, cohorts, {k: v.to_dict() for k, v in parsed.records.items()})
    rows = _measure(pop, cohorts, parsed.measurements, store) if measure else []
    return StudyResult(spec=spec, population=pop, cohorts=cohorts, measurements=rows,
                       records=store)
