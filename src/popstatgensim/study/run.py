"""`run_study`: a study spec in, a population, its cohorts and measurement records out.

``run_study`` completes the spec first (idempotent, so a complete spec is unchanged), builds the
population with `Population.from_spec`, builds every cohort, and evaluates the measurements with
the quantity API (`popstatgensim.quantities.evaluate`). The same complete spec gives identical
arrays: every random draw is a named stream of the population's seed.

The call made on the quantity API is ``evaluate(pop, cohort, requests)`` with one cohort at a
time: the named cohort of ``on: {cohort: name}``, or no cohort (``None``) when ``on`` names none.
With no cohort a request is measured at the latest generation (integration design, section
3.5), or at the generations of ``on: {generation: ...}``, which the quantity engine selects
among every individual itself; ``requests`` is
a list of the measurements' dicts (``id``, ``quantity``, ``on``, ``args``). It returns a list of
measurement records, which `StudyResult.measurements` keeps in that order. The study's ``exports``
(bundles of a cohort, ``io.export_bundle``) are run by `StudyResult.export`, which ``run_study``
calls when given ``exports_to=<directory>`` and `StudyResult.write` calls into ``exports/``. An estimator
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
from .spec import CohortSpec, StudySpec, ascertain_design, combine_draw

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
    exports : list of dict
        The manifests of the bundles the study's ``exports`` wrote, in the spec's order (empty
        until `export` runs, which ``run_study(exports_to=...)`` and `write` do).
    """

    spec: dict
    population: object
    cohorts: dict = field(default_factory=dict)
    measurements: list = field(default_factory=list)
    records: object = None
    exports: list = field(default_factory=list)

    def export(self, out, *, overwrite: bool = False) -> list:
        """Run the study's ``exports`` (the same bundles of ``io.export_bundle`` the simmgr
        ``export`` nodes write): export ``i`` of the spec goes to ``out/export_<i>/`` and its
        manifest is returned (and kept in ``exports``). A study with no ``exports`` writes nothing."""
        from ..io.bundle import export_bundle

        out = Path(out)
        self.exports = []
        for i, e in enumerate(self.spec.get("exports") or ()):
            self.exports.append(export_bundle(self.cohorts[e["cohort"]], out / f"export_{i}",
                                              e.get("traits"), overwrite=overwrite,
                                              **(e.get("options") or {})))
        return self.exports

    def write(self, out, *, population: bool = True, overwrite: bool = False) -> Path:
        """Write the run to the directory ``out``: ``spec.json`` (the complete spec, canonical
        JSON), ``cohorts.npz`` (each cohort's global member indices), ``measurements.jsonl`` (one
        record per line), ``records/`` (the records the estimators built, as ``.npz``) and,
        unless ``population=False``, ``population/`` (`Population.save`); ``ascertainment/`` with
        ``<cohort>.json`` (the record) and ``<cohort>.md`` (the card) of each cohort drawn by an
        ``ascertain`` step (counts only; `export.ascertainment`); a study with ``exports``
        also gets its bundles in ``exports/export_<i>/`` (`export`)."""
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
        from ..export.ascertainment import write_ascertainment

        for name, c in self.cohorts.items():        # the records of drawn cohorts, counts only
            write_ascertainment(c, out / "ascertainment", stem=name)
        if self.records is not None and self.records.n_built:
            self.records.save(out / "records")
        if self.spec.get("exports"):
            self.export(out / "exports", overwrite=overwrite)
        if population:
            self.population.save(out / "population", overwrite=overwrite)
        return out


def build_cohorts(pop, cohorts: Mapping[str, CohortSpec | Mapping], draw: int = 0) -> dict:
    """The named cohorts of a study on ``pop`` (see `study.spec` for the order of the steps).
    ``draw`` is the study's ``draws.cohort``: the r-th sample of every sampled cohort."""
    specs = {k: v if isinstance(v, CohortSpec) else CohortSpec.from_dict(v)
             for k, v in cohorts.items()}
    built: dict = {}

    def get(name: str):
        if name not in built:
            built[name] = _build(pop, name, specs[name], None if specs[name].source is None
                                 else get(specs[name].source), draw)
        return built[name]

    for name in specs:
        get(name)
    return {name: built[name] for name in specs}


def _build(pop, name: str, spec: CohortSpec, parent, draw: int = 0):
    spec = spec.replace(seed_key=combine_draw(spec.seed_key, draw))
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
    record, then = None, []
    design = ascertain_design(spec.ascertain)      # a profile's expanded design, or as given
    if isinstance(design, dict):
        # a design (a number is one stage with a value per person): its own streams, keyed by
        # the cohort's seed_key (0 draws from the population's streams, as `ascertain(pop, d)`)
        seed = (None if spec.seed_key == 0 else
                int(pop.streams.get("study:ascertain", spec.seed_key, c.n).integers(1 << 53)))
        c = c.ascertain(design, seed=seed)
        record = c.ascertainment
    elif design is not None:
        c = c.ascertain(design,
                        rng=pop.streams.get("study:ascertain", spec.seed_key, c.n))
        record = c.ascertainment
    if spec.with_parents:
        c = c.with_parents()[0]
        then.append("with_parents")
    if spec.n is not None:
        if spec.n > c.n:
            raise SpecError(f"{where}.n: cannot sample {spec.n} of {c.n} members")
        c = c.sample(spec.n, rng=pop.streams.get("study:sample", spec.seed_key, c.n, spec.n))
        then.append("n")
    if record is not None:
        if then:        # the members are no longer those of the draw: say so in the record
            record.info["then"] = then
        c._ascertainment = record
    return c


def _measure(pop, cohorts: Mapping, measurements, store) -> list:
    if not measurements:
        return []
    from .. import quantities
    from ..quantities.context import QuantityContext
    from ..quantities.estimators import attach_records

    groups: dict = {}
    for m in measurements:
        groups.setdefault(m.on.get("cohort"), []).append(m.to_dict())
    out: list = []
    for cohort_name, requests in groups.items():
        cohort = None if cohort_name is None else cohorts[cohort_name]
        ctx = QuantityContext(pop, cohort)
        attach_records(ctx, store)
        out.extend(quantities.evaluate(pop, cohort, requests, context=ctx))
    return out


def _founder_key(population: Mapping, draw: int) -> int:
    """The founders' stream key of ``draws.founders = draw`` (> 0), combined with the population's
    own ``founder_draw``. Refused when a trait drives mating or fertility: the pedigree would then
    change with the founders, and the draw is meant to hold it fixed."""
    from ..integration.split import _driving

    names = [t["name"] for t in (population.get("traits") or {}).get("traits") or ()]
    names += [a["trait"]["name"] for a in population.get("added_traits") or ()]
    driving = sorted(_driving(population, names))
    if driving:
        raise SpecError(f"draws.founders = {draw}: {', '.join(driving)} drives mating or fertility, so "
                        "redrawing the founders would make a different pedigree; a founder draw holds "
                        "the pedigree and the transmissions fixed")
    return combine_draw(population.get("founder_draw"), draw)


def _population(parsed: StudySpec):
    """The study's population. With ``draws.traits > 0`` (which `complete` allows only under
    ``redraw: [traits]``, with the retention resolved for it) the traits that do not drive mating
    are added after the run with the r-th draw (as the ``traits`` node of simmgr does); otherwise
    every trait is declared with the population."""
    from ..simulation.population import Population

    from .spec import AddedTrait, PopulationSpec

    population = parsed.population.to_dict()
    f = parsed.draws.founders
    if f:
        population["founder_draw"] = _founder_key(population, f)
    r = parsed.draws.traits
    if not r:
        return Population.from_spec(PopulationSpec.from_dict(population))
    from ..integration.split import split_traits

    split = split_traits(population, redraw_traits=True)
    pop = Population.from_spec(PopulationSpec.from_dict(split.population))
    for a in split.added:
        at = AddedTrait.from_dict(a)
        pop.add_trait(at.trait.name, *at.trait.components, link=at.trait.link,
                      correlate=[(c.a, c.b, c.r) for c in at.correlations],
                      draw_key=combine_draw(at.draw_key, r), warn_skipped=False)
    return pop


def run_study(study: Mapping | StudySpec, *, measure: bool = True,
              exports_to: str | os.PathLike | None = None) -> StudyResult:
    """Run a study (sheet or complete spec): population, cohorts, measurements, exports.

    ``measure=False`` skips the measurements (population and cohorts only). The study's
    ``exports`` write bundles, so they need a place: with ``exports_to=<directory>`` they run
    there (`StudyResult.export`); without it they are not run here, and `StudyResult.export` or
    `StudyResult.write` runs them later. (simmgr runs them as ``export`` nodes.)"""
    spec = complete(study)
    parsed = StudySpec.from_dict(spec)
    pop = _population(parsed)
    cohorts = build_cohorts(pop, parsed.cohorts, parsed.draws.cohort)
    from ..quantities.estimators import RecordStore

    store = RecordStore(pop, cohorts, {k: v.to_dict() for k, v in parsed.records.items()})
    rows = _measure(pop, cohorts, parsed.measurements, store) if measure else []
    result = StudyResult(spec=spec, population=pop, cohorts=cohorts, measurements=rows,
                         records=store)
    if exports_to is not None:
        result.export(exports_to)
    return result
