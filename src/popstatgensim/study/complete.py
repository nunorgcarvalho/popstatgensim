"""`complete`: a study sheet in, the complete spec out (integration design section 2.3).

The complete spec has every field written (defaults included), every seed resolved, and
nothing that depends on anything but itself and the behavior versions it records. It is
**idempotent** (``complete(complete(s)) == complete(s)``) and what simmgr hashes.

What `complete` decides, beyond writing defaults:

* **The seed.** Completion keeps shapes: the completed ``population.seed`` is ``{project,
  replicate, value}``. A sheet gives ``seed: <int>`` (kept, stored as ``{project: null, replicate:
  null, value: n}``) or ``seed: {project: p, replicate: r}`` (``{project: 0, replicate: 0}`` when
  the sheet says nothing); a replicate set on a plain-integer seed is an error. ``value`` of the
  pair is ``H(p, r, digest of the completed population spec without its seed)``, recomputed
  whenever ``project`` is not null: the first 53 bits of
  the sha256 of the canonical JSON ``{"population": <digest>, "project": p, "replicate": r}``.
  Two different populations never share a stream, and a replicate index means the same
  everywhere. The digest is taken after defaults are written, so a sheet that spells a default
  and one that relies on it get the same seed. It is taken of the population node's spec,
  that is without the traits that do not drive mating (`integration.split.split_traits`): such
  traits cannot change who mates with whom, so two studies that differ only in them have the
  same population, and the same seed.
* **Storage.** ``storage: auto`` becomes ``dense`` for an unlinked map and ``mosaic`` otherwise.
  A mosaic population's ``storage_options["crossover_draw"]`` is written out (``keyed``, the
  default of D-0158, unless given), so the completed spec records the crossover mode.
* **Added traits.** ``after: null`` becomes the number of phases in the schedule.
* **The pedigree** of a designed population is written in its normalized form (string ids,
  ``schema``, ``matings``).
* **Profiles.** ``population.profile``, ``cohorts.<name>.ascertain.profile`` and ``simulation``
  are expanded into the population spec and the cohort's design, with each reference pinned and a
  ``provenance`` block beside it (`profiles.study`); a completed spec needs no registry.
* **The mating revision.** A rounds ``mating`` (of the population or of a phase) that does not
  write ``revision`` gets 2, the corrected rounds model; in a spec that was completed before the
  field existed it decodes to 1, the behavior that spec was made with (`mating.Mating`, D-0250).
* **The tool block** ``tool: {name, behavior}`` with the behavior version of each node kind
  (`BEHAVIOR`); a sheet that already carries a different block is refused.

* **Draws and redraws.** ``draws: {founders: 0, traits: 0, cohort: 0}`` and ``redraw: []`` are
  written when missing (see `study.spec`). A ``draws`` index other than 0 for a level that is not in
  ``redraw`` is refused (a draw must never be silently without effect); ``redraw: [traits]`` redraws the
  traits that can leave the population node and leaves the others as they are (a trait that drives
  mating or fertility, or whose effects are correlated with those of one that does, since the genomes
  then depend on its effects); it is refused only when none can move. ``redraw_traits`` records which
  traits the redraw covers (visible and part of the study's digest). ``redraw: [founders]`` is refused while
  a trait drives mating (the pedigree would change with the founders).
* **Retention.** For a dense store ``population.keep_genotypes`` is resolved from what the study asks
  of it (`study.retention`): the generations its measurements read, and under ``redraw: [traits]``
  those the moved traits need. A value the sheet gives may ask for more and is refused when it asks for
  less. Completing a spec that was completed before (``completed=True``, or it carries a ``tool``
  block) raises a smaller value to the needs instead, which is how more measurements are added to
  a scenario's completion.

Seeds of cohorts (``seed_key``) default to 0 and are keys into the population's streams, not
seeds. Quantity requests are stored in their canonical form (`quantities.canonical`), so
equivalent texts complete to the same spec.
"""

from __future__ import annotations

import copy
import hashlib
from typing import Any, Mapping

from ..core.errors import SpecError
from ..core.spec import Spec
from ..quantities.grammar import canonical as canonical_quantity
from .canonical import canonical_json, digest
from .retention import resolve_keep
from .spec import POPULATION_SCHEMA, STUDY_SCHEMA, AddedTrait, PopulationSpec, StudySpec, added_trait_is_random

__all__ = ["BEHAVIOR", "complete", "complete_population", "derive_seed", "seed_digest",
           "with_replicate"]

#: Behavior version per node kind: bump a kind's number by hand when the same complete spec
#: would produce different output (a changed random stream, a fixed bug in a kernel).
#: records 2, estimate 2 (2026-12-11): imputed-RDR records changed with D-0115 and falconer's
#: theta_perp fixes; simmgr node ids do not include RecordStore's RECORD_BEHAVIOR token.
BEHAVIOR: dict[str, int] = {"population": 2, "traits": 1, "cohort": 1, "records": 2,
                            "measure": 2, "estimate": 2, "export": 1}

_SEED_BITS = 53


def derive_seed(project: int, replicate: int, population_digest: str) -> int:
    """``H(project, replicate, population digest)``, a 53-bit non-negative integer."""
    text = canonical_json({"population": population_digest, "project": int(project),
                           "replicate": int(replicate)})
    h = hashlib.sha256(text.encode("ascii")).digest()
    return int.from_bytes(h[:8], "big") >> (64 - _SEED_BITS)


def _count(v, where: str) -> int:
    if isinstance(v, bool) or not isinstance(v, (int, float)) or v < 0 or not float(v).is_integer():
        raise SpecError(f"{where}: expected an int >= 0, got {v!r}")
    return int(v)


def _seed_parts(seed) -> tuple[int | None, tuple[int, int] | None]:
    """``(value, None)`` for a seed that is kept, ``(None, (project, replicate))`` for one that
    is derived. A plain integer, ``{value: n}`` and ``{project: null, replicate: null, value: n}``
    are kept; a seed with a ``project`` (or one that says nothing) is derived and any ``value`` it
    carries is ignored, so completing again gives the same seed."""
    if seed is None:
        return None, (0, 0)
    if isinstance(seed, bool):
        raise SpecError(f"population.seed: expected an int or {{project, replicate}}, got {seed!r}")
    if isinstance(seed, (int, float)):
        return _count(seed, "population.seed"), None
    if not isinstance(seed, Mapping):
        raise SpecError(f"population.seed: expected an int or {{project, replicate}}, got {seed!r}")
    extra = set(seed) - {"project", "replicate", "value"}
    if extra:
        raise SpecError(f"population.seed: unknown key {sorted(extra)[0]!r}; expected "
                        "'project', 'replicate' and 'value'")
    project, replicate, value = (seed.get(k) for k in ("project", "replicate", "value"))
    if project is None and ("project" in seed or value is not None):
        # a plain integer seed: there is nothing to replicate
        if value is None:
            raise SpecError("population.seed: give a project (with a replicate) or a value")
        if replicate is not None:
            raise SpecError("population.seed.replicate: set on a seed that was given as a plain "
                            "integer, which cannot be replicated; give the seed as "
                            "{project, replicate} instead")
        return _count(value, "population.seed.value"), None
    return None, (0 if project is None else _count(project, "population.seed.project"),
                  0 if replicate is None else _count(replicate, "population.seed.replicate"))


def complete_population(population: Mapping | PopulationSpec) -> dict:
    """The complete form of a population sheet (see the module docstring)."""
    pop: dict[str, Any] = copy.deepcopy(population.to_dict() if isinstance(population, Spec)
                                        else dict(population))
    if pop.get("schema", POPULATION_SCHEMA) != POPULATION_SCHEMA:
        raise SpecError(f"population.schema: {pop['schema']!r} is not {POPULATION_SCHEMA!r}; "
                        "this version cannot read it")
    seed, pair = _seed_parts(pop.get("seed"))
    n_phases = len(pop.get("schedule") or ())
    added = pop.get("added_traits")
    if added is not None:
        pop["added_traits"] = [({**a, "after": n_phases}
                                if isinstance(a, Mapping) and a.get("after") is None else a)
                               for a in added]
    if pop.get("pedigree") is not None:
        from ..simulation.designed import read_pedigree

        pop["pedigree"] = read_pedigree(pop["pedigree"]).to_dict()
    # the value of a derived seed is filled in below, once the population is complete
    pop["seed"] = {"project": None if pair is None else pair[0],
                   "replicate": None if pair is None else pair[1], "value": seed or 0}
    spec = PopulationSpec.from_dict(pop, _loc="population")
    if spec.storage == "auto":
        spec = spec.replace(storage="dense" if spec.genome.unlinked else "mosaic")
    if spec.storage == "mosaic" and "crossover_draw" not in spec.storage_options:
        spec = spec.replace(storage_options={**spec.storage_options, "crossover_draw": "keyed"})
    out = spec.to_dict()
    if seed is None:
        out["seed"] = {"project": pair[0], "replicate": pair[1],
                       "value": derive_seed(*pair, seed_digest(out))}
    return PopulationSpec.from_dict(out).to_dict()


def seed_digest(population: Mapping) -> str:
    """The digest a derived seed's ``value`` is taken of: the population node's spec (a complete
    population, as a dict) without its seed and with ``keep_genotypes: null``."""
    # Traits that do not drive mating cannot change the pedigree, so they are not part of
    # what the seed is derived from: studies that differ only in such traits get the same
    # seed and share one population node in simmgr (`integration.split`).
    from ..integration.split import split_traits

    # Nor is the retention (what the study asks of the population changes it, not the
    # pedigree), so the split ignores it too.
    node = split_traits(dict(population), redraw_traits=True).population
    without = {k: v for k, v in node.items() if k != "seed"}
    without["keep_genotypes"] = None
    return digest(without)


def with_replicate(spec: Mapping, replicate: int, *, population_digest: str | None = None) -> dict:
    """A complete study spec at another replicate: a copy with ``population.seed.replicate`` set
    and the seed's ``value`` derived again. It equals ``complete`` of the sheet with that replicate
    (completion depends on the replicate only through the seed), without completing again.

    ``spec`` must be complete with a derived seed (``project`` set). ``population_digest`` is
    `seed_digest` of its population, which does not depend on the replicate; give it to stamp
    many replicates of one completion."""
    seed = spec["population"]["seed"]
    if seed.get("project") is None:
        raise SpecError("population.seed: a seed given as a plain integer cannot be replicated")
    pd = seed_digest(spec["population"]) if population_digest is None else population_digest
    r = _count(replicate, "population.seed.replicate")
    out = copy.deepcopy(dict(spec))
    out["population"]["seed"] = {"project": seed["project"], "replicate": r,
                                 "value": derive_seed(seed["project"], r, pd)}
    return out


def _canonical_measurement(m):
    """The measurement with its quantity in canonical form (anything else is left for
    `StudySpec` to validate)."""
    if not isinstance(m, Mapping) or not isinstance(m.get("quantity"), (str, Mapping)):
        return m
    try:
        return {**m, "quantity": canonical_quantity(m["quantity"])}
    except ValueError as e:
        raise SpecError(f"measurements[{m.get('id')!r}].quantity: {e}") from e


def _check_redraws(out: dict) -> tuple[list, list]:
    """Refuse a draw that cannot take effect and a redraw that has no meaning (see the module
    notes); returns the traits that will be computed after the population (those of the ``traits``
    node), which the retention depends on, and the names of those a redraw covers (see
    ``redraw_traits`` in `study.spec`)."""
    from ..integration.split import _driving, split_traits
    from ..traits.architecture import Trait

    pop, redraw = out["population"], out["redraw"]
    for level in ("traits", "founders"):
        if out["draws"][level] and level not in redraw:
            raise SpecError(f"draws.{level} = {out['draws'][level]}: the study does not say it redraws "
                            f"the {level}; add `redraw: [{level}]` to the study (the same in every study "
                            "of the scenario, so that all draws share their population)")
    if "founders" in redraw:
        names = [t["name"] for t in (pop.get("traits") or {}).get("traits") or ()]
        names += [a["trait"]["name"] for a in pop.get("added_traits") or ()]
        driving = sorted(_driving(pop, names))
        if driving:
            raise SpecError(f"redraw: [founders] but {', '.join(driving)} drives mating or fertility: "
                            "redrawing the founders would make a different pedigree, and a founder "
                            "redraw holds the pedigree and the transmissions fixed")
    if "traits" not in redraw:
        return [], []
    split = split_traits(pop, redraw_traits=True)
    by_name = {t["name"]: Trait.from_dict(t) for t in (pop.get("traits") or {}).get("traits") or ()}
    stuck = []
    for n in split.stayed:
        # correlated effects are drawn together, so such a trait has something to redraw
        if split.why[n].startswith("its effects are correlated") or _random(by_name[n].to_dict()):
            stuck.append(f"{n} ({split.why[n]})")
    stuck += [f"{a['trait']['name']} (it was added before the last phase)"
              for a in split.kept_added if added_trait_is_random(a)]
    covered = [a["trait"]["name"] for a in split.added if added_trait_is_random(a)]
    if stuck and not covered:
        # a trait that cannot leave the population is left as it is (its genomes depend on its
        # effects); the redraw is refused only when no trait is left that it could redraw
        raise SpecError("redraw: [traits] but " + "; ".join(stuck) + " cannot leave the population: the "
                        "genomes then depend on its effects, so there is no redrawing the effects on "
                        "fixed genomes, and no other trait of the study can be redrawn; a claim of "
                        "this scenario needs replicate populations (replicate_level: population) "
                        "instead")
    return [AddedTrait.from_dict(a).trait for a in split.added], covered


def _random(trait: dict) -> bool:
    """Whether the effect draw of a declared trait (dict) has anything random in it."""
    return added_trait_is_random({"trait": trait, "draw_key": None})


def _sheet_mating_revision(pop: Mapping) -> dict:
    """A sheet's rounds mating that does not write ``revision`` is new: revision 2. Decoded alone,
    a mating dict without it is a record made before the field existed, revision 1 (D-0250)."""
    def fill(m):
        if isinstance(m, Mapping) and m.get("kind") is None and "revision" not in m:
            return {**m, "revision": 2}
        return m

    pop = dict(pop)
    if pop.get("mating") is not None:
        pop["mating"] = fill(pop["mating"])
    if isinstance(pop.get("schedule"), (list, tuple)):
        pop["schedule"] = [{**ph, "mating": fill(ph["mating"])}
                           if isinstance(ph, Mapping) and ph.get("mating") is not None else ph
                           for ph in pop["schedule"]]
    return pop


def complete(sheet: Mapping | StudySpec, *, completed: bool | None = None) -> dict:
    """The complete spec of a study sheet: plain JSON, every default written, every seed
    resolved (``{project, replicate, value}``), idempotent. Raises `SpecError` (with the location) for anything invalid.

    ``completed`` says whether ``sheet`` is itself a completion (so its ``keep_genotypes`` is a
    resolved value that more measurements may raise, not a request); by default it is when the
    sheet carries a ``tool`` block."""
    d: dict[str, Any] = copy.deepcopy(sheet.to_dict() if isinstance(sheet, Spec) else dict(sheet))
    if d.get("schema", STUDY_SCHEMA) != STUDY_SCHEMA:
        raise SpecError(f"schema: {d['schema']!r} is not {STUDY_SCHEMA!r}; this version cannot "
                        "read it")
    from ..profiles.study import expand, uses_profiles

    if uses_profiles(d):
        d = expand(d)       # population.profile, cohorts.*.ascertain.profile, simulation
    if "population" not in d:
        raise SpecError("StudySpec: missing required field 'population'")
    tool = d.get("tool")
    if tool is not None:
        got = dict(tool) if isinstance(tool, Mapping) else {}
        if got.get("name") != "popstatgensim" or got.get("behavior") != BEHAVIOR:
            raise SpecError(f"tool: the spec was completed by {tool!r}, but this version is "
                            f"popstatgensim with behavior {BEHAVIOR}; complete it again from "
                            "the sheet it came from")
    was_completed = tool is not None if completed is None else completed
    if not was_completed and isinstance(d["population"], Mapping):
        d["population"] = _sheet_mating_revision(d["population"])
    d["population"] = complete_population(d["population"])
    d["measurements"] = [_canonical_measurement(m) for m in d.get("measurements") or ()]
    d["tool"] = {"name": "popstatgensim", "behavior": dict(BEHAVIOR)}
    if isinstance(d.get("redraw"), (list, tuple)) and all(isinstance(r, str) for r in d["redraw"]):
        d["redraw"] = sorted(set(d["redraw"]))
    out = StudySpec.from_dict(d).to_dict()
    redrawn, covered = _check_redraws(out)
    out["redraw_traits"] = covered
    out["population"] = resolve_keep(out["population"], out, redrawn, completed=was_completed)
    return StudySpec.from_dict(out).to_dict()
