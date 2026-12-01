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
* **Added traits.** ``after: null`` becomes the number of phases in the schedule.
* **The pedigree** of a designed population is written in its normalized form (string ids,
  ``schema``, ``matings``).
* **The tool block** ``tool: {name, behavior}`` with the behavior version of each node kind
  (`BEHAVIOR`); a sheet that already carries a different block is refused.

* **Draws.** ``draws: {founders: 0, traits: 0, cohort: 0}`` is written when missing (see `study.spec`).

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
from .spec import POPULATION_SCHEMA, STUDY_SCHEMA, PopulationSpec, StudySpec

__all__ = ["BEHAVIOR", "complete", "complete_population", "derive_seed"]

#: Behavior version per node kind: bump a kind's number by hand when the same complete spec
#: would produce different output (a changed random stream, a fixed bug in a kernel).
BEHAVIOR: dict[str, int] = {"population": 2, "traits": 1, "cohort": 1, "records": 1,
                            "measure": 1, "estimate": 1, "export": 1}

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
    out = spec.to_dict()
    if seed is None:
        # Traits that do not drive mating cannot change the pedigree, so they are not part of
        # what the seed is derived from: studies that differ only in such traits get the same
        # seed and share one population node in simmgr (`integration.split`).
        from ..integration.split import split_traits

        node = split_traits(out).population
        without = {k: v for k, v in node.items() if k != "seed"}
        out["seed"] = {"project": pair[0], "replicate": pair[1],
                       "value": derive_seed(*pair, digest(without))}
    return PopulationSpec.from_dict(out).to_dict()


def _canonical_measurement(m):
    """The measurement with its quantity in canonical form (anything else is left for
    `StudySpec` to validate)."""
    if not isinstance(m, Mapping) or not isinstance(m.get("quantity"), (str, Mapping)):
        return m
    try:
        return {**m, "quantity": canonical_quantity(m["quantity"])}
    except ValueError as e:
        raise SpecError(f"measurements[{m.get('id')!r}].quantity: {e}") from e


def complete(sheet: Mapping | StudySpec) -> dict:
    """The complete spec of a study sheet: plain JSON, every default written, every seed
    resolved (``{project, replicate, value}``), idempotent. Raises `SpecError` (with the location) for anything invalid."""
    d: dict[str, Any] = copy.deepcopy(sheet.to_dict() if isinstance(sheet, Spec) else dict(sheet))
    if d.get("schema", STUDY_SCHEMA) != STUDY_SCHEMA:
        raise SpecError(f"schema: {d['schema']!r} is not {STUDY_SCHEMA!r}; this version cannot "
                        "read it")
    if "population" not in d:
        raise SpecError("StudySpec: missing required field 'population'")
    tool = d.get("tool")
    if tool is not None:
        got = dict(tool) if isinstance(tool, Mapping) else {}
        if got.get("name") != "popstatgensim" or got.get("behavior") != BEHAVIOR:
            raise SpecError(f"tool: the spec was completed by {tool!r}, but this version is "
                            f"popstatgensim with behavior {BEHAVIOR}; complete it again from "
                            "the sheet it came from")
    d["population"] = complete_population(d["population"])
    d["measurements"] = [_canonical_measurement(m) for m in d.get("measurements") or ()]
    d["tool"] = {"name": "popstatgensim", "behavior": dict(BEHAVIOR)}
    return StudySpec.from_dict(d).to_dict()
