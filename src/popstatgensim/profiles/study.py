"""Profiles in the study spec: what `study.complete` does with the three profile keys.

A study sheet names profiles with three keys (design section 4.3)::

    population:
      profile: {ref: population:uk_1900_1970@3, n_per_generation: 1000000,
                params: {...}}                    # params: optional (use or override)
      traits: {...}                               # slots stay ordinary fields
      seed: {project: 1, replicate: 0}
    cohorts:
      ukb:  {ascertain: {profile: ascertainment:ukb_like@3}}
      null: {ascertain: {profile: ascertainment:uniform, n: 20000,
                         eligible: {birth_year: [1937, 1970]}}}

    # or, for a pair, one key that writes both of the above:
    simulation: {ref: simulation:ukb_like@3, n_cohort: 20000}

**Population.** ``population.profile`` builds the population spec of the profile at
``n_per_generation`` (`PopulationProfile.spec`). ``params`` change the profile's parameters
(`PopulationProfile.modify`: a fixed one is an override and the profile becomes ``+mods``, a free
one is a use parameter). Next to ``profile`` the population may have only ``seed`` and the
profile's **slots** (``genome``, ``traits``, ... as the version lists them): every other field is
the profile's to write, and giving one is refused (change it through ``params``).

**Cohorts.** ``ascertain: {profile: <ref>, <param>: <value>, ...}`` writes the profile's design in
the stage language; the other keys are its parameters (free ones such as ``n`` for ``uniform``, or
overrides). When the population comes from a profile, the ascertainment profile's ``requires`` are
matched against its ``provides`` (a hard mismatch is refused) and the mode is recorded:
``fitted`` (drawn from the population it was fitted on), ``transport`` (another population, D-0127)
or ``unfitted`` (a generic profile). An ad hoc population is not checked here; the design itself
fails when drawn if the population lacks what it reads.

**Simulation.** ``simulation: {ref, n_cohort, cohort, population, ascertainment}`` writes
``population.profile`` (the simulation's population part, sized from its yield,
`SimulationProfile.population_size`) and the cohort ``cohort`` (default: the simulation profile's
name) with ``ascertain: {profile: <its ascertainment part>}``; ``population`` and
``ascertainment`` are parameter changes of the parts (`SimulationProfile.modify`). The population
may still give ``seed`` and slots, and the cohort other steps (``n``, ``seed_key``, ...), but not
its own ``profile`` or ``ascertain``. Seeds are the study's (the population seed and the cohort's
``seed_key`` streams), not `SimulationProfile.cohort`'s pair of derived seeds.

**What completion writes.** Each reference is pinned (``ascertainment:uniform`` becomes
``ascertainment:uniform@1``) and the expansion is written next to it: the population's fields,
the cohort's ``design``, and a ``provenance`` block in each of the three places (label, digest,
status, overrides and use parameters, mode, compatibility, notes, and ``request``, the digest of
the request it was expanded from). The keys themselves stay, so a sheet's paths such as
``population.profile.ref`` or ``cohorts.ukb.ascertain.profile`` exist in the completion (simmgr
can make an axis of them). A completed spec is complete without the registry: completing it again
keeps each expansion whose request is unchanged, and refuses one whose request was edited after
completion (complete the sheet instead), so a later edit of a draft profile never changes an old
complete spec (design section 2.7).

**Identity.** The reference is provenance, not identity: the population node's spec and the seed
are taken without ``population.profile`` (`integration.split.split_traits`), and a cohort node
holds only its design (`study.spec.ascertain_design`). A study written out by hand with the same
content shares their nodes.
"""

from __future__ import annotations

import copy
from typing import Any, Mapping

from ..core.errors import SpecError
from .refs import ProfileError, Ref

__all__ = ["expand", "uses_profiles", "POPULATION_PROFILE_KEYS", "SIMULATION_KEYS",
           "ASCERTAIN_RESERVED"]

#: Keys of ``population.profile``.
POPULATION_PROFILE_KEYS = ("ref", "n_per_generation", "params", "provenance")
#: Keys of ``simulation``.
SIMULATION_KEYS = ("ref", "n_cohort", "cohort", "population", "ascertainment", "provenance")
#: Keys of ``ascertain: {profile: ...}`` that are not parameters of the profile.
ASCERTAIN_RESERVED = ("profile", "design", "provenance")


def _is_profile_ascertain(a) -> bool:
    return isinstance(a, Mapping) and "profile" in a


def uses_profiles(sheet: Mapping) -> bool:
    """True when a study sheet (or complete spec) uses any of the three profile keys."""
    if not isinstance(sheet, Mapping):
        return False
    if sheet.get("simulation") is not None:
        return True
    pop = sheet.get("population")
    if isinstance(pop, Mapping) and pop.get("profile") is not None:
        return True
    cohorts = sheet.get("cohorts")
    return isinstance(cohorts, Mapping) and any(
        isinstance(c, Mapping) and _is_profile_ascertain(c.get("ascertain"))
        for c in cohorts.values())


def _request_digest(obj) -> str:
    from ..study.canonical import digest

    return digest(obj)


def _int(v, where: str, low: int) -> int:
    if isinstance(v, bool) or not isinstance(v, (int, float)) or not float(v).is_integer() \
            or v < low:
        raise SpecError(f"{where}: expected an integer >= {low}, got {v!r}")
    return int(v)


def _mapping(v, where: str) -> dict:
    if v is None:
        return {}
    if not isinstance(v, Mapping):
        raise SpecError(f"{where}: expected a mapping of parameter values, got {v!r}")
    return dict(v)


def _keys(block: Mapping, allowed, where: str) -> None:
    extra = sorted(set(block) - set(allowed))
    if extra:
        raise SpecError(f"{where}: unknown keys {extra}; allowed: {', '.join(allowed)}")


def _pinned_text(text, kind: str, where: str) -> str | None:
    """The reference as written, if it already names a version (None when it does not)."""
    try:
        r = Ref.parse(text, kind)
    except ProfileError as e:
        raise SpecError(f"{where}: {e}") from None
    return str(r) if r.pinned else None


def _kept(prov, request: dict, where: str) -> bool:
    """Whether an expansion written by an earlier completion stands: True when its request is
    unchanged; refused when the request was edited after completion."""
    if prov is None:
        return False
    if not isinstance(prov, Mapping) or "request" not in prov:
        raise SpecError(f"{where}.provenance: written by completion; remove it from the sheet")
    if prov["request"] != _request_digest(request):
        raise SpecError(f"{where}: the profile request was edited after the spec was completed; "
                        "complete the sheet it came from instead of an edited complete spec")
    return True


def _registry(registry):
    if registry is not None:
        return registry
    from . import registry as default

    return default()


class _Ctx:
    def __init__(self, registry):
        self._given = registry
        self._reg = None

    @property
    def reg(self):
        if self._reg is None:
            self._reg = _registry(self._given)
        return self._reg


# -- simulation -------------------------------------------------------------------------------------

def _expand_simulation(d: dict, ctx: _Ctx) -> None:
    where = "simulation"
    s = d["simulation"]
    if not isinstance(s, Mapping):
        raise SpecError(f"{where}: expected {{ref, n_cohort, ...}}, got {s!r}")
    s = dict(s)
    _keys(s, SIMULATION_KEYS, where)
    for k in ("ref", "n_cohort"):
        if k not in s:
            raise SpecError(f"{where}: needs {k!r}")
    n_cohort = _int(s["n_cohort"], f"{where}.n_cohort", 1)
    pop_params = _mapping(s.get("population"), f"{where}.population")
    asc_params = _mapping(s.get("ascertainment"), f"{where}.ascertainment")
    pinned = _pinned_text(s["ref"], "simulation", f"{where}.ref")
    prov = s.get("provenance")
    if pinned is not None:
        request = {"ref": pinned, "n_cohort": n_cohort, "cohort": s.get("cohort"),
                   "population": pop_params, "ascertainment": asc_params}
        if _kept(prov, request, where):
            return
    elif prov is not None:
        raise SpecError(f"{where}.provenance: written by completion; remove it from the sheet")
    try:
        sim = ctx.reg.simulation(s["ref"])
        if pop_params or asc_params:
            sim = sim.modify(population=pop_params, ascertainment=asc_params)
        n = sim.population_size(n_cohort)
    except ProfileError as e:
        raise SpecError(f"{where}: {e}") from None
    ref = str(sim.ref)
    name = s.get("cohort") or sim.ref.name
    if not isinstance(name, str) or not name:
        raise SpecError(f"{where}.cohort: expected a cohort name, got {name!r}")
    pop = d.get("population")
    pop = {} if pop is None else dict(pop)
    if pop.get("profile") is not None:
        raise SpecError(f"{where}: the population is the simulation profile's; remove "
                        "population.profile (or the simulation key)")
    pop["profile"] = {"ref": str(sim.part_refs["population"]), "n_per_generation": n,
                      "params": {**sim.part_overrides.get("population", {}), **pop_params}}
    d["population"] = pop
    cohorts = dict(d.get("cohorts") or {})
    mine = dict(cohorts.get(name) or {})
    if mine.get("ascertain") is not None:
        raise SpecError(f"{where}: the cohort {name!r} is drawn by the simulation profile's "
                        f"ascertainment; remove cohorts.{name}.ascertain (or name another "
                        "cohort with simulation.cohort)")
    mine["ascertain"] = {"profile": str(sim.part_refs["ascertainment"]),
                         **sim.part_overrides.get("ascertainment", {}), **asc_params}
    d["cohorts"] = {name: mine, **{k: v for k, v in cohorts.items() if k != name}}
    s["ref"] = ref
    s["n_cohort"] = n_cohort
    s["cohort"] = name
    s["population"], s["ascertainment"] = pop_params, asc_params
    request = {"ref": ref, "n_cohort": n_cohort, "cohort": name,
               "population": pop_params, "ascertainment": asc_params}
    s["provenance"] = {
        "request": _request_digest(request), "label": sim.label, "digest": sim.digest,
        "status": sim.status, "cohort": name, "cohort_yield": sim.cohort_yield,
        "n_per_generation": n, "export_layout": sim.export_layout,
        "parts": sim._parts(), "overrides": copy.deepcopy(sim.overrides)}
    d["simulation"] = s


# -- population -------------------------------------------------------------------------------------

def _expand_population(d: dict, ctx: _Ctx) -> dict | None:
    """Expand ``population.profile``; returns ``{label, provides}`` of the population profile (None
    when the population is ad hoc)."""
    pop = d.get("population")
    if not isinstance(pop, Mapping) or pop.get("profile") is None:
        return None
    where = "population.profile"
    block = pop["profile"]
    if isinstance(block, str):
        raise SpecError(f"{where}: give {{ref: {block}, n_per_generation: <size>}}")
    if not isinstance(block, Mapping):
        raise SpecError(f"{where}: expected {{ref, n_per_generation, params}}, got {block!r}")
    block = dict(block)
    _keys(block, POPULATION_PROFILE_KEYS, where)
    for k in ("ref", "n_per_generation"):
        if k not in block:
            raise SpecError(f"{where}: needs {k!r}")
    n = _int(block["n_per_generation"], f"{where}.n_per_generation", 2)
    params = _mapping(block.get("params"), f"{where}.params")
    pinned = _pinned_text(block["ref"], "population", f"{where}.ref")
    prov = block.get("provenance")
    if pinned is not None:
        request = {"ref": pinned, "n_per_generation": n, "params": params}
        if _kept(prov, request, where):
            return {"label": prov.get("label"), "provides": prov.get("provides") or {}}
    elif prov is not None:
        raise SpecError(f"{where}.provenance: written by completion; remove it from the sheet")
    try:
        P = ctx.reg.population(block["ref"], **params)
    except ProfileError as e:
        raise SpecError(f"{where}: {e}") from None
    slots = {k: v for k, v in pop.items() if k not in ("profile", "seed", "schema")}
    bad = sorted(set(slots) - set(P.slots))
    if bad:
        raise SpecError(f"population: {', '.join(bad)} {'is' if len(bad) == 1 else 'are'} "
                        f"written by the profile {P.label}; next to population.profile give only "
                        f"seed and its slots ({', '.join(sorted(P.slots)) or 'none'}), and change "
                        "its parameters in population.profile.params")
    try:
        ps, record = P._prepare(n, 0, True, slots)
    except ProfileError as e:
        raise SpecError(f"{where}: {e}") from None
    out = ps.to_dict()
    out.pop("seed", None)
    if "seed" in pop:
        out["seed"] = pop["seed"]
    ref = str(P.ref)
    request = {"ref": ref, "n_per_generation": n, "params": params}
    rec = record.to_dict()
    out["profile"] = {
        "ref": ref, "n_per_generation": n, "params": params,
        "provenance": {"request": _request_digest(request), "label": P.label, "digest": P.digest,
                       "status": P.status, "overrides": rec.get("overrides", {}),
                       "use": rec.get("use", {}), "behavior": rec.get("behavior", {}),
                       "size": rec.get("size"), "slots": rec.get("slots", {}),
                       "provides": rec.get("provides") or {}, "notes": list(rec.get("notes", ()))}}
    d["population"] = out
    return {"label": P.label, "provides": dict(P.provides)}


# -- cohorts ----------------------------------------------------------------------------------------

def _expand_cohort(d: dict, name: str, population: dict | None, ctx: _Ctx) -> None:
    c = d["cohorts"][name]
    if not isinstance(c, Mapping) or not _is_profile_ascertain(c.get("ascertain")):
        return
    where = f"cohorts.{name}.ascertain"
    a = dict(c["ascertain"])
    params = {k: v for k, v in a.items() if k not in ASCERTAIN_RESERVED}
    pop_label = None if population is None else population["label"]
    pinned = _pinned_text(a["profile"], "ascertainment", f"{where}.profile")
    prov = a.get("provenance")
    if pinned is not None:
        request = {"profile": pinned, "params": params, "population": pop_label}
        if _kept(prov, request, where):
            if "design" not in a:
                raise SpecError(f"{where}: the design written by completion is missing")
            return
    elif prov is not None or "design" in a:
        raise SpecError(f"{where}: design and provenance are written by completion; remove them "
                        "from the sheet")
    try:
        A = ctx.reg.ascertainment(a["profile"], **params)
        facts = {} if population is None else population["provides"]
        report = None
        if population is not None:
            from .requirements import match

            report = match(A.requires, facts, against=pop_label).raise_if_hard(A.label)
        design = A.design(facts).to_dict()
    except ProfileError as e:
        raise SpecError(f"{where}: {e}") from None
    notes = []
    if A.fitted_on is None:
        mode = "unfitted"
    elif pop_label == str(A.fitted_on):
        mode = "fitted"
    else:
        mode = "transport"
        notes.append(f"transported: knob values as fitted on {A.fitted_on}, drawn from "
                     f"{pop_label or 'an ad hoc population'}")
    if report is None:
        notes.append("compatibility not checked: the population has no profile")
    else:
        notes += [f"{f.feature}: {f.reason}" for f in report.soft]
    if A.status == "draft":
        notes.append(f"{A.ref} is a draft: its values may still change in place")
    notes += [f"draft: {p}" for p in A.problems()] if A.status == "draft" else []
    ref = str(A.ref)
    request = {"profile": ref, "params": params, "population": pop_label}
    new = {"profile": ref, **params, "design": design,
           "provenance": {"request": _request_digest(request), "label": A.label,
                          "digest": A.digest, "status": A.status, "mode": mode,
                          "fitted_on": None if A.fitted_on is None else str(A.fitted_on),
                          "population": pop_label, "overrides": dict(A.overrides),
                          "use": dict(A.use),
                          "behavior": {A.family_name: A._family_cls.behavior},
                          "compatibility": None if report is None else report.to_dict(),
                          "notes": notes}}
    d["cohorts"][name] = {**c, "ascertain": new}


# -- entry point ------------------------------------------------------------------------------------

def expand(sheet: Mapping, registry=None) -> dict:
    """The sheet with its profile keys expanded (see the module notes); a sheet that uses none is
    returned unchanged (a copy). ``registry``: the `Registry` to read (default: the default
    registry, `profiles.registry`); it is read only when something has to be expanded. Errors are
    `SpecError` with the location."""
    d = copy.deepcopy(dict(sheet))
    if not uses_profiles(d):
        return d
    ctx = _Ctx(registry)
    if d.get("simulation") is not None:
        _expand_simulation(d, ctx)
    elif "simulation" in d:
        del d["simulation"]
    population = _expand_population(d, ctx)
    cohorts = d.get("cohorts")
    if isinstance(cohorts, Mapping):
        d["cohorts"] = dict(cohorts)
        for name in list(d["cohorts"]):
            _expand_cohort(d, name, population, ctx)
    return d
