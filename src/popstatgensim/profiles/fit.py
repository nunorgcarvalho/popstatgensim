"""Fit records and the fit driver (design sections 2.3 and 2.5; phase P5).

A **fit record** (schema ``psgs.profile_fit/1``) is the stored account of how a simulation
profile's knobs were fitted: which knob, on which side (population or ascertainment), at which
level (``inner``: design knobs on a fixed population; ``outer``: population knobs, one population
per point; ``secant``: one knob at a time after the inner fit; ``measured``: the yield; ``input``:
taken as given), to which targets, by what method, at what scale, with which results and at what
cost. It is JSON, kept at ``profiles/data/fits/<simulation>/<version>.json`` and named by the
simulation profile's ``fit:`` field (`SimulationProfile.fit_record`). Records hold aggregates
only (numbers, short strings and lists or mappings of them), never individual-level data.

Keys of a record:

==============  ==================================================================================
``schema``      ``"psgs.profile_fit/1"``
``profile``     the simulation profile fitted (``simulation:ukb_like@3``)
``how``         ``"fit_driver"`` (written by `fit`) or ``"entered"`` (entered from existing
                numbers, e.g. the fits run before the profiles existed)
``date``        when the record was written (ISO date)
``digests``     ``{simulation, population: {ref, digest}, ascertainment: {ref, digest}}`` of the
                profiles the record vouches for
``scale``       population size per generation, generations, sites, seeds
``knobs``       list of ``{name, owner, level, target, value, start, bounds, previous, ...}``
``targets``     list of ``{name, set, value, level, use, correction, ...}``
``method``      ``{inner: {...}, secant: [...], outer: [grid, ...]}``; a grid is ``{name,
                params, points: [{..., chosen}], rule}``
``results``     list of ``{name, description, population, cohorts, ..., rows: [row, ...]}``; a row
                is ``{quantity, label, target, achieved, sd, ratio, unit, text, ...}``
``cost``        list of ``{step, wall, peak_gb, where}``
``code``        ``{commit, behavior}``
``provenance``  where the numbers came from (sources, tasks, jobs)
``notes``       list of strings
==============  ==================================================================================

The **fit driver** `fit` refits a simulation profile on a population of a given size: an outer
grid over population parameters (a new population per point), on each the inner fit of the
ascertainment knobs (`cohort.calibration.calibrate_design`), optional secant steps for single
knobs, and verification cohorts; the chosen point is the one whose verification is closest to
the outer targets. It returns a `FitRecord`; `FitRecord.save_profile` saves the refit as a new
(draft) simulation profile whose ``overrides`` hold the refitted values (D-0127: refit is
explicit, transport the default).

**Knob names.** A knob is a parameter of either part. A dotted name (``later_move.prob``) is a key
of a mapping parameter, the rest of the mapping kept. Ascertainment knobs can be inner, secant or
fixed; population knobs are outer (a population per value) or, when they are **post-build**
parameters of the population family (`PopulationFamily.post_build_fields`, such as version 3's
``later_move``, which changes no genealogy), secant knobs fitted on the built population
(`PopulationProfile.modify_built`) or outer knobs whose points share one built population.

The driver runs from the command line too, from flags or a **fit sheet** (`fit_sheet`):
``python -m popstatgensim profiles fit SHEET.yaml -o record.json --save ROOT NAME@VERSION``.

The tables of ``docs/architecture/ukb_like_cohort.md`` are generated from the records
(`profiles.fit_tables`).
"""

from __future__ import annotations

import copy
import dataclasses
import datetime
import itertools
import json
import math
import os
import time
from typing import Any, Callable, Mapping, Sequence

from .refs import ProfileError, Ref

__all__ = ["FIT_SCHEMA", "FitRecord", "fit", "fit_sheet", "read_fit_sheet", "record_problems",
           "FIT_SHEET_KEYS"]

FIT_SCHEMA = "psgs.profile_fit/1"

_KEYS = {"schema", "profile", "how", "date", "digests", "scale", "knobs", "targets", "method",
         "results", "cost", "code", "provenance", "notes", "start"}
_OWNERS = {"population", "ascertainment", "simulation"}
_LEVELS = {"inner", "outer", "secant", "measured", "input", "fixed"}
_HOW = {"fit_driver", "entered"}


def _check_aggregate(v, loc: str, depth: int = 0) -> None:
    """Records hold aggregates: numbers, strings, booleans, None, and short lists or mappings."""
    if depth > 8:
        raise ProfileError(f"{loc}: nested too deeply for an aggregate")
    if v is None or isinstance(v, (bool, int, float, str)):
        return
    if isinstance(v, Mapping):
        for k, x in v.items():
            if not isinstance(k, str):
                raise ProfileError(f"{loc}: keys must be strings")
            _check_aggregate(x, f"{loc}.{k}", depth + 1)
        return
    if isinstance(v, (list, tuple)):
        if len(v) > 1000:
            raise ProfileError(f"{loc}: {len(v)} entries; a fit record holds aggregates, not "
                               "per-person arrays")
        for i, x in enumerate(v):
            _check_aggregate(x, f"{loc}[{i}]", depth + 1)
        return
    raise ProfileError(f"{loc}: {type(v).__name__} is not an aggregate value")


def _get(params: Mapping, name: str):
    """The value of a (dotted) knob name in a part's parameters (None when absent)."""
    v: Any = params
    for k in name.split("."):
        if not isinstance(v, Mapping):
            return None
        v = v.get(k)
    return v


def _changes(params: Mapping, values: Mapping[str, Any]) -> dict:
    """``{parameter: new value}`` for knob values given by (dotted) name: a dotted name changes
    one key of a mapping parameter and keeps the rest."""
    out: dict = {}
    for name, v in values.items():
        path = name.split(".")
        top = path[0]
        if len(path) == 1:
            out[top] = v
            continue
        cur = out.get(top, params.get(top))
        if not isinstance(cur, Mapping):
            raise ProfileError(f"knob {name!r}: the parameter {top!r} is not a mapping "
                               f"(it is {cur!r})")
        cur = copy.deepcopy(dict(cur))
        node = cur
        for k in path[1:-1]:
            node[k] = dict(node.get(k) or {})
            node = node[k]
        node[path[-1]] = v
        out[top] = cur
    return out


class FitRecord:
    """A fit record (see the module notes): a validated dict with accessors."""

    def __init__(self, doc: Mapping, where: str = "fit record"):
        doc = copy.deepcopy(dict(doc))
        extra = set(doc) - _KEYS
        if extra:
            raise ProfileError(f"{where}: unknown keys {sorted(extra)}")
        if doc.get("schema") != FIT_SCHEMA:
            raise ProfileError(f"{where}: schema must be {FIT_SCHEMA!r}, got {doc.get('schema')!r}")
        for key in ("profile", "knobs", "targets", "results"):
            if key not in doc:
                raise ProfileError(f"{where}: a fit record needs {key!r}")
        r = Ref.parse(doc["profile"])
        if r.kind != "simulation" or not r.pinned:
            raise ProfileError(f"{where}: profile must be a pinned simulation reference, got "
                               f"{doc['profile']!r}")
        if doc.get("how", "fit_driver") not in _HOW:
            raise ProfileError(f"{where}: how must be one of {sorted(_HOW)}")
        _check_aggregate(doc, where)
        for i, k in enumerate(doc["knobs"]):
            if not isinstance(k, Mapping) or "name" not in k:
                raise ProfileError(f"{where}: knobs[{i}] needs a name")
            if k.get("owner") not in _OWNERS:
                raise ProfileError(f"{where}: knob {k['name']!r}: owner must be one of "
                                   f"{sorted(_OWNERS)}")
            if k.get("level") not in _LEVELS:
                raise ProfileError(f"{where}: knob {k['name']!r}: level must be one of "
                                   f"{sorted(_LEVELS)}")
        for i, t in enumerate(doc["targets"]):
            if not isinstance(t, Mapping) or "name" not in t:
                raise ProfileError(f"{where}: targets[{i}] needs a name")
        names = [x.get("name") for x in doc["results"]]
        if len(set(names)) != len(names) or None in names:
            raise ProfileError(f"{where}: results need distinct names")
        for res in doc["results"]:
            qs = [row.get("quantity") for row in res.get("rows", ())]
            if None in qs or len(set(qs)) != len(qs):
                raise ProfileError(f"{where}: result {res['name']!r}: rows need distinct "
                                   "quantities")
        self.doc, self.where = doc, where

    # -- reading and writing ----------------------------------------------------------------------

    @classmethod
    def read(cls, path: str) -> "FitRecord":
        try:
            with open(path) as f:
                doc = json.load(f)
        except (OSError, json.JSONDecodeError) as e:
            raise ProfileError(f"{path}: cannot read fit record: {e}") from None
        return cls(doc, where=path)

    def to_dict(self) -> dict:
        return copy.deepcopy(self.doc)

    def write(self, path: str) -> str:
        os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
        with open(path, "w") as f:
            json.dump(self.doc, f, indent=1)
            f.write("\n")
        return path

    # -- accessors --------------------------------------------------------------------------------

    @property
    def profile(self) -> Ref:
        return Ref.parse(self.doc["profile"])

    @property
    def knobs(self) -> list[dict]:
        return self.doc["knobs"]

    @property
    def results(self) -> list[dict]:
        return self.doc["results"]

    def knob(self, name: str) -> dict:
        for k in self.knobs:
            if k["name"] == name:
                return k
        raise KeyError(f"{self.doc['profile']}: no knob {name!r}")

    def result(self, name: str) -> dict:
        for r in self.results:
            if r["name"] == name:
                return r
        raise KeyError(f"{self.doc['profile']}: no result {name!r} (have "
                       f"{', '.join(r['name'] for r in self.results)})")

    def grid(self, name: str | None = None) -> dict:
        """An outer grid of the method (the only one when ``name`` is None)."""
        grids = (self.doc.get("method") or {}).get("outer") or []
        if name is None and len(grids) == 1:
            return grids[0]
        for g in grids:
            if g.get("name") == name:
                return g
        raise KeyError(f"{self.doc['profile']}: no outer grid {name!r}")

    def fitted(self) -> dict:
        """``{owner: {knob: value}}`` of the fitted knobs (levels inner, outer, secant); a knob
        is named as in the fit (dotted for a key of a mapping parameter). `save_profile` turns
        them into the parameters a refit saved as a new profile holds as ``overrides``."""
        out: dict = {}
        for k in self.knobs:
            if k["level"] in ("inner", "outer", "secant") and k.get("param", True):
                out.setdefault(k["owner"], {})[k.get("param") or k["name"]] = k["value"]
        return out

    def rows(self, result: str) -> dict[str, dict]:
        return {row["quantity"]: row for row in self.result(result).get("rows", ())}

    def save_profile(self, root: str, name: str, version: int, *, description: str = "",
                     start=None) -> tuple[str, str]:
        """Save the refit as a draft simulation profile ``simulation:<name>@<version>`` under
        the registry root ``root``: the starting profile's parts with the fitted values (and the
        start's own parameter changes) as ``overrides``, the measured yield, and this record at ``fits/<name>/<version>.json``.
        Returns the paths of the YAML and the record."""
        import yaml

        from .. import profiles

        start = start if start is not None else profiles.simulation(self.doc["profile"])
        new = Ref("simulation", name, int(version))
        fitted = self.fitted()
        ov = {}
        for part, prof in (("population", start.population_profile),
                           ("ascertainment", start.ascertainment_profile)):
            # the start's own changes (overrides and use parameters) and the fitted values
            moved = prof.modify(**_changes(prof.params(), fitted.get(part, {})))
            vals = {**moved.use, **moved.overrides}
            if vals:
                ov[part] = vals
        try:
            y = self.knob("cohort_yield")["value"]
        except KeyError:
            y = start.cohort_yield
        # a start with per-generation yields gets the measured ones (else it keeps its own)
        yields = None
        if start.generation_yields is not None:
            try:
                k = self.knob("generation_yields")
                yields = {"values": {int(g): v for g, v in k["value"].items()},
                          "measured": {"fit": str(new), "how": "verification cohorts of the fit"}}
            except KeyError:
                yields = {"values": dict(start.generation_yields),
                          **{k: v for k, v in start.generation_yields_info.items()}}
        rel = f"fits/{name}/{version}.json"
        doc = {"profile": {"kind": "simulation", "name": name, "version": int(version),
                           "status": "draft",
                           "description": description or f"refit of {start.label}"},
               "population": str(start.part_refs["population"]),
               "ascertainment": str(start.part_refs["ascertainment"]),
               **({"cohort_yield": float(y)} if yields is None
                  else {"generation_yields": yields}),
               "export_layout": start.export_layout, "fit": rel,
               "overrides": ov, "targets": [str(t) for t in start.targets],
               "provenance": {"fit": str(new), "start": start.label,
                              "date": self.doc.get("date")}}
        ypath = os.path.join(root, "simulation", name, f"{version}.yaml")
        os.makedirs(os.path.dirname(ypath), exist_ok=True)
        with open(ypath, "w") as f:
            yaml.safe_dump(doc, f, sort_keys=False)
        rec = self.to_dict()
        rec["start"] = rec.get("start") or rec["profile"]
        rec["profile"] = str(new)
        rpath = FitRecord(rec, where=str(new)).write(os.path.join(root, rel))
        return ypath, rpath


_YIELD_G = "generation_yield_"


def _generation_yields(pop, sc) -> dict[str, float]:
    """``{generation_yield_<g>: y_g}``: the cohort's members from each generation (``g`` from the
    latest, 0) over that generation's realized size."""
    import numpy as np

    gen = np.asarray(pop.individuals.generation)
    rel = gen - gen.max()
    sizes = np.bincount(gen)
    g, c = np.unique(rel[np.asarray(sc.cohort.idx)], return_counts=True)
    return {f"{_YIELD_G}{int(a)}": int(b) / int(sizes[int(a) + gen.max()]) for a, b in zip(g, c)}


def record_problems(sim, record: FitRecord) -> list[str]:
    """Problems of a simulation profile's fit record: a record for another profile, or parts
    whose digests differ from those the record vouches for."""
    out = []
    if record.profile != sim.ref:
        out.append(f"its fit record is for {record.profile}")
    dig = record.doc.get("digests") or {}
    for part, prof in (("population", sim.population_profile),
                       ("ascertainment", sim.ascertainment_profile)):
        d = (dig.get(part) or {}).get("digest")
        if d is not None and d != prof.digest:
            out.append(f"its fit record vouches for {part} digest {d[:12]}..., the profile has "
                       f"{prof.digest[:12]}...")
    return out


# -- the fit driver -------------------------------------------------------------------------------

def _git_commit() -> str | None:
    import subprocess

    try:
        out = subprocess.run(["git", "rev-parse", "HEAD"], cwd=os.path.dirname(__file__),
                             capture_output=True, text=True, timeout=10)
        return out.stdout.strip() or None
    except (OSError, subprocess.SubprocessError):
        return None


def _peak_gb() -> float | None:
    try:
        import resource
        import sys

        kb = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
        return round(kb / (1024 ** 3 if sys.platform == "darwin" else 1024 ** 2), 2)
    except (ImportError, OSError):
        return None


def _mean_sd(vals: Sequence[float]) -> tuple[float, float | None]:
    v = [float(x) for x in vals if x is not None and not (isinstance(x, float) and math.isnan(x))]
    if not v:
        return float("nan"), None
    m = sum(v) / len(v)
    if len(v) < 2:
        return m, None
    return m, math.sqrt(sum((x - m) ** 2 for x in v) / (len(v) - 1))


def _target_entries(target_sets) -> dict[str, dict]:
    """Target name -> {name, set, value, level, use, source, correction} over target sets
    (references or `TargetSet`s); a mapping of plain values becomes entries without a set."""
    from .. import profiles
    from .targets import TargetSet

    out: dict[str, dict] = {}
    for ts in target_sets:
        if isinstance(ts, Mapping):
            for k, v in ts.items():
                out[k] = {"name": k, "set": None, "value": v, "level": "cohort", "use": "fit"}
            continue
        ts = ts if isinstance(ts, TargetSet) else profiles.targets(ts)
        for t in ts:
            out[t.name] = {"name": t.name, "set": str(ts.ref), "value": t.value,
                           "level": t.level, "use": t.use, "source": t.source,
                           "correction": dict(t.correction) or None}
    return out


class _Design:
    """An ascertainment family as a design for `calibrate_design`: the family's fields as
    attributes, ``replace``, and ``to_ascertainment()`` with the profile's facts and data."""

    def __init__(self, family, facts, data):
        self.family, self.facts, self.data = family, facts, data

    def __getattr__(self, name):
        return getattr(self.__dict__["family"], name)

    def replace(self, **changes) -> "_Design":
        return _Design(self.family.replace(**changes), self.facts, self.data)

    def to_ascertainment(self, facts=None, data=None):
        return self.family.to_ascertainment(dict(self.facts), self.data)


def fit(simulation, *, knobs: Mapping[str, str], n_per_generation: int,
        targets=None, seed: int = 11, slots: Mapping[str, Any] | None = None,
        seeds: Sequence[int] = (1, 2, 3), iters: int = 10, rounds: int = 1,
        secant: Mapping[str, str] | None = None, secant_seeds: Sequence[int] | None = None,
        outer: Mapping[str, Sequence] | None = None, outer_targets: Sequence[str] = (),
        nverify: int = 3, verify_seed: int = 5000, classify: str = "pedigree",
        classify_verify: str | None = None, king_correction: bool = True,
        bounds: Mapping[str, tuple[float, float]] | None = None, damp: float = 0.7,
        out: str | None = None, log: Callable[[str], None] | None = print) -> FitRecord:
    """Refit a simulation profile and return its fit record (see the module notes).

    Parameters
    ----------
    simulation : str or SimulationProfile
        The profile whose knobs start the fit (``"simulation:ukb_like@3"``).
    knobs : mapping
        Inner knobs: ascertainment-family field -> target name (a square system for
        `calibrate_design`), e.g. ``{"fraction": "deg2+3", "enrich_siblings": "FS"}``.
    n_per_generation, seed, slots
        The population of each point: its size, seed and slots (``genome=`` etc.).
    targets : list of target-set references, `TargetSet`s or mappings, optional
        Default the simulation profile's target sets.
    seeds, iters, rounds, damp, bounds, classify
        Of the inner fit (`calibrate_design`), repeated ``rounds`` times with the secant knobs.
    secant : mapping, optional
        Knobs fitted one at a time after each inner fit, knob -> target (a small count such as
        identical twins, or a distance share): ascertainment fields, or post-build population
        parameters fitted on the built population (``"later_move.prob"``), with
        ``secant_seeds`` (default 3x as many seeds).
    outer : mapping, optional
        Population parameter (dotted for a key of a mapping) -> values; every combination is a
        point. A point has its own population, except that points differing only in post-build
        parameters share one.
    outer_targets : sequence of str
        The targets that choose among the points (the smallest sum of squared log ratios of the
        verification means); the inner targets are added.
    nverify, verify_seed, classify_verify
        Verification cohorts on each point's population (sampling seeds from ``verify_seed``),
        classified as ``classify_verify`` (default: KING when the population has exact IBD).
    king_correction : bool
        When a knob targets ``deg2+3``, measure the KING/pedigree ratio of pooled second- and
        third-degree pairs once per population and apply it in the inner fit.
    out : str, optional
        Write the record there.
    """
    from .. import profiles
    from ..cohort import family_structure, sample_cohort
    from ..cohort.calibration import calibrate_design, cohort_stats, geography_stats

    t0 = time.time()

    def say(m):
        if log:
            log(f"[{time.time() - t0:7.0f}s] {m}")

    sim = profiles.simulation(simulation) if not hasattr(simulation, "part_refs") else simulation
    tsets = list(targets) if targets is not None else list(sim.targets)
    entries = _target_entries(tsets)
    tvals = {k: e["value"] for k, e in entries.items()}
    knobs, secant, outer = dict(knobs), dict(secant or {}), dict(outer or {})
    needed = set(knobs.values()) | set(secant.values()) | set(outer_targets)
    missing = sorted(needed - set(tvals))
    if missing:
        raise ProfileError(f"no target values for {', '.join(missing)}")
    slots = dict(slots or {})
    secant_seeds = tuple(secant_seeds or range(1, 3 * len(seeds) + 1))
    P0, A0 = sim.population_profile, sim.ascertainment_profile
    post = set(P0._family_cls.post_build_fields)
    pop_fields = {f.name for f in dataclasses.fields(P0._family_cls) if f.init}
    asc_fields = {f.name for f in dataclasses.fields(A0._family_cls) if f.init}

    def owner(name: str) -> str:
        top = name.split(".")[0]
        if top in asc_fields and top not in pop_fields:
            if "." in name:
                raise ProfileError(f"knob {name!r}: ascertainment knobs are fields, not keys")
            return "ascertainment"
        if top in pop_fields and top not in asc_fields:
            return "population"
        raise ProfileError(f"knob {name!r} is not a parameter of {P0.label} or {A0.label}"
                           if top not in pop_fields else
                           f"knob {name!r} names a parameter of both parts")

    def is_post(name: str) -> bool:
        return name.split(".")[0] in post

    for k in knobs:
        if owner(k) != "ascertainment":
            raise ProfileError(f"inner knob {k!r} is a population parameter; fit it on the outer "
                               "grid, or as a secant knob when it can change on a built "
                               f"population (post-build: {', '.join(sorted(post)) or 'none'})")
    for k in secant:
        if owner(k) == "population" and not is_post(k):
            raise ProfileError(f"secant knob {k!r} needs a new population per value; put it on "
                               "the outer grid (secant population knobs must be post-build: "
                               f"{', '.join(sorted(post)) or 'none'})")
    for k in outer:
        if owner(k) != "population":
            raise ProfileError(f"outer knob {k!r} is not a population parameter")
    both = sorted(set(secant) & set(outer))
    if both:
        raise ProfileError(f"{both}: a knob is secant or outer, not both")
    # build parameters first, so the points that share a population are consecutive
    names = [k for k in outer if not is_post(k)] + [k for k in outer if is_post(k)]
    points = [dict(zip(names, combo)) for combo in
              itertools.product(*[list(outer[k]) for k in names])] or [{}]
    design0 = _Design(A0.family, dict(P0.provides), A0.data)
    asc_knobs = list(knobs) + [k for k in secant if owner(k) == "ascertainment"]
    all_knobs = list(knobs) + list(secant)

    def value(k, design, P):
        return getattr(design, k) if owner(k) == "ascertainment" else _get(P.params(), k)

    start = {k: value(k, design0, P0) for k in all_knobs}
    state: dict = {}

    def secant_fit(pop, d, knob, name):
        """Fit ``knob`` to target ``name`` by two secant steps; returns the design (with the
        value set when an ascertainment knob; the population is changed in place when a
        post-build population knob)."""
        def setx(x):
            if owner(knob) == "ascertainment":
                return d.replace(**{knob: x})
            cur = state["P"]
            state["P"] = cur.modify_built(pop, **_changes(cur.params(), {knob: x}))
            return d

        def at(x):
            dx = setx(x)
            num = den = 0.0
            for sd in secant_seeds:
                sc = sample_cohort(pop, dx, seed=sd)
                fs = family_structure(sc.cohort, classify=classify)
                st = cohort_stats(fs)
                if name not in st and hasattr(dx, "places"):
                    st.update(geography_stats(sc.cohort, fs, dx.places))
                v = st.get(name)
                if v is None or (isinstance(v, float) and math.isnan(v)):
                    continue
                num += v * fs.n
                den += fs.n
            return num / den if den else float("nan")

        lo, hi = (bounds or {}).get(knob, (0.0, 1.0))
        x0 = float(value(knob, d, state["P"]) or 0.0)
        x1 = min(hi, x0 * 1.5 + 0.02)
        f0, f1 = at(x0), at(x1)
        for _ in range(2):
            if f1 == f0 or math.isnan(f1) or math.isnan(f0):
                break
            x2 = min(hi, max(lo, x1 + (tvals[name] - f1) * (x1 - x0) / (f1 - f0)))
            x0, f0, x1 = x1, f1, x2
            f1 = at(x1)
        x = float(f"{x1:.4g}")
        say(f"  {knob} = {x:.4g}: {name} {f1:.4g} (target {tvals[name]:.4g})")
        return setx(x)

    summaries, best = [], None
    built_key, pop, n_built = None, None, 0
    for ip, point in enumerate(points):
        build_part = {k: v for k, v in point.items() if not is_post(k)}
        post_part = {k: v for k, v in point.items() if is_post(k)}
        key = json.dumps(build_part, sort_keys=True, default=str)
        if key != built_key:
            Pb = P0.modify(**_changes(P0.params(), build_part)) if build_part else P0
            pop = None                            # free the previous population first
            pop = Pb.build(n_per_generation, seed, **slots)
            built_key, n_built = key, n_built + 1
            state["P"] = Pb
            say(f"point {ip} {build_part}: built {pop}")
        if post_part or any(is_post(k) for k in secant):
            # every point starts its post-build knobs from the point's (or the profile's) values
            vals = {k: _get(P0.params(), k) for k in secant if is_post(k)}
            vals.update(post_part)
            cur = state["P"]
            state["P"] = cur.modify_built(pop, **_changes(cur.params(), vals))
            if post_part:
                say(f"point {ip} {post_part}: set on the built population")
        design = _Design(design0.family, dict(state["P"].provides), A0.data)
        extra = None
        if hasattr(design, "places") and any(n.startswith(("same_center", "birth_dist"))
                                             for n in needed):
            extra = (lambda sc, fs, _d=design: geography_stats(sc.cohort, fs, _d.places))
        corr = {}
        if king_correction and "deg2+3" in knobs.values():
            fs = family_structure(sample_cohort(pop, design, seed=999).cohort)
            st = cohort_stats(fs)
            corr["deg2+3"] = st["deg2+3"] / max(st["ped_deg2"] + st["ped_deg3"], 1e-9)
            say(f"KING/pedigree deg2+3 ratio {corr['deg2+3']:.4f}")
        hist = []
        for rnd in range(rounds):
            if knobs:
                res = calibrate_design(pop, design, knobs, targets=tvals, seeds=tuple(seeds),
                                       iters=iters, damp=damp, classify=classify,
                                       corrections=corr, bounds=bounds, extra_stats=extra,
                                       log=log)
                design = res.design
            for knob, name in secant.items():
                design = secant_fit(pop, design, knob, name)
            hist.append({"round": rnd, "x": {k: value(k, design, state["P"]) for k in all_knobs}})
        finals = []
        for k in range(nverify):
            sc = sample_cohort(pop, design, seed=verify_seed + k)
            fs = family_structure(sc.cohort, classify=classify_verify)
            s = {k2: v for k2, v in cohort_stats(fs).items() if isinstance(v, (int, float))}
            if hasattr(design, "places"):
                s.update({k2: v for k2, v in geography_stats(sc.cohort, fs, design.places,
                                                             seed=k).items()
                          if isinstance(v, (int, float))})
            s["cohort_yield"] = s["n"] / n_per_generation
            s.update(_generation_yields(pop, sc))
            finals.append(s)
        qs = list(dict.fromkeys(q for f in finals for q in f))
        for f in finals:              # a generation absent from a cohort contributed 0
            f.update({q: 0.0 for q in qs if q.startswith(_YIELD_G) and q not in f})
        means = {q: _mean_sd([f.get(q) for f in finals]) for q in qs}
        ratios = {t: means[t][0] / tvals[t] for t in set(outer_targets) | set(knobs.values())
                  | set(secant.values())
                  if t in means and isinstance(tvals[t], (int, float)) and tvals[t]}
        score = sum(math.log(r) ** 2 for t, r in ratios.items()
                    if t in outer_targets and r > 0) if outer_targets else 0.0
        say(f"point {ip}: x={hist[-1]['x']} ratios={ {t: round(r, 3) for t, r in ratios.items()} }")
        summ = {**point, "x": hist[-1]["x"], "ratios": ratios, "score": score,
                "yield": means["cohort_yield"][0]}
        summaries.append(summ)
        if best is None or score < best["score"]:
            best = {"index": ip, "point": point, "P": state["P"], "design": design,
                    "means": means, "finals": finals, "hist": hist, "corr": corr,
                    "score": score}
    for i, s in enumerate(summaries):
        s["chosen"] = i == best["index"]
    pop = None

    design = best["design"]
    A = A0.modify(**{k: getattr(design, k) for k in asc_knobs})
    P = best["P"]
    lo_hi = lambda k: list((bounds or {}).get(k, (1e-4 if k == "fraction" else 0.0, 1.0)))
    knob_rows = []
    for k, t in knobs.items():
        knob_rows.append({"name": k, "owner": "ascertainment", "level": "inner", "target": t,
                          "start": start[k], "bounds": lo_hi(k), "value": getattr(design, k),
                          "rounding": "4 significant digits"})
    for k, t in secant.items():
        row = {"name": k, "owner": owner(k), "level": "secant", "target": t,
               "start": start[k], "bounds": lo_hi(k), "value": value(k, design, P),
               "rounding": "4 significant digits"}
        if owner(k) == "population":
            row["note"] = "post-build: fitted on the built population"
        knob_rows.append(row)
    for k in names:
        row = {"name": k, "owner": "population", "level": "outer",
               "target": ", ".join(outer_targets) or None,
               "start": _get(P0.params(), k), "grid": list(outer[k]),
               "value": best["point"][k]}
        if is_post(k):
            row["note"] = "post-build: the points share a built population"
        knob_rows.append(row)
    y = best["means"]["cohort_yield"][0]
    knob_rows.append({"name": "cohort_yield", "owner": "simulation", "level": "measured",
                      "target": None, "param": False, "start": sim.cohort_yield,
                      "value": float(f"{y:.3g}")})
    gy = {q[len(_YIELD_G):]: best["means"][q] for q in best["means"] if q.startswith(_YIELD_G)}
    if gy:
        knob_rows.append({
            "name": "generation_yields", "owner": "simulation", "level": "measured",
            "target": None, "param": False, "start": None if sim.generation_yields is None else
            {str(g): v for g, v in sim.generation_yields.items()},
            "value": {g: float(f"{m:.4g}") for g, (m, _) in gy.items() if m > 0},
            "sd": {g: sd for g, (m, sd) in gy.items() if m > 0},
            "note": "y_g: cohort members from generation g (0 the latest) over its realized size, "
                    "mean over the verification cohorts (sd across them)"})
    rows = []
    for q, (m, sd) in best["means"].items():
        row = {"quantity": q, "achieved": m}
        if sd is not None:
            row["sd"] = sd
        if q in tvals:
            row["target"] = tvals[q]
            if isinstance(tvals[q], (int, float)) and tvals[q]:
                row["ratio"] = m / tvals[q]
        rows.append(row)
    used = needed | {r["quantity"] for r in rows if "target" in r}
    doc = {
        "schema": FIT_SCHEMA, "profile": str(sim.ref), "how": "fit_driver",
        "date": datetime.date.today().isoformat(),
        "digests": {"simulation": sim.digest,
                    "population": {"ref": P.label, "digest": P.digest},
                    "ascertainment": {"ref": A.label, "digest": A.digest}},
        "scale": {"n_per_generation": int(n_per_generation), "seed": int(seed),
                  "populations_built": n_built,
                  "slots": {k: (v if isinstance(v, (int, float, str, type(None))) else repr(v))
                            for k, v in slots.items()}},
        "knobs": knob_rows,
        "targets": [{**entries[t], "correction": entries[t].get("correction")}
                    for t in sorted(used) if t in entries],
        "method": {
            "inner": {"function": "cohort.calibration.calibrate_design", "iters": iters,
                      "damp": damp, "seeds": list(seeds), "classify": classify,
                      "rounds": rounds, "corrections": best["corr"],
                      "history": best["hist"]},
            "secant": [{"knob": k, "owner": owner(k), "target": t, "seeds": list(secant_seeds),
                        "steps": 2} for k, t in secant.items()],
            "outer": [{"name": "grid", "params": names, "points": summaries,
                       "rule": ("smallest sum of squared log ratios of " + ", ".join(outer_targets))
                       if outer_targets else "one point"}] if names else []},
        "results": [{"name": "fitted", "description": "verification cohorts on the fitted "
                     "population (sampling seeds not used in the fit)",
                     "population": "fitted", "cohorts": nverify,
                     "sampling_seeds": [verify_seed + k for k in range(nverify)],
                     "classify": classify_verify or "default", "rows": rows}],
        "cost": [{"step": "fit", "wall": f"{time.time() - t0:.0f} s",
                  "peak_gb": _peak_gb(), "where": "process peak RSS (getrusage)"}],
        "code": {"commit": _git_commit(),
                 "behavior": {P.family_name: P.behavior, A.family_name: A.behavior}},
        "provenance": {"driver": "popstatgensim.profiles.fit"},
        "notes": [],
    }
    rec = FitRecord(json.loads(json.dumps(doc, default=float)), where=str(sim.ref))
    if out:
        rec.write(out)
    return rec


# -- fit sheets -----------------------------------------------------------------------------------

#: Top-level keys of a fit sheet.
FIT_SHEET_KEYS = ("simulation", "population", "fit", "save", "out")
#: Keys of a fit sheet's ``simulation`` block (those of a study sheet's, without the cohort).
_SHEET_SIMULATION_KEYS = ("ref", "n_cohort", "population", "ascertainment")
#: Keys of a fit sheet's ``fit`` block: the driver's keywords.
_SHEET_FIT_KEYS = ("knobs", "secant", "outer", "outer_targets", "targets", "n_per_generation",
                   "seed", "seeds", "iters", "rounds", "damp", "bounds", "secant_seeds", "nverify",
                   "verify_seed", "classify", "classify_verify", "king_correction")
_SHEET_SAVE_KEYS = ("root", "name", "version", "description")


def read_fit_sheet(sheet: Mapping) -> dict:
    """Check a fit sheet and return the keywords of `fit` (with ``simulation``) plus ``save``
    and ``out``. A fit sheet names the simulation as a study sheet does::

        simulation: {ref: simulation:ukb_like@3, n_cohort: 20000,   # or fit.n_per_generation
                     population: {mpf_scale: 0.2}, ascertainment: {}}  # parameter changes
        population: {genome: {kind: human_like, n_sites: 10000}}       # the population's slots
        fit:                                                           # the driver's keywords
          seed: 11
          knobs: {fraction: deg2+3, enrich_siblings: FS}
          secant: {later_move.prob: same_center_PO, enrich_twins: MZ}
          outer: {mpf_scale: [0.1, 0.2]}
          outer_targets: [deg2]
        save: {root: my_profiles, name: ukb_on_x, version: 1}           # optional
        out: fit_record.json                                           # optional

    The population size is ``fit.n_per_generation``, or the simulation's yield applied to
    ``simulation.n_cohort`` (`SimulationProfile.population_size`).
    """
    from .. import profiles

    if not isinstance(sheet, Mapping):
        raise ProfileError(f"a fit sheet is a mapping, got {type(sheet).__name__}")

    def keys(block, allowed, where):
        if block is None:
            return {}
        if not isinstance(block, Mapping):
            raise ProfileError(f"{where}: expected a mapping, got {block!r}")
        extra = sorted(set(block) - set(allowed))
        if extra:
            raise ProfileError(f"{where}: unknown keys {extra}; allowed: {', '.join(allowed)}")
        return dict(block)

    keys(sheet, FIT_SHEET_KEYS, "fit sheet")
    s = keys(sheet.get("simulation"), _SHEET_SIMULATION_KEYS, "simulation")
    if "ref" not in s:
        raise ProfileError("simulation: needs 'ref'")
    f = keys(sheet.get("fit"), _SHEET_FIT_KEYS, "fit")
    save = keys(sheet.get("save"), _SHEET_SAVE_KEYS, "save")
    if save and not {"root", "name", "version"} <= set(save):
        raise ProfileError("save: needs root, name and version")
    sim = profiles.simulation(s["ref"])
    pp, ap = s.get("population") or {}, s.get("ascertainment") or {}
    if pp or ap:
        sim = sim.modify(population=pp, ascertainment=ap)
    slots = keys(sheet.get("population"), tuple(sim.population_profile.slots),
                 "population (the population profile's slots)")
    if "n_per_generation" in f and "n_cohort" in s:
        raise ProfileError("give fit.n_per_generation or simulation.n_cohort, not both")
    if "n_per_generation" not in f:
        if "n_cohort" not in s:
            raise ProfileError("give fit.n_per_generation or simulation.n_cohort")
        f["n_per_generation"] = sim.population_size(int(s["n_cohort"]))
    if "knobs" not in f:
        f["knobs"] = {}
    for k in ("seeds", "secant_seeds"):
        if f.get(k) is not None:
            f[k] = tuple(int(x) for x in f[k])
    if f.get("bounds"):
        f["bounds"] = {k: tuple(v) for k, v in f["bounds"].items()}
    return {"simulation": sim, "slots": slots, **f, "save": save or None,
            "out": sheet.get("out")}


def fit_sheet(sheet: Mapping, *, log: Callable[[str], None] | None = print,
              out: str | None = None) -> tuple[FitRecord, tuple[str, str] | None]:
    """Run the fit a fit sheet asks for (`read_fit_sheet`): returns the record and, when the sheet
    has ``save``, the paths of the saved draft profile and its record."""
    kw = read_fit_sheet(sheet)
    save = kw.pop("save")
    kw["out"] = out or kw.get("out")
    rec = fit(log=log, **kw)
    saved = None
    if save:
        saved = rec.save_profile(save["root"], save["name"], int(save["version"]),
                                 description=save.get("description", ""), start=kw["simulation"])
    return rec, saved
