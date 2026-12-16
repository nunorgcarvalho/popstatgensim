"""Profile families (the code) and profile versions (the data): population, ascertainment and
simulation profiles (design sections 2.1 to 2.4).

**Families.** A family is a `Spec` subclass whose fields are the profile's named parameters,
registered by its ``kind`` (the family name):

* `PopulationFamily`: ``build(n_per_generation, slots, data) -> dict``, a complete
  ``psgs.population/1`` spec except its ``seed``;
* `AscertainmentFamily` (an *ascertainment function*): ``to_ascertainment(facts, data) ->
  Ascertainment``, the design in the stage language. ``facts`` is what the population provides
  (the ``provides`` vocabulary of `requirements`), never arrays of individuals.

``behavior`` (a class attribute) is the family's behavior version: bump it when the same
parameters would give different output. ``data_fields`` names the fields that hold the name of a
dataset (`data.Dataset`); ``data`` maps them to the datasets.

**Post-build parameters.** A population family may name in ``post_build_fields`` parameters that
change a population after it is built, because no genealogy depends on them (version 3's later
move: where people live when recruited). ``apply_post_build(pop)`` sets them on a built
population in place, and `PopulationProfile.modify_built` changes them on one: the fit driver
fits such a knob on a single built population instead of building one per value.

**Versions.** A version is a YAML document (``data/<kind>/<name>/<version>.yaml``)::

    profile: {kind: population, name: uk_1900_1970, version: 3, status: draft,
              description: Britain-like families born about 1900-1970 on a map of Britain}
    family: uk_1900_1970        # the family that builds it
    behavior: 1                 # the family behavior it was made with (required when released)
    params: {...}               # the family's fields that this version fixes
    slots:                      # free inputs: changing them does not void the fit
      genome: {default: {...}, fit_relevant: [map_length]}
    provides: {...}             # population only: `requirements` vocabulary
    size: {unit: per_generation, fitted_at: [800000], valid: [200000, 2000000]}
    targets: [targets:ons_family_size@1]
    provenance: {...}
    digest: <sha256>            # required when released: `Profile.digest` of this version

An ascertainment version has ``requires`` (instead of ``provides``, ``slots`` and ``size``) and
``fitted_on`` (the population it was fitted on). A simulation version has ``population`` and
``ascertainment`` (pinned references), ``cohort_yield`` or ``generation_yields`` (below),
``export_layout``, ``fit`` (the fit record's path) and ``overrides`` (``{population: {...},
ascertainment: {...}}``, values that differ from the parts' own after a refit).

**Yields** (`build`). ``cohort_yield`` is one yield, cohort members per person of a generation:
the population has ``n_cohort / cohort_yield`` people per generation. A population whose
generations differ in size (a size trajectory, such as version 6's size curve) needs the yield of
each generation instead, ``generation_yields`` (optional; versions 1-5 have none)::

    generation_yields:
      values: {0: 0.0008, -1: 0.0244, -2: 0.0039}   # y_g, keyed from the latest generation (0)
      se: {0: 0.0001, -1: 0.0004, -2: 0.0002}       # their standard errors (optional)
      measured: {...}                               # the conditions they were measured under

``y_g`` is the fraction of generation ``g`` (0 the latest, -1 the one before, ...) that ends up in
the cohort; generations that contribute nothing are left out (``y_g = 0``). The latest
generation's size is ``n_cohort / sum_g s_g y_g``, with ``s_g`` generation ``g``'s target size
over the latest's from the population part's trajectory (`PopulationProfile.relative_sizes`); the
population's ``n_per_generation`` is the latest generation's size, and the other generations
follow the trajectory. ``cohort_yield`` is then derived (``sum_g s_g y_g``, cohort over the
latest generation) and must not be written as well. Only ``values`` enters the digest; ``se`` and
``measured`` are metadata.

**Fixed and free parameters.** A family field the version's ``params`` sets is *fixed*; any other
is *free* and is given at use (`profiles.ascertainment("uniform", n=20_000)`). Changing a fixed
value makes a **modified** profile (label ``population:uk_1900_1970@3+mods``): the overrides are
recorded and the fit no longer vouches for it. Giving a free one is ordinary use, recorded as
``use``.

**Digest.** sha256 of the canonical content that determines output and compatibility: the
family, behavior, every parameter (defaults written), slots, ``provides`` or ``requires``, the
sha256 of each named dataset, the overrides and use parameters, and for a simulation profile the
parts' digests, yield (or per-generation yields) and export layout. Status, description, targets, provenance, ``measured``
and ``fitted_on`` are not part of it.

**Measured** (`profiles.measure`). A version's ``measured`` block holds numbers measured on it
that the package reads, such as ``handoff_ratio`` (the short time scale's ``Ne / N``, D-0152),
each ``{value: ..., ...how it was measured}``. Population versions hold it (the hand-off ratio is
a property of the genealogy); `PopulationProfile.handoff_ratio` reads it and
`SimulationProfile.handoff_ratio` reads its population part's.

**Coalescent founders** (D-0152). When a population version runs with ``founders: coalescent``,
its build fills what the family's ``coalescent`` parameter leaves out: the family's default
history (``coalescent_history``; ``uk_fitted@1`` for ``uk_1900_1970``) with its deme, the
run-in (``runin``, the version's ``generations``) for a history written in time before today,
and ``handoff_ratio`` from the version's measurement. The build record's notes say what was
filled. A version modified in a parameter that shapes the mating law (anything but
`measure.KEEPS_HANDOFF_RATIO`) does not lend its measured ratio.

**Integrity** (`Profile.problems`). A released or retired version must pin ``behavior`` and
record its ``digest``; the family's behavior must still be the pinned one and the digest must
still match (its values, data and code behavior are frozen). A problem refuses the profile at
use (build, design, sample) and is listed by `Registry.validate`; on a draft it is only noted.
"""

from __future__ import annotations

import dataclasses
from typing import Any, ClassVar, Literal, Mapping

from ..core.spec import Spec, _same, _to_json, field
from .build import (RECORD_KEY, BuildRecord, check_generation_yields, cohort_per_latest,
                    cohort_split, derive_seeds, fresh_seed, size_from_generation_yields,
                    size_from_yield)
from .data import Dataset
from .refs import STATUSES, IncompatibleError, ProfileError, Ref
from .requirements import Compatibility, match, observe, validate_provides, validate_requires

__all__ = ["PopulationFamily", "AscertainmentFamily", "Profile", "PopulationProfile",
           "AscertainmentProfile", "SimulationProfile", "Header", "read_header"]


# -- families -------------------------------------------------------------------------------------

class _FamilyMixin:
    """What both kinds of family share (not a Spec itself, so the two keep separate name spaces
    of kinds)."""

    #: Behavior version of the family's code; bump when the same parameters would give different
    #: output.
    behavior: ClassVar[int] = 1
    #: Fields whose value is the name of a dataset (`data.Dataset`), or None.
    data_fields: ClassVar[tuple[str, ...]] = ()

    @classmethod
    def dataset_refs(cls, values: Mapping[str, Any]) -> dict[str, Any]:
        """The datasets the parameter ``values`` (JSON) name, by field: by default the value of
        each of ``data_fields``. A family whose field selects data by another value (e.g.
        ``founders: realistic`` naming an allele spectrum) extends it."""
        return {f: values.get(f) for f in cls.data_fields}


class PopulationFamily(_FamilyMixin, Spec, abstract=True):
    """Base of population families; see the module notes. Subclass with ``kind="<family>"``."""

    #: Parameters that can change on a built population (module notes), set by
    #: `apply_post_build`.
    post_build_fields: ClassVar[tuple[str, ...]] = ()
    #: The history (`founders.histories`) of ``founders: coalescent`` when the ``coalescent``
    #: parameter names none (module notes); None: `founders.Coalescent`'s one constant deme.
    coalescent_history: ClassVar[str | None] = None

    def apply_post_build(self, pop) -> None:
        """Set this family's ``post_build_fields`` on the built population ``pop`` (in place), so
        that ``pop`` is what `build` with these values would have made."""
        if self.post_build_fields:
            raise NotImplementedError(f"{type(self).__name__}.apply_post_build")

    def build(self, n_per_generation: int, slots: Mapping[str, Any],
              data: Mapping[str, Dataset]) -> dict:
        """The ``psgs.population/1`` spec (a dict, without ``seed``) of a population of
        ``n_per_generation`` individuals per generation. ``slots`` has every slot of the version
        (given or default); ``data`` the datasets of ``data_fields``."""
        raise NotImplementedError(f"{type(self).__name__}.build")

    def generation_sizes(self, n_per_generation: int) -> dict[int, int] | None:
        """The target size of each generation, keyed relative to the latest (0, -1, ...; the
        founders included), when the family gives generations different sizes; None (the
        default) when every generation has ``n_per_generation``. ``n_per_generation`` is the
        latest generation's size."""
        return None

    def slot_aspect(self, slot: str, aspect: str, value) -> Any:
        """The value of a fit-relevant ``aspect`` (e.g. ``map_length``) of the slot value
        ``value``; families whose versions list fit-relevant aspects implement it."""
        raise NotImplementedError(f"{type(self).__name__} does not compute slot aspect "
                                  f"{slot}.{aspect}")


class AscertainmentFamily(_FamilyMixin, Spec, abstract=True):
    """Base of ascertainment families (ascertainment functions); see the module notes. Subclass
    with ``kind="<family>"``."""

    def to_ascertainment(self, facts: Mapping[str, Any], data: Mapping[str, Dataset]):
        """The design (`cohort.ascertainment.Ascertainment`). ``facts`` is what the population
        provides (possibly empty, when no population is at hand)."""
        raise NotImplementedError(f"{type(self).__name__}.to_ascertainment")


# -- headers --------------------------------------------------------------------------------------

@dataclasses.dataclass(frozen=True)
class Header:
    """The ``profile:`` block of a document: a pinned reference, status and description."""

    ref: Ref
    status: str
    description: str


def read_header(doc: Mapping, where: str, kind: str | None = None) -> Header:
    """Read and check the ``profile:`` block of a profile or target-set document."""
    if not isinstance(doc, Mapping):
        raise ProfileError(f"{where}: expected a mapping, got {type(doc).__name__}")
    h = doc.get("profile")
    if not isinstance(h, Mapping):
        raise ProfileError(f"{where}: missing the 'profile' block {{kind, name, version, status}}")
    extra = set(h) - {"kind", "name", "version", "status", "description"}
    if extra:
        raise ProfileError(f"{where}: unknown keys in 'profile': {sorted(extra)}")
    for key in ("kind", "name", "version"):
        if key not in h:
            raise ProfileError(f"{where}: 'profile' needs {key!r}")
    ref = Ref(h["kind"], h["name"], h["version"])
    if kind is not None and ref.kind != kind:
        raise ProfileError(f"{where}: a {kind} document has kind {ref.kind!r}")
    status = h.get("status", "draft")
    if status not in STATUSES:
        raise ProfileError(f"{where}: status must be one of {', '.join(STATUSES)}, got {status!r}")
    desc = h.get("description", "")
    if not isinstance(desc, str):
        raise ProfileError(f"{where}: description must be text")
    return Header(ref, status, desc)


# -- documents ------------------------------------------------------------------------------------

class SizeInfo(Spec):
    """Sizes a population profile was fitted at, and the range it is valid for."""

    unit: Literal["per_generation"] = "per_generation"
    fitted_at: tuple[int, ...] = ()
    valid: tuple[int, int] | None = None

    def validate(self):
        if self.valid is not None and not 0 < self.valid[0] <= self.valid[1]:
            raise ValueError(f"valid must be [low, high] with 0 < low <= high, got {self.valid}")


class SlotInfo(Spec):
    """A slot: its default value and the aspects of it the fit depends on."""

    default: Any = None
    fit_relevant: tuple[str, ...] = ()


_COMMON = {"profile", "family", "behavior", "params", "targets", "provenance", "digest",
           "measured"}
_KEYS = {
    "population": _COMMON | {"slots", "provides", "size"},
    "ascertainment": _COMMON | {"requires", "fitted_on"},
    "simulation": {"profile", "population", "ascertainment", "cohort_yield",
                   "generation_yields", "export_layout", "fit", "overrides", "targets",
                   "provenance", "digest"},
}


def _check_keys(doc: Mapping, kind: str, where: str) -> None:
    extra = set(doc) - _KEYS[kind]
    if extra:
        raise ProfileError(f"{where}: unknown keys {sorted(extra)} for a {kind} profile; allowed: "
                           f"{', '.join(sorted(_KEYS[kind]))}")


def _family(base, name, where):
    if not isinstance(name, str):
        raise ProfileError(f"{where}: 'family' must name a {base.__name__}")
    if name not in base._registry:
        known = ", ".join(sorted(base._registry)) or "none"
        raise ProfileError(f"{where}: unknown {base.__name__} {name!r} (known: {known}); is its "
                           "module imported?")
    return base._registry[name]


def _ref_list(v, where, kind):
    if v is None:
        return ()
    if not isinstance(v, (list, tuple)):
        raise ProfileError(f"{where}: expected a list of references, got {v!r}")
    out = tuple(Ref.parse(x, kind) for x in v)
    for r in out:
        if not r.pinned:
            raise ProfileError(f"{where}: {r} must name a version")
    return out


def _json(v, loc="value"):
    return _to_json(v, loc)


def _resolve_data(cls, values: Mapping, datasets: Mapping[str, Dataset], where: str
                  ) -> dict[str, Dataset]:
    """The datasets named by the ``data_fields`` of family ``cls`` among ``values``."""
    out = {}
    for f, name in cls.dataset_refs(values).items():
        if name is None:
            continue
        if not isinstance(name, str) or name not in datasets:
            known = ", ".join(sorted(datasets)) or "none"
            raise ProfileError(f"{where}: {f} names dataset {name!r}, which is not registered "
                               f"(known: {known})")
        out[f] = datasets[name]
    return out


# -- profiles -------------------------------------------------------------------------------------

class Profile:
    """What every profile has: ``ref`` (pinned), ``status``, ``description``, ``targets``,
    ``provenance``, the ``overrides`` and ``use`` parameters given since it was read, its
    ``digest`` and the ``document`` it was read from."""

    kind: ClassVar[str] = ""

    def __init__(self, header: Header, doc: Mapping, where: str):
        self.ref, self.status, self.description = header.ref, header.status, header.description
        self.document = dict(doc)
        self.where = where
        self.targets = _ref_list(doc.get("targets"), f"{where}: targets", "targets")
        prov = doc.get("provenance") or {}
        if not isinstance(prov, Mapping):
            raise ProfileError(f"{where}: provenance must be a mapping")
        self.provenance = dict(prov)
        measured = doc.get("measured") or {}
        if not isinstance(measured, Mapping) or not all(
                isinstance(v, Mapping) and "value" in v for v in measured.values()):
            raise ProfileError(f"{where}: measured must map names to {{value: ..., ...}}")
        self.measured = {k: dict(v) for k, v in measured.items()}
        self.recorded_digest = doc.get("digest")
        self.overrides: dict[str, Any] = {}
        self.use: dict[str, Any] = {}

    # identity

    @property
    def modified(self) -> bool:
        """True when a fitted value was overridden."""
        return bool(self.overrides)

    @property
    def label(self) -> str:
        """The kind-qualified reference, with ``+mods`` when modified."""
        return str(self.ref) + ("+mods" if self.modified else "")

    def _content(self) -> dict:
        raise NotImplementedError

    @property
    def digest(self) -> str:
        """sha256 of the canonical content (see the module notes)."""
        from ..study.canonical import digest

        return digest(self._content())

    def problems(self) -> list[str]:
        """Integrity problems (see the module notes); empty when sound."""
        return []

    def _guard(self) -> list[str]:
        """Refuse a frozen profile with problems; return the notes of a draft."""
        probs = self.problems()
        if probs and self.status != "draft":
            raise ProfileError(f"{self.label} ({self.status}) cannot be used: " + "; ".join(probs))
        notes = [f"draft: {p}" for p in probs]
        if self.status == "draft":
            notes.append(f"{self.ref} is a draft: its values may still change in place")
        return notes

    def describe(self) -> dict:
        """A JSON-ready summary: reference, label, status, description, digest, targets,
        overrides and use parameters."""
        return {"ref": str(self.ref), "label": self.label, "status": self.status,
                "description": self.description, "digest": self.digest,
                "targets": [str(t) for t in self.targets], "overrides": dict(self.overrides),
                "use": dict(self.use)}

    def _copy(self):
        new = object.__new__(type(self))
        new.__dict__.update(self.__dict__)
        new.overrides, new.use = dict(self.overrides), dict(self.use)
        return new

    def __repr__(self) -> str:
        return f"{type(self).__name__}({self.label!r}, {self.status})"


class _FamilyProfile(Profile):
    """A population or ascertainment profile: a family instance plus version data."""

    family_base: ClassVar[type] = Spec

    def __init__(self, doc: Mapping, where: str, datasets: Mapping[str, Dataset]):
        header = read_header(doc, where, kind=self.kind)
        _check_keys(doc, self.kind, where)
        super().__init__(header, doc, where)
        cls = _family(self.family_base, doc.get("family"), where)
        params = doc.get("params") or {}
        if not isinstance(params, Mapping):
            raise ProfileError(f"{where}: params must be a mapping")
        self.fixed = frozenset(params)
        self._open = {f.name for f in dataclasses.fields(cls) if f.init} - self.fixed
        try:
            self.family = cls.from_dict(dict(params), _loc=f"{where}: params") \
                if self._all_given(cls, params) else None
        except (ValueError, TypeError) as e:
            raise ProfileError(f"{where}: params: {e}") from None
        self._family_cls, self._params = cls, dict(params)
        self.base_family = self.family
        self.pinned_behavior = doc.get("behavior")
        if self.pinned_behavior is not None and (isinstance(self.pinned_behavior, bool) or
                                                 not isinstance(self.pinned_behavior, int)):
            raise ProfileError(f"{where}: behavior must be an integer")
        self.datasets = datasets
        self.data = _resolve_data(cls, self._values(), datasets, where)

    @staticmethod
    def _all_given(cls, params) -> bool:
        """True when every required field of the family is fixed (no free field lacks a
        default), so the family can be built now."""
        for f in dataclasses.fields(cls):
            if (f.init and f.name not in params and f.default is dataclasses.MISSING
                    and f.default_factory is dataclasses.MISSING):
                return False
        return True

    @property
    def family_name(self) -> str:
        return self._family_cls.kind

    @property
    def behavior(self) -> int:
        """The behavior version the profile is pinned to (the family's current one when not
        pinned)."""
        return self.pinned_behavior if self.pinned_behavior is not None \
            else self._family_cls.behavior

    @property
    def free(self) -> tuple[str, ...]:
        """Family fields the version leaves free (given at use)."""
        return tuple(sorted(self._open))

    def params(self) -> dict:
        """Every parameter of the family, as JSON (fixed, overridden and use values)."""
        self._need_family()
        d = self.family.to_dict()
        d.pop("kind", None)
        return d

    def _need_family(self):
        if self.family is None:
            missing = [f.name for f in dataclasses.fields(self._family_cls)
                       if f.init and f.name not in self._params and f.name not in self.use
                       and f.default is dataclasses.MISSING
                       and f.default_factory is dataclasses.MISSING]
            raise ProfileError(f"{self.label} needs the parameters {', '.join(missing)} at use, "
                               f"e.g. profiles.{self.kind}({str(self.ref)!r}, "
                               f"{missing[0]}=...)")

    def modify(self, **changes) -> "_FamilyProfile":
        """A copy with parameters changed. A fixed parameter given a new value is an
        **override** (the profile becomes modified, ``+mods``); a free one is a **use**
        parameter. Unknown names are refused."""
        known = {f.name for f in dataclasses.fields(self._family_cls) if f.init}
        bad = sorted(set(changes) - known)
        if bad:
            raise ProfileError(f"{self.label}: unknown parameters {bad}; the family "
                               f"{self.family_name!r} has {', '.join(sorted(known))}")
        new = self._copy()
        params = dict(self._params)
        for k, v in self.use.items():
            params.setdefault(k, v)
        merged = {**params, **{k: v for k, v in self.overrides.items()}, **changes}
        try:
            fam = self._family_cls.from_dict(merged, _loc=f"{self.label}") \
                if self._all_given(self._family_cls, merged) else None
        except (ValueError, TypeError) as e:
            raise ProfileError(f"{self.label}: {e}") from None
        new.family = fam
        if fam is not None:
            values = fam.to_dict()
            values.pop("kind", None)
        else:
            values = {k: _json(v) for k, v in merged.items()}
        for k in changes:
            if k in self.fixed:
                base = self.base_family.to_dict().get(k) if self.base_family is not None \
                    else _json(self._params.get(k))
                if _same(values.get(k), base):
                    new.overrides.pop(k, None)
                else:
                    new.overrides[k] = values.get(k)
            else:
                new.use[k] = values.get(k, _json(changes[k]))
        new.data = _resolve_data(self._family_cls, new._values(), self.datasets, self.label)
        return new

    def _values(self) -> dict:
        """The parameter values as JSON: every field when the family is complete, else those
        written (fixed, use and overridden)."""
        if self.family is not None:
            d = self.family.to_dict()
            d.pop("kind", None)
            return d
        return {k: _json(v) for k, v in {**self._params, **self.use, **self.overrides}.items()}

    def _data_digests(self) -> dict:
        return {f: {"name": d.name, "sha256": d.sha256} for f, d in sorted(self.data.items())}

    def _family_content(self) -> dict:
        # only the parameters the version writes, plus use and overridden ones: the defaults of
        # the others are the family's, governed by its behavior version
        values = self._values()
        keys = sorted(set(self.fixed) | set(self.use) | set(self.overrides))
        return {"ref": str(self.ref), "family": self.family_name, "behavior": self.behavior,
                "params": {k: values.get(k) for k in keys}, "data": self._data_digests(),
                "overrides": dict(self.overrides), "use": dict(self.use)}

    def problems(self) -> list[str]:
        out = []
        cur = self._family_cls.behavior
        if self.pinned_behavior is None:
            if self.status != "draft":
                out.append("a released or retired version must pin 'behavior'")
        elif self.pinned_behavior != cur:
            out.append(f"family {self.family_name!r} is at behavior {cur}, the version was made "
                       f"with {self.pinned_behavior}; make a new version or refit")
        if self.status != "draft":
            if not isinstance(self.recorded_digest, str):
                out.append("a released or retired version must record its 'digest'")
            elif not self.modified and not self.use:
                if self.recorded_digest != self.digest:
                    out.append(f"its content changed since release (digest "
                               f"{self.digest[:12]}..., recorded {self.recorded_digest[:12]}...); "
                               "make a new version")
        return out

    def describe(self) -> dict:
        d = super().describe()
        d.update(family=self.family_name, behavior=self.behavior, fixed=sorted(self.fixed),
                 free=list(self.free))
        return d


class PopulationProfile(_FamilyProfile):
    """A population profile: a `PopulationFamily` and a version (design section 2.1).

    ``build(n_per_generation, seed, **slots)`` makes the `Population` (run through the version's
    generations unless ``run=False``); ``spec(...)`` returns its complete population spec
    instead.
    """

    kind = "population"
    family_base = PopulationFamily

    def __init__(self, doc: Mapping, where: str, datasets: Mapping[str, Dataset]):
        super().__init__(doc, where, datasets)
        slots = doc.get("slots") or {}
        if not isinstance(slots, Mapping):
            raise ProfileError(f"{where}: slots must be a mapping")
        try:
            self.slots = {k: SlotInfo.from_dict(v if isinstance(v, Mapping) else {"default": v},
                                                _loc=f"{where}: slots.{k}")
                          for k, v in slots.items()}
            self.size = SizeInfo.from_dict(doc.get("size") or {}, _loc=f"{where}: size")
        except (ValueError, TypeError) as e:
            raise ProfileError(str(e)) from None
        provides = doc.get("provides") or {}
        if not isinstance(provides, Mapping):
            raise ProfileError(f"{where}: provides must be a mapping")
        validate_provides(provides, f"{where}: provides")
        self.provides = dict(provides)

    def _content(self) -> dict:
        d = self._family_content()
        d["slots"] = {k: s.to_dict() for k, s in sorted(self.slots.items())}
        d["provides"] = _json(self.provides)
        return d

    def _slots(self, given: Mapping[str, Any]) -> dict:
        bad = sorted(set(given) - set(self.slots))
        if bad:
            raise ProfileError(f"{self.label}: unknown slots {bad}; its slots are "
                               f"{', '.join(sorted(self.slots)) or 'none'} (a fitted parameter "
                               "is changed with .modify())")
        return {k: (given[k] if k in given else s.default) for k, s in self.slots.items()}

    def _slot_notes(self, given: Mapping[str, Any]) -> list[str]:
        notes = []
        for k, info in self.slots.items():
            if k not in given:
                continue
            for aspect in info.fit_relevant:
                new = self.family.slot_aspect(k, aspect, given[k])
                old = self.family.slot_aspect(k, aspect, info.default)
                if not _same(_json(new), _json(old)):
                    notes.append(f"slot {k}: {aspect} is {new} instead of {old}, which the fit "
                                 "depends on; the fit does not vouch for it")
        return notes

    def _size(self, n: int) -> tuple[dict, list[str]]:
        lo_hi = self.size.valid
        inside = None if lo_hi is None else lo_hi[0] <= n <= lo_hi[1]
        size = {"n_per_generation": n, "unit": self.size.unit,
                "fitted_at": list(self.size.fitted_at),
                "valid": None if lo_hi is None else list(lo_hi), "inside": inside}
        notes = [] if inside is not False else [
            f"size {n} per generation is outside the range {lo_hi[0]}-{lo_hi[1]} the profile is "
            "valid for; size-dependent outputs (distant relatives, inbreeding) may differ"]
        return size, notes

    def _prepare(self, n_per_generation: int, seed: int | None, run: bool, slots: Mapping,
                 skip=None):
        if (isinstance(n_per_generation, bool) or not isinstance(n_per_generation, int)
                or n_per_generation < 2):
            raise ProfileError(f"n_per_generation must be an integer >= 2, got "
                               f"{n_per_generation!r}")
        self._need_family()
        notes = self._guard()
        full = self._slots(slots)
        family, co_notes = self._coalescent_defaults()
        notes += co_notes
        spec = dict(family.build(n_per_generation, full, self.data))
        if "seed" in spec:
            raise ProfileError(f"family {self.family_name!r} wrote a seed; the profile sets it")
        seed = fresh_seed() if seed is None else seed
        spec["seed"] = {"project": None, "replicate": None, "value": int(seed)}
        skipped = []
        if skip is not None:
            from ..simulation.population import resolve_skip

            skipped = sorted(resolve_skip(skip))
            if skipped:
                spec["skip"] = skipped
        if not run:
            spec["schedule"] = []
            spec["added_traits"] = [a for a in spec.get("added_traits") or ()
                                    if (a.get("after") if isinstance(a, Mapping) else None) in (0,)]
        from ..study.spec import PopulationSpec

        try:
            ps = PopulationSpec.from_dict(spec)
        except (ValueError, TypeError) as e:
            raise ProfileError(f"{self.label}: family {self.family_name!r} built an invalid "
                               f"population spec: {e}") from None
        size, size_notes = self._size(n_per_generation)
        record = BuildRecord(
            profile=self.label, digest=self.digest, status=self.status, size=size,
            seeds={"seed": int(seed), "population": int(seed), "sampling": None},
            overrides=dict(self.overrides), use=dict(self.use),
            slots={k: ("given" if k in slots else "default") for k in self.slots},
            behavior={self.family_name: self._family_cls.behavior},
            provides=_json(self.provides),
            notes=tuple(notes + size_notes + self._slot_notes(slots)
                        + ([] if run else ["built without running its generations"])
                        + ([f"modules skipped: {', '.join(skipped)}"] if skipped else [])))
        return ps, record

    def relative_sizes(self, n_per_generation: int) -> dict[int, float] | None:
        """``s_g``: each generation's target size over the latest's, keyed relative to the
        latest (0, -1, ...), for a population whose latest generation has ``n_per_generation``
        (`PopulationFamily.generation_sizes`); None when every generation has the same size."""
        self._need_family()
        sizes = self.family.generation_sizes(int(n_per_generation))
        if sizes is None:
            return None
        latest = float(sizes[0])
        return {int(g): float(n) / latest for g, n in sizes.items()}

    @property
    def handoff_ratio(self) -> float | None:
        """The version's measured hand-off ratio (``measured.handoff_ratio``), or None."""
        m = self.measured.get("handoff_ratio")
        return None if m is None else float(m["value"])

    def _coalescent_defaults(self):
        """The family with ``coalescent`` completed for ``founders: coalescent`` (module notes),
        and the notes saying what was filled."""
        from ..founders import histories
        from .measure import KEEPS_HANDOFF_RATIO

        fam = self.family
        if getattr(fam, "founders", None) != "coalescent":
            return fam, []
        co = dict(fam.coalescent or {})
        notes = []
        curve = (getattr(fam, "size_curve", None) or {}).get("history")
        if co.get("model") is None and co.get("demography") is None and curve is not None:
            co["model"] = curve
            co.setdefault("deme", histories.history(co["model"]).deme)
            notes.append(f"coalescent founders: history {co['model']} (the size curve's)")
        elif co.get("model") is None and co.get("demography") is None \
                and type(fam).coalescent_history is not None:
            co["model"] = type(fam).coalescent_history
            co.setdefault("deme", histories.history(co["model"]).deme)
            notes.append(f"coalescent founders: history {co['model']} (the family's default)")
        if histories.is_named(co.get("model")):
            if co.get("runin") is None:
                co["runin"] = float(getattr(fam, "generations", 0))
                notes.append(f"coalescent founders: run-in of {co['runin']:g} generations (the "
                             "version's generations)")
            notes += histories.history(co["model"]).notes(co["runin"])
        is_curve = histories.is_named(co.get("model")) \
            and histories.history(co["model"]).handoff == "curve"
        if is_curve:
            notes.append(f"coalescent founders: {co['model']} sets the size at the hand-off "
                         "(one curve for both time scales, D-0169)")
        elif co.get("handoff_ratio") is None and co.get("handoff_size") is None:
            shaped = sorted(set(self.overrides) - KEEPS_HANDOFF_RATIO)
            r = self.handoff_ratio
            if r is not None and not shaped:
                co["handoff_ratio"] = r
                notes.append(f"coalescent founders: handoff_ratio {r:g}, measured on {self.ref}")
            elif r is not None:
                notes.append(f"coalescent founders: the measured handoff_ratio of {self.ref} is "
                             f"not used: {', '.join(shaped)} changed, which shapes the mating law; "
                             "the hand-off size is the founders' number")
            else:
                notes.append(f"coalescent founders: {self.ref} has no measured handoff_ratio; "
                             "the hand-off size is the founders' number")
        if co == dict(fam.coalescent or {}):
            return fam, notes
        return fam.replace(coalescent=co), notes

    def spec(self, n_per_generation: int, seed: int | None = None, *, run: bool = True,
             skip=None, **slots):
        """The complete population spec (`study.PopulationSpec`) of this profile at a size and
        seed (None: a fresh seed). ``slots`` fill the version's slots (others take their
        defaults). ``run=False`` leaves out the generations. ``skip`` names modules not to run
        (`Population`, ``skip=``; ``"pedigree_only"`` for the pedigree alone)."""
        return self._prepare(n_per_generation, seed, run, slots, skip)[0]

    def build(self, n_per_generation: int, seed: int | None = None, *, run: bool = True,
              skip=None, **slots):
        """The `Population` of this profile (see `spec`), with its build record
        (`profiles.build_record(pop)`; kept by ``pop.save()``)."""
        from ..simulation.population import Population

        ps, record = self._prepare(n_per_generation, seed, run, slots, skip)
        pop = Population.from_spec(ps)
        pop._initial[RECORD_KEY] = record.to_dict()
        return pop

    def modify_built(self, pop, **changes) -> "PopulationProfile":
        """Change post-build parameters (the family's ``post_build_fields``) of a population this
        profile built: returns ``self.modify(**changes)`` and sets the new values on ``pop`` in
        place, updating its build record (profile, digest, overrides, use parameters and a note).
        Any other parameter needs a new build and is refused."""
        self._need_family()
        allowed = set(self._family_cls.post_build_fields)
        bad = sorted(set(changes) - allowed)
        if bad:
            raise ProfileError(f"{self.label}: {bad} cannot change on a built population "
                               f"(post-build parameters: {', '.join(sorted(allowed)) or 'none'})")
        rec = pop._initial.get(RECORD_KEY)
        if rec is not None and rec.get("digest") != self.digest:
            raise ProfileError(f"{self.label}: the population was built by {rec.get('profile')} "
                               f"(digest {str(rec.get('digest'))[:12]}...), not by this profile")
        new = self.modify(**changes)
        new._need_family()
        new.family.apply_post_build(pop)
        if rec is not None:
            note = "post-build parameters changed on the built population: " + ", ".join(
                sorted(changes))
            notes = [n for n in rec.get("notes", ()) if n != note] + [note]
            pop._initial[RECORD_KEY] = {**rec, "profile": new.label, "digest": new.digest,
                                        "overrides": dict(new.overrides), "use": dict(new.use),
                                        "notes": notes}
        return new

    def describe(self) -> dict:
        d = super().describe()
        d.update(slots={k: s.to_dict() for k, s in self.slots.items()},
                 provides=_json(self.provides), size=self.size.to_dict())
        return d


class AscertainmentProfile(_FamilyProfile):
    """An ascertainment profile: an `AscertainmentFamily` (the ascertainment function) and a
    version (design section 2.2).

    ``design(facts)`` is the `Ascertainment`; ``check(pop)`` the `Compatibility` report;
    ``sample(pop, seed)`` the `SampledCohort`. Applied to a population it was not fitted on, the
    profile is **transported** (same mechanism and knob values, D-0127); refitting to its
    targets is an explicit fit (the fit driver, P5) saved as a new simulation profile.
    """

    kind = "ascertainment"
    family_base = AscertainmentFamily

    def __init__(self, doc: Mapping, where: str, datasets: Mapping[str, Dataset]):
        super().__init__(doc, where, datasets)
        requires = doc.get("requires") or {}
        if not isinstance(requires, Mapping):
            raise ProfileError(f"{where}: requires must be a mapping")
        validate_requires(requires, f"{where}: requires")
        self.requires = dict(requires)
        fo = doc.get("fitted_on")
        self.fitted_on = None if fo is None else Ref.parse(fo, "population")
        if self.fitted_on is not None and not self.fitted_on.pinned:
            raise ProfileError(f"{where}: fitted_on must name a version")

    def _content(self) -> dict:
        d = self._family_content()
        d["requires"] = _json(self.requires)
        return d

    def design(self, facts: Mapping[str, Any] | None = None):
        """The design in the stage language (`Ascertainment`), given what the population provides
        (``facts``; empty when omitted)."""
        self._need_family()
        self._guard()
        from ..cohort.ascertainment import Ascertainment

        a = self.family.to_ascertainment(dict(facts or {}), self.data)
        if not isinstance(a, Ascertainment):
            raise ProfileError(f"family {self.family_name!r} returned {type(a).__name__}, not an "
                               "Ascertainment")
        return a

    def check(self, population) -> Compatibility:
        """The compatibility report against a built population (its build record's ``provides``
        when it was built from a profile, else what can be read off it) or a
        `PopulationProfile` (its ``provides``)."""
        provides, against = _provides_of(population)
        return match(self.requires, provides, against=against)

    def sample(self, pop, seed: int | None = None, *, record_extra: Mapping | None = None):
        """Draw a cohort from ``pop`` (`cohort.sample_cohort`) after checking compatibility: a
        hard mismatch raises `IncompatibleError`; soft ones are named in the cohort's build
        record. ``seed``: the sampling seed (None: the population's own streams)."""
        import dataclasses as dc

        from ..cohort.sampling import _sample_design

        report = self.check(pop).raise_if_hard(self.label)
        provides, against = _provides_of(pop)
        notes = self._guard()
        design = self.design(provides)
        pop_rec = getattr(pop, "_initial", {}).get(RECORD_KEY) or {}
        pop_ref = (pop_rec.get("parts") or {}).get("population", {}).get("ref") \
            or pop_rec.get("profile")
        if self.fitted_on is None:
            mode = "unfitted"       # a generic profile: nothing was fitted, nothing is transported
        else:
            mode = "fitted" if pop_ref == str(self.fitted_on) else "transport"
        if mode == "transport":
            notes.append(f"transported: knob values as fitted on {self.fitted_on}, drawn from "
                         f"{pop_ref or 'an ad hoc population'}")
        notes += [f"{f.feature}: {f.reason}" for f in report.soft]
        extra = dict(record_extra or {})
        record = BuildRecord(
            profile=self.label, digest=self.digest, status=self.status,
            seeds=extra.pop("seeds", {"seed": seed, "population": None, "sampling": seed}),
            overrides=dict(self.overrides), use=dict(self.use),
            behavior={self.family_name: self._family_cls.behavior}, mode=mode,
            provides=_json(provides), compatibility=report.to_dict(),
            notes=tuple(notes) + tuple(extra.pop("notes", ())), **extra)
        sc = _sample_design(pop, design, seed=seed)
        return dc.replace(sc, profile_build=record.to_dict())

    def describe(self) -> dict:
        d = super().describe()
        d.update(requires=_json(self.requires),
                 fitted_on=None if self.fitted_on is None else str(self.fitted_on))
        return d


def _read_generation_yields(block, where: str) -> tuple[dict[int, float], dict[str, Any]]:
    """``(values, {se, measured})`` of a ``generation_yields`` block (module notes)."""
    if not isinstance(block, Mapping) or "values" not in block:
        raise ProfileError(f"{where}: generation_yields must be {{values: {{0: y, -1: y, ...}}, "
                           "se: {...}, measured: {...}}")
    bad = set(block) - {"values", "se", "measured"}
    if bad:
        raise ProfileError(f"{where}: generation_yields: unknown keys {sorted(bad)} (values, se, "
                           "measured)")
    try:
        values = check_generation_yields(block["values"])
    except ValueError as e:
        raise ProfileError(f"{where}: {e}") from None
    info: dict[str, Any] = {}
    if block.get("se") is not None:
        se = block["se"]
        if not isinstance(se, Mapping) or not all(
                isinstance(v, (int, float)) and not isinstance(v, bool) and v >= 0
                for v in se.values()):
            raise ProfileError(f"{where}: generation_yields.se must map generations to "
                               "standard errors >= 0")
        info["se"] = {int(k): float(v) for k, v in se.items()}
    if block.get("measured") is not None:
        if not isinstance(block["measured"], Mapping):
            raise ProfileError(f"{where}: generation_yields.measured must be a mapping")
        info["measured"] = dict(block["measured"])
    return values, info


def _provides_of(population) -> tuple[dict, str]:
    if isinstance(population, PopulationProfile):
        return dict(population.provides), population.label
    rec = getattr(population, "_initial", {}).get(RECORD_KEY) if hasattr(population, "_initial") \
        else None
    if rec and rec.get("provides") is not None:
        part = (rec.get("parts") or {}).get("population", {}).get("ref")
        return dict(rec["provides"]), part or rec.get("profile", "profile")
    return observe(population), "observed"


class SimulationProfile(Profile):
    """A simulation profile: one population profile, one ascertainment profile, the yield (cohort
    members per person of a generation) and the joint fit (design section 2.3).

    ``cohort(n_cohort, seed)`` builds the population sized from the yield, runs it, and draws
    the cohort; ``population(n_cohort, seed)`` only builds the population.
    """

    kind = "simulation"

    def __init__(self, doc: Mapping, where: str, resolve):
        header = read_header(doc, where, kind="simulation")
        _check_keys(doc, "simulation", where)
        super().__init__(header, doc, where)
        for key in ("population", "ascertainment"):
            if key not in doc:
                raise ProfileError(f"{where}: a simulation profile needs {key!r}")
        if ("cohort_yield" in doc) == ("generation_yields" in doc):
            raise ProfileError(f"{where}: a simulation profile needs 'cohort_yield' or "
                               "'generation_yields' (not both: with per-generation yields the "
                               "single yield is derived)")
        refs = {}
        for part in ("population", "ascertainment"):
            r = Ref.parse(doc[part], part)
            if not r.pinned:
                raise ProfileError(f"{where}: {part} must name a version ({r}@<k>)")
            refs[part] = r
        self.generation_yields: dict[int, float] | None = None
        self.generation_yields_info: dict[str, Any] = {}
        self._cohort_yield: float | None = None
        if "cohort_yield" in doc:
            y = doc["cohort_yield"]
            if isinstance(y, bool) or not isinstance(y, (int, float)) or not 0 < y <= 1:
                raise ProfileError(f"{where}: cohort_yield must be in (0, 1], got {y!r}")
            self._cohort_yield = float(y)
        else:
            self.generation_yields, self.generation_yields_info = _read_generation_yields(
                doc["generation_yields"], where)
        self.export_layout = doc.get("export_layout")
        self.fit = doc.get("fit")
        ov = doc.get("overrides") or {}
        if not isinstance(ov, Mapping) or set(ov) - {"population", "ascertainment"}:
            raise ProfileError(f"{where}: overrides must be {{population: {{...}}, "
                               "ascertainment: {...}}")
        self.part_overrides = {k: dict(v or {}) for k, v in ov.items()}
        self.part_refs = refs
        self.population_profile: PopulationProfile = resolve(refs["population"])
        self.ascertainment_profile: AscertainmentProfile = resolve(refs["ascertainment"])
        if self.part_overrides.get("population"):
            self.population_profile = self.population_profile.modify(
                **self.part_overrides["population"])
        if self.part_overrides.get("ascertainment"):
            self.ascertainment_profile = self.ascertainment_profile.modify(
                **self.part_overrides["ascertainment"])

    def _content(self) -> dict:
        return {"ref": str(self.ref),
                "population": {"ref": self.population_profile.label,
                               "digest": self.population_profile.digest},
                "ascertainment": {"ref": self.ascertainment_profile.label,
                                  "digest": self.ascertainment_profile.digest},
                **self._yield_content(), "export_layout": self.export_layout,
                "overrides": _json(self.part_overrides), "mods": dict(self.overrides)}

    def _yield_content(self) -> dict:
        if self.generation_yields is None:
            return {"cohort_yield": self._cohort_yield}
        return {"generation_yields": {str(g): y for g, y in self.generation_yields.items()}}

    def problems(self) -> list[str]:
        out = []
        for name, p in (("population", self.population_profile),
                        ("ascertainment", self.ascertainment_profile)):
            out += [f"{name} {p.label}: {x}" for x in p.problems()]
        if self.status != "draft":
            if not isinstance(self.recorded_digest, str):
                out.append("a released or retired version must record its 'digest'")
            elif not self.modified and self.recorded_digest != self.digest:
                out.append(f"its content changed since release (digest {self.digest[:12]}..., "
                           f"recorded {self.recorded_digest[:12]}...); make a new version")
        return out

    def check(self) -> Compatibility:
        """The static compatibility of the two parts (requires against provides)."""
        return self.ascertainment_profile.check(self.population_profile)

    def modify(self, *, population: Mapping | None = None,
               ascertainment: Mapping | None = None) -> "SimulationProfile":
        """A copy with parameters of either part changed (see `PopulationProfile.modify`); a
        changed fitted value makes the simulation profile modified too."""
        new = self._copy()
        if population:
            new.population_profile = self.population_profile.modify(**population)
        if ascertainment:
            new.ascertainment_profile = self.ascertainment_profile.modify(**ascertainment)
        new.overrides = {k: dict(p.overrides) for k, p in
                         (("population", new.population_profile),
                          ("ascertainment", new.ascertainment_profile)) if p.overrides}
        return new

    @property
    def handoff_ratio(self) -> float | None:
        """The population part's measured hand-off ratio (None when it has none, or when the
        part is modified in a parameter that shapes the genealogy)."""
        from .measure import KEEPS_HANDOFF_RATIO

        p = self.population_profile
        return None if set(p.overrides) - KEEPS_HANDOFF_RATIO else p.handoff_ratio

    def relative_sizes(self, n_per_generation: int) -> dict[int, float] | None:
        """``s_g`` of the population part at ``n_per_generation`` in the latest generation
        (`PopulationProfile.relative_sizes`; None: constant sizes)."""
        return self.population_profile.relative_sizes(int(n_per_generation))

    def cohort_yield_at(self, n_per_generation: int) -> float:
        """Expected cohort over the latest generation's size, ``sum_g s_g y_g``, for a population
        with ``n_per_generation`` in the latest generation (the single yield when the profile has
        no per-generation yields)."""
        if self.generation_yields is None:
            return self._cohort_yield
        return cohort_per_latest(self.generation_yields, self.relative_sizes(n_per_generation))

    @property
    def cohort_yield(self) -> float:
        """Cohort members per person of the latest generation. Stored for a profile with one
        yield; with per-generation yields it is derived for the profile's own trajectory,
        ``sum_g s_g y_g``, at the population's first fitted size (``size.fitted_at``; else
        100,000 in the latest generation; a trajectory whose cohort generations scale with the
        latest gives the same value at every size)."""
        if self.generation_yields is None:
            return self._cohort_yield
        fitted = self.population_profile.size.fitted_at
        return self.cohort_yield_at(int(fitted[0]) if fitted else 100_000)

    def cohort_split(self, n_per_generation: int | None = None) -> dict[int, float] | None:
        """Share of the expected cohort from each generation (keyed from the latest, 0), at
        ``n_per_generation`` in the latest generation (default: as `cohort_yield`); None without
        per-generation yields."""
        if self.generation_yields is None:
            return None
        if n_per_generation is None:
            fitted = self.population_profile.size.fitted_at
            n_per_generation = int(fitted[0]) if fitted else 100_000
        return cohort_split(self.generation_yields, self.relative_sizes(n_per_generation))

    def population_size(self, n_cohort: int) -> int:
        """Individuals in the latest generation for a cohort of about ``n_cohort``: with one
        yield ``n_cohort / cohort_yield`` (`size_from_yield`), with per-generation yields
        ``n_cohort / sum_g s_g y_g`` (`size_from_generation_yields`; module notes)."""
        try:
            if self.generation_yields is None:
                return size_from_yield(n_cohort, self._cohort_yield)
            if self.relative_sizes(100_000) is None:
                return size_from_generation_yields(n_cohort, self.generation_yields)
            return size_from_generation_yields(n_cohort, self.generation_yields,
                                               self.relative_sizes)
        except ValueError as e:
            raise ProfileError(f"{self.label}: {e}") from None

    def _size_record(self, n_cohort: int, n_per_generation: int) -> dict:
        """The yield entries of a build record's ``size``."""
        if self.generation_yields is None:
            return {"n_cohort": n_cohort, "cohort_yield": self._cohort_yield}
        rel = self.relative_sizes(n_per_generation) or {}
        return {"n_cohort": n_cohort, "cohort_yield": self.cohort_yield_at(n_per_generation),
                "generation_yields": {str(g): y for g, y in self.generation_yields.items()},
                "relative_sizes": {str(g): rel.get(g, 1.0) for g in self.generation_yields},
                "expected_split": {str(g): v for g, v in
                                   self.cohort_split(n_per_generation).items()}}

    def _parts(self) -> dict:
        return {name: {"ref": p.label, "digest": p.digest}
                for name, p in (("population", self.population_profile),
                                ("ascertainment", self.ascertainment_profile))}

    def population(self, n_cohort: int, seed: int | None = None, *, run: bool = True,
                   population_seed: int | None = None, skip=None, **slots):
        """The population for a cohort of about ``n_cohort`` (`population_size`). Its seed is
        ``population_seed`` if given, else derived from ``seed`` (`derive_seeds`; None: fresh).
        ``skip`` names modules not to run (``"pedigree_only"``: the pedigree alone; see
        `Population`)."""
        notes = self._guard()
        seeds = self._seeds(seed, population_seed, None)
        n = self.population_size(n_cohort)
        pop = self.population_profile.build(n, seeds["population"], run=run, skip=skip, **slots)
        rec = dict(pop._initial[RECORD_KEY])
        rec.update(profile=self.label, digest=self.digest, status=self.status,
                   parts=self._parts(), seeds=seeds,
                   size={**rec["size"], **self._size_record(n_cohort, n)},
                   notes=list(rec.get("notes", [])) + notes)
        rec["provides"] = _json(self.population_profile.provides)
        pop._initial[RECORD_KEY] = BuildRecord.from_dict(rec).to_dict()
        return pop

    @staticmethod
    def _seeds(seed, population_seed, sampling_seed) -> dict:
        if seed is None and (population_seed is None or sampling_seed is None):
            seed = fresh_seed()
        derived = derive_seeds(seed) if seed is not None else {}
        return {"seed": seed,
                "population": derived.get("population") if population_seed is None
                else int(population_seed),
                "sampling": derived.get("sampling") if sampling_seed is None
                else int(sampling_seed)}

    def cohort(self, n_cohort: int, seed: int | None = None, *, pop=None,
               population_seed: int | None = None, sampling_seed: int | None = None,
               skip=None, **slots):
        """Build and run the population (unless ``pop`` is given) and draw the cohort: a
        `SampledCohort` whose build record (`profiles.build_record`) names this profile, both
        seeds and the compatibility report. One ``seed`` gives both seeds (`derive_seeds`);
        either can be given explicitly instead. ``skip`` names modules the population does not run
        (``"pedigree_only"``; see `Population`)."""
        seeds = self._seeds(seed, population_seed, sampling_seed)
        if pop is None:
            pop = self.population(n_cohort, seeds["seed"], population_seed=seeds["population"],
                                  skip=skip, **slots)
        elif slots or skip is not None:
            raise ProfileError("slots or skip given together with pop=")
        notes = self._guard()
        import dataclasses as dc

        sc = self.ascertainment_profile.sample(
            pop, seeds["sampling"],
            record_extra={"parts": self._parts(), "seeds": seeds, "notes": tuple(notes),
                          "size": self._size_record(
                              n_cohort, int(pop.individuals.generation_sizes[-1]))})
        rec = dict(sc.profile_build)
        pop_rec = pop._initial.get(RECORD_KEY) or {}
        rec.update(profile=self.label, digest=self.digest, status=self.status,
                   behavior={**pop_rec.get("behavior", {}), **rec["behavior"]})
        return dc.replace(sc, profile_build=BuildRecord.from_dict(rec).to_dict())

    def fit_record(self):
        """The fit record that ``fit`` names (`profiles.fit.FitRecord`; a path relative to
        the registry root holding this version), or None."""
        if not self.fit:
            return None
        import os

        from .fit import FitRecord

        root = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(self.where))))
        return FitRecord.read(os.path.join(root, self.fit))

    def describe(self) -> dict:
        d = super().describe()
        d.update(population=self.population_profile.label,
                 ascertainment=self.ascertainment_profile.label,
                 cohort_yield=self.cohort_yield, export_layout=self.export_layout, fit=self.fit,
                 part_overrides=_json(self.part_overrides))
        if self.generation_yields is not None:
            d.update(generation_yields={str(g): y for g, y in self.generation_yields.items()},
                     generation_yields_info=_json(self.generation_yields_info),
                     cohort_split={str(g): v for g, v in self.cohort_split().items()})
        return d
