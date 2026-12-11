"""The registry: where profile versions and target sets are found, and the default versions.

A registry reads one or more **roots**, each laid out as::

    <root>/population/<name>/<version>.yaml
    <root>/ascertainment/<name>/<version>.yaml
    <root>/simulation/<name>/<version>.yaml
    <root>/targets/<name>/<version>.yaml
    <root>/arrays/<name>.npz + <name>.yaml      (datasets: data.Dataset)
    <root>/registry.yaml                          defaults: {<kind>: {<name>: <version>}}

The package's own root is ``popstatgensim/profiles/data``; `Registry(roots=[...])` adds others
(for profiles of one's own) after it. A version may be defined in one root only. Defaults of a
later root replace those of an earlier one. Each kind is its own name space (D-0125).

A bare name means its **default version**: a pointer in ``registry.yaml``, so moving a default is
one edited line. Only a released version can be a default. Retired versions are kept and
buildable but not listed by default.

Documents are read when first used and cached; `validate` reads them all and checks every
cross-reference.
"""

from __future__ import annotations

import builtins
import os
from typing import Any, Iterable

from ..core.yamlio import yaml_loader
from .base import (AscertainmentProfile, PopulationProfile, Profile, SimulationProfile,
                   read_header)
from .data import Dataset, allele_spectra, population_grids, read_arrays_dir
from .refs import KINDS, ProfileError, Ref
from .targets import TargetSet

__all__ = ["Registry", "PACKAGE_ROOT"]

#: The package's own registry root.
PACKAGE_ROOT = os.path.join(os.path.dirname(__file__), "data")

_CLASSES = {"population": PopulationProfile, "ascertainment": AscertainmentProfile,
            "simulation": SimulationProfile}


class Registry:
    """Profile versions, target sets and datasets found under ``roots`` (see the module notes).

    Parameters
    ----------
    roots : list of paths, optional
        Extra roots, read after the package's own.
    package : bool
        Include the package's root (default True; tests of toy profiles may leave it out).
    """

    def __init__(self, roots: Iterable[str] | None = None, *, package: bool = True):
        self.roots = ([PACKAGE_ROOT] if package else []) + [os.fspath(r) for r in roots or ()]
        self._loader = yaml_loader()
        self._paths: dict[Ref, str] = {}
        self._defaults: dict[tuple[str, str], int] = {}
        self._cache: dict[Ref, Any] = {}
        self._loading: set[Ref] = set()
        self.datasets: dict[str, Dataset] = {**population_grids(), **allele_spectra()}
        for root in self.roots:
            self._scan(root)

    # -- reading ----------------------------------------------------------------------------------

    def _yaml(self, path: str):
        import yaml

        with open(path) as f:
            try:
                return yaml.load(f, Loader=self._loader)
            except yaml.YAMLError as e:
                raise ProfileError(f"{path}: not valid YAML: {e}") from None

    def _scan(self, root: str) -> None:
        if not os.path.isdir(root):
            raise ProfileError(f"profile registry root {root} is not a directory")
        for kind in KINDS:
            kdir = os.path.join(root, kind)
            if not os.path.isdir(kdir):
                continue
            for name in sorted(os.listdir(kdir)):
                ndir = os.path.join(kdir, name)
                if not os.path.isdir(ndir):
                    continue
                for fn in sorted(os.listdir(ndir)):
                    if not fn.endswith(".yaml"):
                        continue
                    stem = fn[:-5]
                    if not stem.isdigit():
                        raise ProfileError(f"{os.path.join(ndir, fn)}: a version file is named "
                                           "<version>.yaml")
                    ref = Ref(kind, name, int(stem))
                    if ref in self._paths:
                        raise ProfileError(f"{ref} is defined twice: {self._paths[ref]} and "
                                           f"{os.path.join(ndir, fn)}")
                    self._paths[ref] = os.path.join(ndir, fn)
        for name, ds in read_arrays_dir(os.path.join(root, "arrays"), self._loader).items():
            if name in self.datasets:
                raise ProfileError(f"dataset {name!r} is defined twice")
            self.datasets[name] = ds
        reg = os.path.join(root, "registry.yaml")
        if os.path.isfile(reg):
            doc = self._yaml(reg) or {}
            extra = set(doc) - {"defaults"}
            if extra:
                raise ProfileError(f"{reg}: unknown keys {sorted(extra)}")
            for kind, names in (doc.get("defaults") or {}).items():
                if kind not in KINDS or not isinstance(names, dict):
                    raise ProfileError(f"{reg}: defaults.{kind}: expected a kind of "
                                       f"{', '.join(KINDS)} mapping names to versions")
                for name, v in names.items():
                    if isinstance(v, bool) or not isinstance(v, int):
                        raise ProfileError(f"{reg}: defaults.{kind}.{name} must be a version "
                                           f"number, got {v!r}")
                    self._defaults[(kind, name)] = v

    # -- references -------------------------------------------------------------------------------

    def versions(self, kind: str, name: str) -> list[int]:
        """The versions of a profile, in increasing order."""
        return sorted(r.version for r in self._paths if r.kind == kind and r.name == name)

    def names(self, kind: str | None = None) -> list[Ref]:
        """Every profile (``kind:name``, no version), sorted."""
        return sorted({Ref(r.kind, r.name) for r in self._paths
                       if kind is None or r.kind == kind})

    def default(self, kind: str, name: str) -> int | None:
        """The default version of a profile, or None."""
        return self._defaults.get((kind, name))

    def resolve(self, ref: str | Ref, kind: str | None = None) -> Ref:
        """The pinned reference: a bare name becomes its default version."""
        r = Ref.parse(ref, kind)
        if not r.pinned:
            v = self.default(r.kind, r.name)
            if v is None:
                have = self.versions(r.kind, r.name)
                if not have:
                    raise ProfileError(self._unknown(r))
                raise ProfileError(f"{r} has no default version; name one of "
                                   f"{', '.join(f'@{x}' for x in have)}")
            r = r.at(v)
        if r not in self._paths:
            raise ProfileError(self._unknown(r))
        return r

    def _unknown(self, r: Ref) -> str:
        import difflib

        have = [str(x) for x in self.names(r.kind)]
        close = difflib.get_close_matches(str(Ref(r.kind, r.name)), have, n=1)
        if r.pinned and self.versions(r.kind, r.name):
            return (f"{r} does not exist; versions: "
                    f"{', '.join(f'@{x}' for x in self.versions(r.kind, r.name))}")
        hint = f"; did you mean {close[0]!r}?" if close else ""
        return f"unknown {r.kind} profile {r.name!r}{hint} (known: {', '.join(have) or 'none'})"

    def path(self, ref: str | Ref, kind: str | None = None) -> str:
        """The file of a version."""
        return self._paths[self.resolve(ref, kind)]

    # -- loading ----------------------------------------------------------------------------------

    def _families(self) -> None:
        from . import families  # noqa: F401  (registers the package's families)

    def get(self, ref: str | Ref, kind: str | None = None):
        """The profile (or target set) a reference names, read on first use and cached."""
        r = self.resolve(ref, kind)
        if r in self._cache:
            return self._cache[r]
        if r in self._loading:
            raise ProfileError(f"{r} refers to itself")
        self._loading.add(r)
        try:
            path = self._paths[r]
            doc = self._yaml(path)
            head = read_header(doc, path)
            if head.ref != r:
                raise ProfileError(f"{path}: its profile block says {head.ref}, its path {r}")
            if r.kind == "targets":
                obj = TargetSet.from_document(doc, where=path)
            elif r.kind == "simulation":
                obj = SimulationProfile(doc, path, self._part)
            else:
                self._families()
                obj = _CLASSES[r.kind](doc, path, self.datasets)
        finally:
            self._loading.discard(r)
        self._cache[r] = obj
        return obj

    def _part(self, ref: Ref) -> Profile:
        return self.get(ref)

    def population(self, ref: str | Ref, **params) -> PopulationProfile:
        """A population profile; ``params`` change its parameters (`PopulationProfile.modify`)."""
        p = self.get(ref, "population")
        return p.modify(**params) if params else p

    def ascertainment(self, ref: str | Ref, **params) -> AscertainmentProfile:
        """An ascertainment profile; ``params`` change or fill its parameters (free ones are
        use parameters, fixed ones overrides)."""
        p = self.get(ref, "ascertainment")
        return p.modify(**params) if params else p

    def simulation(self, ref: str | Ref) -> SimulationProfile:
        """A simulation profile."""
        return self.get(ref, "simulation")

    def targets(self, ref: str | Ref) -> TargetSet:
        """A target set."""
        return self.get(ref, "targets")

    def dataset(self, name: str) -> Dataset:
        """A named dataset."""
        if name not in self.datasets:
            raise ProfileError(f"unknown dataset {name!r}; known: "
                               f"{', '.join(sorted(self.datasets)) or 'none'}")
        return self.datasets[name]

    # -- listing and validation -------------------------------------------------------------------

    def list(self, kind: str | None = None, *, include_retired: bool = False) -> builtins.list:
        """One row per profile: ``{kind, name, versions, default, status}``, ``status`` mapping
        each listed version to its status (retired versions only with ``include_retired``)."""
        if kind is not None and kind not in KINDS:
            raise ProfileError(f"unknown kind {kind!r}; expected one of {', '.join(KINDS)}")
        rows = []
        for base in self.names(kind):
            status = {}
            for v in self.versions(base.kind, base.name):
                st = read_header(self._yaml(self._paths[base.at(v)]),
                                 self._paths[base.at(v)]).status
                if st != "retired" or include_retired:
                    status[v] = st
            if status:
                rows.append({"kind": base.kind, "name": base.name, "versions": sorted(status),
                             "default": self.default(base.kind, base.name), "status": status})
        return rows

    def validate(self, *, raise_on_problem: bool = True) -> builtins.list[str]:
        """Read every document and check: defaults exist and are released; target sets and
        ``fitted_on`` references exist; simulation parts are compatible (no hard finding);
        released and retired versions are intact (`Profile.problems`). Returns the problems (and
        raises `ProfileError` listing them unless ``raise_on_problem=False``)."""
        problems = []
        for (kind, name), v in sorted(self._defaults.items()):
            r = Ref(kind, name, v)
            if r not in self._paths:
                problems.append(f"default {Ref(kind, name)} -> @{v}: no such version")
                continue
            st = read_header(self._yaml(self._paths[r]), self._paths[r]).status
            if st != "released":
                problems.append(f"default {Ref(kind, name)} -> {r} is {st}; only a released "
                                "version can be a default")
        for r in sorted(self._paths):
            try:
                obj = self.get(r)
            except ProfileError as e:
                problems.append(f"{r}: {e}")
                continue
            if isinstance(obj, TargetSet):
                unknown = obj.unknown_statistics()
                if unknown:
                    problems.append(f"{r}: statistics not registered: {', '.join(unknown)}")
                continue
            for t in obj.targets:
                if t not in self._paths:
                    problems.append(f"{r}: target set {t} does not exist")
            fo = getattr(obj, "fitted_on", None)
            if fo is not None and fo not in self._paths:
                problems.append(f"{r}: fitted_on {fo} does not exist")
            problems += [f"{r}: {p}" for p in obj.problems()]
            if isinstance(obj, SimulationProfile):
                rep = obj.check()
                problems += [f"{r}: parts incompatible: {f.feature}: {f.reason}"
                             for f in rep.hard]
                if obj.fit:
                    from .fit import record_problems

                    try:
                        problems += [f"{r}: {p}" for p in record_problems(obj, obj.fit_record())]
                    except ProfileError as e:
                        problems.append(f"{r}: {e}")
        if problems and raise_on_problem:
            raise ProfileError("profile registry problems:\n  " + "\n  ".join(problems))
        return problems

    def __repr__(self) -> str:
        return f"Registry({len(self._paths)} versions, roots={self.roots})"
