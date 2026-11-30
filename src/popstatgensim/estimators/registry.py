"""A registry of estimators: what each consumes, so new ones plug in without touching the data layer.

An entry records which of the section-10 records each input argument takes (``"grm"``,
``"sumstats"``, ``"ld_scores"``, ``"ld_blocks"``, ``"genotypes"``, ``"phenotype"``) and which
optional packages it needs. A later layer (simmgr, a cohort convenience) can then build the
inputs an estimator asks for from a simulation and call it by name::

    from popstatgensim import estimators as est
    est.available()                                 # ['greml', 'he', 'prscs']
    est.get("greml").requires                       # {'y': 'phenotype', 'grms': 'grm'}
    res = est.run("he", y=y, grms=[grm])

The built-in estimators register themselves when ``popstatgensim.estimators`` is imported. A
:class:`Registry` instance is independent of the default one, for tests or private sets.
"""

from __future__ import annotations

import importlib
from dataclasses import dataclass, field
from typing import Any, Callable, Mapping

__all__ = ["RECORD_KINDS", "Entry", "Registry", "register", "available", "get", "run"]

RECORD_KINDS = ("grm", "sumstats", "ld_scores", "ld_blocks", "genotypes", "phenotype")


@dataclass(frozen=True)
class Entry:
    """One registered estimator.

    Attributes
    ----------
    name : str
    fn : callable
        Called with keyword arguments; returns an ``EstimateResult`` (or, for a predictor such as
        PRS-CS, an object that produces one).
    requires : dict of str to str
        Argument name to the record kind it takes (one of ``RECORD_KINDS``).
    dependencies : tuple of str
        Optional packages the estimator imports (e.g. ``("falconer",)``).
    description : str
        First line of the function's docstring unless given.
    """

    name: str
    fn: Callable[..., Any]
    requires: dict = field(default_factory=dict)
    dependencies: tuple = ()
    description: str = ""

    def installed(self) -> bool:
        """Whether every optional dependency can be imported."""
        for dep in self.dependencies:
            try:
                importlib.import_module(dep)
            except ImportError:
                return False
        return True


class Registry:
    """A name -> :class:`Entry` table."""

    def __init__(self) -> None:
        self._entries: dict[str, Entry] = {}

    def register(self, name: str, fn: Callable[..., Any] | None = None, *,
                 requires: Mapping[str, str], dependencies: tuple[str, ...] | list[str] = (),
                 description: str | None = None, replace: bool = False):
        """Register an estimator; usable as a decorator when ``fn`` is omitted.

        Parameters
        ----------
        name : str
        fn : callable, optional
        requires : dict of str to str
            Argument name to record kind, e.g. ``{"y": "phenotype", "grms": "grm"}``.
        dependencies : sequence of str
            Optional packages it needs.
        description : str, optional
        replace : bool
            Allow replacing an existing entry of the same name.

        Returns
        -------
        Entry, or a decorator when ``fn`` is None.
        """
        if fn is None:
            def deco(f):
                self.register(name, f, requires=requires, dependencies=dependencies,
                              description=description, replace=replace)
                return f
            return deco
        if not isinstance(name, str) or not name:
            raise ValueError(f"estimator name must be a non-empty str, got {name!r}")
        if not callable(fn):
            raise TypeError(f"fn of estimator {name!r} is not callable")
        req = dict(requires)
        bad = {a: k for a, k in req.items() if k not in RECORD_KINDS}
        if bad:
            raise ValueError(f"estimator {name!r}: unknown record kinds {bad}; kinds are {RECORD_KINDS}")
        if name in self._entries and not replace:
            raise ValueError(f"an estimator named {name!r} is already registered (replace=True to replace it)")
        if description is None:
            doc = (fn.__doc__ or "").strip().splitlines()
            description = doc[0].strip() if doc else ""
        entry = Entry(name, fn, req, tuple(dependencies), description)
        self._entries[name] = entry
        return entry

    def available(self, *, installed: bool = False) -> list[str]:
        """Registered names, sorted; with ``installed=True`` only those whose optional
        dependencies import."""
        return sorted(n for n, e in self._entries.items() if not installed or e.installed())

    def get(self, name: str) -> Entry:
        """The entry of one estimator."""
        try:
            return self._entries[name]
        except KeyError:
            raise KeyError(f"no estimator named {name!r}; available: {self.available()}") from None

    def run(self, name: str, /, **inputs: Any) -> Any:
        """Call an estimator by name with keyword inputs; every argument in its ``requires``
        must be given."""
        entry = self.get(name)
        missing = [a for a in entry.requires if a not in inputs]
        if missing:
            raise TypeError(f"estimator {name!r} needs inputs {missing} "
                            f"({', '.join(entry.requires[a] for a in missing)})")
        return entry.fn(**inputs)


_DEFAULT = Registry()


def register(name: str, fn: Callable[..., Any] | None = None, *, requires: Mapping[str, str],
             dependencies: tuple[str, ...] | list[str] = (), description: str | None = None,
             replace: bool = False):
    """Register an estimator in the default registry (see :meth:`Registry.register`)."""
    return _DEFAULT.register(name, fn, requires=requires, dependencies=dependencies,
                             description=description, replace=replace)


def available(*, installed: bool = False) -> list[str]:
    """Names in the default registry (see :meth:`Registry.available`)."""
    return _DEFAULT.available(installed=installed)


def get(name: str) -> Entry:
    """An entry of the default registry."""
    return _DEFAULT.get(name)


def run(name: str, /, **inputs: Any) -> Any:
    """Run an estimator of the default registry by name (see :meth:`Registry.run`)."""
    return _DEFAULT.run(name, **inputs)
