"""The one result type every estimator returns (section 11 of the design).

Every reported quantity is one :class:`Estimate` row with its parts kept apart, as Falconer's
``falconer.results.Estimate``:

* ``param``: the quantity (``"var"``, ``"h2"``, ``"rg"``, ``"phi"``, ``"r2_phenotype"``, ...);
* ``label``: the user-facing component it refers to (a GRM, an annotation, an LD panel, a
  covariate, ...), any string, or None;
* ``traits``: a tuple of trait names, empty, one or two;

and a display name built from them in one place, :func:`estimate_name`::

    name := param [ "[" label "]" ] [ "(" trait { "," trait } ")" ]

for example ``h2``, ``var_e``, ``var[snp]``, ``h2[o]``, ``rg[snp](y1,y2)``, ``phi[chr1]``.
A label is always in brackets, so any string is a legal label and none can collide with the
plain names (``var_e``, ``h2_liab``, ...). ``EstimateResult.params`` maps the display name to
``(estimate, standard error)``; :meth:`EstimateResult.get` looks an estimate up by its parts,
which is how code should find one rather than by building or parsing names. ``truth`` holds
the simulator's value of the same parameters, under the display names, where known, and
:meth:`EstimateResult.compare` turns the two into z-scores.
"""

from __future__ import annotations

import functools
import importlib
import math
import subprocess
from dataclasses import dataclass, field
from typing import Any, Iterable, Mapping, NamedTuple

import numpy as np

__all__ = ["Estimate", "EstimateResult", "estimate_name", "versions"]


def _traits(traits: Any) -> tuple[str, ...]:
    if traits is None:
        return ()
    if isinstance(traits, str):
        return (traits,)
    return tuple(str(t) for t in traits)


def estimate_name(param: str, label: str | None = None, traits: Any = ()) -> str:
    """The display name of an estimate: ``param``, then ``[label]`` when there is one, then
    ``(t1)`` or ``(t1,t2)`` when there are traits (Falconer's ``estimate_name``).

    Parameters
    ----------
    param : str
    label : str, optional
    traits : str or sequence of str
        One trait name, or several.

    Returns
    -------
    str
    """
    name = str(param)
    if label is not None:
        name += f"[{label}]"
    traits = _traits(traits)
    if traits:
        name += "(" + ",".join(traits) + ")"
    return name


class Estimate(NamedTuple):
    """One reported quantity (the fields of Falconer's ``falconer.results.Estimate``).

    Attributes
    ----------
    name : str
        Display name, ``estimate_name(param, label, traits)``.
    estimate : float
        NaN where undefined.
    se : float
        NaN when the method reports none.
    param : str
    label : str or None
    traits : tuple of str
    """

    name: str
    estimate: float
    se: float
    param: str
    label: str | None
    traits: tuple

    @classmethod
    def of(cls, param: str, label: str | None = None, traits: Any = (), estimate: Any = math.nan,
           se: Any = math.nan) -> "Estimate":
        """A row from its parts, with the display name derived from them."""
        label = None if label is None else str(label)
        traits = _traits(traits)
        return cls(estimate_name(param, label, traits), _float(estimate), _float(se), str(param),
                   label, traits)


def _rows(params: Any) -> list[Estimate]:
    """Rows from a dict ``name -> (estimate, se)`` (each name an unlabelled quantity) or from an
    iterable of rows with ``param``, ``label``, ``traits``, ``estimate`` and ``se`` (ours or
    Falconer's)."""
    if isinstance(params, Mapping):
        return [Estimate.of(str(k), None, (), e, s) for k, (e, s) in params.items()]
    out = []
    for r in params:
        if not all(hasattr(r, a) for a in ("param", "label", "traits", "estimate", "se")):
            raise TypeError("params must be a dict name -> (estimate, se) or an iterable of "
                            f"Estimate rows, got an element {r!r}")
        out.append(Estimate.of(r.param, r.label, r.traits, r.estimate, r.se))
    return out


@dataclass(eq=False)
class EstimateResult:
    """Estimates of one method on one data set, with the simulator's truth where known.

    Attributes
    ----------
    method : str
        ``"greml"``, ``"prscs"``, ``"he"``, ``"pgs_eval"``, ...
    params : dict of str to (float, float)
        Display name (module docstring) to (estimate, standard error); the standard error is NaN
        when the method reports none. The constructor also takes an iterable of
        :class:`Estimate` rows (or Falconer's), which keeps their parts; a dict makes every name
        an unlabelled quantity (``param`` = the name).
    diagnostics : dict
        Convergence, likelihood, jackknife blocks, solver, ... (method specific).
    timing : dict of str to float
        Seconds per stage.
    messages : list of str
        What the tool would have printed.
    versions : dict of str to str
        ``popstatgensim``, ``numpy`` and, for Falconer methods, ``falconer`` (git describe of the
        checkout when available).
    truth : dict of str to float, optional
        True values of parameters, under the display names of ``params``.
    raw : object, optional
        The tool's own result record (for Falconer methods its ``Result``); not serialized.
    """

    method: str
    params: dict[str, tuple[float, float]]
    diagnostics: dict = field(default_factory=dict)
    timing: dict = field(default_factory=dict)
    messages: list = field(default_factory=list)
    versions: dict = field(default_factory=dict)
    truth: dict[str, float] | None = None
    raw: object | None = field(default=None, repr=False)

    def __post_init__(self) -> None:
        rows = _rows(self.params)
        seen: set[str] = set()
        for r in rows:
            if r.name in seen:
                raise ValueError(f"two parameters of the {self.method} result are both named {r.name!r}")
            seen.add(r.name)
        self._by_name = {r.name: r for r in rows}
        self.params = {r.name: (r.estimate, r.se) for r in rows}
        if self.truth is not None:
            self.truth = {str(k): float(v) for k, v in dict(self.truth).items()}

    # ---- construction from a Falconer record ----
    @classmethod
    def from_falconer(
        cls,
        result: Any,
        method: str,
        *,
        rows: Iterable[Any] | None = None,
        truth: Mapping[str, float] | None = None,
        diagnostics: Mapping[str, Any] | None = None,
    ) -> "EstimateResult":
        """Build a result from a Falconer ``Result`` record, keeping its estimates' names.

        Parameters
        ----------
        result : falconer.results.Result
            Any in-memory Falconer record; the rows come from its ``table()``, parts and all.
        method : str
        rows : iterable of Estimate, optional
            Rows to use instead of ``result.table()``.
        truth : dict, optional
            True values, under the display names.
        diagnostics : dict, optional
            Extra diagnostics added to (and overriding) the record's own.

        Returns
        -------
        EstimateResult
            With ``messages``, ``timing`` and ``diagnostics`` copied from the record,
            ``versions`` including Falconer's, and ``raw`` the record itself.
        """
        diag = dict(getattr(result, "diagnostics", {}) or {})
        diag.update(diagnostics or {})
        return cls(method=method, params=list(result.table() if rows is None else rows),
                   diagnostics=diag, timing=dict(getattr(result, "timing", {}) or {}),
                   messages=list(getattr(result, "messages", []) or []),
                   versions=versions(falconer=True), truth=None if truth is None else dict(truth),
                   raw=result)

    # ---- views ----
    def table(self) -> list[Estimate]:
        """One :class:`Estimate` row per parameter, in the order of ``params``.

        A name added to ``params`` after construction is an unlabelled quantity.
        """
        out = []
        for name, (e, s) in self.params.items():
            r = self._by_name.get(name)
            out.append(r._replace(estimate=_float(e), se=_float(s)) if r is not None
                       else Estimate.of(name, None, (), e, s))
        return out

    def get(self, param: str, label: str | None = None, traits: Any = ()) -> Estimate:
        """The estimate of quantity ``param`` for ``label`` and ``traits``.

        Parameters
        ----------
        param : str
            ``"var"``, ``"h2"``, ``"var_e"``, ``"rg"``, ...
        label : str, optional
            The component (GRM, annotation, LD panel, ...); None for a quantity without one.
        traits : str or sequence of str
            One trait name or a tuple of them; empty for a quantity without traits.

        Returns
        -------
        Estimate
            ``.estimate`` and ``.se`` are the numbers, ``.name`` the display name.

        Raises
        ------
        KeyError
            If the result has no such estimate (the message lists the ones it has).
        """
        label = None if label is None else str(label)
        traits = _traits(traits)
        rows = self.table()
        for r in rows:
            if r.param == param and r.label == label and r.traits == traits:
                return r
        raise KeyError(f"{estimate_name(param, label, traits)}: no such estimate in this "
                       f"{self.method} result; it has {', '.join(r.name for r in rows) or 'none'}")

    def estimate(self, name: str) -> float:
        """The estimate of one parameter, by display name."""
        return self.params[name][0]

    def se(self, name: str) -> float:
        """The standard error of one parameter, by display name (NaN if none)."""
        return self.params[name][1]

    def compare(self) -> list[tuple[str, float, float, float, float]]:
        """Estimates against the truth.

        Returns
        -------
        list of (name, estimate, se, truth, z)
            One row per parameter named in ``truth``, in its order; ``z = (estimate - truth) /
            se``, NaN when the standard error is missing or zero, and estimate, se and z NaN for
            a truth name the method did not report. Empty when there is no truth.
        """
        rows = []
        for name, t in (self.truth or {}).items():
            est, se = self.params.get(name, (math.nan, math.nan))
            z = (est - t) / se if (math.isfinite(se) and se > 0) else math.nan
            rows.append((name, est, se, t, z))
        return rows

    def to_dict(self) -> dict[str, Any]:
        """Flat, JSON-safe dict for logs (``json.dumps`` accepts it).

        Keys: ``method``; ``params.<name>.estimate`` and ``params.<name>.se``, and for a name
        with a label or traits also ``params.<name>.param``, ``params.<name>.label`` and
        ``params.<name>.traits`` (a list), so the parts are stored and never need parsing back
        out of the name; ``truth.<name>``; ``diagnostics.<key>``, ``timing.<key>`` and
        ``versions.<key>`` (nested dicts flattened with dots); ``messages`` (a list). NaN is
        kept as NaN, as Falconer's ``to_dict`` does; values without a JSON form (live objects,
        object arrays) are left out, and ``raw`` is never included.
        """
        out: dict[str, Any] = {"method": self.method}
        for r in self.table():
            out[f"params.{r.name}.estimate"] = r.estimate
            out[f"params.{r.name}.se"] = r.se
            if r.label is not None or r.traits:
                out[f"params.{r.name}.param"] = r.param
                out[f"params.{r.name}.label"] = r.label
                out[f"params.{r.name}.traits"] = list(r.traits)
        for name, t in (self.truth or {}).items():
            out[f"truth.{name}"] = t
        for prefix in ("diagnostics", "timing", "versions"):
            _flatten(prefix, getattr(self, prefix), out)
        out["messages"] = [str(m) for m in self.messages]
        return out

    def __repr__(self) -> str:
        rows = ", ".join(f"{k}={e:.4g}" + (f"±{s:.2g}" if math.isfinite(s) else "")
                         for k, (e, s) in self.params.items())
        return f"EstimateResult({self.method}: {rows})"


# --------------------------------------------------------------------------------------------
# helpers
# --------------------------------------------------------------------------------------------
def _float(x: Any) -> float:
    if x is None:
        return math.nan
    return float(x)


_SKIP = object()


def _jsonable(v: Any) -> Any:
    if v is None or isinstance(v, (bool, str)):
        return v
    if isinstance(v, np.bool_):
        return bool(v)
    if isinstance(v, (int, np.integer)):
        return int(v)
    if isinstance(v, (float, np.floating)):
        return float(v)
    if isinstance(v, np.ndarray):
        if v.dtype.kind in "biuf":
            return v.tolist()
        if v.dtype.kind in "US":
            return v.astype(str).tolist()
        v = v.tolist()
    if isinstance(v, (list, tuple)):
        out = [_jsonable(x) for x in v]
        return _SKIP if any(x is _SKIP for x in out) else out
    return _SKIP


def _flatten(prefix: str, v: Any, out: dict) -> None:
    if isinstance(v, Mapping):
        for k, x in v.items():
            _flatten(f"{prefix}.{k}", x, out)
    else:
        j = _jsonable(v)
        if j is not _SKIP:
            out[prefix] = j


def versions(*, falconer: bool = False) -> dict[str, str]:
    """Versions to record with a result.

    Parameters
    ----------
    falconer : bool
        Also record Falconer: ``git describe --always --dirty --tags`` of its checkout when it
        is one, else the installed package version.

    Returns
    -------
    dict of str to str
    """
    from .. import __version__

    out = {"popstatgensim": __version__, "numpy": np.__version__}
    if falconer:
        out["falconer"] = _falconer_version()
    return out


@functools.lru_cache(maxsize=1)
def _falconer_version() -> str:
    """Falconer's version; computed once per process (the checkout does not change under a
    running analysis, and a subprocess per result would dominate small fits)."""
    import os

    try:
        mod = importlib.import_module("falconer")
    except ImportError:
        return "not installed"
    root = os.path.dirname(os.path.dirname(os.path.abspath(mod.__file__)))
    try:
        r = subprocess.run(["git", "-C", root, "describe", "--always", "--dirty", "--tags"],
                           capture_output=True, text=True, timeout=10)
        if r.returncode == 0 and r.stdout.strip():
            return r.stdout.strip()
    except (OSError, subprocess.SubprocessError):
        pass
    try:
        from importlib.metadata import version

        return version("falconer")
    except Exception:  # noqa: BLE001 - any metadata failure means "unknown"
        return getattr(mod, "__version__", "unknown")
