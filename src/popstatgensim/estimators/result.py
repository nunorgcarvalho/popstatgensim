"""The one result type every estimator returns (section 11 of the design).

``EstimateResult.params`` maps a parameter name to ``(estimate, standard error)``; names follow
the design (``var_<component>``, ``var_e``, ``h2_<component>``, ``h2``, ``r2_phenotype``, ...),
not the tool's positional ones. ``truth`` holds the simulator's value of the same parameters,
where known, and :meth:`EstimateResult.compare` turns the two into z-scores.
"""

from __future__ import annotations

import functools
import importlib
import math
import subprocess
from dataclasses import dataclass, field
from typing import Any, Callable, Mapping

import numpy as np

__all__ = ["EstimateResult", "versions"]


@dataclass(eq=False)
class EstimateResult:
    """Estimates of one method on one data set, with the simulator's truth where known.

    Attributes
    ----------
    method : str
        ``"greml"``, ``"prscs"``, ``"he"``, ``"pgs_eval"``, ...
    params : dict of str to (float, float)
        Parameter name to (estimate, standard error); the standard error is NaN when the method
        reports none.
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
        True values of parameters, under the names of ``params``.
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
        self.params = {str(k): (_float(e), _float(s)) for k, (e, s) in self.params.items()}
        if self.truth is not None:
            self.truth = {str(k): float(v) for k, v in dict(self.truth).items()}

    # ---- construction from a Falconer record ----
    @classmethod
    def from_falconer(
        cls,
        result: Any,
        method: str,
        rename: Mapping[str, str | None] | Callable[[str], str | None] | None = None,
        *,
        truth: Mapping[str, float] | None = None,
        diagnostics: Mapping[str, Any] | None = None,
    ) -> "EstimateResult":
        """Build a result from a Falconer ``Result`` record.

        Parameters
        ----------
        result : falconer.results.Result
            Any in-memory Falconer record; ``params`` come from its ``table()``.
        method : str
        rename : dict or callable, optional
            Falconer parameter name to the name used here. A dict leaves names it does not
            mention unchanged; a callable is applied to every name. A name mapped to None is
            dropped.
        truth : dict, optional
            True values, under the renamed names.
        diagnostics : dict, optional
            Extra diagnostics added to (and overriding) the record's own.

        Returns
        -------
        EstimateResult
            With ``messages``, ``timing`` and ``diagnostics`` copied from the record,
            ``versions`` including Falconer's, and ``raw`` the record itself.
        """
        if rename is None:
            fn = lambda s: s  # noqa: E731
        elif callable(rename):
            fn = rename
        else:
            mapping = dict(rename)
            fn = lambda s: mapping.get(s, s)  # noqa: E731
        params: dict[str, tuple[float, float]] = {}
        for row in result.table():
            name = fn(row.name)
            if name is None:
                continue
            if name in params:
                raise ValueError(f"two parameters of the {method} result are both named {name!r}")
            params[name] = (row.estimate, row.se)
        diag = dict(getattr(result, "diagnostics", {}) or {})
        diag.update(diagnostics or {})
        return cls(method=method, params=params, diagnostics=diag,
                   timing=dict(getattr(result, "timing", {}) or {}),
                   messages=list(getattr(result, "messages", []) or []),
                   versions=versions(falconer=True), truth=None if truth is None else dict(truth),
                   raw=result)

    # ---- views ----
    def estimate(self, name: str) -> float:
        """The estimate of one parameter."""
        return self.params[name][0]

    def se(self, name: str) -> float:
        """The standard error of one parameter (NaN if none)."""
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

        Keys: ``method``; ``params.<name>.estimate`` and ``params.<name>.se``; ``truth.<name>``;
        ``diagnostics.<key>``, ``timing.<key>`` and ``versions.<key>`` (nested dicts flattened
        with dots); ``messages`` (a list). NaN is kept as NaN, as Falconer's ``to_dict`` does;
        values without a JSON form (live objects, object arrays) are left out, and ``raw`` is
        never included.
        """
        out: dict[str, Any] = {"method": self.method}
        for name, (e, s) in self.params.items():
            out[f"params.{name}.estimate"] = e
            out[f"params.{name}.se"] = s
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
