"""Import Falconer's in-memory API, an optional dependency, with an actionable error."""

from __future__ import annotations

import importlib
from types import ModuleType

from ..core.errors import OptionalDependencyError

_HOW = ("Falconer is an optional dependency of popstatgensim's estimators and is not on PyPI: "
        "install a checkout of github.com/sashagusev/falconer that has the in-memory API "
        "(branch psg-integration) with `pip install -e <checkout>`")


def falconer(module: str) -> ModuleType:
    """Import ``falconer.<module>`` (``"greml"``, ``"prscs"``, ...).

    Raises
    ------
    OptionalDependencyError
        If Falconer, or that module of it, is not installed.
    """
    try:
        importlib.import_module("falconer")
    except ImportError as e:
        raise OptionalDependencyError(f"this estimator needs Falconer. {_HOW}") from e
    try:
        return importlib.import_module(f"falconer.{module}")
    except ModuleNotFoundError as e:
        if e.name != f"falconer.{module}":
            raise
        raise OptionalDependencyError(
            f"the installed Falconer has no in-memory module falconer.{module}. {_HOW}") from e
