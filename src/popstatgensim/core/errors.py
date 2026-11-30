"""Exception hierarchy for popstatgensim.

Every error the package raises on purpose derives from :class:`PopStatGenError`, and each
subclass also derives from the closest built-in exception, so ``except ValueError`` keeps working
for code that does not know about this module.
"""

from __future__ import annotations

import importlib
from types import ModuleType


class PopStatGenError(Exception):
    """Base class of all popstatgensim errors."""


class SpecError(PopStatGenError, ValueError):
    """A specification (configuration object or manifest) is invalid.

    The message starts with the location of the problem, e.g. ``Trait.components[1].var: ...``.
    """


class PedigreeError(PopStatGenError, ValueError):
    """Individuals, unions or parent links are inconsistent (wrong sex, unknown parent, ...)."""


class MissingDataError(PopStatGenError, LookupError):
    """Requested data is not available, e.g. genotypes of a dropped generation or an unset trait."""


class OptionalDependencyError(PopStatGenError, ImportError):
    """A feature needs an optional dependency that is not installed."""


def require(module_name: str, extra: str) -> ModuleType:
    """Import an optional dependency or explain how to install it.

    Parameters
    ----------
    module_name : str
        Module to import, e.g. ``"matplotlib.pyplot"``.
    extra : str
        The pip extra of popstatgensim that provides it, e.g. ``"plot"``.

    Returns
    -------
    module
        The imported module.

    Raises
    ------
    OptionalDependencyError
        If the import fails; the message names the module and the pip extra.
    """
    try:
        return importlib.import_module(module_name)
    except ImportError as e:
        raise OptionalDependencyError(
            f"this feature needs the optional dependency {module_name!r}, which is not installed; "
            f"install it with: pip install 'popstatgensim[{extra}]'"
        ) from e
