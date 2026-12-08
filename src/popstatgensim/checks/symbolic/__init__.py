"""Symbolic verification of the document's identity steps (SymPy; an optional dependency).

An *identity* item of the psgw markup follows by algebra from the items it depends on
(``\\dependson{...}``; per line of a display, ``\\via{...}``). This subpackage confirms such a
step symbolically: it rewrites ``lhs - rhs`` with the premises the step cites (definitions,
structural equations, moment facts, domains, independences) and reports ``verified``,
``failed`` (with the residual) or ``not_checkable``. See ``docs/architecture/symbolic_checks.md``.

Install with ``pip install popstatgensim[checks]`` (the verification engine's extra).
"""

try:
    import sympy  # noqa: F401
except ImportError as err:  # pragma: no cover - exercised only without sympy
    raise ImportError("popstatgensim.checks.symbolic needs SymPy: "
                      "pip install 'popstatgensim[checks]'") from err

from .domains import Domain
from .operators import Cov, DRAWS, E, INDIVIDUALS, VARIANTS, Var, over_symbol
from .premises import Independence, Premise, Registry, Rule
from .steps import Checker, Display, DisplayResult, Line, Step, StepResult
from .vocabulary import Family, Vocabulary

__all__ = [
    "E", "Var", "Cov", "INDIVIDUALS", "VARIANTS", "DRAWS", "over_symbol", "Domain",
    "Family", "Vocabulary",
    "Rule", "Independence", "Premise", "Registry",
    "Step", "Line", "Display", "StepResult", "DisplayResult", "Checker",
]
