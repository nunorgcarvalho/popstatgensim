"""Moment operators: unevaluated expectation, variance and covariance over a named context.

An operator node carries the context it averages over as its last argument, a SymPy symbol
(:data:`INDIVIDUALS`, :data:`VARIANTS` or :data:`DRAWS`, the values of the psgw ``over`` key),
because the document averages over different things
in different places: expectations of genotypes average over individuals, moments of effect sizes
average over variants (the hidden ``over`` key of the psgw markup). The nodes never evaluate
themselves; :mod:`.normal` rewrites them with the premises a step cites.
"""

from __future__ import annotations

import sympy as sp

__all__ = ["E", "Var", "Cov", "Corr", "Given", "INDIVIDUALS", "VARIANTS", "DRAWS", "OVERS",
           "over_symbol", "base_of", "given_of", "MOMENTS"]

INDIVIDUALS = sp.Symbol("individuals")
VARIANTS = sp.Symbol("variants")
DRAWS = sp.Symbol("draws")
OVERS = {"individuals": INDIVIDUALS, "variants": VARIANTS, "draws": DRAWS}


class Given(sp.Function):
    """A conditional averaging context: ``Given(individuals, T_info)`` averages over individuals
    given the information set ``T_info`` (the document's ``\\E[\\cdot \\mid \\Tinfo]``).

    Its first argument is the base context, the others the information sets conditioned on (the
    symbols of :class:`.Family` entries marked ``information``), in canonical order. What a
    conditioning makes constant is the vocabulary's business (:meth:`.Vocabulary.random_atoms`).
    """

    @classmethod
    def eval(cls, base, *infos):  # noqa: D102 - SymPy hook: canonical order, no empty context
        if not infos:
            return base
        ordered = sorted(infos, key=sp.default_sort_key)
        if list(infos) != ordered or len(set(ordered)) != len(ordered):
            return cls(base, *sorted(set(ordered), key=sp.default_sort_key))
        return None

    def _sympystr(self, printer) -> str:
        return f"{printer._print(self.args[0])} | {', '.join(map(printer._print, self.args[1:]))}"


def base_of(over: sp.Basic) -> sp.Basic:
    """The base averaging context of ``over`` (``individuals`` for ``Given(individuals, ...)``)."""
    return over.args[0] if isinstance(over, Given) else over


def given_of(over: sp.Basic) -> tuple[sp.Basic, ...]:
    """The information sets ``over`` conditions on (empty for a plain context)."""
    return tuple(over.args[1:]) if isinstance(over, Given) else ()


def over_symbol(over: str | sp.Symbol) -> sp.Symbol:
    """The context symbol for ``over`` (a name such as ``"variants"`` or the symbol itself; a
    conditional context :class:`Given` is returned as it is)."""
    if isinstance(over, Given):
        over_symbol(over.args[0])
        return over
    if isinstance(over, sp.Symbol):
        if over not in OVERS.values():
            raise ValueError(f"unknown averaging context {over}")
        return over
    try:
        return OVERS[over]
    except KeyError:
        raise ValueError(f"unknown averaging context {over!r}; known: {sorted(OVERS)}") from None


def _subscript(over: sp.Basic) -> str:
    over = base_of(over)
    return "" if over == INDIVIDUALS else f"_{over}"


def _latex_subscript(over: sp.Basic) -> str:
    over = base_of(over)
    return "" if over == INDIVIDUALS else r"_{\text{%s}}" % over


class _Moment(sp.Function):
    """Base of the moment operators: never evaluates; prints with square brackets."""

    _label = ""

    @classmethod
    def eval(cls, *args):  # noqa: D102 - SymPy hook; returning None keeps the node unevaluated
        return None

    @property
    def over(self) -> sp.Basic:
        return self.args[-1]

    @property
    def operands(self) -> tuple[sp.Basic, ...]:
        return self.args[:-1]

    def _sympystr(self, printer) -> str:
        inner = ", ".join(printer._print(a) for a in self.operands)
        given = given_of(self.over)
        if given:
            inner += " | " + ", ".join(printer._print(g) for g in given)
        return f"{self._label}{_subscript(self.over)}[{inner}]"

    def _latex(self, printer, exp=None) -> str:
        inner = ", ".join(printer._print(a) for a in self.operands)
        given = given_of(self.over)
        if given:
            inner += r" \mid " + ", ".join(printer._print(g) for g in given)
        out = r"\mathrm{%s}%s\left[%s\right]" % (self._label, _latex_subscript(self.over), inner)
        # SymPy's printer passes ``exp`` for a power of a function node (E[x]^2)
        return out if exp is None else r"%s^{%s}" % (out, exp)


class E(_Moment):
    """``E(x, over)``: the expectation of ``x`` over the context ``over``."""
    nargs = 2
    _label = "E"


class Var(_Moment):
    """``Var(x, over)``: the variance of ``x`` over ``over``."""
    nargs = 2
    _label = "Var"


class Cov(_Moment):
    """``Cov(x, y, over)``: the covariance of ``x`` and ``y`` over ``over``."""
    nargs = 3
    _label = "Cov"


class Corr(_Moment):
    """``Corr(x, y, over)``: the correlation of ``x`` and ``y`` over ``over``."""
    nargs = 3
    _label = "Corr"


MOMENTS = (E, Var, Cov, Corr)
