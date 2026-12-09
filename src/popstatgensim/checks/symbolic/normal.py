"""Normal form of an expression under a set of premises, and the residual of a step.

The normalizer rewrites an expression top-down: at every node it first tries the premises'
rules on the node itself, then normalizes the children, and only then decomposes a moment
node (a variance into expectations, an expectation of a product into a product of
expectations). Trying the highest-level fact first matters: a step that cites
``\\E[G_{ik}] = 2 p_k`` must be able to use it on ``\\E[\\beta_k G_{ik}]`` before ``G_{ik}`` is
unfolded into its two alleles, a form the cited fact no longer matches.

For the same reason **definitions are lazy inside moment operators**: outside a moment they are
applied at once, but inside ``E``/``Var``/``Cov`` a defined symbol is unfolded only when no
cited fact matches the moment as it stands. Every other rule applies wherever it matches.

Built-in mathematics (not document premises, never cited): linearity of ``E`` (over sums,
sums over an index, and constant factors), ``Var(cX + d) = c^2 Var(X)``, bilinearity of
``Cov``, ``Var(X) = E[X^2] - E[X]^2`` and ``Cov(X, Y) = E[XY] - E[X]E[Y]``. A quantity is a
constant for a moment when no leaf of it is random in that moment's context (see
:meth:`.Vocabulary.random_atoms`).
"""

from __future__ import annotations

import itertools
import random
from collections import Counter
from typing import Iterable, Mapping

import sympy as sp
from sympy.core.function import AppliedUndef

from .operators import MOMENTS, Cov, E, Var
from .premises import Premise, Rule, head_of
from .vocabulary import Vocabulary

__all__ = ["Normalizer", "RewriteLimit", "simplify_residual", "unresolved_moments",
           "numeric_probe"]


class RewriteLimit(RuntimeError):
    """The rewriting did not terminate within the step budget (a premise cycle, most likely)."""


class Normalizer:
    """Rewrites expressions with the premises of one step.

    Parameters
    ----------
    vocab : Vocabulary
    premises : iterable of Premise
        Everything usable in this step: the cited premises and the always-available definitions.
    max_steps, max_depth : int
        Budgets of node visits and of nested rewrites before :class:`RewriteLimit` is raised
        (the depth bound keeps a rule cycle from reaching Python's recursion limit).

    Attributes
    ----------
    used : Counter
        Premise id -> number of times one of its rules, domains or independences fired.
    """

    def __init__(self, vocab: Vocabulary, premises: Iterable[Premise], max_steps: int = 20_000,
                 max_depth: int = 150):
        self.vocab = vocab
        self.rules: dict[tuple, list[tuple[Rule, str, bool]]] = {}
        self.domains: dict[str, tuple] = {}
        self.independences: list[tuple] = []
        for p in premises:
            for r in p.rules:
                self.rules.setdefault(r.head, []).append((r, p.id, p.implicit))
            for d in p.domains:
                if d.finite:
                    self.domains.setdefault(d.family, (d, p.id))
            for ind in p.independences:
                self.independences.append((ind, p.id))
        self.used: Counter = Counter()
        self.max_steps = max_steps
        self.max_depth = max_depth
        self._steps = 0
        self._depth = 0
        self._cache: dict[tuple, sp.Basic] = {}

    # -- the rewriting loop ---------------------------------------------------------------------

    def nf(self, expr: sp.Basic, moment: bool = False) -> sp.Basic:
        """The normal form of ``expr``; ``moment`` is true inside a moment operator."""
        key = (expr, moment)
        hit = self._cache.get(key)
        if hit is not None:
            return hit
        self._steps += 1
        self._depth += 1
        try:
            if self._steps > self.max_steps or self._depth > self.max_depth:
                raise RewriteLimit(f"rewriting exceeded {self.max_steps} steps or nesting "
                                   f"{self.max_depth} (a cycle among the premises' rules?)")
            out = self._nf(expr, moment)
        finally:
            self._depth -= 1
        self._cache[key] = out
        return out

    def _nf(self, e: sp.Basic, moment: bool) -> sp.Basic:
        if e.is_Number:
            return e
        r = self._root(e, moment)
        if r is not None:
            return self.nf(r, moment)
        if not e.args or isinstance(e, (sp.Indexed, sp.Symbol)):
            return e
        if isinstance(e, sp.Sum):
            body = self.nf(e.function, moment)
            new = e if body == e.function else sp.Sum(body, *e.limits)
        elif isinstance(e, MOMENTS):
            new = e.func(*[self.nf(a, True) for a in e.operands], e.over)
        else:
            new = e.func(*[self.nf(a, moment) for a in e.args])
        if new != e:
            return self.nf(new, moment)
        if isinstance(e, MOMENTS):
            r = self._decompose(e)
            if r is not None:
                return self.nf(r, moment)
        return e

    def _root(self, e: sp.Basic, moment: bool) -> sp.Basic | None:
        """One rewrite at the node itself: a premise rule, a domain reduction, or the
        structure of a moment operator. None if nothing applies."""
        for rule, pid, is_def in self.rules.get(head_of(e), ()):
            if moment and is_def:
                continue
            r = rule.apply(e)
            if r is not None and r != e:
                self.used[pid] += 1
                return r
        if e.is_Pow and e.exp.is_Integer and e.exp > 1:
            fam = self.vocab.family_of(e.base)
            if fam is not None and fam.name in self.domains:
                domain, pid = self.domains[fam.name]
                r = domain.reduce_power(e.base, int(e.exp))
                if r is not None:
                    self.used[pid] += 1
                    return r
        if isinstance(e, sp.Piecewise):
            return self._piecewise_polynomial(e)
        if isinstance(e, E):
            return self._expectation_structure(e)
        if isinstance(e, Var):
            return self._variance_structure(e)
        if isinstance(e, Cov):
            return self._covariance_structure(e)
        return None

    def _piecewise_polynomial(self, e: sp.Piecewise) -> sp.Basic | None:
        """A piecewise function whose conditions involve only variables with finite domains
        (``\\IBS``: 1 if ``a = b``, else 0, with ``a, b \\in \\{0, 1\\}``) as the polynomial
        that interpolates it over those domains (``1 - a - b + 2ab``): the sum over the
        variables' joint values of the piece's value times the Lagrange basis polynomial of
        those values. None when a condition's variable has no finite domain among the premises.
        """
        variables: set[sp.Basic] = set()

        def leaves(x: sp.Basic) -> None:
            if isinstance(x, (sp.Indexed, sp.Symbol, AppliedUndef)) and \
                    self.vocab.family_of(x) is not None:
                variables.add(x)
                return
            for arg in x.args:
                leaves(arg)

        for _, cond in e.args:
            leaves(cond)
        domains = []
        for v in sorted(variables, key=sp.default_sort_key):
            fam = self.vocab.family_of(v)
            if fam is None or fam.name not in self.domains:
                return None
            domains.append((v, self.domains[fam.name]))
        if not domains:
            return None
        out = sp.S.Zero
        for point in itertools.product(*[d.values for _, (d, _) in domains]):
            values = dict(zip([v for v, _ in domains], point))
            piece = e.xreplace(values)
            if isinstance(piece, sp.Piecewise):
                return None         # a condition that the values do not decide
            basis = sp.S.One
            for (v, (d, _)), x in zip(domains, point):
                for y in d.values:
                    if y != x:
                        basis *= (v - y) / (x - y)
            out += piece * basis
        for pid in {pid for _, (_, pid) in domains}:
            self.used[pid] += 1
        return sp.expand(out)

    # -- built-in structure of the moment operators --------------------------------------------

    def _split_constant(self, a: sp.Basic, over: sp.Basic, as_add: bool):
        return a.as_independent(*self.vocab.random_atoms(a, over), as_Add=as_add)

    def _expectation_structure(self, e: E) -> sp.Basic | None:
        a, over = e.args
        if not self.vocab.is_random(a, over):
            return a
        if a.is_Add:
            return sp.Add(*[E(t, over) for t in a.args])
        if isinstance(a, sp.Sum):
            return sp.Sum(E(a.function, over), *a.limits)
        if a.is_Mul:
            const, rest = self._split_constant(a, over, False)
            if const != 1:
                return const * E(rest, over)
        expanded = sp.expand(a)
        if expanded != a:
            return E(expanded, over)
        return None

    def _variance_structure(self, e: Var) -> sp.Basic | None:
        a, over = e.args
        if not self.vocab.is_random(a, over):
            return sp.S.Zero
        if a.is_Add:
            const, rest = self._split_constant(a, over, True)
            if const != 0:
                return Var(rest, over)
        if a.is_Mul:
            const, rest = self._split_constant(a, over, False)
            if const != 1:
                return const ** 2 * Var(rest, over)
        return None

    def _covariance_structure(self, e: Cov) -> sp.Basic | None:
        a, b, over = e.args
        if not (self.vocab.is_random(a, over) and self.vocab.is_random(b, over)):
            return sp.S.Zero
        if a == b:
            return Var(a, over)
        for n, x in enumerate((a, b)):
            other = b if n == 0 else a
            pair = (lambda y: Cov(y, other, over)) if n == 0 else (lambda y: Cov(other, y, over))
            if x.is_Add:
                const, rest = self._split_constant(x, over, True)
                if const != 0:
                    return pair(rest)
                return sp.Add(*[pair(t) for t in x.args])
            if x.is_Mul:
                const, rest = self._split_constant(x, over, False)
                if const != 1:
                    return const * pair(rest)
        return None

    # -- decomposition, after the operands are normal -------------------------------------------

    def _decompose(self, e: sp.Basic) -> sp.Basic | None:
        over = e.over
        ops = e.operands
        unfolded = [self._unfold(a) for a in ops]
        if any(u is not None for u in unfolded):
            return e.func(*[u if u is not None else a for u, a in zip(unfolded, ops)], over)
        if isinstance(e, Var):
            (a,) = ops
            return E(a ** 2, over) - E(a, over) ** 2
        if isinstance(e, Cov):
            a, b = ops
            return E(a * b, over) - E(a, over) * E(b, over)
        return self._factorize(ops[0], over)

    def _unfold(self, expr: sp.Basic) -> sp.Basic | None:
        """One level of definitions applied to the leaves of ``expr`` (not inside nested
        moments); None if no leaf is defined."""
        mapping: dict[sp.Basic, sp.Basic] = {}

        def walk(x: sp.Basic) -> None:
            if isinstance(x, MOMENTS) or x in mapping:
                return
            if isinstance(x, (sp.Indexed, sp.Symbol, AppliedUndef)):
                for rule, pid, is_def in self.rules.get(head_of(x), ()):
                    if not is_def:
                        continue
                    r = rule.apply(x)
                    if r is not None and r != x:
                        mapping[x] = r
                        self.used[pid] += 1
                        return
                if not isinstance(x, AppliedUndef):
                    return
            for a in x.args:
                walk(a)

        walk(expr)
        return expr.xreplace(mapping) if mapping else None

    def _factorize(self, a: sp.Basic, over: sp.Basic) -> sp.Basic | None:
        """``E[prod]`` as a product of expectations over mutually independent groups."""
        if not a.is_Mul:
            return None
        factors = a.args
        fams = [{self._family_name(x) for x in self.vocab.random_atoms(f, over)} for f in factors]
        for ind, pid in self.independences:
            if ind.over != str(over):
                continue
            buckets: dict[int, list] = {}
            ok = True
            for f, names in zip(factors, fams):
                groups = {ind.group_of(n) for n in names}
                if None in groups or len(groups) != 1:
                    ok = False
                    break
                buckets.setdefault(groups.pop(), []).append(f)
            if ok and len(buckets) >= 2:
                self.used[pid] += 1
                return sp.Mul(*[E(sp.Mul(*fs), over) for fs in buckets.values()])
        return None

    def _family_name(self, atom: sp.Basic) -> str:
        fam = self.vocab.family_of(atom)
        return fam.name if fam is not None else str(atom)


# -- residuals -------------------------------------------------------------------------------

_KAPPA = sp.Dummy("kappa")


def _simplest(e: sp.Basic) -> sp.Basic:
    """``e`` simplified, trying the cheap routes first; exact zero when they reach it."""
    if e == 0:
        return sp.S.Zero
    tries = [sp.expand(e)]
    if tries[-1] == 0:
        return sp.S.Zero
    tries.append(sp.cancel(sp.together(tries[0])))
    if tries[-1] == 0:
        return sp.S.Zero
    tries.append(sp.simplify(e))
    if tries[-1] == 0:
        return sp.S.Zero
    return min(tries, key=sp.count_ops)


def simplify_residual(expr: sp.Basic) -> sp.Basic:
    """Simplify a residual, comparing sums over the same index range term by term.

    Top-level single sums with the same limits are merged into one sum whose summand is the
    combined (and simplified) summands; constant factors move inside. Term-by-term equality
    is sufficient for the sums to be equal, which is what an identity over variants needs.
    A summand's terms that do not vary with the index count once per term of the range.
    """
    groups: dict[tuple, list] = {}
    rest = []
    for term in sp.Add.make_args(sp.expand(expr)):
        sums = [f for f in sp.Mul.make_args(term) if isinstance(f, sp.Sum)]
        if len(sums) != 1 or len(sums[0].limits) != 1:
            rest.append(term)
            continue
        s = sums[0]
        coeff = term / s
        dummy, lo, hi = s.limits[0]
        groups.setdefault((lo, hi), []).append(s.function.xreplace({dummy: _KAPPA}) * coeff)
    out = _simplest(sp.Add(*rest))
    for (lo, hi), bodies in groups.items():
        body = _simplest(sp.Add(*bodies))
        # terms that do not vary with the index count once per term of the range
        const, body = sp.expand(body).as_independent(_KAPPA, as_Add=True)
        if const != 0:
            out = _simplest(out + const * (hi - lo + 1))
        if body != 0:
            out += sp.Sum(_simplest(body), (_KAPPA, lo, hi))
    if out.has(_KAPPA):
        taken = {s.name for s in out.free_symbols}
        name = next(n for n in ("k", "l", "k'", "l'", "kappa") if n not in taken)
        out = out.xreplace({_KAPPA: sp.Symbol(name)})
    return out


def unresolved_moments(expr: sp.Basic) -> list[sp.Basic]:
    """The moment nodes left in a residual: moments no premise determined."""
    return sorted(expr.atoms(*MOMENTS), key=sp.default_sort_key)


_SAMPLERS = {
    "unit": lambda r: r.uniform(0.05, 0.95),
    "positive": lambda r: r.uniform(0.1, 3.0),
    "real": lambda r: r.uniform(-2.0, 2.0),
    "binary": lambda r: r.choice((0, 1)),
    "sign": lambda r: r.choice((-1, 1)),
}


def numeric_probe(expr: sp.Basic, vocab: Vocabulary, domains: Mapping | None = None,
                  trials: int = 6, seed: int = 20261207) -> list[tuple[dict, float]] | None:
    """Evaluate a residual at random synthetic points.

    A leaf's value is drawn from its family's document domain (``domains``: family name ->
    :class:`.Domain`) when one is known, else from the family's ``sample`` hint. Returns
    ``[(point, value), ...]`` or None when the residual cannot be evaluated (it holds a sum, a
    moment, an unknown function or an undeclared leaf).
    """
    if expr.has(sp.Sum) or expr.atoms(*MOMENTS) or expr.atoms(AppliedUndef):
        return None
    domains = domains or {}
    leaves = set(expr.atoms(sp.Indexed)) | {s for s in expr.atoms(sp.Symbol)
                                            if vocab.family_of(s) is not None}
    draw = {}
    for x in leaves:
        fam = vocab.family_of(x)
        if fam is None:
            return None
        dom = domains.get(fam.name)
        if dom is not None and dom.kind != "unknown":
            draw[x] = dom.sample
        else:
            draw[x] = _SAMPLERS[fam.sample]
    rng = random.Random(seed)
    out = []
    for _ in range(trials):
        point = {x: f(rng) for x, f in draw.items()}
        try:
            value = complex(sp.sympify(expr.xreplace({x: sp.sympify(v)
                                                      for x, v in point.items()})).evalf())
        except TypeError:       # a leaf that is not a family (a bare index letter) is left
            return None
        if abs(value.imag) > 1e-12:
            continue
        out.append(({str(k): v for k, v in point.items()}, value.real))
    return out
