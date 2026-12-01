"""From a claim to quantity requests (integration design, section 5.8).

A claim is two expression trees (`checks.core.expr`) and a ``for``. This module turns them into
the quantity requests the engine sends, by one rule: which index letters each side still depends on
once its moment operators and sums are applied. It is pure (no simulation, no records): the engine
(`checks.engine`) calls :func:`lower` while it builds a check and turns the result into measured
leaves, and judges by the form.

Letters
-------
``for`` types every letter: ``individuals`` (one sampled individual), a pair ``'(a, b)': R`` (the two
members of the pairs of relation or relation set ``R``; ``a`` is the role ``i``, ``b`` the role
``j``), ``sites``, ``origins``, ``generations``, and a relation set for a single letter. A claim's
``individuals`` map declares relatives of a unit (``{m: 'm(i)'}``), and accessors in the equation
(``m(i)``, ``p(i)``, ``u(i)`` with ``u`` an origin) name relatives too: they become role paths
(``[mother]``, ``[mother(i)]``, ``[u]``). A letter that is none of these is refused. Origin letters of
``for`` are the quantity API's ``u`` and ``v`` (in the order ``for`` gives them), so a binding
template ``x_{u}`` becomes ``x_u`` and the quantity engine enumerates it under the index levels
``origin`` (one letter) or ``origin_u`` / ``origin_v``; the literals ``m`` and ``p`` give ``x_m``
and ``x_p``.

Reduction
---------
- A moment operator (``mean`` ``var`` ``cov`` ``corr`` ``sd``) reduces over the sampled units in
  it: the pairs of the claim's relation (``pairs=R``) when a pair letter occurs, else the
  individuals; a site letter left inside stays a label (``by=site``). An operator whose argument
  involves no individual reduces over the sites (``over=sites``), and the sites are then the
  claim's units.
- A sum over origins is written out over ``m`` and ``p``. A factor of a sum's body that does not
  involve its index moves outside the sum; a double sum over sites whose body separates becomes
  the product of two single sums; one that does not separate is refused (bind the term to a
  quantity). A single site sum of an individual-and-site body is ``sum_sites(...)`` (``1/M`` times
  it, with ``M`` the size of the sites, is ``mean_sites(...)``), and of a site-level body in a
  population claim is ``sum(...; over=sites)``.

Forms (`Lowered.form`)
----------------------
``population``
    neither side depends on a sampled unit after reduction. Every operator becomes a statistic
    request; a site-level expression outside any operator becomes ``each(...; over=sites)``; a
    site sum of site-level symbols ``sum(...; over=sites)``. The sides are rewritten with
    placeholders (``__q1``, ...) for these requests and judged as before (section 4.3).
``identity``
    both sides depend on a sampled unit and there is no moment operator: ``max(abs(lhs - rhs))``
    and ``rms(rhs)`` over the units (and ``rms(lhs - rhs)`` for ``≈``), per label.
``conditional``
    the left side is ``E[a | b]`` (or ``Var[a | b]`` of a centered ``a``, read as ``E[a^2 | b]``):
    ``slope(a ~ U + also...)`` and ``sd`` of each regressor, over the index set, with ``U`` the
    product of the right side's factors that vary over the units (or the entry's own
    ``regressor``) and the scale ``C`` the product of the others. A relation set is pooled
    (``pool=true``) unless the claim says ``pool: false``. A regressor made only of pair variables
    that need only the pedigree (`pedigree_only`, from the variable registry), which are constant
    within one relation, is refused for a single relation. Units at sites are fitted per site
    (``by=site``, combined by the engine) when ``U`` varies within a site, and once over units and
    sites (``over=units_and_sites``) when it does not.

A unit-level side against a plain number (numbers and spec scalars) is an identity over units.
Spec values inlined into unit-level expressions are listed in ``Lowered.spec_paths``. In the plain
text route a site symbol that leaves its site slot unnamed is at the enclosing site sum's index, or,
beside other named indices, at the claim's site letter (`fill_site_slots`). `lowered_route` says
which claims this module lowers, and `lower_claim` lowers a claim of a plan for the compile step.

``replicate_level`` (``traits`` or ``founders``): the claim's outermost operators are moments over
the draws of that level. One whose argument is a population quantity is an *ensemble leaf* (its
argument is requested in every draw and the judge takes the mean or variance over the draws); one
whose argument is unit level makes the claim a conditional claim judged within each draw (the
side with the operator gives the response; a covariance or variance of centered arguments is the
mean of their product or square; factors beside the operator move to the other side).

Every refusal is a `Refusal` with the verdict the engine reports (``error`` for a claim that cannot
be lowered, ``not_applicable`` for a symbol with no psgs binding, ``not_run`` for a symbol that waits
on a quantity) and a message naming what to change.
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass, field
from typing import Any, Callable, Mapping, Sequence

from .core import expr as ex
from .core.plan import EQUILIBRIUM

__all__ = ["Refusal", "Request", "Lowered", "Context", "lower", "MOMENTS", "pedigree_only",
           "lowered_route", "lower_claim"]

#: The moment operators of the LaTeX route (the expectation is ``mean``).
MOMENTS = ("mean", "var", "cov", "corr", "sd")


def pedigree_only(name: str) -> bool:
    """Whether a quantity variable is a pair variable that needs only the pedigree (from the
    variable registry, not a list of names): its value is the same for every pair of one relation
    in an outbred pedigree, so a conditional claim whose regressor is built only from such
    variables needs a relation set (design 5.8)."""
    from ..quantities.origins import lookup

    v = lookup(str(name).split(".")[-1])
    return v is not None and v.unit == "pair" and set(v.needs) <= {"pedigree"}
_PAIR_KEY = re.compile(r"^\(\s*([A-Za-z][A-Za-z0-9]*'*)\s*,\s*([A-Za-z][A-Za-z0-9]*'*)\s*\)$")
_ACCESSOR = re.compile(r"^([A-Za-z][A-Za-z0-9]*'*)\s*\(\s*(.+)\s*\)$")
_LETTER = re.compile(r"^[A-Za-z][A-Za-z0-9]*'*$")
_OFFSET = re.compile(r"^([A-Za-z][A-Za-z0-9]*'*)\s*([+-])\s*(\d+)$")
_TOKEN = re.compile(r"[A-Za-z][A-Za-z0-9]*'*(?!\s*\()")
_TEMPLATE = re.compile(r"\{([A-Za-z][A-Za-z0-9]*'*)\}")
_FOR_TYPES = {"generations": "generation", "generation": "generation", "sites": "site",
              "site": "site", "individuals": "individual", "origins": "origin", "origin": "origin"}
_SITE_LEVEL = "site"
#: options of a claim that say which units its requests range over (the quantity API's index options)
_CLAIM_INDEX_OPTIONS = ("where", "members", "base_generation", "symmetrize", "n_pairs", "depth", "seed_key")
_ORIGIN_ROLES = ("u", "v")


class Refusal(Exception):
    """A claim that cannot be lowered: ``verdict`` (error | not_applicable | not_run) and why."""

    def __init__(self, verdict: str, reason: str) -> None:
        super().__init__(reason)
        self.verdict = verdict
        self.reason = reason


def _err(msg: str) -> Refusal:
    return Refusal("error", msg)


@dataclass
class Request:
    """One quantity request of a lowered claim, before the engine gives it an id.

    ``request`` is the quantity dict (`quantities.parse` form, not yet canonical); ``on`` where it is
    measured (document time; ``generation: each`` for a generation letter); ``dims`` maps the
    record's index levels to the claim's letters (``site`` to ``k``, ``origin_u`` to ``u``);
    ``shift`` is ``{letter: offset}`` when the record's generation labels are the letter plus an
    offset (``x_perp[t=t+1]`` is measured at ``t + 1``)."""

    request: dict
    on: dict = field(default_factory=dict)
    dims: dict = field(default_factory=dict)
    shift: dict = field(default_factory=dict)


@dataclass
class Lowered:
    """What a claim lowers to (see the module notes). ``population``: ``lhs`` and ``rhs`` with
    placeholder symbols whose requests are ``leaves``; ``identity``: ``identity`` holds the
    requests ``diff`` (max of the absolute difference), ``scale`` (rms of the right side) and,
    for ``≈``, ``approx`` (rms of the difference); ``conditional``: ``slope``, ``sds``,
    ``regressors`` (texts) and ``scale`` (a tree of population leaves). ``level`` is the replicate
    level; ``ensemble`` maps placeholder keys of population-level ensemble leaves to
    ``(stat, argument tree)``. ``spec_paths`` are the spec paths whose values were inlined into
    unit-level expressions (the requests change with them, design 5.8). A conditional claim fitted
    per site has ``site_combine``, the site letter whose per-site coefficients the engine combines
    within each replicate; one fitted over units and sites at once has ``pooled_sites``. A per-site
    fit whose regressor reads both people and sites also has ``site_means`` (the per-site means of
    the response, then of the regressor) so the engine can fall back on the across-site fit where
    the regressor has no spread within the sites (design 5.8)."""

    form: str
    lhs: Any = None
    rhs: Any = None
    leaves: dict = field(default_factory=dict)
    identity: dict = field(default_factory=dict)
    slope: Request | None = None
    sds: list = field(default_factory=list)
    regressors: list = field(default_factory=list)
    scale: Any = None
    pooled: bool = False
    level: str = "population"
    ensemble: dict = field(default_factory=dict)
    relations: tuple = ()
    notes: list = field(default_factory=list)
    spec_paths: tuple = ()
    site_combine: str | None = None
    pooled_sites: bool = False
    site_means: list = field(default_factory=list)
    extra: dict = field(default_factory=dict)


# ------------------------------------------------------------------------------------------
# The claim's letters
# ------------------------------------------------------------------------------------------

class Context:
    """The letters of one claim and how its symbols read as quantity variables.

    ``symbols`` maps symbol ids to `plan.Symbol`; ``relation_sets`` names the sets; ``spec_value``
    returns the value of a spec path in the scenario's complete spec (for a spec-bound scalar
    inside a unit-level expression), or raises ``KeyError``."""

    def __init__(self, for_: Mapping[str, Any], options: Mapping[str, Any], symbols: Mapping[str, Any],
                 relation_sets: Mapping[str, Sequence[str]],
                 spec_value: Callable[[str], Any] | None = None) -> None:
        self.symbols = symbols
        self.options = dict(options or {})
        self.relation_sets = relation_sets
        self.spec_value = spec_value
        self.spec_paths: set[str] = set()              # spec values inlined (design 5.8)
        self.types: dict[str, str] = {}
        self.pair: tuple[str, str] | None = None
        self.relation: str | None = None
        self.individual: str | None = None
        self.origins: list[str] = []
        self.relation_letter: str | None = None
        for key, value in (for_ or {}).items():
            m = _PAIR_KEY.match(str(key))
            if m:
                if self.pair is not None:
                    raise _err("a claim has at most one pair of units in `for`")
                self.pair = (m.group(1), m.group(2))
                self.relation = str(value).strip()
                self.types[m.group(1)] = self.types[m.group(2)] = "individual"
                continue
            v = str(value).strip()
            if v in _FOR_TYPES:
                t = _FOR_TYPES[v]
            elif v in relation_sets or v == "relations":
                t = "relation"
                self.relation_letter = key
            else:
                raise _err(f"`for: {{{key}: {v}}}`: {v!r} is not generations, sites, individuals, "
                           "origins or a relation set")
            self.types[key] = t
            if t == "individual":
                if self.individual is not None:
                    raise _err("a claim has at most one letter over individuals")
                self.individual = key
            elif t == "origin":
                self.origins.append(key)
        if self.pair is not None and self.individual is not None:
            raise _err("a claim's units are individuals or the pairs of a relation, not both")
        if len(self.origins) > 2:
            raise _err("at most two origin letters (the quantity API's u and v)")
        self.relatives = {str(k): str(v) for k, v in (self.options.get("individuals") or {}).items()}
        self.sites_option = self.options.get("sites")
        self.generation_letters = [k for k, t in self.types.items() if t == "generation"]

    # -- letters ---------------------------------------------------------------------------

    @property
    def unit_letters(self) -> tuple[str, ...]:
        if self.pair is not None:
            return self.pair
        return (self.individual,) if self.individual else ()

    def type_of(self, letter: str) -> str | None:
        if letter in self.types:
            return self.types[letter]
        if letter in self.relatives:
            return "individual"
        return None

    def origin_role(self, letter: str) -> str:
        """The quantity API's letter (``u`` or ``v``) for an origin letter of ``for``."""
        return _ORIGIN_ROLES[self.origins.index(letter)]

    def path(self, value: str, seen: tuple[str, ...] = ()) -> tuple[str, tuple[str, ...]]:
        """``(unit letter, steps)`` of an individual index value: a unit letter, a declared
        relative, or an accessor ``m(.)``, ``p(.)``, ``u(.)``."""
        value = value.strip()
        if value in self.unit_letters:
            return value, ()
        if value in self.relatives:
            if value in seen:
                raise _err(f"the relatives {', '.join(seen)} refer to each other")
            return self.path(self.relatives[value], (*seen, value))
        m = _ACCESSOR.match(value)
        if m:
            f, inner = m.group(1), m.group(2)
            base, steps = self.path(inner, seen)
            if f == "m":
                step = "mother"
            elif f == "p":
                step = "father"
            elif f in self.origins:
                step = self.origin_role(f)
            else:
                raise _err(f"{value}: {f}(.) is not an accessor (m, p or an origin letter of `for`)")
            return base, (*steps, step)
        raise _err(f"the individual letter {value!r} is not bound: it is a unit letter of `for`, a "
                   "relative declared in `individuals`, or an accessor such as m(i)")

    def role_text(self, base: str, steps: tuple[str, ...]) -> str | None:
        """The role path of a reference in a statistic over the claim's units."""
        for k, s in enumerate(steps):
            if s in _ORIGIN_ROLES and (k > 0 or self.pair is not None):
                raise _err("an origin accessor u(.) is read only on an individual's own parents "
                           "(the role [u]); it cannot follow another accessor or a pair member")
        if self.pair is not None:
            return ".".join(("i" if base == self.pair[0] else "j", *steps))
        return ".".join(steps) if steps else None


def _tokens(value: str) -> list[str]:
    return _TOKEN.findall(str(value))


def free_letters(node: ex.Node) -> set[str]:
    """The index letters a tree depends on (sum indices excluded inside their sums)."""
    if isinstance(node, ex.Sym):
        out: set[str] = set()
        for _, v in node.indices:
            out.update(_tokens(v))
        return out
    if isinstance(node, ex.Sum):
        inner = free_letters(node.body) - {node.index}
        if node.excluding:
            inner.add(node.excluding)
        return inner
    if isinstance(node, (ex.Stat, ex.Call)):
        out = set()
        for a in (*node.args, *getattr(node, "given", ())):
            out |= free_letters(a)
        return out
    out = set()
    for c in ex.children(node):
        out |= free_letters(c)
    return out


# ------------------------------------------------------------------------------------------
# Symbols
# ------------------------------------------------------------------------------------------

class _Symbols:
    """How the claim's symbols read: population quantities, site parameters or unit variables."""

    def __init__(self, ctx: Context) -> None:
        self.ctx = ctx

    def entry(self, node: ex.Sym):
        return self.ctx.symbols.get(node.name)

    def check_usable(self, node: ex.Sym) -> None:
        sym = self.entry(node)
        if sym is None:
            return
        if sym.status == "todo":
            raise Refusal("not_run", f"waiting for symbol {sym.id}: {sym.reason or 'no reason given'}")
        if sym.bindings.get("psgs") is None and sym.bindings.get("spec") is None:
            raise Refusal("not_applicable", f"symbol {sym.id!r} has no psgs binding")

    def binding(self, node: ex.Sym) -> str | None:
        sym = self.entry(node)
        if sym is None:
            return node.name
        b = sym.bindings.get("psgs")
        return None if b is None else str(b).strip()

    def variable_name(self, node: ex.Sym) -> str | None:
        """The quantity variable a symbol reads (templates filled), or None when it is a quantity
        (a statistic, a function, an expression, a spec parameter)."""
        self.check_usable(node)
        b = self.binding(node)
        if b is None or "(" in b or not re.match(r"^[A-Za-z_{}][A-Za-z0-9_{}.]*$", b):
            return None
        sym = self.entry(node)
        imap = node.index_map

        def fill(m: re.Match) -> str:
            letter = m.group(1)
            value = imap.get(letter)
            if value is None:
                raise _err(f"{node.name}: the binding {b!r} names {{{letter}}}, which the symbol "
                           "is not indexed by here")
            if value in ("m", "p"):
                return value
            if value in self.ctx.origins:
                return self.ctx.origin_role(value)
            raise _err(f"{node.name}: the origin {value!r} is neither m, p nor an origin letter of "
                       "`for` (a sum over origins is written out before this)")

        name = _TEMPLATE.sub(fill, b)
        if sym is None and "{" in name:
            raise _err(f"{name}: not a variable")
        if sym is not None:
            name = self._fill_letters(node, name)
        return name

    def _fill_letters(self, node: ex.Sym, name: str) -> str:
        """A binding that is itself a quantity-API template (``Theta_uv``, ``x_u``): its letters are
        the symbol's origin slots in order, so a literal origin selects the instance (``Theta_mp``)
        and an origin letter of ``for`` keeps the quantity API's letter for it."""
        from ..quantities.origins import name_letters

        letters = name_letters(name)
        slots = [v for k, v in node.indices if self.slot_type(node, k) == "origin"]
        if not letters or not slots:
            return name
        if len(slots) != len(letters):
            raise _err(f"{node.name}: the binding {name!r} has {len(letters)} origin letter(s) but the "
                       f"symbol {len(slots)} origin slot(s)")
        assign = {}
        for letter, value in zip(letters, slots):
            if value in ("m", "p"):
                assign[letter] = value
            elif value in self.ctx.origins:
                assign[letter] = self.ctx.origin_role(value)
            else:
                raise _err(f"{node.name}: the origin {value!r} is neither m, p nor an origin letter "
                           "of `for`")
        tokens = []
        for tok in name.split("_"):
            if tok in ("u", "v", "uv"):
                tok = "".join(assign.get(c, c) for c in tok)
            tokens.append(tok)
        return "_".join(tokens)

    def variable(self, name: str):
        from ..quantities import FUNCTIONS
        from ..quantities.origins import lookup

        if name in FUNCTIONS:
            return None
        return lookup(name.split(".")[-1])

    def kind(self, node: ex.Sym) -> str:
        """``population`` (a quantity: its value is one number per replicate, or per label of its
        own), ``site`` (a site parameter or cohort value per site), ``unit`` (a variable of
        individuals, pairs or individuals and sites), ``spec`` (a spec scalar)."""
        self.check_usable(node)
        sym = self.entry(node)
        if sym is not None and sym.bindings.get("psgs") is None:
            return "spec"
        name = self.variable_name(node)
        if name is None:
            return "population"
        from ..quantities import FUNCTIONS

        if name in FUNCTIONS:
            return "population"
        v = self.variable(name)
        if v is None:
            if sym is None:
                raise Refusal("not_applicable", f"symbol {node.name!r} is not in the symbol table")
            raise _err(f"symbol {node.name!r}: psgs has no variable {name!r}")
        if v.unit == "site":
            return "site"
        return "unit"

    def slot_type(self, node: ex.Sym, letter: str) -> str | None:
        sym = self.entry(node)
        if sym is None:
            return None
        return (sym.indices or {}).get(letter)

    def individual_slots(self, node: ex.Sym) -> list[str]:
        return [v for k, v in node.indices if self.slot_type(node, k) == "individual"]

    def site_values(self, node: ex.Sym) -> list[str]:
        return [v for k, v in node.indices if self.slot_type(node, k) == "site"]

    def generation_values(self, node: ex.Sym) -> list[str]:
        return [v for k, v in node.indices if self.slot_type(node, k) == "generation"]


# ------------------------------------------------------------------------------------------
# Tree helpers: origins written out, factors, separable sums
# ------------------------------------------------------------------------------------------

def _substitute(node: ex.Node, letter: str, value: str) -> ex.Node:
    """``node`` with the index letter ``letter`` replaced by ``value`` in every index value."""
    if isinstance(node, ex.Sym):
        idx = tuple((k, re.sub(rf"(?<![A-Za-z0-9']){re.escape(letter)}(?![A-Za-z0-9'(])", value, v))
                    for k, v in node.indices)
        return ex.Sym(node.name, idx, node.role, node.trait)
    if isinstance(node, ex.Sum):
        if node.index == letter:
            return node
        return ex.Sum(node.index, _substitute(node.body, letter, value), node.lower, node.upper,
                      node.excluding, node.over)
    if isinstance(node, ex.Op):
        return ex.Op(node.op, tuple(_substitute(a, letter, value) for a in node.args))
    if isinstance(node, ex.Stat):
        return ex.Stat(node.stat, tuple(_substitute(a, letter, value) for a in node.args), node.options,
                       tuple(_substitute(g, letter, value) for g in node.given))
    if isinstance(node, ex.Call):
        return ex.Call(node.name, tuple(_substitute(a, letter, value) for a in node.args), node.options)
    return node


def _map(node: ex.Node, fn: Callable[[ex.Node], ex.Node]) -> ex.Node:
    if isinstance(node, ex.Op):
        return ex.Op(node.op, tuple(fn(a) for a in node.args))
    if isinstance(node, ex.Sum):
        return ex.Sum(node.index, fn(node.body), node.lower, node.upper, node.excluding, node.over)
    if isinstance(node, ex.Stat):
        return ex.Stat(node.stat, tuple(fn(a) for a in node.args), node.options,
                       tuple(fn(g) for g in node.given))
    if isinstance(node, ex.Call):
        return ex.Call(node.name, tuple(fn(a) for a in node.args), node.options)
    return node


def write_out_origins(node: ex.Node) -> ex.Node:
    """Every sum over an origin index written out over ``m`` and ``p``."""
    node = _map(node, write_out_origins)
    if isinstance(node, ex.Sum) and node.over == "origin":
        if node.excluding is not None or node.lower is not None or node.upper is not None:
            raise _err(f"a sum over the origin {node.index} with bounds or an exclusion")
        return ex.add(*(_substitute(node.body, node.index, o) for o in ("m", "p")))
    return node


def factors(node: ex.Node) -> list[ex.Node]:
    """A product split into factors: ``mul`` flattened, a quotient's denominator as factors to the
    power -1, a negation as the factor -1."""
    if isinstance(node, ex.Op):
        if node.op == "mul":
            return [f for a in node.args for f in factors(a)]
        if node.op == "div":
            return factors(node.args[0]) + [_inverse(f) for f in factors(node.args[1])]
        if node.op == "neg":
            return [ex.Num(-1)] + factors(node.args[0])
    return [node]


def _inverse(f: ex.Node) -> ex.Node:
    if isinstance(f, ex.Num) and f.value != 0:
        v = 1 / f.value
        return ex.Num(int(v) if float(v).is_integer() else v)
    if isinstance(f, ex.Op) and f.op == "pow" and isinstance(f.args[1], ex.Num):
        e = -f.args[1].value
        return f.args[0] if e == 1 else ex.Op("pow", (f.args[0], ex.Num(e)))
    return ex.Op("pow", (f, ex.Num(-1)))


def product(fs: Sequence[ex.Node]) -> ex.Node:
    """The product of factors, numbers folded into one leading factor."""
    num = 1.0
    rest: list[ex.Node] = []
    for f in fs:
        if isinstance(f, ex.Num):
            num *= f.value
        else:
            rest.append(f)
    out: list[ex.Node] = []
    if num != 1.0 or not rest:
        out.append(ex.Num(int(num) if float(num).is_integer() else num))
    return ex.mul(*out, *rest) if len(out) + len(rest) > 1 else (out + rest)[0]


def separate_sums(node: ex.Node, symbols: "_Symbols | None" = None) -> ex.Node:
    """Site sums with the factors that do not involve their index moved out; a nested site sum
    whose body separates becomes a product of single sums; one that does not is refused."""
    if not (isinstance(node, ex.Sum) and node.over in ("site", None)):
        return _map(node, lambda n: separate_sums(n, symbols))
    indices = []
    cur: ex.Node = node
    while isinstance(cur, ex.Sum) and cur.over in ("site", None):
        if cur.lower is not None or cur.upper is not None:
            raise _err(f"a sum over the site index {cur.index} with bounds")
        if cur.excluding is not None:
            raise _err(f"the sum over {cur.index} excludes {cur.excluding} (a sum over pairs of "
                       "distinct sites); bind the whole term to a quantity (a reduced form, design "
                       "3.6) to check it")
        indices.append(cur.index)
        cur = cur.body
    cur = separate_sums(cur, symbols)        # the chain of nested sums is separated as one
    fs = factors(cur)
    out: list[ex.Node] = []
    groups: dict[str, list[ex.Node]] = {k: [] for k in indices}
    for f in fs:
        hit = [k for k in indices if k in free_letters(f)]
        if not hit:
            out.append(f)
        elif len(hit) == 1:
            groups[hit[0]].append(f)
        else:
            raise _err(f"a sum over the sites {', '.join(indices)} whose body does not separate "
                       f"({ex.to_text(f)} involves {' and '.join(hit)}) would cost the square of the "
                       "number of sites; bind the whole term to a quantity (a reduced form, design "
                       "3.6) to check it")
    sums = [ex.Sum(k, product(groups[k]) if groups[k] else ex.Num(1), over="site") for k in indices]
    plain = [f for f in out if not isinstance(f, ex.Sum)]
    inner = [f for f in out if isinstance(f, ex.Sum)]
    return product([*plain, *sums, *inner])


# ------------------------------------------------------------------------------------------
# Lowering
# ------------------------------------------------------------------------------------------

class _Lowerer:
    def __init__(self, ctx: Context, relation: str, check_on: Mapping[str, Any]) -> None:
        self.ctx = ctx
        self.syms = _Symbols(ctx)
        self.relation = relation
        self.on = dict(check_on or {})
        self.leaves: dict[str, Request] = {}
        self.ensemble: dict[str, tuple[str, ex.Node]] = {}
        self._n = 0
        self.sites_are_units = False
        self.size_symbols = {sid for sid, s in ctx.symbols.items()
                             if getattr(s, "size_of", None) == "site"}

    # -- classification --------------------------------------------------------------------

    def _individual_letters(self, node: ex.Node) -> set[str]:
        """The unit letters a tree's symbols reach through their individual slots."""
        out: set[str] = set()
        for n in ex.walk(node):
            if isinstance(n, ex.Sym):
                for v in self.syms.individual_slots(n):
                    out.add(self.ctx.path(v)[0])
        return out

    def _site_letters(self, node: ex.Node) -> set[str]:
        return {t for t in free_letters(node) if self.ctx.type_of(t) == "site"}

    def unit_dependent(self, node: ex.Node) -> bool:
        """Whether a side, outside its moment operators, depends on a sampled unit."""
        if isinstance(node, (ex.Stat, ex.Call)):
            return False
        if isinstance(node, ex.Sym):
            if self.syms.individual_slots(node) or node.role is not None:
                return True
            if self.syms.kind(node) == "unit" and self.ctx.unit_letters:
                return True                     # a variable of the claim's units with no slots (n_cpaths)
            return self.sites_are_units and bool(self._site_letters(node))
        if isinstance(node, ex.Sum):
            body = node.body
            if self.unit_dependent(body):
                return True
            return False
        return any(self.unit_dependent(c) for c in ex.children(node))

    def operators(self, node: ex.Node) -> list[ex.Stat]:
        """The outermost moment operators of a tree."""
        if isinstance(node, ex.Stat):
            return [node]
        out: list[ex.Stat] = []
        for c in ex.children(node):
            out += self.operators(c)
        return out

    # -- the leaves ------------------------------------------------------------------------

    def _placeholder(self, req: Request) -> ex.Sym:
        self._n += 1
        key = f"__q{self._n}"
        self.leaves[key] = req
        return ex.Sym(key)

    def measured_on(self, node: ex.Node) -> dict:
        """Where the symbols of ``node`` are measured (design 5.8), in order of precedence: the
        claim's ``on_symbol`` entry for a symbol, the symbol's own ``on``, the claim's ``on``. A
        request is measured in one place, so symbols that name different places are an error; a
        symbol with no place of its own takes the others' (a site parameter beside ``gamma``)."""
        by_symbol = self.ctx.options.get("on_symbol") or {}
        places: dict[str, dict] = {}
        for n in ex.walk(node):
            if not isinstance(n, ex.Sym):
                continue
            sym = self.syms.entry(n)
            if sym is None:
                continue
            own = by_symbol.get(sym.id) or getattr(sym, "on", None)
            if own:
                places[sym.id] = {**self.on, **own} if not by_symbol.get(sym.id) else dict(own)
        distinct = {json.dumps(p, sort_keys=True, default=str) for p in places.values()}
        if len(distinct) > 1:
            raise _err(f"{ex.to_text(node)}: its symbols are measured in different places "
                       f"({', '.join(sorted(distinct))}); one request is measured in one place")
        return dict(next(iter(places.values()))) if places else dict(self.on)

    def generation(self, node: ex.Node) -> tuple[dict, dict, dict]:
        """``(on, dims, shift)`` of a request from the generation slots of the symbols in it, else
        where its symbols are measured (`measured_on`: the claim's ``on_symbol``, the symbol's
        ``on``, the claim's ``on``), else every generation when ``for`` has one generation letter."""
        values = set()
        for n in ex.walk(node):
            if isinstance(n, ex.Sym):
                values.update(self.syms.generation_values(n))
        on = self.measured_on(node)
        dims: dict = {}
        shift: dict = {}
        if len(values) > 1:
            raise _err(f"{ex.to_text(node)} reads the generations {sorted(values)}; one request is "
                       "measured at one generation")
        if values and on.get("generation") == EQUILIBRIUM:
            raise _err(f"{ex.to_text(node)} reads the generation {sorted(values)[0]} of a symbol but "
                       "is measured over the equilibrium window (on: {generation: eq}); one request "
                       "is measured in one place")
        if values:
            v = values.pop()
            m = _OFFSET.match(v)
            if _LETTER.match(v) and self.ctx.type_of(v) == "generation":
                on["generation"] = "each"
                dims["generation"] = v
            elif m and self.ctx.type_of(m.group(1)) == "generation":
                on["generation"] = "each"
                dims["generation"] = m.group(1)
                shift[m.group(1)] = int(m.group(3)) * (1 if m.group(2) == "+" else -1)
            else:
                try:
                    on["generation"] = int(v)
                except ValueError:
                    raise _err(f"{ex.to_text(node)}: cannot read the generation {v!r}") from None
            return on, dims, shift
        g = on.get("generation")
        if g == EQUILIBRIUM:
            return on, dims, shift              # the window of the scenario, resolved by the engine
        if isinstance(g, str) and g != "each":
            m = _OFFSET.match(g)
            letter = m.group(1) if m else g
            if self.ctx.type_of(letter) == "generation":
                on["generation"] = "each"
                dims["generation"] = letter
                if m:
                    shift[letter] = int(m.group(3)) * (1 if m.group(2) == "+" else -1)
        elif g is None and len(self.ctx.generation_letters) == 1:
            on["generation"] = "each"
            dims["generation"] = self.ctx.generation_letters[0]
        return on, dims, shift

    def _origin_dims(self, texts: Sequence[str]) -> dict:
        from ..quantities.origins import request_letters

        letters = request_letters({"args": list(texts)})
        if not letters:
            return {}
        back = {self.ctx.origin_role(o): o for o in self.ctx.origins}
        if len(letters) == 1:
            return {"origin": back.get(letters[0], letters[0])}
        return {f"origin_{c}": back.get(c, c) for c in letters}

    def _sites(self, request: dict) -> None:
        if self.ctx.sites_option is not None:
            request["sites"] = self.ctx.sites_option

    # -- unit-level expressions -------------------------------------------------------------

    def unit(self, node: ex.Node, site: str | None, *, allow_sites: bool = True) -> ex.Node:
        """A unit-level tree in quantity terms: symbols as variables with role paths, site sums as
        ``sum_sites`` / ``mean_sites``. ``site`` is the site letter that is a label of the request
        (or a unit, over sites); other site letters must be bound by a sum."""
        if isinstance(node, ex.Num):
            return node
        if isinstance(node, ex.Sym):
            return self._unit_sym(node, site)
        if isinstance(node, ex.Sum):
            if node.over not in ("site", None):
                raise _err(f"a sum over {node.index} ({node.over}) inside a unit-level expression")
            if not allow_sites:
                raise _err("site sums cannot be nested")
            body = self.unit(node.body, node.index, allow_sites=False)
            return ex.Call("sum_sites", (body,))
        if isinstance(node, ex.Op):
            if node.op == "mul":
                fs = list(node.args)
                for k, f in enumerate(fs):           # (1/M) * sum_k ... is mean_sites(...)
                    if isinstance(f, ex.Sum) and allow_sites:
                        rest = fs[:k] + fs[k + 1:]
                        inv = [r for r in rest if self._is_inverse_size(r)]
                        if inv:
                            rest.remove(inv[0])
                            body = self.unit(f.body, f.index, allow_sites=False)
                            mean = ex.Call("mean_sites", (body,))
                            others = [self.unit(r, site, allow_sites=allow_sites) for r in rest]
                            return ex.mul(*others, mean) if others else mean
            if node.op == "div" and isinstance(node.args[0], ex.Sum) and self._is_size(node.args[1]) \
                    and allow_sites:
                body = self.unit(node.args[0].body, node.args[0].index, allow_sites=False)
                return ex.Call("mean_sites", (body,))
            return ex.Op(node.op, tuple(self.unit(a, site, allow_sites=allow_sites) for a in node.args))
        if isinstance(node, ex.Stat):
            raise _err(f"{ex.to_text(node)}: a moment operator inside a unit-level expression")
        raise _err(f"{ex.to_text(node)} cannot appear in a unit-level expression")

    def _is_size(self, node: ex.Node) -> bool:
        return isinstance(node, ex.Sym) and node.name in self.size_symbols and not node.indices

    def _is_inverse_size(self, node: ex.Node) -> bool:
        if isinstance(node, ex.Op) and node.op == "div" and isinstance(node.args[0], ex.Num) \
                and node.args[0].value == 1 and self._is_size(node.args[1]):
            return True
        return isinstance(node, ex.Op) and node.op == "pow" and self._is_size(node.args[0]) \
            and isinstance(node.args[1], ex.Num) and node.args[1].value == -1

    def _unit_sym(self, node: ex.Sym, site: str | None) -> ex.Node:
        sym = self.syms.entry(node)
        if sym is None and not node.indices:
            # a registered variable written as text (``x[mother]``): kept as written
            return node
        kind = self.syms.kind(node)
        if kind == "spec":
            if sym.size_of is not None:
                raise _err(f"{node.name} (the size of the {sym.size_of}s) inside a unit-level "
                           "expression; write it as 1/M times a sum over sites (mean_sites)")
            if self.ctx.spec_value is None:
                raise _err(f"{node.name} is a spec parameter inside a unit-level expression")
            self.ctx.spec_paths.add(str(sym.bindings["spec"]))
            try:
                value = float(self.ctx.spec_value(str(sym.bindings["spec"])))
            except (KeyError, TypeError, ValueError) as e:
                raise _err(f"{node.name}: the spec has no value at {sym.bindings['spec']!r} ({e})") from None
            return ex.Num(int(value) if value.is_integer() else value)
        if kind == "population":
            raise _err(f"{node.name} is a population quantity inside a unit-level expression; a "
                       "conditional claim takes it into the scale, an identity cannot hold it")
        for v in self.syms.site_values(node):
            if v not in (site,):
                raise _err(f"{ex.to_text(node)}: the site {v!r} is neither the request's site nor "
                           "bound by a sum (a statement about pairs of sites is not lowered)")
        name = self.syms.variable_name(node)
        slots = self.syms.individual_slots(node)
        role = None
        if len(slots) == 1:
            base, steps = self.ctx.path(slots[0])
            role = self.ctx.role_text(base, steps)
        elif len(slots) == 2:
            paths = [self.ctx.path(s) for s in slots]
            if self.ctx.pair is not None and paths == [(self.ctx.pair[0], ()), (self.ctx.pair[1], ())]:
                role = None
            elif self.ctx.pair is not None and paths == [(self.ctx.pair[1], ()), (self.ctx.pair[0], ())]:
                raise _err(f"{ex.to_text(node)}: the pair variable reads the members in the reverse "
                           "order of `for`; write them in the relation's order")
            elif any(not steps for _, steps in paths):
                raise _err(f"{ex.to_text(node)}: a pair variable of a unit with a relative or with "
                           "itself is not a variable of the quantity API")
            else:
                role = ", ".join(self.ctx.role_text(b, s) for b, s in paths)
        elif len(slots) > 2:
            raise _err(f"{ex.to_text(node)}: more than two individual slots")
        if node.role is not None and role is None:
            if self.ctx.pair is not None and node.role.split(".")[0].strip() not in ("i", "j"):
                raise _err(f"{ex.to_text(node)}: in a claim over pairs, name whose relative it is "
                           "(an accessor m(i) in the LaTeX, or the role [mother(i)])")
            role = node.role
        return ex.Sym(name, (), role, node.trait)

    def text(self, node: ex.Node) -> str:
        return ex.to_text(node)

    # -- index sets ------------------------------------------------------------------------

    def index_options(self, nodes: Sequence[ex.Node], *, pool: bool | None = None,
                      sites_reduced: bool = False) -> tuple[dict, dict, str | None]:
        """``(options, dims, site letter)`` of a request over the claim's units for the trees
        ``nodes``: ``pairs=R`` for a pair, ``over=sites`` for sites as units, ``by=site`` for a site
        letter left as a label."""
        indiv = set()
        sites = set()
        for n in nodes:
            indiv |= self._individual_letters(n)
            sites |= self._site_letters(n)
        opts: dict = {}
        dims: dict = {}
        site = None
        if len(sites) > 1:
            raise _err(f"the request involves the sites {', '.join(sorted(sites))}: a statement "
                       "about pairs of sites is not lowered (bind it to a quantity over site pairs)")
        if sites:
            site = next(iter(sites))
        if indiv:
            if self.ctx.pair is not None:
                opts["pairs"] = self._pairs_text(self.ctx.relation)
                if self._is_set(self.ctx.relation):
                    if pool:
                        opts["pool"] = True
                    else:
                        dims["relation"] = self.ctx.relation_letter or "relation"
            if site is not None:
                opts["by"] = "site"
                dims[_SITE_LEVEL] = site
            opts.update(self._claim_index_options())
        elif site is not None:
            opts["over"] = "sites"
            self.sites_are_units = True
        elif not sites_reduced:
            raise _err("the request involves no individual, pair or site of the claim's `for`")
        if site is not None or any(isinstance(n2, ex.Call) and n2.name in ("sum_sites", "mean_sites")
                                   for n in nodes for n2 in ex.walk(n)):
            if self.ctx.sites_option is not None:
                opts["sites"] = self.ctx.sites_option
        return opts, dims, site

    def _claim_index_options(self) -> dict:
        """The claim's own options that restrict its units (``where``, ``members``,
        ``base_generation``, ...), written onto every request over those units, as ``pairs`` is.
        ``where`` is quantity text (or ``{expr: text}``), the form the quantity API reads."""
        out: dict = {}
        for k in _CLAIM_INDEX_OPTIONS:
            v = self.ctx.options.get(k)
            if v is None:
                continue
            if k == "where" and isinstance(v, Mapping):
                v = v.get("expr", v)
            out[k] = v
        return out

    def _pairs_text(self, relation: str) -> str:
        """``pairs=`` for the quantity API: a relation set the plan defines (not the registry's) is
        written out as its relations joined by ``+``, which the quantity API reads."""
        from ..population.relations import RELATION_SETS

        def expand(name: str) -> list[str]:
            if name in RELATION_SETS or name not in self.ctx.relation_sets:
                return [name]
            return [r for n in self.ctx.relation_sets[name] for r in expand(str(n).strip())]

        names = [r.strip() for r in str(relation).split("+")]
        out = list(dict.fromkeys(r for n in names for r in expand(n)))
        return "+".join(out)

    def _is_set(self, relation: str | None) -> bool:
        if relation is None:
            return False
        names = [r.strip() for r in str(relation).split("+")]
        return len(names) > 1 or any(n in self.ctx.relation_sets for n in names)

    # -- population claims -----------------------------------------------------------------

    def population(self, node: ex.Node) -> ex.Node:
        """A side of a population claim with its operators, site expressions and site sums
        replaced by request placeholders."""
        node = write_out_origins(node)
        node = separate_sums(node)
        return self._pop(node)

    def _site_only(self, node: ex.Node) -> bool:
        has = False
        for n in ex.walk(node):
            if isinstance(n, (ex.Stat, ex.Call, ex.Sum)):
                return False
            if isinstance(n, ex.Sym):
                if n.name.startswith("__q") or self.syms.kind(n) != "site":
                    return False
                has = True
        return has

    def _each(self, node: ex.Node) -> ex.Sym:
        sites = self._site_letters(node)
        if not sites and all(self.syms.slot_type(n, k) == "generation"
                             for n in ex.walk(node) if isinstance(n, ex.Sym) for k, _ in n.indices):
            # the text route (`2*p*q` beside `var(x; by=site)`): the label is the record's `site`. A
            # generation selector (`gamma[t=t+1]`) does not make it a site letter: it is read by
            # `generation`, as a letter, an offset (a shift of the labels) or a number
            on, dims, shift = self.generation(node)
            req = {"stat": "each", "args": [self.text(self.unit(node, None))], "over": "sites"}
            self._sites(req)
            return self._placeholder(Request(req, on, dims, shift))
        if len(sites) != 1:
            raise _err(f"{ex.to_text(node)}: a site-level expression over the sites "
                       f"{', '.join(sorted(sites)) or '(none)'}; one site letter of `for` is "
                       "needed (pairs of sites are not lowered)")
        k = next(iter(sites))
        body = self.unit(node, k)
        on, dims, shift = self.generation(node)
        req = {"stat": "each", "args": [self.text(body)], "over": "sites"}
        self._sites(req)
        return self._placeholder(Request(req, on, {**dims, _SITE_LEVEL: k}, shift))

    def _pop(self, node: ex.Node) -> ex.Node:
        if isinstance(node, ex.Num):
            return node
        if isinstance(node, ex.Sym):
            if node.name.startswith("__q"):
                return node
            kind = self.syms.kind(node)
            if kind == "site":
                return self._each(node)
            if kind == "unit":
                raise _err(f"{ex.to_text(node)} is a variable of individuals or pairs outside any "
                           "moment operator")
            return node
        if isinstance(node, ex.Stat):
            return self._stat(node)
        if isinstance(node, ex.Call):
            return node
        if isinstance(node, ex.Sum):
            if node.over == "generation":
                raise _err("a sum over generations is not lowered")
            if not self._site_only(node.body):
                raise _err(f"{ex.to_text(node)}: a sum over sites outside any moment operator whose "
                           "body is not made of site parameters")
            body = self.unit(node.body, node.index)
            on, dims, shift = self.generation(node.body)
            req = {"stat": "sum", "args": [self.text(body)], "over": "sites"}
            self._sites(req)
            return self._placeholder(Request(req, on, dims, shift))
        if isinstance(node, ex.Op):
            if self._site_only(node):
                return self._each(node)
            if node.op in ("mul", "add"):
                site_args = [a for a in node.args if self._site_only(a)]
                rest = [a for a in node.args if not self._site_only(a)]
                groups: dict[tuple, list] = {}
                for a in site_args:
                    key = (tuple(sorted(self._site_letters(a))), self._gen_key(a))
                    groups.setdefault(key, []).append(a)
                new = [self._each(ex.Op(node.op, tuple(g)) if len(g) > 1 else g[0])
                       for g in groups.values()]
                new += [self._pop(a) for a in rest]
                return ex.Op(node.op, tuple(new)) if len(new) > 1 else new[0]
            return ex.Op(node.op, tuple(self._pop(a) for a in node.args))
        return node

    def _gen_key(self, node: ex.Node) -> tuple:
        return tuple(sorted({v for n in ex.walk(node) if isinstance(n, ex.Sym)
                             for v in self.syms.generation_values(n)}))

    def _stat(self, node: ex.Stat) -> ex.Node:
        if not any(isinstance(n, ex.Sym) and n.indices for a in node.args for n in ex.walk(a)):
            return node                         # the text route: sent as written
        if node.stat not in MOMENTS:
            raise _err(f"{ex.to_text(node)}: {node.stat} is not a moment operator")
        if node.given:
            raise _err(f"{ex.to_text(node)}: a conditional expectation inside a population claim; "
                       "a conditional claim has E[a | b] as its whole left side")
        args = [separate_sums(write_out_origins(a)) for a in node.args]
        opts, dims, site = self.index_options(args, pool=bool(self.ctx.options.get("pool", False)))
        texts = [self.text(self.unit(a, site)) for a in args]
        on, gdims, shift = self.generation(ex.Stat(node.stat, tuple(args)))
        req = {"stat": node.stat, "args": texts, **opts, **{k: v for k, v in node.options}}
        dims = {**dims, **gdims, **self._origin_dims(texts)}
        return self._placeholder(Request(req, on, dims, shift))

    # -- identities -------------------------------------------------------------------------

    def identity(self, lhs: ex.Node, rhs: ex.Node) -> dict[str, Request]:
        lhs = separate_sums(write_out_origins(lhs))
        rhs = separate_sums(write_out_origins(rhs))
        opts, dims, site = self.index_options([lhs, rhs], pool=bool(self.ctx.options.get("pool", False)))
        L = self.unit(lhs, site)
        R = self.unit(rhs, site)
        texts = [self.text(L), self.text(R)]
        on, gdims, shift = self.generation(ex.add(lhs, rhs))
        dims = {**dims, **gdims, **self._origin_dims(texts)}
        diff = self.text(ex.Op("abs", (ex.add(L, ex.neg(R)),)))
        out = {"diff": Request({"stat": "max", "args": [diff], **opts}, on, dims, shift),
               "scale": Request({"stat": "rms", "args": [texts[1]], **opts}, on, dims, shift)}
        if self.relation == "≈":
            out["approx"] = Request({"stat": "rms", "args": [self.text(ex.add(L, ex.neg(R)))], **opts},
                                    on, dims, shift)
        return out

    # -- conditional claims -------------------------------------------------------------------

    def varies(self, f: ex.Node) -> bool:
        letters = free_letters(f)
        if self._individual_letters(f) - {None}:
            return True
        return any(self.ctx.type_of(t) == "site" for t in letters)

    def conditional(self, response: ex.Node, rhs: ex.Node, also: Sequence[str],
                    regressor: ex.Node | None = None) -> dict:
        """``slope(response ~ U + also...)`` over the claim's units, with ``U`` the product of the
        right side's factors that vary over the units (or the entry's own ``regressor``) and the
        scale the product of the others. Units at sites are fitted per site (``by=site``, the
        engine combines the sites within each replicate) when ``U`` varies within a site, and as
        one regression over units and sites (``over=units_and_sites``) when it varies only across
        sites (design 5.8)."""
        response = separate_sums(write_out_origins(response))
        rhs = separate_sums(write_out_origins(rhs))
        fs = factors(rhs)
        if regressor is not None:                 # the entry's own `regressor:` is honored
            U = separate_sums(write_out_origins(regressor))
            const = [f for f in fs if not self.varies(f)]
        else:
            unit_fs = [f for f in fs if self.varies(f)]
            const = [f for f in fs if not self.varies(f)]
            if not unit_fs:
                raise _err("the right side has no factor that varies over the claim's units, so "
                           "there is no regressor")
            U = product(unit_fs)
        pool = self.ctx.options.get("pool", True)
        opts, dims, site = self.index_options([response, U], pool=bool(pool))
        if self.ctx.pair is not None and (not self._is_set(self.ctx.relation) or not pool):
            used = {n.name for n in ex.walk(self.unit(U, site)) if isinstance(n, ex.Sym)}
            if used and all(pedigree_only(n) for n in used):
                what = (f"the relation {self.ctx.relation}" if not self._is_set(self.ctx.relation)
                        else f"each relation of {self.ctx.relation} (pool: false)")
                raise _err(f"the regressor {ex.to_text(U)} is the pedigree relatedness, constant over "
                           f"the pairs of {what}, so the slope is undefined; give a relation set in "
                           "`for` (pooled, design 5.8)")
        site_combine = None
        pooled_sites = False
        if opts.get("by") == "site":
            if self._within_site(U):
                site_combine = site               # fitted per site, combined by the engine
            else:                                 # no spread within a site: one fit over all
                del opts["by"]
                dims.pop(_SITE_LEVEL, None)
                opts["over"] = "units_and_sites"
                pooled_sites = True
        y = self.text(self.unit(response, site))
        u = self.text(self.unit(U, site))
        regs = [u, *[str(a) for a in also]]
        on, gdims, shift = self.generation(ex.add(response, U))
        dims = {**dims, **gdims, **self._origin_dims([y, *regs])}
        slope = Request({"stat": "slope", "args": [y, *regs], **opts}, on, dims, shift)
        sds = [Request({"stat": "sd", "args": [r], **opts}, on, dims, shift) for r in regs]
        scale = self._pop(product(const)) if const else ex.Num(1)
        site_means = []
        if site_combine is not None and not also and any(
                self._site_letters(f) and not self._individual_letters(f) for f in factors(U)):
            # reads people and sites: the per-site means of response and regressor give the
            # across-site fit, used where the regressor has no spread within the sites
            site_means = [Request({"stat": "mean", "args": [t], **opts}, on, dims, shift)
                          for t in (y, u)]
        return {"slope": slope, "sds": sds, "regressors": regs, "scale": scale,
                "pooled": bool(opts.get("pool")), "site_combine": site_combine,
                "pooled_sites": pooled_sites, "site_means": site_means}

    def _within_site(self, U: ex.Node) -> bool:
        """Whether a regressor can vary among the units of one site: it reads an individual or a
        pair, or a variable of the claim's units."""
        if self._individual_letters(U):
            return True
        for n in ex.walk(U):
            if not isinstance(n, ex.Sym) or n.name.startswith("__q"):
                continue
            if self.syms.entry(n) is None:        # a registered variable written as text
                v = self.syms.variable(n.name)
                if v is not None and v.unit != "site":
                    return True
            elif self.syms.kind(n) == "unit" and not self.syms.site_values(n):
                return True
        return False


# ------------------------------------------------------------------------------------------
# The rule
# ------------------------------------------------------------------------------------------

def _ensemble_response(op: ex.Stat) -> ex.Node:
    """The response of a within-draw regression for an ensemble operator of unit-level arguments:
    the argument of a mean, the product of a covariance's (centered) arguments, the square of a
    variance's."""
    if op.stat == "mean":
        return op.args[0]
    if op.stat == "cov":
        return ex.mul(op.args[0], op.args[1])
    if op.stat == "var":
        return ex.Op("pow", (op.args[0], ex.Num(2)))
    raise _err(f"an ensemble {op.stat} of unit-level arguments is not lowered (mean, cov and var are)")


def has_bare_site_symbol(node: ex.Node, symbols: Mapping[str, Any]) -> bool:
    """Whether a tree of the text route has a site parameter outside any statistic (``2*p*q``
    beside ``var(x; by=site)``), which only the lowering turns into ``each(...; over=sites)``."""
    from ..quantities.origins import lookup

    if isinstance(node, (ex.Stat, ex.Call)):
        return False
    if isinstance(node, ex.Sym):
        if node.indices or node.role is not None:
            return False
        sym = symbols.get(node.name)
        name = node.name if sym is None else str((sym.bindings or {}).get("psgs") or "")
        v = lookup(name) if re.match(r"^[A-Za-z_][A-Za-z0-9_]*$", name) else None
        return v is not None and v.unit == "site"
    return any(has_bare_site_symbol(c, symbols) for c in ex.children(node))


def lower(lhs: ex.Node, rhs: ex.Node, *, relation: str, for_: Mapping[str, Any],
          options: Mapping[str, Any], symbols: Mapping[str, Any],
          relation_sets: Mapping[str, Sequence[str]],
          spec_value: Callable[[str], Any] | None = None,
          extra: Mapping[str, ex.Node] | None = None) -> Lowered:
    """Lower a claim's two sides (see the module notes). Raises `Refusal`.

    ``extra`` names further population expressions of the check, lowered like a side of a
    population claim (with the same letters and requests): the scale of a relative tolerance
    (``tolerance.of``, ``sqrt(p*q)`` per site) and an approximation's ``error_scale``. They come
    back in ``Lowered.extra``."""
    ctx = Context(for_, options, symbols, relation_sets, spec_value)
    lw = _Lowerer(ctx, relation, options.get("on") or {})
    level = options.get("replicate_level") or "population"
    if options.get("over") == "sites":
        lw.sites_are_units = True
    lhs = fill_site_slots(write_out_origins(lhs), lw)
    rhs = fill_site_slots(write_out_origins(rhs), lw)
    lw._individual_letters(lhs)                 # every individual letter is bound (refused first)
    lw._individual_letters(rhs)
    # sites are the units when an operator's argument involves no individual
    for side in (lhs, rhs):
        for op in lw.operators(side):
            arg_letters = set()
            for a in (*op.args, *op.given):
                arg_letters |= lw._individual_letters(a)
            if not arg_letters and any(lw._site_letters(a) for a in op.args):
                lw.sites_are_units = True
    relations = (ctx.relation,) if ctx.relation else ()

    if level != "population":
        return _lower_ensemble(lw, lhs, rhs, level, relation, options, relations)

    if (isinstance(lhs, ex.Stat) and lhs.given) or options.get("mode") == "conditional":
        response = _conditional_response(lw, lhs)
        c = lw.conditional(response, rhs, options.get("also") or [], _regressor(options))
        return _conditional_lowered(lw, c, level, relations)

    dl, dr = lw.unit_dependent(lhs), lw.unit_dependent(rhs)
    if dl != dr and not _constant(lw, rhs if dl else lhs):
        side = "left" if dl else "right"
        raise _err(f"the {side} side depends on a sampled unit and the other is a population "
                   "quantity; wrap the unit-level side in a moment operator (\\E, \\Var, ...), or "
                   "state an identity with both sides per unit")
    if dl or dr:                                # per unit, against a unit-level side or a number
        if lw.operators(lhs) or lw.operators(rhs):
            raise _err("an identity over units (both sides per unit) with a moment operator inside")
        return Lowered("identity", identity=lw.identity(lhs, rhs), relations=relations,
                       spec_paths=tuple(sorted(ctx.spec_paths)))
    L = lw.population(lhs)
    R = lw.population(rhs)
    _check_site_dimensions(lw, L, R)
    more = {}
    for name, tree in (extra or {}).items():
        tree = fill_site_slots(write_out_origins(tree), lw)
        if lw.unit_dependent(tree):
            raise _err(f"{name} {ex.to_text(tree)} depends on a sampled unit; it must be a population "
                       "quantity (wrap unit-level symbols in a moment operator)")
        more[name] = lw.population(tree)
    return Lowered("population", lhs=L, rhs=R, leaves=lw.leaves, relations=relations,
                   spec_paths=tuple(sorted(ctx.spec_paths)), extra=more)


def _per_site(req: Request) -> bool:
    """Whether a request has one value per site: ``each(...; over=sites)``, or a moment taken
    ``by=site``. A scalar ``sum(...; over=sites)`` or a moment over sites as units does not."""
    r = req.request
    return r.get("stat") == "each" or "site" in str(r.get("by", "")).split(",")


def _check_site_dimensions(lw: "_Lowerer", lhs: ex.Node, rhs: ex.Node) -> None:
    """A side measured per site against a side of measured scalars would be compared as an outer
    product of the two (every site against the one value, so a regression over them has no
    spread on one side); that is a mismatch of the claim, not a claim. A number or a spec value on
    the other side is fine, and so is a scalar ``sum(...; over=sites)`` inside a side."""
    def kinds(node: ex.Node) -> tuple[bool, bool]:
        per_site = scalar = False
        for n in ex.walk(node):
            if not isinstance(n, ex.Sym):
                continue
            if n.name in lw.leaves:
                if _per_site(lw.leaves[n.name]):
                    per_site = True
                else:
                    scalar = True
            elif not n.name.startswith("__q") and lw.syms.kind(n) in ("population", "site"):
                scalar = True                   # a measured quantity of one value (V_A)
        return per_site, scalar
    (ls, lq), (rs, rq) = kinds(lhs), kinds(rhs)
    for (a_site, _), (b_site, b_scalar), a_side, b_side in (
            ((ls, lq), (rs, rq), "left", "right"), ((rs, rq), (ls, lq), "right", "left")):
        if a_site and not b_site and b_scalar:
            raise _err(f"the {a_side} side has one value per site and the {b_side} side one value "
                       f"per replicate (no site index): they would be compared over every site "
                       "against the one value. Index the right side by the site letter, or sum "
                       "the per-site side over the sites")


def _constant(lw: "_Lowerer", node: ex.Node) -> bool:
    """Whether a side is a plain number (numbers and spec scalars only): a unit-level side against
    it is an identity over units, not mixed sides (design 5.8)."""
    for n in ex.walk(node):
        if isinstance(n, (ex.Stat, ex.Call, ex.Sum)):
            return False
        if isinstance(n, ex.Sym):
            sym = lw.syms.entry(n)
            if sym is None or sym.bindings.get("psgs") is not None or sym.bindings.get("spec") is None \
                    or sym.size_of is not None:
                return False
    return True


def _centered(lw: "_Lowerer", node: ex.Node) -> bool:
    """Whether an expression has mean zero by the symbol table: a symbol declared ``centered``,
    a number times one, a negation, or a sum of such."""
    if isinstance(node, ex.Sym):
        sym = lw.syms.entry(node)
        return bool(sym is not None and getattr(sym, "centered", False))
    if isinstance(node, ex.Op):
        if node.op in ("add", "neg"):
            return all(_centered(lw, a) for a in node.args)
        if node.op == "mul":
            rest = [a for a in node.args if not isinstance(a, ex.Num)]
            return len(rest) == 1 and _centered(lw, rest[0])
        if node.op == "div":
            return isinstance(node.args[1], ex.Num) and _centered(lw, node.args[0])
    return False


def _conditional_response(lw: "_Lowerer", lhs: ex.Node) -> ex.Node:
    """The response of a conditional claim's left side: ``a`` of ``E[a | b]``, and ``a^2`` of
    ``Var[a | b]`` when ``a`` is centered (its conditional variance is then the conditional mean
    of its square, design 5.8)."""
    if isinstance(lhs, ex.Stat) and lhs.stat == "mean":
        return lhs.args[0]
    if isinstance(lhs, ex.Stat) and lhs.stat == "var" and len(lhs.args) == 1:
        a = lhs.args[0]
        if not _centered(lw, a):
            raise _err(f"\\Var[{ex.to_text(a)} | ...] is lowered as the conditional mean of the square, "
                       f"which needs a centered argument, but {ex.to_text(a)} is not declared "
                       "`centered: true` in the symbol table")
        return ex.Op("pow", (a, ex.Num(2)))
    what = f"\\{lhs.stat.capitalize()}[a | b]" if isinstance(lhs, ex.Stat) else "its left side"
    raise _err(f"a conditional claim's left side is E[a | b] (or Var[a | b] of a centered a); {what} "
               "is not lowered (bind the moment to a quantity)")


def _regressor(options: Mapping[str, Any]) -> ex.Node | None:
    """The entry's own ``regressor:`` (a tree, as the compile step writes it), if any."""
    r = options.get("regressor")
    if r is None:
        return None
    return r if isinstance(r, ex.Node) else ex.from_json(r)


def _conditional_lowered(lw: "_Lowerer", c: dict, level: str, relations: tuple) -> Lowered:
    return Lowered("conditional", slope=c["slope"], sds=c["sds"], regressors=c["regressors"],
                   scale=c["scale"], pooled=c["pooled"], leaves=lw.leaves, level=level,
                   relations=relations, spec_paths=tuple(sorted(lw.ctx.spec_paths)),
                   site_combine=c["site_combine"], pooled_sites=c["pooled_sites"],
                   site_means=c["site_means"])


_UNIT_FOR = ("individuals", "sites", "site", "origins", "origin")


def lowered_route(lhs: ex.Node, rhs: ex.Node, for_: Mapping[str, Any], options: Mapping[str, Any],
                  symbols: Mapping[str, Any]) -> bool:
    """Whether a claim is lowered by this module (design 5.8): its trees index a symbol by letters,
    its ``for`` names units, sites or origins, or it has a replicate level. A claim in the plain
    text route (statistics as written, ``mode: conditional`` with ``pairs``) keeps the engine's own
    reading."""
    if (options.get("replicate_level") or "population") != "population":
        return True
    if any(str(k).startswith("(") or str(v) in _UNIT_FOR for k, v in (for_ or {}).items()):
        return True
    if any(isinstance(n, ex.Sym) and n.indices for side in (lhs, rhs) for n in ex.walk(side)):
        return True
    conditional = options.get("mode") == "conditional" or (isinstance(lhs, ex.Stat) and bool(lhs.given))
    return not conditional and any(has_bare_site_symbol(side, symbols) for side in (lhs, rhs))


def lower_claim(plan: Any, claim: Any, spec: Mapping[str, Any] | None = None) -> Lowered | None:
    """Lower one claim of a `plan.Plan` as the engine does, for the compile step to validate it
    (design 5.8: one implementation). ``spec`` is a complete spec the claim runs on, for the spec
    values inlined into unit-level expressions. Returns None for a claim in the plain text route;
    raises `Refusal`."""
    from ..population.relations import RELATION_SETS

    def tree(side: Any) -> ex.Node:
        t = side if isinstance(side, ex.Node) else ex.from_json(side)
        return plan.substitute_for("psgs", t)

    lhs, rhs = tree(claim.lhs), tree(claim.rhs)
    symbols = {s.id: s for s in plan.symbols}
    options = dict(claim.options or {})
    if not lowered_route(lhs, rhs, claim.for_, options, symbols):
        return None
    sets = {k: tuple(v) for k, v in RELATION_SETS.items()}
    sets.update({k: tuple(v) for k, v in (plan.relation_sets or {}).items()})

    def spec_value(path: str) -> Any:
        if spec is None:
            raise KeyError(path)
        from .engine import get_path, EngineError

        try:
            return get_path(spec, path)
        except EngineError as e:
            raise KeyError(str(e)) from None

    return lower(lhs, rhs, relation=claim.relation, for_=claim.for_, options=options,
                 symbols=symbols, relation_sets=sets, spec_value=spec_value)


def fill_site_slots(node: ex.Node, lw: "_Lowerer", sums: tuple[str, ...] = ()) -> ex.Node:
    """The site slots a symbol of the plain text route leaves unnamed, filled: inside a sum over
    sites a bare site symbol is its value at the sum's index (``sum_over(k, beta**2 * D; over=site)``),
    and a symbol that names some of its indices but not its site (``gamma[t=t-1]``) is at the
    claim's site letter when ``for`` has exactly one."""
    if isinstance(node, ex.Sum):
        inner = (*sums, node.index) if node.over in ("site", None) else sums
        return ex.Sum(node.index, fill_site_slots(node.body, lw, inner), node.lower, node.upper,
                      node.excluding, node.over)
    if isinstance(node, ex.Sym):
        sym = lw.syms.entry(node)
        if sym is None or node.name.startswith("__q"):
            return node
        given = dict(node.indices)
        missing = [k for k, t in (sym.indices or {}).items() if t == "site" and k not in given]
        if not missing or len(missing) > 1:
            return node
        site_for = [k for k, t in lw.ctx.types.items() if t == "site"]
        if sums:
            letter = sums[-1]
        elif given and len(site_for) == 1:
            letter = site_for[0]
        else:
            return node
        return ex.Sym(node.name, (*node.indices, (missing[0], letter)), node.role, node.trait)
    return _map(node, lambda n: fill_site_slots(n, lw, sums))


def _lower_ensemble(lw: _Lowerer, lhs: ex.Node, rhs: ex.Node, level: str, relation: str,
                    options: Mapping[str, Any], relations: tuple) -> Lowered:
    ops = [(0, op) for op in lw.operators(lhs)] + [(1, op) for op in lw.operators(rhs)]
    if not ops:
        raise _err(f"replicate_level {level}, but the claim has no moment operator to average over "
                   "the draws")
    unit_ops = [(k, op) for k, op in ops
                if any(lw._individual_letters(a) or lw._site_letters(a) for a in op.args)]
    if not unit_ops:
        # population-level arguments: ensemble leaves over the draws of each population
        def rewrite(node: ex.Node) -> ex.Node:
            if isinstance(node, ex.Stat):
                if node.stat not in ("mean", "var", "sd") or len(node.args) != 1:
                    raise _err(f"{ex.to_text(node)}: an ensemble moment of a population quantity is a "
                               "mean, a variance or a standard deviation of one argument")
                arg = lw._pop(node.args[0])
                lw._n += 1
                key = f"__e{lw._n}"
                lw.ensemble[key] = (node.stat, arg)
                return ex.Sym(key)
            if isinstance(node, (ex.Sym, ex.Num, ex.Call)):
                return lw._pop(node)
            return _map(node, rewrite)

        L, R = rewrite(lhs), rewrite(rhs)
        return Lowered("population", lhs=L, rhs=R, leaves=lw.leaves, level=level,
                       ensemble=dict(lw.ensemble), relations=relations,
                       spec_paths=tuple(sorted(lw.ctx.spec_paths)))
    if len(unit_ops) != 1 or len(ops) != 1:
        raise _err("an ensemble claim of unit-level arguments has one moment operator (the side "
                   "with it gives the response, the other side the regressor)")
    k, op = unit_ops[0]
    side, other = (lhs, rhs) if k == 0 else (rhs, lhs)
    fs = factors(side)
    rest = [f for f in fs if f is not op and not (isinstance(f, ex.Stat) and f == op)]
    if len(rest) == len(fs):
        raise _err("the moment operator of an ensemble claim must be a factor of its side")
    response = _ensemble_response(op)
    regressor_side = product([*(_inverse(f) for f in rest), *factors(other)])
    c = lw.conditional(response, regressor_side, options.get("also") or [], _regressor(options))
    return _conditional_lowered(lw, c, level, relations)
