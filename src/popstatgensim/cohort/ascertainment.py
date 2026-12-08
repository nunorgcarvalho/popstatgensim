"""Ascertainment: a language for how a sample is drawn from a population, and its stage engine.

A design (`Ascertainment`) is an ordered list of **stages** (`Stage`). At each stage:

* **at risk** (`AtRisk`): who can pass it, a filter on attributes (birth year, generation, deme,
  sex, any attribute), on earlier stages (``stage``: passed one of them; ``not_in``: passed none
  of them), on relatives (``relative_of`` and ``relations``: has a relative of those kinds who
  passed one of the stages), and analysis subsets (``unrelated``, ``with_parents``);
* **propensity**: for each person at risk, a linear predictor
  ``eta = beta + sum of terms``, turned into a probability by the stage's ``link`` (``logit``,
  ``probit``, ``log``, ``identity`` or ``noisy_or``). ``beta`` comes from ``base`` (`Base`): a
  marginal ``rate`` that the intercept is solved for, on the stage's at-risk set in the realized
  population; the intercept ``value`` itself; or a rate per group (``by`` and ``table``). Terms
  (`Term`) are on the person's own variables (``slope``, ``levels``, ``curve``), make the
  included people's distribution of a variable equal a stated one (``match``), give a value per
  person (``values``), or count relatives included at earlier stages (``relatives_in``);
* **draw** (`Draw`): independently per person (default), exactly ``n`` people, or ``n`` per
  stratum (``by`` and ``quota``).

A stage with no ``base``, no terms and no ``draw`` is a **filter**: everyone at risk passes it.
The cohort is the union of the stages named in ``sample`` (default: the last stage). The design is
a `Spec`: validated, written as a dict or YAML, and round-tripped through ``to_dict``.

**Random numbers.** Each person has one uniform number per stage, a function of the seed, the
person's global index and the stage's name only (never of array positions or of the order of
stages), and is included when the number falls below the propensity. A knob then moves people in
or out monotonically, the same people for the same seed, adding a stage leaves the others' draws
unchanged, and two designs can be compared on the same people.

**Exact n.** ``draw: {n}`` ranks the people at risk by the key ``u^(1/p)`` (``u`` the person's
number, ``p`` the propensity) and takes the ``n`` largest: successive sampling, which ranks people
as the independent draw does. The inclusion probability is then not ``n p / sum(p)`` when ``n`` is
a large share of those at risk; the result records the propensity and the rule
(``"exact_n"``), and realized inclusion probabilities have to be estimated by redrawing.

**Referral within a stage.** A ``relatives_in`` term whose ``of`` names the stage itself (one
member brings another in the same step) is evaluated in two passes: a first pass without the
referral terms, then one second pass over everyone at risk at once, with the same numbers and the
same intercept, counting relatives included in the first pass (and in the other ``of`` stages).
The result does not depend on any visiting order, and with nonnegative referral terms the second
pass can only add people.

See ``docs/architecture/ascertainment.md`` for the language with examples, and
``notes/ascertainment_design.md`` of the coordination layer for the design.
"""

from __future__ import annotations

import hashlib
import json
import logging
import zlib
from dataclasses import dataclass, field as dc_field
from typing import Literal, Mapping

import numpy as np

from ..core.errors import MissingDataError
from ..core.rng import Streams
from ..core.spec import Spec, field

__all__ = ["Ascertainment", "Stage", "AtRisk", "Base", "Draw", "Unrelated", "Term", "Slope",
           "Levels", "Curve", "Match", "Values", "RelativesIn", "Shared", "Spread",
           "AscertainmentResult", "ascertain", "shared_effects", "require_per_person", "LINKS",
           "RELATIONS", "GROUPINGS"]

log = logging.getLogger(__name__)

#: Links from the linear predictor to a probability.
LINKS = ("logit", "probit", "log", "identity", "noisy_or")
#: Relations a referral can count: the person's parents (counted for people whose two parents
#: are recorded), children, both (``parent_offspring``), full siblings (same two parents) and
#: mates (partners in any union).
RELATIONS = ("parents", "children", "parent_offspring", "full_siblings", "mates")
_NOT_YET = ("half_siblings", "maternal_half_siblings", "paternal_half_siblings",
            "grandparent_grandchild", "avuncular", "first_cousins", "degree")
#: Variables a term or a stratum can be on; any other name is an attribute of the individuals.
VARIABLES = ("birth_year", "sex", "deme", "community", "generation", "trait", "ancestry",
             "attribute")
_SEX = {"female": 0, "male": 1}


def _names(v) -> tuple[str, ...]:
    if v is None:
        return ()
    return (v,) if isinstance(v, str) else tuple(v)


def _set(obj, name, value) -> None:
    object.__setattr__(obj, name, value)


# --- the specification ---------------------------------------------------------------------

class Unrelated(Spec):
    """An analysis subset: a large set without pairs of pedigree kinship above ``max_kinship``
    (`Cohort.unrelated`)."""

    max_kinship: float = 0.05
    base_generation: int | str | None = "auto"


class AtRisk(Spec):
    """Who is at risk at a stage: the intersection of every filter given (none: everyone).

    Parameters
    ----------
    stage : str or list of str
        Passed at least one of these earlier stages.
    relative_of, relations : str or list of str
        Has at least one relative of these kinds (`RELATIONS`) who passed one of these earlier
        stages.
    not_in : str or list of str, optional
        Passed none of these earlier stages. Default: the ``relative_of`` stages (a person
        already included by the stages that refer is not referred again).
    birth_year : (first, last), optional
        ``floor(birth_year)`` within the years, inclusive; either end may be None. Needs birth
        years, and leaves out people without one (``[None, None]``: everyone with a birth year).
    generation, deme : list of int, optional
        Generation (negative: counted from the latest) or deme in the list.
    sex : "female" or "male", optional
    attribute : dict, optional
        Attribute name -> (low, high), inclusive, either end may be None.
    unrelated : Unrelated, optional
        Applied last, on the people passing every other filter.
    with_parents : bool
        Only people whose two parents are known and keep genotypes (`Cohort.with_parents`).
    """

    stage: str | tuple[str, ...] = ()
    relative_of: str | tuple[str, ...] = ()
    relations: str | tuple[str, ...] = ()
    not_in: str | tuple[str, ...] | None = None
    birth_year: tuple[float | None, float | None] | None = None
    generation: tuple[int, ...] | None = None
    deme: tuple[int, ...] | None = None
    sex: Literal["female", "male"] | None = None
    attribute: dict[str, tuple[float | None, float | None]] = field(default_factory=dict)
    unrelated: Unrelated | None = None
    with_parents: bool = False

    def validate(self) -> None:
        for k in ("stage", "relative_of", "relations"):
            _set(self, k, _names(getattr(self, k)))
        if self.not_in is not None:
            _set(self, "not_in", _names(self.not_in))
        _check_relations(self.relations)
        if bool(self.relative_of) != bool(self.relations):
            raise ValueError("relative_of and relations go together")

    @property
    def excluded(self) -> tuple[str, ...]:
        """The stages whose members are not at risk (``not_in``, default ``relative_of``)."""
        return self.relative_of if self.not_in is None else self.not_in

    def references(self) -> tuple[str, ...]:
        return (*self.stage, *self.relative_of, *self.excluded)


def _check_relations(rel) -> None:
    for r in rel:
        if r in _NOT_YET:
            raise ValueError(f"relation {r!r} is not supported yet; available: {RELATIONS}")
        if r not in RELATIONS:
            raise ValueError(f"unknown relation {r!r}; available: {RELATIONS}")


class Base(Spec):
    """The base level of a stage: exactly one of ``rate`` (the stage's marginal rate on its
    at-risk set; the intercept is solved), ``value`` (the intercept itself; for ``noisy_or`` the
    probability of passing without any referral) or ``table`` (a rate per level of the variable
    ``by``, solved within each level; levels missing from the table get rate 0). ``table`` may
    name a variable of the design's ``groups`` tables for the grouping ``by``
    (``{by: community, table: reach_share}``)."""

    rate: float | None = None
    value: float | None = None
    by: str | None = None
    table: dict[str, float] | str | None = None

    def validate(self) -> None:
        given = [k for k in ("rate", "value", "table") if getattr(self, k) is not None]
        if len(given) != 1:
            raise ValueError(f"give exactly one of rate, value, table (got {given or 'none'})")
        if (self.table is None) != (self.by is None):
            raise ValueError("table and by go together")
        if self.rate is not None and not 0.0 <= self.rate <= 1.0:
            raise ValueError(f"rate must be in [0, 1], got {self.rate}")
        for k, v in (self.table if isinstance(self.table, dict) else {}).items():
            if not 0.0 <= v <= 1.0:
                raise ValueError(f"table[{k!r}] must be a rate in [0, 1], got {v}")


class Draw(Spec):
    """How a stage draws: independently (the default, no `Draw`), exactly ``n`` people, or
    ``quota[level]`` people of each level of the variable ``by``."""

    n: int | None = None
    by: str | None = None
    quota: dict[str, int] | None = None

    def validate(self) -> None:
        if (self.n is None) == (self.quota is None):
            raise ValueError("give n, or by and quota")
        if (self.quota is None) != (self.by is None):
            raise ValueError("quota and by go together")
        if self.n is not None and self.n < 0:
            raise ValueError(f"n must be >= 0, got {self.n}")
        if any(v < 0 for v in (self.quota or {}).values()):
            raise ValueError("quota counts must be >= 0")


class Term(Spec, abstract=True):
    """A term of a stage's linear predictor. Written as in the design, the form is read from
    the keys: ``{on: birth_year, match: {quantiles: [...]}}``, ``{on: sex, levels: {female:
    0.24}}``, ``{on: trait, name: edu, slope: 0.3}``, ``{on: x, curve: [[0, 0], [1, -2]]}``,
    ``{values: [...]}``, ``{on: relatives_in, relation: mates, prob: 0.29}``.

    ``on`` names the variable (`VARIABLES`; any other name is an attribute of the individuals),
    ``name`` the trait, attribute or ancestry deme where needed, ``component`` a trait's component
    (a genetic value is a component; None: the observed value).

    New kinds (a ``reach`` term on positions, say) subclass `Term` with a ``kind`` and implement
    ``eta(ctx)``, returning the contribution of each person at risk on the link's scale; ``ctx``
    gives the people at risk (``ctx.idx``, global indices) and their variables
    (``ctx.variable(on, name, component)``).
    """

    on: str = ""
    name: str | None = None
    component: str | None = None

    @classmethod
    def from_dict(cls, data, *, _loc=None):
        data = _yaml_on(data)
        if cls is Term and isinstance(data, Mapping) and "kind" not in data:
            data = dict(data)
            if "by" in data:
                return Shared.from_dict(data, _loc=_loc)
            if data.get("on") == "relatives_in":
                data["kind"] = "relatives_in"
            else:
                kind = next((k for k in ("slope", "levels", "curve", "match", "values")
                             if k in data), None)
                if kind == "match" and isinstance(data.get("match"), Mapping):
                    data.update(data.pop("match"))
                if kind is not None:
                    data["kind"] = kind
        return super(Term, cls).from_dict(data, _loc=_loc)

    def eta(self, ctx) -> np.ndarray:  # pragma: no cover - every kind implements it
        raise NotImplementedError


class Slope(Term, kind="slope"):
    """``slope * (x - center)``."""

    slope: float
    center: float = 0.0

    def eta(self, ctx):
        return self.slope * (ctx.variable(self.on, self.name, self.component) - self.center)


class Levels(Term, kind="levels"):
    """An effect per level (``{female: 0.24}``; ints as strings for demes and other codes);
    levels not listed contribute 0."""

    levels: dict[str, float]

    def eta(self, ctx):
        lv = ctx.levels(self.on, self.name, self.component)
        out = np.zeros(lv.size)
        for k, v in self.levels.items():
            out[lv == _level_code(self.on, k)] = v
        return out


class Curve(Term, kind="curve"):
    """A piecewise-linear curve through points ``(x, effect)`` (flat beyond the ends)."""

    curve: tuple[tuple[float, float], ...]

    def validate(self) -> None:
        xs = [p[0] for p in self.curve]
        if len(xs) < 2 or any(b <= a for a, b in zip(xs, xs[1:])):
            raise ValueError("curve needs at least two points with increasing x")

    def eta(self, ctx):
        pts = np.asarray(self.curve, dtype=float)
        return np.interp(ctx.variable(self.on, self.name, self.component), pts[:, 0], pts[:, 1])


class Match(Term, kind="match"):
    """Make the included people's distribution of a variable equal a stated one: ``quantiles``
    (equally spaced quantiles, first and last included, of an integer-valued variable such as the
    birth year, uniform between them) or ``table`` (a share per level).

    A person's factor is the target density of its bin over the density among those at risk
    (people outside every bin get 0). Under the ``log`` link with no other term this is exact in
    expectation in one step (the legacy ``year_quantiles``); otherwise the factors are raked until
    the expected distribution of the included matches. Bins nobody at risk falls in are dropped
    and the target renormalized over the rest."""

    quantiles: tuple[float, ...] | None = None
    table: dict[str, float] | None = None

    def validate(self) -> None:
        if (self.quantiles is None) == (self.table is None):
            raise ValueError("match needs quantiles or a table")
        if self.quantiles is not None:
            q = np.asarray(self.quantiles, dtype=float)
            if q.size < 2 or np.any(np.diff(q) <= 0):
                raise ValueError("quantiles must be at least two increasing values")
        if self.table is not None and (any(v < 0 for v in self.table.values())
                                       or sum(self.table.values()) <= 0):
            raise ValueError("table shares must be >= 0 with a positive sum")

    def bins(self, ctx) -> tuple[np.ndarray, np.ndarray]:
        """(bin of each person at risk, -1 outside every bin; target share of each bin)."""
        if self.quantiles is not None:
            qs = np.asarray(self.quantiles, dtype=float)
            years = np.arange(np.floor(qs[0]), np.ceil(qs[-1]))
            cdf = np.interp(np.append(years, years[-1] + 1), qs, np.linspace(0.0, 1.0, qs.size))
            target = np.diff(cdf)
            x = ctx.variable(self.on, self.name, self.component)
            k = np.floor(x).astype(np.int64) - int(years[0])
            k[(k < 0) | (k >= years.size)] = -1
            return k, target
        lv = ctx.levels(self.on, self.name, self.component)
        keys = list(self.table)
        k = np.full(lv.size, -1, dtype=np.int64)
        for j, key in enumerate(keys):
            k[lv == _level_code(self.on, key)] = j
        return k, np.array([self.table[key] for key in keys], dtype=float)

    def eta(self, ctx):  # used only through the engine's raking; see _Prop
        raise TypeError("match terms are evaluated by the stage engine")


class Values(Term, kind="values"):
    """A value per person of the universe the design is run on (the population, or the cohort
    for `Cohort.ascertain`), in its order: a probability under ``identity``, an effect otherwise."""

    on: str = "values"
    values: np.ndarray

    def eta(self, ctx):
        v = np.asarray(self.values, dtype=float)
        if v.ndim != 1 or v.size != ctx.universe.size:
            raise ValueError(f"values has {v.size} entries for a universe of {ctx.universe.size}")
        return v[ctx.pos]


class RelativesIn(Term, kind="relatives_in"):
    """The number ``h`` of the person's relatives of kinds ``relation`` included in the stages
    ``of`` (default: the stage's ``relative_of``; may name the stage itself, see the module
    notes). With ``noisy_or`` each such relative brings the person in with probability ``prob``;
    with another link the term is ``log_odds * h``."""

    on: str = "relatives_in"
    relation: str | tuple[str, ...]
    prob: float | None = None
    log_odds: float | None = None
    of: str | tuple[str, ...] | None = None

    def validate(self) -> None:
        _set(self, "relation", _names(self.relation))
        if self.of is not None:
            _set(self, "of", _names(self.of))
        _check_relations(self.relation)
        if not self.relation:
            raise ValueError("relatives_in needs a relation")
        if (self.prob is None) == (self.log_odds is None):
            raise ValueError("relatives_in takes prob (noisy_or) or log_odds")
        if self.prob is not None and not 0.0 <= self.prob <= 1.0:
            raise ValueError(f"prob must be in [0, 1], got {self.prob}")


def _yaml_on(data):
    """YAML 1.1 reads the key ``on:`` as True; give it back its name."""
    if isinstance(data, Mapping) and True in data and "on" not in data:
        return {("on" if k is True else k): v for k, v in data.items()}
    return data


class Spread(Spec):
    """A standard deviation that depends on a variable: ``base + slope * x`` or ``base +
    levels[x]`` (levels not listed: ``base``), evaluated per person.

    ``on`` is a variable of the person, as for terms (``name`` and ``component`` where needed),
    or a group-level variable written ``<grouping>.<variable>`` and read from the design's
    ``groups`` tables, by the person's level of the grouping (``community.cohesion``). A spread
    that comes out negative for someone at risk is refused."""

    base: float = 0.0
    on: str
    name: str | None = None
    component: str | None = None
    slope: float | None = None
    levels: dict[str, float] | None = None

    @classmethod
    def from_dict(cls, data, *, _loc=None):
        return super().from_dict(_yaml_on(data), _loc=_loc)

    def validate(self) -> None:
        if (self.slope is None) == (self.levels is None):
            raise ValueError("a spread takes slope or levels")

    def value(self, ctx) -> np.ndarray:
        if self.slope is not None:
            return self.base + self.slope * ctx.variable(self.on, self.name, self.component)
        lv = ctx.levels(self.on, self.name, self.component)
        out = np.full(lv.size, self.base)
        for k, v in self.levels.items():
            out[lv == _level_code(self.on, k)] = self.base + v
        return out


#: Groupings a shared effect can be by, besides any integer-coded attribute of the individuals.
GROUPINGS = ("couple", "sibship", "nuclear_family", "community", "deme", "kinship")
_GROUPINGS_NOT_YET = ("household",)


class Shared(Term, kind="shared"):
    """A shared effect: one normal value per group, with standard deviation ``sd`` (a number or a
    `Spread`) or variance ``variance``, added to the linear predictor of every member at risk.

    ``by`` is the grouping (`GROUPINGS`, or the name of an integer-coded attribute):

    * ``couple``: the partners of a union (a pair of parents); ``sibship``: children of the same
      two parents; ``nuclear_family``: a couple and their children, so a person belongs to the
      family they were born into and to each family they started;
    * ``community`` (or ``deme``): the person's deme; an attribute: its integer value;
    * ``kinship``: a heritable liability, simulated down the pedigree like a polygenic value, so
      the correlation of two people's effects is twice their pedigree kinship (``base_generation``
      as in `Pedigree.kinship`; ``inbreeding=False`` treats parents as non-inbred, which skips
      computing their inbreeding).

    A person in several groups of the kind (several unions; a family of origin and of their own)
    gets the sum of those groups' values over the square root of their number, so every person's
    effect has the same spread and two people sharing one of k groups are correlated 1/k (for
    k = k' = ... in general, ``shared / sqrt(k_i k_j)``). A person in none (no union, unknown
    parents, a missing attribute) gets a group of their own.

    **Random numbers.** A group's value is a function of the seed, the design's stream, the
    effect's ``name`` and the group's id (a deme, an attribute value, the two parents of a couple
    or sibship, a person) only: never of array positions or of which people are at risk. Adding
    a term or a stage leaves every other draw unchanged, and two effects with the same ``name``
    (in different stages; they must then be by the same grouping) share their values, which is
    how one family's tendency to join enters several stages. ``name`` defaults to
    ``"<stage>.<by>"``.
    """

    on: str = "shared"
    by: str
    sd: float | Spread | None = None
    variance: float | None = None
    base_generation: int | None = None
    inbreeding: bool = True

    @classmethod
    def from_dict(cls, data, *, _loc=None):
        return super(Term, cls).from_dict(_yaml_on(data), _loc=_loc)

    def validate(self) -> None:
        if self.by in _GROUPINGS_NOT_YET:
            raise ValueError(f"grouping {self.by!r} is not supported yet; available: "
                             f"{GROUPINGS} or an integer-coded attribute")
        if not self.by:
            raise ValueError("a shared effect needs by=")
        if (self.sd is None) == (self.variance is None):
            raise ValueError("a shared effect takes sd or variance")
        if self.variance is not None and self.variance < 0:
            raise ValueError(f"variance must be >= 0, got {self.variance}")
        if isinstance(self.sd, float) and self.sd < 0:
            raise ValueError(f"sd must be >= 0, got {self.sd}")
        if self.by != "kinship" and (self.base_generation is not None or not self.inbreeding):
            raise ValueError("base_generation and inbreeding are options of by: kinship")

    def key(self, stage: str) -> str:
        """The name that keys this effect's random numbers."""
        return self.name if self.name else f"{stage}.{self.by}"

    def spread(self, ctx) -> np.ndarray | float:
        if self.variance is not None:
            return float(np.sqrt(self.variance))
        if isinstance(self.sd, Spread):
            s = np.asarray(self.sd.value(ctx), dtype=float)
            bad = ~(s >= 0)
            if bad.any():
                raise ValueError(f"the sd of shared effect {self.by!r} is negative or undefined "
                                 f"for {int(bad.sum())} people at risk")
            return s
        return self.sd

    def eta(self, ctx):
        z = ctx.unit_shared(self)
        return self.spread(ctx) * z


class Stage(Spec):
    """One step of selection (see the module notes).

    Parameters
    ----------
    name : str
        Unique within the design; it keys the stage's random numbers.
    at_risk : AtRisk
        Default: everyone in the universe.
    link : str
        One of `LINKS` (default ``"logit"``).
    base : Base, optional
    terms : list of Term
    shared : list of Shared
        Shared effects by group (under the ``logit``, ``probit`` and ``log`` links).
    draw : Draw, optional
        None (or ``"independent"`` in a dict): independently per person.
    """

    name: str
    at_risk: AtRisk = field(default_factory=AtRisk)
    link: Literal["logit", "probit", "log", "identity", "noisy_or"] = "logit"
    base: Base | None = None
    terms: tuple[Term, ...] = ()
    shared: tuple[Shared, ...] = ()
    draw: Draw | None = None

    @classmethod
    def from_dict(cls, data, *, _loc=None):
        if isinstance(data, Mapping) and data.get("draw") == "independent":
            data = {**data, "draw": None}
        return super().from_dict(data, _loc=_loc)

    @property
    def is_filter(self) -> bool:
        return self.base is None and not self.terms and not self.shared and self.draw is None

    @property
    def self_referral(self) -> bool:
        """Whether a referral term counts members of this stage itself (two passes)."""
        return any(isinstance(t, RelativesIn) and t.of and self.name in t.of
                   for t in self.terms)

    def validate(self) -> None:
        if not self.name:
            raise ValueError("a stage needs a name")
        rel = [t for t in self.terms if isinstance(t, RelativesIn)]
        own = [t for t in self.terms if not isinstance(t, RelativesIn)]
        if self.link == "noisy_or":
            if own:
                raise ValueError("noisy_or takes only relatives_in terms")
            if any(t.prob is None for t in rel):
                raise ValueError("relatives_in terms under noisy_or need prob")
            if self.base is not None and (self.base.value is None
                                          or not 0.0 <= self.base.value <= 1.0):
                raise ValueError("noisy_or's base is a value in [0, 1] (passing without referral)")
        elif any(t.log_odds is None for t in rel):
            raise ValueError(f"relatives_in terms under {self.link} need log_odds")
        if self.link == "identity" and any(isinstance(t, Match) for t in own):
            raise ValueError("match needs a log, logit or probit link")
        if self.self_referral and self.draw is not None:
            raise ValueError("a stage whose referral terms count its own members draws "
                             "independently (no draw=)")
        for t in rel:
            if t.of is None and not self.at_risk.relative_of:
                raise ValueError("relatives_in needs of=, or the stage's at_risk.relative_of")
        if any(isinstance(t, Shared) for t in self.terms):
            raise ValueError("shared effects go under shared:, not terms:")
        if self.shared and self.link in ("noisy_or", "identity"):
            raise ValueError(f"shared effects need a logit, probit or log link, not {self.link}")
        keys = [e.key(self.name) for e in self.shared]
        if len(set(keys)) != len(keys):
            raise ValueError(f"two shared effects of stage {self.name!r} have the same name "
                             f"{keys}; give them distinct name=")


class Ascertainment(Spec):
    """A design: stages, and the stages whose union is the cohort.

    Parameters
    ----------
    name : str
    stages : list of Stage
    sample : str or list of str, optional
        Stages whose union is the cohort (default: the last stage).
    stream : str
        Name of the population's random stream the stages draw from.
    targets : str, optional
        Name of the targets the design's knobs were fitted to (provenance only).
    groups : dict, optional
        Group-level tables: grouping (``community``, ``deme`` or an integer-coded attribute) ->
        variable -> level -> value, e.g. ``{community: {cohesion: {"0": 0.2, "1": 1.5}}}``.
        Terms and spreads read them as the variable ``<grouping>.<variable>``, by each person's
        level of the grouping; ``base: {by: <grouping>, table: <variable>}`` reads a rate per
        level. They are part of the design, so of its digest.
    """

    name: str = "custom"
    stages: tuple[Stage, ...]
    sample: str | tuple[str, ...] | None = None
    stream: str = "ascertainment"
    targets: str | None = None
    groups: dict[str, dict[str, dict[str, float]]] = field(default_factory=dict)

    @classmethod
    def from_dict(cls, data, *, _loc=None):
        if isinstance(data, Mapping) and isinstance(data.get("groups"), Mapping):
            # YAML reads deme codes as ints; levels are written as strings, as for `Levels`
            data = {**data, "groups": {
                g: ({v: ({str(k): x for k, x in lv.items()} if isinstance(lv, Mapping) else lv)
                     for v, lv in tab.items()} if isinstance(tab, Mapping) else tab)
                for g, tab in data["groups"].items()}}
        return super().from_dict(data, _loc=_loc)

    def validate(self) -> None:
        if not self.stages:
            raise ValueError("a design needs at least one stage")
        names = [s.name for s in self.stages]
        if len(set(names)) != len(names):
            raise ValueError(f"stage names must be unique, got {names}")
        for g in self.groups:
            if g in ("couple", "sibship", "nuclear_family", "kinship"):
                raise ValueError(f"groups: tables are by a grouping with a level per person "
                                 f"(community, deme or an attribute), not {g!r}")
        for g, tab in self.groups.items():
            for var, lv in tab.items():
                for k in lv:
                    _level_code(g, k)
        _check_shared_names(self.stages)
        seen: set = set()
        for s in self.stages:
            b = s.base
            if b is not None and isinstance(b.table, str):
                tab = self.groups.get(b.by, {}).get(b.table)
                if tab is None:
                    raise ValueError(f"stage {s.name!r}: base table {b.table!r} is not a "
                                     f"variable of groups[{b.by!r}]")
                if any(not 0.0 <= v <= 1.0 for v in tab.values()):
                    raise ValueError(f"stage {s.name!r}: base table groups[{b.by!r}]"
                                     f"[{b.table!r}] must hold rates in [0, 1]")
            for on in _group_refs(s):
                gname, _, var = on.partition(".")
                if var not in self.groups.get(gname, {}):
                    raise ValueError(f"stage {s.name!r}: {on!r} names a group-level variable "
                                     f"that is not in groups (groups: {self._group_vars()})")
            for r in s.at_risk.references():
                if r not in seen:
                    raise ValueError(f"stage {s.name!r}: at_risk names {r!r}, which is not an "
                                     f"earlier stage")
            for t in s.terms:
                if isinstance(t, RelativesIn):
                    for r in t.of or ():
                        if r not in seen and r != s.name:
                            raise ValueError(f"stage {s.name!r}: relatives_in of {r!r}, which "
                                             "is neither an earlier stage nor this one")
            seen.add(s.name)
        _set(self, "sample", _names(self.sample) or (names[-1],))
        for r in self.sample:
            if r not in seen:
                raise ValueError(f"sample names {r!r}, which is not a stage; stages: {names}")

    @classmethod
    def from_yaml(cls, text: str) -> "Ascertainment":
        """A design from YAML text (optionally under a top-level ``ascertainment:`` key)."""
        import yaml

        data = yaml.safe_load(text)
        if isinstance(data, Mapping) and set(data) == {"ascertainment"}:
            data = data["ascertainment"]
        return cls.from_dict(data)

    @classmethod
    def preset(cls, name: str, **overrides) -> "Ascertainment":
        """A preset of `sampling.DESIGNS` as a design; ``overrides`` go to `SamplingDesign`."""
        from .sampling import SamplingDesign

        return SamplingDesign.preset(name, **overrides).to_ascertainment()

    def _group_vars(self) -> list[str]:
        return [f"{g}.{v}" for g, tab in self.groups.items() for v in tab]

    def stage(self, name: str) -> Stage:
        for s in self.stages:
            if s.name == name:
                return s
        raise KeyError(f"no stage {name!r}; stages: {[s.name for s in self.stages]}")

    def digest(self) -> str:
        """SHA-256 of the canonical JSON form: the design's provenance key."""
        text = json.dumps(self.to_dict(), sort_keys=True, separators=(",", ":"))
        return hashlib.sha256(text.encode()).hexdigest()


def _group_refs(stage: Stage) -> list[str]:
    """The ``<grouping>.<variable>`` names a stage's terms and spreads read."""
    out = []
    for t in stage.terms:
        if "." in (t.on or "") and t.on not in VARIABLES:
            out.append(t.on)
    for e in stage.shared:
        if isinstance(e.sd, Spread) and "." in e.sd.on:
            out.append(e.sd.on)
    return out


def _check_shared_names(stages) -> None:
    """Shared effects that share a name (and so their values) must be by the same grouping."""
    by: dict = {}
    for s in stages:
        for e in s.shared:
            k = e.key(s.name)
            spec = (e.by, e.base_generation, e.inbreeding)
            if by.setdefault(k, (spec, s.name))[0] != spec:
                raise ValueError(f"shared effects named {k!r} in stages {by[k][1]!r} and "
                                 f"{s.name!r} differ in grouping; one name is one set of values")


def require_per_person(drawn, why: str) -> None:
    """Raise unless ``drawn`` (an `AscertainmentResult`, or anything with ``uniforms``) was drawn
    with per-person random numbers; ``why`` names the caller (calibration, a stress design). Only
    the deprecated compatibility path draws otherwise."""
    if getattr(drawn, "uniforms", None) == "at_risk":
        raise ValueError(
            f"{why} needs per-person random numbers; this draw used the deprecated legacy "
            "numbers, under which a small change of a knob reshuffles every later draw (each "
            "stage numbers the people at risk in order, and who is at risk moves with the knobs)")


# --- the engine ----------------------------------------------------------------------------

@dataclass
class AscertainmentResult:
    """What a design drew (`ascertain`).

    Attributes
    ----------
    design : Ascertainment
    universe : (U,) int64
        Global indices the design ran on, in order.
    members : (n,) int64
        The cohort (the union of the ``sample`` stages), in universe order.
    included_by : (n,) int64
        For each member, the position in ``design.sample`` of the first sample stage it passed.
    passed, at_risk : dict of str -> (U,) bool
        Per stage, over the universe.
    rule : dict of str -> str
        Per stage: ``"filter"``, ``"independent"``, ``"exact_n"`` or ``"quota"``.
    propensity : dict of str -> (k,) float64
        Per drawing stage, the propensity of each person at risk (in universe order), kept only
        with ``keep_propensity=True``. For ``exact_n`` and ``quota`` it is the ranking weight,
        not an inclusion probability.
    uniforms : str
        The random numbers: ``"per_person"`` (``"at_risk"`` only from the deprecated
        compatibility path).
    seed : int
        The seed of the streams drawn from.
    solved : dict of str -> dict
        Per drawing stage: ``intercept`` (the solved intercept on the link's scale, None without
        one; a dict by level under ``base.table``), ``mean_propensity`` and ``expected_passed``
        (the sum of the propensities; None for exact n and quota). Read by the ascertainment
        record (`cohort.ascertainment_record`).
    """

    design: Ascertainment
    universe: np.ndarray
    members: np.ndarray
    included_by: np.ndarray
    passed: dict
    at_risk: dict
    rule: dict
    propensity: dict = dc_field(default_factory=dict)
    uniforms: str = "per_person"
    seed: int | None = None
    solved: dict = dc_field(default_factory=dict)

    def to_record(self, pop=None, *, person: bool = False):
        """The `ascertainment_record.AscertainmentRecord` of this draw (counts only; ``pop``
        adds the composition by sex, community and birth year)."""
        from .ascertainment_record import AscertainmentRecord

        return AscertainmentRecord.from_result(self, pop, person=person)

    def card(self, pop=None) -> str:
        """The ascertainment card as markdown (`AscertainmentRecord.card`)."""
        return self.to_record(pop).card()

    @property
    def digest(self) -> str:
        """The design's `Ascertainment.digest`."""
        return self.design.digest()

    def counts(self) -> dict:
        """Per stage: ``{"at_risk": k, "passed": m}``."""
        return {s: {"at_risk": int(self.at_risk[s].sum()), "passed": int(self.passed[s].sum())}
                for s in self.passed}


def _level_code(on: str, key) -> object:
    if on == "sex":
        if key in _SEX:
            return _SEX[key]
    try:
        f = float(key)
    except (TypeError, ValueError):
        raise ValueError(f"level {key!r} of {on!r} is not a number"
                         + (" or female/male" if on == "sex" else "")) from None
    return int(f) if f.is_integer() else f


class _Ctx:
    """The people at risk at one stage and access to their variables, relatives and shared
    effects."""

    def __init__(self, pop, universe, pos, hits_fn, *, stage: str = "", groups=None,
                 shared=None):
        self.pop = pop
        self.universe = universe
        self.pos = pos
        self.idx = universe[pos]
        self._hits = hits_fn
        self.stage = stage
        self.groups = groups or {}
        self._shared = shared    # _SharedDraws of the run

    def variable(self, on: str, name: str | None = None, component: str | None = None):
        ind = self.pop.individuals
        gname, dot, var = on.partition(".")
        if dot and gname in self.groups:
            tab = self.groups[gname].get(var)
            if tab is None:
                raise ValueError(f"no group-level variable {on!r}; groups: "
                                 f"{[f'{g}.{v}' for g, t in self.groups.items() for v in t]}")
            lv = _group_level(self.pop, gname, self.idx)
            out = np.full(self.idx.size, np.nan)
            for k, v in tab.items():
                out[lv == _level_code(gname, k)] = v
            return out
        if on in ("sex", "deme", "community", "generation"):
            col = "deme" if on == "community" else on
            return np.asarray(getattr(ind, col))[self.idx].astype(float)
        if on == "trait":
            if name is None:
                raise ValueError("a term on a trait needs name=")
            return np.asarray(self.pop.values.get(name, component, individuals=self.idx))
        attrs = ind.attrs
        key = (f"ancestry_{name}" if on == "ancestry" else name if on == "attribute" else on)
        if key is None or key not in attrs:
            raise MissingDataError(f"no variable {key!r} for a term; attributes: {list(attrs)}"
                                   + ("; call population.assign_birth_years(pop)"
                                      if key == "birth_year" else ""))
        return np.asarray(attrs[key], dtype=float)[self.idx]

    def levels(self, on, name=None, component=None):
        x = self.variable(on, name, component)
        return x

    def hits(self, relations, of):
        return self._hits(tuple(relations), tuple(of))[self.idx]

    def unit_shared(self, effect: "Shared") -> np.ndarray:
        """The effect's standardized values for the people at risk (spread 1)."""
        if self._shared is None:
            raise ValueError("shared effects are drawn by the stage engine (ascertain)")
        return self._shared.unit(effect, effect.key(self.stage), self.idx)


def _group_level(pop, grouping: str, idx) -> np.ndarray:
    """Each person's level of a grouping with one level per person (deme or an attribute)."""
    ind = pop.individuals
    if grouping in ("community", "deme"):
        return np.asarray(ind.deme)[idx].astype(float)
    if grouping not in ind.attrs:
        raise MissingDataError(f"no grouping {grouping!r}: not one of {GROUPINGS} nor an "
                               f"attribute; attributes: {list(ind.attrs)}")
    return np.asarray(ind.attrs[grouping], dtype=float)[idx]


# --- shared effects: values keyed by (seed, stream, effect name, group id) ---------------------

_GOLDEN = np.uint64(0x9E3779B97F4A7C15)
_MIX1 = np.uint64(0xBF58476D1CE4E5B9)
_MIX2 = np.uint64(0x94D049BB133111EB)


def _mix64(x: np.ndarray) -> np.ndarray:
    """SplitMix64's finalizer, elementwise on uint64 (wrapping arithmetic)."""
    with np.errstate(over="ignore"):
        x = x + _GOLDEN
        x = (x ^ (x >> np.uint64(30))) * _MIX1
        x = (x ^ (x >> np.uint64(27))) * _MIX2
    return x ^ (x >> np.uint64(31))


def _root(seed: int, stream: str, name: str) -> int:
    h = hashlib.blake2b(f"{seed}\x00{stream}\x00{name}".encode(), digest_size=8).digest()
    return int.from_bytes(h, "little")


def _keyed_normal(root: int, *cols) -> np.ndarray:
    """A standard normal per row, a function of ``root`` and the row's integer key columns
    only (``cols``: int arrays of one length)."""
    n = np.asarray(cols[0]).size
    h = np.full(n, np.uint64(root), dtype=np.uint64)
    for c in cols:
        h = _mix64(h ^ np.asarray(c, dtype=np.int64).astype(np.uint64))
    u = ((h >> np.uint64(11)).astype(np.float64) + 0.5) * 2.0 ** -53
    from scipy.special import ndtri

    return ndtri(u)


_PAIR, _PERSON, _LEVEL = 0, 1, 2   # tags of group ids, so that id spaces never collide


def _memberships(pop, idx, by: str) -> tuple[np.ndarray, np.ndarray]:
    """(positions into idx, (m, 3) int64 group ids) of every person's groups of a kind."""
    ind = pop.individuals
    k = idx.size
    pos, ids = [], []
    if by in ("community", "deme") or by not in GROUPINGS:
        lv = _group_level(pop, by, idx)
        ok = np.isfinite(lv)
        if ok.any() and not np.all(lv[ok] == np.floor(lv[ok])):
            raise ValueError(f"shared effects by {by!r} need an integer-coded grouping")
        p = np.flatnonzero(ok)
        pos.append(p)
        ids.append(np.column_stack([np.full(p.size, _LEVEL), lv[ok].astype(np.int64),
                                    np.zeros(p.size, dtype=np.int64)]))
    if by in ("sibship", "nuclear_family"):   # the family one was born into: two parents
        mo, fa = np.asarray(ind.mother)[idx], np.asarray(ind.father)[idx]
        p = np.flatnonzero((mo >= 0) & (fa >= 0))
        pos.append(p)
        ids.append(np.column_stack([np.full(p.size, _PAIR), mo[p], fa[p]]))
    if by in ("couple", "nuclear_family"):    # each union one is a partner of
        um, uf = np.asarray(pop.unions.mother), np.asarray(pop.unions.father)
        where = np.full(ind.n, -1, dtype=np.int64)
        where[idx] = np.arange(k)
        for partner in (um, uf):
            p = where[partner]
            sel = p >= 0
            pos.append(p[sel])
            ids.append(np.column_stack([np.full(int(sel.sum()), _PAIR), um[sel], uf[sel]]))
    pos = np.concatenate(pos) if pos else np.zeros(0, dtype=np.int64)
    ids = np.concatenate(ids) if ids else np.zeros((0, 3), dtype=np.int64)
    if pos.size:   # one row per person and group (a couple with several union rows)
        rows = np.unique(np.column_stack([pos, ids]), axis=0)
        pos, ids = rows[:, 0], rows[:, 1:]
    return pos, ids


class _SharedDraws:
    """The shared effects of one run, keyed by (seed, stream, effect name, group id)."""

    def __init__(self, pop, seed: int, stream: str):
        self.pop, self.seed, self.stream = pop, seed, stream
        self._kin: dict = {}

    def unit(self, effect: "Shared", name: str, idx: np.ndarray) -> np.ndarray:
        root = _root(self.seed, self.stream, name)
        if effect.by == "kinship":
            if name not in self._kin:
                self._kin[name] = _kinship_liability(self.pop, root, effect.base_generation,
                                                     effect.inbreeding)
            return self._kin[name][idx]
        pos, ids = _memberships(self.pop, idx, effect.by)
        z = _keyed_normal(root, ids[:, 0], ids[:, 1], ids[:, 2])
        k = idx.size
        tot = np.bincount(pos, weights=z, minlength=k)
        cnt = np.bincount(pos, minlength=k)
        out = np.empty(k)
        has = cnt > 0
        out[has] = tot[has] / np.sqrt(cnt[has])
        alone = np.flatnonzero(~has)   # a group of one's own
        out[alone] = _keyed_normal(root, np.full(alone.size, _PERSON), idx[alone],
                                   np.zeros(alone.size, dtype=np.int64))
        return out


def _kinship_liability(pop, root: int, base_generation, inbreeding: bool) -> np.ndarray:
    """(N,) a liability with covariance ``2 phi_ij`` (``1 + F_i`` on the diagonal), down the
    pedigree: founders (unknown parents, or at or before ``base_generation``) draw a standard
    normal; a child takes the mean of its parents plus a Mendelian deviation of variance
    ``(1 - (F_mother + F_father)/2) / 2`` (one known parent: half its value, plus variance
    ``3/4 - F_parent/4``). Each person's deviation is keyed by (root, person)."""
    ind = pop.individuals
    N = ind.n
    mo, fa = np.asarray(ind.mother), np.asarray(ind.father)
    gen = np.asarray(ind.generation)
    z = _keyed_normal(root, np.full(N, _PERSON), np.arange(N), np.zeros(N, dtype=np.int64))
    founder = (mo < 0) & (fa < 0)
    if base_generation is not None:
        founder |= gen <= base_generation
    F = np.zeros(N)
    if inbreeding:
        par = np.unique(np.concatenate([mo[~founder], fa[~founder]]))
        par = par[par >= 0]
        if par.size:
            F[par] = pop.pedigree.inbreeding(par, base_generation)
    a = np.zeros(N)
    for g in np.unique(gen):   # parents precede their children's generation
        sl = np.flatnonzero(gen == g)
        m, f, zz = mo[sl], fa[sl], z[sl]
        fo = founder[sl]
        both = ~fo & (m >= 0) & (f >= 0)
        one = ~fo & ~both
        out = zz.copy()
        mb, fb = m[both], f[both]
        out[both] = 0.5 * (a[mb] + a[fb]) + np.sqrt(0.5 * (1 - 0.5 * (F[mb] + F[fb]))) * zz[both]
        p = np.where(m[one] >= 0, m[one], f[one])
        out[one] = 0.5 * a[p] + np.sqrt(0.75 - 0.25 * F[p]) * zz[one]
        a[sl] = out
    return a


def shared_effects(pop, design: "Ascertainment | Mapping | str", *, seed: int | None = None,
                   universe=None, streams=None) -> dict:
    """The standardized values (spread 1) of every shared effect of a design, for everyone in
    the universe: ``{effect name: (U,) float64}``, the numbers `ascertain` draws with the same
    seed. Multiply by the effect's sd to get its contribution to the linear predictor."""
    design = _as_design(design)
    if streams is None:
        streams = Streams(seed) if seed is not None else pop.streams
    U = (np.arange(pop.individuals.n, dtype=np.int64) if universe is None
         else np.asarray(universe, np.int64))
    draws = _SharedDraws(pop, _shared_seed(streams, design.stream), design.stream)
    return {e.key(st.name): draws.unit(e, e.key(st.name), U)
            for st in design.stages for e in st.shared}


def _shared_seed(streams, stream: str) -> int:
    seed = getattr(streams, "seed", None)
    if seed is None:
        seed = int(streams.get(stream, zlib.crc32(b"shared")).integers(2 ** 63))
    return int(seed)


def _as_design(design) -> "Ascertainment":
    if isinstance(design, str):
        return Ascertainment.preset(design)
    if not isinstance(design, Ascertainment):
        return Ascertainment.from_dict(design)
    return design


def _relation_hits(pop, members: np.ndarray, relation: str) -> np.ndarray:
    """(N,) int64: for every individual, how many of ``members`` (a global bool mask) are its
    ``relation``."""
    ind = pop.individuals
    n = ind.n
    mo, fa = np.asarray(ind.mother), np.asarray(ind.father)
    is_m = members
    if relation == "parent_offspring":
        return _relation_hits(pop, members, "children") + _relation_hits(pop, members, "parents")
    if relation == "children":   # members whose mother or father is the person
        h = np.zeros(n, dtype=np.int64)
        idx = np.flatnonzero(is_m)
        for par in (mo[idx], fa[idx]):
            par = par[par >= 0]
            h += np.bincount(par, minlength=n)
        return h
    child = np.flatnonzero((mo >= 0) & (fa >= 0))
    h = np.zeros(n, dtype=np.int64)
    if relation == "parents":
        h[child] += is_m[mo[child]].astype(np.int64) + is_m[fa[child]].astype(np.int64)
        return h
    if relation == "full_siblings":
        key = mo[child] * np.int64(n) + fa[child]
        _, inv = np.unique(key, return_inverse=True)
        inv = inv.reshape(-1)
        per = np.bincount(inv, weights=is_m[child], minlength=inv.max() + 1 if inv.size else 0)
        h[child] += per.astype(np.int64)[inv] - is_m[child]
        return h
    if relation == "mates":
        um, uf = np.asarray(pop.unions.mother), np.asarray(pop.unions.father)
        return (np.bincount(um, weights=is_m[uf], minlength=n)
                + np.bincount(uf, weights=is_m[um], minlength=n)).astype(np.int64)
    raise ValueError(f"unknown relation {relation!r}")


def _inverse_link(link: str, eta: np.ndarray) -> np.ndarray:
    if link == "logit":
        with np.errstate(over="ignore"):
            return 1.0 / (1.0 + np.exp(-eta))
    if link == "probit":
        from scipy.special import ndtr

        return ndtr(eta)
    if link == "log":
        with np.errstate(over="ignore"):
            return np.minimum(1.0, np.exp(eta))
    if link == "identity":
        return np.clip(eta, 0.0, 1.0)
    raise ValueError(link)


def _solve_shift(f, target: float, lo: float, hi: float) -> float:
    """``b`` in [lo, hi] with ``f(b) = target`` for nondecreasing ``f`` (bisection)."""
    flo, fhi = f(lo), f(hi)
    if target <= flo:
        return lo
    if target > fhi + 1e-12:
        raise ValueError(f"rate {target:g} cannot be reached: at most {fhi:g} of those at "
                         "risk can pass (the other terms rule the rest out)")
    for _ in range(200):
        mid = 0.5 * (lo + hi)
        if f(mid) < target:
            lo = mid
        else:
            hi = mid
        if hi - lo < 1e-13 * max(1.0, abs(hi)):
            break
    return 0.5 * (lo + hi)


class _StageEval:
    """A drawing stage's propensity over its people at risk."""

    def __init__(self, stage: Stage, ctx: _Ctx, legacy: bool):
        self.stage, self.ctx, self.legacy = stage, ctx, legacy
        self.k = ctx.idx.size
        terms = stage.terms
        self.matches = [t for t in terms if isinstance(t, Match)]
        self.rel = [t for t in terms if isinstance(t, RelativesIn)]
        self.own = [t for t in terms if not isinstance(t, (Match, RelativesIn))]
        self.own += list(stage.shared)
        self.other = None
        for t in self.own:
            e = np.asarray(t.eta(ctx), dtype=float)
            if np.isnan(e).any():
                raise ValueError(f"stage {stage.name!r}: a {t.kind} term on {t.on!r} is "
                                 "undefined (NaN) for some people at risk")
            self.other = e if self.other is None else self.other + e
        self.bins = []
        for m in self.matches:
            k, target = m.bins(ctx)
            have = np.bincount(k[k >= 0], minlength=target.size)[:target.size]
            dens = np.zeros(target.size)
            ok = have > 0
            dens[ok] = target[ok] / (have[ok] / self.k)
            self.bins.append([k, target, ok, dens])
        self.strata = None
        b = stage.base
        if b is not None and b.table is not None:
            lv = ctx.levels(b.by)
            table = ctx.groups[b.by][b.table] if isinstance(b.table, str) else b.table
            self.table = table   # resolved: a group table named by base.table
            self.strata = [(lv == _level_code(b.by, key), r) for key, r in table.items()]
            covered = np.zeros(self.k, dtype=bool)
            for m, _ in self.strata:
                covered |= m
            self.uncovered = ~covered
        self.beta = None   # solved intercept(s), kept for a second pass

    def _check_feasible(self) -> None:
        """Refuse a rate that a match cannot meet: at rate ``r`` a bin with target share ``t``
        needs ``r t k`` of its people at risk, so ``r`` can be at most ``have / (t k)``."""
        b = self.stage.base
        if self.legacy or b is None or b.rate is None or not self.bins or self.k == 0:
            return
        for k, target, ok, _ in self.bins:
            t = np.where(ok, target, 0.0)
            if t.sum() <= 0:
                raise ValueError(f"stage {self.stage.name!r}: nobody at risk falls inside the "
                                 "match target (no eligible birth year inside year_quantiles?)")
            t = t / t.sum()
            have = np.bincount(k[k >= 0], minlength=t.size)[:t.size]
            pos = t > 0
            rmax = float(np.min(have[pos] / (t[pos] * self.k)))
            if b.rate > rmax * (1 + 1e-12):
                raise ValueError(
                    f"stage {self.stage.name!r}: a rate of {b.rate:g} and the match target cannot "
                    f"both be met: some bins would need more people than are at risk in them "
                    f"(the largest feasible rate is {rmax:.4g})")

    def _match_factor(self):
        W = None
        for k, _, _, dens in self.bins:
            f = np.zeros(self.k)
            f[k >= 0] = dens[k[k >= 0]]
            W = f if W is None else W * f
        return W

    def _rel_eta(self):
        """log_odds * h summed over referral terms (None without any)."""
        out = None
        for t in self.rel:
            e = t.log_odds * self.ctx.hits(t.relation, self._of(t))
            out = e if out is None else out + e
        return out

    def _of(self, t):
        return t.of if t.of is not None else self.stage.at_risk.relative_of

    def propensity(self) -> tuple[np.ndarray, np.ndarray | None]:
        """The propensity without referral terms: (p, legacy ranking weights for exact n, None
        when everyone weighs the same). The intercept and the match factors are solved here,
        and kept for `with_referral`."""
        st = self.stage
        if st.link == "noisy_or":
            leak = 0.0 if st.base is None else st.base.value
            self.lin = np.full(self.k, leak)
            return self.lin.copy(), None
        self._check_feasible()
        for _ in range(200):
            p, w = self._once()
            # an exact-n draw ranks by the uncapped product under the log link
            q = self.lin if (st.link == "log" and st.draw is not None) else p
            if not self.bins or self._matched(q):
                break
            self._rake(q)
            self.beta = None
        else:
            log.warning("stage %r: match terms did not converge in 200 raking steps", st.name)
        uniform = not st.terms and not st.shared and (st.base is None or st.base.table is None)
        return p, (None if uniform else w)

    def with_referral(self) -> np.ndarray:
        """The propensity with the referral terms added to the solved one (same intercept, same
        match factors), counting relatives in the stages they name as they stand now."""
        st = self.stage
        if st.link == "noisy_or":
            q = None
            for t in self.rel:
                f = (1.0 - t.prob) ** self.ctx.hits(t.relation, self._of(t))
                q = f if q is None else q * f
            if q is None:
                return self.lin.copy()
            leak = self.lin
            return 1.0 - (q if not np.any(leak) else (1.0 - leak) * q)
        rel = self._rel_eta()
        if rel is None:
            return self.p0
        if st.link == "log":
            with np.errstate(over="ignore"):
                return np.minimum(1.0, self.lin * np.exp(rel))
        with np.errstate(invalid="ignore"):
            return np.nan_to_num(_inverse_link(st.link, self.lin + rel), nan=0.0)

    def _once(self):
        st = self.stage
        other = self.other
        if st.link == "log":
            W = None if other is None else np.exp(other)
            F = self._match_factor()
            if F is not None:
                W = F if W is None else W * F
            if W is None:
                W = np.ones(self.k)
            p = self._solve_log(W)
            self.p0 = p
            return p, self._log_weights(W)
        eta = np.zeros(self.k) if other is None else other
        F = self._match_factor()
        if F is not None:
            with np.errstate(divide="ignore"):
                eta = eta + np.log(F)
        p = self._solve(eta)
        self.p0 = p
        return p, None

    def _log_weights(self, W):
        m = W.mean() if W.size else 1.0
        return W / m if m > 0 else W

    def _solve_log(self, W):
        b = self.stage.base
        if b is None:
            self.lin = W
        elif b.value is not None:
            self.lin = np.exp(b.value) * W
        elif b.rate is not None:
            self.lin = self._rate_log(W, b.rate)
        else:
            self.lin = np.zeros(self.k)
            for mask, r in self.strata:
                self.lin[mask] = self._rate_log(W[mask], r)
        return np.minimum(1.0, self.lin)

    def _rate_log(self, W, r):
        """The uncapped product ``c * W / mean(W)`` with ``c`` solved for the rate ``r``."""
        if W.size == 0:
            return W.astype(float)
        m = W.mean()
        if m <= 0:
            raise ValueError(f"stage {self.stage.name!r}: every person at risk has weight 0 "
                             "(no eligible value inside the match bins?)")
        w = W / m
        p = r * w
        if p.max() <= 1.0:
            return p
        if self.legacy:
            k = int((p > 1.0).sum())
            raise ValueError(
                f"stage {self.stage.name!r}: fraction times the match weight exceeds 1 for {k} "
                "people at risk. The legacy sampling capped these at 1 without re-solving (its "
                "realized rate fell short of fraction); the stage engine solves the rate on the "
                "at-risk set, so the legacy members cannot be reproduced")
        c = np.exp(_solve_shift(lambda s: np.minimum(1.0, np.exp(s) * w).mean(), r,
                                -50.0, 50.0))
        return c * w

    def _solve(self, eta):
        st = self.stage
        link, b = st.link, st.base
        if b is None:
            self.lin = eta
            return _inverse_link(link, eta)
        if b.value is not None:
            self.lin = b.value + eta
            return _inverse_link(link, self.lin)
        if self.beta is None:
            if b.rate is not None:
                self.beta = self._shift(eta, b.rate)
            else:
                self.beta = np.zeros(self.k)
                for mask, r in self.strata:
                    self.beta[mask] = self._shift(eta[mask], r)
                self.beta[self.uncovered] = -np.inf
        self.lin = self.beta + eta
        with np.errstate(invalid="ignore"):
            p = _inverse_link(link, self.lin)
        return np.nan_to_num(p, nan=0.0)

    def _shift(self, eta, r):
        if eta.size == 0:
            return 0.0
        link = self.stage.link
        fin = eta[np.isfinite(eta)]
        span = (float(fin.max() - fin.min()) if fin.size else 0.0) + 1.0
        lo = -(abs(float(fin.max())) if fin.size else 0.0) - 60.0 - span
        hi = (abs(float(fin.min())) if fin.size else 0.0) + 60.0 + span
        if link == "identity":
            lo, hi = -1.0 - (fin.max() if fin.size else 0.0), 1.0 - (fin.min() if fin.size else 0.0)
        return _solve_shift(lambda s: _inverse_link(link, s + eta).mean(), r, lo, hi)

    def _matched(self, p) -> bool:
        tot = p.sum()
        if tot <= 0:
            return True
        for k, target, ok, _ in self.bins:
            t = np.where(ok, target, 0.0)
            t = t / t.sum()
            s = np.bincount(k[k >= 0], weights=p[k >= 0], minlength=t.size)[:t.size] / tot
            if np.max(np.abs(s - t)) > 1e-9 * max(t.max(), 1e-300):
                return False
        return True

    def _rake(self, p) -> None:
        tot = p.sum()
        for b in self.bins:
            k, target, ok, dens = b
            t = np.where(ok, target, 0.0)
            t = t / t.sum()
            s = np.bincount(k[k >= 0], weights=p[k >= 0], minlength=t.size)[:t.size] / tot
            adj = np.ones_like(dens)
            pos = s > 0
            adj[pos] = t[pos] / s[pos]
            b[3] = dens * adj


class _FixedStreams:
    """Streams that hand out one given generator (`Cohort.ascertain` with an ``rng``)."""

    def __init__(self, rng):
        self._rng, self.seed = rng, None

    def get(self, name, *key):
        return self._rng


def ascertain(pop, design: Ascertainment | Mapping | str, *, seed: int | None = None,
              universe=None, streams=None, keep_propensity: bool = False, _legacy=None
              ) -> AscertainmentResult:
    """Draw a sample from ``pop`` by ``design`` (an `Ascertainment`, its dict, or a preset name).

    Parameters
    ----------
    pop : Population
    design : Ascertainment, dict or str
    seed : int, optional
        Seed of the streams (default: the population's streams).
    universe : (U,) int array, optional
        Global indices the design runs on, in order (default: everyone, in index order).
        `Cohort.ascertain` runs a design on a cohort this way.
    streams : Streams, optional
        Instead of ``seed``.
    keep_propensity : bool
        Keep each drawing stage's propensities in the result.

    Returns
    -------
    AscertainmentResult
    """
    design = _as_design(design)
    if streams is None:
        streams = Streams(seed) if seed is not None else pop.streams
    ind = pop.individuals
    N = ind.n
    U = np.arange(N, dtype=np.int64) if universe is None else np.asarray(universe, np.int64)
    # private: {"stream": name, "keys": {stage: key}} draws one number per person at risk, in
    # order (the deprecated compatibility path of cohort._legacy_sampling)
    legacy = _legacy is not None
    stream = _legacy["stream"] if legacy else design.stream
    shared = (_SharedDraws(pop, _shared_seed(streams, stream), stream)
              if any(st.shared for st in design.stages) else None)
    passed: dict = {}
    at_risk: dict = {}
    rule: dict = {}
    props: dict = {}
    solved: dict = {}
    cache: dict = {}

    def global_mask(stages) -> np.ndarray:
        g = np.zeros(N, dtype=bool)
        for s in stages:
            g[U[passed[s]]] = True
        return g

    def hits(relations, of):
        key = (relations, of)
        if key not in cache:
            g = global_mask(of)
            h = np.zeros(N, dtype=np.int64)
            for r in relations:
                h = h + _relation_hits(pop, g, r)
            cache[key] = h
        return cache[key]

    for st in design.stages:
        risk = _at_risk(pop, U, st.at_risk, passed, hits)
        at_risk[st.name] = risk
        pos = np.flatnonzero(risk)
        if st.is_filter:
            passed[st.name] = risk.copy()
            rule[st.name] = "filter"
            continue
        ctx = _Ctx(pop, U, pos, hits, stage=st.name, groups=design.groups, shared=shared)
        ev = _StageEval(st, ctx, legacy)
        key = zlib.crc32(st.name.encode())
        if legacy:
            key = _legacy["keys"].get(st.name, key)
        rng = streams.get(stream, key)
        if st.draw is None:
            rule[st.name] = "independent"
        else:
            rule[st.name] = "exact_n" if st.draw.n is not None else "quota"
        p, w = ev.propensity()
        u = None
        if st.draw is None or not legacy:
            u = (rng.random(pos.size) if legacy else rng.random(N)[U[pos]])
        if ev.rel:
            if st.self_referral:   # first pass without referral terms; its members count
                first = np.zeros(U.size, dtype=bool)
                first[pos[u < p]] = True
                passed[st.name] = first
                cache.clear()
            p = ev.with_referral()
            w = p
        if not legacy and st.link == "log" and st.draw is not None and not ev.rel:
            p = ev.lin    # exact n ranks by the propensity before the cap at 1
        solved[st.name] = {"intercept": _intercept(ev),
                           "mean_propensity": float(p.mean()) if p.size else None,
                           "expected_passed": float(p.sum()) if st.draw is None else None}
        sel = _draw(st, u, p, w, rng, legacy, pos.size, ctx)
        out = np.zeros(U.size, dtype=bool)
        out[pos[sel]] = True
        passed[st.name] = out
        cache.clear()
        if keep_propensity:
            props[st.name] = p
    member = np.zeros(U.size, dtype=bool)
    by = np.full(U.size, -1, dtype=np.int64)
    for j, s in enumerate(design.sample):
        new = passed[s] & ~member
        by[new] = j
        member |= passed[s]
    sel = np.flatnonzero(member)
    return AscertainmentResult(design=design, universe=U, members=U[sel], included_by=by[sel],
                               passed=passed, at_risk=at_risk, rule=rule, propensity=props,
                               uniforms="at_risk" if legacy else "per_person",
                               seed=getattr(streams, "seed", None), solved=solved)


def _intercept(ev):
    """The solved intercept of a drawing stage on its link's scale: the log of the mean uncapped
    product under ``log``, the shift under the other links, the passing-without-referral chance
    under ``noisy_or``; a dict by level under ``base.table``; None without a base."""
    st = ev.stage
    b = st.base
    if b is None:
        return None
    if b.value is not None:
        return float(b.value)
    if st.link == "log":
        lin, beta = np.asarray(ev.lin, dtype=float), None
        if ev.strata is not None:
            return {str(k): (float(np.log(lin[m].mean())) if m.any() and lin[m].mean() > 0
                             else None) for (m, _), k in zip(ev.strata, ev.table)}
        return float(np.log(lin.mean())) if lin.size and lin.mean() > 0 else None
    beta = ev.beta
    if beta is None:
        return None
    if ev.strata is not None:
        return {str(k): (float(np.asarray(beta)[m][0]) if m.any() else None)
                for (m, _), k in zip(ev.strata, ev.table)}
    return float(beta)


def _draw(st: Stage, u, p, w, rng, legacy: bool, k: int, ctx) -> np.ndarray:
    """Positions (into the people at risk) of those drawn."""
    d = st.draw
    if d is None:
        return np.flatnonzero(u < p)
    weights = w if legacy else p
    if d.n is not None:
        return _exact_n(np.arange(k), d.n, u, weights, rng, legacy)
    lv = ctx.levels(d.by)
    out = []
    for key, n in d.quota.items():
        grp = np.flatnonzero(lv == _level_code(d.by, key))
        sub_u = None if u is None else u[grp]
        sub_w = None if weights is None else weights[grp]
        out.append(grp[_exact_n(np.arange(grp.size), n, sub_u, sub_w, rng, legacy)])
    return np.sort(np.concatenate(out)) if out else np.zeros(0, dtype=np.int64)


def _exact_n(pos, n, u, w, rng, legacy):
    if n > pos.size:
        raise ValueError(f"cannot recruit {n} of {pos.size} eligible individuals")
    if legacy:
        pw = None if w is None else w / w.sum()
        return np.sort(rng.choice(pos, size=n, replace=False, p=pw))
    if w is None:
        keys = u
    else:
        if int((w > 0).sum()) < n:
            raise ValueError(f"cannot recruit {n}: only {int((w > 0).sum())} people at risk "
                             "have a positive propensity")
        with np.errstate(divide="ignore"):
            keys = np.where(w > 0, np.log(u) / np.where(w > 0, w, 1.0), -np.inf)
    if n == 0:
        return np.zeros(0, dtype=np.int64)
    top = np.argpartition(-keys, n - 1)[:n]
    return np.sort(pos[top])


def _at_risk(pop, U, ar: AtRisk, passed, hits) -> np.ndarray:
    ind = pop.individuals
    m = np.ones(U.size, dtype=bool)
    if ar.stage:
        s = np.zeros(U.size, dtype=bool)
        for name in ar.stage:
            s |= passed[name]
        m &= s
    if ar.birth_year is not None:
        attrs = ind.attrs
        if "birth_year" not in attrs:
            raise MissingDataError("sampling designs need birth years: call "
                                   "popstatgensim.population.assign_birth_years(pop) first")
        year = np.asarray(attrs["birth_year"])[U]
        known = np.isfinite(year)
        yob = np.floor(np.where(known, year, 0.0))
        lo, hi = ar.birth_year
        m &= known
        if lo is not None:
            m &= yob >= lo
        if hi is not None:
            m &= yob <= hi
    if ar.generation is not None:
        g = np.asarray(ind.generation)[U]
        n_gen = int(np.asarray(ind.generation).max()) + 1 if ind.n else 0
        m &= np.isin(g, [x + n_gen if x < 0 else x for x in ar.generation])
    if ar.deme is not None:
        m &= np.isin(np.asarray(ind.deme)[U], ar.deme)
    if ar.sex is not None:
        m &= np.asarray(ind.sex)[U] == _SEX[ar.sex]
    for name, (lo, hi) in ar.attribute.items():
        if name not in ind.attrs:
            raise MissingDataError(f"no attribute {name!r}; attributes: {list(ind.attrs)}")
        x = np.asarray(ind.attrs[name], dtype=float)[U]
        m &= np.isfinite(x)
        if lo is not None:
            m &= x >= lo
        if hi is not None:
            m &= x <= hi
    if ar.relative_of:
        m &= hits(ar.relations, ar.relative_of)[U] > 0
    for name in ar.excluded:
        m &= ~passed[name]
    if ar.with_parents or ar.unrelated is not None:
        from .cohort import Cohort

        c = Cohort(pop, U[m])
        if ar.with_parents:
            c = c.with_parents()[0]
        if ar.unrelated is not None:
            c = c.unrelated(ar.unrelated.max_kinship,
                            base_generation=ar.unrelated.base_generation)
        m &= np.isin(U, c.idx)
    return m
