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

**Rounds and whole units.** ``rounds: k`` repeats a referral stage in waves, each evaluated at once
against the membership at its start, with round-keyed random numbers (round 1 keeps the stage's
own). ``draw: {units: <grouping>}`` draws whole groups (sibships, couples, families, communities):
a chosen group takes in all its members at risk; the group's number is keyed by (seed, stage,
group id).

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
           "Levels", "Curve", "Match", "Values", "RelativesIn", "Shared", "Spread", "Places",
           "AscertainmentResult", "ascertain", "shared_effects", "require_per_person", "LINKS",
           "RELATIONS", "PAIR_RELATIONS", "GROUPINGS", "degree_of"]

log = logging.getLogger(__name__)

#: Links from the linear predictor to a probability.
LINKS = ("logit", "probit", "log", "identity", "noisy_or")
#: Relations a referral can count: the person's parents (counted for people whose two parents
#: are recorded), children, both (``parent_offspring``), full siblings (same two parents; a
#: co-twin is one), mates (partners in any union), half siblings, and the co-twin
#: (``twins``; ``mz_twins`` identical only, ``dz_twins`` fraternal only; `mating.Twins`).
RELATIONS = ("parents", "children", "parent_offspring", "full_siblings", "mates",
             "half_siblings", "maternal_half_siblings", "paternal_half_siblings",
             "twins", "mz_twins", "dz_twins")
#: Further relations, counted through the pairs of `population.relations` (both roles of an
#: ordered relation count: ``avuncular`` counts a person's nieces and nephews and their aunts and
#: uncles), and ``degree_<d>``: everyone within degree d (pedigree kinship at least ``2^-(d+1)``
#: through common ancestors within d + 1 generations of the younger of the two, see
#: `Pedigree.kinship_within`; so ``degree_1`` is parents, children and full siblings and
#: ``degree_2`` adds grandparents, grandchildren, half siblings, aunts, uncles, nieces and
#: nephews), see `degree_of`.
PAIR_RELATIONS = ("grandparent_grandchild", "avuncular", "half_avuncular", "first_cousins",
                  "half_first_cousins", "first_cousins_once_removed", "second_cousins",
                  "step_siblings", "parents_of_mates")
MAX_DEGREE = 6


def degree_of(relation: str) -> int | None:
    """``d`` for the relation ``"degree_<d>"`` (1 to `MAX_DEGREE`), else None."""
    if isinstance(relation, str) and relation.startswith("degree_"):
        try:
            d = int(relation[len("degree_"):])
        except ValueError:
            return None
        return d if 1 <= d <= MAX_DEGREE else None
    return None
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
        if r not in RELATIONS and r not in PAIR_RELATIONS and degree_of(r) is None:
            raise ValueError(f"unknown relation {r!r}; available: {RELATIONS}, "
                             f"{PAIR_RELATIONS} and degree_1 ... degree_{MAX_DEGREE}")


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
    """How a stage draws: independently (the default, no `Draw`), exactly ``n`` people,
    ``quota[level]`` people of each level of the variable ``by``, or **whole units**.

    ``units`` names a grouping (`GROUPINGS` but ``kinship``, or an integer-coded attribute): the
    draw is made once per group, and a chosen group takes in every member at risk. Alone, each
    group is drawn independently; with ``n``, exactly ``n`` groups are chosen. A person in several
    groups of the kind (a family of origin and one of their own, under ``nuclear_family``) is in
    when any of them is chosen; a person in none is a group of their own. The group's linear
    predictor is the mean of its members' at risk, its marginal ``rate`` is the rate of groups,
    and its random number is keyed by (seed, stage, group id)."""

    n: int | None = None
    by: str | None = None
    quota: dict[str, int] | None = None
    units: str | None = None

    def validate(self) -> None:
        if self.units is not None:
            if self.quota is not None or self.by is not None:
                raise ValueError("units takes no quota or by (optionally n groups)")
            if self.units == "kinship" or self.units in _GROUPINGS_NOT_YET:
                raise ValueError(f"cannot draw whole units by {self.units!r}")
        elif (self.n is None) == (self.quota is None):
            raise ValueError("give n, by and quota, or units")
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
#: Joins the groupings of a crossed shared effect in its label (``nuclear_family×community``).
CROSS = "\u00d7"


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

    **Two groupings at once.** ``by: [g1, g2]`` (any two of the groupings but ``kinship``, e.g.
    ``[nuclear_family, community]``) crosses them: a group is a pair of a ``g1`` group and a
    ``g2`` group, so two people share a value only when they share both (relatives share a
    family value only while they live in the same community). A person's groups are every pair of
    one of their ``g1`` groups and one of their ``g2`` groups (a group of their own standing in
    for a grouping they have none of), and the sum over the square root of their number applies
    as above. The pair is unordered: the two names are sorted when the effect is built, so
    ``[community, nuclear_family]`` and ``[nuclear_family, community]`` are one effect (same
    group ids, keys, values, record and card). The effect's label is the sorted pair joined,
    ``community×nuclear_family`` (in the default name, the record and the card). A spread on a group-level variable names the grouping whose table it reads
    (``community.cohesion``), as for one grouping, so it is never implied by ``by``.

    **Random numbers.** A group's value is a function of the seed, the design's stream, the
    effect's ``name`` and the group's id (a deme, an attribute value, the two parents of a couple
    or sibship, a person; for two groupings, the pair of the two ids) only: never of array
    positions or of which people are at risk. Adding a term or a stage leaves every other draw
    unchanged, and two effects with the same ``name`` (in different stages; they must then be by
    the same grouping) share their values, which is how one family's tendency to join enters
    several stages. ``name`` defaults to
    ``"<stage>.<label>"``.
    """

    on: str = "shared"
    by: str | tuple[str, ...]
    sd: float | Spread | None = None
    variance: float | None = None
    base_generation: int | None = None
    inbreeding: bool = True

    @classmethod
    def from_dict(cls, data, *, _loc=None):
        return super(Term, cls).from_dict(_yaml_on(data), _loc=_loc)

    def validate(self) -> None:
        by = _names(self.by)
        if len(by) == 1:   # a one-element list is the grouping itself (same name and digest)
            _set(self, "by", by[0])
        elif len(by) > 2:
            raise ValueError(f"a shared effect is by one grouping or a pair, got {list(by)}")
        else:   # a pair is unordered: store it sorted, so both spellings are one effect
            _set(self, "by", tuple(sorted(by)))
        if not by or not all(by):
            raise ValueError("a shared effect needs by=")
        for b in by:
            if b in _GROUPINGS_NOT_YET:
                raise ValueError(f"grouping {b!r} is not supported yet; available: "
                                 f"{GROUPINGS} or an integer-coded attribute")
        if len(by) == 2:
            if "kinship" in by:
                raise ValueError("kinship is not a grouping into groups; it cannot be crossed "
                                 f"with another (by: {list(by)})")
            if by[0] == by[1] or set(by) == {"community", "deme"}:
                raise ValueError(f"the two groupings of a shared effect must differ, got "
                                 f"{list(by)}")
            if any(CROSS in b for b in by):
                raise ValueError(f"a grouping's name cannot contain {CROSS!r}")
        if (self.sd is None) == (self.variance is None):
            raise ValueError("a shared effect takes sd or variance")
        if self.variance is not None and self.variance < 0:
            raise ValueError(f"variance must be >= 0, got {self.variance}")
        if isinstance(self.sd, float) and self.sd < 0:
            raise ValueError(f"sd must be >= 0, got {self.sd}")
        if self.by != "kinship" and (self.base_generation is not None or not self.inbreeding):
            raise ValueError("base_generation and inbreeding are options of by: kinship")

    @property
    def groupings(self) -> tuple[str, ...]:
        """The grouping, or the two crossed groupings, sorted (the order written is not kept)."""
        return _names(self.by)

    @property
    def label(self) -> str:
        """``by`` as written in names, the record and the card: ``g`` or ``g1×g2``."""
        return CROSS.join(self.groupings)

    def key(self, stage: str) -> str:
        """The name that keys this effect's random numbers."""
        return self.name if self.name else f"{stage}.{self.label}"

    def spread(self, ctx) -> np.ndarray | float:
        if self.variance is not None:
            return float(np.sqrt(self.variance))
        if isinstance(self.sd, Spread):
            s = np.asarray(self.sd.value(ctx), dtype=float)
            bad = ~(s >= 0)
            if bad.any():
                raise ValueError(f"the sd of shared effect {self.label!r} is negative or undefined "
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
    rounds : int, optional
        Repeat a referral stage this many times (a cascade of waves). Round ``r`` evaluates
        everyone at risk against the membership at the start of the round, all at once (so the
        order of people never matters), then adds those it draws; the stage's own name in
        ``relative_of``, ``of`` or ``stage`` means the members of earlier rounds. Round 1 uses
        the stage's random numbers as they would be without ``rounds``, round ``r`` its own, so
        adding a round leaves the earlier rounds as they were. A person passes at most once.
        Without ``rounds``, a stage that names itself in ``of`` runs the two passes above.
    """

    name: str
    at_risk: AtRisk = field(default_factory=AtRisk)
    link: Literal["logit", "probit", "log", "identity", "noisy_or"] = "logit"
    base: Base | None = None
    terms: tuple[Term, ...] = ()
    shared: tuple[Shared, ...] = ()
    draw: Draw | None = None
    rounds: int | None = None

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
        return self.rounds is None and any(
            isinstance(t, RelativesIn) and t.of and self.name in t.of for t in self.terms)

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
        if self.rounds is not None:
            if self.rounds < 1:
                raise ValueError(f"rounds must be >= 1, got {self.rounds}")
            if not rel and not self.at_risk.relative_of:
                raise ValueError("rounds repeats a referral stage: give relatives_in terms or "
                                 "at_risk.relative_of")
            if self.draw is not None and self.draw.units is None:
                raise ValueError("a stage with rounds draws independently or by units, not an "
                                 "exact n or quotas")
            if self.draw is not None and self.draw.n is not None:
                raise ValueError("a stage with rounds cannot draw an exact number of units")
        if self.draw is not None and self.draw.units is not None:
            if self.link == "noisy_or":
                raise ValueError("whole-unit draws need a logit, probit, log or identity link "
                                 "(a noisy_or has no linear predictor to average over a unit)")
            if any(isinstance(t, Match) for t in self.terms):
                raise ValueError("match terms cannot go with a whole-unit draw")
            if self.base is not None and self.base.table is not None:
                raise ValueError("base: {by, table} cannot go with a whole-unit draw")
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


class Places(Spec):
    """Named points on the population's map (assessment centers, say), and which position of a
    person they are measured from.

    A design's ``places: {<name>: Places}`` gives every person of the universe two variables:
    ``<name>``, the position in ``points`` of the nearest point (an integer-coded grouping, so a
    table, a shared effect or a ``by`` can be per point), and ``<name>_distance``, the distance to
    it, in the map's units. Filters, terms and groupings read them like attributes:
    ``at_risk: {attribute: {center_distance: [null, 40.2]}}`` keeps those within reach.

    Where people live when recruited, after any later move, is a property of the population
    (`Structure.later_move`): ``at="residence"`` reads it, so every design drawn from one
    population sees the same residences.

    Parameters
    ----------
    points : dict
        Name -> ``[x, y]``, in the order the codes ``0, 1, ...`` follow.
    at : {"home", "birth", "residence"}
        The person's position (`Population.positions`): where they live as adults, where they
        were born, or where they live later, after the population's later moves.
    """

    points: dict[str, tuple[float, float]]
    at: Literal["home", "birth", "residence"] = "home"

    def validate(self) -> None:
        if not self.points:
            raise ValueError("places need at least one point")
        for k, xy in self.points.items():
            if not all(np.isfinite(v) for v in xy):
                raise ValueError(f"point {k!r} must have finite coordinates")

    def nearest(self, xy: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """(code of the nearest point, distance to it) of each position (NaN code and distance
        where the position is unknown)."""
        P = np.array(list(self.points.values()), dtype=np.float64)
        xy = np.asarray(xy, dtype=np.float64)
        code = np.full(xy.shape[0], np.nan)
        dist = np.full(xy.shape[0], np.nan)
        ok = np.flatnonzero(np.isfinite(xy).all(axis=1))
        for a in range(0, ok.size, 1 << 18):
            sel = ok[a:a + (1 << 18)]
            d = np.sqrt(((xy[sel, None, :] - P[None, :, :]) ** 2).sum(-1))
            j = d.argmin(axis=1)
            code[sel] = j
            dist[sel] = d[np.arange(sel.size), j]
        return code, dist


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
        level. They are part of the design, so of its digest. A variable the design does not
        define is read from the population's group tables (`Population.group_tables`, the
        structure's ``groups``) when the design runs; the result names each variable's source
        and its digest covers the values read from the population.
    places : dict, optional
        Name -> `Places`: points on the map, giving each person the variables ``<name>`` (the
        nearest point) and ``<name>_distance``.
    """

    name: str = "custom"
    stages: tuple[Stage, ...]
    sample: str | tuple[str, ...] | None = None
    stream: str = "ascertainment"
    targets: str | None = None
    groups: dict[str, dict[str, dict[str, float]]] = field(default_factory=dict)
    places: dict[str, Places] = field(default_factory=dict)

    def _dump(self, loc: str) -> dict:
        out = super()._dump(loc)
        if not self.places:     # a design without places keeps the dict (and digest) it had
            del out["places"]
        return out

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
                # a table not in the design is read from the population when the design runs
                if tab is not None and any(not 0.0 <= v <= 1.0 for v in tab.values()):
                    raise ValueError(f"stage {s.name!r}: base table groups[{b.by!r}]"
                                     f"[{b.table!r}] must hold rates in [0, 1]")
            own_ok = s.name if s.rounds is not None else None
            for r in s.at_risk.references():
                if r not in seen and r != own_ok:
                    raise ValueError(f"stage {s.name!r}: at_risk names {r!r}, which is not an "
                                     f"earlier stage")
            for t in s.terms:
                if isinstance(t, RelativesIn):
                    for r in t.of or ():
                        if r not in seen and r != s.name:
                            raise ValueError(f"stage {s.name!r}: relatives_in of {r!r}, which "
                                             "is neither an earlier stage nor this one")
            seen.add(s.name)
        for name in self.places:
            if name in GROUPINGS or name in VARIABLES or name == "kinship":
                raise ValueError(f"places: {name!r} is a reserved name")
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
    """The ``<grouping>.<variable>`` names a stage's terms, spreads and base table read."""
    out = []
    b = stage.base
    if b is not None and isinstance(b.table, str):
        out.append(f"{b.by}.{b.table}")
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
        record (`cohort.ascertainment_record`). A stage drawn by whole units adds ``units``,
        ``units_passed`` and ``mean_unit_propensity`` (its propensity is then each person's
        chance that one of their units is chosen); a stage with ``rounds`` adds ``rounds``, a
        list of per-round dicts of the same fields with ``round``, ``at_risk`` and ``passed``.
    round_of : dict of str -> (U,) int16
        For each stage with ``rounds``: the round in which each person passed, 0 for no round.
    group_sources : dict
        ``"<grouping>.<variable>"`` -> ``{"source": "design" | "population", "values": {...}}``
        for every group-level variable the stages read.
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
    round_of: dict = dc_field(default_factory=dict)
    group_sources: dict = dc_field(default_factory=dict)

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
        """The design's `Ascertainment.digest`; when the design read group tables from the
        population, the SHA-256 of the design together with the values read (`group_sources`)."""
        read = {k: v for k, v in self.group_sources.items() if v["source"] == "population"}
        if not read:
            return self.design.digest()
        text = json.dumps({"design": self.design.to_dict(), "population_groups": read},
                          sort_keys=True, separators=(",", ":"))
        return hashlib.sha256(text.encode()).hexdigest()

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
        return self._hits(tuple(relations), tuple(of), self.idx)[self.idx]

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


def _resolve_groups(design: "Ascertainment", pop) -> tuple[dict, dict]:
    """The group tables the stages read: the design's, then the population's
    (`Population.group_tables`) for variables the design does not define. Returns the merged
    tables and, per ``<grouping>.<variable>`` read, its source and values."""
    own = design.groups
    popt = pop.group_tables() if hasattr(pop, "group_tables") else {}
    merged = {g: dict(t) for g, t in own.items()}
    sources: dict = {}
    for st in design.stages:
        for on in _group_refs(st):
            g, _, var = on.partition(".")
            if var in own.get(g, {}):
                sources[on] = {"source": "design", "values": dict(own[g][var])}
                continue
            tab = popt.get(g, {}).get(var)
            if tab is None:
                raise ValueError(f"stage {st.name!r}: {on!r} names a group-level variable that "
                                 f"neither the design's groups ({design._group_vars()}) nor the "
                                 "population's group tables "
                                 f"({[f'{a}.{b}' for a, t in popt.items() for b in t]}) define")
            tab = {str(k): float(v) for k, v in tab.items()}
            b = st.base
            if (b is not None and b.table == var and b.by == g
                    and any(not 0.0 <= v <= 1.0 for v in tab.values())):
                raise ValueError(f"stage {st.name!r}: base table {on!r} (from the population) "
                                 "must hold rates in [0, 1]")
            merged.setdefault(g, {})[var] = tab
            sources[on] = {"source": "population", "values": tab}
    return merged, sources


def _place_columns(pop, places: dict, U: np.ndarray) -> dict:
    """The variables of a design's places, as population-sized columns (NaN outside ``U``)."""
    N = pop.individuals.n
    out: dict = {}
    for name, pl in places.items():
        code = np.full(N, np.nan)
        dist = np.full(N, np.nan)
        if not hasattr(pop, "positions"):
            raise MissingDataError("places need a population with positions (a structure with "
                                   "coordinates)")
        c, d = pl.nearest(pop.positions(U, at=pl.at))
        code[U], dist[U] = c, d
        out[name] = code
        out[f"{name}_distance"] = dist
    return out


class _IndividualsView:
    """An `Individuals` table with extra (read-only) attribute columns."""

    def __init__(self, ind, extra: dict):
        self._ind, self._extra = ind, extra

    def __getattr__(self, name):
        return getattr(self._ind, name)

    @property
    def attrs(self) -> dict:
        return {**self._ind.attrs, **self._extra}


class _PopView:
    """A population whose individuals carry a design's derived columns (places)."""

    def __init__(self, pop, extra: dict):
        self._pop = pop
        self.individuals = _IndividualsView(pop.individuals, extra)

    def __getattr__(self, name):
        return getattr(self._pop, name)


def _base_pop(pop):
    return pop._pop if isinstance(pop, _PopView) else pop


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


def _keyed_uniform(root: int, ids: np.ndarray) -> np.ndarray:
    """A uniform in (0, 1) per row of ``ids`` ((m, 3) int64), a function of ``root`` and the row."""
    h = np.full(ids.shape[0], np.uint64(root), dtype=np.uint64)
    for j in range(ids.shape[1]):
        h = _mix64(h ^ ids[:, j].astype(np.int64).astype(np.uint64))
    return ((h >> np.uint64(11)).astype(np.float64) + 0.5) * 2.0 ** -53


class _Units:
    """The groups ("units") of a kind among the people at risk, for a whole-unit draw: every
    person at risk is in at least one (a person in none is a group of their own)."""

    def __init__(self, pop, idx: np.ndarray, by: str):
        k = idx.size
        pos, ids = _memberships_or_alone(pop, idx, by)
        if pos.size:
            self.ids, inv = np.unique(ids, axis=0, return_inverse=True)
            self.inv = np.asarray(inv).reshape(-1)
        else:
            self.ids, self.inv = np.zeros((0, 3), dtype=np.int64), np.zeros(0, dtype=np.int64)
        self.pos, self.k, self.n = pos, k, self.ids.shape[0]
        self.size = np.bincount(self.inv, minlength=self.n)

    def mean(self, x: np.ndarray) -> np.ndarray:
        """The mean of a per-person array over each unit's members at risk."""
        return np.bincount(self.inv, weights=np.asarray(x, dtype=float)[self.pos],
                           minlength=self.n) / np.maximum(self.size, 1)

    def persons(self, chosen: np.ndarray) -> np.ndarray:
        """Positions (among the people at risk) of everyone in a chosen unit."""
        return np.unique(self.pos[chosen[self.inv]])

    def person_prob(self, p: np.ndarray) -> np.ndarray:
        """Each person's chance that one of their units is chosen, given independent units."""
        with np.errstate(divide="ignore"):
            lg = np.log1p(-np.minimum(p, 1.0))
        tot = np.bincount(self.pos, weights=lg[self.inv], minlength=self.k)
        return 1.0 - np.exp(tot)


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
    if len(pos) == 1:   # at most one row per person, in order: already what unique would give
        return pos[0], np.asarray(ids[0], dtype=np.int64)
    pos = np.concatenate(pos) if pos else np.zeros(0, dtype=np.int64)
    ids = np.concatenate(ids) if ids else np.zeros((0, 3), dtype=np.int64)
    if pos.size:   # one row per person and group (a couple with several union rows)
        rows = np.unique(np.column_stack([pos, ids]), axis=0)
        pos, ids = rows[:, 0], rows[:, 1:]
    return pos, ids


def _memberships_or_alone(pop, idx, by: str) -> tuple[np.ndarray, np.ndarray]:
    """`_memberships`, with a group of their own (``_PERSON``) for everyone in no group."""
    pos, ids = _memberships(pop, idx, by)
    alone = np.flatnonzero(np.bincount(pos, minlength=idx.size) == 0)
    if alone.size:
        pos = np.concatenate([pos, alone])
        ids = np.vstack([ids, np.column_stack([np.full(alone.size, _PERSON), idx[alone],
                                               np.zeros(alone.size, dtype=np.int64)])])
    return pos, ids


def _crossed_memberships(pop, idx, by: tuple[str, str]) -> tuple[np.ndarray, np.ndarray]:
    """(positions into idx, (m, 6) int64 group ids) of every person's crossed groups: each pair
    of one of their groups of ``by[0]`` and one of ``by[1]`` (a group of their own standing in
    for a grouping they have none of), the two ids side by side."""
    k = idx.size
    p1, i1 = _memberships_or_alone(pop, idx, by[0])
    p2, i2 = _memberships_or_alone(pop, idx, by[1])
    o1, o2 = np.argsort(p1, kind="stable"), np.argsort(p2, kind="stable")
    p1, i1, p2, i2 = p1[o1], i1[o1], p2[o2], i2[o2]
    c2 = np.bincount(p2, minlength=k)
    start2 = np.cumsum(c2) - c2
    rep = c2[p1]                       # each g1 row meets every g2 row of the same person
    off = np.arange(rep.sum()) - np.repeat(np.cumsum(rep) - rep, rep)
    pos = np.repeat(p1, rep)
    ids = np.hstack([np.repeat(i1, rep, axis=0), i2[np.repeat(start2[p1], rep) + off]])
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
        by = effect.groupings
        if len(by) == 2:   # everyone is in at least one crossed group
            pos, ids = _crossed_memberships(self.pop, idx, by)
        else:
            pos, ids = _memberships(self.pop, idx, by[0])
        z = _keyed_normal(root, *ids.T)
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
    ``3/4 - F_parent/4``). Each person's deviation is keyed by (root, person). A second identical
    twin takes its co-twin's value (`Pedigree.mz_alias`), so their covariance is ``1 + F``."""
    ind = pop.individuals
    N = ind.n
    mo, fa = np.asarray(ind.mother), np.asarray(ind.father)
    gen = np.asarray(ind.generation)
    z = _keyed_normal(root, np.full(N, _PERSON), np.arange(N), np.zeros(N, dtype=np.int64))
    founder = (mo < 0) & (fa < 0)
    if base_generation is not None:
        founder |= gen <= base_generation
    alias = pop.pedigree.mz_alias        # None without identical twins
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
        if alias is not None:
            # identical twins have one genome: a second twin takes its co-twin's value (#12)
            tw = sl[alias[sl] != sl]
            a[tw] = a[alias[tw]]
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


def _pair_adjacency(pop, relation: str, universe: np.ndarray):
    """Symmetric 0/1 sparse matrix (positions in ``universe``) of the pairs of a named pair
    relation among the universe (`population.relations.enumerate_relation`)."""
    import scipy.sparse as sp
    from ..population.relations import enumerate_relation

    U = np.asarray(universe, np.int64)
    k = U.size
    pairs = enumerate_relation(pop.pedigree, relation, U)
    pos = np.full(pop.individuals.n, -1, dtype=np.int64)
    pos[U] = np.arange(k)
    r, c = (pos[pairs[:, 0]], pos[pairs[:, 1]]) if len(pairs) else (
        np.zeros(0, np.int64), np.zeros(0, np.int64))
    a = sp.coo_matrix((np.ones(r.size), (r, c)), shape=(k, k)).tocsr()
    a = ((a + a.T) > 0).astype(np.float64)
    a.setdiag(0)
    a.eliminate_zeros()
    return a


def _degree_hits(pop, members: np.ndarray, d: int, rows: np.ndarray, universe: np.ndarray
                 ) -> np.ndarray:
    """(rows.size,) int64: for each of ``rows`` (global indices), how many members of the
    universe (``members`` a global bool mask) other than itself have pedigree kinship at least
    ``2^-(d+1)`` with it, counting common ancestors within ``d + 1`` generations of the younger
    of the two (`Pedigree.kinship_matrix_within`). Only the rows asked for are computed, against
    the members only."""
    cols = universe[members[universe]]
    if not rows.size or not cols.size:
        return np.zeros(rows.size, dtype=np.int64)
    thr = 2.0 ** -(d + 1) * (1 - 1e-9)
    phi = pop.pedigree.kinship_matrix_within(rows, cols, depth=d + 1, min_kinship=thr).tocoo()
    off = rows[phi.row] != cols[phi.col]
    return np.bincount(phi.row[off], minlength=rows.size).astype(np.int64)


def _relation_hits(pop, members: np.ndarray, relation: str, universe=None, cache=None,
                   rows=None) -> np.ndarray:
    """(N,) int64: for every individual, how many of ``members`` (a global bool mask) are its
    ``relation``. ``degree_<d>`` and the pair relations are counted among ``universe`` only
    (default: everyone), and the pair relations' matrices kept in ``cache`` (a dict) when given.
    ``degree_<d>`` is computed only for ``rows`` (global indices within the universe; default
    the universe) and is 0 elsewhere."""
    ind = pop.individuals
    d = degree_of(relation)
    if d is not None:
        U = np.arange(ind.n, dtype=np.int64) if universe is None else np.asarray(universe)
        R = U if rows is None else np.asarray(rows, dtype=np.int64)
        h = np.zeros(ind.n, dtype=np.int64)
        h[R] = _degree_hits(pop, members, d, R, U)
        return h
    if relation in PAIR_RELATIONS:
        U = np.arange(ind.n, dtype=np.int64) if universe is None else np.asarray(universe)
        key = (relation, U.size, int(U[0]) if U.size else -1, int(U[-1]) if U.size else -1)
        if cache is not None and key in cache:
            a = cache[key]
        else:
            a = _pair_adjacency(pop, relation, U)
            if cache is not None:
                cache[key] = a
        h = np.zeros(ind.n, dtype=np.int64)
        h[U] = np.rint(a @ members[U].astype(np.float64)).astype(np.int64)
        return h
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
    if relation in ("half_siblings", "maternal_half_siblings", "paternal_half_siblings"):
        # exactly one parent in common, both couples complete (as population.relatives)
        full = _relation_hits(pop, members, "full_siblings")
        out = np.zeros(n, dtype=np.int64)
        for par, name in ((mo, "maternal_half_siblings"), (fa, "paternal_half_siblings")):
            if relation not in (name, "half_siblings"):
                continue
            key = par[child]
            per = np.bincount(key, weights=is_m[child], minlength=n)
            out[child] += per.astype(np.int64)[key] - is_m[child] - full[child]
        return out
    if relation in ("twins", "mz_twins", "dz_twins"):
        from ..mating.twins import twin_columns

        h = np.zeros(n, dtype=np.int64)
        tw = twin_columns(ind)
        if tw is None:
            return h
        co, mz = tw
        sel = co >= 0
        if relation != "twins":
            sel &= mz == (1 if relation == "mz_twins" else 0)
        who = np.flatnonzero(sel)
        h[who] = is_m[co[who]].astype(np.int64)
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

    def __init__(self, stage: Stage, ctx: _Ctx, legacy: bool, units: "_Units | None" = None):
        self.stage, self.ctx, self.legacy = stage, ctx, legacy
        self.units = units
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
        if units is not None:   # the propensity is that of a unit: the mean over its members
            if self.other is not None:
                self.other = units.mean(self.other)
            self.k = units.n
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
        if out is not None and self.units is not None:
            out = self.units.mean(out)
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
            gap = self._match_gap(q)
            if gap > 1e-3:
                raise ValueError(f"stage {st.name!r}: match terms did not converge in 200 raking "
                                 f"steps (a bin's share is {gap:.3g} off its target)")
            log.warning("stage %r: match terms did not converge in 200 raking steps (largest "
                        "share gap %.3g)", st.name, gap)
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

    def _match_gap(self, p) -> float:
        """Largest absolute gap between a bin's share of ``p`` and its target."""
        tot = p.sum()
        gap = 0.0
        if tot <= 0:
            return gap
        for k, target, ok, _ in self.bins:
            t = np.where(ok, target, 0.0)
            t = t / t.sum()
            s = np.bincount(k[k >= 0], weights=p[k >= 0], minlength=t.size)[:t.size] / tot
            gap = max(gap, float(np.max(np.abs(s - t))))
        return gap

    def _gain(self, p):
        """Per person ``d p / d log F`` (F a match factor) where it can exceed ``p`` (probit), else
        None: the raking step of a bin is damped by its mean gain over ``p``
        (`_rake`). Under log and logit links the gain is at most ``p``, so the step is the plain
        ratio."""
        link = self.stage.link
        if link == "probit":
            lin = np.asarray(self.lin, dtype=np.float64)
            with np.errstate(invalid="ignore", over="ignore"):
                g = np.exp(-0.5 * lin * lin) / np.sqrt(2.0 * np.pi)
            return np.nan_to_num(g, nan=0.0)
        return None

    def _rake(self, p) -> None:
        """One raking step: each bin's factor times ``(t / s)^(1 / max(1, gain))``, with ``gain``
        the bin's ``sum(d p / d log F) / sum(p)``. Under the probit link the plain ratio
        (``gain`` taken as 1) diverges at rates below about 6% (the inverse Mills ratio exceeds
        2); the damping keeps every step a Newton step at most (audit batch 5, #1)."""
        tot = p.sum()
        gain = self._gain(p)
        for b in self.bins:
            k, target, ok, dens = b
            t = np.where(ok, target, 0.0)
            t = t / t.sum()
            s = np.bincount(k[k >= 0], weights=p[k >= 0], minlength=t.size)[:t.size] / tot
            adj = np.ones_like(dens)
            pos = s > 0
            if gain is None:
                adj[pos] = t[pos] / s[pos]
            else:
                mass = np.bincount(k[k >= 0], weights=p[k >= 0], minlength=t.size)[:t.size]
                dg = np.bincount(k[k >= 0], weights=gain[k >= 0], minlength=t.size)[:t.size]
                damp = np.ones_like(mass)
                ok_m = pos & (mass > 0)
                damp[ok_m] = np.maximum(1.0, dg[ok_m] / mass[ok_m])
                with np.errstate(divide="ignore"):
                    adj[pos] = np.exp(np.log(t[pos] / s[pos]) / damp[pos])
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
    N = pop.individuals.n
    U = np.arange(N, dtype=np.int64) if universe is None else np.asarray(universe, np.int64)
    groups, group_sources = _resolve_groups(design, pop)
    if design.places:
        pop = _PopView(pop, _place_columns(pop, design.places, U))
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
    rounds_of: dict = {}
    cache: dict = {}
    adj: dict = {}

    def global_mask(stages) -> np.ndarray:
        g = np.zeros(N, dtype=bool)
        for s in stages:
            g[U[passed[s]]] = True
        return g

    def hits(relations, of, rows=None):
        """(N,) counts of relatives among the members of ``of``, valid at ``rows`` (global
        indices; default the universe): ``degree_<d>`` is computed only for rows not yet done."""
        key = (relations, of)
        if key not in cache:
            cache[key] = (np.zeros(N, dtype=np.int64), np.zeros(N, dtype=bool))
        h, done = cache[key]
        want = U if rows is None else np.asarray(rows, dtype=np.int64)
        miss = want[~done[want]]
        if miss.size:
            g = global_mask(of)
            for r in relations:
                h[miss] += _relation_hits(pop, g, r, U, adj, rows=miss)[miss]
            done[miss] = True
        return h

    def run_round(st, rd, risk):
        """One round of a stage: (newly passed over the universe, rule, propensity of the people
        at risk or None, solved dict)."""
        pos = np.flatnonzero(risk)
        if st.is_filter:
            return risk.copy(), "filter", None, None
        ctx = _Ctx(pop, U, pos, hits, stage=st.name, groups=groups, shared=shared)
        by_units = st.draw is not None and st.draw.units is not None
        units = _Units(pop, ctx.idx, st.draw.units) if by_units else None
        ev = _StageEval(st, ctx, legacy, units)
        rkey = st.name if rd == 1 else f"{st.name}\x00round{rd}"
        key = zlib.crc32(rkey.encode())
        if legacy:
            key = _legacy["keys"].get(st.name, key)
        rng = streams.get(stream, key)
        if st.draw is None:
            rule = "independent"
        elif by_units:
            rule = "units" if st.draw.n is None else "units_exact_n"
        else:
            rule = "exact_n" if st.draw.n is not None else "quota"
        p, w = ev.propensity()
        u = None
        if by_units:
            u = _keyed_uniform(_root(_shared_seed(streams, stream), stream, f"unit:{rkey}"),
                               units.ids)
        elif st.draw is None or not legacy:
            u = rng.random(pos.size) if legacy else _indexed_uniforms(rng, N, U[pos])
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
        out = np.zeros(U.size, dtype=bool)
        if by_units:
            chosen = (u < p) if st.draw.n is None else _exact_n(
                np.arange(units.n), st.draw.n, u, p, rng, False)
            if st.draw.n is not None:
                m = np.zeros(units.n, dtype=bool)
                m[chosen] = True
                chosen = m
            out[pos[units.persons(chosen)]] = True
            pp = units.person_prob(p)
            info = {"intercept": _intercept(ev), "mean_propensity": float(pp.mean()),
                    "expected_passed": float(pp.sum()) if st.draw.n is None else None,
                    "units": int(units.n), "units_passed": int(chosen.sum()),
                    "mean_unit_propensity": float(p.mean())}
            return out, rule, pp, info
        info = {"intercept": _intercept(ev),
                "mean_propensity": float(p.mean()) if p.size else None,
                "expected_passed": float(p.sum()) if st.draw is None else None}
        sel = _draw(st, u, p, w, rng, legacy, pos.size, ctx)
        out[pos[sel]] = True
        return out, rule, p, info

    for st in design.stages:
        if st.rounds is not None:
            passed[st.name] = np.zeros(U.size, dtype=bool)
        total_risk = np.zeros(U.size, dtype=bool)
        round_of = np.zeros(U.size, dtype=np.int16)
        infos: list = []
        last_p = np.full(U.size, np.nan)
        for rd in range(1, (st.rounds or 1) + 1):
            risk = _at_risk(pop, U, st.at_risk, passed, hits)
            if st.rounds is not None:
                risk &= ~passed[st.name]   # a person passes at most once
            total_risk |= risk
            new, rule_, p, info = run_round(st, rd, risk)
            if rd == 1:
                rule[st.name] = rule_
                at_risk[st.name] = risk
            if st.rounds is None:
                passed[st.name] = new
                at_risk[st.name] = risk
            else:
                round_of[new] = rd
                passed[st.name] = passed[st.name] | new
                at_risk[st.name] = total_risk
                infos.append({"round": rd, "at_risk": int(risk.sum()), "passed": int(new.sum()),
                              **(info or {})})
            cache.clear()
            if info is not None:
                if st.rounds is None:
                    solved[st.name] = info
                if keep_propensity:
                    if st.rounds is None:
                        props[st.name] = p
                    else:   # the latest round's propensity of everyone ever at risk
                        last_p[risk] = p
        if st.rounds is not None:
            rounds_of[st.name] = round_of
            if keep_propensity and not st.is_filter:
                props[st.name] = last_p[total_risk]
            if not st.is_filter:
                ic = {f"round {i['round']}": i["intercept"] for i in infos
                      if i.get("intercept") is not None}
                ep = [i["expected_passed"] for i in infos]
                solved[st.name] = {
                    "intercept": ic or None, "mean_propensity": None,
                    "expected_passed": (None if any(e is None for e in ep) else float(sum(ep))),
                    "rounds": infos}
            else:
                solved[st.name] = {"rounds": infos}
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
                               seed=getattr(streams, "seed", None), solved=solved,
                               round_of=rounds_of, group_sources=group_sources)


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


def _indexed_uniforms(rng: np.random.Generator, n: int, idx: np.ndarray) -> np.ndarray:
    """Bit-identical to ``rng.random(n)[idx]`` (including post-call ``rng`` state), advancing
    PCG64 to ``[idx.min(), idx.max()]`` so only the active span is drawn."""
    bg = rng.bit_generator
    can_advance = (isinstance(bg, (np.random.PCG64, np.random.PCG64DXSM))
                   and not bg.state["has_uint32"])
    if idx.size == 0:
        if can_advance:
            if n:
                bg.advance(int(n))
            return np.empty(0, dtype=np.float64)
        rng.random(n)
        return np.empty(0, dtype=np.float64)
    if can_advance:
        lo = int(idx.min())
        hi = int(idx.max())
        if lo > 0 or hi < n - 1:
            if lo:
                bg.advance(lo)
            u = rng.random(hi - lo + 1)[idx - lo]
            rem = int(n) - 1 - hi
            if rem:
                bg.advance(rem)
            return u
    return rng.random(n)[idx]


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
        m &= hits(ar.relations, ar.relative_of, U[m])[U] > 0
    for name in ar.excluded:
        m &= ~passed[name]
    if ar.with_parents or ar.unrelated is not None:
        from .cohort import Cohort

        c = Cohort(_base_pop(pop), U[m])
        if ar.with_parents:
            c = c.with_parents()[0]
        if ar.unrelated is not None:
            c = c.unrelated(ar.unrelated.max_kinship,
                            base_generation=ar.unrelated.base_generation)
        m &= np.isin(U, c.idx)
    return m
