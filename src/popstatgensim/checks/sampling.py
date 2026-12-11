"""Sampling statements: predicates read off an ascertainment design, alone or with its population.

A design in the stage language (`cohort.ascertainment`) says how a sample is drawn, and so which
of the statements inference relies on hold for it (``notes/ascertainment_design.md`` of the
coordination layer, section 3.1; profiles design, section 4.4). The statements that can be
**read off** the specification are predicates here, registered with the structural predicates
(`checks.predicates.named`) and evaluated like them on a study spec: the design is the
``ascertain`` of a cohort, ``study["cohorts"][<cohort>]["ascertain"]`` (the canonical design dict
`study.CohortSpec` keeps), and the population is ``study["population"]``.

**The names are provisional** (D-0120, Q7 (a) of the profiles design): they follow the note's
proposal as revised by D-0131 and will be renamed when psgw's sampling boxes are agreed (F-0).

Two families:

* ``ascertainment.<statement>``: the design alone. ``holds`` means the design guarantees the
  statement **on every population**; ``violated`` means it does not. A design that reads a
  variable which carries the genotype or ancestry in *some* populations (a trait, a deme, a
  place on the map) is violated here, with a reason saying the joint statement decides;
* ``joint.<statement>``: the design with the population it is drawn from (the pair of a simulation
  profile). A variable that carries nothing in this population (a deme in a panmictic population,
  a trait with no genetic part) no longer breaks the statement.

| predicate | statement (provisional name) |
|---|---|
| ``ascertainment.uniform`` | everyone eligible has the same chance, drawn independently |
| ``ascertainment.relatedness`` | relatives are included at random, enriched or depleted, against uniform sampling |
| ``ascertainment.ignorable_genotype``, ``joint.ignorable_genotype`` | whether a relative is missing does not depend on that relative's genotype |
| ``ascertainment.no_selection_on_segregation``, ``joint.no_selection_on_segregation`` | given the parents, a child's inclusion does not depend on the alleles it received |
| ``ascertainment.no_structure.broad``, ``joint.no_structure.broad`` | inclusion does not depend on broad-scale structure (deme, ancestry, region or place, traits that differ between demes) |
| ``ascertainment.no_structure.fine``, ``joint.no_structure.fine`` | inclusion does not take people of the same family lineage more often than uniform sampling would |
| ``joint.ignorable_phenotype`` (``trait=``) | inclusion does not depend on the trait, or on anything correlated with it |

Structure has two scales (D-0131): **broad** is what PCs capture (demes, ancestry, regions);
**fine** is family lineages (dynastic effects are fine-scale stratification). Relatedness is a
separate axis.

Every predicate takes ``cohort=`` (the cohort's name; may be omitted when the study has one
cohort). Rules, all read from the specification:

* filters on birth year, sex and generation define who is eligible; they are taken as carrying
  no genotype (the simulator has no sex chromosomes);
* an exact ``n`` (or a quota) draws without replacement: the fixed total is not counted as
  dependence between inclusions;
* a term or shared effect of zero strength (slope, levels, probability, log-odds, sd or variance
  all 0) is inert and ignored;
* a ``values`` term (a value per person) and an attribute the design does not explain are
  unknown, so they break every statement except ``relatedness``;
* the cohort's ``unrelated`` and ``with_parents`` subsets (`Cohort.unrelated`,
  `Cohort.with_parents`) are analysis steps, not sampling, and are not read (D-0131 and its
  follow-up of 2026-12-10); in particular ``with_parents`` no longer breaks ``uniform``. A
  stage's ``at_risk.unrelated`` and ``at_risk.with_parents`` are part of the design and are
  read.

**Relatives.** The mechanisms that act on relatives: family referral (``relative_of``,
``relatives_in``, ``rounds``), a shared effect or a whole-unit draw by couple, sibship or nuclear
family, and a kinship-proportional liability (``shared: {by: kinship}``). Each takes people of the
same lineage together more often than uniform sampling would, so it breaks ``no_structure.fine``
and makes ``relatedness`` *enriched*; they are not counted against the genotype, segregation or
broad statements, which read people's values, except that the kinship liability also breaks
``ignorable_genotype`` (relatives' inclusions are correlated like their genotypes; it is simulated
down the pedigree independently of the alleles transmitted, so it does not break
``no_selection_on_segregation``).

**Relatedness** is a value outcome (`Outcome.value`): ``at_random`` (verdict ``holds``),
``enriched`` or ``depleted`` (verdict ``violated``), read against uniform sampling of the same size
from the same eligible population (the matched null, D-0128). It reads only those mechanisms, so
it says what the design does to relatives by construction: a ``relatives_in`` term with negative
log-odds and a stage's ``at_risk.unrelated`` (sampling only unrelated people) make it *depleted*;
a design with both directions is ``mixed``. A per-person variable on which relatives are alike (a
place where relatives live close together, a heritable trait) is counted by
``no_structure.fine`` and the genotype statements, not here.

**Place, deme and fine structure** (D-0131, option (a)): a place or a deme counts against
``no_structure.fine`` when the population keeps relatives close together (short dispersal,
families that move together, or demes that do not mix: no migration, or migration that does not
spread lineages). A deme read co-locates lineages just as a place read does. The design alone
cannot know, so a place or deme read breaks both ``no_structure`` statements there; the joint
statement checks the population.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any

from .core.records import Verdict
from .predicates import (_G, Outcome, PredicateError, _bad, _deme_structure, _item, _panmictic,
                         _Traits, named, phase_views)

__all__ = ["ASCERTAINMENT_STATEMENTS", "JOINT_STATEMENTS", "RELATEDNESS", "STATEMENTS", "Read",
           "design_reads"]

#: Statements read off the design alone (provisional names, D-0120).
ASCERTAINMENT_STATEMENTS = ("ascertainment.uniform", "ascertainment.relatedness",
                            "ascertainment.ignorable_genotype",
                            "ascertainment.no_selection_on_segregation",
                            "ascertainment.no_structure.broad", "ascertainment.no_structure.fine")
#: Statements read off the design and its population together (provisional names, D-0120).
JOINT_STATEMENTS = ("joint.ignorable_genotype", "joint.no_selection_on_segregation",
                    "joint.no_structure.broad", "joint.no_structure.fine",
                    "joint.ignorable_phenotype")
#: One line per statement, for cards and catalogs.
STATEMENTS = {
    "uniform": "everyone eligible has the same chance, drawn independently",
    "relatedness": "relatives are included at random, enriched or depleted, against uniform "
                   "sampling from the same eligible population",
    "ignorable_genotype": "whether a relative is missing does not depend on its genotype",
    "no_selection_on_segregation": "given the parents, a child's inclusion does not depend on "
                                   "the alleles it received",
    "no_structure.broad": "inclusion does not depend on broad-scale structure: deme, ancestry, "
                          "region or place, or traits that differ between demes",
    "no_structure.fine": "inclusion does not take people of the same family lineage more often "
                         "than uniform sampling would",
    "ignorable_phenotype": "inclusion does not depend on the trait or anything correlated with it",
}

_FAMILY = ("couple", "sibship", "nuclear_family")
_DEMOGRAPHIC = ("birth_year", "sex", "generation")
_GEOGRAPHIC = ("deme", "ancestry", "place")
#: Values of ``ascertainment.relatedness`` (`Outcome.value`).
RELATEDNESS = ("at_random", "enriched", "depleted", "mixed")


@dataclass(frozen=True)
class Read:
    """One thing a design reads: where (``path``), how (``role``: filter, base, term, shared,
    draw, units, referral, subset), and what (``what``: birth_year, sex, generation, deme,
    ancestry, place, trait, attribute, kinship, family, relatives, values), with the trait,
    attribute or grouping ``name`` and the trait's ``component`` where they apply."""

    path: str
    role: str
    what: str
    name: str | None = None
    component: str | None = None
    negative: bool = False            # a relatives_in term with negative log-odds

    @property
    def text(self) -> str:
        """A short description: ``"match on center (a place)"``."""
        if self.what == "trait":
            on = f"trait {self.name!r}" + (f" (component {self.component!r})" if self.component
                                            else "")
        elif self.what in ("attribute", "place", "family", "ancestry") and self.name:
            on = f"{self.what} {self.name!r}"
        else:
            on = self.what.replace("_", " ")
        return f"{self.role} on {on}"


# --------------------------------------------------------------------------------------------
# What a design reads
# --------------------------------------------------------------------------------------------

def _variable(on: str, name: str | None, places: Mapping) -> tuple[str, str | None]:
    if on in _DEMOGRAPHIC:
        return on, None
    if on in ("deme", "community"):
        return "deme", None
    if on == "trait":
        return "trait", name
    if on == "ancestry":
        return "ancestry", name
    group, dot, _ = on.partition(".")
    if dot:                           # a group-level variable: read by the person's group
        return _grouping(group, places)
    nm = name if on == "attribute" else on
    if nm in places or (nm and nm.endswith("_distance") and nm[:-len("_distance")] in places):
        return "place", nm
    if nm and nm.startswith("ancestry_"):
        return "ancestry", nm[len("ancestry_"):]
    return "attribute", nm


def _grouping(by: str, places: Mapping) -> tuple[str, str | None]:
    if by in _FAMILY:
        return "family", by
    if by == "kinship":
        return "kinship", None
    return _variable(by, None, places)


def _inert(t: Mapping) -> bool:
    """A term or shared effect of zero strength."""
    for k in ("slope", "prob", "log_odds", "variance"):
        if k in t and t[k] is not None and not isinstance(t[k], bool):
            return float(t[k]) == 0.0
    if t.get("levels") is not None:
        return all(float(v) == 0.0 for v in t["levels"].values())
    if t.get("curve") is not None:
        return len({float(p[1]) for p in t["curve"]}) == 1 and float(t["curve"][0][1]) == 0.0
    if "by" in t and isinstance(t.get("sd"), (int, float)) and not isinstance(t["sd"], bool):
        return float(t["sd"]) == 0.0
    return False


def _is_filter(st: Mapping) -> bool:
    return (st.get("base") is None and st.get("draw") is None
            and not any(not _inert(t) for t in st.get("terms") or ())
            and not any(not _inert(s) for s in st.get("shared") or ()))


def design_reads(design: Mapping, prefix: str = "") -> list[Read]:
    """Everything a design (its canonical dict) reads, stage by stage (see `Read`)."""
    places = design.get("places") or {}
    out: list[Read] = []

    def add(path, role, pair, component=None):
        out.append(Read(prefix + path, role, pair[0], pair[1], component))

    for i, st in enumerate(design.get("stages") or ()):
        p = f"stages[{i}]"
        ar = st.get("at_risk") or {}
        for k in _DEMOGRAPHIC + ("deme",):
            if ar.get(k) is not None:
                add(f"{p}.at_risk.{k}", "filter", _variable(k, None, places))
        for k in (ar.get("attribute") or {}):
            add(f"{p}.at_risk.attribute.{k}", "filter", _variable("attribute", k, places))
        if ar.get("relative_of"):
            add(f"{p}.at_risk.relative_of", "referral", ("relatives", None))
        if ar.get("unrelated") is not None:
            add(f"{p}.at_risk.unrelated", "subset", ("relatives", "unrelated"))
        if ar.get("with_parents"):
            add(f"{p}.at_risk.with_parents", "subset", ("relatives", "with_parents"))
        base = st.get("base") or {}
        if base.get("by") is not None:
            add(f"{p}.base", "base", _grouping(base["by"], places))
        for j, t in enumerate(st.get("terms") or ()):
            if _inert(t):
                continue
            tp = f"{p}.terms[{j}]"
            kind = t.get("kind")
            if kind == "relatives_in":
                lo = t.get("log_odds")
                out.append(Read(prefix + tp, "referral", "relatives", None, None,
                                lo is not None and float(lo) < 0))
            elif kind == "values":
                add(tp, "term", ("values", None))
            else:
                add(tp, "term", _variable(t.get("on") or "", t.get("name"), places),
                    t.get("component"))
        for j, s in enumerate(st.get("shared") or ()):
            if _inert(s):
                continue
            by = s.get("by")
            for g in ([by] if isinstance(by, str) else list(by or ())):
                add(f"{p}.shared[{j}]", "shared", _grouping(g, places))
            sd = s.get("sd")
            if isinstance(sd, Mapping) and sd.get("on"):
                add(f"{p}.shared[{j}].sd", "shared",
                    _variable(sd["on"], sd.get("name"), places), sd.get("component"))
        draw = st.get("draw") or {}
        if draw.get("units") is not None:
            add(f"{p}.draw.units", "units", _grouping(draw["units"], places))
        if draw.get("by") is not None:
            add(f"{p}.draw.by", "draw", _variable(draw["by"], None, places))
        if st.get("rounds") is not None:
            add(f"{p}.rounds", "referral", ("relatives", None))
    return out


def _cohort(study: Mapping, cohort: str | None) -> tuple[str, dict | None, list[Read]]:
    """(path prefix of the design, design dict or None, everything the cohort reads)."""
    cohorts = study.get("cohorts") or {}
    if not isinstance(cohorts, Mapping) or not cohorts:
        raise PredicateError("a sampling statement reads a cohort: the spec has no cohorts")
    if cohort is None:
        if len(cohorts) != 1:
            raise PredicateError(f"give cohort= (one of {sorted(cohorts)})")
        cohort = next(iter(cohorts))
    if cohort not in cohorts:
        raise PredicateError(f"no cohort {cohort!r} (cohorts: {sorted(cohorts)})")
    entry = cohorts[cohort] or {}
    base = f"cohorts.{cohort}."
    reads: list[Read] = []
    # The cohort's `unrelated` and `with_parents` subsets are analysis steps (pruning for PCs,
    # keeping members whose parents have genotypes), not sampling: no sampling statement reads
    # them (D-0131).
    if entry.get("generations") is not None:
        reads.append(Read(base + "generations", "filter", "generation"))
    asc = entry.get("ascertain")
    if isinstance(asc, str):
        from ..cohort.sampling import as_ascertainment

        asc = as_ascertainment(asc).to_dict()
    design = asc if isinstance(asc, Mapping) else None   # a float is one independent draw
    if design is not None:
        reads += design_reads(design, base + "ascertain.")
    return base + "ascertain.", design, reads


# --------------------------------------------------------------------------------------------
# The population side of a joint statement
# --------------------------------------------------------------------------------------------

class _Pop:
    """What a joint statement needs to know about the population."""

    def __init__(self, study: Mapping):
        self.study = study
        pop = study.get("population") or {}
        self.empty = not pop or pop.get("genome") is None and pop.get("founders") is None
        self.structured = (not self.empty) and _deme_structure(study)
        self.relatives_close = (not self.empty) and _relatives_close(study)
        self._T = None

    @property
    def T(self) -> _Traits:
        if self._T is None:
            self._T = _Traits(self.study)
        return self._T

    def has(self, trait) -> bool:
        return trait in self.T.links

    def genetic(self, trait) -> bool:
        return any(_G in c.info for c in self.T.by_trait.get(trait, ()))

    def own_genotype(self, trait) -> bool:
        return any("own" in c.genome for c in self.T.by_trait.get(trait, ()))

    def env_by_deme(self, trait) -> bool:
        """An environment by deme or by place (a group by deme, a spatial field)."""
        return any(c.tags.role != "genetic" and _G not in c.info
                   and ("deme" in c.tags.reads or c.comp.kind == "field")
                   for c in self.T.by_trait.get(trait, ()))

    def by_place(self, trait) -> bool:
        """Does the trait's value differ between demes (an environment by deme, or a genetic
        value in a structured population)?"""
        return self.env_by_deme(trait) or (self.structured and self.genetic(trait))

    def attributes(self, trait) -> set:
        return {a for c in self.T.by_trait.get(trait, ()) for a in c.tags.attributes}

    def related(self, a, b) -> bool:
        """Do traits ``a`` and ``b`` share information (one reads the other, or they are
        correlated)?"""
        if a == b:
            return True
        for x, y in ((a, b), (b, a)):
            for c in self.T.by_trait.get(x, ()):
                if any(s.trait == y for srcs, _, _ in c.refs for s in srcs):
                    return True
        for cor in self.study["population"].get("trait_correlations") or ():
            if {a, b} <= set(_strings(cor)):
                return True
        return False


def _close(d) -> bool:
    """A dispersal (`population.structure.Dispersal` as a dict) that does not send everyone
    anywhere at random."""
    return d is not None and float(d.get("long", 0.0)) < 1.0


def _relatives_close(study: Mapping) -> bool:
    """Does the population keep relatives close together on the map, in some phase? Yes when
    it has several demes and either families move together (``family_moves``), adults disperse
    over short distances (``dispersal``), or, with no dispersal, the demes do not mix at random
    (people stay where their parents were)."""
    for v in phase_views(study):
        st = v.get("structure") or {}
        if len(st.get("sizes") or ()) <= 1:
            continue
        if st.get("family_moves") is not None or _close(st.get("dispersal")):
            return True
        if st.get("dispersal") is None and not _panmictic(st):
            return True
    return False


def _strings(x) -> list[str]:
    if isinstance(x, str):
        return [x]
    if isinstance(x, Mapping):
        return [s for v in x.values() for s in _strings(v)]
    if isinstance(x, (list, tuple)):
        return [s for v in x for s in _strings(v)]
    return []


def _items(reasons: list[tuple[Read, str]]) -> Outcome:
    return _bad([_item(r.path, None if r.what == "stages" else r.text, why)
                 for r, why in reasons])


def _joint(study) -> _Pop:
    P = _Pop(study)
    if P.empty:
        raise PredicateError("a joint statement reads the population: the spec has none")
    return P


# --------------------------------------------------------------------------------------------
# The design alone
# --------------------------------------------------------------------------------------------

@named("ascertainment.uniform")
def _uniform(study, cohort=None):
    """Everyone eligible has the same chance (provisional name, D-0120).

    Filters define who is eligible; at most one stage draws at random, from a base rate or
    intercept only (no terms, shared effects, rates per group, quotas, whole units or rounds), and
    nothing reads relatives or analysis subsets."""
    prefix, design, reads = _cohort(study, cohort)
    why = [(r, "eligibility or inclusion depends on relatives or an analysis subset")
           for r in reads if r.what == "relatives"]
    if design is not None:
        stages = design.get("stages") or ()
        drawn = [(i, s) for i, s in enumerate(stages) if not _is_filter(s)]
        if len(drawn) > 1:
            why.append((Read(prefix + "stages", "draw", "stages", "stages"),
                        f"{len(drawn)} stages draw at random "
                        f"({', '.join(s['name'] for _, s in drawn)}), so chances differ between "
                        "the people each reaches"))
        own = {f"stages[{i}]" for i, _ in drawn}
        for r in reads:
            stage = r.path[len(prefix):].split(".")[0] if r.path.startswith(prefix) else None
            if stage not in own or r.role in ("filter", "referral", "subset"):
                continue
            why.append((r, {"base": "the rate differs between groups",
                            "term": "the chance depends on it",
                            "shared": "a shared effect makes chances differ between groups",
                            "units": "whole units are drawn together",
                            "draw": "quotas give strata different chances"}[r.role]))
    return _items(why)


def _relatives(r: Read) -> tuple[str, str] | None:
    """(direction, why) for a read that acts on relatives (see the module notes), or None."""
    if r.what == "relatives" and r.role == "referral":
        if r.negative:
            return "depleted", ("a person is less likely to be included when their relatives "
                                "are")
        return "enriched", "a person's inclusion rises with their relatives' inclusion"
    if r.what == "relatives" and r.role == "subset" and r.name == "unrelated":
        # Sampling only unrelated people: no such registered design yet (D-0131), but the
        # language allows a stage's at_risk.unrelated, and it depletes relatives.
        return "depleted", "only people with no relative kept can be included"
    if r.what == "family" and r.role in ("shared", "units"):
        return "enriched", ("a family's members are included together"
                            if r.role == "units" else
                            "a shared family effect correlates the inclusions of its members")
    if r.what == "kinship":
        return "enriched", "a heritable liability to take part: inclusion rises with kinship"
    return None


@named("ascertainment.relatedness")
def _relatedness(study, cohort=None):
    """Relatives are included at random, enriched or depleted, against uniform sampling of the
    same size from the same eligible population (provisional name, D-0120; D-0128, D-0131).

    A value outcome: ``value`` is ``at_random`` (verdict ``holds``), ``enriched``, ``depleted`` or
    ``mixed`` (both directions; verdict ``violated``). Each reason carries its ``direction``.
    Read from the mechanisms that act on relatives: referral, shared effects or whole units by
    family, a kinship liability, and a stage's ``at_risk.unrelated``. The cohort's own
    ``unrelated`` subset is an analysis step and is not read."""
    _, _, reads = _cohort(study, cohort)
    items, dirs = [], set()
    for r in reads:
        if (d := _relatives(r)) is not None:
            dirs.add(d[0])
            items.append(_item(r.path, r.text, d[1], direction=d[0]))
    if not dirs:
        return Outcome(Verdict.HOLDS, [], "at_random")
    return Outcome(Verdict.VIOLATED, items, dirs.pop() if len(dirs) == 1 else "mixed")


def _may_carry(r: Read, what: str) -> str | None:
    """Why a read may carry ``what`` (genotype, segregation, ancestry) on some population."""
    if r.what == "values":
        return "a value per person, which the spec cannot vouch for"
    if r.what == "attribute":
        return (f"attribute {r.name!r}: the spec does not say it is independent of the "
                f"{what}")
    if r.what == "trait":
        return f"a trait can carry the {what}; the joint statement decides"
    if r.what in _GEOGRAPHIC and what != "segregation":
        return f"{r.what} carries ancestry in a structured population; the joint statement decides"
    return None


@named("ascertainment.ignorable_genotype")
def _ignorable_genotype(study, cohort=None):
    """Whether a relative is missing does not depend on its genotype (provisional name, D-0120):
    no kinship-proportional liability, and nothing read that may carry the genotype."""
    _, _, reads = _cohort(study, cohort)
    why = []
    for r in reads:
        if r.what == "kinship":
            why.append((r, "a heritable liability to take part: relatives' inclusions are "
                           "correlated like their genotypes"))
        elif (w := _may_carry(r, "genotype")) is not None:
            why.append((r, w))
    return _items(why)


@named("ascertainment.no_selection_on_segregation")
def _no_segregation(study, cohort=None):
    """Given the parents, a child's inclusion does not depend on the alleles it received
    (provisional name, D-0120): no term on a trait (a genetic value is a trait's component) and
    nothing unknown."""
    _, _, reads = _cohort(study, cohort)
    return _items([(r, w) for r in reads if r.what in ("trait", "attribute", "values")
                   and (w := _may_carry(r, "segregation")) is not None])


@named("ascertainment.no_structure.broad")
def _broad(study, cohort=None):
    """Inclusion does not depend on broad-scale structure (provisional name, D-0120, D-0131):
    nothing read on ancestry, demes, places, traits or unknown variables."""
    _, _, reads = _cohort(study, cohort)
    return _items([(r, w) for r in reads if (w := _may_carry(r, "ancestry")) is not None])


def _fine_alone(r: Read) -> str | None:
    """Why a read may take people of the same lineage together more often, on some population."""
    d = _relatives(r)
    if d is not None and d[0] == "enriched":
        return d[1]
    if r.what in ("place", "deme"):
        return (f"{r.what} carries family lineage when the population keeps relatives close "
                "together; the joint statement decides")
    if r.what in ("values", "attribute"):
        return _may_carry(r, "family lineage")
    return None


@named("ascertainment.no_structure.fine")
def _fine(study, cohort=None):
    """Inclusion does not take people of the same family lineage more often than uniform
    sampling would (provisional name, D-0120, D-0131): no relative enrichment (referral, shared
    effects or units by family, a kinship liability), no place or deme read, nothing unknown. Depleting
    relatives does not break it."""
    _, _, reads = _cohort(study, cohort)
    return _items([(r, w) for r in reads if (w := _fine_alone(r)) is not None])


# --------------------------------------------------------------------------------------------
# The design with its population
# --------------------------------------------------------------------------------------------

def _missing_trait(P: _Pop, r: Read) -> str | None:
    if r.what == "trait" and not P.has(r.name):
        return f"the population has no trait {r.name!r}"
    return None


@named("joint.ignorable_genotype")
def _joint_genotype(study, cohort=None):
    """`ascertainment.ignorable_genotype` on this population: a trait read matters when the trait
    carries genetic information (or an environment by deme in a structured population); a deme,
    ancestry or place read when the population is structured."""
    P = _joint(study)
    _, _, reads = _cohort(study, cohort)
    why = []
    for r in reads:
        if r.what == "kinship":
            why.append((r, "a heritable liability to take part: relatives' inclusions are "
                           "correlated like their genotypes"))
        elif r.what in ("values", "attribute"):
            why.append((r, _may_carry(r, "genotype")))
        elif r.what == "trait":
            w = _missing_trait(P, r)
            if w is None and P.genetic(r.name):
                w = f"trait {r.name!r} has a genetic part"
            elif w is None and P.structured and P.env_by_deme(r.name):
                w = f"trait {r.name!r} has an environment by deme, and the demes differ genetically"
            if w:
                why.append((r, w))
        elif r.what in _GEOGRAPHIC and P.structured:
            why.append((r, f"the population is structured, so {r.what} carries the genotype"))
    return _items(why)


@named("joint.no_selection_on_segregation")
def _joint_segregation(study, cohort=None):
    """`ascertainment.no_selection_on_segregation` on this population: a trait read matters when
    the trait has a part that is a function of the person's own genotype."""
    P = _joint(study)
    _, _, reads = _cohort(study, cohort)
    why = []
    for r in reads:
        if r.what in ("values", "attribute"):
            why.append((r, _may_carry(r, "segregation")))
        elif r.what == "trait":
            w = _missing_trait(P, r)
            if w is None and P.own_genotype(r.name):
                w = f"trait {r.name!r} depends on the person's own genotype"
            if w:
                why.append((r, w))
    return _items(why)


@named("joint.no_structure.broad")
def _joint_broad(study, cohort=None):
    """`ascertainment.no_structure.broad` on this population: demes, ancestry, places, and traits
    that differ between demes matter only when the population is structured."""
    P = _joint(study)
    _, _, reads = _cohort(study, cohort)
    why = []
    for r in reads:
        if r.what in ("values", "attribute"):
            why.append((r, _may_carry(r, "ancestry")))
        elif r.what == "trait":
            w = _missing_trait(P, r)
            if w is None and P.structured and (P.genetic(r.name) or P.env_by_deme(r.name)):
                w = f"trait {r.name!r} differs between demes of a structured population"
            if w:
                why.append((r, w))
        elif r.what in _GEOGRAPHIC and P.structured:
            why.append((r, f"the population is structured, so {r.what} carries ancestry"))
    return _items(why)


@named("joint.no_structure.fine")
def _joint_fine(study, cohort=None):
    """`ascertainment.no_structure.fine` on this population: relative enrichment always counts; a
    place or deme read counts when the population keeps relatives close together (short
    dispersal, families that move together, demes that do not mix; D-0131 option (a))."""
    P = _joint(study)
    _, _, reads = _cohort(study, cohort)
    why = []
    for r in reads:
        if r.what in ("place", "deme"):
            if P.relatives_close:
                why.append((r, f"the population keeps relatives close together, so {r.what} "
                               "carries family lineage"))
        elif (w := _fine_alone(r)) is not None:
            why.append((r, w))
    return _items(why)


@named("joint.ignorable_phenotype")
def _joint_phenotype(study, cohort=None, trait=None):
    """Inclusion does not depend on ``trait`` (default: every trait of the population), or on
    anything correlated with it (provisional name, D-0120): no read of the trait or of a trait
    related to it; no deme, ancestry or place read when the trait differs between demes; no read
    of an attribute the trait reads (sex, birth year, ...); nothing unknown. ``not_applicable``
    when the population has no such trait."""
    P = _joint(study)
    _, _, reads = _cohort(study, cohort)
    names = list(P.T.links) if trait in (None, "*") else [trait]
    names = [t for t in names if P.has(t)]
    if not names:
        what = "no traits" if trait in (None, "*") else f"no trait {trait!r}"
        return Outcome(Verdict.NOT_APPLICABLE, [_item("population.traits", None,
                                                      f"the population has {what}")])
    why = []
    for x in names:
        attrs = P.attributes(x)
        for r in reads:
            w = None
            if r.what == "values":
                w = _may_carry(r, "trait")
            elif r.what == "trait":
                if not P.has(r.name):
                    w = f"the population has no trait {r.name!r}"
                elif P.related(x, r.name):
                    w = (f"reads trait {x!r}" if r.name == x
                         else f"trait {r.name!r} is related to trait {x!r}")
            elif r.what in _GEOGRAPHIC and P.by_place(x):
                w = (f"trait {x!r} has an environment by deme" if P.env_by_deme(x)
                     else f"trait {x!r} has a genetic part and the population is structured")
            elif r.what in _DEMOGRAPHIC and r.what in attrs:
                w = f"trait {x!r} reads {r.what}"
            elif r.what in ("attribute", "place") and r.name in attrs:
                w = f"trait {x!r} reads attribute {r.name!r}"
            elif r.what == "attribute":
                w = (f"attribute {r.name!r}: the spec does not say it is independent of trait "
                     f"{x!r}")
            if w:
                why.append((r, w if len(names) == 1 else f"{w} [{x}]"))
    return _items(why)

