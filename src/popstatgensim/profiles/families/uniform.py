"""The null ascertainment: a uniform random sample from an eligible set, and its two kinds.

``uniform`` draws ``n`` people (or a ``fraction``) uniformly at random from the people who are
``eligible`` and applies no other selection. Two kinds of null matter (D-0128):

* the **matched null** is the default comparison: the eligible set and the size of the design it
  is compared with, nothing else (`matched_null`). It separates who is eligible from how they are
  recruited;
* the **plain null** is a uniform sample of everyone in the latest generations, or of everyone in
  a calendar window (`plain_null`).

``eligible`` is given as the filters of `cohort.ascertainment.AtRisk` (``birth_year``,
``generation``, ``deme``, ``sex``, ``attribute``)::

    U = profiles.ascertainment("uniform", n=20_000, eligible={"birth_year": [1937, 1970]})
    U = profiles.ascertainment("uniform", fraction=0.1)           # everyone is eligible
    M = profiles.matched_null(A, sc)           # A's eligibility, the size of the cohort sc drawn
    M = profiles.matched_null(A, n=20_000)     # A's eligibility, a stated size
    P = profiles.plain_null(n=20_000, generations=2)   # the latest two generations
"""

from __future__ import annotations

from typing import Any, ClassVar, Mapping

from ...core.spec import field
from ..base import AscertainmentFamily
from ..refs import ProfileError

__all__ = ["Uniform", "matched_null", "plain_null", "eligible_of"]

_ELIGIBLE_KEYS = ("birth_year", "generation", "deme", "sex", "attribute")


class Uniform(AscertainmentFamily, kind="uniform"):
    """A uniform random sample of ``n`` people, or each eligible person with probability
    ``fraction`` (give exactly one), from those who are ``eligible`` (the filters of
    `AtRisk`: ``birth_year``, ``generation``, ``deme``, ``sex``, ``attribute``; none: everyone)."""

    n: int | None = None
    fraction: float | None = None
    eligible: dict[str, Any] = field(default_factory=dict)
    #: Use parameters a card reads the design with when none is given (`cards.statements`).
    card_use: ClassVar[dict] = {"fraction": 0.01}

    def validate(self):
        if self.n is not None and self.fraction is not None:
            raise ValueError("give n or fraction, not both")
        if self.n is not None and self.n < 0:
            raise ValueError(f"n must be >= 0, got {self.n}")
        if self.fraction is not None and not 0.0 <= self.fraction <= 1.0:
            raise ValueError(f"fraction must be in [0, 1], got {self.fraction}")
        bad = sorted(set(self.eligible) - set(_ELIGIBLE_KEYS))
        if bad:
            raise ValueError(f"eligible has unknown filters {bad}; use {list(_ELIGIBLE_KEYS)}")
        self._at_risk()          # the filters must be valid

    def _at_risk(self):
        from ...cohort.ascertainment import AtRisk

        return AtRisk.from_dict(dict(self.eligible))

    def to_ascertainment(self, facts, data):
        from ...cohort.ascertainment import Ascertainment, Base, Draw, Stage

        if (self.n is None) == (self.fraction is None):
            raise ProfileError("uniform needs exactly one of n and fraction at use, e.g. "
                               "profiles.ascertainment('uniform', n=20000)")
        at_risk = self._at_risk()
        if self.n is not None:
            drawn = Stage(name="uniform", at_risk=at_risk, draw=Draw(n=self.n))
        else:
            drawn = Stage(name="uniform", at_risk=at_risk, link="log",
                          base=Base(rate=self.fraction))
        return Ascertainment(name="uniform", stages=(drawn,), sample=("uniform",))


def _uniform(n, fraction, eligible):
    from .. import ascertainment

    given = {k: v for k, v in (("n", n), ("fraction", fraction)) if v is not None}
    if len(given) != 1:
        raise ProfileError("give exactly one of n and fraction")
    return ascertainment("uniform", eligible=eligible, **given)


def eligible_of(design) -> dict:
    """The eligibility of a design: the filters of the at-risk set of the first stage of its
    ``sample`` (the stage that defines who is eligible), as a dict for ``Uniform.eligible``.
    ``design`` is an `Ascertainment`, an `AscertainmentProfile` (its design) or a `SampledCohort`."""
    from ...cohort.sampling import SampledCohort, as_ascertainment
    from ..base import AscertainmentProfile

    if isinstance(design, AscertainmentProfile):
        design = design.design()
    elif isinstance(design, SampledCohort):
        design = design.design
    asc = as_ascertainment(design)
    by_name = {s.name: s for s in asc.stages}

    def root(st):
        # follow the `stage` filters back to the stage that holds the base filters: in the
        # usual design that is "eligible"
        seen = set()
        while st.at_risk.stage and st.name not in seen:
            seen.add(st.name)
            prev = [by_name[x] for x in st.at_risk.stage if x in by_name]
            if len(prev) != 1:
                break
            st = prev[0]
        return st

    roots = {}
    for name in asc.sample:
        r = root(by_name[name])
        roots[r.name] = r
    ars = [r.at_risk for r in roots.values()]
    for ar in ars:
        if ar.relative_of or ar.relations or ar.unrelated or ar.with_parents:
            raise ProfileError("the design's eligibility depends on relatives or analysis "
                               "subsets; state the eligible set of the null explicitly")
    if len(ars) == 1:
        ar = ars[0]
    elif all(a.birth_year is None and a.deme is None and a.sex is None and not a.attribute
             and a.generation is not None for a in ars):
        # several sampled generations (the `generations` family): their union is eligible
        gens = sorted({g for a in ars for g in a.generation})
        ar = type(ars[0])(generation=tuple(gens))
    else:
        raise ProfileError("the design has several sampled stages with different eligibility; "
                           "state the eligible set of the null explicitly")
    out: dict[str, Any] = {}
    if ar.birth_year is not None:
        out["birth_year"] = list(ar.birth_year)
    for k in ("generation", "deme"):
        if getattr(ar, k) is not None:
            out[k] = list(getattr(ar, k))
    if ar.sex is not None:
        out["sex"] = ar.sex
    if ar.attribute:
        out["attribute"] = {k: list(v) for k, v in ar.attribute.items()}
    return out


def matched_null(design, sample=None, *, n: int | None = None, fraction: float | None = None):
    """The matched null of a design (D-0128): a `Uniform` profile with the same eligible set and
    the same size, nothing else.

    ``design`` is an `AscertainmentProfile`, an `Ascertainment` or a `SampledCohort`. The size is
    ``n`` or ``fraction`` if given, else the number of people in ``sample`` (a `SampledCohort` of
    that design, or a `Cohort`); one of the three is required, because a design's size is known
    only once it has been drawn. When ``design`` is a `SampledCohort` and nothing else is given,
    its own size is used."""
    if sample is None and n is None and fraction is None:
        if hasattr(design, "cohort") and hasattr(design, "n_eligible"):
            sample = design
        else:
            raise ProfileError("matched_null needs a size: give n=, fraction=, or the cohort "
                               "drawn from the design")
    if n is None and fraction is None:
        n = int(len(getattr(sample, "cohort", sample).idx))
    return _uniform(n, fraction, eligible_of(design))


def plain_null(*, n: int | None = None, fraction: float | None = None,
               generations: int | None = None, birth_window=None):
    """The plain null: a uniform sample of everyone in the latest ``generations`` generations (or
    of everyone born in ``birth_window``; both: their intersection; neither: everyone)."""
    eligible: dict[str, Any] = {}
    if generations is not None:
        if generations < 1:
            raise ProfileError("generations must be >= 1")
        eligible["generation"] = [-k for k in range(1, generations + 1)]
    if birth_window is not None:
        eligible["birth_year"] = list(birth_window)
    return _uniform(n, fraction, eligible)
