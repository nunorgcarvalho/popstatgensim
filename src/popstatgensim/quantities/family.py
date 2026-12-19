"""Family-structure outcomes as registered quantities (`population.outcomes`).

The outcomes a mating model is fitted to and tested on, each computed on the cohort of the
request from the pedigree alone (plus birth years or a mate-pair history where said), so a
population without genotypes or traits serves them. ``on: {generation: each}`` gives each as a
series over generations, the index level ``generation`` outermost, which is how equilibrium is
checked and fitted::

    Q.measure(pop, "offspring_distribution(; sex=female)", on={"generation": "each"})
    Q.measure(pop, "kin_counts(; classes=[full_siblings, cousins_any])", pop.cohort())
    Q.measure(pop, "sibship()", on={"generation": -1})

Whose statistic it is: the **egos** are the members of the cohort. For the statistics of parents
(``offspring_distribution``, ``parent_age``, ``multi_mate_parents``, ``mate_age_gap``,
``remating``, ``birth_interval``) the egos are the parents and their offspring are counted wherever they are in the
pedigree, so the generation of the series is the parents' (the latest generation has no
offspring yet). For the statistics of offspring (``sibship``, ``kin_counts``,
``parental_separation``, ``sibling_gap``) the egos are the offspring: generation ``t + 1`` holds the outcome of
generation ``t``'s mating.

A recruited cohort is measured the same way. ``kin_counts(; among=cohort)`` counts only
relatives who are themselves in the cohort (what a biobank sees); the default
``among=population`` counts every relative in the pedigree (what a population register sees).
``sibship`` counts sibling pairs within the cohort.

Standard errors: a mean or share over egos has a delete-one-group jackknife over the egos'
birth families (`QuantityContext.birth_group`, ``se=jackknife``, the default), or ``se=none``;
``sibship``'s counts and effective size are exact (``se = 0``) properties of the cohort.

Unavailable data: ``parent_age`` and ``mate_age_gap`` need birth years (the individuals'
``birth_year`` attribute; `population.assign_birth_years` or a run with ``birth_years=``) and
raise `MissingDataError` without them. ``parental_separation`` and ``remating`` need a mate-pair
history (`population.mate_history`); a population without one (the rounds-based `mating.Mating`)
gives NaN with ``se_method="none"`` and ``n_units = 0``: "not available", not an error, so a
batch of requests still evaluates.
"""

from __future__ import annotations

import numpy as np

from ..checks.core.records import Estimate
from ..core.errors import MissingDataError
from ..mating.measure import sibship_counts
from ..population import outcomes as O
from ..population.mate_history import mate_history_of
from .registry import quantity
from .statistics import compute

__all__ = ["UNAVAILABLE"]

_NAN = float("nan")

#: The estimate of a statistic whose data the source does not have.
UNAVAILABLE = Estimate(_NAN, None, "none", 0)


def _shared_cache(ctx) -> dict:
    """The population-wide cache of a context (kept across `restrict`)."""
    return ctx._shared


def _sex_ids(ctx, sex) -> np.ndarray:
    ids = ctx.ids
    if sex in (None, "all", "both"):
        return ids
    code = {"female": 0, "f": 0, 0: 0, "male": 1, "m": 1, 1: 1}.get(sex)
    if code is None:
        raise ValueError(f"sex is female, male or all; got {sex!r}")
    s = np.asarray(ctx.individual_column("sex"))
    return ids[s[ids] == code]


def _birth_years(ctx, what: str) -> np.ndarray:
    try:
        return np.asarray(ctx.individual_column("birth_year"), dtype=np.float64)
    except (MissingDataError, KeyError):
        raise MissingDataError(f"{what} needs birth years: run with birth_years= or call "
                               "popstatgensim.population.assign_birth_years(pop)") from None


def _mean(ctx, x, ids, se: str) -> Estimate:
    """Mean of per-ego values ``x`` (egos ``ids``), jackknifed over birth families."""
    x = np.asarray(x, dtype=np.float64)
    if x.size == 0:
        return Estimate(_NAN, None, "none", 0)
    if se == "jackknife":
        v, s, m, G = compute("mean", x, se_method="jackknife", groups=ctx.birth_group(ids))
        return Estimate(float(v[0]), float(s[0]), m, int(x.size), G)
    if se == "none":
        return Estimate(float(x.mean()), None, "none", int(x.size))
    raise ValueError(f"se is jackknife or none; got {se!r}")


def _sd(x) -> Estimate:
    x = np.asarray(x, dtype=np.float64)
    return Estimate(float(x.std()) if x.size else _NAN, None, "none", int(x.size))


def _unavailable_distribution(top: int) -> dict:
    out = {str(j): UNAVAILABLE for j in range(top)}
    out.update({f"{top}+": UNAVAILABLE, "mean": UNAVAILABLE, "ever_share": UNAVAILABLE,
                "first_union_year": UNAVAILABLE, "first_union_age": UNAVAILABLE})
    return out


def _pair(x, name):
    if x is None:
        return None
    x = list(x)
    if len(x) != 2:
        raise ValueError(f"{name} is a pair [low, high); got {x!r}")
    return float(x[0]), float(x[1])


@quantity("offspring_distribution", needs=("pedigree",), index="offspring")
def offspring_distribution(ctx, args, *, sex="female", top=4, mated="all", first_union=None,
                           first_union_age=None, until=None, se="jackknife"):
    """Share of the cohort's members (of ``sex``: female, male or all) with 0, 1, ...,
    ``top - 1`` and ``top`` or more offspring (labels ``"0"``, ..., ``"4+"``), and the ``mean``
    number of offspring. Offspring are counted over the whole pedigree.

    Mate-pair conditions (they need the population's mate-pair history, else every component is
    not available, as for ``parental_separation``; the history's calendar is the attribute
    ``birth_year_mating`` when the population has it, else ``birth_year``):

    * ``mated``: ``all`` (default: every member of the cohort), ``ever`` (members with at least
      one mate-pair spell; childless pairs count, so childlessness is among ever-mated members) or
      ``once_intact`` (exactly one spell, no separation: the 1946 Family Census's women married
      once with the marriage unbroken, as understood).
    * ``first_union=[lo, hi]``: only members whose first spell formed in the calendar years
      ``lo <= year < hi`` (year of first marriage); ``first_union_age=[lo, hi]``: only members aged
      ``lo <= age < hi`` at their first spell (age at marriage). Each implies ``ever``.
    * ``until``: count only offspring born in that calendar year or earlier (births recorded by
      a census date), so an incomplete family is read as the census read it.

    With a mate-pair condition the extra components are ``ever_share`` (share of the cohort's
    members of ``sex`` with at least one spell), ``first_union_year`` and ``first_union_age``
    (their means over the members kept). The denominator of the shares and of ``mean`` is the
    members kept."""
    ids = _sex_ids(ctx, sex)
    top = int(top)
    fu, fa = _pair(first_union, "first_union"), _pair(first_union_age, "first_union_age")
    cond = mated != "all" or fu is not None or fa is not None
    if cond or until is not None:
        h = mate_history_of(ctx.source)
        calendar = None
        if until is not None or fa is not None or cond:
            calendar = _birth_years(ctx, "offspring_distribution")
            try:        # births in the mate-pair history's calendar (YearlyMating)
                at = np.asarray(ctx.individual_column("birth_year_mating"), dtype=np.float64)
                calendar = np.where(np.isnan(at), calendar, at)
            except (MissingDataError, KeyError):
                pass
    if cond:
        if h is None:
            return _unavailable_distribution(top)
        sx = "male" if sex in ("male", "m", 1) else "female"
        if sex in (None, "all", "both"):
            raise ValueError("a mate-pair condition needs sex female or male")
        n0 = ids.size
        # ever_share is the documented share with at least one spell, before any filter
        n_ever = int((O.union_summary(h, ids, sx)["spells"] > 0).sum())       # (audit #34)
        ids, u = O.select_mated(h, ids, sx, mated, fu, fa, calendar)
    k = (O.offspring_counts_until(ctx.pedigree, ids, calendar, float(until))
         if until is not None else O.offspring_counts(ctx.pedigree, ids))
    out = {str(j): _mean(ctx, k == j, ids, se) for j in range(top)}
    out[f"{top}+"] = _mean(ctx, k >= top, ids, se)
    out["mean"] = _mean(ctx, k, ids, se)
    if cond:
        out["ever_share"] = Estimate(float(n_ever / n0) if n0 else _NAN, None, "none", int(n0))
        out["first_union_year"] = _mean(ctx, u["first"], ids, se)
        out["first_union_age"] = _mean(ctx, u["age"], ids, se)
    return out


@quantity("parent_age", needs=("pedigree", "birth_year"), index="moment")
def parent_age(ctx, args, *, sex="female", which="first", se="jackknife"):
    """Age of the cohort's members of ``sex`` at the births of their offspring:
    ``which=first``, at the first birth (one value per parent: the mean age at first offspring);
    ``which=all``, at every birth (one value per offspring: the mean age at childbearing).
    Components ``mean`` and ``sd`` (population SD) of ``birth_year[offspring] -
    birth_year[parent]``."""
    ids = _sex_ids(ctx, sex)
    year = _birth_years(ctx, "parent_age")
    age, par = O.parent_ages(ctx.pedigree, ids, year, which)
    return {"mean": _mean(ctx, age, par, se), "sd": _sd(age)}


@quantity("mate_age_gap", needs=("pedigree", "birth_year"), index="moment")
def mate_age_gap(ctx, args, *, weight="pair", se="jackknife"):
    """Age gap of mate pairs, the father's age minus the mother's (``birth_year[mother] -
    birth_year[father]``), over the mate pairs with at least one offspring and at least one
    member in the cohort: ``weight=pair`` counts each pair once, ``weight=offspring`` once per
    offspring. Components ``mean`` and ``sd`` (population SD). The jackknife groups pairs by
    the mother."""
    year = _birth_years(ctx, "mate_age_gap")
    mo, fa, cnt = O.mate_pairs(ctx.pedigree, ctx.ids)
    if weight == "offspring":
        mo, fa = np.repeat(mo, cnt), np.repeat(fa, cnt)
    elif weight != "pair":
        raise ValueError(f"weight is pair or offspring; got {weight!r}")
    gap = year[mo] - year[fa]
    if se == "jackknife" and gap.size:
        v, s, m, G = compute("mean", gap, se_method="jackknife", groups=mo)
        mean = Estimate(float(v[0]), float(s[0]), m, int(gap.size), G)
    else:
        mean = Estimate(float(gap.mean()) if gap.size else _NAN, None, "none", int(gap.size))
    return {"mean": mean, "sd": _sd(gap)}


@quantity("multi_mate_parents", needs=("pedigree",), index="component")
def multi_mate_parents(ctx, args, *, sex="female", se="jackknife"):
    """Over the cohort's members of ``sex`` with at least one offspring: ``share`` with
    offspring by two or more mates (distinct known other parents), and ``mean_mates``, the mean
    number of distinct other parents (multi-partner fertility)."""
    ids = _sex_ids(ctx, sex)
    par, k = O.other_parent_counts(ctx.pedigree, ids)
    return {"share": _mean(ctx, k >= 2, par, se), "mean_mates": _mean(ctx, k, par, se)}


@quantity("birth_interval", needs=("pedigree", "birth_year"), index="moment")
def birth_interval(ctx, args, *, sex="female", order=1, cap=None, quantile=None, below=None,
                   iqr=False, whole_years=False, se="jackknife"):
    """Interval in years between the ``order``-th and the next birth of the cohort's members of
    ``sex`` with at least ``order + 1`` offspring (``order=1``: first to second birth), one value
    per such parent: components ``mean`` and ``sd`` (population SD).

    ``cap``: only intervals of at most ``cap`` years (parents with the next birth within ``cap``
    years, as published life-table medians condition, e.g. 10). ``quantile``: adds the component
    ``quantile``, that quantile of the intervals (0.5: the median), with the analytic (asymptotic) SE
    ``sqrt(q (1 - q) / n) / f`` (``f`` the density at the quantile;
    `population.outcomes.interval_quantile`). ``whole_years``: the birth years are whole years,
    so the quantile is that of the intervals with each birth uniform within its year (smooth,
    where the median of whole-year intervals jumps between integers). ``below``: adds the component
    ``share_below``, the share of the intervals shorter than ``below`` years (with ``whole_years``,
    of the smoothed intervals: `population.outcomes.interval_share_below`; a published share under
    24 months is ``below=2``), with the binomial SE ``sqrt(p (1 - p) / n)``. ``iqr``: adds the
    component ``iqr``, the upper minus the lower quartile (same smoothing), with the asymptotic SE
    of a difference of two sample quantiles,
    ``sqrt((3/16) / f1**2 + (3/16) / f3**2 - (2/16) / (f1 f3)) / sqrt(n)``."""
    ids = _sex_ids(ctx, sex)
    year = _birth_years(ctx, "birth_interval")
    gap, par = O.birth_intervals(ctx.pedigree, ids, year, int(order))
    if cap is not None:
        keep = gap <= float(cap)
        gap, par = gap[keep], par[keep]
    out = {"mean": _mean(ctx, gap, par, se), "sd": _sd(gap)}
    if quantile is not None:
        q = float(quantile)
        if not 0 < q < 1:
            raise ValueError(f"quantile is in (0, 1); got {quantile!r}")
        v, f = O.interval_quantile(gap, q, whole_years=bool(whole_years))
        s_ = float(np.sqrt(q * (1 - q) / gap.size) / f) if gap.size and f > 0 else None
        out["quantile"] = Estimate(v, s_, "analytic" if s_ is not None else "none", int(gap.size))
    if below is not None:
        p_ = O.interval_share_below(gap, float(below), whole_years=bool(whole_years))
        s_ = float(np.sqrt(p_ * (1 - p_) / gap.size)) if gap.size else None
        out["share_below"] = Estimate(p_, s_, "analytic" if s_ is not None else "none", int(gap.size))
    if iqr:
        q1, f1 = O.interval_quantile(gap, 0.25, whole_years=bool(whole_years))
        q3, f3 = O.interval_quantile(gap, 0.75, whole_years=bool(whole_years))
        s_ = None
        if gap.size and f1 > 0 and f3 > 0:
            var = (3 / 16) / f1**2 + (3 / 16) / f3**2 - (2 / 16) / (f1 * f3)
            s_ = float(np.sqrt(max(var, 0.0) / gap.size))
        out["iqr"] = Estimate(float(q3 - q1), s_, "analytic" if s_ is not None else "none", int(gap.size))
    return out


@quantity("sibling_gap", needs=("pedigree", "birth_year"), index="moment")
def sibling_gap(ctx, args, *, kind="full", se="jackknife"):
    """Absolute birth-year gap between sibling pairs with both members in the cohort, one value
    per pair (``kind``: full, maternal_half, paternal_half, half): components ``mean`` (the mean
    absolute gap) and ``sd`` (population SD of the absolute gap). The jackknife groups pairs by
    the first member's mother."""
    year = _birth_years(ctx, "sibling_gap")
    gap, mother = O.sibling_gaps(ctx.pedigree, ctx.ids, year, kind)
    if se == "jackknife" and gap.size:
        v, s, m, G = compute("mean", gap, se_method="jackknife", groups=mother)
        mean = Estimate(float(v[0]), float(s[0]), m, int(gap.size), G)
    else:
        mean = Estimate(float(gap.mean()) if gap.size else _NAN, None, "none", int(gap.size))
    return {"mean": mean, "sd": _sd(gap)}


@quantity("sibship", needs=("pedigree",), index="component")
def sibship(ctx, args):
    """Sibling-pair counts and the sibship effective size of the cohort's members with both
    parents known (``mating_model`` writeup, Section 1; `mating.measure.sibship_counts`):
    ``n``, ``N_FS``, ``N_MHS``, ``N_PHS`` (eq. sib-pairs, pairs within the cohort),
    ``fs_per``, ``mhs_per``, ``phs_per`` (``2 N / n``), ``half_share``, ``mu_N``, ``V_N``
    (offspring per mate pair, eq. fs-per-offspring), ``Q_m``, ``Q_p`` (eq. share-parent) and
    ``N_e = 4 / (Q_m + Q_p)`` (eq. Ne-sibship). On a whole generation ``t + 1`` these are the
    outcome of generation ``t``'s mating. Exact (``se = 0``)."""
    ped = ctx.pedigree
    ids = ctx.ids
    mo, fa = ped.mother[ids], ped.father[ids]
    ok = (mo >= 0) & (fa >= 0)
    s = sibship_counts(mo[ok], fa[ok])
    n = int(ok.sum())
    return {k: Estimate(float(v), 0.0, "exact", n) for k, v in s.items()}


@quantity("kin_counts", needs=("pedigree",), index="relatives")
def kin_counts(ctx, args, *, classes=None, among="population", summary="mean", se="jackknife"):
    """Relatives per member of the cohort, by class (`population.outcomes.KIN_CLASSES`:
    ``full_siblings``, ``maternal_half_siblings``, ``paternal_half_siblings``,
    ``half_siblings``, ``siblings``, ``parents``, ``offspring``, ``grandparents``,
    ``grandchildren``, ``aunts_uncles``, ``half_aunts_uncles``, ``aunts_uncles_any``,
    ``nieces_nephews``, ``first_cousins``, ``half_first_cousins``, ``cousins_any``,
    ``degree_1``, ``degree_2``, ``degree_3``, ``degree_1to3``; default all). ``among=population``
    counts relatives anywhere in the pedigree, ``among=cohort`` only those in the cohort.
    ``summary=mean`` gives the mean count, ``share_any`` the share with at least one,
    ``share_none`` the share with none."""
    if isinstance(classes, str):
        classes = [classes]
    if among not in ("population", "cohort"):
        raise ValueError(f"among is population or cohort; got {among!r}")
    ids = ctx.ids
    if among == "population":
        # every individual's counts once per source, shared by the generations of a series
        cache = _shared_cache(ctx)
        key = ("kin_counts_all", None if classes is None else tuple(classes))
        if key not in cache:
            cache[key] = O.kin_counts(ctx.pedigree, np.arange(ctx.n_population), classes,
                                      cache=cache)
        counts = {k: v[ids] for k, v in cache[key].items()}
    else:
        counts = O.kin_counts(ctx.pedigree, ids, classes, among=ids, cache=_shared_cache(ctx))
    f = {"mean": lambda c: c, "share_any": lambda c: c > 0, "share_none": lambda c: c == 0}.get(summary)
    if f is None:
        raise ValueError(f"summary is mean, share_any or share_none; got {summary!r}")
    return {k: _mean(ctx, f(c), ids, se) for k, c in counts.items()}


@quantity("parental_separation", needs=("pedigree", "birth_year", "mate_history"),
          index="component", dimensionless=True)
def parental_separation(ctx, args, *, within=15, se="jackknife"):
    """``share`` of the cohort's members whose parents' mate pair separated within ``within``
    years after their birth (``0 <= separated - birth_year <= within``), over members with both
    parents known and a spell of the parents in the mate-pair history. The birth is taken in the
    history's calendar (the attribute ``birth_year_mating`` when a population has it). Not available (NaN,
    ``n_units = 0``) for a source without a history."""
    h = mate_history_of(ctx.source)
    if h is None:
        return {"share": UNAVAILABLE}
    year = _birth_years(ctx, "parental_separation")
    try:        # a birth in its parents' calendar, the mate-pair history's (YearlyMating)
        at = np.asarray(ctx.individual_column("birth_year_mating"), dtype=np.float64)
        year = np.where(np.isnan(at), year, at)
    except (MissingDataError, KeyError):
        pass
    egos, sep = O.separation_after_birth(ctx.pedigree, ctx.ids, year, h, float(within))
    return {"share": _mean(ctx, sep, egos, se)}


@quantity("remating", needs=("pedigree", "birth_year", "mate_history"), index="component",
          dimensionless=True)
def remating(ctx, args, *, within=5, max_age=45, sex="female", parents_only=True,
             se="jackknife"):
    """``share`` of separations of the cohort's members of ``sex`` (parents only, unless
    ``parents_only=false``; aged under ``max_age`` at the separation, ``max_age=none`` for any)
    followed by a mate pair with a different partner formed within ``within`` years. Not
    available (NaN, ``n_units = 0``) for a source without a mate-pair history."""
    h = mate_history_of(ctx.source)
    if h is None:
        return {"share": UNAVAILABLE}
    year = _birth_years(ctx, "remating")
    ids = _sex_ids(ctx, sex)
    ma = None if max_age in (None, "none") else float(max_age)
    egos, ok = O.remating_after_separation(ctx.pedigree, ids, year, h, float(within), ma,
                                           bool(parents_only))
    return {"share": _mean(ctx, ok, egos, se)}
