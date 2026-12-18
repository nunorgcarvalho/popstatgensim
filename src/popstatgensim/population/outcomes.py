"""Family-structure outcomes of mating, per individual, from the pedigree alone.

These are the outcomes a mating model is fitted to and tested on (``mating_model`` writeup,
Section 1, and the published statistics it is compared with): how many offspring each person
has and by how many mates, parents' ages, mates' age gaps, how many relatives of each kind each
person has, and, given a mate-pair history (`population.mate_history`), parental separation and
re-mating. Every function reads the pedigree (and birth years or the history where said), never
genotypes or phenotypes, and works on any set of "egos" (a generation, or a recruited cohort).
`popstatgensim.quantities.family` exposes them through the quantities API, where
``on: {generation: each}`` gives each as a series over generations.

Relatives are counted per ego over the whole pedigree (``among=None``, as a population register
counts them) or only among a set of individuals (``among=ids``, as a biobank sees them).
Counts are of distinct individuals. The relation classes are those of
`popstatgensim.population.relatives` (path rules of the ``relative_covariance`` writeup); see
:data:`KIN_CLASSES` for each class's definition. A relative in several classes is counted once
per class; in the ``degree_k`` classes it is counted once, at its closest degree.
"""

from __future__ import annotations

import numpy as np

from . import relatives as R
from .mate_history import MatePairHistory
from .pedigree import Pedigree

__all__ = ["KIN_CLASSES", "KIN_PRIMITIVES", "offspring_counts", "parity_shares", "parent_ages",
           "mate_pairs", "other_parent_counts", "birth_intervals", "interval_quantile", "interval_share_below", "sibling_gaps",
           "kin_counts",
           "separation_after_birth", "remating_after_separation",
           "offspring_counts_until", "union_summary", "select_mated"]


# -- offspring ---------------------------------------------------------------------------------

def offspring_counts(ped: Pedigree, ids) -> np.ndarray:
    """Number of offspring (individuals naming them as mother or father) of each of ``ids``."""
    ids = np.asarray(ids, dtype=np.int64)
    return np.diff(ped._off_indptr)[ids]


def offspring_counts_until(ped: Pedigree, ids, birth_year, until: float) -> np.ndarray:
    """Number of offspring of each of ``ids`` born in calendar year ``until`` or earlier (live
    births recorded by a census date); ``birth_year`` is indexed by global individual."""
    ids = np.asarray(ids, dtype=np.int64)
    parent, child = _children(ped, ids)
    born = np.asarray(birth_year, dtype=np.float64)[child] <= float(until)
    return np.bincount(parent[born], minlength=ped.n)[ids]


def union_summary(history: MatePairHistory, ids, sex: str = "female") -> dict[str, np.ndarray]:
    """Per member of ``ids`` (as the ``sex`` member of mate pairs): ``first`` (calendar year the
    first spell formed, NaN if the person never had a spell), ``spells`` (number of spells, a pair
    that separates and forms again counting twice) and ``separated`` (number of spells that
    ended in separation)."""
    ids = np.asarray(ids, dtype=np.int64)
    person = history.female if sex == "female" else history.male
    top = int(max(ids.max(initial=0), person.max(initial=0))) + 1
    first = np.full(top, np.inf)
    np.minimum.at(first, person, history.formed)
    spells = np.bincount(person, minlength=top)
    sep = np.bincount(person[~np.isnan(history.separated)], minlength=top)
    f = first[ids]
    return {"first": np.where(np.isfinite(f), f, np.nan), "spells": spells[ids], "separated": sep[ids]}


def select_mated(history: MatePairHistory, ids, sex: str = "female", mated: str = "all",
                 first_union=None, first_age=None, birth_year=None) -> tuple[np.ndarray, dict]:
    """Members of ``ids`` that satisfy a mate-pair condition, and their union summary.

    ``mated``: ``all`` (no condition), ``ever`` (at least one spell) or ``once_intact`` (exactly
    one spell and no separation recorded: the census's women married once with the marriage
    unbroken). ``first_union`` ``(lo, hi)``: the first spell formed in ``lo <= year < hi``;
    ``first_age`` ``(lo, hi)``: the person's age at the first spell, in ``[lo, hi)`` (needs
    ``birth_year``, indexed by global individual). Either of the last two implies ``ever``.
    Returns ``(kept ids, summary of the kept ids)`` (``first`` and ``age`` columns).
    """
    ids = np.asarray(ids, dtype=np.int64)
    u = union_summary(history, ids, sex)
    if birth_year is not None:
        u["age"] = u["first"] - np.asarray(birth_year, dtype=np.float64)[ids]
    keep = np.ones(ids.size, dtype=bool)
    if mated in ("ever",) or first_union is not None or first_age is not None:
        keep &= u["spells"] > 0
    elif mated == "once_intact":
        keep &= (u["spells"] == 1) & (u["separated"] == 0)
    elif mated != "all":
        raise ValueError(f"mated is all, ever or once_intact; got {mated!r}")
    if mated == "once_intact" and (first_union is not None or first_age is not None):
        keep &= (u["spells"] == 1) & (u["separated"] == 0)
    with np.errstate(invalid="ignore"):
        if first_union is not None:
            keep &= (u["first"] >= float(first_union[0])) & (u["first"] < float(first_union[1]))
        if first_age is not None:
            if "age" not in u:
                raise ValueError("first_age needs birth_year")
            keep &= (u["age"] >= float(first_age[0])) & (u["age"] < float(first_age[1]))
    return ids[keep], {k: v[keep] for k, v in u.items()}


def parity_shares(counts, top: int = 4) -> dict[str, float]:
    """Share of individuals with ``0, 1, ..., top-1`` offspring and with ``top`` or more
    (labels ``"0"``, ..., ``f"{top}+"``)."""
    counts = np.asarray(counts, dtype=np.int64)
    if counts.size == 0:
        return {**{str(k): float("nan") for k in range(top)}, f"{top}+": float("nan")}
    b = np.bincount(np.minimum(counts, top), minlength=top + 1) / counts.size
    return {**{str(k): float(b[k]) for k in range(top)}, f"{top}+": float(b[top])}


def _children(ped: Pedigree, ids: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """(parent, child) rows for every child of each of ``ids`` (parent from ``ids``)."""
    deg = np.diff(ped._off_indptr)[ids]
    parent = np.repeat(ids, deg)
    start = np.repeat(ped._off_indptr[ids], deg)
    offs = np.arange(parent.size, dtype=np.int64) - np.repeat(np.cumsum(deg) - deg, deg)
    return parent, ped._off_indices[start + offs]


def parent_ages(ped: Pedigree, ids, birth_year, which: str = "first") -> tuple[np.ndarray, np.ndarray]:
    """Ages of ``ids`` at their offspring's births: ``(age, parent)``.

    ``which="first"``: one age per parent with any offspring, at the earliest birth.
    ``which="all"``: one age per (parent, offspring) pair. Age is ``birth_year[offspring] -
    birth_year[parent]``.
    """
    ids = np.asarray(ids, dtype=np.int64)
    year = np.asarray(birth_year, dtype=np.float64)
    par, child = _children(ped, ids)
    age = year[child] - year[par]
    if which == "all":
        return age, par
    if which != "first":
        raise ValueError(f"which is 'first' or 'all', got {which!r}")
    if par.size == 0:
        return age, par
    o = np.lexsort((age, par))
    first = np.ones(o.size, dtype=bool)
    first[1:] = par[o][1:] != par[o][:-1]
    return age[o][first], par[o][first]


def mate_pairs(ped: Pedigree, ids) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Mate pairs with at least one offspring and at least one member in ``ids``:
    ``(mother, father, number of offspring)``, each pair once."""
    ids = np.asarray(ids, dtype=np.int64)
    par, child = _children(ped, ids)
    mo, fa = ped.mother[child], ped.father[child]
    ok = (mo >= 0) & (fa >= 0)
    mo, fa = mo[ok], fa[ok]
    if mo.size == 0:
        z = np.zeros(0, dtype=np.int64)
        return z, z, z
    key = mo * np.int64(ped.n) + fa
    # a child of two members of ids is listed twice (once per parent): count children once
    ukey, first = np.unique(np.column_stack([key, child[ok]]), axis=0, return_index=True)
    k, cnt = np.unique(ukey[:, 0], return_counts=True)
    return k // ped.n, k % ped.n, cnt


def birth_intervals(ped: Pedigree, ids, birth_year, order: int = 1
                    ) -> tuple[np.ndarray, np.ndarray]:
    """Interval between the ``order``-th and the next birth of each of ``ids`` with at least
    ``order + 1`` offspring: ``(interval, parent)``, one per such parent. Births are ordered by
    the offspring's birth year; ``order=1`` is the interval from the first to the second birth
    (twins give an interval of zero)."""
    ids = np.asarray(ids, dtype=np.int64)
    year = np.asarray(birth_year, dtype=np.float64)
    k = int(order)
    if k < 1:
        raise ValueError(f"order must be >= 1, got {order!r}")
    par, child = _children(ped, ids)
    if par.size == 0:
        return np.zeros(0), par
    o = np.lexsort((year[child], par))
    par, y = par[o], year[child][o]
    start = np.r_[0, np.flatnonzero(par[1:] != par[:-1]) + 1]
    size = np.diff(np.r_[start, par.size])
    ok = size > k
    a = start[ok] + k - 1
    return y[a + 1] - y[a], par[a]



def _whole_year_cdf(k, w, t: float) -> float:
    """CDF at ``t`` of whole-year intervals ``k`` (weights ``w``) with each birth uniform within
    its year (`interval_quantile`)."""
    u = t - k                                        # position relative to each integer interval
    tri = np.where(u <= -1, 0.0, np.where(u <= 0, 0.5 * (1 + u) ** 2,
                   np.where(u <= 1, 1 - 0.5 * (1 - u) ** 2, 1.0)))
    zero = np.where(t <= 0, 0.0, np.where(t <= 1, 1 - (1 - t) ** 2, 1.0))
    return float(np.sum(w * np.where(k == 0, zero, tri)))


def interval_share_below(x, t: float, *, whole_years: bool = False) -> float:
    """Share of intervals ``x`` shorter than ``t`` years. ``whole_years=True``: ``x`` are
    differences of whole birth years, each birth uniform within its year, as in
    `interval_quantile` (an interval of ``k >= 1`` whole years is triangular on ``[k - 1, k + 1]``),
    so a published share of intervals under 24 months reads as all one-year intervals plus half of
    the two-year ones."""
    x = np.asarray(x, dtype=np.float64)
    if x.size == 0:
        return float("nan")
    if not whole_years:
        return float(np.mean(x < t))
    k, cnt = np.unique(np.rint(x), return_counts=True)
    return _whole_year_cdf(k, cnt / cnt.sum(), float(t))


def interval_quantile(x, q: float, *, whole_years: bool = False) -> tuple[float, float]:
    """The ``q``-quantile of intervals ``x`` and its density there: ``(quantile, density)``.

    ``whole_years=False``: the empirical quantile (linear interpolation) and a Gaussian kernel
    density estimate at it (Silverman's bandwidth). ``whole_years=True``: ``x`` are differences
    of whole birth years and each birth is taken as uniform within its year, so an interval of
    ``k >= 1`` whole years is ``k + U - U'`` (triangular on ``[k - 1, k + 1]``) and one of 0
    (two ordered births in the same year) is ``|U - U'|`` (density ``2 (1 - u)`` on ``[0, 1]``);
    the quantile and density are those of that continuous mixture, which is smooth in the
    intervals (an empirical median of whole years jumps between integers). It is an
    approximation: it ignores that the positions within the years depend on the interval (off by
    about a month for intervals of a few years)."""
    x = np.asarray(x, dtype=np.float64)
    if x.size == 0:
        return float("nan"), float("nan")
    if not whole_years:
        v = float(np.quantile(x, q))
        h = 1.06 * max(float(x.std()), 1e-12) * x.size ** -0.2
        return v, float(np.mean(np.exp(-0.5 * ((v - x) / h) ** 2)) / (h * np.sqrt(2 * np.pi)))
    k, cnt = np.unique(np.rint(x), return_counts=True)
    w = cnt / cnt.sum()

    def cdf(t):
        return _whole_year_cdf(k, w, t)

    def pdf(t):
        u = t - k
        tri = np.clip(1 - np.abs(u), 0.0, None)
        zero = np.where((t >= 0) & (t <= 1), 2 * (1 - t), 0.0)
        return float(np.sum(w * np.where(k == 0, zero, tri)))

    lo, hi = float(max(k.min() - 1, 0.0)), float(k.max() + 1)
    for _ in range(60):                              # bisection on the monotone CDF
        mid = 0.5 * (lo + hi)
        lo, hi = (mid, hi) if cdf(mid) < q else (lo, mid)
    t = 0.5 * (lo + hi)
    return t, pdf(t)

def sibling_gaps(ped: Pedigree, ids, birth_year, kind: str = "full"
                 ) -> tuple[np.ndarray, np.ndarray]:
    """Birth-year gaps between sibling pairs with both members in ``ids``: ``(gap, mother of
    the first member)``, ``gap = |birth_year[a] - birth_year[b]|``, one per pair. ``kind``:
    ``full``, ``maternal_half``, ``paternal_half`` or ``half`` (`population.relatives`)."""
    fn = {"full": R.full_siblings, "maternal_half": R.maternal_half_siblings,
          "paternal_half": R.paternal_half_siblings, "half": R.half_siblings}.get(kind)
    if fn is None:
        raise ValueError(f"kind is full, maternal_half, paternal_half or half; got {kind!r}")
    year = np.asarray(birth_year, dtype=np.float64)
    pr = fn(ped, np.asarray(ids, dtype=np.int64))
    if pr.size == 0:
        return np.zeros(0), np.zeros(0, dtype=np.int64)
    return np.abs(year[pr[:, 1]] - year[pr[:, 0]]), ped.mother[pr[:, 0]]


def other_parent_counts(ped: Pedigree, ids) -> tuple[np.ndarray, np.ndarray]:
    """For each of ``ids`` with offspring: ``(id, number of distinct other parents)`` over its
    offspring whose other parent is known."""
    ids = np.asarray(ids, dtype=np.int64)
    par, child = _children(ped, ids)
    other = ped.mother[child] + ped.father[child] - par
    known = (ped.mother[child] >= 0) & (ped.father[child] >= 0)
    has = np.unique(par)
    pairs = np.unique(np.column_stack([par[known], other[known]]), axis=0)
    p, c = np.unique(pairs[:, 0], return_counts=True)
    out = np.zeros(has.size, dtype=np.int64)
    out[np.searchsorted(has, p)] = c
    return has, out


# -- relatives -------------------------------------------------------------------------------

#: The relation primitives kin classes are built from: name -> enumerator over the whole
#: pedigree, giving ``(a, b)`` pairs in the roles of `population.relatives`.
KIN_PRIMITIVES = {
    "po": lambda ped: R.parent_offspring(ped),                  # (parent, offspring)
    "gp": lambda ped: R.grandparent_grandchild(ped),            # (grandparent, grandchild)
    "ggp": lambda ped: R.lineal(ped, 3),                        # (great-grandparent, ...)
    "fs": lambda ped: R.full_siblings(ped),
    "mhs": lambda ped: R.maternal_half_siblings(ped),
    "phs": lambda ped: R.paternal_half_siblings(ped),
    "av": lambda ped: R.avuncular(ped),                         # (aunt or uncle, niece or nephew)
    "hav": lambda ped: R.half_avuncular(ped),
    "gav": lambda ped: R.collateral(ped, 0, 2),                 # (great-aunt or -uncle, ...)
    "fc": lambda ped: R.first_cousins(ped),
    "hfc": lambda ped: R.half_first_cousins(ped),
}

_DEGREE = {
    1: (("po", "both"), ("fs", "both")),
    2: (("gp", "both"), ("mhs", "both"), ("phs", "both"), ("av", "both")),
    3: (("ggp", "both"), ("fc", "both"), ("hav", "both"), ("gav", "both")),
}

#: Kin classes: name -> (definition, ((primitive, side), ...)). ``side`` says where the ego is
#: in the primitive's pair: ``"a"`` (the relative is ``b``), ``"b"`` (the relative is ``a``) or
#: ``"both"``. ``degree_k`` classes are built from :data:`_DEGREE` (closest degree only).
KIN_CLASSES: dict[str, tuple[str, tuple]] = {
    "parents": ("mother and father (known ones)", (("po", "b"),)),
    "offspring": ("individuals of whom the ego is a parent", (("po", "a"),)),
    "full_siblings": ("same mother and same father", (("fs", "both"),)),
    "maternal_half_siblings": ("same mother, different known fathers", (("mhs", "both"),)),
    "paternal_half_siblings": ("same father, different known mothers", (("phs", "both"),)),
    "half_siblings": ("maternal or paternal half siblings", (("mhs", "both"), ("phs", "both"))),
    "siblings": ("full or half siblings", (("fs", "both"), ("mhs", "both"), ("phs", "both"))),
    "grandparents": ("parents of parents", (("gp", "b"),)),
    "grandchildren": ("offspring of offspring", (("gp", "a"),)),
    "aunts_uncles": ("full siblings of a parent", (("av", "b"),)),
    "half_aunts_uncles": ("half siblings of a parent", (("hav", "b"),)),
    "aunts_uncles_any": ("full or half siblings of a parent", (("av", "b"), ("hav", "b"))),
    "nieces_nephews": ("offspring of a full sibling", (("av", "a"),)),
    "first_cousins": ("a parent of each are full siblings", (("fc", "both"),)),
    "half_first_cousins": ("a parent of each are half siblings", (("hfc", "both"),)),
    "cousins_any": ("a parent of each are full or half siblings (share a grandparent, no parent)",
                    (("fc", "both"), ("hfc", "both"))),
    "degree_1": ("first-degree relatives: parents, offspring, full siblings", _DEGREE[1]),
    "degree_2": ("second-degree relatives, not first: grandparents, grandchildren, half "
                 "siblings, aunts and uncles, nieces and nephews", _DEGREE[2]),
    "degree_3": ("third-degree relatives, not closer: great-grandparents and -grandchildren, "
                 "first cousins, half aunts and uncles (and half nieces and nephews), great-aunts "
                 "and -uncles (and grandnieces and -nephews)", _DEGREE[3]),
    "degree_1to3": ("relatives of degree 1 to 3", _DEGREE[1] + _DEGREE[2] + _DEGREE[3]),
}


def _primitive(ped: Pedigree, name: str, cache: dict | None) -> np.ndarray:
    if cache is None:
        return KIN_PRIMITIVES[name](ped)
    key = ("kin_primitive", name)
    if key not in cache:
        cache[key] = KIN_PRIMITIVES[name](ped)
    return cache[key]


def _class_keys(ped, parts, ego_mask, among_mask, cache) -> np.ndarray:
    """Sorted unique ``ego * n + relative`` keys of one class."""
    n = np.int64(ped.n)
    keys = []
    for prim, side in parts:
        p = _primitive(ped, prim, cache)
        a, b = p[:, 0], p[:, 1]
        if side in ("a", "both"):
            ok = ego_mask[a] & among_mask[b]
            keys.append(a[ok] * n + b[ok])
        if side in ("b", "both"):
            ok = ego_mask[b] & among_mask[a]
            keys.append(b[ok] * n + a[ok])
    if not keys:
        return np.zeros(0, dtype=np.int64)
    return R._sorted_unique(np.concatenate(keys))


def kin_counts(ped: Pedigree, ids, classes=None, *, among=None,
               cache: dict | None = None) -> dict[str, np.ndarray]:
    """Number of relatives of each class (:data:`KIN_CLASSES`) of each of ``ids``.

    Parameters
    ----------
    ped : Pedigree
    ids : (k,) int
        The egos.
    classes : sequence of str, optional
        Default every class.
    among : (m,) int, optional
        Count only relatives in this set (default: anyone in the pedigree).
    cache : dict, optional
        Holds the population-wide pair lists of the primitives across calls.

    Returns
    -------
    dict
        class -> (k,) int32 counts, in the order of ``ids``.
    """
    ids = np.asarray(ids, dtype=np.int64)
    classes = list(KIN_CLASSES) if classes is None else list(classes)
    unknown = [c for c in classes if c not in KIN_CLASSES]
    if unknown:
        raise ValueError(f"unknown kin classes {unknown}; use {list(KIN_CLASSES)}")
    ego_mask = np.zeros(ped.n, dtype=bool)
    ego_mask[ids] = True
    if among is None:
        among_mask = np.ones(ped.n, dtype=bool)
    else:
        among_mask = np.zeros(ped.n, dtype=bool)
        among_mask[np.asarray(among, dtype=np.int64)] = True
    n = np.int64(ped.n)
    pos = np.full(ped.n, -1, dtype=np.int64)
    pos[ids] = np.arange(ids.size)

    def per_ego(keys):
        return np.bincount(pos[keys // n], minlength=ids.size).astype(np.int32)

    out = {}
    deg_keys: dict[int, np.ndarray] = {}

    def degree(k):
        if k not in deg_keys:
            keys = _class_keys(ped, _DEGREE[k], ego_mask, among_mask, cache)
            for j in range(1, k):
                keys = keys[~np.isin(keys, degree(j), assume_unique=True)]
            deg_keys[k] = keys
        return deg_keys[k]

    for c in classes:
        if c.startswith("degree_1to"):
            out[c] = sum(per_ego(degree(k)) for k in (1, 2, 3))
        elif c.startswith("degree_"):
            out[c] = per_ego(degree(int(c.split("_")[1])))
        else:
            out[c] = per_ego(_class_keys(ped, KIN_CLASSES[c][1], ego_mask, among_mask, cache))
    return out


# -- mate-pair histories -----------------------------------------------------------------------

def separation_after_birth(ped: Pedigree, ids, birth_year, history: MatePairHistory,
                           within: float) -> tuple[np.ndarray, np.ndarray]:
    """Whether each ego's parents separated within ``within`` years after the ego's birth.

    Returns ``(egos, separated)``: the egos among ``ids`` with both parents known and a spell
    of their parents in the history (`MatePairHistory.spell_of_birth`), and for each whether
    that spell's separation year ``s`` satisfies ``0 <= s - birth_year <= within``.
    """
    ids = np.asarray(ids, dtype=np.int64)
    year = np.asarray(birth_year, dtype=np.float64)
    mo, fa = ped.mother[ids], ped.father[ids]
    known = (mo >= 0) & (fa >= 0)
    spell = np.full(ids.size, -1, dtype=np.int64)
    spell[known] = history.spell_of_birth(mo[known], fa[known], year[ids[known]])
    has = spell >= 0
    gap = history.separated[spell[has]] - year[ids[has]]
    with np.errstate(invalid="ignore"):
        sep = (gap >= 0) & (gap <= within)
    return ids[has], sep


def remating_after_separation(ped: Pedigree, ids, birth_year, history: MatePairHistory,
                              within: float, max_age: float | None = 45.0,
                              parents_only: bool = True) -> tuple[np.ndarray, np.ndarray]:
    """Whether each separation of an ego is followed by a new mate pair within ``within`` years.

    The events are the spells of ``ids`` (as female or male member) that separated, with the
    ego aged under ``max_age`` at the separation (``None``: any age) and, when
    ``parents_only``, the ego a parent (with at least one offspring). An event is followed when
    the ego has a spell with a different partner formed at ``s <= formed <= s + within``.

    Returns ``(ego of each event, followed)``.
    """
    ids = np.asarray(ids, dtype=np.int64)
    year = np.asarray(birth_year, dtype=np.float64)
    h = history
    person = np.concatenate([h.female, h.male])
    partner = np.concatenate([h.male, h.female])
    formed = np.concatenate([h.formed, h.formed])
    sep = np.concatenate([h.separated, h.separated])
    ego_mask = np.zeros(ped.n, dtype=bool)
    ego_mask[ids] = True
    if parents_only:
        ego_mask &= np.diff(ped._off_indptr) > 0
    ev = ego_mask[person] & ~np.isnan(sep)
    if max_age is not None:
        with np.errstate(invalid="ignore"):
            ev &= (sep - year[np.minimum(person, ped.n - 1)]) < max_age
    ev = np.flatnonzero(ev)
    if ev.size == 0:
        return np.zeros(0, dtype=np.int64), np.zeros(0, dtype=bool)
    lo_year = float(min(formed.min(), sep[ev].min()))
    width = float(np.nanmax(np.r_[formed, sep[ev] + within]) - lo_year) + 2.0

    def n_formed_in(group_of_spell, group_of_event):
        """Spells of each event's group formed in [s, s + within]."""
        k = group_of_spell * width + (formed - lo_year)
        k.sort()
        q = group_of_event * width + (sep[ev] - lo_year)
        return (np.searchsorted(k, q + within, "right") - np.searchsorted(k, q, "left"))

    any_new = n_formed_in(person.astype(np.float64), person[ev].astype(np.float64))
    _, pair_id = np.unique(np.column_stack([person, partner]), axis=0, return_inverse=True)
    pair_id = pair_id.ravel().astype(np.float64)
    same = n_formed_in(pair_id, pair_id[ev])
    return person[ev], (any_new - same) > 0
