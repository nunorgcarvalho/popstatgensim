"""The sampling code as it was before the stage language (cohort/sampling.py at integration
1990c6a), kept verbatim as the reference the re-expressed presets must reproduce member for
member under the same seed."""

from __future__ import annotations

import numpy as np

from popstatgensim.core.rng import Streams

def _year_weights(yob: np.ndarray, quantiles) -> np.ndarray:
    """Relative participation weights (mean 1 over ``yob``) that give the integer birth years
    ``yob`` the distribution with equally spaced ``quantiles`` (uniform between them)."""
    qs = np.asarray(quantiles, dtype=float)
    years = np.arange(np.floor(qs[0]), np.ceil(qs[-1]))
    # target mass of [y, y + 1): the piecewise-linear quantile function's CDF
    cdf = np.interp(np.append(years, years[-1] + 1), qs, np.linspace(0.0, 1.0, qs.size))
    target = np.diff(cdf)
    yi = yob.astype(np.int64)
    lo = int(years[0])
    have = np.bincount(np.clip(yi - lo, 0, years.size), minlength=years.size + 1)[:years.size]
    dens = np.zeros(years.size)
    ok = have > 0
    dens[ok] = target[ok] / (have[ok] / yob.size)
    k = yi - lo
    inside = (k >= 0) & (k < years.size)
    w = np.zeros(yob.size)
    w[inside] = dens[k[inside]]
    m = w.mean()
    if m <= 0:
        raise ValueError("no eligible birth year inside year_quantiles")
    return w / m


def _first_degree_hits(ind, members: np.ndarray, eligible: np.ndarray
                       ) -> tuple[np.ndarray, np.ndarray]:
    """Two (n,) int64 arrays: for every individual, how many members are its parent or child,
    and how many are its full sibling (0 outside ``eligible`` and for members)."""
    n = ind.n
    mo, fa = np.asarray(ind.mother), np.asarray(ind.father)
    is_m = np.zeros(n, dtype=bool)
    is_m[members] = True
    po = np.zeros(n, dtype=np.int64)
    # parents of members
    for par in (mo[members], fa[members]):
        par = par[par >= 0]
        po += np.bincount(par, minlength=n)
    # children of members
    child = np.flatnonzero((mo >= 0) & (fa >= 0))
    po[child] += is_m[mo[child]].astype(np.int64) + is_m[fa[child]].astype(np.int64)
    # full siblings of members (same couple)
    fs = np.zeros(n, dtype=np.int64)
    key = mo[child] * np.int64(n) + fa[child]
    keys, inv = np.unique(key, return_inverse=True)
    per = np.bincount(inv, weights=is_m[child], minlength=keys.size).astype(np.int64)
    fs[child] += per[inv] - is_m[child]
    for h in (po, fs):
        h[~eligible] = 0
        h[members] = 0
    return po, fs


def _mate_hits(unions, members: np.ndarray, eligible: np.ndarray, n: int) -> np.ndarray:
    """(n,) int64: for every individual, how many members are its mates (0 outside
    ``eligible`` and for members)."""
    um, uf = np.asarray(unions.mother), np.asarray(unions.father)
    is_m = np.zeros(n, dtype=bool)
    is_m[members] = True
    hits = (np.bincount(um, weights=is_m[uf], minlength=n)
            + np.bincount(uf, weights=is_m[um], minlength=n)).astype(np.int64)
    hits[~eligible] = 0
    hits[members] = 0
    return hits



def legacy_sample(pop, design, *, seed=None
                  ):
    """The legacy draw of a `SamplingDesign`: (members, enriched, n_eligible)."""
    ind = pop.individuals
    attrs = ind.attrs
    if "birth_year" not in attrs:
        raise LookupError("sampling designs need birth years: call "
                               "popstatgensim.population.assign_birth_years(pop) first")
    year = np.asarray(attrs["birth_year"])
    known = np.isfinite(year)
    eligible = known.copy()
    if design.birth_window is not None:
        yob = np.floor(np.where(known, year, 0.0))
        eligible &= (yob >= design.birth_window[0]) & (yob <= design.birth_window[1])
    pool = np.flatnonzero(eligible)
    streams = Streams(seed) if seed is not None else pop.streams
    rng = streams.get("sampling", 0)
    w = (None if design.year_quantiles is None
         else _year_weights(np.floor(year[pool]), design.year_quantiles))
    if design.n is not None:
        if design.n > pool.size:
            raise ValueError(f"cannot recruit {design.n} of {pool.size} eligible individuals")
        p = None if w is None else w / w.sum()
        base = np.sort(rng.choice(pool, size=design.n, replace=False, p=p))
    else:
        p = design.fraction if w is None else np.minimum(1.0, design.fraction * w)
        base = pool[rng.random(pool.size) < p]
    added = np.zeros(0, dtype=np.int64)
    e_fs = design.enrich if design.enrich_siblings is None else design.enrich_siblings
    e_po = (design.enrich if design.enrich_parent_offspring is None
            else design.enrich_parent_offspring)
    if (e_fs > 0 or e_po > 0) and base.size:
        h_po, h_fs = _first_degree_hits(ind, base, eligible)
        cand = np.flatnonzero(h_po + h_fs)
        p = 1.0 - (1.0 - e_po) ** h_po[cand] * (1.0 - e_fs) ** h_fs[cand]
        added = cand[streams.get("sampling", 1).random(cand.size) < p]
    if design.enrich_mates > 0 and base.size:
        so_far = np.union1d(base, added)
        hits = _mate_hits(pop.unions, so_far, eligible, ind.n)
        cand = np.flatnonzero(hits)
        p = 1.0 - (1.0 - design.enrich_mates) ** hits[cand]
        added = np.union1d(added, cand[streams.get("sampling", 2).random(cand.size) < p])
    members = np.union1d(base, added)
    enriched = np.isin(members, added)
    return members, enriched, int(pool.size)
