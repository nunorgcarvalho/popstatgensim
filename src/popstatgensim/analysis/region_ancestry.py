"""Region ancestry shares carried down the pedigree, and expected place statistics from them.

Each founder belongs to one region (or carries a vector of region proportions). A person's
**region share** a_i(r) is the expected fraction of their genome that descends from founders of
region r: a founder's is its label (one-hot) and a child's is the mean of its parents'. This is
exact (dyadic fractions, exact in float64 for fewer than 52 generations) and needs no genome.

With founders exchangeable within a region, the expected founder background IBD of two people is
sum_rs a_i(r) a_j(s) b_rs (``analysis.founder_ibd``). Over the pairs of two places it only needs
the per-place sums S_p = sum_{i in p} a_i and Q_p = sum_{i in p} a_i a_i^T:

* between places p != q: sum_{i in p, j in q} a_i^T B a_j = S_p^T B S_q;
* within place p (pairs i < j): (S_p^T B S_p - trace(B Q_p)) / 2.

So no statistic here loops over pairs of people; only an explicit list of left-out pairs (close
relatives) is subtracted one by one.

Interfaces from the other parts (stated in the structured-founders tasks):
* the **region map** (Part B): an int array of length n_cells giving each cell's region 0..K-1;
* the **founder region labels** (Part A): an int array, one per founder (generation 0, in index
  order), or a (n_founders, K) array of proportions. `founder_labels_from_cells` derives labels
  from founders' cells and a region map, which is what Part A's placement implies.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

__all__ = ["founder_labels_from_cells", "region_shares", "region_shares_of", "PlaceSums",
           "place_sums", "expected_place_pairs", "place_pair_counts", "expected_place_fst",
           "within_between_ratio"]


def founder_labels_from_cells(founder_cell, region_map) -> np.ndarray:
    """Region label of each founder from its cell (index into ``region_map``; -1 is an error).
    ``region_map`` is a `population.regions.RegionMap` or its ``region`` array (n_cells,)."""
    c = np.asarray(founder_cell, dtype=np.int64)
    rm = np.asarray(getattr(region_map, "region", region_map), dtype=np.int64)
    if c.size and (c.min() < 0 or c.max() >= rm.size):
        raise ValueError(f"founder cells must be in 0..{rm.size - 1}")
    return rm[c]


def _founder_matrix(founder_regions, n0: int, n_regions, dtype) -> np.ndarray:
    fr = np.asarray(founder_regions)
    if fr.shape[0] != n0:
        raise ValueError(f"{fr.shape[0]} founder labels for {n0} founders")
    if fr.ndim == 1:
        fr = fr.astype(np.int64)
        K = int(fr.max()) + 1 if n_regions is None else int(n_regions)
        if fr.min() < 0 or fr.max() >= K:
            raise ValueError(f"founder region labels must be in 0..{K - 1}")
        A = np.zeros((n0, K), dtype)
        A[np.arange(n0), fr] = 1.0
        return A
    if fr.ndim != 2:
        raise ValueError("founder_regions must be (n_founders,) labels or (n_founders, K) shares")
    A = fr.astype(dtype)
    if not np.allclose(A.sum(1), 1.0):
        raise ValueError("founder region proportions must sum to 1 per founder")
    return A


def region_shares(mother, father, starts, founder_regions, n_regions: int | None = None,
                  keep=None, dtype=np.float64) -> np.ndarray:
    """Region shares of every individual (or of ``keep``) from founder region labels.

    Parameters
    ----------
    mother, father : (n,) int
        Global parent indices; -1 for founders (generation 0).
    starts : (G + 1,) int
        Row where each generation starts (generation g is rows starts[g]:starts[g+1]); parents
        come from earlier rows.
    founder_regions : (n_founders,) int labels or (n_founders, K) proportions
    n_regions : int, optional
        K (default: the largest label + 1).
    keep : (m,) int, optional
        Global indices whose shares are returned (default all). Generations that no later
        generation needs are freed, so memory stays near a few generations plus ``keep``.

    Returns
    -------
    (m, K) array, rows in the order of ``keep``.
    """
    mother = np.asarray(mother)
    father = np.asarray(father)
    starts = np.asarray(starts, dtype=np.int64)
    G = starts.size - 1
    n = int(starts[-1])
    A0 = _founder_matrix(founder_regions, int(starts[1] - starts[0]), n_regions, dtype)
    K = A0.shape[1]
    keep = np.arange(n) if keep is None else np.asarray(keep, dtype=np.int64)
    out = np.empty((keep.size, K), dtype)
    keep_gen = np.searchsorted(starts, keep, side="right") - 1
    # the earliest parent row any generation >= g needs
    lo = np.full(G + 1, n, dtype=np.int64)
    for g in range(G - 1, 0, -1):
        s, e = starts[g], starts[g + 1]
        lo[g] = min(lo[g + 1], int(mother[s:e].min()), int(father[s:e].min()))
    blocks = {0: A0}

    def gather(idx):
        gen = np.searchsorted(starts, idx, side="right") - 1
        res = np.empty((idx.size, K), dtype)
        for g in np.unique(gen):
            m = gen == g
            res[m] = blocks[int(g)][idx[m] - starts[g]]
        return res

    for g in range(G):
        if g > 0:
            s, e = starts[g], starts[g + 1]
            blocks[g] = 0.5 * (gather(mother[s:e]) + gather(father[s:e]))
        m = keep_gen == g
        if m.any():
            out[m] = blocks[g][keep[m] - starts[g]]
        for h in [h for h in blocks if starts[h + 1] <= lo[min(g + 1, G)]]:
            del blocks[h]
    return out


def region_shares_of(pop, founder_regions, n_regions: int | None = None, keep=None,
                     dtype=np.float64) -> np.ndarray:
    """`region_shares` for a `Population` (its individuals table)."""
    ind = pop.individuals
    starts = [ind.generation_slice(g).start for g in range(ind.n_generations)] + [ind.n]
    return region_shares(ind.mother, ind.father, starts, founder_regions, n_regions, keep, dtype)


@dataclass
class PlaceSums:
    """Per-place sums of region shares: ``n`` (P,) people, ``S`` (P, K) sum of a_i, ``Q``
    (P, K, K) sum of a_i a_i^T. Mean shares per place are ``S / n``."""

    n: np.ndarray
    S: np.ndarray
    Q: np.ndarray

    @property
    def mean(self) -> np.ndarray:
        with np.errstate(invalid="ignore", divide="ignore"):
            return self.S / self.n[:, None]

    def to_dict(self) -> dict:
        return {"n": self.n.tolist(), "S": self.S.tolist(), "Q": self.Q.tolist()}


def place_sums(shares, place, n_places: int | None = None) -> PlaceSums:
    """Sums of a and a a^T per place (``place`` aligned with the rows of ``shares``; negative =
    no place, left out)."""
    a = np.asarray(shares, dtype=np.float64)
    p = np.asarray(place, dtype=np.int64)
    ok = p >= 0
    P = int(p[ok].max()) + 1 if n_places is None else int(n_places)
    K = a.shape[1]
    n = np.bincount(p[ok], minlength=P).astype(float)
    S = np.zeros((P, K))
    np.add.at(S, p[ok], a[ok])
    Q = np.zeros((P, K, K))
    for r in range(K):                       # K bincounts, no (n, K, K) temporary
        for s in range(r, K):
            v = np.bincount(p[ok], weights=a[ok, r] * a[ok, s], minlength=P)
            Q[:, r, s] = v
            Q[:, s, r] = v
    return PlaceSums(n, S, Q)


def _drop_rows(drop, shares, place):
    d = np.asarray(drop, dtype=np.int64).reshape(-1, 2)
    p = np.asarray(place, dtype=np.int64)
    ok = (p[d[:, 0]] >= 0) & (p[d[:, 1]] >= 0)
    return d[ok], p


def expected_place_pairs(sums: PlaceSums, b, *, drop=None, shares=None, place=None) -> np.ndarray:
    """Expected founder-background segments summed over the pairs of each place pair.

    Parameters
    ----------
    sums : PlaceSums
    b : (K, K, n_bands)
        Expected segments per person pair by region pair (``FounderIBD.per_person_pair``).
    drop : (d, 2) int, optional
        Left-out pairs (rows of ``shares``, e.g. close relatives); needs ``shares`` and ``place``.

    Returns
    -------
    (n_bands, P, P) symmetric: [p, q] sums over pairs with one person in p and one in q
    (p != q); [p, p] over the pairs within p.
    """
    b = np.asarray(b, dtype=np.float64)
    S, Q = sums.S, sums.Q
    E = np.einsum("pr,rsk,qs->kpq", S, b, S)
    within = 0.5 * (np.einsum("pr,rsk,ps->kp", S, b, S) - np.einsum("prs,rsk->kp", Q, b))
    P = S.shape[0]
    ii = np.arange(P)
    E[:, ii, ii] = within
    if drop is not None and len(drop):
        d, p = _drop_rows(drop, shares, place)
        a = np.asarray(shares, dtype=np.float64)
        v = np.einsum("nr,rsk,ns->nk", a[d[:, 0]], b, a[d[:, 1]])
        pa, pb = p[d[:, 0]], p[d[:, 1]]
        for k in range(b.shape[2]):
            np.subtract.at(E[k], (pa, pb), v[:, k])
            off = pa != pb
            np.subtract.at(E[k], (pb[off], pa[off]), v[off, k])
    return E


def place_pair_counts(n, *, drop=None, place=None) -> np.ndarray:
    """(P, P) number of person pairs per place pair: n_p n_q off the diagonal, n_p (n_p - 1) / 2
    on it, less the ``drop`` pairs (rows into ``place``)."""
    n = np.asarray(n, dtype=np.float64)
    N = np.outer(n, n)
    np.fill_diagonal(N, n * (n - 1) / 2)
    if drop is not None and len(drop):
        p = np.asarray(place, dtype=np.int64)
        d = np.asarray(drop, dtype=np.int64).reshape(-1, 2)
        pa, pb = p[d[:, 0]], p[d[:, 1]]
        ok = (pa >= 0) & (pb >= 0)
        pa, pb = pa[ok], pb[ok]
        np.subtract.at(N, (pa, pb), 1.0)
        off = pa != pb
        np.subtract.at(N, (pb[off], pa[off]), 1.0)
    return N


def expected_place_fst(sums: PlaceSums, T, *, t_offset: float = 0.0, drop=None, shares=None,
                       place=None) -> dict:
    """Founder-side F_ST between places from region shares and the founders' mean pairwise
    coalescence times ``T`` (K, K) (``founder_ibd.deme_fst(...)["T"]``).

    Expected pairwise diversity of two people is proportional to sum_rs a_i(r) a_j(s) (T_rs + R)
    with R = ``t_offset`` (the run-in length), which counts only the founders' part: coalescence
    inside the run-in (its own drift) is left out, so this is the structure the founders carry,
    not the full F_ST. Hudson's F_ST_pq = 1 - (pi_pp + pi_qq) / (2 pi_pq), pi the mean over the
    place pairs' person pairs. Returns ``pi`` (P, P) and ``fst`` (P, P)."""
    T = np.asarray(T, dtype=np.float64) + float(t_offset)
    E = expected_place_pairs(sums, T[..., None], drop=drop, shares=shares, place=place)[0]
    N = place_pair_counts(sums.n, drop=drop, place=place)
    with np.errstate(invalid="ignore", divide="ignore"):
        pi = E / N
        d = np.diag(pi)
        fst = 1.0 - (d[:, None] + d[None, :]) / (2.0 * pi)
    np.fill_diagonal(fst, 0.0)
    return {"pi": pi, "fst": fst}


def within_between_ratio(E, N) -> np.ndarray:
    """Within-place over between-place rate per band, from (n_bands, P, P) symmetric segment
    sums ``E`` (counts or expectations) and (P, P) pair counts ``N``."""
    E = np.asarray(E, dtype=np.float64)
    N = np.asarray(N, dtype=np.float64)
    iu = np.triu_indices(N.shape[0], 1)
    with np.errstate(invalid="ignore", divide="ignore"):
        w = np.trace(E, axis1=1, axis2=2) / np.trace(N)
        bt = E[:, iu[0], iu[1]].sum(-1) / N[iu].sum()
        return w / bt
