"""Short-time-frame run-in pilot (D-0139): 50 generations with geography and two mating regimes.

Measurement only. The UK-like population (``simulation:ukb_like@4``: realistic founders, the map
of Britain, dispersal, family moves, age-matched mating) is run for ``--generations`` (50)
generations instead of its usual 10, and its UK Biobank-like cohort is drawn from the end. Two
arms with the same seeds:

* ``A``: the trait regime in every generation;
* ``B``: the profile's own mating (geography only: local mating, dispersal, partners matched by
  age, no trait) for ``--switch`` (38) generations, then the trait regime for the rest.

The trait regime is the profile's mating with its assortment index widened from age alone to
age plus the trait ``y`` (``Assortment(r, on={"age": w_age, "y": w_y})``): the package matches
mates on one index, so a trait cannot be added beside age as a second, separate assortment (see
the note in ``validation/deep_time/runin_pilot.md``). The switch is ``Population.run(k,
mating=...)``, which the package already has. A third subcommand, ``ten``, runs the usual 10
generations with the same seed, for the distant-relative comparison.

What is measured (aggregates only), per arm:

* cost per stage: the pedigree (mating, ages, tables), drawing crossovers, carrying the causal
  sites (splicing their haplotype bits at each meiosis, then evaluating the traits), composing
  the cohort's founder mosaics through every generation of ancestors, decoding the cohort's
  dosages at array density (716,197 sites; one chromosome, scaled), and the founder segments per
  haplotype at the end; peak RSS after each stage (``ru_maxrss``, monotonic);
* every 5 generations, during the run: differentiation (Hudson F_ST, ratio of averages over
  marker sites with founder MAF >= 5%) between neighboring 20 km cells and between 100 km
  regions, from the haplotype bits the store carries for the marker trait's sites; every
  generation, the mate correlations (``y``, its genetic value, age) and the genetic variance;
* after the run: IBD sharing (segments >= 2 cM) against the distance between birth cells among
  a random sample of each 10th generation;
* item 1: every IBD segment of at least 2, 3 and 4 cM between cohort members, by the generation
  of its common ancestor. The ancestor is found by composing the cohort's mosaics again with the
  haplotypes of generation G as the labels (G in ``LEVELS``): two haplotypes share a
  generation-G label over a stretch exactly when their lineages there meet at or after G. A
  segment is put at the most recent level whose shared stretches cover at least half of it;
* item 3: the trait's genetic variance, h2, the mate correlations, and the share of the genetic
  variance from covariance between causal sites on different chromosomes;
* item 4: cohort pairs by pedigree kinship degree (KING-style bins on kinship, degrees 1-6),
  through common ancestors within 10 and 14 generations, and the same from the IBD segments
  (total length of segments >= 2 cM / 4L).

Run (one job per arm): ``PYTHONPATH=src python validation/deep_time/runin_pilot.py arm --arm A
--n-cohort 5000 --seed 101 --out DIR`` and ``... ten --regime profile --n-cohort 5000 ...``.
Writes ``DIR/<tag>.json``. Peak memory of the whole job from ``/usr/bin/time -v``.
"""

from __future__ import annotations

import argparse
import json
import os
import resource
import time
from types import SimpleNamespace

import numpy as np

SIM = "simulation:ukb_like@4"
ARRAY_SITES = 716_197            # the UK Biobank array's sites (docs/architecture/ukb_like_cohort.md)
LENGTHS = (2.0, 3.0, 4.0)        # detection thresholds (cM)
#: label generations for the common-ancestor bins (generation index, founders 0, latest 50)
LEVELS = (0, 1, 10, 20, 30, 40, 45, 48)
#: trait regime: index correlation and weights (standardized sources); with independent age and
#: trait, the mates' correlation on each source is about r * w^2 / sum(w^2): 0.70 on age and 0.25
#: on y at r = 0.95
REGIME = {"r": 0.95, "age": 0.858, "y": 0.513}
TRAITS = {"traits": [
    {"name": "y", "components": [{"kind": "additive", "var": 0.5, "n_causal": 1000},
                                 {"kind": "noise", "var": 0.5}]}],
    "correlations": []}
N_MARKERS = 2000                 # neutral sites for F_ST (founder MAF >= 5%), decoded after the run
KING_BINS = {d: (2.0 ** -(d + 1.5), 2.0 ** -(d + 0.5)) for d in range(1, 7)}
DIST_BINS = (0.0, 1e-9, 50.0, 100.0, 200.0, 400.0, np.inf)   # km: same cell, then bands


def peak_gb() -> float:
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1e6


def log(msg: str) -> None:
    print(time.strftime("[%H:%M:%S] ") + msg, flush=True)


# -- the population ---------------------------------------------------------------------------

def trait_mating(base):
    from popstatgensim.mating import Assortment

    a = Assortment(r=REGIME["r"], on={"age": REGIME["age"], "y": REGIME["y"]})
    return base.replace(assortment=a)


def build(n_cohort: int, seed: int, sites: int):
    import popstatgensim as psg
    from popstatgensim import profiles

    sim = profiles.simulation(SIM)
    pop = sim.population(n_cohort, seed=seed, run=False,
                         genome=psg.GenomeMap.human_like(sites), traits=TRAITS,
                         storage_options={"lazy_founders": True})
    return sim, pop


class SpliceTimer:
    """Wall time spent splicing the tracked (causal and marker) sites' bits at each meiosis."""

    def __init__(self, store):
        self.total = 0.0
        fn = store._splice_tracked

        def timed(*a, **k):
            t = time.perf_counter()
            try:
                return fn(*a, **k)
            finally:
                self.total += time.perf_counter() - t
        store._splice_tracked = timed


# -- per-generation recorders -----------------------------------------------------------------

def _corr(a, b) -> float:
    a, b = np.asarray(a, float), np.asarray(b, float)
    ok = np.isfinite(a) & np.isfinite(b)
    if ok.sum() < 3:
        return float("nan")
    return float(np.corrcoef(a[ok], b[ok])[0, 1])


def mate_stats(pop, g: int) -> dict:
    """Mate correlations of the unions that made generation ``g``, and the genetic variance."""
    from popstatgensim.population.ages import BIRTH_YEAR_ATTR

    u = pop.unions
    sel = np.flatnonzero(np.asarray(u.generation) == g)
    m, f = np.asarray(u.mother)[sel], np.asarray(u.father)[sel]
    v = pop.values
    by = np.asarray(pop.individuals.attrs[BIRTH_YEAR_ATTR], dtype=float)
    rows = pop.individuals.generation_slice(g)
    out = {"rho_age": _corr(by[m], by[f]), "n_unions": int(sel.size)}
    try:
        gval = v.get("y", "additive", individuals=rows)
    except Exception:          # arm B before the switch: no trait is evaluated
        return out
    yval = v.get("y", None, individuals=rows)
    out.update({"rho_y": _corr(v.get("y", None, individuals=m), v.get("y", None, individuals=f)),
                "rho_g": _corr(v.get("y", "additive", individuals=m),
                               v.get("y", "additive", individuals=f)),
                "V_A": float(np.nanvar(gval)), "V_Y": float(np.nanvar(yval))})
    return out


def cell_geometry(pop):
    """Deme coordinates (km), 100 km region of each deme, and the neighboring-cell pairs."""
    S = pop.structure
    xy = np.asarray(S.coords, dtype=float)
    reg_key = np.floor(xy / 100.0).astype(np.int64)
    _, region = np.unique(reg_key[:, 0] * 100_000 + reg_key[:, 1], return_inverse=True)
    d = np.sqrt(((xy[:, None, :] - xy[None, :, :]) ** 2).sum(-1))
    cell = float(np.min(d[d > 0]))
    a, b = np.nonzero(np.triu(np.abs(d - cell) < 1e-6 * cell, 1))
    return xy, region.reshape(-1), np.column_stack([a, b])


def _group_freqs(G: np.ndarray, groups: np.ndarray, K: int):
    """(K, m) allele frequencies and (K,) sizes of groups 0..K-1 from (n, m) dosages."""
    import scipy.sparse as sp

    n = G.shape[0]
    M = sp.csr_matrix((np.ones(n), (groups, np.arange(n))), shape=(K, n))
    sizes = np.asarray(M.sum(1)).reshape(-1)
    out = np.zeros((K, G.shape[1]))
    for c0 in range(0, G.shape[1], 256):
        out[:, c0:c0 + 256] = M @ G[:, c0:c0 + 256].astype(np.float32)
    with np.errstate(invalid="ignore", divide="ignore"):
        return out / (2.0 * sizes[:, None]), sizes


def hudson_fst(p, n, pairs) -> float:
    """Hudson's F_ST (ratio of averages over sites, then over pairs) for group pairs."""
    a, b = pairs[:, 0], pairs[:, 1]
    ok = (n[a] > 1) & (n[b] > 1)
    a, b = a[ok], b[ok]
    if a.size == 0:
        return float("nan")
    pa, pb = p[a], p[b]
    na, nb = 2 * n[a][:, None], 2 * n[b][:, None]
    num = (pa - pb) ** 2 - pa * (1 - pa) / (na - 1) - pb * (1 - pb) / (nb - 1)
    den = pa * (1 - pb) + pb * (1 - pa)
    return float(np.nansum(num) / np.nansum(den))


def generation_sample(pop, g: int, n: int, seed: int) -> np.ndarray:
    """A random sample (sorted global ids) of generation ``g``."""
    rows = pop.individuals.generation_slice(g)
    rng = np.random.default_rng(seed + 1000 * g)
    k = min(n, rows.stop - rows.start)
    return np.sort(rng.choice(np.arange(rows.start, rows.stop), size=k, replace=False))


def fst_stats(pop, ids: np.ndarray, geom, markers: np.ndarray) -> dict:
    """F_ST among the birth cells and regions of the sample ``ids`` (one generation)."""
    xy, region, nbr = geom
    deme = np.asarray(pop.individuals.deme, dtype=np.int64)[ids]
    G = pop.genome.genotypes(ids, sites=markers)
    D = xy.shape[0]
    pc, nc = _group_freqs(G, deme, D)
    R = int(region.max()) + 1
    pr, nr = _group_freqs(G, region[deme], R)
    ra, rb = np.triu_indices(R, 1)
    rng = np.random.default_rng(0)
    fa, fb = rng.integers(0, D, 20_000), rng.integers(0, D, 20_000)
    far = np.sqrt(((xy[fa] - xy[fb]) ** 2).sum(1)) > 300
    return {"fst_neighbor_cells": hudson_fst(pc, nc, nbr),
            "fst_regions": hudson_fst(pr, nr, np.column_stack([ra, rb])),
            "fst_far_cells": hudson_fst(pc, nc, np.column_stack([fa[far], fb[far]])),
            "n_markers": int(markers.size), "n_sample": int(ids.size)}


def make_recorder():
    def rec(pop, g):
        return mate_stats(pop, g)
    return rec


# -- IBD --------------------------------------------------------------------------------------

def fake_pop(map_, mosaics_fn):
    return SimpleNamespace(genome=SimpleNamespace(map=map_, mosaics=mosaics_fn))


def relabeled(pop, ids: np.ndarray, G: int):
    """Mosaics (rows 2r, 2r+1 for ids[r]; ``ids`` sorted unique, all of generation >= G) whose
    labels are the haplotypes of generation ``G`` (2l + h for local individual l of G)."""
    from popstatgensim.genome.mosaic import Mosaic, compose, concat
    from popstatgensim.genome.store import _hap_rows

    st = pop.genome
    starts = st._starts
    gen_of = np.searchsorted(starts, ids, side="right") - 1
    if gen_of.min() < G:
        raise ValueError("every id must be of generation >= G")
    nG = int(starts[G + 1] - starts[G])
    need: dict[int, np.ndarray] = {}
    for g in np.unique(gen_of):
        need[int(g)] = ids[gen_of == g]
    for g in range(int(gen_of.max()), G, -1):
        if g not in need:
            continue
        par = np.unique(st._meiosis_parents(g, need[g] - starts[g]))
        need[g - 1] = np.union1d(need[g - 1], par) if (g - 1) in need else par
    asked = {int(g) for g in np.unique(gen_of)}
    built: dict[int, tuple] = {}
    ident = Mosaic.identity(2 * nG)
    built[G] = (np.arange(starts[G], starts[G + 1], dtype=np.int64), ident)
    for g in sorted(k for k in need if k > G):
        ids_g = need[g]
        local = ids_g - starts[g]
        t = st._meiosis_records(g, _hap_rows(local).reshape(-1))
        pog = st._meiosis_parents(g, local)
        p_ids, p_rep = built[g - 1]
        pidx = np.searchsorted(p_ids, pog)
        built[g] = (ids_g, compose(p_rep, pidx, t))
        if (g - 1) not in asked:
            del built[g - 1]
    parts = []
    for g in sorted(asked):
        b_ids, b_rep = built[g]
        sel = ids[gen_of == g]
        parts.append(b_rep.take(_hap_rows(np.searchsorted(b_ids, sel)).reshape(-1)))
    return concat(parts) if len(parts) > 1 else parts[0]


def segments_at_level(pop, idx: np.ndarray, G: int, min_cm: float):
    from popstatgensim.cohort.relatedness import ibd_segments_among

    gen = np.asarray(pop.individuals.generation)[idx]
    sub = idx[gen >= G]
    if G == 0:
        return ibd_segments_among(pop, idx, min_cm=min_cm)
    mos = relabeled(pop, sub, G)
    return ibd_segments_among(fake_pop(pop.map, lambda _i: mos), sub, min_cm=min_cm)


def _keys(seg, pos):
    i, j = pos[seg.i], pos[seg.j]
    return ((i.astype(np.uint64) * np.uint64(len(pos) + 1) + j.astype(np.uint64)) * np.uint64(4)
            + (seg.hap_i.astype(np.uint64) * np.uint64(2) + seg.hap_j.astype(np.uint64)))


def ancestor_levels(pop, idx: np.ndarray, base, levels=LEVELS, timing=None) -> np.ndarray:
    """For each segment of ``base`` (level-0 segments among ``idx``), the most recent level of
    ``levels`` whose shared stretches cover at least half of it."""
    n_all = pop.individuals.n
    pos = np.full(n_all, -1, dtype=np.int64)
    pos[idx] = np.arange(idx.size)
    k0 = _keys(base, pos)
    s0, e0 = base.start_tick.astype(np.uint64), base.end_tick.astype(np.uint64)
    order = np.lexsort((s0, k0))
    k0s, s0s, e0s = k0[order], s0[order], e0[order]
    level = np.zeros(base.n, dtype=np.int64)
    for G in levels[1:]:
        t = time.perf_counter()
        seg = segments_at_level(pop, idx, G, min_cm=0.25)
        k = _keys(seg, pos)
        s = seg.start_tick.astype(np.uint64)
        # the base segment holding each piece: same key, start <= piece start < end
        lo = np.searchsorted(k0s, k, side="left")
        hi = np.searchsorted(k0s, k, side="right")
        cov = np.zeros(base.n)
        has = hi > lo
        # within a key's block, the last base start <= s
        q = np.flatnonzero(has)
        cand = _search_pairs(k0s, s0s, k[q], s[q])
        ok = (cand >= 0)
        ok[ok] &= (k0s[cand[ok]] == k[q[ok]]) & (e0s[cand[ok]] >= seg.end_tick[q[ok]].astype(np.uint64))
        L = (seg.end_tick - seg.start_tick).astype(np.float64)
        np.add.at(cov, cand[ok], L[q[ok]])
        frac = cov / np.maximum(1.0, (e0s - s0s).astype(np.float64))
        hit = order[frac >= 0.5]
        level[hit] = G
        if timing is not None:
            timing[f"level_{G}_s"] = time.perf_counter() - t
        log(f"level {G}: {seg.n} pieces, {int((frac >= 0.5).sum())} base segments covered")
    return level


def _search_pairs(k0s, s0s, k, s) -> np.ndarray:
    """Index of the last (k0s, s0s) pair <= (k, s) with the same key, -1 if none; ``(k0s, s0s)``
    sorted lexicographically."""
    uk = np.unique(k0s)
    r0 = np.searchsorted(uk, k0s).astype(np.uint64)
    comp0 = (r0 << np.uint64(32)) | s0s.astype(np.uint64)
    rk = np.searchsorted(uk, k)
    found = (rk < uk.size) & (uk[np.minimum(rk, uk.size - 1)] == k)
    comp = (rk.astype(np.uint64) << np.uint64(32)) | s.astype(np.uint64)
    j = np.searchsorted(comp0, comp, side="right") - 1
    ok = found & (j >= 0)
    ok[ok] &= k0s[j[ok]] == k[ok]
    return np.where(ok, j, -1)


def ibd_by_ancestor(pop, idx, timing) -> dict:
    t = time.perf_counter()
    base = segments_at_level(pop, idx, 0, min_cm=min(LENGTHS))
    timing["level_0_s"] = time.perf_counter() - t
    last = pop.n_generations - 1
    levels = tuple(G for G in LEVELS if G < last - 1)
    lev = ancestor_levels(pop, idx, base, levels=levels, timing=timing)
    n_pairs = idx.size * (idx.size - 1) / 2
    L = base.length_cm
    out = {"levels": list(levels), "latest_generation": last, "n_pairs": n_pairs, "bins": {}}
    for i, G in enumerate(levels):
        hi = levels[i + 1] - 1 if i + 1 < len(levels) else last
        key = f"{G - last}..{hi - last}"
        sel = lev == G
        out["bins"][key] = {f">={l:g}cM": int((sel & (L >= l)).sum()) for l in LENGTHS}
    out["total"] = {f">={l:g}cM": int((L >= l).sum()) for l in LENGTHS}
    out["per_pair"] = {k: v / n_pairs for k, v in out["total"].items()}
    out["_base"] = base
    return out


def ibd_vs_distance(pop, idx: np.ndarray) -> dict:
    from popstatgensim.cohort.relatedness import ibd_segments_among

    seg = ibd_segments_among(pop, idx, min_cm=2.0)
    n = idx.size
    pos = np.full(pop.individuals.n, -1, dtype=np.int64)
    pos[idx] = np.arange(n)
    x = np.asarray(pop.individuals.attrs["x"], dtype=float)[idx]
    y = np.asarray(pop.individuals.attrs["y"], dtype=float)[idx]
    a, b = np.triu_indices(n, 1)
    d = np.sqrt((x[a] - x[b]) ** 2 + (y[a] - y[b]) ** 2)
    bin_all = np.searchsorted(DIST_BINS, d, side="right") - 1
    pa, pb = pos[seg.i], pos[seg.j]
    ds = np.sqrt((x[pa] - x[pb]) ** 2 + (y[pa] - y[pb]) ** 2)
    bin_seg = np.searchsorted(DIST_BINS, ds, side="right") - 1
    out = {}
    names = ["same cell", "<=50", "50-100", "100-200", "200-400", ">400"]
    npair = np.bincount(bin_all, minlength=len(names))
    cm = np.bincount(bin_seg, weights=seg.length_cm, minlength=len(names))
    cnt = np.bincount(bin_seg, minlength=len(names))
    pairkey = pa * n + pb
    for k, nm in enumerate(names):
        share = np.unique(pairkey[bin_seg == k]).size
        out[nm] = {"pairs": int(npair[k]),
                   "cm_per_pair": float(cm[k] / npair[k]) if npair[k] else None,
                   "segments_per_pair": float(cnt[k] / npair[k]) if npair[k] else None,
                   "share_pairs_any": float(share / npair[k]) if npair[k] else None}
    out["all"] = {"cm_per_pair": float(seg.length_cm.sum() / a.size),
                  "segments_per_pair": float(seg.n / a.size)}
    return out


# -- cohort-level measures --------------------------------------------------------------------

def degree_counts(phi_values: np.ndarray, n: int) -> dict:
    out = {}
    for d, (lo, hi) in KING_BINS.items():
        c = int(((phi_values >= lo) & (phi_values < hi)).sum())
        out[f"deg{d}"] = {"pairs": c, "per_10k": 1e4 * c / n}
    return out


def pedigree_degrees(pop, idx, depth: int) -> dict:
    t = time.perf_counter()
    K = pop.pedigree.kinship_matrix_within(idx, depth=depth, min_kinship=KING_BINS[6][0],
                                           chunk=2000)
    K = K.tocoo()
    up = K.row < K.col
    out = degree_counts(K.data[up], idx.size)
    out["t_s"] = time.perf_counter() - t
    return out


def ibd_degree_counts(pop, base, idx) -> dict:
    L = float(pop.map.morgans) * 100.0
    n_all = pop.individuals.n
    key = base.i.astype(np.int64) * n_all + base.j
    _, inv = np.unique(key, return_inverse=True)
    tot = np.bincount(inv, weights=base.length_cm)
    return degree_counts(tot / (4.0 * L), idx.size)


def cross_chrom_share(pop) -> dict:
    """Share of the latest generation's genetic variance of ``y`` from covariance between causal
    sites on different chromosomes, and from LD within chromosomes."""
    sites, beta = pop.architecture.effects("y", "additive")
    rows = pop.individuals.generation_slice(-1)
    G = pop.genome.genotypes(np.arange(rows.start, rows.stop), sites=sites).astype(np.float32)
    chrom = np.asarray(pop.map.chrom)[sites]
    C = int(chrom.max()) + 1
    per = np.zeros((G.shape[0], C))
    for c in range(C):
        s = chrom == c
        if s.any():
            per[:, c] = G[:, s] @ beta[s]
    cov = np.cov(per, rowvar=False)
    tot = float(cov.sum())
    within = float(np.trace(cov))
    p = G.mean(0) / 2
    genic = float(np.sum(2 * p * (1 - p) * beta ** 2))
    return {"V_g": tot, "genic": genic, "cross_chrom_share": (tot - within) / tot,
            "within_chrom_ld_share": (within - genic) / tot}


# -- commands ---------------------------------------------------------------------------------

BANDS = ((2.0, 4.0), (4.0, 6.0), (6.0, 10.0))


def close_pairs(pop, idx: np.ndarray) -> set:
    """Pairs (i, j), i < j global ids, of pedigree degree <= 3 (kinship >= 2^-4.5) among ``idx``,
    through common ancestors within 6 generations: left out of the place ratios, as UK Biobank's
    KING pairs of degree <= 3 are."""
    K = pop.pedigree.kinship_matrix_within(idx, depth=6, min_kinship=2.0 ** -4.5, chunk=2000).tocoo()
    up = K.row < K.col
    a, b = idx[K.row[up]], idx[K.col[up]]
    return np.minimum(a, b) * pop.individuals.n + np.maximum(a, b)


def place_ratios(pop, idx: np.ndarray, place: np.ndarray, seg=None) -> dict:
    """Within-place over between-place IBD rate (segments per pair) by length band, from the true
    segments among ``idx`` (sorted ids; ``place`` aligned with ``idx``), pairs of degree <= 3 left
    out. Also the two rates."""
    from popstatgensim.cohort.relatedness import ibd_segments_among

    if seg is None:
        seg = ibd_segments_among(pop, idx, min_cm=BANDS[0][0])
    n_all = pop.individuals.n
    drop = close_pairs(pop, idx)
    key = np.minimum(seg.i, seg.j) * n_all + np.maximum(seg.i, seg.j)
    keep = ~np.isin(key, drop)
    pos = np.searchsorted(idx, seg.i[keep]), np.searchsorted(idx, seg.j[keep])
    same = place[pos[0]] == place[pos[1]]
    L = seg.length_cm[keep]
    cnt = np.bincount(place, minlength=int(place.max()) + 1).astype(float)
    n_within = float((cnt * (cnt - 1) / 2).sum())
    n_pairs = idx.size * (idx.size - 1) / 2
    # close pairs by within/between
    da, db = drop // n_all, drop % n_all
    dsame = place[np.searchsorted(idx, da)] == place[np.searchsorted(idx, db)]
    n_within -= float(dsame.sum())
    n_between = n_pairs - float((cnt * (cnt - 1) / 2).sum()) - float((~dsame).sum())
    out = {"n_places": int((cnt > 0).sum()), "within_pairs": n_within, "between_pairs": n_between,
           "close_pairs_dropped": int(drop.size)}
    for lo, hi in BANDS:
        inb = (L >= lo) & (L < hi)
        w = float((inb & same).sum()) / n_within
        b = float((inb & ~same).sum()) / n_between
        out[f"{lo:g}-{hi:g}"] = {"within": w, "between": b, "ratio": w / b if b > 0 else None,
                                  "segments": int(inb.sum())}
    return out


def square_100km(pop, ids: np.ndarray) -> np.ndarray:
    """Dense code of the 100 km British National Grid square of each birth cell."""
    x = np.asarray(pop.individuals.attrs["x"], dtype=float)[ids]
    y = np.asarray(pop.individuals.attrs["y"], dtype=float)[ids]
    k = np.floor(x / 100).astype(np.int64) * 100 + np.floor(y / 100).astype(np.int64)
    return np.unique(k, return_inverse=True)[1].reshape(-1)


def center_stats(sim, pop, idx: np.ndarray, markers: np.ndarray) -> dict:
    """The cohort by assessment center (nearest center to the residence, as recruitment uses):
    Hudson F_ST between centers (cohort members with no relative of degree <= 3 kept first), and
    the within/between-center IBD ratios."""
    fam = sim.ascertainment_profile.family
    code, _ = fam.centers_of(pop, idx)
    code = np.asarray(code, dtype=np.int64)
    drop = close_pairs(pop, idx)
    n_all = pop.individuals.n
    rel = np.unique(np.concatenate([drop // n_all, drop % n_all])) if drop.size else np.zeros(0, np.int64)
    # keep one of each related cluster: drop the second member of every close pair
    second = np.unique(np.maximum(drop // n_all, drop % n_all)) if drop.size else rel
    unrel = ~np.isin(idx, second)
    G = pop.genome.genotypes(idx[unrel], sites=markers)
    K = int(code.max()) + 1
    p, n = _group_freqs(G, code[unrel], K)
    a, b = np.triu_indices(K, 1)
    out = {"fst_centers": hudson_fst(p, n, np.column_stack([a, b])),
           "n_unrelated": int(unrel.sum()), "n_markers": int(markers.size)}
    out["ibd_ratio_centers"] = place_ratios(pop, idx, code)
    out["ibd_ratio_squares"] = place_ratios(pop, idx, square_100km(pop, idx))
    return out


def structure_checkpoints(pop, a, rec) -> None:
    """Item 2 after the run: F_ST and IBD against distance in a sample of every 10th generation."""
    geom = cell_geometry(pop)
    rng = np.random.default_rng(a.seed + 7)
    p0 = np.asarray(pop.p0)
    ok = np.flatnonzero((p0 >= 0.05) & (p0 <= 0.95))
    markers = np.sort(rng.choice(ok, size=min(N_MARKERS, ok.size), replace=False))
    rec["structure"] = {}
    last = pop.n_generations - 1
    for g in range(10, last + 1, 10):     # founders are placed at random: F_ST 0
        t = time.perf_counter()
        ids = generation_sample(pop, g, a.fst_sample, a.seed)
        out = fst_stats(pop, ids, geom, markers)
        if g > 0:
            sub = np.sort(np.random.default_rng(a.seed + g).choice(ids, size=min(a.distance_sample, ids.size),
                                                                     replace=False))
            out["ibd_distance"] = ibd_vs_distance(pop, sub)
            if a.ratio_sample:
                rs = np.sort(np.random.default_rng(a.seed + 5 + g).choice(
                    ids, size=min(a.ratio_sample, ids.size), replace=False))
                out["ibd_ratio_squares"] = place_ratios(pop, rs, square_100km(pop, rs))
                out["ibd_ratio_cells"] = place_ratios(
                    pop, rs, np.asarray(pop.individuals.deme, dtype=np.int64)[rs])
        out["t_s"] = time.perf_counter() - t
        rec["structure"][str(g)] = out
        log(f"structure at generation {g}: F_ST neighbors {out['fst_neighbor_cells']:.2e}, "
            f"regions {out['fst_regions']:.2e} ({out['t_s']:.0f} s)")
    rec["peak_gb_after_structure"] = peak_gb()
    return markers


def run_arm(a) -> dict:
    from popstatgensim.simulation.population import Population

    t_all = time.perf_counter()
    rec = {"arm": a.arm, "n_cohort_requested": a.n_cohort, "seed": a.seed,
           "generations": a.generations, "switch": a.switch if a.arm == "B" else None,
           "regime": REGIME, "sites": a.sites, "threads": int(os.environ.get("NUMBA_NUM_THREADS", 0)),
           "crossovers": "stored records, drawn every generation (child-keyed crossovers, D-0096, not merged)",
           "genome_store": "mosaic, compose='auto' (on demand), lazy founders"}
    # arm B: no trait is evaluated (so no causal site is decoded or carried) until the switch
    evaluate = Population._evaluate
    if a.arm == "B":
        Population._evaluate = lambda self, g, traits=None: None
    try:
        t = time.perf_counter()
        sim, pop = build(a.n_cohort, a.seed, a.sites)
        rec["t_build_s"] = time.perf_counter() - t
        rec["n_per_generation"] = int(pop.individuals.generation_slice(0).stop)
        log(f"built: {rec['n_per_generation']} per generation")
        timer = SpliceTimer(pop.genome)
        recorder = make_recorder()
        base_mating = pop.mating
        tm = trait_mating(base_mating)
        rec["mating_profile"] = base_mating.to_dict()
        rec["mating_trait"] = tm.to_dict()
        t = time.perf_counter()
        if a.arm == "A":
            pop.run(a.generations, mating=tm, recorders={"r": recorder})
        else:
            pop.run(a.switch, recorders={"r": recorder})
            rec["t_phase1_s"] = time.perf_counter() - t
            rec["peak_gb_after_phase1"] = peak_gb()
            Population._evaluate = evaluate
            t1 = time.perf_counter()
            pop._evaluate(pop.n_generations - 1)     # the trait starts at the switch
            rec["t_switch_evaluate_s"] = time.perf_counter() - t1
            log(f"phase 1 done; switch evaluation {rec['t_switch_evaluate_s']:.0f} s")
            pop.run(a.generations - a.switch, mating=tm, recorders={"r": recorder})
    finally:
        Population._evaluate = evaluate
    rec["t_run_s"] = time.perf_counter() - t
    rec["peak_gb_after_run"] = peak_gb()
    stages = {"mating": 0.0, "meiosis": 0.0, "tables": 0.0, "traits": 0.0, "recorders": 0.0}
    per_gen = []
    for e in pop.log[1:]:
        for k in stages:
            stages[k] += e["timing"].get(k, 0.0)
        per_gen.append({"g": e["generation"], **e["recorders"].get("r", {}),
                        **{f"t_{k}": e["timing"].get(k, 0.0) for k in ("mating", "meiosis", "tables", "traits")}})
    rec["stage_s"] = {"pedigree (mating, ages, tables)": stages["mating"] + stages["tables"],
                      "crossovers (meiosis minus splicing)": stages["meiosis"] - timer.total,
                      "causal sites (splicing + trait evaluation)": timer.total + stages["traits"]
                      + rec.get("t_switch_evaluate_s", 0.0),
                      "measurement recorders": stages["recorders"]}
    rec["per_generation"] = per_gen
    rec["n_population"] = int(pop.individuals.n)
    log(f"run done in {rec['t_run_s']:.0f} s, peak {rec['peak_gb_after_run']:.1f} GB")

    t = time.perf_counter()
    sc = sim.cohort(a.n_cohort, pop=pop, sampling_seed=a.seed + 1)
    rec["t_cohort_s"] = time.perf_counter() - t
    idx = np.sort(np.asarray(sc.cohort.idx, dtype=np.int64))
    rec["n_cohort"] = int(idx.size)
    gens = np.asarray(pop.individuals.generation)[idx]
    rec["cohort_generations"] = {str(int(g)): int(c) for g, c in zip(*np.unique(gens, return_counts=True))}

    t = time.perf_counter()
    mos = pop.genome.mosaics(idx)
    rec["t_compose_s"] = time.perf_counter() - t
    rec["peak_gb_after_compose"] = peak_gb()
    nseg = np.diff(mos.offsets)
    rec["segments_per_haplotype"] = {"mean": float(nseg.mean()), "p95": float(np.quantile(nseg, 0.95))}
    del mos
    t = time.perf_counter()
    sites = np.flatnonzero(np.asarray(pop.map.chrom) == 21)
    if a.places_only:
        sites = sites[:0]
    total = 0.0
    for s0 in range(0, sites.size, 4096):
        total += float(pop.genome.genotypes(idx, sites=sites[s0:s0 + 4096]).sum())
    dt = time.perf_counter() - t
    rec["decode"] = {"chrom22_sites": int(sites.size), "t_s": dt,
                     "t_all_sites_est_s": dt * pop.map.n_sites / max(1, sites.size)}
    rec["peak_gb_after_decode"] = peak_gb()
    log(f"composed in {rec['t_compose_s']:.0f} s; decode chr22 {dt:.0f} s")

    from popstatgensim.quantities import bundles as B

    q = B.am_quantities(pop, "y", drift=False, hw_departure=False)
    rec["trait_end"] = {"V_A": q.V_A, "V_Y": q.V_Y, "h2": q.h2, "genic_V_A_current": q.genic_V_A_current,
                        "rho_y": q.rho_y, "rho_g": q.rho_g, **cross_chrom_share(pop)}

    markers = structure_checkpoints(pop, a, rec)
    a.save(rec)
    t = time.perf_counter()
    rec["centers"] = center_stats(sim, pop, idx, markers)
    rec["t_centers_s"] = time.perf_counter() - t
    a.save(rec)
    if a.places_only:
        rec["t_total_s"] = time.perf_counter() - t_all
        rec["peak_gb"] = peak_gb()
        return rec
    rec["pedigree_degrees"] = {}
    for d in a.depths:
        rec["pedigree_degrees"][str(d)] = pedigree_degrees(pop, idx, d)
        log(f"pedigree degrees depth {d} done")
    a.save(rec)

    timing = {}
    sub = idx
    if a.ancestor_sample and idx.size > a.ancestor_sample:
        sub = np.sort(np.random.default_rng(a.seed + 3).choice(idx, size=a.ancestor_sample, replace=False))
    rec["ancestor_sample"] = int(sub.size)
    ia = ibd_by_ancestor(pop, sub, timing)
    base = ia.pop("_base")
    rec["ibd_by_ancestor"] = ia
    rec["ibd_by_ancestor_timing"] = timing
    rec["peak_gb_after_levels"] = peak_gb()
    a.save(rec)
    del base

    from popstatgensim.cohort.relatedness import ibd_segments_among

    base = ibd_segments_among(pop, idx, min_cm=2.0)
    rec["ibd_degrees"] = ibd_degree_counts(pop, base, idx)
    rec["t_total_s"] = time.perf_counter() - t_all
    rec["peak_gb"] = peak_gb()
    return rec


def run_ten(a) -> dict:
    """The usual 10 generations, same seed: pedigree and IBD degree classes, structure."""
    t_all = time.perf_counter()
    sim, pop = build(a.n_cohort, a.seed, a.sites)
    tm = trait_mating(pop.mating)
    t = time.perf_counter()
    pop.run(10, mating=tm if a.regime == "trait" else None)
    rec = {"mode": "ten", "regime": a.regime, "seed": a.seed, "t_run_s": time.perf_counter() - t,
           "n_per_generation": int(pop.individuals.generation_slice(0).stop)}
    sc = sim.cohort(a.n_cohort, pop=pop, sampling_seed=a.seed + 1)
    idx = np.sort(np.asarray(sc.cohort.idx, dtype=np.int64))
    rec["n_cohort"] = int(idx.size)
    from popstatgensim.cohort.relatedness import ibd_segments_among

    base = ibd_segments_among(pop, idx, min_cm=min(LENGTHS))
    npairs = idx.size * (idx.size - 1) / 2
    rec["ibd_per_pair"] = {f">={l:g}cM": int((base.length_cm >= l).sum()) / npairs for l in LENGTHS}
    rec["ibd_degrees"] = ibd_degree_counts(pop, base, idx)
    rec["pedigree_degrees"] = {str(d): pedigree_degrees(pop, idx, d) for d in a.depths if d <= 10}
    markers = structure_checkpoints(pop, a, rec)
    rec["centers"] = center_stats(sim, pop, idx, markers)
    rec["t_total_s"] = time.perf_counter() - t_all
    rec["peak_gb"] = peak_gb()
    return rec


def _json(o):
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, (np.floating,)):
        return float(o)
    if isinstance(o, np.ndarray):
        return o.tolist()
    raise TypeError(type(o))


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    sp = ap.add_subparsers(dest="cmd", required=True)
    for name in ("arm", "ten"):
        p = sp.add_parser(name)
        p.add_argument("--n-cohort", type=int, default=5000)
        p.add_argument("--seed", type=int, default=101)
        p.add_argument("--sites", type=int, default=ARRAY_SITES)
        p.add_argument("--distance-sample", type=int, default=1500)
        p.add_argument("--fst-sample", type=int, default=8000)
        p.add_argument("--depths", type=int, nargs="*", default=[10, 14])
        p.add_argument("--ratio-sample", type=int, default=0,
                       help="within/between-place IBD ratios on a sample of this size per checkpoint")
        p.add_argument("--places-only", action="store_true",
                       help="arm: only the run, the cohort, item 2 and the center measures")
        p.add_argument("--ancestor-sample", type=int, default=0,
                       help="item 1 on a random subset of the cohort of this size (0: all)")
        p.add_argument("--out", required=True)
    sp.choices["arm"].add_argument("--arm", choices=["A", "B"], required=True)
    sp.choices["arm"].add_argument("--generations", type=int, default=50)
    sp.choices["arm"].add_argument("--switch", type=int, default=38)
    sp.choices["ten"].add_argument("--regime", choices=["profile", "trait"], default="profile")
    a = ap.parse_args(argv)
    os.makedirs(a.out, exist_ok=True)
    tag = (f"arm{a.arm}_n{a.n_cohort}_g{a.generations}_seed{a.seed}" + ("_places" if a.places_only else "")
           if a.cmd == "arm"
           else f"ten_{a.regime}_n{a.n_cohort}_seed{a.seed}")

    def save(rec, final=False):
        path = os.path.join(a.out, tag + (".json" if final else ".partial.json"))
        with open(path, "w") as f:
            json.dump(rec, f, indent=1, default=_json)
    a.save = save
    rec = run_arm(a) if a.cmd == "arm" else run_ten(a)
    save(rec, final=True)
    if os.path.exists(os.path.join(a.out, tag + ".partial.json")):
        os.remove(os.path.join(a.out, tag + ".partial.json"))
    log(f"wrote {tag}.json")


if __name__ == "__main__":
    main()
