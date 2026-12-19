"""Shortcut founders, generator D (`founders.shortcut`): calibration, lazy labels, alleles, the
founder source, and exact IBD composed with the labels."""

from __future__ import annotations

import numpy as np
import pytest

pytest.importorskip("msprime")
pytest.importorskip("demes")

import popstatgensim as psg  # noqa: E402
from popstatgensim.cohort import relatedness as R  # noqa: E402
from popstatgensim.founders import RegionalHistory, ShortcutFounders  # noqa: E402
from popstatgensim.founders.shortcut import (NestedLabels, Shortcut,  # noqa: E402
                                              calibrate_levels, calibration_targets)

HIST = RegionalHistory(weights=np.array([3.0, 2.0, 1.0]), names=("a", "b", "c"),
                       migration=0.03, t_merge=200.0)
SPEC = Shortcut(history=HIST, n_founders=60, runin=30.0)
MAP = psg.GenomeMap.uniform(400, n_chrom=2, morgans=2.0)


def test_calibration_matches_each_level_target():
    tg, levels = SPEC.calibration()
    assert len(levels) == 18
    for d in levels:
        F, Fm = np.array(d["F"]), np.array(d["F_model"])
        # within-region targets are matched up to the rounding of panel sizes
        np.testing.assert_allclose(np.diag(Fm), np.diag(F), rtol=0.02)
    pooled = [d["pooled"] for d in levels]
    assert pooled == sorted(pooled)            # once pooled, pooled for good
    tau = [d["tau"] for d in levels]
    assert np.all(np.diff(tau) > 0) and tau[-1] < 300


def test_pair_chain_agrees_with_the_debugger():
    from popstatgensim.analysis.founder_ibd import coalescence_densities

    dem = HIST.demography(30.0)
    a = coalescence_densities(dem, list(HIST.demes), t_max=150.0, dt=0.25, method="debugger")
    b = coalescence_densities(dem, list(HIST.demes), t_max=150.0, dt=0.25, method="pair_chain")
    np.testing.assert_allclose(b.f_w.sum(-1), a.f_w.sum(-1), rtol=0.01)


def test_calibration_with_equal_regions_is_the_prototypes():
    """Equal regions: the prototype's two-state pair chain (same / different region) with its
    a = alpha + (1 - alpha) / K gives the same panel sizes."""
    h = RegionalHistory(weights=np.ones(4), names=("a", "b", "c", "d"), migration=0.01,
                        t_merge=200.0)
    tg = calibration_targets(h, 30.0)
    levels = calibrate_levels(tg["F"], tg["tau"], tg["shares"])
    K = 4
    vs, vd = np.array([1.0, 0.0]), np.array([0.0, 1.0])

    def mig(v, a):
        ss = a * a + (1 - a) ** 2 / (K - 1)
        ds = 2 * a * (1 - a) / (K - 1) + (1 - a) ** 2 * (K - 2) / (K - 1) ** 2
        return np.array([v[0] * ss + v[1] * ds, v[0] * (1 - ss) + v[1] * (1 - ds)])

    for d, F in zip(levels, tg["F"]):
        if d["pooled"]:
            break
        a = d["alpha"] + (1 - d["alpha"]) / K
        ws, wd = mig(vs, a), mig(vd, a)
        P = max(1, int(round(ws[0] / F[0, 0])))
        assert abs(P - d["P"][0]) <= 1
        P = d["P"][0]
        vs = np.array([ws[0] * (1 - 1 / P), ws[1]])
        vd = np.array([wd[0] * (1 - 1 / P), wd[1]])
        np.testing.assert_allclose(d["F_model"][0][1], wd[0] / P, rtol=1e-6)


def _labels(seed=5):
    return SPEC.labels(MAP, seed)


def test_labels_are_lazy_and_consistent():
    lab = _labels()
    n, tot = lab.n_haps, MAP.total_ticks
    o, s, e, L = lab.compose(np.arange(n), np.zeros(n, np.int64), np.full(n, tot, np.int64),
                             np.arange(n))
    assert o.size > n
    # chunking and threads do not change the result
    alt = lab.compose(np.arange(n), np.zeros(n, np.int64), np.full(n, tot, np.int64),
                      np.arange(n), chunk=7, n_threads=3)
    for x, y in zip((o, s, e, L), alt):
        np.testing.assert_array_equal(x, y)
    # a sub-interval gives the restriction of the whole mosaic
    a, b = tot // 7, tot // 7 + tot // 5
    o2, s2, e2, L2 = lab.compose(np.arange(n), np.full(n, a), np.full(n, b), np.arange(n))
    for h in (0, 7, n - 1):
        m = (o == h) & (e > a) & (s < b)
        np.testing.assert_array_equal(L[m], L2[o2 == h])
        np.testing.assert_array_equal(np.maximum(s[m], a), s2[o2 == h])
    # point queries agree with the mosaic
    x = np.array([tot // 3] * n)
    top = lab.ancestors_at(np.arange(n), x)
    for h in range(0, n, 11):
        m = (o == h) & (s <= x[0]) & (e > x[0])
        assert L[m][0] == top[h]
    # the same seed gives the same labels; another seed others
    assert np.array_equal(_labels().ancestors_at(np.arange(n), x), top)
    assert not np.array_equal(_labels(6).ancestors_at(np.arange(n), x), top)


def test_generate_alleles_follow_labels_and_p0_is_the_model_frequency():
    rng = np.random.default_rng(3)
    f = SPEC.generate(MAP, rng)
    h = f.haplotypes
    assert f.n == 60 and list(f.deme_names) == list(HIST.demes)
    np.testing.assert_array_equal(f.deme, SPEC.hap_region()[::2])
    # p0 is the base's root frequency (D-0213), drawn from the first substream
    p = psg.founders.Independent(n=1).root_freq(MAP.n_sites, np.random.default_rng(3).spawn(3)[0])
    np.testing.assert_array_equal(f.freq, p)
    # block, take and rows agree
    B = h.block(0, MAP.n_sites)
    rows = np.array([5, 0, 33])
    sites = np.array([399, 3, 200, 17])
    np.testing.assert_array_equal(h.take(sites, rows), B[np.ix_(rows, sites)])
    # haplotypes with the same label at a site carry the same allele
    lab = h.labels_at(np.arange(MAP.n_sites))
    for k in range(0, MAP.n_sites, 37):
        _, inv = np.unique(lab[:, k], return_inverse=True)
        for g in range(inv.max() + 1):
            assert np.unique(B[inv == g, k]).size == 1
    # the realized frequency scatters around p0
    assert abs(float(np.mean(B.mean(0) - f.freq))) < 0.05


def test_source_draw_and_layout():
    src = ShortcutFounders(n_founders=60, weights=HIST.weights, names=HIST.names, history=HIST,
                           runin=30.0)
    lay = src.layout()
    d = src.draw(MAP, np.random.default_rng(1))
    np.testing.assert_array_equal(d.region, lay.region)
    assert isinstance(d.extras["ibd_label"], NestedLabels)
    assert d.p0.shape == (MAP.n_sites,)
    assert src.spec.to_dict()["kind"] == "shortcut"
    with pytest.raises(ValueError):
        ShortcutFounders(n_founders=10, weights=np.ones(2), names=("x", "y"), history=HIST)


@pytest.fixture(scope="module")
def pops():
    kw = dict(genome=MAP, seed=4, storage="mosaic")
    sc = psg.Population(founders=SPEC, **kw)
    sc.run(3)
    return sc


def test_exact_ibd_composes_pedigree_and_background(pops):
    pop = pops
    store = pop.genome
    idx = pop.cohort(generations=[-1]).idx
    plain = store.mosaics(idx)
    comp = store.ibd_mosaics(idx)
    assert comp is not plain and comp.n_haps == plain.n_haps
    # every pair of haplotypes copying the same founder haplotype is IBD after composition
    # (pedigree IBD is kept): composed kinship >= kinship since the founders
    from popstatgensim.genome.ibd import ibd_kinship

    K0 = ibd_kinship(store.map, plain, dense=True)
    K1 = store.ibd_kinship(idx, dense=True)
    assert np.all(K1 >= K0 - 1e-12)
    assert K1.sum() > K0.sum()
    # the founders' own segments are their label segments
    f_idx = np.arange(pop.genome.generation_slices[0].stop)
    seg = R.ibd_segments_among(pop, f_idx[:20], 0.0)
    lab = store.founders.ibd_labels
    for k in range(min(seg.i.size, 25)):
        x = int((seg.start_tick[k] + seg.end_tick[k]) // 2)
        hi = 2 * int(seg.i[k]) + int(seg.hap_i[k])
        hj = 2 * int(seg.j[k]) + int(seg.hap_j[k])
        a = lab.ancestors_at(np.array([hi, hj]), np.array([x, x]))
        assert a[0] == a[1]
    # band kinship sees the same composed mosaic
    bk = R.ibd_band_kinship(pop, idx, [2.0, 5.0], return_segments=False)
    np.testing.assert_allclose(bk.K_all, 2 * K1, atol=1e-12)


def test_default_path_is_unchanged():
    p = psg.Population(genome=MAP, founders=psg.founders.Independent(n=40), seed=2,
                       storage="mosaic")
    p.run(2)
    idx = p.cohort(generations=[-1]).idx
    a, b = p.genome.mosaics(idx), p.genome.ibd_mosaics(idx)
    for k in ("offsets", "left", "founder"):
        np.testing.assert_array_equal(getattr(a, k), getattr(b, k))


def test_point_walks_agree_with_composition_at_every_breakpoint():
    """`ancestors_at` (one compiled walk per point) gives the composed mosaic's ids at every
    level, including at the breakpoints themselves (ties and block edges)."""
    lab = _labels()
    n, tot = lab.n_haps, MAP.total_ticks
    for upto in (1, 4, lab.J):
        o, s, e, L = lab.compose(np.arange(n), np.zeros(n, np.int64), np.full(n, tot, np.int64),
                                 np.arange(n), upto=upto)
        np.testing.assert_array_equal(lab.ancestors_at(o, s, upto), L)
        np.testing.assert_array_equal(lab.ancestors_at(o, e - 1, upto), L)
    # any shape; level 0 is the haplotype itself
    h = np.arange(6).reshape(2, 3)
    x = np.full((2, 3), tot // 2)
    assert lab.ancestors_at(h, x).shape == (2, 3)
    np.testing.assert_array_equal(lab.ancestors_at(h, x, 0), h)


def _composed_take(h, sites, rows=None):
    """`take` with every chromosome composed over its span (the original read)."""
    import popstatgensim.founders.shortcut as S

    old = S.POINT_SITES_PER_MORGAN
    S.POINT_SITES_PER_MORGAN = 0.0
    try:
        return h.take(sites, rows)
    finally:
        S.POINT_SITES_PER_MORGAN = old


def test_point_reads_equal_composed_reads():
    f = SPEC.generate(MAP, np.random.default_rng(3))
    h = f.haplotypes
    rng = np.random.default_rng(0)
    rows = rng.integers(0, h.n_haplotypes, 50)
    for sites in (np.arange(MAP.n_sites), np.sort(rng.choice(MAP.n_sites, 23, replace=False))):
        B = _composed_take(h, sites, rows)
        np.testing.assert_array_equal(h.take(sites, rows), B)
        np.testing.assert_array_equal(h.alleles_at(rows[:, None], sites[None, :]), B)
        org = np.stack([rows[:25], rows[25:]], 1)[:, :, None].repeat(sites.size, 2)
        org = org.astype(np.int32)
        org[3, 1, :5] = -1
        for dedup in (True, False):
            A = h.alleles_at_origin(org, sites, dedup=dedup)
            np.testing.assert_array_equal(A[:, 0], B[:25])
            np.testing.assert_array_equal(A[4:, 1], B[29:])
            assert not A[3, 1, :5].any()
    with pytest.raises(IndexError):
        h.alleles_at([h.n_haplotypes], [0])


@pytest.mark.parametrize("mutation_rate", [None, 0.002])
def test_store_reads_equal_the_composed_founder_reads(mutation_rate):
    """Genotype and haplotype reads of a cohort (one founder point per haplotype and site) give
    the alleles of the composed founder rows at the decoded origins, flips included."""
    pop = psg.Population(founders=SPEC, genome=MAP, seed=7, storage="mosaic",
                         mutation_rate=mutation_rate)
    pop.run(3)
    store = pop.genome
    idx = pop.cohort(generations=[-1, -2]).idx[::2]
    rng = np.random.default_rng(2)
    full = np.arange(MAP.n_sites)
    B = _composed_take(store.founders, full)
    for sites in (None, slice(17, 301), np.sort(rng.choice(MAP.n_sites, 37, replace=False))):
        cols = full[sites] if sites is not None else full
        org = store.origin(idx, sites)
        ref = B[org, cols[None, None, :]]
        H = store.haplotypes(idx, sites)
        if mutation_rate is None:
            np.testing.assert_array_equal(H, ref)
        else:
            assert (H != ref).any()
            # flips are the only differences, and genotypes follow the haplotypes
            assert (H != ref).mean() < 0.05
        np.testing.assert_array_equal(store.genotypes(idx, sites), H.sum(1))


def test_no_composed_piece_crosses_a_chromosome_start():
    """Regression: touching pieces with the same pointer on either side of a chromosome start
    were merged, and the merged piece walked the next levels with the first chromosome's chunk
    process. Every piece now ends at or before a chromosome end, at every level and chunking."""
    lab = _labels()
    n, tot = lab.n_haps, MAP.total_ticks
    b = lab.chrom_ticks[1:-1]
    for chunk in (1 << 18, 5):
        o, s, e, L = lab.compose(np.arange(n), np.zeros(n, np.int64), np.full(n, tot, np.int64),
                                 np.arange(n), chunk=chunk, n_threads=2)
        assert not np.any((s[:, None] < b) & (e[:, None] > b))


def test_true_ibd_and_bundle_pairs_use_the_composed_mosaics(pops):
    """famimpute's true IBD and the bundle's ``ibd_pairs`` see background IBD:
    states are those of the labels of the founder haplotypes copied."""
    from popstatgensim.cohort.famimpute import _pair_states, fam_impute_input
    from popstatgensim.io.bundle import ibd_pairs

    pop = pops
    store = pop.genome
    coh = pop.cohort(generations=[-1])
    fi = fam_impute_input(coh, window=1)
    rng = np.random.default_rng(1)
    pr = np.unique(np.sort(rng.integers(0, coh.n, (60, 2)), 1), axis=0)
    pr = pr[pr[:, 0] != pr[:, 1]]
    tick = fi.true_ibd(pr)
    # reference: states of the labels at the sites
    sites = np.asarray(fi.sites)
    tk = np.asarray(store.map.ticks[sites], dtype=np.int64)
    lab = store.founders.ibd_labels
    Li = lab.ancestors_at(store.origin(coh.idx[pr[:, 0]], sites), tk)
    Lj = lab.ancestors_at(store.origin(coh.idx[pr[:, 1]], sites), tk)
    ref = _pair_states(Li, Lj)
    plain = _pair_states(store.origin(coh.idx[pr[:, 0]], sites),
                         store.origin(coh.idx[pr[:, 1]], sites))
    assert ref.sum() > plain.sum()
    # expand the tick path's runs back to sites
    got = np.zeros_like(ref)
    chrom, bp = np.asarray(fi.chrom), np.asarray(fi.pos)
    row = {(a, b): k for k, (a, b) in enumerate(pr.tolist())}
    for a, b, c, s, e, st in zip(tick.row1, tick.row2, tick.chrom, tick.start_bp, tick.end_bp,
                                 tick.state):
        m = (chrom == c) & (bp >= s) & (bp <= e)
        got[row[(int(a), int(b))], m] = st
    np.testing.assert_array_equal(got, ref)
    # the bundle's realized kinship is the composed one
    cols = ibd_pairs(coh)
    K1 = store.ibd_kinship(coh.idx, dense=True)
    from popstatgensim.io.bundle import individual_ids
    ids = individual_ids(coh.idx)
    pos = {x: k for k, x in enumerate(ids.tolist())}
    i = np.array([pos[x] for x in cols["ID1"].tolist()])
    j = np.array([pos[x] for x in cols["ID2"].tolist()])
    np.testing.assert_allclose(cols["kinship"], K1[i, j], atol=1e-12)
