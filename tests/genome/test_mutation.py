"""De novo mutation: the draw, flips carried by mosaics, and agreement with the dense oracle."""

import numpy as np
import pytest

from popstatgensim.genome import DenseStore, FounderHaplotypes, GenomeMap, MosaicStore
from popstatgensim.genome import store as store_mod
from popstatgensim.genome.mosaic import Mosaic, compose, concat
from popstatgensim.genome.mutation import Mutations, draw_mutations, mutation_rate
from popstatgensim.genome.transmission import draw_transmission

from genome.test_genome_store import site_sets, tricky_map

Z = 6.0


# --- the draw ---------------------------------------------------------------------------------

def test_rate_zero_draws_nothing():
    rng = np.random.default_rng(1)
    state = rng.bit_generator.state
    mu = draw_mutations(500, 40, 0.0, rng)
    assert mu.n_gametes == 40 and mu.n_mutations == 0
    assert rng.bit_generator.state == state


@pytest.mark.parametrize("nu", [1e-4, 0.01, 0.3, 1.0])
def test_draw_is_a_bernoulli_per_cell(nu):
    m, g = 2000, 300
    mu = draw_mutations(m, g, nu, np.random.default_rng(2))
    mu.validate(m)
    cells = m * g
    k = mu.n_mutations
    assert abs(k - cells * nu) <= Z * np.sqrt(cells * nu * (1 - nu)) + 1
    if nu == 1.0:
        assert k == cells
    if 0.01 <= nu < 1:
        # per gamete: Binomial(m, nu); per site: Binomial(g, nu)
        c = mu.counts
        assert abs(c.var() - m * nu * (1 - nu)) < 0.25 * m * nu * (1 - nu)
        per_site = np.bincount(mu.sites, minlength=m)
        assert abs(per_site.mean() - g * nu) < Z * np.sqrt(g * nu / m)


def test_per_site_rates_are_honored():
    m, g = 400, 5000
    rate = np.zeros(m)
    rate[100:200] = 0.02
    rate[300:] = 0.005
    mu = draw_mutations(m, g, rate, np.random.default_rng(3))
    per_site = np.bincount(mu.sites, minlength=m)
    assert per_site[:100].sum() == 0 and per_site[200:300].sum() == 0
    for sl, r in ((slice(100, 200), 0.02), (slice(300, m), 0.005)):
        cells = g * (sl.stop - sl.start)
        assert abs(per_site[sl].sum() - cells * r) < Z * np.sqrt(cells * r)


def test_mutation_rate_normalization():
    assert mutation_rate(None) == 0.0
    assert mutation_rate(0.01) == 0.01
    assert mutation_rate([0.1, 0.1, 0.1], 3) == 0.1          # constant per-site rates: a scalar
    a = mutation_rate([0.0, 0.1], 2)
    assert isinstance(a, np.ndarray) and not a.flags.writeable
    for bad in (-0.1, 1.5, [0.1, 2.0], True):
        with pytest.raises((ValueError, TypeError)):
            mutation_rate(bad)
    with pytest.raises(ValueError, match="per-site"):
        mutation_rate([0.1, 0.2], 3)


def test_mutations_take_and_validate():
    mu = Mutations(np.array([0, 2, 2, 3]), np.array([1, 5, 0], dtype=np.uint32))
    assert mu.counts.tolist() == [2, 0, 1]
    t = mu.take([2, 0])
    assert t.offsets.tolist() == [0, 1, 3] and t.sites.tolist() == [0, 1, 5]
    assert mu.gamete_of().tolist() == [0, 0, 2]
    with pytest.raises(ValueError):
        Mutations(np.array([0, 2]), np.array([3, 3], dtype=np.uint32)).validate()


# --- mosaics carry flips ----------------------------------------------------------------------

def _ref_flips(parent_flips, start, switches, ticks, new):
    """Reference: the gamete's flips from its parents' flip sets and its own mutations."""
    out = set()
    for site in range(ticks.shape[0]):
        strand = (start + int(np.sum(switches <= ticks[site]))) % 2
        if site in parent_flips[strand]:
            out.add(site)
    return sorted(out.symmetric_difference(set(int(x) for x in new)))


def test_compose_flips_matches_reference():
    rng = np.random.default_rng(4)
    map = tricky_map()
    m = map.n_sites
    k = 10
    founders = Mosaic.identity(k)
    t1 = draw_transmission(map, k, rng)
    mu1 = draw_mutations(m, k, 0.05, rng)
    pog1 = np.repeat(np.arange(k // 2), 2)
    gen1 = compose(founders, pog1, t1, mu1, map.ticks)
    gen1.validate(map.total_ticks)
    assert gen1.has_flips
    for q in range(k):        # from founders, the flips are the gamete's own mutations
        assert gen1.flips(q).tolist() == mu1.sites[mu1.offsets[q]:mu1.offsets[q + 1]].tolist()
    g2 = 12
    t2 = draw_transmission(map, g2, rng)
    mu2 = draw_mutations(m, g2, 0.05, rng)
    pog2 = rng.integers(0, k // 2, size=g2)
    gen2 = compose(gen1, pog2, t2, mu2, map.ticks)
    gen2.validate(map.total_ticks)
    # the segments are those of the plain composition
    plain = compose(Mosaic(gen1.offsets, gen1.left, gen1.founder), pog2, t2)
    assert np.array_equal(plain.left, gen2.left) and np.array_equal(plain.founder, gen2.founder)
    for q in range(g2):
        p = pog2[q]
        pf = [set(gen1.flips(2 * p).tolist()), set(gen1.flips(2 * p + 1).tolist())]
        sw = t2.switches[t2.offsets[q]:t2.offsets[q + 1]].astype(np.int64)
        new = mu2.sites[mu2.offsets[q]:mu2.offsets[q + 1]]
        assert gen2.flips(q).tolist() == _ref_flips(pf, int(t2.start[q]), sw,
                                                    map.ticks.astype(np.int64), new)
    # take and concat keep flips
    rows = np.array([3, 0, 3])
    tk = gen2.take(rows)
    for i, r in enumerate(rows):
        assert np.array_equal(tk.flips(i), gen2.flips(r))
    cc = concat([founders, gen2])
    assert cc.n_haps == k + g2 and cc.flips(0).size == 0
    assert np.array_equal(cc.flips(k + 1), gen2.flips(1))
    assert cc.take(np.arange(k, k + g2)) == gen2


def test_compose_without_mutation_adds_no_flips():
    rng = np.random.default_rng(5)
    map = tricky_map()
    t = draw_transmission(map, 8, rng)
    out = compose(Mosaic.identity(8), np.repeat(np.arange(4), 2), t)
    assert out.flip_offsets is None and not out.has_flips


# --- stores: mosaic with flips == dense oracle -------------------------------------------------

def _run_with_mutations(stores, map, rng, nu=0.03, n_gen=6, sizes=(30, 45, 25, 40, 35, 30),
                        clones=False, overlapping=True):
    s0 = stores[0]
    for g in range(n_gen):
        n = sizes[g % len(sizes)]
        last = s0.generation_slices[-1]
        mother = rng.integers(last.start, last.stop, size=n)
        father = rng.integers(0 if overlapping else last.start, last.stop, size=n)
        t = draw_transmission(map, 2 * n, rng)
        mu = draw_mutations(map.n_sites, 2 * n, nu, rng)
        clone = None
        if clones:
            clone = np.full(n, -1)
            clone[1] = 0
            mother[1], father[1] = mother[0], father[0]
        for s in stores:
            s.add_generation(mother, father, None, transmission=t, mutations=mu, clone=clone)


@pytest.mark.parametrize("compose_mode", ["eager", "on_demand", "auto"])
@pytest.mark.parametrize("cache", [1, 3])
@pytest.mark.parametrize("decode_block", [8192, 16])
def test_mosaic_with_mutations_agrees_with_dense(compose_mode, cache, decode_block, monkeypatch):
    monkeypatch.setattr(store_mod, "DECODE_BLOCK", decode_block)
    rng = np.random.default_rng(200 + cache)
    map = tricky_map()
    n0 = 24
    fh = FounderHaplotypes(rng.integers(0, 2, size=(2 * n0, map.n_sites), dtype=np.uint8),
                           packed=True)
    ms = MosaicStore(map, fh, mosaic_cache=cache, founder_block_bytes=48 * 16,
                     compose=compose_mode, resolution="tick")
    ds = DenseStore(map, fh, keep_last=None, track_origin=True)
    _run_with_mutations([ms, ds], map, rng, clones=True)
    assert ms.has_mutations and ds.has_mutations
    assert ms.mutations(1) == ds.mutations(1)
    everyone = rng.permutation(ms.n_individuals)
    for ind in (everyone, everyone[:7], np.array([ms.n_individuals - 1, 0, 3, 3])):
        for sites in site_sets(map, rng):
            assert np.array_equal(ms.haplotypes(ind, sites), ds.haplotypes(ind, sites))
            assert np.array_equal(ms.genotypes(ind, sites), ds.genotypes(ind, sites))
            assert np.array_equal(ms.origin(ind, sites), ds.origin(ind, sites))
    # identical twins share their genome, mutations included
    g1 = ms.generation_slices[1].start
    assert np.array_equal(ms.haplotypes([g1]), ms.haplotypes([g1 + 1]))


def test_tracked_sites_carry_mutations():
    rng = np.random.default_rng(7)
    map = GenomeMap.uniform(300, n_chrom=3, morgans=3.0)
    fh = FounderHaplotypes(rng.integers(0, 2, size=(60, map.n_sites), dtype=np.uint8))
    ms = MosaicStore(map, fh)
    ref = MosaicStore(map, fh, site_cache=False)
    tracked = np.sort(rng.choice(map.n_sites, size=80, replace=False))
    ms.track_sites(tracked)
    ms.genotypes(np.arange(30), tracked)      # the founders' bits: later generations are spliced
    _run_with_mutations([ms, ref], map, rng, nu=0.05, sizes=(30,), overlapping=False)
    for g in (ms.n_generations - 1, ms.n_generations - 2):
        sl = ms.generation_slices[g]
        ind = np.arange(sl.start, sl.stop)
        assert g in ms.tracked_generations
        assert np.array_equal(ms.haplotypes(ind, tracked), ref.haplotypes(ind, tracked))
        assert np.array_equal(ms.genotypes(ind, tracked), ref.genotypes(ind, tracked))


def test_site_resolution_store_refuses_mutations():
    rng = np.random.default_rng(8)
    map = GenomeMap.uniform(50, n_chrom=1, morgans=50.0)
    fh = FounderHaplotypes(rng.integers(0, 2, size=(20, map.n_sites), dtype=np.uint8))
    ms = MosaicStore(map, fh, resolution="site")
    with pytest.raises(ValueError, match="site-resolution"):
        ms.add_generation(np.arange(5), np.arange(5, 10), rng,
                          mutations=draw_mutations(50, 10, 0.1, rng))


def test_flip_rate_matches_nu():
    """The fraction of transmitted alleles that differ from the copied parental allele is nu."""
    rng = np.random.default_rng(9)
    map = GenomeMap.uniform(1000, n_chrom=2, morgans=2.0)
    n0 = 200
    fh = FounderHaplotypes(rng.integers(0, 2, size=(2 * n0, map.n_sites), dtype=np.uint8))
    nu = 0.02
    with_mu = MosaicStore(map, fh)
    without = MosaicStore(map, fh)
    mother, father = np.arange(0, n0, 2), np.arange(1, n0, 2)
    t = draw_transmission(map, 2 * mother.size, rng)
    mu = draw_mutations(map.n_sites, 2 * mother.size, nu, rng)
    with_mu.add_generation(mother, father, None, transmission=t, mutations=mu)
    without.add_generation(mother, father, None, transmission=t)
    sl = with_mu.generation_slices[1]
    ind = np.arange(sl.start, sl.stop)
    diff = with_mu.haplotypes(ind) != without.haplotypes(ind)
    cells = diff.size
    assert abs(diff.mean() - nu) < Z * np.sqrt(nu * (1 - nu) / cells)
    assert diff.sum() == mu.n_mutations
