"""Site resolution of `MosaicStore` on effectively unlinked maps, and the blocked transmission draw.

A linked map with sites Morgans apart has more crossovers per meiosis than sites; a tick-exact
mosaic store then grows by about that many segments per haplotype per generation. At site
resolution the store keeps per-site strand bits and founder labels instead, with genotypes,
haplotypes and origin identical to a tick-resolution store's.
"""

import tracemalloc

import numpy as np
import pytest
from genome.test_genome_store import tricky_map

from popstatgensim.genome import (
    DenseStore,
    FounderHaplotypes,
    GenomeMap,
    MosaicStore,
    Transmission,
    draw_transmission,
    kernels,
    make_store,
)
from popstatgensim.genome import store as store_mod
from popstatgensim.genome import transmission as tr


def long_map(m=300, n_chrom=6):
    """Sites 2 Morgans apart: the benchmark's "effectively unlinked" map."""
    return GenomeMap.uniform(m, n_chrom=n_chrom, morgans=2.0 * m, bp_per_cm=1e3)


def one_shot_draw(map, n_gametes, rng):
    """`draw_transmission` as it was: all of a chunk's uniforms in one array."""
    lam = map.chrom_cm / 100.0
    n_c = map.n_chrom
    start = rng.integers(0, 2, size=n_gametes, dtype=np.uint8)
    n_out = np.empty(n_gametes, dtype=np.int64)
    pieces = []
    for g0 in range(0, n_gametes, tr.DRAW_CHUNK):
        g1 = min(n_gametes, g0 + tr.DRAW_CHUNK)
        cg = g1 - g0
        counts = rng.poisson(lam, size=(cg, n_c))
        per = counts.sum(axis=1)
        u = rng.random(int(per.sum()))
        bnd = rng.integers(0, 2, size=(cg, n_c - 1), dtype=np.uint8)
        u_off = np.zeros(cg, dtype=np.int64)
        np.cumsum(per[:-1], out=u_off[1:])
        ub = per + bnd.sum(axis=1, dtype=np.int64)
        ub_off = np.zeros(cg, dtype=np.int64)
        np.cumsum(ub[:-1], out=ub_off[1:])
        buf = np.empty(int(ub.sum()), dtype=np.uint32)
        kernels.assemble_switches(counts, u, u_off, bnd, map.chrom_ticks, start[g0:g1], ub_off,
                                  buf, n_out[g0:g1])
        off = np.zeros(cg + 1, dtype=np.int64)
        np.cumsum(n_out[g0:g1], out=off[1:])
        sw = np.empty(int(off[-1]), dtype=np.uint32)
        kernels.compact_rows(buf, ub_off, off, sw)
        pieces.append(sw)
    offsets = np.zeros(n_gametes + 1, dtype=np.int64)
    np.cumsum(n_out, out=offsets[1:])
    sw = np.concatenate(pieces) if pieces else np.zeros(0, dtype=np.uint32)
    return Transmission(start, offsets, sw)


DRAW_MAPS = [
    GenomeMap.uniform(50, n_chrom=3, morgans=3.0),
    long_map(400, 20),
    GenomeMap.uniform(4, n_chrom=4, morgans=0.4),
    GenomeMap.uniform(30, n_chrom=30, morgans=0.0),      # every site its own 0-cM chromosome
    GenomeMap.human_like(300, n_chrom=22),
    tricky_map(),
]


# -- the blocked draw --------------------------------------------------------------------------

@pytest.mark.parametrize("block,chunk", [(2**22, 2**17), (7, 2**17), (1, 13), (50, 5)])
def test_blocked_draw_matches_one_shot_draw(monkeypatch, block, chunk):
    monkeypatch.setattr(tr, "UNIFORM_BLOCK", block)
    monkeypatch.setattr(tr, "DRAW_CHUNK", chunk)
    for mp in DRAW_MAPS:
        for n in (0, 1, 37, 120):
            r_old, r_new = np.random.default_rng(5), np.random.default_rng(5)
            old = one_shot_draw(mp, n, r_old)
            assert draw_transmission(mp, n, r_new) == old
            assert r_old.random() == r_new.random()        # the same numbers were consumed


@pytest.mark.parametrize("block", [2**22, 3])
def test_site_strands_are_the_draws_strands(monkeypatch, block):
    monkeypatch.setattr(tr, "UNIFORM_BLOCK", block)
    for mp in DRAW_MAPS:
        for n in (0, 1, 64):
            r1, r2 = np.random.default_rng(9), np.random.default_rng(9)
            t = draw_transmission(mp, n, r1)
            bits = tr.draw_site_strands(mp, n, r2)
            assert r1.random() == r2.random()
            want = np.packbits(t.strand(mp.ticks), axis=1) if n else bits.strand_bits
            assert np.array_equal(bits.strand_bits, want)
            assert tr.strand_bits_of(t, mp) == bits
            # the site-resolution record has the same strands, and only at site bounds
            st = tr.site_transmission(bits, mp)
            assert np.array_equal(st.strand(mp.ticks), t.strand(mp.ticks))
            assert np.isin(st.switches, tr.site_bounds(mp)).all()
            assert tr.strand_bits_of(st, mp) == bits


def test_site_bounds():
    mp = tricky_map()
    b = tr.site_bounds(mp).astype(np.int64)
    t = mp.ticks.astype(np.int64)
    assert b[0] == 0
    assert np.all(b[1:] <= t[1:])
    assert np.all((b[1:] > t[:-1]) | (t[1:] == t[:-1]))
    first = np.flatnonzero(mp.chrom[1:] != mp.chrom[:-1]) + 1
    assert np.array_equal(b[first], mp.chrom_ticks[mp.chrom[first]])


# -- choosing the resolution -------------------------------------------------------------------

def test_auto_resolution():
    assert store_mod.mean_adjacent_recombination(long_map()) > 0.49
    assert store_mod.mean_adjacent_recombination(GenomeMap.uniform(30, n_chrom=30, morgans=0)) == 0.5
    rng = np.random.default_rng(0)
    for mp, want in [(long_map(), "site"), (GenomeMap.uniform(30, n_chrom=30, morgans=0), "site"),
                     (GenomeMap.uniform(300, n_chrom=2, morgans=2.0), "tick"),
                     (GenomeMap.human_like(300, n_chrom=3), "tick"),
                     (GenomeMap.human_like(1000), "tick"), (tricky_map(), "tick")]:
        fh = FounderHaplotypes(rng.integers(0, 2, size=(8, mp.n_sites), dtype=np.uint8))
        s = make_store(mp, fh)
        assert s.resolution == want and store_mod.genome_resolution(s) == want
        assert MosaicStore(mp, fh, resolution="tick").resolution == "tick"
        assert MosaicStore(mp, fh, resolution="site").resolution == "site"
    assert store_mod.genome_resolution(DenseStore(long_map(), fh_for(long_map()))) == "dense"
    with pytest.raises(ValueError, match="resolution"):
        MosaicStore(long_map(), fh_for(long_map()), resolution="exact")


def fh_for(mp, k=40, packed=False, seed=0):
    rng = np.random.default_rng(seed)
    return FounderHaplotypes(rng.integers(0, 2, size=(k, mp.n_sites), dtype=np.uint8),
                             packed=packed)


# -- equality with the tick-resolution store ---------------------------------------------------

def run_pair(mp, fh, cache, n_gen=6, n=25):
    """A tick- and a site-resolution store fed the same parents and the same random stream."""
    tick = MosaicStore(mp, fh, mosaic_cache=cache, resolution="tick")
    site = MosaicStore(mp, fh, mosaic_cache=cache, resolution="site")
    r1, r2 = np.random.default_rng(3), np.random.default_rng(3)
    pick = np.random.default_rng(11)
    for g in range(n_gen):
        last = tick.generation_slices[-1]
        mother = pick.integers(last.start, last.stop, n)
        father = pick.integers(0 if g % 2 else last.start, last.stop, n)   # overlapping gens
        tick.add_generation(mother, father, r1)
        site.add_generation(mother, father, r2)
    assert r1.random() == r2.random()
    return tick, site


@pytest.mark.parametrize("packed", [False, True])
@pytest.mark.parametrize("cache", [1, 3])
@pytest.mark.parametrize("which", ["long", "tricky"])
def test_site_store_equals_tick_store_at_the_sites(packed, cache, which):
    mp = long_map() if which == "long" else tricky_map()
    fh = fh_for(mp, packed=packed)
    tick, site = run_pair(mp, fh, cache)
    m = mp.n_sites
    everyone = np.arange(tick.n_individuals)
    rng = np.random.default_rng(1)
    for sites in (None, slice(3, 37), slice(5, m, 7), slice(10, 10),
                  np.sort(rng.choice(m, 33, replace=False)), np.array([0, 0, 1, m - 1])):
        for what in ("genotypes", "haplotypes", "origin"):
            assert np.array_equal(getattr(site, what)(everyone, sites),
                                  getattr(tick, what)(everyone, sites)), (what, sites)
    some = rng.integers(0, tick.n_individuals, 40)
    assert np.array_equal(site.reader(some).genotypes(slice(2, 50)),
                          tick.reader(some).genotypes(slice(2, 50)))
    kid = np.arange(*tick.generation_slices[-1].indices(tick.n_individuals))
    assert np.array_equal(site.untransmitted(kid, "father"), tick.untransmitted(kid, "father"))
    assert np.allclose(site.allele_freq(everyone), tick.allele_freq(everyone))
    # dropping the cache rebuilds the same labels from the records
    site.retain(1)
    assert np.array_equal(site.origin(everyone), tick.origin(everyone))


def test_site_store_ibd_is_tick_ibd_on_site_records():
    """At site resolution, mosaics and IBD are those of a tick store fed the site records."""
    mp = long_map()
    fh = fh_for(mp)
    _, site = run_pair(mp, fh, cache=2)
    ref = MosaicStore(mp, fh, resolution="tick")
    for g in range(1, site.n_generations):
        rows = np.arange(*site.generation_slices[g].indices(site.n_individuals))
        mother, father = site.parents(rows)
        ref.add_generation(mother, father, None, transmission=site.transmission(g))
    everyone = np.arange(site.n_individuals)
    mos = site.mosaics(everyone)
    mos.validate(mp.total_ticks)
    assert mos == ref.mosaics(everyone)
    assert set(np.unique(mos.left)) <= set(tr.site_bounds(mp).tolist())
    pairs = np.random.default_rng(2).integers(0, site.n_individuals, size=(60, 2))
    a, b = site.ibd_sharing(pairs), ref.ibd_sharing(pairs)
    for f in ("ibd0", "ibd1", "ibd2", "kinship", "shared_cm"):
        assert np.array_equal(getattr(a, f), getattr(b, f))
    i, j = int(pairs[0, 0]), int(pairs[0, 1])
    sa, sb = site.ibd_segments(i, j), ref.ibd_segments(i, j)
    assert np.array_equal(sa.start_tick, sb.start_tick) and np.array_equal(sa.founder, sb.founder)
    last = np.arange(*site.generation_slices[-1].indices(site.n_individuals))
    assert (site.ibd_kinship(last) != ref.ibd_kinship(last)).nnz == 0
    # a site store replaying its own records (as a load does) is the same store
    again = MosaicStore(mp, fh, resolution="site")
    for g in range(1, site.n_generations):
        rows = np.arange(*site.generation_slices[g].indices(site.n_individuals))
        mother, father = site.parents(rows)
        again.add_generation(mother, father, None, transmission=site._records[g])
    assert again.mosaics(everyone) == mos


def test_tick_store_unchanged_on_ordinary_maps():
    """`resolution="auto"` on an ordinary map is the tick store, draw for draw."""
    mp = GenomeMap.uniform(300, n_chrom=2, morgans=2.0)
    fh = fh_for(mp)
    auto = MosaicStore(mp, fh, crossover_draw="stream")
    r1, r2 = np.random.default_rng(4), np.random.default_rng(4)
    recs = []
    for g in range(3):
        last = auto.generation_slices[-1]
        mo = np.arange(last.start, last.stop)[::-1]
        fa = np.arange(last.start, last.stop)
        auto.add_generation(mo, fa, r1)
        recs.append(one_shot_draw(mp, 2 * mo.shape[0], r2))
    for g, t in enumerate(recs, start=1):
        assert auto.transmission(g) == t


# -- memory ------------------------------------------------------------------------------------

def test_site_store_memory_is_dense_sized(monkeypatch):
    """On a 2-Morgan-spacing map a run stays within a dense genome's memory.

    The tick-exact store would hold about 2 * M switches per gamete and add about that many
    segments per haplotype each generation; the site store holds M/8 bytes of strand bits per
    gamete and its cached generations' founder labels.
    """
    monkeypatch.setattr(tr, "UNIFORM_BLOCK", 2**16)
    m, n, gens, cache = 4000, 1000, 5, 3
    mp = long_map(m, 20)
    fh = fh_for(mp, k=2 * n, seed=1)
    s = MosaicStore(mp, fh, mosaic_cache=cache, crossover_draw="stream")
    assert s.resolution == "site"
    rng = np.random.default_rng(0)
    s.add_generation(np.arange(n), np.arange(n)[::-1], rng)     # compile the kernels first
    tracemalloc.start()
    try:
        for _ in range(gens):
            last = s.generation_slices[-1]
            par = np.arange(last.start, last.stop)
            s.add_generation(par, rng.permutation(par), rng)
        g = s.genotypes(np.arange(*s.generation_slices[-1].indices(s.n_individuals)))
        _, peak = tracemalloc.get_traced_memory()
    finally:
        tracemalloc.stop()
    # a dense store keeping the same generations with origin: (n, 2, M) uint8 + int32 each
    dense = (cache + 1) * n * 2 * m * (1 + 4)
    assert peak < dense, (peak, dense)
    assert g.shape == (n, m)
    # for scale: the tick-exact records of one generation alone
    t = draw_transmission(mp, 2 * n, np.random.default_rng(0))
    assert t.switches.nbytes > 10 * s._records[-1].strand_bits.nbytes


# -- population, save and load -----------------------------------------------------------------

def test_population_site_resolution_roundtrip(tmp_path):
    import json

    import popstatgensim as psg

    mp = long_map(400, 20)
    kw = dict(genome=mp, founders=psg.founders.Independent(n=60), seed=7)
    pop = psg.Population(**kw)
    pop.run(3)
    ref = psg.Population(**kw, storage_options={"resolution": "tick"})
    ref.run(3)
    assert pop.genome.resolution == "site" and ref.genome.resolution == "tick"
    everyone = np.arange(pop.individuals.n)
    assert np.array_equal(pop.genome.haplotypes(everyone), ref.genome.haplotypes(everyone))
    assert np.array_equal(pop.genome.origin(everyone), ref.genome.origin(everyone))
    pop.save(tmp_path / "p")
    manifest = json.loads((tmp_path / "p" / "manifest.json").read_text())
    assert manifest["genome_resolution"] == "site"
    back = psg.Population.load(tmp_path / "p")
    assert back.genome.resolution == "site"
    assert np.array_equal(back.genome.origin(everyone), pop.genome.origin(everyone))
    assert back.genome.mosaics(everyone) == pop.genome.mosaics(everyone)
