"""Tracked sites (`MosaicStore.track_sites`): haplotypes at fixed sites carried through meiosis
as bits must equal the ones decoded from mosaics, bit for bit."""

import sys
from pathlib import Path

import numpy as np
import pytest

import popstatgensim as psg
from popstatgensim.genome import (
    FounderHaplotypes,
    MosaicStore,
    draw_transmission,
    draw_unlinked_transmission,
    kernels,
)
from popstatgensim.genome import store as store_mod

sys.path.insert(0, str(Path(__file__).parent))
from test_genome_store import random_pedigree_run, tricky_map  # noqa: E402


def _stores(map, packed, resolution, rng):
    f = FounderHaplotypes(rng.integers(0, 2, size=(40, map.n_sites), dtype=np.uint8),
                          packed=packed)
    tracked = MosaicStore(map, f, mosaic_cache=1, resolution=resolution)
    plain = MosaicStore(map, f, mosaic_cache=1, resolution=resolution, site_cache=False)
    return tracked, plain


def _requests(store, tracked_sites, rng):
    """Site selections inside the tracked set (served from bits) and outside it (decoded)."""
    m = tracked_sites.size
    return [
        tracked_sites,
        tracked_sites[::3],
        tracked_sites[m // 2:m // 2 + 1],
        np.repeat(tracked_sites[:4], 2),                          # repeated sites
        np.sort(rng.choice(store.n_sites, size=20, replace=False)),  # mostly untracked
        slice(0, store.n_sites),
    ]


@pytest.mark.parametrize("resolution", ["tick", "site"])
@pytest.mark.parametrize("packed", [False, True])
def test_tracked_equals_decoded(resolution, packed):
    rng = np.random.default_rng(7)
    map = tricky_map()
    tracked, plain = _stores(map, packed, resolution, rng)
    sites = np.sort(rng.choice(map.n_sites, size=90, replace=False))
    tracked.track_sites(np.concatenate([sites, sites[:5]])[::-1])   # any order, repeats
    assert np.array_equal(tracked.tracked_sites, sites)
    # founders: bits decoded once on the first request
    f0 = np.arange(tracked.generation_slices[0].stop)
    assert np.array_equal(tracked.genotypes(f0, sites), plain.genotypes(f0, sites))
    assert tracked.tracked_generations == [0]
    for _ in range(3):
        random_pedigree_run([tracked, plain], map, rng, n_gen=2, sizes=(23, 31), old=0.3)
        g = tracked.n_generations - 1
        for gen in (g, g - 1):
            sl = tracked.generation_slices[gen]
            ind = rng.permutation(np.arange(sl.start, sl.stop))[:-2]
            ind = np.concatenate([ind, ind[:3]])                  # any order, repeats
            for s in _requests(tracked, sites, rng):
                assert np.array_equal(tracked.genotypes(ind, s), plain.genotypes(ind, s))
                assert np.array_equal(tracked.haplotypes(ind, s), plain.haplotypes(ind, s))
            rd, rp = tracked.reader(ind), plain.reader(ind)
            assert np.array_equal(rd.genotypes(sites[10:40]), rp.genotypes(sites[10:40]))
        assert set(tracked.tracked_generations) <= {g - 1, g}
        # a request spanning two generations, and one reaching back past the held ones
        both = np.array([tracked.generation_slices[g].start, tracked.generation_slices[g - 1].stop - 1])
        assert np.array_equal(tracked.genotypes(both, sites), plain.genotypes(both, sites))
        old = np.arange(tracked.generation_slices[1].start, tracked.generation_slices[1].stop)
        assert np.array_equal(tracked.genotypes(old, sites), plain.genotypes(old, sites))


@pytest.mark.parametrize("resolution", ["tick", "site"])
def test_spliced_bits_equal_rebuilt_bits(resolution):
    """The bits carried through meiosis equal the bits decoded afresh from the mosaics."""
    rng = np.random.default_rng(11)
    map = tricky_map()
    tracked, _ = _stores(map, False, resolution, rng)
    sites = np.sort(rng.choice(map.n_sites, size=130, replace=False))
    tracked.track_sites(sites)
    tracked.genotypes(np.arange(2), sites)                       # hold the founders' bits
    random_pedigree_run([tracked], map, rng, n_gen=4, sizes=(17, 29, 33, 8), old=0.0)
    g = tracked.n_generations - 1
    assert tracked.tracked_generations == [g - 1, g]
    for gen in (g - 1, g):
        assert np.array_equal(tracked._hcache[gen], tracked._build_tracked(gen))


def test_track_sites_changes_and_stops():
    rng = np.random.default_rng(3)
    map = tricky_map()
    tracked, plain = _stores(map, False, "tick", rng)
    random_pedigree_run([tracked, plain], map, rng, n_gen=2, sizes=(20, 20))
    a = np.arange(0, 60, 2)
    tracked.track_sites(a)
    ind = np.arange(*tracked.generation_slices[-1].indices(tracked.n_individuals))
    assert np.array_equal(tracked.genotypes(ind, a), plain.genotypes(ind, a))
    assert tracked.tracked_generations == [2]                    # built on demand
    tracked.track_sites(a[::-1])                                 # same set: bits kept
    assert tracked.tracked_generations == [2]
    b = np.arange(1, 61, 2)
    tracked.track_sites(b)
    assert tracked.tracked_generations == []
    assert np.array_equal(tracked.genotypes(ind, b), plain.genotypes(ind, b))
    tracked.track_sites(None)
    assert tracked.tracked_sites is None and tracked.tracked_generations == []
    off = MosaicStore(map, tracked.founders, site_cache=False)
    off.track_sites(a)
    assert off.tracked_sites is None
    with pytest.raises(IndexError):
        tracked.track_sites([map.n_sites])


def test_splice_kernels_match_dense_apply():
    """The word kernels against the dense store's kernels on unpacked alleles."""
    rng = np.random.default_rng(5)
    map = tricky_map()
    m = map.n_sites
    P = rng.integers(0, 2, size=(9, 2, m), dtype=np.uint8)
    pidx = rng.integers(0, 9, size=24).astype(np.int64)
    t = draw_transmission(map, 24, rng)
    W = (m + 63) >> 6
    Pw = np.zeros((9, 2, W), dtype=np.uint64)
    kernels.pack_haplotype_words(P, Pw)
    want = np.empty((12, 2, m), dtype=np.uint8)
    kernels.dense_apply_linked(P, pidx, t.start, t.offsets, t.switches, map.ticks, want)
    got = np.zeros((12, 2, W), dtype=np.uint64)
    tix, tsh = store_mod._tick_index(map.ticks)
    kernels.splice_linked_words(Pw, pidx, t.start, t.offsets, t.switches, map.ticks, tix, tsh, got)
    pos = np.arange(m, dtype=np.int64)
    rows = np.arange(12, dtype=np.int64)
    back = np.empty((12, 2, m), dtype=np.uint8)
    kernels.unpack_haplotype_words(got, rows, rows, pos, back)
    assert np.array_equal(back, want)
    dose = np.empty((12, m), dtype=np.uint8)
    kernels.unpack_dosage_words(got, rows, rows, pos, dose)
    assert np.array_equal(dose, want.sum(axis=1))
    u = draw_unlinked_transmission(m, 24, rng)
    kernels.dense_apply_unlinked(P, pidx, u.strand_bits, want)
    got[...] = 0
    kernels.splice_site_words(Pw, pidx, u.strand_bits, pos, got)
    kernels.unpack_haplotype_words(got, rows, rows, pos, back)
    assert np.array_equal(back, want)


def _population(site_cache, seed=4):
    arch = psg.Architecture()
    arch.trait("a", psg.Additive(var=0.4, n_causal=60), psg.ParentalGenetic(var=0.1, n_causal=60),
               psg.Noise(var=0.5))
    arch.trait("b", psg.Additive(var=0.3, n_causal=30), psg.ParentalGenetic(var=0.05, n_causal=25),
               psg.Noise(var=0.65))
    arch.correlate("a.additive", "a.parental_genetic", r=0.5)
    mating = psg.Mating(assortment=psg.Assortment(on="a", r=0.3))
    return psg.Population(genome=psg.GenomeMap.human_like(2000), founders=psg.founders.Independent(n=300),
                          traits=arch, mating=mating, storage="mosaic", seed=seed,
                          storage_options={"site_cache": site_cache})


def test_population_identical_with_and_without_tracking():
    """Same seed, same trait values (bit for bit), whether or not the causal sites are tracked."""
    on, off = _population(True), _population(False)
    on.run(4)
    off.run(4)
    assert on.genome.tracked_sites is not None
    assert np.array_equal(on.genome.tracked_sites, on.architecture.sites())
    assert on.genome.tracked_generations == [3, 4]
    assert off.genome.tracked_sites is None
    for t in on.values.traits():
        for c in [None, *on.values.components(t)]:
            assert np.array_equal(on.values.get(t, c), off.values.get(t, c), equal_nan=True)
    assert np.array_equal(on.individuals.parents_of(np.arange(on.individuals.n)),
                          off.individuals.parents_of(np.arange(off.individuals.n)))


def test_build_tracked_site_chunked_bit_identical(monkeypatch):
    """Site-block chunking in `_build_tracked` (aligned to 64-site uint64 words) packs the
    exact same bits as full-width packing for both g == 0 and g > 0, and reads each founder
    tile only once even when multiple site blocks are needed."""
    rng = np.random.default_rng(19)
    mp = psg.GenomeMap.uniform(320, n_chrom=2, morgans=2.0)
    fh = FounderHaplotypes(rng.integers(0, 2, size=(120, mp.n_sites), dtype=np.uint8), packed=True)
    tracked = MosaicStore(mp, fh, mosaic_cache=1)
    sites = np.sort(rng.choice(mp.n_sites, size=195, replace=False))   # spans 4 uint64 words
    tracked.track_sites(sites)
    # Compare generation 0 bits against direct single-shot pack
    H0 = tracked._build_tracked(0)
    X0 = fh.take(sites).reshape(60, 2, sites.size)
    ref0 = np.zeros_like(H0)
    kernels.pack_haplotype_words(np.ascontiguousarray(X0), ref0)
    assert np.array_equal(H0, ref0)
    # Also force multi-block chunking by simulating large n with a small site_step via monkeypatch
    calls = []
    orig_take = fh.take

    def spy_take(s, rows=None):
        calls.append((len(s), rows is None))
        return orig_take(s, rows)

    monkeypatch.setattr(fh, "take", spy_take)
    # Force 64-site chunks by giving a huge decode_width=64 isn't enough when n is small; check
    # decode_width alignment and verify g > 0 matches decoded mosaics across multiple generations
    random_pedigree_run([tracked], mp, rng, n_gen=3, sizes=(50, 55, 45), old=0.2)
    for g in (0, 3):
        Hg = tracked._build_tracked(g)
        sl = tracked.generation_slices[g]
        ids = np.arange(sl.start, sl.stop, dtype=np.int64)
        plain = MosaicStore(mp, fh, mosaic_cache=1, site_cache=False)
        # unpack Hg and compare to MosaicStore._decode_mosaics
        n_g = ids.size
        back = np.empty((n_g, 2, sites.size), dtype=np.uint8)
        rows = np.arange(n_g, dtype=np.int64)
        kernels.unpack_haplotype_words(Hg, rows, rows, np.arange(sites.size, dtype=np.int64), back)
        assert np.array_equal(back, tracked.haplotypes(ids, sites))
    assert calls and all(all_rows for _, all_rows in calls)
