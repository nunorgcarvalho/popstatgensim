"""Genome stores (design section 4.6): the mosaic/dense equivalence invariant and the API."""

import numpy as np
import pytest
from helpers.genome_reference import ref_dense_linked, ref_dense_unlinked, strand_at

from popstatgensim.genome import (
    DenseStore,
    FounderHaplotypes,
    GenomeMap,
    MosaicStore,
    draw_transmission,
    draw_unlinked_transmission,
    make_store,
)
from popstatgensim.genome import kernels
from popstatgensim.genome import store as store_mod

Z = 6.0


def tricky_map():
    """Several chromosomes, sites sharing ticks, sites at both chromosome ends, a 0-cM
    chromosome."""
    chrom, pos_cm = [], []
    for c, (n, length) in enumerate([(70, 120.0), (1, 0.0), (45, 60.0), (60, 150.0)]):
        if length == 0:
            p = np.zeros(n)
        else:
            p = np.sort(np.random.default_rng(c).uniform(0, length, size=n))
            p[0], p[-1] = 0.0, length
            p[10:14] = p[10]                      # four sites sharing one tick
        chrom.append(np.full(n, c))
        pos_cm.append(p)
    chrom = np.concatenate(chrom)
    pos_cm = np.concatenate(pos_cm)
    pos_bp = np.concatenate([np.arange(1, (chrom == c).sum() + 1) for c in range(4)])
    return GenomeMap.from_arrays(chrom, pos_bp, pos_cm, chrom_cm=np.array([120.0, 0.0, 60, 150]))


def random_pedigree_run(stores, map, rng, n_gen=6, sizes=(30, 45, 25, 40, 35, 30), old=0.2):
    """Feed identical random generations to every store; parents mostly from the latest
    generation, a fraction ``old`` from any earlier one (overlapping generations), selfing
    allowed. Returns the transmissions."""
    records = []
    s0 = stores[0]
    for g in range(n_gen):
        n = sizes[g % len(sizes)]
        last = s0.generation_slices[-1]
        mother = rng.integers(last.start, last.stop, size=n)
        father = rng.integers(last.start, last.stop, size=n)
        flip = rng.random(n) < old
        father[flip] = rng.integers(0, last.stop, size=flip.sum())
        selfing = rng.random(n) < 0.05
        father[selfing] = mother[selfing]
        t = draw_transmission(map, 2 * n, rng)
        for s in stores:
            s.add_generation(mother, father, None, transmission=t)
        records.append(t)
    return records


def site_sets(map, rng):
    m = map.n_sites
    shared = np.flatnonzero(np.diff(map.ticks.astype(np.int64)) == 0)
    return [
        None,
        slice(0, m),
        slice(3, 97),
        slice(70, 71),                             # the single-site 0-cM chromosome
        slice(5, 150, 7),
        slice(10, 10),                             # empty
        np.sort(rng.choice(m, size=33, replace=False)),
        np.unique(np.concatenate([shared[:3], shared[:3] + 1, [m - 1]])),
        np.array([0, 0, 1, 1, m - 1]),             # repeated sites
    ]


@pytest.mark.parametrize("packed", [False, True])
@pytest.mark.parametrize("cache", [1, 3])
@pytest.mark.parametrize("decode_block", [8192, 16])
def test_mosaic_and_dense_stores_agree(packed, cache, decode_block, monkeypatch):
    """The section 4.6 invariant: same founders and records -> identical haplotypes."""
    monkeypatch.setattr(store_mod, "DECODE_BLOCK", decode_block)
    rng = np.random.default_rng(100 + 10 * packed + cache)
    map = tricky_map()
    n0 = 24
    fh = FounderHaplotypes(rng.integers(0, 2, size=(2 * n0, map.n_sites), dtype=np.uint8),
                           packed=packed)
    # a tiny founder block forces many site blocks and the needed-rows path
    ms = MosaicStore(map, fh, mosaic_cache=cache, founder_block_bytes=48 * 16)
    ds = DenseStore(map, fh, keep_last=None, track_origin=True)
    random_pedigree_run([ms, ds], map, rng)
    assert ms.generation_slices == ds.generation_slices
    everyone = rng.permutation(ms.n_individuals)
    subsets = [everyone, everyone[:7], np.array([ms.n_individuals - 1, 0, 3, 3]),
               np.arange(ms.generation_slices[2].start, ms.generation_slices[2].stop)[::-1]]
    for ind in subsets:
        for sites in site_sets(map, rng):
            h = ms.haplotypes(ind, sites)
            assert h.dtype == np.uint8
            assert np.array_equal(h, ds.haplotypes(ind, sites))
            assert np.array_equal(ms.genotypes(ind, sites), ds.genotypes(ind, sites))
            o = ms.origin(ind, sites)
            assert o.dtype == np.int32
            assert np.array_equal(o, ds.origin(ind, sites))


def test_rebuilt_mosaics_equal_cached_ones():
    rng = np.random.default_rng(5)
    map = GenomeMap.human_like(400, n_chrom=5)
    fh = FounderHaplotypes(rng.integers(0, 2, size=(60, map.n_sites), dtype=np.uint8))
    small = MosaicStore(map, fh, mosaic_cache=1, compose="eager")
    big = MosaicStore(map, fh, mosaic_cache=100, compose="eager")
    random_pedigree_run([small, big], map, rng, n_gen=7)
    assert small.cached_generations == [7]
    assert big.cached_generations == list(range(1, 8))
    ind = rng.permutation(small.n_individuals)
    assert small.mosaics(ind) == big.mosaics(ind)
    small.mosaics(ind).validate(map.total_ticks)
    assert np.array_equal(small.genotypes(ind), big.genotypes(ind))
    # eviction did not lose anything: the cache is unchanged by the rebuild
    assert small.cached_generations == [7]


def test_rebuild_only_composes_the_requested_lineages(monkeypatch):
    rng = np.random.default_rng(6)
    map = GenomeMap.uniform(100, n_chrom=2, morgans=2.0)
    fh = FounderHaplotypes(rng.integers(0, 2, size=(400, map.n_sites), dtype=np.uint8))
    ms = MosaicStore(map, fh, mosaic_cache=1)
    ms.trace_back = False                       # forward composition
    random_pedigree_run([ms], map, rng, n_gen=6, sizes=(200,), old=0.0)
    composed = []
    real = store_mod.compose

    def counting(parents, pog, t):
        composed.append(t.n_gametes)
        return real(parents, pog, t)

    monkeypatch.setattr(store_mod, "compose", counting)
    two = np.array([ms.generation_slices[2].start + 3, ms.generation_slices[2].start + 150])
    ms.genotypes(two)
    # 2 individuals of generation 2 (4 gametes) and at most 4 parents in generation 1 (8 gametes)
    assert sum(composed) <= 12 and len(composed) == 2


def test_mendelian_transmission_and_untransmitted():
    rng = np.random.default_rng(7)
    map = tricky_map()
    fh = FounderHaplotypes(rng.integers(0, 2, size=(40, map.n_sites), dtype=np.uint8))
    stores = [MosaicStore(map, fh, mosaic_cache=1), DenseStore(map, fh, keep_last=None)]
    records = random_pedigree_run(stores, map, rng, n_gen=4)
    for st in stores:
        for g in range(1, st.n_generations):
            kids = np.arange(st.generation_slices[g].start, st.generation_slices[g].stop)
            strands = strand_at(records[g - 1], map.ticks)
            mother, father = st.parents(kids)
            kid_h = st.haplotypes(kids)
            for k, (par, name) in enumerate([(mother, "mother"), (father, "father")]):
                par_h = st.haplotypes(par)
                s = strands[k::2]                             # gametes 2j (maternal), 2j+1
                got = np.take_along_axis(par_h, s[:, None, :].astype(np.int64), axis=1)[:, 0]
                other = np.take_along_axis(par_h, 1 - s[:, None, :].astype(np.int64), axis=1)[:, 0]
                assert np.array_equal(kid_h[:, k], got)
                assert np.all((kid_h[:, k] == par_h[:, 0]) | (kid_h[:, k] == par_h[:, 1]))
                assert np.array_equal(st.untransmitted(kids, name), other)
                sub = np.array([1, 4, 4, 90])
                assert np.array_equal(st.untransmitted(kids[::-1], name, sub),
                                      other[::-1][:, sub])
    with pytest.raises(ValueError):
        stores[0].untransmitted(np.array([0]), "mother")
    with pytest.raises(ValueError):
        stores[0].untransmitted(np.array([60]), "parent")


def test_unlinked_dense_store_independent_assortment():
    rng = np.random.default_rng(8)
    map = GenomeMap.unlinked_sites(37)
    alleles = np.zeros((4, 37), dtype=np.uint8)
    alleles[1] = 1                         # founder 0 is heterozygous at every site
    fh = FounderHaplotypes(alleles)
    st = make_store(map, fh, track_origin=True)
    assert isinstance(st, DenseStore)
    n = 20_000
    t = draw_unlinked_transmission(map.n_sites, 2 * n, rng)
    st.add_generation(np.zeros(n, dtype=np.int64), np.ones(n, dtype=np.int64), None,
                      transmission=t)
    kids = np.arange(2, 2 + n)
    h = st.haplotypes(kids)[:, 0]
    assert np.array_equal(h, t.strand(37)[0::2])
    assert np.all(np.abs(h.mean(axis=0) - 0.5) < Z * np.sqrt(0.25 / n))
    rec = (h[:, 1:] != h[:, :-1]).mean(axis=0)
    assert np.all(np.abs(rec - 0.5) < Z * np.sqrt(0.25 / n))
    assert np.array_equal(st.origin(kids)[:, 0], h.astype(np.int32))
    # drawn path; keep_last=2 drops the founders' arrays (and, unlinked, nothing else yet)
    st.add_generation(kids[:10], kids[10:20], np.random.default_rng(1))
    assert st.n_individuals == 2 + n + 10
    assert st.transmission(1) is t and not st.has_genotypes(np.array([0]))
    st.add_generation(np.arange(2 + n, 2 + n + 5), np.arange(2 + n + 5, 2 + n + 10),
                      np.random.default_rng(2))
    with pytest.raises(ValueError):                 # unlinked records go with their arrays
        st.transmission(1)


def test_dense_kernels_against_reference():
    rng = np.random.default_rng(9)
    map = tricky_map()
    P = rng.integers(0, 2, size=(6, 2, map.n_sites), dtype=np.uint8)
    pidx = rng.integers(0, 6, size=20).astype(np.int64)
    t = draw_transmission(map, 20, rng)
    out = np.empty((10, 2, map.n_sites), dtype=np.uint8)
    kernels.dense_apply_linked(P, pidx, t.start, t.offsets, t.switches, map.ticks, out)
    assert np.array_equal(out, ref_dense_linked(P, pidx, t, map.ticks))
    u = draw_unlinked_transmission(map.n_sites, 20, rng)
    kernels.dense_apply_unlinked(P, pidx, u.strand_bits, out)
    assert np.array_equal(out, ref_dense_unlinked(P, pidx, u.strand_bits))


def test_founder_generation_decodes_to_founder_alleles():
    rng = np.random.default_rng(10)
    map = GenomeMap.uniform(50, n_chrom=2)
    a = rng.integers(0, 2, size=(8, 50), dtype=np.uint8)
    for st in (MosaicStore(map, FounderHaplotypes(a)), DenseStore(map, FounderHaplotypes(a))):
        assert st.n_individuals == 4 and st.generation_slices == [slice(0, 4)]
        assert np.array_equal(st.haplotypes(np.arange(4)), a.reshape(4, 2, 50))
        assert np.array_equal(st.genotypes(slice(0, 4)), a.reshape(4, 2, 50).sum(axis=1))
        assert np.allclose(st.allele_freq(np.arange(4)), a.mean(axis=0))


def test_iter_genotypes_and_allele_freq():
    rng = np.random.default_rng(11)
    map = tricky_map()
    fh = FounderHaplotypes(rng.integers(0, 2, size=(30, map.n_sites), dtype=np.uint8),
                           packed=True)
    ms = MosaicStore(map, fh, mosaic_cache=1, founder_block_bytes=30 * 8)
    random_pedigree_run([ms], map, rng, n_gen=3)
    ind = rng.permutation(ms.n_individuals)[:50]
    full = ms.genotypes(ind)
    blocks = list(ms.iter_genotypes(ind, block_size=17))
    assert [b[0] for b in blocks][0] == slice(0, 17)
    assert np.array_equal(np.concatenate([b[1] for b in blocks], axis=1), full)
    assert np.allclose(ms.allele_freq(ind), full.mean(axis=0) / 2)
    with pytest.raises(ValueError):
        ms.allele_freq(np.zeros(0, dtype=np.int64))


def test_dense_retention():
    rng = np.random.default_rng(12)
    map = GenomeMap.uniform(30, n_chrom=2)
    fh = FounderHaplotypes(rng.integers(0, 2, size=(20, 30), dtype=np.uint8))
    ds = DenseStore(map, fh)                               # keep_last=2 by default
    ms = MosaicStore(map, fh)
    random_pedigree_run([ds, ms], map, rng, n_gen=3, old=0.0)
    assert ds.has_genotypes(np.arange(ds.generation_slices[2].start, ds.n_individuals))
    assert not ds.has_genotypes(np.array([0]))
    with pytest.raises(ValueError):
        ds.genotypes(np.array([0]))
    last = np.arange(ds.generation_slices[-1].start, ds.n_individuals)
    assert np.array_equal(ds.genotypes(last), ms.genotypes(last))
    assert np.array_equal(ds.untransmitted(last, "father"), ms.untransmitted(last, "father"))
    ds.retain([-1])
    assert not ds.has_genotypes(np.array([ds.generation_slices[-2].start]))
    assert ds.has_genotypes(last)
    with pytest.raises(ValueError):                         # parents were dropped
        ds.add_generation(np.array([ds.generation_slices[-2].start]), last[:1], rng)
    ds.add_generation(last[:3], last[3:6], rng)
    # the mosaic store can drop only caches: everything stays decodable
    ms.retain(1)
    assert ms.cached_generations == [3] and ms.has_genotypes(np.array([0]))
    assert ms.genotypes(np.array([0, 25])).shape == (2, 30)


def test_add_generation_validation():
    rng = np.random.default_rng(13)
    map = GenomeMap.uniform(30, n_chrom=2)
    fh = FounderHaplotypes(rng.integers(0, 2, size=(20, 30), dtype=np.uint8))
    ms = MosaicStore(map, fh)
    with pytest.raises(IndexError):
        ms.add_generation(np.array([0, 10]), np.array([1, 2]), rng)
    with pytest.raises(ValueError):
        ms.add_generation(np.array([0, 1]), np.array([1]), rng)
    with pytest.raises(TypeError):
        ms.add_generation(np.array([0]), np.array([1]), rng,
                          transmission=draw_unlinked_transmission(30, 2, rng))
    with pytest.raises(ValueError):
        ms.add_generation(np.array([0]), np.array([1]), rng,
                          transmission=draw_transmission(map, 4, rng))
    from popstatgensim.genome import Transmission
    beyond = Transmission(np.array([0, 0]), np.array([0, 1, 1]),
                          np.array([map.total_ticks], dtype=np.uint32))
    with pytest.raises(ValueError):
        ms.add_generation(np.array([0]), np.array([1]), rng, transmission=beyond)
    assert ms.n_generations == 1                            # nothing was appended
    ms.add_generation(np.array([0, 2]), np.array([1, 3]), rng)
    assert ms.generation_slices[-1] == slice(10, 12)
    assert np.array_equal(ms.parents(np.array([11, 0]))[0], [2, -1])
    assert ms.transmission(-1).n_gametes == 4
    assert np.array_equal(ms.generation_of(np.array([0, 9, 10, 11])), [0, 0, 1, 1])


def test_make_store_and_options():
    rng = np.random.default_rng(14)
    fh = FounderHaplotypes(rng.integers(0, 2, size=(4, 10), dtype=np.uint8))
    assert isinstance(make_store(GenomeMap.uniform(10), fh), MosaicStore)
    assert isinstance(make_store(GenomeMap.uniform(10), fh, kind="dense"), DenseStore)
    assert make_store(GenomeMap.uniform(10), fh, mosaic_cache=5).mosaic_cache == 5
    with pytest.raises(ValueError):
        make_store(GenomeMap.unlinked_sites(10), fh, kind="mosaic")
    with pytest.raises(ValueError):
        make_store(GenomeMap.uniform(10), fh, kind="other")
    with pytest.raises(ValueError):
        make_store(GenomeMap.uniform(11), fh)
    with pytest.raises(ValueError):
        DenseStore(GenomeMap.uniform(10), fh).origin(np.array([0]))


def test_drawn_generations_are_reproducible():
    map = GenomeMap.human_like(300, n_chrom=3)
    a = np.random.default_rng(15).integers(0, 2, size=(20, 300), dtype=np.uint8)
    out = []
    for _ in range(2):
        st = MosaicStore(map, FounderHaplotypes(a))
        rng = np.random.default_rng(99)
        st.add_generation(np.arange(0, 10, 2), np.arange(1, 10, 2), rng)
        out.append(st.genotypes(np.arange(10, 15)))
    assert np.array_equal(out[0], out[1])


@pytest.mark.parametrize("kind", ["mosaic", "dense"])
def test_reader_decodes_like_the_store(kind):
    """GenomeStore.reader resolves the individuals once and decodes any site selection."""
    rng = np.random.default_rng(21)
    map = tricky_map()
    fh = FounderHaplotypes(rng.integers(0, 2, size=(30, map.n_sites), dtype=np.uint8))
    options = {"mosaic_cache": 1} if kind == "mosaic" else {"keep_last": None, "track_origin": True}
    store = make_store(map, fh, kind, **options)
    random_pedigree_run([store], map, rng, n_gen=4)
    ind = rng.integers(0, store.n_individuals, size=40)          # any order, repeats
    rd = store.reader(ind)
    assert rd.n == 40 and not rd.individuals.flags.writeable and "GenotypeReader" in repr(rd)
    for sites in (None, slice(5, 77), np.sort(rng.choice(map.n_sites, 23, replace=False))):
        np.testing.assert_array_equal(rd.genotypes(sites), store.genotypes(ind, sites))
        np.testing.assert_array_equal(rd.haplotypes(sites), store.haplotypes(ind, sites))
        np.testing.assert_array_equal(rd.origin(sites), store.origin(ind, sites))


def test_iter_genotypes_over_a_site_selection():
    rng = np.random.default_rng(12)
    map = tricky_map()
    fh = FounderHaplotypes(rng.integers(0, 2, size=(30, map.n_sites), dtype=np.uint8))
    ms = MosaicStore(map, fh, mosaic_cache=1)
    random_pedigree_run([ms], map, rng, n_gen=3)
    ind = rng.permutation(ms.n_individuals)[:25]
    sites = np.sort(rng.choice(map.n_sites, 60, replace=False))
    blocks = list(ms.iter_genotypes(ind, block_size=16, sites=sites))
    assert [b[0] for b in blocks] == [slice(a, min(60, a + 16)) for a in range(0, 60, 16)]
    np.testing.assert_array_equal(np.concatenate([b[1] for b in blocks], axis=1),
                                  ms.genotypes(ind, sites))
    rng_blocks = list(ms.iter_genotypes(ind, block_size=10, sites=slice(30, 55)))
    np.testing.assert_array_equal(np.concatenate([b[1] for b in rng_blocks], axis=1),
                                  ms.genotypes(ind, slice(30, 55)))
    with pytest.raises(ValueError):
        list(ms.iter_genotypes(ind, block_size=0))
