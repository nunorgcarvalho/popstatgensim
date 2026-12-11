"""On-demand composition of mosaics (`MosaicStore(compose=...)`): every mode gives the eager
store's mosaics, alleles and IBD, whatever the order of requests."""

import numpy as np
import pytest

from popstatgensim.genome import FounderHaplotypes, GenomeMap, MosaicStore
from popstatgensim.genome import store as store_mod
from popstatgensim.genome.transmission import draw_transmission

from genome.test_genome_store import random_pedigree_run, tricky_map

MODES = ("eager", "on_demand", "auto")


def _stores(map, fh, resolution="tick", mosaic_cache=3):
    return {m: MosaicStore(map, fh, mosaic_cache=mosaic_cache, resolution=resolution, compose=m)
            for m in MODES}


def _requests(st, rng):
    """A sequence of requests that overlap: subsets, supersets, repeats, mixed generations."""
    n = st.n_individuals
    last = st.generation_slices[-1]
    small = np.sort(rng.choice(np.arange(last.start, last.stop), size=5, replace=False))
    mixed = rng.choice(n, size=min(n, 40), replace=False)
    return [small, np.concatenate([small, rng.integers(last.start, last.stop, size=6)]),
            mixed, rng.permutation(n), small[::-1]]


def _check_same(stores, rng, map):
    eager = stores["eager"]
    sites = [None, np.sort(rng.choice(map.n_sites, size=17, replace=False))]
    for req in _requests(eager, rng):
        ref_mos = eager.mosaics(req)
        for st in stores.values():
            assert st.mosaics(req) == ref_mos
            for s in sites:
                assert np.array_equal(st.genotypes(req, s), eager.genotypes(req, s))
                assert np.array_equal(st.haplotypes(req, s), eager.haplotypes(req, s))
                assert np.array_equal(st.origin(req, s), eager.origin(req, s))
    u = np.unique(_requests(eager, rng)[2])
    pairs = np.column_stack([u[:-1], u[1:]])
    ref = eager.ibd_sharing(pairs)
    for st in stores.values():
        sh = st.ibd_sharing(pairs)
        for f in ("ibd0", "ibd1", "ibd2", "kinship"):
            if hasattr(ref, f):
                assert np.array_equal(getattr(sh, f), getattr(ref, f))
        assert (st.ibd_kinship(u) != eager.ibd_kinship(u)).nnz == 0
        s1, s2 = st.ibd_segments(int(u[0]), int(u[-1])), eager.ibd_segments(int(u[0]), int(u[-1]))
        for f in vars(s2):
            a, b = getattr(s1, f), getattr(s2, f)
            assert np.array_equal(a, b) if isinstance(b, np.ndarray) else a == b


@pytest.mark.parametrize("seed", [1, 2, 3, 4])
@pytest.mark.parametrize("resolution", ["tick", "site"])
@pytest.mark.parametrize("mosaic_cache", [1, 3])
def test_modes_equal_eager(seed, resolution, mosaic_cache):
    rng = np.random.default_rng(seed)
    map = tricky_map() if resolution == "tick" else GenomeMap.uniform(60, n_chrom=3, morgans=40.0)
    fh = FounderHaplotypes(rng.integers(0, 2, size=(60, map.n_sites), dtype=np.uint8))
    stores = _stores(map, fh, resolution, mosaic_cache)
    random_pedigree_run(list(stores.values()), map, rng, n_gen=7)
    assert stores["on_demand"].cached_generations == []
    _check_same(stores, rng, map)


def test_requests_between_generations_equal_eager():
    """Reads interleaved with new generations (kept mosaics, eviction, auto switching)."""
    rng = np.random.default_rng(11)
    map = GenomeMap.human_like(300, n_chrom=4)
    fh = FounderHaplotypes(rng.integers(0, 2, size=(80, map.n_sites), dtype=np.uint8))
    stores = _stores(map, fh, mosaic_cache=2)
    for _ in range(6):
        random_pedigree_run(list(stores.values()), map, rng, n_gen=1, sizes=(50,))
        last = stores["eager"].generation_slices[-1]
        every = np.arange(last.start, last.stop)
        some = every[::7]
        req = every if rng.random() < 0.5 else some
        ref = stores["eager"].genotypes(req)
        for st in stores.values():
            assert np.array_equal(st.genotypes(req), ref)
    _check_same(stores, rng, map)


def test_on_demand_composes_only_lineages_and_keeps_what_was_asked(monkeypatch):
    rng = np.random.default_rng(6)
    map = GenomeMap.uniform(100, n_chrom=2, morgans=2.0)
    fh = FounderHaplotypes(rng.integers(0, 2, size=(400, map.n_sites), dtype=np.uint8))
    ms = MosaicStore(map, fh, compose="on_demand")
    ms.trace_back = False                       # forward composition (traced: see below)
    composed = []
    real = store_mod.compose

    def counting(parents, pog, t):
        composed.append(t.n_gametes)
        return real(parents, pog, t)

    monkeypatch.setattr(store_mod, "compose", counting)
    random_pedigree_run([ms], map, rng, n_gen=3, sizes=(200,), old=0.0)
    assert composed == [] and ms.cached_generations == []
    two = np.array([ms.generation_slices[3].start + 3, ms.generation_slices[3].start + 150])
    x = ms.genotypes(two)
    # 4 gametes in generation 3, at most 8 in generation 2 and 16 in generation 1
    assert len(composed) == 3 and sum(composed) <= 28
    # the requested individuals are kept, their ancestors are not
    assert sorted(ms._kept) == [3] and np.array_equal(ms._kept[3][0], two)
    composed.clear()
    assert np.array_equal(ms.genotypes(two[::-1]), x[::-1])
    ms.haplotypes(two)
    ms.ibd_sharing(two[0], two[1])
    assert composed == []


def test_trace_back_composes_nothing_and_keeps_what_was_asked(monkeypatch):
    """Traced back (the default): no ancestor is composed, the requested individuals are kept
    and served from there."""
    rng = np.random.default_rng(6)
    map = GenomeMap.uniform(100, n_chrom=2, morgans=2.0)
    fh = FounderHaplotypes(rng.integers(0, 2, size=(400, map.n_sites), dtype=np.uint8))
    ms = MosaicStore(map, fh, compose="on_demand")
    traced = []
    real = MosaicStore._trace_back

    def spy(self, ids):
        traced.append(ids.shape[0])
        return real(self, ids)

    monkeypatch.setattr(MosaicStore, "_trace_back", spy)
    monkeypatch.setattr(store_mod, "compose", None)          # composing would fail
    random_pedigree_run([ms], map, rng, n_gen=3, sizes=(200,), old=0.0)
    two = np.array([ms.generation_slices[3].start + 3, ms.generation_slices[3].start + 150])
    x = ms.genotypes(two)
    assert traced == [2] and sorted(ms._kept) == [3] and np.array_equal(ms._kept[3][0], two)
    assert np.array_equal(ms.genotypes(two[::-1]), x[::-1])
    ms.haplotypes(two)
    ms.ibd_sharing(two[0], two[1])
    assert traced == [2]


@pytest.mark.parametrize("seed,block,room", [(1, 256, 64), (2, 256, 64), (3, 256, 64),
                                             (4, 1, 64), (5, 7, 0)])
def test_trace_back_equals_forward(seed, block, room, monkeypatch):
    """Tracing back and composing forward give the same mosaics, whatever is at hand (cached
    generations, kept individuals) and in any sequence of requests; also with one row per
    block and with no room to grow (every step redone exactly)."""
    monkeypatch.setattr(store_mod, "_TRACE_BLOCK", block)
    monkeypatch.setattr(store_mod, "_TRACE_ROOM", room)
    rng = np.random.default_rng(seed)
    map = tricky_map()
    fh = FounderHaplotypes(rng.integers(0, 2, size=(120, map.n_sites), dtype=np.uint8))
    a = MosaicStore(map, fh, compose="auto", mosaic_cache=2)
    b = MosaicStore(map, fh, compose="auto", mosaic_cache=2)
    a.trace_back = False
    random_pedigree_run([a, b], map, rng, n_gen=7, sizes=(60, 90, 70), old=0.3)
    n = a.generation_slices[-1].stop
    for k in range(6):
        if k == 3:                                           # a bulk read caches a generation
            last = a.generation_slices[-1]
            ids = np.arange(last.start, last.stop)
        else:
            ids = np.sort(rng.choice(n, int(rng.integers(1, 40)), replace=False))
        ma, mb = a.mosaics(ids), b.mosaics(ids)
        assert np.array_equal(ma.offsets, mb.offsets)
        assert np.array_equal(ma.left, mb.left)
        assert np.array_equal(ma.founder, mb.founder)
        assert np.array_equal(a.genotypes(ids), b.genotypes(ids))


def test_ancestors_are_freed_once_used(monkeypatch):
    """Free as you go: at most the generation being composed and its parents' are held."""
    rng = np.random.default_rng(8)
    map = GenomeMap.uniform(100, n_chrom=2, morgans=2.0)
    fh = FounderHaplotypes(rng.integers(0, 2, size=(200, map.n_sites), dtype=np.uint8))
    ms = MosaicStore(map, fh, compose="on_demand")
    ms.trace_back = False
    random_pedigree_run([ms], map, rng, n_gen=8, sizes=(100,), old=0.0)
    held = []
    real = MosaicStore._gather

    def spy(self, ids, built):
        held.append(len(built))
        return real(self, ids, built)

    monkeypatch.setattr(MosaicStore, "_gather", spy)
    last = ms.generation_slices[-1]
    ms.genotypes(np.arange(last.start, last.start + 10))
    assert max(held) <= 1


def test_auto_composes_eagerly_only_after_bulk_reads():
    rng = np.random.default_rng(9)
    map = GenomeMap.uniform(100, n_chrom=2, morgans=2.0)
    fh = FounderHaplotypes(rng.integers(0, 2, size=(200, map.n_sites), dtype=np.uint8))
    ms = MosaicStore(map, fh, compose="auto", mosaic_cache=2)
    random_pedigree_run([ms], map, rng, n_gen=2, sizes=(100,), old=0.0)
    assert ms.cached_generations == []
    last = ms.generation_slices[-1]
    ms.genotypes(np.arange(last.start, last.start + 10))       # a small read: stays on demand
    random_pedigree_run([ms], map, rng, n_gen=1, sizes=(100,), old=0.0)
    assert ms.cached_generations == []
    last = ms.generation_slices[-1]
    ms.reader(np.arange(last.start, last.stop)).genotypes()    # a bulk read: cached in full
    assert ms.cached_generations == [3]
    random_pedigree_run([ms], map, rng, n_gen=1, sizes=(100,), old=0.0)
    assert ms.cached_generations == [3, 4]                    # composed when added
    random_pedigree_run([ms], map, rng, n_gen=1, sizes=(100,), old=0.0)
    assert ms.cached_generations == [4]                       # nobody read 4: 5 is not composed
    # tracked sites decode no mosaics: reading them is not a bulk read
    ms.track_sites(np.arange(0, 100, 10))
    random_pedigree_run([ms], map, rng, n_gen=1, sizes=(100,), old=0.0)
    last = ms.generation_slices[-1]
    ms.genotypes(np.arange(last.start, last.stop), np.arange(0, 100, 10))
    random_pedigree_run([ms], map, rng, n_gen=1, sizes=(100,), old=0.0)
    assert 7 not in ms.cached_generations


def test_compose_option_is_checked():
    map = GenomeMap.uniform(10, n_chrom=1, morgans=1.0)
    fh = FounderHaplotypes(np.zeros((4, 10), dtype=np.uint8))
    with pytest.raises(ValueError, match="compose"):
        MosaicStore(map, fh, compose="lazy")
    assert MosaicStore(map, fh).compose == "auto"


@pytest.mark.parametrize("seed", [3, 5])
def test_population_with_traits_is_identical(seed):
    """A simulation with traits and assortment: values and genotypes do not depend on the mode."""
    import popstatgensim as psg

    def run(mode):
        arch = psg.Architecture()
        arch.trait("y", psg.Additive(var=0.4, n_causal=50), psg.Noise(var=0.6))
        pop = psg.Population(genome=psg.GenomeMap.human_like(800, n_chrom=3),
                             founders=psg.founders.Independent(n=300), traits=arch,
                             mating=psg.Mating(assortment=psg.Assortment(on="y", r=0.3)),
                             storage_options={"compose": mode}, seed=seed)
        pop.run(4)
        return pop

    a, b, c = run("eager"), run("auto"), run("on_demand")
    ind = np.arange(a.individuals.n)
    for p in (b, c):
        assert np.array_equal(np.asarray(p.values.get("y")), np.asarray(a.values.get("y")))
        assert np.array_equal(p.genome.genotypes(ind), a.genome.genotypes(ind))
        assert p.genome.mosaics(ind[-50:]) == a.genome.mosaics(ind[-50:])


def test_ukb_like_cohort_is_identical():
    """The UK Biobank-like recipe: cohort, its genotypes and its family structure (exact IBD)."""
    from popstatgensim.cohort import family_structure
    from popstatgensim import profiles

    out = {}
    for mode in ("eager", "auto"):
        sc = profiles.simulation("ukb_like@2").cohort(
            300, population_seed=4, sampling_seed=7, storage_options={"compose": mode},
            genome=GenomeMap.human_like(500))
        pop = sc.cohort.pop
        idx = np.asarray(sc.cohort.idx)
        out[mode] = (idx, pop.genome.genotypes(idx), family_structure(sc.cohort).to_dict())
    (ia, ga, fa), (ib, gb, fb) = out["eager"], out["auto"]
    assert np.array_equal(ia, ib) and np.array_equal(ga, gb)
    assert fa == fb
