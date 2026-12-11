"""Founders drawn on demand (`founders.lazy`) equal the eager full draw, read by read."""

import copy
import pickle

import numpy as np
import pytest
from helpers.populations import rich_arch, same_population

import popstatgensim as psg
from popstatgensim.founders import Copying, FromArrays, Independent, Structured
from popstatgensim.founders import base as base_mod
from popstatgensim.founders import lazy as lazy_mod
from popstatgensim.founders.lazy import LazyFounderHaplotypes, lazy_founders
from popstatgensim.genome import GenomeMap
from popstatgensim.genome.store import decode_mosaic

SPECS = {
    "uniform": Independent(n=37, afs=("uniform", 0.0, 1.0)),
    "beta": Independent(n=60, afs=("beta", 0.3, 0.3)),
    "neutral_fixed": Independent(n=25, afs=("uniform", 0.9, 1.0)),
    "islands": Structured.islands(3, 11, 0.2),
    "admixed": Structured.islands(2, 9, 0.2, admixture=np.array([[0.25, 0.75], [1.0, 0.0]])),
    "dirichlet": Structured.islands(3, 7, 0.1, admixture=("dirichlet", 1.0, 2.0, 0.5),
                                    n_admixed=13),
    "all_admixed": Structured.islands(2, 0, 0.2, admixture=("dirichlet", 1.0, 2.0),
                                      n_admixed=20),
}


def _pair(spec, sites, seed, cls=np.random.PCG64, **kw):
    kw.setdefault("bulk_bytes", 0)          # these tests are about the on-demand draws
    genome = GenomeMap.unlinked_sites(sites)
    eager = spec.generate(genome, np.random.Generator(cls(seed)), packed=True)
    lazy = lazy_founders(spec, genome, np.random.Generator(cls(seed)), **kw)
    return eager, lazy


def _check_reads(eager, lazy, seed):
    A = eager.haplotypes.block(0, eager.n_sites)
    L = lazy.haplotypes
    k, m = A.shape
    assert isinstance(L, LazyFounderHaplotypes) and L.packed
    assert (L.n_haplotypes, L.n_sites) == (k, m)
    pick = np.random.default_rng(seed + 100)
    assert np.array_equal(L.block(0, m), A)
    for _ in range(6):
        a = int(pick.integers(0, m))
        b = int(pick.integers(a, m + 1))
        rows = pick.integers(0, k, int(pick.integers(1, 2 * k)))       # any order, repeats
        assert np.array_equal(L.block(a, b, rows), A[rows, a:b])
        assert np.array_equal(L.block(a, b, np.sort(np.unique(rows))), A[np.unique(rows), a:b])
        sites = pick.integers(0, m, int(pick.integers(1, 3 * m)))
        assert np.array_equal(L.take(sites, rows), A[np.ix_(rows, sites)])
        assert np.array_equal(L.take(sites), A[:, sites])
    contiguous = np.arange(k // 3, k)
    assert np.array_equal(L.take(np.arange(0, m, 3), contiguous), A[contiguous][:, ::3])
    assert np.array_equal(L.allele_freq(), eager.haplotypes.allele_freq())
    assert np.array_equal(lazy.freq, eager.freq)
    np.testing.assert_array_equal(lazy.deme, eager.deme)
    assert lazy.deme_names == eager.deme_names
    assert sorted(lazy.attrs) == sorted(eager.attrs)
    for name in eager.attrs:
        np.testing.assert_array_equal(lazy.attrs[name], eager.attrs[name])
    np.testing.assert_array_equal(lazy.deme_freq(), eager.deme_freq())


@pytest.mark.parametrize("name", sorted(SPECS))
@pytest.mark.parametrize("sites", [8, 203, 4099])
@pytest.mark.parametrize("block_bytes", [None, 8 * 8 * 64])
def test_every_read_equals_the_full_draw(monkeypatch, name, sites, block_bytes):
    # small block budgets give many 8- to 64-site stream blocks; 203 sites leave a 3-site
    # last block, so odd rows start on the high half of a draw
    if block_bytes is not None:
        monkeypatch.setattr(base_mod, "_BLOCK_BYTES", block_bytes)
    for seed in (0, 7, 31):
        eager, lazy = _pair(SPECS[name], sites, seed)
        _check_reads(eager, lazy, seed)


@pytest.mark.parametrize("cls", [np.random.PCG64, np.random.PCG64DXSM])
def test_both_generators(monkeypatch, cls):
    monkeypatch.setattr(base_mod, "_BLOCK_BYTES", 8 * 8 * 64)
    for seed in (1, 2):
        eager, lazy = _pair(SPECS["dirichlet"], 1001, seed, cls)
        _check_reads(eager, lazy, seed)


def test_cache_small_and_disabled(monkeypatch):
    # a tiny cache evicts constantly, a zero cache never stores: reads stay the same
    monkeypatch.setattr(base_mod, "_BLOCK_BYTES", 8 * 8 * 64)
    for cache in (0, 64, 4096):
        eager, lazy = _pair(SPECS["beta"], 777, 3, cache_bytes=cache)
        _check_reads(eager, lazy, 3)
        assert lazy.haplotypes.cached_bytes <= max(cache, 0) or cache == 0


def test_cache_makes_rereads_free(monkeypatch):
    monkeypatch.setattr(base_mod, "_BLOCK_BYTES", 8 * 8 * 64)
    eager, lazy = _pair(Independent(n=500, afs=("uniform", 0.0, 1.0)), 2000, 4,
                        cache_bytes=2**24)
    L = lazy.haplotypes
    rows = np.random.default_rng(0).choice(1000, 40, replace=False)
    first = L.block(100, 900, rows)
    drawn = L.pieces_drawn
    assert drawn > 0 and L.cached_bytes > 0
    assert np.array_equal(L.block(100, 900, rows), first)
    assert np.array_equal(L.block(300, 400, rows[:10]), first[:10, 200:300])
    assert L.pieces_drawn == drawn
    L.clear_cache()
    assert L.cached_bytes == 0
    assert np.array_equal(L.block(100, 900, rows), eager.haplotypes.block(100, 900, rows))


def test_materialize_and_pickle():
    eager, lazy = _pair(SPECS["islands"], 203, 5)
    m = lazy.haplotypes.materialize()
    assert not getattr(m, "lazy", False)
    assert np.array_equal(m.block(0, 203), eager.haplotypes.block(0, 203))
    clone = pickle.loads(pickle.dumps(lazy))
    assert np.array_equal(clone.freq, eager.freq)
    assert np.array_equal(copy.deepcopy(lazy).haplotypes.block(0, 203),
                          eager.haplotypes.block(0, 203))


def test_latent_freq_and_realized_freq_on_demand(monkeypatch):
    # p0 is the latent frequency, known without counting (D-0099); realized frequencies are
    # counted only for the stream blocks holding the sites asked for, and kept
    monkeypatch.setattr(base_mod, "_BLOCK_BYTES", 8 * 8 * 40)      # 8-site stream blocks
    for name in ("uniform", "islands", "admixed"):
        eager, lazy = _pair(SPECS[name], 299, 6)
        assert np.array_equal(lazy.freq, eager.freq)
        H = lazy.haplotypes
        assert H._counted is None
        sites = np.array([290, 5, 5, 140])
        np.testing.assert_array_equal(lazy.realized_freq(sites),
                                      eager.haplotypes.block(0, 299).mean(axis=0)[sites])
        assert 0 < H._counted.sum() < H.n_blocks
        np.testing.assert_array_equal(lazy.realized_freq(), eager.realized_freq())
        assert H._counted.all()


def test_not_eligible():
    genome = GenomeMap.uniform(300, n_chrom=2, morgans=2.0)
    rng = np.random.default_rng(0)
    base = Independent(n=20)
    copying = lazy_founders(Copying(base=base, panel_size=4), genome, rng)
    assert copying is not None and copying.haplotypes.lazy      # Copying is eligible
    assert lazy_founders(FromArrays(haplotypes=np.zeros((4, 300), dtype=np.uint8)), genome, rng) is None
    mt = np.random.Generator(np.random.MT19937(0))
    assert lazy_founders(base, genome, mt) is None


def test_large_admixed_falls_back_to_the_full_draw():
    eager, lazy = _pair(SPECS["dirichlet"], 300, 8, max_admixed_bytes=10)
    assert not getattr(lazy.haplotypes, "lazy", False)
    assert np.array_equal(lazy.haplotypes.block(0, 300), eager.haplotypes.block(0, 300))
    assert np.array_equal(lazy.freq, eager.freq)


def test_decode_mosaic_equal():
    genome = GenomeMap.uniform(500, n_chrom=1, morgans=1.0)
    eager = SPECS["beta"].generate(genome, np.random.default_rng(9))
    lazy = lazy_founders(SPECS["beta"], genome, np.random.default_rng(9))
    rng = np.random.default_rng(1)
    from popstatgensim.genome.mosaic import Mosaic

    n, k = 30, eager.haplotypes.n_haplotypes
    offsets = np.arange(0, 3 * n + 1, 3, dtype=np.int64)
    left = np.tile(genome.ticks[[0, 100, 300]], n)
    founder = rng.integers(0, k, 3 * n).astype(np.int32)
    mos = Mosaic(offsets, left, founder)
    for sites in (None, np.arange(0, 500, 7)):
        assert np.array_equal(decode_mosaic(genome, lazy.haplotypes, mos, sites),
                              decode_mosaic(genome, eager.haplotypes, mos, sites))


# ---------------------------------------------------------------------------------------------
# Whole populations
# ---------------------------------------------------------------------------------------------

def _population(lazy: bool, seed: int, founders, traits=None, mating=None, structure=None):
    return psg.Population(genome=psg.GenomeMap.uniform(800, n_chrom=3, morgans=3.0),
                          founders=founders, traits=traits, mating=mating, structure=structure,
                          seed=seed, storage_options={"lazy_founders": lazy})


@pytest.mark.parametrize("seed", [1, 9, 23])
def test_population_with_traits_and_assortment_is_identical(seed):
    kw = dict(founders=psg.founders.Structured.islands(2, n=150, fst=0.05), traits=rich_arch(),
              mating=psg.Mating(assortment=psg.Assortment(on="edu", r=0.4)),
              structure=psg.Structure.islands(2, n=150, m=0.05))
    eager = _population(False, seed, **kw).run(3)
    lazy = _population(True, seed, **kw).run(3)
    assert getattr(lazy.founders.haplotypes, "lazy", False)
    assert not getattr(eager.founders.haplotypes, "lazy", False)
    same_population(eager, lazy)
    np.testing.assert_array_equal(lazy.p0, eager.p0)
    last = lazy.individuals.generation_slice(3)
    sites = np.arange(0, 800, 5)
    np.testing.assert_array_equal(lazy.genome.genotypes(last, sites),
                                  eager.genome.genotypes(last, sites))


@pytest.mark.parametrize("seed", [2, 5])
def test_population_without_traits_cohort_genotypes(seed):
    f = psg.founders.Independent(n=400, afs=("beta", 0.5, 0.5))
    eager = _population(False, seed, f).run(4)
    lazy = _population(True, seed, f).run(4)
    same_population(eager, lazy, genotypes=False)
    last = lazy.individuals.generation_slice(4)
    rows = np.sort(np.random.default_rng(seed).choice(np.arange(last.start, last.stop), 50,
                                                      replace=False))
    np.testing.assert_array_equal(lazy.genome.haplotypes(rows), eager.genome.haplotypes(rows))
    np.testing.assert_array_equal(lazy.genome.genotypes(rows), eager.genome.genotypes(rows))
    # the realized frequencies were never needed, so never counted
    assert lazy.founders.haplotypes._counted is None


def test_lazy_option_ignored_where_not_eligible():
    f = psg.founders.Independent(n=50)
    pop = psg.Population(genome=psg.GenomeMap.unlinked_sites(100), founders=f, seed=3,
                         storage_options={"lazy_founders": True})
    assert not getattr(pop.founders.haplotypes, "lazy", False)
    assert pop.storage == "dense"


def test_sparse_rows_beyond_one_jump_table(monkeypatch):
    # 3,000 haplotypes: sparse rows use both jump tables (offsets mod and div 1024 rows)
    monkeypatch.setattr(base_mod, "_BLOCK_BYTES", 8 * 8 * 3000)
    eager, lazy = _pair(Independent(n=1500, afs=("uniform", 0.0, 1.0)), 61, 11, cache_bytes=0)
    A = eager.haplotypes.block(0, 61)
    rows = np.random.default_rng(1).choice(3000, 200, replace=False)
    assert np.array_equal(lazy.haplotypes.block(0, 61, rows), A[rows])
    assert np.array_equal(lazy.haplotypes.take([60, 3, 17], rows), A[np.ix_(rows, [60, 3, 17])])


# ---------------------------------------------------------------------------------------------
# Bulk reads keep the whole matrix
# ---------------------------------------------------------------------------------------------

@pytest.mark.parametrize("name", ["uniform", "admixed", "islands"])
def test_bulk_reads_keep_the_matrix_and_equal_the_full_draw(monkeypatch, name):
    monkeypatch.setattr(base_mod, "_BLOCK_BYTES", 8 * 8 * 64)
    sites = 411
    eager, lazy = _pair(SPECS[name], sites, 3, bulk_bytes=2**20)
    L = lazy.haplotypes
    A = eager.haplotypes.block(0, sites)
    pick = np.random.default_rng(5)
    assert not L.bulk
    rows = np.sort(pick.choice(L.n_haplotypes, L.n_haplotypes // 4, replace=False))
    assert np.array_equal(L.block(10, 60, rows), A[rows, 10:60])          # sparse: on demand
    assert not L.bulk
    while not L.bulk:                                                      # until the trigger
        a = int(pick.integers(0, sites - 40))
        assert np.array_equal(L.block(a, a + 40), A[:, a:a + 40])
    drawn = L.pieces_drawn
    assert np.array_equal(L.block(0, sites), A)
    sel = pick.integers(0, sites, 77)
    r = pick.integers(0, L.n_haplotypes, 30)
    assert np.array_equal(L.take(sel, r), A[np.ix_(r, sel)])
    assert np.array_equal(L.take(sel), A[:, sel])
    assert L.pieces_drawn == drawn                                         # nothing redrawn
    assert L.nbytes >= L.n_haplotypes * ((sites + 7) // 8)
    assert np.array_equal(L.allele_freq(), eager.haplotypes.allele_freq())
    L.clear_cache()
    assert not L.bulk and np.array_equal(L.block(3, 99), A[:, 3:99])


def test_bulk_matrix_over_the_bound_is_never_kept():
    eager, lazy = _pair(SPECS["uniform"], 300, 1, bulk_bytes=10)
    L = lazy.haplotypes
    A = eager.haplotypes.block(0, 300)
    for _ in range(4):
        assert np.array_equal(L.block(0, 300), A)
    assert not L.bulk and L.bulk_bytes == 0


def test_population_equal_with_and_without_bulk_cache():
    f = psg.founders.Independent(n=300, afs=("beta", 0.5, 0.5))
    pops = []
    for opts in ({"founder_cache_bytes": 0}, {}):
        pop = psg.Population(genome=psg.GenomeMap.uniform(800, n_chrom=3, morgans=3.0),
                             founders=f, seed=4, storage_options=opts)
        digests = []
        for g in range(4):
            pop.run(1)
            sl = pop.individuals.generation_slice(-1)
            digests.append(pop.genome.genotypes(np.arange(sl.start, sl.stop)).copy())
        pops.append((pop, digests))
    assert not pops[0][0].founders.haplotypes.bulk and pops[1][0].founders.haplotypes.bulk
    for a, b in zip(pops[0][1], pops[1][1]):
        np.testing.assert_array_equal(a, b)
